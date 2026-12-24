"""Finds a QR plate that is tiny and blurry in the property photo.

The plate detector gives such plates a very low confidence, as it does to meters,
vents and stickers. Its low-confidence hits on an enlarged photo are therefore
checked by a small classifier trained on shrunken, blurred plates and look-alikes
(training/train_faint_plate.py).
"""

import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "faint_plate.pt"
CROP_SIZE = 96
CONTEXT = 1.5  # half side of the square patch, in plate widths


def crop_patch(bgr: np.ndarray, box) -> np.ndarray | None:
    """Square patch around a box (3 plate widths wide), resized to CROP_SIZE."""
    cx, cy, r = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, CONTEXT * (box[2] - box[0])
    if r < 6:
        return None
    size = max(4, int(round(2 * r)))
    patch = cv2.copyMakeBorder(bgr, size, size, size, size, cv2.BORDER_REPLICATE)
    x, y = int(round(cx - r)) + size, int(round(cy - r)) + size
    patch = patch[y:y + size, x:x + size]
    if patch.shape[0] != size or patch.shape[1] != size:
        return None
    return cv2.resize(patch, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_CUBIC if size < CROP_SIZE else cv2.INTER_AREA)


class FaintPlateFinder:
    def __init__(self, detector, model_path=DEFAULT_MODEL, device="cpu", min_conf=0.005):
        self.detector, self.device, self.min_conf = detector, device, min_conf
        self.model = YOLO(str(model_path))
        self._lock = threading.Lock()

    def plate_probabilities(self, image: Image.Image, boxes) -> list[float]:
        """Plate probability of each box (0 where no patch can be cut out)."""
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        patches = [crop_patch(bgr, box) for box in boxes]
        valid = [p for p in patches if p is not None]
        if not valid:
            return [0.0] * len(boxes)
        with self._lock:
            results = iter(self.model.predict(valid, imgsz=CROP_SIZE, device=self.device, verbose=False))
        probabilities = []
        for patch in patches:
            if patch is None:
                probabilities.append(0.0)
                continue
            r = next(results)
            index = next(i for i, name in r.names.items() if name == "plate")
            probabilities.append(float(r.probs.data[index]))
        return probabilities

    def candidates(self, image: Image.Image):
        """[(plate probability, detector confidence, box)], best first. Boxes at the photo border are skipped."""
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        height, width = bgr.shape[:2]
        found = []
        for confidence, box in self.detector.detect(image, min_conf=self.min_conf, imgsz=1600)[:8]:
            if box[0] <= 2 or box[1] <= 2 or box[2] >= width - 2 or box[3] >= height - 2:
                continue
            patch = crop_patch(bgr, box)
            if patch is not None:
                found.append((patch, confidence, box))
        if not found:
            return []
        with self._lock:
            results = self.model.predict([f[0] for f in found], imgsz=CROP_SIZE, device=self.device, verbose=False)
        scored = []
        for (_, confidence, box), r in zip(found, results):
            index = next(i for i, name in r.names.items() if name == "plate")
            scored.append((float(r.probs.data[index]), confidence, box))
        return sorted(scored, key=lambda s: -s[0])
