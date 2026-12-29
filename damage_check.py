"""Damaged-plate check on the reference (plate close-up) photo.

The plate is located from its QR code (the matcher's QR locator), cropped,
and embedded with the house checker's CLIP encoder: the whole crop plus its
four quarter tiles, so scratches and chips are seen at a higher resolution.
A logistic regression (models/damage_check/probe.json, trained by
training/train_damage_check.py) gives the probability that the plate is
damaged; models/damage_check/reasons.json says why (scratched QR code,
bent or torn plate, too many nails or nail holes).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROBE_PATH = HERE / "models" / "damage_check" / "probe.json"
REASONS_PATH = HERE / "models" / "damage_check" / "reasons.json"
# Photos are resized to this width before cropping (as in training).
WORK_WIDTH = 762


def qr_plate_box(qr_boxes, size):
    """Largest plausible QR box (square, inside the photo, at most half its width)."""
    width, height = size
    best = None
    for x1, y1, x2, y2 in qr_boxes:
        w, h = x2 - x1, y2 - y1
        inside = x1 >= -2 and y1 >= -2 and x2 <= width + 2 and y2 <= height + 2
        if inside and h > 0 and 0.75 <= w / h <= 1.33 and w / width <= 0.5:
            if best is None or w > best[2] - best[0]:
                best = [int(x1), int(y1), int(x2), int(y2)]
    return best


def plate_crop(image: Image.Image, qr_box):
    """The plate around a QR box (QR on the left, printed text on the right)."""
    if not qr_box:
        return image
    w, h = qr_box[2] - qr_box[0], qr_box[3] - qr_box[1]
    x1, y1 = qr_box[0] - 0.25 * w, qr_box[1] - 0.3 * h
    return image.crop((max(0, int(x1)), max(0, int(y1)),
                       min(image.width, int(x1 + 2.75 * w)), min(image.height, int(y1 + 1.6 * h))))


def plate_features(house_checker, image: Image.Image, qr_box) -> np.ndarray:
    crop = plate_crop(image, qr_box)
    width, height = crop.size
    tiles = [crop.crop((i * width // 2, j * height // 2, (i + 1) * width // 2, (j + 1) * height // 2))
             for i in (0, 1) for j in (0, 1)]
    tile_emb = np.stack([house_checker.embed(t) for t in tiles])
    return np.concatenate([house_checker.embed(crop), tile_emb.mean(0), tile_emb.max(0)])


class DamageChecker:
    def __init__(self, house_checker, matcher, threshold: float | None = None):
        self.house_checker = house_checker
        self.matcher = matcher
        probe = json.loads(PROBE_PATH.read_text())
        self.w = np.asarray(probe["weights"], dtype=np.float32)
        self.b = float(probe["bias"])
        self.threshold = float(threshold if threshold is not None else probe["threshold"])
        self.reasons = []
        if REASONS_PATH.is_file():
            data = json.loads(REASONS_PATH.read_text())
            self.reasons = [(name, np.asarray(p["weights"], dtype=np.float32), float(p["bias"]))
                            for name, p in zip(data["reasons"], data["probes"])]

    def check(self, reference: Image.Image) -> tuple[float, dict[str, float]]:
        """Probability that the plate is damaged, and the probability of each reason."""
        emb = self._features(reference)
        sig = lambda w, b: float(1.0 / (1.0 + np.exp(-(emb @ w + b))))  # noqa: E731
        return sig(self.w, self.b), {name: sig(w, b) for name, w, b in self.reasons}

    def probability(self, reference: Image.Image) -> float:
        return self.check(reference)[0]

    def _features(self, reference: Image.Image) -> np.ndarray:
        image = reference.convert("RGB")
        if image.width != WORK_WIDTH:
            image = image.resize((WORK_WIDTH, round(image.height * WORK_WIDTH / image.width)), Image.BILINEAR)
        box = qr_plate_box(self.matcher._find_qr_boxes(np.asarray(image)), image.size)
        return plate_features(self.house_checker, image, box)
