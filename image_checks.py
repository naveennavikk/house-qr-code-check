"""Extra checks: sideways (horizontally shot) photos and plate close-ups sent
as the property image.

A small YOLO classifier trained by training/train_image_checks.py:

* orientation_cls.pt (upright / sideways): photos are saved as portrait files,
  but when the phone was held sideways the scene inside is rotated 90 degrees.
  Only the top square of the photo is classified, so the ID/GPS watermark that
  the app stamps upright at the bottom does not affect the decision.
"""

import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

MODELS = Path(__file__).resolve().parent / "models"


class _Classifier:
    def __init__(self, path, positive, imgsz, device):
        self.model = YOLO(str(path))
        self.index = list(self.model.names.values()).index(positive)
        self.imgsz = imgsz
        self.device = device
        self._lock = threading.Lock()  # ultralytics predictors are not thread-safe

    def probability(self, image: Image.Image) -> float:
        with self._lock:
            probs = self.model.predict(image, imgsz=self.imgsz, device=self.device, verbose=False)[0].probs
        return float(probs.data[self.index])


class OrientationChecker(_Classifier):
    def __init__(self, device="cpu"):
        super().__init__(MODELS / "orientation_cls.pt", "sideways", 224, device)

    def sideways_probability(self, image: Image.Image) -> float:
        """Mean sideways probability of the top and the middle square.

        The model was trained on top squares (which exclude the upright ID/GPS
        watermark at the bottom). Adding the middle square steadies the score:
        a sideways photo with a dark top (HPSBA-C2929) scored 0.979 on its top
        square alone, while an upright photo looking up a tree trunk
        (HPSBA-A232416) scored 0.982 on its top square but 0.49 on its middle.
        """
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        middle = max(0, (height - side) // 2)
        squares = [image.crop((0, top, side, top + side)).resize((320, 320), Image.Resampling.LANCZOS) for top in (0, middle)]
        return sum(self.probability(square) for square in squares) / len(squares)


def plate_closeup_fraction(image: Image.Image) -> float:
    """Width of a readable QR code as a fraction of the photo width (0 if none).

    A property photo shows the house with a small plate. When the plate
    close-up is sent as the property image (e.g. the two photos swapped), its
    QR code is large and readable. Only decodable, square QR boxes count:
    OpenCV also returns junk boxes on house photos, but those never decode.
    On held-out data, >= 0.15 caught 238/250 close-ups and 0/450 property photos.
    """
    gray = np.asarray(ImageOps.exif_transpose(image).convert("L"))
    best = 0.0
    for scale in (1.0, 0.5):
        scaled = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        try:
            text, points, _ = cv2.QRCodeDetector().detectAndDecode(scaled)
        except cv2.error:
            continue
        if not text or points is None:
            continue
        p = np.asarray(points).reshape(-1, 2) / scale
        w, h = p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()
        inside = p.min() >= -2 and p[:, 0].max() <= gray.shape[1] + 2 and p[:, 1].max() <= gray.shape[0] + 2
        if inside and h > 0 and 0.75 <= w / h <= 1.33 and w / gray.shape[1] <= 0.8:
            best = max(best, float(w / gray.shape[1]))
    return best


def plate_region_stats(image: Image.Image, box) -> dict:
    """Clarity measures for a plate box ([x1, y1, x2, y2] in image pixels).

    * min_side / sharpness: the same measures the matcher uses for the
      reference QR (shorter side in pixels; Laplacian variance of the patch
      resized to 96x96). A plate below 24 px or 700 sharpness is too blurry for
      its printed design and surrounding wall to be compared reliably.
    * texture: luminance standard deviation inside the box. A real plate,
      even a blurred one, shows its print against the wall; a detector hit on
      a plain wall patch is nearly flat (labelled data: 5 vs >= 9).
    * at_edge: the box touches the photo border, i.e. the object is cut off
      and not shown as part of the property.
    """
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x2, y2 = min(width, int(round(box[2]))), min(height, int(round(box[3])))
    patch = gray[y1:y2, x1:x2]
    if patch.size == 0:
        return {"min_side": 0, "sharpness": 0.0, "texture": 0.0, "at_edge": True}
    resized = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_CUBIC)
    margin = 2
    return {
        "min_side": int(min(x2 - x1, y2 - y1)),
        "sharpness": float(cv2.Laplacian(resized, cv2.CV_64F).var()),
        "texture": float(patch.std()),
        "at_edge": x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin,
    }


def image_difference(a: Image.Image, b: Image.Image, size: int = 64) -> float:
    """Mean absolute grey-level difference (0-255) of two photos shrunk to size x size.

    0 for the same picture, also after re-saving or resizing; two different
    photos differ by tens of grey levels. Photos of different shapes compare as
    255 (they cannot be the same picture).
    """
    a, b = ImageOps.exif_transpose(a), ImageOps.exif_transpose(b)
    if abs(a.width / a.height - b.width / b.height) > 0.02:
        return 255.0
    small = [np.asarray(img.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) for img in (a, b)]
    return float(np.abs(small[0] - small[1]).mean())


def banded_plate(image: Image.Image, box) -> bool:
    """True when a plate box shows a portrait QR plate with coloured bands.

    House plates are white and landscape: the QR code on the left, text on the
    right. Other QR plates ("Swachh Maharashtra Abhiyan" with yellow bands,
    street plates with green bands) are portrait: the QR code in the middle with
    a coloured band above and below. On a distant plate the detector boxes only
    the QR code, so the box is near square, its dark modules are spread evenly
    over both halves, and warm-coloured, bright bands sit right above and below
    it. Of 13,127 plate boxes in 14,811 property photos these rules hit only such
    plates (HPSBA-C489529, C207450, C595626, C595971, I297064-I297076, I306961
    and four street plates).
    """
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4 or w / h >= 1.45:
        return False
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inside = gray[y1:y2, x1:x2]
    dark = inside < (inside.max() + inside.min()) / 2
    left, right = dark[:, : int(w * 0.45)].mean(), dark[:, int(w * 0.55) :].mean()
    if abs(left - right) / max(left + right, 1e-6) >= 0.25:
        return False
    band = max(2, int(0.3 * h))

    def area(top, bottom, x_from, x_to):
        return slice(max(0, top), min(height, bottom)), slice(max(0, x_from), min(width, x_to))

    bands = [area(y1 - band, y1, x1, x2), area(y2, y2 + band, x1, x2)]
    sides = [area(y1, y2, x1 - int(0.6 * w), x1 - int(0.1 * w)), area(y1, y2, x2 + int(0.1 * w), x2 + int(0.6 * w))]
    if any(rgb[s].size == 0 for s in bands + sides):
        return False

    def warmth(pixels):  # yellow/green tint: (R + G) / 2 - B
        p = pixels.reshape(-1, 3).astype(np.float32)
        return float(((p[:, 0] + p[:, 1]) / 2 - p[:, 2]).mean())

    warm_bands = np.mean([warmth(rgb[s]) for s in bands])
    warm_sides = np.mean([warmth(rgb[s]) for s in sides])
    warm_white = warmth(rgb[y1:y2, x1:x2][~dark])
    bright_bands = np.mean([gray[s].mean() for s in bands])
    bright_sides = np.mean([gray[s].mean() for s in sides])
    if not (warm_bands >= 10 and warm_bands - warm_sides > 3 and warm_bands - warm_white >= 15):
        return False
    # Bands brighter than the wall beside the plate, or, on a wall that is not
    # itself warm-coloured, bands much warmer than it. Yellow bands on a white
    # wall are a little darker than the wall (HPSBA-C595971); a white house
    # plate on an orange, peach, red or wooden surface has "bands" of that warm
    # surface, only slightly warmer than its sides (D277373, C3241, D175324, E597760).
    return bool(bright_bands - bright_sides > 5 or (warm_bands - warm_sides >= 20 and warm_sides < 15))
