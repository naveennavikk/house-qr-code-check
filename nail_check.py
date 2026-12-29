"""Nail checks on the QR plate photo, on straightened crops placed relative to the QR code.

* sides: the strips left and right of the code where the nails go.
  Classes of models/nail_sides.pt (training/train_nail_check.py):
    flat    - nailed down on both sides (inside or outside the printed circles)
    loose   - a nail sticks out, is bent or has come out
    missing - one side nailed, the other side empty
    none    - both printed circles empty, no nail at all
* one side alone (models/nail_side_out.pt and nail_side_zoom.pt, training/train_nail_side.py): out or flat, for a nail
  that has come out beside a good one.
* barcode: the QR code itself; models/nail_barcode.pt tells whether a nail is on it.
* surface: the photo with the plate greyed out; models/nail_surface.json tells a wall, where
  nails are required, from a door, board, metal or tiles, where the plate may be glued.
"""

import json
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from plate_id import qr_corners

MODELS = Path(__file__).resolve().parent / "models"
# Plate crop in units of the QR code's side, measured from its top-left corner.
LEFT, RIGHT, TOP, BOTTOM = -0.5, 2.3, -0.3, 1.275
PLATE_SIZE = (640, 360)
MODEL_SIDE = 320
ZOOM_SIDE = 224  # input of the zoomed one-side model (zoomed_side_image)
# Horizontal shifts (pixels of the straightened plate) averaged by NailChecker.check.
SIDE_SHIFTS = (-8, 0, 8)


def _plate_transform(rgb: np.ndarray, box):
    tl, tr, br, bl = qr_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), box)
    right, down = ((tr - tl) + (br - bl)) / 2, ((bl - tl) + (br - tr)) / 2
    origin = (tl + tr + br + bl) / 4 - right / 2 - down / 2
    corners = [origin + u * right + v * down for u, v in ((LEFT, TOP), (RIGHT, TOP), (LEFT, BOTTOM))]
    w, h = PLATE_SIZE
    return cv2.getAffineTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [0, h]])), np.linalg.norm(right)


def plate_crop(image: Image.Image, box) -> np.ndarray:
    """Straightened RGB crop of the whole plate with a margin."""
    rgb = np.asarray(image)
    transform, side = _plate_transform(rgb, box)
    flags = cv2.INTER_AREA if side > 230 else cv2.INTER_CUBIC
    return cv2.warpAffine(rgb, transform, PLATE_SIZE, flags=flags, borderMode=cv2.BORDER_REPLICATE)


def side_coverage(image: Image.Image, box) -> float:
    """Smallest share of the two nail strips (side_strips) that lies inside the photo.

    Outside the photo the straightened plate is filled with smeared border pixels, which the
    side model can mistake for a loose nail (F543001: plate at the photo's left edge).
    """
    rgb = np.asarray(image)
    transform, _ = _plate_transform(rgb, box)
    inside = cv2.warpAffine(np.full(rgb.shape[:2], 255, np.uint8), transform, PLATE_SIZE, flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return min(float((strip > 0).mean()) for strip in side_strips(inside))


def region(plate: np.ndarray, left, right, top, bottom) -> np.ndarray:
    w, h = PLATE_SIZE
    x = [round((u - LEFT) / (RIGHT - LEFT) * w) for u in (left, right)]
    y = [round((v - TOP) / (BOTTOM - TOP) * h) for v in (top, bottom)]
    return plate[max(0, y[0]):y[1], max(0, x[0]):x[1]]


def sides_image(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Both nail strips in one square picture."""
    half = (MODEL_SIDE // 2, MODEL_SIDE)
    return np.hstack([cv2.resize(left, half, interpolation=cv2.INTER_AREA if left.shape[0] > MODEL_SIDE else cv2.INTER_CUBIC),
                      cv2.resize(right, half, interpolation=cv2.INTER_CUBIC)])


def side_strips(plate: np.ndarray):
    return region(plate, -0.42, 0.06, -0.02, 1.02), region(plate, 1.5, 2.08, -0.02, 1.02)


def one_side_image(strip: np.ndarray) -> np.ndarray:
    """One nail strip (right strips already mirrored) beside its own mirror image."""
    return sides_image(strip, np.ascontiguousarray(strip[:, ::-1]))


def zoomed_side_image(strip: np.ndarray) -> np.ndarray:
    """The middle of one nail strip (right strips already mirrored), where the nail is, enlarged."""
    h = strip.shape[0]
    return cv2.resize(strip[round(0.2 * h):round(0.8 * h)], (ZOOM_SIDE, ZOOM_SIDE), interpolation=cv2.INTER_CUBIC)


def barcode_image(plate: np.ndarray) -> np.ndarray:
    return cv2.resize(region(plate, -0.08, 1.08, -0.08, 1.08), (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_CUBIC)


class NailChecker:
    def __init__(self, device="cpu"):
        from ultralytics import YOLO

        self.sides_model = YOLO(str(MODELS / "nail_sides.pt"))
        self.barcode_model = YOLO(str(MODELS / "nail_barcode.pt"))
        self.side_out_model = YOLO(str(MODELS / "nail_side_out.pt"))
        self.side_zoom_model = YOLO(str(MODELS / "nail_side_zoom.pt"))
        self.device = device
        self._lock = threading.Lock()

        surface = json.loads((MODELS / "nail_surface.json").read_text())
        self.surface_weights = np.asarray(surface["weights"], dtype=np.float64)
        self.surface_bias = float(surface["bias"])

    def wall_probability(self, house_checker, image: Image.Image, box) -> float:
        """How likely the plate is on a wall (needs nails), not on a door, board, metal or tiles."""
        score = surface_features(house_checker, surface_image(image, box)) @ self.surface_weights + self.surface_bias
        return float(1 / (1 + np.exp(-score)))

    def _predict(self, model, rgb, size=MODEL_SIDE) -> dict[str, float]:
        with self._lock:
            output = model.predict(rgb[:, :, ::-1].copy(), imgsz=size, device=self.device, verbose=False)[0]
        return {output.names[i]: float(p) for i, p in enumerate(output.probs.data.tolist())}

    def side_loose(self, plate: np.ndarray) -> tuple[float, float]:
        """"loose" probability of each side alone (left, right).

        Each strip is shown next to its own mirror image, so one bad nail is not
        averaged with a good one on the other side. A nail that has come out on one
        side (HPSBA-C164159: left 0.9993) is then clear, while nails fixed flat
        outside the printed circles stay below 0.995 (F543020: 0.93 and 0.84).
        """
        left, right = [], []
        for dx in SIDE_SHIFTS:
            moved = plate if dx == 0 else cv2.warpAffine(
                plate, np.float32([[1, 0, dx], [0, 1, 0]]), (plate.shape[1], plate.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            strip_l, strip_r = side_strips(moved)
            left.append(self._predict(self.sides_model, sides_image(strip_l, np.ascontiguousarray(strip_l[:, ::-1])))["loose"])
            right.append(self._predict(self.sides_model, sides_image(np.ascontiguousarray(strip_r[:, ::-1]), strip_r))["loose"])
        return float(np.mean(left)), float(np.mean(right))

    def side_out(self, plate: np.ndarray, side: int) -> float:
        """How likely the nail on one side (0 left, 1 right) has come out: the higher score of two
        one-side models (training/train_nail_side.py), one on the whole strip and one zoomed on the
        nail. They miss different nails: held out, 145 of 236 found together, 127 and 114 alone."""
        whole, zoomed = [], []
        for dx in SIDE_SHIFTS:
            moved = plate if dx == 0 else cv2.warpAffine(
                plate, np.float32([[1, 0, dx], [0, 1, 0]]), (plate.shape[1], plate.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            strip = side_strips(moved)[side]
            strip = np.ascontiguousarray(strip[:, ::-1]) if side else strip
            whole.append(self._predict(self.side_out_model, one_side_image(strip))["out"])
            zoomed.append(self._predict(self.side_zoom_model, zoomed_side_image(strip), ZOOM_SIDE)["out"])
        return float(max(np.mean(whole), np.mean(zoomed)))

    def check(self, plate: np.ndarray) -> tuple[dict[str, float], float]:
        """(probabilities of the side classes, probability of a nail on the barcode).

        The side classes are averaged over the plate shifted by SIDE_SHIFTS pixels: a slightly
        misplaced QR box (soft photos) moved one verdict from loose 0.97 to flat 0.95 (F543075).
        """
        views = []
        for dx in SIDE_SHIFTS:
            moved = plate if dx == 0 else cv2.warpAffine(
                plate, np.float32([[1, 0, dx], [0, 1, 0]]), (plate.shape[1], plate.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            views.append(self._predict(self.sides_model, sides_image(*side_strips(moved))))
        sides = {k: float(np.mean([v[k] for v in views])) for k in views[0]}
        return sides, self._predict(self.barcode_model, barcode_image(plate))["nail"]


def surface_image(image: Image.Image, box) -> Image.Image:
    """The photo with the plate and the stamped text greyed out: only what the plate is fixed on."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    picture = image.copy()
    draw = ImageDraw.Draw(picture)
    draw.rectangle([x1 - 0.4 * w, y1 - 0.25 * h, x1 + 2.1 * w, y2 + 0.25 * h], fill=(128, 128, 128))
    draw.rectangle([0, 0.8 * image.height, 0.55 * image.width, image.height], fill=(128, 128, 128))
    return picture


def surface_features(house_checker, picture: Image.Image) -> np.ndarray:
    """CLIP features of a surface_image: the whole picture and the mean of its four quarters."""
    w, h = picture.size
    quarters = [picture.crop((i * w // 2, j * h // 2, (i + 1) * w // 2, (j + 1) * h // 2)) for i in (0, 1) for j in (0, 1)]
    return np.concatenate([house_checker.embed(picture), np.mean([house_checker.embed(q) for q in quarters], axis=0)])
