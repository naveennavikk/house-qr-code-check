"""Gap-between-plate-and-wall check on the reference (plate close-up) photo.

A plate that does not sit flat on the wall casts a shadow along its lower or side edge, is
bent, or bridges a step, groove, brick joint or pillar edge. The plate is straightened from
its QR code (as in nail_check.py) and cropped square with a margin of wall on every side,
so the edges and their shadows are visible. models/gap_check.pt (an image classifier
trained by training/train_gap_check.py) gives the probability of a gap.
"""

import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from plate_id import qr_corners

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gap_check.pt"
# Square crop in units of the QR code's side, from its top-left corner (the plate spans
# about -0.27..1.95 across and -0.3..1.3 down).
LEFT, RIGHT, TOP, BOTTOM = -0.6, 2.3, -0.95, 1.95
CROP_SIDE = 384
MODEL_SIDE = 320


def gap_crop(image: Image.Image, box) -> np.ndarray:
    """Straightened square RGB crop of the plate with the wall around it."""
    rgb = np.asarray(image.convert("RGB"))
    tl, tr, br, bl = qr_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), box)
    right, down = ((tr - tl) + (br - bl)) / 2, ((bl - tl) + (br - tr)) / 2
    origin = (tl + tr + br + bl) / 4 - right / 2 - down / 2
    corners = [origin + u * right + v * down for u, v in ((LEFT, TOP), (RIGHT, TOP), (LEFT, BOTTOM))]
    transform = cv2.getAffineTransform(np.float32(corners), np.float32([[0, 0], [CROP_SIDE, 0], [0, CROP_SIDE]]))
    flags = cv2.INTER_AREA if np.linalg.norm(right) * (RIGHT - LEFT) > CROP_SIDE else cv2.INTER_CUBIC
    return cv2.warpAffine(rgb, transform, (CROP_SIDE, CROP_SIDE), flags=flags, borderMode=cv2.BORDER_REPLICATE)


# plate_bend: columns along the plate (in code sides from the code's left edge) and where the edges lie.
_U = np.linspace(-0.12, 1.70, 61)
_T = (_U - _U.mean()) / (_U[-1] - _U.mean())
_UNIT = CROP_SIDE / (RIGHT - LEFT)
_COLUMNS = np.round((_U - LEFT) * _UNIT).astype(int)


def _edge_bend(gradient: np.ndarray, top: float, bottom: float) -> tuple[float, float]:
    """(bend, share of the edge found) of the smooth curve that best follows an edge between two heights."""
    first, last = int((top - TOP) * _UNIT), int((bottom - TOP) * _UNIT)
    columns = gradient[:, _COLUMNS]
    columns = columns / (np.percentile(columns[first:last], 90) + 1e-3)
    # The capped part finds the edge along its whole length; along a strong edge many curves reach
    # the cap, and the small uncapped part then picks the one on the middle of the edge.
    capped, ridge = (cv2.resize(m, (m.shape[1], m.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
                     for m in (np.minimum(columns, 1.0), np.minimum(columns / (columns[first:last].max(0) + 1e-3), 1.0)))
    heights, index = np.arange(first, last + 0.01, 0.5)[:, None], np.arange(len(_U))
    best, bend, found = -1.0, 0.0, 0.0
    for curve in np.arange(-8, 8.01, 0.5):
        for tilt in np.arange(-14, 14.01, 1.0):
            y = heights + tilt * _T + curve * (_T ** 2 - 1 / 3)
            rows = np.clip(np.round(2 * y + 0.5).astype(int), 0, len(capped) - 1)
            share = capped[rows, index].mean(1)
            score = share + 0.3 * ridge[rows, index].mean(1)
            i = int(score.argmax())
            if score[i] > best:
                best, bend, found = float(score[i]), float(curve / _UNIT), float(share[i])
    return bend, found


def plate_bend(image: Image.Image, box) -> tuple[float, float, float]:
    """(bend of the top edge, of the bottom edge, share of the weaker edge found).

    A flat plate has straight edges from any angle; on a bent plate both edges curve the same
    way. The bend is in QR code sides, positive when the middle is higher than the ends.
    """
    crop = cv2.GaussianBlur(gap_crop(image, box)[:, :, ::-1], (0, 0), 1.0).astype(np.float32)
    gradient = np.abs(np.stack([cv2.Sobel(crop[..., i], cv2.CV_32F, 0, 1) for i in range(3)])).max(0)
    (upper, a), (lower, b) = _edge_bend(gradient, -0.3, 0.0), _edge_bend(gradient, 1.02, 1.3)
    return upper, lower, min(a, b)


_SLICES = 5  # each strip of wall is read in this many slices; the groove must show in all but one


def groove_score(crop: np.ndarray) -> tuple[float, float]:
    """(score, width) of the clearest groove running down behind the plate of an RGB gap_crop.

    A groove is a band of wall, darker than the wall on both sides of it, at the same place above
    and below the plate. The score is its contrast divided by the roughness of the wall, and the width is
    in QR code sides. A straight shadow across the wall and the plate can look the same.
    """
    light = cv2.cvtColor(cv2.GaussianBlur(crop, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0]
    first, last, flank = int((-0.27 - LEFT) * _UNIT), int((1.95 - LEFT) * _UNIT), int(0.13 * _UNIT)
    sums = []
    for top, bottom in ((-0.9, -0.38), (1.4, 1.9)):
        strip = light[int((top - TOP) * _UNIT):int((bottom - TOP) * _UNIT)]
        rows = len(strip) // _SLICES
        profile = np.stack([np.median(strip[i * rows:(i + 1) * rows], 0) for i in range(_SLICES)])
        sums.append([np.pad(np.cumsum(m, 1), ((0, 0), (1, 0))) for m in (profile, profile ** 2)])
    best, width = -9.0, 1
    for w in range(int(0.12 * _UNIT), int(0.65 * _UNIT), 2):
        x = np.arange(first + flank, last - w - flank)
        darker, rough = [], []
        for total, squares in sums:
            parts = []
            for a, b in ((x + 2, x + w - 2), (x - flank, x - 2), (x + w + 2, x + w + flank)):
                mean = (total[:, b] - total[:, a]) / (b - a)
                parts.append((mean, np.sqrt(np.maximum(0, (squares[:, b] - squares[:, a]) / (b - a) - mean ** 2))))
            (inside, s0), (before, s1), (after, s2) = parts
            darker.append(np.sort(np.minimum(before, after) - inside, 0)[1])
            rough.append(np.median((s0 + s1 + s2) / 3, 0))
        for shift in range(-6, 7):  # the groove may lean a little
            i = np.arange(max(0, shift), len(x) + min(0, shift))
            both = np.minimum(darker[0][i], darker[1][i - shift])
            score = both / (np.maximum(rough[0][i], rough[1][i - shift]) + 1.0)
            j = int(score.argmax())
            if score[j] > best:
                best, width = float(score[j]), w
    return best, width / _UNIT


class GapChecker:
    def __init__(self, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(MODEL_PATH))
        self.device = device
        self.lock = threading.Lock()

    def probability(self, reference: Image.Image, box) -> float:
        """Probability that the plate stands off the wall; box is the QR box (api.qr_box)."""
        crop = gap_crop(reference, box)
        with self.lock:
            result = self.model.predict(crop[:, :, ::-1], imgsz=MODEL_SIDE, device=self.device, verbose=False)[0]
        names = result.names
        return float(result.probs.data[[k for k, v in names.items() if v == "gap"][0]])


class WallCrackChecker:
    """Does a crack in the wall run behind the plate? (models/wall_crack.pt, training/train_wall_crack.py)"""

    def __init__(self, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(MODEL_PATH.with_name("wall_crack.pt")))
        self.device = device
        self.lock = threading.Lock()

    def probability(self, reference: Image.Image, box) -> float:
        with self.lock:
            result = self.model.predict(gap_crop(reference, box)[:, :, ::-1], imgsz=MODEL_SIDE, device=self.device, verbose=False)[0]
        return float(result.probs.data[[k for k, v in result.names.items() if v == "crack"][0]])
