"""Checks the house ID printed on the QR plate ("HPSBA-C3259"), on the QR plate photo.

Two questions are answered on a straightened crop of the printed line, placed
relative to the plate's QR code:

* scratched: are digits scratched, rubbed off, painted over or covered?
  (small classifier, models/plate_id.pt, training/train_plate_id.py)
* readable: can OCR read the number? (it is compared with the known house ID)
"""

import difflib
import re
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent / "models" / "plate_id.pt"
# The printed line in units of the QR code's side, measured from its top-left corner.
STRIP_LEFT, STRIP_RIGHT, STRIP_TOP, STRIP_BOTTOM = 0.98, 1.82, 0.42, 0.84
STRIP_SIZE = (448, 224)  # width, height of the straightened crop
PLATE_MIN_CONF = 0.5
MODEL_SIDE = 320


def _plausible(box, width, height):
    w, h = box[2] - box[0], box[3] - box[1]
    inside = box[0] >= -2 and box[1] >= -2 and box[2] <= width + 2 and box[3] <= height + 2
    return inside and w >= 24 and h > 0 and 0.7 <= w / h <= 1.4 and w <= 0.75 * width


def _quad_error(quad, side) -> float:
    """How far the outline TL, TR, BR, BL is from a parallelogram with equal sides, per code side."""
    tl, tr, br, bl = quad
    lengths = [np.linalg.norm(v) for v in (tr - tl, br - tr, bl - br, tl - bl)]
    return max(np.linalg.norm(tl + br - tr - bl) / side, (max(lengths) - min(lengths)) / side)


# A plate photographed at an angle has an irregular outline (I872316: 0.13). Up to SLANTED_MAX_ERROR it is
# trusted (qr_corners with slanted=True) when at least SLANTED_MIN_AGREE searches, of both detectors, find the same four corners.
SLANTED_MAX_ERROR = 0.2
SLANTED_MIN_AGREE = 6
SLANTED_TOLERANCE = 0.025  # largest distance between the same corner, per code side


def _agreed_quad(classic: list, aruco: list, side: float):
    """The outline that most searches agree on (their median), or None."""
    quads = np.float32(classic + aruco).reshape(-1, 4, 2)
    best = None
    for quad in quads:
        near = np.linalg.norm(quads - quad, axis=2).max(axis=1) <= SLANTED_TOLERANCE * side
        if near[:len(classic)].any() and near[len(classic):].any() and near.sum() >= SLANTED_MIN_AGREE:
            if best is None or near.sum() > best.sum():
                best = near
    if best is None:
        return None
    quad = np.median(quads[best], axis=0)
    return quad if _quad_error(quad, side) <= SLANTED_MAX_ERROR else None


def _aruco_quads(gray: np.ndarray, scales) -> list:
    """Outlines (TL, TR, BR, BL) found by OpenCV's ArUco-based QR detector, one per scale.

    It places codes that the classic detector misses or outlines with a corner off the
    code, e.g. on the nailed plates F542903 and F542341.
    """
    quads = []
    for scale in scales:
        scaled = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale)
        try:
            found, points = cv2.QRCodeDetectorAruco().detect(scaled)
        except cv2.error:
            continue
        if found and points is not None:
            quad = points.reshape(4, 2) / scale
            quads.append(np.roll(quad, -int(np.argmin(quad.sum(axis=1))), axis=0))
    return quads


def qr_box(matcher, image: Image.Image):
    """The plate's QR box on the QR plate photo, or None."""
    boxes = [b for b in matcher._find_qr_boxes(np.asarray(image)) if _plausible(b, *image.size)]
    plates = [b for _, b in matcher.find_plates(image, PLATE_MIN_CONF)]
    if plates:
        # Wall texture can look like a code: keep the one on the plate.
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] and x2 - x1 <= 1.1 * (p[2] - p[0]) for p in plates):
                return [int(v) for v in (x1, y1, x2, y2)]
        located = matcher._locate_reference_qr(image)
        if located:
            return located
    elif boxes:
        return [int(v) for v in boxes[0]]
    # The classic detector can miss a large, sharp code (F542903).
    for quad in _aruco_quads(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY), (1.0, 0.6, 1.5)):
        box = [int(v) for v in np.concatenate([np.floor(quad.min(axis=0)), np.ceil(quad.max(axis=0))])]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if (_plausible(box, *image.size) and _quad_error(quad, max(box[2] - box[0], box[3] - box[1])) < 0.06
                and (not plates or any(p[0] <= cx <= p[2] and p[1] <= cy <= p[3] for p in plates))):
            return box
    return None


def qr_corners(gray: np.ndarray, box, slanted: bool = False) -> np.ndarray | None:
    """Corners TL, TR, BR, BL of the code in the box (the box itself if not located well).

    OpenCV often puts one corner inside the code, so several scales are tried and
    the most regular outline is kept.

    slanted: return only the corners of a plate photographed at an angle, whose outline is
    not regular (see SLANTED_MAX_ERROR), or None.
    """
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1)
    best, best_error = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), 0.12
    classic, aruco = [], []  # every outline that fits the box
    for pad_fraction in (0.15, 0.4):
        pad = int(pad_fraction * side) + 2
        left, top = max(0, x1 - pad), max(0, y1 - pad)
        crop = gray[top:y2 + pad, left:x2 + pad]
        for scale in (1.0, 1.5, 2.0, 0.6):
            try:
                found, points = cv2.QRCodeDetector().detect(cv2.resize(crop, None, fx=scale, fy=scale))
            except cv2.error:
                continue
            if not found:
                continue
            quad = points.reshape(4, 2) / scale + (left, top)
            # Start at the corner nearest to the image's top-left, whatever the symbol's own order.
            quad = np.roll(quad, -int(np.argmin(quad.sum(axis=1))), axis=0)
            # Wall texture can be mistaken for the code: the outline must fit the box.
            outline = np.concatenate([quad.min(axis=0), quad.max(axis=0)])
            if np.abs(outline - (x1, y1, x2, y2)).max() > 0.15 * side:
                continue
            classic.append(quad)
            error = _quad_error(quad, side)
            if error < best_error:
                best, best_error = quad.astype(np.float32), error
        if best_error < 0.06:
            break
    if best_error >= 0.12:
        # No regular outline: the box itself may reach off the code (F542341: 50 px into the
        # printed text). The ArUco-based detector's outline is kept if it is regular, lies
        # within the box and is not much smaller than it.
        pad = int(0.4 * side) + 2
        left, top = max(0, x1 - pad), max(0, y1 - pad)
        for quad in _aruco_quads(gray[top:y2 + pad, left:x2 + pad], (1.0, 1.5, 2.0, 0.6)):
            quad = quad + (left, top)
            low, high = quad.min(axis=0), quad.max(axis=0)
            if (low < np.array([x1, y1]) - 0.15 * side).any() or (high > np.array([x2, y2]) + 0.15 * side).any():
                continue
            if (high - low).max() < 0.6 * side:
                continue
            aruco.append(quad)
            error = _quad_error(quad, side)
            if error < best_error:
                best, best_error = quad.astype(np.float32), error
    if slanted:
        agreed = _agreed_quad(classic, aruco, side) if best_error >= 0.12 else None
        return None if agreed is None else agreed.astype(np.float32)
    return best


def id_strip(image: Image.Image, box) -> np.ndarray:
    """Straightened RGB crop of the printed house ID."""
    rgb = np.asarray(image)
    tl, tr, br, bl = qr_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), box)
    right, down = ((tr - tl) + (br - bl)) / 2, ((bl - tl) + (br - tr)) / 2
    origin = (tl + tr + br + bl) / 4 - right / 2 - down / 2
    corners = [origin + u * right + v * down for u, v in
               ((STRIP_LEFT, STRIP_TOP), (STRIP_RIGHT, STRIP_TOP), (STRIP_LEFT, STRIP_BOTTOM))]
    w, h = STRIP_SIZE
    transform = cv2.getAffineTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [0, h]]))
    return cv2.warpAffine(rgb, transform, STRIP_SIZE, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def wide_crop(image: Image.Image, box) -> np.ndarray:
    """The printed half of the plate with a margin, enlarged: for a second reading attempt."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image.crop((int(x1 + 0.8 * w), max(0, int(y1 - 0.3 * h)),
                       min(image.width, int(x2 + 1.2 * w)), min(image.height, int(y2 + 0.5 * h))))
    scale = 640 / max(1, crop.width)
    return np.asarray(crop.resize((640, max(1, round(crop.height * scale))), Image.BICUBIC))


def read_number(engine, crop: np.ndarray, number: str) -> float:
    """How much of the house number OCR reads on the crop: 1 = all of it, 0 = nothing."""
    best = 0.0
    for scale in (1.0, 1.8):
        lines, _ = engine(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)[:, :, ::-1])
        for _box, text, _conf in lines or []:
            digits = re.sub(r"\D", "", text[-len(number) - 1:])
            # The series letter may be read as a digit ("I296117" -> "1296117").
            found = 1.0 if digits.endswith(number) else difflib.SequenceMatcher(None, digits, number).ratio()
            best = max(best, found)
        if best == 1.0:
            break
    return best


def prefix_is_read(engine, crop: np.ndarray) -> bool:
    """OCR reads the letters "HPSBA" before the house number without a mistake: the print is clear."""
    for scale in (1.0, 1.8):
        lines, _ = engine(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)[:, :, ::-1])
        if any("HPSBA" in re.sub(r"[^A-Z0-9]", "", text.upper()) for _box, text, _conf in lines or []):
            return True
    return False


class ScratchedIdChecker:
    def __init__(self, model_path=MODEL_PATH, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.device = device
        self._lock = threading.Lock()

    def probabilities(self, strip: np.ndarray) -> dict[str, float]:
        """{"scratched", "clear", "other"}; "other" means the crop does not show the number."""
        square = cv2.resize(strip[:, :, ::-1], (MODEL_SIDE, MODEL_SIDE), interpolation=cv2.INTER_AREA)
        with self._lock:
            output = self.model.predict(square, imgsz=MODEL_SIDE, device=self.device, verbose=False)[0]
        return {output.names[i]: float(p) for i, p in enumerate(output.probs.data.tolist())}
