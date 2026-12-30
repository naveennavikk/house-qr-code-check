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
# nail_outside_share: how clearly a round head must cross the plate's edge, the share of it that must be outside
# (less only touches the edge: D273275 0.19, accepted; more is chipped plaster), and how much of the surface around its
# inner curve must be plate. None of 1,159 accepted plates was found with these.
OUTSIDE_HEAD_MIN = 0.71
OUTSIDE_SHARE_MIN, OUTSIDE_SHARE_MAX = 0.2, 0.6
OUTSIDE_CURVE_MIN = 0.7
# hole_beside_left_nail: smallest open area (pixels of the straightened plate) and how sharp its outline must be
# (H546010: 116 and 41).
HOLE_AREA_MIN = 90
HOLE_EDGE_MIN = 30


def _plate_transform(rgb: np.ndarray, box, corners=None):
    tl, tr, br, bl = qr_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), box) if corners is None else corners
    right, down = ((tr - tl) + (br - bl)) / 2, ((bl - tl) + (br - tr)) / 2
    origin = (tl + tr + br + bl) / 4 - right / 2 - down / 2
    corners = [origin + u * right + v * down for u, v in ((LEFT, TOP), (RIGHT, TOP), (LEFT, BOTTOM))]
    w, h = PLATE_SIZE
    return cv2.getAffineTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [0, h]])), np.linalg.norm(right)


def plate_crop(image: Image.Image, box, corners=None) -> np.ndarray:
    """Straightened RGB crop of the whole plate with a margin (corners: the QR code's, if already known)."""
    rgb = np.asarray(image)
    transform, side = _plate_transform(rgb, box, corners)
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


def _x(u: float) -> int:
    return round((u - LEFT) / (RIGHT - LEFT) * PLATE_SIZE[0])


def _y(v: float) -> int:
    return round((v - TOP) / (BOTTOM - TOP) * PLATE_SIZE[1])


def plate_edge(plate: np.ndarray, side: int) -> int:
    """Column of the plate's left (0) or right (1) edge: the strongest change of colour along the plate's height."""
    lab = cv2.blur(cv2.cvtColor(plate, cv2.COLOR_RGB2LAB).astype(np.float32)[_y(0):_y(1)], (1, 9))
    total = np.cumsum(np.pad(lab, ((0, 0), (1, 0), (0, 0))), axis=1)
    step = 5
    columns = range(_x(1.62), _x(2.05)) if side else range(_x(-0.42), _x(-0.08))
    change = [np.median(np.linalg.norm(total[:, x] - total[:, x - step] - total[:, x + 1 + step] + total[:, x + 1], axis=1))
              for x in columns]
    return columns[int(np.argmax(change))]


def _round_head(plate: np.ndarray, columns, rows, radii) -> tuple[float, int, int, int]:
    """The clearest round nail head with its centre in these columns and rows: (score, x, y, radius). The score
    (0 to 1) is the share of a circle that size along which the brightness changes straight outwards."""
    gray = cv2.GaussianBlur(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8
    strength = np.hypot(gx, gy) + 2.0
    gx, gy = gx / strength, gy / strength
    width, height = PLATE_SIZE
    center_x, center_y = np.meshgrid(columns, rows)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    best = (0.0, 0, 0, 0)
    for radius in radii:
        x = np.clip((center_x[..., None] + radius * cos).round().astype(int), 0, width - 1)
        y = np.clip((center_y[..., None] + radius * sin).round().astype(int), 0, height - 1)
        outwards = gx[y, x] * cos + gy[y, x] * sin
        score = np.maximum(np.clip(outwards, 0, 1).mean(-1), np.clip(-outwards, 0, 1).mean(-1))
        k = np.unravel_index(score.argmax(), score.shape)
        if score[k] > best[0]:
            best = (float(score[k]), int(center_x[k]), int(center_y[k]), radius)
    return best


def nail_beside_plate(plate: np.ndarray, side: int) -> float:
    """How clearly a round nail head is in the wall beside the plate, level with the plate's nails (0 to 1)."""
    edge, width = plate_edge(plate, side), PLATE_SIZE[0]
    left, right = (edge + 12, min(width - 12, edge + 75)) if side else (max(12, edge - 75), edge - 12)
    if right <= left:
        return 0.0
    return _round_head(plate, np.arange(left, right, 2), np.arange(_y(0.3), _y(0.75), 2), range(9, 14))[0]


def second_left_nail(plate: np.ndarray) -> float:
    """How clearly another nail holds the plate on the left, above or below its printed circle (0 to 1).
    Only the left strip is blank; on the right the printed text looks round too."""
    rows = np.concatenate([np.arange(_y(0), _y(0.36)), np.arange(_y(0.68), _y(1.0))])
    return _round_head(plate, np.arange(_x(-0.2), _x(-0.02)), rows, range(10, 14))[0]


def hole_beside_left_nail(plate: np.ndarray) -> bool:
    """An open hole or tear in the blank strip left of the code, touching the nail there (H546010).

    It is the part of the strip that is not plate-coloured and not the nail's head. A shadow of the nail looks
    the same but has a soft outline (HOLE_EDGE_MIN); the caller also asks the inspector.
    """
    lab = cv2.cvtColor(plate, cv2.COLOR_RGB2LAB).astype(np.float32)
    column, slope = _slanted_edge(lab, 0)
    _, cx, cy, r = _round_head(plate, np.arange(_x(-0.24), _x(0)), np.arange(_y(0.2), _y(0.8)), range(9, 15))
    y, x = np.mgrid[0:PLATE_SIZE[1], 0:PLATE_SIZE[0]]
    strip = (x > column + (y - _y(0.5)) * slope + 5) & (x < _x(-0.03)) & (y > _y(0.1)) & (y < _y(0.9))
    if strip.sum() <= 50:
        return False
    difference = np.linalg.norm((lab - np.median(lab[strip], axis=0)) * (0.6, 1.5, 1.5), axis=2)
    odd = cv2.morphologyEx(((difference > 28) & strip).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    distance = np.hypot(x - cx, y - cy)
    odd[distance < r + 2] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(odd)
    touching = [i for i in range(1, count) if distance[labels == i].min() < r + 8]
    if not touching:
        return False
    largest = max(touching, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < HOLE_AREA_MIN:
        return False
    hole = (labels == largest).astype(np.uint8)
    outline = (cv2.dilate(hole, np.ones((3, 3))) > cv2.erode(hole, np.ones((3, 3)))) & (distance > r + 4)
    gray = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) / 8
    return bool(outline.any()) and float(np.percentile(edges[outline], 70)) >= HOLE_EDGE_MIN


def _slanted_edge(lab: np.ndarray, side: int) -> tuple[int, float]:
    """The plate's left (0) or right (1) edge as a line: (column at half the code's height, columns per row).
    Unlike plate_edge it follows a tilted plate and needs the colour to change along nearly the whole height,
    which the ends of the printed lines do not."""
    step, width = 5, PLATE_SIZE[0]
    rows = np.arange(_y(-0.05), _y(1.05), 3)
    total = np.cumsum(np.pad(cv2.blur(lab, (1, 5))[rows], ((0, 0), (1, 0), (0, 0))), axis=1)
    x = np.arange(step, width - step - 1)
    change = np.zeros((len(rows), width), np.float32)
    change[:, x] = np.linalg.norm(total[:, x] - total[:, x - step] - total[:, x + 1 + step] + total[:, x + 1], axis=2)
    columns = np.arange(_x(1.73), _x(2.15)) if side else np.arange(_x(-0.45), _x(-0.08))
    best = (-1.0, 0, 0.0)
    for slope in np.linspace(-0.16, 0.16, 17):
        at = np.clip((columns[None] + ((rows - _y(0.5)) * slope)[:, None]).round().astype(int), 0, width - 1)
        values = np.sort(change[np.arange(len(rows))[:, None], at], axis=0)[int(0.3 * len(rows))]
        k = int(values.argmax())
        if values[k] > best[0]:
            best = (float(values[k]), int(columns[k]), float(slope))
    return best[1], best[2]


def nail_outside_share(plate: np.ndarray, side: int) -> float:
    """Share (0 to 1) of the width of a nail's head that is outside the plate's left (0) or right (1) edge;
    0 if no nail head clearly lies across the edge (H541827: 0.22).

    A round head is searched across the edge. Chipped plaster and dirt beside the plate can look round too, so
    the head must have the same colour on both sides of the edge, and the plate must show around its inner curve.
    """
    def at(values, x, y):
        return cv2.remap(values, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    width, height = PLATE_SIZE
    gray = cv2.GaussianBlur(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY), (0, 0), 1.2).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(gray, cv2.CV_32F, 0, 1) / 8
    strength = np.hypot(gx, gy) + 2.0
    gx, gy = gx / strength, gy / strength
    lab = cv2.cvtColor(plate, cv2.COLOR_RGB2LAB).astype(np.float32)
    column, slope = _slanted_edge(lab, side)
    outwards = 1 if side else -1
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)

    def beyond(x, y):
        return (x - column - (y - _y(0.5)) * slope) * outwards

    def score(circles):
        cx, cy, r = circles.T[..., None]
        x, y = cx + r * cos, cy + r * sin
        change = at(gx, x, y) * cos + at(gy, x, y) * sin
        # The head is darker than the plate, but may be darker or lighter than the wall.
        return np.where(beyond(x, y) > 0, np.abs(change), np.clip(change, 0, 1)).mean(axis=1)

    def grid(*axes):
        return np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3).astype(float)

    circles = grid(np.arange(max(14, column - 20), min(width - 14, column + 21), 2),
                   np.arange(_y(0.25), _y(0.75), 2), np.arange(9, 16))
    share = 0.5 + beyond(circles[:, 0], circles[:, 1]) / (2 * circles[:, 2])
    circles = circles[(share > 0.05) & (share < 0.7)]
    if not len(circles):
        return 0.0
    half = np.arange(-2, 2.1, 0.5)
    circles = circles[score(circles).argmax()] + grid(half, half, np.arange(-1, 1.1, 0.5))
    scores = score(circles)
    if scores.max() < OUTSIDE_HEAD_MIN:
        return 0.0
    cx, cy, r = circles[scores.argmax()]

    # The edge just above and below the nail, more exactly.
    rows = np.array([y for y in range(max(0, int(cy) - 55), min(height, int(cy) + 56)) if abs(y - cy) > r + 5])
    offsets = np.arange(-9, 9.01, 0.5)
    around = at(lab, (column + (rows - _y(0.5)) * slope)[:, None] + offsets[None], np.repeat(rows[:, None], len(offsets), 1))
    change = np.median(np.linalg.norm(np.diff(cv2.blur(around, (5, 1)), axis=1), axis=2), axis=0)
    change = np.where(change > 0.5 * change.max(), change, 0)
    edge = column + (cy - _y(0.5)) * slope + float((change * (offsets[:-1] + 0.25)).sum() / max(change.sum(), 1e-6))
    share = ((cx - edge) * outwards + r) / (2 * r)
    if not OUTSIDE_SHARE_MIN <= share <= OUTSIDE_SHARE_MAX:
        return 0.0

    y, x = np.mgrid[0:height, 0:width]
    distance = np.hypot(x - cx, y - cy)
    out = (x - edge - (y - cy) * slope) * outwards
    outer, inner = lab[(distance < r - 1.5) & (out > 1)], lab[(distance < r - 1.5) & (out < -1.5)]
    if len(outer) < 4 or len(inner) < 4:
        return 0.0
    plate_colour = np.median(lab[_y(0.5):_y(1), _x(1.08):_x(1.7)].reshape(-1, 3), axis=0)
    outer, inner = np.median(outer, axis=0), np.median(inner, axis=0)
    if np.linalg.norm(outer - inner) > 20 or np.linalg.norm(inner - plate_colour) < 20:
        return 0.0
    curve = (distance > r + 2) & (distance < r + 10) & (out < -2) & (out > 1 - 2 * r * (1 - share))
    for part in (curve & (y < cy), curve & (y > cy)):
        if not part.any() or np.mean(np.linalg.norm(lab[part] - plate_colour, axis=1) < 35) < OUTSIDE_CURVE_MIN:
            return 0.0
    return float(share)


def cover_beside_plate(plate: np.ndarray, side: int) -> np.ndarray:
    """The plate with the wall on one side painted in its own middle colour, so that only the plate's nails count."""
    edge = plate_edge(plate, side)
    columns = slice(edge + 5, None) if side else slice(0, max(0, edge - 5))
    covered = plate.copy()
    if covered[:, columns].size:
        covered[_y(0.05):_y(0.95), columns] = np.median(plate[:, columns].reshape(-1, 3), axis=0)
    return covered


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
        """How likely the nail on one side (0 left, 1 right) has come out: the higher of side_out_scores."""
        return max(self.side_out_scores(plate, side))

    def side_out_scores(self, plate: np.ndarray, side: int) -> tuple[float, float]:
        """The scores of the two one-side models (training/train_nail_side.py), one on the whole strip and
        one zoomed on the nail. They miss different nails: held out, 162 of 236 found together, 127 and 144 alone."""
        whole, zoomed = [], []
        for dx in SIDE_SHIFTS:
            moved = plate if dx == 0 else cv2.warpAffine(
                plate, np.float32([[1, 0, dx], [0, 1, 0]]), (plate.shape[1], plate.shape[0]), borderMode=cv2.BORDER_REPLICATE)
            strip = side_strips(moved)[side]
            strip = np.ascontiguousarray(strip[:, ::-1]) if side else strip
            whole.append(self._predict(self.side_out_model, one_side_image(strip))["out"])
            zoomed.append(self._predict(self.side_zoom_model, zoomed_side_image(strip), ZOOM_SIDE)["out"])
        return float(np.mean(whole)), float(np.mean(zoomed))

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
