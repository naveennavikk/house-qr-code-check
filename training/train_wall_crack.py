"""Train the cracked-wall check (models/wall_crack.pt, used by gap_check.py): does a crack in the wall run behind the plate?

Few real photos exist (CRACKED below, varied and repeated), so most of the "crack" class is artificial: jagged dark lines
drawn from the border of a straightened plate crop (gap_check.gap_crop) to a point behind the plate, and mostly
out again on another side. Negatives: the same crops unchanged, and crops with things that are no reason to move the
plate: hairline cracks, straight seams, drawn lines, and cracks that do not reach the plate.

    python training/train_gap_check.py crops             # once: the crops (rows.json)
    python training/train_wall_crack.py sheet            # a picture of artificial cracks
    python training/train_wall_crack.py 0 | 1            # train on one half of the houses, score the other and REAL
    python training/train_wall_crack.py report
    python training/train_wall_crack.py final            # all crops and REAL -> models/wall_crack.pt
Run on the GPU with the API server stopped; 0, 1 and final can run together (about 5 minutes).
"""

import json
import os
import pickle
import random
import shutil
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
os.chdir(ROOT)
D = ROOT / "training" / "data" / "wall_crack"
SIDE, UNIT = 384, 384 / 2.9
PLATE = (0.33 * UNIT, 0.88 * UNIT, 2.55 * UNIT, 2.02 * UNIT)  # x1, y1, x2, y2 of the plate in a crop
REAL = D / "real"  # crops of real cracked walls, <house>.png
# Real cracks at the plate, found by eye (H*, K*: "Wall is crack" folder; most other plates there show no crack).
CRACKED = "H2170 H33670 H7582 H8073 H8588 C257167 K32164 K3469 E153705 I296634 C3524 D277520 B26103 C3406 A459425 K137655 H139505".split()
# Unclear (thin or partly hidden cracks, broken plaster): in neither class.
UNCLEAR = "I296696 C2936 K3990 D278327 I800134 K267168 A256356 I302508 K175285 K182123 A491537 A502401 G141327 D277710 C2947 C2944 A232416".split()


def outside(x, y, margin=0.0):
    return x < PLATE[0] - margin or x > PLATE[2] + margin or y < PLATE[1] - margin or y > PLATE[3] + margin


def border_point(rng, side):
    t = rng.uniform(0.1, 0.9) * SIDE
    return np.array([(-5, t), (SIDE + 5, t), (t, -5), (t, SIDE + 5)][side], float)


def jagged(rng, a, b, rough):
    """Points from a to b by midpoint displacement: large bends with smaller ones on them."""
    pts = [a, b]
    size = rough * np.linalg.norm(b - a)
    while len(pts) < 65:
        out = [pts[0]]
        for p, q in zip(pts, pts[1:]):
            d = q - p
            normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
            out += [(p + q) / 2 + normal * rng.normal(0, size), q]
        pts, size = out, size * 0.55
    return np.array(pts)


def paint(img, lines, rng, colour, alpha, halo=False):
    """Draw lines of (points, widths) on the wall only, softened like the photo."""
    mask = np.zeros((SIDE * 4, SIDE * 4), np.uint8)
    for pts, widths in lines:
        for p, q, w in zip(pts, pts[1:], widths):
            cv2.line(mask, tuple(int(v * 4) for v in p), tuple(int(v * 4) for v in q), 255, max(1, int(w * 4)), cv2.LINE_AA)
    mask = cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x1, y1, x2, y2 = (int(v) for v in PLATE)
    mask[y1:y2, x1:x2] = 0
    out = img.astype(np.float32)
    # Uneven depth and colour, like broken plaster, instead of one flat tone.
    uneven = cv2.resize(rng.random((48, 48)).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), 0.8)
    if halo:  # broken plaster beside the crack: a paler, uneven band
        band = cv2.GaussianBlur(cv2.dilate(mask, np.ones((int(rng.integers(9, 23)),) * 2)), (0, 0), 3)
        band *= cv2.resize(rng.random((24, 24)).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC).clip(0, 1) * rng.uniform(0.3, 0.8)
        band[y1:y2, x1:x2] = 0
        out = out * (1 - band[..., None]) + band[..., None] * (out.mean((0, 1)) * 0.3 + 150)
    m = cv2.GaussianBlur(mask, (0, 0), rng.uniform(0.5, 1.2))[..., None] * alpha
    m[y1:y2, x1:x2] = 0
    return np.clip(out * (1 - m) + m * (np.asarray(colour, np.float32) * (0.5 + uneven[..., None]) + out * 0.15 * uneven[..., None] + 8 * fine[..., None]), 0, 255).astype(np.uint8)


def crack_widths(rng, n, width):
    t = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 9), rng.uniform(0.45, 1.5, 9))
    return width * t


def crack(img, rng, kind="crack"):
    """An artificial crack behind the plate ("crack"), a "hairline" one, or one "away" from the plate."""
    dark = img.reshape(-1, 3).mean(0) * rng.uniform(0.08, 0.4)
    width = rng.uniform(0.8, 1.4) if kind == "hairline" else rng.uniform(3.0, 9.0)
    lines = []
    if kind == "away":
        side = int(rng.integers(0, 4))
        y = rng.uniform(0.05, 0.2) * SIDE if side % 2 else rng.uniform(0.8, 0.95) * SIDE
        pts = jagged(rng, np.array([-5, y]), np.array([SIDE + 5, y + rng.uniform(-20, 20)]), 0.02)
        lines.append((pts, crack_widths(rng, len(pts), width)))
    else:
        sides = rng.permutation(4)[: 2 if rng.random() < 0.85 else 1]
        if len(sides) == 2 and rng.random() < 0.5:  # often straight across: left-right or top-bottom
            sides = [0, 1] if rng.random() < 0.5 else [2, 3]
        behind = np.array([rng.uniform(PLATE[0] + 15, PLATE[2] - 15), rng.uniform(PLATE[1] + 15, PLATE[3] - 15)])
        for s in sides:
            start = border_point(rng, s)
            if s < 2:  # the crop's left and right margins are narrow: keep the crack at the plate's height
                start[1] = np.clip(behind[1] + rng.normal(0, 45), PLATE[1] - 40, PLATE[3] + 40)
            pts = jagged(rng, start, behind, rng.uniform(0.03, 0.1))
            lines.append((pts, crack_widths(rng, len(pts), width)))
            if rng.random() < 0.35:  # a thinner branch
                i = int(rng.integers(5, len(pts) // 2))
                end = pts[i] + rng.normal(0, 70, 2)
                b = jagged(rng, pts[i], end, 0.08)
                lines.append((b, crack_widths(rng, len(b), width * 0.4)))
    return paint(img, lines, rng, dark, rng.uniform(0.7, 1.0), halo=kind != "hairline" and rng.random() < 0.4)


def seam(img, rng):
    """Straight lines (door seams, tile joints, cables) or smooth coloured strokes: not cracks."""
    lines = []
    if rng.random() < 0.6:
        vertical = rng.random() < 0.7
        for _ in range(int(rng.integers(1, 4))):
            t, lean = rng.uniform(0.02, 0.98) * SIDE, rng.normal(0, 12)
            a, b = (np.array([t, -5]), np.array([t + lean, SIDE + 5])) if vertical else (np.array([-5, t]), np.array([SIDE + 5, t + lean]))
            lines.append((np.linspace(a, b, 20), np.full(20, rng.uniform(1.5, 8))))
        colour = img.reshape(-1, 3).mean(0) * rng.uniform(0.1, 0.5)
    else:
        t = np.linspace(0, 1, 60)[:, None]
        p = rng.uniform(-20, SIDE + 20, (4, 2))
        pts = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3]
        lines.append((pts, np.full(60, rng.uniform(3, 10))))
        colour = rng.uniform(0, 200, 3)
    return paint(img, lines, rng, colour, rng.uniform(0.7, 1.0))


def make(job):
    src, kind, out, seed = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    img = cv2.imread(src)
    if kind in ("crack", "hairline", "away"):
        img = crack(img, rng, kind)
    elif kind == "seam":
        img = seam(img, rng)
    elif kind == "varied":  # a real crack: other colours, light, size and angle every time
        m = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), rng.uniform(-6, 6), rng.uniform(0.9, 1.15))
        m[:, 2] += rng.uniform(-10, 10, 2)
        img = cv2.warpAffine(img, m, (SIDE, SIDE), borderMode=cv2.BORDER_REPLICATE)
        img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25, 3) * rng.uniform(0.7, 1.2) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.6))
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 97))])


def load():
    """Plates without a crack."""
    return [r for r in json.load(open(ROOT / "training/data/gap_check/rows.json")) if r[1] not in CRACKED + UNCLEAR]


def fold(row):
    return zlib.crc32(row[1].encode()) % 2


def run(k):
    rows = load()
    use = [r for r in rows if k == "final" or fold(r) != int(k)]
    data = D / f"set_{k}"
    shutil.rmtree(data, ignore_errors=True)
    rng, jobs = random.Random(7), []

    def add(split, label, src, kind):
        d = data / split / label
        d.mkdir(parents=True, exist_ok=True)
        jobs.append((src, kind, str(d / f"{len(jobs)}.jpg"), len(jobs)))

    for r in use:
        add("train", "no", r[2], "real")
    for kind, n, label in (("crack", 2200, "crack"), ("hairline", 500, "no"), ("seam", 700, "no"), ("away", 300, "no")):
        for _ in range(n):
            add("train", label, rng.choice(use)[2], kind)
    for i, h in enumerate(CRACKED):
        if k == "final" or i % 2 != int(k):
            for _ in range(100):
                add("train", "crack", str(REAL / f"{h}.png"), "varied")
    for _ in range(30):
        add("val", "crack", rng.choice(use)[2], "crack")
        add("val", "no", rng.choice(use)[2], "real")
    with ProcessPoolExecutor(5) as e:
        list(e.map(make, jobs, chunksize=32))
    from ultralytics import YOLO

    YOLO("yolo11s-cls.pt").train(data=str(data), epochs=6, imgsz=320, batch=64, device=0, workers=4, project=str(ROOT / "training/runs/wall_crack"),
                                 name=str(k), exist_ok=True, plots=False, amp=False, seed=42, fliplr=0.5, flipud=0.0, degrees=4, scale=0.12,
                                 translate=0.04, erasing=0.0, auto_augment=None, verbose=False)
    weights = ROOT / f"training/runs/wall_crack/{k}/weights/last.pt"
    if k == "final":
        shutil.copy(weights, ROOT / "models" / "wall_crack.pt")
        print("saved")
        return
    model, res = YOLO(str(weights)), []
    tests = [r for r in rows if fold(r) == int(k)] + [["REAL", h, str(REAL / f"{h}.png"), None] for i, h in enumerate(CRACKED) if i % 2 == int(k)]
    for i in range(0, len(tests), 64):
        for r, x in zip(tests[i:i + 64], model.predict([t[2] for t in tests[i:i + 64]], imgsz=320, device=0, verbose=False)):
            res.append((r[0], r[1], r[2], {x.names[j]: float(v) for j, v in enumerate(x.probs.data.tolist())}["crack"]))
    pickle.dump(res, open(D / f"cv_{k}.pkl", "wb"))
    print("done", k)


def report():
    res = [x for k in (0, 1) for x in pickle.load(open(D / f"cv_{k}.pkl", "rb"))]
    for t in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        print(t, {g: f"{sum(r[3] >= t for r in res if r[0] == g)}/{sum(r[0] == g for r in res)}" for g in ("REAL", "accepted", "live", "gap", "other fault")})
    print("REAL (held out):", [(r[1], round(r[3], 2)) for r in res if r[0] == "REAL"])


def sheet(out):
    rows, tiles = load(), []
    for i in range(24):
        kind = ["crack", "crack", "crack", "hairline", "seam", "away"][i % 6]
        img, g = cv2.imread(rows[i * 97 % len(rows)][2]), np.random.default_rng(i)
        img = seam(img, g) if kind == "seam" else crack(img, g, kind)
        cv2.putText(img, kind, (5, 20), 0, 0.7, (0, 0, 255), 2)
        tiles.append(cv2.resize(img, (280, 280), interpolation=cv2.INTER_AREA))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 24, 6)]))


if __name__ == "__main__":
    a = sys.argv[1]
    report() if a == "report" else sheet(sys.argv[2]) if a == "sheet" else run(a)
