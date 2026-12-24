"""Train the small-plate counter (models/plate_counter.pt), continued from models/plate_finder.pt.

The plate finder learned plates 5 to 45% of the photo width. On a compound wall carrying the plates
of several flats (F542334, F542335: three plates 15 to 25 px wide in a 609 px photo) it finds one
plate or none, so count_plates (api.py) misses the extra plates. This model learns such rows of tiny
plates from accepted property photos with exactly one plate:

* 0 to 3 copies of the plate are blended in beside it (Poisson cloning) in a row, a column, a 2 x 2
  grid or scattered nearby, as on a compound wall;
* the photos are shrunk into a 1 x 1, 2 x 2, 3 x 3 or 4 x 4 collage of the size of a live property
  photo (609 x 812), so the plates are about 10 to 50 px wide, then hazed, blurred and JPEG-compressed.

Houses whose number is divisible by 4 are left out, for the false-alarm check on accepted photos.

    .venv/bin/python training/train_plate_counter.py singles   # one-plate Accept photos (count_plates)
    .venv/bin/python training/train_plate_counter.py data      # make the collages (CPU)
    .venv/bin/python training/train_plate_counter.py train     # train on the GPU
"""

import argparse
import glob
import json
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "plate_counter"
SINGLES = DATA / "singles.json"
ACCEPT = Path("/home/rik/Downloads/Images for qr plate and qr plate house")
ACCEPT_DIRS = ("Accept", "Acc", "Accept-", "accept--")
CANVAS = (609, 812)  # width, height of a live property photo
GRIDS = ((1, 0.1), (2, 0.35), (3, 0.4), (4, 0.15))  # cells per side, share of collages


def house(path):
    m = re.search(r"([A-Z])(\d{3,7})", os.path.basename(path))
    return m[0] if m else None


def held_out(path) -> bool:
    m = re.search(r"[A-Z](\d{3,7})", os.path.basename(path))
    return m is not None and int(m[1]) % 4 == 0


def find_singles():
    """Accept property photos where count_plates finds exactly one plate, with its box."""
    sys.path.insert(0, str(ROOT))
    import api
    from PIL import Image, ImageOps

    found = {}
    real = api.sibling_plates

    def record(image, box, *a, **k):
        found["box"] = [float(v) for v in box]
        return real(image, box, *a, **k)

    api.sibling_plates = record
    files = sorted(f for d in ACCEPT_DIRS for f in glob.glob(str(ACCEPT / d / "*"))
                   if "-House" in os.path.basename(f) and f.lower().endswith((".jpg", ".jpeg", ".png")))
    singles, seen = [], set()
    for f in files:
        if house(f) in seen:
            continue
        seen.add(house(f))
        try:
            image = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except OSError:
            continue
        found.clear()
        if api.count_plates(image) == 1 and "box" in found:
            singles.append({"file": f, "box": found["box"]})
    DATA.mkdir(parents=True, exist_ok=True)
    SINGLES.write_text(json.dumps(singles))
    print(len(files), "photos,", len(singles), "with one plate", flush=True)


def spoil(img, r):
    """Haze, blur, brightness / contrast change and JPEG noise.

    Haze (the photo blended with its mean grey) makes the faint, washed-out plates of F542334.
    """
    if r.random() < 0.4:
        a = r.uniform(0.45, 0.85)
        img = cv2.addWeighted(img, a, np.full_like(img, int(img.mean())), 1 - a, 0)
    if r.random() < 0.65:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.8))
    img = cv2.convertScaleAbs(img, alpha=r.uniform(0.75, 1.25), beta=r.uniform(-25, 30))
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(40, 90)])[1], 1)


def shift(box, dx, dy):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def layout(box, k, r):
    """Boxes of k more plates beside box: a row, a column, a 2 x 2 grid or scattered nearby."""
    w, h = box[2] - box[0], box[3] - box[1]
    kind = r.choice(("row", "row", "column", "grid", "scatter"))
    if kind in ("row", "column"):
        step = w * (1 + r.uniform(0.15, 1.0)) if kind == "row" else h * (1 + r.uniform(0.3, 1.6))
        start = r.randint(-k, 0)
        slots = [i for i in range(start, start + k + 1) if i != 0]
        if kind == "row":
            return [shift(box, i * step + r.gauss(0, 0.04 * w), r.gauss(0, 0.06 * h)) for i in slots]
        return [shift(box, r.gauss(0, 0.06 * w), i * step + r.gauss(0, 0.04 * h)) for i in slots]
    if kind == "grid":
        sx, sy = w * (1 + r.uniform(0.15, 1.0)), h * (1 + r.uniform(0.3, 1.6))
        cells = [(i, j) for i in (0, 1) for j in (0, 1)]
        oi, oj = r.choice(cells)
        others = [(i - oi, j - oj) for i, j in cells if (i, j) != (oi, oj)]
        r.shuffle(others)
        return [shift(box, di * sx, dj * sy) for di, dj in others[:k]]
    return [shift(box, r.choice((-1, 1)) * r.uniform(1.3, 5) * w, r.uniform(-3, 3) * h) for _ in range(k)]


def apart(a, b, gap):
    return a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1]


def add_plates(img, box, r):
    """The photo with 1 to 3 copies of its plate blended in nearby, and all plate boxes."""
    height, width = img.shape[:2]
    w, h = box[2] - box[0], box[3] - box[1]
    margin = 0.12
    px1, py1 = int(max(0, box[0] - margin * w)), int(max(0, box[1] - margin * h))
    px2, py2 = int(min(width, box[2] + margin * w)), int(min(height, box[3] + margin * h))
    patch = img[py1:py2, px1:px2]
    if patch.shape[0] < 6 or patch.shape[1] < 6:
        return img, [box]
    # plate centre relative to the patch centre
    off_x = (box[0] + box[2]) / 2 - (px1 + px2) / 2
    off_y = (box[1] + box[3]) / 2 - (py1 + py2) / 2
    boxes = [box]
    for new in layout(box, r.choice((1, 1, 2, 2, 3)), r):
        size = r.uniform(0.9, 1.1)
        src = cv2.resize(patch, None, fx=size, fy=size, interpolation=cv2.INTER_AREA if size < 1 else cv2.INTER_LINEAR)
        src = cv2.convertScaleAbs(src, alpha=r.uniform(0.92, 1.08), beta=0)
        sh, sw = src.shape[:2]
        cx = (new[0] + new[2]) / 2 - off_x * size
        cy = (new[1] + new[3]) / 2 - off_y * size
        if cx - sw / 2 < 2 or cy - sh / 2 < 2 or cx + sw / 2 > width - 2 or cy + sh / 2 > height - 2:
            continue
        nw, nh = w * size, h * size
        nx, ny = (new[0] + new[2]) / 2, (new[1] + new[3]) / 2
        new = [nx - nw / 2, ny - nh / 2, nx + nw / 2, ny + nh / 2]
        if not all(apart(new, b, 0.08 * w) for b in boxes):
            continue
        if r.random() < 0.5:
            # Poisson cloning matches the wall's light but tints the plate with the wall's colour.
            mask = np.zeros(src.shape[:2], np.uint8)
            mask[2:-2, 2:-2] = 255
            try:
                img = cv2.seamlessClone(src, img, mask, (int(round(cx)), int(round(cy))), cv2.NORMAL_CLONE)
            except cv2.error:
                continue
        else:
            # Plain paste with a feathered edge keeps the plate white.
            x0, y0 = int(round(cx - sw / 2)), int(round(cy - sh / 2))
            alpha = np.zeros((sh, sw), np.float32)
            alpha[1:-1, 1:-1] = 1
            alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, 0.06 * min(sw, sh)))[:, :, None]
            region = img[y0:y0 + sh, x0:x0 + sw].astype(np.float32)
            img = img.copy()
            img[y0:y0 + sh, x0:x0 + sw] = (alpha * src + (1 - alpha) * region).astype(np.uint8)
        boxes.append(new)
    return img, boxes


def collage(i, singles):
    r = random.Random(i)
    n = r.choices([g for g, _ in GRIDS], [p for _, p in GRIDS])[0]
    cw, ch = CANVAS[0] // n, CANVAS[1] // n
    canvas = np.zeros((ch * n, cw * n, 3), np.uint8)
    labels = []
    for row in range(n):
        for col in range(n):
            s = r.choice(singles)
            img = cv2.imread(s["file"])
            if img is None:
                continue
            box = list(s["box"])
            boxes = [box]
            if r.random() < 0.5:
                img, boxes = add_plates(img, box, r)
            sx, sy = cw / img.shape[1], ch / img.shape[0]
            cell = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
            canvas[row * ch:(row + 1) * ch, col * cw:(col + 1) * cw] = spoil(cell, r)
            for b in boxes:
                x1, y1, x2, y2 = b[0] * sx + col * cw, b[1] * sy + row * ch, b[2] * sx + col * cw, b[3] * sy + row * ch
                x1, y1 = max(x1, col * cw), max(y1, row * ch)
                x2, y2 = min(x2, (col + 1) * cw), min(y2, (row + 1) * ch)
                if x2 - x1 >= 4 and y2 - y1 >= 3:
                    labels.append((x1, y1, x2, y2))
    canvas = cv2.resize(canvas, CANVAS, interpolation=cv2.INTER_AREA) if canvas.shape[1::-1] != CANVAS else canvas
    canvas = cv2.imdecode(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, r.randint(60, 92)])[1], 1)
    return canvas, labels


def make_data(count):
    singles = [s for s in json.loads(SINGLES.read_text()) if not held_out(s["file"])]
    out = DATA / "yolo"
    shutil.rmtree(out, ignore_errors=True)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    w, h = CANVAS

    def make(i):
        image, labels = collage(i, singles)
        split = "val" if i % 10 == 0 else "train"
        cv2.imwrite(str(out / "images" / split / f"c{i:05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                 for x1, y1, x2, y2 in labels]
        (out / "labels" / split / f"c{i:05d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        return len(labels)

    with ThreadPoolExecutor(6) as pool:
        plates = list(pool.map(make, range(count)))
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames: [plate]\n")
    print(len(singles), "training photos,", count, "collages,", sum(plates), "plates", flush=True)


def train(epochs, imgsz, init):
    from ultralytics import YOLO

    YOLO(str(ROOT / "models" / init)).train(
        data=str(DATA / "yolo" / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=8, device=0, workers=8,
        project=str(HERE / "runs"), name="plate_counter", exist_ok=True, plots=False, seed=42,
        mosaic=0.0, scale=0.2, translate=0.05, fliplr=0.5, amp=False, verbose=False)
    shutil.copy2(HERE / "runs" / "plate_counter" / "weights" / "best.pt", ROOT / "models" / "plate_counter.pt")
    print("FINISHED", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("singles", "data", "train"))
    p.add_argument("--count", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--init", default="plate_finder.pt", help="starting weights in models/")
    a = p.parse_args()
    if a.step == "singles":
        find_singles()
    elif a.step == "data":
        make_data(a.count)
    else:
        train(a.epochs, a.imgsz, a.init)


if __name__ == "__main__":
    main()
