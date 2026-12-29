"""Train the fallback plate finder (models/plate_finder.pt), continued from models/plate_detector.pt.

plate_detector.pt learned from small, upright, distant plates and misses closer, tilted or blurry ones.
This one also sees zoomed, rotated and blurred views of the plates on accepted property photos, the
reference photos (large plates), and views without any plate. Houses in --exclude are left out.

    .venv/bin/python training/train_plate_finder.py --photos "<Accept folder>" [--exclude ids.txt]
"""

import argparse
import glob
import os
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plate_detector import PlateDetector  # noqa: E402

HERE = Path(__file__).resolve().parent
W, H = 762, 1016


def house(path):
    m = re.search(r"([A-Z]\d{4,7})", os.path.basename(path))
    return m[1] if m else None


def spoil(img, rng):
    """Blur (focus or motion), brightness / contrast change and JPEG noise."""
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 3.0))
    if rng.random() < 0.3:
        n = rng.randint(3, 13)
        kernel = np.zeros((n, n), np.float32)
        cv2.line(kernel, (0, rng.randint(0, n - 1)), (n - 1, rng.randint(0, n - 1)), 1)
        img = cv2.filter2D(img, -1, kernel / kernel.sum())
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.6, 1.35), beta=rng.uniform(-35, 45))
    return cv2.imdecode(cv2.imencode(".jpg", img, [1, rng.randint(45, 92)])[1], 1)


def view(img, box, rng, width_range):
    """Photo-sized view with the plate at a random size, place and tilt; returns (image, plate box)."""
    x1, y1, x2, y2 = box
    s = rng.uniform(*width_range) * W / (x2 - x1)
    m = cv2.getRotationMatrix2D(((x1 + x2) / 2, (y1 + y2) / 2), rng.gauss(0, 11), s)
    m[0, 2] += rng.uniform(0.2, 0.8) * W - (x1 + x2) / 2
    m[1, 2] += rng.uniform(0.15, 0.8) * H - (y1 + y2) / 2
    out = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    p = m @ np.array([[x1, x2, x2, x1], [y1, y1, y2, y2], [1, 1, 1, 1]], float)
    return out, [p[0].min(), p[1].min(), p[0].max(), p[1].max()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", required=True)
    p.add_argument("--exclude")
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--data", default=str(HERE / "data" / "plate_finder"))
    a = p.parse_args()
    rng = random.Random(3)
    skip = set(open(a.exclude).read().split()) if a.exclude else set()
    files = [f for f in sorted(glob.glob(os.path.join(glob.escape(a.photos), "*"))) if "House" in f and house(f) and house(f) not in skip]
    rng.shuffle(files)
    files = files[:a.limit]
    out = Path(a.data)
    shutil.rmtree(out, ignore_errors=True)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    detector = PlateDetector(device="cuda:0")
    boxes = {}
    for f in files:
        found = detector.detect(Image.open(f), min_conf=0.05)
        if found and found[0][0] >= 0.6:
            boxes[f] = [b for _, b in found]
    del detector
    print(len(files), "photos,", len(boxes), "with a sure plate", flush=True)

    def make(job):
        i, f = job
        r = random.Random(i)
        split = "val" if i % 10 == 0 else "train"
        img = cv2.imread(f)
        h, w = img.shape[:2]
        sure, rest = boxes[f][0], boxes[f][1:]
        views = []
        if not rest:  # one plate only, so every other area really has none
            views.append((spoil(img, r) if r.random() < 0.5 else img, sure))
            # area without the plate: the larger side of the photo next to it
            side = img[:, int(sure[2]) + 12:] if w - sure[2] > sure[0] else img[:, :max(0, int(sure[0]) - 12)]
            if side.shape[1] > 0.4 * w:
                views.append((spoil(side, r), None))
        views.append(view(img, sure, r, (0.05, 0.16)) if not rest else (None, None))
        if not rest:
            v, b = view(img, sure, r, (0.12, 0.3))
            views.append((spoil(v, r), b))
        ref = cv2.imread(f.replace("-House", ""))
        if ref is not None:
            ok, quad = cv2.QRCodeDetector().detect(ref)
            if ok:
                q = quad.reshape(-1, 2)
                x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
                qw, qh = x2 - x1, y2 - y1
                if 0.1 * ref.shape[1] < qw < 0.4 * ref.shape[1] and 0.8 < qw / qh < 1.25:
                    v, b = view(ref, [x1 - 0.22 * qw, y1 - 0.06 * qh, x1 + 2.2 * qw, y2 + 0.06 * qh], r, (0.15, 0.45))
                    views.append((spoil(v, r), b))
        for k, (v, b) in enumerate(views):
            if v is None:
                continue
            hh, ww = v.shape[:2]
            name = f"{house(f)}_{i}_{k}"
            line = ""
            if b is not None:
                bx = [min(max(b[0], 0), ww), min(max(b[1], 0), hh), min(max(b[2], 0), ww), min(max(b[3], 0), hh)]
                line = f"0 {(bx[0] + bx[2]) / 2 / ww} {(bx[1] + bx[3]) / 2 / hh} {(bx[2] - bx[0]) / ww} {(bx[3] - bx[1]) / hh}\n"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), v, [1, 92])
            (out / "labels" / split / f"{name}.txt").write_text(line)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(make, enumerate(boxes)))
    print("images", len(list((out / "images/train").iterdir())), len(list((out / "images/val").iterdir())), flush=True)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames: [plate]\n")
    YOLO(str(ROOT / "models" / "plate_detector.pt")).train(
        data=str(out / "data.yaml"), epochs=a.epochs, imgsz=1024, batch=8, device=0, workers=8, project=str(HERE / "runs"), name="plate_finder",
        exist_ok=True, plots=False, fliplr=0.0, seed=42, close_mosaic=3, scale=0.5, amp=False, verbose=False)
    shutil.copy2(HERE / "runs" / "plate_finder" / "weights" / "best.pt", ROOT / "models" / "plate_finder.pt")
    print("FINISHED")


if __name__ == "__main__":
    main()
