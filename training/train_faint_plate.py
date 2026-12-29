"""Train the faint-plate checker (models/faint_plate.pt): is a tiny, blurry mark on the property a QR plate?

Positives: plates the plate detector finds confidently on accepted property photos.
Negatives: the detector's low-confidence hits elsewhere on the same photos (meters, vents, stickers...).
Both are shrunk and blurred in the same way, so image quality does not give the class away.
Houses are split into train / val / test. IDs listed in --exclude (one per line) are left out completely.

    .venv/bin/python training/train_faint_plate.py --photos "<Accept folder>" [--exclude ids.txt]
"""

import argparse
import glob
import os
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from faint_plate import CROP_SIZE, crop_patch  # noqa: E402
from plate_detector import PlateDetector  # noqa: E402

HERE = Path(__file__).resolve().parent


def house(path):
    m = re.search(r"([A-Z]\d{4,7})", os.path.basename(path))
    return m[1] if m else None


def degrade(photo, box, rng):
    """Shrink the area around the box so the box is 10-36 px wide, blur it and JPEG it."""
    w = box[2] - box[0]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = 2.6 * w
    x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
    area = photo[y0:int(cy + r), x0:int(cx + r)]
    f = min(1.0, rng.uniform(10, 36) / w)
    area = cv2.resize(area, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    area = cv2.GaussianBlur(area, (0, 0), rng.uniform(0.3, 1.5))
    area = cv2.imdecode(cv2.imencode(".jpg", area, [1, rng.randint(60, 95)])[1], 1)
    j = lambda: rng.uniform(-0.12, 0.12) * w * f  # noqa: E731
    b = [(box[0] - x0) * f + j(), (box[1] - y0) * f + j() / 2, (box[2] - x0) * f + j(), (box[3] - y0) * f + j() / 2]
    return crop_patch(area, b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", required=True)
    p.add_argument("--exclude")
    p.add_argument("--limit", type=int, default=2600)
    p.add_argument("--data", default=str(HERE / "data" / "faint_plate"))
    a = p.parse_args()
    rng = random.Random(5)
    skip = set(open(a.exclude).read().split()) if a.exclude else set()
    photos = [f for f in sorted(glob.glob(os.path.join(glob.escape(a.photos), "*"))) if "House" in os.path.basename(f) and house(f) and house(f) not in skip]
    rng.shuffle(photos)
    photos = photos[:a.limit]
    shutil.rmtree(a.data, ignore_errors=True)
    detector = PlateDetector(device="cuda:0")
    count = {}
    for i, f in enumerate(photos):
        split = "train" if i < 0.8 * len(photos) else "val" if i < 0.9 * len(photos) else "test"
        image = Image.open(f).convert("RGB")
        bgr = np.asarray(image)[:, :, ::-1].copy()
        detector.imgsz = 1024
        sure = [b for c, b in detector.detect(image) if c >= 0.6]
        if not sure:
            continue
        detector.imgsz = 1600
        near = lambda b, s: b[0] < s[2] and b[2] > s[0] and b[1] < s[3] and b[3] > s[1]  # noqa: E731
        other = [b for c, b in detector.detect(image, min_conf=0.002) if c < 0.2 and b[2] - b[0] >= 8 and not any(near(b, s) for s in sure)][:5]
        for label, boxes, copies in (("plate", sure[:1], 3), ("other", other, 1)):
            for k, b in enumerate(boxes):
                for n in range(copies):
                    patch = degrade(bgr, b, rng)
                    if patch is None:
                        continue
                    d = Path(a.data) / split / label
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{house(f)}_{k}_{n}.png"), patch)
                    count[split, label] = count.get((split, label), 0) + 1
    print(count, flush=True)
    del detector
    base = HERE / "yolo11n-cls.pt"
    model = YOLO(str(base) if base.is_file() else "yolo11n-cls.pt")
    model.train(data=a.data, epochs=30, imgsz=CROP_SIZE, batch=128, device=0, workers=4, patience=8, project=str(HERE / "runs"),
                name="faint_plate", exist_ok=True, plots=False, amp=False, seed=42, scale=0.8, erasing=0.0, auto_augment=None, verbose=False)
    shutil.copy2(HERE / "runs" / "faint_plate" / "weights" / "best.pt", ROOT / "models" / "faint_plate.pt")
    print("test accuracy", YOLO(str(ROOT / "models" / "faint_plate.pt")).val(data=a.data, split="test", imgsz=CROP_SIZE, device=0, plots=False, verbose=False).top1)


if __name__ == "__main__":
    main()
