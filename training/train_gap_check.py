"""Train the gap-between-plate-and-wall check (models/gap_check.pt, used by gap_check.py).

Positives: reference photos from the "Gap Between Plate and wall" folders.
Negatives: reference photos of accepted pairs, of every other rejection class and of the
live houses in training/data/spot_eval/live. The reference photo of a pair is the one with
the larger QR code; photos without a QR code are left out (the app skips the check there).

    python training/train_gap_check.py crops   # cache straightened crops (gap_check.gap_crop)
    python training/train_gap_check.py cv      # 5-fold cross-validation grouped by house
    python training/train_gap_check.py final   # train on everything -> models/gap_check.pt

Run on the GPU with the API server stopped.
"""

import glob
import json
import os
import pickle
import random
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
os.chdir(ROOT)

from train_damage_check import ACCEPT_DIRS, DATA, LIVE_DIR, OTHER_FAULT_ROOTS, house_id  # noqa: E402
from train_under_construction import pairs_in  # noqa: E402

GAP_DIRS = [
    str(Path.home() / "Downloads" / "house qr plate images" / "Gap Between Plate and wall"),
    "BHIWANDI/BHIWANDI/GAP BETWEEN PLATE AND WALL",
    "rejection rules data train/GAP BETWEEN PLATE AND WALL",
]
D = ROOT / "training" / "data" / "gap_check"
GAP_COPIES = 25  # each gap crop is repeated (with augmentation) to balance the classes
NEGATIVES = {"accepted": 1500, "other fault": 1500}


def lists():
    random.seed(5)
    gap = [p for d in GAP_DIRS for p in pairs_in(glob.glob(str(DATA / d / "*")))]
    gap_ids = {house_id(p[0]) for p in gap}
    accepted = pairs_in([f for d in ACCEPT_DIRS for f in glob.glob(str(DATA / d / "*"))])
    faults = []
    for root in OTHER_FAULT_ROOTS:
        for d in sorted((DATA / root).iterdir()):
            if d.is_dir() and "gap" not in d.name.lower():
                faults += pairs_in(glob.glob(str(d / "*")))
    pick = lambda ps, n: random.sample([p for p in ps if house_id(p[0]) not in gap_ids], min(n, len(ps)))  # noqa: E731
    live = [(str(f),) for f in sorted(LIVE_DIR.glob("*_QRCodeImage.jpg"))]
    return {"gap": gap, "accepted": pick(accepted, NEGATIVES["accepted"]),
            "other fault": pick(faults, NEGATIVES["other fault"]), "live": live}


def crops():
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image, ImageOps

    import api
    from gap_check import gap_crop

    matcher = api.get_matcher()

    def one(group, pair):
        out = D / "crops" / group.replace(" ", "_")
        hid = house_id(pair[0])
        if os.sep in hid:  # no house ID in the file name
            hid = f"x{zlib.crc32(hid.encode()):08x}"
        done = sorted(out.glob(f"{hid}__*.jpg"))
        if done:  # cached by an earlier run
            return group, hid, str(done[0]), None
        best = None
        for path in pair:
            try:
                image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            except OSError:
                continue
            box = api.qr_box(matcher, image)
            if box is not None and (best is None or box[2] - box[0] > best[2][2] - best[2][0]):
                best = (path, image, box)
        if best is None:
            return None
        f = out / f"{hid}__{zlib.crc32(best[0].encode()):08x}.jpg"
        cv2.imwrite(str(f), gap_crop(best[1], best[2])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        return group, hid, str(f), best[0]

    rows = []
    for group, pairs in lists().items():
        (D / "crops" / group.replace(" ", "_")).mkdir(parents=True, exist_ok=True)
        unique = list({house_id(p[0]): p for p in pairs}.values())
        with ThreadPoolExecutor(8) as ex:
            rows += [r for r in ex.map(lambda p: one(group, p), unique) if r is not None]
        print(group, sum(r[0] == group for r in rows), flush=True)
    json.dump(rows, open(D / "rows.json", "w"))


def build(out, rows):
    shutil.rmtree(out, ignore_errors=True)
    for split in ("train", "val"):
        for c in ("gap", "flat"):
            (out / split / c).mkdir(parents=True)
    rng = random.Random(1)
    for i, (group, hid, f, _) in enumerate(rows):
        c = "gap" if group == "gap" else "flat"
        for k in range(GAP_COPIES if c == "gap" else 1):
            os.symlink(f, out / "train" / c / f"{i}_{k}.jpg")
    for c in ("gap", "flat"):  # a small val split is required by the trainer; not used for selection
        src = [r for r in rows if (r[0] == "gap") == (c == "gap")]
        for i, r in enumerate(rng.sample(src, min(10, len(src)))):
            os.symlink(r[2], out / "val" / c / f"{i}.jpg")


def train(data, name, epochs=15):
    from ultralytics import YOLO

    YOLO("yolo11s-cls.pt").train(data=str(data), epochs=epochs, imgsz=320, batch=64, device=0, workers=8,
                                 project=str(ROOT / "training/runs/gap_check"), name=name, exist_ok=True, plots=False,
                                 amp=False, seed=42, fliplr=0.5, flipud=0.0, degrees=5, scale=0.15, translate=0.05,
                                 erasing=0.0, auto_augment=None, hsv_v=0.3, verbose=False)
    return ROOT / f"training/runs/gap_check/{name}/weights/last.pt"


def predict(weights, rows):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    out = []
    for r in rows:
        p = model.predict(r[2], imgsz=320, device=0, verbose=False)[0]
        out.append(float(p.probs.data[[k for k, v in p.names.items() if v == "gap"][0]]))
    return out


def cv():
    rows = json.load(open(D / "rows.json"))
    fold = [zlib.crc32(r[1].encode()) % 5 for r in rows]
    scores = [0.0] * len(rows)
    for k in range(5):
        build(D / "fold", [r for r, f in zip(rows, fold) if f != k])
        w = train(D / "fold", f"fold{k}")
        idx = [i for i, f in enumerate(fold) if f == k]
        for i, s in zip(idx, predict(w, [rows[i] for i in idx])):
            scores[i] = s
        print("fold", k, flush=True)
        pickle.dump((rows, scores), open(D / "cv.pkl", "wb"))
    groups = sorted({r[0] for r in rows})
    for t in (0.3, 0.5, 0.7, 0.8, 0.9):
        print(f"threshold {t}: " + ", ".join(
            f"{g} {sum(s >= t for r, s in zip(rows, scores) if r[0] == g)}/{sum(r[0] == g for r in rows)}" for g in groups))


def final():
    rows = json.load(open(D / "rows.json"))
    build(D / "final", rows)
    shutil.copy(train(D / "final", "final"), ROOT / "models" / "gap_check.pt")
    print("saved models/gap_check.pt")


if __name__ == "__main__":
    {"crops": crops, "cv": cv, "final": final}[sys.argv[1]]()
    print("FINISHED")
