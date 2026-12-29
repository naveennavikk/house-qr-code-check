"""Train the damaged-plate check (models/damage_check/probe.json).

Positives: reference photos of damaged plates (the DAMAGE PLATES / "plate is
damaged After Installation" folders), except the photos in
training/damage_labels.py NOT_USED (no plate, or no damage visible).
Negatives: reference photos of accepted pairs, of every other rejection class
and of the live houses in training/data/spot_eval/live (none is damaged; the
old inspector called 9 of them damaged by mistake, e.g. F393192). Only original photos are used
(the resized copies in training/data/prepared* differ in resolution, which a
classifier would pick up instead of the damage). Every photo is resized to
WORK_WIDTH first, as damage_check.py does at run time.

Features (damage_check.plate_features): CLIP embedding of the plate crop plus
the mean and max over its four quarter tiles, so that scratches and chips are
seen at a higher resolution. A class-balanced logistic regression is fitted.
5-fold cross-validation grouped by house ID is reported before the final fit.

Reasons (models/damage_check/reasons.json): one-vs-rest logistic regressions
on the damaged plates labelled by eye in training/damage_labels.py:
scratched (QR code scratched or rubbed), torn (plate bent, torn or crumpled)
and holes (too many nails or nail holes).

    python training/train_damage_check.py [--threshold 0.5] [--ulb-weight 3] [--cached]

The plates of one ULB (training/data/damage_eval/ulb, reviewed by eye) are
undamaged examples too: its plates got high damage scores before (e.g. I872117).
--cached reuses the features of the last run (no photos read, seconds instead of minutes).

Run on the GPU with the API server stopped.
"""

import argparse
import glob
import json
import os
import pickle
import random
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from damage_check import WORK_WIDTH, plate_features, qr_plate_box  # noqa: E402
from matcher import HybridImageMatcher  # noqa: E402
from damage_labels import HOLES, NOT_USED, SCRATCHED, TORN, ULB_NOT_USED  # noqa: E402
from train_under_construction import fit, pairs_in, score  # noqa: E402

DATA = Path.home() / "Downloads" / "Images for qr plate and qr plate house"
DAMAGED_DIRS = [
    "Rejection plate photos 1/DAMAGE PLATES",
    "rejection rules data train/plate is damaged After Installation",
    "BHIWANDI/BHIWANDI/plate is damaged After Installation",
    "SOLAPUR/SOLAPUR/DAMAGES PLATE",
    "Ahilyanagar/Ahilyanagar/DAMAGE PLATE",
    str(Path.home() / "Downloads" / "house qr plate images" / "DAMAGE PLATES"),
]
LIVE_DIR = ROOT / "training" / "data" / "spot_eval" / "live"
ULB_DIR = ROOT / "training" / "data" / "damage_eval" / "ulb"
CACHE = ROOT / "training" / "data" / "damage_eval" / "train_features.pkl"
REASONS = ["scratched", "torn", "holes"]
ACCEPT_DIRS = ["Accept", "Acc", "Accept-", "accept--"]
# Every plate style (Solapur metal, Bhiwandi, Ahilyanagar, ...) needs undamaged examples,
# or the check learns the style instead of the damage. "scratch" folders are left out.
OTHER_FAULT_ROOTS = ["Rejection plate photos 1", "rejection rules data train", "BHIWANDI/BHIWANDI",
                     "Ahilyanagar/Ahilyanagar", "SOLAPUR/SOLAPUR", str(Path.home() / "Downloads" / "house qr plate images")]
ID_RE = re.compile(r"HPSBA-?\s*([A-Z]\d+)")


def load(path):
    from PIL import ImageOps

    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if image.width != WORK_WIDTH:
        image = image.resize((WORK_WIDTH, round(image.height * WORK_WIDTH / image.width)), Image.BILINEAR)
    return image


def reference_and_box(pair):
    """The plate close-up of a pair (larger QR box) and its QR box."""
    best = (None, None, -1)
    for path in pair:
        image = load(path)
        box = qr_plate_box(HybridImageMatcher._find_qr_boxes_uncached(None, np.asarray(image)), image.size)
        width = box[2] - box[0] if box else 0
        if width > best[2]:
            best = (path, box, width)
    return best[0], best[1]


def house_id(path):
    m = ID_RE.search(os.path.basename(path))
    return m.group(1) if m else path


def build_features(accepted_pairs):
    """(group, photo, QR box) of every training plate, and its features."""
    random.seed(5)
    cv2.setNumThreads(1)  # one thread per worker process

    damaged = [p for d in DAMAGED_DIRS for p in pairs_in(glob.glob(str(DATA / d / "*")))]
    damaged = [p for p in damaged if house_id(p[0]) not in NOT_USED]
    damaged_ids = {house_id(p[0]) for p in damaged} | set(NOT_USED)
    accepted = pairs_in([f for d in ACCEPT_DIRS for f in glob.glob(str(DATA / d / "*"))])
    accepted = random.sample([p for p in accepted if house_id(p[0]) not in damaged_ids], accepted_pairs)
    faults = []
    for root in OTHER_FAULT_ROOTS:
        for d in sorted((DATA / root).iterdir()):
            if d.is_dir() and "damage" not in d.name.lower() and "scra" not in d.name.lower():
                faults += [p for p in pairs_in(glob.glob(str(d / "*"))) if house_id(p[0]) not in damaged_ids]
    live = [(str(f),) for f in sorted(LIVE_DIR.glob("*_QRCodeImage.jpg"))]

    ulb = [(str(f),) for f in sorted(ULB_DIR.glob("*.jpg")) if house_id(str(f)) not in ULB_NOT_USED]
    damaged += [p for p in ulb if house_id(p[0]) in HOLES]
    ulb = [p for p in ulb if house_id(p[0]) not in HOLES]

    with ProcessPoolExecutor(max(1, min(16, (os.cpu_count() or 1) - 4))) as ex:
        refs = {
            "damaged": list(ex.map(reference_and_box, damaged, chunksize=4)),
            "accepted": list(ex.map(reference_and_box, accepted, chunksize=8)),
            "other fault": list(ex.map(reference_and_box, faults, chunksize=8)),
            "live": list(ex.map(reference_and_box, live, chunksize=8)),
            "ulb": list(ex.map(reference_and_box, ulb, chunksize=8)),
        }
    rows, seen = [], set()
    for group, items in refs.items():
        for path, box in items:
            if not os.path.isfile(path):  # moved or deleted since it was listed
                continue
            key = (group, house_id(path))
            if key in seen:  # the same house appears in several folders
                continue
            seen.add(key)
            rows.append((group, path, box))
    from house_checker import HouseDoorChecker

    checker = HouseDoorChecker()
    print("encoder device", checker.device, flush=True)
    X = np.stack([plate_features(checker, load(path), box) for _, path, box in rows]).astype(np.float32)
    CACHE.write_bytes(pickle.dumps((rows, X)))
    return rows, X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted-pairs", type=int, default=1500)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ulb-weight", type=int, default=3, help="repeat the ULB's undamaged plates this many times")
    parser.add_argument("--cached", action="store_true", help="reuse the features of the last run")
    parser.add_argument("--dry-run", action="store_true", help="cross-validate only, save nothing")
    args = parser.parse_args()
    rows, X = pickle.loads(CACHE.read_bytes()) if args.cached else build_features(args.accepted_pairs)
    refs = ["damaged", "accepted", "other fault", "live", "ulb"]
    print({g: sum(r[0] == g for r in rows) for g in refs}, flush=True)
    y = np.array([g == "damaged" for g, _, _ in rows], float)
    groups = np.array([g for g, _, _ in rows])
    fold = np.array([zlib.crc32(house_id(p).encode()) % 5 for _, p, _ in rows])

    def fit_on(mask):
        i = np.concatenate([np.flatnonzero(mask)] + [np.flatnonzero(mask & (groups == "ulb"))] * (args.ulb_weight - 1))
        return fit(X[i], y[i])

    s = np.zeros(len(rows))
    for k in range(5):
        wb = fit_on(fold != k)
        s[fold == k] = score(X[fold == k], wb)
    report = {}
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        r = {g: [int((s[groups == g] >= t).sum()), int((groups == g).sum())] for g in refs}
        report[str(t)] = r
        print(f"5-fold CV, threshold {t}: damaged caught {r['damaged'][0]}/{r['damaged'][1]}, "
              f"accepted flagged {r['accepted'][0]}/{r['accepted'][1]}, "
              f"other faults flagged {r['other fault'][0]}/{r['other fault'][1]}, "
              f"live flagged {r['live'][0]}/{r['live'][1]}, "
              f"ULB flagged {r['ulb'][0]}/{r['ulb'][1]}")
    for (g, p, _), v in zip(rows, s):
        if any(k in p for k in ("I780928", "K86415", "F393192", "K183094", "K183047", "K233879", "I872117", "I872325")):
            print("CV score", os.path.basename(p), round(float(v), 3))
    if args.dry_run:
        return
    np.save(ROOT / "training" / "reports" / "damage_check_cv_scores.npy", s)

    w, b = fit_on(np.ones(len(rows), bool))
    out = ROOT / "models" / "damage_check" / "probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"weights": w.tolist(), "bias": b, "threshold": args.threshold,
                               "features": "CLIP(plate crop) + mean/max CLIP(4 tiles)", "cv": report}))
    print("saved", out)

    # Reasons, on the damaged plates labelled by eye.
    label = {**{k: 0 for k in SCRATCHED}, **{k: 1 for k in TORN}, **{k: 2 for k in HOLES}}
    idx = [i for i, (g, p, _) in enumerate(rows) if g == "damaged" and house_id(p) in label]
    Xr, yr = X[idx], np.array([label[house_id(rows[i][1])] for i in idx])
    fr = np.arange(len(idx)) % 5
    pr = np.zeros((len(idx), len(REASONS)))
    for k in range(5):
        for c in range(len(REASONS)):
            pr[fr == k, c] = score(Xr[fr == k], fit(Xr[fr != k], (yr[fr != k] == c).astype(float)))
    print(f"reasons, 5-fold CV: {int((pr.argmax(1) == yr).sum())}/{len(idx)} correct "
          f"({ {r: int((yr == c).sum()) for c, r in enumerate(REASONS)} })")
    probes = []
    for c in range(len(REASONS)):
        wc, bc = fit(Xr, (yr == c).astype(float))
        probes.append({"weights": wc.tolist(), "bias": bc})
    out = out.parent / "reasons.json"
    out.write_text(json.dumps({"reasons": REASONS, "probes": probes}))
    print("saved", out)


if __name__ == "__main__":
    main()
