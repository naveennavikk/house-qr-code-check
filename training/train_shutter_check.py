"""Train the shutter checks (models/shutter_check/, see shutter_check.py).

on_ctx.json, on_tight.json: is the plate in the property photo on a shop's rolling shutter?
    Labels by eye in training/data/shutter_check/on_shutter_labels.json (S: on a shutter,
    N: not on a shutter, N?: not, judged from a contact sheet, ?: unclear and skipped), plus
    the photos in assumed_negatives.json (not viewed; the first probes scored them very low).
wall.json: is there a masonry wall or pillar beside the shutter? Shutter photos only, labels
    in wall_beside_labels.json (W: a wall or pillar beside the shutter is visible, O: only
    the shutter, glass or goods, e.g. close-ups, ?: unclear and skipped).

Photos are found by file name in the survey folders below. 5-fold cross-validation, grouped
by house ID, is reported before the final fit on all labelled photos.
Run on the GPU with the API server stopped:

    python training/train_shutter_check.py
"""

import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]

from train_under_construction import fit, score  # noqa: E402

LABELS = ROOT / "training" / "data" / "shutter_check"
OUT = ROOT / "models" / "shutter_check"
PHOTO_GLOBS = [str(ROOT / "training" / "data" / d / "*_HouseImage.jpg") for d in ("spot_eval/live", "spot_eval/live2", "user_cases")]
PHOTO_ROOTS = [Path.home() / "Downloads" / d for d in ("Images for qr plate and qr plate house", "house qr plate images", "testing 2")]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".jfif")
MIN_PLATE_CONF = 0.3  # as QR_BANDED_PLATE_MIN_CONF in api.py
HOUSE_ID = re.compile(r"[A-Z]\d{3,7}")


def photo_paths(names):
    """File name -> path of the first survey photo with that name."""
    files = [f for g in PHOTO_GLOBS for f in glob.glob(g)]
    for root in PHOTO_ROOTS:
        files += [f for f in glob.glob(str(root / "**" / "*"), recursive=True) if f.lower().endswith(IMAGE_EXT)]
    found = {}
    for f in sorted(files):
        if os.path.basename(f) in names:
            found.setdefault(os.path.basename(f), f)
    return found


def folds(names, k=5, seed=1):
    ids = [(HOUSE_ID.search(n) or re.search(".", n))[0] for n in names]
    groups = sorted(set(ids))
    random.Random(seed).shuffle(groups)
    fold = {g: i % k for i, g in enumerate(groups)}
    return np.array([fold[i] for i in ids])


def cross_validate(X, y, fold):
    s = np.zeros(len(y))
    for z in range(fold.max() + 1):
        s[fold == z] = score(X[fold == z], fit(X[fold != z], y[fold != z]))
    return s


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    import torch

    from house_checker import HouseDoorChecker
    from plate_detector import PlateDetector
    from shutter_check import ShutterChecker

    on_labels = json.loads((LABELS / "on_shutter_labels.json").read_text())
    wall_labels = json.loads((LABELS / "wall_beside_labels.json").read_text())
    assumed = json.loads((LABELS / "assumed_negatives.json").read_text())["names"]
    on_y = {n: float(v == "S") for n, v in on_labels.items() if v in ("S", "N", "N?")}
    on_y.update({n: 0.0 for n in assumed if n not in on_labels})
    wall_y = {n: float(v == "W") for n, v in wall_labels.items() if v in ("W", "O")}
    paths = photo_paths(set(on_y) | set(wall_y))
    print(f"labelled photos found {len(paths)} of {len(set(on_y) | set(wall_y))}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    finder, detector = PlateDetector(ROOT / "models" / "plate_finder.pt", device=device), PlateDetector(device=device)
    checker = ShutterChecker(HouseDoorChecker(device=device), device=device)

    def load(name):
        try:
            return name, ImageOps.exif_transpose(Image.open(paths[name])).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - skip unreadable files
            print("skip", name, exc)
            return name, None

    context, tight, wall = {}, {}, {}
    names = sorted(paths)
    with ThreadPoolExecutor(3) as ex:
        for start in range(0, len(names), 24):  # small chunks: thousands of photos do not fit in memory
            for name, image in ex.map(load, names[start:start + 24]):
                if image is None:
                    continue
                boxes = finder.detect(image, min_conf=MIN_PLATE_CONF)[:1] or detector.detect(image, min_conf=MIN_PLATE_CONF)[:1]
                if boxes:
                    context[name], tight[name] = checker.on_features(image, boxes[0][1])
                if name in wall_y:
                    wall[name] = checker.wall_features(image)
            if start % 480 == 0:
                print("embedded", start, flush=True)

    report = {}
    on_names = [n for n in sorted(on_y) if n in context]
    y = np.array([on_y[n] for n in on_names], np.float32)
    fold = folds(on_names)
    Xc, Xt = np.stack([context[n] for n in on_names]), np.stack([tight[n] for n in on_names])
    s_on = (cross_validate(Xc, y, fold) + cross_validate(Xt, y, fold)) / 2
    viewed = np.array([on_labels.get(n) == "N" for n in on_names])
    print(f"on shutter: {int(y.sum())} shutter photos, {int((y == 0).sum())} others ({int(viewed.sum())} viewed one by one)")
    for t in (0.5, 0.7, 0.8, 0.9):
        hits, false, false_viewed = int((s_on[y == 1] >= t).sum()), int((s_on[y == 0] >= t).sum()), int((s_on[viewed] >= t).sum())
        report[f"on_{t}"] = {"shutters_found": hits, "false_hits": false}
        print(f"  CV >= {t}: shutters found {hits}/{int(y.sum())}, false hits {false} ({false_viewed} viewed)")

    wall_names = [n for n in sorted(wall_y) if n in wall]
    yw = np.array([wall_y[n] for n in wall_names], np.float32)
    Xw = np.stack([wall[n] for n in wall_names])
    s_wall = np.mean([cross_validate(Xw, yw, folds(wall_names, seed=seed)) for seed in (1, 2, 3)], axis=0)
    report["wall_auc"] = auc(s_wall, yw)
    print(f"wall beside: {int(yw.sum())} with a wall, {int((yw == 0).sum())} without, CV AUC {report['wall_auc']:.3f}")
    for t in (0.5, 0.7, 0.8, 0.85, 0.9):
        hits, false = int((s_wall[yw == 1] >= t).sum()), int((s_wall[yw == 0] >= t).sum())
        report[f"wall_{t}"] = {"walls_found": hits, "false_walls": false}
        print(f"  CV >= {t}: walls found {hits}/{int(yw.sum())}, shutters without a wall called wall {false}/{int((yw == 0).sum())}")
    for case in ("C596645",):
        print(case, "on shutter", [round(float(s), 3) for n, s in zip(on_names, s_on) if case in n],
              "wall", [round(float(s), 3) for n, s in zip(wall_names, s_wall) if case in n])

    scores = {"on_shutter": dict(zip(on_names, map(float, s_on))), "wall_beside": dict(zip(wall_names, map(float, s_wall)))}
    (ROOT / "training" / "reports" / "shutter_check_cv_scores.json").write_text(json.dumps(scores))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, X, labels, features in (
        ("on_ctx", Xc, y, "CLIP ViT-B/32 of the 5x plate square + 3 x zero-shot shutter score"),
        ("on_tight", Xt, y, "CLIP ViT-B/32 of the 2.5x plate square"),
        ("wall", Xw, yw, "house checker CLIP embedding of the property photo"),
    ):
        w, b = fit(X, labels)
        (OUT / f"{name}.json").write_text(json.dumps({
            "weights": w.tolist(), "bias": b, "features": features,
            "positives": int(labels.sum()), "negatives": int((labels == 0).sum()), "cv": report,
        }))
    print("saved", OUT)


if __name__ == "__main__":
    main()
