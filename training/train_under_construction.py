"""Train the under-construction classifier (models/under_construction/probe.json).

Positives: pairs of photos of houses under construction (default folder
~/Downloads/under construction, two photos per house ID, e.g.
"HPSBA-B293516,01.jpg" and "HPSBA-B293516,02.jpg").
Negatives: accepted pairs and the other rejection classes.

Each pair is split into reference (plate close-up: larger located QR code) and
property photo, both are embedded with the house checker's CLIP encoder and a
class-balanced logistic regression is fitted on the joined embeddings.
5-fold cross-validation is reported before the final fit on all data.

    python training/train_under_construction.py [--positives DIR] [--threshold 0.9] [--out PATH]

The same recipe trains the banner check:

    python training/train_under_construction.py \
        --positives training/data/banner_check/positives \
        --hard-negatives training/data/banner_check/hard_negatives \
        --out models/banner_check/probe.json

(training/data/banner_check holds links to the banner pairs and to the other
"REMOVE PLATES" pairs, sorted by eye.)

Run on the GPU with the API server stopped.
"""

import argparse
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcher import HybridImageMatcher  # noqa: E402

DATA = Path.home() / "Downloads" / "Images for qr plate and qr plate house"
ID_RE = re.compile(r"HPSBA-\s*[A-Z]\d+")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".jfif")


def pairs_in(files):
    groups = {}
    for f in files:
        m = ID_RE.search(os.path.basename(f))
        if m and f.lower().endswith(IMAGE_EXT) and "Copy" not in f:
            groups.setdefault((os.path.dirname(f), m.group()), []).append(f)
    return [sorted(v)[:2] for v in groups.values() if len(v) >= 2]


def qr_width(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = image.size
    best = 0.0
    for x1, y1, x2, y2 in HybridImageMatcher._find_qr_boxes_uncached(None, np.asarray(image)):
        w, h = x2 - x1, y2 - y1
        # Boxes wider than half the photo are locator junk on house photos.
        if h > 0 and 0.75 <= w / h <= 1.33 and w / width <= 0.5 and x1 >= -2 and y1 >= -2 and x2 <= width + 2 and y2 <= height + 2:
            best = max(best, w / width)
    return path, best


def fit(X, y, weight_decay=1e-3):
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos = y.mean()
    sample_weight = torch.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))
    opt = torch.optim.LBFGS([w, b], max_iter=400, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w * 10 + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        loss = (sample_weight * loss).mean() + weight_decay * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (w.detach() * 10).numpy(), float(b.detach())


def score(X, wb):
    return 1 / (1 + np.exp(-(X @ wb[0] + wb[1])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positives", default=str(Path.home() / "Downloads" / "under construction"))
    parser.add_argument("--accepted-pairs", type=int, default=1500)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--hard-negatives", default=None,
                        help="extra negative pairs, e.g. other remove-plates photos for the banner check")
    parser.add_argument("--out", default=str(ROOT / "models" / "under_construction" / "probe.json"),
                        help="where to save the classifier (also used for the banner check)")
    args = parser.parse_args()

    random.seed(3)
    positives = pairs_in(glob.glob(os.path.join(args.positives, "**", "*"), recursive=True))
    accepted = pairs_in([f for d in ("Accept", "Acc", "Accept-", "accept--") for f in glob.glob(str(DATA / d / "*"))])
    negatives = random.sample(accepted, min(args.accepted_pairs, len(accepted)))
    for d in sorted((DATA / "rejection rules data train").iterdir()):
        negatives += pairs_in(glob.glob(str(d / "*")))
    if args.hard_negatives:
        negatives += pairs_in(glob.glob(os.path.join(args.hard_negatives, "**", "*"), recursive=True))
    print(f"positive pairs {len(positives)}, negative pairs {len(negatives)}", flush=True)

    files = sorted({f for p in positives + negatives for f in p})
    with ProcessPoolExecutor(min(10, os.cpu_count() or 1)) as ex:
        qr = dict(ex.map(qr_width, files, chunksize=16))

    from house_checker import HouseDoorChecker

    checker = HouseDoorChecker()
    print("encoder device", checker.device, flush=True)
    emb = {}
    for f in files:
        try:
            emb[f] = checker.embed(f)
        except Exception as exc:  # noqa: BLE001 - skip unreadable files
            print("skip", f, exc)

    def features(pairs):
        rows = []
        for a, b in pairs:
            if a in emb and b in emb:
                ref, prop = (a, b) if qr[a] >= qr[b] else (b, a)
                rows.append(np.concatenate([emb[ref], emb[prop]]))
        return np.stack(rows).astype(np.float32)

    Xp, Xn = features(positives), features(negatives)
    rng = np.random.default_rng(0)
    fp, fn = rng.permutation(len(Xp)) % 5, rng.integers(0, 5, len(Xn))
    sp, sn = np.zeros(len(Xp)), np.zeros(len(Xn))
    for k in range(5):
        wb = fit(np.concatenate([Xp[fp != k], Xn[fn != k]]),
                 np.concatenate([np.ones((fp != k).sum()), np.zeros((fn != k).sum())]))
        sp[fp == k], sn[fn == k] = score(Xp[fp == k], wb), score(Xn[fn == k], wb)
    report = {}
    for t in (0.5, 0.7, 0.8, 0.9, 0.95):
        report[str(t)] = {"caught": int((sp >= t).sum()), "positives": len(sp),
                          "false_flags": int((sn >= t).sum()), "negatives": len(sn)}
        print(f"5-fold CV, threshold {t}: positives caught {(sp >= t).sum()}/{len(sp)}, "
              f"other pairs flagged {(sn >= t).sum()}/{len(sn)}")

    w, b = fit(np.concatenate([Xp, Xn]), np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"weights": w.tolist(), "bias": b, "threshold": args.threshold,
                               "features": "concat(CLIP(reference), CLIP(property))",
                               "positive_pairs": len(Xp), "negative_pairs": len(Xn), "cv": report}))
    print("saved", out)


if __name__ == "__main__":
    main()
