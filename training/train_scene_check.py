"""Train a scene check of religious_check.py (models/<scene>_check/probe.json).

religious: pairs in "house qr plate images/Small Religions place plate not allowed" and
    "house qr plate images/Religions place".
stall: pairs in "house qr plate images/Stall plates not allowed" and "house qr plate images/Stall
    plates" (tin cabins, kiosks, carts).
A house in more than one of these folders is used once. Negatives: the live pairs
(training/data/spot_eval/live), 600 accepted pairs and every other folder of "house qr plate
images". In each pair the property photo is the one with the smaller QR code. 5-fold
cross-validation (grouped by house) is reported before the final fit.

    .venv/bin/python training/train_scene_check.py religious
    .venv/bin/python training/train_scene_check.py stall --pos-weight 3 --weight-decay 3e-4

By default the classes are balanced (5 religious pairs need it). For stalls, balancing let tin-sheet
houses through as stalls (7 of 507 live houses in CV); positives weighted 3x it flags none at 0.8.

Run on the GPU with the API server stopped.
"""

import argparse
import glob
import json
import os
import random
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
os.chdir(ROOT)

from religious_check import SceneChecker  # noqa: E402
from train_under_construction import DATA, fit, pairs_in, qr_width, score  # noqa: E402

H = Path.home() / "Downloads" / "house qr plate images"
SCENE_DIRS = {
    "religious": ("Small Religions place plate not allowed", "Religions place"),
    "stall": ("Stall plates not allowed", "Stall plates"),
}
HOUSE_ID = re.compile(r"[A-Z]\d{3,7}")


def unique_houses(pairs):
    """The pairs, without a second pair of the same house ID."""
    seen, kept = set(), []
    for pair in pairs:
        house = HOUSE_ID.search(os.path.basename(pair[0]))
        key = house[0] if house else pair[0]
        if key not in seen:
            seen.add(key)
            kept.append(pair)
    return kept


def fit_weighted(X, y, pos_weight=None, weight_decay=1e-3):
    """Logistic regression; positives weighted pos_weight times (None: classes balanced)."""
    if pos_weight is None:
        return fit(X, y, weight_decay=weight_decay)
    import torch

    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    sample_weight = torch.where(yt == 1, float(pos_weight), 1.0)
    opt = torch.optim.LBFGS([w, b], max_iter=400, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w * 10 + b, yt, reduction="none")
        loss = (sample_weight * loss).mean() + weight_decay * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy() * 10, float(b.item())


def main(scene, pos_weight=None, weight_decay=1e-3, threshold=0.5):
    random.seed(3)
    positives = unique_houses([p for d in SCENE_DIRS[scene] for p in pairs_in(glob.glob(str(H / d / "*")))])
    accepted = random.sample(pairs_in([f for d in ("Accept", "Acc", "Accept-", "accept--") for f in glob.glob(str(DATA / d / "*"))]), 600)
    other = [p for d in sorted(os.listdir(H)) if (H / d).is_dir() and d not in SCENE_DIRS[scene] for p in pairs_in(glob.glob(str(H / d / "*")))]
    live = [(f, f.replace("HouseImage", "QRCodeImage")) for f in sorted(glob.glob("training/data/spot_eval/live/*_HouseImage.jpg"))]
    with ProcessPoolExecutor(10) as ex:
        q = dict(ex.map(qr_width, sorted({f for p in positives + accepted + other for f in p}), chunksize=8))
    order = lambda p: (min(p, key=lambda f: q[f]), max(p, key=lambda f: q[f]))  # noqa: E731  (property, close-up)
    groups = {scene: [order(p) for p in positives], "live": live, "accepted": [order(p) for p in accepted],
              "other": [order(p) for p in other]}

    checker = SceneChecker(scene, device="cuda")
    load = lambda f: ImageOps.exif_transpose(Image.open(f)).convert("RGB")  # noqa: E731
    rows, X = [], []
    for g, pairs in groups.items():
        for prop, ref in pairs:
            rows.append((g, prop))
            X.append(checker.features(checker.embed(load(prop)), checker.embed(load(ref))))
        print(g, len(pairs), flush=True)
    X = np.stack(X)
    np.savez(ROOT / "training" / "data" / "house_eval" / f"{scene}_feats.npz", X=X, rows=np.array(rows))
    y = np.array([g == scene for g, _ in rows], float)
    G = np.array([g for g, _ in rows])
    fold = np.array([i % 5 if g == scene else zlib.crc32(os.path.basename(p).encode()) % 5 for i, (g, p) in enumerate(rows)])
    s = np.zeros(len(y))
    for k in range(5):
        s[fold == k] = score(X[fold == k], fit_weighted(X[fold != k], y[fold != k], pos_weight, weight_decay))
    report = {}
    for t in sorted({0.3, 0.5, 0.7, threshold}):
        report[str(t)] = {g: [int(((s >= t) & (G == g)).sum()), int((G == g).sum())] for g in groups}
        print(f"5-fold CV, threshold {t}: " + ", ".join(f"{g} {v[0]}/{v[1]}" for g, v in report[str(t)].items()))
    if len(positives) <= 10:
        print(f"{scene} CV scores:", [(os.path.basename(p), round(float(v), 2)) for (g, p), v in zip(rows, s) if g == scene])
    print(f"others flagged at {threshold}:", [(g, os.path.basename(p), round(float(v), 2)) for (g, p), v in zip(rows, s) if g != scene and v >= threshold])

    w, b = fit_weighted(X, y, pos_weight, weight_decay)
    out = ROOT / "models" / f"{scene}_check" / "probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"weights": w.tolist(), "bias": b, "threshold": threshold, "pos_weight": pos_weight, "weight_decay": weight_decay,
                               "features": f"CLIP ViT-B/32 (property, close-up) + zero-shot {scene} scores", "cv": report}))
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=sorted(SCENE_DIRS))
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    main(a.scene, a.pos_weight, a.weight_decay, a.threshold)
    print("FINISHED")
