"""Train the shop check on the property photo (models/shop_check/probe.json).

Is the property a shop, stall or cabin (not a house)? The old inspector's "Shops" verdict looks only at
the plate close-up and was wrong on houses (e.g. F543074), so it counts only when this check agrees.
Positives: property photos in "house qr plate images" (Stall plates not allowed, Other rejection of
shops, Two plates stick on shop). Negatives: the live house photos (training/data/spot_eval/live) and
500 accepted pairs. Features: CLIP (house_checker.embed). Cross-validated by street block, then
the final fit is saved. GPU, API server stopped.

    .venv/bin/python training/train_shop_check.py
"""
import glob, json, os, pickle, random, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path[:0] = ["training", "."]
import numpy as np
from train_under_construction import DATA, fit, pairs_in, qr_width, score

H = Path.home() / "Downloads" / "house qr plate images"
SHOP_DIRS = ["Stall plates not allowed", "Other rejection of shops", "Two plates stick on shop"]
LIVE = Path("training/data/spot_eval/live")
idn = lambda f: (re.search(r"[A-Z]\d{3,7}", os.path.basename(f).replace("HPSBA", "")) or [os.path.basename(f)])[0]


def main():
    from house_checker import HouseDoorChecker
    random.seed(4)
    shops = [p for d in SHOP_DIRS for p in pairs_in(glob.glob(str(H / d / "*")))]
    acc = random.sample(pairs_in([f for d in ("Accept", "Acc", "Accept-", "accept--") for f in glob.glob(str(DATA / d / "*"))]), 500)
    with ProcessPoolExecutor(10) as ex:
        q = dict(ex.map(qr_width, sorted({f for p in shops + acc for f in p}), chunksize=8))
    prop = lambda p: min(p, key=lambda f: q[f])  # the property photo has the smaller QR code
    rows = [(prop(p), 1.0, "shop") for p in shops] + [(str(f), 0.0, "live") for f in sorted(LIVE.glob("*_HouseImage.jpg"))] \
        + [(prop(p), 0.0, "accepted") for p in acc]
    h = HouseDoorChecker()
    X = np.stack([h.embed(f) for f, _, _ in rows]).astype(np.float32); y = np.array([r[1] for r in rows], np.float32)
    g = np.array([r[2] for r in rows]); ids = [idn(r[0]) for r in rows]
    B = sorted({i[:-2] for i in ids}); random.Random(2).shuffle(B); F = {b: n % 5 for n, b in enumerate(B)}; fold = np.array([F[i[:-2]] for i in ids])
    s = np.zeros(len(y))
    for z in range(5):
        s[fold == z] = score(X[fold == z], fit(X[fold != z], y[fold != z]))
    for t in (.3, .5, .7, .8, .9):
        print(f"shop>={t}: " + ", ".join(f"{k} {int((s[g == k] >= t).sum())}/{int((g == k).sum())}" for k in ("shop", "live", "accepted")))
    print("live flagged at 0.5:", [(ids[i], round(float(s[i]), 2)) for i in np.flatnonzero((g == "live") & (s >= .5))])
    print("F543074 etc:", [(ids[i], round(float(s[i]), 2)) for i in range(len(ids)) if ids[i] in ("F543074", "C3085", "F542388", "F542390", "F543021")])
    pickle.dump((rows, s), open("training/data/house_eval/shop_cv.pkl", "wb"))
    w, b = fit(X, y)
    os.makedirs("models/shop_check", exist_ok=True)
    json.dump({"weights": w.tolist(), "bias": b, "threshold": 0.5, "features": "CLIP(property)"}, open("models/shop_check/probe.json", "w"))
    print("saved models/shop_check/probe.json")


if __name__ == "__main__":
    main()
