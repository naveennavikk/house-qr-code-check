"""Train models/nail_surface.json: is the plate fixed on a wall (needs nails) or on a door, board, metal, tiles...?

Features: CLIP embeddings (house checker) of the QR photo with the plate greyed out, whole and in
quarters. Wall = photos of nailed plates and of rejected plates without nails; other = accepted
plates without nails. Also live photos of the house API (training/data/spot_eval/live): plates
without nails on doors (other), nailed plates and LIVE_WALL (wall). 5-fold check by street block, then a final fit. Run after training/train_nail_check.py data exists.
"""
import sys, glob, json, os, random; from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"training")]
import train_nail_check as T
from house_checker import HouseDoorChecker
from nail_check import surface_features
h = HouseDoorChecker(device="cuda:0"); B = ROOT/"training/data/nail_check/background"; g = T.groups()
rows = []
for c, ps in g.items():
    for p in ps:
        f = B/f"{T.key(p)}.jpg"
        if f.exists(): rows.append((p, c, 0 if c == "none" and "/accepted/" in p else 1))
X = np.stack([surface_features(h, Image.open(B/f"{T.key(p)}.jpg")) for p, _, _ in rows]); y = np.array([r[2] for r in rows])
# Live photos; nail classes and labels from training/data/spot_eval/none.pkl, reviewed by eye.
import pickle; from PIL import ImageOps; from matcher import HybridImageMatcher; from nail_check import surface_image; from plate_id import qr_box
LIVE_WALL = "C3229 C3239 F542912".split(); LIVE_SKIP = "F542314 F542307 F543023".split(); m = HybridImageMatcher(device="cuda:0"); LX = []
for n, sides, _ in pickle.load(open(ROOT/"training/data/spot_eval/none.pkl", "rb")):
    i = n[6:]; none = sides["none"] >= .5 or sides["missing"] >= .9
    if i in LIVE_SKIP or not (none or sides["flat"] >= .8): continue
    im = ImageOps.exif_transpose(Image.open(ROOT/f"training/data/spot_eval/live/{n}_QRCodeImage.jpg")).convert("RGB"); b = qr_box(m, im)
    if b is None: continue
    rows.append((f"{i}__live", "live none" if none else "live nailed", 0 if none and i not in LIVE_WALL else 1)); LX.append(surface_features(h, surface_image(im, b)))
X = np.concatenate([X, np.stack(LX)]); y = np.array([r[2] for r in rows]); print("wall", int(y.sum()), "other", int((1-y).sum()))
def fit(X, y, C=.3):
    X = torch.tensor(X, dtype=torch.float64); t = torch.tensor(y, dtype=torch.float64); w = torch.where(t == 1, .5/t.mean(), .5/(1-t.mean()))
    W = torch.zeros(X.shape[1]+1, dtype=torch.float64, requires_grad=True); o = torch.optim.LBFGS([W], max_iter=300, line_search_fn="strong_wolfe")
    def f():
        o.zero_grad(); z = X@W[:-1]+W[-1]; l = (w*torch.nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none")).mean()+(W[:-1]**2).sum()/(2*C*len(y))*1; l.backward(); return l
    o.step(f); return W.detach().numpy()
hs = sorted({T.house(r[0])[:-2] for r in rows}); random.Random(1).shuffle(hs); fd = {a: i % 5 for i, a in enumerate(hs)}; k = np.array([fd[T.house(r[0])[:-2]] for r in rows])
for C in (.03, .3, 3, 30):
    s = np.zeros(len(y))
    for i in range(5): W = fit(X[k != i], y[k != i], C); s[k == i] = 1/(1+np.exp(-(X[k == i]@W[:-1]+W[-1])))
    ld = np.array([r[1] == "live none" and r[2] == 0 for r in rows]); ln = np.array([r[1] == "live nailed" for r in rows])
    rn = np.array([r[1] == "none" and r[2] == 1 for r in rows]); print("C", C, [(t, "nailed->wall", round(float((s[(y == 1)&~rn] >= t).mean()), 3), "rejected no-nail->wall", int((s[rn] >= t).sum()), int(rn.sum()), "accepted no-nail->wall", int((s[y == 0] >= t).sum()), int((y == 0).sum()), "live door->wall", int((s[ld] >= t).sum()), int(ld.sum()), "live nailed->wall", round(float((s[ln] >= t).mean()), 3)) for t in (.5, .7, .9)])
    if C == 3: np.save(ROOT/"training/data/nail_check/surf_s.npy", s); json.dump([r[0] for r in rows], open(ROOT/"training/data/nail_check/surf_p.json", "w"))
W = fit(X, y, 3); json.dump({"weights": W[:-1].tolist(), "bias": float(W[-1])}, open(ROOT/"models/nail_surface.json", "w")); print("saved")
