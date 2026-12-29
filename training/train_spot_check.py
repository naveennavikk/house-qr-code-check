"""Train the plate location check (models/spot_check/probe.json).

Tells a plate on an unsuitable spot (tree, pole, shop counter, banner, fence or gate slats,
shutter, temple) from a plate on a house wall, gate post or door. Same recipe as
train_under_construction.py: CLIP embeddings of both photos, joined, and a logistic regression.

Positives: the pairs of the "REMOVE PLATES" folder that clearly show such a spot (BAD, picked
by eye; the folder also holds ordinary walls and doors) and the banner pairs.
Negatives: accepted pairs, and live pairs of the house API (training/data/spot_eval/live) that
were accepted or wrongly rejected with "remove the plate" (training/data/spot_eval/before.pkl).

A second probe on the QR photo alone (models/spot_check/closeup.json) is saved too: the property
photo of a shop (signboards) looks like a bad spot even when the plate is on the plain wall
beside the door (F543026), and the app counts a bad spot only if both probes agree.

    python training/train_spot_check.py      # cross-validation, then the final fit

Run on the GPU with the API server stopped.
"""
import glob, json, os, pickle, random, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "training")]; os.chdir(ROOT)
from train_under_construction import DATA, fit, pairs_in, qr_width, score  # noqa: E402

BAD = """A232416 A245200 A250472 A250697 A253927 A256205 A256220 A256221 A461312 A472787 A473513 A474001 A474277 A478940
A481982 A482012 A482337 A483139 A487513 A491495 A491971 A502213 G587271 G587350 G587406 H290664 H348868 H375361 I24948
I58516 I83357 I83674""".split()
LIVE_UNSURE = "F392895 F543023 F543070".split()   # shutter, shop counter, pole: left out
LIVE_GOOD = "F543026 F542314".split()   # plate on the plain wall of a shop: a good spot (December 2026)
ident = lambda p: re.search(r"[A-Z]\d{3,7}", os.path.basename(p[0]))[0]

def main():
    random.seed(3); D = ROOT / "training/data/spot_eval"
    remove = pickle.load(open(D / "remove_pairs.pkl", "rb"))
    banner = pairs_in(glob.glob(str(ROOT / "training/data/banner_check/positives/**/*"), recursive=True))
    pos = {h: (a, b) for a, b, h in remove if h in BAD}
    for p in banner: pos.setdefault(ident(p), tuple(p))
    live = [n for n, r, _, _ in pickle.load(open(D / "before.pkl", "rb")) if (r == "ACCEPTED" or r.startswith("Please remove the QR") or n[6:] in LIVE_GOOD) and n[6:] not in LIVE_UNSURE]
    wrong = {n[6:] for n, r, _, _ in pickle.load(open(D / "before.pkl", "rb")) if r.startswith("Please remove the QR")} | set(LIVE_GOOD)
    accepted = pairs_in([f for d in ("Accept", "Acc", "Accept-", "accept--") for f in glob.glob(str(DATA / d / "*"))])
    accepted = random.sample([p for p in accepted if ident(p) not in pos], 1200)
    rest = {h: (a, b) for a, b, h in remove if h not in pos}
    qr = {}
    with ProcessPoolExecutor(10) as ex: qr = dict(ex.map(qr_width, sorted({f for p in [*accepted, *[list(v) for v in pos.values()]] for f in p}), chunksize=16))
    order = lambda p: tuple(p) if qr[p[0]] >= qr[p[1]] else (p[1], p[0])
    L = str(D / "live/%s_%s.jpg")
    rows = [(1, h, *order(p)) for h, p in pos.items()] + [(0, ident(p), *order(p)) for p in accepted] + [(0, n[6:], L % (n, "QRCodeImage"), L % (n, "HouseImage")) for n in live]
    from house_checker import HouseDoorChecker
    enc = HouseDoorChecker(); emb = lambda a, b: np.concatenate([enc.embed(a), enc.embed(b)]).astype(np.float32)
    X = np.stack([emb(a, b) for _, _, a, b in rows]); y = np.array([r[0] for r in rows], float); ids = [r[1] for r in rows]
    R = np.stack([emb(a, b) for a, b in rest.values()])
    # Neighbouring houses (same ID apart from the last two digits) stay in the same fold.
    blocks = sorted({i[:-2] for i in ids}); random.shuffle(blocks); fold = {b: i % 5 for i, b in enumerate(blocks)}; f = np.array([fold[i[:-2]] for i in ids]); s = np.zeros(len(y)); r = np.zeros(len(R))
    for k in range(5): wb = fit(X[f != k], y[f != k]); s[f == k] = score(X[f == k], wb); r += score(R, wb) / 5
    w = np.array([i in wrong for i in ids]) & (y == 0); lv = np.array(["/live/" in a[2] for a in rows]) & ~w & (y == 0); ac = (y == 0) & ~w & ~lv; cv = {}
    for t in (.2, .3, .4, .5, .6, .7, .8, .9):
        cv[str(t)] = c = {k: [int((s[m] >= t).sum()), int(m.sum())] for k, m in (("bad spots", y == 1), ("live wrong remove", w), ("live accepted", lv), ("accepted", ac))}; print(t, c, "rest of folder", int((r >= t).sum()), len(r), flush=True)
    print("missed bad", [(i, round(float(a), 2)) for i, a, b in zip(ids, s, y) if b and a < .5]); print("flagged live", [(i, round(float(a), 2)) for i, a, b in zip(ids, s, w | lv) if b and a >= .3]); print("C3360/1 and shop walls", [(i, round(float(a), 2)) for i, a in zip(ids, s) if i in ("C3360", "C3361", *LIVE_GOOD)])
    pickle.dump((ids, s, y, list(rest), r), open(D / "cv.pkl", "wb"))
    d = X.shape[1] // 2; c = np.zeros(len(y))  # the first half of each row is the QR photo's embedding
    for k in range(5): c[f == k] = score(X[f == k, :d], fit(X[f != k, :d], y[f != k]))
    for t in (.1, .15, .2):
        m = (s >= .2) & (c >= t); print(f"both >= 0.2 and close-up >= {t}:", {k: [int(m[q].sum()), int(q.sum())] for k, q in (("bad spots", y == 1), ("live wrong remove", w), ("live accepted", lv), ("accepted", ac))}, flush=True)
    wc, bc = fit(X[:, :d], y)
    (ROOT / "models/spot_check/closeup.json").write_text(json.dumps({"weights": wc.tolist(), "bias": bc, "threshold": .2, "features": "CLIP(reference)"}))
    wt, b = fit(X, y); out = ROOT / "models/spot_check/probe.json"; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"weights": wt.tolist(), "bias": b, "threshold": .5, "features": "concat(CLIP(reference), CLIP(property))", "positive_pairs": int(y.sum()), "negative_pairs": int((y == 0).sum()), "cv": cv})); print("saved", out)

if __name__ == "__main__":
    main()
