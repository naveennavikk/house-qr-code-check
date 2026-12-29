"""Train the stick check (models/stick_check/probe.json): a glued plate (no nails) on a surface
where gluing is not accepted, mainly corrugated tin-sheet house walls ("Please stick the plate properly.").

Positives: QR photos of the "Stick plate properly" folders (one per house).
Negatives: Accept-folder QR photos whose plate has no nails (glued on shutters, boards, counters,
glass and tiles, which is accepted), plus a sample of nailed Accept plates.

Features: CLIP embedding (house checker encoder) of the property photo. The QR photo's surface
features (plate greyed out) were tried first, but in close-ups tin sheet, shutters and painted
boards look alike (street-grouped CV: 20/51 caught for 29/724 Accept plates flagged at 0.8);
the property photo separates a tin-sheet house from a shop. A class-balanced logistic regression
is fitted; 5-fold cross-validation grouped by street block (house number // 100) is reported first.
In use the rule only applies when the nail check finds no nails and the plate is not on a wall,
and not when the shutter check puts the plate on a shutter (>= 0.8).

    python training/train_stick_check.py [--save]     # features (cached), CV; --save fits and saves
Run on the GPU with the API server stopped.
"""
import glob, json, os, pickle, random, re, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import api  # noqa: E402
from nail_check import plate_crop, surface_image, surface_features  # noqa: E402

IM = Path.home() / "Downloads" / "Images for qr plate and qr plate house"
STICK_DIRS = [IM / "Rejection plate photos 1/Stick plate properly", IM / "rejection rules data train/Stick plate properly",
              IM / "BHIWANDI/BHIWANDI/Stick plate properly", IM / "New folder/Stick plate properly",
              IM / "SOLAPUR/SOLAPUR/STICK PLATE PROPERLY", IM / "Ahilyanagar/Ahilyanagar/STICK PLATE PROPERLY"]
OUT = ROOT / "training/data/stick_check"; OUT.mkdir(parents=True, exist_ok=True)
MODEL = ROOT / "models/stick_check/probe.json"
ID_RE = re.compile(r"HPSBA[- ]*([A-Z]\d+)")
EXT = (".jpg", ".jpeg", ".png", ".jfif")


def house(f):
    m = ID_RE.search(os.path.basename(f)); return m and m[1]


def load(f):
    return ImageOps.exif_transpose(Image.open(f)).convert("RGB")


def stick_qr_photos():
    """The QR photo of each stick-folder house: the photo with the larger located QR code."""
    groups = {}
    for d in STICK_DIRS:
        for f in glob.glob(str(d) + "/*"):
            h = house(f)
            if h and f.lower().endswith(EXT) and "Copy" not in f: groups.setdefault(h, set()).add(f)
    out = []
    for h, fs in sorted(groups.items()):
        best = max(fs, key=lambda f: api.located_qr_fraction(api.get_matcher(), load(f)))
        out.append((h, best))
    return out


def features(f):
    """(surface features, nail side scores, wall probability) of one QR photo, or None."""
    try:
        ref = load(f)
    except Exception:
        return None
    box = api.qr_box(api.get_matcher(), ref)
    if box is None:
        return None
    checker = api.get_nail_checker(); hc = api.get_house_checker()
    sides, _ = checker.check(plate_crop(ref, box))
    return surface_features(hc, surface_image(ref, box)), sides, checker.wall_probability(hc, ref, box)


def collect():
    cache = OUT / "feats.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    nails = pickle.load(open(Path.home() / ".cache/qr-plate-scratch/nail_scores.pkl", "rb"))["accept"]
    glued = [r[0] for r in nails if r[1]["none"] >= api.NAILS_NONE_THRESHOLD]
    nailed = [r[0] for r in nails if r[1]["none"] < api.NAILS_NONE_THRESHOLD]
    random.seed(4); neg = [(house(f), f) for f in glued + random.sample(nailed, 600)]
    pos = stick_qr_photos(); rows = []
    for i, (label, items) in enumerate(((1, pos), (0, neg))):
        for j, (h, f) in enumerate(items):
            r = features(f)
            if r: rows.append((label, h, f) + r)
            if j % 100 == 0: print(label, j, len(items), flush=True)
    pickle.dump(rows, open(cache, "wb")); return rows


sys.path.insert(0, str(ROOT / "training"))
from train_under_construction import fit as fit_probe, score  # noqa: E402  (class-balanced logistic regression)


def property_photo(label, h, f):
    if label == 0:
        return f[:-5] + "-House.jpeg"
    other = [g for g in glob.glob(os.path.dirname(f) + "/*")
             if g != f and re.search(r"HPSBA[- ]*" + h + r"\b", os.path.basename(g)) and "Copy" not in g]
    return other[0] if other else None


def property_embeddings(rows):
    """CLIP embedding (house checker encoder) of each row's property photo, by QR photo path."""
    cache = OUT / "prop.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    hc = api.get_house_checker(); P = {}
    for r in rows:
        h = property_photo(r[0], r[1], r[2])
        if h and os.path.exists(h) and r[2] not in P:
            try: P[r[2]] = hc.embed(load(h))
            except Exception: pass
    pickle.dump(P, open(cache, "wb")); return P


def shutter_scores(keep, glued):
    """Plate-on-shutter score (shutter_check) of the glued off-wall rows."""
    cache = OUT / "shutter.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    sc = api.get_shutter_checker(); S = {}
    for r, g in zip(keep, glued):
        if g:
            im = load(property_photo(r[0], r[1], r[2])); box = api.property_plate(im)[0]
            S[r[2]] = sc.on_shutter(im, box) if box is not None else None
    pickle.dump(S, open(cache, "wb")); return S


def main():
    """The property photo decides (it shows a tin-sheet house or a shop); the QR photo only
    tells whether the plate is glued off a wall, which is where the rule applies."""
    rows = collect(); P = property_embeddings(rows); seen = set(); keep = []
    for r in rows:  # one row per house and label (the Accept folders hold copies)
        if r[2] in P and (r[0], r[1]) not in seen: seen.add((r[0], r[1])); keep.append(r)
    X = np.array([P[r[2]] for r in keep], dtype=np.float32); y = np.array([r[0] for r in keep])
    glued = np.array([r[4]["none"] >= api.NAILS_NONE_THRESHOLD and r[5] < api.NAIL_WALL_THRESHOLD for r in keep])
    # 5-fold CV grouped by street block (house number // 100): neighbours look alike.
    block = np.array([r[1][0] + str(int(r[1][1:]) // 100) for r in keep]); uniq = sorted(set(block))
    random.seed(1); random.shuffle(uniq); fold = {b: i % 5 for i, b in enumerate(uniq)}
    F = np.array([fold[b] for b in block]); p = np.zeros(len(y))
    for k in range(5):
        p[F == k] = score(X[F == k], fit_probe(X[F != k], y[F != k]))
    S = shutter_scores(keep, glued)
    print(f"houses {len(keep)}: stick {int(y.sum())} (glued off-wall {int((glued & (y == 1)).sum())}), "
          f"Accept {int((y == 0).sum())} (glued off-wall {int((glued & (y == 0)).sum())})")
    for t in (0.8, 0.85, 0.9, 0.95):
        for smax in (0.8, 2):
            hit = (p >= t) & np.array([S.get(r[2]) is None or S[r[2]] < smax for r in keep]) & glued
            print(f"  t={t} shutter<{smax}: stick caught {int((hit & (y == 1)).sum())}/{int((glued & (y == 1)).sum())}"
                  f" | Accept flagged {int((hit & (y == 0)).sum())}/{int((glued & (y == 0)).sum())}")
    pickle.dump(dict(p=p, y=y, glued=glued, files=[r[2] for r in keep]), open(OUT / "cv.pkl", "wb"))
    if "--save" in sys.argv:
        w, b = fit_probe(X, y); MODEL.parent.mkdir(exist_ok=True)
        json.dump(dict(coef=w.tolist(), intercept=b, version=1, threshold=0.9, shutter_max=0.8,
                       note="property photo of a glued (no nails), off-wall plate shows a house where gluing is "
                            "not accepted (mainly tin-sheet houses); see training/train_stick_check.py"),
                  open(MODEL, "w"))
        print("saved", MODEL)


if __name__ == "__main__":
    main()
