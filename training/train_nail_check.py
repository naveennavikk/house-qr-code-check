"""Train the nail checks (nail_check.py): models/nail_sides.pt and models/nail_barcode.pt.

Input: straightened plate crops cached by training/data/nail_check/plates.py
(nail_check.plate_crop) in training/data/nail_check/plates/<group>/<house>__<hash>.png and
the reviewed lists in training/data/nail_check/lists.py. Plates with a missing nail are also
made by combining strips of nailed and of empty plates; nails on the barcode by pasting nail
heads of other plates onto clean codes.

    .venv/bin/python training/train_nail_check.py sides|barcode [--cv]

Run on the GPU with the API server stopped.
"""
import argparse, glob, os, pickle, random, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"training/data/nail_check"), str(ROOT/"training")]
import lists; from nail_check import barcode_image, side_strips, sides_image, MODEL_SIDE
D = ROOT/"training/data/nail_check"; house = lambda p: os.path.basename(p).split("__")[0]; key = lambda p: os.path.basename(p)[:-4]
isin = lambda p, L: house(p) in L or key(p) in L
load = lambda p: cv2.imread(p)  # BGR throughout

def groups():
    g = {"flat": [], "loose": [], "missing": [], "none": []}; seen = set()
    for d, c in (("ok", "flat"), ("bad", "loose"), ("bad2", "loose"), ("accepted", "flat")):
        for p in sorted(glob.glob(f"{D}/plates/{d}/*.png")):
            if key(p) in seen or isin(p, lists.SKIP): continue
            seen.add(key(p)); g["none" if isin(p, lists.NONE) else "missing" if isin(p, lists.ONE) else "flat" if isin(p, getattr(lists, "FLAT", [])) else "loose" if isin(p, getattr(lists, "LOOSE", [])) else c].append(p)
    return g

def photo(im, rng, shift=.05):
    h, w = im.shape[:2]; A = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-5, 5), rng.uniform(.92, 1.08)); A[:, 2] += rng.uniform(-shift, shift, 2)*(w, h)
    im = cv2.warpAffine(im, A, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .5: f = rng.uniform(.4, .95); im = cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < .2: im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.6, 1.6))
    im = im.astype(np.float32); m = im.mean(); im = (im-m)*rng.uniform(.75, 1.25)+m*rng.uniform(.65, 1.25)
    return np.clip(im*rng.uniform(.92, 1.08, 3)+rng.normal(size=im.shape)*rng.uniform(0, 4), 0, 255).astype(np.uint8)

def make(job):
    kind, srcs, out, seed = job; rng = np.random.default_rng(seed)
    if kind == "sides": l, r = side_strips(load(srcs[0]))[0], side_strips(load(srcs[1]))[1]; im = sides_image(photo(l, rng), photo(r, rng))
    elif kind == "pull":
        s = list(side_strips(load(srcs[0]))); i = int(rng.random() < .5)
        s[i] = pull(s[i], rng)
        if rng.random() < .35: s[1-i] = pull(s[1-i], rng)
        im = sides_image(photo(s[0], rng), photo(s[1], rng)) if pulled(srcs[0]) else None
        if im is None: return
    elif kind == "code": im = photo(barcode_image(load(srcs[0])), rng, .03)
    else:
        im = barcode_image(load(srcs[0]))
        for _ in range(1 if rng.random() < .8 else 2): im = paste(im, srcs[1], rng)
        im = photo(im, rng, .03)
    cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 97))])

def circle(im):
    """(x, y, r) of the nail head on a strip, or None."""
    g = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 3); h = g.shape[0]; a = int(h*.3); z = cv2.HoughCircles(g[a:int(h*.75)], cv2.HOUGH_GRADIENT, 1.2, 40, param1=110, param2=18, minRadius=9, maxRadius=17)
    if z is None: return None
    x, y, r = z[0][0]; return float(x), float(y+a), float(r)

def pulled(p): return all(circle(s) for s in side_strips(load(p)))

def pull(im, rng):
    """Artificial loose nail: the head moved away from its hole, with the shaft showing."""
    c = circle(im)
    if c is None: return im
    x, y, r = c; h, w = im.shape[:2]; R = int(r+4); x0, y0 = int(round(x)), int(round(y))
    if x0-R < 0 or y0-R < 0 or x0+R >= w or y0+R >= h: return im
    hd = im[y0-R:y0+R+1, x0-R:x0+R+1].copy(); o = im.copy().astype(np.float32); yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ring = im[(np.hypot(xx-x, yy-y) > r+3) & (np.hypot(xx-x, yy-y) < r+8)]; plate = np.median(ring, axis=0)
    m = np.clip(r+2.5-np.hypot(xx-x, yy-y), 0, 1)[..., None]; o = o*(1-m)+plate*m
    ang = rng.uniform(0, 2*np.pi); L = rng.uniform(.9, 2.9)*r; dx, dy = np.cos(ang), np.sin(ang); ex, ey = x+L*dx, y+L*dy
    hw = r*rng.uniform(.38, .6); hole = r*rng.uniform(.5, .95)
    m = np.clip(hole-np.hypot(xx-x, yy-y)+.5, 0, 1)[..., None]*rng.uniform(.5, 1); o = o*(1-m)+plate*rng.uniform(.1, .5)*m
    if rng.random() < .6:   # shadow of the shaft on the plate
        sx, sy = rng.uniform(-.8, .8, 2)*r; t = np.clip(((xx-x-sx)*dx+(yy-y-sy)*dy)/L, 0, 1.2); d = np.hypot(xx-x-sx-t*L*dx, yy-y-sy-t*L*dy); m = np.clip((hw*1.5-d)/3, 0, 1)[..., None]*rng.uniform(.2, .6); o *= 1-m
    t = np.clip(((xx-x)*dx+(yy-y)*dy)/L, 0, 1); v = -(xx-x)*dy+(yy-y)*dx; d = np.hypot(xx-x-t*L*dx, yy-y-t*L*dy); m = np.clip(hw-d+.5, 0, 1)[..., None]
    shade = rng.uniform(70, 190)*(1+.55*np.cos((v/hw-rng.uniform(-.6, .6))*2.2))*(1+rng.uniform(0, .25)*np.sin(t*L*rng.uniform(.8, 1.6))); o = o*(1-m)+np.clip(shade, 15, 250)[..., None]*rng.uniform(.93, 1.07, 3)*m
    q = rng.uniform(.55, 1); A = cv2.getRotationMatrix2D((R, R), 0, 1); n = 2*R+1; big = cv2.resize(hd, None, fx=rng.uniform(1, 1.2), fy=rng.uniform(1, 1.2)); big = cv2.resize(big, (n, n))
    px, py = np.float32(xx-ex), np.float32(yy-ey); u = (px*dx+py*dy)/q; vv = -px*dy+py*dx; hx, hy = u*dx-vv*dy, u*dy+vv*dx; src = cv2.remap(big, np.float32(hx+R), np.float32(hy+R), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    m = np.clip(r-np.hypot(hx, hy)+.7, 0, 1)[..., None]; o = o*(1-m)+src*rng.uniform(.75, 1.15)*m
    return np.clip(o, 0, 255).astype(np.uint8)

def head(p):
    """Nail head on the left strip of a nailed plate: (patch, radius) or None."""
    im = side_strips(load(p))[0]; g = cv2.medianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 3); h, w = g.shape; c = im[int(h*.3):int(h*.8)]; g = g[int(h*.3):int(h*.8)]
    z = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.2, 40, param1=110, param2=18, minRadius=9, maxRadius=17)
    if z is None: return None
    x, y, r = z[0][0]; a, b, q = int(round(x)), int(round(y)), int(round(r))+5
    if a-q < 0 or b-q < 0 or a+q >= w or b+q >= g.shape[0]: return None
    d = g[b-3:b+4, a-3:a+4]; ring = np.concatenate([g[b-q], g[b+q]])
    if g[b-q+5:b+q-4, a-q+5:a+q-4].std() < 9 and abs(float(d.mean())-float(np.median(ring))) < 22: return None   # empty printed circle
    return c[b-q:b+q+1, a-q:a+q+1], r

def paste(im, p, rng):
    h = head(p); H, W = im.shape[:2]
    if h is None: return im
    k, r = h; s = rng.uniform(1.0, 1.35)*H/(1.16*228.6); k = cv2.resize(k, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); r *= s; n = k.shape[0]
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n/2, n/2), rng.uniform(0, 360), 1), (n, n), borderMode=cv2.BORDER_REPLICATE)
    lo, hi = .075*W, .925*W; cx, cy = rng.uniform(lo+2, hi-2), rng.uniform(lo+2, hi-2)
    if rng.random() < .3: cx = lo+rng.uniform(.1, .9)*r
    x, y = int(cx-n/2), int(cy-n/2)
    if x < 0 or y < 0 or x+n > W or y+n > H: return im
    yy, xx = np.mgrid[:n, :n]; m = np.clip((r+1-np.hypot(xx-n/2, yy-n/2))/1.8, 0, 1)[..., None]; roi = im[y:y+n, x:x+n].astype(np.float32); o = im.copy()
    if rng.random() < .5:   # soft shadow beside the head
        sh = np.clip((r+3-np.hypot(xx-n/2-rng.uniform(-3, 3), yy-n/2-rng.uniform(0, 4)))/4, 0, 1)[..., None]*rng.uniform(.2, .6); roi = roi*(1-sh)
    o[y:y+n, x:x+n] = np.clip(roi*(1-m)+k*rng.uniform(.8, 1.15)*m, 0, 255).astype(np.uint8); return o

def build(out, kind, g, seed):
    shutil.rmtree(out, ignore_errors=True); rng = random.Random(seed); jobs = []
    def add(s, c, k, srcs):
        (out/s/c).mkdir(parents=True, exist_ok=True); jobs.append((k, srcs, str(out/s/c/f"{len(jobs)}.jpg"), seed*1000003+len(jobs)))
    if kind == "sides":
        flat, loose, none = g["flat"], g["loose"], g["none"]
        N = 3500
        for i in range(N): p = flat[i % len(flat)]; add("train", "flat", "sides", (p, p if rng.random() < .7 else rng.choice(flat)))
        for i in range(N): p = loose[i % len(loose)]; add("train", "loose", "sides", (p, p if rng.random() < .75 else rng.choice(loose)))
        for i in range(2600): add("train", "loose", "pull", (flat[(i*7) % len(flat)],))
        for i in range(N//3): p = none[i % len(none)]; add("train", "none", "sides", (p, p if rng.random() < .4 else rng.choice(none)))
        for i in range(N//4): a, b = rng.choice(flat), rng.choice(none); add("train", "missing", "sides", (a, b) if i % 2 else (b, a))
        for i in range(N//20): p = g["missing"][i % len(g["missing"])]; add("train", "missing", "sides", (p, p))
        for c in ("flat", "loose", "none"): [add("val", c, "sides", (p, p)) for p in rng.sample(g[c], min(40, len(g[c])))]
        [add("val", "missing", "sides", (rng.choice(flat), rng.choice(none))) for _ in range(20)]
    else:
        neg, pos, donors = g["clear"], g["nail"], [p for p in g["donor"] if head(p) is not None]; print("nail heads", len(donors), flush=True)
        for i in range(5000): add("train", "clear", "code", (neg[i % len(neg)],))
        for i in range(3800): add("train", "nail", "paste", (neg[rng.randrange(len(neg))], rng.choice(donors)))
        for i in range(1200): add("train", "nail", "code", (pos[i % len(pos)],))
        [add("val", "clear", "code", (p,)) for p in rng.sample(neg, 60)]; [add("val", "nail", "paste", (rng.choice(neg), rng.choice(donors))) for _ in range(60)]
    with ProcessPoolExecutor(12) as e: list(e.map(make, jobs, chunksize=64))

def train(data, name, epochs):
    from ultralytics import YOLO
    YOLO("yolo11s-cls.pt").train(data=str(data), epochs=epochs, imgsz=MODEL_SIDE, batch=64, device=0, workers=8, project=str(ROOT/"training/runs/nail_check"), name=name, exist_ok=True, plots=False, amp=False,
        seed=42, fliplr=0., flipud=0., scale=.08, erasing=0., auto_augment=None, verbose=False)
    return ROOT/f"training/runs/nail_check/{name}/weights/last.pt"

def score(w, ps, kind):
    from ultralytics import YOLO
    m = YOLO(str(w)); o = {}
    for p in ps:
        a = load(p); x = m.predict(sides_image(*side_strips(a)) if kind == "sides" else barcode_image(a), imgsz=MODEL_SIDE, device=0, verbose=False)[0]; o[p] = {x.names[i]: float(v) for i, v in enumerate(x.probs.data.tolist())}
    return o

def barcode_groups():
    g = groups(); pos = [p for p in sorted(glob.glob(f"{D}/plates/*/*.png")) if "/barcode/" in p or isin(p, getattr(lists, "BARCODE", []))]
    h = {house(p) for p in pos}; skip = getattr(lists, "BARCODE_SKIP", [])
    neg = [p for c in g.values() for p in c if house(p) not in h and not isin(p, skip)]
    return {"nail": [p for p in pos if not isin(p, skip)], "clear": neg, "donor": [p for p in glob.glob(f"{D}/plates/ok/*.png")]+[p for p in g["flat"] if "/accepted/" in p][:500]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=["sides", "barcode"]); ap.add_argument("--cv", action="store_true"); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--folds", type=int, default=4); a = ap.parse_args()
    g = groups() if a.kind == "sides" else barcode_groups(); print({k: len(v) for k, v in g.items()}, flush=True)
    if a.cv:
        hs = sorted({house(p) for v in g.values() for p in v}); random.Random(0).shuffle(hs); fold = {h: i % a.folds for i, h in enumerate(hs)}; res = {}
        rare = [c for c in ("missing", "none", "nail", "loose") if c in g]
        for c in rare: [fold.__setitem__(h, i % a.folds) for i, h in enumerate(sorted({house(p) for p in g[c]}))]
        extra = [p for d in ("live", "gap", "stick", "put", "plain", "r1", "washroom", "damage", "barcode") for p in glob.glob(f"{D}/plates/{d}/*.png")]; ex = []
        for k in range(a.folds):
            build(D/"fold", a.kind, {c: [p for p in v if fold[house(p)] != k] for c, v in g.items()}, k+1); w = train(D/"fold", f"{a.kind}{k}", a.epochs)
            res.update(score(w, [p for v in g.values() for p in v if fold[house(p)] == k], a.kind)); ex.append(score(w, extra, a.kind)); print("fold", k, flush=True)
            pickle.dump((g, res, ex), open(D/f"cv_{a.kind}.pkl", "wb"))
        for c, v in g.items():
            t = [max(res[p], key=res[p].get) for p in v if p in res]; print(c, len(v), {x: t.count(x) for x in sorted(set(t))})
    else:
        build(D/"final", a.kind, g, 99); shutil.copy(train(D/"final", a.kind, a.epochs), ROOT/f"models/nail_{a.kind}.pt"); print("saved", a.kind)
    print("FINISHED")
