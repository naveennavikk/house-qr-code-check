"""Train models/plate_id.pt: is the house ID printed on the QR plate scratched, rubbed, painted over or covered?

Input: straightened crops of the printed line (plate_id.id_strip), cached by
training/make_plate_id_strips.py in training/data/id_check/strips/<group>/<house>__<hash>_<qr width>.png.
Classes: "scratched" (real photos, repeated, plus artificial damage on clean numbers),
"clear" (clean or merely blurry numbers, also with the same damage next to the number)
and "other" (misplaced crops, so that a wrong crop raises no remark).

    .venv/bin/python training/train_plate_id.py --cv     # 5 folds, real scratched houses held out
    .venv/bin/python training/train_plate_id.py          # final model on everything

Run on the GPU with the API server stopped.
"""
import argparse, glob, os, pickle, random, shutil, sys, threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
D = ROOT / "training/data/id_check"; S = D / "strips"; SIDE = 320
# Reviewed by eye: the number is damaged although the photo sits in another folder / the crop missed the number.
EXTRA_SCRATCHED = set((D / "extra_scratched.txt").read_text().split()) if (D / "extra_scratched.txt").exists() else set()
IGNORE = set((D / "ignore.txt").read_text().split()) if (D / "ignore.txt").exists() else set()
house = lambda p: os.path.basename(p).split("__")[0]
key = lambda p: os.path.basename(p).rsplit("_", 1)[0]  # house + photo hash

def text_boxes():
    """OCR box of the number on accepted strips read without any error."""
    f = D / "text_boxes.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    from rapidocr_onnxruntime import RapidOCR
    loc = threading.local()
    def one(p):
        if not hasattr(loc, "e"): loc.e = RapidOCR(intra_op_num_threads=1)
        lines, _ = loc.e(cv2.imread(p))
        for b, t, c in lines or []:
            if t.upper().replace(" ", "").endswith(house(p)) and c > .9:
                b = np.array(b); return p, [int(v) for v in (*b.min(0), *b.max(0))]
    with ThreadPoolExecutor(12) as e: r = dict(x for x in e.map(one, [p for p in sorted(glob.glob(f"{S}/*/*.png")) if "/scratched/" not in p]) if x)
    pickle.dump(r, open(f, "wb")); return r

def mask_blob(rng, w, h, cx, cy, rx, ry, speckle):
    yy, xx = np.mgrid[:h, :w].astype(np.float32); a = rng.uniform(0, 3.14)
    u = (xx-cx)*np.cos(a)+(yy-cy)*np.sin(a); v = -(xx-cx)*np.sin(a)+(yy-cy)*np.cos(a)
    n = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), rng.uniform(1.2, 4)); n /= n.std()+1e-6
    return np.clip((1.1-np.sqrt((u/rx)**2+(v/ry)**2)+n*speckle)*rng.uniform(2, 6), 0, 1)

def damage(im, box, rng, on_text):
    """Scratch / rub / paint / cover part of the digits (on_text) or somewhere beside the number."""
    im = im.astype(np.float32).copy(); h, w = im.shape[:2]; x1, y1, x2, y2 = box; tw, th = x2-x1, y2-y1
    region = im[max(0, y1):y2, max(0, x1):x2].reshape(-1, 3); plate = np.percentile(region, 85, axis=0)
    if on_text: cx, cy = rng.uniform(x1+.42*tw, x2-.03*tw), rng.uniform(y1+.25*th, y2-.25*th)
    else: cx, cy = rng.uniform(10, w-60), (rng.uniform(0, max(1, y1-.9*th)) if rng.random() < .5 else rng.uniform(min(h-2, y2+1.1*th), h))
    kind = rng.choice(["flake", "flake", "chips", "chips", "smear", "streak", "dark", "paint", "nail", "wipe"])
    rx, ry = rng.uniform(.06, .2)*tw, rng.uniform(.4, .95)*th
    if not on_text: ry = min(ry, .55*th); rx = min(rx, .12*tw)
    if kind in ("flake", "wipe"):
        m = mask_blob(rng, w, h, cx, cy, rx, ry, rng.uniform(.25, .9) if kind == "flake" else .1)*rng.uniform(.75, 1)
        fill = plate*rng.uniform(.9, 1.06)+rng.normal(size=(h, w, 1))*rng.uniform(1, 9)
        if rng.random() < .4:   # flaked-off coating also shows dark specks
            sp = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 1.2); fill = np.where((sp > sp.std()*1.6)[..., None], plate*.5, fill)
    elif kind == "chips":   # small chips eating into one to three digits
        m = np.zeros((h, w), np.float32)
        for _ in range(rng.integers(4, 18)):
            c = (int(cx+rng.normal(0, rx*.6)), int(cy+rng.normal(0, ry*.45)))
            cv2.ellipse(m, c, (int(rng.integers(2, 9)), int(rng.integers(2, 7))), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(.7, 1)), -1, cv2.LINE_AA)
        fill = np.ones((h, w, 1))*plate*rng.uniform(.88, 1.06)
    elif kind == "smear":   # rubbed ink: digits dragged and faded
        m = mask_blob(rng, w, h, cx, cy, rx, ry, rng.uniform(.1, .5)); n = int(rng.integers(9, 30)); k = np.zeros((n, n), np.float32); a = rng.uniform(0, 3.14); c = (n-1)/2
        cv2.line(k, (round(c-c*np.cos(a)), round(c-c*np.sin(a))), (round(c+c*np.cos(a)), round(c+c*np.sin(a))), 1, 2)
        f = rng.uniform(.3, .9); fill = cv2.filter2D(im, -1, k/k.sum())*f+plate*(1-f)*rng.uniform(.6, 1)
    elif kind == "streak":
        m = np.zeros((h, w), np.float32); ang = rng.uniform(-1.3, 1.3)
        for _ in range(rng.integers(3, 11)):
            L = rng.uniform(.5, 1.3)*ry; ox, oy = rng.normal(0, rx*.7), rng.normal(0, ry*.3); a = ang+rng.normal(0, .25)
            p = (int(cx+ox-L*np.cos(a)), int(cy+oy-L*np.sin(a))); q = (int(cx+ox+L*np.cos(a)), int(cy+oy+L*np.sin(a)))
            cv2.line(m, p, q, float(rng.uniform(.7, 1)), int(rng.integers(2, 7)), cv2.LINE_AA)
        fill = np.ones((h, w, 1))*plate*(rng.uniform(.85, 1.05) if rng.random() < .75 else rng.uniform(.2, .6))
    elif kind == "dark":
        m = mask_blob(rng, w, h, cx, cy, rx, ry, rng.uniform(.1, .5))*rng.uniform(.7, 1); fill = np.ones((h, w, 1))*plate*rng.uniform(.1, .55)
    elif kind == "paint":
        m = mask_blob(rng, w, h, cx, cy, rx*1.2, ry, rng.uniform(.1, .5))*rng.uniform(.7, 1)
        fill = np.ones((h, w, 1))*rng.uniform(20, 235, 3)
    else:
        r = rng.uniform(.4, .62)*th; yy, xx = np.mgrid[:h, :w]; d = np.hypot(xx-cx, yy-cy); m = np.clip((r-d)/1.5, 0, 1)
        g = rng.uniform(60, 225); tex = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 2.5); tex /= tex.std()
        fill = (g+tex*rng.uniform(8, 30)+(xx-cx)/r*rng.uniform(-30, 30))[..., None]*rng.uniform(.92, 1.08, 3)
    m = m[..., None]; return np.clip(im*(1-m)+fill*m, 0, 255).astype(np.uint8)

def photo(im, rng, strong=False):
    """Camera variation shared by all classes: blur, resolution, light, small misplacement."""
    h, w = im.shape[:2]
    A = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-5, 5), rng.uniform(.9, 1.1)); A[:, 2] += rng.uniform(-14, 14, 2)
    A[0, 1] += rng.uniform(-.25, .25) if rng.random() < .4 else 0   # plate photographed at an angle
    A[0, 2] += (w/2)-(A[0, 0]*w/2+A[0, 1]*h/2+A[0, 2]) if rng.random() < .9 else 0
    im = cv2.warpAffine(im, A, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .6: f = rng.uniform(.28, .9); im = cv2.resize(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < (.9 if strong else .3):
        n = int(rng.integers(5, 22 if strong else 9)); k = np.zeros((n, n), np.float32); a = rng.uniform(0, 3.14); c = (n-1)/2
        cv2.line(k, (round(c-c*np.cos(a)), round(c-c*np.sin(a))), (round(c+c*np.cos(a)), round(c+c*np.sin(a))), 1, 1); im = cv2.filter2D(im, -1, k/k.sum())
    if rng.random() < (.7 if strong else .25): im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.8, 5 if strong else 2))
    im = im.astype(np.float32)*rng.uniform(.6, 1.2)*rng.uniform(.92, 1.08, 3)+rng.uniform(-12, 12)
    return np.clip(im+rng.normal(size=im.shape)*rng.uniform(0, 5), 0, 255).astype(np.uint8)

def make(job):
    src, box, cls, mode, out, seed = job; rng = np.random.default_rng(seed); im = cv2.imread(src)
    if mode in ("on", "beside"):
        for _ in range(rng.integers(1, 3)): im = damage(im, box, rng, mode == "on")
    if mode == "other": im = cv2.resize(np.roll(im, int(rng.integers(90, 130)), 0)[:rng.integers(60, 224), :rng.integers(120, 448)], (448, 224)) if rng.random() < .3 else cv2.resize(im, (448, 224))
    if mode != "asis": im = photo(im, rng, mode == "blur")
    cv2.imwrite(out, cv2.resize(im, (SIDE, SIDE), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])

def groups():
    a = [p for p in sorted(glob.glob(f"{S}/*/*.png")) if key(p) not in IGNORE]
    pos = [p for p in a if "/scratched/" in p or key(p) in EXTRA_SCRATCHED]; ph = {house(p) for p in pos}
    neg = [p for p in a if p not in pos and house(p) not in ph]
    return pos, [p for p in neg if "/accepted/" in p], [p for p in neg if "/accepted/" not in p]

def others(n):
    """Crops that do not show the number: wall, QR code, other print."""
    o = D / "other"
    if not o.exists():
        o.mkdir(); import re
        ps = [p for p in glob.glob(str(ROOT/"training/data/prepared_v6/train/Accept+/*.jpg")) if "_copy" not in p]; random.Random(4).shuffle(ps)
        from matcher import HybridImageMatcher as M
        from plate_id import _plausible
        for i, p in enumerate(ps[:500]):
            im = Image.open(p).convert("RGB"); g = np.asarray(im); b = M._find_qr_boxes_uncached(None, g)
            b = [q for q in b if _plausible(q, *im.size)]
            if not b: continue
            x1, y1, x2, y2 = map(int, b[0]); w = x2-x1; r = random.Random(i)
            dx, dy = r.choice([(-.1, 0), (.05, .5), (0, -1.2), (0, 1.4), (-1, .4), (1, 1.1), (1, -.8), (.4, .4)])
            c = im.crop((int(x1+dx*w), int(y1+dy*w), int(x1+(dx+.84)*w), int(y1+(dy+.42)*w)))
            c.resize((448, 224)).save(o/f"{i}.png")
    return sorted(map(str, o.glob("*.png")))[:n]

def build(out, pos, acc, rest, boxes, seed):
    shutil.rmtree(out, ignore_errors=True); rng = random.Random(seed); jobs = []
    def add(split, cls, src, mode, box=None):
        d = out/split/cls; d.mkdir(parents=True, exist_ok=True); n = len(jobs); jobs.append((src, box, cls, mode, str(d/f"{n}.jpg"), seed*1000003+n))
    for p in pos: [add("train", "scratched", p, "photo") for _ in range(40)]
    clean = [p for p in acc+rest if p in boxes]
    for p in clean:
        [add("train", "scratched", p, "on", boxes[p]) for _ in range(3)]
        add("train", "clear", p, "beside", boxes[p])
    for p in acc: add("train", "clear", p, "photo"); add("train", "clear", p, "blur")
    for p in rest: [add("train", "clear", p, "photo") for _ in range(3)]
    for p in others(500): add("train", "other", p, "other"); add("train", "other", p, "other")
    for p in rng.sample(clean, 60): add("val", "scratched", p, "on", boxes[p]); add("val", "clear", p, "photo")
    for p in others(30): add("val", "other", p, "other")
    with ProcessPoolExecutor(12) as e: list(e.map(make, jobs, chunksize=64))
    return len(jobs)

def train(data, name, epochs):
    from ultralytics import YOLO
    YOLO("yolo11s-cls.pt" if not (ROOT/"training/yolo11s-cls.pt").exists() else str(ROOT/"training/yolo11s-cls.pt")).train(
        data=str(data), epochs=epochs, imgsz=SIDE, batch=64, device=0, workers=8, project=str(ROOT/"training/runs/plate_id"), name=name, exist_ok=True,
        plots=False, amp=False, seed=42, fliplr=0.0, flipud=0.0, scale=0.1, erasing=0.0, auto_augment=None, verbose=False)
    return ROOT/f"training/runs/plate_id/{name}/weights/last.pt"

def score(w, ps):
    from ultralytics import YOLO
    m = YOLO(str(w)); r = []
    for p in ps:
        x = m.predict(cv2.resize(cv2.imread(p), (SIDE, SIDE), interpolation=cv2.INTER_AREA), device=0, verbose=False)[0]; r.append({x.names[i]: float(v) for i, v in enumerate(x.probs.data.tolist())})
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cv", action="store_true"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--epochs", type=int, default=10); a = ap.parse_args()
    pos, acc, rest = groups(); boxes = text_boxes(); print("scratched", len(pos), "accepted", len(acc), "clean", len(boxes), "other photos", len(rest), flush=True)
    if a.cv:
        hs = sorted({house(p) for p in pos}); random.Random(0).shuffle(hs); rh = sorted({house(p) for p in rest+acc}); random.Random(0).shuffle(rh); res = {}
        for k in range(a.folds):
            hp, hn = set(hs[k::a.folds]), set(rh[k::a.folds]); held = [p for p in pos if house(p) in hp]+[p for p in rest+acc if house(p) in hn]
            n = build(D/"fold", [p for p in pos if house(p) not in hp], [p for p in acc if house(p) not in hn], [p for p in rest if house(p) not in hn], boxes, k+1)
            w = train(D/"fold", f"fold{k}", a.epochs); res.update(zip(held, score(w, held))); print("fold", k, n, flush=True)
        pickle.dump((pos, res), open(D/"cv.pkl", "wb")); P = np.array([res[p]["scratched"] for p in pos])
        for t in (.3, .5, .7, .8, .9, .95): print(t, "scratched found", int((P >= t).sum()), "/", len(P), "| wrongly: accepted", sum(res[p]["scratched"] >= t for p in acc), "/", len(acc), "other", sum(res[p]["scratched"] >= t for p in rest), "/", len(rest))
    else:
        build(D/"final", pos, acc, rest, boxes, 99); shutil.copy(train(D/"final", "final", a.epochs), ROOT/"models/plate_id.pt"); print("saved models/plate_id.pt")
