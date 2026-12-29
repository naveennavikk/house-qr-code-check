"""Train the one-side nail checks (models/nail_side_out.pt, nail_side_zoom.pt): has the nail on this side come out?

models/nail_sides.pt judges both nails in one picture, so one good nail can hide one that has come out
(HPSBA-C257210: right nail flat, left nail leaning out of its torn hole: "flat" 0.77). These models see
one side only (right sides are mirrored, so every side looks like a left one): "strip" the whole strip beside
its mirror image, "zoom" the enlarged nail area. The app takes the higher score.

out:  sides of the reviewed "Nails" plates that nail_sides.pt calls loose on their own (>= 0.9), LIVE_OUT,
      and artificial pulled nails (train_nail_check.pull)
flat: both sides of the reviewed good plates and LIVE_FLAT; the ones nail_sides.pt mistakes are repeated

    python training/train_nail_side.py prepare      # once: scores the sides, about 1 minute
    python training/train_nail_side.py 0 | 1 strip | zoom      # held-out halves (by house), can run together
    python training/train_nail_side.py final strip | zoom      # all plates, saves the model
    python training/train_nail_side.py report strip | zoom     # held-out results of 0 and 1
Run on the GPU with the API server stopped.
"""
import glob, hashlib, multiprocessing, os, pickle, random, shutil, sys
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
import train_nail_check as T
from nail_side_labels import LIVE_FLAT, LIVE_OUT, UNCLEAR
from nail_check import MODEL_SIDE, ZOOM_SIDE, NailChecker, one_side_image, zoomed_side_image, plate_crop, side_strips
OUT = T.D / "side"; CASES = T.ROOT / "training/data/user_cases"
# Live crops are named <house><side>__live.png: both sides of a house go to the same half.
VIEWS = {"strip": (one_side_image, MODEL_SIDE, 8, "nail_side_out.pt"), "zoom": (zoomed_side_image, ZOOM_SIDE, 10, "nail_side_zoom.pt")}  # picture, size, epochs, model
fold = lambda path: int(hashlib.md5(T.house(path).rstrip("LR").encode()).hexdigest(), 16) % 2


def folder_sides(job):
    label, paths = job; checker = NailChecker("cuda:0"); rows = []
    for p in paths:
        scores = checker.side_loose(cv2.cvtColor(T.load(p), cv2.COLOR_BGR2RGB))
        for i in (0, 1):
            if label == "flat": rows.append(("flat", p, i, scores[i]))
            elif scores[i] >= .9 and f"{T.key(p)}:{'LR'[i]}" not in UNCLEAR: rows.append(("out", p, i, scores[i]))
    return rows


def live_sides(job):
    import api
    from PIL import Image, ImageOps
    cv2.setNumThreads(1); rows = []
    for label, name in job:
        h, side = name.split(":")
        f = [f for d in ("training/data/spot_eval/live", "training/data/spot_eval/live2", str(CASES)) for f in glob.glob(f"{d}/HPSBA-{h}_QRCodeImage.jp*g")][0]
        p = OUT / "live" / f"{h}{side}__live.png"
        image = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        cv2.imwrite(str(p), plate_crop(image, api.qr_box(api.get_matcher(), image))[:, :, ::-1]); rows.append((label, str(p), "LR".index(side), 1.0))
    return rows


def prepare():
    (OUT / "live").mkdir(parents=True, exist_ok=True); groups = T.groups(); spawn = multiprocessing.get_context("spawn")
    names = [("out", n) for n in LIVE_OUT] + [("flat", n) for n in LIVE_FLAT]
    with ProcessPoolExecutor(8, mp_context=spawn) as e:
        parts = [e.submit(live_sides, names[i::5]) for i in range(5)] + [e.submit(folder_sides, ("loose", groups["loose"]))]
        parts += [e.submit(folder_sides, ("flat", groups["flat"][i::2])) for i in range(2)]
        rows = [r for part in parts for r in part.result()]
    pickle.dump(rows, open(OUT / "rows.pkl", "wb")); print({c: sum(r[0] == c for r in rows) for c in ("out", "flat")})


def strip(path, i):
    s = side_strips(T.load(path))[i]
    return np.ascontiguousarray(s[:, ::-1]) if i else s


def make(job):
    (_, path, i, _), kind, out, seed, view = job; rng = np.random.default_rng(seed); s = strip(path, i)
    if kind == "pull":
        if T.circle(s) is None: return
        s = T.pull(s, rng)
    cv2.imwrite(out, VIEWS[view][0](T.photo(s, rng)), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 97))])


def run(k, view):
    picture, size, epochs, model_name = VIEWS[view]
    cv2.setNumThreads(1); rows = pickle.load(open(OUT / "rows.pkl", "rb")); use = [r for r in rows if k == "final" or fold(r[1]) != int(k)]
    out = [r for r in use if r[0] == "out"]; flat = [r for r in use if r[0] == "flat"]; hard = [r for r in flat if r[3] >= .3]
    live = [r for r in out if "__live" in r[1]]; rng = random.Random(1); data = OUT / f"set_{view}_{k}"; shutil.rmtree(data, ignore_errors=True); jobs = []
    def add(split, r, kind="real", label=None):
        d = data / split / (label or r[0]); d.mkdir(parents=True, exist_ok=True); jobs.append((r, kind, str(d / f"{len(jobs)}.jpg"), len(jobs), view))
    for i in range(1800): add("train", out[i % len(out)])
    for i in range(200): add("train", live[i % len(live)])
    for i in range(800): add("train", rng.choice(flat), "pull", "out")
    for i in range(1600): add("train", flat[i * 7 % len(flat)])
    for i in range(1500): add("train", hard[i % len(hard)])
    for i in range(30): add("val", rng.choice(out)); add("val", rng.choice(flat))
    with ProcessPoolExecutor(5) as e: list(e.map(make, jobs, chunksize=32))
    from ultralytics import YOLO
    YOLO("yolo11s-cls.pt").train(data=str(data), epochs=epochs, imgsz=size, batch=64, device=0, workers=4, project=str(T.ROOT / "training/runs/nail_side"), name=f"{view}_{k}",
        exist_ok=True, plots=False, amp=False, seed=42, fliplr=0., flipud=0., scale=.08, erasing=0., auto_augment=None, verbose=False)
    weights = T.ROOT / f"training/runs/nail_side/{view}_{k}/weights/last.pt"
    if k == "final": shutil.copy(weights, T.ROOT / "models" / model_name); print("saved"); return
    m = YOLO(str(weights)); res = []
    for r in rows:
        if fold(r[1]) == int(k):
            x = m.predict(picture(strip(r[1], r[2])), imgsz=size, device=0, verbose=False)[0]; res.append((r, {x.names[i]: float(v) for i, v in enumerate(x.probs.data.tolist())}["out"]))
    (OUT / view).mkdir(exist_ok=True); pickle.dump(res, open(OUT / view / f"cv_{k}.pkl", "wb")); print("done", k)


def report(view):
    res = [x for k in (0, 1) for x in pickle.load(open(OUT / view / f"cv_{k}.pkl", "rb"))]; is_live = lambda r: "__live" in r[1]
    for t in (.3, .5, .7, .8, .9):
        c = lambda label, live: "%d/%d" % (sum(s >= t for r, s in res if r[0] == label and is_live(r) == live), sum(r[0] == label and is_live(r) == live for r, _ in res))
        print(f"t={t}: folder out {c('out', False)} flat {c('flat', False)} | live out {c('out', True)} flat {c('flat', True)}")
    print("live out", [(T.house(r[1]), round(s, 2)) for r, s in res if r[0] == "out" and is_live(r)]); print("live flat >= .5", [(T.house(r[1]), "LR"[r[2]], round(s, 2)) for r, s in res if r[0] == "flat" and is_live(r) and s >= .5])


if __name__ == "__main__":
    os.chdir(T.ROOT); a = sys.argv[1]
    prepare() if a == "prepare" else report(sys.argv[2]) if a == "report" else run(a, sys.argv[2])
