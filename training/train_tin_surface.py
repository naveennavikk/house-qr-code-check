"""Train the tin-surface check (models/stick_check/tin_surface.json): is a glued plate on ribbed tin sheet,
or on a flat (wood, board, painted) door?

The stick check looks at the property photo, so tin sheets beside a wooden door also triggered it (F393185).
On a door it now also needs this check, made on the QR photo with the plate greyed out (nail_check.surface_features).
Tin: glued plates of the "Stick plate properly" folders (cached by train_stick_check.py), except the wooden doors in WOOD.
Flat: those wooden doors and the live houses in FLAT_DOORS (plate glued on a flat door).
Cross-validated by street block (house number // 100).

    python training/train_tin_surface.py [--save]     # run on the GPU with the API server stopped
"""
import json, pickle, sys
import numpy as np
import train_stick_check as stick  # sets the working folder and import path
from train_under_construction import fit, score
api = stick.api

WOOD = {"E372450", "E372452", "I299171"}
FLAT_DOORS = """F392896 F392897 F392898 F393172 F393173 F393174 F393176 F393177 F393179 F393180 F393181 F393182 F393183
F393185 F393186 F393187 F393188 F542307 F542904 F542914 F542915 F542920 F542921 F542923 F542924 F542925 F542926 F542927
F542928 F542929 F542930 F542931 F542932 F542933 F542934 F542935 F543005 F543019""".split()


def main():
    cached = {r[2]: r[3] for r in pickle.load(open(stick.OUT / "feats.pkl", "rb"))}
    cv = pickle.load(open(stick.OUT / "cv.pkl", "rb"))
    rows = [(stick.house(f), cached[f]) for f, y, glued in zip(cv["files"], cv["y"], cv["glued"]) if y == 1 and glued]
    data = [(h, float(h not in WOOD), x) for h, x in rows]
    for h in FLAT_DOORS:
        image = stick.load(f"training/data/spot_eval/live/HPSBA-{h}_QRCodeImage.jpg")
        box = api.qr_box(api.get_matcher(), image)
        data.append((h, 0.0, stick.surface_features(api.get_house_checker(), stick.surface_image(image, box))))
    X = np.array([d[2] for d in data], np.float32); y = np.array([d[1] for d in data], np.float32)
    block = np.array([d[0][:-2] for d in data]); p = np.zeros(len(y))
    for b in set(block):
        p[block == b] = score(X[block == b], fit(X[block != b], y[block != b]))
    for t in (0.5, 0.7, 0.9):
        print(f"t={t}: tin {int((p[y == 1] >= t).sum())}/{int(y.sum())} | flat {int((p[y == 0] >= t).sum())}/{int((y == 0).sum())}")
    if "--save" in sys.argv:
        w, b = fit(X, y)
        path = stick.MODEL.parent / "tin_surface.json"
        path.write_text(json.dumps(dict(coef=w.tolist(), intercept=float(b), threshold=0.7,
                                        note="QR photo surface: ribbed tin sheet (1) or flat door (0); see training/train_tin_surface.py")))
        print("saved", path)


if __name__ == "__main__":
    main()
