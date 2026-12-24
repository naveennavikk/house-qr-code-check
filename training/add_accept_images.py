"""Build an inspector dataset from an earlier one plus all plate photos of a folder of accepted houses.

Only the training split grows: houses in the base val/test splits, in holdout_accept, or in any
rejected class are never added. --fault-copies repeats the fault photos so the added accepted
photos do not drown them.

    .venv/bin/python training/add_accept_images.py --accepted "<folder>" --out training/data/prepared_v6 --fault-copies 3
"""

import argparse
import os
import re
import shutil
from pathlib import Path

from prepare_rules_data import ACCEPT_CLASS, HERE, digest, images_in, save_jpg

ID_RE = re.compile(r"([A-Z]\d{4,7})")


def house(path):
    m = ID_RE.search(path.name.upper())
    return m[1] if m else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--accepted", required=True)
    p.add_argument("--base", default=str(HERE / "data" / "prepared_v4"))
    p.add_argument("--out", required=True)
    p.add_argument("--fault-copies", type=int, default=1)
    a = p.parse_args()
    base, out = Path(a.base).resolve(), Path(a.out)
    blocked = {house(f) for s in ("val", "test") for f in (base / s).rglob("*.jpg")}
    blocked |= {house(f) for f in (HERE / "data" / "holdout_accept").rglob("*.jpg")}
    for data in (base, HERE / "data" / "prepared"):
        blocked |= {house(f) for f in data.rglob("*.jpg") if f.parent.name != ACCEPT_CLASS}
    present = {house(f) for f in (base / "train" / ACCEPT_CLASS).glob("*.jpg")}
    shutil.rmtree(out, ignore_errors=True)
    for f in base.rglob("*.jpg"):
        copies = a.fault_copies if f.parts[-3] == "train" and f.parent.name != ACCEPT_CLASS else 1
        for n in range(copies):
            dest = out / f.parts[-3] / f.parent.name / (f.name if n == 0 else f"{f.stem}_copy{n}.jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(f, dest)
    seen, added = set(), {}
    for f in images_in(Path(a.accepted)):
        h = house(f)
        if "house" in f.stem.casefold() or h is None or h in blocked or h in present or added.get(h):
            continue
        d = digest(f)
        if d in seen:
            continue
        seen.add(d)
        save_jpg(f, out / "train" / ACCEPT_CLASS / f"{re.sub(r'[^A-Za-z0-9.-]+', '_', f.stem)[:60]}_{d[:8]}.jpg")
        added[h] = 1
    print(f"{out}: added {len(added)} accepted houses; {len(blocked)} houses kept out")


if __name__ == "__main__":
    main()
