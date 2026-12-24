"""Under-construction house check.

A plate must not be installed on a house that is still being built (bare brick
or block walls, no plaster, scaffolding). Such pairs are rejected with
"Remove the plate from here."

The check reuses the house checker's CLIP image encoder: the reference (plate
close-up) and property photos are embedded, the two embeddings are joined and
a logistic-regression classifier (models/under_construction/probe.json, trained
by training/train_under_construction.py) gives the probability that the house
is under construction. Both photos are used: the close-up shows the bare wall
around the plate, the property photo the unfinished building.

The same pair classifier, with models/banner_check/probe.json, detects plates
fixed on a shop signboard or printed banner (see api.py).
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROBE_PATH = HERE / "models" / "under_construction" / "probe.json"


class UnderConstructionChecker:
    def __init__(self, house_checker, threshold: float | None = None, probe_path: Path = PROBE_PATH):
        self.house_checker = house_checker  # provides embed() (CLIP encoder)
        probe = json.loads(Path(probe_path).read_text())
        self.w = np.asarray(probe["weights"], dtype=np.float32)
        self.b = float(probe["bias"])
        self.threshold = float(threshold if threshold is not None else probe["threshold"])

    def probability(self, reference: Image.Image, property_image: Image.Image) -> float:
        emb = np.concatenate([self.house_checker.embed(reference), self.house_checker.embed(property_image)])
        return float(1.0 / (1.0 + np.exp(-(emb @ self.w + self.b))))

    def is_under_construction(self, reference: Image.Image, property_image: Image.Image) -> bool:
        return self.probability(reference, property_image) >= self.threshold
