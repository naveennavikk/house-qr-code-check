"""Scene checks on both photos of a pair: is the plate on a religious place, or on a stall?

Plates are not allowed on temples, shrines, churches, mosques or dargahs, nor on stalls
(tin cabins, kiosks, carts: temporary, they can be moved). Both photos are embedded with
OpenAI CLIP ViT-B/32 (cached in ~/.cache/clip). Besides the two image embeddings, a zero-shot
score per photo (how much CLIP prefers the scene's descriptions over house, gate, wall and
shop descriptions) is used. A logistic regression on these (models/<scene>_check/probe.json,
trained by training/train_scene_check.py) gives the probability.

The zero-shot score alone is not enough: ordinary houses often have god paintings, garlands,
torans or flags at the door, and many have a small shop in front.
"""

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

MODELS = Path(__file__).resolve().parent / "models"
OTHER_PROMPTS = [
    "a photo of a house", "a photo of a house entrance with a door", "a photo of a gate of a house",
    "a photo of a shop", "a photo of a wall", "a photo of a street with houses", "a photo of a building",
    "a photo of a compound wall", "a photo of a door",
]
SCENES = {
    "religious": [
        "a photo of a small Hindu temple", "a photo of a roadside shrine with an idol",
        "a photo of a temple with flower garlands and idols", "a photo of a church", "a photo of a mosque",
        "a photo of a dargah", "a photo of a religious shrine", "a photo of a god statue being worshipped",
        "a photo inside a temple",
    ],
    "stall": [
        "a photo of a small roadside stall", "a photo of a tin cabin kiosk", "a photo of a food cart",
        "a photo of a tea stall", "a photo of a metal kiosk on the roadside", "a photo of a pushcart",
        "a photo of a temporary shed shop", "a photo of a street vendor stall", "a photo of a portable cabin",
    ],
}
ZERO_SHOT_WEIGHT = 3.0  # the zero-shot scores are scaled up next to the 512 embedding values


@lru_cache(maxsize=2)
def _clip(device: str):
    import clip

    return clip.load("ViT-B/32", device=device), threading.Lock()


class SceneChecker:
    def __init__(self, scene: str, device: str = "cpu"):
        import clip
        import torch

        self.torch = torch
        self.device = device
        (self.model, self.preprocess), self.lock = _clip(device)
        self.prompts = SCENES[scene]
        with torch.no_grad():
            text = self.model.encode_text(clip.tokenize(self.prompts + OTHER_PROMPTS).to(device)).float()
        self.text = text / text.norm(dim=-1, keepdim=True)
        self.w = self.b = None
        probe = MODELS / f"{scene}_check" / "probe.json"
        if probe.is_file():
            data = json.loads(probe.read_text())
            self.w, self.b = np.asarray(data["weights"], dtype=np.float32), float(data["bias"])

    def embed(self, image: Image.Image) -> tuple[np.ndarray, float]:
        """(normalised CLIP embedding, zero-shot score of the scene) of one photo."""
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock, self.torch.no_grad():
            e = self.model.encode_image(x).float()
        e = e / e.norm(dim=-1, keepdim=True)
        p = (100 * e @ self.text.T).softmax(-1)[0]
        return e[0].cpu().numpy(), float(p[: len(self.prompts)].sum())

    @staticmethod
    def features(property_part, reference_part) -> np.ndarray:
        (ep, zp), (er, zr) = property_part, reference_part
        return np.concatenate([ep, er, [ZERO_SHOT_WEIGHT * zp, ZERO_SHOT_WEIGHT * zr]]).astype(np.float32)

    def probability(self, reference: Image.Image, property_image: Image.Image) -> float:
        x = self.features(self.embed(property_image), self.embed(reference))
        return float(1 / (1 + np.exp(-(x @ self.w + self.b))))


def ReligiousPlaceChecker(device: str = "cpu") -> SceneChecker:  # noqa: N802
    return SceneChecker("religious", device)


def StallChecker(device: str = "cpu") -> SceneChecker:  # noqa: N802
    return SceneChecker("stall", device)
