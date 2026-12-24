"""Is the plate on a shop's rolling shutter, and is there a wall beside the shutter?

The wall comes first: a plate on the rolling shutter of a shop is accepted only when no
masonry wall or pillar beside the shutter is in the property photo. When there is one,
the plate must be moved to the wall.

1. On the shutter: the plate found in the property photo is cut out in two squares,
   5 and 2.5 plate sizes wide, and both are embedded with OpenAI CLIP ViT-B/32. The
   wider square also gets a zero-shot score: how much CLIP prefers the shutter
   descriptions below over walls, doors, gates and signboards. A logistic regression
   on each square (models/shutter_check/on_ctx.json and on_tight.json) gives a
   probability; the mean of the two is the on-shutter score. The wider square alone
   took pillars beside a shutter for the shutter; the narrow one alone missed the
   bottom bars of shutters.
2. Wall beside: a logistic regression on the house checker's embedding of the whole
   property photo (models/shutter_check/wall.json), trained on shutter photos only.

Trained by training/train_shutter_check.py.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from religious_check import _clip

MODELS = Path(__file__).resolve().parent / "models" / "shutter_check"
SHUTTER_PROMPTS = [
    "a photo of a metal rolling shutter", "a photo of a closed rolling shutter of a shop",
    "a photo of the bottom bar of a rolling shutter", "a photo of a corrugated steel shutter door",
    "a photo of a shop shutter with horizontal slats",
]
OTHER_PROMPTS = [
    "a photo of a plastered wall", "a photo of a brick wall", "a photo of a painted wall", "a photo of a wooden door",
    "a photo of a metal gate", "a photo of a tiled wall", "a photo of a tin sheet wall", "a photo of a window with grills",
    "a photo of a stone wall", "a photo of a pillar", "a photo of a signboard", "a photo of a metal door",
]
CONTEXT_SCALE, CONTEXT_MIN_PX = 5.0, 64  # wider square: 5 plate sizes, at least 64 px
TIGHT_SCALE, TIGHT_MIN_PX = 2.5, 48  # narrow square: 2.5 plate sizes, at least 48 px
ZERO_SHOT_WEIGHT = 3.0  # the zero-shot score is scaled up next to the 512 embedding values


def square_crop(image: Image.Image, box, scale: float, min_px: int) -> Image.Image:
    """Square of scale x the plate's longer side, centred on the plate and moved inside the photo."""
    x1, y1, x2, y2 = box
    width, height = image.size
    side = max(min_px, scale * max(x2 - x1, y2 - y1))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(0, cx - side / 2), max(0, width - side))
    top = min(max(0, cy - side / 2), max(0, height - side))
    return image.crop((int(left), int(top), int(left + min(side, width)), int(top + min(side, height))))


class ShutterChecker:
    def __init__(self, house_checker, device: str = "cpu"):
        import clip
        import torch

        self.torch = torch
        self.device = device
        self.house_checker = house_checker
        (self.model, self.preprocess), self.lock = _clip(device)
        with torch.no_grad():
            text = self.model.encode_text(clip.tokenize(SHUTTER_PROMPTS + OTHER_PROMPTS).to(device)).float()
        self.text = text / text.norm(dim=-1, keepdim=True)
        self.probes = {}
        for name in ("on_ctx", "on_tight", "wall"):
            path = MODELS / f"{name}.json"
            if path.is_file():
                data = json.loads(path.read_text())
                self.probes[name] = (np.asarray(data["weights"], dtype=np.float32), float(data["bias"]))

    def on_features(self, property_image: Image.Image, box) -> tuple[np.ndarray, np.ndarray]:
        """Features of the wider square (embedding + zero-shot score) and of the narrow square."""
        crops = [
            square_crop(property_image, box, CONTEXT_SCALE, CONTEXT_MIN_PX),
            square_crop(property_image, box, TIGHT_SCALE, TIGHT_MIN_PX),
        ]
        x = self.torch.stack([self.preprocess(c) for c in crops]).to(self.device)
        with self.lock, self.torch.no_grad():
            e = self.model.encode_image(x).float()
        e = e / e.norm(dim=-1, keepdim=True)
        zero_shot = float((100 * e[0] @ self.text.T).softmax(-1)[: len(SHUTTER_PROMPTS)].sum())
        e = e.cpu().numpy().astype(np.float32)
        return np.concatenate([e[0], [ZERO_SHOT_WEIGHT * zero_shot]]).astype(np.float32), e[1]

    def wall_features(self, property_image: Image.Image) -> np.ndarray:
        return self.house_checker.embed(property_image).astype(np.float32)

    def _score(self, name: str, features: np.ndarray) -> float:
        weights, bias = self.probes[name]
        return float(1 / (1 + np.exp(-(features @ weights + bias))))

    def on_shutter(self, property_image: Image.Image, box) -> float:
        """How likely the plate (box in the property photo) is fixed on a rolling shutter."""
        context, tight = self.on_features(property_image, box)
        return (self._score("on_ctx", context) + self._score("on_tight", tight)) / 2

    def wall_beside(self, property_image: Image.Image) -> float:
        """How likely a masonry wall or pillar beside the shutter is in the property photo."""
        return self._score("wall", self.wall_features(property_image))
