"""Gap-between-plate-and-wall check on the reference (plate close-up) photo.

A plate that does not sit flat on the wall casts a shadow along its lower or side edge, is
bent, or bridges a step, groove, brick joint or pillar edge. The plate is straightened from
its QR code (as in nail_check.py) and cropped square with a margin of wall on every side,
so the edges and their shadows are visible. models/gap_check.pt (an image classifier
trained by training/train_gap_check.py) gives the probability of a gap.
"""

import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from plate_id import qr_corners

MODEL_PATH = Path(__file__).resolve().parent / "models" / "gap_check.pt"
# Square crop in units of the QR code's side, from its top-left corner (the plate spans
# about -0.27..1.95 across and -0.3..1.3 down).
LEFT, RIGHT, TOP, BOTTOM = -0.6, 2.3, -0.95, 1.95
CROP_SIDE = 384
MODEL_SIDE = 320


def gap_crop(image: Image.Image, box) -> np.ndarray:
    """Straightened square RGB crop of the plate with the wall around it."""
    rgb = np.asarray(image.convert("RGB"))
    tl, tr, br, bl = qr_corners(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), box)
    right, down = ((tr - tl) + (br - bl)) / 2, ((bl - tl) + (br - tr)) / 2
    origin = (tl + tr + br + bl) / 4 - right / 2 - down / 2
    corners = [origin + u * right + v * down for u, v in ((LEFT, TOP), (RIGHT, TOP), (LEFT, BOTTOM))]
    transform = cv2.getAffineTransform(np.float32(corners), np.float32([[0, 0], [CROP_SIDE, 0], [0, CROP_SIDE]]))
    flags = cv2.INTER_AREA if np.linalg.norm(right) * (RIGHT - LEFT) > CROP_SIDE else cv2.INTER_CUBIC
    return cv2.warpAffine(rgb, transform, (CROP_SIDE, CROP_SIDE), flags=flags, borderMode=cv2.BORDER_REPLICATE)


class GapChecker:
    def __init__(self, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(MODEL_PATH))
        self.device = device
        self.lock = threading.Lock()

    def probability(self, reference: Image.Image, box) -> float:
        """Probability that the plate stands off the wall; box is the QR box (api.qr_box)."""
        crop = gap_crop(reference, box)
        with self.lock:
            result = self.model.predict(crop[:, :, ::-1], imgsz=MODEL_SIDE, device=self.device, verbose=False)[0]
        names = result.names
        return float(result.probs.data[[k for k, v in names.items() if v == "gap"][0]])
