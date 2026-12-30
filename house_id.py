"""Reads the ID stamped at the bottom-left of each photo (e.g. "ID: HPSBA-C118430").

The ID starts with its plate series: HPSBA (house), SSSBA (street), LWSBA
(liquid), DYSBA (dump yard). The series is part of the comparison, so a street
ID never matches a house ID; api.py rejects any series other than HPSBA.

The capture app writes four white lines into every photo: ID, LAT, LONG and the
date. RapidOCR (PP-OCR models on onnxruntime) reads the bottom-left area and the
"ID: HPSBA-<letter><digits>" stamp line is taken as the house ID.
read_plate() separately reads the plate's own ID (QR payload, or the ID printed
under the QR code) so api.py can check it against the stamped house ID. It read 762/762
labelled photos correctly (Accept + every rejection folder).

OCR reads the series letter "I" as "1" (and "O" as "0"), and some older IDs
have no series letter at all ("HPSBA14240"), so IDs are compared with
comparison_key(), which treats I/1 and O/0 as the same character, and ids_match(),
which also accepts a digit that looks like the other ID's series letter (0 for G).
"""

import os
import re
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

from once import OncePerImage
from plate_id import prefix_is_read, read_number

# CPU threads per OCR engine. The OCR runs alongside the matcher, so a small
# number avoids the two fighting over cores (QR_OCR_THREADS overrides; 0 = all).
# With several houses at once, 2 threads took twice the CPU time of 1 and were no faster.
OCR_THREADS = int(os.getenv("QR_OCR_THREADS", "1"))

# The stamp is first read at this smaller size, more than twice as fast. That reading counts
# only if it is exactly the expected house number; otherwise the stamp is read at full size.
FAST_STAMP_SIDE = 320

_QR_PAYLOADS = OncePerImage()  # QR codes read, shared by the checks of a photo

# Series = two letters + "SBA" (same pattern as the street and dump yard apps).
# Exactly two letters, so the "ID" label that runs into the series once
# punctuation is stripped ("IDHPSBA...") is not taken as part of it.
ID_RE = re.compile(r"([A-Z]{2}SBA)-?([A-Z0-9|])-?(\d{3,8})")
# The stamped line starts with the "ID" label ("ID: HPSBA-..."); OCR may read
# the "I" as "1", "l" or "|", or drop it ("D:HPSBA-..."). The plate itself also has the ID printed on it,
# and in a plate close-up that print can fall inside the bottom-left area:
# read() takes only the labelled stamp line. On 848 labelled photos the stamp line
# was read with its label every time; 3 close-ups also had the plate's print
# read (one cut off, "HPSBA-D273"), which used to cause a false mismatch.
STAMP_LABEL_RE = re.compile(r"^\s*([I1L|]D|D\s*[:;.])")


def normalize_id(value) -> str | None:
    """'hpsba - c 118430' -> 'HPSBA-C118430', 'SSSBA- J8891' -> 'SSSBA-J8891'; None if not an ID."""
    if value is None:
        return None
    text = re.sub(r"[\s.,'`:_~]", "", str(value).upper())
    m = ID_RE.search(text)
    return f"{m.group(1)}-{m.group(2).replace('|', 'I')}{m.group(3)}" if m else None


def series(plate_id: str) -> str:
    """'SSSBA-J8891' -> 'SSSBA'."""
    return plate_id.partition("-")[0]


def id_number(plate_id: str) -> str:
    """'HPSBA-I387775' -> '387775' (the digits only; also for 'HPSBA-1387775')."""
    m = ID_RE.search(plate_id.replace("-", ""))
    return m.group(3) if m else ""


def plate_id_mismatch(stamp_id: str | None, plate_ids) -> bool:
    """True if no plate ID in the photo (QR payloads / prints) is the stamped ID.

    Several plates can be in view (neighbouring houses), so one match is enough.
    Compared by number only: OCR misreads the printed series ("IPSBA") and the
    series letter ("I" -> "1").
    """
    if not stamp_id:
        return False
    number = id_number(stamp_id)
    numbers = {id_number(i) for i in plate_ids if i}
    # A shorter number is a print cut off at the photo edge or by a nail
    # ("HPSBA-I30175"): it counts as a match if the stamped number starts with it.
    return bool(numbers) and not any(
        n == number or (len(n) < len(number) and number.startswith(n)) for n in numbers
    )


def comparison_key(house_id: str) -> str:
    """Key for comparing IDs: keeps the prefix, folds I->1 and O->0 after it."""
    prefix, _, number = house_id.partition("-")
    return f"{prefix}-{number.translate(str.maketrans('IO', '10'))}"


# Digits OCR reads in place of the series letter, and the letters they look like ("G221319" -> "0221319").
LETTER_LOOKALIKES = {"0": "OGDCQ", "1": "IJLT", "2": "Z", "3": "BE", "4": "A", "5": "S", "6": "G", "8": "B"}


def ids_match(first: str, second: str) -> bool:
    """The same house ID, allowing for a series letter that OCR read as a similar digit.

    The number must be identical, and two different letters never match.
    """
    a, b = comparison_key(first), comparison_key(second)
    if a == b:
        return True
    (prefix_a, _, a), (prefix_b, _, b) = a.partition("-"), b.partition("-")
    if prefix_a != prefix_b or a[1:] != b[1:]:
        return False
    return b[0] in LETTER_LOOKALIKES.get(a[0], "") or a[0] in LETTER_LOOKALIKES.get(b[0], "")


class HouseIdReader:
    def __init__(self):
        # One OCR engine per thread, so both photos can be read in parallel.
        self._local = threading.local()

    def _engine(self, side: int | None = None) -> RapidOCR:
        """This thread's OCR engine; side = the shortest side of the photo when looking for text (default 736)."""
        engines = self._local.__dict__.setdefault("engines", {})
        if side not in engines:
            kwargs = {"intra_op_num_threads": OCR_THREADS} if OCR_THREADS > 0 else {}
            if side:
                kwargs["det_limit_side_len"] = side
            engines[side] = RapidOCR(**kwargs)
        return engines[side]

    def read_again(self, image: Image.Image) -> str | None:
        """A second, slower reading of the stamp, enlarged 1.5 and 2 times; None unless both agree.

        On small photos a letter can be misread at the original size (G221052, 609 px wide: "C221052").
        """
        first, second = self.read(image, 1.5), self.read(image, 2.0)
        return first if first and first == second else None

    def read(self, image: Image.Image, scale: float = 1.0, expected: str | None = None) -> str | None:
        """Return the normalized house ID printed at the bottom-left, or None if unreadable.

        expected: the house number the stamp should show, if known; it only makes the reading faster.
        """
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        crop = np.asarray(image.crop((0, int(h * 0.76), int(w * 0.7), int(h * 0.96))))[:, :, ::-1]
        if scale != 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if expected:
            house_id = self._stamp(self._engine(FAST_STAMP_SIDE), crop)
            if house_id and comparison_key(house_id) == comparison_key(expected):
                return house_id
        return self._stamp(self._engine(), crop)

    @staticmethod
    def _stamp(engine: RapidOCR, crop: np.ndarray) -> str | None:
        # The stamped text is always upright, so the text-angle classifier is skipped.
        lines, _ = engine(crop, use_cls=False)
        stamped = [
            (min(point[0] for point in box), house_id)
            for box, text, _conf in lines or []
            if STAMP_LABEL_RE.match(text.upper()) and (house_id := normalize_id(text))
        ]
        # The stamp is the left-most labelled line.
        return min(stamped)[1] if stamped else None

    @staticmethod
    def _decode_qrs(gray) -> list[str]:
        """Payloads of every QR code in the photo (several plates can be in view)."""
        return list(_QR_PAYLOADS.get(gray, HouseIdReader._decode_qrs_uncached))

    @staticmethod
    def _decode_qrs_uncached(gray) -> list[str]:
        payloads = set()
        for scale in (1.0, 0.5, 1.5):
            scaled = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            try:
                ok, texts, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(scaled)
                if not ok:
                    texts = [cv2.QRCodeDetector().detectAndDecode(scaled)[0]]
            except cv2.error:
                continue
            payloads.update(t for t in texts if t)
            if payloads:
                break
        return sorted(payloads)

    def read_qr_ids(self, image: Image.Image) -> list[str]:
        """Plate IDs decoded from the QR codes themselves; empty when no QR code is readable."""
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        return [i for text in self._decode_qrs(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)) if (i := normalize_id(text))]

    def shows_other_plate(self, image: Image.Image) -> bool:
        """True when the photo's readable QR codes are not plate IDs at all.

        House plates (and the street, liquid and dump yard plates) encode their
        plate ID ("HPSBA-C139488"). Other QR plates, such as the "Swachh
        Maharashtra Abhiyan" plates ("M-34668"), encode something else. Of
        32,222 labelled and live photos only one besides HPSBA-C139488 had
        such a code (HPSBA-H358436, "M-5139", the same kind of plate).
        """
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        payloads = self._decode_qrs(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        return bool(payloads) and not any(normalize_id(text) for text in payloads)

    def read_printed_number(self, strip: np.ndarray, number: str) -> float:
        """Share of the house number that OCR reads on a crop from plate_id.py (0 to 1)."""
        return read_number(self._engine(), strip, number)

    def reads_prefix(self, strip: np.ndarray) -> bool:
        """The letters "HPSBA" of the printed house ID are read without a mistake."""
        return prefix_is_read(self._engine(), strip)

    def read_plate(self, image: Image.Image, stamp_id: str | None = None) -> list[str]:
        """IDs of the QR plates in the photo (reference photo).

        A QR code's payload is its plate ID ("HPSBA-I387775"). If no decoded
        payload matches stamp_id, the IDs printed under the QR codes are read with
        OCR as well (the bottom-left stamp line is skipped), since a code can be
        unreadable. Empty list if nothing is readable.
        """
        image = ImageOps.exif_transpose(image).convert("RGB")
        bgr = np.asarray(image)[:, :, ::-1]
        ids = [i for text in self._decode_qrs(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) if (i := normalize_id(text))]
        if ids and not plate_id_mismatch(stamp_id, ids):
            return ids
        lines, _ = self._engine()(bgr)
        return ids + [
            plate_id
            for _box, text, _conf in lines or []
            if not STAMP_LABEL_RE.match(text.upper()) and (plate_id := normalize_id(text))
        ]
