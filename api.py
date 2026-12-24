"""HTTP API for connecting the QR plate workflow to an existing frontend."""

import base64
import binascii
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore, Lock

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, RootModel
from ultralytics import YOLO

import bgcontext
from damage_check import DamageChecker
from gap_check import GapChecker
from religious_check import ReligiousPlaceChecker, StallChecker
from faint_plate import FaintPlateFinder
from house_checker import HouseDoorChecker
from house_id import HouseIdReader, comparison_key, id_number, normalize_id, plate_id_mismatch, series
from house_source import SourceError, fetch_houses, fetch_ulbs
from image_checks import OrientationChecker, banded_plate, image_difference, plate_closeup_fraction, plate_region_stats
from matcher import HybridImageMatcher
from nail_check import NailChecker, plate_crop, side_coverage
from plate_detector import PlateDetector
from plate_id import ScratchedIdChecker, id_strip, qr_box, wide_crop
from shutter_check import ShutterChecker
from under_construction import UnderConstructionChecker

APP_ROOT = Path(__file__).resolve().parent
MODEL_PATHS = [
    ("YOLO26n", APP_ROOT / "models" / "yolo26n_cls_best.pt"),
    ("YOLO11n", APP_ROOT / "models" / "yolo11n_cls_best.pt"),
]
# The inspector above was retrained without a Shops class (no shop data was
# available). The previous weights still recognise shops, so they are kept
# only for that: if they classify the plate as Shops, the pair goes to manual review.
LEGACY_SHOP_MODEL_PATHS = [
    APP_ROOT / "models" / "legacy_shops" / "yolo26n_cls_best.pt",
    APP_ROOT / "models" / "legacy_shops" / "yolo11n_cls_best.pt",
]
LEGACY_REMOVE_PLATES_THRESHOLD = float(os.getenv("QR_LEGACY_REMOVE_PLATES_THRESHOLD", "0.6"))
MAX_IMAGE_BYTES = 25 * 1024 * 1024
# A property image wider than tall by this factor counts as horizontal (landscape)
# and is rejected; the small margin keeps near-square photos from being rejected.
HORIZONTAL_ASPECT_RATIO = 1.05
HORIZONTAL_IMAGE_REMARK = "The image is in landscape (horizontal) orientation. Please send it in portrait (vertical) orientation."
# House ID check (house_id.py), run before every other task: the IDs stamped at
# the bottom-left of both photos and the request's houseNo (the ULB fetch fills
# it from the record's ReferanceId) must all agree. The house ID is read only
# from the bottom-left stamp text.
# An ID that cannot be read is skipped (policy to be decided after testing).
HOUSE_ID_MISMATCH_REMARK = "The house IDs do not match."
# The QR plate in the reference photo carries its own ID (the QR code payload,
# also printed under the code). It must be the house ID stamped on that photo.
PLATE_ID_MISMATCH_REMARK = "The house ID does not match the ID on the QR code plate."
# The same picture sent as both images (also after re-saving or resizing) is
# rejected before any other check. image_checks.image_difference: same picture
# <= 0.2, the most alike genuine pair of 424 labelled pairs 16.
SAME_IMAGE_MAX_DIFFERENCE = float(os.getenv("QR_SAME_IMAGE_MAX_DIFFERENCE", "3"))
SAME_IMAGE_REMARK = "Both images are the same. Please send the QR code image and the property image correctly."
# Plate series check (before the ID comparison, same rule as the street and
# dump yard apps): a known non-house series on either photo's stamp or in
# houseNo means another kind of plate was photographed.
# An unknown series (OCR misread) is left to the ID comparison.
PLATE_SERIES = os.getenv("QR_PLATE_SERIES", "HPSBA")
OTHER_SERIES = {"SSSBA": "street", "LWSBA": "liquid", "DYSBA": "dump yard"}
NOT_HOUSE_PLATE_REMARK = "This is not a house plate. A {kind} plate is shown (plate series {series}; expected {expected})."
# A QR plate whose code is not a plate ID at all (e.g. a "Swachh Maharashtra
# Abhiyan" plate, code "M-34668") in either photo, with no house plate code there.
OTHER_PLATE_REMARK = "This is not a house QR code plate. Please send a photo of the house QR code plate."
# The property photo shows a portrait plate with coloured bands (image_checks.banded_plate),
# e.g. a yellow "Swachh Maharashtra Abhiyan" plate, while house plates are white (HPSBA-C489529).
OTHER_PROPERTY_PLATE_REMARK = (
    "The plate in the property image is not a house QR code plate. Please send a photo of the house QR code plate."
)
# Minimum confidence of the plate box in the property photo (plate finder, then plate
# detector), for this check and the shutter check.
BANDED_PLATE_MIN_CONF = float(os.getenv("QR_BANDED_PLATE_MIN_CONF", "0.3"))
# Orientation classifier (image_checks.py): a portrait file whose scene is
# rotated 90 degrees (phone held sideways) is also a horizontal picture. 0.95 was
# first chosen on held-out data: 20/23 horizontal pairs caught (the 3 misses are
# not 90-degree rotations), 1/800 good photos flagged. Raised to 0.99 because an
# upright photo looking up a tree trunk (HPSBA-A232416, a "remove plate" case)
# scored 0.982; on 62 labelled horizontal photos 0.99 catches 26 vs 28 at 0.95.
# The score is now the mean of the top and middle squares (image_checks.py) and
# the threshold 0.98: HPSBA-C2929 (sideways, 0.986) is caught, A232416 scores
# 0.737, the upright good photo HPSBA-D277806 0.972, and on the 507 live pairs
# no other photo is newly flagged.
SIDEWAYS_THRESHOLD = float(os.getenv("QR_SIDEWAYS_THRESHOLD", "0.98"))
# House checker (house_checker.py): after a plate match, the property image must
# show a house with its door/gate visible, otherwise the pair is rejected.
# QR_HOUSE_THRESHOLD overrides the threshold stored in models/house_checker/probe.json.
HOUSE_CHECK_THRESHOLD = float(os.environ["QR_HOUSE_THRESHOLD"]) if os.getenv("QR_HOUSE_THRESHOLD") else None
HOUSE_IMAGE_REMARK = "The property image is not proper. Please send a clear photo of the house with its door or gate visible."
# A plate close-up sent as the property image (e.g. the two photos swapped) has a
# large, readable QR code; the property image is then not proper. See
# image_checks.plate_closeup_fraction (238/250 close-ups vs 0/450 property photos).
PLATE_CLOSEUP_THRESHOLD = float(os.getenv("QR_PLATE_CLOSEUP_THRESHOLD", "0.15"))
# Property photo taken too close: nearly the same view as the QR photo (C2935, C3402).
# The plate is at most CLOSE_PROPERTY_ZOOM times wider in the QR photo than in the property
# photo, and the two photos look alike (CLIP similarity at least CLOSE_PROPERTY_SIMILARITY).
# Flags 14 of 507 live houses (all close-ups) and 2 of 200 good pairs.
CLOSE_PROPERTY_ZOOM = float(os.getenv("QR_CLOSE_PROPERTY_ZOOM", "4"))
CLOSE_PROPERTY_SIMILARITY = float(os.getenv("QR_CLOSE_PROPERTY_SIMILARITY", "0.77"))
# Under-construction house (under_construction.py): the plate must not be
# installed on a house that is still being built. Checked after the match is
# accepted, before the inspector. Trained on 40 under-construction pairs vs
# 1,617 accepted/other-rejection pairs; 5-fold CV at 0.9: 27/40 caught, 2/1617
# other pairs flagged. QR_UNDER_CONSTRUCTION_THRESHOLD overrides probe.json.
UNDER_CONSTRUCTION_THRESHOLD = (
    float(os.environ["QR_UNDER_CONSTRUCTION_THRESHOLD"]) if os.getenv("QR_UNDER_CONSTRUCTION_THRESHOLD") else None
)
UNDER_CONSTRUCTION_REMARK = "Remove the plate from here."
# Plate on a shop signboard or printed banner (same pair classifier as the
# under-construction check, models/banner_check/probe.json; trained on 24
# banner pairs, with other "REMOVE PLATES" pairs among the negatives).
# 5-fold CV: >= 0.9 caught 5/24 banners with 1/1691 other pairs flagged, so on
# its own it only fires when sure; >= 0.5 caught 12/24 with 10/1691 flagged.
# When the inspector already says "remove plates", the lower score is enough to
# pick the banner wording (only the wording changes, not the decision).
BANNER_REMARK = "Remove the QR plate from the banner and place it in a more suitable location."
BANNER_THRESHOLD = float(os.getenv("QR_BANNER_THRESHOLD", "0.9"))
BANNER_REMARK_THRESHOLD = float(os.getenv("QR_BANNER_REMARK_THRESHOLD", "0.5"))
# Plate location (models/spot_check/probe.json, both photos): the inspector sees only the
# close-up and mistakes gate posts, rough or painted walls and doors for unsuitable spots.
# Its "remove plates" counts only if this check gives at least SPOT_THRESHOLD or the
# inspector itself is very sure. 0 trusts the inspector alone, as before.
SPOT_THRESHOLD = float(os.getenv("QR_SPOT_THRESHOLD", "0.2"))
SPOT_INSPECTOR_SURE = float(os.getenv("QR_SPOT_INSPECTOR_SURE", "0.75"))
# The same check on the QR photo alone (models/spot_check/closeup.json) must agree at this
# score or more: a shop's signboard in the property photo looked like a bad spot even with
# the plate on the plain wall beside the door (F543026, F542314).
SPOT_CLOSEUP_THRESHOLD = float(os.getenv("QR_SPOT_CLOSEUP_THRESHOLD", "0.2"))
# A sharp, close, uncut QR photo whose code decodes to the house ID needs no rescan: the
# inspector's "rescan" verdict is then ignored. On the "rescan" folder 2 of 54 photos pass.
CLEAR_QR_MIN_PX = float(os.getenv("QR_CLEAR_QR_MIN_PX", "200"))
CLEAR_QR_MIN_SHARPNESS = float(os.getenv("QR_CLEAR_QR_MIN_SHARPNESS", "3.2"))
# The inspector's "wall is cracked" is unreliable (held-out cracked walls scored at most 0.15,
# painted wall designs about 0.3): it counts only at this average score or more.
CRACKED_WALL_SURE = float(os.getenv("QR_CRACKED_WALL_SURE", "0.5"))
# Plate glued on without nails (models/door_check/): a house door is accepted only when there
# is no masonry wall beside it, because the wall comes first.
DOOR_THRESHOLD = float(os.getenv("QR_DOOR_THRESHOLD", "0.7"))
# Nails on both sides when the nail check's "no nails" + "one missing" is below this:
# the inspector's "stick the plate properly" is then ignored.
NAILS_PRESENT_MAX = float(os.getenv("QR_NAILS_PRESENT_MAX", "0.05"))
WALL_BESIDE_DOOR_THRESHOLD = float(os.getenv("QR_WALL_BESIDE_DOOR_THRESHOLD", "0.5"))
WALL_FIRST_REMARK = "The plate is stuck on the door. Please fix it on the wall beside the door with nails."
# Damaged plate (models/damage_check/, plate crop of the QR photo): the inspector's
# "damaged" verdict was wrong on every live house (e.g. F393192), so it counts only when
# this check gives at least DAMAGE_THRESHOLD; at DAMAGE_SURE the plate is rejected as
# damaged even if the inspector says otherwise. The remark names the reason when the
# reason model gives it at least DAMAGE_REASON_SURE (right 11 of 15 times in CV),
# otherwise it lists the usual kinds of damage.
DAMAGE_THRESHOLD = float(os.getenv("QR_DAMAGE_THRESHOLD", "0.5"))
DAMAGE_SURE = float(os.getenv("QR_DAMAGE_SURE", "0.8"))
DAMAGE_REASON_SURE = float(os.getenv("QR_DAMAGE_REASON_SURE", "0.7"))
# Gap between plate and wall (models/gap_check.pt, straightened plate with the wall around it):
# at GAP_THRESHOLD the plate is rejected with the gap remark. In 5-fold CV it caught 8 of 40
# gap plates and flagged no accepted plate (0/1417) and no live house (0/499).
GAP_THRESHOLD = float(os.getenv("QR_GAP_THRESHOLD", "0.5"))
DAMAGE_REMARK = "The plate was damaged after installation{reason}. Please replace it with a new plate."
DAMAGE_REASONS = {
    "scratched": " because the QR code is scratched or rubbed off",
    "torn": " because the plate is bent, torn or broken",
    "holes": " because there are too many nails or nail holes in the plate",
    None: " (a scratched QR code, a bent or torn plate, or too many nail holes)",
}
# More than one QR plate in the property photo (plate finder and plate detector boxes at
# or above this confidence, see count_plates): reject. On 507 live houses all 49 flagged
# photos show several plates; 0 of 200 good photos were flagged.
MULTIPLE_PLATES_THRESHOLD = float(os.getenv("QR_MULTIPLE_PLATES_THRESHOLD", "0.5"))
# Plates too small for the detectors (a row of plates on a compound wall, F542342): when only
# one plate is found and it is at most SIBLING_PLATE_MAX_WIDTH_FRACTION of the photo width,
# places that look like it (normalised cross-correlation of the grey image at least
# SIBLING_PLATE_MIN_SIMILARITY) count as more plates if the faint-plate classifier calls them
# a plate (at least SIBLING_PLATE_THRESHOLD) with the found plate painted over. Larger plates
# are left to the detectors: next to them, bright patches and stains were taken for plates.
# Above 1 turns this off.
SIBLING_PLATE_MAX_WIDTH_FRACTION = float(os.getenv("QR_SIBLING_PLATE_MAX_WIDTH_FRACTION", "0.045"))
SIBLING_PLATE_MIN_SIMILARITY = float(os.getenv("QR_SIBLING_PLATE_MIN_SIMILARITY", "0.8"))
SIBLING_PLATE_THRESHOLD = float(os.getenv("QR_SIBLING_PLATE_THRESHOLD", "0.9"))
# Faint plates of several flats in a row or grid on one wall (F542334, F542335: three plates 15 to
# 25 px wide in a 609 px photo, washed out): when at most one plate is found, the small-plate
# counter (models/plate_counter.pt, training/train_plate_counter.py) looks again at
# PLATE_COUNTER_SIZE. Its boxes of at least PLATE_COUNTER_MIN_CONF count as more plates only if
# they look like each other (correlation of the grey crops at least PLATE_COUNTER_MIN_SIMILARITY),
# their widths differ by at most PLATE_COUNTER_MAX_WIDTH_RATIO and at least one is lined up with
# another (lined_up): a stain, scribble, bare patch or door sticker next to the plate is not
# counted. On 507 live houses this flags 7 more (all rows of plates on compound walls), on 146
# live2 houses 1 (two stacked plates) and of 4,595 Accept-folder photos 1 (I297090, a grid of
# five plates). Above 1 turns this off.
PLATE_COUNTER_MIN_CONF = float(os.getenv("QR_PLATE_COUNTER_MIN_CONF", "0.6"))
PLATE_COUNTER_MIN_SIMILARITY = float(os.getenv("QR_PLATE_COUNTER_MIN_SIMILARITY", "0.5"))
PLATE_COUNTER_MAX_WIDTH_RATIO = float(os.getenv("QR_PLATE_COUNTER_MAX_WIDTH_RATIO", "1.5"))
PLATE_COUNTER_SIZE = 1280
MULTIPLE_PLATES_REMARK = "It is rejected because multiple QR code plates are visible in the property image."
# Plate on a religious place (temple, shrine, church, mosque, dargah; models/religious_check/,
# both photos): reject. Trained on 10 religious pairs; in 5-fold CV at 0.75 it caught 6 of
# them and flagged no live house (0/507) and no accepted pair (0/600). At 0.5 it caught 7
# but also flagged a lilac gate post (C2936) and a house (I297056).
RELIGIOUS_THRESHOLD = float(os.getenv("QR_RELIGIOUS_THRESHOLD", "0.75"))
RELIGIOUS_REMARK = "QR code plates are not allowed on religious places such as temples, churches or dargahs."
# Plate on a stall (tin cabin, kiosk, cart; models/stall_check/, both photos): stalls are
# temporary and can be moved, so the pair is rejected. Trained on 132 stall pairs; in 5-fold
# CV at 0.8 it caught 92 of them and flagged 2 of 507 live houses (F393183, a tin-sheet hut,
# and F543026, a shop) and 5 of 600 accepted pairs (mostly small stalls and kiosks). At 0.9:
# 79 stalls, 1 live house.
STALL_THRESHOLD = float(os.getenv("QR_STALL_THRESHOLD", "0.8"))
STALL_REMARK = ("Please remove the plate from the stall. QR code plates are not allowed on stalls "
                "because stalls are temporary and can be moved.")
# Plate on a shop's rolling shutter (models/shutter_check/, property photo): the wall comes
# first, so the pair is rejected when a masonry wall or pillar beside the shutter is in the
# photo. Close-ups that show only the shutter are accepted. 5-fold CV: at 0.8 the
# on-shutter check found 554 of 597 shutter plates and 2 false ones in 2,011 other photos;
# at 0.85 the wall check found 56 of 100 shutters with a wall beside them and called 6 of
# 245 shutters without one a wall (mostly narrow pillars). At 0.8 it also flagged F543071,
# whose shutters fill the photo (wall 0.84).
SHUTTER_THRESHOLD = float(os.getenv("QR_SHUTTER_THRESHOLD", "0.8"))
WALL_BESIDE_SHUTTER_THRESHOLD = float(os.getenv("QR_WALL_BESIDE_SHUTTER_THRESHOLD", "0.85"))
SHUTTER_REMARK = "Please remove the plate from its current spot and place it on the wall beside the shutter."
# Plate cut off at the edge of the QR photo (half a plate photographed): rescan. The plate
# reaches about 0.27 QR widths left of the code and 1.95 to its right; more than
# PLATE_CUT_MAX QR widths outside the photo (about 11% of the plate) counts as cut off.
# Whole plates on the 270 accepted live houses reach at most 0.22 past an edge.
PLATE_CUT_MAX = float(os.getenv("QR_PLATE_CUT_MAX", "0.25"))
# Shop check on the property photo (models/shop_check/probe.json): the old inspector's
# "Shops" verdict (plate close-up only) counts only when the property looks like a shop or
# stall at this score or more. CV: 88/101 shop/stall photos, 6/507 live houses.
SHOP_THRESHOLD = float(os.getenv("QR_SHOP_THRESHOLD", "0.5"))
# Inspector classes no longer used by the application (owner/rent marks on the plate).
IGNORED_CLASSES = {"write o for owner and r1, r2 for rent", "write r1,r2 or o1, o2 on plate"}
SWAPPED_IMAGES_REMARK = (
    "The property image is not proper. The QR code plate photo was uploaded in place of the property image."
)
# Swapped photos whose QR code is too blurry to read: the matcher's QR locator
# (no decoding) still finds a large square QR box in the plate close-up, while
# the house photo in the reference slot has none. Rule: property QR box width
# within [SWAP_MIN, SWAP_MAX] of the photo width and reference QR box below
# SWAP_REFERENCE_MAX. On 600 accepted pairs: 523/600 swapped pairs caught,
# 1/600 normal pairs flagged. The upper limit skips junk boxes the locator
# sometimes returns on house photos (0.5-0.8 wide; real close-ups stay < 0.45).
SWAP_MIN = float(os.getenv("QR_SWAP_MIN", "0.15"))
SWAP_MAX = float(os.getenv("QR_SWAP_MAX", "0.5"))
SWAP_REFERENCE_MAX = float(os.getenv("QR_SWAP_REFERENCE_MAX", "0.1"))
# Plate detector (plate_detector.py), used when the matcher does not accept:
#  * best confidence < PLATE_PRESENT_THRESHOLD -> reject "plate not shown";
#  * matcher says "not visible" but confidence >= PLATE_VISIBLE_THRESHOLD ->
#    accept the match (plate found, background not checkable) and continue.
# Held-out data (64 "plate not shown" pairs, 400 accept pairs): the second rule
# recovers 20 of the matcher's 30 false "not visible" rejections without
# letting any "plate not shown" pair through (their max was 0.51).
PLATE_PRESENT_THRESHOLD = float(os.getenv("QR_PLATE_PRESENT_THRESHOLD", "0.1"))
PLATE_VISIBLE_THRESHOLD = float(os.getenv("QR_PLATE_VISIBLE_THRESHOLD", "0.55"))
#  * matcher accepted without a background check -> the plate must be
#    confirmed on the property (see process_pair), else "plate not shown".
PLATE_NOT_SHOWN_REMARK = "The plate is not shown in the property image."
# Blurry plate rule. When the plate in the property image is clearly visible,
# its surrounding background must match the reference (the matcher's verdict
# stands). When it is blurry or far away (small, soft, or narrow in the photo)
# the background is not compared: it is enough that the plate is found on the
# property. Found = plate detector confidence >= BLURRY_PLATE_MIN_CONF, box not
# cut off at the photo border, and printed texture inside the box. The inspector
# and the house/door check still run afterwards.
BLURRY_PLATE_MIN_CONF = float(os.getenv("QR_BLURRY_PLATE_MIN_CONF", "0.30"))
BLURRY_PLATE_MIN_TEXTURE = float(os.getenv("QR_BLURRY_PLATE_MIN_TEXTURE", "8"))
CLEAR_PLATE_MIN_SIDE = 24
CLEAR_PLATE_MIN_SHARPNESS = 700.0
# A plate narrower than this fraction of the property photo was shot from a
# distance: its surroundings are too small to compare with the close-up
# reference, so it counts as not clear even if sharp. On 457 labelled pairs, 12
# accepted pairs were rejected by the background check with a confidently found
# plate 8-19% of the photo width; no rejected pair had a confidently found plate.
CLEAR_PLATE_MIN_WIDTH_FRACTION = float(os.getenv("QR_CLEAR_PLATE_MIN_WIDTH_FRACTION", "0.25"))
# Matcher outcomes that the blurry plate rule must not override: decisive
# evidence that does not depend on comparing the wall around the plate.
DECISIVE_MATCHER_METHODS = {"QR payload mismatch"}
# A weaker detection (WEAK_PLATE_MIN_CONF up to BLURRY_PLATE_MIN_CONF) also
# counts as the plate when its printed marks match the reference plate
# (bgcontext.plate_features "plate_res", the plate itself, not the wall).
# Labelled data: weak false hits on "plate not shown/missing" photos reached at
# most 0.80 (0.86 only when cut off at the border); a genuine tiny plate on a
# green door scored 0.94.
WEAK_PLATE_MIN_CONF = float(os.getenv("QR_WEAK_PLATE_MIN_CONF", "0.05"))
WEAK_PLATE_MIN_MARKS = float(os.getenv("QR_WEAK_PLATE_MIN_MARKS", "0.88"))
# Faint plate rule (faint_plate.py): a plate too tiny and blurry for the checks
# above (about 10-40 px wide) counts as found when the faint-plate checker
# recognises it and the house ID stamped on the property photo is the one on the
# QR plate photo (the smudge itself cannot be read). Wider marks are left to the
# plate finder below: signboard text and handwriting were mistaken for plates.
FAINT_PLATE_THRESHOLD = float(os.getenv("QR_FAINT_PLATE_THRESHOLD", "0.95"))  # above 1 turns the rule off
FAINT_PLATE_MAX_WIDTH_FRACTION = float(os.getenv("QR_FAINT_PLATE_MAX_WIDTH_FRACTION", "0.053"))
# Second opinion before "plate not shown": the plate detector misses closer,
# tilted or blurry plates, so models/plate_finder.pt (training/train_plate_finder.py)
# is asked as well, again only when the house IDs match. At 0.5 it found the plate
# on all 40 live houses of 20-21 Nov 2026 (the detector: 31), nothing on 12 flats
# photographed without a plate, and only real plates in the "no plate" folders.
PLATE_FINDER_THRESHOLD = float(os.getenv("QR_PLATE_FINDER_THRESHOLD", "0.5"))  # above 1 turns it off
# Printed house ID on the QR plate (plate_id.py), on the QR plate photo:
# digits scratched, rubbed, painted over or covered -> write the ID with a marker;
# otherwise, less than this share of the number readable by OCR -> rescan.
# A number counts as scratched when the checker is very sure, or fairly sure and
# OCR cannot read the whole number either. Held-out check on 45 scratched plates:
# 39 found; about 5 of 1,500 accepted plates flagged.
SCRATCHED_ID_SURE = float(os.getenv("QR_SCRATCHED_ID_SURE", "0.95"))
SCRATCHED_ID_THRESHOLD = float(os.getenv("QR_SCRATCHED_ID_THRESHOLD", "0.3"))  # both above 1 turn the rule off
READABLE_ID_MIN = float(os.getenv("QR_READABLE_ID_MIN", "0.5"))  # 0 turns the rule off
# Nail checks on the QR plate photo (nail_check.py). Above 1 turns a check off.
NAIL_ON_BARCODE_THRESHOLD = float(os.getenv("QR_NAIL_ON_BARCODE_THRESHOLD", "0.8"))
NAILS_LOOSE_THRESHOLD = float(os.getenv("QR_NAILS_LOOSE_THRESHOLD", "0.7"))
# Below this, a loose nail is only reported when the inspector also finds a fault: a flat nail
# beside its printed circle can look loose to the nail model (F543020, 0.957; on the Nails
# folder the inspector accepts no plate the nail model scores below 0.988).
NAILS_LOOSE_SURE = float(os.getenv("QR_NAILS_LOOSE_SURE", "0.98"))
# In the less-sure "loose" range, one side scored alone (nail_check.NailChecker.side_loose)
# at this value or more rejects the plate without the inspector: a nail that has come out
# on one side (HPSBA-C164159, 0.9993). F543020's flat nails outside the circles score 0.93;
# the highest good-set plate 0.975.
NAIL_SIDE_LOOSE_SURE = float(os.getenv("QR_NAIL_SIDE_LOOSE_SURE", "0.995"))
# A "loose" verdict needs at least this share of each nail strip inside the QR photo;
# otherwise the strip is mostly smeared border pixels and the nails are left to the inspector.
NAIL_STRIP_INSIDE_MIN = float(os.getenv("QR_NAIL_STRIP_INSIDE_MIN", "0.6"))
NAILS_NONE_THRESHOLD = float(os.getenv("QR_NAILS_NONE_THRESHOLD", "0.5"))
NAIL_MISSING_THRESHOLD = float(os.getenv("QR_NAIL_MISSING_THRESHOLD", "0.9"))
# Surely nailed flat on both sides: the inspector's "stick plate properly" (meant for
# glued plates coming off shutters, metal sheets or tiles) does not apply.
NAILED_THRESHOLD = float(os.getenv("QR_NAILED_THRESHOLD", "0.9"))
# Nails are only required on a wall; on a door, board or metal the plate may be glued.
NAIL_WALL_THRESHOLD = float(os.getenv("QR_NAIL_WALL_THRESHOLD", "0.7"))
# Nails cleared: accept unless the inspector gives another fault at least this probability.
NAILS_OK_OTHER_FAULT = float(os.getenv("QR_NAILS_OK_OTHER_FAULT", "0.25"))
NAIL_ON_BARCODE_REMARK = "The nails are not proper because a nail is on the barcode."
NO_NAILS_REMARK = "The nails are not proper. Please apply nails."
# Average "Accept+" probability required for automatic approval. 0.8 was chosen
# on the validation split (see training/reports): it approved ~65% of good
# plates while letting through far fewer rejects than the previous models.
# Lowered to 0.75 to auto-approve more plates (fewer manual reviews).
ACCEPT_THRESHOLD = float(os.getenv("QR_ACCEPT_THRESHOLD", "0.75"))
# Run the inspector models and the matcher's detector on the GPU when one is
# available; QR_DEVICE overrides it (e.g. "cpu", "cuda:0", "cuda:1").
DEVICE = os.getenv("QR_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
INFERENCE_WORKERS = max(
    1,
    int(os.getenv("QR_INFERENCE_WORKERS", str(min(4, os.cpu_count() or 1)))),
)
MAX_PENDING_PAIRS = max(
    INFERENCE_WORKERS,
    int(os.getenv("QR_MAX_PENDING_PAIRS", str(max(100, INFERENCE_WORKERS * 4)))),
)
INFERENCE_POOL = ThreadPoolExecutor(max_workers=INFERENCE_WORKERS, thread_name_prefix="qr-inference")
PENDING_SLOTS = BoundedSemaphore(MAX_PENDING_PAIRS)
# Independent stages of one pair (house ID OCR of both photos, orientation and
# the matcher) run concurrently on this pool; results are still applied in the
# original order, so decisions are unchanged. Separate from INFERENCE_POOL so a
# pair waiting on its stages can never block the stages themselves.
STAGE_POOL = ThreadPoolExecutor(max_workers=INFERENCE_WORKERS * 4, thread_name_prefix="qr-stage")

CLASS_TO_REMARK = {
    "gap between plate and wall": "There is a gap between the plate and the wall. Please make sure the plate sits flat against the wall.",
    "nails not proper": "The nails are not fixed properly. Please fix the plate properly with nails.",
    "rescan scanify image": "Please rescan the Scanify image clearly.",
    "stick plate properly": "Please stick the plate properly.",
    "rescan properly scanify image": "Please rescan the Scanify image clearly.",
    "horizontal pictures": "Please take the pictures in portrait (vertical) orientation.",
    "house id no. missmatch": "The house ID number on the plate does not match the property record.",
    "plate is damaged after installation": "The plate was damaged after installation. Please replace it with a new plate.",
    "plate missing after installation": "The plate is missing after installation. Please reinstall the plate.",
    "plate not visible in property image": "The plate is not visible in the property image. Please retake the photo with the plate clearly visible.",
    "property image not proper": "The property image is not proper. Please retake a clear photo of the property.",
    "show house entrance": "Please show the house entrance in the property image.",
    "show property image long distance": "Please take the property image from a longer distance so that the whole house and the plate are visible.",
    "remove plates": "Please remove the QR plate from its current spot and place it in a more suitable location.",
    "remove dustbin sticker": "Please remove the dustbin sticker.",
    "remove plate when wall is crack": "The wall is cracked. Please remove the plate.",
    "write house id no. on plate with marker": "Please write the house ID number on the plate with a marker.",
}

allowed_origins = [
    origin.strip()
    for origin in os.getenv("QR_API_ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]


class ImagePair(BaseModel):
    QRCodeImage: str
    HouseImage: str
    userId: int | str | None = None
    houseId: int | str | None = None
    # House ID code, e.g. "HPSBA-C118430"; compared with the IDs stamped on both photos.
    houseNo: str | None = None
    QRStatus: int | None = None
    Remark: str | None = None


class BatchRequest(BaseModel):
    items: list[ImagePair] = Field(min_length=1, max_length=100)


class BatchRecordList(RootModel[list[ImagePair]]):
    root: list[ImagePair] = Field(min_length=1, max_length=100)


app = FastAPI(title="QR Plate Match and Inspect API", version="1.0.0")
WEB_ROOT = APP_ROOT / "web"
app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)
@lru_cache(maxsize=1)
def get_matcher():
    return HybridImageMatcher(device=DEVICE)


@lru_cache(maxsize=1)
def get_house_checker():
    return HouseDoorChecker(threshold=HOUSE_CHECK_THRESHOLD, device=DEVICE)


@lru_cache(maxsize=1)
def get_banner_checker():
    return UnderConstructionChecker(get_house_checker(), probe_path=APP_ROOT / "models" / "banner_check" / "probe.json")


@lru_cache(maxsize=1)
def get_spot_checker():
    return UnderConstructionChecker(get_house_checker(), probe_path=APP_ROOT / "models" / "spot_check" / "probe.json")


class DoorChecker:
    """Plate on a house door? Masonry wall beside the door? (logistic regressions on CLIP embeddings)"""

    def __init__(self, house_checker):
        self.house_checker = house_checker
        self.models = {}
        for name in ("door", "wall"):
            data = json.loads((APP_ROOT / "models" / "door_check" / f"{name}.json").read_text())
            self.models[name] = (np.asarray(data["weights"], dtype=np.float32), float(data["bias"]))

    def _score(self, name, features) -> float:
        weights, bias = self.models[name]
        return float(1 / (1 + np.exp(-(features @ weights + bias))))

    def check(self, reference: Image.Image, property_image: Image.Image) -> tuple[float, float]:
        photo = self.house_checker.embed(property_image)
        return self._score("door", np.concatenate([self.house_checker.embed(reference), photo])), self._score("wall", photo)


@lru_cache(maxsize=1)
def get_door_checker():
    return DoorChecker(get_house_checker())


@lru_cache(maxsize=1)
def get_spot_closeup_probe():
    data = json.loads((APP_ROOT / "models" / "spot_check" / "closeup.json").read_text())
    return np.asarray(data["weights"], dtype=np.float32), float(data["bias"])


def spot_closeup_probability(reference: Image.Image) -> float:
    """Location check on the QR photo alone: how likely the plate is on an unsuitable spot."""
    weights, bias = get_spot_closeup_probe()
    return float(1 / (1 + np.exp(-(get_house_checker().embed(reference) @ weights + bias))))


@lru_cache(maxsize=1)
def get_shop_probe():
    data = json.loads((APP_ROOT / "models" / "shop_check" / "probe.json").read_text())
    return np.asarray(data["weights"], dtype=np.float32), float(data["bias"])


def shop_probability(property_image: Image.Image) -> float:
    """How likely the property photo shows a shop, stall or cabin rather than a house."""
    weights, bias = get_shop_probe()
    return float(1 / (1 + np.exp(-(get_house_checker().embed(property_image) @ weights + bias))))


@lru_cache(maxsize=1)
def get_damage_checker():
    return DamageChecker(get_house_checker(), get_matcher())


def damage_remark(reasons: dict[str, float]) -> str:
    """The damaged-plate remark with its reason (the usual kinds of damage if unsure)."""
    reason = max(reasons, key=reasons.get) if reasons else None
    if reason is None or reason not in DAMAGE_REASONS or reasons[reason] < DAMAGE_REASON_SURE:
        reason = None
    return DAMAGE_REMARK.format(reason=DAMAGE_REASONS[reason])


@lru_cache(maxsize=1)
def get_under_construction_checker():
    return UnderConstructionChecker(get_house_checker(), threshold=UNDER_CONSTRUCTION_THRESHOLD)


@lru_cache(maxsize=1)
def get_house_id_reader():
    return HouseIdReader()


def wrong_series_remark(ids) -> str | None:
    """Remark when any ID belongs to a known non-house plate series, else None."""
    wrong = sorted({series(i) for i in ids if i and series(i) in OTHER_SERIES})
    if not wrong:
        return None
    return NOT_HOUSE_PLATE_REMARK.format(kind=OTHER_SERIES[wrong[0]], series=wrong[0], expected=PLATE_SERIES)


def house_ids_mismatch(reference_id: str | None, property_id: str | None, house_no) -> bool:
    """True when any two of the readable IDs (both photo stamps + houseNo) differ."""
    ids = [reference_id, property_id, normalize_id(house_no)]
    keys = {comparison_key(i) for i in ids if i}
    return len(keys) > 1


@lru_cache(maxsize=1)
def get_orientation_checker():
    return OrientationChecker(device=DEVICE)


@lru_cache(maxsize=1)
def get_plate_detector():
    return PlateDetector(device=DEVICE)


@lru_cache(maxsize=1)
def get_plate_finder():
    return PlateDetector(APP_ROOT / "models" / "plate_finder.pt", device=DEVICE)


@lru_cache(maxsize=1)
def get_plate_counter():
    return PlateDetector(APP_ROOT / "models" / "plate_counter.pt", device=DEVICE)


@lru_cache(maxsize=1)
def get_scratched_id_checker():
    return ScratchedIdChecker(device=DEVICE)


@lru_cache(maxsize=1)
def get_nail_checker():
    return NailChecker(device=DEVICE)


@lru_cache(maxsize=1)
def get_religious_checker():
    return ReligiousPlaceChecker(device=DEVICE)


@lru_cache(maxsize=1)
def get_stall_checker():
    return StallChecker(device=DEVICE)


@lru_cache(maxsize=1)
def get_shutter_checker():
    return ShutterChecker(get_house_checker(), device=DEVICE)


@lru_cache(maxsize=1)
def get_gap_checker():
    return GapChecker(device=DEVICE)


def gap_probability(reference: Image.Image) -> float | None:
    """How likely the plate stands off the wall (None if the QR code can't be located)."""
    box = qr_box(get_matcher(), reference)
    return None if box is None else get_gap_checker().probability(reference, box)


def nail_verdict(reference: Image.Image, property_image: Image.Image | None = None) -> tuple[str, str | None]:
    """("barcode" | "bad" | "loose" | "nailed" | "door" | "ok" | "unknown", remark) for the nails on the QR plate photo.

    "loose": the nail model is less sure (below NAILS_LOOSE_SURE); the plate is rejected only if
    the inspector does not accept it.

    "door": glued on a house door with no wall beside it, which is accepted.
    "nailed": surely nailed flat on both sides; such a plate does not need to be stuck.
    "fixed": nails fixed properly (less sure than "nailed"); "present": nails on both sides,
    but the photo is too soft to tell whether they are flat. Neither needs to be stuck.

    "ok" includes a glued plate without nails on anything but a wall, and nails
    outside the printed circles. "unknown" leaves the decision to the inspector.
    """
    box = qr_box(get_matcher(), reference)
    if box is None:
        return "unknown", None
    checker = get_nail_checker()
    plate = plate_crop(reference, box)
    sides, on_barcode = checker.check(plate)
    if on_barcode >= NAIL_ON_BARCODE_THRESHOLD:
        return "barcode", NAIL_ON_BARCODE_REMARK
    if sides["loose"] >= NAILS_LOOSE_THRESHOLD:
        if side_coverage(reference, box) < NAIL_STRIP_INSIDE_MIN:
            return "unknown", None
        sure = sides["loose"] >= NAILS_LOOSE_SURE or max(checker.side_loose(plate)) >= NAIL_SIDE_LOOSE_SURE
        return ("bad" if sure else "loose"), CLASS_TO_REMARK["nails not proper"]
    no_nails, one_missing = sides["none"] >= NAILS_NONE_THRESHOLD, sides["missing"] >= NAIL_MISSING_THRESHOLD
    if no_nails and property_image is not None:
        door, wall = get_door_checker().check(reference, property_image)
        if door >= DOOR_THRESHOLD:
            return ("bad", WALL_FIRST_REMARK) if wall >= WALL_BESIDE_DOOR_THRESHOLD else ("door", None)
    if no_nails or one_missing:
        if checker.wall_probability(get_house_checker(), reference, box) >= NAIL_WALL_THRESHOLD:
            return "bad", NO_NAILS_REMARK
        return "ok", None
    if sides["flat"] >= NAILED_THRESHOLD:
        return "nailed", None
    if sides["flat"] >= 0.5:
        return "fixed", None
    return ("present", None) if sides["none"] + sides["missing"] < NAILS_PRESENT_MAX else ("unknown", None)


def plate_cut_off(reference: Image.Image) -> bool:
    """Part of the plate is outside the QR photo (estimated from the QR code's position)."""
    box = qr_box(get_matcher(), reference)
    if box is None:
        return False
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    width, height = reference.size
    outside = max(0.27 * w - x1, x1 + 1.95 * w - width) / w
    outside_v = max(0.3 * h - y1, y2 + 0.3 * h - height) / h
    return outside > PLATE_CUT_MAX or outside_v > PLATE_CUT_MAX


def qr_photo_is_clear(reference: Image.Image, known_id: str | None) -> bool:
    """The QR code is large and sharp, the whole plate is in the photo and the code reads as known_id."""
    box = qr_box(get_matcher(), reference)
    if box is None or not known_id:
        return False
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    width, height = reference.size
    # The plate reaches about 0.27 code widths left of the code and 1.95 to its right.
    if w < CLEAR_QR_MIN_PX or x1 - 0.2 * w < 0 or x1 + 1.85 * w > width or y1 - 0.15 * h < 0 or y2 + 0.15 * h > height:
        return False
    gray = np.asarray(reference.convert("L"))[int(y1):int(y2), int(x1):int(x2)]
    gray = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA).astype(np.float32)
    edges = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    contrast = np.percentile(gray, 95) - np.percentile(gray, 5) + 1
    if np.percentile(edges, 99) / contrast < CLEAR_QR_MIN_SHARPNESS:
        return False
    return comparison_key(known_id) in {comparison_key(i) for i in get_house_id_reader().read_qr_ids(reference)}


def printed_id_remark(reference: Image.Image, known_id: str | None, check_readable: bool = True) -> str | None:
    """Remark when the house ID printed on the plate is scratched or unreadable, else None."""
    box = qr_box(get_matcher(), reference)
    if box is None:
        return None
    strip = id_strip(reference, box)
    scores = get_scratched_id_checker().probabilities(strip)
    if scores["other"] > 0.5:
        return None  # the crop missed the printed line: nothing to judge
    scratched, scratched_remark = scores["scratched"], CLASS_TO_REMARK["write house id no. on plate with marker"]
    if scratched >= SCRATCHED_ID_SURE:
        return scratched_remark
    if not known_id:
        return None
    number, reader = id_number(known_id), get_house_id_reader()
    readable = reader.read_printed_number(strip, number)
    if scratched >= SCRATCHED_ID_THRESHOLD and readable < 1:
        return scratched_remark
    if check_readable and readable < READABLE_ID_MIN:
        # The crop may be slightly off: read the whole printed half before deciding.
        if reader.read_printed_number(wide_crop(reference, box), number) < READABLE_ID_MIN:
            return CLASS_TO_REMARK["rescan scanify image"]
    return None


@lru_cache(maxsize=1)
def get_faint_plate_finder():
    return FaintPlateFinder(get_plate_detector(), device=DEVICE)


@lru_cache(maxsize=4)
def get_model(path: str):
    return YOLO(path)


def decode_image(value: str, field_name: str) -> Image.Image:
    """Decode raw base64 or a data:image/...;base64,... value."""
    encoded = "".join(value.strip().split())
    if encoded.lower().startswith("data:"):
        header, separator, encoded = encoded.partition(",")
        if not separator or ";base64" not in header.lower():
            raise HTTPException(400, f"{field_name} must be a base64 encoded image.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, f"{field_name} contains invalid base64 data.") from None
    if not raw:
        raise HTTPException(400, f"{field_name} is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"{field_name} exceeds the 25 MB image limit.")
    try:
        with Image.open(BytesIO(raw)) as image:
            image.load()
            # Apply the camera's EXIF rotation so the image is analysed the way
            # it is displayed (phones often store portrait photos sideways).
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, f"{field_name} is not a supported image.") from None


def located_qr_fraction(matcher, image: Image.Image) -> float:
    """Width of the largest square QR box the matcher locates, as a fraction of the photo width."""
    best = 0.0
    width, height = image.size
    for x1, y1, x2, y2 in matcher._find_qr_boxes(np.asarray(image)):
        w, h = x2 - x1, y2 - y1
        inside = x1 >= -2 and y1 >= -2 and x2 <= width + 2 and y2 <= height + 2
        if inside and h > 0 and 0.75 <= w / h <= 1.33:
            best = max(best, w / width)
    return best


def images_swapped(matcher, reference: Image.Image, property_image: Image.Image) -> bool:
    prop = located_qr_fraction(matcher, property_image)
    return SWAP_MIN <= prop <= SWAP_MAX and located_qr_fraction(matcher, reference) < SWAP_REFERENCE_MAX


def result(images: ImagePair, qr_status=None, remark=None, manual_review=False, reason=None):
    """Return only the fields the existing frontend needs to update its record.

    For manual review, ``QRStatus`` is null and ``Remark`` (also returned as
    ``manual_review_reason``) explains why a person is needed.
    """
    if manual_review:
        remark = reason or "The result could not be decided automatically."
    response = {
        "QRStatus": qr_status,
        "Remark": remark,
        "manual_review": manual_review,
    }
    if manual_review:
        response["manual_review_reason"] = remark
    if images.userId is not None:
        response["userId"] = images.userId
    if images.houseId is not None:
        response["houseId"] = images.houseId
    if images.houseNo is not None:
        response["houseNo"] = images.houseNo
    return response


def legacy_top_class(reference: Image.Image) -> tuple[str, float] | None:
    """Top class and its average probability from the legacy (pre-retraining) models."""
    predictions = []
    for path in LEGACY_SHOP_MODEL_PATHS:
        if not path.is_file():
            continue
        output = get_model(str(path)).predict(source=reference, device=DEVICE, verbose=False)[0]
        probabilities = output.probs.data.detach().cpu().numpy().astype(float)
        predictions.append({str(output.names[i]): float(probabilities[i]) for i in range(len(probabilities))})
    if not predictions:
        return None
    averages = {
        label: float(np.mean([scores.get(label, 0.0) for scores in predictions]))
        for label in set().union(*predictions)
    }
    highest = max(averages, key=averages.get)
    return highest, averages[highest]


def inspect_reference(reference: Image.Image, images: ImagePair, nails_ok: bool = False, spot_ok: bool = False, nailed: bool = False,
                      nails_present: bool = False, property_image: Image.Image | None = None,
                      on_door: bool = False, qr_clear: bool = False, damage: tuple[float, dict] | None = None,
                      gap: float | None = None):
    legacy = legacy_top_class(reference)
    if legacy is not None:
        legacy_class, legacy_confidence = legacy
        # The close-up alone often looks like a shop plate; the property photo decides.
        if "shop" in legacy_class.casefold() and (
            property_image is None or shop_probability(property_image) >= SHOP_THRESHOLD
        ):
            return result(
                images, qr_status=None, remark=images.Remark, manual_review=True,
                reason=(
                    f"The inspector classified the plate as 'Shops' ({legacy_confidence:.0%} confidence); "
                    "this category needs manual review."
                ),
            )
        # The legacy models were better at plates on trees/poles: trust a
        # confident REMOVE PLATES from them (good held-out plates scored <= 0.52).
        if not on_door and legacy_class.strip().casefold() == "remove plates" and legacy_confidence >= LEGACY_REMOVE_PLATES_THRESHOLD:
            return result(images, qr_status=0, remark=CLASS_TO_REMARK["remove plates"])
    if damage is not None and damage[0] >= DAMAGE_SURE:
        return result(images, qr_status=0, remark=damage_remark(damage[1]))
    if gap is not None and gap >= GAP_THRESHOLD:
        return result(images, qr_status=0, remark=CLASS_TO_REMARK["gap between plate and wall"])
    predictions = []
    for name, path in MODEL_PATHS:
        if not path.is_file():
            continue
        output = get_model(str(path)).predict(source=reference, device=DEVICE, verbose=False)[0]
        probabilities = output.probs.data.detach().cpu().numpy().astype(float)
        predictions.append(
            (name, {str(output.names[i]): float(probabilities[i]) for i in range(len(probabilities))})
        )
    if not predictions:
        raise HTTPException(503, "Inspector model weights are missing from the server.")

    classes = set().union(*(scores.keys() for _, scores in predictions))
    averages = {
        label: float(np.mean([scores.get(label, 0.0) for _, scores in predictions]))
        for label in classes
    }
    # Complaints cleared by the nail check and the location check do not count;
    # the inspector judges everything else.
    cleared = set(IGNORED_CLASSES)
    if nails_ok:
        cleared.add("nails not proper")
    if nails_present:  # "stick the plate properly" is for glued plates without nails
        cleared.add("stick plate properly")
    sure = max((v for k, v in averages.items() if k.strip().casefold() == "remove plates"), default=0.0)
    if nailed or on_door:
        cleared |= {"nails not proper", "stick plate properly"}
    if max((v for k, v in averages.items() if k.strip().casefold().startswith("remove plate when wall")), default=1.0) < CRACKED_WALL_SURE:
        cleared.add(next(k for k in averages if k.strip().casefold().startswith("remove plate when wall")).strip().casefold())
    if qr_clear:
        cleared.add("rescan scanify image")
    if damage is not None and damage[0] < DAMAGE_THRESHOLD:
        cleared.add("plate is damaged after installation")
    if on_door or (spot_ok and sure < SPOT_INSPECTOR_SURE):
        cleared.add("remove plates")
    if cleared:
        main_complaint = max(averages, key=averages.get).strip().casefold()
        void = [label for label in averages if label.strip().casefold() in cleared]
        rest = max(1e-6, 1 - sum(averages.pop(label) for label in void))
        other_fault = max((v for k, v in averages.items() if k.strip().casefold() != "accept+"), default=0.0)
        # With its main complaint void, a weak second guess is no reason to reject.
        if main_complaint in cleared | {"accept+"} and other_fault < NAILS_OK_OTHER_FAULT:
            return result(images, qr_status=1, remark="")
        averages = {label: value / rest for label, value in averages.items()}
        predictions = [(name, {k: v for k, v in scores.items() if k not in void}) for name, scores in predictions]
    highest = max(averages, key=averages.get)
    winners = [max(scores, key=scores.get).strip().casefold() for _, scores in predictions]
    nail_manual = highest.strip().casefold() == "accept+" and any(w == "nails not proper" for w in winners)
    normalized = " ".join(highest.strip().split()).casefold()
    reason = None
    if nail_manual:
        reason = (
            "The inspector leans towards approval, but one model flagged the nails as not "
            "properly fixed. Please check the nails manually."
        )
    elif any(word in normalized for word in ("shop", "store", "merchant", "metal")):
        reason = (
            f"The inspector classified the plate as '{highest.strip()}' "
            f"({averages[highest]:.0%} confidence); this category needs manual review."
        )
    if reason:
        return result(images, qr_status=None, remark=images.Remark, manual_review=True, reason=reason)
    if normalized == "accept+":
        # Auto-approve only confident predictions; uncertain ones go to a person.
        if averages[highest] < ACCEPT_THRESHOLD:
            ranked = sorted(averages.items(), key=lambda kv: kv[1], reverse=True)
            runner_up = next((label for label, _ in ranked if label != highest), None)
            reason = (
                f"The inspector's approval confidence is {averages[highest]:.0%}, below the "
                f"{ACCEPT_THRESHOLD:.0%} needed for automatic approval."
            )
            if runner_up:
                reason += f" The next most likely issue is '{runner_up.strip()}' ({averages[runner_up]:.0%})."
            return result(images, qr_status=None, remark=images.Remark, manual_review=True, reason=reason)
        return result(images, qr_status=1, remark="")
    remark = CLASS_TO_REMARK.get(normalized, f"Rejected by the inspector: {highest.strip()}.")
    if normalized == "plate is damaged after installation" and damage is not None:
        remark = damage_remark(damage[1])
    return result(images, qr_status=0, remark=remark)


@app.on_event("startup")
def warm_up_models():
    """Load every model (and run each once) at startup, so the first request is
    as fast as later ones instead of paying several seconds of lazy loading."""
    if os.getenv("QR_SKIP_WARMUP"):
        return
    blank = Image.new("RGB", (762, 1016), (200, 200, 200))
    get_house_id_reader().read(blank)
    get_orientation_checker().sideways_probability(blank)
    get_matcher()._region_detections(blank, "qr code . plate .")
    get_plate_detector().detect(blank)
    get_plate_finder().detect(blank)
    get_plate_counter().detect(blank, imgsz=PLATE_COUNTER_SIZE)
    get_matcher().find_plates(blank, 0.5)
    get_scratched_id_checker().probabilities(np.full((224, 448, 3), 200, np.uint8))
    get_faint_plate_finder().model.predict(blank, imgsz=96, device=DEVICE, verbose=False)
    get_nail_checker().check(np.full((360, 640, 3), 200, np.uint8))
    get_religious_checker().probability(blank, blank)
    get_stall_checker().probability(blank, blank)
    get_shutter_checker().on_shutter(blank, [0, 0, 32, 20])
    get_gap_checker().model.predict(np.full((384, 384, 3), 200, np.uint8), imgsz=320, device=DEVICE, verbose=False)
    for _name, path in MODEL_PATHS:
        if path.is_file():
            get_model(str(path)).predict(source=blank, device=DEVICE, verbose=False)
    legacy_top_class(blank)
    get_house_checker().check(blank)
    get_under_construction_checker().probability(blank, blank)
    get_banner_checker().probability(blank, blank)
    get_spot_checker().probability(blank, blank)
    get_door_checker().check(blank, blank)


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


@app.get("/")
def frontend():
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/upload")
def upload_frontend():
    return FileResponse(WEB_ROOT / "upload" / "index.html")


@app.post("/api/inspect")
def inspect_pair(images: ImagePair):
    future = submit_pair(images)
    if future is None:
        raise HTTPException(503, "Image processing is at capacity; retry this request shortly.")
    return future.result()


def submit_pair(images: ImagePair):
    """Submit one pair to the bounded shared inference pool, or decline if full."""
    if not PENDING_SLOTS.acquire(blocking=False):
        return None
    try:
        future = INFERENCE_POOL.submit(process_pair, images)
    except Exception:
        PENDING_SLOTS.release()
        raise
    future.add_done_callback(lambda _: PENDING_SLOTS.release())
    return future


def plate_is_clear(stats: dict, plate_width: float, image_width: int) -> bool:
    """Plate big and sharp enough for its surrounding background to be compared."""
    return (
        stats["min_side"] >= CLEAR_PLATE_MIN_SIDE
        and stats["sharpness"] >= CLEAR_PLATE_MIN_SHARPNESS
        and plate_width >= CLEAR_PLATE_MIN_WIDTH_FRACTION * image_width
    )


def find_blurry_property_plate(
    reference: Image.Image, property_image: Image.Image, match: dict, only_unclear: bool = True
) -> dict | None:
    """Return the blurry plate found on the property, or None.

    None when the plate is clearly visible (its background verdict stands) or
    when no plate is found on the property. With only_unclear=False any plate
    found on the property is returned (used to confirm the matcher's
    "background not checkable" acceptances).
    """
    # The matcher reports its candidate in the coordinates of the photo it
    # matched on, which is downscaled to HybridImageMatcher.MATCH_MAX_SIDE.
    candidate = match.get("candidate_qr_box") if only_unclear else None
    if candidate:
        scale = min(1.0, HybridImageMatcher.MATCH_MAX_SIDE / max(property_image.size))
        qr_box = [v / scale for v in candidate]
        # The candidate is the QR code; the plate is about 2.45x as wide.
        plate_width = 2.45 * (qr_box[2] - qr_box[0])
        if plate_is_clear(plate_region_stats(property_image, qr_box), plate_width, property_image.width):
            return None
    reference_qr = None
    for confidence, box in get_plate_detector().detect(property_image, min_conf=WEAK_PLATE_MIN_CONF):
        stats = plate_region_stats(property_image, box)
        if stats["at_edge"] or stats["texture"] < BLURRY_PLATE_MIN_TEXTURE:
            continue  # cut off at the border or a plain wall patch: not a plate on the property
        found = {"plate_confidence": confidence, "plate_box": [round(v) for v in box]}
        if confidence >= BLURRY_PLATE_MIN_CONF:
            # A clear plate must pass the background check instead.
            clear = only_unclear and plate_is_clear(stats, box[2] - box[0], property_image.width)
            return None if clear else found
        if only_unclear and plate_is_clear(stats, box[2] - box[0], property_image.width):
            continue
        # Weak detection: confirm it by the plate's own printed marks.
        if reference_qr is None:
            boxes = get_matcher()._find_qr_boxes(np.asarray(reference.convert("RGB")))
            if not boxes:
                return None
            reference_qr = boxes[0]
        marks = bgcontext.plate_features(
            np.asarray(reference.convert("RGB")), reference_qr,
            np.asarray(property_image.convert("RGB")), HybridImageMatcher.plate_box_to_qr_box(box),
        )
        if marks and marks["plate_res"] >= WEAK_PLATE_MIN_MARKS:
            return {**found, "plate_marks": marks["plate_res"]}
    return None


def find_missed_plate(
    property_image: Image.Image, reference_ids, property_id: str | None, allow_clear: bool = True
) -> dict | None:
    """A plate on the property that the plate detector missed, or None.

    See FAINT_PLATE_THRESHOLD and PLATE_FINDER_THRESHOLD. With allow_clear=False a
    clearly visible plate is not returned (the matcher's background verdict stands).
    """
    if not property_id or comparison_key(property_id) not in {comparison_key(i) for i in reference_ids if i}:
        return None
    if FAINT_PLATE_THRESHOLD <= 1:
        for probability, confidence, box in get_faint_plate_finder().candidates(property_image):
            if probability >= FAINT_PLATE_THRESHOLD and box[2] - box[0] <= FAINT_PLATE_MAX_WIDTH_FRACTION * property_image.width:
                return {
                    "plate_confidence": confidence,
                    "faint_plate_probability": probability,
                    "plate_box": [round(v) for v in box],
                }
    if PLATE_FINDER_THRESHOLD <= 1:
        for confidence, box in get_plate_finder().detect(property_image, min_conf=PLATE_FINDER_THRESHOLD):
            stats = plate_region_stats(property_image, box)
            if stats["at_edge"]:
                continue
            if not allow_clear and plate_is_clear(stats, box[2] - box[0], property_image.width):
                continue
            return {"plate_confidence": confidence, "plate_box": [round(v) for v in box]}
    return None


MULTIPLE_PLATES_SIZES = (1024, 1280, 1600)


def property_too_close(reference: Image.Image, property_image: Image.Image) -> bool:
    """The property photo shows almost the same view as the QR photo (taken too close)."""
    ref = [b for b in get_plate_finder().detect(reference) if b[0] >= 0.3]
    prop = [b for b in get_plate_detector().detect(property_image) if b[0] >= 0.3]
    if not ref or not prop:
        return False
    ref_width = (ref[0][1][2] - ref[0][1][0]) / reference.width
    prop_width = (prop[0][1][2] - prop[0][1][0]) / property_image.width
    if prop_width <= 0 or ref_width / prop_width > CLOSE_PROPERTY_ZOOM:
        return False
    checker = get_house_checker()
    a, b = checker.embed(reference), checker.embed(property_image)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) >= CLOSE_PROPERTY_SIMILARITY


def property_plate(property_image: Image.Image) -> tuple[list | None, bool]:
    """(box, banded) for the most likely plate in the property photo.

    box is None when no plate is found; banded is True for a banded, non-house plate.
    """
    boxes = get_plate_finder().detect(property_image, min_conf=BANDED_PLATE_MIN_CONF) or get_plate_detector().detect(
        property_image, min_conf=BANDED_PLATE_MIN_CONF
    )
    if not boxes:
        return None, False
    return boxes[0][1], banded_plate(property_image, boxes[0][1])


def on_shutter_beside_wall(property_image: Image.Image, box) -> bool:
    """The plate (box in the property photo) is on a rolling shutter with a wall or pillar beside the shutter."""
    if box is None:
        return False
    checker = get_shutter_checker()
    return (
        checker.on_shutter(property_image, box) >= SHUTTER_THRESHOLD
        and checker.wall_beside(property_image) >= WALL_BESIDE_SHUTTER_THRESHOLD
    )


def box_overlap(a, b) -> float:
    """Intersection of two boxes as a fraction of the smaller one."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(smaller, 1e-9)


def separate_boxes(boxes):
    """The boxes that do not overlap an earlier one."""
    kept = []
    for box in boxes:
        if all(box_overlap(box, k) < 0.2 for k in kept):
            kept.append(box)
    return kept


def paint_over(image: Image.Image, box, grow: float = 0.25) -> Image.Image:
    """Copy of the image with the box (grown by `grow` on each side) filled with the median colour around it."""
    pixels = np.asarray(image.convert("RGB")).copy()
    height, width = pixels.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    fx1, fy1 = int(max(0, x1 - grow * w)), int(max(0, y1 - grow * h))
    fx2, fy2 = int(min(width, x2 + grow * w)), int(min(height, y2 + grow * h))
    rx1, ry1 = int(max(0, fx1 - 0.3 * w)), int(max(0, fy1 - 0.3 * h))
    rx2, ry2 = int(min(width, fx2 + 0.3 * w)), int(min(height, fy2 + 0.3 * h))
    ring = np.concatenate([
        pixels[ry1:ry2, rx1:fx1].reshape(-1, 3), pixels[ry1:ry2, fx2:rx2].reshape(-1, 3),
        pixels[ry1:fy1, fx1:fx2].reshape(-1, 3), pixels[fy2:ry2, fx1:fx2].reshape(-1, 3),
    ])
    pixels[fy1:fy2, fx1:fx2] = np.median(ring, axis=0).astype(np.uint8) if len(ring) else 128
    return Image.fromarray(pixels)


def sibling_plates(property_image: Image.Image, box, max_candidates: int = 10) -> list:
    """Boxes of other plates in the property photo that look like the small plate in box.

    The plate (with a 2 px margin) is matched over the grey photo, scaled so that the plate
    is at most 40 px wide; the best places are checked by the faint-plate classifier on a
    copy of the photo with the plate painted over (its patches are 3 plate widths wide, so
    an empty spot beside the plate would otherwise show the plate itself).
    """
    if SIBLING_PLATE_THRESHOLD > 1 or box[2] - box[0] > SIBLING_PLATE_MAX_WIDTH_FRACTION * property_image.width:
        return []
    scale = min(1.0, 40 / max(box[2] - box[0], 1))
    image = property_image if scale == 1 else property_image.resize(
        (max(1, round(property_image.width * scale)), max(1, round(property_image.height * scale))), Image.BILINEAR
    )
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    height, width = gray.shape
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    mx1, my1, mx2, my2 = max(0, x1 - 2), max(0, y1 - 2), min(width, x2 + 2), min(height, y2 + 2)
    if x2 - x1 < 6 or y2 - y1 < 4:
        return []
    score = cv2.matchTemplate(gray, gray[my1:my2, mx1:mx2], cv2.TM_CCOEFF_NORMED)
    tw, th = mx2 - mx1, my2 - my1
    candidates = []
    for _ in range(max_candidates):
        _, best, _, (x, y) = cv2.minMaxLoc(score)
        if best < SIBLING_PLATE_MIN_SIMILARITY:
            break
        score[max(0, y - th // 2):y + th // 2 + 1, max(0, x - tw // 2):x + tw // 2 + 1] = -1
        found = [x + x1 - mx1, y + y1 - my1, x + x1 - mx1 + x2 - x1, y + y1 - my1 + y2 - y1]
        if box_overlap(found, [x1, y1, x2, y2]) < 0.2:
            candidates.append(found)
    if not candidates:
        return []
    probabilities = get_faint_plate_finder().plate_probabilities(paint_over(image, [x1, y1, x2, y2]), candidates)
    plates = separate_boxes([c for c, p in zip(candidates, probabilities) if p >= SIBLING_PLATE_THRESHOLD])
    return [[v / scale for v in c] for c in plates]


def count_plates(property_image: Image.Image) -> int:
    """Number of separate QR plates in the property photo.

    Small, distant plates are found at different photo sizes by different detectors,
    so both plate detectors run at MULTIPLE_PLATES_SIZES. A plate counts if the plate
    finder sees it at the normal size, or at least two of these runs agree on it
    (a single run also fires on signs and symbols). When only one plate is found,
    plates that look like it are counted too (sibling_plates). When at most one plate
    is found, a row or grid of small, faint plates is looked for (small_plate_count).
    """
    clusters = []  # [box, runs that found it]
    finder_boxes = []
    for name, detector in (("finder", get_plate_finder()), ("detector", get_plate_detector())):
        for size in MULTIPLE_PLATES_SIZES:
            boxes = detector.detect(property_image, min_conf=MULTIPLE_PLATES_THRESHOLD, imgsz=size)
            if name == "finder" and size == 1024:
                finder_boxes = [box for _, box in boxes]
            for _, box in boxes:
                for cluster in clusters:
                    if box_overlap(box, cluster[0]) >= 0.5:
                        cluster[1].add((name, size))
                        break
                else:
                    clusters.append([box, {(name, size)}])
    finder_boxes = separate_boxes(finder_boxes)
    agreed = separate_boxes([box for box, runs in clusters if len(runs) >= 2])
    plates = finder_boxes if len(finder_boxes) >= len(agreed) else agreed
    count = 1 + len(sibling_plates(property_image, plates[0])) if len(plates) == 1 else len(plates)
    return count if count >= 2 else max(count, small_plate_count(property_image))


def plate_similarity(gray: np.ndarray, a, b) -> float:
    """Correlation of the grey crops of two boxes, both shrunk to 24 x 16 pixels."""
    crops = []
    for x1, y1, x2, y2 in (a, b):
        crop = gray[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
        if crop.size == 0:
            return -1.0
        crop = cv2.resize(crop, (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        crops.append(crop - crop.mean())
    return float((crops[0] * crops[1]).sum() / (np.linalg.norm(crops[0]) * np.linalg.norm(crops[1]) + 1e-6))


def lined_up(a, b) -> bool:
    """Two plate boxes side by side (sharing at least half their height, apart by at least 0.15
    plate widths) or one above the other (sharing at least half their width, apart by at least
    0.3 plate heights). A box touching the plate is a stain or shadow on it (I296423)."""
    width, height = max(a[2] - a[0], b[2] - b[0]), max(a[3] - a[1], b[3] - b[1])
    share_y = (min(a[3], b[3]) - max(a[1], b[1])) / max(min(a[3] - a[1], b[3] - b[1]), 1e-6)
    share_x = (min(a[2], b[2]) - max(a[0], b[0])) / max(min(a[2] - a[0], b[2] - b[0]), 1e-6)
    gap_x = max(a[0], b[0]) - min(a[2], b[2])
    gap_y = max(a[1], b[1]) - min(a[3], b[3])
    return (share_y >= 0.5 and gap_x >= 0.15 * width) or (share_x >= 0.5 and gap_y >= 0.3 * height)


def row_of_plates(gray: np.ndarray, boxes) -> int:
    """Size of the largest group of alike boxes (one box and those like it) in which one is lined
    up with the first; 1 if there is none. See PLATE_COUNTER_*."""
    best = min(len(boxes), 1)
    for main in boxes[:5]:
        width = main[2] - main[0]
        alike = [
            box for box in boxes
            if box is not main
            and max(box[2] - box[0], width) <= PLATE_COUNTER_MAX_WIDTH_RATIO * min(box[2] - box[0], width)
            and plate_similarity(gray, main, box) >= PLATE_COUNTER_MIN_SIMILARITY
        ]
        if any(lined_up(main, box) for box in alike):
            best = max(best, 1 + len(alike))
    return best


def small_plate_count(property_image: Image.Image) -> int:
    """Number of plates in a row or grid of small, faint plates (see PLATE_COUNTER_*), else at most 1."""
    if PLATE_COUNTER_MIN_CONF > 1:
        return 0
    found = get_plate_counter().detect(property_image, min_conf=PLATE_COUNTER_MIN_CONF, imgsz=PLATE_COUNTER_SIZE)
    boxes = separate_boxes([box for _, box in found])
    if len(boxes) < 2:
        return len(boxes)
    return row_of_plates(cv2.cvtColor(np.asarray(property_image.convert("RGB")), cv2.COLOR_RGB2GRAY), boxes)


def process_pair(images: ImagePair):
    if not images.QRCodeImage.strip():
        raise HTTPException(422, "QRCodeImage must contain a base64 encoded image.")
    if not images.HouseImage.strip():
        raise HTTPException(422, "HouseImage must contain a base64 encoded image.")
    reference = decode_image(images.QRCodeImage, "QRCodeImage")
    property_image = decode_image(images.HouseImage, "HouseImage")
    # First check: two different photos must be sent.
    if image_difference(reference, property_image) <= SAME_IMAGE_MAX_DIFFERENCE:
        return result(images, qr_status=0, remark=SAME_IMAGE_REMARK)
    is_landscape = property_image.width > property_image.height * HORIZONTAL_ASPECT_RATIO
    reader, orientation, matcher = get_house_id_reader(), get_orientation_checker(), get_matcher()
    # Start the independent stages together. The matcher is started speculatively;
    # its result is only used if the earlier checks pass.
    reference_id = STAGE_POOL.submit(reader.read, reference)
    property_id = STAGE_POOL.submit(reader.read, property_image)
    # Waits for the reference stamp (submitted first) to skip the OCR when a QR payload matches it.
    plate_ids = STAGE_POOL.submit(lambda: reader.read_plate(reference, reference_id.result()))
    closeup = STAGE_POOL.submit(plate_closeup_fraction, property_image)
    swapped = STAGE_POOL.submit(images_swapped, matcher, reference, property_image)
    sideways = STAGE_POOL.submit(
        lambda: any(orientation.sideways_probability(img) >= SIDEWAYS_THRESHOLD for img in (reference, property_image))
    )
    matching = None if is_landscape else STAGE_POOL.submit(matcher.verify_presence, reference, property_image)
    other_plate = STAGE_POOL.submit(lambda: any(reader.shows_other_plate(img) for img in (reference, property_image)))
    plate_in_photo = STAGE_POOL.submit(property_plate, property_image)
    plate_count = STAGE_POOL.submit(count_plates, property_image)
    too_close = STAGE_POOL.submit(property_too_close, reference, property_image)

    # First task: the plates must be house plates and the house IDs must agree;
    # otherwise no other task runs.
    try:
        ids = (reference_id.result(), property_id.result(), normalize_id(images.houseNo))
        remark = OTHER_PLATE_REMARK if other_plate.result() else wrong_series_remark(ids)
        if remark is None and plate_in_photo.result()[1]:
            remark = OTHER_PROPERTY_PLATE_REMARK
        if remark is None and house_ids_mismatch(reference_id.result(), property_id.result(), images.houseNo):
            remark = HOUSE_ID_MISMATCH_REMARK
        if remark is None and plate_id_mismatch(reference_id.result(), plate_ids.result()):
            remark = PLATE_ID_MISMATCH_REMARK
            # Scratched digits are misread: that is not another house's plate.
            if not reader.read_qr_ids(reference):
                remark = printed_id_remark(reference, reference_id.result(), check_readable=False) or remark
        if remark:
            if matching is not None:
                matching.cancel()  # skips the matcher if it has not started yet
            return result(images, qr_status=0, remark=remark)
    except Exception as exc:
        raise HTTPException(500, f"House ID check failed: {exc}") from exc
    # Property photos must be taken in portrait (vertical) orientation.
    if is_landscape:
        return result(images, qr_status=0, remark=HORIZONTAL_IMAGE_REMARK)
    # Portrait files can still hold a sideways scene (photo taken horizontally).
    # Checked on both photos before matching, which a rotated photo would fail.
    try:
        if sideways.result():
            if matching is not None:
                matching.cancel()
            return result(images, qr_status=0, remark=HORIZONTAL_IMAGE_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Orientation check failed: {exc}") from exc
    # The property image must show the house, not a close-up of the plate
    # (e.g. the two photos swapped): a readable large QR code, or a located
    # (possibly blurry) one while the reference photo has none.
    try:
        if closeup.result() >= PLATE_CLOSEUP_THRESHOLD or swapped.result():
            if matching is not None:
                matching.cancel()
            return result(images, qr_status=0, remark=SWAPPED_IMAGES_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Property image check failed: {exc}") from exc
    # Only one QR plate may be visible on the property.
    try:
        if plate_count.result() >= 2:
            matching.cancel()
            return result(images, qr_status=0, remark=MULTIPLE_PLATES_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Plate count failed: {exc}") from exc
    # The property photo must show more than the QR photo: not the plate's spot from close by.
    try:
        if too_close.result():
            matching.cancel()
            return result(images, qr_status=0, remark=HOUSE_IMAGE_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Property photo distance check failed: {exc}") from exc
    try:
        match = matching.result()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Image matching failed: {exc}") from exc

    def missed_plate(allow_clear=True):
        ids = [reference_id.result(), *(plate_ids.result() or [])]
        return find_missed_plate(property_image, ids, property_id.result(), allow_clear)

    # Blurry plate rule (see BLURRY_PLATE_MIN_CONF): when the matcher could not
    # confirm the plate, and the plate on the property is blurry, skip the
    # background comparison and accept that the plate is on the property.
    blurry_plate = None
    if (
        not match.get("contains_reference")
        and match.get("reject_remark") in (None, HybridImageMatcher.REMARK_NOT_VISIBLE)
        and match.get("detection_method") not in DECISIVE_MATCHER_METHODS
    ):
        try:
            blurry_plate = find_blurry_property_plate(reference, property_image, match)
            # A confident detection was already judged above; only look for a missed plate without one.
            if blurry_plate is None and get_plate_detector().best_confidence(property_image) < BLURRY_PLATE_MIN_CONF:
                blurry_plate = missed_plate(allow_clear=match.get("reject_remark") is not None)
        except Exception as exc:
            raise HTTPException(500, f"Plate detection failed: {exc}") from exc
    if blurry_plate:
        match = {
            "contains_reference": True,
            "background_checked": False,
            "detection_method": "blurry plate found on property; background not checked",
            **blurry_plate,
        }

    # The matcher could not confirm the plate: ask the plate detector whether any
    # QR plate is visible in the property image at all.
    elif not match.get("contains_reference"):
        try:
            plate_confidence = get_plate_detector().best_confidence(property_image)
        except Exception as exc:
            raise HTTPException(500, f"Plate detection failed: {exc}") from exc
        if plate_confidence < PLATE_PRESENT_THRESHOLD:
            return result(images, qr_status=0, remark=PLATE_NOT_SHOWN_REMARK)
        if match.get("reject_remark") == HybridImageMatcher.REMARK_NOT_VISIBLE:
            if plate_confidence >= PLATE_VISIBLE_THRESHOLD:
                # The matcher missed a plate the detector clearly sees (usually a
                # small, distant plate whose background cannot be compared).
                # Plate found + background not checkable -> accept the match and
                # continue to the inspector and house checks (no manual review).
                match = {
                    "contains_reference": True,
                    "background_checked": False,
                    "detection_method": "plate detector: plate found; background not checkable",
                    "plate_confidence": plate_confidence,
                }
            else:
                return result(images, qr_status=0, remark=PLATE_NOT_SHOWN_REMARK)

    # Every matcher acceptance must be backed by a plate really found on the
    # property: a plate detection not cut off at the photo border, with printed
    # texture, and (if the detection is weak) the reference plate's printed
    # marks. Otherwise the matcher matched something else (Grounding DINO's tiny
    # "qr code" box on a building, or a 10 px template match on a banner's
    # lettering) and the plate is not shown. On 457 labelled pairs, of the
    # matcher's acceptances this rejects 27 of 50 that should be rejected (plate
    # not shown / not visible / missing / ID mismatch / long distance) and 4 of
    # 262 genuine pairs.
    elif match.get("contains_reference"):
        try:
            plate = find_blurry_property_plate(reference, property_image, {}, only_unclear=False) or missed_plate()
        except Exception as exc:
            raise HTTPException(500, f"Plate detection failed: {exc}") from exc
        if plate is None:
            return result(images, qr_status=0, remark=PLATE_NOT_SHOWN_REMARK)

    if match.get("needs_manual_review"):
        return result(
            images,
            qr_status=None,
            remark=images.Remark,
            manual_review=True,
            reason=match.get("manual_review_reason"),
        )
    if not match.get("contains_reference"):
        return result(
            images,
            qr_status=0,
            remark=match.get("reject_remark")
            or "The reference plate or its surrounding background does not match the property image.",
        )
    # Half a plate in the QR photo: it must be photographed again in full.
    try:
        if plate_cut_off(reference):
            return result(images, qr_status=0, remark=CLASS_TO_REMARK["rescan scanify image"])
    except Exception as exc:
        raise HTTPException(500, f"Plate cut-off check failed: {exc}") from exc
    # Plates are not allowed on temples, churches, dargahs and other religious places.
    try:
        if get_religious_checker().probability(reference, property_image) >= RELIGIOUS_THRESHOLD:
            return result(images, qr_status=0, remark=RELIGIOUS_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Religious place check failed: {exc}") from exc
    # Stalls are temporary and can be moved: plates are not allowed on them.
    try:
        if get_stall_checker().probability(reference, property_image) >= STALL_THRESHOLD:
            return result(images, qr_status=0, remark=STALL_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Stall check failed: {exc}") from exc
    # A plate fixed on a shop signboard or printed banner must be moved.
    try:
        banner = get_banner_checker().probability(reference, property_image)
    except Exception as exc:
        raise HTTPException(500, f"Banner check failed: {exc}") from exc
    if banner >= BANNER_THRESHOLD:
        return result(images, qr_status=0, remark=BANNER_REMARK)
    # The plate must not be installed on a house under construction.
    try:
        if get_under_construction_checker().is_under_construction(reference, property_image):
            return result(images, qr_status=0, remark=UNDER_CONSTRUCTION_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Under-construction check failed: {exc}") from exc
    # A plate on a shop's rolling shutter belongs on the wall beside the shutter, if there is one.
    try:
        if on_shutter_beside_wall(property_image, plate_in_photo.result()[0]):
            return result(images, qr_status=0, remark=SHUTTER_REMARK)
    except Exception as exc:
        raise HTTPException(500, f"Shutter check failed: {exc}") from exc
    # As in the UI workflow, inspect only the reference plate photo after a match.
    try:
        nails, nail_remark = nail_verdict(reference, property_image)
    except Exception as exc:
        raise HTTPException(500, f"Nail check failed: {exc}") from exc
    try:
        # The close-up alone also clears a signboard in the property photo (banner plates
        # that it misses score 0.97 or more on the banner check and are rejected above).
        spot_ok = spot_closeup_probability(reference) < SPOT_CLOSEUP_THRESHOLD or (
            banner < BANNER_REMARK_THRESHOLD
            and get_spot_checker().probability(reference, property_image) < SPOT_THRESHOLD
        )
    except Exception as exc:
        raise HTTPException(500, f"Plate location check failed: {exc}") from exc
    try:
        qr_clear = qr_photo_is_clear(reference, reference_id.result() or normalize_id(images.houseNo) or property_id.result())
    except Exception as exc:
        raise HTTPException(500, f"QR photo check failed: {exc}") from exc
    try:
        damage = get_damage_checker().check(reference)
    except Exception as exc:
        raise HTTPException(500, f"Damaged plate check failed: {exc}") from exc
    try:
        gap = gap_probability(reference)
    except Exception as exc:
        raise HTTPException(500, f"Plate gap check failed: {exc}") from exc
    inspection = inspect_reference(reference, images, nails_ok=nails in ("ok", "fixed"), spot_ok=spot_ok, nailed=nails == "nailed",
                                   nails_present=nails in ("fixed", "present"), property_image=property_image,
                                   on_door=nails == "door" or nail_remark == WALL_FIRST_REMARK, qr_clear=qr_clear,
                                   damage=damage, gap=gap)
    # A plate on a tree, pole or banner must be moved; such photos naturally
    # fail the house check, so the remove-plate remark wins.
    if inspection.get("Remark") == CLASS_TO_REMARK["remove plates"]:
        if banner >= BANNER_REMARK_THRESHOLD:
            inspection["Remark"] = BANNER_REMARK
        return inspection
    # Faint plate rule: such pairs are to be accepted when they match. "Rescan"
    # does not apply if the QR code itself reads as the property's house ID.
    # Only for faint plates: most genuine "rescan" photos have a readable QR too.
    rescan_exempt = "faint_plate_probability" in match and (
        comparison_key(property_id.result()) in {comparison_key(i) for i in reader.read_qr_ids(reference)}
    )
    # The house ID printed on the plate must be intact and readable.
    try:
        known_id = reference_id.result() or normalize_id(images.houseNo) or property_id.result()
        remark = printed_id_remark(reference, known_id, check_readable=not rescan_exempt)
    except Exception as exc:
        raise HTTPException(500, f"Printed house ID check failed: {exc}") from exc
    if remark or nails == "barcode":
        # A damaged plate (often with many nails) needs replacing, not a nail moved.
        damaged = inspection.get("QRStatus") == 0 and str(inspection.get("Remark", "")).startswith(DAMAGE_REMARK[:30])
        return result(images, qr_status=0, remark=remark or (inspection["Remark"] if damaged else nail_remark))
    # Otherwise the property image must be a proper house photo (house with its
    # door/gate visible) before any plate verdict is reported.
    try:
        house = get_house_checker().check(property_image)
    except Exception as exc:
        raise HTTPException(500, f"House image check failed: {exc}") from exc
    if not house.accepted:
        return result(images, qr_status=0, remark=HOUSE_IMAGE_REMARK)
    # A plate without nails needs nails; for loose nails the inspector's own fault
    # (damaged, rescan, ...) is the more useful remark.
    if nails == "bad" and (nail_remark in (NO_NAILS_REMARK, WALL_FIRST_REMARK) or inspection.get("QRStatus") != 0):
        return result(images, qr_status=0, remark=nail_remark)
    if nails == "loose" and inspection.get("QRStatus") not in (0, 1):
        return result(images, qr_status=0, remark=nail_remark)
    if rescan_exempt and inspection.get("Remark") == CLASS_TO_REMARK["rescan scanify image"]:
        return result(images, qr_status=1, remark="")
    return inspection


@app.post("/api/inspect/batch")
def inspect_batch(batch: BatchRequest | BatchRecordList):
    """Process up to 100 pairs concurrently within the shared inference limit."""
    items = batch.items if isinstance(batch, BatchRequest) else batch.root
    results = []
    submitted = []
    for index, images in enumerate(items):
        submitted.append((index, images, submit_pair(images)))

    for index, images, future in submitted:
        try:
            if future is None:
                raise HTTPException(503, "Image processing is at capacity; retry this item shortly.")
            item_result = future.result()
            item_result["success"] = True
        except HTTPException as exc:
            item_result = result(images, qr_status=None, remark=images.Remark)
            item_result.update({"success": False, "error": str(exc.detail)})
        except Exception as exc:  # noqa: BLE001 - one bad pair must not fail the whole batch
            item_result = result(images, qr_status=None, remark=images.Remark)
            item_result.update({"success": False, "error": f"Image analysis failed: {exc}"})
        item_result["index"] = index
        results.append(item_result)
    return {"results": results, "count": len(results)}


@app.get("/api/inspect/batch")
def batch_endpoint_help():
    """Explain the POST contract when this API URL is opened in a browser."""
    return {
        "message": "This endpoint processes images with POST. In Postman, choose Body > raw > JSON.",
        "method": "POST",
        "url": "/api/inspect/batch",
        "maximum_pairs_per_request": 100,
        "body_example": [
            {
                "houseId": 7044,
                "QRCodeImage": "<base64 reference plate image>",
                "HouseImage": "<base64 property image>",
            }
        ],
        "also_accepts_items_wrapper": True,
    }


# ---------------------------------------------------------------------------
# Houses from the ICTSBM house details API (house_source.py): every house of a
# day is fetched server side and run through process_pair, exactly like a
# POST /api/inspect request. Results are streamed to the page one line (JSON)
# per house as soon as each house is checked; nothing is written back.

THUMB_SIZE = 220


def thumbnail(value) -> str | None:
    """Small JPEG data URL of a base64 photo for the results page (None if unreadable)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        image = decode_image(value, "image")
    except HTTPException:
        return None
    image.thumbnail((THUMB_SIZE, THUMB_SIZE))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


# Full-size originals of the fetched photos, so the results page can open them.
# Kept in memory only; the oldest are dropped once the limit is reached.
PHOTO_CACHE_BYTES = int(float(os.getenv("QR_PHOTO_CACHE_MB", "1024")) * 1024 * 1024)
PHOTO_TYPES = {"JPEG": ("image/jpeg", "jpeg"), "PNG": ("image/png", "png"), "WEBP": ("image/webp", "webp")}


class PhotoCache:
    def __init__(self, limit: int):
        self.limit = limit
        self.size = 0
        self._items: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()
        self._lock = Lock()

    def add(self, value, name: str) -> str | None:
        """Store the unchanged bytes of a base64 photo; returns its URL, or None if it is not a photo."""
        if not isinstance(value, str) or not value.strip():
            return None
        encoded = "".join(value.split())
        if encoded.lower().startswith("data:"):
            encoded = encoded.partition(",")[2]
        try:
            raw = base64.b64decode(encoded, validate=True)
            with Image.open(BytesIO(raw)) as image:
                media_type, extension = PHOTO_TYPES[image.format]
        except (binascii.Error, ValueError, KeyError, OSError):
            return None
        if len(raw) > min(self.limit, MAX_IMAGE_BYTES):
            return None
        key = secrets.token_urlsafe(16)
        filename = (re.sub(r"[^A-Za-z0-9_-]+", "_", name) or "photo") + "." + extension
        with self._lock:
            self._items[key] = (raw, media_type, filename)
            self.size += len(raw)
            while self.size > self.limit:
                self.size -= len(self._items.popitem(last=False)[1][0])
        return f"/api/houses/photo/{key}"

    def get(self, key: str) -> tuple[bytes, str, str] | None:
        with self._lock:
            return self._items.get(key)


PHOTOS = PhotoCache(PHOTO_CACHE_BYTES)


@app.get("/api/houses/photo/{key}")
def house_photo(key: str):
    """The original photo of a fetched house, exactly as the house API sent it."""
    photo = PHOTOS.get(key)
    if photo is None:
        raise HTTPException(404, "This photo is no longer available. Please fetch the houses again.")
    raw, media_type, filename = photo
    return Response(raw, media_type=media_type, headers={
        "Content-Disposition": f'inline; filename="{filename}"',
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    })


def check_house(index: int, record: dict) -> dict:
    photo_name = str(record.get("ReferanceId") or record.get("houseId") or "photo").strip()
    row = {
        "index": index,
        "houseId": record.get("houseId"),
        "userId": record.get("userId"),
        "houseNo": record.get("ReferanceId"),
        "employee": record.get("qrEmpName"),
        "modified": record.get("modified"),
        "propertyType": record.get("PropertyType"),
        "masterId": record.get("MasterId"),
        "qrThumb": thumbnail(record.get("QRCodeImage")),
        "houseThumb": thumbnail(record.get("HouseImage")),
        "qrPhoto": PHOTOS.add(record.get("QRCodeImage"), photo_name),
        "housePhoto": PHOTOS.add(record.get("HouseImage"), f"{photo_name}-House"),
    }
    started = time.perf_counter()
    missing = [name for name in ("QRCodeImage", "HouseImage") if not str(record.get(name) or "").strip()]
    if missing:
        row.update(status="Error", QRStatus=None, Remark=f"Missing {' and '.join(missing)} in the house API data.")
        return row
    try:
        pair = ImagePair(
            QRCodeImage=record["QRCodeImage"],
            HouseImage=record["HouseImage"],
            userId=record.get("userId"),
            houseId=record.get("houseId"),
            houseNo=record.get("ReferanceId"),
        )
        outcome = process_pair(pair)
    except HTTPException as exc:
        row.update(status="Error", QRStatus=None, Remark=str(exc.detail))
    except Exception as exc:  # noqa: BLE001 - one bad house must not stop the others
        row.update(status="Error", QRStatus=None, Remark=f"Image analysis failed: {exc}")
    else:
        status = "Manual review" if outcome.get("manual_review") else {1: "Accepted", 0: "Rejected"}.get(outcome.get("QRStatus"), "Manual review")
        row.update(status=status, QRStatus=outcome.get("QRStatus"), Remark=outcome.get("Remark"))
    row["seconds"] = round(time.perf_counter() - started, 2)
    return row


HOUSE_BATCH_SIZE = int(os.getenv("HOUSE_BATCH_SIZE", "100"))


def stream_house_checks(records: list[dict]):
    """Check the houses in batches of HOUSE_BATCH_SIZE; one JSON line per house and per finished batch."""
    total_started = time.perf_counter()
    batches = [records[i:i + HOUSE_BATCH_SIZE] for i in range(0, len(records), HOUSE_BATCH_SIZE)]
    yield json.dumps({"type": "start", "count": len(records), "batchSize": HOUSE_BATCH_SIZE, "batches": len(batches)}) + "\n"
    pending = set()
    try:
        for number, batch in enumerate(batches, start=1):
            batch_started = time.perf_counter()
            offset = (number - 1) * HOUSE_BATCH_SIZE
            queue = list(enumerate(batch, start=offset))
            queue.reverse()
            while queue or pending:
                # Keep the shared inference pool busy without exceeding its pending limit.
                while queue and (PENDING_SLOTS.acquire(blocking=False) if pending else PENDING_SLOTS.acquire(timeout=60)):
                    index, record = queue.pop()
                    future = INFERENCE_POOL.submit(check_house, index, record)
                    future.add_done_callback(lambda _: PENDING_SLOTS.release())
                    pending.add(future)
                if not pending:
                    continue
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield json.dumps({"type": "house", "batch": number, **future.result()}) + "\n"
            seconds = round(time.perf_counter() - batch_started, 1)
            yield json.dumps({"type": "batch", "batch": number, "count": len(batch), "seconds": seconds}) + "\n"
    finally:
        for future in pending:  # page closed: drop houses that have not started
            future.cancel()
    yield json.dumps({"type": "done", "seconds": round(time.perf_counter() - total_started, 1)}) + "\n"


@app.get("/api/ulbs")
def list_ulbs():
    """ULBs for the page's dropdown: [{"name": ..., "appId": ...}]."""
    try:
        return fetch_ulbs()
    except SourceError as exc:
        raise HTTPException(502, str(exc)) from None


@app.get("/api/houses/check")
def check_houses(
    app_id: int | None = Query(None, alias="appId"),
    from_day: date = Query(alias="fromDate"),
    to_day: date | None = Query(None, alias="toDate"),
    search: str = Query("", alias="search"),
):
    """Fetch the houses between fromDate and toDate from the house API and check every one
    (streamed, one JSON line per house)."""
    to_day = to_day or from_day
    if to_day < from_day:
        raise HTTPException(422, "toDate must not be before fromDate.")
    try:
        records = fetch_houses(from_day, to_day, search, app_id)
    except SourceError as exc:
        raise HTTPException(502, str(exc)) from None
    return StreamingResponse(stream_house_checks(records), media_type="application/x-ndjson")
