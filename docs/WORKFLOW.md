# QR Plate Match and Inspect: Full Workflow

This document describes how the application decides whether a house QR plate installation is **approved**, **rejected** or sent to **manual review**. It covers the pages, the API, every check in the order it runs, the remarks returned, the models used, configuration, accuracy, and how to retrain.

For installation and the basic API reference, see the [README](../README.md).

---

## 1. What the application does

Every installed house plate is recorded with two photos:

| Photo | API field | What it should show |
|---|---|---|
| **Reference QR plate image** | `QRCodeImage` | A close-up of the installed QR plate on the wall |
| **Property image** | `HouseImage` | The house, with its door or gate and the plate visible |

Both photos carry a white stamp in the bottom-left corner written by the capture app: `ID: HPSBA-…`, latitude, longitude, date and time.

The application checks that:

1. The two photos belong to the same house: matching house IDs, the right plate series, and the plate's own ID equal to the stamped ID.
2. The plate in the reference photo is really on that property: it is found in the property photo and, when it is clear enough, its surrounding wall matches.
3. The plate is installed correctly. The inspector checks for loose nails, damage, a gap from the wall, a wrong location and similar faults.
4. The property photo is a proper house photo.

The result uses the existing application's convention:

| `QRStatus` | Meaning | `Remark` |
|---|---|---|
| `1` | Approved | empty |
| `0` | Rejected | up to 3 reasons, written for the field worker, joined with ` \| ` (also returned one per item in `Remarks`) |
| `null` | Manual review | why a person must decide (also in `manual_review_reason`) |

---

## 2. Components

```
 Browser pages (web/)          Your backend
   /        ULB fetch            POST /api/inspect
   /upload  manual upload        POST /api/inspect/batch
        \                          /
         \                        /
          FastAPI service (api.py)
            ├─ house_id.py        stamp OCR (RapidOCR) + QR plate ID
            ├─ once.py            one slow QR search per photo, shared by the checks
            ├─ image_checks.py    same-image, orientation, close-up, plate stats
            ├─ matcher.py         plate + background matching (template, QR features,
            │                     YOLO plate detector, Grounding DINO fallback)
            ├─ plate_detector.py  YOLO "is a QR plate visible?" detector
            ├─ bgcontext.py       plate print / surrounding-wall comparison
            ├─ house_checker.py   CLIP "house with door/gate?" check
            ├─ inspector models   YOLO26n + YOLO11n classifiers (installation faults)
            └─ house_source.py    house details API + ULB list (ICTSBM)
```

Model files are in `models/`:

| File | Used for |
|---|---|
| `yolo26n_cls_best.pt`, `yolo11n_cls_best.pt` | Inspector v6: installation faults on the reference photo. The earlier v4 pair is in `models/v4_backup/`. `yolo26s_cls_best.pt` is a tested alternative to YOLO26n, not in use |
| `legacy_shops/*.pt` | Older inspector, kept only to flag shops and plates on trees or poles |
| `v3_backup/*.pt` | Previous inspector (v3), for rolling back |
| `plate_detector.pt` | YOLO QR plate detector |
| `plate_counter.pt` | Small-plate counter: rows of faint plates 10–50 px wide on one wall (`count_plates` in `api.py`) |
| `orientation_cls.pt` | Detects photos taken sideways |
| `plate_template.npy` | Plate template for the matcher |
| `house_checker/` | CLIP house/door classifier (the CLIP encoder downloads on first use, about 290 MB) |
| `shutter_check/` | Plate on a shop's rolling shutter, and wall beside the shutter (`shutter_check.py`) |

---

## 3. Running the application

```bash
cd QR-plate-match-and-inspect-with-C-main
.venv/bin/uvicorn api:app --host 0.0.0.0 --port 8000
```

- All models load at startup, which takes a few seconds. The server is ready when the log shows `Application startup complete`.
- The GPU is used automatically when one is available. Set `QR_DEVICE=cpu` to force the CPU.
- **Run only one copy of the server.** Two copies loading onto the same GPU can both hang. Training and evaluation jobs also need GPU memory, so stop the server while they run.

| Address | Purpose |
|---|---|
| `http://localhost:8000/` | Fetch houses of a ULB for a date range and check them all |
| `http://localhost:8000/upload` | Upload a reference photo and a property photo by hand |
| `http://localhost:8000/docs` | Interactive API schema |
| `http://localhost:8000/health` | Health check, including the device in use |

### 3.1 ULB fetch page (`/`)

1. Choose a ULB. The list comes from `AllULBListForWeightCollection`, and the ULB's `appid` is sent as the `AppId` header.
2. Choose the From and To dates and press **Fetch & check**.
3. The server calls `GetHouseDetailsByDate`. For every house, it checks `QRCodeImage` against `HouseImage`, with `ReferanceId` used as the house number (`houseNo`).
4. Each house appears as soon as it is checked: house number, house ID, Accepted / Rejected / Manual review, and the remark.
5. The pictures are small previews (220 px). **Click one to open the full-size original**, which can then be saved. Use the original, not the preview, for the upload page. Originals are kept in memory only (`QR_PHOTO_CACHE_MB`, default 1024; the oldest are dropped first) and are lost when the server restarts.
6. Results are displayed only; **nothing is written back** to the house records.

The page links to "Upload photos instead", and the upload page links back.

### 3.2 Manual upload page (`/upload`)

Choose the reference QR plate image and the property image, then press **Check images**. The page shows the same result the API returns.

**House number** (optional, e.g. `HPSBA-D273267`) is sent as `houseNo` and checked against the IDs on both photos, as the fetch page does with `ReferanceId`.

---

## 4. API

### 4.1 Single pair: `POST /api/inspect`

```json
{
  "houseId": 7044,
  "houseNo": "HPSBA-I387770",
  "QRCodeImage": "<base64 reference plate image>",
  "HouseImage": "<base64 property image>"
}
```

- Images may be raw base64 or `data:image/...;base64,...`, up to 25 MB each. The camera's EXIF rotation is applied before analysis.
- `houseNo` is optional. When it is given, it is compared with the IDs stamped on both photos.
- `houseId` and `userId` are optional and are echoed back. Other record fields are ignored.

Response:

```json
{ "QRStatus": 0,
  "Remark": "The house IDs do not match. | It is rejected because multiple QR code plates are visible in the property image.",
  "Remarks": ["The house IDs do not match.", "It is rejected because multiple QR code plates are visible in the property image."],
  "manual_review": false, "houseId": 7044, "houseNo": "HPSBA-I387770" }
```

`Remarks` lists every major reason found (up to 3, most important first; empty for an approval or manual review). `Remark` holds the same reasons joined with ` | `, so a backend that reads only `Remark` still gets all of them.

### 4.2 Batch: `POST /api/inspect/batch`

Send a JSON array (or `{"items": [...]}`) of up to 100 pairs in the same shape. Results come back in the same order, each with `index` and `success`. A bad image in one item is reported for that item only (`success: false`, `error`), and the other items are still processed.

### 4.3 House API helpers

- `GET /api/ulbs` returns the ULB list.
- `GET /api/houses/check?appId=3098&fromDate=YYYY-MM-DD&toDate=YYYY-MM-DD&page=1&pageSize=10` checks one page of houses (10 by default, `HOUSE_PAGE_SIZE`) and returns one JSON line per house as each is checked. The first line gives `totalRecords` and `totalPages`.
- `GET /api/houses/search?ids=HPSBA-I872805&appId=3098&fromDate=YYYY-MM-DD&toDate=YYYY-MM-DD` finds houses by ID on any page and checks only those (`search` lines report the progress).

---

## 5. Decision workflow

**Speed:** the QR code search runs once per photo and its result is shared by the checks (`once.py`). The ID stamp is first read at a smaller size; that reading counts only if it is exactly the request's `houseNo`, otherwise the stamp is read at full size.

**All checks run for every pair, in parallel**, and every failed check adds its remark. The rejection lists up to 3 major remarks (`QR_MAX_REMARKS`), in the order of the steps below, without repeats. The pair is approved only when no check fails, and goes to manual review only when nothing failed but a check was unsure.

The pair stops early, with only the remarks found so far, when the photos cannot be used at all: the same picture sent twice (step 1), a plate that is not a house QR plate or belongs to another property (step 2), or the plate close-up uploaded as the property photo (step 3).

The diagram shows the order in which remarks are listed. A "yes" leading to a reject no longer ends the check, except for the early stops above. On the 507 live pairs this gave the same accept/reject decision as the old first-failure order for every pair; 45 rejected pairs now get 2 or 3 remarks. A pair takes about 40% longer, because no check is skipped.

```mermaid
flowchart TD
    A[Decode both images] --> B{Same picture twice?}
    B -- yes --> R1[Reject: both images are the same]
    B -- no --> C{Plate series is HPSBA?}
    C -- no --> R2[Reject: not a house plate]
    C -- yes --> D{Stamp IDs and houseNo agree?}
    D -- no --> R3[Reject: house IDs do not match]
    D -- yes --> E{QR plate ID = stamped ID?}
    E -- no --> R4[Reject: house ID does not match QR plate ID]
    E -- yes --> F{Property photo portrait and upright?}
    F -- no --> R5[Reject: landscape orientation]
    F -- yes --> G{Property photo is a plate close-up?}
    G -- yes --> R6[Reject: property image not proper - photos swapped]
    G -- no --> MP{Two or more QR plates in the property photo?}
    MP -- yes --> R13[Reject: multiple QR code plates are visible]
    MP -- no --> H[Matcher: find the plate in the property photo]
    H --> I{Plate found on the property?}
    I -- no --> R7[Reject: plate not shown / not visible / rescan]
    I -- "yes, clear and close" --> J{Surrounding background matches?}
    I -- "yes, blurry or far away" --> BN
    J -- no --> R8[Reject: background does not match]
    J -- yes --> BN{Plate clearly on a banner?}
    BN -- yes --> R12[Reject: remove the plate from the banner]
    BN -- no --> UC{House under construction?}
    UC -- yes --> R11[Reject: Remove the plate from here.]
    UC -- no --> SH{Plate on a shop shutter, with a wall beside it?}
    SH -- yes --> R14[Reject: place the plate on the wall beside the shutter]
    SH -- no --> K[Inspector on the reference photo]
    K --> L{Inspector verdict}
    L -- remove plate --> R9[Reject: move the plate]
    L -- otherwise --> M{Property photo shows house with door/gate?}
    M -- no --> R10[Reject: property image not proper]
    M -- yes --> N[Return inspector verdict: approve / reject with fault / manual review]
```

### Step 1: Same picture sent twice

Both images are reduced to 64×64 grey and compared. If the mean difference is ≤ 3 (`QR_SAME_IMAGE_MAX_DIFFERENCE`), the pair is rejected. A re-saved or resized copy of the same picture scores at most 0.2, while the most alike genuine pair in the labelled data scored 16.

### Step 2: House ID task (match task, part 1)

House IDs are read **only from the stamped text in the bottom-left corner** (`ID: HPSBA-…`) of each photo, using RapidOCR. The ID printed on the plate itself is not used for this comparison.

1. **Not a house QR plate:** if either photo has a readable QR code that is not a plate ID at all, and no plate ID code, the plate is another kind of QR plate (for example a "Swachh Maharashtra Abhiyan" plate with code `M-34668`). The pair is rejected with "This is not a house QR code plate. Please send a photo of the house QR code plate." Of 32,222 photos checked, only two such plates were found (C139488, H358436), and no house photo was flagged. A plate whose QR code can't be decoded is not caught by this rule.
1. **Other plate in the property photo:** house plates are white and landscape (QR code on the left, text on the right). If the most likely plate in the property photo is a portrait plate with a coloured band above and below its QR code (a yellow "Swachh Maharashtra Abhiyan" plate, or a green street plate), the pair is rejected with "The plate in the property image is not a house QR code plate. Please send a photo of the house QR code plate." (`image_checks.banded_plate`). Of 14,811 property photos, 15 were flagged, all of them such plates (for example C489529, C207450, C595626, and apartment entrances such as I297072 and I306961), and no house plate was flagged. C595971 (yellow plate by the stairs) is also caught. `QR_BANDED_PLATE_MIN_CONF` (0.3) is the minimum detector confidence for the plate box.
1. **Plate series:** if a stamp or `houseNo` has another plate series (`SSSBA` street, `LWSBA` liquid, `DYSBA` dump yard), the pair is rejected and the remark names the kind of plate shown.
2. **House IDs:** the reference stamp, the property stamp and `houseNo` (from `ReferanceId` when the ULB fetch is used) must all agree. I/1 and O/0, spaces and case are ignored. A digit read in place of the series letter also matches the letter it looks like (`ids_match`: 0 for G, 8 for B, 5 for S; G221319 was read as "0221319"), but the number must be identical and two different letters never match. If the IDs seem to differ, both stamps are read a second time, enlarged 1.5 and 2 times (`read_again`), and that reading is used when both sizes agree: on a small photo a letter can be misread (G221052, 609 px wide: "C221052"). It was right on all 103 stamps tested, 3 of which the first reading got wrong. An ID that can't be read is skipped.
3. **QR plate ID:** the QR code in the reference photo contains the plate's ID. If the code can't be decoded, the ID printed under it is read with OCR. That ID must equal the ID stamped on the same photo. Every QR code in the photo is read, because neighbouring houses' plates are often in view, and one match is enough. IDs are compared by number. A cut-off print such as `HPSBA-I30175` for `I301759` counts as a match.

If any of these fail, the pair is rejected immediately and the matcher result is discarded.

### Step 3: Property photo format

- **Landscape file:** if the property photo is wider than it is tall (by more than 5%), it is rejected.
- **Sideways scene:** a portrait file whose scene is rotated 90° (phone held sideways) is rejected with the same remark. Both photos are checked (`orientation_cls.pt` on the top and middle squares of each photo, averaged; threshold 0.98). A property photo scoring 0.5 to 0.98 is also rejected when the plate finder sees the plate only after the photo is turned by 90° (0.75 or more turned, below 0.3 as sent; H541803: 0.86 and none). Of 2,885 accepted property photos, 71 score 0.5 or more and none meets both plate limits.
- **Plate close-up as property photo (photos swapped):** the pair is rejected with "The property image is not proper. The QR code plate photo was uploaded in place of the property image." This happens when either:
  - the property photo contains a large, readable QR code (≥ 15% of the width); or
  - the QR code is too blurry to read, but the matcher's QR locator finds a square QR box 15–50% of the property photo's width, while the reference photo has none wider than 10%. On 600 accepted pairs, this caught 523 of the 600 swapped pairs and wrongly flagged 1 of the 600 normal pairs.
- **Property photo taken too close:** the property photo shows almost the same view as the QR photo, only slightly wider (C2935, C3402). The pair is rejected with "The property image is not proper. Please send a clear photo of the house with its door or gate visible." This applies when both hold:
  - the plate is at most 4 times wider in the QR photo than in the property photo (`QR_CLOSE_PROPERTY_ZOOM`; plate finder on the QR photo, plate detector on the property photo); and
  - the two photos look alike (CLIP similarity of at least 0.77, `QR_CLOSE_PROPERTY_SIMILARITY`).

  It is checked before the match result, so such a pair gets this remark rather than "background does not match". On the live houses it changed 11 pairs: 7 accepted close-ups (C3079, C3089, C3094, C3099, C3402, C3420, C3517), C2935 and 3 former "rescan" pairs. 2 of the 200 good pairs (D278554, D279232, both close-ups) are now rejected.

### Step 3a: Only one QR plate on the property

The QR plates in the property photo are counted (`count_plates` in `api.py`). Small, distant plates (e.g. a row of plates on a low compound wall at the bottom of the photo, F542982) are found at different photo sizes by different detectors, so both the plate finder (`models/plate_finder.pt`) and the plate detector (`models/plate_detector.pt`) run at 1024, 1280 and 1600 px, keeping boxes at 0.5 or more (`QR_MULTIPLE_PLATES_THRESHOLD`). A plate counts if the plate finder sees it at 1024 px, or if at least two of the six runs agree on it; a single run also fires on signs and symbols. Overlapping boxes count once.

Plates far away can be too small even for that. In HPSBA-F542342, a row of plates about 18 px wide on the compound wall, only one plate was found. So when exactly one plate is found and it is at most 4.5% of the photo width (`QR_SIBLING_PLATE_MAX_WIDTH_FRACTION`), the photo is searched for places that look like it: a normalised cross-correlation of the grey image of at least 0.8 (`QR_SIBLING_PLATE_MIN_SIMILARITY`). Such a place counts as another plate if the faint-plate classifier (`models/faint_plate.pt`) gives it at least 0.9 (`QR_SIBLING_PLATE_THRESHOLD`). The found plate is painted over first: the classifier looks at a patch three plate widths wide, so an empty spot next to the plate would otherwise show the plate itself. Next to larger plates, bright patches and stains were still taken for plates, so larger plates are left to the detectors. This search flagged F542342 and its neighbour F542345 (the same compound wall) and nothing else: no other live house (0 of 653) and none of the 4,595 Accept-folder photos. With two or more plates, the pair is rejected with "It is rejected because multiple QR code plates are visible in the property image." This includes apartment walls with one plate per flat and houses with an old and a new plate.

Fainter rows are missed even by that search: in F542334 and F542335 three washed-out plates 15 to 25 px wide sit on a grey compound wall, and the detectors find one plate or none (they were trained on plates at least 5% of the photo width). So when at most one plate is found, a third detector, the small-plate counter (`models/plate_counter.pt`), looks again at 1280 px. It was trained (`training/train_plate_counter.py`) on accepted property photos with one plate, with 1 to 3 copies of the plate blended in beside it in a row, a column or a grid, shrunk into collages of 1 to 16 photos so that the plates are 10 to 50 px wide, and hazed, blurred and JPEG-compressed. Its boxes of 0.6 or more (`QR_PLATE_COUNTER_MIN_CONF`) count as more plates only if they look like each other (correlation of the grey crops at least 0.5, `QR_PLATE_COUNTER_MIN_SIMILARITY`), their widths differ by at most 1.5 times (`QR_PLATE_COUNTER_MAX_WIDTH_RATIO`), and at least one of them is lined up with another: side by side (sharing at least half their height, at least 0.15 plate widths apart) or one above the other (sharing at least half their width, at least 0.3 plate heights apart). Without these conditions it also counted stains, scribbles, a bare patch of wall and a printed sticker on a door next to the plate (G595156, D279325), and the stain just under a plate (I296423). A quarter of the accepted houses (house number divisible by 4) were kept out of training to measure false alarms. Of all 4,595 Accept-folder photos it flags only I297090, which shows a grid of five plates at an apartment entrance. Of the 507 live houses it flags 7 more, all rows of plates on compound walls (F542326, F542334, F542335, F542347, F542348, F542349, F542363); these are now rejected for multiple plates (5 were accepted, 2 got "The plate is not shown"). Of the 146 live2 houses it flags one (C139404, two stacked plates). Nothing changed on the regression sets. It adds about 20 ms per pair on the GPU.

On the 507 live houses, 49 photos were flagged (2 of them by the search for plates like the found one and 7 by the small-plate counter, both described above) and every one shows several plates; 0 of 200 good photos were flagged. Of the 29 pairs in the "Two plates" folders, 17 are caught; the others show only one plate in both photos (the second plate is not in view), so no photo check can catch them. The count adds about 0.1 s per pair on the GPU.

### Step 4: Find the plate on the property (match task, part 2)

`matcher.py` looks for the reference plate in the property photo. It locates the QR code in the reference photo, then searches the property photo using plate template matching and QR features. When those miss, it uses the YOLO plate detector, with Grounding DINO as a last fallback. If both photos' QR codes can be read and their contents differ, the plates are definitely different, and the pair is rejected with no further check.

Every acceptance by the matcher must then be **confirmed by the plate detector**. The detection must not be cut off at the photo border, must have printed texture, and, if it is weak, the reference plate's printed marks must match. Without that confirmation, the pair is rejected as "plate not shown". This stops false matches such as a 10-pixel patch of banner lettering, or a tiny "QR code" box on a building.

### Step 5: Background check, only for clear, close plates

- **Clear and close plate:** the plate is at least 24 px on its short side, sharp, and at least 25% of the photo width. The wall around the plate must match the reference photo, otherwise the pair is rejected with "The reference plate or its surrounding background does not match the property image."
- **Blurry or distant plate:** the background can't be compared reliably, so **finding the plate is enough** and the workflow continues to the inspector. A plate counts as found when the detector confidence is ≥ 0.30, or when the detection is weak (≥ 0.05) but the plate's printed marks match the reference (≥ 0.88).
- **QR code not located on the QR photo:** OpenCV sometimes misses a sharp code on a rough, busy wall, or a soft, low-contrast code in dull light. Before the matcher says "rescan" for that reason, the plate finder (`models/plate_finder.pt`) locates the plate and the code is searched for inside it, also after binarising the plate (Otsu). As a last resort OpenCV's Aruco QR reader is tried on the plate; only a code it can decode counts (e.g. F542357). A code found this way must lie on the plate (e.g. F543075).
- **Half a plate in the QR photo:** if the plate runs off the edge of the QR photo by more than 0.25 QR-code widths (about 11% of the plate; `QR_PLATE_CUT_MAX`), the pair is rejected with "Please rescan the Scanify image properly." A plate whose QR code is printed incompletely but is fully in the photo is not affected. Whole plates on the 270 accepted live houses reach at most 0.22 past an edge. The QR box sometimes reaches off the code to the edge of the photo, so a plate that looks cut off is measured again from the code's exact corners and passes when it is then clearly inside (I872826, I872302, F542340). When the cut goes through the QR code itself (e.g. E364139), the code can't be located and the same remark is given. If it is found, the match is run again with it; the size and sharpness checks still reject an unclear code.
- **Nail left out of the QR photo:** the left nail sits just beside the QR code. If the photo ends less than 0.14 QR-code widths left of the code (`QR_PLATE_NAIL_LEFT`), that nail cannot be seen and the pair is rejected with "Please rescan the Scanify image properly." (H541625: 0.04). Whole plates in the Accept folders keep at least 0.16.
- **QR code printed up to the plate's edge (`_locate_unbordered_qr` in `matcher.py`):** some plates are printed with no white border below the code, so it runs into a dark wall and is not found, which gave a wrong "rescan" (H541947). The photo is not at fault. As a last try, everything outside the white plate is painted white and the code is searched again; it counts only if it can then be read. Of the 792 photos tried where the quick first search finds no code, this finds three that no other search does (H541947, F393196, C2935, all with this print fault) and none in the "rescan" folder.
- **House ID printed on the plate (`plate_id.py`):** after a match, once the "remove plate" verdict is ruled out and before the house photo check, the printed number on the QR photo is cropped and straightened. (1) Scratched, rubbed, painted over or covered digits (`models/plate_id.pt`: at least 0.95, or at least 0.3 when OCR cannot read the whole number) give "Please write the house ID number on the plate with a marker." A number that OCR reads completely both on the line and on the whole printed half of the plate gets no such remark, however scratched it looks: scratched digits written again with a marker are readable (I872832). Exception: when the plate is small in the photo (QR code under 160 px wide, `QR_SCRATCHED_ID_MIN_PX`) and OCR cannot read the letters "HPSBA" either, the whole line is blurred, not scratched, and the remark is "Please rescan the Scanify image properly." (G221322: 89 px, scratch score 0.99). Of 29 real scratched plates found by the check, 28 keep the marker remark. (2) Otherwise, if OCR misses a digit on the straightened line and also reads less than 80% of the number on the whole printed half of the plate, the number is not readable (C253826, camera shake: 0.91 and 0.62) and the remark is "Please rescan the Scanify image properly." When 80% or more but not every digit is read there, the number counts as readable only if OCR also reads the letters "HPSBA" before it without a mistake: on clear print one digit may be misread (C596635, 9 read as 8), but on washed-out print the digits cannot be trusted (G221093, strong light: "HPS85-G221003"). On 178 photos not used before (67 live, 78 accepted, 33 "Rescan" folder) this rejects 2 more "Rescan" plates and no other. Faint-plate pairs whose QR code reads correctly are exempt from (2). If the QR code or the printed line cannot be located, neither rule applies. Settings: `QR_SCRATCHED_ID_SURE`, `QR_SCRATCHED_ID_THRESHOLD`, `QR_READABLE_ID_MIN`.
- **Readable plate, soft photo (`plate_is_readable`):** the inspector's "rescan" only judges the look of the photo. It is ignored when the QR code reads as the house ID and OCR reads every digit of the printed ID (G221141: a soft, dim photo, 44% "rescan"). The other rescan rules (code not found, plate cut off, ID not readable) still apply. Of 101 plates the inspector alone sends back this clears 16: 4 of 15 live ones and 12 of 86 from the "Rescan" folder, all with a legible number.
- **Tiny, blurry plate (faint plate rule, `faint_plate.py`):** when neither the matcher nor the plate detector is sure, the detector's weak hits on an enlarged photo are checked by a small classifier (`models/faint_plate.pt`). The plate counts as found if the classifier gives at least 0.95, the mark is at most 5.3% of the photo width (about 40 px of 762), and the house ID stamped on the property photo is also on the QR photo (stamp, QR code or printed ID). Wider marks are left to the plate finder below because signboard text and handwriting were mistaken for plates. All later checks still run. For these pairs only, an inspector verdict of "rescan" becomes an acceptance when the QR code itself reads as the property's house ID.
- **Second opinion before "plate not shown" (`models/plate_finder.pt`):** the plate detector misses closer, tilted or blurry plates, so a second detector trained on such views is asked as well. Its find counts at 0.5 or more, when it is not cut off at the photo border and the house IDs on both photos match. If the matcher rejected the pair because the background differs, a clearly visible plate is not accepted this way.
- **Plate photographed at an angle:** when a nail seems to be on the barcode (0.5 or more), the QR code's exact corners are looked for again. If at least 6 searches of two QR detectors agree on a slanted outline, the plate is straightened with it and all nail checks are done on that picture (I872316: barcode 0.79, straightened 0.02). The other checks keep the usual outline, on which their limits were set (C257124, C257167).
- **Extra nail in the wall (`only_extra_nail_is_bad`):** a nail beside the plate is not one of its nails. When the nails look bad and a round nail head is in the wall on that same side (`nail_beside_plate`, 0.72 or more, `QR_NAIL_BESIDE_PLATE_MIN`), the wall is covered and the nails are judged again; if both are then flat, the plate counts as nailed (I872825, I872812, I872129). Broken plaster beside the plate is not a nail (C257124 stays rejected).
- **Nail partly outside the plate (`nail_outside_share` in `nail_check.py`):** a flat nail whose head is 20% to 60% outside the plate's left or right edge does not hold the plate properly, so the plate is rejected with "The nails are not fixed properly. Please fix the plate properly with nails." (H541827: 22%). The head must be clearly round, have the same colour on both sides of the edge and be surrounded by plate on its inner side; otherwise chipped plaster beside the plate would count. A head that only touches the edge is accepted (D273275: 19%). It flags none of 1,061 Accept-folder plates, 98 approved-nail plates, 492 live plates and 98 other field plates, and 126 live and reported houses keep their result.
- **Nail beside an open hole (`hole_beside_left_nail` in `nail_check.py`):** the nail must go through a solid part of the plate. If an open hole or tear touches the left nail and the inspector's "nails not proper" score is 0.6 or more (`QR_NAIL_HOLE_INSPECTOR_MIN`), the plate is rejected with "The nails are not fixed properly. Please fix the plate properly with nails.", even if the nail itself is flat (H546010). Both are needed because the nail's shadow can look like a hole. Only the left strip is checked: the right one is printed.
- **Left nail in a widened hole (`QR_LEFT_NAIL_BOTH_SURE`, 0.99):** a small opening behind the nail's head looks like a shadow, so its size cannot decide. The plate is rejected for its nails when both one-side nail models score the left nail 0.99 or more and no second nail holds that side, even if the pair looks flat (H545984). Held out, both models reach 0.99 on 10 of 2,656 good sides. In the Accept folders three of 945 plates checked are caught (D278067, D273275, D278306); by eye each has a nail leaning out or beside an open hole. None of 886 further accepted plates is caught. At 0.95 the good plate D279161 (0.97) was wrongly rejected.
- **Tiny plate, three detectors (`find_tiny_plate`):** a mark at most 5.3% of the photo width that the plate finder is less sure of (0.1 or more, `QR_TINY_PLATE_FINDER_MIN`) counts as the plate when the small-plate counter gives at least 0.7 (`QR_TINY_PLATE_COUNTER_MIN`) at the same place and the faint-plate classifier at least 0.95 (I872832: a plate 19 px wide on a purple compound wall). On 77 property photos without a visible plate this finds nothing more.

### Step 5a: Plate on a banner

After the match is accepted, the banner check scores whether the plate is fixed on a shop signboard or printed banner. It uses the same method as step 5b, with its own model (`models/banner_check/probe.json`). The remark is "Please remove the plate from the banner, put it in another place and scan again." It is given when:

- the average of the two versions (below) is 0.85 or more (the pair is rejected at once); or
- the inspector's verdict in step 6 is "remove plates" and the version 1 score is 0.5 or more. Only the wording changes, not the decision.

Other "remove plates" cases (trees, poles, shutters, counters) keep the general remark. Version 2 (December 2026) is trained on 93 banner pairs (`training/data/banner_check/positives_v2`: the earlier 24, the "REMOVE PLATE FROM BANNER" folder of `house qr plate images` and the "Remove plate from banner" rejection folder, one pair per house; `models/banner_check/probe_v2.json`). In 5-fold cross-validation, 0.9 catches 50 of 93 with 5 of 1,686 other pairs flagged (version 1: 5 of 24, and 1 of 1,691). On its own it also flags plates on walls with painted advertising (8 Accept-folder pairs at 0.95), so a pair is rejected when the **average of both versions** is 0.85 or more (`QR_BANNER_THRESHOLD`). That catches the held-out banners J323445 (a dental clinic board, 0.87; version 1 alone: 0.75), F258526 and F259791, but not F259882 (0.70), and flags 4 of 4,403 Accept-folder pairs (shop counters and boards: D277260, D277995, D277992, D275535; version 1 at 0.9: 3) and no live pair. Version 1 alone still chooses the banner wording below. Retrain version 2 with `train_under_construction.py --positives training/data/banner_check/positives_v2 --hard-negatives training/data/banner_check/hard_negatives --out models/banner_check/probe_v2.json`.

### Step 5b: House under construction

After the match is accepted, `under_construction.py` checks whether the house is still being built (bare brick or block walls, no plaster, scaffolding). Both photos are embedded with the house checker's CLIP encoder, and a classifier (`models/under_construction/probe.json`) scores the pair. At a score of 0.9 or more, the pair is rejected with "Remove the plate from here."

Trained on the 40 pairs in `~/Downloads/under construction`. In 5-fold cross-validation it caught 27 of 40 under-construction pairs and wrongly flagged 2 of 1,617 other pairs. Lived-in houses with bare brick walls look similar and are the main source of false flags.

### Step 5c: Plate on a shop shutter

The wall comes first. A plate on the rolling shutter of a shop is accepted only when there is no wall beside the shutter to fix it on. When a masonry wall or pillar beside the shutter is in the property photo, the pair is rejected with "Please remove the plate from the shutter and stick it on the counter or glass, or fix it on the wall with nails." (HPSBA-C596645: plate on the bottom bar of a shutter, walls on both sides). A close-up that shows only the shutter is accepted, because no wall is visible. Houses with a shutter, such as a garage, follow the same rule.

`shutter_check.py` makes two checks on the property photo, with the same plate box as the banded-plate check in step 2:

1. **Plate on the shutter:** two squares around the plate, 5 and 2.5 plate sizes wide, are embedded with OpenAI CLIP ViT-B/32. The wider square also gets a zero-shot score: how much CLIP prefers "a metal rolling shutter" or "the bottom bar of a rolling shutter" over walls, doors, gates and signboards. A logistic regression on each square (`models/shutter_check/on_ctx.json`, `on_tight.json`) gives a probability, and the mean of the two must be 0.8 or more (`QR_SHUTTER_THRESHOLD`). The wider square alone took pillars beside a shutter for the shutter; the narrow one alone missed bottom bars.
2. **Wall beside the shutter:** a logistic regression on the house checker's embedding of the whole property photo (`models/shutter_check/wall.json`), trained on shutter photos only, must give 0.85 or more (`QR_WALL_BESIDE_SHUTTER_THRESHOLD`). At 0.8 it also flagged F543071, whose shutters fill the photo (0.84).

Labels were set by eye on the survey photos (`training/data/shutter_check/`). In 5-fold cross-validation:

| Check | Cut-off | Found | Wrongly flagged |
|---|---|---|---|
| Plate on the shutter | 0.8 | 554 of 597 shutter plates | 2 of 2,011 other photos |
| Wall beside the shutter | 0.85 | 56 of 100 shutters with a wall beside them | 6 of 245 shutters without one (mostly narrow painted pillars) |

C596645 scores 0.997 (on the shutter) and 0.97 (wall). Through the whole app:

- 507 live houses: no change (266 accepted). F543071, whose shutters fill the photo, keeps its earlier remark.
- 146 newer live houses: only C596645 changed (accepted before, now rejected).
- Accept-folder pairs with the plate on a shutter: 27 of about 220 houses are now rejected. In 22 of them a wall or pillar is clearly beside the shutter; the other 5 are borderline (a narrow pillar). The Accept folders predate this rule. Shutter close-ups without a wall stay accepted.
- 200 accepted pairs in the regression set: 7 are now rejected, all plates on shop shutters.

### Step 6: Inspector (installation rules)

The inspector looks **only at the reference plate photo**. Two classifiers (YOLO26n and YOLO11n) are averaged:

| Inspector result | Outcome |
|---|---|
| Good plate, average confidence ≥ 75% (`QR_ACCEPT_THRESHOLD`) | Approve (subject to step 7) |
| Good plate, confidence < 75% | Manual review, with the confidence and the next most likely issue |
| Good plate, but one model says "nails not proper" | Manual review: check the nails |
| Shop / store / metal (older model), and the property photo looks like a shop or stall (`models/shop_check/probe.json` ≥ 0.5, `QR_SHOP_THRESHOLD`) | Manual review. The older model sees only the plate close-up and called houses shops (e.g. F543074); when the property photo is a house, its shop verdict is ignored |
| Plate on a tree, pole, counter or banner (older model ≥ 0.6, or inspector "remove plates" confirmed by the location check below) | Reject: move the plate, with the banner wording if the banner score is ≥ 0.5 (step 5a). This wins over the house check |
| Any installation fault | Reject with that fault's remark (section 6) |

#### Plate location check (`models/spot_check/probe.json`)

A plate on a house wall, on a gate post, beside a gate or on a door is in a good place. The inspector sees only the close-up and often mistook such posts and walls for unsuitable spots, so its "remove plates" verdict now counts only if one of these is true:

- the location check, which looks at both photos (same method as step 5b), gives 0.2 or more, or 0.5 or more if the plate is surely nailed flat on both sides (`QR_SPOT_NAILED_THRESHOLD`). Plates on banners, trees and counters are rarely nailed (5 of 47), and none of the bad spots the check finds is lost by this. H542234, nailed on a green painted house wall, scored 0.29;
- the inspector's "remove plates" score is 0.75 or more;
- the banner score is 0.5 or more.

It is also ignored when the same check on the QR photo alone (`models/spot_check/closeup.json`) gives less than 0.2 (`QR_SPOT_CLOSEUP_THRESHOLD`), whatever the banner score: a shop's signboard in the property photo made the both-photo check (0.96) and the banner check (0.61) think the plate was on a banner, although it was on the plain wall beside the door (F543026, F542314). Banner plates that the close-up check misses score 0.97 or more on the banner check and are rejected in step 5a. In cross-validation, requiring both checks keeps 29 of 47 clearly unsuitable spots (36 with the both-photo check alone) and wrongly flags 3 of 55 live houses (7 before).

Otherwise that verdict is ignored and the rest is judged as described for cleared nails below. In 5-fold cross-validation, 0.2 kept 38 of 47 clearly unsuitable spots and cleared 49 of 53 live houses that had been wrongly told to move the plate.

#### Classes not used

The inspector's two owner/rent classes ("Write O for owner and R1, R2 for Rent" and "Write R1,R2 or O1, O2 on plate") are no longer used: their scores are ignored like cleared nails (`IGNORED_CLASSES` in `api.py`), and the "Mark owner plates as O…" remark is never given. On the live houses, 36 of the 40 houses that got that remark are now accepted.

#### Stalls (`religious_check.py`, `models/stall_check/`)

Stalls (tin cabins, kiosks, carts, small roadside stalls) are temporary and can be moved, so plates are not allowed on them. Right after the religious-place check, the same kind of check (CLIP ViT-B/32 of both photos plus zero-shot scores for descriptions such as "a tin cabin kiosk", "a food cart" or "a tea stall") gives the probability of a stall. At 0.8 or more (`QR_STALL_THRESHOLD`) the pair is rejected with "Please remove the plate from the stall. QR code plates are not allowed on stalls because stalls are temporary and can be moved."

It is trained on 132 stall pairs: the 88 of "Stall plates not allowed" and the 45 of "Stall plates" (one house is in both). In 5-fold cross-validation at 0.8 it caught 92 of 132 stalls (the earlier model, trained on the 88 only, caught 51 of 88 and 23 of the 45 new ones). It flagged 2 of 507 live houses (F393183, a tin-sheet hut that looks like the tin cabins among the stalls, and F543026, a shop) and 5 of 600 accepted pairs, most of them small stalls and kiosks such as D277891 ("Swagat Paan Stall"). At 0.9: 79 stalls, 1 live house (F393183). The previous model is kept as `models/stall_check/probe_previous.json`.

#### Religious places (`religious_check.py`, `models/religious_check/`)

Plates are not allowed on temples, roadside shrines, churches, mosques, dargahs and other religious places. Right after the half-plate check, both photos are embedded with OpenAI CLIP ViT-B/32. A zero-shot score per photo (how much CLIP prefers descriptions such as "a roadside shrine with an idol" or "a dargah" over "a house", "a gate of a house", "a wall" or "a shop") is added, and a logistic regression gives the probability. At 0.75 or more (`QR_RELIGIOUS_THRESHOLD`) the pair is rejected with "QR code plates are not allowed on religious places such as temples, churches or dargahs."

The zero-shot score alone flags too many houses: ordinary houses often have god paintings, garlands, torans or flags at the door. The check is trained on 10 religious pairs ("Small Religions place plate not allowed" and "Religions place"). In 5-fold cross-validation at 0.75 it caught 6 of 10 and flagged no live house (0/507) and no accepted pair (0/600). At 0.5 it caught 7, but also flagged a lilac gate post (C2936) and a house (I297056); religious places are rare, so a false flag costs more than a miss. The earlier model (5 pairs) caught 4 of the 5 new pairs. The previous model is kept as `models/religious_check/probe_previous.json`.

#### Gap between plate and wall (`gap_check.py`, `models/gap_check.pt`)

The plate is straightened from its QR code and cut out square with a margin of wall on every side, so its edges are visible. An image classifier looks for a plate that does not sit flat: a shadow along its lower or side edge, a bent plate, or a plate bridging a step, groove, brick joint or pillar edge. A score of 0.5 or more (`QR_GAP_THRESHOLD`) rejects the plate with "There is a gap between the plate and the wall. Please make sure the plate sits flat against the wall." Only a sure damage verdict (0.8 or more) comes first. If the QR code can't be located, the check is skipped.

In 5-fold cross-validation the check caught 8 of 40 gap plates and flagged none of 1,417 accepted plates and none of 499 live houses. It flagged 7 of 1,271 plates from other rejection folders; by eye those are bent plates, plates over a joint or plates with a shadowed edge. It is therefore safe but catches only the clearer cases.

**Bent plates (`gap_check.plate_bend`).** A flat plate has straight edges from any angle, so the top and bottom edges are followed with a smooth curve. When both curve the same way, one by at least 0.034 and the other by at least 0.015 QR code sides (`QR_BEND_MAX_MIN`, `QR_BEND_MIN_MIN`), the plate is bent. It is rejected with "The plate is bent and there is a gap between the plate and the wall. Please put the plate properly, flat on the wall." only when the inspector's top class also says the plate is not fixed properly (nails, stick or gap), even if the nail check cleared the nails: some Accept-folder plates are bent as much. C257195, nailed on both sides but arched off the wall, scored 0.045 and 0.019 (gap check: 0.00).

**Plate across a groove (`gap_check.groove_score`).** A plate nailed over a recessed groove in the wall leaves a gap behind it, even when both nails are flat. The wall is read just above and just below the plate: a band darker than the wall on both sides of it, at the same place in both strips and 0.2 to 0.55 QR code sides wide, is a groove. When its contrast is at least 2.25 times the roughness of the wall (`QR_GROOVE_THRESHOLD`) and the plate has nails, the plate is rejected with the gap remark. C257111 scored 2.40 (gap model: 0.00). Of 1,417 Accept-folder plates only D277845 is flagged, and it is nailed over the same kind of groove; 0 of 499 live plates, and 0 of 398 more photos not used for tuning (147 live, 251 accepted). Limits: a straight shadow running down across the wall and the plate can look like a groove (D277829: 2.15), and faint grooves on rough walls are missed.

**Cracked wall (`gap_check.WallCrackChecker`, `models/wall_crack.pt`).** When a plate is rejected for how it is fixed (nails, no nails, gap, bent) and the check sees a crack running behind it (0.9 or more, `QR_WALL_CRACK_THRESHOLD`), those remarks are replaced by "The wall is cracked behind the plate. Please remove the plate and fix it in another place." (C257167: "nails not proper" before). It never rejects an accepted plate. The classifier is trained on artificial cracks drawn behind real plates and 17 real ones found by eye. Held out at 0.9 it finds 6 of the 17 real cracks (C257167 itself only once it was in the training set: 0.93) and flags 3 of 1,412 accepted, 0 of 494 live and 6 of 1,251 other rejected plates, mostly brick joints, wood grain and rough walls. A twisted wire over the plate scored 0.80 (C256844). More photos of cracked walls would help most: add their crops to `CRACKED` in `training/train_wall_crack.py`.

#### Damaged-plate check (`damage_check.py`, `models/damage_check/`)

The inspector's "damaged" verdict was wrong on every live house that got it (9 houses, e.g. F393192). The plate is therefore cut out of the QR photo around its QR code and checked by a separate classifier (CLIP of the whole plate and its four quarters):

| Damage check score | Outcome |
|---|---|
| Below 0.5 (`QR_DAMAGE_THRESHOLD`) | The inspector's "damaged" verdict is ignored, as for cleared nails |
| 0.5 to 0.8 | The inspector's "damaged" verdict counts |
| 0.8 or more (`QR_DAMAGE_SURE`) | Reject as damaged, whatever the inspector says |

A damaged plate is the reason given even when a nail is also on the barcode. The remark says why the plate is damaged (`models/damage_check/reasons.json`) when the reason model gives that reason at least 0.7 (`QR_DAMAGE_REASON_SURE`):

- the QR code is scratched or rubbed off;
- the plate is bent, torn or broken;
- there are too many nails or nail holes in the plate.

Below 0.7 the remark lists all three. In cross-validation the named reason was right 11 of 15 times.

#### Nail rules (`nail_check.py`)

The plate on the QR photo is straightened and three things are checked:

| What the photo shows | Outcome |
|---|---|
| A nail on the barcode (`models/nail_barcode.pt` ≥ 0.8; ≥ 0.95 when both nail holes are empty, because a glued plate can give a false alarm: F542928, 0.82) | Reject: "The nails are not proper because a nail is on the barcode." Reported before the house photo check |
| Extra nails: a nail on or near the barcode (0.5 to 0.8) and one side that is not a single flat nail (side loose ≥ 0.8) | Reject: "The nails are not proper because there are extra nails on the plate. Please fix the plate with one nail on each side, away from the barcode." Reported before the house photo check. J398988 (four nails, one in the QR code: 0.55, left side 0.84). Flags 3 of 4,563 Accept-folder plates (D277504 and I628710 have three or four nails; I297073 has two) and none of the 214 Nails-folder plates |
| A nail sticks out, is bent or has come out (`models/nail_sides.pt` ≥ 0.98) | Reject: "The nails are not fixed properly…", unless the inspector found another fault; then that remark is used |
| The nail model is less sure (0.7 to 0.98) | The same, but only if the inspector does not accept the plate; if it accepts, so does the app |
| No nails (≥ 0.5), or one missing (≥ 0.9), and the plate is on a wall (`models/nail_surface.json` ≥ 0.7) | Reject: "The nails are not proper. Please apply nails." |
| No nails, the plate is on a house door (`models/door_check/door.json` ≥ 0.7), and there is a masonry wall beside the door (`wall.json` ≥ 0.5) | Reject: "The plate is stuck on the door. Please remove it from the door and fix it on the wall with nails." The wall comes first |
| No nails, the plate is on a house door, and there is no wall beside it (tin sheets, wood, cloth), and the stick check does not apply (row below) | Accepted: the inspector's "nails", "stick" and "remove plate" verdicts are ignored |
| No nails, not on a wall, and the property photo shows a house where a glued plate is not accepted, mainly a corrugated tin-sheet house (`models/stick_check/probe.json` ≥ 0.9), unless the plate is on a shop shutter (shutter check ≥ 0.8) | Reject: "Please stick the plate properly." On a house door this also needs the plate itself to be on ribbed tin sheet (`models/stick_check/tin_surface.json` ≥ 0.7, QR photo); on a flat wooden or board door with no wall beside it the plate is accepted (F393185) |
| No nails on a shutter, board or metal | Nails are not needed; the inspector decides the rest |
| Nails fixed properly, inside **or outside** the printed circles | Nails are fine |

A flat nail beside its printed circle, especially on plates with a narrow margin beside the QR code (batch F5421), can look like a nail pulled out of its hole to the nail model (F543020: loose 0.96, inspector "accept"). So between 0.7 and 0.98 (`QR_NAILS_LOOSE_SURE`) the inspector must agree. On the "Nails" rejection folder the inspector accepts none of the plates the nail model scores below 0.988, so those rejections stay. On the live houses only F543020 changed, and 2 more of the 200 good pairs are accepted. Exception: each side is also scored on its own (the strip next to its mirror image). If one side alone scores 0.995 or more (`QR_NAIL_SIDE_LOOSE_SURE`), the plate is rejected even if the inspector accepts it. This catches a nail that has come out on one side (C164159: left side 0.9993), while F543020 scores 0.93 and the highest good-set plate 0.975.

One nail that has come out beside a good one could be averaged to "flat" (C257210: 0.77, the left nail leaning out of its torn hole), which also cancelled the inspector's own nail remark. So when both nails look flat but one side alone is loose (`QR_NAIL_SIDE_LOOSE_MIN`, 0.5) and one of the two one-side models (`models/nail_side_out.pt` on the whole strip, `models/nail_side_zoom.pt` on the enlarged nail; `QR_NAIL_SIDE_OUT_THRESHOLD`, 0.45) says that nail has come out, the plate is rejected unless the inspector accepts it. The inspector must agree because many flat nails sit beside their printed circle. On 646 live plates 11 are newly rejected for nails, and 1 of 4,563 Accept-folder plates (I296312, a nail out of its torn hole). C257226 (both nails standing out) was missed by both models until it was added to their training plates. Exception: when the left nail has surely come out (one-side score 0.97 or more, `QR_LEFT_NAIL_OUT_SURE`, and loose score 0.85 or more, `QR_LEFT_NAIL_LOOSE_SURE`) and no second nail holds the plate above or below it (`second_left_nail`), the plate is rejected even if the inspector accepts it (H542117). On the right side the printed text hides second nails, so there the inspector must still agree.

The two scores may come from different nails: on C257124 the right nail hangs out of its hole (loose 0.69, out 0.08) and the left one stands a little off the plate (loose 0.01, out 0.62). Compared with needing both on the same nail, and with the inspector's top class "nails not proper", this newly rejects 5 of 646 live plates (C176930, C3355, C3414, C3419, C378704) and finds 4 more plates of the "Nails" folder.

When the nails are surely loose and the inspector also rejects the plate, normally only the inspector's remark is given. "Please rescan the Scanify image properly." says nothing about the nails, so with that remark the nail remark is given too, first, if the one-side models see the nail standing out on **both** sides (`nails_stand_out`; C257078: 1.00 and 0.99). Of 9 other saved plates with loose nails and an inspector "rescan", only C1259 and E371648 pass; the other 7, several with flat nails on a soft photo, keep "rescan" alone.

A "loose" verdict is also ignored when less than 60% of either nail strip lies inside the QR photo (`QR_NAIL_STRIP_INSIDE_MIN`): outside the photo the strip is only smeared border pixels (a plate at the photo's edge). The inspector then decides.

The side verdict is averaged over the plate shifted 8 px left and right, because a slightly misplaced QR box on a soft photo could swing it from loose 0.97 to flat 0.95 (F543075). On 214 Nails-folder plates this changed 2 verdicts; 4 live plates with flat nails are no longer called loose.

The nail strips are placed from the QR code's corners, so the code must be located exactly. OpenCV's classic QR detector sometimes misses a large, sharp code entirely (F542903, a close-up) or puts a corner off the code, so the box reaches far beyond it (F542341: 50 px into the printed text; F543001: 88 px to the left, which put the left strip off the photo). The nails then fall outside their strips: the nail check calls flat nails loose, or cannot clear the plate, and a weak inspector verdict such as "stick plate properly" is given to plates nailed flat on both sides. In those two situations OpenCV's ArUco-based QR detector (`cv2.QRCodeDetectorAruco`) is now tried too (`qr_box` and `qr_corners` in `plate_id.py`). Its outline is used only if it is a regular square, lies within the box and is not much smaller than it. The gap and printed-ID checks use the same corners. On the live houses 5 results changed, all for the better: F542903, F542341, C2944 and F543001 (nailed flat on both sides) are now accepted, and F542929 (glued on a wooden door beside a stone wall) now gets the door remark instead of "Please stick the plate properly". On the regression sets only E272939 (Nails folder) changed, from the house ID remark to the nails remark. Nothing changed on the 146 live2 houses. In the Accept folders the code is placed differently on 111 of 4,592 QR photos, and 3 decisions changed: I296489 (a box 100 px too high gave a false "nail on the barcode") and D277664 are now accepted, while I296165, which has a third nail driven through the printed area, is now rejected for loose nails (right side 1.00).

When the nails are fine, the inspector's "nails not proper" score is ignored. When the plate is surely nailed flat on both sides (≥ 0.9), its "stick plate properly" score is ignored too: that remark is meant for glued plates without nails on shutters, metal sheets and tiles. The same applies whenever nails are seen on both sides ("no nails" + "one missing" below 0.05, `QR_NAILS_PRESENT_MAX`), even if the photo is too soft to tell whether they are flat. If its main verdict was "nails not proper" or "good plate", the plate is approved unless another fault scores 0.25 or more. If the QR code cannot be located or the nail check is unsure, the inspector decides alone, as in the table above.

### Step 7: House photo check

Unless the verdict is "remove plate", the property photo must show the house's door or gate, at least in part (at the photo's edge is fine) (`house_checker.py`: CLIP embedding, a trained classifier and a vote of the 15 most similar labelled photos). A photo with no door or gate in view is rejected, even if it shows the house's wall (C3421: a pink side wall, a tree and a tin shed). Version 7 (December 2026) applies this stricter rule: 50 photos of the "Property image not proper" folder and 7 live photos that show no door or gate (bare walls, pillars, a window, a stairwell) are now labelled "not proper", and 11 skipped live photos with a door, doorway or gate at the edge are labelled fine (`house_photo_labels.py`). Version 6 put the folder and live photos in the vote four times each, so one same-street photo with a door could outvote the classifier (C3421: classifier 0.35, vote 0.85); now each photo counts once, and the vote is sharper (`knn_temp` 0.02), so a photo already in the bank keeps its own label. The cut-off is 0.45: at 0.5 it also rejected houses whose gate or open door is plainly visible (D278166, D278018). Held out by street block, version 7 lets through 29 of 57 photos with no door or gate (version 6: 32) and accepts 83 of 94 live and 85 of 95 folder photos that show one (version 6: 72 of 83 and 81 of 95). In use: C3421 scores 0.08 (was 0.60); C164708, C3232, C3235, C3237, C3363 and C177020 (live2) are rejected too; C3092 and F542916 (door, gate) are now accepted; in the Accept folders 6 of 4,595 property photos are rejected (version 6: 12). To go back, copy `training/data/house_eval/probe_v6.json` and `bank_v6.npz` over `models/house_checker/probe.json` and `reference_bank.npz` and restart the server. If the check fails, the pair is rejected with "property image not proper". Otherwise the inspector's verdict from step 6 is returned.

---

## 6. Remarks

A rejection can carry up to 3 of these remarks, listed in step order and joined with ` | ` in `Remark` (one per item in `Remarks`).

| Step | Remark | `QRStatus` |
|---|---|---|
| 1 | Both images are the same. Please send the QR code image and the property image correctly. | 0 |
| 2 | This is not a house QR code plate. Please send a photo of the house QR code plate. | 0 |
| 2 | The plate in the property image is not a house QR code plate. Please send a photo of the house QR code plate. | 0 |
| 2 | This is not a house plate. A {street / liquid / dump yard} plate is shown (plate series {series}; expected HPSBA). | 0 |
| 2 | The house IDs do not match. | 0 |
| 2 | The house ID does not match the ID on the QR code plate. | 0 |
| 3 | The plate is vertical in the Scanify image. Please scan the Scanify image horizontally. (The QR photo was taken sideways.) | 0 |
| 3 | The image is in landscape (horizontal) orientation. Please send it in portrait (vertical) orientation. | 0 |
| 3 | The Scanify image and the property image are swapped. Please rescan both images properly. | 0 |
| 3a | It is rejected because multiple QR code plates are visible in the property image. | 0 |
| 3b, 7 | The property image is not proper. Please take the property photo from a distance, with the door or gate of the house visible. | 0 |
| 4 | The plate is not shown in the property image. Please scan again. | 0 |
| 5a, 6 | Please remove the plate from the banner, put it in another place and scan again. | 0 |
| 5b | Please remove the plate from here. (House under construction) | 0 |
| 5c | Please remove the plate from the shutter and stick it on the counter or glass, or fix it on the wall with nails. | 0 |
| 4 | The plate is not visible in the property image. Please scan again with the plate clearly visible. | 0 |
| 4 | Please rescan the Scanify image properly. (The reference QR code is too blurry or small to locate, or the plate is cut off.) | 0 |
| 4 | The property image is blurry. Please retake a clear photo of the property. | 0 |
| 4 | Neither image was scanned properly. Please rescan the Scanify image and the property image. (Both of the two remarks above apply.) | 0 |
| 5 | The reference plate or its surrounding background does not match the property image. | 0 |
| 6 | The nails are not fixed properly. Please fix the plate properly with nails. | 0 |
| 6 | The nails are not proper because a nail is on the barcode. | 0 |
| 6 | The nails are not proper because there are extra nails on the plate. Please fix the plate with one nail on each side, away from the barcode. | 0 |
| 6 | The nails are not proper. Please apply nails. (No nails on a plate fixed to a wall) | 0 |
| 6 | The plate is stuck on the door. Please remove it from the door and fix it on the wall with nails. | 0 |
| 6 | Please stick the plate properly. | 0 |
| 6 | The plate is bent and there is a gap between the plate and the wall. Please put the plate properly, flat on the wall. | 0 |
| 6 | There is a gap between the plate and the wall. Please remove the plate, fix it flat on the wall and scan again. | 0 |
| 6 | Please remove this plate because the QR code is damaged. | 0 |
| 6 | Please remove the plate because it is damaged (bent, torn or broken). | 0 |
| 6 | Please remove the plate because it is damaged (too many nails or nail holes). | 0 |
| 6 | Please remove the plate because it is damaged. (Reason unsure) | 0 |
| 6 | Please remove the QR plate from its current spot and place it in a more suitable location. | 0 |
| 6 | The wall is cracked behind the plate. Please remove the plate and fix it in another place. | 0 |
| 6 | Please remove the dustbin sticker from the wall. | 0 |
| 6 | Please write the house ID number on the plate with a marker. | 0 |
| 6 | (manual review reasons, e.g. "The inspector's approval confidence is 60%, below the 75% needed for automatic approval…") | null |

> If your backend matches remark text exactly, use the strings above. They were rewritten for grammar in December 2026 and changed to follow the "Rules for House Segment" document on 25 December 2026.

---

## 7. Configuration

All settings are optional environment variables.

| Variable | Default | Effect |
|---|---|---|
| `QR_DEVICE` | `cuda:0` if available, else `cpu` | Device for all models |
| `QR_SKIP_WARMUP` | unset | Skip loading models at startup |
| `QR_INFERENCE_WORKERS` | min(4, CPUs) | Pairs processed at the same time |
| `QR_MAX_PENDING_PAIRS` | max(100, 4 × workers) | Queue limit before "at capacity" |
| `QR_API_ALLOWED_ORIGINS` | `*` | CORS origins |
| `QR_SAME_IMAGE_MAX_DIFFERENCE` | 3 | Same-image cut-off |
| `QR_MAX_REMARKS` | 3 | Most remarks listed for one rejected pair |
| `QR_PLATE_SERIES` | `HPSBA` | Expected plate series |
| `QR_OCR_THREADS` | 1 | CPU threads per OCR engine (2 took twice the CPU time and was no faster) |
| `QR_NAIL_ON_BARCODE_THRESHOLD` | 0.8 | Nail on the barcode (above 1 turns the rule off; same for the next three) |
| `QR_NAIL_ON_BARCODE_NO_SIDE_NAILS` | 0.95 | Nail on the barcode when both nail holes are empty |
| `QR_EXTRA_NAILS_BARCODE_MIN`, `QR_EXTRA_NAILS_SIDE_MIN` | 0.5, 0.8 | Extra nails rule (above 1 turns it off) |
| `QR_NAILS_LOOSE_THRESHOLD` | 0.7 | Nail loose, bent or out |
| `QR_NAILS_LOOSE_SURE` | 0.98 | Loose verdict that rejects even if the inspector accepts; below it the inspector must agree |
| `QR_NAIL_SIDE_LOOSE_SURE` | 0.995 | One side alone this loose rejects even if the inspector accepts |
| `QR_NAIL_SIDE_LOOSE_MIN`, `QR_NAIL_SIDE_OUT_THRESHOLD` | 0.5, 0.45 | One nail out beside a good one: both one-side scores needed, on either nail (above 1 turns it off) |
| `QR_LEFT_NAIL_OUT_SURE`, `QR_LEFT_NAIL_LOOSE_SURE` | 0.97, 0.85 | Left nail surely out, with no second nail on that side: rejected without the inspector (above 1 turns it off) |
| `QR_NAIL_STRIP_INSIDE_MIN` | 0.6 | Share of each nail strip that must be inside the QR photo for a loose verdict |
| `QR_CLEAR_QR_MIN_PX` / `QR_CLEAR_QR_MIN_SHARPNESS` | 200 / 3.2 | QR photo clear enough that the inspector's "rescan" is ignored (also: whole plate in the photo, code reads as the house ID) |
| `QR_STALL_THRESHOLD` | 0.8 | Stall check score from which the pair is rejected |
| `QR_RELIGIOUS_THRESHOLD` | 0.75 | Religious-place check score from which the pair is rejected |
| `QR_BEND_MAX_MIN`, `QR_BEND_MIN_MIN`, `QR_BEND_EDGE_FOUND` | 0.034, 0.015, 0.75 | Bent plate: bend of the more and the less curved long edge, and the share of each edge that must be found (first above 1 turns the rule off) |
| `QR_GAP_THRESHOLD` | 0.5 | Gap check score from which the plate is rejected for a gap between plate and wall |
| `QR_GROOVE_THRESHOLD` | 2.25 | Groove behind a nailed plate: contrast against the roughness of the wall from which the plate is rejected for a gap (100 turns it off) |
| `QR_WALL_CRACK_THRESHOLD` | 0.9 | Crack behind a plate rejected for how it is fixed: from this score the cracked-wall remark replaces the others (above 1 turns it off) |
| `QR_DAMAGE_THRESHOLD` / `QR_DAMAGE_SURE` | 0.5 / 0.8 | Damage check score from which the inspector's "damaged" counts / the plate is rejected as damaged regardless |
| `QR_DAMAGE_REASON_SURE` | 0.7 | Name the damage reason in the remark only at this score or more |
| `QR_MULTIPLE_PLATES_THRESHOLD` | 0.5 | Plate finder / plate detector confidence for counting plates in the property photo (two or more: reject; above 1 turns the rule off) |
| `QR_SIBLING_PLATE_MAX_WIDTH_FRACTION` | 0.045 | When only one plate is found, look for more plates like it only if it is at most this fraction of the photo width |
| `QR_SIBLING_PLATE_MIN_SIMILARITY` | 0.8 | Similarity (normalised cross-correlation) to the found plate for a place to be checked |
| `QR_SIBLING_PLATE_THRESHOLD` | 0.9 | Faint-plate classifier score from which such a place counts as another plate (above 1 turns this off) |
| `QR_PLATE_COUNTER_MIN_CONF` | 0.6 | Small-plate counter: confidence for a box to be considered when at most one plate is found (above 1 turns the counter off) |
| `QR_PLATE_COUNTER_MIN_SIMILARITY` | 0.5 | Small-plate counter: correlation of two boxes' grey crops for them to count as alike plates |
| `QR_PLATE_COUNTER_MAX_WIDTH_RATIO` | 1.5 | Small-plate counter: largest width ratio of two boxes that count as alike plates |
| `QR_SPOT_CLOSEUP_THRESHOLD` | 0.2 | The plate location check on the QR photo alone must also reach this for the inspector's "remove plates" to count |
| `QR_PLATE_CUT_MAX` | 0.25 | Plate outside the QR photo by more than this many QR-code widths: rescan |
| `QR_PLATE_NAIL_LEFT` | 0.14 | Photo ends closer than this (in QR-code widths) to the left of the QR code: the left nail is left out, rescan |
| `QR_SHOP_THRESHOLD` | 0.5 | Property photo shows a shop or stall: only then does the older model's "Shops" verdict send the pair to manual review |
| `QR_CRACKED_WALL_SURE` | 0.5 | Inspector's "wall is cracked" counts only at this score or more (painted wall designs scored about 0.3) |
| `QR_DOOR_THRESHOLD` | 0.7 | Plate without nails is on a house door |
| `QR_WALL_BESIDE_DOOR_THRESHOLD` | 0.5 | There is a wall beside that door, so the plate belongs on the wall |
| `QR_SHUTTER_THRESHOLD` | 0.8 | Plate in the property photo is on a shop's rolling shutter |
| `QR_WALL_BESIDE_SHUTTER_THRESHOLD` | 0.85 | There is a wall or pillar beside that shutter, so the plate belongs on the wall (above 1 turns the shutter rule off) |
| `QR_NAILS_PRESENT_MAX` | 0.05 | Nails seen on both sides below this "no nails" + "one missing" score: "stick the plate properly" does not apply |
| `QR_NAILED_THRESHOLD` | 0.9 | Surely nailed on both sides: "stick the plate properly" does not apply |
| `QR_NAILS_NONE_THRESHOLD` | 0.5 | No nails on the plate |
| `QR_NAIL_MISSING_THRESHOLD` | 0.9 | One of the two nails missing |
| `QR_NAIL_WALL_THRESHOLD` | 0.7 | Plate is on a wall, so nails are required |
| `QR_TIN_SURFACE_THRESHOLD` | 0.7 | Stick check on a door: how surely the plate is on ribbed tin sheet (above 1: always accepted on a door with no wall) |
| `QR_STICK_THRESHOLD`, `QR_STICK_SHUTTER_MAX` | 0.9, 0.8 | Stick check: glued plate on a tin-sheet house (above 1 turns it off) and the shutter score that exempts a plate |
| `QR_SPOT_THRESHOLD` | 0.2 | Location check score that confirms "remove plates" (0 trusts the inspector alone) |
| `QR_SPOT_INSPECTOR_SURE` | 0.75 | Inspector score that needs no confirmation |
| `QR_NAILS_OK_OTHER_FAULT` | 0.25 | Nails or location cleared: another fault at or above this still blocks approval |
| `QR_BANDED_PLATE_MIN_CONF` | 0.3 | Minimum plate-box confidence in the property photo for the banded (non-house) plate check and the shutter check |
| `QR_SIDEWAYS_THRESHOLD` | 0.98 | Sideways photo cut-off |
| `QR_SIDEWAYS_SUSPECT_THRESHOLD` | 0.5 | From this score, a property photo is also sideways if its plate shows only when the photo is turned |
| `QR_SIDEWAYS_PLATE_TURNED_MIN` | 0.75 | Plate finder score needed on the turned photo |
| `QR_PLATE_CLOSEUP_THRESHOLD` | 0.15 | Close-up-as-property cut-off (QR width ÷ photo width) |
| `QR_CLOSE_PROPERTY_ZOOM` / `QR_CLOSE_PROPERTY_SIMILARITY` | 4 / 0.77 | Property photo taken too close: plate width ratio (QR photo ÷ property photo) at most this, and photo similarity at least this |
| `QR_SWAP_MIN` / `QR_SWAP_MAX` | 0.15 / 0.5 | Located (unreadable) QR box width range in the property photo that marks a swap |
| `QR_SWAP_REFERENCE_MAX` | 0.1 | ...only if the reference photo's largest QR box is narrower than this |
| `QR_PLATE_PRESENT_THRESHOLD` | 0.1 | Below this detector score: plate not shown |
| `QR_PLATE_VISIBLE_THRESHOLD` | 0.55 | Above this: plate found even if the matcher said "not visible" |
| `QR_BLURRY_PLATE_MIN_CONF` | 0.30 | Detector score for "plate found" (blurry/distant rule) |
| `QR_BLURRY_PLATE_MIN_TEXTURE` | 8 | Minimum printed texture inside a plate box |
| `QR_FAINT_PLATE_THRESHOLD` | 0.95 | Classifier score for a tiny, blurry plate (a value above 1 turns the rule off) |
| `QR_FAINT_PLATE_MAX_WIDTH_FRACTION` | 0.053 | Widest mark the faint plate rule may accept, as a fraction of the photo width |
| `QR_PLATE_FINDER_THRESHOLD` | 0.5 | Plate finder score needed for the second opinion (a value above 1 turns it off) |
| `QR_CLEAR_PLATE_MIN_WIDTH_FRACTION` | 0.25 | Narrower plates count as distant: no background check |
| `QR_WEAK_PLATE_MIN_CONF` / `QR_WEAK_PLATE_MIN_MARKS` | 0.05 / 0.88 | Weak detection confirmed by printed marks |
| `QR_MATCHER_DETECTOR` | `auto` | `auto`: YOLO first, DINO fallback; `dino`: DINO only |
| `QR_ACCEPT_THRESHOLD` | 0.75 | Inspector confidence for automatic approval |
| `QR_LEGACY_REMOVE_PLATES_THRESHOLD` | 0.6 | Older model's "remove plate" cut-off |
| `QR_HOUSE_THRESHOLD` | from `probe.json` (0.45) | House photo check cut-off |
| `QR_BANNER_THRESHOLD` | 0.85 | Average banner score (versions 1 and 2) that rejects the pair on its own |
| `QR_BANNER_REMARK_THRESHOLD` | 0.5 | Banner score that switches a "remove plates" verdict to the banner wording |
| `QR_UNDER_CONSTRUCTION_THRESHOLD` | 0.9 (in `models/under_construction/probe.json`) | Under-construction cut-off; lower catches more but flags more finished brick houses |
| `HOUSE_SOURCE_*`, `ULB_LIST_URL`, `HOUSE_BATCH_SIZE` | see README | House details API settings |

---

## 8. Accuracy

Measured with the full pipeline (the same code the API runs) on labelled pairs from your data folders, December 2026, with inspector v4.

| Labelled as | Pairs | Approved | Rejected | Manual review |
|---|---|---|---|---|
| Good pairs (Accept sample) | 300 | 252 (84%) | 28 (9%) | 20 (7%) |
| Should be rejected (all rejection folders) | 249 | 0 | 245 (98%) | 4 (2%) |

**A bad pair is practically never approved.** The main cost is good pairs going to manual review or being rejected, mostly as "property image not proper" or "plate not shown".

Whether the remark names the right reason, for pairs that should be rejected:

| Category | Right remark |
|---|---|
| Plate not shown in property image | 61 / 67 |
| Plate not visible in property image | 16 / 17 |
| House ID / QR plate ID mismatch | 6 / 7 |
| Property image not proper | 13 / 19 |
| Rescan Scanify image | 8 / 16 |
| Nails not proper | 4 / 7 |
| Stick plate properly | 4 / 9 |
| Plate damaged after installation | 3 / 11 |
| Gap between plate and wall | 2 / 10 |
| Show property image long distance | 0 / 12 (most get "property image not proper") |
| Plate missing after installation | 0 / 12 |

### YOLO26s compared with YOLO26n (15 December 2026)

The app uses YOLO26n + YOLO11n, and the tables above were measured with that pair. YOLO26s was tried in place of YOLO26n and then switched back. Both pairs were run on the same full pairs, none from houses in the inspector's training set:

| | YOLO26n + YOLO11n | YOLO26s + YOLO11n |
|---|---|---|
| Good pairs approved (of 200) | 146 | 152 |
| Good pairs to manual review | 18 | 13 |
| Good pairs rejected | 36 | 35 |
| Faulty pairs approved (of 209) | 5 | 2 |
| Faulty pairs with the labelled remark | 64 | 70 |

Some of the faulty pairs were also used to choose between two YOLO26s training runs, so the gain may be slightly smaller on new photos. The per-pair changes are in `training/reports/fullpair_26n_vs_26s.txt`. To use YOLO26s, point the first entry of `MODEL_PATHS` in `api.py` to `models/yolo26s_cls_best.pt` and restart the server.

### Inspector v6: more accepted houses (16 December 2026)

v6 continues from v4 with 2,387 more accepted houses in training (840 → 3,227 accepted photos) and the fault photos repeated 3 times. Without repeating the faults, the models named faults less well (59 of 122). No validation, test or holdout house was added.

| | v4 | v6 |
|---|---|---|
| Plate photos: good approved (of 480) | 450 | 463 |
| Plate photos: faulty approved (of 122) | 6 | 4 |
| Plate photos: exact fault right (of 122) | 64 | 72 |
| Full pairs: good approved (of 66) | 51 | 55 |
| Full pairs: faulty approved (of 130) | 4 | 2 |
| Full pairs: labelled remark (of 130) | 42 | 44 |
| Unsorted field pairs approved (of 293) | 80 | 77 |

Per-pair changes: `training/reports/fullpair_v4_vs_v6.txt`. To go back, copy the two files from `models/v4_backup/` over those in `models/` and restart the server.

### Known limitations

- **Damaged plates:** only 44 usable damaged photos exist. The damage check catches about half of them (21/44 at 0.5 in cross-validation). Faint scratches on a small QR code (e.g. A237204) are missed, and so are plates whose QR code can't be located. More photos of each kind of damage would help most.
- **Stalls:** the stall check catches about 7 in 10 stalls (92/132 held out). Tin-sheet houses look like tin cabins: one such hut (F393183) was flagged in cross-validation. Photos of tin-sheet houses as counter-examples would help most.
- **Religious places:** the check is trained on only 10 religious pairs and catches about 6 in 10 (shrines with idols, garlands or temple decorations). A plain wall of a temple compound (C262962), a temple interior with tiles (H352459) and a small shrine with a grill door (A676989) are missed. More pairs in "Small Religions place plate not allowed" or "Religions place" (with the house ID in the file names), including churches and dargahs, would help most; then rerun `train_scene_check.py religious`.
- **Gap between plate and wall:** the gap check is trained on only 40 gap houses and catches about 1 in 5 of them (8/40 in cross-validation), the clearer cases with a strong shadow or a bent plate. More gap photos (each pair with the house ID in the file name) would raise this; add them to the gap folder and rerun `train_gap_check.py crops`, `cv` and `final`.
- **Wall beside a shutter:** the wall check finds a little over half of the shutters with a wall beside them (56/100 held out). Whether a narrow pillar counts as a wall is a matter of judgement, so the labels are noisy; the cut-off is set so that few shutters without a wall are rejected (6/245). More labelled shutter photos would help.
- **Plate missing after installation:** in the labelled examples the plate looks normal in both photos. The fault was found on a later visit, so it can't be detected from these photos. The inspector's class for it is therefore ignored (`IGNORED_CLASSES`): it only gave false remarks (C257074, plate clearly visible). It needs a different rule, such as comparison with an earlier photo of the same house.
- **The house photo check runs before the inspector's verdict is reported,** so long-distance, stick-plate and plate-missing pairs often get "property image not proper" instead of the more specific remark.
- **The QR plate ID check is skipped** when the plate's ID can't be read. A wrong plate that is too far away to read in the property photo can therefore pass the match step; one example was seen in 49 ID-mismatch pairs.

---

## 9. Retraining

All training scripts are in `training/`. Stop the server first if you train on the GPU.

| Model | Script | Notes |
|---|---|---|
| Shop check | `train_shop_check.py` | CLIP of the property photo; shop/stall photos from `house qr plate images` (Stall plates not allowed, Other rejection of shops, Two plates stick on shop) against the live house photos and 500 accepted pairs. 5-fold CV by street block at 0.5: 88/101 shops, 6/507 live houses, 28/500 accepted flagged |
| Stall check | `train_scene_check.py stall --pos-weight 3 --weight-decay 3e-4 --threshold 0.8` | Logistic regression (`religious_check.py`, `models/stall_check/probe.json`) on CLIP ViT-B/32 embeddings of both photos plus zero-shot stall scores. 132 pairs from "Stall plates not allowed" and "Stall plates" against 507 live, 600 accepted and 309 other pairs of `house qr plate images`. Stalls are weighted 3 times (class balancing let tin-sheet houses through as stalls). 5-fold CV at 0.8: 92/132 caught, 2 live, 5 accepted, 8 other flagged |
| Religious-place check | `train_scene_check.py religious` | Logistic regression (`religious_check.py`, `models/religious_check/probe.json`) on CLIP ViT-B/32 embeddings of both photos plus zero-shot religious-place scores. 10 pairs from "Small Religions place plate not allowed" and "Religions place" against 507 live, 600 accepted and 432 other-fault pairs of `house qr plate images`. 5-fold CV at 0.75: 6/10 caught, 0 live, 0 accepted, 0 other faults flagged |
| Gap check | `train_gap_check.py crops`, then `cv` (held-out check) and `final` | Image classifier (`gap_check.py`, `models/gap_check.pt`, YOLO11s-cls at 320 px) on straightened square plate crops with the wall around them (cached in `training/data/gap_check/crops/`). 40 gap houses ("Gap Between Plate and wall" in `house qr plate images` and the Bhiwandi gap folder; each repeated 25 times with augmentation) against 1,417 accepted, 1,271 other-fault and 499 live plates. 5-fold CV at 0.5: 8/40 caught, 0 accepted, 7 other faults, 0 live flagged |
| Cracked wall | `train_wall_crack.py 0`, `1` (held-out halves), `report`, `final` | Image classifier (`gap_check.py`, `models/wall_crack.pt`, YOLO11s-cls at 320 px) on the gap check's crops: 2,200 artificial and 17 varied real cracks against uncracked plates, hairline cracks, seams and drawn lines |
| Damaged-plate check | `train_damage_check.py` | Plate-crop classifier (`damage_check.py`, `models/damage_check/probe.json`) trained on 44 damaged plates (the raw DAMAGE folders plus `house qr plate images/DAMAGE PLATES`; photos listed in `damage_labels.py` NOT_USED left out) against 1,427 accepted, 1,590 other-fault (including the Solapur, Bhiwandi and Ahilyanagar folders, so that each plate style has undamaged examples; "scratch" folders left out), 507 live plates and 96 undamaged plates of one ULB counted 3 times (`training/data/damage_eval/ulb`; without them that ULB's good plates scored high, e.g. I872117 at 0.87). 5-fold CV at 0.5: 21/44 caught, 5/1,427 accepted, 30/1,590 other faults, 0/507 live and 0/96 ULB flagged; at 0.8: 10/44, 0, 7, 0 and 0. `--cached` retrains from the saved features in seconds. The reason model (`reasons.json`) uses the damaged plates labelled by reason in `damage_labels.py`. Train on original photos only: the resized copies in `training/data/prepared*` give the classifier a resolution shortcut |
| Banner check | `train_under_construction.py --positives training/data/banner_check/positives --hard-negatives training/data/banner_check/hard_negatives --out models/banner_check/probe.json` | Banner pairs vs other "REMOVE PLATES", accepted and rejection pairs; add new banner pairs to `positives` and rerun |
| Under-construction check | `train_under_construction.py [--positives DIR]` | Pairs in `~/Downloads/under construction` vs accepted and other rejection pairs; add more photos there and rerun (GPU, server stopped, about 8 minutes) |
| Inspector | `prepare_rules_data.py` then `train_rules.py` | v4 was trained on `training/data/prepared_v4/`: reference photos only, property-photo classes removed, mislabelled damaged/gap examples removed, damaged ×4 and gap ×6 oversampled. YOLO26s was trained on the same data from the generic `yolo26s-cls.pt` weights (seed 7) |
| Faint plate checker | `train_faint_plate.py --photos <Accept folder>` | Plates on accepted photos shrunk and blurred to 10–36 px, against the detector's false hits on the same photos |
| One-side nail checks | `train_nail_side.py prepare`, then `0`, `1`, `final`, `report`, each with `strip` or `zoom` | `models/nail_side_out.pt` (strip) and `models/nail_side_zoom.pt` (zoom). Labels in `nail_side_labels.py`. Held out by house at 0.5: 127 (strip) and 144 (zoom) of 236 nails that have come out found, 162 by either; either flags 13 of 124 flat live nails beside their circle (measured before the last labels, C3414:L, H546010:L and H545984:L, were added) |
| Nail checks | `train_nail_check.py sides` and `train_nail_check.py barcode` (`--cv` for the held-out check), `train_nail_surface.py` | "Nails", "Approved nails" and "Nail on barcode" folders plus accepted plates, labels reviewed by eye, with artificial loose nails and nails on the code |
| Plate location check | `train_spot_check.py` | 32 clearly bad "REMOVE PLATES" pairs and the banner pairs, against accepted pairs and live houses |
| Scratched house ID checker | `make_plate_id_strips.py`, then `train_plate_id.py` (`--cv` for the held-out check) | 45 plates with a damaged number, plus artificial damage on clean numbers, against clean and blurry numbers |
| Plate finder | `train_plate_finder.py --photos <Accept folder>` | Continues from `plate_detector.pt` with zoomed, tilted and blurred views of plates on accepted photos, reference photos and areas without a plate |
| Small-plate counter | `train_plate_counter.py singles`, `data`, then `train` (`--init plate_counter_v1.pt` continues from the first version) | Accepted property photos with exactly one plate (`training/data/plate_counter/singles.json`), houses whose number is divisible by 4 left out. 4,000 collages, 18 epochs from `plate_counter_v1.pt` (itself 25 epochs from `plate_finder.pt` on 3,000 collages without haze): about 25 minutes on the GPU, server stopped |
| Plate detector | `train_plate_detector.py` | |
| Orientation | `train_image_checks.py` | |
| House checker | `models/house_checker/` (`probe.json`, `reference_bank.npz`) | `train_house_photo.py` (version 7): version 5 (built separately; kept in `training/data/house_eval/`) relabelled with `house_photo_labels.py` (a door or gate must be in view); log `training/train_log_house_photo_v7.txt`; version 6 kept as `probe_v6.json`, `bank_v6.npz` |
| Door checks | `models/door_check/` (`door.json`, `wall.json`) | `train_door_check.py`, labels in `house_photo_labels.py` |
| Tin-surface check | `train_tin_surface.py [--save]` | `models/stick_check/tin_surface.json`. Glued plates on ribbed tin ("Stick plate properly" folders) against flat doors, by the QR photo's surface around the plate, cross-validated by street block. Run `train_stick_check.py` first (it caches the features) |
| Stick check | `train_stick_check.py [--save]` | `models/stick_check/probe.json`. Positives: the QR photos of all "Stick plate properly" folders (70 houses; the property photo is the other photo of the pair). Negatives: Accept-folder houses whose plate has no nails (glued on shutters, boards, glass and tiles), plus 600 nailed ones. The feature is the property photo's CLIP embedding: the QR photo's surface around the plate was tried first, but in close-ups tin sheet, shutters and painted boards look alike. Street-grouped 5-fold CV at 0.9 with the shutter exemption: 18 of 51 glued stick plates caught, 0 of 517 glued Accept plates flagged. Features are cached in `training/data/stick_check/`. A few minutes on the GPU, server stopped |
| Shutter checks | `train_shutter_check.py` | `models/shutter_check/` (`on_ctx.json`, `on_tight.json`, `wall.json`). Labels by eye in `training/data/shutter_check/`: plate on a shutter or not (`on_shutter_labels.json`, plus 1,500 unviewed photos that scored very low, `assumed_negatives.json`), and wall beside the shutter or not (`wall_beside_labels.json`). Photos are found by file name in the survey folders. About 2 minutes on the GPU, server stopped |

Train inspector v6 on the GPU (continues from v4):

```bash
.venv/bin/python training/add_accept_images.py --accepted "<folder of accepted pairs>" --out training/data/prepared_v6 --fault-copies 3
.venv/bin/python training/train_v6.py   # weights in training/runs/v6/*/weights/best.pt
```

Train inspector v4 on the GPU:

```bash
QR_TRAIN_TAG=v4 QR_TRAIN_DATA=training/data/prepared_v4 QR_TRAIN_DEVICE=0 \
  .venv/bin/python training/train_rules.py
```

The new weights are written to `training/models/<tag>/`. Evaluate them (`training/evaluate_rules.py <models_dir>`) before copying them to `models/`. To go back to the previous inspector, copy `models/v3_backup/*.pt` to `models/` and restart the server.

When labelling new data, remember that the inspector only sees the **reference plate photo**. Put only reference photos in installation-fault classes. Faults that are visible only in the property photo belong to the other checks, not the inspector.
