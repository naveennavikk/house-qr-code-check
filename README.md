# QR Plate Match and Inspect API

This repository contains the FastAPI service, a small HTML/CSS/JavaScript test page, the image matcher, and trained inspector weights. Your team's backend can call the same API endpoints. The service compares the reference QR plate and its surrounding background with the property image. If they match, the house checker (`house_checker.py`) confirms the property image shows a house with its door or gate visible; if it does not, the pair is rejected with the remark "The property image is not proper. Please send a clear photo of the house with its door or gate visible." Only after both checks pass does the inspector analyze the reference plate image. The house checker downloads its CLIP encoder (about 290 MB) to `models/house_checker/` on first use.

For the complete decision workflow, remarks, configuration and accuracy, see [docs/WORKFLOW.md](docs/WORKFLOW.md).

## Run the API

Install the dependencies in your Python environment:

```powershell
python -m pip install -r requirements.txt
```

From this folder, start the service:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` to test one or multiple image pairs in the browser. The interactive API schema is at `http://localhost:8000/docs`; health check: `http://localhost:8000/health`.

## Backend request

Send `POST http://localhost:8000/api/inspect` with JSON containing the two required images. Each image can be raw base64 or a `data:image/...;base64,...` string. Optional `houseId` and `userId` values are echoed back for record correlation. Other fields in the existing property record may also be included and are ignored by the image analysis.

```json
{
  "houseId": 7044,
  "QRCodeImage": "<base64 reference plate image>",
  "HouseImage": "<base64 property image>"
}
```

For multiple pairs in one request, send `POST http://localhost:8000/api/inspect/batch` with the frontend's JSON array directly. Each item uses the same record shape. The endpoint also accepts the wrapped `{"items": [...]}` format. A batch can contain up to 100 pairs; results are returned in the same order and include the zero-based `index` plus any supplied IDs. A bad image in one item is reported for that item and does not stop the other pairs from being processed.

```json
[
  {
    "houseId": 7044,
    "QRCodeImage": "<base64 reference plate image 1>",
    "HouseImage": "<base64 property image 1>"
  },
  {
    "houseId": 7045,
    "QRCodeImage": "<base64 reference plate image 2>",
    "HouseImage": "<base64 property image 2>"
  }
]
```

## Response

`QRStatus` follows the existing application's convention:

- `1`: approve; `Remark` is empty.
- `0`: reject; `Remark` gives up to 3 major reasons joined with ` | `, and `Remarks` lists them one per item. All checks run for every pair, so one rejection can report several faults.
- `null`: manual review; `Remark` (also returned as `manual_review_reason`) explains why the pair needs a person (for example, a blurry reference image, a partial background match, or low inspector confidence).

Example manual review:

```json
{
  "QRStatus": null,
  "Remark": "The plate could not be located in the property image.",
  "manual_review": true,
  "manual_review_reason": "The plate could not be located in the property image.",
  "houseId": 7044
}
```

Example automatic rejection:

```json
{
  "QRStatus": 0,
  "Remark": "The reference plate or its surrounding background does not match the property image.",
  "manual_review": false,
  "houseId": 7044
}
```

For manual review the calling backend can store the `Remark` so reviewers see why the pair was flagged, while leaving `QRStatus` unset. It can set `QRStatusDate` and `modified` according to its own record-update rules.

See [LOAD_TEST_REPORT.md](LOAD_TEST_REPORT.md) for the local synthetic throughput and latency measurements, test limitations, and recommended scale tests.

## Plate-visibility and orientation checks

- `models/plate_detector.pt` (`plate_detector.py`) is a YOLO detector that answers "is any QR plate visible in the property image?". When the matcher cannot confirm the plate and the detector finds none, or when the matcher accepted but no plate is confirmed on the property (a detection not cut off at the photo edge, with printed texture, and matching printed marks if the detection is weak), the pair is rejected with "The plate is not shown in the property image." Thresholds: `QR_PLATE_PRESENT_THRESHOLD` (0.1), `QR_PLATE_VISIBLE_THRESHOLD` (0.55). Retrain with `training/train_plate_detector.py`.
- `models/faint_plate.pt` (`faint_plate.py`) recognises plates that are tiny and blurry in the property image (about 10-40 px wide). It only counts when the house ID on the property photo matches the QR plate photo. `QR_FAINT_PLATE_THRESHOLD=2` turns it off.
- `models/plate_finder.pt` is a second plate detector for closer, tilted or blurry plates. It is asked before a pair is rejected as "plate not shown" and only counts when the house IDs match (`QR_PLATE_FINDER_THRESHOLD`).
- `models/orientation_cls.pt` (`image_checks.py`) catches photos taken sideways: the file is portrait but the scene is rotated 90 degrees. Both images are checked before matching, and a sideways photo is rejected with the horizontal-image remark. The score is the mean over the top and middle squares of the photo. Threshold: `QR_SIDEWAYS_THRESHOLD` (0.98). Retrain with `training/train_image_checks.py`.
- House ID check (`house_id.py`, first task): the ID stamped at the bottom-left of each photo ("ID: HPSBA-C118430") is read with RapidOCR and compared with the optional request field `houseNo`. If any two readable IDs differ, the response is `QRStatus 0` with "The house IDs do not match." and no other task runs. I/1 and O/0, spaces and case are ignored when comparing; an ID that cannot be read is skipped.
- Inspector (`models/yolo26n_cls_best.pt`, `models/yolo11n_cls_best.pt`; v6; the earlier v4 pair is in `models/v4_backup/`. `models/yolo26s_cls_best.pt` is a tested alternative to YOLO26n, not in use): trained only on reference plate photos (the property photo of each pair was removed from the training data), without the classes that describe the property photo (property image not proper, plate not visible, long distance, horizontal, house entrance, ID mismatch; other checks handle those), with mislabelled damaged/gap examples removed and the damaged and gap classes oversampled. On held-out plate photos it finds damaged plates 4/7 (v3: 0/7) and nails not proper 51/74 (v3: 26/74); good plates 298/300 (v3: 299/300). Gap between plate and wall (9 examples in all the data) and plate missing (the plate looks normal in these photos) are not yet recognised. Train with `QR_TRAIN_TAG=v4 QR_TRAIN_DATA=training/data/prepared_v4 QR_TRAIN_DEVICE=0 python training/train_rules.py`. The v3 weights are kept in `models/v3_backup/`; copy them back to `models/` to revert.
- Background check only for clear, close plates: when the plate is found in the property image but is blurry, or narrower than 25% of the photo width (taken from a distance, `QR_CLEAR_PLATE_MIN_WIDTH_FRACTION`), its surrounding background is not compared; finding the plate is enough and the inspector rules run next. A clear, close plate must also match the reference background.
- Plate ID check (same first task): the QR plate in the reference photo carries its own ID — the QR code payload, or, if the code cannot be decoded, the ID printed under it (read with OCR). If it differs from the ID stamped at the bottom-left of that photo, the response is `QRStatus 0` with "The house ID does not match the ID on the QR code plate." The IDs are compared by number only; a plate ID that cannot be read is skipped.
- Speed: per pair, the house ID OCR, the orientation check and the matcher run in parallel (results are applied in the same order). Models load at startup (`QR_SKIP_WARMUP=1` skips this). When template matching misses, the matcher uses the fast plate detector first and falls back to Grounding DINO only when the detector is not confident (`QR_MATCHER_DETECTOR=auto`, the default; `dino` restores the DINO-only behaviour). On 374 labelled pairs this gave the same decision as DINO-only for 369 and cut the median response time from about 3.3 s to 2.1 s on CPU.

## Checking houses from the house details API

The web page (http://localhost:8000/) no longer takes uploads. Pick a ULB
(the dropdown is loaded from `AllULBListForWeightCollection`; the ULB's `appid`
is sent as the `AppId` header), a From and To date, and press **Fetch & check**: the server calls the house details API, runs every
house's `QRCodeImage` (reference plate) and `HouseImage` (property photo)
through the same checks as `POST /api/inspect` (with `ReferanceId` as the
house number), and the page shows each house as soon as it is checked:
house number, house ID, Accepted / Rejected / Manual review, and the remark.
Results are only shown, not written back.

Houses are fetched and checked one page at a time, 10 per page. **First**, **Previous**,
**Next**, **Last** and the page number box below the list open another page. A page
that was fully checked is remembered until the next **Fetch & check**.

**Search house ID** finds a house on any page of the chosen ULB and dates and checks only that
house. Type `HPSBA-I872805`, `I872805` or `872805` (which also matches the House ID); separate
several with commas. The house API ignores `SearchString`, so the server reads its pages itself:
about 8 seconds per 100 houses read, and it stops as soon as a full house number is found.

Endpoints: `GET /api/ulbs` (ULB list) and `GET /api/houses/check?appId=3098&fromDate=YYYY-MM-DD&toDate=YYYY-MM-DD&page=1&pageSize=10` (one JSON line per house; the first line has `totalRecords` and `totalPages`). `GET /api/houses/search?ids=HPSBA-I872805&appId=...&fromDate=...&toDate=...` checks only the houses with these IDs.
The house API takes everything as request headers: `AppId`, `UserId`, `FromDate`, `ToDate`, `SearchString`, `PageNumber`, `PageSize`.

Settings (environment variables, see `house_source.py`):

| Variable | Default |
|---|---|
| `HOUSE_SOURCE_URL` | `https://weight.ictsbm.com/api/Get/GetHouseDetailsByDate` |
| `HOUSE_SOURCE_APP_ID` | `3098` (used only when no ULB is chosen) |
| `ULB_LIST_URL` | `https://weight.ictsbm.com/api/Get/AllULBListForWeightCollection` |
| `HOUSE_SOURCE_USER_ID` | `-1` (all users) |
| `HOUSE_SOURCE_HEADERS` | none; JSON of extra headers |
| `HOUSE_SOURCE_TIMEOUT` | `600` seconds (the house API can take minutes) |
| `HOUSE_SOURCE_DATE_FORMAT` | `%Y-%m-%d` |
| `HOUSE_PAGE_SIZE` | `10` (houses per page) |
| `HOUSE_SEARCH_WORKERS` | `4` (house API pages read at the same time by a search) |
| `HOUSE_BATCH_SIZE` | `100` (houses checked per batch; the page shows each batch's time) |

```bash
HOUSE_SOURCE_APP_ID=3098 .venv/bin/uvicorn api:app --host 0.0.0.0 --port 8000
```
