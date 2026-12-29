"""Fetches house records (with both photos) from the ICTSBM house details API.

Each record looks like:
  {"userId": 5, "houseId": 7044, "ReferanceId": "HPSBA-G8044",
   "QRCodeImage": "data:image/jpeg;base64,...",   # reference QR plate photo
   "HouseImage":  "data:image/jpeg;base64,...",   # property photo
   "QRStatus": null, "Remark": null, "qrEmpName": "...", "modified": "..."}

The API is a GET whose parameters are all request headers:
  AppId: 3098, UserId: -1, FromDate: 2025-06-01, ToDate: 2026-11-23, SearchString: "",
  PageNumber: 1, PageSize: 10
It answers one page: {"Data": [records], "TotalRecords": 100, "TotalPages": 10, ...}

Settings (environment variables):
  HOUSE_SOURCE_URL          API address (default: GetHouseDetailsByDate below)
  HOUSE_SOURCE_APP_ID       AppId header used when no ULB is chosen (default 3098 = IT Department)
  ULB_LIST_URL              list of ULBs [{"ulb": name, "appid": id}] for the page's ULB dropdown
  HOUSE_SOURCE_USER_ID      UserId header (default -1 = all users)
  HOUSE_SOURCE_HEADERS      JSON object of any further headers, e.g. '{"SearchString": "..."}'
  HOUSE_SOURCE_DATE_FORMAT  strftime format of FromDate/ToDate (default "%Y-%m-%d")
  HOUSE_SOURCE_TIMEOUT      seconds to wait for the API (default 600)
"""

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date

SOURCE_URL = os.getenv("HOUSE_SOURCE_URL", "https://weight.ictsbm.com/api/Get/GetHouseDetailsByDate")
APP_ID = os.getenv("HOUSE_SOURCE_APP_ID", "3098")
ULB_LIST_URL = os.getenv("ULB_LIST_URL", "https://weight.ictsbm.com/api/Get/AllULBListForWeightCollection")
ULB_CACHE_SECONDS = 600
_ulb_cache: tuple[float, list[dict]] | None = None
USER_ID = os.getenv("HOUSE_SOURCE_USER_ID", "-1")
DATE_FORMAT = os.getenv("HOUSE_SOURCE_DATE_FORMAT", "%Y-%m-%d")
TIMEOUT = float(os.getenv("HOUSE_SOURCE_TIMEOUT", "600"))


class SourceError(Exception):
    """The house API could not be reached or returned something unusable."""


def _headers() -> dict:
    raw = os.getenv("HOUSE_SOURCE_HEADERS", "").strip()
    if not raw:
        return {}
    try:
        headers = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SourceError(f"HOUSE_SOURCE_HEADERS is not valid JSON: {exc}") from None
    return {str(k): str(v) for k, v in headers.items()}


def _records(payload) -> list[dict]:
    """The list of house records, whether the API returns a list or wraps it in an object."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        if "houseId" in payload or "HouseImage" in payload:
            return [payload]
        for value in payload.values():
            if isinstance(value, list) and all(isinstance(r, dict) for r in value):
                return value
        if "error" in payload or "message" in payload:
            raise SourceError(str(payload.get("error") or payload.get("message")))
    raise SourceError("The house API returned data in an unexpected format.")


def fetch_ulbs() -> list[dict]:
    """ULBs (urban local bodies) as [{"name", "appId"}], sorted by name; cached for 10 minutes."""
    global _ulb_cache
    if _ulb_cache and time.monotonic() - _ulb_cache[0] < ULB_CACHE_SECONDS:
        return _ulb_cache[1]
    request = urllib.request.Request(ULB_LIST_URL, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed, configured URL
            payload = json.loads(response.read())
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise SourceError(f"Could not load the ULB list: {exc}") from None
    ulbs = sorted(
        ({"name": str(r["ulb"]).strip(), "appId": int(r["appid"])} for r in _records(payload) if r.get("ulb") and r.get("appid")),
        key=lambda u: u["name"].lower(),
    )
    _ulb_cache = (time.monotonic(), ulbs)
    return ulbs


def _page(payload, page: int, page_size: int) -> dict:
    """One page of records with the totals: {"records", "page", "pageSize", "totalRecords", "totalPages"}."""
    records = _records(payload)
    if isinstance(payload, dict) and isinstance(payload.get("TotalRecords"), int):
        total = payload["TotalRecords"]
    else:  # an API without paging sends every record at once
        total = len(records)
        records = records[(page - 1) * page_size:page * page_size]
    return {"records": records, "page": page, "pageSize": page_size,
            "totalRecords": total, "totalPages": -(-total // page_size)}


def fetch_houses(from_day: date, to_day: date, search: str = "", app_id: int | str | None = None,
                 page: int = 1, page_size: int = 10) -> dict:
    """One page of the houses between two days (see _page)."""
    headers = {
        "Accept": "application/json",
        "AppId": str(app_id or APP_ID),
        "UserId": USER_ID,
        "FromDate": from_day.strftime(DATE_FORMAT),
        "ToDate": to_day.strftime(DATE_FORMAT),
        "SearchString": search,
        **_headers(),
        "PageNumber": str(page),
        "PageSize": str(page_size),
    }
    request = urllib.request.Request(SOURCE_URL, headers=headers)
    range_text = f"{headers['FromDate']} to {headers['ToDate']}"
    for attempt in (1, 2):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 - fixed, configured URL
                body = response.read()
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            raise SourceError(f"House API returned HTTP {exc.code}: {detail}") from None
        except (http.client.RemoteDisconnected, ConnectionResetError, http.client.IncompleteRead) as exc:
            # The house API's server drops the connection when its query runs too long.
            waited = round(time.monotonic() - started)
            if attempt == 2:
                raise SourceError(
                    f"The house API closed the connection without sending data after {waited} s "
                    f"(tried twice, {range_text}). Its database is probably too slow for this "
                    f"date range: try a shorter range or try again later. ({type(exc).__name__})"
                ) from None
        except TimeoutError:
            raise SourceError(f"The house API did not answer within {int(TIMEOUT)} s ({range_text}).") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise SourceError(f"Could not reach the house API: {exc}") from None
    try:
        return _page(json.loads(body), page, page_size)
    except json.JSONDecodeError:
        raise SourceError("The house API did not return JSON.") from None


# ---------------------------------------------------------------------------
# Finding houses by ID. The house API ignores SearchString (December 2026), so
# its pages are read here until every house is found.

SEARCH_PAGE_SIZE = 10
SEARCH_WORKERS = int(os.getenv("HOUSE_SEARCH_WORKERS", "4"))  # pages read at the same time
MAX_SEARCH_IDS = 20
_ID_RE = re.compile(r"([A-Z]{2}SBA)?[\s-]*([A-Z]?)-?(\d+)")
# Where each house was last seen, so the next search in the same dates reads that page first.
_seen_pages: OrderedDict[tuple, dict[int, list[tuple]]] = OrderedDict()


def parse_house_ids(text: str) -> list[tuple[bool, str, str]]:
    """The IDs in a search text as (is a house number, letter, digits).
    "HPSBA-I872805" and "I872805" are house numbers; "872805" may also be a House ID."""
    text = text.upper()
    if not text.strip() or _ID_RE.sub("", text).strip(" ,;\t\r\n"):
        raise ValueError("Enter a house ID, for example HPSBA-I872805.")
    ids = list(dict.fromkeys((bool(prefix or letter), letter, digits) for prefix, letter, digits in _ID_RE.findall(text)))
    if len(ids) > MAX_SEARCH_IDS:
        raise ValueError(f"Search for up to {MAX_SEARCH_IDS} house IDs at a time.")
    return ids


def _key(record: dict) -> tuple[str, str, str]:
    """(letter, digits, House ID) of a record."""
    match = _ID_RE.fullmatch(str(record.get("ReferanceId") or "").strip().upper())
    return (match[2], match[3], str(record.get("houseId"))) if match else ("", "", str(record.get("houseId")))


def _is_house(wanted: tuple[bool, str, str], key: tuple[str, str, str]) -> bool:
    exact, letter, digits = wanted
    return (letter, digits) == key[:2] if exact else digits in key[1:]


def search_houses(ids: list[tuple[bool, str, str]], from_day: date, to_day: date, app_id: int | str | None = None):
    """Yields {"searched", "total"} while reading the pages, then {"records", "missing"} once.
    Every record found has its page number in "page"."""
    def read(page):
        return fetch_houses(from_day, to_day, "", app_id, page, SEARCH_PAGE_SIZE)

    where = (str(app_id or APP_ID), from_day, to_day)
    seen = _seen_pages.setdefault(where, {})
    _seen_pages.move_to_end(where)
    while len(_seen_pages) > 20:
        _seen_pages.popitem(last=False)

    likely = [page for page, keys in list(seen.items()) if any(_is_house(i, k) for i in ids for k in keys)]
    found: dict[str, dict] = {}
    left = set(ids)
    searched = 0
    pool = ThreadPoolExecutor(SEARCH_WORKERS)
    try:
        pending = {pool.submit(read, page) for page in (likely or [1])[:SEARCH_WORKERS]}
        started = set(likely[:SEARCH_WORKERS] or [1])
        queue = None
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result = future.result()
                keys = [_key(record) for record in result["records"]]
                seen[result["page"]] = keys
                searched += len(keys)
                for record, key in zip(result["records"], keys):
                    hits = {i for i in ids if _is_house(i, key)}
                    if hits:
                        left -= hits
                        found[key[2]] = {**record, "page": result["page"]}
                if queue is None:
                    queue = iter([p for p in range(1, result["totalPages"] + 1) if p not in started])
                yield {"searched": searched, "total": result["totalRecords"]}
            # Bare numbers can belong to several houses, so for them every page is read.
            if not left and all(exact for exact, _, _ in ids):
                break
            while len(pending) < SEARCH_WORKERS and (page := next(queue, None)) is not None:
                pending.add(pool.submit(read, page))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    missing = [("HPSBA-" if exact else "") + letter + digits for exact, letter, digits in ids if (exact, letter, digits) in left]
    yield {"records": sorted(found.values(), key=lambda r: r["page"]), "missing": missing}
