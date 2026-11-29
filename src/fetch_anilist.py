#!/usr/bin/env python3
"""
Fetch anime + manga metadata from the public AniList GraphQL API.

Why AniList instead of MyAnimeList/Jikan:
  - No API key, no login, no scraping.
  - One GraphQL call returns score, popularity, tags, studios AND synopsis.
  - The `Page` connection caps results at 5000 per query, so we PARTITION BY
    YEAR. This is the single most important implementation detail: a naive
    "give me everything" query silently truncates at 5000 rows.

Rate limiting: AniList currently allows ~30 requests/minute. We pace to
~28/min and honour `Retry-After` on HTTP 429. Results are written after every
year so a long run is resumable and progress is inspectable.

Output: data/raw_anime.json, data/raw_manga.json, data/progress.json
Usage:  python3 src/fetch_anilist.py [anime|manga|both]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://graphql.anilist.co"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
PROGRESS = OUT / "progress.json"
PER_PAGE = 50
FIRST_YEAR, LAST_YEAR = 1940, 2026
MIN_INTERVAL = 2.2          # seconds between requests (~27 req/min)
_last_call = [0.0]

MEDIA_FIELDS = """
  id
  idMal
  title { romaji english native }
  description(asHtml: false)
  format
  status
  season
  seasonYear
  startDate { year month day }
  episodes
  chapters
  volumes
  duration
  source
  countryOfOrigin
  isAdult
  averageScore
  meanScore
  popularity
  favourites
  genres
  tags { name rank }
  studios(isMain: true) { nodes { name } }
"""

QUERY = """
query ($type: MediaType, $year: Int, $page: Int, $perPage: Int) {
  Page(page: $page, perPage: $perPage) {
    pageInfo { total currentPage lastPage hasNextPage }
    media(type: $type, seasonYear: $year, sort: ID) {
      %s
    }
  }
}""" % MEDIA_FIELDS

# FINDING: the anime partition key does NOT work for manga. Manga entries
# have no `season`/`seasonYear` (they are not seasonal), so filtering by
# seasonYear returns zero rows for every year -- silently, with HTTP 200 and
# a valid empty payload. The failure mode is a successful-looking run that
# writes an empty file. Manga must instead be partitioned by start date.
MANGA_QUERY = """
query ($type: MediaType, $from: FuzzyDateInt, $to: FuzzyDateInt,
       $page: Int, $perPage: Int) {
  Page(page: $page, perPage: $perPage) {
    pageInfo { total currentPage lastPage hasNextPage }
    media(type: $type, startDate_greater: $from, startDate_lesser: $to,
          sort: ID) {
      %s
    }
  }
}""" % MEDIA_FIELDS


class PageDepthExceeded(Exception):
    """AniList caps any single query at 5000 entries.

    Requesting page 101 at perPage=50 returns HTTP 400 with
    "Page depth exceeds maximum allowed for API requests (5000 entries)".
    This is NOT a transient error, so it must never be retried -- it has to be
    handled by partitioning the query more finely.
    """


def post(payload: dict) -> dict:
    """POST to AniList, paced, with retry/backoff on 429 and 5xx."""
    body = json.dumps(payload).encode()
    delay = 5.0
    for attempt in range(6):
        # --- pacing ---
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(
            API, data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "ELEC3544-course-project/0.1 (educational use)",
            },
        )
        try:
            _last_call[0] = time.time()
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 400:
                try:
                    detail = e.read().decode()
                except Exception:
                    detail = ""
                if "Page depth" in detail:
                    raise PageDepthExceeded(detail) from None
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After")
                w = float(ra) if ra and ra.isdigit() else delay
                print(f"    HTTP {e.code}; sleeping {w:.0f}s "
                      f"(attempt {attempt + 1}/6)", flush=True)
                time.sleep(w)
                delay = min(delay * 2, 120)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"    network error {e}; sleeping {delay:.0f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError("exhausted retries")


DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def fetch_window(media_type: str, year: int, month: int | None = None
                 ) -> tuple[list[dict], bool]:
    """Fetch one year (month=None) or one month.

    Returns (rows, truncated). `truncated=True` means the query hit AniList's
    5000-entry page-depth cap, so the caller must partition more finely.
    """
    if media_type == "ANIME":
        q = QUERY
        base = {"type": media_type, "year": year}
    else:
        q = MANGA_QUERY
        if month is None:
            frm, to = year * 10000 + 101, year * 10000 + 1231
        else:
            last = DAYS[month - 1]
            if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
                last = 29
            frm, to = year * 10000 + month * 100 + 1, year * 10000 + month * 100 + last
        base = {"type": media_type, "from": frm, "to": to}

    out: list[dict] = []
    page = 1
    while True:
        try:
            data = post({"query": q,
                         "variables": {**base, "page": page, "perPage": PER_PAGE}})
        except PageDepthExceeded:
            return out, True
        pdata = data["data"]["Page"]
        media = pdata["media"]
        if not media:
            break
        out.extend(media)
        if not pdata["pageInfo"]["hasNextPage"]:
            break
        page += 1
    return out, False


def save(rows: list[dict], path: Path) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


def fetch(media_type: str) -> int:
    path = OUT / f"raw_{media_type.lower()}.json"
    rows: list[dict] = json.loads(path.read_text()) if path.exists() else []
    done: set[int] = set()
    if path.exists():
        done = {r.get("seasonYear") for r in rows if r.get("seasonYear")}
        # Only trust resume if we know which years completed.
        done = set(json.loads(PROGRESS.read_text()).get(media_type, [])) \
            if PROGRESS.exists() else done
    seen = {r["id"] for r in rows}
    completed: set[int] = set(done)

    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if year in completed:
            continue
        batch, truncated = fetch_window(media_type, year)
        if truncated:
            print(f"  {media_type} {year}: exceeds the 5000-entry page-depth "
                  f"cap -> splitting into 12 monthly windows", flush=True)
            batch = []
            for month in range(1, 13):
                mbatch, mtrunc = fetch_window(media_type, year, month)
                if mtrunc:
                    raise SystemExit(
                        f"ERROR: {media_type} {year}-{month:02d} still exceeds "
                        f"5000 entries; partition by week or by ID range.")
                batch.extend(mbatch)
        got = 0
        for m in batch:
            if m["id"] not in seen:
                seen.add(m["id"])
                rows.append(m)
                got += 1
        if got:
            print(f"  {media_type} {year}: +{got} (total {len(rows)})", flush=True)
        completed.add(year)
        save(rows, path)
        prog = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}
        prog[media_type] = sorted(completed)
        PROGRESS.write_text(json.dumps(prog))
    print(f"  DONE {media_type}: {len(rows)} unique rows -> {path}", flush=True)
    # Guard against the silent-empty-run failure mode: HTTP 200 with an empty
    # payload looks identical to success unless we assert on the row count.
    if len(rows) == 0:
        raise SystemExit(f"ERROR: {media_type} returned 0 rows -- the "
                         f"partition filter is wrong for this media type.")
    return len(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("anime", "both"):
        fetch("ANIME")
    if which in ("manga", "both"):
        fetch("MANGA")


if __name__ == "__main__":
    main()
