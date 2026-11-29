#!/usr/bin/env python3
"""
Dataset preparation: raw AniList JSON -> frozen, model-ready table.

This module owns the "Assess -> Clean -> Explore -> Prepare" half of the
pipeline. Every cleaning decision is explicit and logged to
`reports/cleaning_log.md`, because the lecture's whole point is that the
*choice* is the human contribution and the *implementation* is the cheap part.

The most important design decision here is that the feature builder is a
`fit`/`transform` object rather than a function. Vocabularies (which tags and
studios get their own column) and imputation medians are learned from the
TRAINING rows only. Choosing the top-60 tags using the whole dataset would leak
test-set information into the feature space -- a subtle leak that inflates
scores without any obvious symptom.

Usage:
    python3 src/dataset.py            # writes data/modeling.csv + cleaning log
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
CURRENT_YEAR = 2026
TRAIN_CUTOFF = 2020          # temporal split boundary

# ---------------------------------------------------------------- cleaning
# AniList API format -> our category labels. Kept explicit (not inferred) so
# the mapping is auditable.
FORMATS = ["TV", "OVA", "MOVIE", "SPECIAL", "ONA", "TV_SHORT", "MUSIC"]
SEASONS = ["WINTER", "SPRING", "SUMMER", "FALL"]


def _get(d: dict, k: str):
    v = d.get(k)
    return v if v is not None else None


def flatten(m: dict) -> dict:
    """Raw GraphQL media object -> flat record. Mirrors analyze_anilist.py."""
    start = m.get("startDate") or {}
    studios = [n["name"] for n in (m.get("studios") or {}).get("nodes", [])]
    tags = m.get("tags") or []
    title = m.get("title") or {}
    desc = m.get("description") or ""
    year = m.get("seasonYear") or start.get("year")
    eps = m.get("episodes")
    dur = m.get("duration")
    return {
        "id": m.get("id"),
        # Kept for reporting and manual inspection only -- never a feature.
        "title": title.get("romaji") or title.get("english"),
        "format": m.get("format"),
        "source": m.get("source"),
        "season": m.get("season"),
        "season_year": m.get("seasonYear"),
        "start_year": start.get("year"),
        "start_month": start.get("month"),
        "episodes": eps,
        "duration_min": dur,
        "country": m.get("countryOfOrigin"),
        "is_adult": bool(m.get("isAdult")),
        "average_score": m.get("averageScore"),
        "popularity": m.get("popularity"),
        "favourites": m.get("favourites"),
        "n_genres": len(m.get("genres") or []),
        "genres": list(m.get("genres") or []),
        "n_tags": len(tags),
        "tags": [t["name"] for t in tags],
        "n_studios": len(studios),
        "main_studio": studios[0] if studios else None,
        "synopsis": desc,
        "synopsis_len": len(desc),
        "minutes_total": (eps or 0) * (dur or 0) or None,
        # targets
        "log_popularity": math.log1p(m["popularity"]) if m.get("popularity") is not None else None,
        "acclaimed": (1 if m["averageScore"] >= 75 else 0) if m.get("averageScore") is not None else None,
    }


def clean(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Apply and document the cleaning decisions. Returns (rows, log lines)."""
    log: list[str] = []
    n0 = len(rows)

    # -- decision 1: drop rows with no release year (cannot be split temporally)
    rows = [r for r in rows if r["season_year"]]
    log.append(f"- Dropped {n0 - len(rows):,} rows with no `season_year` "
               f"({100 * (n0 - len(rows)) / n0:.2f}%): they cannot be assigned "
               f"to a temporal fold.")

    # -- decision 2: favourites is a leakage channel, removed at the source.
    #    It correlates rho=+0.947 with popularity; it is also observed AFTER
    #    release, so it is not a legitimate pre-release feature either.
    log.append("- `favourites` is **excluded from the feature set**: it is "
               "another contemporaneous audience-response count rather than "
               "a work attribute. This does not make other features pre-release.")

    # -- decision 3: `average_score` is a target, never a feature for RQ1.
    log.append("- `average_score` is used only as the RQ2 target, never as a "
               "feature when predicting `popularity`.")

    # -- decision 4: identifiers dropped.
    log.append("- `id` and all title strings are excluded: identifiers, not "
               "features.")

    # -- decision 5: adult content flagged, not silently dropped.
    n_adult = sum(1 for r in rows if r["is_adult"])
    log.append(f"- `is_adult` ({n_adult:,} rows, "
               f"{100 * n_adult / len(rows):.1f}%) is **kept as a feature** "
               f"rather than filtered, and a sensitivity check is reported. "
               f"Filtering it would be a content-policy choice, not a data fix.")
    return rows, log


# ---------------------------------------------------------------- features
class FeatureBuilder:
    """Leak-free feature construction.

    `fit` must be called on TRAINING rows only; `transform` is then safe to
    apply to validation and test rows, because every vocabulary and every
    imputation constant is frozen at fit time.
    """

    NUMERIC = ["episodes", "duration_min", "season_year", "start_month",
               "n_genres", "n_tags", "synopsis_len", "n_studios",
               "minutes_total", "log_episodes"]

    def __init__(self, top_studios=30, top_genres=25, top_tags=60):
        self.top_studios = top_studios
        self.top_genres = top_genres
        self.top_tags = top_tags
        self.studios: list[str] = []
        self.genres: list[str] = []
        self.tags: list[str] = []
        self.sources: list[str] = []
        self.countries: list[str] = []
        self.medians: dict[str, float] = {}
        self.names: list[str] = []

    # ---- fit -------------------------------------------------------------
    def fit(self, rows: list[dict]) -> "FeatureBuilder":
        self.studios = [s for s, _ in
                        Counter(r["main_studio"] for r in rows
                                if r["main_studio"]).most_common(self.top_studios)]
        self.sources = [s for s, _ in
                        Counter(r["source"] for r in rows
                                if r["source"]).most_common(12)]
        self.countries = [c for c, _ in
                          Counter(r["country"] for r in rows
                                  if r["country"]).most_common(6)]
        gc, tc = Counter(), Counter()
        for r in rows:
            gc.update(r["genres"])
            tc.update(r["tags"])
        self.genres = [g for g, _ in gc.most_common(self.top_genres)]
        self.tags = [t for t, _ in tc.most_common(self.top_tags)]

        # imputation constants from TRAIN only
        for k in self.NUMERIC:
            vals = [self._num(r, k) for r in rows]
            vals = [v for v in vals if v is not None]
            self.medians[k] = st.median(vals) if vals else 0.0
        # missing-indicator rates, also from train
        self.names = self._names()
        return self

    @staticmethod
    def _num(r: dict, k: str):
        if k == "log_episodes":
            v = r.get("episodes")
            return math.log1p(v) if v else None
        v = r.get(k)
        return None if v is None else float(v)

    # ---- column layout ---------------------------------------------------
    def _names(self) -> list[str]:
        names = [f"num_{k}" for k in self.NUMERIC]
        names += [f"miss_{k}" for k in self.NUMERIC]
        names += [f"fmt_{f}" for f in FORMATS]
        names += [f"season_{s}" for s in SEASONS]
        names += [f"src_{s}" for s in self.sources] + ["src_unknown"]
        names += [f"ctry_{c}" for c in self.countries] + ["ctry_other"]
        names += [f"studio_{s}" for s in self.studios] + ["studio_other"]
        names += [f"genre_{g}" for g in self.genres]
        names += [f"tag_{t}" for t in self.tags]
        names += ["is_adult", "has_synopsis", "n_tags_frac"]
        return names

    @property
    def n_features(self) -> int:
        return len(self.names)

    # ---- transform -------------------------------------------------------
    def transform(self, rows: list[dict]) -> list[list[float]]:
        out = []
        for r in rows:
            x: list[float] = []
            for k in self.NUMERIC:
                v = self._num(r, k)
                x.append(self.medians[k] if v is None else v)
            for k in self.NUMERIC:
                x.append(1.0 if self._num(r, k) is None else 0.0)
            for f in FORMATS:
                x.append(1.0 if r["format"] == f else 0.0)
            for s in SEASONS:
                x.append(1.0 if r["season"] == s else 0.0)
            for s in self.sources:
                x.append(1.0 if r["source"] == s else 0.0)
            x.append(1.0 if r["source"] not in self.sources else 0.0)
            for c in self.countries:
                x.append(1.0 if r["country"] == c else 0.0)
            x.append(1.0 if r["country"] not in self.countries else 0.0)
            for s in self.studios:
                x.append(1.0 if r["main_studio"] == s else 0.0)
            x.append(1.0 if r["main_studio"] not in self.studios else 0.0)
            gs = set(r["genres"])
            x.extend(1.0 if g in gs else 0.0 for g in self.genres)
            ts = set(r["tags"])
            x.extend(1.0 if t in ts else 0.0 for t in self.tags)
            x.append(1.0 if r["is_adult"] else 0.0)
            x.append(1.0 if r["synopsis_len"] > 0 else 0.0)
            # controlled tag count: tags are the strongest raw correlate but
            # are also community-generated (see report's reverse-causality note)
            x.append(math.log1p(r["n_tags"]) if r["n_tags"] else 0.0)
            out.append(x)
        return out

    def fit_transform(self, rows):
        return self.fit(rows).transform(rows)


# ---------------------------------------------------------------- io
def load_raw() -> list[dict]:
    raw = json.loads((DATA / "raw_anime.json").read_text())
    return [flatten(m) for m in raw]


def load_csv() -> list[dict]:
    """Read the committed snapshot explicitly; tag names are limited to 12.

    Original n_tags is retained. This is not a lossless raw-JSON substitute.
    Targets and season_year cleaning are unchanged.
    """
    integer = ["id", "season_year", "start_year", "start_month", "episodes",
               "duration_min", "average_score", "popularity", "favourites",
               "n_genres", "n_tags", "n_studios", "synopsis_len", "minutes_total"]
    rows = []
    with (DATA / "anime.csv").open(encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            r = {k: (v or None) for k, v in raw.items()}
            for k in integer:
                r[k] = int(r[k]) if r[k] is not None else None
            r["title"] = r["title_romaji"] or r["title_english"]
            r["is_adult"] = r["is_adult"] == "True"
            r["genres"] = raw["genres"].split("|") if raw["genres"] else []
            r["tags"] = raw["tag_names"].split("|") if raw["tag_names"] else []
            r["synopsis"] = raw["synopsis"]
            r["log_popularity"] = (math.log1p(r["popularity"])
                                   if r["popularity"] is not None else None)
            r["acclaimed"] = (int(r["average_score"] >= 75)
                              if r["average_score"] is not None else None)
            rows.append(r)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    cols = ["id", "format", "source", "season", "season_year", "start_month",
            "episodes", "duration_min", "country", "is_adult", "average_score",
            "popularity", "log_popularity", "acclaimed", "favourites",
            "n_genres", "n_tags", "n_studios", "main_studio", "synopsis_len",
            "minutes_total"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    rows = load_raw()
    rows, log = clean(rows)

    train = [r for r in rows if r["season_year"] < TRAIN_CUTOFF]
    test = [r for r in rows if r["season_year"] >= TRAIN_CUTOFF]

    fb = FeatureBuilder().fit(train)

    lines = ["# Cleaning Log and Frozen Dataset\n",
             f"Source: `data/raw_anime.json` -> `data/modeling.csv`\n",
             f"- Total rows after cleaning: **{len(rows):,}**",
             f"- Temporal split at {TRAIN_CUTOFF}: train **{len(train):,}**, "
             f"test **{len(test):,}**",
             f"- Feature matrix: **{fb.n_features}** columns\n",
             "\n## Cleaning decisions\n"]
    lines += log
    lines += ["\n## Feature vocabulary (fitted on TRAIN ONLY)\n",
              f"- Studios one-hot: {len(fb.studios)} (+ `studio_other`)",
              f"- Genres multi-hot: {len(fb.genres)}",
              f"- Tags multi-hot: {len(fb.tags)}",
              f"- Sources one-hot: {len(fb.sources)} (+ `src_unknown`)",
              f"- Countries one-hot: {len(fb.countries)} (+ `ctry_other`)",
              f"- Numeric (median-imputed, plus a missing indicator each): "
              f"{len(fb.NUMERIC)}",
              "\n**Fitted on train only.** Vocabularies and imputation "
              "medians come from the pre-2020 rows. Selecting the top-60 tags "
              "using the whole corpus would leak test information into the "
              "feature space — a leak with no visible symptom.",
              "\n## Train-set medians used for imputation\n",
              "| Column | Median |", "|---|---:|"]
    for k, v in fb.medians.items():
        lines.append(f"| `{k}` | {v:,.2f} |")

    write_csv(rows, DATA / "modeling.csv")
    (REPORTS / "cleaning_log.md").write_text("\n".join(lines) + "\n")
    print(f"rows={len(rows):,} train={len(train):,} test={len(test):,} "
          f"features={fb.n_features}")
    print("wrote data/modeling.csv, reports/cleaning_log.md")


if __name__ == "__main__":
    main()
