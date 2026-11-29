#!/usr/bin/env python3
"""
Turn raw AniList JSON into (a) a flat analysis table and (b) a data-quality
report that follows the ELEC3544 L4 four-check protocol:

    1. Structural    -> dimensions, types, memory
    2. Completeness  -> missing values AND sentinel values
    3. Validity      -> duplicates, range violations, cross-field conflicts
    4. Distributional-> shape, skew, outliers, correlations

Stdlib only (no pandas) so it runs anywhere. Writes:
    data/anime.csv
    reports/data_quality_report.md
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
CURRENT_YEAR = 2026

MISSING_TOKENS = {"", "n/a", "na", "none", "null", "unknown", "-"}


# --------------------------------------------------------------------------
# Flattening: nested GraphQL JSON -> one flat row per title
# --------------------------------------------------------------------------
def flatten(m: dict) -> dict:
    start = m.get("startDate") or {}
    studios = [n["name"] for n in (m.get("studios") or {}).get("nodes", [])]
    tags = m.get("tags") or []
    title = m.get("title") or {}
    desc = m.get("description") or ""
    year = m.get("seasonYear") or start.get("year")
    return {
        "id": m.get("id"),
        "id_mal": m.get("idMal"),
        "title_romaji": title.get("romaji"),
        "title_english": title.get("english"),
        "title_native": title.get("native"),
        "format": m.get("format"),
        "status": m.get("status"),
        "season": m.get("season"),
        "season_year": m.get("seasonYear"),
        "start_year": start.get("year"),
        "start_month": start.get("month"),
        "episodes": m.get("episodes"),
        "duration_min": m.get("duration"),
        "source": m.get("source"),
        "country": m.get("countryOfOrigin"),
        "is_adult": m.get("isAdult"),
        "average_score": m.get("averageScore"),
        "mean_score": m.get("meanScore"),
        "popularity": m.get("popularity"),
        "favourites": m.get("favourites"),
        "n_genres": len(m.get("genres") or []),
        "genres": "|".join(m.get("genres") or []),
        "n_tags": len(tags),
        "top_tag": tags[0]["name"] if tags else None,
        "tag_names": "|".join(t["name"] for t in tags[:12]),
        "n_studios": len(studios),
        "main_studio": studios[0] if studios else None,
        "synopsis": desc,
        "synopsis_len": len(desc),
        # engineered features (demonstrates the "Prepare" step)
        "age_years": (CURRENT_YEAR - year) if year else None,
        # NOTE: the raw AniList field is `duration`; the flattened column is
        # named `duration_min`. Reading m["duration_min"] here returns None for
        # every row and makes this column silently 100% null -- caught by the
        # structural check below, which is exactly its job.
        "minutes_total": (m.get("episodes") or 0) * (m.get("duration") or 0)
                         or None,
        "favourites_per_1k_pop": (
            round(1000 * m["favourites"] / m["popularity"], 3)
            if m.get("favourites") and m.get("popularity") else None
        ),
    }


# --------------------------------------------------------------------------
# Stats helpers
# --------------------------------------------------------------------------
def skew(xs: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    m, s = st.mean(xs), st.pstdev(xs)
    return 0.0 if s == 0 else sum(((x - m) / s) ** 3 for x in xs) * n / ((n - 1) * (n - 2))


def quartiles(xs: list[float]) -> tuple[float, float, float]:
    q = st.quantiles(xs, n=4, method="inclusive")
    return q[0], q[1], q[2]


def spearman(xs: list[float], ys: list[float]) -> float:
    """Rank correlation, average ranks for ties."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    return st.correlation(rx, ry) if len(xs) > 2 else float("nan")


def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip().lower() in MISSING_TOKENS:
        return True
    return False


def fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:,.{nd}f}"
    return f"{v:,}"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    raw = json.loads((DATA / "raw_anime.json").read_text())
    rows = [flatten(m) for m in raw]
    cols = list(rows[0].keys())
    n = len(rows)
    L: list[str] = []
    a = L.append

    # ---- write the flat CSV ------------------------------------------------
    with (DATA / "anime.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    a("# Data Quality Report — AniList Anime Corpus\n")
    a(f"Source: AniList GraphQL API (`graphql.anilist.co`), partitioned by "
      f"`seasonYear` 1940–{CURRENT_YEAR}.\n")
    a(f"Generated by `src/analyze_anilist.py` (stdlib only). "
      f"Flat table: `data/anime.csv`.\n")

    # == 1. STRUCTURAL =======================================================
    a("\n## 1. Structural Assessment\n")
    a(f"- Rows (unique titles): **{n:,}**")
    a(f"- Columns (after flattening): **{len(cols)}**")
    type_map = defaultdict(int)
    all_null_cols = []
    for c in cols:
        vals = [r[c] for r in rows if r[c] is not None]
        if not vals:
            type_map["all-null"] += 1
            all_null_cols.append(c)
        elif all(isinstance(v, bool) for v in vals):
            type_map["bool"] += 1
        elif all(isinstance(v, int) for v in vals):
            type_map["int"] += 1
        elif all(isinstance(v, (int, float)) for v in vals):
            type_map["float"] += 1
        else:
            type_map["object/str"] += 1
    a(f"- Inferred types: " + ", ".join(f"`{k}`={v}" for k, v in sorted(type_map.items())))
    if all_null_cols:
        a(f"- Columns that are **100% null**: `"
          + "`, `".join(all_null_cols)
          + "`.")
        # Distinguish the two very different reasons a column can be all-null.
        derived = {"minutes_total", "favourites_per_1k_pop", "age_years",
                   "synopsis_len", "n_tags", "n_genres", "n_studios"}
        bug_suspects = [c for c in all_null_cols if c in derived]
        schema_only = [c for c in all_null_cols if c not in derived]
        if schema_only:
            a(f"  - `{'`, `'.join(schema_only)}` are API schema fields that do "
              f"not apply to this media type. Drop them; do not \"impute\" "
              f"them.")
        if bug_suspects:
            a(f"  - ⚠ `{'`, `'.join(bug_suspects)}` are **derived by our own "
              f"code** and should never be empty. An all-null derived column "
              f"is a *code bug*, not a data property — most likely a name "
              f"mismatch between the raw API field and the flattened column "
              f"name. Investigate before proceeding.")
    a(f"- Raw JSON size: {(DATA / 'raw_anime.json').stat().st_size / 1e6:.1f} MB")
    formats = Counter(r["format"] for r in rows)
    a(f"- `format` levels ({len(formats)}): "
      + ", ".join(f"{k}={v:,}" for k, v in formats.most_common()))

    # == 2. COMPLETENESS =====================================================
    a("\n## 2. Completeness Assessment\n")
    a("| Column | Missing | % | Note |")
    a("|---|---:|---:|---|")
    watch = ["average_score", "mean_score", "popularity", "favourites",
             "synopsis", "episodes", "duration_min", "start_year",
             "season_year", "main_studio", "top_tag", "source",
             "title_english", "id_mal"]
    notes = {
        "average_score": "null when too few users rated the title",
        "synopsis": "no description text — blocks embedding approaches",
        "title_english": "no official English title",
        "main_studio": "no main studio credited",
    }
    for c in watch:
        miss = sum(1 for r in rows if is_missing(r[c]))
        a(f"| `{c}` | {miss:,} | {100 * miss / n:.1f}% | {notes.get(c, '')} |")

    a("\n### Sentinel values (\"missing\" that is not null)\n")
    sentinels = [
        ("`average_score == 0`", sum(1 for r in rows if r["average_score"] == 0)),
        ("`popularity == 0`", sum(1 for r in rows if r["popularity"] == 0)),
        ("`episodes == 0`", sum(1 for r in rows if r["episodes"] == 0)),
        ("`duration_min == 0`", sum(1 for r in rows if r["duration_min"] == 0)),
        ("`favourites == 0`", sum(1 for r in rows if r["favourites"] == 0)),
        ("`synopsis` shorter than 50 chars",
         sum(1 for r in rows if r["synopsis_len"] < 50)),
    ]
    a("| Sentinel pattern | Count |")
    a("|---|---:|")
    for k, v in sentinels:
        a(f"| {k} | {v:,} |")

    # Interpretation is DERIVED from the counts, never hard-coded: a report
    # whose prose can contradict its own table is worse than no report.
    n_zero_score = dict(sentinels)["`average_score == 0`"]
    n_zero_fav = dict(sentinels)["`favourites == 0`"]
    n_short = dict(sentinels)["`synopsis` shorter than 50 chars"]
    a("\n**Interpretation (derived from the counts above).**")
    if n_zero_score:
        a(f"- `average_score == 0` appears {n_zero_score:,} times. A 0 here "
          f"means \"not enough ratings yet\", not \"rated badly\" — the same "
          f"trap as the Telco `TotalCharges` blank strings. Treat it as "
          f"missing, or it drags every score-based model downward.")
    else:
        a("- `average_score == 0` never occurs: AniList uses **null**, not 0, "
          "for unrated titles. A sentinel hunt that only looked for `isnull()` "
          "would be sufficient here — but you can only know that *after* "
          "checking, which is the whole point of the check.")
    a(f"- `favourites == 0` in {n_zero_fav:,} rows "
      f"({100 * n_zero_fav / n:.1f}%). Unlike the score, this zero is "
      f"**real**: nobody favourited the title. Recoding it as missing would "
      f"destroy genuine signal. Same character, opposite meaning — the "
      f"distinction comes from domain knowledge, not from the dtype.")
    a(f"- {n_short:,} titles have a synopsis shorter than 50 characters. "
      f"These are structurally present but semantically empty, and they will "
      f"produce degenerate embeddings if fed to a text encoder unfiltered.")

    # == 3. VALIDITY =========================================================
    a("\n## 3. Validity Assessment\n")
    dup_id = n - len({r["id"] for r in rows})
    t = Counter((r["title_romaji"] or "").strip().lower() for r in rows)
    dup_title = sum(v - 1 for v in t.values() if v > 1)
    a(f"- Duplicate `id`: **{dup_id}**")
    a(f"- Duplicate `title_romaji` (case-insensitive): **{dup_title}** "
      f"across {sum(1 for v in t.values() if v > 1)} title groups")
    a("  These are mostly genuine sequels/specials sharing a name "
      "(e.g. multiple *TV* vs *Movie* entries). **Investigate before "
      "dropping** — the de-duplication key must be `id`, never the title.")
    mismatch = [r for r in rows
                if r["start_year"] and r["season_year"]
                and r["start_year"] != r["season_year"]]
    a(f"- Cross-field conflict: `start_year != season_year` in "
      f"**{len(mismatch):,}** rows ({100 * len(mismatch) / n:.1f}%).")
    if mismatch:
        ex = mismatch[0]
        a(f"  Example: id={ex['id']} \"{ex['title_romaji']}\" — "
          f"season_year={ex['season_year']} but start_year={ex['start_year']} "
          f"(premiere announced for one season, aired in the next). "
          f"`season_year` is the better partition key; `start_year` is the "
          f"better modeling feature.")
    bad_ep = [r for r in rows if (r["episodes"] or 0) > 2000]
    max_ep = max((r["episodes"] or 0) for r in rows)
    a(f"- `episodes > 2000`: **{len(bad_ep)}** (maximum observed = {max_ep:,}). "
      f"Long-running series are genuine extremes — do not delete them.")
    bad_dur = [r for r in rows if (r["duration_min"] or 0) > 200]
    max_dur = max((r["duration_min"] or 0) for r in rows)
    a(f"- `duration_min > 200`: **{len(bad_dur)}** (maximum observed = "
      f"{max_dur:,} min). Films are genuine extremes, keep — but note that a "
      f"TV-episode-length feature is meaningless for a film, so `format` must "
      f"interact with `duration_min` in any model.")
    adult = sum(1 for r in rows if r["is_adult"])
    a(f"- `is_adult = true`: **{adult:,}** ({100 * adult / n:.1f}%) — "
      f"a policy decision, not a data error: exclude for a general-audience "
      f"model, keep and flag for a content-classification model.")

    # == 4. DISTRIBUTIONAL ===================================================
    a("\n## 4. Distributional Assessment\n")
    a("| Variable | n | Mean | SD | Min | Q1 | Median | Q3 | Max | Skew |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    numeric = ["average_score", "popularity", "favourites", "episodes",
               "duration_min", "n_genres", "n_tags", "synopsis_len", "age_years"]
    cols_for_corr = {}
    for c in numeric:
        xs = [r[c] for r in rows if isinstance(r[c], (int, float)) and not isinstance(r[c], bool)]
        if len(xs) < 10:
            continue
        q1, q2, q3 = quartiles(xs)
        a(f"| `{c}` | {len(xs):,} | {st.mean(xs):,.1f} | {st.pstdev(xs):,.1f} | "
          f"{min(xs):,.0f} | {q1:,.0f} | {q2:,.0f} | {q3:,.0f} | {max(xs):,.0f} | "
          f"{skew(xs):,.2f} |")
        cols_for_corr[c] = xs
    sk = {c: skew(cols_for_corr[c]) for c in cols_for_corr}
    heavy = sorted([c for c, v in sk.items() if v >= 2.0],
                   key=lambda c: -sk[c])
    mild = sorted([c for c, v in sk.items() if 0.5 <= v < 2.0],
                  key=lambda c: -sk[c])
    a(f"\n**Shape notes (from the skew column above).** Heavily right-skewed "
      f"(skew ≥ 2): "
      + ", ".join(f"`{c}` ({sk[c]:.2f})" for c in heavy)
      + ". Moderately skewed (0.5–2): "
      + ", ".join(f"`{c}` ({sk[c]:.2f})" for c in mild)
      + ". A long tail of obscure titles drives all of them, so log- or "
        "rank-transform these before any distance-based method — the same "
        "point as the L4 scaling discussion. "
      + (f"`average_score` has skew {sk.get('average_score', float('nan')):.2f}, "
         f"i.e. close to symmetric: it is a *mean of many user ratings*, and "
         f"averaging is exactly what removes skew. It needs no transform to "
         f"be usable, though it is bounded in [1, 100] and therefore a poor "
         f"candidate for linear regression in raw space."
         if "average_score" in sk else ""))

    a("\n### Correlations (Spearman rank)\n")
    pairs = [("popularity", "favourites"), ("popularity", "average_score"),
             ("average_score", "favourites"), ("episodes", "popularity"),
             ("age_years", "average_score"), ("synopsis_len", "popularity")]
    a("| Pair | rho | Reading |")
    a("|---|---:|---|")
    rho_by_pair = {}
    for x, y in pairs:
        if x not in cols_for_corr or y not in cols_for_corr:
            continue
        both = [(r[x], r[y]) for r in rows
                if isinstance(r[x], (int, float)) and isinstance(r[y], (int, float))]
        rho = spearman([p[0] for p in both], [p[1] for p in both])
        rho_by_pair[(x, y)] = rho
        read = ("strong" if abs(rho) >= 0.6 else
                "moderate" if abs(rho) >= 0.3 else "weak")
        a(f"| `{x}` ~ `{y}` | {rho:+.3f} | {read} |")

    a("\n### Leakage screen (do this BEFORE modeling)\n")
    leaks = [(x, y, v) for (x, y), v in rho_by_pair.items() if abs(v) >= 0.90]
    if leaks:
        for x, y, v in leaks:
            a(f"- ⚠ `{x}` and `{y}` are near-duplicates (rho = {v:+.3f}). "
              f"**Never** use one as a feature when predicting the other: the "
              f"model would score ~perfectly in cross-validation and fail "
              f"completely in deployment. This is textbook target leakage.")
    a("- `id_mal`, `id` and all title columns are identifiers, not features — "
      "drop them before modeling.")

    rho_pop_score = rho_by_pair.get(("popularity", "average_score"))
    a("\n**Headline finding for modeling.** Reach and reception move together "
      f"but not perfectly: `popularity ~ average_score` has rho = "
      f"{rho_pop_score:+.3f}, so audience size explains about "
      f"{100 * rho_pop_score ** 2:.0f}% of the rank variance in reception and "
      f"leaves ~{100 * (1 - rho_pop_score ** 2):.0f}% unexplained. "
      f"That gap is the modeling opportunity: which metadata, tags and "
      f"synopsis content account for the rest? Deciding whether you predict "
      f"**reach** (popularity) or **reception** (score) is the core project "
      f"choice, and it is a question about the phenomenon, not about the code. "
      f"Note the direction of the arrow too: popularity causally *follows* "
      f"quality only weakly — marketing, franchise size and season timing all "
      f"intervene, which is why interpretability matters more here than "
      f"another 0.5% of R².")

    # == prioritised issues ==================================================
    a("\n## 5. Prioritized Issues\n")
    miss_score = sum(1 for r in rows if is_missing(r["average_score"]))
    a("| # | Issue | Impact | Action |")
    a("|---|---|---|---|")
    a(f"| 1 | `average_score` null in {miss_score:,} rows "
      f"({100 * miss_score / n:.1f}%) | Any score model silently loses these; "
      f"they are systematically the *least-rated* titles, so dropping them "
      f"biases toward popular titles | Either predict `popularity` instead, "
      f"or drop explicitly and report the coverage loss; add an "
      f"`is_rated` flag if you keep them |")
    a("| 2 | Popularity/favourites heavy right skew | Dominates distance and "
      "gradient methods | `log1p` transform; verify with before/after histograms |")
    a("| 3 | Duplicate titles, unique ids | Wrong row-level joins | Key on `id`; "
      "aggregate titles only with an explicit rule |")
    a("| 4 | `season_year` vs `start_year` mismatch | Season-based splits leak | "
      "Use `season_year` for temporal train/test splits |")
    a("| 5 | Missing `synopsis` | Blocks embedding features | Report coverage; "
      "do not impute text — restrict embedding work to the covered subset |")
    a("| 6 | `is_adult` flag | Content-policy, not data error | Decide and "
      "document an inclusion rule |")

    # == EDA starter =========================================================
    a("\n## 6. EDA Starting Threads\n")
    dec = defaultdict(list)
    for r in rows:
        y = r["season_year"]
        if y and r["average_score"]:
            dec[(y // 10) * 10].append(r["average_score"])
    a("**Scores by decade** (mean, n):")
    for d in sorted(dec):
        a(f"- {d}s: {st.mean(dec[d]):.1f} (n={len(dec[d]):,})")
    a("\n**Most common primary tags:**")
    for tag, c in Counter(r["top_tag"] for r in rows if r["top_tag"]).most_common(12):
        a(f"- {tag}: {c:,}")
    a("\n**Most prolific main studios:**")
    for s, c in Counter(r["main_studio"] for r in rows if r["main_studio"]).most_common(10):
        a(f"- {s}: {c:,}")

    (REPORTS / "data_quality_report.md").write_text("\n".join(L) + "\n")
    print(f"rows={n:,} cols={len(cols)} -> data/anime.csv")
    print(f"report -> reports/data_quality_report.md")


if __name__ == "__main__":
    main()
