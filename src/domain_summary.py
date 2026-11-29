"""Small descriptive analysis of reach and reception; no model fitting."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import dataset as D

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows, _ = D.clean(D.load_csv())
    rated = [r for r in rows if r["average_score"] is not None]
    rho = float(spearmanr([r["popularity"] for r in rated],
                          [r["average_score"] for r in rated]).statistic)

    def summary(label, group):
        scored = [r for r in group if r["average_score"] is not None]
        return dict(group=label, n=len(group), n_rated=len(scored),
                    median_popularity=float(np.median([r["popularity"] for r in group])),
                    median_score=float(np.median([r["average_score"] for r in scored])),
                    high_score_rate=float(np.mean([r["acclaimed"] for r in scored])))

    formats = [summary(f, [r for r in rows if r["format"] == f]) for f in D.FORMATS]
    genres = sorted({g for r in rows for g in r["genres"]})
    by_genre = [summary(g, [r for r in rows if g in r["genres"]]) for g in genres]
    result = dict(n=len(rows), n_rated=len(rated), spearman=rho,
                  formats=formats, genres=by_genre,
                  status=dict(Counter(r["status"] for r in rows)),
                  adult=sum(r["is_adult"] for r in rows),
                  truncated_tags=sum(r["n_tags"] > len(r["tags"]) for r in rows))
    (ROOT / "reports/domain_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Reach and reception: descriptive evidence", "",
             f"Committed CSV; original cleaning and score >=75 label. N={len(rows):,}; rated N={len(rated):,}.",
             f"Spearman popularity vs user score on rated titles: {rho:.4f}.", "",
             "Popularity medians use every title in a group; scores and high-score rates use rated titles only.",
             "Genres overlap. These are unadjusted snapshot associations, not causal effects or a ranking of artistic quality."]
    for name, data in [("Formats", formats), ("Genres", by_genre)]:
        lines += ["", f"## {name}", "", "| Group | N | Rated N | Median popularity | Median score | Score >=75 |",
                  "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['group']} | {r['n']} | {r['n_rated']} | {r['median_popularity']:,.0f} | "
                  f"{r['median_score']:.1f} | {r['high_score_rate']:.1%} |" for r in data]
    (ROOT / "reports/domain_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hexbin(np.log1p([r["popularity"] for r in rated]),
              [r["average_score"] for r in rated], gridsize=45, mincnt=1, cmap="Blues")
    ax.axhline(75, color="#d55e00", linestyle="--", linewidth=1, label="High-score threshold: 75")
    ax.set(xlabel="log(1 + AniList popularity)", ylabel="Average user score")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "final/figures/fig_reach_reception.png", dpi=200)
    plt.close(fig)
    print(f"n={len(rows)}, rated={len(rated)}, Spearman={rho:.4f}")


if __name__ == "__main__":
    main()
