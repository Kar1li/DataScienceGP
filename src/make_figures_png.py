#!/usr/bin/env python3
"""
Render the figures used in the slide deck as PNG.

PowerPoint cannot embed SVG, so the deck needs raster figures even though the
report uses the dependency-free SVG versions from src/charts.py. matplotlib is
used here because it is available in the virtualenv.

Reads reports/figure_data.json (written by run_experiments.py), so this is fast
and never retrains a model.

Run with the virtualenv interpreter:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python src/make_figures_png.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib                 # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PNG = ROOT / "slides" / "img"
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "text.color": "#222222",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 12,
})


def fig_leakage(d):
    x = ["Train-mean\npredictor", "Metadata\nonly", "+ log1p(\nfavourites)"]
    y = [d["mean"], d["metadata"], d["with_favourites"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bars = ax.bar(x, y, color=["#999999", CB[0], CB[1]], width=0.62)
    for b, v in zip(bars, y):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", fontsize=13, fontweight="bold")
    ax.set_ylabel("Test R²")
    ax.set_ylim(0, 1.05)
    ax.set_title("One post-release column adds +0.16 R² — pure leakage",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PNG / "leakage.png", dpi=170)
    plt.close(fig)


def fig_rq1_pred(d):
    y, p = np.array(d["y_test"]), np.array(d["pred"])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.scatter(y, p, s=7, alpha=0.35, color=CB[0], edgecolors="none")
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "--", color="#555555",
            lw=1.6, label="perfect prediction")
    ax.set_xlabel("actual log1p(popularity)")
    ax.set_ylabel("predicted log1p(popularity)")
    ax.set_title(f"RQ1 — test period 2020+   (R² = {d['r2']:.3f})",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(PNG / "rq1_pred.png", dpi=170)
    plt.close(fig)


def fig_importance(rows, title, xlabel, color, fname, top=10):
    rows = rows[:top][::-1]
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.barh(names, vals, color=color, alpha=0.9)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=13, fontweight="bold")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:+.3f}", va="center", fontsize=10)
    ax.margins(x=0.20)
    fig.tight_layout()
    fig.savefig(PNG / fname, dpi=170)
    plt.close(fig)


def fig_pr(d):
    rec, prec = np.array(d["recall_curve"]), np.array(d["precision_curve"])
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot(rec, prec, color=CB[0], lw=2.4,
            label=f"model (PR-AUC = {d['pr_auc']:.3f})")
    ax.axhline(d["baseline_pr"], ls="--", color="#777777", lw=1.6,
               label=f"no-skill = {d['baseline_pr']:.3f}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("RQ2 — precision-recall on the test period",
                 fontsize=13, fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PNG / "rq2_pr.png", dpi=170)
    plt.close(fig)


def fig_shift(d):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    vals = [100 * d["train_pos"], 100 * d["test_pos"]]
    bars = ax.bar(["train\n(< 2020)", "test\n(≥ 2020)"], vals,
                  color=[CB[0], CB[1]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", fontsize=14, fontweight="bold")
    ax.set_ylabel('% of rated titles that are "acclaimed"')
    ax.set_ylim(0, 25)
    ax.set_title("The label's base rate more than doubles",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PNG / "shift.png", dpi=170)
    plt.close(fig)


def fig_clusters(d):
    x, y, lab = np.array(d["pca_x"]), np.array(d["pca_y"]), np.array(d["labels"])
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    terms = d["terms"]
    for c in sorted(set(lab.tolist())):
        m = lab == c
        ax.scatter(x[m], y[m], s=8, alpha=0.5, color=CB[c % len(CB)],
                   edgecolors="none",
                   label=f"C{c}: " + ", ".join(terms.get(str(c), [])[:2]))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"RQ3 — synopsis clusters in PCA space "
                 f"(NMI vs genre = {d['nmi']:.3f}, null = {d['nmi_null']:.3f})",
                 fontsize=12.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=10, markerscale=1.8)
    fig.tight_layout()
    fig.savefig(PNG / "clusters.png", dpi=170)
    plt.close(fig)


def main():
    PNG.mkdir(parents=True, exist_ok=True)
    d = json.loads((REPORTS / "figure_data.json").read_text())
    fig_leakage(d["leakage"])
    fig_rq1_pred(d["rq1"])
    fig_importance(d["rq1"]["importance"],
                   "RQ1 — permutation importance (drop in test R²)",
                   "drop in test R²", CB[0], "rq1_imp.png")
    fig_importance(d["rq2"]["importance"],
                   "RQ2 — permutation importance (drop in PR-AUC)",
                   "drop in PR-AUC", CB[2], "rq2_imp.png", top=8)
    fig_pr(d["rq2"])
    fig_shift(d["rq2"])
    fig_clusters(d["rq3"])
    print("wrote PNG figures to", PNG)
    for f in sorted(PNG.glob("*.png")):
        print(f"  {f.name:16s} {f.stat().st_size / 1024:6.0f} KB")


if __name__ == "__main__":
    main()
