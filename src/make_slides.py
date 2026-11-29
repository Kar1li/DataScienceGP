"""
Build the presentation deck with python-pptx.

Figures are produced separately by src/make_figures_png.py, because matplotlib
and python-pptx cannot be imported into the same interpreter here: the
workspace copy of python-pptx ships a Pillow built for Python 3.14, which
shadows the virtualenv's Pillow for Python 3.12.

Run with the system interpreter:
    PYTHONPATH=/home/kar1li/null/.pptxlibs python3 src/make_slides.py
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SLIDES = ROOT / "slides"
PNG = SLIDES / "img"

NAVY = RGBColor(0x0F, 0x2B, 0x46)
ACCENT = RGBColor(0x00, 0x72, 0xB2)
ORANGE = RGBColor(0xD5, 0x5E, 0x00)
GREEN = RGBColor(0x00, 0x9E, 0x73)
GREY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xEE, 0xF3, 0xF8)

CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


# ------------------------------------------------------------------ pptx
def slide_blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, left, top, width, height):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                  Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    return tf


def heading(slide, text, sub=None):
    tf = textbox(slide, 0.55, 0.32, 12.2, 0.95)
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = NAVY
    bar = slide.shapes.add_shape(1, Inches(0.58), Inches(1.24),
                                 Inches(1.5), Pt(4))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False
    if sub:
        tf2 = textbox(slide, 0.55, 1.36, 12.2, 0.5)
        p2 = tf2.paragraphs[0]
        p2.text = sub
        p2.font.size = Pt(15)
        p2.font.color.rgb = GREY


def bullets(slide, items, left=0.65, top=1.95, width=12.0, height=5.0,
            size=17, space=10):
    tf = textbox(slide, left, top, width, height)
    first = True
    for it in items:
        if isinstance(it, tuple):
            text, level = it
        else:
            text, level = it, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ("• " if level == 0 else "– ") + text
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 3)
        p.font.color.rgb = NAVY if level == 0 else GREY
        p.space_after = Pt(space)
    return tf


def picture_slide(prs, title, img, caption=None, width=8.6, left=2.35):
    s = slide_blank(prs)
    heading(s, title)
    top = 1.75
    s.shapes.add_picture(str(img), Inches(left), Inches(top), width=Inches(width))
    if caption:
        tf = textbox(s, 0.65, 6.85, 12.0, 0.5)
        p = tf.paragraphs[0]
        p.text = caption
        p.font.size = Pt(13)
        p.font.color.rgb = GREY
    return s


def table_slide(prs, title, headers, rows, col_widths=None, size=14,
                sub=None):
    s = slide_blank(prs)
    heading(s, title, sub)
    nrows, ncols = len(rows) + 1, len(headers)
    left, top, width = 0.75, 2.0, 11.8
    height = 0.42 * nrows
    shape = s.shapes.add_table(nrows, ncols, Inches(left), Inches(top),
                               Inches(width), Inches(height))
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(Inches(width) * w / total))
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.text = h
        for p in c.text_frame.paragraphs:
            p.font.size = Pt(size)
            p.font.bold = True
            p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.color.rgb = NAVY
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)
    return s


def build(d):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    r1, r2, r3 = d["rq1"], d["rq2"], d["rq3"]
    ds = d["dataset"]

    # 1 title
    s = slide_blank(prs)
    band = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(2.9))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    band.shadow.inherit = False
    tf = textbox(s, 0.8, 0.75, 11.7, 1.2)
    p = tf.paragraphs[0]
    p.text = "Reach vs. Reception"
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tf2 = textbox(s, 0.8, 1.72, 11.7, 0.8)
    p2 = tf2.paragraphs[0]
    p2.text = "What actually predicts whether an anime succeeds?"
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(0xBF, 0xD7, 0xEA)
    bullets(s, [
        f"{ds['n_total']:,} anime titles · {ds['years'][0]}–{ds['years'][1]} · "
        f"AniList public API",
        f"Temporal hold-out: trained on < 2020, tested on ≥ 2020 "
        f"({ds['n_test']:,} titles)",
        "ELEC3544 Data Science with Foundation Models · Group Project",
    ], top=3.5, size=17, space=12)

    # 2 question
    table_slide(prs, "Three questions, three course techniques",
                ["#", "Question", "Task", "Lecture"],
                [["RQ1", "How predictable is reach — how many users track a title?", "Regression", "L5"],
                 ["RQ2", "Can we predict whether a title will be acclaimed?", "Classification", "L6"],
                 ["RQ3", "Do synopsis embeddings form coherent themes?", "Clustering", "L7"]],
                col_widths=[0.7, 8.0, 2.6, 1.4], size=15)

    # 3 data
    s = slide_blank(prs)
    heading(s, "Data", "One coherent corpus, reproducible rather than a frozen CSV")
    bullets(s, [
        f"{ds['n_total']:,} anime titles, {ds['years'][0]}–{ds['years'][1]}, "
        f"public GraphQL API — no key, no scraping",
        "Targets: popularity (reach) and average_score (reception)",
        f"{ds['n_features']} engineered features: format, studio, episode count, "
        "genres, community tags, synopsis",
        ("Partitioned by year — AniList caps any single query at 5,000 entries", 1),
        ("a naive fetch silently truncates, or fails only sometimes", 1),
    ], top=2.1)

    # 4 quality
    table_slide(prs, "Four-check quality assessment, before any modelling",
                ["Check", "What we found", "Consequence"],
                [["Structural", "a derived column was 100% null", "our bug — wrong raw field name"],
                 ["Completeness", "score null 9.7%, studio null 28.6%", "studio can't be required"],
                 ["Validity", "0 dup IDs, 30 dup titles, 1% year mismatch", "key on id, never title"],
                 ["Distributional", "popularity skew 6.7, favourites 15.2", "log-transform counts"]],
                col_widths=[2.0, 5.2, 4.6], size=14,
                sub="reports/data_quality_report.md")

    # 5 cleaning
    s = slide_blank(prs)
    heading(s, "Cleaning decisions that changed the answer")
    bullets(s, [
        "favourites excluded — ρ = +0.947 with the target AND measured post-release",
        "average_score is a target, never a feature when predicting popularity",
        "Vocabularies and imputation constants fitted on TRAIN rows only",
        ("selecting top-60 tags on the whole corpus leaks test info silently", 1),
        "is_adult (11.7%) kept as a feature, not silently filtered",
        "Synopsis text stripped of source attributions, placeholders, URLs",
        ("\"Source: Anime News Network\" appeared in 8,290 synopses", 1),
    ], top=2.0, size=16)

    # 6 protocol
    table_slide(prs, "Evaluation protocol",
                ["Decision", "Choice", "Why"],
                [["Split", "Temporal: train < 2020, test ≥ 2020",
                  "random splits let the model see the seasons it is graded on"],
                 ["Selection", "Validation window 2017–2019 inside train",
                  "test set touched once per model"],
                 ["Metrics", "R², RMSE + PR-AUC, recall, precision",
                  "accuracy is misleading at an 8% positive rate"],
                 ["Leakage", "Screen before modelling",
                  "one post-release column nearly doubled the score"]],
                col_widths=[1.8, 4.4, 5.6], size=14)

    # 7 leakage
    picture_slide(prs, "The result to remember", PNG / "leakage.png",
                  "No error. No warning. A better score. Only the column's "
                  "provenance reveals the problem.", width=9.2, left=2.05)

    # 8 RQ1
    picture_slide(prs, f"RQ1 — reach is substantially predictable "
                       f"(R² = {r1['r2']:.3f})", PNG / "rq1_pred.png",
                  f"RMSE {r1['rmse']:.3f} · MAE {r1['mae']:.3f} on the log scale. "
                  f"Raw-scale R² only {r1['raw_r2']:.2f}: median error ≈ "
                  f"{r1['raw_median_ae']:,.0f} users.", width=8.2, left=2.6)

    # 9 RQ1 drivers
    picture_slide(prs, "RQ1 — tag count dominates, and that is a problem",
                  PNG / "rq1_imp.png",
                  f"Removing all 62 tag columns drops R² from {r1['r2']:.3f} to "
                  f"{r1['no_tag_r2']:.3f}. Tags are applied AFTER release, so "
                  f"part of that gain is reverse causality.",
                  width=8.6, left=2.35)

    # 10 RQ2
    picture_slide(prs, f"RQ2 — reception is much harder "
                       f"(PR-AUC = {r2['pr_auc']:.3f})", PNG / "rq2_pr.png",
                  f"Against a no-skill baseline of {r2['baseline_pr']:.3f}. "
                  f"Precision {r2['precision']:.2f}, recall {r2['recall']:.2f}, "
                  f"F1 {r2['f1']:.2f}, ROC-AUC {r2['roc_auc']:.3f}.",
                  width=7.6, left=2.85)

    # 11 shift
    picture_slide(prs, "Why RQ2 degrades: the label's base rate drifts",
                  PNG / "shift.png",
                  "Mean score rises every decade (46.6 in the 1940s → 65.3 in "
                  "the 2020s). A fixed threshold on a drifting score is not a "
                  "stable target.", width=6.4, left=3.45)

    # 12 accuracy trap
    table_slide(prs, "Why accuracy is not the headline",
                ["Model", "Validation accuracy", "Validation F1"],
                [["Majority class (always \"not acclaimed\")", "0.853", "0.000"],
                 ["Logistic (balanced)", "0.897", "0.640"],
                 ["GBM (balanced) — selected", "0.899", "0.650"]],
                col_widths=[6.4, 3.0, 2.4], size=15,
                sub="A model that never predicts the positive class still scores 85%")

    # 13 RQ3
    picture_slide(prs, "RQ3 — the clustering does not work",
                  PNG / "clusters.png",
                  f"External validation: NMI against human genre labels = "
                  f"{r3['nmi']:.3f}, against a random-labelling null of "
                  f"{r3['nmi_null']:.3f}.", width=8.4, left=2.45)

    # 14 the trap
    s = slide_blank(prs)
    heading(s, "A methodological trap we walked into")
    bullets(s, [
        ("Our first coherence check reported an 88× ratio — and it was meaningless.", 0),
        "We compared within-cluster cosine similarity to the global average",
        ("TF-IDF vectors are near-orthogonal: the global mean similarity is 0.0005", 1),
        ("so ANY grouping beats that baseline by two orders of magnitude", 1),
        "The fix: validate externally against human labels (NMI), not against a degenerate baseline",
        "The representation is the problem, not the clustering",
        ("TF-IDF over ~40-word synopses captures which words appear, not what the story means", 1),
        ("This is exactly the gap a pretrained sentence encoder closes", 1),
    ], top=2.0, size=16, space=9)

    # 15 bugs
    table_slide(prs, "Bugs that produced plausible output, not errors",
                ["Bug", "If missed"],
                [["minutes_total read the wrong raw field name", "a column silently 100% null"],
                 ["Randomised SVD used X·Q instead of Xᵀ·Q", "garbage embeddings that still plot fine"],
                 ["Cluster model trained raw, tested standardised", "R² of −1.33, nonsense conclusion"],
                 ["k chosen on a subsample, fitted on all rows", "a 26-member \"cluster\""],
                 ["\"Coherence\" measured by cosine ratio", "an 88× ratio that means nothing"]],
                col_widths=[6.6, 5.2], size=14,
                sub="All produced plausible output. Known-answer tests caught the SVD one.")

    # 16 validation
    table_slide(prs, "Our from-scratch models, checked against scikit-learn",
                ["Check", "Result"],
                [["R², ROC-AUC, PR-AUC, F1, precision, recall", "match to machine precision"],
                 ["Ridge coefficients", "max difference 7.9 × 10⁻¹³"],
                 ["PCA explained variance", "max difference 5.6 × 10⁻¹⁶"],
                 ["Gradient boosting (regression)", "0.794 vs 0.793 sklearn"],
                 ["KMeans inertia", "within 1.5%"]],
                col_widths=[7.0, 4.8], size=15,
                sub="scikit-learn could not be downloaded during development, so the models were written on numpy — and then verified")

    # 17 limitations
    s = slide_blank(prs)
    heading(s, "Limitations, stated plainly")
    bullets(s, [
        "No foundation-model encoder — TF-IDF + SVD instead of a sentence transformer",
        ("this is the biggest limitation and plausibly explains all of RQ3", 1),
        "Label drift unsolved: a season-relative definition would be more stable",
        "Reverse causality identified but not resolved — tags and favourites are post-release",
        "Popularity is cumulative, not exposure-adjusted (users per year since release)",
        "AniList reflects one community's taste, not the general audience",
    ], top=2.0, size=16, space=10)

    # 18 conclusion
    s = slide_blank(prs)
    heading(s, "What we would tell the next group")
    bullets(s, [
        "Reach is predictable (R² = 0.81). Reception is much less so (PR-AUC 0.61 vs 0.20 baseline).",
        "The strongest single predictor is one we are not entitled to use.",
        "Evaluation design mattered more than model choice — every GBM variant was within 0.05 R².",
        "We report a negative RQ3 with the evidence that undermines it.",
        ("Next: swap in a real sentence encoder and re-run RQ3.", 0),
        ("If clusters become coherent, that is a direct demonstration of what foundation models buy.", 1),
    ], top=2.1, size=16, space=11)

    out = SLIDES / "reach-vs-reception.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    return out


def main():
    d = json.loads((REPORTS / "figure_data.json").read_text())
    missing = [p.name for p in
               [PNG / "leakage.png", PNG / "rq1_pred.png", PNG / "rq1_imp.png",
                PNG / "rq2_pr.png", PNG / "shift.png", PNG / "clusters.png"]
               if not p.exists()]
    if missing:
        raise SystemExit(
            f"missing figure(s): {missing}\n"
            f"run: MPLCONFIGDIR=/tmp/mpl .venv/bin/python "
            f"src/make_figures_png.py")
    out = build(d)
    n = len(Presentation(str(out)).slides)
    print(f"wrote {out} ({n} slides, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
