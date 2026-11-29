#!/usr/bin/env python3
"""
Compute the numbers the deck and report quote about RQ3 — so they are auditable.

A marker found that "83% adult / 57% action" appeared only in deck.py and in a
deleted experiment, and could not be reproduced from any shipped artefact. This
script recomputes cluster composition at the k actually used (k = 3) on the
row set the encoder comparison uses, and prints the vocabulary size of the
matching TF-IDF run.

Output: reports/rq3_cluster_profile.md
Run:    MPLCONFIGDIR=/tmp/mpl .venv/bin/python src/rq3_cluster_profile.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import dataset as D                              # noqa: E402
import ml                                        # noqa: E402
from text_features import Encoder, tokenize      # noqa: E402
from text_encoder_onnx import MiniLMEncoder      # noqa: E402

OUT = ROOT / "reports" / "rq3_cluster_profile.md"
K = 3
L: list[str] = []


def say(s: str = "") -> None:
    L.append(s)
    print(s)


def main() -> None:
    rows, _ = D.clean(D.load_raw())
    tr = [r for r in rows if r["season_year"] < 2020
          and len(tokenize(r["synopsis"])) >= 10]
    say("# RQ3 cluster profile at k = 3 (audit)\n")
    say(f"Rows: **{len(tr):,}** pre-2020 titles with usable synopsis text.\n")

    # vocab size of the TF-IDF baseline on exactly these rows
    tf = Encoder(kind="lsa", n_components=64, min_df=5, max_features=20000, seed=3544)
    Zt = tf.fit_transform([r["synopsis"] for r in tr])
    say(f"TF-IDF vocabulary on these rows: **{len(tf.tfidf.vocab_):,} terms**; "
        f"matrix {len(tr):,} x {len(tf.tfidf.vocab_):,}, "
        f"{tf.sparse_train_.nnz:,} non-zeros.\n")

    enc = MiniLMEncoder(str(ROOT / "models" / "minilm"))
    Z = enc.encode([r["synopsis"] for r in tr], verbose=False)
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    km = ml.KMeans(n_clusters=K, n_init=3, seed=3544).fit(Zs)
    lab = km.labels_

    say("## Cluster composition (MiniLM, k = 3)\n")
    say("| cluster | n | top first-genre | share | contains Hentai | % adult-flagged |")
    say("|---|---:|---|---:|---:|---:|")
    for c in range(K):
        m = lab == c
        gs = [tr[i]["genres"][0] if tr[i]["genres"] else "NONE"
              for i in np.where(m)[0]]
        vals, counts = np.unique(gs, return_counts=True)
        top = vals[np.argmax(counts)]
        share = 100 * counts.max() / len(gs)
        hent = 100 * np.mean([1.0 if "Hentai" in tr[i]["genres"] else 0.0
                              for i in np.where(m)[0]])
        adult = 100 * np.mean([1.0 if tr[i]["is_adult"] else 0.0
                               for i in np.where(m)[0]])
        say(f"| C{c} | {int(m.sum()):,} | {top} | {share:.0f}% | {hent:.0f}% | {adult:.0f}% |")

    say("\n### Example titles per cluster\n")
    dist = np.sqrt(((Zs - km.cluster_centers_[lab]) ** 2).sum(axis=1))
    for c in range(K):
        members = np.where(lab == c)[0]
        near = members[np.argsort(dist[members])[:4]]
        say(f"- **C{c}** — " + ", ".join(f"*{(tr[i]['title'] or '').strip()}*" for i in near))

    say("\n**Use these figures, not the earlier '83% adult / 57% action':** those "
        "came from a k = 20 run that is no longer part of the pipeline and could "
        "not be reproduced.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
