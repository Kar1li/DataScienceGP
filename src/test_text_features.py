#!/usr/bin/env python3
"""
Known-answer tests for src/text_features.py.

The randomised SVD is the component most likely to be silently wrong: if the
random projection or the power iterations are off, the embeddings are still
well-formed numbers in the right shape and every downstream plot still renders.
So it is checked directly against numpy's exact SVD.

Run: python3 src/test_text_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_features import (CSR, Encoder, RandomizedSVD, SparseTFIDF,  # noqa: E402
                           clean_text, tokenize)

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def test_clean():
    print("\n[text cleaning]")
    s = "A boy fights demons.<br>(Source: Anime News Network)"
    out = clean_text(s)
    check("strips <br> and inline source", "Source" not in out and "<br>" not in out,
          repr(out))
    check("keeps the story text", "boy fights demons" in out)

    out2 = clean_text("No synopsis yet.")
    check("removes 'no synopsis yet' placeholder", out2.strip() == "", repr(out2))

    out3 = clean_text("A tale of two cities.\\nSource: ANN")
    check("removes a trailing source line", "ANN" not in out3, repr(out3))

    out4 = clean_text("See https://example.com/x for more.")
    check("removes URLs", "http" not in out4, repr(out4))

    # Must not destroy legitimate prose.
    out5 = clean_text("She is based in Tokyo and adapted quickly to city life.")
    check("does not over-strip real prose", "Tokyo" in out5 and len(out5) > 40,
          repr(out5))

    # Sentence-level provenance is removed only when the sentence is short.
    out6 = clean_text("Adaptation of the manga by Akira Toriyama. "
                      "A boy searches for seven magical orbs.")
    check("drops a short provenance sentence",
          "Adaptation" not in out6 and "seven magical orbs" in out6, repr(out6))

    out7 = clean_text("Based on a true story, a young girl must travel across "
                      "a war-torn country to find her missing brother and "
                      "bring him safely home again.")
    check("keeps a long sentence that carries plot",
          "war-torn country" in out7, repr(out7))

    toks = tokenize("A boy and the girl in a school")
    check("stopwords removed", "the" not in toks and "and" not in toks, str(toks))
    check("content words kept", "school" in toks and "boy" in toks, str(toks))


def test_csr():
    print("\n[sparse matrix]")
    docs = ["alpha beta", "beta gamma", "alpha alpha gamma common",
            "common everywhere"]
    tf = SparseTFIDF(min_df=1, max_features=100).fit(docs)
    X = tf.transform(docs)
    check("shape", X.shape == (4, 5), str(X.shape))
    check("each row is L2-normalised", np.allclose(
        [np.sqrt((X.row(i)[1] ** 2).sum()) for i in range(4)], 1.0))
    # "common" appears in 2 of 4 docs, so its smoothed idf is log(5/3)+1
    j = tf.vocab_["common"]
    check("smoothed idf matches the formula",
          abs(tf.idf_[j] - (np.log(5 / 3) + 1.0)) < 1e-12, f"{tf.idf_[j]:.4f}")
    # a term in every document must hit the idf floor of exactly 1.0
    docs2 = ["zeta only", "zeta again", "zeta more"]
    tf2 = SparseTFIDF(min_df=1).fit(docs2)
    check("idf floor is 1.0 for a corpus-wide term",
          abs(tf2.idf_[tf2.vocab_["zeta"]] - 1.0) < 1e-12,
          f"{tf2.idf_[tf2.vocab_['zeta']]:.4f}")
    # sparse ops must agree with a dense reference
    D = X.dense()
    W = np.random.default_rng(0).normal(size=(X.shape[1], 4))   # (features, m)
    Q = np.random.default_rng(1).normal(size=(X.shape[0], 3))   # (samples, m)
    check("matmul agrees with dense", np.allclose(X.matmul(W), D @ W))
    check("lmatmul agrees with dense", np.allclose(X.lmatmul(Q), Q.T @ D))
    check("sq_sum agrees with dense", abs(X.sq_sum() - (D ** 2).sum()) < 1e-9)
    check("mean_axis0 agrees with dense",
          np.allclose(X.mean_axis0(), D.mean(axis=0)))


def test_randomized_svd():
    print("\n[randomised SVD vs exact SVD]")
    rng = np.random.default_rng(1)
    n, d, k = 300, 400, 12
    # low-rank signal + noise, so the spectrum decays like a real TF-IDF matrix
    L = rng.normal(size=(n, k)) @ rng.normal(size=(k, d))
    A = L + 0.1 * rng.normal(size=(n, d))
    # express A as a CSR matrix
    indptr = np.arange(0, (n + 1) * d, d, dtype=np.int64)
    indices = np.tile(np.arange(d, dtype=np.int64), n)
    X = CSR(indptr, indices, A.ravel().copy(), (n, d))

    rs = RandomizedSVD(n_components=k, n_oversamples=10, n_iter=4, seed=0).fit(X)
    exact = np.linalg.svd(A, compute_uv=False)
    rel = np.abs(rs.singular_values_ - exact[:k]) / exact[:k]
    check("singular values match exact SVD (rel err < 1e-6)",
          rel.max() < 1e-6, f"max rel err {rel.max():.2e}")
    check("singular values are descending",
          bool(np.all(np.diff(rs.singular_values_) <= 1e-9)))
    check("explained variance ratio sums sensibly",
          abs(rs.explained_variance_ratio_.sum()
              - (exact[:k] ** 2).sum() / (A ** 2).sum()) < 1e-9)
    # components must be orthonormal
    check("components orthonormal",
          np.allclose(rs.components_ @ rs.components_.T, np.eye(k), atol=1e-8))
    # reconstruction error should be near the optimal rank-k error
    Z = rs.transform(X)
    approx = Z @ rs.components_
    err = np.linalg.norm(A - approx) / np.linalg.norm(A)
    opt = np.sqrt((exact[k:] ** 2).sum()) / np.linalg.norm(A)
    check("reconstruction near optimal rank-k", err < opt * 1.05,
          f"{err:.4f} vs optimal {opt:.4f}")


def test_encoder_semantics():
    print("\n[encoder semantics]")
    docs = [
        "a young boy trains to become a demon slayer and fights monsters",
        "a demon slayer boy trains hard and fights evil monsters at night",
        "two high school students fall in love in a quiet seaside town",
        "a romance blossoms between two high school students by the sea",
        "giant robots battle in space to defend humanity from invasion",
        "space pilots use giant robots to defend humanity from aliens",
    ] * 30
    enc = Encoder(kind="lsa", n_components=6, min_df=2, max_features=400,
                  seed=0).fit(docs)
    Z = enc.transform(docs)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    same = cos(Z[0], Z[1])
    diff = cos(Z[0], Z[2])
    check("same-topic synopses are closer than different-topic",
          same > diff, f"same={same:.3f} diff={diff:.3f}")
    # transform must be deterministic and independent of call order
    Z2 = enc.transform(docs)
    check("transform is deterministic", np.allclose(Z, Z2))
    # a genuinely empty document must not crash or produce NaN
    Ze = enc.transform([""])
    check("empty document handled", Ze.shape == (1, 6) and np.isfinite(Ze).all())
    # unseen vocabulary must be tolerated
    Zu = enc.transform(["zzzz qqqq completely novel tokens here"])
    check("unseen vocabulary handled", np.isfinite(Zu).all())


def main():
    print("=" * 62)
    print("text_features.py known-answer tests")
    print("=" * 62)
    test_clean()
    test_csr()
    test_randomized_svd()
    test_encoder_semantics()
    print("\n" + "=" * 62)
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        raise SystemExit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
