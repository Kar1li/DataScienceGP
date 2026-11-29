#!/usr/bin/env python3
"""
Known-answer tests for src/ml.py.

These are not decoration. Every model in the toolkit is a reimplementation, and
a silently wrong gradient-boosting implementation produces plausible scores --
exactly the failure mode this course warns about. So each algorithm is checked
against a case whose correct answer is known independently.

Run: python3 src/test_ml.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import ml  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def test_linear_models():
    print("\n[linear models]")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    true_w = np.array([2.0, -1.5, 0.0, 3.0, 0.0])
    y = X @ true_w + 0.05 * rng.normal(size=400)

    # Ridge with alpha->0 must reproduce ordinary least squares.
    rid = ml.Ridge(alpha=1e-8).fit(X, y)
    ols = ml.LinearRegression().fit(X, y)
    err = np.max(np.abs(rid.predict(X) - ols.predict(X)))
    check("Ridge(alpha~0) == OLS", err < 1e-4, f"max diff {err:.2e}")
    check("Ridge recovers true coefficients",
          np.allclose(rid.coef_, true_w, atol=0.05), f"{np.round(rid.coef_, 3)}")

    # Lasso must zero out the irrelevant features (true weights are exactly 0).
    las = ml.Lasso(alpha=0.02).fit(X, y)
    small = np.abs(las.coef_[[2, 4]]).max()
    big = np.abs(las.coef_[[0, 1, 3]]).min()
    check("Lasso zeroes irrelevant features", small < 0.05, f"|w_irrelevant|max={small:.4f}")
    check("Lasso keeps relevant features", big > 1.0, f"|w_relevant|min={big:.4f}")

    # Logistic regression on a linearly separable problem.
    yb = (X @ true_w + 0.3 * rng.normal(size=400) > 0).astype(int)
    log = ml.LogisticRegression(lr=0.5, n_iter=3000, l2=1e-4).fit(X, yb)
    acc = ml.accuracy(yb, log.predict(X))
    check("LogisticRegression on separable data", acc > 0.9, f"acc={acc:.3f}")


def test_boosting_regression():
    print("\n[gradient boosting: regression]")
    rng = np.random.default_rng(2)
    X = rng.uniform(-3, 3, size=(1500, 3))
    # strongly non-linear, plus an irrelevant column
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.05 * rng.normal(size=1500)

    mean_r2 = ml.r2_score(y, np.full(len(y), y.mean()))
    gbm = ml.GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                       max_depth=3).fit(X, y)
    r2 = ml.r2_score(y, gbm.predict(X))
    check("GBM beats the mean baseline", r2 > mean_r2, f"R2={r2:.3f} vs {mean_r2:.3f}")
    check("GBM fits non-linear signal", r2 > 0.90, f"R2={r2:.3f}")
    # monotone check: predictions must track targets
    corr = np.corrcoef(y, gbm.predict(X))[0, 1]
    check("GBM predictions correlate with truth", corr > 0.95, f"r={corr:.3f}")


def test_boosting_classification():
    print("\n[gradient boosting: classification]")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 4))
    # XOR-style interaction: impossible for a linear model, easy for trees
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    flip = rng.random(2000) < 0.05
    y[flip] ^= 1

    lin = ml.LogisticRegression(lr=0.5, n_iter=2000).fit(X, y)
    acc_lin = ml.accuracy(y, lin.predict(X))
    gbm = ml.GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                        max_depth=3).fit(X, y)
    prob = gbm.predict_proba(X)
    acc = ml.accuracy(y, gbm.predict(X))
    check("linear model cannot fit XOR", acc_lin < 0.80, f"acc={acc_lin:.3f}")
    check("GBM fits XOR interaction", acc > 0.88, f"acc={acc:.3f}")
    check("probabilities in [0,1]", bool((prob >= 0).all() and (prob <= 1).all()))
    check("roc_auc is high", ml.roc_auc(y, prob) > 0.9, f"auc={ml.roc_auc(y, prob):.3f}")

    # class_weight='balanced' must raise recall on a rare positive class.
    y_rare = (rng.random(2000) < 0.05).astype(int)
    y_rare = np.where(X[:, 0] + X[:, 1] > 1.0, 1, y_rare)
    a = ml.GradientBoostingClassifier(n_estimators=60, max_depth=3, seed=5).fit(X, y_rare)
    b = ml.GradientBoostingClassifier(n_estimators=60, max_depth=3, seed=5,
                                      class_weight="balanced").fit(X, y_rare)
    r_plain = ml.recall(y_rare, a.predict(X))
    r_bal = ml.recall(y_rare, b.predict(X))
    check("class_weight='balanced' raises recall", r_bal >= r_plain,
          f"{r_plain:.3f} -> {r_bal:.3f}")


def test_unsupervised():
    print("\n[unsupervised]")
    rng = np.random.default_rng(4)
    # three well-separated blobs
    centers = np.array([[0, 0], [10, 0], [0, 10]], float)
    lab_true = rng.integers(0, 3, 900)
    X = centers[lab_true] + rng.normal(scale=0.4, size=(900, 2))

    km = ml.KMeans(n_clusters=3, n_init=5, seed=0).fit(X)
    # purity: each predicted cluster should map to one true label
    purity = sum(max(np.bincount(lab_true[km.labels_ == k], minlength=3))
                 for k in range(3)) / len(X)
    check("KMeans recovers 3 blobs (purity)", purity > 0.98, f"purity={purity:.3f}")
    check("KMeans inertia decreases with k",
          ml.KMeans(n_clusters=2, n_init=3, seed=0).fit(X).inertia_
          > km.inertia_)

    # PCA: variance along a known direction
    A = rng.normal(size=(800, 2)) * np.array([5.0, 1.0])   # var ratio 25:1
    p = ml.PCA(n_components=2).fit(A)
    ratio0 = p.explained_variance_ratio_[0]
    check("PCA finds the dominant axis", ratio0 > 0.9, f"ratio[0]={ratio0:.3f}")
    check("PCA ratios sum to 1", abs(p.explained_variance_ratio_.sum() - 1) < 1e-9)
    check("PCA components are orthonormal",
          np.allclose(p.components_ @ p.components_.T, np.eye(2), atol=1e-9))
    # reconstruction: full-rank PCA must be lossless
    Xr = p.transform(A) @ p.components_ + p.mean_
    check("full PCA reconstructs exactly", np.allclose(Xr, A, atol=1e-8))


def test_metrics():
    print("\n[metrics]")
    y = np.array([1, 1, 1, 0, 0, 0])
    yhat = np.array([1, 1, 0, 1, 0, 0])
    tp, fp, fn, tn = ml.confusion(y, yhat)
    check("confusion counts", (tp, fp, fn, tn) == (2, 1, 1, 2), f"{tp},{fp},{fn},{tn}")
    check("accuracy", abs(ml.accuracy(y, yhat) - 4 / 6) < 1e-12)
    check("precision", abs(ml.precision(y, yhat) - 2 / 3) < 1e-12)
    check("recall", abs(ml.recall(y, yhat) - 2 / 3) < 1e-12)
    check("f1", abs(ml.f1(y, yhat) - 2 / 3) < 1e-12)
    check("r2 of a perfect fit is 1",
          abs(ml.r2_score([1, 2, 3], np.array([1, 2, 3])) - 1.0) < 1e-12)
    check("r2 of the mean predictor is 0",
          abs(ml.r2_score([1, 2, 3], np.array([2.0, 2.0, 2.0]))) < 1e-12)
    check("r2 can go negative for a bad fit",
          ml.r2_score([1, 2, 3], np.array([3.0, 3.0, 3.0])) < 0)

    # ranking metrics on perfect vs random scores
    rng = np.random.default_rng(7)
    yb = np.r_[np.ones(100), np.zeros(100)].astype(int)
    perfect = np.r_[np.ones(100), np.zeros(100)]
    check("roc_auc perfect = 1", abs(ml.roc_auc(yb, perfect) - 1.0) < 1e-12)
    check("pr_auc perfect = 1", abs(ml.pr_auc(yb, perfect) - 1.0) < 1e-9)
    rand = rng.random(200)
    check("roc_auc(random) ~ 0.5", abs(ml.roc_auc(yb, rand) - 0.5) < 0.08,
          f"{ml.roc_auc(yb, rand):.3f}")
    # reversed scores must give auc 0
    check("roc_auc reversed = 0", abs(ml.roc_auc(yb, -perfect)) < 1e-12)
    # ties must count as 0.5, giving exactly 0.5
    check("roc_auc with all ties = 0.5",
          abs(ml.roc_auc(yb, np.zeros(200)) - 0.5) < 1e-12)


def test_leakage_and_binning():
    print("\n[binning and scaler]")
    rng = np.random.default_rng(8)
    X = rng.normal(size=(500, 3))
    b = ml.Binner(n_bins=16).fit(X)
    B = b.transform(X)
    check("bins are uint8 and in range", B.dtype == np.uint8 and B.max() < 16,
          f"dtype={B.dtype} max={B.max()}")
    # binning must be monotone in the feature value
    order = np.argsort(X[:, 0])
    check("binning is monotone", bool(np.all(np.diff(B[order, 0].astype(int)) >= 0)))
    s = ml.StandardScaler().fit(X)
    Xs = s.transform(X)
    check("scaler output is standardised",
          np.allclose(Xs.mean(axis=0), 0, atol=1e-9)
          and np.allclose(Xs.std(axis=0), 1, atol=1e-9))


def main() -> None:
    print("=" * 62)
    print("ml.py known-answer tests")
    print("=" * 62)
    test_linear_models()
    test_boosting_regression()
    test_boosting_classification()
    test_unsupervised()
    test_metrics()
    test_leakage_and_binning()
    print("\n" + "=" * 62)
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        raise SystemExit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
