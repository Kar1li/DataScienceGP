#!/usr/bin/env python3
"""
Independent validation of src/ml.py against scikit-learn.

The models powering this project were written from scratch on numpy because
the sklearn stack could not be downloaded at the time. That is a real risk: a
subtly wrong implementation produces plausible numbers and no error. So now
that scikit-learn is available, every algorithm is re-run against the reference
implementation on the project's own data.

What to expect:
  * Metrics must match to machine precision (they are closed-form).
  * Ridge and PCA must match closely (both solve the same problem exactly).
  * Boosting and KMeans will NOT match exactly -- they are iterative and
    depend on seeding, shrinkage and tie-breaking -- so the check is that they
    land in the same place, not on the same number.

Run: python3 src/validate_against_sklearn.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import dataset as D   # noqa: E402
import ml             # noqa: E402

import sklearn                                                        # noqa: E402
from sklearn.decomposition import PCA as SkPCA                        # noqa: E402
from sklearn.ensemble import (GradientBoostingClassifier as SkGBC,    # noqa: E402
                              GradientBoostingRegressor as SkGBR)
from sklearn.linear_model import (LogisticRegression as SkLR,         # noqa: E402
                                  Ridge as SkRidge)
from sklearn.cluster import KMeans as SkKMeans                        # noqa: E402
from sklearn import metrics as skm                                    # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)


def load():
    rows = D.load_raw()
    rows, _ = D.clean(rows)
    train = [r for r in rows if r["season_year"] < 2020]
    test = [r for r in rows if r["season_year"] >= 2020]
    fb = D.FeatureBuilder().fit(train)
    Xtr = np.array(fb.transform(train))
    Xte = np.array(fb.transform(test))
    ytr = np.array([r["log_popularity"] for r in train])
    yte = np.array([r["log_popularity"] for r in test])
    # The classification target is the ACCLAIMED flag (score >= 75), which is
    # a different column from the regression target, and is None for titles
    # with too few ratings. Build the subset explicitly rather than coercing
    # None into an object array.
    tr_scored = [r for r in train if r["acclaimed"] is not None]
    te_scored = [r for r in test if r["acclaimed"] is not None]
    Xa = np.array(fb.transform(tr_scored))
    ya = np.array([r["acclaimed"] for r in tr_scored], dtype=int)
    Xb = np.array(fb.transform(te_scored))
    yb = np.array([r["acclaimed"] for r in te_scored], dtype=int)
    return Xtr, Xte, ytr, yte, (Xa, ya), (Xb, yb)


def test_metrics():
    print("\n[metrics vs sklearn]")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = rng.random(2000) + 0.6 * y
    yt = rng.normal(size=2000)
    yp = yt + 0.4 * rng.normal(size=2000)
    check("r2_score", abs(ml.r2_score(yt, yp) - skm.r2_score(yt, yp)) < 1e-12,
          f"{ml.r2_score(yt, yp):.10f}")
    check("roc_auc", abs(ml.roc_auc(y, s) - skm.roc_auc_score(y, s)) < 1e-9,
          f"mine={ml.roc_auc(y, s):.8f} sk={skm.roc_auc_score(y, s):.8f}")
    check("pr_auc (average precision)",
          abs(ml.pr_auc(y, s) - skm.average_precision_score(y, s)) < 1e-9,
          f"mine={ml.pr_auc(y, s):.8f} sk={skm.average_precision_score(y, s):.8f}")
    pred = (s >= 0.5).astype(int)
    check("f1", abs(ml.f1(y, pred) - skm.f1_score(y, pred)) < 1e-12)
    check("precision",
          abs(ml.precision(y, pred) - skm.precision_score(y, pred, zero_division=0)) < 1e-12)
    check("recall",
          abs(ml.recall(y, pred) - skm.recall_score(y, pred, zero_division=0)) < 1e-12)
    # ties must be handled the same way
    check("roc_auc with many ties",
          abs(ml.roc_auc(y, np.round(s, 1)) - skm.roc_auc_score(y, np.round(s, 1))) < 1e-9)


def test_linear(Xtr, Xte, ytr, yte):
    print("\n[linear models vs sklearn]")
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd

    mine = ml.Ridge(alpha=1.0).fit(A, ytr)
    ref = SkRidge(alpha=1.0).fit(A, ytr)
    dm = np.abs(mine.predict(B) - ref.predict(B)).max()
    check("Ridge predictions match sklearn", dm < 1e-8, f"max diff {dm:.2e}")

    # coefficients should agree too (same objective, same solution)
    dc = np.abs(mine.coef_ - ref.coef_).max()
    check("Ridge coefficients match sklearn", dc < 1e-8, f"max diff {dc:.2e}")

    # logistic: iterative, so compare quality not exact weights
    yb = (ytr > np.median(ytr)).astype(int)
    ybt = (yte > np.median(ytr)).astype(int)
    m2 = ml.LogisticRegression(lr=0.5, n_iter=2000, l2=1e-3).fit(A, yb)
    r2f = SkLR(max_iter=2000, C=1.0 / 1e-3).fit(A, yb)
    auc_mine = ml.roc_auc(ybt, m2.predict_proba(B))
    auc_ref = skm.roc_auc_score(ybt, r2f.predict_proba(B)[:, 1])
    check("LogisticRegression ROC-AUC within 0.02 of sklearn",
          abs(auc_mine - auc_ref) < 0.02,
          f"mine={auc_mine:.4f} sklearn={auc_ref:.4f}")


def test_boosting(Xtr, Xte, ytr, yte, clf_data):
    print("\n[gradient boosting vs sklearn]")
    mine = ml.GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                        max_depth=3, seed=SEED).fit(Xtr, ytr)
    r_mine = ml.r2_score(yte, mine.predict(Xte))
    ref = SkGBR(n_estimators=200, learning_rate=0.05, max_depth=3,
                random_state=SEED).fit(Xtr, ytr)
    r_ref = skm.r2_score(yte, ref.predict(Xte))
    print(f"       mine R2={r_mine:.4f}   sklearn R2={r_ref:.4f}")
    check("GBM regression within 0.05 R2 of sklearn",
          abs(r_mine - r_ref) < 0.05, f"mine={r_mine:.4f} sk={r_ref:.4f}")

    # classification on the real acclaim target
    (Xa, ya), (Xb, yb) = clf_data
    print(f"       acclaim target: train positive rate {100 * ya.mean():.1f}%, "
          f"test {100 * yb.mean():.1f}%")
    check("acclaim target has both classes in train and test",
          ya.sum() > 10 and (len(ya) - ya.sum()) > 10 and yb.sum() > 10,
          f"train pos={int(ya.sum())} test pos={int(yb.sum())}")
    if ya.sum() > 10 and yb.sum() > 10:
        mc = ml.GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                           max_depth=3, seed=SEED).fit(Xa, ya)
        auc_m = ml.roc_auc(yb, mc.predict_proba(Xb))
        rc = SkGBC(n_estimators=150, learning_rate=0.08, max_depth=3,
                   random_state=SEED).fit(Xa, ya)
        auc_r = skm.roc_auc_score(yb, rc.predict_proba(Xb)[:, 1])
        print(f"       mine AUC={auc_m:.4f}   sklearn AUC={auc_r:.4f}")
        check("GBM classification within 0.05 AUC of sklearn",
              abs(auc_m - auc_r) < 0.05, f"mine={auc_m:.4f} sk={auc_r:.4f}")


def test_unsupervised(Xtr):
    print("\n[unsupervised vs sklearn]")
    rng = np.random.default_rng(0)
    X = Xtr[rng.choice(len(Xtr), 2000, replace=False)]

    m_p = ml.PCA(n_components=10).fit(X)
    s_p = SkPCA(n_components=10).fit(X)
    d = np.abs(m_p.explained_variance_ratio_ - s_p.explained_variance_ratio_).max()
    check("PCA explained variance matches sklearn", d < 1e-10, f"max diff {d:.2e}")

    m_k = ml.KMeans(n_clusters=6, n_init=5, seed=0).fit(X)
    s_k = SkKMeans(n_clusters=6, n_init=5, random_state=0).fit(X)
    rel = abs(m_k.inertia_ - s_k.inertia_) / s_k.inertia_
    check("KMeans inertia within 5% of sklearn", rel < 0.05,
          f"mine={m_k.inertia_:,.0f} sk={s_k.inertia_:,.0f} ({100 * rel:.2f}%)")


SEED = 3544


def main():
    print("=" * 66)
    print("src/ml.py validated against scikit-learn "
          f"{sklearn.__version__}")
    print("=" * 66)
    test_metrics()
    Xtr, Xte, ytr, yte, clf_train, clf_test = load()
    clf_data = (clf_train, clf_test)
    print(f"\n  (project data: train {Xtr.shape}, test {Xte.shape})")
    test_linear(Xtr, Xte, ytr, yte)
    test_boosting(Xtr, Xte, ytr, yte, clf_data)
    test_unsupervised(Xtr)
    print("\n" + "=" * 66)
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        raise SystemExit(1)
    print("ALL CROSS-VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
