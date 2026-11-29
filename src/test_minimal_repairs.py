"""Regression checks for the audit's three implementation defects."""
import csv
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import dataset as D
import ml
from sklearn_pipeline import FEATURES, build_frame, make_preprocessor


class Repairs(unittest.TestCase):
    def test_average_precision_ties(self):
        for y in ([1, 0], [0, 1]):
            self.assertEqual(ml.pr_auc(y, [0.5, 0.5]), 0.5)
        rng = np.random.default_rng(3544)
        for _ in range(20):
            y = rng.integers(0, 2, 100)
            score = rng.integers(0, 5, 100) / 4
            self.assertAlmostEqual(ml.pr_auc(y, score), average_precision_score(y, score))
        self.assertEqual(ml.pr_auc([0, 0], [1, 0]), 0.0)

    def test_importance_uses_requested_scores(self):
        class Ranker:
            def predict_proba(self, X):
                return X[:, 0]

            def predict(self, X):
                raise AssertionError("AP importance must not use hard labels")

        X = np.arange(40, dtype=float).reshape(-1, 1)
        y = (X[:, 0] >= 20).astype(int)
        base, imp = ml.permutation_importance(
            Ranker(), X, y, ml.pr_auc, ["signal"], seed=3544,
            prediction_method="predict_proba")
        self.assertEqual(base, 1.0)
        self.assertGreater(imp[0][2], 0.2)

    def test_cluster_columns_reach_model(self):
        rows = D.load_csv()[:60]
        X = build_frame(rows)[FEATURES]
        clusters = np.eye(3)[np.arange(len(X)) % 3]
        names = ["cl0", "cl1", "cl2"]
        X[names] = clusters
        base = make_preprocessor().fit_transform(X)
        prep = make_preprocessor(extra_numeric=names)
        augmented = prep.fit_transform(X)
        self.assertEqual(augmented.shape[1], base.shape[1] + 3)
        changed = X.copy()
        changed[names] = np.roll(clusters, 1, axis=1)
        self.assertFalse(np.allclose(augmented, prep.transform(changed)))

    def test_csv_keeps_original_cohort_and_targets(self):
        rows, _ = D.clean(D.load_csv())
        with (D.DATA / "modeling.csv").open(encoding="utf-8", newline="") as f:
            original = {int(r["id"]): r for r in csv.DictReader(f)}
        self.assertEqual({r["id"] for r in rows}, set(original))
        for r in rows:
            ref = original[r["id"]]
            self.assertEqual(r["acclaimed"], int(ref["acclaimed"]) if ref["acclaimed"] else None)
            self.assertEqual(r["is_adult"], ref["is_adult"] == "True")
            self.assertEqual(r["season_year"], int(ref["season_year"]))
            self.assertAlmostEqual(r["log_popularity"], float(ref["log_popularity"]))


if __name__ == "__main__":
    unittest.main()
