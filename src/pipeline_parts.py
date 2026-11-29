#!/usr/bin/env python3
"""
Custom pipeline components.

These live in a real module rather than inside sklearn_pipeline.py, because a
class defined in a script executed as __main__ is pickled as
`__main__.MultiHotEncoder` -- so the saved models can only be loaded by that
same script. Moving the class here makes the joblib artefacts portable: any
process that can `import pipeline_parts` can load the pipelines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MultiLabelBinarizer


class MultiHotEncoder(BaseEstimator, TransformerMixin):
    """Multi-label binariser for pipe-separated genre/tag columns.

    A title has several genres, so one-hot encoding is wrong -- it would treat
    "Action|Comedy" as a single level. This learns the label vocabulary on the
    training fold only and emits one binary column per label.
    """

    def __init__(self, min_count: int = 20):
        self.min_count = min_count

    def _to_lists(self, X):
        if isinstance(X, pd.DataFrame):
            rows = X.astype(str).to_numpy()
        else:
            rows = np.asarray(X).astype(str)
            if rows.ndim == 1:
                rows = rows.reshape(-1, 1)
        out = []
        for r in rows:
            labels = []
            for cell in r:
                for part in str(cell).split("|"):
                    part = part.strip()
                    if part and part.lower() != "nan":
                        labels.append(part)
            out.append(labels)
        return out

    def fit(self, X, y=None):
        self.mlb_ = MultiLabelBinarizer()
        lists = self._to_lists(X)
        self.mlb_.fit(lists)
        counts = self.mlb_.transform(lists).sum(axis=0)
        self.keep_ = np.where(counts >= self.min_count)[0]
        self.classes_ = self.mlb_.classes_[self.keep_]
        return self

    def transform(self, X):
        return self.mlb_.transform(self._to_lists(X))[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"label_{c}" for c in self.classes_], dtype=object)
