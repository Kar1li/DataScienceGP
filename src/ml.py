#!/usr/bin/env python3
"""
A small, dependency-light machine-learning toolkit built on numpy.

Why hand-rolled instead of scikit-learn? The environment this project was
developed in could not download the sklearn stack (network throughput ~50 KB/s,
and scipy alone is ~40 MB). Rather than block, the models were implemented
directly. Everything here is the textbook algorithm, and the report states
plainly that these are reimplementations rather than battle-tested libraries.

The one non-obvious implementation choice is *histogram binning*. A naive
regression tree searches every midpoint of every feature at every node, which
in pure Python is far too slow (155 features x 11k rows x 200 trees). Instead
each feature is pre-binned into <=64 quantile bins, so the best split for a
feature costs two `np.bincount` calls. That turns tree building from tens of
minutes into seconds, at the cost of not being able to split at exact
midpoints -- the standard trade-off made by LightGBM and friends.

Contents:
    Binner, HistTree                 -- histogram gradient-boosted trees
    GradientBoostingRegressor
    GradientBoostingClassifier
    Ridge, Lasso, LinearRegression   -- linear models
    LogisticRegression
    KMeans, PCA                      -- unsupervised
    StandardScaler
    metrics: r2, rmse, mae, accuracy, precision, recall, f1,
             confusion, roc_auc, pr_auc
    permutation_importance
"""
from __future__ import annotations

import math

import numpy as np

# ============================================================ preprocessing
class StandardScaler:
    """Centre and scale to unit variance. Fitted on train, applied to test."""

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class Binner:
    """Quantile-binned feature representation for fast tree splitting.

    Bin edges are learned on the training set and reused verbatim on test, so
    the test set cannot influence the discretisation.
    """

    def __init__(self, n_bins: int = 64):
        self.n_bins = n_bins
        self.edges_: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "Binner":
        self.edges_ = []
        qs = np.linspace(0, 100, self.n_bins + 1)[1:-1]
        for f in range(X.shape[1]):
            col = X[:, f]
            e = np.unique(np.percentile(col, qs))
            self.edges_.append(e)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        B = np.empty(X.shape, dtype=np.uint8)
        for f, e in enumerate(self.edges_):
            B[:, f] = np.searchsorted(e, X[:, f], side="left").astype(np.uint8)
        return B

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ============================================================ trees
class _Node:
    __slots__ = ("feature", "thr", "left", "right", "value")

    def __init__(self, value: float):
        self.feature = -1
        self.thr = -1
        self.left = None
        self.right = None
        self.value = value


class HistTree:
    """Depth-limited regression tree fitted to (gradient, hessian) pairs.

    Fitting to gradients rather than raw targets is what makes one tree
    implementation serve both squared-error regression (g = pred - y, h = 1)
    and logistic classification (g = p - y, h = p(1-p)).
    """

    def __init__(self, max_depth=3, min_samples_leaf=40, l2=1.0,
                 feature_fraction=0.7, n_bins=64, rng=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.feature_fraction = feature_fraction
        self.n_bins = n_bins
        self.rng = rng or np.random.default_rng(0)
        self.root: _Node | None = None

    def fit(self, B: np.ndarray, g: np.ndarray, h: np.ndarray) -> "HistTree":
        self.root = self._build(B, g, h, np.arange(len(g)), 0)
        return self

    def _leaf_value(self, g, h, idx) -> float:
        return -g[idx].sum() / (h[idx].sum() + self.l2)

    def _build(self, B, g, h, idx, depth) -> _Node:
        node = _Node(self._leaf_value(g, h, idx))
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        split = self._best_split(B, g, h, idx)
        if split is None:
            return node
        f, thr, gain = split
        if gain <= 0:
            return node
        left_mask = B[idx, f] <= thr
        li, ri = idx[left_mask], idx[~left_mask]
        if len(li) < self.min_samples_leaf or len(ri) < self.min_samples_leaf:
            return node
        node.feature, node.thr = f, thr
        node.left = self._build(B, g, h, li, depth + 1)
        node.right = self._build(B, g, h, ri, depth + 1)
        return node

    def _best_split(self, B, g, h, idx):
        n_feat = B.shape[1]
        k = max(1, int(self.feature_fraction * n_feat))
        feats = self.rng.choice(n_feat, size=k, replace=False)
        gidx, hidx = g[idx], h[idx]
        G, H = gidx.sum(), hidx.sum()
        parent = G * G / (H + self.l2)
        best = (-1.0, None, None)

        for f in feats:
            b = B[idx, f].astype(np.int64)
            nb = self.n_bins
            cg = np.bincount(b, weights=gidx, minlength=nb)
            ch = np.bincount(b, weights=hidx, minlength=nb)
            cc = np.bincount(b, minlength=nb)
            cg, ch, cc = np.cumsum(cg), np.cumsum(ch), np.cumsum(cc)
            # split after bin k; both sides must respect min_samples_leaf
            kl = cc[:-1]
            kr = cc[-1] - kl
            valid = (kl >= self.min_samples_leaf) & (kr >= self.min_samples_leaf)
            if not valid.any():
                continue
            GL, HL = cg[:-1], ch[:-1]
            GR, HR = cg[-1] - GL, ch[-1] - HL
            gain = (GL * GL / (HL + self.l2)
                    + GR * GR / (HR + self.l2) - parent)
            gain = np.where(valid, gain, -np.inf)
            kbest = int(np.argmax(gain))
            if gain[kbest] > best[0]:
                best = (float(gain[kbest]), int(f), kbest)
        if best[1] is None:
            return None
        return best[1], best[2], best[0]

    def predict(self, B: np.ndarray) -> np.ndarray:
        out = np.empty(len(B))
        for i in range(len(B)):
            node = self.root
            while node.feature >= 0:
                node = node.left if B[i, node.feature] <= node.thr else node.right
            out[i] = node.value
        return out

    def _predict_fast(self, B: np.ndarray) -> np.ndarray:
        """Vectorised traversal: avoids a Python loop per row."""
        out = np.empty(len(B))
        stack = [(self.root, np.arange(len(B)))]
        while stack:
            node, idx = stack.pop()
            if len(idx) == 0:
                continue
            if node.feature < 0:
                out[idx] = node.value
                continue
            m = B[idx, node.feature] <= node.thr
            stack.append((node.left, idx[m]))
            stack.append((node.right, idx[~m]))
        return out


# ============================================================ boosting
class GradientBoostingRegressor:
    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3,
                 min_samples_leaf=40, l2=1.0, subsample=0.8,
                 feature_fraction=0.7, n_bins=64, seed=0):
        self.p = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                      max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                      l2=l2, subsample=subsample,
                      feature_fraction=feature_fraction, n_bins=n_bins)
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressor":
        rng = np.random.default_rng(self.seed)
        self.binner_ = Binner(self.p["n_bins"]).fit(X)
        B = self.binner_.transform(X)
        self.base_ = float(y.mean())
        pred = np.full(len(y), self.base_)
        self.trees_ = []
        n = len(y)
        for _ in range(self.p["n_estimators"]):
            g = pred - y
            h = np.ones(n)
            m = rng.random(n) < self.p["subsample"]
            if m.sum() < 50:
                m = np.ones(n, dtype=bool)
            t = HistTree(self.p["max_depth"], self.p["min_samples_leaf"],
                         self.p["l2"], self.p["feature_fraction"],
                         self.p["n_bins"], rng)
            t.fit(B[m], g[m], h[m])
            pred += self.p["learning_rate"] * t._predict_fast(B)
            self.trees_.append(t)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        B = self.binner_.transform(X)
        pred = np.full(len(B), self.base_)
        for t in self.trees_:
            pred += self.p["learning_rate"] * t._predict_fast(B)
        return pred


class GradientBoostingClassifier:
    """Binary logistic boosting. `class_weight` reweights the loss."""

    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3,
                 min_samples_leaf=40, l2=1.0, subsample=0.8,
                 feature_fraction=0.7, n_bins=64, seed=0, class_weight=None):
        self.p = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                      max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                      l2=l2, subsample=subsample,
                      feature_fraction=feature_fraction, n_bins=n_bins)
        self.seed = seed
        self.class_weight = class_weight

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        rng = np.random.default_rng(self.seed)
        self.binner_ = Binner(self.p["n_bins"]).fit(X)
        B = self.binner_.transform(X)
        n = len(y)
        if self.class_weight == "balanced":
            pos = max(y.sum(), 1)
            neg = max(n - pos, 1)
            w = np.where(y == 1, n / (2 * pos), n / (2 * neg))
        else:
            w = np.ones(n)
        p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        self.base_ = math.log(p0 / (1 - p0))
        pred = np.full(n, self.base_)
        self.trees_ = []
        for _ in range(self.p["n_estimators"]):
            p = 1.0 / (1.0 + np.exp(-pred))
            g = (p - y) * w
            h = np.maximum(p * (1 - p) * w, 1e-6)
            m = rng.random(n) < self.p["subsample"]
            if m.sum() < 50:
                m = np.ones(n, dtype=bool)
            t = HistTree(self.p["max_depth"], self.p["min_samples_leaf"],
                         self.p["l2"], self.p["feature_fraction"],
                         self.p["n_bins"], rng)
            t.fit(B[m], g[m], h[m])
            pred += self.p["learning_rate"] * t._predict_fast(B)
            self.trees_.append(t)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        B = self.binner_.transform(X)
        pred = np.full(len(B), self.base_)
        for t in self.trees_:
            pred += self.p["learning_rate"] * t._predict_fast(B)
        return pred

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.decision_function(X)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


# ============================================================ linear models
class LinearRegression:
    def fit(self, X, y):
        Xd = np.hstack([np.ones((len(X), 1)), X])
        self.coef_, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        return self

    def predict(self, X):
        return np.hstack([np.ones((len(X), 1)), X]) @ self.coef_


class Ridge:
    """L2-regularised least squares via the normal equations.

    The intercept is not penalised: X is centred and y de-meaned first, so the
    penalty applies only to the slopes (otherwise the solution depends on the
    arbitrary origin of y).
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.xmean_, self.ymean_ = X.mean(axis=0), y.mean()
        Xc, yc = X - self.xmean_, y - self.ymean_
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, Xc.T @ yc)
        self.intercept_ = self.ymean_
        return self

    def predict(self, X):
        return (X - self.xmean_) @ self.coef_ + self.intercept_


class Lasso:
    """L1-regularised least squares by cyclic coordinate descent."""

    def __init__(self, alpha=0.01, n_iter=200, tol=1e-6):
        self.alpha, self.n_iter, self.tol = alpha, n_iter, tol

    def fit(self, X, y):
        n, p = X.shape
        self.xmean_, self.ymean_ = X.mean(axis=0), y.mean()
        Xc, yc = X - self.xmean_, y - self.ymean_
        w = np.zeros(p)
        col_ss = (Xc ** 2).sum(axis=0)
        col_ss[col_ss == 0] = 1.0
        for _ in range(self.n_iter):
            w_old = w.copy()
            for j in range(p):
                r = yc - Xc @ w + Xc[:, j] * w[j]
                rho = Xc[:, j] @ r
                w[j] = _soft(rho / col_ss[j], self.alpha / col_ss[j])
            if np.max(np.abs(w - w_old)) < self.tol:
                break
        self.coef_ = w
        self.intercept_ = self.ymean_
        return self

    def predict(self, X):
        return (X - self.xmean_) @ self.coef_ + self.intercept_


def _soft(x, gamma):
    return math.copysign(max(abs(x) - gamma, 0.0), x)


class LogisticRegression:
    """L2-regularised logistic regression, full-batch gradient descent."""

    def __init__(self, lr=0.5, n_iter=2000, l2=1e-3, class_weight=None,
                 tol=1e-7):
        self.lr, self.n_iter, self.l2 = lr, n_iter, l2
        self.class_weight, self.tol = class_weight, tol

    def fit(self, X, y):
        n, p = X.shape
        self.xmean_, self.xstd_ = X.mean(axis=0), X.std(axis=0)
        self.xstd_[self.xstd_ == 0] = 1.0
        Xs = (X - self.xmean_) / self.xstd_
        if self.class_weight == "balanced":
            pos = max(y.sum(), 1)
            neg = max(n - pos, 1)
            w = np.where(y == 1, n / (2 * pos), n / (2 * neg))
        else:
            w = np.ones(n)
        self.coef_ = np.zeros(p)
        self.intercept_ = 0.0
        for _ in range(self.n_iter):
            p_hat = 1.0 / (1.0 + np.exp(-(Xs @ self.coef_ + self.intercept_)))
            err = (p_hat - y) * w
            g = Xs.T @ err / n + self.l2 * self.coef_
            g0 = err.mean()
            self.coef_ -= self.lr * g
            self.intercept_ -= self.lr * g0
            if np.max(np.abs(g)) < self.tol:
                break
        return self

    def decision_function(self, X):
        return ((X - self.xmean_) / self.xstd_) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        return 1.0 / (1.0 + np.exp(-self.decision_function(X)))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ============================================================ unsupervised
class PCA:
    """Principal components via SVD of the centred data."""

    def __init__(self, n_components=10):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, len(S))
        self.components_ = Vt[:k]
        var = (S ** 2) / (len(X) - 1)
        self.explained_variance_ratio_ = var[:k] / var.sum()
        self.singular_values_ = S[:k]
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class KMeans:
    """Lloyd's algorithm with k-means++ seeding and multiple restarts."""

    def __init__(self, n_clusters=8, n_init=10, max_iter=300, seed=0):
        self.n_clusters, self.n_init = n_clusters, n_init
        self.max_iter, self.seed = max_iter, seed

    def _pp_init(self, X, rng):
        n = len(X)
        centers = [X[rng.integers(n)]]
        d2 = ((X - centers[0]) ** 2).sum(axis=1)
        for _ in range(1, self.n_clusters):
            probs = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
            centers.append(X[rng.choice(n, p=probs)])
            d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(axis=1))
        return np.array(centers)

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = (np.inf, None, None)
        for _ in range(self.n_init):
            C = self._pp_init(X, rng)
            for _ in range(self.max_iter):
                d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
                lab = d.argmin(axis=1)
                newC = np.array([X[lab == k].mean(axis=0) if (lab == k).any()
                                 else C[k] for k in range(self.n_clusters)])
                if np.allclose(newC, C):
                    C = newC
                    break
                C = newC
            d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            lab = d.argmin(axis=1)
            inertia = float(np.min(d, axis=1).sum())
            if inertia < best[0]:
                best = (inertia, C, lab)
        self.inertia_, self.cluster_centers_, self.labels_ = best
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return d.argmin(axis=1)


# ============================================================ metrics
def r2_score(y, yhat):
    y = np.asarray(y, float)
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def rmse(y, yhat):
    return float(np.sqrt(((np.asarray(y, float) - yhat) ** 2).mean()))


def mae(y, yhat):
    return float(np.abs(np.asarray(y, float) - yhat).mean())


def confusion(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum())
    return tp, fp, fn, tn


def accuracy(y, yhat):
    tp, fp, fn, tn = confusion(y, yhat)
    return (tp + tn) / max(tp + fp + fn + tn, 1)


def precision(y, yhat):
    tp, fp, _, _ = confusion(y, yhat)
    return tp / max(tp + fp, 1)


def recall(y, yhat):
    tp, _, fn, _ = confusion(y, yhat)
    return tp / max(tp + fn, 1)


def f1(y, yhat):
    p, r = precision(y, yhat), recall(y, yhat)
    return 2 * p * r / max(p + r, 1e-12)


def roc_auc(y, score):
    """Mann-Whitney U with average ranks for ties."""
    y = np.asarray(y)
    score = np.asarray(score, float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def pr_auc(y, score):
    """Non-interpolated average precision, grouping equal prediction scores."""
    y = np.asarray(y)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    if not len(y):
        return 0.0
    # A threshold includes every row tied at that score, regardless of order.
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    tp = np.cumsum(y)[ends]
    prec = tp / (ends + 1)
    rec = tp / max(y.sum(), 1)
    prev = np.concatenate([[0.0], rec[:-1]])
    return float(((rec - prev) * prec).sum())


def normalized_mutual_info(a, b) -> float:
    """Symmetric normalised mutual information between two labellings.

    Used to ask an external question about clustering: do the discovered
    clusters line up with human-assigned genres at all? Cosine similarity
    cannot answer this, because TF-IDF vectors are near-orthogonal and every
    pair of documents scores ~0, which makes ratio-based "coherence" measures
    look impressive while meaning nothing.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    if n == 0:
        return 0.0
    ua, ub = np.unique(a), np.unique(b)
    mi = 0.0
    for x in ua:
        ax = a == x
        ni = int(ax.sum())
        for y in ub:
            nij = int((ax & (b == y)).sum())
            if nij == 0:
                continue
            nj = int((b == y).sum())
            mi += (nij / n) * math.log((nij * n) / (ni * nj))

    def _entropy(v, uni):
        h = 0.0
        for x in uni:
            p = float((v == x).mean())
            if p > 0:
                h -= p * math.log(p)
        return h

    denom = (_entropy(a, ua) + _entropy(b, ub)) / 2
    return float(mi / denom) if denom > 0 else 0.0


def best_f1_threshold(y, score):
    """Threshold maximising F1 -- the classifier's default 0.5 is rarely right
    under class imbalance."""
    y = np.asarray(y)
    # quantile() takes fractions in [0, 1], not percentiles.
    cand = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 99)))
    best = (-1.0, 0.5)
    for t in cand:
        f = f1(y, (score >= t).astype(int))
        if f > best[0]:
            best = (f, float(t))
    return best[1]


def permutation_importance(model, X, y, metric, names, n_repeats=5, seed=0,
                           higher_is_better=True, prediction_method="predict"):
    """Model-agnostic importance: how much the metric degrades when a single
    feature's values are shuffled. Shuffling breaks the feature-target
    relationship while preserving the marginal distribution."""
    rng = np.random.default_rng(seed)
    predict = getattr(model, prediction_method)
    base = metric(y, predict(X))
    out = []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            s = metric(y, predict(Xp))
            drops.append((base - s) if higher_is_better else (s - base))
        out.append((names[j], base, float(np.mean(drops)), float(np.std(drops))))
    out.sort(key=lambda t: -t[2])
    return base, out
