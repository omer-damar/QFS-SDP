"""Classical feature selection: mutual information, ReliefF, RFE.

All selectors are sklearn transformers (``fit``/``transform``/``get_support``) and are fitted
on the training fold only when used inside the pipeline.

* ``MISelector`` ranks features by mutual information with the label, estimated on
  quantile-binned features. This is the same estimator QFS uses for its importance vector
  (Mücke et al. 2023, Eq. 7), so "MI top-k" vs "QFS" isolates the effect of QFS's
  redundancy term.
* ``ReliefFSelector`` follows Weka 3.8 ``ReliefFAttributeEval`` defaults line by line
  (all instances, k=10 hits and misses, L1 distance over range-normalised differences,
  Weka's missing-value differences, ties broken by instance order). It is also one of the
  four rankers inside MVFS.
* ``make_rfe`` returns sklearn RFE with logistic regression (one feature removed per step).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import RFE, SelectorMixin
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------------------------
# Mutual information on quantile bins
# ---------------------------------------------------------------------------


def quantile_edges(x: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Interior bin edges at the 1/B, ..., (B-1)/B quantiles (duplicates removed)."""
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.array([])
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs)


def discretize(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin codes 0..len(edges): bin l is [q_{l-1}, q_l), the last bin is closed."""
    return np.searchsorted(edges, x, side="right")


def mutual_info_discrete(a: np.ndarray, b: np.ndarray) -> float:
    """Plug-in mutual information (nats) between two discrete code vectors."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(joint, (ai, bi), 1)
    joint /= joint.sum()
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))


def binned_codes(X: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Quantile-bin every column of X (edges computed from X itself)."""
    X = np.asarray(X, dtype=float)
    return np.column_stack(
        [discretize(X[:, j], quantile_edges(X[:, j], n_bins)) for j in range(X.shape[1])]
    )


def mi_with_label(X: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Importance vector I_i = MI(feature_i; y) on quantile bins."""
    codes = binned_codes(X, n_bins)
    return np.array([mutual_info_discrete(codes[:, j], y) for j in range(codes.shape[1])])


def top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest scores; ties keep the lower column index."""
    k = min(k, len(scores))
    order = np.argsort(-np.asarray(scores), kind="stable")
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:k]] = True
    return mask


class MISelector(SelectorMixin, BaseEstimator):
    """Select the k features with the highest quantile-binned MI with the label."""

    def __init__(self, k: int = 8, n_bins: int = 10):
        self.k = k
        self.n_bins = n_bins

    def fit(self, X, y):
        self.scores_ = mi_with_label(np.asarray(X, dtype=float), np.asarray(y), self.n_bins)
        self.mask_ = top_k_mask(self.scores_, self.k)
        return self

    def _get_support_mask(self):
        return self.mask_


# ---------------------------------------------------------------------------
# ReliefF (Weka 3.8 ReliefFAttributeEval, nominal class, default options)
# ---------------------------------------------------------------------------


def _weka_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Weka ``difference`` for numeric attributes on range-normalised values (may be NaN)."""
    d = np.abs(a - b)
    ma, mb = np.isnan(a), np.isnan(b)
    if not (ma.any() or mb.any()):
        return d
    both = ma & mb
    one = ma ^ mb
    v = np.where(ma, b, a)  # the value that is present
    v = np.where(v < 0.5, 1.0 - v, v)
    return np.where(both, 1.0, np.where(one, v, d))


def _weka_normalise(X: np.ndarray) -> np.ndarray:
    """(x - min) / (max - min) per column; constant columns become 0 (Weka ``norm``)."""
    lo = np.nanmin(X, axis=0)
    hi = np.nanmax(X, axis=0)
    rng = hi - lo
    out = np.zeros_like(X, dtype=float)
    ok = rng > 0
    out[:, ok] = (X[:, ok] - lo[ok]) / rng[ok]
    out[np.isnan(X)] = np.nan
    return out


def relieff_scores(
    X: np.ndarray, y: np.ndarray, n_neighbors: int = 10, block: int = 64
) -> np.ndarray:
    """ReliefF weights exactly as Weka 3.8 (all instances, no distance weighting).

    For every instance: find the k nearest instances of each class (L1 distance over
    normalised differences, itself excluded, ties -> lower index), subtract the mean
    difference to the hits and add the mean difference to the misses. For two classes
    Weka adds the misses unweighted. Finally divide by the number of instances.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, p = X.shape
    N = _weka_normalise(X)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("relieff_scores supports binary labels only")
    cls_idx = {c: np.flatnonzero(y == c) for c in classes}
    w = np.zeros(p)
    for start in range(0, n, block):
        rows = np.arange(start, min(start + block, n))
        D = np.zeros((len(rows), n))
        for f in range(p):
            D += _weka_diff(N[rows, f][:, None], N[None, :, f])
        D[np.arange(len(rows)), rows] = np.inf  # exclude the instance itself
        for c in classes:
            cols = cls_idx[c]
            Dc = D[:, cols]
            order = np.argsort(Dc, axis=1, kind="stable")
            for r_pos, r in enumerate(rows):
                avail = len(cols) - (1 if y[r] == c else 0)
                kk = min(n_neighbors, avail)
                if kk <= 0:
                    continue
                nb = cols[order[r_pos, :kk]]
                diffs = _weka_diff(N[r][None, :], N[nb]).mean(axis=0)
                w += -diffs if y[r] == c else diffs
    return w / n


class ReliefFSelector(SelectorMixin, BaseEstimator):
    """Select the k features with the highest Weka-style ReliefF weights."""

    def __init__(self, k: int = 8, n_neighbors: int = 10):
        self.k = k
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.scores_ = relieff_scores(np.asarray(X, dtype=float), np.asarray(y), self.n_neighbors)
        self.mask_ = top_k_mask(self.scores_, self.k)
        return self

    def _get_support_mask(self):
        return self.mask_


# ---------------------------------------------------------------------------
# RFE
# ---------------------------------------------------------------------------


def make_rfe(k: int = 8, seed: int = 42) -> RFE:
    """Recursive feature elimination with logistic regression, one feature per step."""
    est = LogisticRegression(max_iter=2000, random_state=seed)
    return RFE(est, n_features_to_select=k, step=1)
