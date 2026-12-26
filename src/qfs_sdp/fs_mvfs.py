"""Majority Vote Feature Selection (Borandag, Ozcift, Kilinc, Yucalar 2019, ComSIS 16(2)).

Four rankers each nominate their top-N features; a feature is selected when at least
``min_votes`` of the four nominate it (voting rules 2/4, 3/4, 4/4).

The paper used Weka 3.8.1 defaults. Every ranker here follows the Weka 3.8 source:

* IG  -- ``InfoGainAttributeEval``: supervised MDL discretisation (Fayyad & Irani, Weka
  ``Discretize`` with better encoding), missing counts distributed over observed values,
  IG = H(class) - H(class | attribute).
* SU  -- ``SymmetricalUncertAttributeEval``: same discretisation and missing handling,
  SU = 2 (H(A) + H(C) - H(A, C)) / (H(A) + H(C)).
* RLF -- ``ReliefFAttributeEval`` (see ``fs_classic.relieff_scores``).
* CO  -- ``CorrelationAttributeEval``: mean imputation, |Pearson(attribute, class)|,
  zero-variance attributes score 0.
* Ranking -- ``Ranker``: Weka's (unstable) quicksort ascending, then reversed. Ported
  exactly so that tied scores (e.g. IG = 0) are ordered as in Weka.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin

from qfs_sdp.fs_classic import relieff_scores

RANKERS = ("IG", "SU", "RLF", "CO")

# ---------------------------------------------------------------------------
# Weka helpers
# ---------------------------------------------------------------------------


def _entropy_bits(counts: np.ndarray) -> float:
    """Weka ContingencyTables.entropy: entropy (bits) of a count vector."""
    c = np.asarray(counts, dtype=float)
    total = c.sum()
    if total <= 0:
        return 0.0
    c = c[c > 0]
    return float(-(np.sum(c * np.log2(c)) - total * np.log2(total)) / total)


def _entropy_conditioned_on_rows(table: np.ndarray) -> float:
    """Weka ContingencyTables.entropyConditionedOnRows (bits)."""
    t = np.asarray(table, dtype=float)
    total = t.sum()
    if total <= 0:
        return 0.0
    return float(sum(row.sum() * _entropy_bits(row) for row in t) / total)


def mdl_cut_points(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fayyad & Irani MDL cut points exactly as Weka ``Discretize`` (better encoding).

    Missing values are ignored. Candidate cuts are midpoints between consecutive distinct
    values; the split with the lowest class entropy is accepted if the MDL criterion holds,
    then both halves are split recursively.
    """
    ok = ~np.isnan(x)
    x, y = np.asarray(x, dtype=float)[ok], np.asarray(y)[ok]
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    classes = np.unique(y)
    onehot = (ys[:, None] == classes[None, :]).astype(float)
    cuts: list[float] = []

    def recurse(first: int, last_plus_one: int) -> None:
        n = last_plus_one - first
        if n < 2:
            return
        seg = onehot[first:last_plus_one]
        prior = seg.sum(axis=0)
        prior_entropy = _entropy_bits(prior)
        left = np.cumsum(seg, axis=0)[:-1]  # counts after including position i
        right = prior - left
        boundary = xs[first : last_plus_one - 1] < xs[first + 1 : last_plus_one]
        cand = np.flatnonzero(boundary)
        if cand.size == 0:
            return
        ents = np.array(
            [_entropy_conditioned_on_rows(np.vstack([left[i], right[i]])) for i in cand]
        )
        best_pos = int(np.argmin(ents))  # first minimum == Weka's strict '<' scan
        best_entropy = ents[best_pos]
        if not best_entropy < prior_entropy:
            return
        i = int(cand[best_pos])
        best_counts = np.vstack([left[i], right[i]])
        # Fayyad & Irani's MDL criterion (Weka FayyadAndIranisMDL)
        gain = prior_entropy - best_entropy
        k_total = int((prior > 0).sum())
        k_left = int((best_counts[0] > 0).sum())
        k_right = int((best_counts[1] > 0).sum())
        delta = np.log2(3**k_total - 2) - (
            k_total * prior_entropy
            - k_right * _entropy_bits(best_counts[1])
            - k_left * _entropy_bits(best_counts[0])
        )
        if not gain > (np.log2(cand.size) + delta) / n:
            return
        cut = (xs[first + i] + xs[first + i + 1]) / 2.0
        recurse(first, first + i + 1)
        cuts.append(cut)
        recurse(first + i + 1, last_plus_one)

    recurse(0, len(xs))
    return np.array(sorted(cuts))


def mdl_discretize(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Bin codes for cut points (value <= cut goes left, as in Weka); NaN -> -1."""
    codes = np.searchsorted(cuts, x, side="left").astype(int)
    codes[np.isnan(x)] = -1
    return codes


def _contingency_with_missing_merge(codes: np.ndarray, y: np.ndarray, n_values: int):
    """Value x class table; missing-value counts distributed as in Weka (missing_merge)."""
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    table = np.zeros((n_values, len(classes)))
    miss = codes < 0
    np.add.at(table, (codes[~miss], yi[~miss]), 1)
    missing_row = np.bincount(yi[miss], minlength=len(classes)).astype(float)
    total = table.sum()
    if miss.any() and total > 0:
        row_sums = table.sum(axis=1, keepdims=True)
        table = table + (row_sums / total) * missing_row[None, :]
    return table


def info_gain(table: np.ndarray) -> float:
    """H(class) - H(class | attribute) in bits (Weka InfoGainAttributeEval)."""
    return _entropy_bits(table.sum(axis=0)) - _entropy_conditioned_on_rows(table)


def symmetrical_uncertainty(table: np.ndarray) -> float:
    """2 (H(A) + H(C) - H(A,C)) / (H(A) + H(C)) (Weka ContingencyTables)."""
    h_a = _entropy_bits(table.sum(axis=1))
    h_c = _entropy_bits(table.sum(axis=0))
    h_ac = _entropy_bits(table.ravel())
    denom = h_a + h_c
    return 0.0 if denom == 0 else 2.0 * (h_a + h_c - h_ac) / denom


def correlation_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson(attribute, class)| after mean imputation; constant attributes -> 0."""
    X = np.array(X, dtype=float)
    col_mean = np.nanmean(X, axis=0)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(col_mean, idx[1])
    yc = np.asarray(y, dtype=float) - np.mean(y)
    Xc = X - X.mean(axis=0)
    sx = np.sqrt((Xc**2).sum(axis=0))
    sy = np.sqrt((yc**2).sum())
    out = np.zeros(X.shape[1])
    ok = sx > 0
    out[ok] = np.abs((Xc[:, ok] * yc[:, None]).sum(axis=0) / (sx[ok] * sy))
    return out


def ranker_scores(X: np.ndarray, y: np.ndarray, relieff_neighbors: int = 10) -> dict:
    """Scores of the four MVFS rankers for every feature (higher = better)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    ig = np.zeros(X.shape[1])
    su = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        cuts = mdl_cut_points(X[:, j], y)
        table = _contingency_with_missing_merge(mdl_discretize(X[:, j], cuts), y, len(cuts) + 1)
        ig[j] = info_gain(table)
        su[j] = symmetrical_uncertainty(table)
    return {
        "IG": ig,
        "SU": su,
        "RLF": relieff_scores(X, y, relieff_neighbors),
        "CO": correlation_scores(X, y),
    }


# ---------------------------------------------------------------------------
# Weka Ranker ordering (port of weka.core.Utils.sort(double[]) + reversal)
# ---------------------------------------------------------------------------


def _weka_sort(values: np.ndarray) -> list[int]:
    a = [float("inf") if np.isnan(v) else float(v) for v in values]
    index = list(range(len(a)))

    def cswap(left, right):
        if a[index[left]] > a[index[right]]:
            index[left], index[right] = index[right], index[left]

    def partition(left, right, pivot):
        right -= 1
        while True:
            left += 1
            while a[index[left]] < pivot:
                left += 1
            right -= 1
            while a[index[right]] > pivot:
                right -= 1
            if left >= right:
                return left
            index[left], index[right] = index[right], index[left]

    def quick(left, right):
        diff = right - left
        if diff <= 0:
            return
        if diff == 1:
            cswap(left, right)
            return
        if diff == 2:
            cswap(left, left + 1)
            cswap(left, right)
            cswap(left + 1, right)
            return
        c = (left + right) // 2
        cswap(left, c)
        cswap(left, right)
        cswap(c, right)
        index[c], index[right - 1] = index[right - 1], index[c]
        center = partition(left, right, a[index[right - 1]])
        index[center], index[right - 1] = index[right - 1], index[center]
        quick(left, center - 1)
        quick(center + 1, right)

    if len(a) > 1:
        quick(0, len(a) - 1)
    return index


def weka_ranking(scores: np.ndarray) -> list[int]:
    """Feature indices best-to-worst exactly as Weka's Ranker orders them."""
    return _weka_sort(np.asarray(scores))[::-1]


def top_n_sets(scores: dict, n_top: int) -> dict:
    """{ranker: set of the top-N feature indices}."""
    return {name: set(weka_ranking(s)[:n_top]) for name, s in scores.items()}


def vote_counts(scores: dict, n_top: int, n_features: int) -> np.ndarray:
    votes = np.zeros(n_features, dtype=int)
    for chosen in top_n_sets(scores, n_top).values():
        votes[list(chosen)] += 1
    return votes


def mean_rank(scores: dict, n_features: int) -> np.ndarray:
    ranks = np.zeros(n_features)
    for s in scores.values():
        ranks[weka_ranking(s)] += np.arange(n_features)
    return ranks / len(scores)


# ---------------------------------------------------------------------------
# Selector
# ---------------------------------------------------------------------------


class MajorityVoteSelector(SelectorMixin, BaseEstimator):
    """MVFS: select features nominated by at least ``min_votes`` of four top-N rankers.

    If no feature reaches the threshold, the single feature with the best mean rank over
    the four rankers is kept (documented choice, not in the paper).
    """

    def __init__(self, n_top: int = 8, min_votes: int = 3, relieff_neighbors: int = 10):
        self.n_top = n_top
        self.min_votes = min_votes
        self.relieff_neighbors = relieff_neighbors

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.scores_ = ranker_scores(X, np.asarray(y), self.relieff_neighbors)
        self.votes_ = vote_counts(self.scores_, self.n_top, X.shape[1])
        mask = self.votes_ >= self.min_votes
        if not mask.any():
            mask[int(np.argmin(mean_rank(self.scores_, X.shape[1])))] = True
            self.fallback_used_ = True
        else:
            self.fallback_used_ = False
        self.mask_ = mask
        return self

    def _get_support_mask(self):
        return self.mask_
