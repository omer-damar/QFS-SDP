"""Tests for classical feature selectors."""

import math

import numpy as np
import pytest

from qfs_sdp.fs_classic import (
    MISelector,
    ReliefFSelector,
    binned_codes,
    make_rfe,
    mi_with_label,
    mutual_info_discrete,
    quantile_edges,
    relieff_scores,
    top_k_mask,
)


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    X = np.column_stack(
        [
            rng.normal(size=n),  # noise
            y * 2.0 + rng.normal(scale=0.5, size=n),  # strong
            rng.exponential(size=n),  # noise
            y * 1.0 + rng.normal(scale=1.0, size=n),  # weak
        ]
    )
    return X, y


# --- MI ---------------------------------------------------------------------


def test_mi_identical_binary_equals_entropy():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    h = -(0.5 * math.log(0.5) * 2)
    assert mutual_info_discrete(y, y) == pytest.approx(h)


def test_mi_independent_is_zero():
    a = np.array([0, 0, 1, 1])
    b = np.array([0, 1, 0, 1])
    assert mutual_info_discrete(a, b) == pytest.approx(0.0)


def test_quantile_bins_and_constant_feature():
    x = np.arange(100, dtype=float)
    assert len(np.unique(binned_codes(x[:, None], 10))) == 10
    assert len(quantile_edges(np.ones(50), 10)) == 1  # one unique edge -> constant
    X = np.column_stack([np.ones(50), np.arange(50.0)])
    y = (np.arange(50) % 2).astype(int)
    assert mi_with_label(X, y)[0] == pytest.approx(0.0)


def test_mi_selector_ranks_informative_first():
    X, y = _toy()
    sel = MISelector(k=2).fit(X, y)
    assert sel.get_support().tolist() == [False, True, False, True]
    assert sel.transform(X).shape == (len(y), 2)


def test_top_k_ties_keep_lower_index():
    assert top_k_mask(np.array([1.0, 2.0, 2.0, 0.5]), 1).tolist() == [False, True, False, False]


# --- ReliefF: compare with a literal translation of Weka's loops ----------------


def _weka_relieff_reference(X, y, k=10):
    """Direct, loop-based port of Weka 3.8 ReliefFAttributeEval (binary class)."""
    n, p = X.shape
    lo = np.nanmin(X, axis=0)
    hi = np.nanmax(X, axis=0)

    def norm(v, i):
        if np.isnan(lo[i]) or hi[i] == lo[i]:
            return 0.0
        return (v - lo[i]) / (hi[i] - lo[i])

    def difference(i, v1, v2):
        if np.isnan(v1) or np.isnan(v2):
            if np.isnan(v1) and np.isnan(v2):
                return 1.0
            d = norm(v1 if np.isnan(v2) else v2, i)
            return 1.0 - d if d < 0.5 else d
        return abs(norm(v1, i) - norm(v2, i))

    def distance(a, b):
        return sum(difference(i, X[a, i], X[b, i]) for i in range(p))

    w = np.zeros(p)
    for z in range(n):
        karray = {0: [], 1: []}  # lists of [dist, idx]
        for i in range(n):
            if i == z:
                continue
            d = distance(i, z)
            cl = y[i]
            if len(karray[cl]) < k:
                karray[cl].append([d, i])
            else:
                worst = max(range(k), key=lambda j: (karray[cl][j][0], -j))
                if d < karray[cl][worst][0]:
                    karray[cl][worst] = [d, i]
        cl = y[z]
        for c in (0, 1):
            stored = karray[c]
            for _, idx in stored:
                for i in range(p):
                    diff = difference(i, X[z, i], X[idx, i]) / len(stored)
                    w[i] += -diff if c == cl else diff
    return w / n


def test_relieff_matches_weka_reference_with_ties_and_missing():
    rng = np.random.default_rng(3)
    n = 60
    y = (rng.random(n) < 0.35).astype(int)
    X = np.column_stack(
        [
            rng.integers(0, 4, size=n).astype(float),  # many ties
            y + rng.normal(scale=0.3, size=n),
            rng.normal(size=n),
            np.full(n, 5.0),  # constant
        ]
    )
    X[[2, 7, 19], 1] = np.nan
    X[[7, 30], 2] = np.nan
    np.testing.assert_allclose(relieff_scores(X, y, 5, block=7), _weka_relieff_reference(X, y, 5))


def test_relieff_selector_prefers_informative():
    X, y = _toy(200)
    sel = ReliefFSelector(k=1).fit(X, y)
    assert sel.get_support().tolist() == [False, True, False, False]


# --- RFE --------------------------------------------------------------------


def test_rfe_selects_k():
    X, y = _toy()
    rfe = make_rfe(k=2, seed=0).fit(X, y)
    assert rfe.get_support().sum() == 2
    assert rfe.get_support()[1]
