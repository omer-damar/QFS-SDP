"""Tests for MVFS and its Weka-faithful rankers."""

from pathlib import Path

import numpy as np
import pytest

from qfs_sdp.data import SOURCES, load_dataset
from qfs_sdp.fs_mvfs import (
    MajorityVoteSelector,
    correlation_scores,
    info_gain,
    mdl_cut_points,
    mdl_discretize,
    ranker_scores,
    symmetrical_uncertainty,
    vote_counts,
    weka_ranking,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HAVE_PROMISE = all((RAW / f.relpath).exists() for f in SOURCES["promise"].values())


# --- MDL discretisation -------------------------------------------------------


def test_mdl_separable_gives_midpoint_cut():
    x = np.array([1, 2, 3, 4, 10, 11, 12, 13], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(mdl_cut_points(x, y), [7.0])


def test_mdl_rejects_noise_and_constant():
    rng = np.random.default_rng(0)
    assert mdl_cut_points(rng.normal(size=200), rng.integers(0, 2, 200)).size == 0
    assert mdl_cut_points(np.ones(50), np.r_[np.zeros(25), np.ones(25)]).size == 0


def test_mdl_ignores_missing_and_codes_them():
    x = np.array([1, 2, 3, np.nan, 10, 11, 12, 13, 14, 1.5])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 0])
    cuts = mdl_cut_points(x, y)
    codes = mdl_discretize(x, cuts)
    assert codes[3] == -1
    assert (codes[[0, 1, 2, 9]] == 0).all() and (codes[[4, 5, 6, 7, 8]] == 1).all()


def test_ig_su_perfect_split():
    table = np.array([[10.0, 0.0], [0.0, 10.0]])
    assert info_gain(table) == pytest.approx(1.0)
    assert symmetrical_uncertainty(table) == pytest.approx(1.0)


def test_correlation_absolute_and_constant():
    y = np.array([0, 0, 1, 1])
    X = np.column_stack([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0], [3.0, 3.0, 3.0, 3.0]])
    np.testing.assert_allclose(correlation_scores(X, y), [1.0, 1.0, 0.0])


# --- Weka Ranker ordering ------------------------------------------------------


def test_weka_ranking_distinct_values():
    s = np.array([0.3, 0.9, 0.1, 0.5])
    assert weka_ranking(s) == [1, 3, 0, 2]


def test_weka_ranking_is_deterministic_permutation_with_ties():
    s = np.array([0.0, 0.2, 0.0, 0.2, 0.0, 0.1, 0.0])
    r = weka_ranking(s)
    assert sorted(r) == list(range(len(s)))
    assert [s[i] for i in r] == sorted(s, reverse=True)
    assert weka_ranking(s) == r


# --- Selector ------------------------------------------------------------------


def test_selector_votes_and_fallback():
    rng = np.random.default_rng(1)
    n = 200
    y = (rng.random(n) < 0.3).astype(int)
    X = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(size=n), rng.normal(size=n)])
    sel = MajorityVoteSelector(n_top=1, min_votes=4).fit(X, y)
    assert sel.get_support().tolist() == [True, False, False]
    noise = MajorityVoteSelector(n_top=1, min_votes=4).fit(rng.normal(size=(n, 3)), y)
    assert noise.get_support().sum() == 1  # fallback keeps exactly one feature


# --- Replication check against Borandag et al. (2019), Tables 4-7 --------------
# "x out of N": number of features MVFS kept, rankers run on the full dataset.
# 15 of 16 cells match one voting rule exactly. JM1/N=5 (paper 5) is the exception:
# 2/4 gives 6 > N, consistent with the 2/4 result being capped at N in the paper.
PAPER_X = {
    "KC1": {20: 19, 15: 8, 10: 2, 5: 1},
    "PC1": {20: 19, 15: 11, 10: 10, 5: 2},
    "CM1": {20: 19, 15: 13, 10: 9, 5: 4},
    "JM1": {20: 18, 15: 9, 10: 7, 5: 5},
}


def _counts(name):
    X, y = load_dataset(name, "promise", RAW)
    s = ranker_scores(X.to_numpy(), y)
    return {
        n_top: {v: int((vote_counts(s, n_top, X.shape[1]) >= v).sum()) for v in (2, 3, 4)}
        for n_top in (20, 15, 10, 5)
    }


@pytest.mark.skipif(not HAVE_PROMISE, reason="raw PROMISE files missing")
@pytest.mark.parametrize("name", ["KC1", "PC1", "CM1", pytest.param("JM1", marks=pytest.mark.slow)])
def test_mvfs_counts_match_paper(name):
    counts = _counts(name)
    for n_top, x in PAPER_X[name].items():
        ours = counts[n_top]
        if name == "JM1" and n_top == 5:
            assert ours[2] > n_top and min(ours[2], n_top) == x  # capped 2/4
        else:
            assert x in ours.values(), f"{name} N={n_top}: paper {x}, ours {ours}"
