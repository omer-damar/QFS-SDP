"""Tests for the replication track (Weka IBk and the A1/A2 runner)."""

import numpy as np
import pandas as pd
import pytest

from qfs_sdp.replication import WekaIBk, compare_with_paper, run_replication, selection_masks


def test_ibk_keeps_all_tied_neighbours():
    # three identical training rows with labels 1, 1, 0 -> majority 1 (sklearn would take one)
    X = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    y = np.array([1, 1, 0, 0])
    clf = WekaIBk().fit(X, y)
    p = clf.predict_proba(np.array([[0.0, 0.0]]))[0]
    n = len(y)
    np.testing.assert_allclose(p, [(1 + 1 / n) / (3 + 2 / n), (2 + 1 / n) / (3 + 2 / n)])
    assert clf.predict(np.array([[0.0, 0.0]]))[0] == 1


def test_ibk_tie_in_distribution_goes_to_first_class():
    X = np.array([[0.0], [0.0], [5.0]])
    y = np.array([0, 1, 1])
    assert WekaIBk().fit(X, y).predict(np.array([[0.0]]))[0] == 0


def test_ibk_uses_training_range_and_missing_rule():
    X = np.array([[0.0, 0.0], [10.0, 1.0]])
    y = np.array([0, 1])
    clf = WekaIBk().fit(X, y)
    # second feature dominates after normalisation by the training range
    assert clf.predict(np.array([[9.0, 0.0]]))[0] == 0
    assert clf.predict(np.array([[np.nan, 1.0]]))[0] == 1


def test_selection_masks_counts():
    scores = {k: np.array([4.0, 3.0, 2.0, 1.0, 0.5]) for k in ("IG", "SU", "RLF", "CO")}
    m = selection_masks(scores, 5)
    assert m[("IG", 5)].sum() == 5 and m[("MVFS_4/4", 5)].sum() == 5
    assert m[("all", "all")].all()


@pytest.mark.parametrize("protocol", ["A1", "A2"])
def test_run_replication_smoke(protocol):
    rng = np.random.default_rng(0)
    n = 120
    y = (rng.random(n) < 0.3).astype(int)
    X = pd.DataFrame(rng.normal(size=(n, 6)) + y[:, None] * np.array([1, 0, 0.5, 0, 0, 0]))
    res = run_replication(X, y, protocol, n_folds=3, seed=0)
    assert set(res.classifier) == {"IBk", "J48", "NB"}
    assert res.gm_w.between(0, 1).all()
    summary = res.groupby(["protocol", "method", "n_top", "classifier"]).gm_w.mean().reset_index()
    summary.insert(0, "dataset", "T")
    paper = pd.DataFrame(
        [{"dataset": "T", "method": "MVFS", "classifier": "NB", "n_top": 5, "gm_paper": 0.8}]
    )
    cmp = compare_with_paper(summary.assign(n_selected=1), paper)
    assert len(cmp) == 1 and cmp.ours_method.iloc[0].startswith("MVFS")
