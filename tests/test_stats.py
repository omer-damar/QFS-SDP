"""Tests for the statistical comparison helpers."""

import numpy as np
import pandas as pd
import pytest

from qfs_sdp.stats import (
    average_ranks,
    friedman,
    holm_vs_control,
    nemenyi_cd,
    nemenyi_pvalues,
    wilcoxon_vs_control,
)


def test_nemenyi_cd_matches_demsar_table():
    # Demšar (2006), Table 5(a): q_0.05 for k=6 is 2.850
    assert nemenyi_cd(6, 12) == pytest.approx(2.850 * np.sqrt(6 * 7 / (6 * 12)), abs=2e-3)
    # k=3: q_0.05 = 2.343
    assert nemenyi_cd(3, 10) == pytest.approx(2.343 * np.sqrt(3 * 4 / 60), abs=2e-3)


def test_friedman_detects_consistent_winner():
    rng = np.random.default_rng(0)
    base = rng.random(15)
    t = pd.DataFrame({"a": base + 0.2, "b": base + 0.1, "c": base})
    r = friedman(t)
    assert r.p_value < 0.001 and r.iman_davenport_p < 0.001
    assert list(average_ranks(t).index) == ["a", "b", "c"]
    assert average_ranks(t)["a"] == pytest.approx(1.0)


def test_friedman_no_difference_for_noise():
    rng = np.random.default_rng(1)
    t = pd.DataFrame(rng.random((12, 4)), columns=list("abcd"))
    assert friedman(t).p_value > 0.05


def test_posthoc_and_control_tests_shapes():
    rng = np.random.default_rng(2)
    base = rng.random(12)
    t = pd.DataFrame({"qfs": base + 0.3, "x": base, "y": base + 0.01 * rng.random(12)})
    p = nemenyi_pvalues(t)
    assert p.shape == (3, 3) and p.loc["qfs", "x"] < 0.05
    h = holm_vs_control(t, "qfs")
    assert set(h.method) == {"x", "y"} and (h.p_holm >= h.p).all()
    w = wilcoxon_vs_control(t, "qfs")
    assert (w.wins == 12).all()
