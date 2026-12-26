"""Tests for selection frequency and stability."""

import pandas as pd
import pytest

from qfs_sdp.selection_analysis import (
    FAMILIES,
    family_share,
    jaccard,
    selection_frequency,
    selections,
    stability,
)


def _folds():
    rows = []
    for fold, feats in enumerate(["a|b", "a|c", "a|b"]):
        for clf in ("lr", "nb"):
            rows.append({"dataset": "D", "fs_method": "qfs", "fold": fold,
                         "classifier": clf, "features": feats})  # fmt: skip
    return pd.DataFrame(rows)


def test_frequency_and_stability():
    sel = selections(_folds())
    assert len(sel) == 3  # one classifier per fold
    freq = selection_frequency(sel, {"D": ["a", "b", "c", "d"]}).set_index("feature")
    assert freq.loc["a", "frequency"] == 1.0
    assert freq.loc["b", "frequency"] == pytest.approx(2 / 3)
    assert freq.loc["d", "frequency"] == 0.0
    st = stability(sel).iloc[0]
    # pairs: {ab,ac}=1/3, {ab,ab}=1, {ac,ab}=1/3
    assert st.jaccard == pytest.approx((1 / 3 + 1 + 1 / 3) / 3)
    assert family_share(freq.reset_index()).sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_jaccard_and_families():
    assert jaccard(frozenset("ab"), frozenset("bc")) == pytest.approx(1 / 3)
    assert FAMILIES["loc"] == "Boyut" and FAMILIES["HALSTEAD_VOLUME"] == "Halstead"
