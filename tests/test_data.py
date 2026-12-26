"""Tests for dataset loading."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qfs_sdp.data import (
    DATASETS,
    PROMISE_COLUMNS,
    SOURCES,
    canonicalize_promise_columns,
    encode_labels,
    load_dataset,
    verify_file,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Borandag et al. (2019), Table 1: (modules, defective)
PAPER_TABLE1 = {"CM1": (498, 49), "JM1": (10885, 2106), "KC1": (2109, 326), "PC1": (1109, 77)}


def _have(version):
    return all((RAW / f.relpath).exists() for f in SOURCES[version].values())


def test_encode_labels_variants():
    s = pd.Series([b"true", b"false", "Y", "N", " yes "])
    assert encode_labels(s).tolist() == [1, 0, 1, 0, 1]


def test_encode_labels_unknown_raises():
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["maybe"]))


def test_verify_file_detects_mismatch(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x")
    with pytest.raises(ValueError):
        verify_file(p, "0" * 64)


@pytest.mark.skipif(not _have("promise"), reason="raw PROMISE files missing")
@pytest.mark.parametrize("name", DATASETS)
def test_promise_matches_paper_table1(name):
    X, y = load_dataset(name, "promise", RAW)
    n, n_def = PAPER_TABLE1[name]
    assert len(y) == n
    assert int(y.sum()) == n_def
    assert X.shape[1] == 21


@pytest.mark.skipif(not _have("promise"), reason="raw PROMISE files missing")
def test_promise_columns_identical_across_datasets():
    cols = [tuple(load_dataset(n, "promise", RAW)[0].columns) for n in DATASETS]
    assert all(c == PROMISE_COLUMNS for c in cols)


def test_canonicalize_handles_case_and_order():
    shuffled = [c.upper() for c in reversed(PROMISE_COLUMNS)]
    X = pd.DataFrame([range(len(shuffled))], columns=shuffled)
    out = canonicalize_promise_columns(X)
    assert tuple(out.columns) == PROMISE_COLUMNS
    assert out["loc"].iloc[0] == len(shuffled) - 1


@pytest.mark.skipif(not _have("mdp_clean_d2"), reason="raw MDP files missing")
@pytest.mark.parametrize("name", DATASETS)
def test_clean_version_has_no_duplicates_or_missing(name):
    X, y = load_dataset(name, "mdp_clean_d2", RAW)
    assert not X.isna().any().any()
    assert not X.assign(y=y).duplicated().any()
    assert set(np.unique(y)) == {0, 1}
