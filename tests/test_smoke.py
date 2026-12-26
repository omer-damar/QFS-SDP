"""Smoke tests: package imports and config loads."""

from pathlib import Path

import pytest

import qfs_sdp
from qfs_sdp.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_package_version():
    assert qfs_sdp.__version__


def test_config_loads():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg["datasets"] == ["CM1", "KC1", "PC1", "JM1"]
    assert cfg["cv"] == {"n_splits": 2, "n_repeats": 5}


def test_config_missing_key(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(bad)
