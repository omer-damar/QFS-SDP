"""Configuration loading for experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = ("seed", "datasets", "paths", "cv", "classifiers", "fs_methods")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and check that required top-level keys exist."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Config is missing required keys: {missing}")
    return cfg
