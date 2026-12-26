"""Dataset download, verification and loading for NASA defect data (CM1, JM1, KC1, PC1).

Two versions are supported:

* ``promise``      -- original PROMISE files (21 metrics). Used by Borandag et al. (2019);
                      row and class counts match their Table 1. Used for the replication track.
* ``mdp_clean_d2`` -- NASA MDP cleaned by Shepperd et al. (2013), version D''.
                      Used for the main comparison track.

Missing values are kept as NaN; imputation happens inside the training pipeline.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

DATASETS = ("CM1", "JM1", "KC1", "PC1")

_PROMISE_URL = "http://promise.site.uottawa.ca/SERepository/datasets/{}.arff"
_MDP_URL = (
    "https://raw.githubusercontent.com/klainfo/NASADefectDataset/master/"
    "CleanedData/MDP/D%27%27/{}.arff"
)


@dataclass(frozen=True)
class RawFile:
    """A raw dataset file with its source URL and expected SHA-256 checksum."""

    relpath: str
    url: str
    sha256: str


SOURCES: dict[str, dict[str, RawFile]] = {
    "promise": {
        "CM1": RawFile(
            "promise/cm1.arff",
            _PROMISE_URL.format("cm1"),
            "ee0109ea88181a0d3ef9849bec65411d2d646d0769d2a9576aecc1111e9f85ef",
        ),
        "JM1": RawFile(
            "promise/jm1.arff",
            _PROMISE_URL.format("jm1"),
            "8f3795e84e8755f1b21b4820c9f3286e60843d3f0a9751c595e0c47e786a7b52",
        ),
        "KC1": RawFile(
            "promise/kc1.arff",
            _PROMISE_URL.format("kc1"),
            "fe0ea9ab3977bf3d2411dc72eefed2462ef4bf750a77668bdcf2acbb351c521d",
        ),
        "PC1": RawFile(
            "promise/pc1.arff",
            _PROMISE_URL.format("pc1"),
            "a22470def91454aa442e54104e2856c53725e8c9108bdfaac867504982483f97",
        ),
    },
    "mdp_clean_d2": {
        "CM1": RawFile(
            "mdp_clean_d2/CM1.arff",
            _MDP_URL.format("CM1"),
            "870f523699f25bb78c1b6dab73961be8380cd73f3fd41fefe961c65048876a79",
        ),
        "JM1": RawFile(
            "mdp_clean_d2/JM1.arff",
            _MDP_URL.format("JM1"),
            "579060380b8d8cb1d9d9414ebf2eb742c9c90faf491ff1182e2c15bb2aaac022",
        ),
        "KC1": RawFile(
            "mdp_clean_d2/KC1.arff",
            _MDP_URL.format("KC1"),
            "5cea7a3e02ff9954a74b3ef29ad895afaacff82a8c9cf63c8b90023d497a4ca8",
        ),
        "PC1": RawFile(
            "mdp_clean_d2/PC1.arff",
            _MDP_URL.format("PC1"),
            "9d1dd98f7f121206813cc0be4fcbc9fe4502ca42cca882e697bb300109046f21",
        ),
    },
}

# Canonical PROMISE column names and order (as in cm1/jm1/kc1.arff). pc1.arff uses
# upper-case Halstead names (N, V, L, ...) and a different order; it is mapped onto this.
PROMISE_COLUMNS = (
    "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
    "lOCode", "lOComment", "lOBlank", "locCodeAndComment",
    "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "branchCount",
)  # fmt: skip

_POSITIVE = {"true", "y", "yes", "1"}
_NEGATIVE = {"false", "n", "no", "0"}


def sha256_of(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: str | Path, expected_sha256: str) -> None:
    """Raise ValueError if the file's checksum differs from the expected one."""
    actual = sha256_of(path)
    if actual != expected_sha256:
        raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected_sha256}")


def download_raw(raw_dir: str | Path, version: str, force: bool = False) -> list[Path]:
    """Download missing raw files for a data version and verify their checksums."""
    out = []
    for raw in SOURCES[version].values():
        path = Path(raw_dir) / raw.relpath
        if force or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(raw.url, path)  # noqa: S310 (fixed, known URLs)
        verify_file(path, raw.sha256)
        out.append(path)
    return out


def encode_labels(values: pd.Series) -> np.ndarray:
    """Map defect labels (true/false, Y/N, bytes or str) to 1 (defective) / 0."""
    text = values.map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.strip()
    text = text.str.lower()
    unknown = set(text) - _POSITIVE - _NEGATIVE
    if unknown:
        raise ValueError(f"Unknown label values: {sorted(unknown)}")
    return text.isin(_POSITIVE).to_numpy(dtype=int)


def load_dataset(
    name: str, version: str, raw_dir: str | Path = "data/raw"
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load one dataset as (X, y). The label is the last ARFF attribute; y is 0/1."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}; expected one of {DATASETS}")
    raw = SOURCES[version][name]
    path = Path(raw_dir) / raw.relpath
    verify_file(path, raw.sha256)
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    label_col = df.columns[-1]
    y = encode_labels(df[label_col])
    X = df.drop(columns=label_col).astype(float)
    if version == "promise":
        X = canonicalize_promise_columns(X)
    return X, y


def canonicalize_promise_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Rename PROMISE columns case-insensitively to PROMISE_COLUMNS and reorder them."""
    lookup = {c.lower(): c for c in PROMISE_COLUMNS}
    if len(lookup) != len(PROMISE_COLUMNS):
        raise RuntimeError("PROMISE_COLUMNS are not unique case-insensitively")
    renamed = {c: lookup.get(c.lower()) for c in X.columns}
    missing = [c for c, new in renamed.items() if new is None]
    if missing or len(set(renamed.values())) != len(PROMISE_COLUMNS):
        raise ValueError(f"Unexpected PROMISE columns: {list(X.columns)}")
    return X.rename(columns=renamed)[list(PROMISE_COLUMNS)]


def export_processed(
    version: str, raw_dir: str | Path = "data/raw", out_dir: str | Path = "data/processed"
) -> list[Path]:
    """Write each dataset as CSV (features + 'defective' 0/1 column) for inspection."""
    paths = []
    for name in DATASETS:
        X, y = load_dataset(name, version, raw_dir)
        out = Path(out_dir) / version / f"{name}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        X.assign(defective=y).to_csv(out, index=False)
        paths.append(out)
    return paths
