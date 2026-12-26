"""Known-answer check: on synthetic data with planted redundancy, QFS must pick one metric
per information source, while MI top-k (no redundancy term) piles up copies of the
strongest source. This is the mechanism the project relies on, tested where the truth is known.
"""

import numpy as np
import pytest

from qfs_sdp.fs_classic import MISelector
from qfs_sdp.fs_qfs import QFSSelector

GROUPS = {"A": [0, 1, 2, 3], "B": [4, 5], "C": [6], "noise": [7, 8, 9, 10, 11]}


def make_data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    s1 = 1.6 * y + rng.normal(size=n)  # strong source
    s2 = 1.0 * y + rng.normal(size=n)  # medium source
    s3 = 0.8 * y + rng.normal(size=n)  # weaker source
    cols = [s1 + rng.normal(scale=0.05, size=n) for _ in range(4)]  # group A: 4 copies
    cols += [s2 + rng.normal(scale=0.05, size=n) for _ in range(2)]  # group B: 2 copies
    cols += [s3]  # group C
    cols += [rng.normal(size=n) for _ in range(5)]  # pure noise
    return np.column_stack(cols), y


def _groups_of(mask):
    picked = set(np.flatnonzero(mask))
    return {g: len(picked & set(idx)) for g, idx in GROUPS.items()}


@pytest.mark.parametrize("solver", ["brute_force", "simulated_annealing"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qfs_picks_one_metric_per_source(solver, seed):
    X, y = make_data(seed=seed)
    sel = QFSSelector(k=3, solver=solver, seed=seed).fit(X, y)
    assert _groups_of(sel.get_support()) == {"A": 1, "B": 1, "C": 1, "noise": 0}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mi_top_k_piles_up_redundant_copies(seed):
    X, y = make_data(seed=seed)
    sel = MISelector(k=3).fit(X, y)
    g = _groups_of(sel.get_support())
    assert g["A"] >= 2 and g["noise"] == 0
