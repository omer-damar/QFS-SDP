"""QFS: QUBO feature selection as a sklearn transformer (Mücke et al. 2023, Algorithm 1).

fit(X, y) on the training fold:
    1. I = importance vector, R = redundancy matrix (quantile-binned MI)
    2. binary search on α until the QUBO optimum selects exactly k features
    3. keep the selected features (get_support)
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin

from qfs_sdp.qubo import importance_vector, redundancy_matrix
from qfs_sdp.solvers import find_alpha_for_k


class QFSSelector(SelectorMixin, BaseEstimator):
    def __init__(
        self,
        k: int = 8,
        n_bins: int = 10,
        redundancy: str = "mutual_info",
        solver: str = "simulated_annealing",
        num_reads: int = 100,
        epsilon: float = 1e-8,
        max_iter: int = 30,
        seed: int = 42,
    ):
        self.k = k
        self.n_bins = n_bins
        self.redundancy = redundancy
        self.solver = solver
        self.num_reads = num_reads
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.importance_ = importance_vector(X, y, self.n_bins)
        self.redundancy_ = redundancy_matrix(X, self.n_bins, self.redundancy)
        kw = {"num_reads": self.num_reads, "seed": self.seed}
        if self.solver != "simulated_annealing":
            kw = {}
        res = find_alpha_for_k(
            self.importance_,
            self.redundancy_,
            self.k,
            method=self.solver,
            max_iter=self.max_iter,
            epsilon=self.epsilon,
            **kw,
        )
        self.alpha_ = res.alpha
        self.energy_ = res.solution.energy
        self.history_ = res.history
        self.mask_ = res.solution.x.astype(bool)
        return self

    def _get_support_mask(self):
        return self.mask_
