"""AS2: solution quality and run time of QUBO solvers (brute force, SA, QAOA).

Part 1 -- QAOA proof of concept: the dataset's features are pre-filtered to the n_q most
important (MI with the label), giving an n_q-qubit QUBO. For several α (those that make the
exact optimum select k = 2..6 features) the problem is solved by brute force (exact), simulated
annealing and QAOA with reps = 1, 2, 3.

Part 2 -- SA on the full problems: for every 21-feature dataset, SA (as used in all experiments)
is compared with the exact optimum at the α values QFS actually uses (k = 4, 8, 12).

Reported per solver call: energy, optimality gap (energy - exact optimum, 0 = optimal), whether
the selected set equals the optimum, time; for QAOA also P(optimum) = probability of measuring
the optimal bitstring, compared with 1 / 2^n for random guessing.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from qfs_sdp.qubo import importance_vector, qubo_matrix, redundancy_matrix
from qfs_sdp.solvers import brute_force, find_alpha_for_k, qaoa, simulated_annealing


def _timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t


def qaoa_study(
    X: np.ndarray,
    y: np.ndarray,
    n_qubits: int,
    ks=(2, 3, 4, 5, 6),
    reps_list=(1, 2, 3),
    n_bins: int = 10,
    num_reads: int = 100,
    maxiter: int = 300,
    shots: int = 4096,
    seed: int = 42,
    n_restarts: int = 3,
    feature_names=None,
) -> pd.DataFrame:
    I_full = importance_vector(X, y, n_bins)
    keep = np.argsort(-I_full, kind="stable")[:n_qubits]
    imp = I_full[keep]
    R = redundancy_matrix(X[:, keep], n_bins)
    rows = []
    for k in ks:
        search = find_alpha_for_k(imp, R, k, method="brute_force")
        alpha = search.alpha
        Q = qubo_matrix(imp, R, alpha)
        bf, t_bf = _timed(brute_force, Q)
        base = {"n_qubits": n_qubits, "k_target": k, "alpha": alpha,
                "e_opt": bf.energy, "k_opt": int(bf.x.sum())}  # fmt: skip
        names = None if feature_names is None else [feature_names[i] for i in keep]
        chosen = "|".join(names[i] for i in np.flatnonzero(bf.x)) if names else ""
        rows.append({**base, "solver": "brute_force", "reps": 0, "energy": bf.energy,
                     "gap": 0.0, "is_optimal": True, "time_s": t_bf, "p_opt": 1.0,
                     "selected": chosen})  # fmt: skip
        sa, t_sa = _timed(simulated_annealing, Q, num_reads=num_reads, seed=seed)
        rows.append({**base, "solver": "simulated_annealing", "reps": 0, "energy": sa.energy,
                     "gap": sa.energy - bf.energy, "is_optimal": bool((sa.x == bf.x).all()),
                     "time_s": t_sa, "p_opt": np.nan, "selected": ""})  # fmt: skip
        for reps in reps_list:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                qa, t_qa = _timed(
                    qaoa, Q, reps=reps, maxiter=maxiter, shots=shots, seed=seed,
                    n_restarts=n_restarts,
                )  # fmt: skip
            rows.append({**base, "solver": "qaoa", "reps": reps, "energy": qa.energy,
                         "gap": qa.energy - bf.energy, "is_optimal": bool((qa.x == bf.x).all()),
                         "time_s": t_qa, "p_opt": qa.probability_of(bf.x),
                         "n_evals": qa.n_evals, "expected_energy": qa.expected_energy,
                         # <E>_QAOA / E_opt (E_opt < 0, empty set = 0): 1 = always optimal,
                         # 0 = no better than selecting nothing
                         "approx_ratio": qa.expected_energy / bf.energy,
                         "selected": ""})  # fmt: skip
    df = pd.DataFrame(rows)
    df["p_random"] = 1.0 / 2**n_qubits
    return df


def sa_robustness(
    X: np.ndarray,
    y: np.ndarray,
    ks=(4, 8, 12),
    n_bins: int = 10,
    num_reads: int = 100,
    heavy_reads: int = 10_000,
    heavy_seeds=(1, 2, 3, 4, 5),
    seed: int = 42,
) -> pd.DataFrame:
    """For problems too large for brute force (e.g. 37 features): does a 100x stronger SA
    (more reads, several seeds) ever find a lower energy than the SA used in the experiments?"""
    imp = importance_vector(X, y, n_bins)
    R = redundancy_matrix(X, n_bins)
    rows = []
    for k in ks:
        search = find_alpha_for_k(imp, R, k, num_reads=num_reads, seed=seed)
        Q = qubo_matrix(imp, R, search.alpha)
        base = simulated_annealing(Q, num_reads=num_reads, seed=seed)
        heavy = [simulated_annealing(Q, num_reads=heavy_reads, seed=s) for s in heavy_seeds]
        best = min(heavy, key=lambda s: s.energy)
        rows.append({"n_features": X.shape[1], "k_target": k, "alpha": search.alpha,
                     "e_sa_used": base.energy, "e_sa_heavy_best": best.energy,
                     "heavy_found_lower": bool(best.energy < base.energy - 1e-12),
                     "same_set": bool((best.x == base.x).all())})  # fmt: skip
    return pd.DataFrame(rows)


def sa_vs_exact(
    X: np.ndarray,
    y: np.ndarray,
    ks=(4, 8, 12),
    n_bins: int = 10,
    num_reads: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """SA vs brute force on the full (≤ 22 feature) problem at QFS's own α for each k."""
    imp = importance_vector(X, y, n_bins)
    R = redundancy_matrix(X, n_bins)
    rows = []
    for k in ks:
        search = find_alpha_for_k(imp, R, k, num_reads=num_reads, seed=seed)
        Q = qubo_matrix(imp, R, search.alpha)
        sa, t_sa = _timed(simulated_annealing, Q, num_reads=num_reads, seed=seed)
        bf, t_bf = _timed(brute_force, Q)
        rows.append({"n_features": X.shape[1], "k_target": k, "alpha": search.alpha,
                     "e_sa": sa.energy, "e_opt": bf.energy, "gap": sa.energy - bf.energy,
                     "same_set": bool((sa.x == bf.x).all()), "k_sa": int(sa.x.sum()),
                     "k_opt": int(bf.x.sum()), "time_sa_s": t_sa, "time_bf_s": t_bf})  # fmt: skip
    return pd.DataFrame(rows)
