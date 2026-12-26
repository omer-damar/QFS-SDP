"""Tests for the QUBO formulation, solvers and the QFS selector."""

import numpy as np
import pytest

from qfs_sdp.fs_qfs import QFSSelector
from qfs_sdp.qubo import energy, importance_vector, qubo_matrix, redundancy_matrix
from qfs_sdp.solvers import brute_force, find_alpha_for_k, simulated_annealing, to_bqm


def _random_problem(n=10, seed=0):
    rng = np.random.default_rng(seed)
    I = rng.random(n)
    A = rng.random((n, n))
    R = (A + A.T) / 2
    np.fill_diagonal(R, 0)
    return I, R


def test_energy_equals_paper_objective():
    I, R = _random_problem(6)
    alpha = 0.37
    Q = qubo_matrix(I, R, alpha, epsilon=0)
    x = np.array([1, 0, 1, 1, 0, 1])
    direct = -alpha * (I @ x) + (1 - alpha) * (x @ R @ x)  # Eq. 2, double sum over i,j
    assert energy(Q, x) == pytest.approx(direct)


def test_bqm_energy_matches_matrix():
    I, R = _random_problem(7)
    Q = qubo_matrix(I, R, 0.5)
    x = np.array([1, 1, 0, 0, 1, 0, 1])
    assert to_bqm(Q).energy({i: int(v) for i, v in enumerate(x)}) == pytest.approx(energy(Q, x))


def test_alpha_extremes():
    I, R = _random_problem(8)
    assert brute_force(qubo_matrix(I, R, 1.0)).x.sum() == 8  # only importance → all
    assert brute_force(qubo_matrix(I, R, 0.0)).x.sum() <= 1  # only redundancy → ≤ 1


def test_epsilon_mu_excludes_zero_importance_features():
    I, R = _random_problem(6)
    I[2] = 0.0
    x = brute_force(qubo_matrix(I, R, 1.0)).x
    assert x[2] == 0 and x.sum() == 5


def test_sa_is_near_exact_on_small_problems():
    """SA is a heuristic: it must never beat the exact optimum and should hit it almost
    always. (On some instances the global optimum has a very narrow basin; that gap is
    measured as part of AS2, not hidden here.)"""
    hits, total = 0, 0
    for seed in range(30):
        I, R = _random_problem(12, seed)
        for alpha in (0.3, 0.6, 0.9):
            Q = qubo_matrix(I, R, alpha)
            e_sa = simulated_annealing(Q, num_reads=100, seed=seed).energy
            e_bf = brute_force(Q).energy
            assert e_sa >= e_bf - 1e-9
            hits += e_sa <= e_bf + 1e-9
            total += 1
    assert hits / total >= 0.9


def test_qaoa_small_problem_finds_optimum():
    from qfs_sdp.solvers import qaoa

    I, R = _random_problem(4, 1)
    Q = qubo_matrix(I, R, 0.7)
    bf = brute_force(Q)
    res = qaoa(Q, reps=2, maxiter=150, shots=2048, seed=0)
    assert res.energy == pytest.approx(bf.energy)  # best sample among 2048 shots
    assert sum(res.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert 0 < res.probability_of(bf.x) <= 1
    # the expectation can never beat the optimum
    assert res.expected_energy >= bf.energy - 1e-9


def test_qaoa_survives_new_and_parallel_threads():
    """The app (Streamlit) calls QAOA from a new thread on every rerun, sometimes two at once.

    Without the single QAOA worker thread this crashed the whole interpreter on Windows (access
    violation inside Qiskit) on the third run, so a regression ends the test run itself.
    """
    import threading

    from qfs_sdp.solvers import qaoa

    I, R = _random_problem(6, 2)
    Q = qubo_matrix(I, R, 0.7)
    results = []

    def run():
        results.append(qaoa(Q, reps=1, maxiter=30, shots=512, seed=0, n_restarts=1))

    for _ in range(3):  # one after another, each in a fresh thread that then exits
        t = threading.Thread(target=run)
        t.start()
        t.join()
    threads = [threading.Thread(target=run) for _ in range(2)]  # two at the same time
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 5
    assert all((r.x == results[0].x).all() and r.energy == results[0].energy for r in results)


@pytest.mark.parametrize("k", [1, 3, 5, 8])
def test_alpha_search_hits_k(k):
    I, R = _random_problem(10, 3)
    res = find_alpha_for_k(I, R, k, method="brute_force")
    assert res.n_selected == k
    assert 0 < res.alpha < 1


def test_mi_estimates_and_selector():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    strong = y * 2.0 + rng.normal(scale=0.5, size=n)
    X = np.column_stack(
        [
            strong,
            strong + rng.normal(scale=0.01, size=n),  # near-copy of the strong feature
            y * 1.0 + rng.normal(scale=1.0, size=n),  # weaker but independent signal
            rng.normal(size=n),  # noise
        ]
    )
    I = importance_vector(X, y)
    R = redundancy_matrix(X)
    assert I[0] > I[3] and R[0, 1] > R[0, 2]
    sel = QFSSelector(k=2, solver="brute_force").fit(X, y)
    support = sel.get_support()
    # QFS keeps one of the two copies and the independent feature, not both copies
    assert support.sum() == 2 and support[2] and support[0] != support[1]
