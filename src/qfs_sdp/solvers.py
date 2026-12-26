"""QUBO solvers: simulated annealing (dwave-neal), brute force, and the QFS α search.

Türkçe özet:
    * Simulated annealing (benzetimli tavlama): Rastgele bir anahtar kümesiyle başlar, tek tek
      anahtarları çevirir. Başta "sıcak"tır, kötü hamleleri de kabul eder (yerel çukurlardan
      kaçmak için). Soğudukça yalnızca iyileştiren hamleleri kabul eder. Kuantum tavlayıcının
      (D-Wave) klasik bilgisayardaki karşılığıdır. Ana çözücümüz bu.
    * Brute force: 2^n olasılığın hepsini dener. Kesin en iyi çözüm, ama yalnızca küçük n'de mümkün.
      Diğer çözücüleri doğrulamak için.
    * α araması (Mücke ve ark. 2023, Algoritma 1): α arttıkça seçilen metrik sayısı artar.
      İkili arama ile tam k metrik seçtiren α bulunur.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import dimod
import numpy as np
from neal import SimulatedAnnealingSampler

from qfs_sdp.qubo import energy, qubo_matrix

BRUTE_FORCE_MAX_N = 22
# All QAOA runs go through one long-lived worker thread. On Windows, Qiskit (1.x / Aer) crashes
# the interpreter with an access violation when QAOA runs in a new thread after an earlier run's
# thread has exited, or in two threads at once; Streamlit starts a new thread for every rerun.
# One worker also keeps the global algorithm_globals.random_seed from being shared by two runs.
_QAOA_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qaoa")


@dataclass
class Solution:
    x: np.ndarray
    energy: float


def to_bqm(Q: np.ndarray) -> dimod.BinaryQuadraticModel:
    """Symmetric Q → BQM with linear Q_ii and quadratic (Q_ij + Q_ji) for i < j."""
    n = Q.shape[0]
    linear = {i: float(Q[i, i]) for i in range(n)}
    quadratic = {
        (i, j): float(Q[i, j] + Q[j, i])
        for i in range(n)
        for j in range(i + 1, n)
        if Q[i, j] + Q[j, i] != 0
    }
    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def simulated_annealing(Q: np.ndarray, num_reads: int = 100, seed: int = 42) -> Solution:
    """Lowest-energy sample from dwave-neal simulated annealing."""
    sampleset = SimulatedAnnealingSampler().sample(to_bqm(Q), num_reads=num_reads, seed=seed)
    best = sampleset.first
    x = np.array([best.sample[i] for i in range(Q.shape[0])], dtype=int)
    return Solution(x, energy(Q, x))


def brute_force(Q: np.ndarray, chunk: int = 1 << 16) -> Solution:
    """Exact minimum over all 2^n binary vectors (n ≤ BRUTE_FORCE_MAX_N).

    Ties are broken by the smallest integer code (deterministic).
    """
    n = Q.shape[0]
    if n > BRUTE_FORCE_MAX_N:
        raise ValueError(f"brute force limited to n ≤ {BRUTE_FORCE_MAX_N}, got {n}")
    bits = 1 << np.arange(n)
    best_e, best_code = np.inf, 0
    for start in range(0, 1 << n, chunk):
        codes = np.arange(start, min(start + chunk, 1 << n))
        B = ((codes[:, None] & bits) > 0).astype(float)
        e = energy(Q, B)
        i = int(np.argmin(e))
        if e[i] < best_e - 1e-12:
            best_e, best_code = float(e[i]), int(codes[i])
    x = ((best_code & bits) > 0).astype(int)
    return Solution(x, energy(Q, x))


@dataclass
class QAOAResult(Solution):
    """QAOA outcome: best sampled solution plus the measured distribution."""

    probabilities: dict  # bitstring (x_0 ... x_{n-1}) -> probability
    n_evals: int
    expected_energy: float  # Σ_x p(x)·E(x) with the original Q (measured distribution)

    def probability_of(self, x: np.ndarray) -> float:
        return float(self.probabilities.get("".join(str(int(v)) for v in x), 0.0))


def qaoa(
    Q: np.ndarray,
    reps: int = 1,
    maxiter: int = 200,
    shots: int = 4096,
    seed: int = 42,
    normalize: bool = True,
    n_restarts: int = 3,
) -> QAOAResult:
    """QAOA on the Qiskit Aer simulator (proof of concept, n ≲ 12 qubits).

    Türkçe özet: Her metrik bir kubit. Devre, QUBO enerjisini "maliyet" kapılarına ve tüm
    kubitleri karıştıran "mixer" kapılarına çevirir; bu çift ``reps`` kez tekrarlanır. Klasik
    bir optimizasyon algoritması (COBYLA) kapı açılarını, ölçülen ortalama enerjiyi düşürecek
    şekilde ayarlar. Sonunda devre ölçülür; en düşük enerjili ölçüm sonucu çözüm kabul edilir.

    Every run executes on the same worker thread, one at a time (see ``_QAOA_WORKER``).
    """
    job = _QAOA_WORKER.submit(_qaoa, Q, reps, maxiter, shots, seed, normalize, n_restarts)
    return job.result()


def _qaoa(
    Q: np.ndarray, reps: int, maxiter: int, shots: int, seed: int, normalize: bool, n_restarts: int
) -> QAOAResult:
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2
    from qiskit_algorithms import QAOA
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_algorithms.utils import algorithm_globals
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.algorithms import MinimumEigenOptimizer

    n = Q.shape[0]
    algorithm_globals.random_seed = seed
    # Scale to max |Q_ij| = 1: same minimiser, but rotation angles act on an O(1) energy scale
    # (QFS energies are ~0.01-0.1, which would make the cost layer nearly ineffective).
    Qs = Q / np.abs(Q).max() if normalize and np.abs(Q).max() > 0 else Q
    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(f"x{i}")
    qp.minimize(
        linear=np.diag(Qs).tolist(),
        quadratic={(i, j): float(Qs[i, j] + Qs[j, i]) for i in range(n) for j in range(i + 1, n)},
    )
    pm = generate_preset_pass_manager(
        optimization_level=1, backend=AerSimulator(seed_simulator=seed)
    )
    rng = np.random.default_rng(seed)
    evals = {"n": 0}

    def _count(*_):
        evals["n"] += 1

    # Starting angles: restart 0 = linear ramp (TQA-style, mimics an annealing schedule:
    # gamma grows, beta shrinks), further restarts are random. Keep the lowest expectation.
    ramp = (np.arange(1, reps + 1) - 0.5) / reps * 0.75
    starts = [np.concatenate([ramp[::-1], ramp])]  # qiskit order: betas then gammas
    starts += [rng.uniform(-np.pi, np.pi, 2 * reps) for _ in range(max(0, n_restarts - 1))]
    best = None
    for i, x0 in enumerate(starts):
        algo = QAOA(
            sampler=SamplerV2(seed=seed + i, default_shots=shots),
            optimizer=COBYLA(maxiter=maxiter),
            reps=reps,
            initial_point=x0,
            transpiler=pm,
            callback=_count,
        )
        res = MinimumEigenOptimizer(algo).solve(qp)
        if best is None or res.min_eigen_solver_result.optimal_value < best.optimal_value:
            best = res.min_eigen_solver_result
    mer = best
    # measured distribution; Qiskit bitstrings are little-endian (qubit 0 is the last char)
    probs: dict = {}
    for bits, p in mer.eigenstate.items():
        key = bits[::-1] if isinstance(bits, str) else format(int(bits), f"0{n}b")[::-1]
        probs[key] = probs.get(key, 0.0) + float(p)
    sampled = np.array([[int(c) for c in key] for key in probs])
    e = energy(Q, sampled)
    x = sampled[int(np.argmin(e))]  # best measured bitstring
    # Note: mer.optimal_value is the Ising expectation *without* the QUBO→Ising offset,
    # so the expected energy is computed here from the measured distribution instead.
    p = np.array(list(probs.values()))
    expected = float(np.sum(p * e) / p.sum())
    return QAOAResult(x, energy(Q, x), probs, evals["n"], expected)


def solve(Q: np.ndarray, method: str = "simulated_annealing", **kw) -> Solution:
    if method == "simulated_annealing":
        return simulated_annealing(Q, **kw)
    if method == "brute_force":
        return brute_force(Q)
    if method == "qaoa":
        return qaoa(Q, **kw)
    raise KeyError(f"Unknown solver {method!r}")


@dataclass
class AlphaSearchResult:
    alpha: float
    solution: Solution
    n_selected: int
    history: list  # (alpha, n_selected, energy) per solver call


def find_alpha_for_k(
    importance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
    method: str = "simulated_annealing",
    max_iter: int = 30,
    epsilon: float = 1e-8,
    mu: float | None = None,
    **solver_kw,
) -> AlphaSearchResult:
    """Binary search on α ∈ [0, 1] until the optimum selects exactly k features.

    If k is not hit within ``max_iter`` calls (possible with a heuristic solver), the
    solution whose size is closest to k is returned; ties prefer fewer features.
    """
    lo, hi = 0.0, 1.0
    history = []
    best = None
    for _ in range(max_iter):
        alpha = (lo + hi) / 2.0
        Q = qubo_matrix(importance, redundancy, alpha, epsilon, mu)
        sol = solve(Q, method, **solver_kw)
        size = int(sol.x.sum())
        history.append((alpha, size, sol.energy))
        key = (abs(size - k), size)
        if best is None or key < best[0]:
            best = (key, alpha, sol, size)
        if size == k:
            break
        if size < k:
            lo = alpha
        else:
            hi = alpha
    _, alpha, sol, size = best
    return AlphaSearchResult(alpha, sol, size, history)
