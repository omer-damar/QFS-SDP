"""QUBO formulation of feature selection (Mücke et al. 2023, Quantum Machine Intelligence 5:11).

Türkçe özet:
    Her metrik için bir anahtar x_i ∈ {0, 1} var (1 = seç). Enerji fonksiyonu
        Q(x, α) = -α · Σ_i I_i x_i  +  (1 - α) · Σ_{i,j} R_ij x_i x_j
    I_i  = metrik ile etiket arasındaki karşılıklı bilgi (önem, ödül: enerjiyi düşürür)
    R_ij = iki metrik arasındaki karşılıklı bilgi (tekrar, ceza: enerjiyi artırır)
    α    = terazi: α=1 → hepsini seç, α=0 → hiçbirini (ya da tek birini) seç.
    En düşük enerjili x, "önemli ama birbirini tekrar etmeyen" metrik kümesidir.

Matrix form (Eq. 13-14):  Q(x, α) = xᵀ Q(α) x,  Q_ij(α) = R_ij − α (R_ij + δ_ij I_i).
ε/μ rule (Eq. 18): if α·I_i < ε then Q_ii := μ > 0 (features with ~zero importance are
never selected). Following the paper's experiments, ε = 1e-8 and μ = max_ij Q_ij(α).
"""

from __future__ import annotations

import numpy as np

from qfs_sdp.fs_classic import binned_codes, mutual_info_discrete


def importance_vector(X: np.ndarray, y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """I_i = MI(feature_i; y) on quantile bins (Eq. 3, 7)."""
    codes = binned_codes(np.asarray(X, dtype=float), n_bins)
    y = np.asarray(y)
    return np.array([mutual_info_discrete(codes[:, i], y) for i in range(codes.shape[1])])


def redundancy_matrix(X: np.ndarray, n_bins: int = 10, kind: str = "mutual_info") -> np.ndarray:
    """R_ij = MI(feature_i; feature_j) on quantile bins (Eq. 4, 8), or |Pearson|; R_ii = 0."""
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    if kind == "pearson":
        with np.errstate(invalid="ignore", divide="ignore"):
            R = np.abs(np.corrcoef(X, rowvar=False))
        R = np.nan_to_num(R)
    elif kind == "mutual_info":
        codes = binned_codes(X, n_bins)
        R = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                R[i, j] = R[j, i] = mutual_info_discrete(codes[:, i], codes[:, j])
    else:
        raise KeyError(f"Unknown redundancy kind {kind!r}")
    np.fill_diagonal(R, 0.0)
    return R


def qubo_matrix(
    importance: np.ndarray,
    redundancy: np.ndarray,
    alpha: float,
    epsilon: float = 1e-8,
    mu: float | None = None,
) -> np.ndarray:
    """Symmetric QUBO matrix Q(α, ε, μ) of Eq. 14 and 18. μ=None → max_ij Q_ij(α)."""
    I = np.asarray(importance, dtype=float)
    R = np.asarray(redundancy, dtype=float)
    Q = R - alpha * (R + np.diag(I))
    mu_val = float(Q.max()) if mu is None else float(mu)
    if mu_val <= 0:  # μ must be positive (Eq. 18); happens only if all Q_ij ≤ 0
        mu_val = 1e-6
    small = alpha * I < epsilon
    Q[np.diag_indices_from(Q)] = np.where(small, mu_val, np.diag(Q))
    return Q


def energy(Q: np.ndarray, x: np.ndarray) -> float:
    """xᵀ Q x for a binary vector (or a batch of row vectors)."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return float(x @ Q @ x)
    return np.einsum("bi,ij,bj->b", x, Q, x)
