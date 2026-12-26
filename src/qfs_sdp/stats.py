"""Statistical comparison of methods over blocks (Demšar 2006, JMLR 7:1-30).

Input: a table with one row per block (dataset x classifier) and one column per method,
holding a score where higher is better (e.g. mean AUC over the CV folds).

* Friedman test: do the methods' average ranks differ at all?
  Also the Iman-Davenport F correction (less conservative), as recommended by Demšar.
* Nemenyi post-hoc: all pairs; two methods differ if their average ranks differ by more
  than the critical difference CD = q_alpha * sqrt(k (k+1) / (6 N)).
* Holm step-down vs a control method (here QFS): more powerful when only "control vs the
  rest" matters. z = (R_i - R_c) / sqrt(k (k+1) / (6 N)).

Türkçe özet: Her blokta (veri seti × sınıflandırıcı) yöntemler 1'den k'ya sıralanır (1 = en iyi).
Friedman, "bu sıralar tesadüfen mi böyle?" diye sorar. Fark varsa Nemenyi hangi çiftlerin
farklı olduğunu söyler. CD diyagramında bir çizgiyle bağlanan yöntemler arasında anlamlı fark
yoktur.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats


@dataclass
class FriedmanResult:
    statistic: float
    p_value: float
    iman_davenport_f: float
    iman_davenport_p: float
    n_blocks: int
    n_methods: int


def average_ranks(table: pd.DataFrame) -> pd.Series:
    """Average rank per method (1 = best, ties get the mean rank)."""
    return table.rank(axis=1, ascending=False).mean().sort_values()


def friedman(table: pd.DataFrame) -> FriedmanResult:
    n, k = table.shape
    stat, p = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
    denom = n * (k - 1) - stat
    f = (n - 1) * stat / denom if denom > 0 else float("inf")
    p_f = float(stats.f.sf(f, k - 1, (k - 1) * (n - 1))) if np.isfinite(f) else 0.0
    return FriedmanResult(float(stat), float(p), float(f), p_f, n, k)


def nemenyi_cd(n_methods: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Critical difference of the Nemenyi test (q from the studentized range / sqrt 2)."""
    q = stats.studentized_range.ppf(1 - alpha, n_methods, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_blocks)))


def nemenyi_pvalues(table: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Nemenyi p-values (scikit-posthocs, Friedman ranks)."""
    p = sp.posthoc_nemenyi_friedman(table.to_numpy())
    p.index = p.columns = table.columns
    return p


def holm_vs_control(table: pd.DataFrame, control: str, alpha: float = 0.05) -> pd.DataFrame:
    """Holm step-down test of every method against ``control`` using Friedman ranks."""
    n, k = table.shape
    ranks = table.rank(axis=1, ascending=False).mean()
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    rows = []
    for m in table.columns:
        if m == control:
            continue
        z = (ranks[m] - ranks[control]) / se
        rows.append({"method": m, "rank_diff": ranks[m] - ranks[control], "z": z,
                     "p": 2 * stats.norm.sf(abs(z))})  # fmt: skip
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(out)
    adj, running = [], 0.0
    for i, p in enumerate(out["p"]):
        running = max(running, min(1.0, (m - i) * p))
        adj.append(running)
    out["p_holm"] = adj
    out["significant"] = out["p_holm"] < alpha
    return out


def wilcoxon_vs_control(table: pd.DataFrame, control: str) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test, control vs each method, Holm-adjusted."""
    rows = []
    for m in table.columns:
        if m == control:
            continue
        d = table[control] - table[m]
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(table[control], table[m], zero_method="wilcox").pvalue)
        rows.append({"method": m, "mean_diff": float(d.mean()), "wins": int((d > 0).sum()),
                     "losses": int((d < 0).sum()), "p": p})  # fmt: skip
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(out)
    adj, running = [], 0.0
    for i, p in enumerate(out["p"]):
        running = max(running, min(1.0, (m - i) * p))
        adj.append(running)
    out["p_holm"] = adj
    return out
