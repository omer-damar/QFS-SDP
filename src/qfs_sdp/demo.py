"""One-dataset QFS walk-through shared by the demo notebook flow and the Streamlit app.

Türkçe özet: Gösterimdeki akışın tamamı (veri → önem/tekrar → QUBO ve α → çözücü → model
karşılaştırması → en riskli modüller) tek fonksiyonda toplanır. Uygulama yalnızca bu sonuçları
ekrana çizer. Gösterim için tek bir %70/%30 tabakalı bölme kullanılır; ana sonuçlar 5×2
çapraz doğrulamadan gelir (`results/`). Sınıflandırıcı olarak VQC seçilirse QFS'nin seçtiği 4
metrik 4 kubitlik kuantum sınıflandırıcıya verilir ve aynı 4 metrikle eğitilen lojistik
regresyonla karşılaştırılır (AS4'ün tek bölmelik küçük hali).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from qfs_sdp.data import load_dataset
from qfs_sdp.evaluate import compute_metrics
from qfs_sdp.models import build_pipeline, make_classifier
from qfs_sdp.qubo import importance_vector, qubo_matrix, redundancy_matrix
from qfs_sdp.solvers import (
    BRUTE_FORCE_MAX_N,
    brute_force,
    find_alpha_for_k,
    qaoa,
    simulated_annealing,
)

# VQC settings of the AS4 experiment (config.yaml, section qml); a test keeps them in sync
VQC_SETTINGS = {
    "n_layers": 6,
    "epochs": 20,
    "learning_rate": 0.05,
    "batch_size": 64,
    "max_train_samples": 600,
}
VQC_QUBITS = 4
REFERENCE_CLASSIFIER = "logistic_regression"  # classical baseline shown next to the VQC

METRIC_LABELS = {
    "auc": "AUC",
    "mcc": "MCC",
    "pd": "pd (yakalama)",
    "pf": "pf (yanlış alarm)",
    "gm": "GM",
}


@dataclass
class QFSDemoResult:
    dataset: str
    version: str
    n_modules: int
    n_metrics: int
    defect_rate: float
    names: np.ndarray  # metrics in the QUBO (all, or the top-k by importance for QAOA)
    importance: np.ndarray
    redundancy: np.ndarray
    alpha: float
    alpha_history: pd.DataFrame | None  # binary-search steps when alpha was searched
    solver: str
    energy: float
    selected: list[str]
    exact_energy: float | None  # brute-force optimum when the problem is small enough
    solver_is_optimal: bool | None
    qaoa_optimum_probability: float | None
    comparison: pd.DataFrame  # rows: QFS / all metrics; columns: METRIC_LABELS values
    riskiest: pd.DataFrame  # test modules sorted by predicted defect probability


def _make_demo_classifier(name: str, seed: int):
    """Classical classifiers from models.py, or the 4-qubit VQC with the AS4 settings."""
    if name == "vqc":
        from qfs_sdp.qml import VQCClassifier  # PennyLane is imported only when needed

        return VQCClassifier(**VQC_SETTINGS, seed=seed)
    return make_classifier(name, seed)


def run_qfs_demo(
    dataset: str = "CM1",
    version: str = "mdp_clean_d2",
    k: int = 4,
    alpha: float | None = None,
    solver: str = "simulated_annealing",
    qaoa_qubits: int = 10,
    qaoa_reps: int = 2,
    classifier: str = "logistic_regression",
    seed: int = 42,
    raw_dir: str | Path = "data/raw",
    top_modules: int = 10,
) -> QFSDemoResult:
    """Run the demo flow for one dataset (same steps as notebooks/demo.ipynb).

    ``classifier="vqc"`` trains the 4-qubit quantum classifier on the selected metrics (needs
    k = 4) and compares it with logistic regression on the same metrics and on all metrics.
    """
    X, y = load_dataset(dataset, version, raw_dir)
    X = X.fillna(X.mean())
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

    # importance and redundancy from the training part only (no leakage)
    imp_all = importance_vector(X_tr.to_numpy(), y_tr)
    cols = np.array(X.columns)
    if solver == "qaoa":  # qubit limit: keep the most important metrics
        keep = np.argsort(-imp_all, kind="stable")[:qaoa_qubits]
    else:
        keep = np.arange(len(cols))
    names, imp = cols[keep], imp_all[keep]
    R = redundancy_matrix(X_tr.to_numpy()[:, keep])
    small = len(names) <= BRUTE_FORCE_MAX_N

    history = None
    if alpha is None:
        method = "brute_force" if (solver == "qaoa" and small) else "simulated_annealing"
        search = find_alpha_for_k(imp, R, k, method=method, seed=seed)
        alpha = search.alpha
        history = pd.DataFrame(search.history, columns=["alpha", "seçilen metrik", "enerji"])
    Q = qubo_matrix(imp, R, alpha)

    if solver == "qaoa":
        sol = qaoa(Q, reps=qaoa_reps, seed=seed)
    else:
        sol = simulated_annealing(Q, num_reads=100, seed=seed)
    selected = list(names[sol.x.astype(bool)])

    exact_energy = optimal = p_opt = None
    if small:
        bf = brute_force(Q)
        exact_energy = bf.energy
        optimal = bool((bf.x == sol.x).all())
        if solver == "qaoa":
            p_opt = sol.probability_of(bf.x)

    def evaluate(columns: list[str], clf_name: str) -> tuple[np.ndarray, dict]:
        pipe = build_pipeline(_make_demo_classifier(clf_name, seed), seed=seed)
        pipe.fit(X_tr[columns], y_tr)
        proba = pipe.predict_proba(X_te[columns])[:, 1]
        return proba, compute_metrics(y_te, (proba >= 0.5).astype(int), proba)

    rows = {}
    proba_sel = None
    if classifier == "vqc":
        # AS4 in miniature: quantum classifier vs a classical one on the same 4 QFS metrics
        if len(selected) != VQC_QUBITS:
            raise ValueError(
                f"VQC needs exactly {VQC_QUBITS} selected metrics (one per qubit), "
                f"got {len(selected)}; use k = {VQC_QUBITS}"
            )
        proba_sel, m_sel = evaluate(selected, "vqc")
        rows[f"VQC · QFS'nin {VQC_QUBITS} metriği"] = m_sel
        _, m_ref = evaluate(selected, REFERENCE_CLASSIFIER)
        rows[f"Lojistik regresyon · aynı {VQC_QUBITS} metrik"] = m_ref
        _, m_all = evaluate(list(X.columns), REFERENCE_CLASSIFIER)
        rows[f"Lojistik regresyon · tüm metrikler ({X.shape[1]})"] = m_all
    else:
        if selected:
            proba_sel, m_sel = evaluate(selected, classifier)
            rows[f"QFS ({len(selected)} metrik)"] = m_sel
        _, m_all = evaluate(list(X.columns), classifier)
        rows[f"Tüm metrikler ({X.shape[1]})"] = m_all
    comparison = pd.DataFrame(rows).T[list(METRIC_LABELS)].rename(columns=METRIC_LABELS)

    riskiest = pd.DataFrame()
    if proba_sel is not None:
        risk = X_te[selected].copy()
        risk.insert(0, "hata olasılığı", proba_sel)
        risk.insert(1, "gerçekte hatalı mı?", np.where(y_te == 1, "EVET", "hayır"))
        riskiest = risk.sort_values("hata olasılığı", ascending=False).head(top_modules)

    return QFSDemoResult(
        dataset=dataset,
        version=version,
        n_modules=len(y),
        n_metrics=X.shape[1],
        defect_rate=float(np.mean(y)),
        names=names,
        importance=imp,
        redundancy=R,
        alpha=float(alpha),
        alpha_history=history,
        solver=solver,
        energy=float(sol.energy),
        selected=selected,
        exact_energy=exact_energy,
        solver_is_optimal=optimal,
        qaoa_optimum_probability=p_opt,
        comparison=comparison,
        riskiest=riskiest,
    )
