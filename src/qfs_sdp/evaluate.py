"""Cross-validation and metrics.

Metrics (positive class = defective = 1):
    auc  - area under the ROC curve (from predicted probabilities)
    mcc  - Matthews correlation coefficient
    f1   - F1 score of the defective class
    pd   - probability of detection = recall = TP / (TP + FN)
    pf   - probability of false alarm = FP / (FP + TN)
    gm   - sqrt(precision * recall) of the defective class (Borandag et al. 2019, Eq. 6)
    gm_w - sqrt(precision * recall) with Weka's "Weighted Avg." precision/recall
           (class-frequency weighted; weighted recall equals accuracy). The paper does not
           say which of the two it reports; the replication track checks which one matches.

Conventions: hard predictions use P(defective) >= 0.5, so an exact 0.5 counts as defective
(sklearn's ``predict`` would pick class 0; this only affects pd/pf/MCC/F1/GM, never AUC).
Fold metrics are averaged over folds; Weka pools the 10 folds into one confusion matrix
instead. Measured on the replication data the difference is at most 0.0011 GM.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from qfs_sdp.models import selected_mask

METRICS = ("auc", "mcc", "f1", "pd", "pf", "gm", "gm_w")


def compute_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    """Compute all metrics for one fold. Undefined ratios (0/0) are reported as 0."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    pf = fp / (fp + tn) if (fp + tn) else 0.0
    w_prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    w_rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:  # only one class present in y_true
        auc = float("nan")
    return {
        "auc": float(auc),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pd": float(recall),
        "pf": float(pf),
        "gm": float(np.sqrt(precision * recall)),
        "gm_w": float(np.sqrt(w_prec * w_rec)),
    }


def make_splitter(n_splits: int, n_repeats: int, seed: int):
    """5x2 -> RepeatedStratifiedKFold(2, 5); n_repeats=1 -> StratifiedKFold (e.g. 10-CV)."""
    if n_repeats == 1:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)


def cross_validate(
    pipeline_factory: Callable[[], object],
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_splits: int = 2,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit a fresh pipeline on each training fold and score it on the test fold.

    Returns one row per fold with all metrics, the number of selected features,
    the selected feature names ('|'-joined) and fit/predict time in seconds.
    """
    splitter = make_splitter(n_splits, n_repeats, seed)
    rows = []
    cols = np.asarray(X.columns)
    for fold, (tr, te) in enumerate(splitter.split(X, y)):
        pipe = clone(pipeline_factory())
        t0 = time.perf_counter()
        pipe.fit(X.iloc[tr], y[tr])
        fit_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_score = pipe.predict_proba(X.iloc[te])[:, 1]
        y_pred = (y_score >= 0.5).astype(int)
        pred_time = time.perf_counter() - t1
        mask = selected_mask(pipe, X.shape[1])
        rows.append(
            {
                "fold": fold,
                "repeat": fold // n_splits,
                **compute_metrics(y[te], y_pred, y_score),
                "n_features": int(mask.sum()),
                "features": "|".join(cols[mask]),
                "fit_time": fit_time,
                "predict_time": pred_time,
            }
        )
    return pd.DataFrame(rows)
