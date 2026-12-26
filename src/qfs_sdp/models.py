"""Classifier factory and leakage-free imblearn pipelines.

Every data-dependent step (imputation, scaling, feature selection, SMOTE) lives inside one
imblearn ``Pipeline``. When the pipeline is fitted on a training fold, all of these steps see
only that fold; the test fold is only ever passed through ``transform``/``predict``.

Step order: impute -> [log1p] -> scale -> select -> SMOTE -> classifier.
Feature selection runs before SMOTE so that selectors are fitted on real (not synthetic)
training samples. SMOTE is a sampler, so imblearn applies it during ``fit`` only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CLASSIFIERS = (
    "random_forest",
    "logistic_regression",
    "naive_bayes",
    "j48",
    "ibk",
)


def make_classifier(name: str, seed: int) -> Any:
    """Return an unfitted classifier by name.

    ``j48`` and ``ibk`` approximate the Weka defaults used by Borandag et al. (2019):
    J48 -> entropy-based decision tree with min 2 samples per leaf (C4.5 pruning has no
    sklearn equivalent); IBk -> 1-nearest neighbour, Euclidean, no distance weighting.
    """
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed)
    if name == "naive_bayes":
        return GaussianNB()
    if name == "j48":
        return DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=seed)
    if name == "ibk":
        return KNeighborsClassifier(n_neighbors=1)
    raise KeyError(f"Unknown classifier {name!r}; expected one of {CLASSIFIERS}")


def make_scaler(name: str | None) -> Any:
    """Return a scaler by name: 'standard', 'minmax' or None (passthrough)."""
    if name in (None, "none"):
        return "passthrough"
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    raise KeyError(f"Unknown scaler {name!r}")


def build_pipeline(
    classifier: Any,
    selector: Any | None = None,
    *,
    scaler: str | None = "standard",
    smote: bool = True,
    log1p: bool = False,
    seed: int = 42,
) -> Pipeline:
    """Build impute -> [log1p] -> scale -> select -> [SMOTE] -> classifier."""
    steps = [
        ("impute", SimpleImputer(strategy="mean")),
        ("log1p", FunctionTransformer(np.log1p) if log1p else "passthrough"),
        ("scale", make_scaler(scaler)),
        ("select", selector if selector is not None else "passthrough"),
        ("smote", SMOTE(random_state=seed) if smote else "passthrough"),
        ("clf", classifier),
    ]
    return Pipeline(steps)


def selected_mask(pipe: Pipeline, n_features: int) -> np.ndarray:
    """Boolean mask of input features kept by the fitted pipeline's selector."""
    sel = pipe.named_steps["select"]
    if sel == "passthrough" or sel is None:
        return np.ones(n_features, dtype=bool)
    return np.asarray(sel.get_support(), dtype=bool)
