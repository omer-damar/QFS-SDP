"""AS3: which metrics are selected, how often, and how stable the selections are.

Input is ``results/main/folds.csv`` (one row per fold x classifier x method, with the
'|'-joined selected feature names). Selectors are fitted per fold before the classifier, so
one classifier per fold is enough to read the selections.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

# Metric families (McCabe/complexity, Halstead, size, comments, other) for both data versions
FAMILIES = {
    # size
    "loc": "Boyut", "lOCode": "Boyut", "lOBlank": "Boyut", "LOC_BLANK": "Boyut",
    "LOC_EXECUTABLE": "Boyut", "LOC_TOTAL": "Boyut", "NUMBER_OF_LINES": "Boyut",
    # comments
    "lOComment": "Yorum", "locCodeAndComment": "Yorum", "LOC_COMMENTS": "Yorum",
    "LOC_CODE_AND_COMMENT": "Yorum", "PERCENT_COMMENTS": "Yorum",
    # McCabe / control-flow complexity
    "v(g)": "Karmaşıklık", "ev(g)": "Karmaşıklık", "iv(g)": "Karmaşıklık",
    "branchCount": "Karmaşıklık", "BRANCH_COUNT": "Karmaşıklık",
    "CYCLOMATIC_COMPLEXITY": "Karmaşıklık", "CYCLOMATIC_DENSITY": "Karmaşıklık",
    "ESSENTIAL_COMPLEXITY": "Karmaşıklık", "ESSENTIAL_DENSITY": "Karmaşıklık",
    "DESIGN_COMPLEXITY": "Karmaşıklık", "DESIGN_DENSITY": "Karmaşıklık",
    "NORMALIZED_CYLOMATIC_COMPLEXITY": "Karmaşıklık", "CONDITION_COUNT": "Karmaşıklık",
    "DECISION_COUNT": "Karmaşıklık", "DECISION_DENSITY": "Karmaşıklık",
    "MODIFIED_CONDITION_COUNT": "Karmaşıklık", "MULTIPLE_CONDITION_COUNT": "Karmaşıklık",
    "EDGE_COUNT": "Karmaşıklık", "NODE_COUNT": "Karmaşıklık",
    # Halstead
    "n": "Halstead", "v": "Halstead", "l": "Halstead", "d": "Halstead", "i": "Halstead",
    "e": "Halstead", "b": "Halstead", "t": "Halstead", "uniq_Op": "Halstead",
    "uniq_Opnd": "Halstead", "total_Op": "Halstead", "total_Opnd": "Halstead",
    "HALSTEAD_CONTENT": "Halstead", "HALSTEAD_DIFFICULTY": "Halstead",
    "HALSTEAD_EFFORT": "Halstead", "HALSTEAD_ERROR_EST": "Halstead",
    "HALSTEAD_LENGTH": "Halstead", "HALSTEAD_LEVEL": "Halstead",
    "HALSTEAD_PROG_TIME": "Halstead", "HALSTEAD_VOLUME": "Halstead",
    "NUM_OPERANDS": "Halstead", "NUM_OPERATORS": "Halstead",
    "NUM_UNIQUE_OPERANDS": "Halstead", "NUM_UNIQUE_OPERATORS": "Halstead",
    # other
    "CALL_PAIRS": "Diğer", "PARAMETER_COUNT": "Diğer", "MAINTENANCE_SEVERITY": "Diğer",
}  # fmt: skip
FAMILY_ORDER = ["Boyut", "Halstead", "Karmaşıklık", "Yorum", "Diğer"]


def selections(folds: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, method, fold) with the selected feature set."""
    first = folds.classifier.iloc[0]
    one = folds[folds.classifier == first]
    out = one[["dataset", "fs_method", "fold", "features"]].copy()
    out["selected"] = out.features.fillna("").map(lambda s: frozenset(s.split("|")) - {""})
    return out.drop(columns="features")


def selection_frequency(sel: pd.DataFrame, all_features: dict) -> pd.DataFrame:
    """Share of folds in which each available feature was selected (dataset x method x feature)."""
    rows = []
    for (ds, m), g in sel.groupby(["dataset", "fs_method"]):
        n = len(g)
        for f in all_features[ds]:
            rows.append({"dataset": ds, "fs_method": m, "feature": f,
                         "family": FAMILIES.get(f, "Diğer"),
                         "frequency": sum(f in s for s in g.selected) / n})  # fmt: skip
    return pd.DataFrame(rows)


def jaccard(a: frozenset, b: frozenset) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def stability(sel: pd.DataFrame) -> pd.DataFrame:
    """Mean pairwise Jaccard similarity of the selected sets across folds (1 = always same)."""
    rows = []
    for (ds, m), g in sel.groupby(["dataset", "fs_method"]):
        sets = list(g.selected)
        vals = [jaccard(a, b) for a, b in combinations(sets, 2)]
        rows.append({"dataset": ds, "fs_method": m, "jaccard": float(np.mean(vals)),
                     "mean_size": float(np.mean([len(s) for s in sets]))})  # fmt: skip
    return pd.DataFrame(rows)


def family_share(freq: pd.DataFrame) -> pd.DataFrame:
    """Share of all selections falling in each metric family (per method)."""
    t = freq.groupby(["fs_method", "family"]).frequency.sum()
    return (t / t.groupby(level=0).sum()).unstack(fill_value=0.0)
