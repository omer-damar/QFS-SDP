"""Replication of Borandag et al. (2019), Tables 4-7 (Track A).

Protocol (paper, Section 5.1): PROMISE CM1/JM1/KC1/PC1, Weka 3.8.1 defaults, NB / J48 / IBk,
10-fold CV, GM. Rankers IG, CO, ReliefF, SU keep their top-N features (N = 20, 15, 10, 5);
MVFS keeps features with >= v of 4 votes (2/4, 3/4, 4/4).

Two variants (the only exception to the project's leakage rule):
    A1 -- as in the paper: rankers run once on the whole dataset, then 10-fold CV.
    A2 -- identical, but rankers are re-run inside every training fold.

Classifier counterparts of the Weka defaults:
    NB  -> GaussianNB (Weka NaiveBayes without kernel estimation)
    J48 -> entropy decision tree, min 2 samples per leaf (C4.5 pruning has no sklearn twin)
    IBk -> ``WekaIBk``: 1-NN exactly as Weka (min-max normalised Euclidean distance with
           Weka's missing-value rule, *all* neighbours tied at the k-th distance kept,
           1/n Laplace correction, ties in the distribution go to the first class).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from qfs_sdp.evaluate import compute_metrics
from qfs_sdp.fs_classic import _weka_diff
from qfs_sdp.fs_mvfs import ranker_scores, vote_counts, weka_ranking

N_TOPS = (20, 15, 10, 5)
RULES = (2, 3, 4)
REPL_CLASSIFIERS = ("IBk", "J48", "NB")


class WekaIBk(ClassifierMixin, BaseEstimator):
    """Weka IBk with default options (k=1, no distance weighting, LinearNNSearch)."""

    def __init__(self, k: int = 1, block: int = 256):
        self.k = k
        self.block = block

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        self.y_ = np.searchsorted(self.classes_, np.asarray(y))
        self.lo_ = np.nanmin(X, axis=0)
        self.rng_ = np.nanmax(X, axis=0) - self.lo_
        self.N_ = self._norm(X)
        return self

    def _norm(self, X):
        out = np.zeros_like(X, dtype=float)
        ok = self.rng_ > 0
        out[:, ok] = (X[:, ok] - self.lo_[ok]) / self.rng_[ok]
        out[np.isnan(X)] = np.nan
        return out

    def predict_proba(self, X):
        T = self._norm(np.asarray(X, dtype=float))
        n_train, n_cls = len(self.y_), len(self.classes_)
        proba = np.empty((len(T), n_cls))
        for s in range(0, len(T), self.block):
            Tb = T[s : s + self.block]
            D = np.zeros((len(Tb), n_train))
            for f in range(T.shape[1]):
                D += _weka_diff(Tb[:, f][:, None], self.N_[None, :, f]) ** 2
            kth = np.sort(D, axis=1)[:, self.k - 1][:, None]
            near = D <= kth  # all neighbours tied at the k-th distance are kept
            counts = np.stack([(near & (self.y_ == c)).sum(axis=1) for c in range(n_cls)], 1)
            dist = counts + 1.0 / n_train  # Laplace-style correction
            proba[s : s + self.block] = dist / dist.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        # np.argmax returns the first maximum, like Weka's Utils.maxIndex
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def make_repl_classifier(name: str, seed: int):
    if name == "IBk":
        return WekaIBk()
    if name == "NB":
        return make_pipeline(SimpleImputer(strategy="mean"), GaussianNB())
    if name == "J48":
        return make_pipeline(
            SimpleImputer(strategy="mean"),
            DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=seed),
        )
    raise KeyError(name)


def selection_masks(scores: dict, n_features: int) -> dict:
    """{(method, n_top): mask} for the 4 rankers and the 3 MVFS rules, plus 'all'."""
    masks = {("all", "all"): np.ones(n_features, dtype=bool)}
    for n_top in N_TOPS:
        for name, s in scores.items():
            m = np.zeros(n_features, dtype=bool)
            m[weka_ranking(s)[:n_top]] = True
            masks[(name, n_top)] = m
        votes = vote_counts(scores, n_top, n_features)
        for v in RULES:
            masks[(f"MVFS_{v}/4", n_top)] = votes >= v
    return masks


def run_replication(
    X: pd.DataFrame,
    y: np.ndarray,
    protocol: str,
    n_folds: int = 10,
    seed: int = 42,
    relieff_neighbors: int = 10,
) -> pd.DataFrame:
    """One row per (fold, method, n_top, classifier) with all metrics."""
    if protocol not in ("A1", "A2"):
        raise ValueError("protocol must be 'A1' or 'A2'")
    Xa = X.to_numpy(dtype=float)
    p = Xa.shape[1]
    full_masks = None
    if protocol == "A1":  # paper protocol: selection on the whole dataset
        full_masks = selection_masks(ranker_scores(Xa, y, relieff_neighbors), p)
    rows = []
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(Xa, y)):
        masks = full_masks
        if protocol == "A2":
            masks = selection_masks(ranker_scores(Xa[tr], y[tr], relieff_neighbors), p)
        cache: dict = {}  # identical feature subsets are evaluated once per fold
        for (method, n_top), mask in masks.items():
            if not mask.any():
                continue
            for clf_name in REPL_CLASSIFIERS:
                key = (mask.tobytes(), clf_name)
                if key not in cache:
                    clf = make_repl_classifier(clf_name, seed).fit(Xa[tr][:, mask], y[tr])
                    score = clf.predict_proba(Xa[te][:, mask])[:, 1]
                    pred = clf.predict(Xa[te][:, mask])
                    cache[key] = compute_metrics(y[te], pred, score)
                rows.append(
                    {"protocol": protocol, "fold": fold, "method": method,
                     "n_top": str(n_top), "classifier": clf_name,
                     "n_selected": int(mask.sum()), **cache[key]}
                )  # fmt: skip
    return pd.DataFrame(rows)


def compare_with_paper(summary: pd.DataFrame, paper: pd.DataFrame) -> pd.DataFrame:
    """Join our mean gm_w with the paper's GM.

    Rankers and 'all' match one-to-one. For MVFS the paper reports the best voting rule per
    cell, so we take (a) the best of our three rules, as the paper did, and (b) the rule whose
    number of selected features equals the paper's "x out of N" is listed separately.
    """
    s = summary.copy()
    s["n_top"] = s["n_top"].astype(str)
    paper = paper.copy()
    paper["n_top"] = paper["n_top"].astype(str)
    base = s[~s.method.str.startswith("MVFS")].copy()
    allf = s[s.method == "all"]
    rows = []
    for _, r in paper.iterrows():
        sel = s[(s.dataset == r.dataset) & (s.classifier == r.classifier)]
        if r.n_top == "all":
            ours = allf[(allf.dataset == r.dataset) & (allf.classifier == r.classifier)]
        elif r.method == "MVFS":
            mv = sel[sel.method.str.startswith("MVFS") & (sel.n_top == r.n_top)]
            ours = mv.loc[mv.groupby("protocol")["gm_w"].idxmax()]
        else:
            ours = base[(base.dataset == r.dataset) & (base.classifier == r.classifier)
                        & (base.method == r.method) & (base.n_top == r.n_top)]  # fmt: skip
        for _, o in ours.iterrows():
            rows.append({**r.to_dict(), "protocol": o.protocol, "ours_method": o.method,
                         "gm_ours": o.gm_w, "diff": o.gm_w - r.gm_paper,
                         "n_selected": o.n_selected})  # fmt: skip
    return pd.DataFrame(rows)
