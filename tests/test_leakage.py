"""Data-leakage tests: every data-dependent step must be fitted on the training fold only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import GaussianNB

from qfs_sdp.evaluate import cross_validate, make_splitter
from qfs_sdp.models import build_pipeline


class SpySelector(BaseEstimator, TransformerMixin):
    """Keeps all features; records the row ids (column 0) it is fitted on."""

    registry: list = []

    def fit(self, X, y=None):
        SpySelector.registry.append(set(np.asarray(X)[:, 0].astype(int)))
        self.n_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)

    def get_support(self):
        return np.ones(self.n_, dtype=bool)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 200
    y = (rng.random(n) < 0.2).astype(int)
    X = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=float),
            "a": rng.normal(size=n) + y,
            "b": rng.exponential(size=n),
        }
    )
    return X, y


def test_selector_sees_only_training_rows_in_cv(toy):
    X, y = toy
    SpySelector.registry = []

    def factory():
        return build_pipeline(GaussianNB(), SpySelector(), scaler=None, smote=True, seed=1)

    cross_validate(factory, X, y, n_splits=2, n_repeats=5, seed=7)
    splits = list(make_splitter(2, 5, 7).split(X, y))
    assert len(SpySelector.registry) == len(splits) == 10
    for seen, (tr, te) in zip(SpySelector.registry, splits, strict=True):
        assert seen == set(tr)  # exactly the training rows, no synthetic SMOTE rows
        assert seen.isdisjoint(set(te))


def test_scaler_statistics_come_from_training_fold(toy):
    X, y = toy
    tr, te = next(make_splitter(2, 1, 3).split(X, y))
    pipe = build_pipeline(GaussianNB(), scaler="standard", smote=False)
    pipe.fit(X.iloc[tr], y[tr])
    np.testing.assert_allclose(pipe.named_steps["scale"].mean_, X.iloc[tr].mean().to_numpy())
    assert not np.allclose(pipe.named_steps["scale"].mean_, X.mean().to_numpy())


def test_imputer_statistics_come_from_training_fold(toy):
    X, y = toy
    X = X.copy()
    X.loc[::7, "b"] = np.nan
    tr, _ = next(make_splitter(2, 1, 3).split(X, y))
    pipe = build_pipeline(GaussianNB(), smote=False)
    pipe.fit(X.iloc[tr], y[tr])
    np.testing.assert_allclose(pipe.named_steps["impute"].statistics_, X.iloc[tr].mean().to_numpy())


def test_smote_only_during_fit(toy):
    X, y = toy
    tr, te = next(make_splitter(2, 1, 3).split(X, y))
    pipe = build_pipeline(GaussianNB(), smote=True, seed=0)
    pipe.fit(X.iloc[tr], y[tr])
    counts = pipe.named_steps["clf"].class_count_
    assert counts[0] == counts[1] == (y[tr] == 0).sum()  # balanced by SMOTE in training
    assert len(pipe.predict(X.iloc[te])) == len(te)  # test rows untouched, none added
