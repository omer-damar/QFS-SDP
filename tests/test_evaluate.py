"""Tests for metrics and the CV loop."""

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB

from qfs_sdp.evaluate import compute_metrics, cross_validate
from qfs_sdp.models import CLASSIFIERS, build_pipeline, make_classifier


def test_metrics_known_confusion_matrix():
    # TP=3, FN=1, FP=2, TN=4
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]
    m = compute_metrics(y_true, y_pred, y_pred)
    assert m["pd"] == pytest.approx(3 / 4)
    assert m["pf"] == pytest.approx(2 / 6)
    assert m["gm"] == pytest.approx(math.sqrt((3 / 5) * (3 / 4)))
    assert m["f1"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1))
    # Weka weighted avg: precision = (4*3/5 + 6*4/5)/10, recall = accuracy = 7/10
    w_prec = (4 * (3 / 5) + 6 * (4 / 5)) / 10
    assert m["gm_w"] == pytest.approx(math.sqrt(w_prec * 0.7))


def test_metrics_no_positive_predictions():
    m = compute_metrics([1, 0, 0], [0, 0, 0], [0.1, 0.2, 0.3])
    assert m["pd"] == 0 and m["gm"] == 0 and m["f1"] == 0


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_classifier_factory(name):
    assert hasattr(make_classifier(name, seed=0), "fit")


def test_cross_validate_is_reproducible():
    rng = np.random.default_rng(1)
    y = (rng.random(120) < 0.3).astype(int)
    X = pd.DataFrame({"a": rng.normal(size=120) + y, "b": rng.normal(size=120)})

    def factory():
        return build_pipeline(GaussianNB(), seed=3)

    r1 = cross_validate(factory, X, y, seed=5)
    r2 = cross_validate(factory, X, y, seed=5)
    assert len(r1) == 10
    pd.testing.assert_frame_equal(
        r1.drop(columns=["fit_time", "predict_time"]), r2.drop(columns=["fit_time", "predict_time"])
    )
    assert (r1["n_features"] == 2).all()
