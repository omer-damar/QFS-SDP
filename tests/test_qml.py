"""Tests for the variational quantum classifier (Acar & Yılmaz 2021 circuit)."""

import numpy as np
import pennylane as qml
import pytest

from qfs_sdp.qml import VQCClassifier, circuit


def test_circuit_structure_and_output_range():
    feats = np.array([[0.1, 0.5, 1.0, 2.0]])
    out = np.array(circuit(feats, np.zeros(4), np.zeros((2, 4))))
    assert out.shape == (4, 1) and np.all(np.abs(out) <= 1 + 1e-9)
    specs = qml.specs(circuit)(feats, np.zeros(4), np.zeros((2, 4)))
    counts = specs["resources"].gate_types
    # Hadamard x4; per encoding: 4 RY + 4 U blocks (3 RX, 1 RY, 2 CNOT each); 2 layers
    assert counts["Hadamard"] == 4
    assert counts["CNOT"] == 3 * 4 * 2 + 3 * 2  # U blocks (3 encodings) + entanglement
    assert counts["RX"] == 3 * 4 * 3


def test_vqc_learns_and_is_reproducible():
    rng = np.random.default_rng(0)
    n = 120
    y = (rng.random(n) < 0.4).astype(int)
    X = rng.normal(size=(n, 4)) + y[:, None] * np.array([2.0, 0, 1.0, 0])
    kw = {"n_layers": 1, "epochs": 4, "batch_size": 40, "seed": 3}
    a = VQCClassifier(**kw).fit(X, y)
    b = VQCClassifier(**kw).fit(X, y)
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))
    assert a.loss_curve_[-1] < a.loss_curve_[0]
    p = a.predict_proba(X)
    assert p.shape == (n, 2) and np.allclose(p.sum(axis=1), 1)


def test_vqc_rejects_wrong_width_and_subsamples():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        VQCClassifier().fit(rng.normal(size=(10, 3)), np.array([0, 1] * 5))
    X = rng.normal(size=(200, 4))
    y = np.r_[np.zeros(150, int), np.ones(50, int)]
    c = VQCClassifier(n_layers=1, epochs=1, max_train_samples=40, batch_size=40).fit(X, y)
    assert len(c.loss_curve_) == 1
