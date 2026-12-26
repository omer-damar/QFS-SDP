"""Variational quantum classifier (VQC) after Acar & Yılmaz (2021), Turk J Elec Eng & Comp Sci
29(1):46-61, Figures 9-12.

Circuit on 4 qubits (PennyLane ``default.qubit`` simulator):
    1. Hadamard on every qubit (superposition).                               [Fig. 9]
    2. Encoding: Ry(f1) on q1, U; Ry(f2) on q2, U; Ry(f3) on q3, U; Ry(f4) on q4, U.  [Fig. 10]
       U(α, β, θ, γ): Rx(α) q1, Rx(β) q3, Rx(θ) q4, CNOT(q2→q1), Ry(γ) q2, CNOT(q4→q1).
       [Fig. 11] The four U blocks carry the same trainable (α, β, θ, γ), as drawn.
    3. L variational layers, each: entanglement CNOT(q1→q2), CNOT(q3→q4), CNOT(q2→q3)
       [Fig. 12] followed by the encoding circuit with trainable weights ω instead of f.
    4. Measure <Z> on the 4 qubits -> linear map to 2 logits -> softmax (cross-entropy).

Choices not fixed by the paper (ours):
    * inputs are the 4 QFS-selected metrics min-max scaled to [0, π] on the training fold
      (the paper fed 4 linear projections of ResNet18 features);
    * Adam learning rate 0.05 (the paper used 0.0002 inside a larger hybrid network),
      mini-batches, fixed number of epochs, all randomness seeded.

Türkçe özet: Her metrik bir kubitin dönme açısı olur (Ry). Eğitilebilir döndürmeler ve CNOT
kapıları kubitleri birbirine bağlar (dolaşıklık). Ölçülen 4 sayı, sıradan bir doğrusal katmanla
"hatalı / hatasız" olasılığına çevrilir. Açılar, Adam ile hata (cross-entropy) azalacak şekilde
eğitilir. Klasik sinir ağının "nöron ağırlıkları" yerine burada "kuantum kapı açıları" var.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.base import BaseEstimator, ClassifierMixin

N_QUBITS = 4


def _u_block(a, b, t, g):
    qml.RX(a, wires=0)
    qml.RX(b, wires=2)
    qml.RX(t, wires=3)
    qml.CNOT(wires=[1, 0])
    qml.RY(g, wires=1)
    qml.CNOT(wires=[3, 0])


def _encoding(values, u):
    for q in range(N_QUBITS):
        qml.RY(values[q], wires=q)
        _u_block(u[0], u[1], u[2], u[3])


def _entangle():
    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[2, 3])
    qml.CNOT(wires=[1, 2])


_dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(_dev, interface="autograd", diff_method="backprop")
def circuit(features, u, weights):
    """features: (batch, 4) angles; u: (4,); weights: (L, 4). Returns 4 x (batch,) <Z>."""
    for q in range(N_QUBITS):
        qml.Hadamard(wires=q)
    _encoding([features[:, q] for q in range(N_QUBITS)], u)
    for layer in weights:
        _entangle()
        _encoding(layer, u)
    return [qml.expval(qml.PauliZ(q)) for q in range(N_QUBITS)]


class VQCClassifier(ClassifierMixin, BaseEstimator):
    """sklearn-compatible VQC for exactly 4 input features (binary labels)."""

    def __init__(
        self,
        n_layers: int = 6,
        epochs: int = 30,
        learning_rate: float = 0.05,
        batch_size: int = 32,
        max_train_samples: int | None = 1000,
        seed: int = 42,
    ):
        self.n_layers = n_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_train_samples = max_train_samples
        self.seed = seed

    # -- helpers ------------------------------------------------------------------
    def _angles(self, X):
        A = (np.asarray(X, dtype=float) - self.lo_) / self.rng_
        return np.clip(A, 0.0, 1.0) * np.pi

    def _logits(self, params, A):
        u, w, W, b = params
        z = pnp.stack(circuit(A, u, w), axis=1)  # (batch, 4)
        return z @ W + b  # (batch, 2)

    # -- sklearn API ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.shape[1] != N_QUBITS:
            raise ValueError(f"VQC expects {N_QUBITS} features, got {X.shape[1]}")
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        rng = np.random.default_rng(self.seed)
        if self.max_train_samples and len(yi) > self.max_train_samples:
            # stratified subsample (documented for large folds, e.g. JM1)
            keep = []
            for c in np.unique(yi):
                idx = np.flatnonzero(yi == c)
                n_c = max(1, round(self.max_train_samples * len(idx) / len(yi)))
                keep.append(rng.choice(idx, n_c, replace=False))
            keep = np.sort(np.concatenate(keep))
            X, yi = X[keep], yi[keep]
        self.lo_ = X.min(axis=0)
        self.rng_ = np.where(X.max(axis=0) > self.lo_, X.max(axis=0) - self.lo_, 1.0)
        A = self._angles(X)
        Y = np.eye(2)[yi]

        params = [
            pnp.array(rng.uniform(0, 2 * np.pi, 4), requires_grad=True),
            pnp.array(rng.uniform(0, 2 * np.pi, (self.n_layers, 4)), requires_grad=True),
            pnp.array(rng.normal(0, 0.1, (4, 2)), requires_grad=True),
            pnp.array(np.zeros(2), requires_grad=True),
        ]
        opt = qml.AdamOptimizer(self.learning_rate)

        def loss(u, w, W, b, A_b, Y_b):
            logits = self._logits((u, w, W, b), A_b)
            logits = logits - pnp.max(logits, axis=1, keepdims=True)
            logp = logits - pnp.log(pnp.sum(pnp.exp(logits), axis=1, keepdims=True))
            return -pnp.mean(pnp.sum(Y_b * logp, axis=1))

        self.loss_curve_ = []
        n = len(A)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            ep = []
            for s in range(0, n, self.batch_size):
                bi = order[s : s + self.batch_size]
                A_b = pnp.array(A[bi], requires_grad=False)
                Y_b = pnp.array(Y[bi], requires_grad=False)
                *params, _, _ = opt.step(
                    lambda u, w, W, b, a_, y_: loss(u, w, W, b, a_, y_), *params, A_b, Y_b
                )  # fmt: skip
                ep.append(float(loss(*params, A_b, Y_b)))
            self.loss_curve_.append(float(np.mean(ep)))
        self.params_ = [np.asarray(p) for p in params]
        return self

    def predict_proba(self, X):
        A = self._angles(X)
        logits = np.asarray(self._logits(self.params_, A))
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
