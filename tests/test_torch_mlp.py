"""Tests for the PyTorch MLP. The whole module skips when torch is absent."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from daa.config import SEED
from daa.evaluation.metrics import macro_f1
from daa.models.torch_mlp import (
    MLPNet,
    balanced_class_weights,
    predict,
    predict_proba,
    train_torch_mlp,
)


def _toy_data(n: int = 300, n_features: int = 10, n_classes: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features)).astype(np.float32)
    weights = rng.normal(size=(n_features, n_classes))
    y = (X @ weights).argmax(axis=1).astype(np.int64)
    return X, y


def test_forward_emits_one_logit_per_class():
    net = MLPNet(n_features=10, n_classes=3, hidden=(8,))
    logits = net(torch.from_numpy(np.zeros((5, 10), dtype=np.float32)))
    assert logits.shape == (5, 3)


def test_predict_proba_is_a_softmax_distribution():
    X, y = _toy_data()
    net, _, _ = train_torch_mlp(
        X[:200], y[:200], X[200:], y[200:], hidden=(8,), epochs=3, patience=3, seed=SEED
    )
    proba = predict_proba(net, X[200:])
    assert proba.shape == (100, 3)
    assert (proba >= 0).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_history_scores_both_sets_every_epoch():
    X, y = _toy_data()
    net, history, best_epoch = train_torch_mlp(
        X[:200], y[:200], X[200:], y[200:], hidden=(8,), epochs=5, patience=5, seed=SEED
    )
    run = len(history.val_f1)
    assert 1 <= run <= 5
    # the label is scored on the TRAIN set too, not only on validation
    assert len(history.train_f1) == run
    assert len(history.train_loss) == run
    assert len(history.val_loss) == run
    assert 0 <= best_epoch < run
    assert all(0.0 <= f <= 1.0 for f in history.train_f1 + history.val_f1)
    # best weights were restored: re-scoring reproduces the recorded best val F1
    assert macro_f1(y[200:], predict(net, X[200:])) == pytest.approx(
        history.val_f1[best_epoch], abs=1e-5
    )


def test_balanced_class_weights_are_inverse_frequency():
    y = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)  # counts 4, 2, 1; N=7, K=3
    weights = balanced_class_weights(y, 3)
    assert np.allclose(weights, [7 / 12, 7 / 6, 7 / 3])
    assert weights[2] > weights[1] > weights[0]  # rarer class weighs more


def test_weighted_training_runs_and_records_history():
    X, y = _toy_data()
    _, history, _ = train_torch_mlp(
        X[:200], y[:200], X[200:], y[200:],
        hidden=(8,), epochs=3, patience=3, seed=SEED, class_weight="balanced",
    )
    assert len(history.val_f1) >= 1
    assert len(history.train_f1) == len(history.val_f1)


def test_unknown_class_weight_raises():
    X, y = _toy_data()
    with pytest.raises(ValueError, match="unknown class_weight"):
        train_torch_mlp(
            X[:200], y[:200], X[200:], y[200:],
            hidden=(8,), epochs=1, patience=1, seed=SEED, class_weight="bogus",
        )
