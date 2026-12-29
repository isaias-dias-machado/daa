"""PyTorch MLP with softmax output and per-epoch macro F1 on BOTH sets.

Why this module exists
----------------------
sklearn's ``MLPClassifier`` only records the training loss and the validation
accuracy per epoch, so a train-F1 curve cannot be drawn from it. This training
loop owns the labels: they travel with the features inside a ``TensorDataset``
and the full training set is re-scored after every epoch. That is what makes
macro F1 visible on the training set *and* on the validation set at once.

The network mirrors the registered sklearn ``"mlp"`` entry: hidden layers
(128, 64), ReLU activations, Adam, L2 regularisation via ``weight_decay``.

Output layer
------------
The network emits raw logits. Training uses ``nn.CrossEntropyLoss`` (log-softmax
applied internally, numerically stable); :func:`predict_proba` applies an
explicit softmax over the age bands, so the classifier output is a probability
distribution, like the sklearn model's.

Requires the CPU wheel of torch (see the note in ``requirements.txt``).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import SEED


class MLPNet(nn.Module):
    """Feed-forward network: Linear→ReLU blocks; the last Linear emits logits."""

    def __init__(self, n_features: int, n_classes: int, hidden: tuple[int, ...] = (128, 64)):
        super().__init__()
        layers: list[nn.Module] = []
        width_in = n_features
        for width in hidden:
            layers += [nn.Linear(width_in, width), nn.ReLU()]
            width_in = width
        layers.append(nn.Linear(width_in, n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass
class TorchHistory:
    """Per-epoch scores on both sets; the labels are present for each."""

    train_f1: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Same definition as ``daa.evaluation.metrics.macro_f1``."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def balanced_class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights ``N / (K * count_c)`` (sklearn's "balanced").

    Computed from the training labels only — never from validation or test.
    Rarer classes get larger weights, which pushes the loss towards the
    macro F1 metric (every class counts equally) instead of accuracy.
    """
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(np.float64)
    return len(y) / (n_classes * np.maximum(counts, 1.0))


@torch.no_grad()
def _score(net: MLPNet, X: torch.Tensor, y: np.ndarray, loss_fn) -> tuple[float, float]:
    net.eval()
    logits = net(X)
    loss = float(loss_fn(logits, torch.from_numpy(y)).item())
    return _macro_f1(y, logits.argmax(dim=1).numpy()), loss


@torch.no_grad()
def predict_proba(net: MLPNet, X: np.ndarray) -> np.ndarray:
    """Explicit softmax over the logits: one probability per age band."""
    net.eval()
    tensor = torch.from_numpy(np.array(X, dtype=np.float32))
    return torch.softmax(net(tensor), dim=1).numpy()


@torch.no_grad()
def predict(net: MLPNet, X: np.ndarray) -> np.ndarray:
    return predict_proba(net, X).argmax(axis=1)


def train_torch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: tuple[int, ...] = (128, 64),
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    class_weight: str | None = None,
    patience: int = 20,
    seed: int = SEED,
    num_threads: int | None = None,
) -> tuple[MLPNet, TorchHistory, int]:
    """Train the network, scoring macro F1 on train AND validation each epoch.

    The label stays inside the training pipeline: ``TensorDataset(X, y)``
    carries it batch by batch, and the whole training set is re-scored after
    every epoch — that is what makes a train-F1 curve possible at all.

    Early stopping watches **validation macro F1** (the competition metric);
    the best weights are restored before returning.

    ``class_weight="balanced"`` reweights the cross-entropy by inverse class
    frequency (from the training labels only), aligning the loss with macro
    F1 instead of plain accuracy.

    Returns ``(net, history, best_epoch)``; ``history`` holds one entry per
    epoch actually run.
    """
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads or max(1, os.cpu_count() or 1))

    # np.array (not asarray) always copies: pandas views can be read-only and
    # torch.from_numpy warns when wrapping a non-writable array.
    y_train = np.array(y_train, dtype=np.int64)
    y_val = np.array(y_val, dtype=np.int64)
    X_train_t = torch.from_numpy(np.array(X_train, dtype=np.float32))
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(np.array(X_val, dtype=np.float32))

    n_classes = int(max(y_train.max(), y_val.max())) + 1
    net = MLPNet(X_train_t.shape[1], n_classes, hidden)
    if class_weight is None:
        weight_tensor = None
    elif class_weight == "balanced":
        weight_tensor = torch.from_numpy(
            balanced_class_weights(y_train, n_classes).astype(np.float32)
        )
    else:
        raise ValueError(f"unknown class_weight {class_weight!r}; use None or 'balanced'")
    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    # The label travels with the features inside the training dataset.
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    history = TorchHistory()
    best_epoch = -1
    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0

    for epoch in range(epochs):
        net.train()
        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(x_batch), y_batch)
            loss.backward()
            optimizer.step()

        train_f1, train_loss = _score(net, X_train_t, y_train, loss_fn)
        val_f1, val_loss = _score(net, X_val_t, y_val, loss_fn)
        history.train_f1.append(train_f1)
        history.val_f1.append(val_f1)
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(net.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, history, best_epoch
