"""Class-wise positive multipliers for 16-class probability matrices.

For probabilities ``p`` and positive multipliers ``m``, the prediction is
``argmax_k(m[k] * p[k])``.  Unlike the ordinal 1D rule, this keeps all 16
probability dimensions and can move the decision boundary of each class
independently.

``tune_multipliers`` uses deterministic coordinate ascent in log-space.  The
objective is macro F1 minus an L2 penalty on ``log(m)``; the log bounds keep
the search finite and the penalty shrinks unnecessary deviations from the
identity multiplier ``m = 1``.  The function only sees the rows passed by the
caller: honest row-CV fits it on the training rows and applies the resulting
vector to the untouched evaluation rows.
"""

from __future__ import annotations

import numpy as np

from ..evaluation.metrics import macro_f1
from .contract import N_CLASSES


def _as_probability_matrix(probs: np.ndarray) -> np.ndarray:
    """Return a finite, non-negative ``(n, 16)`` float matrix."""
    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != N_CLASSES:
        raise ValueError(f"probs must have shape (n, {N_CLASSES}), got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("probs contains non-finite values")
    if (matrix < 0).any():
        raise ValueError("probs contains negative values")
    return matrix


def _as_multipliers(multipliers: np.ndarray) -> np.ndarray:
    """Return a finite, strictly positive vector with one value per class."""
    values = np.asarray(multipliers, dtype=np.float64)
    if values.shape != (N_CLASSES,):
        raise ValueError(f"multipliers must have shape ({N_CLASSES},), got {values.shape}")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("multipliers must be finite and strictly positive")
    return values


def predict_with_multipliers(probs: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    """Predict class indices using ``argmax_k(multipliers[k] * probs[k])``."""
    matrix = _as_probability_matrix(probs)
    values = _as_multipliers(multipliers)
    return (matrix * values[None, :]).argmax(axis=1)


def apply_multipliers(probs: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    """Alias for :func:`predict_with_multipliers`, matching ``apply_ordinal``."""
    return predict_with_multipliers(probs, multipliers)


def tune_multipliers(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    passes: int = 4,
    grid_size: int = 9,
    log_bound: float = 2.0,
    regularization: float = 0.01,
) -> np.ndarray:
    """Fit 16 positive multipliers by regularized coordinate ascent.

    Parameters are deliberately modest defaults for the honest row-CV
    protocol: at most four passes, nine candidates per coordinate, ``log(m)``
    in ``[-2, 2]`` and L2 strength 0.01.  A full pass that changes no
    coordinate stops the search early.  A global rescaling of all multipliers
    does not change predictions; the L2 term selects the solution closest to
    the identity instead of allowing that irrelevant scale to drift.

    The returned vector has shape ``(16,)`` and contains finite values in
    ``[exp(-log_bound), exp(log_bound)]``.  No evaluation rows are used here;
    callers must provide only their fitting rows.
    """
    matrix = _as_probability_matrix(probs)
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != len(matrix):
        raise ValueError("y must be one-dimensional with one label per probability row")
    if passes < 1 or grid_size < 2:
        raise ValueError("passes must be >= 1 and grid_size must be >= 2")
    if not np.isfinite(log_bound) or log_bound <= 0:
        raise ValueError("log_bound must be finite and positive")
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and non-negative")

    log_multipliers = np.zeros(N_CLASSES, dtype=np.float64)
    grid = np.linspace(-float(log_bound), float(log_bound), int(grid_size))

    def objective(candidate: np.ndarray) -> float:
        predictions = predict_with_multipliers(matrix, np.exp(candidate))
        penalty = float(regularization) * float(np.mean(candidate**2))
        return macro_f1(labels, predictions) - penalty

    best_objective = objective(log_multipliers)
    for _ in range(int(passes)):
        previous = log_multipliers.copy()
        for class_index in range(N_CLASSES):
            # Include the current value so a coordinate never moves merely
            # because the fixed grid does not contain it.
            candidates = np.unique(
                np.concatenate((grid, np.array([log_multipliers[class_index]])))
            )
            best_value = float(log_multipliers[class_index])
            for value in candidates:
                trial = log_multipliers.copy()
                trial[class_index] = value
                score = objective(trial)
                if score > best_objective + 1e-12:
                    best_objective = float(score)
                    best_value = float(value)
            log_multipliers[class_index] = best_value
        if np.array_equal(log_multipliers, previous):
            break

    return np.exp(log_multipliers)


def fit_multipliers(probs: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
    """Fit multipliers on the supplied rows; see :func:`tune_multipliers`."""
    return tune_multipliers(probs, y, **kwargs)
