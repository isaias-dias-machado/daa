"""Ordinal post-processing: expected value + ordered thresholds.

Works on any (n, 16) probability matrix — an individual model, soft voting
or stacking output. The continuous score is the expected band
``s = sum_k k * p_k``; 15 ordered cut points turn it back into a band
prediction, tuned directly for macro F1.
"""

from __future__ import annotations

import numpy as np

from ..evaluation.metrics import macro_f1
from .contract import N_CLASSES


def expected_value(probs: np.ndarray) -> np.ndarray:
    """Continuous score ``s = sum_k k * p_k`` in ``[0, n_classes - 1]``."""
    probs = np.asarray(probs, dtype=np.float64)
    return probs @ np.arange(probs.shape[1])


def predict_with_thresholds(scores: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Band = number of cut points strictly below the score (0..15)."""
    return (np.asarray(scores)[:, None] > np.asarray(cuts)[None, :]).sum(axis=1)


def tune_thresholds(
    scores: np.ndarray,
    y: np.ndarray,
    passes: int = 4,
    grid_size: int = 25,
) -> np.ndarray:
    """Coordinate ascent on the 15 ordered cut points, maximizing macro F1.

    Starts from the midpoints (which reproduce plain rounding) and only ever
    proposes values strictly between the neighbouring cuts, so the ordering
    ``t0 < t1 < ... < t14`` holds by construction.
    """
    scores = np.asarray(scores, dtype=np.float64)
    cuts = np.arange(1, N_CLASSES) - 0.5
    best = macro_f1(y, predict_with_thresholds(scores, cuts))
    for _ in range(passes):
        for j in range(N_CLASSES - 1):
            lo = cuts[j - 1] if j > 0 else scores.min() - 1.0
            hi = cuts[j + 1] if j < N_CLASSES - 2 else scores.max() + 1.0
            best_v, best_s = cuts[j], best
            for v in np.linspace(lo + 1e-6, hi - 1e-6, grid_size):
                c_try = cuts.copy()
                c_try[j] = v
                s = macro_f1(y, predict_with_thresholds(scores, c_try))
                if s > best_s:
                    best_s, best_v = s, v
            cuts[j] = best_v
            best = best_s
    return cuts


def fit_ordinal(probs: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
    """Tune the 15 cut points on this probability matrix and these labels."""
    return tune_thresholds(expected_value(probs), y, **kwargs)


def apply_ordinal(probs: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Apply previously tuned cut points to a probability matrix."""
    return predict_with_thresholds(expected_value(probs), cuts)
