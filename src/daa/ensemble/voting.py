"""Soft voting over model probability matrices."""

from __future__ import annotations

import numpy as np

from ..evaluation.metrics import macro_f1


def soft_voting(probs_list, weights) -> np.ndarray:
    """Weighted average of probability matrices: ``P = sum_i w_i * P_i``."""
    weights = np.asarray(weights, dtype=np.float64)
    if len(probs_list) != len(weights):
        raise ValueError("one weight per model")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must be non-negative and sum to 1")
    out = np.zeros_like(np.asarray(probs_list[0], dtype=np.float64))
    for w, probs in zip(weights, probs_list):
        out += w * np.asarray(probs, dtype=np.float64)
    return out


def tune_voting_weights(probs_list, y, passes: int = 4, grid_size: int = 21) -> np.ndarray:
    """Coordinate ascent on the weight simplex, maximizing macro F1 of argmax.

    For each model in turn, tries a grid of weights while the remaining
    mass is redistributed proportionally over the other models, so every
    trial stays on the simplex (non-negative, sums to 1).
    """
    n_models = len(probs_list)
    if n_models == 1:
        return np.ones(1)
    weights = np.full(n_models, 1.0 / n_models)
    grid = np.linspace(0.0, 1.0, grid_size)
    best = macro_f1(y, soft_voting(probs_list, weights).argmax(axis=1))
    for _ in range(passes):
        for i in range(n_models):
            others = np.array([j for j in range(n_models) if j != i])
            best_trial, best_s = weights.copy(), best
            for w in grid:
                trial = weights.copy()
                trial[i] = w
                remainder = 1.0 - w
                other_sum = trial[others].sum()
                if other_sum > 0:
                    trial[others] *= remainder / other_sum
                else:
                    trial[others] = remainder / len(others)
                s = macro_f1(y, soft_voting(probs_list, trial).argmax(axis=1))
                if s > best_s:
                    best_s, best_trial = s, trial
            weights = best_trial
            best = best_s
    return weights
