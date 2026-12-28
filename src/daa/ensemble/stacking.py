"""Stacking: a level-2 LogisticRegression over concatenated model probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..config import SEED
from .contract import N_CLASSES


class StackingMetaModel:
    """L2 LogisticRegression on the concatenated OOF probabilities.

    ``model_names`` fixes the concatenation order, so ``fit`` and
    ``predict_proba`` always see the same feature layout:
    ``[P_model1 | P_model2 | ...]`` with shape ``(n, 16 * n_models)``.
    """

    def __init__(self, model_names, C: float = 1.0, max_iter: int = 1000, seed: int = SEED):
        self.model_names = list(model_names)
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.clf_: LogisticRegression | None = None

    def _features(self, probs_list) -> np.ndarray:
        if len(probs_list) != len(self.model_names):
            raise ValueError("one probability matrix per model, in model_names order")
        return np.concatenate([np.asarray(p, dtype=np.float64) for p in probs_list], axis=1)

    def fit(self, probs_list, y) -> "StackingMetaModel":
        self.clf_ = LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed)
        self.clf_.fit(self._features(probs_list), y)
        return self

    def predict_proba(self, probs_list) -> np.ndarray:
        """Level-2 probabilities, aligned to the full 0..15 label set."""
        if self.clf_ is None:
            raise RuntimeError("StackingMetaModel is not fitted")
        raw = self.clf_.predict_proba(self._features(probs_list))
        out = np.zeros((raw.shape[0], N_CLASSES))
        out[:, self.clf_.classes_.astype(int)] = raw
        return out
