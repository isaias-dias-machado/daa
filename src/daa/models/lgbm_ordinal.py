"""Cumulative-link LightGBM for ordered age bands.

The model fits one binary LightGBM classifier per cut ``y > k`` and turns the
15 cumulative probabilities into a valid 16-class distribution.  The conversion
is deterministic: clip to [0, 1], enforce non-increasing cumulative
probabilities with ``np.minimum.accumulate``, take adjacent differences, clip
small negative round-off and normalize each row.
"""

from __future__ import annotations

import numpy as np

from ..config import SEED
from ..ensemble.contract import N_CLASSES


def cumulative_to_probs(cumulative: np.ndarray) -> np.ndarray:
    """Convert ``(n, 15)`` cumulative probabilities to ``(n, 16)`` probabilities.

    If ``q[k] = P(y > k)``, the returned columns are ``1-q[0]``,
    ``q[k-1]-q[k]`` for the intermediate bands and ``q[14]`` for the last band.
    ``np.minimum.accumulate`` enforces ``q[0] >= q[1] >= ... >= q[14]`` before
    differencing, so the result is non-negative and normalized even when the
    independently fitted binary models disagree about the ordering.
    """
    q = np.asarray(cumulative, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != N_CLASSES - 1:
        raise ValueError(f"cumulative must have shape (n, {N_CLASSES - 1}), got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("cumulative probabilities contain non-finite values")

    q = np.clip(q, 0.0, 1.0)
    q = np.minimum.accumulate(q, axis=1)
    probs = np.empty((q.shape[0], N_CLASSES), dtype=np.float64)
    probs[:, 0] = 1.0 - q[:, 0]
    probs[:, 1 : N_CLASSES - 1] = q[:, :-1] - q[:, 1:]
    probs[:, N_CLASSES - 1] = q[:, -1]
    probs = np.clip(probs, 0.0, None)
    totals = probs.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("cumulative conversion produced a row with zero probability mass")
    return probs / totals


def _positive_class_probability(model, X) -> np.ndarray:
    """Return P(binary label = 1), including a constant-model fallback."""
    raw = np.asarray(model.predict_proba(X), dtype=np.float64)
    classes = np.asarray(model.classes_)
    if raw.ndim != 2 or raw.shape[0] != len(X):
        raise ValueError("binary classifier returned an invalid probability matrix")
    if raw.shape[1] == 1:
        return np.full(len(X), float(classes[0] == 1), dtype=np.float64)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"binary classifier has unexpected classes: {classes.tolist()}")
    return raw[:, positive[0]]


class OrdinalLightGBM:
    """Fifteen binary LightGBM models with internal early stopping.

    ``fit`` requires an internal evaluation split supplied by the caller.  It
    never sees the outer validation fold, which is scored only through
    ``predict_proba`` after fitting.  ``scale_pos_weight=1.0`` and
    ``class_weight=None`` deliberately leave the binary classes unweighted.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 3000,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        early_stopping_rounds: int = 100,
        scale_pos_weight: float = 1.0,
        random_state: int = SEED,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.early_stopping_rounds = early_stopping_rounds
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state
        self.models_ = []
        self.best_iterations_ = []

    def fit(self, X, y, *, eval_X, eval_y, categorical_feature: list[str]):
        """Fit all cuts on ``X/y`` with early stopping on ``eval_X/eval_y``."""
        import lightgbm as lgb

        labels = np.asarray(y, dtype=np.int64)
        eval_labels = np.asarray(eval_y, dtype=np.int64)
        if labels.ndim != 1 or eval_labels.ndim != 1:
            raise ValueError("y and eval_y must be one-dimensional")
        if len(labels) != len(X) or len(eval_labels) != len(eval_X):
            raise ValueError("feature and label row counts differ")

        self.models_ = []
        self.best_iterations_ = []
        for cut in range(N_CLASSES - 1):
            binary = (labels > cut).astype(np.int64)
            eval_binary = (eval_labels > cut).astype(np.int64)
            if np.unique(binary).size != 2 or np.unique(eval_binary).size != 2:
                raise ValueError(f"cut {cut} needs both binary classes in train and internal validation")

            model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                class_weight=None,
                scale_pos_weight=self.scale_pos_weight,
                random_state=self.random_state,
                n_jobs=1,
                verbosity=-1,
            )
            model.fit(
                X,
                binary,
                eval_X=eval_X,
                eval_y=eval_binary,
                eval_metric="binary_logloss",
                categorical_feature=categorical_feature,
                callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
            )
            self.models_.append(model)
            best_iteration = getattr(model, "best_iteration_", None) or 0
            self.best_iterations_.append(int(best_iteration))
        return self

    def predict_cumulative(self, X) -> np.ndarray:
        """Return monotone ``P(y > k)`` columns for the 15 cuts."""
        if len(self.models_) != N_CLASSES - 1:
            raise RuntimeError("OrdinalLightGBM is not fitted")
        raw = np.column_stack([_positive_class_probability(model, X) for model in self.models_])
        return np.minimum.accumulate(np.clip(raw, 0.0, 1.0), axis=1)

    def predict_proba(self, X) -> np.ndarray:
        """Return a valid 16-class probability distribution."""
        return cumulative_to_probs(self.predict_cumulative(X))
