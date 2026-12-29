"""The model boundary: a name maps to a fresh, unfitted classifier.

A factory must never return a shared estimator instance. ``Pipeline`` and
``GridSearchCV`` clone estimators internally, but returning a fresh object keeps
the contract obvious and makes notebook code safe.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ..config import SEED

ModelFactory = Callable[..., ClassifierMixin]

MODELS: dict[str, ModelFactory] = {
    "dummy": partial(DummyClassifier, strategy="most_frequent"),
    "decision_tree": partial(DecisionTreeClassifier, random_state=SEED),
    "logreg": partial(LogisticRegression, max_iter=2000),
    "rf": partial(
        RandomForestClassifier,
        n_estimators=400,
        n_jobs=-1,
        random_state=SEED,
    ),
    "extra_trees": partial(
        ExtraTreesClassifier,
        n_estimators=400,
        n_jobs=-1,
        random_state=SEED,
    ),
    "hist_gb": partial(HistGradientBoostingClassifier, random_state=SEED),
    "xgboost": partial(XGBClassifier, random_state=SEED),
    "svm": SVC,
    # Multi-class MLP: the output layer is a softmax over the classes
    # (out_activation_ == "softmax" after fit), so predict_proba returns
    # class probabilities. One fit is single-threaded; parallelise across
    # CV folds with run_experiment(..., n_jobs=-1).
    "mlp": partial(
        MLPClassifier,
        hidden_layer_sizes=(128, 64),
        early_stopping=True,
        n_iter_no_change=10,
        max_iter=300,
        random_state=SEED,
    ),
}

MODEL_NAMES = tuple(MODELS)


def make_model(name: str, **params: object) -> ClassifierMixin:
    """Return an unfitted classifier from the registry.

    Failure mode:
        ``KeyError`` when ``name`` is not registered.
    """
    try:
        factory = MODELS[name]
    except KeyError as error:
        available = ", ".join(MODEL_NAMES)
        raise KeyError(f"unknown model {name!r}; available: {available}") from error
    return factory(**params)
