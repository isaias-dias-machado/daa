"""Lower-variance combiners and honest diagnostics over existing OOF contracts.

This module adds alternatives without changing the legacy ensemble modules:

* simplex soft voting and geometric (log-odds) voting;
* multinomial stacking with an explicit L2 ``C`` sweep;
* cumulative ordinal stacking with local or neighbouring-cut features, in
  probability or safely clipped logit scale.

The evaluation uses one shared ``StratifiedKFold`` over rows.  Every combiner,
voting weight vector, ordinal threshold vector and class multiplier is fitted
on the outer-training 80% only and scored on the untouched 20%.  The multinomial
``C`` sweep is the direct diagnostic table allowed by the experiment protocol:
there is no inner selection and no outer-evaluation row is used to fit a model.
Consequently, the winning row is a comparative diagnostic, not a nested-C
estimate of generalization.

No base model is trained here and no Kaggle submission is produced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from ..config import SEED
from ..evaluation.metrics import macro_f1
from ..models.lgbm_ordinal import cumulative_to_probs
from .contract import N_CLASSES
from .multipliers import fit_multipliers, predict_with_multipliers
from .ordinal import expected_value, predict_with_thresholds, tune_thresholds
from .stacking import StackingMetaModel
from .voting import soft_voting, tune_voting_weights

N_CUTS = N_CLASSES - 1
DEFAULT_CLIP = 1e-6
DEFAULT_ORDINAL_C = 0.1
DEFAULT_C_GRID = (0.005, 0.01, 0.05, 0.1, 0.5, 1.0)
RULE_NAMES = ("argmax", "+ordinal", "+multipliers")
CURRENT_RECORD_MEAN = 0.5062321671971866
CURRENT_RECORD_STD = 0.0039227090642489
PREVIOUS_ROUND_MEAN = 0.5071326091926428
PREVIOUS_ROUND_STD = 0.0078259448779763

OUTPUT_FILENAMES = (
    "meta_model_comparison.csv",
    "meta_model_raw.csv",
    "meta_model_fit_diagnostics.csv",
    "best_ensemble_per_band.csv",
    "best_ensemble_oof_predictions.csv",
    "best_ensemble_confusion_matrix.csv",
    "meta_model_protocol.json",
)


def _probability_matrix(probs: np.ndarray) -> np.ndarray:
    """Return a validated ``(n, 16)`` probability matrix."""
    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != N_CLASSES:
        raise ValueError(f"probs must have shape (n, {N_CLASSES}), got {matrix.shape}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("probs must be finite and non-negative")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-4, rtol=0):
        raise ValueError("every probability row must sum to one")
    return matrix


def _probability_list(probs_list) -> list[np.ndarray]:
    """Validate a non-empty, row-aligned list of probability matrices."""
    matrices = [_probability_matrix(probs) for probs in probs_list]
    if not matrices:
        raise ValueError("at least one probability matrix is required")
    n_rows = matrices[0].shape[0]
    if any(matrix.shape[0] != n_rows for matrix in matrices):
        raise ValueError("all probability matrices must have the same row count")
    return matrices


def _labels(y: np.ndarray, n_rows: int) -> np.ndarray:
    """Validate the 0..15 target vector used by all combiners."""
    labels = np.asarray(y, dtype=np.int64)
    if labels.ndim != 1 or len(labels) != n_rows:
        raise ValueError("y must be one-dimensional with one label per row")
    if ((labels < 0) | (labels >= N_CLASSES)).any():
        raise ValueError(f"y must contain only bands 0..{N_CLASSES - 1}")
    return labels


def _cumulative_from_validated(matrix: np.ndarray) -> np.ndarray:
    """Compute ``q[k] = P(y > k)`` from an already validated matrix."""
    cumulative = np.stack(
        [matrix[:, cut + 1 :].sum(axis=1) for cut in range(N_CUTS)], axis=1
    )
    return np.clip(cumulative, 0.0, 1.0)


def cumulative_from_probs(probs: np.ndarray) -> np.ndarray:
    """Convert 16 class probabilities to 15 cumulative ``P(y > k)`` columns."""
    return _cumulative_from_validated(_probability_matrix(probs))


def _transform_values(values: np.ndarray, logit: bool, clip: float) -> np.ndarray:
    """Clip cumulative values and optionally map them to log-odds."""
    raw = np.asarray(values, dtype=np.float64)
    if logit:
        clipped = np.clip(raw, clip, 1.0 - clip)
        return np.log(clipped) - np.log1p(-clipped)
    return np.clip(raw, 0.0, 1.0)


def logit_from_cumulative(cumulative: np.ndarray, clip: float = DEFAULT_CLIP) -> np.ndarray:
    """Map ``(n, 15)`` cumulative probabilities to finite log-odds."""
    values = np.asarray(cumulative, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_CUTS:
        raise ValueError(f"cumulative must have shape (n, {N_CUTS}), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("cumulative probabilities must be finite")
    if not 0 < clip < 0.5:
        raise ValueError("clip must be between zero and one half")
    return _transform_values(values, True, clip)


def _transformed_cumulative_list(probs_list, logit: bool, clip: float) -> list[np.ndarray]:
    """Transform each base model's probabilities into cumulative features."""
    matrices = _probability_list(probs_list)
    cumulative = [_cumulative_from_validated(matrix) for matrix in matrices]
    if logit:
        return [logit_from_cumulative(values, clip) for values in cumulative]
    return [np.clip(values, 0.0, 1.0) for values in cumulative]


def _ordinal_cut_features(
    transformed: list[np.ndarray],
    cut: int,
    window: bool,
    logit: bool,
    clip: float,
) -> np.ndarray:
    """Build local or three-cut features for one binary ordinal target.

    For a window at the boundary, the natural cumulative extensions are
    ``q[-1] = 1`` and ``q[15] = 0``.  They are transformed with the same
    clipping rule as observed values, so logit boundary columns are finite.
    """
    if not 0 <= cut < N_CUTS:
        raise ValueError(f"cut must be in 0..{N_CUTS - 1}")
    if not window:
        return np.column_stack([values[:, cut] for values in transformed])

    columns = []
    for values in transformed:
        for neighbour in (cut - 1, cut, cut + 1):
            if neighbour < 0:
                column = _transform_values(
                    np.ones(values.shape[0], dtype=np.float64), logit, clip
                )
            elif neighbour >= N_CUTS:
                column = _transform_values(
                    np.zeros(values.shape[0], dtype=np.float64), logit, clip
                )
            else:
                column = values[:, neighbour]
            columns.append(column)
    return np.column_stack(columns)


def _positive_class_probability(model: LogisticRegression, features: np.ndarray) -> np.ndarray:
    """Extract the positive-class column from a fitted binary classifier."""
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.classes_)
    if raw.ndim != 2 or raw.shape[0] != features.shape[0]:
        raise ValueError("binary classifier returned an invalid probability matrix")
    if raw.shape[1] == 1:
        return np.full(features.shape[0], float(classes[0] == 1), dtype=np.float64)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"unexpected binary classes: {classes.tolist()}")
    return raw[:, positive[0]]


class OrdinalStackingMetaModel:
    """Fifteen L2 binary logistic models over cumulative base-model features.

    ``window=False`` uses only each model's ``q[k]`` at the current cut.
    ``window=True`` uses ``q[k-1], q[k], q[k+1]`` per model.  ``logit=True``
    transforms those inputs to clipped log-odds before fitting.  The binary
    targets remain ``1(y > k)``; predicted cumulative probabilities are
    converted to 16 classes by the shared monotone ``cumulative_to_probs``.
    """

    def __init__(
        self,
        *,
        window: bool = False,
        logit: bool = False,
        C: float = DEFAULT_ORDINAL_C,
        max_iter: int = 1000,
        seed: int = SEED,
        clip: float = DEFAULT_CLIP,
    ):
        if not np.isfinite(C) or C <= 0:
            raise ValueError("C must be finite and positive")
        if not 0 < clip < 0.5:
            raise ValueError("clip must be between zero and one half")
        self.window = bool(window)
        self.logit = bool(logit)
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.clip = float(clip)
        self.models_ = []
        self.constants_ = []
        self.n_iter_ = []
        self.feature_counts_ = []
        self.n_models_ = None

    def _features(self, probs_list) -> list[np.ndarray]:
        transformed = _transformed_cumulative_list(probs_list, self.logit, self.clip)
        if self.n_models_ is not None and len(transformed) != self.n_models_:
            raise ValueError("the number of base models changed after fitting")
        return transformed

    def fit(self, probs_list, y) -> OrdinalStackingMetaModel:
        """Fit all cuts using only the supplied rows and labels."""
        matrices = _probability_list(probs_list)
        labels = _labels(y, matrices[0].shape[0])
        transformed = self._features(matrices)
        self.n_models_ = len(transformed)
        self.models_ = []
        self.constants_ = []
        self.n_iter_ = []
        self.feature_counts_ = []

        for cut in range(N_CUTS):
            features = _ordinal_cut_features(
                transformed, cut, self.window, self.logit, self.clip
            )
            binary = (labels > cut).astype(np.int64)
            self.feature_counts_.append(int(features.shape[1]))
            if np.unique(binary).size < 2:
                self.models_.append(None)
                self.constants_.append(float(binary[0]))
                self.n_iter_.append(0)
                continue

            # The sklearn default penalty is L2; leaving it implicit also
            # avoids the deprecated explicit ``penalty`` argument in 1.8+.
            model = LogisticRegression(
                C=self.C,
                solver="lbfgs",
                max_iter=self.max_iter,
                random_state=self.seed,
            )
            model.fit(features, binary)
            self.models_.append(model)
            self.constants_.append(None)
            self.n_iter_.append(int(np.asarray(model.n_iter_).ravel()[0]))
        return self

    def predict_cumulative(self, probs_list) -> np.ndarray:
        """Return the 15 independent cut probabilities before monotonic repair."""
        if len(self.models_) != N_CUTS:
            raise RuntimeError("OrdinalStackingMetaModel is not fitted")
        transformed = self._features(probs_list)
        columns = []
        for cut, (model, constant) in enumerate(zip(self.models_, self.constants_)):
            features = _ordinal_cut_features(
                transformed, cut, self.window, self.logit, self.clip
            )
            if model is None:
                columns.append(np.full(features.shape[0], constant, dtype=np.float64))
            else:
                columns.append(_positive_class_probability(model, features))
        return np.clip(np.column_stack(columns), 0.0, 1.0)

    def predict_proba(self, probs_list) -> np.ndarray:
        """Return monotone, non-negative, normalized 16-class probabilities."""
        return cumulative_to_probs(self.predict_cumulative(probs_list))


def _weights(weights, n_models: int) -> np.ndarray:
    """Validate a non-negative simplex weight vector."""
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (n_models,):
        raise ValueError("one weight per base model is required")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be finite and non-negative")
    if not np.isclose(values.sum(), 1.0):
        raise ValueError("weights must sum to one")
    return values


def _log_odds_from_validated(matrices: list[np.ndarray], weights: np.ndarray, clip: float) -> np.ndarray:
    """Geometric blend after validation, kept separate for fast tuning."""
    log_total = np.zeros_like(matrices[0], dtype=np.float64)
    for weight, matrix in zip(weights, matrices):
        log_total += weight * np.log(np.clip(matrix, clip, 1.0))
    log_total -= log_total.max(axis=1, keepdims=True)
    blended = np.exp(log_total)
    totals = blended.sum(axis=1, keepdims=True)
    if (totals <= 0).any() or not np.isfinite(totals).all():
        raise ValueError("log-odds blending produced invalid probability mass")
    return blended / totals


def log_odds_voting(probs_list, weights, clip: float = DEFAULT_CLIP) -> np.ndarray:
    """Blend probabilities as ``normalize(exp(sum_i w_i log(clip(P_i))))``."""
    if not 0 < clip < 1:
        raise ValueError("clip must be between zero and one")
    matrices = _probability_list(probs_list)
    values = _weights(weights, len(matrices))
    return _log_odds_from_validated(matrices, values, clip)


def tune_log_odds_weights(
    probs_list,
    y,
    *,
    passes: int = 3,
    grid_size: int = 11,
    clip: float = DEFAULT_CLIP,
) -> np.ndarray:
    """Optimize geometric-blend weights on the simplex by coordinate ascent.

    The objective and grid mechanics mirror ``tune_voting_weights``: macro F1
    of argmax, non-negative weights summing to one, and no rows beyond those
    supplied by the caller.
    """
    matrices = _probability_list(probs_list)
    labels = _labels(y, matrices[0].shape[0])
    if not 0 < clip < 1:
        raise ValueError("clip must be between zero and one")
    if passes < 1 or grid_size < 2:
        raise ValueError("passes must be >= 1 and grid_size must be >= 2")
    n_models = len(matrices)
    if n_models == 1:
        return np.ones(1, dtype=np.float64)

    weights = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    grid = np.linspace(0.0, 1.0, int(grid_size))

    def score(candidate: np.ndarray) -> float:
        blended = _log_odds_from_validated(matrices, candidate, clip)
        return macro_f1(labels, blended.argmax(axis=1))

    best_score = score(weights)
    for _ in range(int(passes)):
        for model_index in range(n_models):
            others = np.array([index for index in range(n_models) if index != model_index])
            best_trial = weights.copy()
            for candidate_weight in grid:
                trial = weights.copy()
                trial[model_index] = candidate_weight
                remainder = 1.0 - candidate_weight
                other_sum = trial[others].sum()
                if other_sum > 0:
                    trial[others] *= remainder / other_sum
                else:
                    trial[others] = remainder / len(others)
                candidate_score = score(trial)
                if candidate_score > best_score:
                    best_score = candidate_score
                    best_trial = trial
            weights = best_trial
    return weights


@dataclass(frozen=True)
class CombinerSpec:
    """Description of one fitted combiner variant."""

    name: str
    family: str
    variant: str
    C: float | None = None
    window: bool = False
    logit: bool = False


def default_combiner_specs(
    c_grid=DEFAULT_C_GRID, ordinal_C: float = DEFAULT_ORDINAL_C
) -> tuple[CombinerSpec, ...]:
    """Return soft/log-odds voting, the C sweep and four ordinal variants."""
    if not c_grid or any(not np.isfinite(C) or C <= 0 for C in c_grid):
        raise ValueError("c_grid must contain finite positive values")
    specs = [
        CombinerSpec("soft_voting", "soft_voting", "simplex"),
        CombinerSpec("log_odds_voting", "log_odds_voting", "simplex"),
    ]
    specs.extend(
        CombinerSpec(f"stacking_C{C:g}", "stacking", f"C={C:g}", C=float(C))
        for C in c_grid
    )
    specs.extend(
        [
            CombinerSpec(
                "ordinal_stacking_local",
                "ordinal_stacking",
                "local",
                C=float(ordinal_C),
            ),
            CombinerSpec(
                "ordinal_stacking_local_logit",
                "ordinal_stacking",
                "local_logit",
                C=float(ordinal_C),
                logit=True,
            ),
            CombinerSpec(
                "ordinal_stacking_window",
                "ordinal_stacking",
                "window",
                C=float(ordinal_C),
                window=True,
            ),
            CombinerSpec(
                "ordinal_stacking_window_logit",
                "ordinal_stacking",
                "window_logit",
                C=float(ordinal_C),
                window=True,
                logit=True,
            ),
        ]
    )
    return tuple(specs)


def _fit_combiner(spec: CombinerSpec, model_names, train_list, y_train, eval_list, seed: int):
    """Fit one spec on outer-train rows and return train/eval probabilities."""
    if spec.family == "soft_voting":
        weights = tune_voting_weights(train_list, y_train, passes=3, grid_size=11)
        train_probs = soft_voting(train_list, weights)
        eval_probs = soft_voting(eval_list, weights)
        details = {"weights": weights.tolist()}
    elif spec.family == "log_odds_voting":
        weights = tune_log_odds_weights(train_list, y_train, passes=3, grid_size=11)
        train_probs = log_odds_voting(train_list, weights)
        eval_probs = log_odds_voting(eval_list, weights)
        details = {"weights": weights.tolist(), "clip": DEFAULT_CLIP}
    elif spec.family == "stacking":
        model = StackingMetaModel(
            model_names, C=float(spec.C), max_iter=1000, seed=seed
        ).fit(train_list, y_train)
        train_probs = model.predict_proba(train_list)
        eval_probs = model.predict_proba(eval_list)
        details = {
            "C": float(spec.C),
            "n_iter": np.asarray(model.clf_.n_iter_).tolist(),
            "selection": "direct_C_table",
        }
    elif spec.family == "ordinal_stacking":
        model = OrdinalStackingMetaModel(
            window=spec.window,
            logit=spec.logit,
            C=float(spec.C),
            max_iter=1000,
            seed=seed,
        ).fit(train_list, y_train)
        train_probs = model.predict_proba(train_list)
        eval_probs = model.predict_proba(eval_list)
        details = {
            "C": float(spec.C),
            "window": spec.window,
            "logit": spec.logit,
            "clip": DEFAULT_CLIP,
            "n_iter": model.n_iter_,
            "feature_counts": model.feature_counts_,
        }
    else:
        raise ValueError(f"unknown combiner family: {spec.family}")
    return train_probs, eval_probs, details


def _rule_predictions(train_probs, eval_probs, y_train):
    """Fit both post-processors on train rows and return all three rules."""
    cuts = tune_thresholds(
        expected_value(train_probs), y_train, passes=3, grid_size=15
    )
    multipliers = fit_multipliers(
        train_probs,
        y_train,
        passes=4,
        grid_size=9,
        log_bound=2.0,
        regularization=0.01,
    )
    return {
        "argmax": (train_probs.argmax(axis=1), eval_probs.argmax(axis=1)),
        "+ordinal": (
            predict_with_thresholds(expected_value(train_probs), cuts),
            predict_with_thresholds(expected_value(eval_probs), cuts),
        ),
        "+multipliers": (
            predict_with_multipliers(train_probs, multipliers),
            predict_with_multipliers(eval_probs, multipliers),
        ),
    }


def _evaluate_fold_task(
    subset_name: str,
    model_names: list[str],
    matrices: list[np.ndarray],
    labels: np.ndarray,
    fold_no: int,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    specs: tuple[CombinerSpec, ...],
    seed: int,
):
    """Evaluate every spec on one outer fold; used sequentially or by joblib."""
    y_train = labels[train_idx]
    y_eval = labels[eval_idx]
    train_list = [matrix[train_idx] for matrix in matrices]
    eval_list = [matrix[eval_idx] for matrix in matrices]
    records = []
    fit_records = []
    fold_predictions = {}

    for spec in specs:
        train_probs, eval_probs, details = _fit_combiner(
            spec, model_names, train_list, y_train, eval_list, seed
        )
        train_argmax = train_probs.argmax(axis=1)
        eval_argmax = eval_probs.argmax(axis=1)
        train_argmax_f1 = macro_f1(y_train, train_argmax)
        eval_argmax_f1 = macro_f1(y_eval, eval_argmax)
        fit_records.append(
            {
                "subset": subset_name,
                "fold": fold_no,
                "combiner": spec.name,
                "family": spec.family,
                "variant": spec.variant,
                "train_argmax_f1": train_argmax_f1,
                "eval_argmax_f1": eval_argmax_f1,
                "generalization_gap": train_argmax_f1 - eval_argmax_f1,
                "details_json": json.dumps(details, sort_keys=True),
            }
        )
        predictions = _rule_predictions(train_probs, eval_probs, y_train)
        for rule in RULE_NAMES:
            train_pred, eval_pred = predictions[rule]
            config_id = f"{subset_name}:{spec.name}:{rule}"
            records.append(
                {
                    "config_id": config_id,
                    "subset": subset_name,
                    "models": ";".join(model_names),
                    "combiner": spec.name,
                    "family": spec.family,
                    "variant": spec.variant,
                    "rule": rule,
                    "fold": fold_no,
                    "macro_f1": macro_f1(y_eval, eval_pred),
                    "train_macro_f1": macro_f1(y_train, train_pred),
                }
            )
            fold_predictions[(spec.name, rule)] = np.asarray(eval_pred, dtype=np.int16)
    return records, fit_records, fold_predictions


def _summarize_records(records: pd.DataFrame) -> pd.DataFrame:
    """Aggregate outer-fold scores and add both requested reference deltas."""
    keys = ["config_id", "subset", "models", "combiner", "family", "variant", "rule"]
    comparison = (
        records.groupby(keys, sort=False)
        .agg(
            mean=("macro_f1", "mean"),
            std=("macro_f1", "std"),
            folds=("macro_f1", "count"),
            train_fit_mean=("train_macro_f1", "mean"),
        )
        .reset_index()
    )
    comparison["std"] = comparison["std"].fillna(0.0)
    comparison["delta_vs_current_record"] = comparison["mean"] - CURRENT_RECORD_MEAN
    comparison["delta_vs_previous_round"] = comparison["mean"] - PREVIOUS_ROUND_MEAN
    comparison["generalization_gap"] = comparison["train_fit_mean"] - comparison["mean"]
    return comparison.sort_values(["mean", "config_id"], ascending=[False, True]).reset_index(
        drop=True
    )


def evaluate_meta_models(
    model_probs: dict[str, np.ndarray],
    y: np.ndarray,
    subsets: dict[str, list[str]],
    *,
    n_splits: int = 5,
    seed: int = SEED,
    n_jobs: int = 1,
    c_grid=DEFAULT_C_GRID,
    ordinal_C: float = DEFAULT_ORDINAL_C,
    specs: tuple[CombinerSpec, ...] | None = None,
) -> dict:
    """Evaluate all specs/subsets with shared honest outer row splits.

    Returns raw scores, aggregated comparison, fit diagnostics and per-row
    outer-validation predictions.  The latter are filled only from each row's
    untouched outer-evaluation fold, so they can be concatenated into an honest
    OOF diagnostic without refitting on all rows.
    """
    if not subsets:
        raise ValueError("at least one subset is required")
    if n_splits < 2 or n_jobs < 1:
        raise ValueError("n_splits must be >=2 and n_jobs must be >=1")
    if not model_probs:
        raise ValueError("at least one model probability matrix is required")
    first_matrix = _probability_matrix(next(iter(model_probs.values())))
    labels = _labels(y, first_matrix.shape[0])
    matrices_by_name = {
        name: _probability_matrix(matrix) for name, matrix in model_probs.items()
    }
    if any(matrix.shape[0] != len(labels) for matrix in matrices_by_name.values()):
        raise ValueError("every model matrix must have one row per label")
    for subset_name, model_names in subsets.items():
        if not model_names:
            raise ValueError(f"subset {subset_name} is empty")
        missing = [name for name in model_names if name not in matrices_by_name]
        if missing:
            raise ValueError(f"subset {subset_name} has missing contracts: {missing}")

    specs = specs or default_combiner_specs(c_grid, ordinal_C)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(labels)), labels))
    tasks = []
    for subset_name, model_names in subsets.items():
        matrices = [matrices_by_name[name] for name in model_names]
        for fold_no, (train_idx, eval_idx) in enumerate(splits):
            tasks.append(
                (
                    subset_name,
                    list(model_names),
                    matrices,
                    labels,
                    fold_no,
                    train_idx,
                    eval_idx,
                    specs,
                    seed,
                )
            )

    if n_jobs == 1:
        results = [_evaluate_fold_task(*task) for task in tasks]
    else:
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_evaluate_fold_task)(*task) for task in tasks
        )

    records = []
    fit_records = []
    prediction_store = {}
    fold_store = {}
    for subset_name, model_names in subsets.items():
        for spec in specs:
            for rule in RULE_NAMES:
                key = (subset_name, spec.name, rule)
                prediction_store[key] = np.full(len(labels), -1, dtype=np.int16)
                fold_store[key] = np.full(len(labels), -1, dtype=np.int16)

    for task, (fold_records, fold_fit_records, fold_predictions) in zip(tasks, results):
        (
            subset_name,
            _model_names,
            _matrices,
            _task_labels,
            fold_no,
            _train_idx,
            eval_idx,
            _specs,
            _seed,
        ) = task
        records.extend(fold_records)
        fit_records.extend(fold_fit_records)
        for (combiner, rule), predictions in fold_predictions.items():
            key = (subset_name, combiner, rule)
            prediction_store[key][eval_idx] = predictions
            fold_store[key][eval_idx] = fold_no

    for key, predictions in prediction_store.items():
        if (predictions < 0).any() or (fold_store[key] < 0).any():
            raise RuntimeError(f"outer OOF predictions are incomplete for {key}")

    raw = pd.DataFrame(records).sort_values(
        ["subset", "fold", "combiner", "rule"]
    ).reset_index(drop=True)
    fit_diagnostics = pd.DataFrame(fit_records).sort_values(
        ["subset", "fold", "combiner"]
    ).reset_index(drop=True)
    comparison = _summarize_records(raw)
    return {
        "raw": raw,
        "comparison": comparison,
        "fit_diagnostics": fit_diagnostics,
        "predictions": prediction_store,
        "prediction_folds": fold_store,
        "specs": specs,
        "splits": splits,
    }


def per_band_diagnostics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-band metrics/confusions and the labelled confusion matrix.

    ``exact_match_rate`` is the within-true-band exact match rate (therefore
    equal to recall).  ``one_vs_rest_accuracy`` is ``(TP+TN)/N`` and is included
    as a distinct accuracy diagnostic.  Adjacent error rates are conditional on
    the true band's support; ``adjacent_share_of_errors`` conditions on errors.
    """
    labels = _labels(y_true, len(y_true))
    predictions = np.asarray(y_pred, dtype=np.int64)
    if predictions.ndim != 1 or len(predictions) != len(labels):
        raise ValueError("y_pred must be one-dimensional with one prediction per row")
    if ((predictions < 0) | (predictions >= N_CLASSES)).any():
        raise ValueError("y_pred contains invalid bands")
    band_labels = np.arange(N_CLASSES)
    precision, recall, f1, _support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=band_labels,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=band_labels)
    n_rows = len(labels)
    rows = []
    for band in band_labels:
        true_mask = labels == band
        band_support = int(true_mask.sum())
        true_positive = int(matrix[band, band])
        false_negative = int(matrix[band, :].sum() - true_positive)
        false_positive = int(matrix[:, band].sum() - true_positive)
        true_negative = n_rows - true_positive - false_negative - false_positive
        exact_matches = int((predictions[true_mask] == band).sum())
        adjacent = true_mask & (np.abs(predictions - labels) == 1)
        adjacent_count = int(adjacent.sum())
        errors = true_mask & (predictions != labels)
        error_count = int(errors.sum())
        off_diagonal = matrix[band].copy()
        off_diagonal[band] = 0
        most_confused_band = int(off_diagonal.argmax())
        most_confused_count = int(off_diagonal[most_confused_band])
        if most_confused_count == 0:
            most_confused_band = -1
        top = np.argsort(-off_diagonal, kind="stable")[:3]
        top_confusions = ";".join(
            f"{int(candidate)}:{int(off_diagonal[candidate])}"
            for candidate in top
            if off_diagonal[candidate] > 0
        )
        rows.append(
            {
                "band": int(band),
                "support": band_support,
                "precision": float(precision[band]),
                "recall": float(recall[band]),
                "f1": float(f1[band]),
                "exact_match_rate": float(exact_matches / band_support)
                if band_support
                else 0.0,
                "one_vs_rest_accuracy": float(
                    (true_positive + true_negative) / n_rows
                ),
                "adjacent_error_count": adjacent_count,
                "adjacent_error_rate": float(adjacent_count / band_support)
                if band_support
                else 0.0,
                "adjacent_share_of_errors": float(adjacent_count / error_count)
                if error_count
                else 0.0,
                "most_confused_band": most_confused_band,
                "most_confused_count": most_confused_count,
                "most_confused_rate": float(most_confused_count / band_support)
                if band_support
                else 0.0,
                "top_confusions": top_confusions,
            }
        )
    per_band = pd.DataFrame(rows)
    confusion_frame = pd.DataFrame(
        matrix, columns=[f"pred_{band}" for band in band_labels]
    )
    confusion_frame.insert(0, "true_band", band_labels)
    return per_band, confusion_frame


def _ensure_outputs_absent(output_dir: Path) -> None:
    """Refuse to replace any prior diagnostic artifact."""
    for filename in OUTPUT_FILENAMES:
        path = output_dir / filename
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def _winner_metadata(winner: pd.Series) -> dict:
    """Convert the winning comparison row to JSON-safe provenance."""
    return {
        "config_id": str(winner["config_id"]),
        "subset": str(winner["subset"]),
        "models": str(winner["models"]).split(";"),
        "combiner": str(winner["combiner"]),
        "family": str(winner["family"]),
        "variant": str(winner["variant"]),
        "rule": str(winner["rule"]),
        "mean": float(winner["mean"]),
        "std": float(winner["std"]),
        "delta_vs_current_record": float(winner["delta_vs_current_record"]),
        "delta_vs_previous_round": float(winner["delta_vs_previous_round"]),
    }


def run_meta_model_diagnostics(
    model_probs: dict[str, np.ndarray],
    y: np.ndarray,
    subsets: dict[str, list[str]],
    output_dir: str | Path,
    *,
    n_splits: int = 5,
    seed: int = SEED,
    n_jobs: int = 1,
    c_grid=DEFAULT_C_GRID,
    ordinal_C: float = DEFAULT_ORDINAL_C,
    write_outputs: bool = True,
) -> dict:
    """Run the complete comparison, select the winner and write diagnostics."""
    destination = Path(output_dir)
    if write_outputs:
        _ensure_outputs_absent(destination)
    result = evaluate_meta_models(
        model_probs,
        y,
        subsets,
        n_splits=n_splits,
        seed=seed,
        n_jobs=n_jobs,
        c_grid=c_grid,
        ordinal_C=ordinal_C,
    )
    comparison = result["comparison"].copy()
    winner = comparison.sort_values(["mean", "config_id"], ascending=[False, True]).iloc[0]
    winner_metadata = _winner_metadata(winner)
    comparison["is_winner"] = comparison["config_id"] == winner_metadata["config_id"]
    winner_key = (
        winner_metadata["subset"],
        winner_metadata["combiner"],
        winner_metadata["rule"],
    )
    predictions = result["predictions"][winner_key]
    prediction_folds = result["prediction_folds"][winner_key]
    labels = _labels(y, len(predictions))
    prediction_frame = pd.DataFrame(
        {
            "config_id": winner_metadata["config_id"],
            "row_id": np.arange(len(labels), dtype=np.int64),
            "fold": prediction_folds,
            "y_true": labels,
            "y_pred": predictions,
        }
    )
    per_band, confusion_frame = per_band_diagnostics(labels, predictions)
    per_band.insert(0, "config_id", winner_metadata["config_id"])
    protocol = {
        "seed": int(seed),
        "outer_cv": {
            "type": "StratifiedKFold",
            "n_splits": int(n_splits),
            "shuffle": True,
            "fit_fraction": 0.8,
            "score_fraction": 0.2,
            "split_by": "rows, never repeats",
        },
        "c_grid": [float(C) for C in c_grid],
        "C_selection": (
            "direct diagnostic table: each C is fitted on outer-train 80% and "
            "scored on outer-eval 20%; no inner C selection"
        ),
        "ordinal_C": float(ordinal_C),
        "ordinal_clip": DEFAULT_CLIP,
        "ordinal_window_boundaries": "q[-1]=1 and q[15]=0, transformed with the same clipping rule",
        "post_processing": {
            "ordinal": "15 ordered thresholds fitted on outer-train rows only",
            "multipliers": "16 positive multipliers fitted on outer-train rows only",
        },
        "subsets": {name: list(models) for name, models in subsets.items()},
        "references": {
            "current_record": {"mean": CURRENT_RECORD_MEAN, "std": CURRENT_RECORD_STD},
            "previous_round": {"mean": PREVIOUS_ROUND_MEAN, "std": PREVIOUS_ROUND_STD},
        },
        "winner": winner_metadata,
        "winner_selection_caveat": (
            "The winner is selected from the same direct comparative row-CV table; "
            "its score is not a nested model-selection estimate."
        ),
        "per_band_definitions": {
            "exact_match_rate": "within true band: exact matches / support (equals recall)",
            "one_vs_rest_accuracy": "(TP+TN)/N for each band",
            "adjacent_error_rate": "rows with |prediction-true|=1 / true-band support",
            "adjacent_share_of_errors": "adjacent errors / all errors in the true band",
            "most_confused_band": "off-diagonal predicted band with largest count for each true band",
        },
        "kaggle_submission": "not generated or sent",
    }

    if write_outputs:
        destination.mkdir(parents=True, exist_ok=True)
        _ensure_outputs_absent(destination)
        comparison.to_csv(destination / "meta_model_comparison.csv", index=False)
        result["raw"].to_csv(destination / "meta_model_raw.csv", index=False)
        result["fit_diagnostics"].to_csv(
            destination / "meta_model_fit_diagnostics.csv", index=False
        )
        per_band.to_csv(destination / "best_ensemble_per_band.csv", index=False)
        prediction_frame.to_csv(
            destination / "best_ensemble_oof_predictions.csv", index=False
        )
        confusion_frame.to_csv(
            destination / "best_ensemble_confusion_matrix.csv", index=False
        )
        (destination / "meta_model_protocol.json").write_text(
            json.dumps(protocol, indent=2, sort_keys=True) + "\n"
        )

    return {
        **result,
        "comparison": comparison,
        "winner": winner_metadata,
        "best_predictions": prediction_frame,
        "per_band": per_band,
        "confusion_matrix": confusion_frame,
        "protocol": protocol,
    }
