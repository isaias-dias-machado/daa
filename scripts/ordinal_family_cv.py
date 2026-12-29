"""Cumulative ordinal base-model families with frozen, fold-local CV.

The three families share the project's 5 x 3 frozen outer folds and a
stratified 12% internal split carved from each outer-training fold.  All
learned preprocessing is fitted on the internal subtrain only (88% of the
outer-training rows); the internal 12% is used solely for early stopping or
calibration, and the outer validation fold is scored once at the end.

The SVM keeps the exact persisted k=40 shortlist used by ``svm_fe``.  That
shortlist was selected globally from training labels, so it is an inherited
input contract, not a fold-local selection; SVM scores carry that caveat.
The evaluation command likewise evaluates the second level over fixed OOF
matrices, not a fully nested retraining of every base model.

Families:
* ``xgb``: 15 binary XGBoost classifiers on the standard 289 inputs, with
  native numeric NaN and fold-local pandas categoricals.
* ``svm``: 15 binary SVCs on the enriched 105 inputs, with fold-local
  imputation/one-hot/scaling and 1D Platt logistic calibration fitted only on
  the internal 12%.
* ``torch``: a 15-logit MLP with fold-local numeric preprocessing and one
  ``nn.Embedding`` per nominal column on the standard 289 inputs.

Every family converts its 15 cumulative probabilities with
``daa.models.lgbm_ordinal.cumulative_to_probs`` (which applies
``np.minimum.accumulate``) and writes a new OOF contract with
``save_contract``.  Existing contracts are never overwritten and no Kaggle
submission is generated or sent.

Examples (from the repository root)::

    DAA_DATA_DIR=$PWD/data DAA_OUTPUT_DIR=$PWD/outputs \
    PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python \
        scripts/ordinal_family_cv.py xgb --smoke --n-jobs 1

    DAA_DATA_DIR=$PWD/data DAA_OUTPUT_DIR=$PWD/outputs \
    PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python \
        scripts/ordinal_family_cv.py svm --smoke --n-jobs 1

    DAA_DATA_DIR=$PWD/data DAA_OUTPUT_DIR=$PWD/outputs \
    PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python \
        scripts/ordinal_family_cv.py torch --smoke --n-jobs 1 --epochs 3

Full runs use the same command without ``--smoke``.  The SVM full run times
its first complete fold and refuses to proceed when either its sequential or
idealized parallel projection exceeds 20 minutes, unless ``--allow-long`` is
explicitly supplied after user confirmation.
"""

from __future__ import annotations

import argparse
import copy
import json
import os

# Parallelism comes from outer folds; each worker gets one library thread.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import fe_signal_cv as fe_ops
import gbm_255_cv as gbm_ops
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from daa.config import OUTPUTS_DIR, SEED, TEST_PATH, TRAIN_PATH
from daa.data import TARGET, ColumnSpec, explicit_spec, infer_column_spec
from daa.ensemble.contract import (
    N_CLASSES,
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    load_contract,
    save_contract,
)
from daa.ensemble.evaluate import honest_row_cv
from daa.ensemble.meta_models import (
    DEFAULT_CLIP,
    DEFAULT_ORDINAL_C,
    CombinerSpec,
    evaluate_meta_models,
    per_band_diagnostics,
)
from daa.evaluation.metrics import macro_f1
from daa.features.engineered import add_engineered_features
from daa.features.preprocess import build_preprocessor
from daa.features.recode import recode_frame
from daa.models.lgbm_ordinal import cumulative_to_probs
from daa.splits import Fold, get_folds
from daa.utils import json_default

N_CUTS = N_CLASSES - 1
INTERNAL_VAL_FRACTION = float(gbm_ops.INTERNAL_VAL_FRACTION)
SVM_TIME_GATE_MINUTES = 20.0
MODEL_NAMES = {
    "xgb": "xgb_255_fe_ordinal",
    "svm": "svm_fe_ordinal",
    "torch": "torch_embed_255_fe_ordinal",
}
REFERENCE_NAMES = (
    "lgbm_255_fe_ordinal",
    "catboost_255_fe_ordinal",
    "torch_mlp_fe_ordinal",
)
LEVELMAP_TREE_NAMES = (
    "lgbm_levelmaps_fe_ordinal",
    "catboost_levelmaps_fe_ordinal",
)
NEW_MODEL_NAMES = tuple(MODEL_NAMES.values())
INDIVIDUAL_MODEL_NAMES = (*REFERENCE_NAMES, *NEW_MODEL_NAMES)
EVALUATION_MODEL_NAMES = (
    *REFERENCE_NAMES,
    *LEVELMAP_TREE_NAMES,
    *NEW_MODEL_NAMES,
)
CHAMPION_MODELS = tuple(REFERENCE_NAMES)
CHAMPION_MEAN = 0.5084420230373243
CHAMPION_STD = 0.004246858995470805
CHAMPION_POOLED = 0.5087163068326461
CHAMPION_CONFIG = "champion:ordinal_stacking_local_logit:argmax"
EVALUATION_RULES = ("argmax", "+ordinal", "+multipliers")
EVALUATION_OUTPUT_FILENAMES = (
    "ordinal_family_individual.csv",
    "ordinal_family_individual_per_fold.csv",
    "ordinal_family_individual_comparisons.csv",
    "ordinal_family_ensembles.csv",
    "ordinal_family_ensembles_per_fold.csv",
    "ordinal_family_ensemble_fit_diagnostics.csv",
    "ordinal_family_winners_per_band.csv",
    "ordinal_family_evaluation_protocol.json",
)
XGB_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "enable_categorical": True,
    "learning_rate": 0.03,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 10,
    "n_estimators": 2000,
    "early_stopping_rounds": 100,
    "scale_pos_weight": 1.0,
    "eval_metric": "logloss",
    "random_state": SEED,
    "n_jobs": 1,
    "verbosity": 0,
}
SVM_PARAMS: dict[str, Any] = {
    "C": 100.0,
    "gamma": 0.001,
    "kernel": "rbf",
    "class_weight": "balanced",
    "cache_size": 400.0,
    "random_state": SEED,
}
TORCH_PARAMS: dict[str, Any] = {
    "hidden": (128, 64),
    "epochs": 200,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "patience": 20,
    "dropout": 0.2,
}
UNKNOWN_CATEGORY = "__DAA_UNKNOWN_CATEGORY_7f3a9c__"


class TimeGateError(RuntimeError):
    """Raised when the SVM projected runtime needs explicit user approval."""


@dataclass
class StandardData:
    """Standard recode-only inputs and their fold-independent column contract."""

    features: pd.DataFrame
    test_features: pd.DataFrame
    target: pd.Series
    row_ids: pd.Series
    spec: ColumnSpec
    metadata: dict[str, Any]
    engineered_columns: list[str]
    numeric_columns: list[str]
    nominal_columns: list[str]


def _is_missing(value: Any) -> bool:
    """Return whether a scalar category value is missing, including pd.NA."""
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        return bool(missing) if isinstance(missing, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _category_text(value: Any) -> str | None:
    """Normalize a nominal scalar without conflating genuine NaN with text."""
    return None if _is_missing(value) else str(value)


def _numeric_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Return finite-or-NaN float64 values, preserving native missingness."""
    values = np.array(
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64),
        dtype=np.float64,
        copy=True,
    )
    values[~np.isfinite(values)] = np.nan
    return values


def _category_levels(frame: pd.DataFrame, column: str) -> list[str]:
    """Return deterministic non-missing category levels from the supplied rows."""
    levels: set[str] = set()
    for value in frame[column].to_numpy():
        text = _category_text(value)
        if text is not None:
            levels.add(text)
    return sorted(levels)


def load_standard_data(family: str) -> StandardData:
    """Load recode-only data and build exactly the requested 289/105 inputs.

    Reading through ``recode_frame`` directly is intentional: it guarantees
    that this experiment never inherits ``level_maps`` or ``fe2`` from a data
    loader, even if another branch changes ``daa.data.load_train``.
    """
    if family not in MODEL_NAMES:
        raise ValueError(f"unknown family: {family}")
    train_frame = recode_frame(pd.read_csv(TRAIN_PATH, low_memory=False))
    test_frame = recode_frame(pd.read_csv(TEST_PATH, low_memory=False))
    if TARGET not in train_frame.columns:
        raise ValueError(f"{TARGET!r} is missing from the training data")
    target = train_frame[TARGET].astype(int).rename(TARGET)
    features = train_frame.drop(columns=[TARGET])
    test_features = test_frame
    row_ids = pd.Series(np.arange(len(test_features), dtype=int), name="RowId")
    base_spec = explicit_spec(infer_column_spec(features))
    if len(base_spec.input_columns) != 255:
        raise ValueError(f"expected 255 standard inputs, got {len(base_spec.input_columns)}")

    engineered = add_engineered_features(features)
    test_engineered = add_engineered_features(test_features)
    engineered_columns = [column for column in engineered.columns if column not in features.columns]
    if len(engineered_columns) != 34:
        raise ValueError(f"expected 34 standard engineered columns, got {len(engineered_columns)}")
    if list(engineered.columns) != list(test_engineered.columns):
        raise ValueError("engineered train/test columns differ")

    if family in ("xgb", "torch"):
        spec = fe_ops._lgbm_spec(base_spec, engineered, engineered_columns)
        expected_inputs = 289
        metadata: dict[str, Any] = {
            "feature_set": "all+engineered",
            "original_input_columns": 255,
            "input_encoding": "recode.py only; no level_maps and no fe2",
        }
    else:
        spec, svm_metadata = fe_ops._svm_spec(
            base_spec, engineered, engineered_columns, target
        )
        expected_inputs = 105
        metadata = {
            "feature_set": "selected+skip_logic+flags+engineered",
            "original_input_columns": 255,
            "input_encoding": "recode.py only; no level_maps and no fe2",
            **svm_metadata,
        }
    if len(spec.input_columns) != expected_inputs:
        raise ValueError(
            f"{family} expected {expected_inputs} inputs, got {len(spec.input_columns)}"
        )
    if spec.ordinal:
        raise ValueError("this experiment expects ordinal role to be empty")
    return StandardData(
        features=engineered,
        test_features=test_engineered,
        target=target,
        row_ids=row_ids,
        spec=spec,
        metadata=metadata,
        engineered_columns=engineered_columns,
        numeric_columns=list(spec.numeric),
        nominal_columns=list(spec.nominal),
    )


def _internal_split(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Carve the same stratified 12% internal split from outer-train rows only."""
    return train_test_split(
        np.arange(len(labels)),
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=labels,
    )


def _check_probs(probs: np.ndarray, n_rows: int, name: str) -> None:
    """Validate a probability matrix before a smoke test or contract write."""
    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.shape != (n_rows, N_CLASSES):
        raise ValueError(f"{name} has shape {matrix.shape}, expected {(n_rows, N_CLASSES)}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{name} contains non-finite or negative probabilities")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"{name} rows do not sum to one")


def _positive_class_probability(model: Any, features: Any) -> np.ndarray:
    """Extract P(binary label=1), including a constant-model fallback."""
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.classes_)
    if raw.ndim != 2 or raw.shape[0] != len(features):
        raise ValueError("binary classifier returned an invalid probability matrix")
    if raw.shape[1] == 1:
        return np.full(len(features), float(classes[0] == 1), dtype=np.float64)
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError(f"unexpected binary classes: {classes.tolist()}")
    return raw[:, positive[0]]


class FoldNativeCategorical:
    """Fold-local native categorical encoder with a distinct unknown level.

    Numeric columns retain native NaN.  Nominal vocabularies are learned only
    from the rows passed to ``fit``; unseen validation/test levels map to a
    dedicated unknown category while genuine NaN remains NaN.
    """

    def __init__(self, numeric_columns: list[str], nominal_columns: list[str]):
        self.numeric_columns = list(numeric_columns)
        self.nominal_columns = list(nominal_columns)
        self.columns = self.numeric_columns + self.nominal_columns
        self.categories_: dict[str, list[str]] = {}
        self.known_levels_: dict[str, set[str]] = {}
        self.unknown_levels_: dict[str, str] = {}

    def fit(self, frame: pd.DataFrame) -> FoldNativeCategorical:
        """Learn category vocabularies exclusively from ``frame``."""
        self.categories_ = {}
        self.known_levels_ = {}
        self.unknown_levels_ = {}
        for column in self.nominal_columns:
            levels = _category_levels(frame, column)
            unknown = UNKNOWN_CATEGORY
            while unknown in levels:
                unknown += "_"
            self.known_levels_[column] = set(levels)
            self.unknown_levels_[column] = unknown
            self.categories_[column] = [*levels, unknown]
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted numeric/categorical representation to ``frame``."""
        if not self.categories_ and self.nominal_columns:
            raise RuntimeError("FoldNativeCategorical is not fitted")
        output = frame[self.columns].copy()
        for column in self.numeric_columns:
            output[column] = _numeric_values(frame, column)
        for column in self.nominal_columns:
            known = self.known_levels_[column]
            unknown = self.unknown_levels_[column]
            values: list[str | float] = []
            for value in frame[column].to_numpy():
                text = _category_text(value)
                if text is None:
                    values.append(np.nan)
                elif text in known:
                    values.append(text)
                else:
                    values.append(unknown)
            output[column] = pd.Categorical(values, categories=self.categories_[column])
        return output

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fit on ``frame`` and return its transformed representation."""
        return self.fit(frame).transform(frame)


class OrdinalXGBoost:
    """Fifteen unweighted binary XGBoost models for ``P(y > k)``."""

    def __init__(self, params: dict[str, Any]):
        self.params = dict(params)
        self.models_: list[Any] = []
        self.constants_: list[float | None] = []
        self.best_iterations_: list[int] = []

    def fit(self, features: pd.DataFrame, labels: np.ndarray, *, eval_features: pd.DataFrame, eval_labels: np.ndarray) -> OrdinalXGBoost:
        """Fit every cut with early stopping on the supplied internal split."""
        labels = np.asarray(labels, dtype=np.int64)
        eval_labels = np.asarray(eval_labels, dtype=np.int64)
        self.models_ = []
        self.constants_ = []
        self.best_iterations_ = []
        for cut in range(N_CUTS):
            binary = (labels > cut).astype(np.int64)
            eval_binary = (eval_labels > cut).astype(np.int64)
            if np.unique(binary).size < 2 or np.unique(eval_binary).size < 2:
                # A constant cut is visible in the fold metadata.  Use only
                # subtrain prevalence; an internal 0/1 mean would erase all
                # higher bands after monotone cumulative conversion.
                self.models_.append(None)
                self.constants_.append(float(binary.mean()))
                self.best_iterations_.append(0)
                continue
            model = XGBClassifier(**self.params)
            model.fit(
                features,
                binary,
                eval_set=[(eval_features, eval_binary)],
                verbose=False,
            )
            self.models_.append(model)
            self.constants_.append(None)
            best_iteration = getattr(model, "best_iteration", None)
            if best_iteration is None:
                best_iteration = getattr(model, "best_iteration_", 0)
            self.best_iterations_.append(int(best_iteration or 0))
        return self

    def predict_cumulative(self, features: pd.DataFrame) -> np.ndarray:
        """Return independent cumulative probabilities before monotone repair."""
        if len(self.models_) != N_CUTS:
            raise RuntimeError("OrdinalXGBoost is not fitted")
        columns = []
        for model, constant in zip(self.models_, self.constants_):
            if model is None:
                columns.append(np.full(len(features), float(constant), dtype=np.float64))
            else:
                columns.append(_positive_class_probability(model, features))
        return np.clip(np.column_stack(columns), 0.0, 1.0)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Convert cumulative outputs to normalized 16-class probabilities."""
        return cumulative_to_probs(self.predict_cumulative(features))


class OrdinalSVM:
    """Fifteen binary SVCs with internal-holdout 1D Platt calibration."""

    def __init__(self, params: dict[str, Any]):
        self.params = dict(params)
        self.models_: list[Any] = []
        self.calibrators_: list[Any] = []
        self.constants_: list[float | None] = []
        self.fallback_calibrations_ = 0

    def fit(self, features: np.ndarray, labels: np.ndarray, *, eval_features: np.ndarray, eval_labels: np.ndarray) -> OrdinalSVM:
        """Fit SVCs on subtrain and calibrators only on internal-holdout scores."""
        labels = np.asarray(labels, dtype=np.int64)
        eval_labels = np.asarray(eval_labels, dtype=np.int64)
        self.models_ = []
        self.calibrators_ = []
        self.constants_ = []
        self.fallback_calibrations_ = 0
        for cut in range(N_CUTS):
            binary = (labels > cut).astype(np.int64)
            eval_binary = (eval_labels > cut).astype(np.int64)
            if np.unique(binary).size < 2:
                self.models_.append(None)
                self.calibrators_.append(None)
                self.constants_.append(float(binary.mean()))
                continue
            model = SVC(**self.params)
            model.fit(features, binary)
            if np.unique(eval_binary).size < 2:
                # A 1D logistic calibrator cannot be fitted to one class.
                # Fall back to subtrain prevalence, never the internal 0/1
                # mean: the latter would zero every higher band after the
                # monotone cumulative conversion.  Outer validation is unused.
                self.models_.append(model)
                self.calibrators_.append(None)
                self.constants_.append(float(binary.mean()))
                self.fallback_calibrations_ += 1
                continue
            internal_scores = np.asarray(
                model.decision_function(eval_features), dtype=np.float64
            ).reshape(-1, 1)
            calibrator = LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                random_state=SEED,
            )
            calibrator.fit(internal_scores, eval_binary)
            self.models_.append(model)
            self.calibrators_.append(calibrator)
            self.constants_.append(None)
        return self

    def predict_cumulative(self, features: np.ndarray) -> np.ndarray:
        """Return calibrated cumulative probabilities for all 15 cuts."""
        if len(self.models_) != N_CUTS:
            raise RuntimeError("OrdinalSVM is not fitted")
        columns = []
        for model, calibrator, constant in zip(
            self.models_, self.calibrators_, self.constants_
        ):
            if model is None or calibrator is None:
                columns.append(np.full(len(features), float(constant), dtype=np.float64))
                continue
            scores = np.asarray(
                model.decision_function(features), dtype=np.float64
            ).reshape(-1, 1)
            raw = np.asarray(calibrator.predict_proba(scores), dtype=np.float64)
            classes = np.asarray(calibrator.classes_)
            positive = np.flatnonzero(classes == 1)
            if len(positive) != 1:
                raise ValueError(f"unexpected calibrator classes: {classes.tolist()}")
            columns.append(raw[:, positive[0]])
        return np.clip(np.column_stack(columns), 0.0, 1.0)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Convert calibrated cumulative outputs to 16-class probabilities."""
        return cumulative_to_probs(self.predict_cumulative(features))


class FoldEmbeddingPreprocessor:
    """Fold-local numeric and categorical preprocessing for embedding MLP.

    Numeric output contains scaled median-imputed values followed by one
    explicit missing indicator per numeric column.  Each nominal column has
    index 0 for genuine NaN, index 1 for unseen categories, and known levels
    starting at 2.  Vocabulary and numeric statistics are fitted only on the
    rows supplied to ``fit``.
    """

    def __init__(self, numeric_columns: list[str], nominal_columns: list[str]):
        self.numeric_columns = list(numeric_columns)
        self.nominal_columns = list(nominal_columns)
        self.medians_: list[float] = []
        self.means_: list[float] = []
        self.scales_: list[float] = []
        self.vocabs_: dict[str, dict[str, int]] = {}
        self.embedding_dims_: dict[str, int] = {}
        self.vocabulary_sizes_: dict[str, int] = {}

    def fit(self, frame: pd.DataFrame) -> FoldEmbeddingPreprocessor:
        """Fit numeric statistics and nominal vocabularies on ``frame`` only."""
        self.medians_ = []
        self.means_ = []
        self.scales_ = []
        for column in self.numeric_columns:
            values = _numeric_values(frame, column)
            finite = np.isfinite(values)
            median = float(np.median(values[finite])) if finite.any() else 0.0
            imputed = np.where(finite, values, median)
            mean = float(imputed.mean()) if len(imputed) else 0.0
            scale = float(imputed.std()) if len(imputed) else 1.0
            self.medians_.append(median)
            self.means_.append(mean)
            self.scales_.append(scale if scale > 1e-12 else 1.0)

        self.vocabs_ = {}
        self.embedding_dims_ = {}
        self.vocabulary_sizes_ = {}
        for column in self.nominal_columns:
            levels = _category_levels(frame, column)
            self.vocabs_[column] = {level: index + 2 for index, level in enumerate(levels)}
            self.embedding_dims_[column] = min(16, max(2, (len(levels) + 1) // 2))
            self.vocabulary_sizes_[column] = len(levels) + 2
        return self

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(numeric_float32, categorical_int64)`` matrices."""
        if len(self.medians_) != len(self.numeric_columns):
            raise RuntimeError("FoldEmbeddingPreprocessor is not fitted")
        scaled_columns: list[np.ndarray] = []
        missing_columns: list[np.ndarray] = []
        for index, column in enumerate(self.numeric_columns):
            values = _numeric_values(frame, column)
            missing = ~np.isfinite(values)
            imputed = np.where(missing, self.medians_[index], values)
            scaled_columns.append((imputed - self.means_[index]) / self.scales_[index])
            missing_columns.append(missing.astype(np.float32))
        if scaled_columns:
            numeric = np.column_stack([*scaled_columns, *missing_columns]).astype(np.float32)
        else:
            numeric = np.empty((len(frame), 0), dtype=np.float32)

        categorical = np.zeros((len(frame), len(self.nominal_columns)), dtype=np.int64)
        for column_index, column in enumerate(self.nominal_columns):
            vocabulary = self.vocabs_[column]
            for row_index, value in enumerate(frame[column].to_numpy()):
                text = _category_text(value)
                categorical[row_index, column_index] = (
                    0 if text is None else vocabulary.get(text, 1)
                )
        return numeric, categorical

    def fit_transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Fit on ``frame`` and return its numeric/categorical matrices."""
        return self.fit(frame).transform(frame)

    def metadata(self) -> dict[str, Any]:
        """Return fold-specific embedding metadata safe for JSON serialization."""
        return {
            "numeric_input_columns": len(self.numeric_columns),
            "numeric_missing_indicators": len(self.numeric_columns),
            "nominal_input_columns": len(self.nominal_columns),
            "nan_index": 0,
            "unknown_index": 1,
            "embedding_dims": dict(self.embedding_dims_),
            "vocabulary_sizes": dict(self.vocabulary_sizes_),
            "embedding_dimension_rule": "min(16, max(2, (n_cat + 1) // 2))",
        }


class EmbeddingOrdinalNet(nn.Module):
    """MLP with one compact embedding per nominal column and 15 ordinal logits."""

    def __init__(
        self,
        numeric_dim: int,
        vocabulary_sizes: list[int],
        embedding_dims: list[int],
        *,
        hidden: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ):
        super().__init__()
        if len(vocabulary_sizes) != len(embedding_dims):
            raise ValueError("one vocabulary size and embedding dimension per nominal column")
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(vocabulary_size, embedding_dim)
                for vocabulary_size, embedding_dim in zip(vocabulary_sizes, embedding_dims)
            ]
        )
        input_dim = numeric_dim + sum(embedding_dims)
        layers: list[nn.Module] = []
        for width in hidden:
            layers.extend(
                [
                    nn.Linear(input_dim, width),
                    nn.LayerNorm(width),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            input_dim = width
        layers.append(nn.Linear(input_dim, N_CUTS))
        self.network = nn.Sequential(*layers)
        self.input_dim = input_dim

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        """Concatenate scaled numeric features and all nominal embeddings."""
        embedded = [
            embedding(categorical[:, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        features = torch.cat([numeric, *embedded], dim=1)
        return self.network(features)


def _cumulative_targets(labels: np.ndarray) -> np.ndarray:
    """Return float32 targets ``[1(y > 0), ..., 1(y > 14)]``."""
    values = np.asarray(labels, dtype=np.int64)
    return (values[:, None] > np.arange(N_CUTS)[None, :]).astype(np.float32)


@torch.no_grad()
def _embedding_score(
    model: EmbeddingOrdinalNet,
    numeric: np.ndarray,
    categorical: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Return internal macro F1 and BCE loss without updating the model."""
    model.eval()
    numeric_tensor = torch.from_numpy(np.array(numeric, dtype=np.float32))
    categorical_tensor = torch.from_numpy(np.array(categorical, dtype=np.int64))
    target_tensor = torch.from_numpy(_cumulative_targets(labels))
    logits = model(numeric_tensor, categorical_tensor)
    loss = float(nn.BCEWithLogitsLoss()(logits, target_tensor).item())
    probabilities = cumulative_to_probs(torch.sigmoid(logits).numpy())
    return macro_f1(labels, probabilities.argmax(axis=1)), loss


@torch.no_grad()
def predict_embedding_probs(
    model: EmbeddingOrdinalNet,
    numeric: np.ndarray,
    categorical: np.ndarray,
    *,
    batch_size: int = 4096,
) -> np.ndarray:
    """Predict normalized 16-class probabilities in bounded-memory batches."""
    model.eval()
    cumulative_batches = []
    for start in range(0, len(numeric), batch_size):
        numeric_batch = torch.from_numpy(
            np.array(numeric[start : start + batch_size], dtype=np.float32)
        )
        categorical_batch = torch.from_numpy(
            np.array(categorical[start : start + batch_size], dtype=np.int64)
        )
        logits = model(numeric_batch, categorical_batch)
        cumulative_batches.append(torch.sigmoid(logits).numpy())
    if not cumulative_batches:
        raise ValueError("cannot predict an empty embedding batch")
    return cumulative_to_probs(np.vstack(cumulative_batches))


def train_embedding_model(
    numeric_train: np.ndarray,
    categorical_train: np.ndarray,
    labels_train: np.ndarray,
    numeric_internal: np.ndarray,
    categorical_internal: np.ndarray,
    labels_internal: np.ndarray,
    vocabulary_sizes: list[int],
    embedding_dims: list[int],
    params: dict[str, Any],
) -> tuple[EmbeddingOrdinalNet, dict[str, Any]]:
    """Train with unweighted cumulative BCE and internal macro-F1 stopping."""
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    numeric_tensor = torch.from_numpy(np.array(numeric_train, dtype=np.float32))
    categorical_tensor = torch.from_numpy(np.array(categorical_train, dtype=np.int64))
    target_tensor = torch.from_numpy(_cumulative_targets(labels_train))
    model = EmbeddingOrdinalNet(
        numeric_train.shape[1],
        vocabulary_sizes,
        embedding_dims,
        hidden=tuple(params["hidden"]),
        dropout=float(params["dropout"]),
    )
    loss_fn = nn.BCEWithLogitsLoss()  # Deliberately no weight or pos_weight.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        TensorDataset(numeric_tensor, categorical_tensor, target_tensor),
        batch_size=int(params["batch_size"]),
        shuffle=True,
        generator=generator,
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_internal_f1 = -1.0
    stale_epochs = 0
    epochs_run = 0
    for epoch in range(int(params["epochs"])):
        model.train()
        for numeric_batch, categorical_batch, target_batch in loader:
            optimizer.zero_grad()
            logits = model(numeric_batch, categorical_batch)
            loss = loss_fn(logits, target_batch)
            loss.backward()
            optimizer.step()
        epochs_run = epoch + 1
        internal_f1, _internal_loss = _embedding_score(
            model,
            numeric_internal,
            categorical_internal,
            labels_internal,
        )
        if internal_f1 > best_internal_f1:
            best_internal_f1 = internal_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(params["patience"]):
                break
    if best_state is None:
        raise RuntimeError("embedding training did not produce a best state")
    model.load_state_dict(best_state)
    model.eval()
    info = {
        "best_epoch": int(best_epoch),
        "best_internal_macro_f1": float(best_internal_f1),
        "epochs_run": int(epochs_run),
        "n_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    return model, info


def _outer_parts(data: StandardData, fold: Fold) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return outer-training frame/labels and positional subtrain/internal indices."""
    outer_features = data.features.iloc[fold.train_idx]
    outer_labels = data.target.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    subtrain_idx, internal_idx = _internal_split(outer_labels)
    return outer_features, outer_labels, subtrain_idx, internal_idx


def run_xgb_fold(data: StandardData, fold: Fold, params: dict[str, Any]) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one frozen fold of cumulative XGBoost models."""
    started = time.perf_counter()
    outer_features, outer_labels, subtrain_idx, internal_idx = _outer_parts(data, fold)
    encoder = FoldNativeCategorical(data.numeric_columns, data.nominal_columns)
    subtrain_features = encoder.fit_transform(outer_features.iloc[subtrain_idx])
    internal_features = encoder.transform(outer_features.iloc[internal_idx])
    validation_features = encoder.transform(data.features.iloc[fold.val_idx])
    test_features = encoder.transform(data.test_features)
    model = OrdinalXGBoost(params)
    model.fit(
        subtrain_features,
        outer_labels[subtrain_idx],
        eval_features=internal_features,
        eval_labels=outer_labels[internal_idx],
    )
    validation_probs = model.predict_proba(validation_features)
    test_probs = model.predict_proba(test_features)
    _check_probs(validation_probs, len(fold.val_idx), "XGB validation probabilities")
    _check_probs(test_probs, len(data.row_ids), "XGB test probabilities")
    validation_labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(validation_labels, validation_probs.argmax(axis=1)),
        "mean_best_iteration": float(np.mean(model.best_iterations_)),
        "constant_cuts": int(sum(cut_model is None for cut_model in model.models_)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, validation_probs, test_probs


def run_svm_fold(data: StandardData, fold: Fold, params: dict[str, Any]) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one frozen fold of calibrated binary SVMs."""
    started = time.perf_counter()
    outer_features, outer_labels, subtrain_idx, internal_idx = _outer_parts(data, fold)
    preprocessor = build_preprocessor(data.spec, variant="impute")
    subtrain_features = np.asarray(
        preprocessor.fit_transform(outer_features.iloc[subtrain_idx]), dtype=np.float64
    )
    internal_features = np.asarray(
        preprocessor.transform(outer_features.iloc[internal_idx]), dtype=np.float64
    )
    validation_features = np.asarray(
        preprocessor.transform(data.features.iloc[fold.val_idx]), dtype=np.float64
    )
    test_features = np.asarray(preprocessor.transform(data.test_features), dtype=np.float64)
    model = OrdinalSVM(params)
    model.fit(
        subtrain_features,
        outer_labels[subtrain_idx],
        eval_features=internal_features,
        eval_labels=outer_labels[internal_idx],
    )
    validation_probs = model.predict_proba(validation_features)
    test_probs = model.predict_proba(test_features)
    _check_probs(validation_probs, len(fold.val_idx), "SVM validation probabilities")
    _check_probs(test_probs, len(data.row_ids), "SVM test probabilities")
    validation_labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(validation_labels, validation_probs.argmax(axis=1)),
        "constant_cuts": int(sum(cut_model is None for cut_model in model.models_)),
        "fallback_calibrations": int(model.fallback_calibrations_),
        "transformed_features": int(subtrain_features.shape[1]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, validation_probs, test_probs


def run_torch_fold(data: StandardData, fold: Fold, params: dict[str, Any]) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Fit one frozen fold of the embedding-based ordinal MLP."""
    started = time.perf_counter()
    outer_features, outer_labels, subtrain_idx, internal_idx = _outer_parts(data, fold)
    preprocessor = FoldEmbeddingPreprocessor(data.numeric_columns, data.nominal_columns)
    subtrain_numeric, subtrain_categorical = preprocessor.fit_transform(
        outer_features.iloc[subtrain_idx]
    )
    internal_numeric, internal_categorical = preprocessor.transform(
        outer_features.iloc[internal_idx]
    )
    validation_numeric, validation_categorical = preprocessor.transform(
        data.features.iloc[fold.val_idx]
    )
    test_numeric, test_categorical = preprocessor.transform(data.test_features)
    vocabulary_sizes = [preprocessor.vocabulary_sizes_[column] for column in data.nominal_columns]
    embedding_dims = [preprocessor.embedding_dims_[column] for column in data.nominal_columns]
    model, info = train_embedding_model(
        subtrain_numeric,
        subtrain_categorical,
        outer_labels[subtrain_idx],
        internal_numeric,
        internal_categorical,
        outer_labels[internal_idx],
        vocabulary_sizes,
        embedding_dims,
        params,
    )
    validation_probs = predict_embedding_probs(model, validation_numeric, validation_categorical)
    test_probs = predict_embedding_probs(model, test_numeric, test_categorical)
    _check_probs(validation_probs, len(fold.val_idx), "Torch validation probabilities")
    _check_probs(test_probs, len(data.row_ids), "Torch test probabilities")
    validation_labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(validation_labels, validation_probs.argmax(axis=1)),
        **info,
        "numeric_input_features": int(subtrain_numeric.shape[1]),
        "embedding_input_features": int(sum(embedding_dims)),
        "total_input_features": int(subtrain_numeric.shape[1] + sum(embedding_dims)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, validation_probs, test_probs


def _run_fold(data: StandardData, family: str, fold: Fold, params: dict[str, Any]):
    """Dispatch one fold to the requested family implementation."""
    if family == "xgb":
        return run_xgb_fold(data, fold, params)
    if family == "svm":
        return run_svm_fold(data, fold, params)
    if family == "torch":
        return run_torch_fold(data, fold, params)
    raise ValueError(f"unknown family: {family}")


def _ensure_new_outputs(model_name: str, score_path: Path) -> None:
    """Refuse to overwrite an existing contract or score CSV."""
    directory = contract_dir(model_name)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")
    if score_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {score_path}")


def _family_metadata(data: StandardData, family: str, params: dict[str, Any], scores: pd.DataFrame, folds: list[Fold], gate: dict[str, Any]) -> dict[str, Any]:
    """Collect model, preprocessing and protocol provenance for ``save_contract``."""
    common: dict[str, Any] = {
        **data.metadata,
        "n_input_columns": len(data.spec.input_columns),
        "numeric_input_columns": len(data.numeric_columns),
        "nominal_input_columns": len(data.nominal_columns),
        "engineered_columns": data.engineered_columns,
        "model_type": f"15 binary cumulative classifiers for P(y > k), k=0..{N_CUTS - 1}",
        "cuts": list(range(N_CUTS)),
        "conversion": "daa.models.lgbm_ordinal.cumulative_to_probs: clip + np.minimum.accumulate + adjacent differences + clip/normalize",
        "internal_val_fraction": INTERNAL_VAL_FRACTION,
        "internal_split": "stratified on the original 16-band target within each outer-training fold",
        "preprocessing_fit": "internal subtrain only (88% of outer-training rows); internal/outer validation and test are transform-only",
        "feature_selection": (
            "fixed persisted global k=40 shortlist inherited from svm_fe; not reselected inside folds; scores inherit its selection bias"
            if family == "svm"
            else "all 255 recode-only inputs plus 34 stateless engineered features; no label-derived shortlist"
        ),
        "constant_cuts": int(scores["constant_cuts"].sum()) if "constant_cuts" in scores else 0,
        "n_repeats": max(fold.repeat for fold in folds) + 1,
        "n_folds": len(folds),
        "seed": SEED,
        "script": "scripts/ordinal_family_cv.py",
        "kaggle_submission": "not generated or sent",
        "mean_elapsed_seconds": float(scores["elapsed_seconds"].mean()),
        "time_gate": gate,
    }
    if family == "xgb":
        common.update(
            {
                "params": dict(params),
                "class_weight": None,
                "scale_pos_weight": float(params["scale_pos_weight"]),
                "preprocessing": "native numeric NaN; fold-local pandas categoricals with dedicated unknown level and genuine NaN preserved",
                "early_stopping": "XGBoost logloss on internal 12% for each binary cut",
                "mean_best_iteration": float(scores["mean_best_iteration"].mean()),
            }
        )
    elif family == "svm":
        common.update(
            {
                "params": dict(params),
                "base_class_weight": params["class_weight"],
                "calibrator_class_weight": None,
                "preprocessing": "median imputation + StandardScaler + one-hot, fitted on subtrain only",
                "calibration": "1D LogisticRegression Platt scaling of each SVC decision_function, fitted only on internal 12% scores/labels",
                "calibrator_params": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "penalty": "sklearn default L2"},
                "fallback_calibrations": int(scores["fallback_calibrations"].sum()),
                "transformed_feature_counts": sorted(scores["transformed_features"].unique().tolist()),
            }
        )
    else:
        common.update(
            {
                "params": {**params, "hidden": list(params["hidden"])},
                "model_type": f"single joint MLP with 15 cumulative logits for P(y > k), k=0..{N_CUTS - 1}",
                "class_weight": None,
                "pos_weight": None,
                "loss": "BCEWithLogitsLoss",
                "architecture": "per-column nn.Embedding + numeric missing indicators + Linear/LayerNorm/ReLU/Dropout MLP",
                "preprocessing": "fold-local median imputation, explicit numeric missing indicators, StandardScaler, and nominal vocabularies with NaN=0/unknown=1",
                "early_stopping": "macro F1 after sigmoid + cumulative conversion on internal 12%; best weights restored",
                "mean_best_epoch": float(scores["best_epoch"].mean()),
                "mean_epochs_run": float(scores["epochs_run"].mean()),
                "mean_parameters": float(scores["n_parameters"].mean()),
                "transformed_feature_counts": sorted(scores["total_input_features"].unique().tolist()),
                "embedding_dimension_rule": "min(16, max(2, (n_cat + 1) // 2)); NaN index 0 and unknown index 1",
            }
        )
    return common


def run_family(family: str, *, smoke: bool, n_jobs: int, params: dict[str, Any], allow_long: bool) -> None:
    """Run a smoke fold or a full guarded 15-fold contract for one family."""
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    data = load_standard_data(family)
    folds = get_folds(data.target)
    if len(folds) != 15:
        raise ValueError(f"expected 15 frozen folds, got {len(folds)}")
    model_name = MODEL_NAMES[family]
    score_path = OUTPUTS_DIR / f"{model_name}_cv.csv"
    if not smoke:
        _ensure_new_outputs(model_name, score_path)
    print(
        f"running {family} on {len(data.spec.input_columns)} inputs "
        f"({len(data.numeric_columns)} numeric + {len(data.nominal_columns)} nominal); "
        f"folds={1 if smoke else len(folds)}, cuts={N_CUTS}, internal_validation={INTERNAL_VAL_FRACTION:.0%}",
        flush=True,
    )
    if smoke:
        result = _run_fold(data, family, folds[0], params)
        row, val_idx, validation_probs, test_probs = result
        if not np.array_equal(val_idx, folds[0].val_idx):
            raise RuntimeError("smoke validation indices changed")
        elapsed = float(row["elapsed_seconds"])
        sequential_minutes = elapsed * len(folds) / 60.0
        parallel_minutes = sequential_minutes / n_jobs
        print(f"smoke fold row: {row}", flush=True)
        print(f"smoke probabilities: val={validation_probs.shape}, test={test_probs.shape}", flush=True)
        print(f"smoke wall time: {elapsed:.3f} seconds", flush=True)
        print(
            f"projected 15-fold time: {sequential_minutes:.2f} min sequential; "
            f"{parallel_minutes:.2f} min idealized with {n_jobs} workers",
            flush=True,
        )
        if family == "svm" and max(sequential_minutes, parallel_minutes) > SVM_TIME_GATE_MINUTES:
            print("TIME GATE: projection exceeds 20 minutes; full SVM run requires explicit confirmation", flush=True)
        print("smoke only: no score CSV, OOF contract, or Kaggle submission written", flush=True)
        return

    gate: dict[str, Any] = {"threshold_minutes": SVM_TIME_GATE_MINUTES, "allow_long": bool(allow_long)}
    started = time.perf_counter()
    if family == "svm":
        # Time one complete fold before launching the remaining workers.  The
        # first result is reused when the gate passes, avoiding duplicate work.
        first_result = _run_fold(data, family, folds[0], params)
        first_elapsed = float(first_result[0]["elapsed_seconds"])
        sequential_minutes = first_elapsed * len(folds) / 60.0
        parallel_minutes = sequential_minutes / n_jobs
        gate.update(
            {
                "first_fold_seconds": first_elapsed,
                "projected_sequential_minutes": sequential_minutes,
                "projected_parallel_minutes": parallel_minutes,
                "gate_passed": bool(
                    allow_long
                    or max(sequential_minutes, parallel_minutes) <= SVM_TIME_GATE_MINUTES
                ),
            }
        )
        print(
            f"SVM time gate: first fold={first_elapsed:.3f}s; "
            f"projected={sequential_minutes:.2f} min sequential / "
            f"{parallel_minutes:.2f} min idealized with {n_jobs} workers",
            flush=True,
        )
        if not gate["gate_passed"]:
            raise TimeGateError(
                f"projected SVM runtime exceeds {SVM_TIME_GATE_MINUTES:.0f} minutes; "
                "no full run or contract was written. Awaiting explicit user confirmation "
                "(or authorization for a faster alternative)."
            )
        results = [first_result]
        if len(folds) > 1:
            results.extend(
                Parallel(n_jobs=n_jobs, verbose=5)(
                    delayed(_run_fold)(data, family, fold, params) for fold in folds[1:]
                )
            )
    else:
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_run_fold)(data, family, fold, params) for fold in folds
        )
    gate["wall_minutes"] = (time.perf_counter() - started) / 60.0
    scores = pd.DataFrame([result[0] for result in results]).sort_values(["repeat", "fold"])
    entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
    n_repeats = max(fold.repeat for fold in folds) + 1
    oof_probs = aggregate_oof_probs(len(data.target), entries, n_repeats)
    test_probs = average_test_probs([result[3] for result in results])
    _check_probs(oof_probs, len(data.target), "OOF probabilities")
    _check_probs(test_probs, len(data.row_ids), "test probabilities")

    # Validate provenance before creating any output.  save_contract uses a
    # plain json.dumps, so discovering a numpy scalar afterwards would leave a
    # score CSV and a partial contract behind.
    metadata = _family_metadata(data, family, params, scores, folds, gate)
    json.dumps(metadata)

    # Re-check after parallel work so a concurrent run cannot be overwritten.
    _ensure_new_outputs(model_name, score_path)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with score_path.open("x", encoding="utf-8") as handle:
        scores.to_csv(handle, index=False)
    print(scores.to_string(index=False))
    print(
        f"\nmacro F1 over {len(scores)} frozen folds: "
        f"{scores['val_macro_f1'].mean():.10f} +/- "
        f"{scores['val_macro_f1'].std(ddof=0):.10f} | wrote {score_path}",
        flush=True,
    )
    directory = save_contract(
        model_name,
        oof_probs,
        test_probs,
        n_train=len(data.target),
        n_test=len(data.row_ids),
        meta=metadata,
    )
    print(
        f"wrote OOF contract: {directory} "
        f"(oof_probs {oof_probs.shape}, test_probs {test_probs.shape})",
        flush=True,
    )


def _ensure_evaluation_outputs_absent() -> None:
    """Refuse to replace any prior ordinal-family evaluation artifact."""
    for filename in EVALUATION_OUTPUT_FILENAMES:
        path = OUTPUTS_DIR / filename
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def _expected_row_splits(labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the independent row split used to audit the evaluation helpers."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(labels)), labels))


def _assert_row_splits(
    actual: list[tuple[np.ndarray, np.ndarray]],
    expected: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Require every evaluation call to use exactly the same row folds."""
    if len(actual) != len(expected):
        raise RuntimeError("row-CV fold count changed between evaluation calls")
    for fold_no, ((actual_train, actual_eval), (expected_train, expected_eval)) in enumerate(
        zip(actual, expected)
    ):
        if not np.array_equal(actual_train, expected_train) or not np.array_equal(
            actual_eval, expected_eval
        ):
            raise RuntimeError(f"row-CV split mismatch in fold {fold_no}")


def _load_evaluation_contracts() -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Load labels and every required OOF contract without writing test output."""
    labels = pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET].to_numpy(dtype=np.int64)
    if not np.array_equal(np.unique(labels), np.arange(N_CLASSES)):
        raise ValueError("evaluation requires all 16 target bands in the training data")
    matrices: dict[str, np.ndarray] = {}
    provenance: dict[str, Any] = {}
    for name in EVALUATION_MODEL_NAMES:
        oof_probs, _test_probs, meta = load_contract(name)
        if oof_probs.shape != (len(labels), N_CLASSES):
            raise ValueError(
                f"{name} OOF shape {oof_probs.shape} does not match {(len(labels), N_CLASSES)}"
            )
        matrices[name] = oof_probs
        provenance[name] = {
            key: meta.get(key)
            for key in (
                "n_train",
                "n_test",
                "git_sha",
                "feature_set",
                "input_encoding",
                "feature_selection",
                "model_type",
            )
            if key in meta
        }
    return labels, matrices, provenance


def _frozen_fold_metrics(model_name: str) -> dict[str, Any]:
    """Read the frozen 15-fold argmax scores for one individual model."""
    path = OUTPUTS_DIR / f"{model_name}_cv.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing frozen-fold score CSV for {model_name}: {path}")
    scores = pd.read_csv(path)
    required = {"repeat", "fold", "val_macro_f1"}
    if not required.issubset(scores.columns):
        raise ValueError(f"{path} is missing columns {sorted(required - set(scores.columns))}")
    if len(scores) != 15 or scores.duplicated(["repeat", "fold"]).any():
        raise ValueError(f"{path} must contain 15 unique frozen folds")
    values = scores["val_macro_f1"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite macro F1 values")
    return {
        "frozen_15_fold_argmax_mean": float(values.mean()),
        "frozen_15_fold_argmax_std": float(values.std(ddof=0)),
        "frozen_15_fold_argmax_folds": len(values),
    }


def _evaluate_individual(
    labels: np.ndarray, matrices: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each base model directly with the project's honest row-CV helper."""
    _table, raw = honest_row_cv(
        {name: matrices[name] for name in INDIVIDUAL_MODEL_NAMES},
        labels,
        n_splits=5,
        seed=SEED,
        include_multipliers=True,
    )
    frames: list[pd.DataFrame] = []
    for model_name in INDIVIDUAL_MODEL_NAMES:
        for rule in EVALUATION_RULES:
            config = (
                f"{model_name} (argmax)"
                if rule == "argmax"
                else f"{model_name} {rule}"
            )
            selected = raw.loc[raw["config"] == config].copy()
            if len(selected) != 5:
                raise RuntimeError(f"expected five row folds for {config}, got {len(selected)}")
            selected["config_id"] = f"{model_name}:individual:{rule}"
            selected["model"] = model_name
            selected["rule"] = rule
            frames.append(selected)
    per_fold = pd.concat(frames, ignore_index=True).rename(
        columns={"macro_f1": "eval_macro_f1"}
    )
    summary = (
        per_fold.groupby(["config_id", "model", "rule"], sort=False)
        .agg(
            row_cv_mean=("eval_macro_f1", "mean"),
            row_cv_std=("eval_macro_f1", "std"),
            row_cv_folds=("eval_macro_f1", "count"),
        )
        .reset_index()
    )
    summary["row_cv_std"] = summary["row_cv_std"].fillna(0.0)
    frozen = pd.DataFrame(
        [{"model": name, **_frozen_fold_metrics(name)} for name in INDIVIDUAL_MODEL_NAMES]
    )
    summary = summary.merge(frozen, on="model", how="left", validate="many_to_one")
    summary["model_role"] = np.where(
        summary["model"].isin(REFERENCE_NAMES), "reference", "new"
    )
    summary["model_order"] = summary["model"].map(
        {name: index for index, name in enumerate(INDIVIDUAL_MODEL_NAMES)}
    )
    summary["rule_order"] = summary["rule"].map(
        {rule: index for index, rule in enumerate(EVALUATION_RULES)}
    )
    summary = summary.sort_values(["model_order", "rule_order"]).drop(
        columns=["model_order", "rule_order"]
    ).reset_index(drop=True)
    return summary, per_fold


def _individual_comparisons(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare every new family with every requested reference and rule."""
    lookup = summary.set_index(["model", "rule"])

    def value(model: str, rule: str, column: str) -> float:
        return float(lookup.loc[(model, rule), column])

    rows: list[dict[str, Any]] = []
    for new_model in NEW_MODEL_NAMES:
        for reference_model in REFERENCE_NAMES:
            for rule in EVALUATION_RULES:
                new_mean = value(new_model, rule, "row_cv_mean")
                reference_mean = value(reference_model, rule, "row_cv_mean")
                new_frozen = value(new_model, rule, "frozen_15_fold_argmax_mean")
                reference_frozen = value(reference_model, rule, "frozen_15_fold_argmax_mean")
                rows.append(
                    {
                        "new_model": new_model,
                        "reference_model": reference_model,
                        "rule": rule,
                        "new_row_cv_mean": new_mean,
                        "reference_row_cv_mean": reference_mean,
                        "delta_row_cv_mean": new_mean - reference_mean,
                        "new_row_cv_std": value(new_model, rule, "row_cv_std"),
                        "reference_row_cv_std": value(reference_model, rule, "row_cv_std"),
                        "new_frozen_15_fold_argmax_mean": new_frozen,
                        "reference_frozen_15_fold_argmax_mean": reference_frozen,
                        "delta_frozen_15_fold_argmax_mean": new_frozen - reference_frozen,
                    }
                )
    return pd.DataFrame(rows)


def _ensemble_specs() -> tuple[CombinerSpec, ...]:
    """Return only the requested ensemble combiners, with champion settings."""
    return (
        CombinerSpec(
            name="ordinal_stacking_local_logit",
            family="ordinal_stacking",
            variant="local_logit",
            C=float(DEFAULT_ORDINAL_C),
            window=False,
            logit=True,
        ),
        CombinerSpec(name="soft_voting", family="soft_voting", variant="simplex"),
    )


def _base_ensemble_subsets() -> dict[str, list[str]]:
    """Return the champion, step-0 hybrids, and one-family additions."""
    champion = list(CHAMPION_MODELS)
    levelmaps_trees = list(LEVELMAP_TREE_NAMES)
    return {
        "champion": champion,
        "levelmaps_gbm_old_torch": [
            *levelmaps_trees,
            "torch_mlp_fe_ordinal",
        ],
        "champion_plus_levelmaps_gbm": [*champion, *levelmaps_trees],
        "champion_plus_xgb": [*champion, MODEL_NAMES["xgb"]],
        "champion_plus_svm": [*champion, MODEL_NAMES["svm"]],
        "champion_plus_torch_embed_replace": [
            champion[0],
            champion[1],
            MODEL_NAMES["torch"],
        ],
        "champion_plus_torch_embed_add": [*champion, MODEL_NAMES["torch"]],
    }


def _result_row(result: dict, subset: str, combiner: str, rule: str) -> pd.Series:
    """Extract one unique configuration row from an evaluation result."""
    comparison = result["comparison"]
    selected = comparison.loc[
        (comparison["subset"] == subset)
        & (comparison["combiner"] == combiner)
        & (comparison["rule"] == rule)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"expected one row for {subset}:{combiner}:{rule}, got {len(selected)}"
        )
    return selected.iloc[0]


def _prediction_key(row: Any) -> tuple[str, str, str]:
    """Build the prediction-store key from a comparison row."""
    return str(row.subset), str(row.combiner), str(row.rule)


def _add_pooled_scores(
    comparison: pd.DataFrame,
    predictions: dict[tuple[str, str, str], np.ndarray],
    labels: np.ndarray,
) -> pd.DataFrame:
    """Add macro F1 over the concatenated untouched row-fold predictions."""
    result = comparison.copy()
    result["pooled_macro_f1"] = [
        float(macro_f1(labels, predictions[_prediction_key(row)]))
        for row in result.itertuples(index=False)
    ]
    return result


def _check_champion(result: dict, labels: np.ndarray) -> dict[str, float]:
    """Reproduce the fixed champion before using it as a comparison baseline."""
    row = _result_row(result, "champion", "ordinal_stacking_local_logit", "argmax")
    pooled = float(
        macro_f1(
            labels,
            result["predictions"][("champion", "ordinal_stacking_local_logit", "argmax")],
        )
    )
    reproduced = {
        "mean": float(row["mean"]),
        "std": float(row["std"]),
        "pooled": pooled,
        "train_fit_mean": float(row["train_fit_mean"]),
        "generalization_gap": float(row["generalization_gap"]),
    }
    expected = {
        "mean": CHAMPION_MEAN,
        "std": CHAMPION_STD,
        "pooled": CHAMPION_POOLED,
    }
    for key, expected_value in expected.items():
        if not np.isclose(reproduced[key], expected_value, atol=1e-10, rtol=0):
            raise RuntimeError(
                f"champion {key} changed: got {reproduced[key]}, expected {expected_value}"
            )
    return reproduced


def _check_step0_reproduction(result: dict, labels: np.ndarray) -> dict[str, Any]:
    """Check that the new ensemble call reproduces the completed zero-cost step."""
    path = OUTPUTS_DIR / "ordinal_family_step0_comparison.csv"
    if not path.exists():
        return {"status": "previous step-0 CSV not found"}
    previous = pd.read_csv(path).set_index("subset")
    checks: dict[str, Any] = {}
    for subset in ("champion", "levelmaps_gbm_old_torch", "champion_plus_levelmaps_gbm"):
        row = _result_row(result, subset, "ordinal_stacking_local_logit", "argmax")
        pooled = float(
            macro_f1(
                labels,
                result["predictions"][(subset, "ordinal_stacking_local_logit", "argmax")],
            )
        )
        previous_row = previous.loc[subset]
        mean_difference = abs(float(row["mean"]) - float(previous_row["mean"]))
        pooled_difference = abs(pooled - float(previous_row["pooled"]))
        if max(mean_difference, pooled_difference) > 1e-10:
            raise RuntimeError(f"step-0 reproduction failed for {subset}")
        checks[subset] = {
            "mean": float(row["mean"]),
            "pooled": pooled,
            "absolute_mean_difference": mean_difference,
            "absolute_pooled_difference": pooled_difference,
        }
    return checks


def _gainer_selection(result: dict) -> tuple[list[str], dict[str, Any]]:
    """Select possible complete-stack members from single-family diagnostics.

    This is deliberately reported as exploratory: the same row-CV scores are
    used to choose the members and to evaluate the resulting complete stack.
    """
    evidence_configs = {
        "xgb": ("champion_plus_xgb",),
        "svm": ("champion_plus_svm",),
        "torch": (
            "champion_plus_torch_embed_add",
            "champion_plus_torch_embed_replace",
        ),
    }
    gainers: list[str] = []
    evidence: dict[str, Any] = {}
    for family, config_names in evidence_configs.items():
        model_name = MODEL_NAMES[family]
        rows = []
        for config_name in config_names:
            row = _result_row(
                result, config_name, "ordinal_stacking_local_logit", "argmax"
            )
            rows.append(
                {
                    "config_id": str(row["config_id"]),
                    "mean": float(row["mean"]),
                    "delta_vs_champion": float(row["mean"]) - CHAMPION_MEAN,
                }
            )
        evidence[model_name] = rows
        if any(item["delta_vs_champion"] > 1e-12 for item in rows):
            gainers.append(model_name)
    return gainers, evidence


def _complete_ensemble_subsets(
    gainers: list[str],
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Build predeclared all-new stacks and optional exploratory gainer stacks."""
    standard_trees = list(CHAMPION_MODELS)
    levelmaps_trees = [*LEVELMAP_TREE_NAMES, "torch_mlp_fe_ordinal"]
    all_new = list(NEW_MODEL_NAMES)
    subsets = {
        "complete_all_new_standard_trees": [*standard_trees, *all_new],
        "complete_all_new_levelmaps_trees": [*levelmaps_trees, *all_new],
    }
    status = {
        "complete_all_new_standard_trees": "predeclared_all_new",
        "complete_all_new_levelmaps_trees": "predeclared_all_new_levelmaps_swap",
    }
    if gainers:
        subsets.update(
            {
                "complete_gainers_standard_trees": [*standard_trees, *gainers],
                "complete_gainers_levelmaps_trees": [*levelmaps_trees, *gainers],
            }
        )
        status.update(
            {
                "complete_gainers_standard_trees": "exploratory_same_row_cv_gainer_selection",
                "complete_gainers_levelmaps_trees": "exploratory_same_row_cv_gainer_selection",
            }
        )
    return subsets, status


def _requested_ensemble_mask(frame: pd.DataFrame) -> pd.Series:
    """Keep ordinal-stacking argmax/+16D and soft-voting argmax controls."""
    return (
        (frame["combiner"] == "ordinal_stacking_local_logit")
        & frame["rule"].isin(["argmax", "+multipliers"])
    ) | ((frame["combiner"] == "soft_voting") & (frame["rule"] == "argmax"))


def _winner_band_table(
    comparison: pd.DataFrame,
    predictions: dict[tuple[str, str, str], np.ndarray],
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-band diagnostics for configurations beating either champion score."""
    winner_mask = (comparison["config_id"] != CHAMPION_CONFIG) & (
        comparison["beats_champion"] | comparison["beats_champion_pooled"]
    )
    winners = comparison.loc[winner_mask].copy()
    frames: list[pd.DataFrame] = []
    metadata_columns = [
        "config_id",
        "subset",
        "models",
        "combiner",
        "family",
        "variant",
        "rule",
        "mean",
        "std",
        "pooled_macro_f1",
        "train_fit_mean",
        "generalization_gap",
        "delta_vs_champion",
        "selection_status",
    ]
    for row in winners.itertuples(index=False):
        band_table, _confusion = per_band_diagnostics(
            labels, predictions[_prediction_key(row)]
        )
        for column in metadata_columns:
            band_table[column] = getattr(row, column)
        band_table["highlight_band"] = band_table["band"].isin([1, 4, 13, 14])
        frames.append(band_table)
    if frames:
        result = pd.concat(frames, ignore_index=True)
        ordered_columns = metadata_columns + [
            column for column in result.columns if column not in metadata_columns
        ]
        return result[ordered_columns], winners

    # Keep a header-only CSV when no configuration earns the diagnostic.
    template, _confusion = per_band_diagnostics(
        labels, np.zeros(len(labels), dtype=np.int64)
    )
    result = template.iloc[0:0].copy()
    for column in metadata_columns + ["highlight_band"]:
        result[column] = pd.Series(dtype="object")
    ordered_columns = metadata_columns + [
        column for column in result.columns if column not in metadata_columns
    ]
    return result[ordered_columns], winners


def _write_evaluation_outputs(
    individual: pd.DataFrame,
    individual_per_fold: pd.DataFrame,
    individual_comparisons: pd.DataFrame,
    ensembles: pd.DataFrame,
    ensembles_per_fold: pd.DataFrame,
    fit_diagnostics: pd.DataFrame,
    winner_bands: pd.DataFrame,
    protocol_payload: str,
) -> None:
    """Write all evaluation artifacts with exclusive-create semantics."""
    _ensure_evaluation_outputs_absent()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    frames = {
        "ordinal_family_individual.csv": individual,
        "ordinal_family_individual_per_fold.csv": individual_per_fold,
        "ordinal_family_individual_comparisons.csv": individual_comparisons,
        "ordinal_family_ensembles.csv": ensembles,
        "ordinal_family_ensembles_per_fold.csv": ensembles_per_fold,
        "ordinal_family_ensemble_fit_diagnostics.csv": fit_diagnostics,
        "ordinal_family_winners_per_band.csv": winner_bands,
    }
    for filename, frame in frames.items():
        with (OUTPUTS_DIR / filename).open("x", encoding="utf-8") as handle:
            frame.to_csv(handle, index=False)
    with (OUTPUTS_DIR / "ordinal_family_evaluation_protocol.json").open(
        "x", encoding="utf-8"
    ) as handle:
        handle.write(protocol_payload + "\n")


def evaluate_all(n_jobs: int = 6, *, write: bool = True) -> dict[str, Any]:
    """Run the requested honest individual and ensemble comparison tables."""
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    if write:
        _ensure_evaluation_outputs_absent()
    labels, matrices, provenance = _load_evaluation_contracts()
    expected_splits = _expected_row_splits(labels)

    individual, individual_per_fold = _evaluate_individual(labels, matrices)
    individual_comparisons = _individual_comparisons(individual)
    base_subsets = _base_ensemble_subsets()
    specs = _ensemble_specs()
    base_result = evaluate_meta_models(
        matrices,
        labels,
        base_subsets,
        n_splits=5,
        seed=SEED,
        n_jobs=n_jobs,
        specs=specs,
    )
    _assert_row_splits(base_result["splits"], expected_splits)
    champion = _check_champion(base_result, labels)
    step0_reproduction = _check_step0_reproduction(base_result, labels)
    gainers, gainer_evidence = _gainer_selection(base_result)
    complete_subsets, complete_status = _complete_ensemble_subsets(gainers)
    complete_result = evaluate_meta_models(
        matrices,
        labels,
        complete_subsets,
        n_splits=5,
        seed=SEED,
        n_jobs=n_jobs,
        specs=specs,
    )
    _assert_row_splits(complete_result["splits"], expected_splits)

    prediction_store: dict[tuple[str, str, str], np.ndarray] = {}
    prediction_fold_store: dict[tuple[str, str, str], np.ndarray] = {}
    for result in (base_result, complete_result):
        overlap = set(prediction_store) & set(result["predictions"])
        if overlap:
            raise RuntimeError(f"duplicate ensemble prediction keys: {sorted(overlap)}")
        prediction_store.update(result["predictions"])
        prediction_fold_store.update(result["prediction_folds"])

    ensembles = _add_pooled_scores(
        pd.concat(
            [base_result["comparison"], complete_result["comparison"]],
            ignore_index=True,
        ),
        prediction_store,
        labels,
    )
    ensembles_per_fold = pd.concat(
        [base_result["raw"], complete_result["raw"]], ignore_index=True
    )
    fit_diagnostics = pd.concat(
        [base_result["fit_diagnostics"], complete_result["fit_diagnostics"]],
        ignore_index=True,
    )
    requested_mask = _requested_ensemble_mask(ensembles)
    ensembles = ensembles.loc[requested_mask].copy()
    ensembles_per_fold = ensembles_per_fold.loc[
        _requested_ensemble_mask(ensembles_per_fold)
    ].copy()
    fit_diagnostics = fit_diagnostics.loc[
        fit_diagnostics["combiner"].isin(
            ["ordinal_stacking_local_logit", "soft_voting"]
        )
    ].copy()
    ensembles = ensembles.drop(
        columns=["delta_vs_current_record", "delta_vs_previous_round"],
        errors="ignore",
    )
    selection_status = {
        **{name: "predeclared" for name in base_subsets},
        **complete_status,
    }
    ensembles["selection_status"] = ensembles["subset"].map(selection_status)
    if ensembles["selection_status"].isna().any():
        raise RuntimeError("an ensemble subset has no selection-status label")
    ensembles["delta_vs_champion"] = ensembles["mean"] - CHAMPION_MEAN
    ensembles["delta_vs_champion_pooled"] = (
        ensembles["pooled_macro_f1"] - CHAMPION_POOLED
    )
    ensembles["beats_champion"] = (
        (ensembles["config_id"] != CHAMPION_CONFIG)
        & (ensembles["mean"] > CHAMPION_MEAN)
    )
    ensembles["beats_champion_pooled"] = (
        (ensembles["config_id"] != CHAMPION_CONFIG)
        & (ensembles["pooled_macro_f1"] > CHAMPION_POOLED)
    )
    ensembles = ensembles.sort_values(
        ["mean", "config_id"], ascending=[False, True]
    ).reset_index(drop=True)
    ensembles.insert(0, "rank", np.arange(1, len(ensembles) + 1))

    ensembles_per_fold = ensembles_per_fold.rename(
        columns={"macro_f1": "eval_macro_f1"}
    )
    ensembles_per_fold["gap"] = (
        ensembles_per_fold["train_macro_f1"]
        - ensembles_per_fold["eval_macro_f1"]
    )
    ensembles_per_fold["selection_status"] = ensembles_per_fold["subset"].map(
        selection_status
    )
    fit_diagnostics["selection_status"] = fit_diagnostics["subset"].map(
        selection_status
    )
    winner_bands, winners = _winner_band_table(
        ensembles, prediction_store, labels
    )

    protocol = {
        "evaluation": "ordinal family expansion over existing OOF contracts; no base-model training in this command",
        "row_cv": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": SEED,
            "split_unit": "rows",
            "fit_fraction": 0.8,
            "score_fraction": 0.2,
            "splits_independently_verified": True,
        },
        "individual": {
            "models": list(INDIVIDUAL_MODEL_NAMES),
            "rules": list(EVALUATION_RULES),
            "helper": "daa.ensemble.evaluate.honest_row_cv",
            "frozen_folds": 15,
            "frozen_std_ddof": 0,
            "row_cv_std_ddof": 1,
        },
        "ensembles": {
            "subsets": {**base_subsets, **complete_subsets},
            "selection_status": selection_status,
            "combiner_specs": [
                {
                    "name": spec.name,
                    "family": spec.family,
                    "variant": spec.variant,
                    "C": spec.C,
                    "window": spec.window,
                    "logit": spec.logit,
                    "clip": DEFAULT_CLIP,
                }
                for spec in specs
            ],
            "requested_rules": {
                "ordinal_stacking_local_logit": ["argmax", "+multipliers"],
                "soft_voting": ["argmax"],
            },
            "postprocessing": {
                "ordinal_thresholds": {"passes": 3, "grid_size": 15},
                "multipliers": {
                    "passes": 4,
                    "grid_size": 9,
                    "log_bound": 2.0,
                    "regularization": 0.01,
                },
                "soft_voting_weights": {"passes": 3, "grid_size": 11},
            },
        },
        "champion": {
            "expected": {
                "mean": CHAMPION_MEAN,
                "std": CHAMPION_STD,
                "pooled": CHAMPION_POOLED,
            },
            "reproduced": champion,
        },
        "step0_reproduction": step0_reproduction,
        "gainer_selection": {
            "gainers": gainers,
            "evidence": gainer_evidence,
            "caveat": "complete_gainers_* uses the same row-CV for selection and scoring; it is exploratory, not nested model selection",
        },
        "winners": [
            {
                "config_id": str(row.config_id),
                "mean": float(row.mean),
                "std": float(row.std),
                "pooled": float(row.pooled_macro_f1),
                "train_fit_mean": float(row.train_fit_mean),
                "generalization_gap": float(row.generalization_gap),
                "selection_status": str(row.selection_status),
            }
            for row in winners.itertuples(index=False)
        ],
        "per_band": {
            "trigger": "config_id other than champion with mean > champion mean or pooled > champion pooled",
            "highlight_bands": [1, 4, 13, 14],
            "rows_written": len(winner_bands),
        },
        "caveats": [
            "row-CV is honest for combiners and post-processors over fixed aggregated OOF matrices; base models are not retrained inside these row folds",
            "new-family preprocessing is fitted on the 88% internal subtrain and uses fold-local vocabularies, so differences from older contracts are not a pure model-family ablation",
            "svm_fe_ordinal keeps the required globally selected k=40 shortlist; its score inherits that feature-selection bias",
            "all winner rows are direct comparative diagnostics, not automatic promotion or a Kaggle guarantee",
        ],
        "contract_provenance": provenance,
        "kaggle_submission": "not generated or sent",
    }
    protocol_payload = json.dumps(protocol, indent=2, default=json_default)
    if write:
        _write_evaluation_outputs(
            individual,
            individual_per_fold,
            individual_comparisons,
            ensembles,
            ensembles_per_fold,
            fit_diagnostics,
            winner_bands,
            protocol_payload,
        )

    print("\nIndividual models (frozen 15-fold argmax and honest row-CV):", flush=True)
    print(
        individual[
            [
                "model",
                "rule",
                "frozen_15_fold_argmax_mean",
                "frozen_15_fold_argmax_std",
                "row_cv_mean",
                "row_cv_std",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\nEnsembles (requested rules only):", flush=True)
    print(
        ensembles[
            [
                "rank",
                "config_id",
                "mean",
                "std",
                "pooled_macro_f1",
                "train_fit_mean",
                "generalization_gap",
                "delta_vs_champion",
                "selection_status",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(f"\nExploratory gainer families: {gainers}", flush=True)
    print(f"Configurations earning per-band diagnostics: {len(winners)}", flush=True)
    if write:
        print(f"Wrote evaluation artifacts under {OUTPUTS_DIR}", flush=True)
    return {
        "individual": individual,
        "individual_per_fold": individual_per_fold,
        "individual_comparisons": individual_comparisons,
        "ensembles": ensembles,
        "ensembles_per_fold": ensembles_per_fold,
        "fit_diagnostics": fit_diagnostics,
        "winner_bands": winner_bands,
        "winners": winners,
        "protocol": protocol,
        "prediction_store": prediction_store,
        "prediction_fold_store": prediction_fold_store,
    }


def _params_for_family(family: str, args: argparse.Namespace) -> dict[str, Any]:
    """Copy default parameters and apply explicit CLI overrides."""
    if family == "xgb":
        params = dict(XGB_PARAMS)
        params["n_estimators"] = args.n_estimators
        params["early_stopping_rounds"] = args.early_stopping_rounds
        return params
    if family == "svm":
        params = dict(SVM_PARAMS)
        params["C"] = args.C
        params["gamma"] = args.gamma
        params["cache_size"] = args.cache_size
        return params
    params = dict(TORCH_PARAMS)
    params["epochs"] = args.epochs
    params["patience"] = args.patience
    params["batch_size"] = args.batch_size
    params["learning_rate"] = args.learning_rate
    params["weight_decay"] = args.weight_decay
    params["dropout"] = args.dropout
    return params


def build_parser() -> argparse.ArgumentParser:
    """Build the family-specific command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="family", required=True)
    for family in ("xgb", "svm", "torch"):
        family_parser = subparsers.add_parser(family, help=f"run {MODEL_NAMES[family]}")
        family_parser.add_argument("--smoke", action="store_true", help="one fold; write no outputs")
        family_parser.add_argument("--n-jobs", type=int, default=6)
        family_parser.add_argument(
            "--allow-long",
            action="store_true",
            help="SVM only: bypass the 20-minute gate after explicit user confirmation",
        )
        if family == "xgb":
            family_parser.add_argument("--n-estimators", type=int, default=XGB_PARAMS["n_estimators"])
            family_parser.add_argument("--early-stopping-rounds", type=int, default=XGB_PARAMS["early_stopping_rounds"])
        elif family == "svm":
            family_parser.add_argument("--C", type=float, default=SVM_PARAMS["C"])
            family_parser.add_argument("--gamma", type=float, default=SVM_PARAMS["gamma"])
            family_parser.add_argument("--cache-size", type=float, default=SVM_PARAMS["cache_size"])
        else:
            family_parser.add_argument("--epochs", type=int, default=TORCH_PARAMS["epochs"])
            family_parser.add_argument("--patience", type=int, default=TORCH_PARAMS["patience"])
            family_parser.add_argument("--batch-size", type=int, default=TORCH_PARAMS["batch_size"])
            family_parser.add_argument("--learning-rate", type=float, default=TORCH_PARAMS["learning_rate"])
            family_parser.add_argument("--weight-decay", type=float, default=TORCH_PARAMS["weight_decay"])
            family_parser.add_argument("--dropout", type=float, default=TORCH_PARAMS["dropout"])
    evaluate_parser = subparsers.add_parser(
        "evaluate", help="evaluate existing individual and ensemble OOF contracts"
    )
    evaluate_parser.add_argument("--n-jobs", type=int, default=6)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested family, returning a distinct status for the SVM gate."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.family == "evaluate":
        evaluate_all(n_jobs=args.n_jobs)
        return 0
    params = _params_for_family(args.family, args)
    try:
        run_family(
            args.family,
            smoke=args.smoke,
            n_jobs=args.n_jobs,
            params=params,
            allow_long=args.allow_long,
        )
    except TimeGateError as error:
        print(f"TIME GATE: {error}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
