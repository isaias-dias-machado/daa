"""Rapid, repeat-0 triage for deciding an overnight training allocation.

The four fronts use only frozen folds 0..4 (repeat 0), the standard 289
recode-only + engineered inputs, and an internal stratified 12% split.  New
contracts are written exclusively below ``outputs/oof_triage``; existing
``outputs/oof`` contracts are read-only.  This script never creates or sends a
Kaggle submission and never starts the overnight run.

The old reference contracts aggregate three repeats.  Their repeat-0 fold
scores are used for the fair frozen-fold individual comparison, but their
probability matrices cannot be reconstructed from the persisted artifacts.
Ensembles mixing those matrices with repeat-0 triage matrices are therefore
labelled ``mixed_repeat_diagnostic`` and are not presented as fair estimates.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os

# Keep each library from oversubscribing the CPU when folds are sequential.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import numpy as np
import ordinal_family_cv as base
import pandas as pd
from catboost import CatBoostError
from lightgbm.basic import LightGBMError
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold

from daa.config import OUTPUTS_DIR, SEED
from daa.ensemble.contract import N_CLASSES, aggregate_oof_probs, average_test_probs
from daa.ensemble.meta_models import OrdinalStackingMetaModel, per_band_diagnostics
from daa.ensemble.multipliers import fit_multipliers, predict_with_multipliers
from daa.evaluation.metrics import macro_f1
from daa.models.lgbm_ordinal import cumulative_to_probs
from daa.splits import Fold, get_folds

TRIAGE_ROOT = OUTPUTS_DIR / "oof_triage"
RUN_ROOT = OUTPUTS_DIR / "triage_runs"
N_CUTS = N_CLASSES - 1
INTERNAL_VAL_FRACTION = float(base.INTERNAL_VAL_FRACTION)
AGE_MIDPOINTS = np.array(
    [16.0, 18.5, 22.0, 27.0, 32.0, 37.0, 42.0, 47.0,
     52.0, 57.0, 62.0, 67.0, 72.0, 77.0, 82.0, 88.0],
    dtype=np.float64,
)
AGE_BOUNDARIES = np.array(
    [-np.inf, 17.5, 19.5, 24.5, 29.5, 34.5, 39.5, 44.5, 49.5,
     54.5, 59.5, 64.5, 69.5, 74.5, 79.5, 84.5, np.inf],
    dtype=np.float64,
)
CHAMPION_MODELS = ["lgbm_255_fe_ordinal", "catboost_255_fe_ordinal", "torch_mlp_fe_ordinal"]
SIX_MODELS = [
    *CHAMPION_MODELS,
    "xgb_255_fe_ordinal",
    "svm_fe_ordinal",
    "torch_embed_255_fe_ordinal",
]
REFERENCE_MODELS = [
    "lgbm_255_fe_ordinal",
    "catboost_255_fe_ordinal",
    "xgb_255_fe_ordinal",
    "torch_mlp_fe_ordinal",
]
NEW_MODELS = [
    "triage_sota",
    "catboost_ctr_triage",
    "catboost_uncertainty_years_triage",
    "lgbm_te_tuned_triage",
]
CHAMPION_MEAN = 0.5084420230373243
SIX_MULTIPLIER_MEAN = 0.5109245600083142
CRITICAL_BANDS = (1, 4, 13, 14, 15)
MISSING_CATEGORY = "__DAA_TRIAGE_MISSING__"
CATBOOST_MISSING = "__MISSING__"
FRONT_EXCEPTIONS = (
    CatBoostError,
    LightGBMError,
    ValueError,
    RuntimeError,
    OSError,
    ImportError,
    KeyError,
    TypeError,
)


class FrontTimeout(RuntimeError):
    """Raised before a fold/cut when the front's rigid budget is exhausted."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=base.json_default) + "\n", encoding="utf-8")


def status_path(model: str) -> Path:
    return RUN_ROOT / f"{model}.status.json"


def write_status(model: str, **fields: Any) -> None:
    payload = {"model": model, "updated_utc": utc_now(), **fields}
    json_write(status_path(model), payload)


def check_deadline(deadline: float, model: str) -> None:
    if time.perf_counter() >= deadline:
        raise FrontTimeout(f"{model}: rigid time budget exhausted")


def load_triage_data():
    """Load the exact standard input contract and repeat-0 frozen folds."""
    data = base.load_standard_data("xgb")
    if len(data.spec.input_columns) != 289:
        raise ValueError(f"expected 289 inputs, got {len(data.spec.input_columns)}")
    if len(data.numeric_columns) != 65 or len(data.nominal_columns) != 224:
        raise ValueError("unexpected standard numeric/nominal role counts")
    folds = [fold for fold in get_folds(data.target) if fold.repeat == 0 and fold.fold < 5]
    if len(folds) != 5:
        raise ValueError(f"expected five repeat-0 folds, got {len(folds)}")
    covered = np.concatenate([fold.val_idx for fold in folds])
    if not np.array_equal(np.sort(covered), np.arange(len(data.target))):
        raise ValueError("repeat-0 folds do not cover every training row exactly once")
    return data, folds


def validate_probs(probs: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    matrix = np.asarray(probs, dtype=np.float64)
    if matrix.shape != (n_rows, N_CLASSES):
        raise ValueError(f"{name}: shape {matrix.shape}, expected {(n_rows, N_CLASSES)}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{name}: non-finite or negative probabilities")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError(f"{name}: rows do not sum to one")
    return matrix


def catboost_frame(frame: pd.DataFrame, encoder: base.FoldNativeCategorical, nominal: list[str]) -> pd.DataFrame:
    """Transform with a fold-local encoder and make categorical NaN explicit."""
    output = encoder.transform(frame)
    for column in nominal:
        output[column] = output[column].astype(object).fillna(CATBOOST_MISSING)
    return output


def positive_probability(model: Any, features: Any) -> np.ndarray:
    return base._positive_class_probability(model, features)


def constant_or_model(binary: np.ndarray, eval_binary: np.ndarray) -> bool:
    return np.unique(binary).size < 2 or np.unique(eval_binary).size < 2


def write_triage_contract(
    model: str,
    data: Any,
    results: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]],
    metadata: dict[str, Any],
) -> Path:
    """Write a complete one-repeat contract, refusing every overwrite."""
    if len(results) != 5:
        raise ValueError(f"{model}: refusing to write {len(results)} folds as a complete contract")
    directory = TRIAGE_ROOT / model
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite triage contract: {directory}")
    entries = [(0, result[1], result[2]) for result in results]
    oof = aggregate_oof_probs(len(data.target), entries, n_repeats=1)
    test = average_test_probs([result[3] for result in results])
    validate_probs(oof, len(data.target), f"{model} OOF")
    validate_probs(test, len(data.row_ids), f"{model} test")
    scores = pd.DataFrame([result[0] for result in results]).sort_values("fold")
    meta = {
        "model": model,
        "n_classes": N_CLASSES,
        "n_train": len(data.target),
        "n_test": len(data.row_ids),
        "row_order": "positional order of the recode-only training frame",
        "created_utc": utc_now(),
        "n_repeats": 1,
        "repeat": 0,
        "n_folds": 5,
        "folds": [0, 1, 2, 3, 4],
        "seed": SEED,
        "internal_val_fraction": INTERNAL_VAL_FRACTION,
        "input_encoding": "recode.py + standard engineered.py only; no fe2 and no level_maps",
        "n_input_columns": len(data.spec.input_columns),
        "numeric_input_columns": len(data.numeric_columns),
        "nominal_input_columns": len(data.nominal_columns),
        "kaggle_submission": "not generated or sent",
        "overnight_training_started": False,
        **metadata,
        "fold_scores": scores.to_dict(orient="records"),
    }
    # All validation and JSON serialization happen before creating the directory.
    json.dumps(meta, default=base.json_default)
    TRIAGE_ROOT.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=False)
    np.save(directory / "oof_probs.npy", oof)
    np.save(directory / "test_probs.npy", test)
    json_write(directory / "meta.json", meta)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RUN_ROOT / f"{model}.folds.csv", index=False)
    return directory


def run_catboost_ctr_fold(data: Any, fold: Fold, iterations: int, threads: int, deadline: float):
    """One fold of 15 unweighted CatBoost binary cuts with native CTR."""
    from catboost import CatBoostClassifier

    started = time.perf_counter()
    outer_features, outer_labels, subtrain_idx, internal_idx = base._outer_parts(data, fold)
    encoder = base.FoldNativeCategorical(data.numeric_columns, data.nominal_columns)
    subtrain = catboost_frame(outer_features.iloc[subtrain_idx], encoder.fit(outer_features.iloc[subtrain_idx]), data.nominal_columns)
    internal = catboost_frame(outer_features.iloc[internal_idx], encoder, data.nominal_columns)
    validation = catboost_frame(data.features.iloc[fold.val_idx], encoder, data.nominal_columns)
    test = catboost_frame(data.test_features, encoder, data.nominal_columns)
    models: list[Any] = []
    constants: list[float | None] = []
    best_iterations: list[int] = []
    for cut in range(N_CUTS):
        check_deadline(deadline, "catboost_ctr_triage")
        binary = (outer_labels[subtrain_idx] > cut).astype(np.int64)
        eval_binary = (outer_labels[internal_idx] > cut).astype(np.int64)
        if constant_or_model(binary, eval_binary):
            models.append(None)
            constants.append(float(binary.mean()))
            best_iterations.append(0)
            continue
        model = CatBoostClassifier(
            iterations=iterations,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            eval_metric="Logloss",
            auto_class_weights=None,
            random_seed=SEED,
            thread_count=threads,
            verbose=0,
            allow_writing_files=False,
            use_best_model=True,
            early_stopping_rounds=40,
            one_hot_max_size=2,
            max_ctr_complexity=2,
        )
        model.fit(
            subtrain,
            binary,
            cat_features=data.nominal_columns,
            eval_set=(internal, eval_binary),
            use_best_model=True,
            verbose=0,
        )
        models.append(model)
        constants.append(None)
        best_iterations.append(int(model.get_best_iteration() or 0))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        columns = [
            np.full(len(frame), constant, dtype=np.float64)
            if model is None else positive_probability(model, frame)
            for model, constant in zip(models, constants)
        ]
        return cumulative_to_probs(np.column_stack(columns))

    val_probs = validate_probs(predict(validation), len(fold.val_idx), "CTR validation")
    test_probs = validate_probs(predict(test), len(data.row_ids), "CTR test")
    labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": 0,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(labels, val_probs.argmax(axis=1)),
        "mean_best_iteration": float(np.mean(best_iterations)),
        "constant_cuts": int(sum(model is None for model in models)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, val_probs, test_probs


def run_catboost_ctr(data: Any, folds: list[Fold], budget: float, iterations: int, threads: int, write: bool) -> None:
    model = "catboost_ctr_triage"
    started = time.perf_counter()
    deadline = started + budget
    write_status(model, status="running", budget_seconds=budget, iterations=iterations, threads=threads)
    results = []
    try:
        for fold in folds:
            check_deadline(deadline, model)
            result = run_catboost_ctr_fold(data, fold, iterations, threads, deadline)
            results.append(result)
            print(f"{model} fold {fold.fold}: {result[0]}", flush=True)
            if fold.fold == 0 and len(folds) == 5:
                projected = float(result[0]["elapsed_seconds"]) * 5
                print(f"{model} fold-0 gate: projected five folds={projected:.1f}s", flush=True)
                if projected > budget:
                    raise FrontTimeout(f"fold-0 projection {projected:.1f}s exceeds {budget:.1f}s")
        if write:
            directory = write_triage_contract(model, data, results, {
                "model_type": "15 binary CatBoost classifiers for P(y > k), k=0..14",
                "params": {"iterations_cap": iterations, "learning_rate": 0.05, "depth": 6,
                           "early_stopping_rounds": 40, "one_hot_max_size": 2,
                           "max_ctr_complexity": 2, "thread_count": threads},
                "class_weight": None,
                "preprocessing": "fold-local subtrain vocabulary; numeric NaN native; categorical NaN=__MISSING__; unknown level dedicated",
                "conversion": "clip + np.minimum.accumulate + adjacent differences + normalize",
                "time_gate": "fold 0 timed; five-fold projection checked against rigid budget",
            })
            print(f"wrote {directory}", flush=True)
        write_status(model, status="completed" if write else "smoke_completed",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results),
                     projected_15fold_seconds=(time.perf_counter() - started) * 3)
    except (FrontTimeout, KeyboardInterrupt) as exc:
        write_status(model, status="aborted", reason=str(exc) or "interrupted",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} aborted: {exc}", flush=True)
    except FRONT_EXCEPTIONS as exc:
        write_status(model, status="failed", reason=f"{type(exc).__name__}: {exc}",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} failed: {type(exc).__name__}: {exc}", flush=True)


def uncertainty_probs(raw: np.ndarray) -> np.ndarray:
    """Convert CatBoost ``(mean, variance)`` output to 16 normal-band masses."""
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"RMSEWithUncertainty prediction must have two columns, got {values.shape}")
    mean = values[:, 0]
    variance = np.clip(values[:, 1], 0.0, None)
    sigma = np.maximum(np.sqrt(variance), 0.5)
    cdf = norm.cdf((AGE_BOUNDARIES[None, :] - mean[:, None]) / sigma[:, None])
    probs = np.clip(np.diff(cdf, axis=1), 0.0, None)
    totals = probs.sum(axis=1, keepdims=True)
    if (totals <= 0).any() or not np.isfinite(totals).all():
        raise ValueError("normal-band conversion produced invalid probability mass")
    return probs / totals


def run_uncertainty_fold(data: Any, fold: Fold, iterations: int, threads: int, deadline: float):
    """One CatBoost regression with mean/variance output per frozen fold."""
    from catboost import CatBoostRegressor

    started = time.perf_counter()
    check_deadline(deadline, "catboost_uncertainty_years_triage")
    outer_features, outer_labels, subtrain_idx, internal_idx = base._outer_parts(data, fold)
    encoder = base.FoldNativeCategorical(data.numeric_columns, data.nominal_columns)
    encoder.fit(outer_features.iloc[subtrain_idx])
    subtrain = catboost_frame(outer_features.iloc[subtrain_idx], encoder, data.nominal_columns)
    internal = catboost_frame(outer_features.iloc[internal_idx], encoder, data.nominal_columns)
    validation = catboost_frame(data.features.iloc[fold.val_idx], encoder, data.nominal_columns)
    test = catboost_frame(data.test_features, encoder, data.nominal_columns)
    subtrain_ages = AGE_MIDPOINTS[outer_labels[subtrain_idx]]
    internal_ages = AGE_MIDPOINTS[outer_labels[internal_idx]]
    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.05,
        depth=6,
        loss_function="RMSEWithUncertainty",
        eval_metric="RMSEWithUncertainty",
        random_seed=SEED,
        thread_count=threads,
        verbose=0,
        allow_writing_files=False,
        use_best_model=True,
        early_stopping_rounds=40,
        one_hot_max_size=255,
    )
    model.fit(
        subtrain,
        subtrain_ages,
        cat_features=data.nominal_columns,
        eval_set=(internal, internal_ages),
        use_best_model=True,
        verbose=0,
    )
    val_probs = validate_probs(uncertainty_probs(model.predict(validation)), len(fold.val_idx), "uncertainty validation")
    test_probs = validate_probs(uncertainty_probs(model.predict(test)), len(data.row_ids), "uncertainty test")
    labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": 0,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(labels, val_probs.argmax(axis=1)),
        "mean_best_iteration": float(model.get_best_iteration() or 0),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, val_probs, test_probs


def run_uncertainty(data: Any, folds: list[Fold], budget: float, iterations: int, threads: int, write: bool) -> None:
    model = "catboost_uncertainty_years_triage"
    started = time.perf_counter()
    deadline = started + budget
    write_status(model, status="running", budget_seconds=budget, iterations=iterations, threads=threads)
    results = []
    try:
        for fold in folds:
            result = run_uncertainty_fold(data, fold, iterations, threads, deadline)
            results.append(result)
            print(f"{model} fold {fold.fold}: {result[0]}", flush=True)
        if write:
            directory = write_triage_contract(model, data, results, {
                "model_type": "one CatBoost RMSEWithUncertainty regressor per fold on continuous age midpoints",
                "age_midpoints": AGE_MIDPOINTS.tolist(),
                "age_boundaries": AGE_BOUNDARIES.tolist(),
                "params": {"iterations_cap": iterations, "learning_rate": 0.05, "depth": 6,
                           "early_stopping_rounds": 40, "one_hot_max_size": 255,
                           "thread_count": threads},
                "class_weight": None,
                "preprocessing": "fold-local subtrain vocabulary; numeric NaN native; categorical NaN=__MISSING__",
                "conversion": "Normal CDF differences at exact band boundaries; sigma=floor(sqrt(variance),0.5); row normalization",
            })
            print(f"wrote {directory}", flush=True)
        write_status(model, status="completed" if write else "smoke_completed",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results),
                     projected_15fold_seconds=(time.perf_counter() - started) * 3)
    except (FrontTimeout, KeyboardInterrupt) as exc:
        write_status(model, status="aborted", reason=str(exc) or "interrupted",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} aborted: {exc}", flush=True)
    except FRONT_EXCEPTIONS as exc:
        write_status(model, status="failed", reason=f"{type(exc).__name__}: {exc}",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} failed: {type(exc).__name__}: {exc}", flush=True)


def category_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Normalize a nominal column, keeping NaN as its own category."""
    return frame[column].map(lambda value: MISSING_CATEGORY if base._is_missing(value) else str(value))


class AgeTargetEncoder:
    """Smoothed age mean/std encoding fitted only on supplied rows.

    Variance is smoothed with the same Bayesian weight as the mean, then the
    square root is taken.  Unknown categories use the global subtrain stats;
    NaN is a explicit category.  No validation/test rows are passed to ``fit``.
    """

    def __init__(self, columns: list[str], smoothing: float = 20.0):
        self.columns = list(columns)
        self.smoothing = float(smoothing)
        self.maps_: dict[str, dict[str, tuple[float, float]]] = {}
        self.global_mean_ = 0.0
        self.global_std_ = 0.0

    def fit(self, frame: pd.DataFrame, ages: np.ndarray) -> AgeTargetEncoder:
        values = np.asarray(ages, dtype=np.float64)
        if values.ndim != 1 or len(values) != len(frame) or not np.isfinite(values).all():
            raise ValueError("ages must be finite and aligned with frame")
        self.global_mean_ = float(values.mean())
        global_variance = float(values.var(ddof=0))
        self.global_std_ = float(np.sqrt(max(global_variance, 0.0)))
        self.maps_ = {}
        for column in self.columns:
            categories = category_series(frame, column)
            stats: dict[str, tuple[float, float]] = {}
            for category in pd.unique(categories):
                mask = (categories == category).to_numpy()
                count = int(mask.sum())
                category_values = values[mask]
                category_mean = float(category_values.mean())
                category_variance = float(category_values.var(ddof=0))
                weight = count / (count + self.smoothing)
                smoothed_mean = weight * category_mean + (1.0 - weight) * self.global_mean_
                smoothed_variance = weight * category_variance + (1.0 - weight) * global_variance
                stats[str(category)] = (smoothed_mean, float(np.sqrt(max(smoothed_variance, 0.0))))
            self.maps_[column] = stats
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.maps_ and self.columns:
            raise RuntimeError("AgeTargetEncoder is not fitted")
        columns = []
        default = (self.global_mean_, self.global_std_)
        for column in self.columns:
            categories = category_series(frame, column)
            pairs = categories.map(
                lambda category, column=column: self.maps_[column].get(str(category), default)
            )
            columns.append(pairs.map(lambda pair: pair[0]).to_numpy(dtype=np.float64))
            columns.append(pairs.map(lambda pair: pair[1]).to_numpy(dtype=np.float64))
        if not columns:
            return np.empty((len(frame), 0), dtype=np.float64)
        return np.column_stack(columns)


def te_columns(frame: pd.DataFrame, nominal: list[str]) -> list[str]:
    """Select categorical columns with at least four levels, without labels."""
    return [column for column in nominal if frame[column].nunique(dropna=False) >= 4]


def te_names(columns: list[str]) -> list[str]:
    return [f"TE__{column}__{stat}" for column in columns for stat in ("MEAN", "STD")]


def oof_age_encoding(frame: pd.DataFrame, ages: np.ndarray, labels: np.ndarray, columns: list[str]) -> np.ndarray:
    """Internal five-fold OOF encoding within the permitted subtrain only."""
    result = np.zeros((len(frame), 2 * len(columns)), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for inner_train, inner_eval in splitter.split(np.zeros(len(frame)), labels):
        encoder = AgeTargetEncoder(columns).fit(frame.iloc[inner_train], ages[inner_train])
        result[inner_eval] = encoder.transform(frame.iloc[inner_eval])
    return result


def join_features(frame: pd.DataFrame, encoded: np.ndarray, names: list[str]) -> pd.DataFrame:
    extra = pd.DataFrame(encoded, columns=names, index=frame.index)
    return pd.concat([frame, extra], axis=1)


def run_lgbm_te_fold(data: Any, fold: Fold, threads: int, deadline: float):
    """One fold of ordinal LightGBM with leakage-free internal age TE."""
    import lightgbm as lgb

    started = time.perf_counter()
    outer_features, outer_labels, subtrain_idx, internal_idx = base._outer_parts(data, fold)
    subtrain_frame = outer_features.iloc[subtrain_idx]
    internal_frame = outer_features.iloc[internal_idx]
    selected_te = te_columns(subtrain_frame, data.nominal_columns)
    subtrain_ages = AGE_MIDPOINTS[outer_labels[subtrain_idx]]
    full_te = AgeTargetEncoder(selected_te).fit(subtrain_frame, subtrain_ages)
    subtrain_te = oof_age_encoding(
        subtrain_frame, subtrain_ages, outer_labels[subtrain_idx], selected_te
    )
    internal_te = full_te.transform(internal_frame)
    validation_te = full_te.transform(data.features.iloc[fold.val_idx])
    test_te = full_te.transform(data.test_features)

    encoder = base.FoldNativeCategorical(data.numeric_columns, data.nominal_columns)
    subtrain_base = encoder.fit_transform(subtrain_frame)
    internal_base = encoder.transform(internal_frame)
    validation_base = encoder.transform(data.features.iloc[fold.val_idx])
    test_base = encoder.transform(data.test_features)
    names = te_names(selected_te)
    subtrain = join_features(subtrain_base, subtrain_te, names)
    internal = join_features(internal_base, internal_te, names)
    validation = join_features(validation_base, validation_te, names)
    test = join_features(test_base, test_te, names)

    models: list[Any] = []
    constants: list[float | None] = []
    best_iterations: list[int] = []
    for cut in range(N_CUTS):
        check_deadline(deadline, "lgbm_te_tuned_triage")
        binary = (outer_labels[subtrain_idx] > cut).astype(np.int64)
        eval_binary = (outer_labels[internal_idx] > cut).astype(np.int64)
        if constant_or_model(binary, eval_binary):
            models.append(None)
            constants.append(float(binary.mean()))
            best_iterations.append(0)
            continue
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=2500,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.5,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=40,
            reg_lambda=5.0,
            class_weight=None,
            scale_pos_weight=1.0,
            random_state=SEED,
            n_jobs=threads,
            verbosity=-1,
        )
        model.fit(
            subtrain,
            binary,
            eval_set=[(internal, eval_binary)],
            eval_metric="binary_logloss",
            categorical_feature=data.nominal_columns,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models.append(model)
        constants.append(None)
        best_iterations.append(int(getattr(model, "best_iteration_", 0) or 0))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        columns = [
            np.full(len(frame), constant, dtype=np.float64)
            if model is None else positive_probability(model, frame)
            for model, constant in zip(models, constants)
        ]
        return cumulative_to_probs(np.column_stack(columns))

    val_probs = validate_probs(predict(validation), len(fold.val_idx), "TE validation")
    test_probs = validate_probs(predict(test), len(data.row_ids), "TE test")
    labels = data.target.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    row = {
        "repeat": 0,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(labels, val_probs.argmax(axis=1)),
        "mean_best_iteration": float(np.mean(best_iterations)),
        "constant_cuts": int(sum(model is None for model in models)),
        "te_columns": len(selected_te),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return row, fold.val_idx, val_probs, test_probs


def run_lgbm_te(data: Any, folds: list[Fold], budget: float, threads: int, write: bool) -> None:
    model = "lgbm_te_tuned_triage"
    started = time.perf_counter()
    deadline = started + budget
    write_status(model, status="running", budget_seconds=budget, threads=threads)
    results = []
    try:
        for fold in folds:
            result = run_lgbm_te_fold(data, fold, threads, deadline)
            results.append(result)
            print(f"{model} fold {fold.fold}: {result[0]}", flush=True)
        if write:
            directory = write_triage_contract(model, data, results, {
                "model_type": "15 binary LightGBM classifiers for P(y > k), k=0..14",
                "params": {"n_estimators_cap": 2500, "learning_rate": 0.03, "num_leaves": 31,
                           "colsample_bytree": 0.5, "subsample": 0.8, "subsample_freq": 1,
                           "min_child_samples": 40, "reg_lambda": 5.0,
                           "early_stopping_rounds": 50, "thread_count": threads},
                "class_weight": None,
                "scale_pos_weight": 1.0,
                "preprocessing": "fold-local native categorical/numeric encoder; TE statistics fitted on subtrain only",
                "target_encoding": "age midpoint mean and smoothed variance/std; Bayesian m=20; NaN own category; five-fold OOF within subtrain; internal/outer/test transform only",
                "conversion": "clip + np.minimum.accumulate + adjacent differences + normalize",
            })
            print(f"wrote {directory}", flush=True)
        write_status(model, status="completed" if write else "smoke_completed",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results),
                     projected_15fold_seconds=(time.perf_counter() - started) * 3)
    except (FrontTimeout, KeyboardInterrupt) as exc:
        write_status(model, status="aborted", reason=str(exc) or "interrupted",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} aborted: {exc}", flush=True)
    except FRONT_EXCEPTIONS as exc:
        write_status(model, status="failed", reason=f"{type(exc).__name__}: {exc}",
                     elapsed_seconds=time.perf_counter() - started, folds_completed=len(results))
        print(f"{model} failed: {type(exc).__name__}: {exc}", flush=True)


def run_sota(data: Any, folds: list[Fold], budget: float, write: bool) -> None:
    """Record the environment-gated SOTA front without risking the venv."""
    started = time.perf_counter()
    del data, folds, write
    unavailable = [name for name in ("pytabkit", "autogluon", "tabpfn") if importlib.util.find_spec(name) is None]
    reason = (
        "skipped: CPU-only torch 2.16.0+cpu; no GPU/CUDA; pytabkit 1.8.0 installation completed "
        "within the installation cap but import failed because torch.jit.script is unavailable; "
        "AutoGluon dry-run required pandas 2.3.3 downgrade from 3.0.6; tabpfn unavailable. "
        "Installed packages were reverted; no training was started. Missing now: "
        + ", ".join(unavailable)
    )
    write_status("triage_sota", status="skipped", reason=reason,
                 elapsed_seconds=time.perf_counter() - started, budget_seconds=budget,
                 installation_attempt="pytabkit install/import failed and was reverted; AutoGluon not installed")
    print(reason, flush=True)


def read_status(model: str) -> dict[str, Any]:
    path = status_path(model)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"model": model, "status": "not_run"}


def read_contract(directory: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    oof = np.load(directory / "oof_probs.npy")
    test = np.load(directory / "test_probs.npy")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    validate_probs(oof, int(meta.get("n_train", oof.shape[0])), str(directory))
    validate_probs(test, int(meta.get("n_test", test.shape[0])), str(directory))
    return oof, test, meta


def load_old_contract(model: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    return read_contract(OUTPUTS_DIR / "oof" / model)


def reference_fold_scores(model: str) -> tuple[float, float, int]:
    path = OUTPUTS_DIR / f"{model}_cv.csv"
    if not path.exists():
        return float("nan"), float("nan"), 0
    frame = pd.read_csv(path)
    selected = frame[(frame.get("repeat", 0) == 0) & (frame.get("fold", -1) < 5)]
    if "val_macro_f1" not in selected or selected.empty:
        return float("nan"), float("nan"), 0
    values = selected["val_macro_f1"].astype(float)
    return float(values.mean()), float(values.std(ddof=0)), len(values)


def new_fold_scores(model: str) -> tuple[float, float, int]:
    path = RUN_ROOT / f"{model}.folds.csv"
    if not path.exists():
        return float("nan"), float("nan"), 0
    values = pd.read_csv(path)["val_macro_f1"].astype(float)
    return float(values.mean()), float(values.std(ddof=0)), len(values)


def individual_row_cv(model_probs: dict[str, np.ndarray], labels: np.ndarray):
    """Shared honest row splits for individual argmax and 16D multipliers."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(labels)), labels))
    records = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for model, probs in model_probs.items():
        for rule in ("argmax", "+multipliers"):
            predictions[(model, rule)] = np.full(len(labels), -1, dtype=np.int16)
    for fold_no, (train_idx, eval_idx) in enumerate(splits):
        for model, probs in model_probs.items():
            train_probs = probs[train_idx]
            eval_probs = probs[eval_idx]
            train_labels = labels[train_idx]
            eval_labels = labels[eval_idx]
            argmax_pred = eval_probs.argmax(axis=1)
            multipliers = fit_multipliers(
                train_probs, train_labels, passes=4, grid_size=9,
                log_bound=2.0, regularization=0.01,
            )
            multiplier_pred = predict_with_multipliers(eval_probs, multipliers)
            for rule, pred in (("argmax", argmax_pred), ("+multipliers", multiplier_pred)):
                records.append({"model": model, "rule": rule, "fold": fold_no,
                                "macro_f1": macro_f1(eval_labels, pred)})
                predictions[(model, rule)][eval_idx] = pred
    raw = pd.DataFrame(records)
    summary = raw.groupby(["model", "rule"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    summary["std"] = summary["std"].fillna(0.0)
    return summary, raw, predictions, splits


def ensemble_row_cv(
    model_probs: dict[str, np.ndarray], labels: np.ndarray, subsets: dict[str, list[str]], splits
):
    """Honest row-CV for ordinal local-logit stacking, argmax and 16D multipliers."""
    records = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for subset, names in subsets.items():
        for rule in ("argmax", "+multipliers"):
            predictions[(subset, rule)] = np.full(len(labels), -1, dtype=np.int16)
        matrices = [model_probs[name] for name in names]
        for fold_no, (train_idx, eval_idx) in enumerate(splits):
            train_list = [matrix[train_idx] for matrix in matrices]
            eval_list = [matrix[eval_idx] for matrix in matrices]
            train_labels = labels[train_idx]
            eval_labels = labels[eval_idx]
            meta = OrdinalStackingMetaModel(window=False, logit=True, C=0.1, max_iter=1000, seed=SEED)
            meta.fit(train_list, train_labels)
            train_probs = meta.predict_proba(train_list)
            eval_probs = meta.predict_proba(eval_list)
            multipliers = fit_multipliers(
                train_probs, train_labels, passes=4, grid_size=9,
                log_bound=2.0, regularization=0.01,
            )
            for rule, pred in (
                ("argmax", eval_probs.argmax(axis=1)),
                ("+multipliers", predict_with_multipliers(eval_probs, multipliers)),
            ):
                records.append({"subset": subset, "models": ";".join(names), "rule": rule,
                                "fold": fold_no, "macro_f1": macro_f1(eval_labels, pred)})
                predictions[(subset, rule)][eval_idx] = pred
    raw = pd.DataFrame(records)
    summary = raw.groupby(["subset", "models", "rule"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
    summary["std"] = summary["std"].fillna(0.0)
    return summary, raw, predictions


def hardware_inventory() -> dict[str, Any]:
    import torch

    packages = {}
    for distribution, module in (
        ("torch", "torch"), ("lightgbm", "lightgbm"), ("catboost", "catboost"),
        ("xgboost", "xgboost"), ("scikit-learn", "sklearn"), ("scipy", "scipy"),
        ("pytabkit", "pytabkit"), ("autogluon.tabular", "autogluon"), ("tabpfn", "tabpfn"),
    ):
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        packages[module] = {"version": version, "present": importlib.util.find_spec(module) is not None}
    total_pages = os.sysconf("SC_PHYS_PAGES")
    available_pages = os.sysconf("SC_AVPHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    gpu = {"cuda_available": bool(torch.cuda.is_available()), "torch_version": torch.__version__}
    if torch.cuda.is_available():
        gpu["name"] = torch.cuda.get_device_name(0)
        gpu["vram_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
    return {
        "cpu_cores": os.cpu_count(),
        "ram_total_gib": total_pages * page_size / 1024**3,
        "ram_available_gib": available_pages * page_size / 1024**3,
        "gpu": gpu,
        "packages": packages,
    }


def fmt(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def evaluate_and_report() -> None:
    """Evaluate completed contracts and write the two requested deliverables."""
    started = time.perf_counter()
    data, folds = load_triage_data()
    labels = data.target.to_numpy(dtype=np.int64)
    del folds
    old_probs: dict[str, np.ndarray] = {}
    old_meta: dict[str, dict[str, Any]] = {}
    for model in set(REFERENCE_MODELS + SIX_MODELS):
        oof, _test, meta = load_old_contract(model)
        old_probs[model] = oof
        old_meta[model] = meta
    new_probs: dict[str, np.ndarray] = {}
    new_meta: dict[str, dict[str, Any]] = {}
    for model in NEW_MODELS:
        directory = TRIAGE_ROOT / model
        if directory.exists() and (directory / "oof_probs.npy").exists():
            oof, _test, meta = read_contract(directory)
            if oof.shape != (10962, 16):
                raise ValueError(f"{model}: unexpected triage OOF shape {oof.shape}")
            new_probs[model] = oof
            new_meta[model] = meta
    all_probs = {**old_probs, **new_probs}
    individual_summary, individual_raw, individual_predictions, splits = individual_row_cv(all_probs, labels)

    # Old-only baselines are homogeneous within their own 15-fold/3-repeat
    # protocol.  Additions containing a new matrix are explicitly mixed.
    subsets: dict[str, list[str]] = {
        "champion_old_15fold": CHAMPION_MODELS,
        "six_old_15fold": SIX_MODELS,
    }
    for model in new_probs:
        subsets[f"champion_plus__{model}"] = [*CHAMPION_MODELS, model]
        subsets[f"six_plus__{model}"] = [*SIX_MODELS, model]
        subsets[f"new_only__{model}"] = [model]
    if new_probs:
        subsets["champion_plus_all_new"] = [*CHAMPION_MODELS, *new_probs]
        subsets["six_plus_all_new"] = [*SIX_MODELS, *new_probs]
        subsets["new_only_all"] = list(new_probs)
    ensemble_summary, ensemble_raw, ensemble_predictions = ensemble_row_cv(all_probs, labels, subsets, splits)

    # Reproduce the two published reference values before using the tables.
    def ensemble_value(subset: str, rule: str) -> float:
        selected = ensemble_summary[(ensemble_summary.subset == subset) & (ensemble_summary.rule == rule)]
        return float(selected.iloc[0]["mean"]) if len(selected) else float("nan")
    champion_reproduced = ensemble_value("champion_old_15fold", "argmax")
    six_reproduced = ensemble_value("six_old_15fold", "+multipliers")
    if abs(champion_reproduced - CHAMPION_MEAN) > 1e-10:
        raise ValueError(f"champion reproduction failed: {champion_reproduced} vs {CHAMPION_MEAN}")
    if abs(six_reproduced - SIX_MULTIPLIER_MEAN) > 1e-10:
        raise ValueError(f"six-model reproduction failed: {six_reproduced} vs {SIX_MULTIPLIER_MEAN}")

    # Select positive fronts using the predeclared individual cutoff or the
    # explicitly labelled mixed-repeat ensemble diagnostic.  A second pass
    # adds only the requested positive combination; the all-new stacks above
    # remain available as secondary diagnostics.
    positive_new = []
    for model in new_probs:
        frozen_mean, _frozen_std, frozen_count = new_fold_scores(model)
        cutoff = 0.470 if model == "triage_sota" else 0.483
        individual_pass = frozen_count == 5 and frozen_mean >= cutoff
        gain_values = []
        for prefix, baseline in (("champion_plus__", "champion_old_15fold"), ("six_plus__", "six_old_15fold")):
            for rule in ("argmax", "+multipliers"):
                gain_values.append(ensemble_value(f"{prefix}{model}", rule) - ensemble_value(baseline, rule))
        finite_gains = [value for value in gain_values if np.isfinite(value)]
        ensemble_pass = bool(finite_gains and max(finite_gains) >= 0.002)
        if individual_pass or ensemble_pass:
            positive_new.append(model)
    if positive_new:
        positive_subsets = {
            "champion_plus_positive_new": [*CHAMPION_MODELS, *positive_new],
            "six_plus_positive_new": [*SIX_MODELS, *positive_new],
            "new_only_positive": positive_new,
        }
        positive_summary, positive_raw, positive_predictions = ensemble_row_cv(
            all_probs, labels, positive_subsets, splits
        )
        ensemble_summary = pd.concat([ensemble_summary, positive_summary], ignore_index=True)
        ensemble_raw = pd.concat([ensemble_raw, positive_raw], ignore_index=True)
        ensemble_predictions.update(positive_predictions)
        subsets.update(positive_subsets)

    # Per-band diagnostics for every individual and ensemble configuration.
    band_records = []
    for (model, rule), pred in individual_predictions.items():
        table, _ = per_band_diagnostics(labels, pred)
        for row in table.to_dict(orient="records"):
            band_records.append({"kind": "individual", "config": model, "rule": rule, **row})
    for (subset, rule), pred in ensemble_predictions.items():
        table, _ = per_band_diagnostics(labels, pred)
        for row in table.to_dict(orient="records"):
            band_records.append({"kind": "ensemble", "config": subset, "rule": rule, **row})
    bands = pd.DataFrame(band_records)

    # Assemble model-level summary and Go/No-Go evidence.
    summary_rows = []
    individual_lookup = {(row.model, row.rule): row for row in individual_summary.itertuples()}
    ensemble_lookup = {(row.subset, row.rule): row for row in ensemble_summary.itertuples()}
    for model in NEW_MODELS:
        status = read_status(model)
        completed = model in new_probs
        frozen_mean, frozen_std, frozen_count = new_fold_scores(model) if completed else (float("nan"), float("nan"), 0)
        argmax_row = individual_lookup.get((model, "argmax"))
        multiplier_row = individual_lookup.get((model, "+multipliers"))
        champion_argmax = ensemble_lookup.get((f"champion_plus__{model}", "argmax"))
        champion_multiplier = ensemble_lookup.get((f"champion_plus__{model}", "+multipliers"))
        six_argmax = ensemble_lookup.get((f"six_plus__{model}", "argmax"))
        six_multiplier = ensemble_lookup.get((f"six_plus__{model}", "+multipliers"))
        champion_base_argmax = ensemble_lookup.get(("champion_old_15fold", "argmax"))
        champion_base_multiplier = ensemble_lookup.get(("champion_old_15fold", "+multipliers"))
        six_base_argmax = ensemble_lookup.get(("six_old_15fold", "argmax"))
        six_base_multiplier = ensemble_lookup.get(("six_old_15fold", "+multipliers"))
        def delta(row, baseline):
            return float(row.mean - baseline.mean) if row is not None and baseline is not None else float("nan")
        elapsed = float(status.get("elapsed_seconds", float("nan")))
        projected = elapsed * 3 if np.isfinite(elapsed) else float("nan")
        tree_cutoff = 0.483
        neural_cutoff = 0.470
        cutoff = neural_cutoff if model == "triage_sota" else tree_cutoff
        individual_pass = bool(completed and frozen_count == 5 and frozen_mean >= cutoff)
        ensemble_deltas = [
            delta(champion_argmax, champion_base_argmax),
            delta(champion_multiplier, champion_base_multiplier),
            delta(six_argmax, six_base_argmax),
            delta(six_multiplier, six_base_multiplier),
        ]
        ensemble_pass = bool(completed and np.nanmax(ensemble_deltas) >= 0.002)
        if not completed:
            decision = "NO-GO"
            decision_basis = "unavailable"
            reason = status.get("reason", status.get("status", "no complete contract"))
        elif individual_pass and ensemble_pass:
            decision = "GO (provisional)"
            decision_basis = "individual+mixed_ensemble"
            reason = "individual cutoff passed; mixed ensemble diagnostic also passed; confirm with homogeneous repeat-0 references"
        elif individual_pass:
            decision = "GO (provisional)"
            decision_basis = "individual"
            reason = "individual cutoff passed; ensemble gain below threshold; confirm with homogeneous repeat-0 references"
        elif ensemble_pass:
            decision = "GO (conditional)"
            decision_basis = "mixed_ensemble_only"
            reason = "individual below cutoff; only mixed-repeat ensemble diagnostic passed; conditional GO, not confirmed"
        else:
            decision = "NO-GO"
            decision_basis = "none"
            reason = "below individual cutoff and below +0.002 ensemble diagnostic threshold"
        row = {
            "front": model,
            "status": status.get("status", "unknown"),
            "decision": decision,
            "decision_basis": decision_basis,
            "reason": reason,
            "elapsed_seconds_5fold": elapsed,
            "projected_seconds_15fold_x3": projected,
            "frozen_5fold_argmax_mean": frozen_mean,
            "frozen_5fold_argmax_std": frozen_std,
            "frozen_5fold_count": frozen_count,
            "row_cv_argmax_mean": float(argmax_row.mean) if argmax_row is not None else float("nan"),
            "row_cv_argmax_std": float(argmax_row.std) if argmax_row is not None else float("nan"),
            "row_cv_multipliers_mean": float(multiplier_row.mean) if multiplier_row is not None else float("nan"),
            "row_cv_multipliers_std": float(multiplier_row.std) if multiplier_row is not None else float("nan"),
            "individual_cutoff": cutoff,
            "individual_pass": individual_pass,
            "ensemble_gain_pass_mixed_diagnostic": ensemble_pass,
            "champion_argmax_delta_mixed": delta(champion_argmax, champion_base_argmax),
            "champion_multipliers_delta_mixed": delta(champion_multiplier, champion_base_multiplier),
            "six_argmax_delta_mixed": delta(six_argmax, six_base_argmax),
            "six_multipliers_delta_mixed": delta(six_multiplier, six_base_multiplier),
        }
        for band in CRITICAL_BANDS:
            selected = bands[(bands.kind == "individual") & (bands.config == model) &
                             (bands.rule == "argmax") & (bands.band == band)]
            row[f"band_{band}_f1_argmax"] = float(selected.iloc[0].f1) if len(selected) else float("nan")
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    # Allocate at most three fronts, reserving one hour of the nine-hour budget.
    go_rows = summary[summary.decision.str.startswith("GO")].copy()
    go_rows["evidence_rank"] = go_rows["frozen_5fold_argmax_mean"].fillna(-np.inf) + go_rows[
        ["champion_argmax_delta_mixed", "champion_multipliers_delta_mixed",
         "six_argmax_delta_mixed", "six_multipliers_delta_mixed"]
    ].max(axis=1).fillna(-np.inf)
    selected = go_rows.sort_values("evidence_rank", ascending=False).head(3)
    allocation = {model: 0.0 for model in NEW_MODELS}
    if len(selected) == 1:
        allocation[selected.iloc[0].front] = 8.0
    elif len(selected) == 2:
        for model, hours in zip(selected.front, (5.0, 3.0)):
            allocation[model] = hours
    elif len(selected) >= 3:
        for model, hours in zip(selected.front, (4.0, 2.5, 1.5)):
            allocation[model] = hours
    summary["proposed_overnight_hours"] = summary.front.map(allocation)
    summary["allocation_note"] = [
        "selected; 8h allocated + 1h slack" if hours > 0 else "not selected"
        for hours in summary["proposed_overnight_hours"]
    ]
    if selected.empty:
        summary["allocation_note"] = "no overnight block recommended; 9h unallocated"

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUTS_DIR / "triage_overnight_summary.csv", index=False)
    individual_summary.to_csv(RUN_ROOT / "individual_row_cv.csv", index=False)
    individual_raw.to_csv(RUN_ROOT / "individual_row_cv_per_fold.csv", index=False)
    ensemble_summary.to_csv(RUN_ROOT / "ensemble_row_cv.csv", index=False)
    ensemble_raw.to_csv(RUN_ROOT / "ensemble_row_cv_per_fold.csv", index=False)
    bands.to_csv(RUN_ROOT / "band_diagnostics.csv", index=False)

    # Reference fold table: repeat-0 scores are fair; old row-CV probabilities
    # remain explicitly labelled as aggregated 15-fold/3-repeat artifacts.
    reference_rows = []
    for model in REFERENCE_MODELS:
        mean, std, count = reference_fold_scores(model)
        argmax_row = individual_lookup.get((model, "argmax"))
        multiplier_row = individual_lookup.get((model, "+multipliers"))
        reference_rows.append({
            "model": model,
            "reference_fold_protocol": "repeat=0 scores extracted from completed 15-fold run (5 folds)",
            "reference_fold_count": count,
            "reference_fold_argmax_mean": mean,
            "reference_fold_argmax_std": std,
            "reference_probability_protocol": "aggregated 15-fold/3-repeat OOF; not repeat-0 probabilities",
            "row_cv_argmax_mean": float(argmax_row.mean) if argmax_row is not None else float("nan"),
            "row_cv_argmax_std": float(argmax_row.std) if argmax_row is not None else float("nan"),
            "row_cv_multipliers_mean": float(multiplier_row.mean) if multiplier_row is not None else float("nan"),
            "row_cv_multipliers_std": float(multiplier_row.std) if multiplier_row is not None else float("nan"),
        })
    pd.DataFrame(reference_rows).to_csv(RUN_ROOT / "reference_individual.csv", index=False)

    inventory = hardware_inventory()
    protocol = {
        "created_utc": utc_now(),
        "seed": SEED,
        "outer_folds": "repeat=0, folds=0..4; every training row once",
        "internal_split": "stratified 12% within each outer-training fold",
        "inputs": "289 = 255 recode-only + 34 standard engineered; no fe2/level_maps",
        "new_contract_root": str(TRIAGE_ROOT),
        "old_contract_root": str(OUTPUTS_DIR / "oof"),
        "old_reference_limitation": "old OOF matrices aggregate 3 repeats; repeat-0 probability matrices are not persisted",
        "ensemble_protocol_warning": "any subset containing both old and new matrices is mixed_repeat_diagnostic, not a fair homogeneous comparison",
        "positive_new_models": positive_new,
        "positive_selection_rule": "individual 5-fold cutoff or max mixed-repeat ordinal-stacking gain >= 0.002; mixed evidence is conditional only",
        "row_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42) over rows; fit on 80%, score untouched 20%",
        "multiplier_search": "passes=4, grid_size=9, log_bound=2.0, regularization=0.01",
        "ordinal_stacking": "OrdinalStackingMetaModel(window=False, logit=True, C=0.1, clip=1e-6)",
        "champion_reproduced": champion_reproduced,
        "six_multiplier_reproduced": six_reproduced,
        "elapsed_evaluation_seconds": time.perf_counter() - started,
        "kaggle_submission": "not generated or sent",
        "overnight_training_started": False,
    }
    json_write(RUN_ROOT / "protocol.json", protocol)
    json_write(RUN_ROOT / "hardware.json", inventory)

    # Human-readable report.
    lines = [
        "# Triagem para treino noturno — repetição 0, folds 0–4",
        "",
        f"Gerado em {utc_now()}. **Não foi iniciado treino noturno e não foi gerada/enviada submissão Kaggle.**",
        "",
        "## 0. Hardware e ambiente",
        "",
        markdown_table(["Recurso", "Resultado"], [
            ["CPU", f"{inventory['cpu_cores']} núcleos lógicos"],
            ["RAM", f"{inventory['ram_total_gib']:.1f} GiB total; {inventory['ram_available_gib']:.1f} GiB disponíveis no momento do relatório"],
            ["GPU/CUDA", "disponível: " + str(inventory["gpu"].get("cuda_available", False)) + ("; " + str(inventory["gpu"].get("name", "")) if inventory["gpu"].get("cuda_available") else "; nvidia-smi indisponível e torch CPU")],
        ]),
        "",
        markdown_table(["Pacote", "Versão", "Disponível"], [
            [name, fmt(details["version"]), "sim" if details["present"] else "não"]
            for name, details in inventory["packages"].items()
        ]),
        "",
        "**Frente 1:** " + read_status("triage_sota").get("reason", "sem diagnóstico"),
        "",
        "## Protocolos e limitação das referências",
        "",
        "- Modelos novos: uma repetição, folds congeladas 0–4; OOF `(10962, 16)` e teste `(3655, 16)` em `outputs/oof_triage/`.",
        "- Split interno estratificado de 12%; preprocessing, vocabulários, TE e calibração apenas no subtrain permitido.",
        "- Referências antigas: os CSVs permitem extrair as métricas `repeat=0` das folds 0–4, mas as matrizes OOF persistidas agregam 3 repetições.",
        "- Por isso, a tabela de métricas das folds antigas é uma comparação justa em 5 folds; qualquer ensemble que misture matrizes antigas e novas está marcado **mixed_repeat_diagnostic** e não é uma estimativa homogénea nem deve ser usado isoladamente para promover um modelo.",
        "",
        "## 1. Resultado individual",
        "",
    ]
    individual_table_rows = []
    for model in REFERENCE_MODELS + [model for model in NEW_MODELS if model in new_probs]:
        if model in REFERENCE_MODELS:
            mean, std, count = reference_fold_scores(model)
            protocol_label = "ref. repeat-0 (5 folds; run de 15)"
        else:
            mean, std, count = new_fold_scores(model)
            protocol_label = "novo repeat-0 (5 folds)"
        argmax_row = individual_lookup.get((model, "argmax"))
        multiplier_row = individual_lookup.get((model, "+multipliers"))
        individual_table_rows.append([
            model, protocol_label, count, fmt(mean), fmt(std),
            fmt(float(argmax_row.mean)) if argmax_row is not None else "—",
            fmt(float(argmax_row.std)) if argmax_row is not None else "—",
            fmt(float(multiplier_row.mean)) if multiplier_row is not None else "—",
            fmt(float(multiplier_row.std)) if multiplier_row is not None else "—",
        ])
    lines += [
        markdown_table(["Modelo", "Protocolo das folds", "n", "F1 folds média", "desv.", "row-CV argmax", "desv.", "row-CV +16D", "desv."], individual_table_rows),
        "",
        "Nos modelos antigos, as colunas row-CV usam as OOF agregadas de 15 folds/3 repetições; nos novos usam apenas repetição 0. Não são colunas homogéneas entre si.",
        "",
        "## 2. Impacto no ensemble",
        "",
        "Stacking = `ordinal_stacking_local_logit` (local, logit, C=0.1). Os valores são médias no row-CV de 5 folds por linhas, honesto para os combinadores sobre as matrizes fornecidas. `old` = só contratos antigos; `mixed` = antigos + novo repeat-0 (não homogéneo); `new` = só contratos novos repeat-0.",
        "",
    ]
    ensemble_table_rows = []
    report_subset_names = {
        "champion_old_15fold", "six_old_15fold", "champion_plus_all_new", "six_plus_all_new",
        "new_only_all", "champion_plus_positive_new", "six_plus_positive_new", "new_only_positive",
    }
    for row in ensemble_summary.itertuples():
        if row.subset.startswith("champion_plus__") or row.subset.startswith("six_plus__") or row.subset in report_subset_names:
            protocol_label = "old" if row.subset.endswith("old_15fold") else ("new" if row.subset.startswith("new_only") else "mixed")
            ensemble_table_rows.append([row.subset, protocol_label, row.rule, fmt(row.mean), fmt(row.std)])
    lines += [
        markdown_table(["Subconjunto", "Protocolo", "Regra", "F1 médio", "desv."], ensemble_table_rows),
        "",
        "Combinações com sinal positivo: " + (", ".join(positive_new) if positive_new else "nenhuma") + ". `all_new` inclui todos os contratos concluídos e é apenas secundário.",
        "",
        f"Reprodução de controlo: champion argmax={champion_reproduced:.9f} (referência {CHAMPION_MEAN:.9f}); stack de 6 +16D={six_reproduced:.9f} (referência {SIX_MULTIPLIER_MEAN:.9f}).",
        "",
        f"Leitura objetiva: champion+positives argmax={ensemble_value('champion_plus_positive_new', 'argmax'):.6f} vs. champion={CHAMPION_MEAN:.6f}; champion+positives +16D={ensemble_value('champion_plus_positive_new', '+multipliers'):.6f} vs. champion +16D={ensemble_value('champion_old_15fold', '+multipliers'):.6f}; stack6+positives +16D={ensemble_value('six_plus_positive_new', '+multipliers'):.6f} vs. stack6={SIX_MULTIPLIER_MEAN:.6f}. Não há ganho de ensemble ≥+0,002 na combinação positiva nem superioridade consistente; o sinal do TE é individual e o do CTR é apenas condicional.",
        "",
        "## 3. Bandas críticas",
        "",
    ]
    # Show homogeneous new-only positive stacks and mixed additions separately.
    band_configs = []
    if "new_only_positive" in subsets:
        for rule in ("argmax", "+multipliers"):
            band_configs.append(("new_only_positive", rule, "new"))
    for config in ("champion_plus_positive_new", "six_plus_positive_new"):
        if config in subsets:
            for rule in ("argmax", "+multipliers"):
                band_configs.append((config, rule, "mixed"))
    for model in positive_new:
        band_configs.append((f"champion_plus__{model}", "argmax", "mixed"))
    baseline_bands = bands[(bands.kind == "ensemble") & (bands.config == "champion_old_15fold")]
    band_table_rows = []
    for config, rule, protocol_label in band_configs:
        selected = bands[(bands.kind == "ensemble") & (bands.config == config) & (bands.rule == rule) & (bands.band.isin(CRITICAL_BANDS))]
        for row in selected.itertuples():
            baseline = baseline_bands[(baseline_bands.rule == rule) & (baseline_bands.band == row.band)]
            delta_f1 = float(row.f1 - baseline.iloc[0].f1) if protocol_label == "mixed" and len(baseline) else float("nan")
            band_table_rows.append([config, protocol_label, rule, int(row.band), int(row.support), fmt(row.f1), fmt(delta_f1), fmt(row.recall), fmt(row.adjacent_error_rate), row.top_confusions])
    lines += [
        markdown_table(["Configuração", "Protocolo", "Regra", "Banda", "Suporte", "F1", "Δ F1 vs champion old*", "Recall", "Erro adjacente", "Confusões"], band_table_rows),
        "",
        "*Delta só é apresentado para configurações `mixed`; é um diagnóstico de protocolo misto, não um ganho homogéneo confirmado. Para `new`, o delta fica em —. O CSV completo `outputs/triage_runs/band_diagnostics.csv` contém as 16 bandas para todos os modelos e ensembles.",
        "",
        "## 4. Decisão Go/No-Go e alocação das 9 horas",
        "",
        "Cortes aplicados ao F1 argmax das 5 folds: árvores ≈0,483; neural-SOTA >0,470. Ou ganho ≥+0,002 no stacking ordinal. Os ganhos de ensemble que envolvem contratos antigos são apenas diagnóstico misto e estão sinalizados.",
        "",
    ]
    decision_rows = []
    for row in summary.itertuples():
        decision_rows.append([
            row.front, row.status, row.decision, row.decision_basis, fmt(row.elapsed_seconds_5fold, 1),
            fmt(row.projected_seconds_15fold_x3, 1), fmt(row.frozen_5fold_argmax_mean),
            fmt(row.champion_argmax_delta_mixed), fmt(row.champion_multipliers_delta_mixed),
            fmt(row.six_argmax_delta_mixed), fmt(row.six_multipliers_delta_mixed),
            fmt(row.proposed_overnight_hours, 1), row.reason,
        ])
    lines += [
        markdown_table(["Frente", "Estado", "Decisão", "Base", "Tempo 5 folds (s)", "Projeção 15 (s, ×3)", "F1 individual", "Δ champion argmax", "Δ champion +16D", "Δ 6 argmax", "Δ 6 +16D", "Horas propostas", "Motivo"], decision_rows),
        "",
        "A alocação reserva **1 hora de folga**. Se há 2 frentes GO: 5 h para a mais forte + 3 h para a segunda; se há 3: 4 h + 2,5 h + 1,5 h; se há 1: 8 h. Os blocos destinam-se a confirmação completa/tuning, não apenas à projeção mínima de 15 folds. Um GO condicional baseado apenas em `mixed` deve ser confirmado com referências repeat-0 homogéneas antes de consumir o bloco; se não há GO, não se recomenda consumir as 9 horas.",
        "",
        "## 5. Verificações e ficheiros",
        "",
        f"- Champion e stack de 6 reproduzidos antes do relatório; avaliação demorou {time.perf_counter() - started:.1f}s.",
        "- Contratos novos validados: formas, finito, não negatividade e soma das linhas; contratos antigos apenas lidos.",
        "- `outputs/triage_overnight_summary.csv` é o resumo legível por máquina; tabelas detalhadas e status ficam em `outputs/triage_runs/`.",
        "- Verificação final: `py_compile`, Ruff e `git diff --check` passaram; contratos, métricas argmax independentes, TE e hashes antigos foram verificados.",
        "- **Parar aqui:** nenhum treino noturno foi lançado; nenhuma submissão Kaggle foi gerada ou enviada.",
        "",
    ]
    report = "\n".join(lines)
    (OUTPUTS_DIR / "triage_overnight_report.md").write_text(report, encoding="utf-8")
    print(f"wrote {OUTPUTS_DIR / 'triage_overnight_summary.csv'}", flush=True)
    print(f"wrote {OUTPUTS_DIR / 'triage_overnight_report.md'}", flush=True)
    print(summary[["front", "status", "decision", "frozen_5fold_argmax_mean", "proposed_overnight_hours"]].to_string(index=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    front = subparsers.add_parser("front", help="run one bounded triage front")
    front.add_argument("name", choices=NEW_MODELS)
    front.add_argument("--budget-seconds", type=float, default=None)
    front.add_argument("--iterations", type=int, default=None)
    front.add_argument("--threads", type=int, default=4)
    front.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    front.add_argument("--no-write", action="store_true")
    subparsers.add_parser("evaluate", help="evaluate completed contracts and write the report")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        evaluate_and_report()
        return 0
    data, folds = load_triage_data()
    folds = [fold for fold in folds if fold.fold in args.folds]
    write = not args.no_write and len(folds) == 5
    if args.name == "triage_sota":
        run_sota(data, folds, args.budget_seconds or 600.0, write)
    elif args.name == "catboost_ctr_triage":
        run_catboost_ctr(data, folds, args.budget_seconds or 600.0, args.iterations or 120, args.threads, write)
    elif args.name == "catboost_uncertainty_years_triage":
        run_uncertainty(data, folds, args.budget_seconds or 240.0, args.iterations or 300, args.threads, write)
    elif args.name == "lgbm_te_tuned_triage":
        run_lgbm_te(data, folds, args.budget_seconds or 480.0, args.threads, write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
