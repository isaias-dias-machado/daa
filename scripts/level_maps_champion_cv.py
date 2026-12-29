"""Test the ordinal champion with the reviewed ``level_maps.py`` encoding.

The champion is Subset C (LightGBM, CatBoost and Torch ordinal models)
combined by ``ordinal_stacking_local_logit`` and scored with argmax.  This
script deliberately lives beside, rather than modifies, the original trainers:
all new contracts and tables have ``levelmaps`` names and old artifacts are
never overwritten.

The fixed transforms are applied in this order::

    raw CSV -> recode_frame -> add_engineered_features -> apply_level_maps

Computing the original 34 engineered features before the level maps preserves
their exact champion definitions.  The level maps then encode the original
survey columns and append their routing flags.  No transform in this path is
fit on rows or labels.  Model preprocessing and early stopping remain inside
the frozen outer-training folds, with the established internal 12% split.
Because the column spec is inferred after mapping, Torch's enriched input
roles and flags also change; deltas compare complete pipelines, not a pure
isolated encoding effect.

Training examples (from the repository root)::

    DAA_DATA_DIR=$PWD/data DAA_OUTPUT_DIR=$PWD/outputs \
    PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python \
        scripts/level_maps_champion_cv.py --model lightgbm --smoke

    DAA_DATA_DIR=$PWD/data DAA_OUTPUT_DIR=$PWD/outputs \
    PYTHONPATH=$PWD/src:$PWD/scripts .venv/bin/python \
        scripts/level_maps_champion_cv.py --model lightgbm --n-jobs 6

Use ``--model catboost`` or ``--model torch`` for the other base models.  A
smoke run writes nothing.  After all three full runs, evaluate the old and new
champion with::

    ... scripts/level_maps_champion_cv.py --evaluate

Evaluate old/new base-model hybrids from the existing OOF contracts, without
training base models, with::

    ... scripts/level_maps_champion_cv.py --evaluate-hybrids

Evaluation is honest row-CV over the repeat-averaged OOF matrices: the meta
model is fit on 80% of rows and scored on the untouched 20%.  No Kaggle
submission is generated or sent by this script.
"""

from __future__ import annotations

import argparse
import json
import os

# Parallelism comes from outer folds; each worker gets one library thread.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
import time
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import fe_signal_cv as fe_ops
import gbm_255_cv as gbm_ops
import lgbm_ordinal_cv as lgbm_ops
import numpy as np
import ordinal_torch_catboost_cv as ordinal_ops
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from daa.config import OUTPUTS_DIR, SEED, TEST_PATH, TRAIN_PATH
from daa.data import TARGET, explicit_spec, infer_column_spec
from daa.ensemble.contract import (
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    load_contract,
    save_contract,
)
from daa.ensemble.meta_models import (
    DEFAULT_CLIP,
    DEFAULT_ORDINAL_C,
    OrdinalStackingMetaModel,
    per_band_diagnostics,
)
from daa.evaluation.metrics import macro_f1
from daa.features.engineered import add_engineered_features
from daa.features.level_maps import apply_level_maps
from daa.features.recode import recode_frame
from daa.splits import Fold, get_folds

MODEL_NAMES = {
    "lightgbm": "lgbm_levelmaps_fe_ordinal",
    "catboost": "catboost_levelmaps_fe_ordinal",
    "torch": "torch_levelmaps_fe_ordinal",
}
OLD_MODEL_NAMES = {
    "lightgbm": "lgbm_255_fe_ordinal",
    "catboost": "catboost_255_fe_ordinal",
    "torch": "torch_mlp_fe_ordinal",
}
CHAMPION_COMBINER = "ordinal_stacking_local_logit"
EVALUATION_PREFIX = "levelmaps_champion"
EVALUATION_FILENAMES = (
    f"{EVALUATION_PREFIX}_comparison.csv",
    f"{EVALUATION_PREFIX}_per_fold.csv",
    f"{EVALUATION_PREFIX}_per_band.csv",
    f"{EVALUATION_PREFIX}_protocol.json",
)
HYBRID_EVALUATION_FILENAMES = (
    "levelmaps_hybrids_comparison.csv",
    "levelmaps_hybrids_per_fold.csv",
    "levelmaps_hybrids_per_band.csv",
    "levelmaps_hybrids_protocol.json",
)
ENCODING_ORDER = "raw CSV -> recode_frame -> add_engineered_features -> apply_level_maps"


@dataclass
class LevelMappedFrames:
    """The fixed, row-wise feature frames shared by all three model families."""

    base: pd.DataFrame
    base_test: pd.DataFrame
    engineered: pd.DataFrame
    engineered_test: pd.DataFrame
    target: pd.Series
    row_ids: pd.Series
    engineered_columns: list[str]


def load_level_mapped_frames() -> LevelMappedFrames:
    """Load raw data and apply the fixed encoding without fitting on rows.

    Engineering before level mapping is intentional: the old engineered
    features inspect the original survey strings and recode flags.  Applying
    the maps afterwards preserves those 34 columns byte-for-byte while adding
    the new numeric codes and ``*_FLAG`` companions to the original inputs.
    """
    raw_train = pd.read_csv(TRAIN_PATH, low_memory=False)
    raw_test = pd.read_csv(TEST_PATH, low_memory=False)
    recoded_train = recode_frame(raw_train)
    recoded_test = recode_frame(raw_test)
    if TARGET not in recoded_train.columns:
        raise ValueError(f"{TARGET!r} is missing from the training data")

    target = recoded_train[TARGET].astype(int).rename(TARGET)
    recoded_features = recoded_train.drop(columns=[TARGET])
    engineered = add_engineered_features(recoded_features)
    engineered_test = add_engineered_features(recoded_test)
    engineered_columns = [
        column for column in engineered.columns if column not in recoded_features.columns
    ]
    if list(engineered.columns) != list(engineered_test.columns):
        raise ValueError("engineered train/test columns differ before level mapping")

    base = apply_level_maps(recoded_features)
    base_test = apply_level_maps(recoded_test)
    mapped_engineered = apply_level_maps(engineered)
    mapped_engineered_test = apply_level_maps(engineered_test)
    if list(mapped_engineered.columns) != list(mapped_engineered_test.columns):
        raise ValueError("level-mapped train/test columns differ")
    if not mapped_engineered[engineered_columns].equals(engineered[engineered_columns]):
        raise ValueError("level mapping changed an engineered feature")
    if not mapped_engineered_test[engineered_columns].equals(engineered_test[engineered_columns]):
        raise ValueError("level mapping changed a test engineered feature")

    expected_new_columns = set(engineered_columns)
    actual_new_columns = set(mapped_engineered.columns) - set(base.columns)
    if actual_new_columns != expected_new_columns:
        raise ValueError("unexpected columns introduced by the level-map feature order")
    row_ids = pd.Series(np.arange(len(base_test), dtype=int), name="RowId")
    return LevelMappedFrames(
        base=base,
        base_test=base_test,
        engineered=mapped_engineered,
        engineered_test=mapped_engineered_test,
        target=target,
        row_ids=row_ids,
        engineered_columns=engineered_columns,
    )


def prepare_model_data(model: str) -> tuple[ordinal_ops.PreparedData, int]:
    """Build the champion feature set for one family without fitting preprocessing."""
    if model not in MODEL_NAMES:
        raise ValueError(f"unknown model family: {model}")
    frames = load_level_mapped_frames()
    base_spec = explicit_spec(infer_column_spec(frames.base))
    original_input_columns = len(base_spec.input_columns)

    if model == "torch":
        spec, feature_metadata = fe_ops._svm_spec(
            base_spec,
            frames.engineered,
            frames.engineered_columns,
            frames.target,
        )
        features = frames.engineered
        test_features = frames.engineered_test
        nominal_columns: list[str] = []
    else:
        # _lgbm_spec has a historical 255-column assertion.  The extended
        # spec is the same operation without that obsolete count check.
        spec = fe_ops._extended_spec(
            base_spec,
            frames.engineered,
            frames.engineered_columns,
        )
        features, test_features, nominal_columns = gbm_ops.prepare_frames(
            frames.engineered,
            frames.engineered_test,
            spec,
            model,
        )
        feature_metadata = {"base_feature_set": "all"}

    feature_metadata.update(
        {
            "original_input_columns": original_input_columns,
            "encoding_order": ENCODING_ORDER,
            "level_maps_module": "src/daa/features/level_maps.py",
            "engineered_feature_count": len(frames.engineered_columns),
        }
    )
    data = ordinal_ops.PreparedData(
        features=features,
        test_features=test_features,
        target=frames.target,
        row_ids=frames.row_ids,
        spec=spec,
        feature_metadata=feature_metadata,
        engineered_columns=frames.engineered_columns,
        nominal_columns=nominal_columns,
    )
    return data, original_input_columns


def _run_fold(
    data: ordinal_ops.PreparedData,
    model: str,
    fold: Fold,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Run one existing ordinal fold implementation and add wall timing."""
    started = time.perf_counter()
    if model == "lightgbm":
        params = {
            "n_estimators": lgbm_ops.N_ESTIMATORS,
            "learning_rate": lgbm_ops.LEARNING_RATE,
            "num_leaves": lgbm_ops.NUM_LEAVES,
            "early_stopping_rounds": lgbm_ops.EARLY_STOPPING_ROUNDS,
            "scale_pos_weight": lgbm_ops.SCALE_POS_WEIGHT,
            "random_state": SEED,
        }
        result = lgbm_ops.run_fold(
            data.features,
            data.target,
            fold,
            data.test_features,
            data.nominal_columns,
            params,
        )
    elif model == "catboost":
        result = ordinal_ops.run_catboost_fold(data, fold)
    elif model == "torch":
        result = ordinal_ops.run_torch_fold(data, fold)
    else:
        raise ValueError(f"unknown model family: {model}")
    row = dict(result[0])
    row.setdefault("elapsed_seconds", time.perf_counter() - started)
    return row, result[1], result[2], result[3]


def _ensure_new_outputs(model_name: str, score_path: Path) -> None:
    directory = contract_dir(model_name)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")
    if score_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {score_path}")


def _metadata(
    data: ordinal_ops.PreparedData,
    model: str,
    scores: pd.DataFrame,
    folds: list[Fold],
    original_input_columns: int,
) -> dict:
    """Record the exact encoding, feature and frozen-fold provenance."""
    metadata = {
        "feature_set": data.feature_metadata["base_feature_set"],
        "base_contract": OLD_MODEL_NAMES[model],
        "original_input_columns": int(original_input_columns),
        "n_input_columns": len(data.spec.input_columns),
        "engineered_columns": data.engineered_columns,
        "encoding_order": ENCODING_ORDER,
        "level_maps_module": "src/daa/features/level_maps.py",
        "cuts": list(range(ordinal_ops.N_CUTS)),
        "monotonicity": (
            "clip to [0,1], np.minimum.accumulate, adjacent differences, "
            "clip probabilities to >=0 and normalize each row"
        ),
        "conversion": "daa.models.lgbm_ordinal.cumulative_to_probs",
        "internal_val_fraction": ordinal_ops.INTERNAL_VAL_FRACTION,
        "n_repeats": max(fold.repeat for fold in folds) + 1,
        "n_folds": len(folds),
        "seed": SEED,
        "script": "scripts/level_maps_champion_cv.py",
        "kaggle_submission": "not generated or sent",
        "mean_elapsed_seconds": float(scores["elapsed_seconds"].mean()),
        **data.feature_metadata,
    }
    if model == "lightgbm":
        metadata.update(
            {
                "model_type": "15 binary LightGBM classifiers for P(y > k), k=0..14",
                "preprocessing": "numeric NaN native; nominal as pandas category dtype",
                "class_weight": None,
                "scale_pos_weight": lgbm_ops.SCALE_POS_WEIGHT,
                "params": {
                    "objective": "binary",
                    "n_estimators_cap": lgbm_ops.N_ESTIMATORS,
                    "learning_rate": lgbm_ops.LEARNING_RATE,
                    "num_leaves": lgbm_ops.NUM_LEAVES,
                    "early_stopping_rounds": lgbm_ops.EARLY_STOPPING_ROUNDS,
                },
                "mean_best_iteration": float(scores["mean_best_iteration"].mean()),
            }
        )
    elif model == "catboost":
        metadata.update(
            {
                "model_type": "15 binary CatBoost classifiers for P(y > k), k=0..14",
                "loss": "Logloss",
                "class_weight": None,
                "auto_class_weights": None,
                "params": {
                    "iterations_cap": ordinal_ops.CATBOOST_ITERATIONS,
                    "learning_rate": ordinal_ops.CATBOOST_LEARNING_RATE,
                    "depth": ordinal_ops.CATBOOST_DEPTH,
                    "early_stopping_rounds": ordinal_ops.CATBOOST_EARLY_STOPPING_ROUNDS,
                    "one_hot_max_size": ordinal_ops.CATBOOST_ONE_HOT_MAX_SIZE,
                    "thread_count_per_model": 1,
                },
                "preprocessing": (
                    "numeric NaN native; nominal NaN -> '__MISSING__' string level; "
                    "nominal columns passed as cat_features"
                ),
                "one_hot_caveat": (
                    "one_hot_max_size=255 one-hot encodes low-cardinality nominal "
                    "columns internally; this does not isolate native categorical/CTR behavior"
                ),
                "early_stopping_metric": "binary Logloss on internal 12% for each cut",
                "mean_best_iteration": float(scores["mean_best_iteration"].mean()),
                "n_nominal_columns": len(data.nominal_columns),
            }
        )
    else:
        metadata.update(
            {
                "model_type": "frozen MLPNet body with 15 cumulative logits for P(y > k)",
                "hidden_layers": list(ordinal_ops.TORCH_HIDDEN),
                "loss": "BCEWithLogitsLoss",
                "class_weight": None,
                "pos_weight": None,
                "params": {
                    "epochs_cap": ordinal_ops.TORCH_EPOCHS,
                    "batch_size": ordinal_ops.TORCH_BATCH_SIZE,
                    "learning_rate": ordinal_ops.TORCH_LEARNING_RATE,
                    "weight_decay": ordinal_ops.TORCH_WEIGHT_DECAY,
                    "patience": ordinal_ops.TORCH_PATIENCE,
                },
                "preprocessing": (
                    "fitted inside each outer-training fold: numeric median imputation + "
                    "StandardScaler; nominal one-hot; ordinal most-frequent + ordinal encoding"
                ),
                "early_stopping_metric": (
                    "macro F1 of converted 16-class probabilities on internal 12% only"
                ),
                "mean_best_epoch": float(scores["best_epoch"].mean()),
                "mean_epochs_run": float(scores["epochs_run"].mean()),
                "transformed_feature_counts": sorted(
                    scores["n_transformed_features"].unique().tolist()
                ),
            }
        )
    return metadata


def train_model(model: str, n_jobs: int, smoke: bool) -> None:
    """Train one new base-model contract, or run a write-free smoke fold."""
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    data, original_input_columns = prepare_model_data(model)
    folds = get_folds(data.target)
    if len(folds) != 15:
        raise ValueError(f"the ordinal run requires the frozen 15 folds, got {len(folds)}")
    model_name = MODEL_NAMES[model]
    score_path = OUTPUTS_DIR / f"{model_name}_cv.csv"
    if not smoke:
        _ensure_new_outputs(model_name, score_path)
    selected_folds = folds[:1] if smoke else folds
    print(
        f"running {model} level-maps ordinal on {len(data.spec.input_columns)} inputs "
        f"({original_input_columns} original level-mapped inputs); "
        f"folds={len(selected_folds)}, cuts={ordinal_ops.N_CUTS}, "
        f"internal_validation={ordinal_ops.INTERNAL_VAL_FRACTION:.0%}, class_weight=None",
        flush=True,
    )

    if smoke:
        started = time.perf_counter()
        row, val_idx, val_probs, test_probs = _run_fold(data, model, selected_folds[0])
        elapsed = time.perf_counter() - started
        if not np.array_equal(val_idx, selected_folds[0].val_idx):
            raise RuntimeError("smoke validation indices changed")
        estimated_sequential = elapsed * len(folds)
        estimated_parallel = estimated_sequential / n_jobs
        print(f"smoke fold row: {row}", flush=True)
        print(f"smoke probabilities: val={val_probs.shape}, test={test_probs.shape}", flush=True)
        print(f"smoke wall time: {elapsed:.3f} seconds", flush=True)
        print(
            f"estimated full 15-fold time: {estimated_sequential:.1f}s sequential; "
            f"{estimated_parallel:.1f}s idealized with {n_jobs} workers "
            f"({estimated_parallel / 60:.2f} min)",
            flush=True,
        )
        print("smoke only: no score CSV, OOF contract, or Kaggle submission written", flush=True)
        return

    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_run_fold)(data, model, fold) for fold in selected_folds
    )
    scores = pd.DataFrame([result[0] for result in results]).sort_values(["repeat", "fold"])
    entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
    n_repeats = max(fold.repeat for fold in folds) + 1
    oof_probs = aggregate_oof_probs(len(data.target), entries, n_repeats)
    test_probs = average_test_probs([result[3] for result in results])

    # Re-check after the parallel run so a concurrent duplicate cannot be
    # overwritten between the initial guard and the final writes.
    _ensure_new_outputs(model_name, score_path)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    scores.to_csv(score_path, index=False)
    print(scores.to_string(index=False))
    print(
        f"\nmacro F1 over {len(scores)} frozen folds: "
        f"{scores['val_macro_f1'].mean():.10f} +/- "
        f"{scores['val_macro_f1'].std(ddof=0):.10f} | wrote {score_path}"
    )
    directory = save_contract(
        model_name,
        oof_probs,
        test_probs,
        n_train=len(data.target),
        n_test=len(data.row_ids),
        meta=_metadata(data, model, scores, folds, original_input_columns),
    )
    print(
        f"wrote OOF contract: {directory} "
        f"(oof_probs {oof_probs.shape}, test_probs {test_probs.shape})"
    )


def _new_comparison_row(
    *,
    config_id: str,
    subset: str,
    kind: str,
    model_key: str,
    models: str,
    combiner: str,
    fold_scores: list[float],
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    values = np.asarray(fold_scores, dtype=np.float64)
    return {
        "config_id": config_id,
        "subset": subset,
        "kind": kind,
        "model_key": model_key,
        "models": models,
        "combiner": combiner,
        "rule": "argmax",
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "pooled": macro_f1(labels, predictions),
        "folds": len(values),
    }


def evaluate_champion() -> None:
    """Compare old and level-mapped champion with shared honest row splits."""
    output_paths = [OUTPUTS_DIR / filename for filename in EVALUATION_FILENAMES]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")

    labels = pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET].astype(int).to_numpy()
    model_probs: dict[str, np.ndarray] = {}
    for name in (*OLD_MODEL_NAMES.values(), *MODEL_NAMES.values()):
        oof, _test, _meta = load_contract(name)
        if oof.shape != (len(labels), 16):
            raise ValueError(f"{name}: expected OOF shape {(len(labels), 16)}, got {oof.shape}")
        model_probs[name] = oof

    subsets = {
        "old": [OLD_MODEL_NAMES[model] for model in ("lightgbm", "catboost", "torch")],
        "level_maps": [MODEL_NAMES[model] for model in ("lightgbm", "catboost", "torch")],
    }
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(labels)), labels))
    comparison_rows: list[dict] = []
    fold_rows: list[dict] = []
    band_frames: list[pd.DataFrame] = []

    for subset, names in subsets.items():
        matrices = [model_probs[name] for name in names]
        ensemble_predictions = np.full(len(labels), -1, dtype=np.int64)
        ensemble_fold_scores: list[float] = []
        for fold_no, (train_idx, eval_idx) in enumerate(splits):
            train_list = [matrix[train_idx] for matrix in matrices]
            eval_list = [matrix[eval_idx] for matrix in matrices]
            meta_model = OrdinalStackingMetaModel(
                window=False,
                logit=True,
                C=DEFAULT_ORDINAL_C,
                max_iter=1000,
                seed=SEED,
                clip=DEFAULT_CLIP,
            ).fit(train_list, labels[train_idx])
            train_probs = meta_model.predict_proba(train_list)
            eval_probs = meta_model.predict_proba(eval_list)
            train_pred = train_probs.argmax(axis=1)
            eval_pred = eval_probs.argmax(axis=1)
            ensemble_predictions[eval_idx] = eval_pred
            train_score = macro_f1(labels[train_idx], train_pred)
            eval_score = macro_f1(labels[eval_idx], eval_pred)
            ensemble_fold_scores.append(eval_score)
            fold_rows.append(
                {
                    "config_id": f"{subset}:{CHAMPION_COMBINER}:argmax",
                    "subset": subset,
                    "kind": "champion_ensemble",
                    "model_key": "champion",
                    "fold": fold_no,
                    "macro_f1": eval_score,
                    "train_macro_f1": train_score,
                }
            )
        if (ensemble_predictions < 0).any():
            raise RuntimeError(f"incomplete honest predictions for {subset}")
        config_id = f"{subset}:{CHAMPION_COMBINER}:argmax"
        comparison_rows.append(
            _new_comparison_row(
                config_id=config_id,
                subset=subset,
                kind="champion_ensemble",
                model_key="champion",
                models=";".join(names),
                combiner=CHAMPION_COMBINER,
                fold_scores=ensemble_fold_scores,
                labels=labels,
                predictions=ensemble_predictions,
            )
        )
        band_frame, _confusion = per_band_diagnostics(labels, ensemble_predictions)
        band_frame.insert(0, "model_key", "champion")
        band_frame.insert(0, "kind", "champion_ensemble")
        band_frame.insert(0, "subset", subset)
        band_frame.insert(0, "config_id", config_id)
        band_frames.append(band_frame)

        for model_key, name in zip(("lightgbm", "catboost", "torch"), names):
            predictions = np.full(len(labels), -1, dtype=np.int64)
            fold_scores: list[float] = []
            for fold_no, (_train_idx, eval_idx) in enumerate(splits):
                fold_pred = model_probs[name][eval_idx].argmax(axis=1)
                predictions[eval_idx] = fold_pred
                score = macro_f1(labels[eval_idx], fold_pred)
                fold_scores.append(score)
                fold_rows.append(
                    {
                        "config_id": f"{subset}:{name}:argmax",
                        "subset": subset,
                        "kind": "individual",
                        "model_key": model_key,
                        "fold": fold_no,
                        "macro_f1": score,
                        "train_macro_f1": np.nan,
                    }
                )
            if (predictions < 0).any():
                raise RuntimeError(f"incomplete individual predictions for {name}")
            config_id = f"{subset}:{name}:argmax"
            comparison_rows.append(
                _new_comparison_row(
                    config_id=config_id,
                    subset=subset,
                    kind="individual",
                    model_key=model_key,
                    models=name,
                    combiner="none",
                    fold_scores=fold_scores,
                    labels=labels,
                    predictions=predictions,
                )
            )
            band_frame, _confusion = per_band_diagnostics(labels, predictions)
            band_frame.insert(0, "model_key", model_key)
            band_frame.insert(0, "kind", "individual")
            band_frame.insert(0, "subset", subset)
            band_frame.insert(0, "config_id", config_id)
            band_frames.append(band_frame)

    comparison = pd.DataFrame(comparison_rows)
    old_means = {
        (row.kind, row.model_key): row.mean
        for row in comparison.itertuples()
        if row.subset == "old"
    }
    comparison["delta_vs_old"] = [
        row.mean - old_means[(row.kind, row.model_key)]
        if row.subset == "level_maps"
        else 0.0
        for row in comparison.itertuples()
    ]
    comparison = comparison.sort_values(["kind", "model_key", "subset"]).reset_index(drop=True)
    per_fold = pd.DataFrame(fold_rows).sort_values(["kind", "model_key", "subset", "fold"])
    per_band = pd.concat(band_frames, ignore_index=True)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_paths[0], index=False)
    per_fold.to_csv(output_paths[1], index=False)
    per_band.to_csv(output_paths[2], index=False)
    old_champion = comparison[
        (comparison["subset"] == "old") & (comparison["kind"] == "champion_ensemble")
    ].iloc[0]
    new_champion = comparison[
        (comparison["subset"] == "level_maps") & (comparison["kind"] == "champion_ensemble")
    ].iloc[0]
    protocol = {
        "champion": "Subset C + ordinal_stacking_local_logit + argmax",
        "old_models": subsets["old"],
        "level_maps_models": subsets["level_maps"],
        "encoding_order": ENCODING_ORDER,
        "row_cv": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": SEED,
            "fit_fraction": 0.8,
            "score_fraction": 0.2,
            "split_unit": "rows of repeat-averaged OOF matrices, never repeats",
        },
        "meta_model": {
            "window": False,
            "logit": True,
            "C": DEFAULT_ORDINAL_C,
            "clip": DEFAULT_CLIP,
            "max_iter": 1000,
        },
        "old_champion_mean": float(old_champion["mean"]),
        "old_champion_std": float(old_champion["std"]),
        "old_champion_pooled": float(old_champion["pooled"]),
        "level_maps_champion_mean": float(new_champion["mean"]),
        "level_maps_champion_std": float(new_champion["std"]),
        "level_maps_champion_pooled": float(new_champion["pooled"]),
        "delta_mean": float(new_champion["mean"] - old_champion["mean"]),
        "interpretation": (
            "direct comparative diagnostic, not a nested model-selection estimate; "
            "local gains are not guaranteed Kaggle gains"
        ),
        "attribution": (
            "pipeline-level comparison; Torch input roles and flags also change "
            "after level mapping, so its delta is not a pure encoding effect"
        ),
        "kaggle_submission": "not generated or sent",
    }
    output_paths[3].write_text(json.dumps(protocol, indent=2))
    print("\n=== honest row-CV: old champion vs level-maps champion ===")
    print(comparison.to_string(index=False))
    print(f"wrote {output_paths[0]}")
    print(f"wrote {output_paths[1]}")
    print(f"wrote {output_paths[2]}")
    print(f"wrote {output_paths[3]}")


def evaluate_hybrids() -> None:
    """Evaluate old/new base-model mixtures using only existing OOF contracts."""
    output_paths = [OUTPUTS_DIR / filename for filename in HYBRID_EVALUATION_FILENAMES]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")

    old_lightgbm = OLD_MODEL_NAMES["lightgbm"]
    old_catboost = OLD_MODEL_NAMES["catboost"]
    old_torch = OLD_MODEL_NAMES["torch"]
    new_lightgbm = MODEL_NAMES["lightgbm"]
    new_catboost = MODEL_NAMES["catboost"]
    new_torch = MODEL_NAMES["torch"]
    subsets = {
        "old": [old_lightgbm, old_catboost, old_torch],
        "hybrid_catboost": [old_lightgbm, new_catboost, old_torch],
        "hybrid_lightgbm": [new_lightgbm, old_catboost, old_torch],
        "hybrid_lightgbm_catboost": [new_lightgbm, new_catboost, old_torch],
        "level_maps": [new_lightgbm, new_catboost, new_torch],
    }

    labels = pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET].astype(int).to_numpy()
    required_names = list(dict.fromkeys(name for names in subsets.values() for name in names))
    model_probs: dict[str, np.ndarray] = {}
    for name in required_names:
        oof, _test, _meta = load_contract(name)
        if oof.shape != (len(labels), 16):
            raise ValueError(f"{name}: expected OOF shape {(len(labels), 16)}, got {oof.shape}")
        model_probs[name] = oof

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(np.zeros(len(labels)), labels))
    comparison_rows: list[dict] = []
    fold_rows: list[dict] = []
    band_frames: list[pd.DataFrame] = []

    for subset, names in subsets.items():
        matrices = [model_probs[name] for name in names]
        ensemble_predictions = np.full(len(labels), -1, dtype=np.int64)
        ensemble_fold_scores: list[float] = []
        for fold_no, (train_idx, eval_idx) in enumerate(splits):
            train_list = [matrix[train_idx] for matrix in matrices]
            eval_list = [matrix[eval_idx] for matrix in matrices]
            meta_model = OrdinalStackingMetaModel(
                window=False,
                logit=True,
                C=DEFAULT_ORDINAL_C,
                max_iter=1000,
                seed=SEED,
                clip=DEFAULT_CLIP,
            ).fit(train_list, labels[train_idx])
            train_probs = meta_model.predict_proba(train_list)
            eval_probs = meta_model.predict_proba(eval_list)
            train_pred = train_probs.argmax(axis=1)
            eval_pred = eval_probs.argmax(axis=1)
            ensemble_predictions[eval_idx] = eval_pred
            train_score = macro_f1(labels[train_idx], train_pred)
            eval_score = macro_f1(labels[eval_idx], eval_pred)
            ensemble_fold_scores.append(eval_score)
            fold_rows.append(
                {
                    "config_id": f"{subset}:{CHAMPION_COMBINER}:argmax",
                    "subset": subset,
                    "kind": "ensemble",
                    "model_key": "ensemble",
                    "fold": fold_no,
                    "macro_f1": eval_score,
                    "train_macro_f1": train_score,
                }
            )

        if (ensemble_predictions < 0).any():
            raise RuntimeError(f"incomplete honest predictions for {subset}")
        config_id = f"{subset}:{CHAMPION_COMBINER}:argmax"
        comparison_rows.append(
            _new_comparison_row(
                config_id=config_id,
                subset=subset,
                kind="ensemble",
                model_key="ensemble",
                models=";".join(names),
                combiner=CHAMPION_COMBINER,
                fold_scores=ensemble_fold_scores,
                labels=labels,
                predictions=ensemble_predictions,
            )
        )
        band_frame, _confusion = per_band_diagnostics(labels, ensemble_predictions)
        band_frame.insert(0, "model_key", "ensemble")
        band_frame.insert(0, "kind", "ensemble")
        band_frame.insert(0, "subset", subset)
        band_frame.insert(0, "config_id", config_id)
        band_frames.append(band_frame)

    comparison = pd.DataFrame(comparison_rows)
    old_mean = float(comparison.loc[comparison["subset"] == "old", "mean"].iloc[0])
    level_maps_mean = float(
        comparison.loc[comparison["subset"] == "level_maps", "mean"].iloc[0]
    )
    comparison["delta_vs_old"] = comparison["mean"] - old_mean
    comparison["delta_vs_level_maps"] = comparison["mean"] - level_maps_mean
    comparison = comparison.sort_values("mean", ascending=False).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    per_fold = pd.DataFrame(fold_rows).sort_values(["subset", "fold"]).reset_index(drop=True)
    per_band = pd.concat(band_frames, ignore_index=True).sort_values(["subset", "band"])

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_paths[0], index=False)
    per_fold.to_csv(output_paths[1], index=False)
    per_band.to_csv(output_paths[2], index=False)
    best = comparison.iloc[0]
    protocol = {
        "evaluation": "old/new base-model hybrids + ordinal_stacking_local_logit + argmax",
        "base_model_training": "none; existing OOF probability contracts only",
        "subsets": subsets,
        "row_cv": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": SEED,
            "fit_fraction": 0.8,
            "score_fraction": 0.2,
            "split_unit": "rows of repeat-averaged OOF matrices, never repeats",
        },
        "meta_model": {
            "window": False,
            "logit": True,
            "C": DEFAULT_ORDINAL_C,
            "clip": DEFAULT_CLIP,
            "max_iter": 1000,
        },
        "reference_means": {"old": old_mean, "level_maps": level_maps_mean},
        "best_subset_by_row_cv_mean": str(best["subset"]),
        "best_mean": float(best["mean"]),
        "best_delta_vs_old": float(best["delta_vs_old"]),
        "interpretation": (
            "direct comparative diagnostic, not a nested model-selection estimate; "
            "local gains are not guaranteed Kaggle gains"
        ),
        "selection_caveat": (
            "multiple subsets were compared on the same row-CV; selecting the maximum "
            "is not a nested estimate and does not automatically promote a champion"
        ),
        "kaggle_submission": "not generated or sent",
    }
    output_paths[3].write_text(json.dumps(protocol, indent=2))
    print("\n=== honest row-CV: hybrid ensembles from existing OOF contracts ===")
    print(
        comparison[
            [
                "rank",
                "subset",
                "mean",
                "std",
                "pooled",
                "delta_vs_old",
                "delta_vs_level_maps",
                "models",
            ]
        ].to_string(index=False)
    )
    for path in output_paths:
        print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), help="base model to train")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="one fold; write no outputs")
    parser.add_argument("--evaluate", action="store_true", help="compare old and new champion contracts")
    parser.add_argument(
        "--evaluate-hybrids",
        action="store_true",
        help="evaluate old/new base-model hybrids from existing OOF contracts",
    )
    args = parser.parse_args()
    if args.evaluate and args.evaluate_hybrids:
        parser.error("choose only one evaluation mode")
    if args.evaluate or args.evaluate_hybrids:
        if args.model or args.smoke:
            parser.error("evaluation modes cannot be combined with --model or --smoke")
        if args.evaluate_hybrids:
            evaluate_hybrids()
        else:
            evaluate_champion()
        return
    if not args.model:
        parser.error("choose --model, --evaluate or --evaluate-hybrids")
    train_model(args.model, args.n_jobs, args.smoke)


if __name__ == "__main__":
    main()
