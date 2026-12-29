"""Quick signal test for engineered + skip-logic features.

Trains only the two requested variants with the same frozen 15-fold protocol
and hyperparameters as the existing contracts:

* ``svm_fe``: selected k=40 + the 23 skipped skip-logic columns + informative
  ``_FLAG`` companions of numeric selected columns + all engineered columns;
* ``lgbm_255_fe``: all 255 original inputs + all engineered columns, with
  native numeric NaN and native LightGBM categoricals.

The new contract names are deliberate: existing ``svm`` and ``lgbm_255``
contracts are never overwritten. ``DAA_OUTPUT_DIR`` can isolate all outputs.

Usage (from the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/fe_signal_cv.py --model svm
    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/fe_signal_cv.py --model lgbm
"""

from __future__ import annotations

import argparse
import os

# One BLAS/library thread per worker; parallelism comes from the fold loop.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

# Reuse the established fold implementations rather than maintaining a second
# copy of the SVM calibration or LightGBM early-stopping logic.
import gbm_255_cv as gbm_ops
import numpy as np
import pandas as pd
import svm_oof_cv as svm_ops
from joblib import Parallel, delayed

from daa.config import OUTPUTS_DIR, SEED
from daa.data import ColumnSpec, explicit_spec, infer_column_spec, load_test, load_train
from daa.ensemble.contract import (
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    save_contract,
)
from daa.features.engineered import add_engineered_features
from daa.features.selection import resolve_feature_set, subset_spec
from daa.splits import get_folds

SKIP_LOGIC_COLUMNS = (
    "AL6",
    "AW1",
    "HA1A",
    "HA1B",
    "HA1C",
    "HA1D",
    "HA1E",
    "HA1F",
    "IN20",
    "IN23",
    "IN26",
    "IN26_FLAG",
    "IN27",
    "IN60",
    "LOCNACE_COD",
    "NT2",
    "NT3",
    "PC1B",
    "PC1C",
    "PC1D",
    "PC1E",
    "PE7",
    "PE7_FLAG",
)
MODEL_NAMES = {"svm": "svm_fe", "lgbm": "lgbm_255_fe"}


def _unique(columns) -> list[str]:
    """Keep column order while removing accidental duplicates."""
    return list(dict.fromkeys(columns))


def _extended_spec(base_spec: ColumnSpec, engineered: pd.DataFrame, new_columns: list[str]) -> ColumnSpec:
    """Add the stateless engineered columns to the original column roles."""
    overlap = set(new_columns) & set(base_spec.input_columns)
    if overlap:
        raise ValueError(f"engineered columns collide with original inputs: {sorted(overlap)}")
    numeric = tuple(column for column in new_columns if pd.api.types.is_numeric_dtype(engineered[column]))
    nominal = tuple(column for column in new_columns if column not in numeric)
    return ColumnSpec(
        numeric=base_spec.numeric + numeric,
        ordinal=base_spec.ordinal,
        nominal=base_spec.nominal + nominal,
        drop=base_spec.drop,
    )


def _svm_spec(base_spec: ColumnSpec, engineered: pd.DataFrame, new_columns: list[str], y):
    """Build the exact svm_fe column set and its provenance metadata."""
    selected = list(resolve_feature_set("selected", base_spec, target=y))
    selected_numeric = [column for column in selected if column in base_spec.numeric]
    all_flags = [f"{column}_FLAG" for column in selected_numeric if f"{column}_FLAG" in engineered.columns]
    # The explicit spec drops constant columns. Keep that established rule:
    # including an all-"answer" flag would add no information and would make
    # this comparison differ from the original preprocessing contract.
    flag_columns = [column for column in all_flags if column in base_spec.input_columns]
    excluded_flags = [column for column in all_flags if column not in base_spec.input_columns]
    nonconstant_excluded = [column for column in excluded_flags if engineered[column].nunique(dropna=False) > 1]
    if nonconstant_excluded:
        raise ValueError(f"non-constant selected flags excluded by the spec: {nonconstant_excluded}")

    columns = _unique([*selected, *SKIP_LOGIC_COLUMNS, *flag_columns, *new_columns])
    spec = subset_spec(_extended_spec(base_spec, engineered, new_columns), columns)
    metadata = {
        "base_feature_set": "selected",
        "selected_columns": selected,
        "skip_logic_columns": list(SKIP_LOGIC_COLUMNS),
        "numeric_flag_columns": flag_columns,
        "excluded_constant_flag_columns": excluded_flags,
    }
    return spec, metadata


def _lgbm_spec(base_spec: ColumnSpec, engineered: pd.DataFrame, new_columns: list[str]):
    """Build all 255 original inputs plus every engineered column."""
    if len(base_spec.input_columns) != 255:
        raise ValueError(f"expected 255 original inputs, got {len(base_spec.input_columns)}")
    columns = _unique([*base_spec.input_columns, *new_columns])
    spec = subset_spec(_extended_spec(base_spec, engineered, new_columns), columns)
    return spec


def _ensure_new_outputs(name: str, paths: list[Path]) -> None:
    """Refuse to clobber an existing contract or result CSV."""
    directory = contract_dir(name)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def _ensure_contract_absent(name: str) -> None:
    directory = contract_dir(name)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--cache-size", type=float, default=400.0, help="SVM kernel cache MB per worker")
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1")

    name = MODEL_NAMES[args.model]
    score_path = OUTPUTS_DIR / f"{name}_cv.csv"
    importance_path = OUTPUTS_DIR / f"{name}_importance.csv"
    output_paths = [score_path] + ([importance_path] if args.model == "lgbm" else [])
    _ensure_new_outputs(name, output_paths)

    X, y = load_train()
    X_test, row_ids = load_test()
    base_spec = explicit_spec(infer_column_spec(X))
    X_engineered = add_engineered_features(X)
    X_test_engineered = add_engineered_features(X_test)
    new_columns = [column for column in X_engineered.columns if column not in X.columns]
    if any(column not in X_test_engineered.columns for column in new_columns):
        raise ValueError("engineered train/test columns differ")

    folds = get_folds(y)
    if len(folds) != 15:
        raise ValueError(f"the signal test requires the frozen 15 folds, got {len(folds)}")
    n_repeats = max(fold.repeat for fold in folds) + 1

    if args.model == "svm":
        spec, feature_meta = _svm_spec(base_spec, X_engineered, new_columns, y)
        params = {
            "C": 100.0,
            "gamma": 0.001,
            "class_weight": "balanced",
            "cache_size": args.cache_size,
            "random_state": SEED,
        }
        print(
            f"running {len(folds)} folds with svm_fe on {len(spec.input_columns)} inputs "
            f"(k=40 + {len(SKIP_LOGIC_COLUMNS)} skip-logic + "
            f"{len(feature_meta['numeric_flag_columns'])} flags + {len(new_columns)} engineered)",
            flush=True,
        )
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(svm_ops.run_fold)(X_engineered, y, spec, fold, X_test_engineered, params)
            for fold in folds
        )
        rows = [result[0] for result in results]
        entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
        test_matrices = [result[3] for result in results]
        importance_results = None
    else:
        spec = _lgbm_spec(base_spec, X_engineered, new_columns)
        feature_meta = {"base_feature_set": "all", "original_input_columns": 255}
        X_model, X_test_model, nominal = gbm_ops.prepare_frames(
            X_engineered, X_test_engineered, spec, "lightgbm"
        )
        lgbm_args = argparse.Namespace(
            n_estimators=3000,
            learning_rate=0.05,
            num_leaves=31,
            depth=6,
            one_hot_max_size=255,
            early_stopping_rounds=100,
        )
        print(
            f"running {len(folds)} folds with lgbm_255_fe on {len(spec.input_columns)} inputs "
            f"(255 original + {len(new_columns)} engineered), class_weight=balanced",
            flush=True,
        )
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(gbm_ops.run_fold)(
                X_model,
                y,
                fold,
                X_test_model,
                "lightgbm",
                nominal,
                lgbm_args,
                "balanced",
            )
            for fold in folds
        )
        rows = [result[0] for result in results]
        entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
        test_matrices = [result[3] for result in results]
        importance_results = [result[4] for result in results]

    scores = pd.DataFrame(rows).sort_values(["repeat", "fold"])
    scores.to_csv(score_path, index=False)
    print(scores.to_string(index=False))
    print(
        f"\nmacro F1 over {len(scores)} folds: {scores['val_macro_f1'].mean():.4f} "
        f"+/- {scores['val_macro_f1'].std(ddof=0):.4f} | wrote {score_path}"
    )

    if importance_results is not None:
        importance = pd.DataFrame(importance_results).mean(axis=0).sort_values(ascending=False)
        importance_table = importance.rename_axis("column").reset_index(name="importance_mean")
        importance_table.insert(0, "rank", np.arange(1, len(importance_table) + 1))
        importance_table.to_csv(importance_path, index=False)
        print(f"wrote {importance_path}")

    # Check again after the parallel run in case another process created the
    # destination while this run was training.
    _ensure_contract_absent(name)
    oof_probs = aggregate_oof_probs(len(y), entries, n_repeats)
    test_probs = average_test_probs(test_matrices)
    metadata = {
        "feature_set": ("selected+skip_logic+flags+engineered" if args.model == "svm" else "all+engineered"),
        "n_input_columns": len(spec.input_columns),
        "engineered_columns": new_columns,
        "n_repeats": n_repeats,
        "n_folds": len(folds),
        "seed": SEED,
        **feature_meta,
    }
    if args.model == "svm":
        metadata.update(
            {
                "params": params,
                "calibration": "CalibratedClassifierCV(method='sigmoid', cv=5, ensemble=False)",
            }
        )
    else:
        metadata.update(
            {
                "preprocessing": "numeric NaN native; nominal as pandas category dtype",
                "class_weight": "balanced",
                "params": {
                    "n_estimators_cap": 3000,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                    "early_stopping_rounds": 100,
                },
                "internal_val_fraction": gbm_ops.INTERNAL_VAL_FRACTION,
                "mean_best_iteration": float(scores["best_iteration"].mean()),
            }
        )
    directory = save_contract(
        name,
        oof_probs,
        test_probs,
        n_train=len(y),
        n_test=len(row_ids),
        meta=metadata,
    )
    print(f"wrote OOF contract: {directory} (oof_probs {oof_probs.shape}, test_probs {test_probs.shape})")


if __name__ == "__main__":
    main()
