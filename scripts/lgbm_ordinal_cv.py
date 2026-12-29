"""Honest 15-fold CV for the cumulative LightGBM ordinal model.

Fits 15 binary classifiers for ``P(y > k)``, ``k=0..14``, on exactly the same
255 original + engineered inputs as ``lgbm_255_fe``.  Numeric NaN and pandas
categorical levels are native to LightGBM.  Each outer fold uses the same
stratified internal 12% split as ``gbm_255_cv.py`` for early stopping; the
outer validation rows are scored once, after all binary models are fitted.

The cumulative probabilities are made monotone and converted to 16 normalized
class probabilities by ``daa.models.lgbm_ordinal.cumulative_to_probs``.  The
result is saved as ``outputs/oof/lgbm_255_fe_ordinal/`` with the standard OOF
contract.  No Kaggle submission is created.

Usage:

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/lgbm_ordinal_cv.py --n-jobs 6
"""

from __future__ import annotations

import argparse
import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import fe_signal_cv as fe_ops
import gbm_255_cv as gbm_ops
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from daa.config import OUTPUTS_DIR, SEED
from daa.data import explicit_spec, infer_column_spec, load_test, load_train
from daa.ensemble.contract import (
    aggregate_oof_probs,
    average_test_probs,
    contract_dir,
    save_contract,
)
from daa.evaluation.metrics import macro_f1
from daa.features.engineered import add_engineered_features
from daa.models.lgbm_ordinal import OrdinalLightGBM
from daa.splits import Fold, get_folds

MODEL_NAME = "lgbm_255_fe_ordinal"
N_ESTIMATORS = 3000
LEARNING_RATE = 0.05
NUM_LEAVES = 31
EARLY_STOPPING_ROUNDS = 100
SCALE_POS_WEIGHT = 1.0


def run_fold(X, y, fold: Fold, X_test, nominal: list[str], params: dict):
    """Fit 15 binary cuts on one outer fold and return OOF/test probabilities."""
    y_train = y.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = y.iloc[fold.val_idx].to_numpy(dtype=np.int64)
    idx_sub, idx_ival = train_test_split(
        np.arange(len(y_train)),
        test_size=gbm_ops.INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_train,
    )
    X_train = X.iloc[fold.train_idx]
    model = OrdinalLightGBM(**params)
    model.fit(
        X_train.iloc[idx_sub],
        y_train[idx_sub],
        eval_X=X_train.iloc[idx_ival],
        eval_y=y_train[idx_ival],
        categorical_feature=nominal,
    )
    val_probs = model.predict_proba(X.iloc[fold.val_idx])
    test_probs = model.predict_proba(X_test)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
        "mean_best_iteration": float(np.mean(model.best_iterations_)),
    }
    return row, fold.val_idx, val_probs, test_probs


def _ensure_contract_absent() -> None:
    directory = contract_dir(MODEL_NAME)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing contract: {directory}")


def _ensure_new_outputs() -> None:
    _ensure_contract_absent()
    score_path = OUTPUTS_DIR / f"{MODEL_NAME}_cv.csv"
    if score_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {score_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=6)
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be at least 1")
    _ensure_new_outputs()

    X, y = load_train()
    X_test, row_ids = load_test()
    base_spec = explicit_spec(infer_column_spec(X))
    X_engineered = add_engineered_features(X)
    X_test_engineered = add_engineered_features(X_test)
    new_columns = [column for column in X_engineered.columns if column not in X.columns]
    # Use the very same spec builder as the completed lgbm_255_fe run.
    spec = fe_ops._lgbm_spec(base_spec, X_engineered, new_columns)
    X_model, X_test_model, nominal = gbm_ops.prepare_frames(
        X_engineered, X_test_engineered, spec, "lightgbm"
    )

    folds = get_folds(y)
    if len(folds) != 15:
        raise ValueError(f"the ordinal run requires the frozen 15 folds, got {len(folds)}")
    n_repeats = max(fold.repeat for fold in folds) + 1
    params = {
        "n_estimators": N_ESTIMATORS,
        "learning_rate": LEARNING_RATE,
        "num_leaves": NUM_LEAVES,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "scale_pos_weight": SCALE_POS_WEIGHT,
        "random_state": SEED,
    }
    print(
        f"running {len(folds)} outer folds x 15 binary cuts = {len(folds) * 15} fits "
        f"on {len(spec.input_columns)} inputs; internal validation="
        f"{gbm_ops.INTERNAL_VAL_FRACTION:.0%}, class_weight=None, scale_pos_weight={SCALE_POS_WEIGHT}",
        flush=True,
    )
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_fold)(X_model, y, fold, X_test_model, nominal, params) for fold in folds
    )

    scores = pd.DataFrame([result[0] for result in results]).sort_values(["repeat", "fold"])
    score_path = OUTPUTS_DIR / f"{MODEL_NAME}_cv.csv"
    scores.to_csv(score_path, index=False)
    print(scores.to_string(index=False))
    print(
        f"\nmacro F1 over {len(scores)} folds: {scores['val_macro_f1'].mean():.4f} "
        f"+/- {scores['val_macro_f1'].std(ddof=0):.4f} | wrote {score_path}"
    )

    # The score CSV was written by this run; only guard the contract here.
    _ensure_contract_absent()
    entries = [(result[0]["repeat"], result[1], result[2]) for result in results]
    oof_probs = aggregate_oof_probs(len(y), entries, n_repeats)
    test_probs = average_test_probs([result[3] for result in results])
    directory = save_contract(
        MODEL_NAME,
        oof_probs,
        test_probs,
        n_train=len(y),
        n_test=len(row_ids),
        meta={
            "feature_set": "all+engineered",
            "base_feature_set": "all",
            "original_input_columns": 255,
            "n_input_columns": len(spec.input_columns),
            "engineered_columns": new_columns,
            "model_type": "15 binary LightGBM classifiers for P(y > k), k=0..14",
            "cuts": list(range(15)),
            "monotonicity": "clip to [0,1], np.minimum.accumulate, adjacent differences, clip and normalize",
            "preprocessing": "numeric NaN native; nominal as pandas category dtype",
            "class_weight": None,
            "scale_pos_weight": SCALE_POS_WEIGHT,
            "params": {
                "objective": "binary",
                "n_estimators_cap": N_ESTIMATORS,
                "learning_rate": LEARNING_RATE,
                "num_leaves": NUM_LEAVES,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            },
            "internal_val_fraction": gbm_ops.INTERNAL_VAL_FRACTION,
            "mean_best_iteration": float(scores["mean_best_iteration"].mean()),
            "n_repeats": n_repeats,
            "n_folds": len(folds),
            "seed": SEED,
        },
    )
    print(f"wrote OOF contract: {directory} (oof_probs {oof_probs.shape}, test_probs {test_probs.shape})")


if __name__ == "__main__":
    main()
