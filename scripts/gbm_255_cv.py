"""Honest 15-fold CV for LightGBM / CatBoost on all 255 recoded inputs.

Diagnostic run: tests whether the ~0.48 macro-F1 ceiling of the k=40 stack
(svm + torch_mlp, both median-imputed and one-hot encoded) comes from the
k=40 filter and the imputation. Differences vs those contracts:

  * ALL 255 inputs of the explicit spec (31 numeric + 224 nominal), including
    every ``*_FLAG`` missingness column — no k=40 shortlist;
  * NO imputation: numeric NaN stays NaN and both libraries split on it
    natively (verified for CatBoost 1.2: the default ``nan_mode`` keeps NaN
    as its own branch; ``nan_mode="Forbidden"`` raises on NaN input);
  * NO one-hot encoding: the 224 nominal columns go in as native
    categoricals (pandas ``category`` dtype for LightGBM, ``cat_features``
    for CatBoost).

Protocol mirrors ``scripts/torch_mlp_cv.py`` so the numbers are comparable:

  * the frozen folds come from ``daa.splits.get_folds`` (3 repeats x 5 folds);
  * inside each fold, a stratified internal split of the TRAIN rows (12%)
    drives early stopping — the frozen validation rows are scored exactly
    once, at the end (no model selection on the validation fold);
  * folds run in parallel with joblib, one library thread per worker.

Frame preparation is a fixed rule-book (dtype casts and category levels from
the train+test union, never the target), so it runs once outside the folds,
exactly like ``features/recode.py``. CatBoost forbids NaN inside categorical
columns, so nominal NaN becomes the literal string level ``"__MISSING__"``;
that is a library constraint, not statistical imputation — numeric NaN is
left untouched.

CatBoost speed note: with the library default, the 224 nominal columns go
through CTR (target statistics) at ~6.6 s/iteration, which makes a 15-fold
run take hours. ``--one-hot-max-size 255`` (the default here) lets CatBoost
one-hot encode low-cardinality categoricals internally — all 224 nominals
have <= 44 levels, so the run drops to ~0.3 s/iteration. The trade-off is
recorded in ``meta.json``: with this setting the CatBoost run isolates
"255 inputs + native NaN" but not the native-vs-one-hot categorical axis
(the LightGBM run covers that axis with truly native categorical splits).
Pass ``--one-hot-max-size 0`` to keep the library default (CTR).

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/gbm_255_cv.py --model lightgbm

Writes ``outputs/<name>_cv.csv`` (per-fold scores) and
``outputs/<name>_importance.csv`` (mean split-gain importance over the folds,
input to the k=40 diagnostic). On full runs only (no ``--repeats`` /
``--max-folds``) it also writes the OOF probability contract
``outputs/oof/<name>/{oof_probs.npy,test_probs.npy,meta.json}`` consumed by
the ensembling package.
"""

from __future__ import annotations

import argparse
import os

# One library thread per worker: parallelism comes from the fold loop.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from daa.config import OUTPUTS_DIR, SEED
from daa.data import explicit_spec, infer_column_spec, load_test, load_train
from daa.ensemble.contract import (
    N_CLASSES,
    aggregate_oof_probs,
    average_test_probs,
    save_contract,
)
from daa.evaluation.metrics import macro_f1
from daa.splits import Fold, get_folds

INTERNAL_VAL_FRACTION = 0.12
CATBOOST_MISSING_LEVEL = "__MISSING__"

MODEL_NAMES = {"lightgbm": "lgbm_255", "catboost": "catboost_255"}


def full_probs(clf, X: pd.DataFrame) -> np.ndarray:
    """``predict_proba`` aligned to the full 0..15 label set via ``classes_``."""
    raw = clf.predict_proba(X)
    out = np.zeros((raw.shape[0], N_CLASSES))
    out[:, clf.classes_.astype(int)] = raw
    return out


def prepare_frames(X: pd.DataFrame, X_test: pd.DataFrame, spec, model: str):
    """Cast the 255 input columns to what each library expects.

    Returns ``(X_model, X_test_model, nominal_names)``. Numeric columns stay
    ``float64`` with NaN in place. Nominal columns become native categoricals:
    pandas ``category`` dtype (levels = train+test union, target never seen)
    for LightGBM, plain strings with NaN as the ``"__MISSING__"`` level for
    CatBoost.
    """
    columns = list(spec.input_columns)
    numeric = list(spec.numeric)
    nominal = list(spec.nominal)
    X_model = X[columns].copy()
    X_test_model = X_test[columns].copy()

    for column in numeric:
        X_model[column] = X_model[column].astype("float64")
        X_test_model[column] = X_test_model[column].astype("float64")

    for column in nominal:
        if model == "lightgbm":
            levels = pd.unique(
                pd.concat([X_model[column], X_test_model[column]], ignore_index=True).dropna()
            )
            X_model[column] = pd.Categorical(X_model[column], categories=levels)
            X_test_model[column] = pd.Categorical(X_test_model[column], categories=levels)
        else:
            for frame in (X_model, X_test_model):
                frame[column] = (
                    frame[column].astype("string").fillna(CATBOOST_MISSING_LEVEL).astype(object)
                )
    return X_model, X_test_model, nominal


def make_classifier(model: str, args, class_weight: str | None):
    """Construct the unfitted classifier for one fold worker (1 thread)."""
    if model == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            num_leaves=args.num_leaves,
            class_weight=class_weight,
            random_state=SEED,
            n_jobs=1,
            verbosity=-1,
        )
    from catboost import CatBoostClassifier

    options = {}
    if args.one_hot_max_size:
        options["one_hot_max_size"] = args.one_hot_max_size
    return CatBoostClassifier(
        iterations=args.n_estimators,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="MultiClass",
        auto_class_weights="Balanced" if class_weight == "balanced" else None,
        random_seed=SEED,
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
        use_best_model=True,
        early_stopping_rounds=args.early_stopping_rounds,
        **options,
    )


def fit_fold_classifier(clf, model: str, X_sub, y_sub, X_ival, y_ival, nominal: list[str], args):
    """Fit on the subtrain rows, early-stopping on the internal 12% split."""
    if model == "lightgbm":
        import lightgbm as lgb

        clf.fit(
            X_sub,
            y_sub,
            eval_X=X_ival,
            eval_y=y_ival,
            eval_metric="multi_logloss",
            categorical_feature=nominal,
            callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
        )
    else:
        clf.fit(
            X_sub,
            y_sub,
            cat_features=nominal,
            eval_set=(X_ival, y_ival),
            use_best_model=True,
            verbose=0,
        )
    return clf


def fold_importance(clf, model: str) -> dict[str, float]:
    """Split-gain importance of one fitted fold model, keyed by column name."""
    if model == "lightgbm":
        booster = clf.booster_
        return dict(
            zip(booster.feature_name(), booster.feature_importance(importance_type="gain"))
        )
    return dict(zip(clf.feature_names_, clf.get_feature_importance()))


def run_fold(X, y, fold: Fold, X_test, model: str, nominal: list[str], args, class_weight):
    """Train on one frozen fold; score validation rows once + predict test.

    Returns ``(row, val_idx, val_probs, test_probs, importance)``: ``row``
    holds the scalar per-fold scores, the matrices feed the OOF probability
    contract, and ``importance`` feeds the k=40 diagnostic table.
    """
    y_train = y.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = y.iloc[fold.val_idx].to_numpy(dtype=np.int64)

    # Internal early-stopping split carved from the TRAIN rows only.
    idx_sub, idx_ival = train_test_split(
        np.arange(len(y_train)),
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_train,
    )
    X_train = X.iloc[fold.train_idx]
    clf = make_classifier(model, args, class_weight)
    clf = fit_fold_classifier(
        clf,
        model,
        X_train.iloc[idx_sub],
        y_train[idx_sub],
        X_train.iloc[idx_ival],
        y_train[idx_ival],
        nominal,
        args,
    )

    val_probs = full_probs(clf, X.iloc[fold.val_idx])
    test_probs = full_probs(clf, X_test)
    best_iteration = int(
        getattr(clf, "best_iteration_", None) or getattr(clf, "get_best_iteration", lambda: 0)()
    )
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
        "best_iteration": best_iteration,
    }
    return row, fold.val_idx, val_probs, test_probs, fold_importance(clf, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_NAMES), required=True)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--n-estimators", type=int, default=3000, help="iteration cap; early stopping picks fewer")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=31, help="LightGBM only")
    parser.add_argument("--depth", type=int, default=6, help="CatBoost only")
    parser.add_argument(
        "--one-hot-max-size",
        type=int,
        default=255,
        help=(
            "CatBoost only: internal one-hot ceiling for low-cardinality categoricals "
            "(255 = fast, all 224 nominals have <= 44 levels; 0 = library default CTR, ~20x slower)"
        ),
    )
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=None, help="only folds with repeat < N (smoke tests)")
    parser.add_argument("--max-folds", type=int, default=None, help="cap the number of folds (smoke tests)")
    args = parser.parse_args()
    model = args.model
    name = MODEL_NAMES[model]
    class_weight = None if args.class_weight == "none" else args.class_weight

    X, y = load_train()
    X_test, row_ids = load_test()
    spec = explicit_spec(infer_column_spec(X))
    assert len(spec.input_columns) == 255, f"expected 255 inputs, got {len(spec.input_columns)}"
    X_model, X_test_model, nominal = prepare_frames(X, X_test, spec, model)

    folds = get_folds(y)
    if args.repeats is not None:
        folds = [f for f in folds if f.repeat < args.repeats]
    if args.max_folds is not None:
        folds = folds[: args.max_folds]
    print(
        f"running {len(folds)} folds with {model} on {len(spec.input_columns)} inputs "
        f"({len(spec.numeric)} numeric with native NaN + {len(nominal)} native categoricals), "
        f"class_weight={args.class_weight}",
        flush=True,
    )

    results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_fold)(X_model, y, fold, X_test_model, model, nominal, args, class_weight)
        for fold in folds
    )
    df = pd.DataFrame([r[0] for r in results]).sort_values(["repeat", "fold"])
    out = OUTPUTS_DIR / f"{name}_cv.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(
        f"\nmacro F1 over {len(df)} folds: {df['val_macro_f1'].mean():.4f} "
        f"+/- {df['val_macro_f1'].std(ddof=0):.4f}"
    )
    print(f"mean best iteration: {df['best_iteration'].mean():.0f} | wrote {out}")

    # Mean split-gain importance over the folds -> input to the k=40 diagnostic.
    importance = pd.DataFrame([r[4] for r in results]).mean(axis=0).sort_values(ascending=False)
    importance_table = importance.rename_axis("column").reset_index(name="importance_mean")
    importance_table.insert(0, "rank", np.arange(1, len(importance_table) + 1))
    importance_path = OUTPUTS_DIR / f"{name}_importance.csv"
    importance_table.to_csv(importance_path, index=False)
    print(f"wrote {importance_path}")

    if args.repeats is not None or args.max_folds is not None:
        print("smoke run: OOF contract not written (needs the full fold set)")
        return

    # OOF probability contract for the ensembling package.
    n_repeats = max(f.repeat for f in folds) + 1
    entries = [(r[0]["repeat"], r[1], r[2]) for r in results]
    oof_probs = aggregate_oof_probs(len(y), entries, n_repeats)
    test_probs = average_test_probs([r[3] for r in results])
    directory = save_contract(
        name,
        oof_probs,
        test_probs,
        n_train=len(y),
        n_test=len(row_ids),
        meta={
            "feature_set": "all",
            "n_input_columns": len(spec.input_columns),
            "preprocessing": (
                "none: numeric NaN native, nominal as native categoricals "
                "(pandas category dtype)" if model == "lightgbm"
                else "none: numeric NaN native, nominal as cat_features "
                f"(nominal NaN -> {CATBOOST_MISSING_LEVEL!r} string level)"
            ),
            "class_weight": args.class_weight,
            "params": {
                "n_estimators_cap": args.n_estimators,
                "learning_rate": args.learning_rate,
                "num_leaves": args.num_leaves if model == "lightgbm" else None,
                "depth": args.depth if model == "catboost" else None,
                "one_hot_max_size": args.one_hot_max_size if model == "catboost" else None,
                "early_stopping_rounds": args.early_stopping_rounds,
            },
            "internal_val_fraction": INTERNAL_VAL_FRACTION,
            "mean_best_iteration": float(df["best_iteration"].mean()),
            "n_repeats": n_repeats,
            "n_folds": len(folds),
            "seed": SEED,
        },
    )
    print(f"wrote OOF contract: {directory} (oof_probs {oof_probs.shape}, test_probs {test_probs.shape})")


if __name__ == "__main__":
    main()
