"""Honest 15-fold CV for the PyTorch MLP, comparable to the sklearn runs.

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/torch_mlp_cv.py --class-weight balanced

Protocol (mirrors the sklearn MLP run so the numbers are comparable):
  * the frozen folds come from ``daa.splits.get_folds``;
  * inside each fold, a stratified internal split of the TRAIN rows (12%)
    drives early stopping — the frozen validation rows are scored exactly
    once, at the end, with the restored best weights (no model selection
    on the validation fold);
  * folds run in parallel with joblib, one torch thread per worker.

Writes ``outputs/torch_mlp_cv_<weight>.csv`` with one row per fold and the
OOF probability contract (``outputs/oof/<model>/oof_probs.npy`` +
``test_probs.npy`` + ``meta.json``) consumed by the ensembling package.
The contract is only written on full runs (no --repeats/--max-folds).
"""

from __future__ import annotations

import argparse
import os

# One BLAS thread per worker: parallelism comes from the fold loop.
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
from daa.ensemble.contract import aggregate_oof_probs, average_test_probs, save_contract
from daa.evaluation.metrics import macro_f1
from daa.features.preprocess import build_preprocessor
from daa.features.selection import resolve_feature_set, subset_spec
from daa.models.torch_mlp import predict_proba, train_torch_mlp
from daa.splits import Fold, get_folds

INTERNAL_VAL_FRACTION = 0.12


def run_fold(X: pd.DataFrame, y: pd.Series, spec, fold: Fold, class_weight: str | None, X_test: pd.DataFrame):
    """Train on one frozen fold; score validation rows once + predict test.

    Returns ``(row, val_idx, val_probs, test_probs)``: ``row`` holds the
    scalar per-fold scores, the matrices feed the OOF probability contract.
    """
    preprocessor = build_preprocessor(spec, variant="impute")
    X_train = np.asarray(preprocessor.fit_transform(X.iloc[fold.train_idx]), dtype=np.float32)
    X_val = np.asarray(preprocessor.transform(X.iloc[fold.val_idx]), dtype=np.float32)
    X_test_fold = np.asarray(preprocessor.transform(X_test), dtype=np.float32)
    y_train = y.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = y.iloc[fold.val_idx].to_numpy(dtype=np.int64)

    # Internal early-stopping split carved from the TRAIN rows only.
    idx_sub, idx_ival = train_test_split(
        np.arange(len(y_train)),
        test_size=INTERNAL_VAL_FRACTION,
        random_state=SEED,
        stratify=y_train,
    )
    net, history, best_epoch = train_torch_mlp(
        X_train[idx_sub],
        y_train[idx_sub],
        X_train[idx_ival],
        y_train[idx_ival],
        class_weight=class_weight,
        epochs=200,
        patience=20,
        seed=SEED,
        num_threads=1,
    )
    val_probs = predict_proba(net, X_val)
    test_probs = predict_proba(net, X_test_fold)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
        "best_epoch": best_epoch,
        "epochs_run": len(history.val_f1),
    }
    return row, fold.val_idx, val_probs, test_probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--repeats", type=int, default=None, help="only folds with repeat < N (smoke tests)")
    parser.add_argument("--max-folds", type=int, default=None, help="cap the number of folds (smoke tests)")
    args = parser.parse_args()
    class_weight = None if args.class_weight == "none" else args.class_weight

    X, y = load_train()
    X_test, row_ids = load_test()
    spec = explicit_spec(infer_column_spec(X))
    columns = list(resolve_feature_set("selected", spec, target=y))
    spec = subset_spec(spec, columns)
    folds = get_folds(y)
    if args.repeats is not None:
        folds = [f for f in folds if f.repeat < args.repeats]
    if args.max_folds is not None:
        folds = folds[: args.max_folds]
    print(f"running {len(folds)} folds with class_weight={args.class_weight}", flush=True)

    results = Parallel(n_jobs=-1)(
        delayed(run_fold)(X, y, spec, fold, class_weight, X_test) for fold in folds
    )
    df = pd.DataFrame([r[0] for r in results]).sort_values(["repeat", "fold"])
    out = OUTPUTS_DIR / f"torch_mlp_cv_{args.class_weight}.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(
        f"\nmacro F1 over {len(df)} folds: {df['val_macro_f1'].mean():.4f} "
        f"+/- {df['val_macro_f1'].std(ddof=0):.4f}"
    )
    print(f"mean epochs run: {df['epochs_run'].mean():.1f} | wrote {out}")

    if args.repeats is not None or args.max_folds is not None:
        print("smoke run: OOF contract not written (needs the full fold set)")
        return

    # OOF probability contract for the ensembling package.
    n_repeats = max(f.repeat for f in folds) + 1
    entries = [(r[0]["repeat"], r[1], r[2]) for r in results]
    oof_probs = aggregate_oof_probs(len(y), entries, n_repeats)
    test_probs = average_test_probs([r[3] for r in results])
    model_name = "torch_mlp" if class_weight is None else f"torch_mlp_{args.class_weight}"
    directory = save_contract(
        model_name,
        oof_probs,
        test_probs,
        n_train=len(y),
        n_test=len(row_ids),
        meta={
            "feature_set": "selected",
            "class_weight": args.class_weight,
            "n_repeats": n_repeats,
            "n_folds": len(folds),
            "internal_val_fraction": INTERNAL_VAL_FRACTION,
            "seed": SEED,
        },
    )
    print(f"wrote OOF contract: {directory} (oof_probs {oof_probs.shape}, test_probs {test_probs.shape})")


if __name__ == "__main__":
    main()
