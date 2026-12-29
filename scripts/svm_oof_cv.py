"""Frozen-fold CV for the RBF SVM with calibrated probabilities + OOF contract.

Hyperparameters are the selected ones from notebooks/13_SVM.ipynb
(C=100, gamma=0.001, class_weight="balanced"). Probabilities are calibrated
with ``CalibratedClassifierCV(SVC, method="sigmoid", cv=5, ensemble=False)``:
sklearn 1.9 deprecated ``SVC(probability=True)`` (removal in 1.11) and
recommends exactly this replacement, which is what the OOF contract
requires. Probability columns are aligned to the full 0..15 label set via
``classes_``.

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/svm_oof_cv.py

Writes ``outputs/svm_cv.csv`` (per-fold scores) and the contract
``outputs/oof/svm/{oof_probs.npy,test_probs.npy,meta.json}`` (full runs only).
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from daa.config import OUTPUTS_DIR, SEED
from daa.data import explicit_spec, infer_column_spec, load_test, load_train
from daa.ensemble.contract import (
    N_CLASSES,
    aggregate_oof_probs,
    average_test_probs,
    save_contract,
)
from daa.evaluation.metrics import macro_f1
from daa.features.preprocess import build_preprocessor
from daa.features.selection import resolve_feature_set, subset_spec
from daa.splits import Fold, get_folds


def full_probs(clf, X: np.ndarray) -> np.ndarray:
    """``predict_proba`` aligned to the full 0..15 label set via ``classes_``."""
    raw = clf.predict_proba(X)
    out = np.zeros((raw.shape[0], N_CLASSES))
    out[:, clf.classes_.astype(int)] = raw
    return out


def run_fold(X: pd.DataFrame, y: pd.Series, spec, fold: Fold, X_test: pd.DataFrame, params: dict):
    """Fit the SVM on one frozen fold; return scores + OOF/test probabilities."""
    preprocessor = build_preprocessor(spec, variant="impute")
    X_train = np.asarray(preprocessor.fit_transform(X.iloc[fold.train_idx]), dtype=np.float64)
    X_val = np.asarray(preprocessor.transform(X.iloc[fold.val_idx]), dtype=np.float64)
    X_test_fold = np.asarray(preprocessor.transform(X_test), dtype=np.float64)
    y_train = y.iloc[fold.train_idx].to_numpy(dtype=np.int64)
    y_val = y.iloc[fold.val_idx].to_numpy(dtype=np.int64)

    base = SVC(**params)
    clf = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5, ensemble=False)
    clf.fit(X_train, y_train)
    val_probs = full_probs(clf, X_val)
    test_probs = full_probs(clf, X_test_fold)
    row = {
        "repeat": fold.repeat,
        "fold": fold.fold,
        "val_macro_f1": macro_f1(y_val, val_probs.argmax(axis=1)),
    }
    return row, fold.val_idx, val_probs, test_probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--C", type=float, default=100.0)
    parser.add_argument("--gamma", type=float, default=0.001)
    parser.add_argument("--cache-size", type=float, default=400.0, help="kernel cache MB per worker")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--max-folds", type=int, default=None, help="cap folds (smoke tests)")
    args = parser.parse_args()

    X, y = load_train()
    X_test, row_ids = load_test()
    spec = explicit_spec(infer_column_spec(X))
    columns = list(resolve_feature_set("selected", spec, target=y))
    spec = subset_spec(spec, columns)
    folds = get_folds(y)
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    params = {
        "C": args.C,
        "gamma": args.gamma,
        "class_weight": "balanced",
        "cache_size": args.cache_size,
        "random_state": SEED,
    }
    print(
        f"running {len(folds)} folds with SVC(C={args.C}, gamma={args.gamma}) "
        "+ CalibratedClassifierCV(sigmoid, cv=5, ensemble=False)",
        flush=True,
    )
    results = Parallel(n_jobs=args.n_jobs)(
        delayed(run_fold)(X, y, spec, fold, X_test, params) for fold in folds
    )
    df = pd.DataFrame([r[0] for r in results]).sort_values(["repeat", "fold"])
    out = OUTPUTS_DIR / "svm_cv.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(
        f"\nmacro F1 over {len(df)} folds: {df['val_macro_f1'].mean():.4f} "
        f"+/- {df['val_macro_f1'].std(ddof=0):.4f} | wrote {out}"
    )

    if args.max_folds is not None:
        print("smoke run: OOF contract not written (needs the full fold set)")
        return

    n_repeats = max(f.repeat for f in folds) + 1
    entries = [(r[0]["repeat"], r[1], r[2]) for r in results]
    oof_probs = aggregate_oof_probs(len(y), entries, n_repeats)
    test_probs = average_test_probs([r[3] for r in results])
    directory = save_contract(
        "svm",
        oof_probs,
        test_probs,
        n_train=len(y),
        n_test=len(row_ids),
        meta={
            "feature_set": "selected",
            "params": {k: v for k, v in params.items()},
            "calibration": "CalibratedClassifierCV(method='sigmoid', cv=5, ensemble=False)",
            "n_repeats": n_repeats,
            "n_folds": len(folds),
            "seed": SEED,
        },
    )
    print(f"wrote OOF contract: {directory} (oof_probs {oof_probs.shape}, test_probs {test_probs.shape})")


if __name__ == "__main__":
    main()
