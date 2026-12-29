"""Train the final SVM model and write a Kaggle submission CSV.

Usage:
    .venv/bin/python scripts/submit_svm.py

The hyperparameters are the ones selected in notebooks/13_SVM.ipynb:
C=100, gamma=0.001, class_weight="balanced", on the "selected" feature set.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from daa.config import OUTPUTS_DIR
from daa.data import load_test, load_train
from daa.evaluation.submit import validate_submission, write_submission_from_result
from daa.experiment import run_experiment
from daa.splits import get_folds

SUBMISSION_PATH = OUTPUTS_DIR / "submission_svm_selected.csv"


def main() -> None:
    X, y = load_train()
    X_test, row_ids = load_test()
    folds = get_folds(y)

    print(f"train: {X.shape[0]:,} rows x {X.shape[1]:,} columns")
    print(f"test:  {X_test.shape[0]:,} rows x {X_test.shape[1]:,} columns")
    print(f"folds: {len(folds)}")

    result = run_experiment(
        "svm",
        {"C": 100, "gamma": 0.001, "class_weight": "balanced", "cache_size": 1000},
        name="SVM_final",
        X=X,
        y=y,
        folds=folds,
        feature_set="selected",
        fit_full=True,
    )

    print(f"macro F1: {result.metrics['macro_f1_mean']:.4f} +/- {result.metrics['macro_f1_std']:.4f}")
    print(f"QWK:      {result.metrics['qwk_mean']:.4f}")

    path = write_submission_from_result(result, X_test, row_ids, SUBMISSION_PATH)
    print(f"wrote {path}")

    submission = validate_submission(path, row_ids)
    print(f"validated: {len(submission)} rows, columns {tuple(submission.columns)}")
    print(submission["AGE_RANGE"].value_counts().sort_index())


if __name__ == "__main__":
    main()
