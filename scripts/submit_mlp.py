"""Train the MLP (softmax output) model and write a Kaggle submission CSV.

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/submit_mlp.py

The network is sklearn's ``MLPClassifier``: for a multi-class target its
output layer is a softmax over the 16 age bands (``out_activation_ ==
"softmax"`` after fit), so ``predict_proba`` returns class probabilities.

One MLP fit is single-threaded, so this script parallelises across the 15
frozen CV folds with ``n_jobs=-1`` (all cores) and keeps BLAS single-threaded
inside each worker to avoid oversubscription.
"""

from __future__ import annotations

import os

# One BLAS thread per worker: parallelism comes from the fold loop
# (n_jobs=-1 below), so multi-threaded BLAS would only oversubscribe cores.
# Must be set before numpy/sklearn are imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from daa.config import OUTPUTS_DIR
from daa.data import load_test, load_train
from daa.evaluation.submit import validate_submission, write_submission_from_result
from daa.experiment import run_experiment
from daa.splits import get_folds

SUBMISSION_PATH = OUTPUTS_DIR / "submission_mlp_selected.csv"


def main() -> None:
    X, y = load_train()
    X_test, row_ids = load_test()
    folds = get_folds(y)

    print(f"train: {X.shape[0]:,} rows x {X.shape[1]:,} columns")
    print(f"test:  {X_test.shape[0]:,} rows x {X_test.shape[1]:,} columns")
    print(f"folds: {len(folds)}")

    result = run_experiment(
        "mlp",
        name="MLP_softmax_selected",
        X=X,
        y=y,
        folds=folds,
        feature_set="selected",
        fit_full=True,
        n_jobs=-1,
    )

    classifier = result.estimator.named_steps["clf"]
    print(
        f"output activation: {classifier.out_activation_} "
        f"over {len(classifier.classes_)} classes"
    )
    assert classifier.out_activation_ == "softmax", "multi-class MLP must use softmax"

    print(f"macro F1: {result.metrics['macro_f1_mean']:.4f} +/- {result.metrics['macro_f1_std']:.4f}")
    print(f"QWK:      {result.metrics['qwk_mean']:.4f}")

    path = write_submission_from_result(result, X_test, row_ids, SUBMISSION_PATH)
    print(f"wrote {path}")

    submission = validate_submission(path, row_ids)
    print(f"validated: {len(submission)} rows, columns {tuple(submission.columns)}")
    print(submission["AGE_RANGE"].value_counts().sort_index())


if __name__ == "__main__":
    main()
