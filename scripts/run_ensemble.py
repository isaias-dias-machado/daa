"""Honest comparison of individual models, soft voting and stacking + ordinal.

Loads the OOF contracts of the chosen models, evaluates everything with
row-wise CV on the aggregated OOF matrix (80/20 splits over ROWS, never
repeats), prints the comparative table, then fits the final ensemble
artifacts on ALL rows and applies them to the test probabilities.

Usage (from this worktree; ``data/`` and ``.venv/`` live in the main checkout):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/run_ensemble.py --models torch_mlp svm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from daa.config import OUTPUTS_DIR, SEED
from daa.data import load_train
from daa.ensemble import (
    StackingMetaModel,
    apply_ordinal,
    fit_ordinal,
    honest_row_cv,
    load_contract,
    soft_voting,
    tune_voting_weights,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["torch_mlp", "svm"])
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    _, y = load_train()
    y = y.to_numpy()
    model_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    for name in args.models:
        oof, test, meta = load_contract(name)
        if oof.shape[0] != len(y):
            raise ValueError(f"{name}: contract has {oof.shape[0]} rows but y has {len(y)}")
        model_probs[name] = oof
        test_probs[name] = test
        print(f"loaded contract {name}: oof {oof.shape}, test {test.shape} (git {meta.get('git_sha')})")

    table, raw = honest_row_cv(model_probs, y, n_splits=args.n_splits)
    print("\n=== honest row-CV macro F1 (fit on 80% of rows, scored on the other 20%) ===")
    print(table.to_string(index=False))
    table_path = OUTPUTS_DIR / "ensemble_honest_cv.csv"
    table.to_csv(table_path, index=False)
    raw.to_csv(OUTPUTS_DIR / "ensemble_honest_cv_per_fold.csv", index=False)
    print(f"wrote {table_path}")

    # Final artifacts: fit on ALL OOF rows, apply to the test probabilities.
    names = list(model_probs)
    probs_list = [model_probs[n] for n in names]
    test_list = [test_probs[n] for n in names]
    weights = tune_voting_weights(probs_list, y)
    vote_test = soft_voting(test_list, weights)
    meta_model = StackingMetaModel(names, seed=SEED).fit(probs_list, y)
    stack_test = meta_model.predict_proba(test_list)
    vote_cuts = fit_ordinal(soft_voting(probs_list, weights), y)
    stack_cuts = fit_ordinal(meta_model.predict_proba(probs_list), y)

    ensemble_dir = OUTPUTS_DIR / "oof" / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    np.save(ensemble_dir / "soft_voting_test_probs.npy", vote_test)
    np.save(ensemble_dir / "stacking_test_probs.npy", stack_test)
    artifacts = {
        "models": names,
        "voting_weights": dict(zip(names, weights.tolist())),
        "voting_cuts": vote_cuts.tolist(),
        "stacking_cuts": stack_cuts.tolist(),
    }
    (ensemble_dir / "final_artifacts.json").write_text(json.dumps(artifacts, indent=2))

    print(f"\nvoting weights: {artifacts['voting_weights']}")
    for label, probs, cuts in [("soft_voting", vote_test, vote_cuts), ("stacking", stack_test, stack_cuts)]:
        for rule, pred in [("argmax", probs.argmax(axis=1)), ("ordinal", apply_ordinal(probs, cuts))]:
            counts = pd.Series(pred).value_counts().sort_index()
            print(f"{label} + {rule:8s} test predictions per band: {counts.to_dict()}")
    print(f"wrote {ensemble_dir}")


if __name__ == "__main__":
    main()
