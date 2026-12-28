"""Ordinal decision rules on the existing OOF probabilities — zero retraining.

Four ways of turning the sklearn MLP's out-of-fold probabilities into a
predicted age band, compared on a held-out repeat:

  1. ``argmax`` — the standard rule;
  2. per-class probability ``multipliers`` tuned for macro F1 (reference);
  3. ``expected_value+rounding`` — E = sum_k k*p_k rounded at midpoints,
     the plain "regression + rounding" rule (expected to shrink towards
     the centre and hurt narrow bands);
  4. ``expected_value+thresholds`` — E cut by 15 thresholds tuned for
     macro F1; an ordinal rule where predicted bands are contiguous
     intervals of E, so narrow bands such as 18-19 can be widened cleanly.

Protocol: everything is tuned on OOF repeats 0-1 and evaluated once on
repeat 2, which is never used for tuning. Writes two small CSVs to
outputs/ with the scores and the learned cut points.

Usage (from this worktree):
    /home/isaias/mestrado/daa/source/.venv/bin/python scripts/oof_ordinal_thresholds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src layout is importable when running as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from daa.config import OUTPUTS_DIR
from daa.evaluation.metrics import macro_f1

RUN = OUTPUTS_DIR / "runs" / "20261228T184725628913_mlp-softmax-selected"
N_CLASSES = 16
MULTIPLIER_GRID = np.array([0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2, 2.8, 3.5])


def predict_with_thresholds(scores: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Band = number of cut points strictly below the score (0..15)."""
    return (scores[:, None] > cuts[None, :]).sum(axis=1)


def tune_multipliers(P: np.ndarray, y: np.ndarray, passes: int = 3) -> np.ndarray:
    """Coordinate ascent on per-class probability multipliers."""
    multipliers = np.ones(N_CLASSES)
    for _ in range(passes):
        for c in range(N_CLASSES):
            best_v, best_s = multipliers[c], -1.0
            for v in MULTIPLIER_GRID:
                m_try = multipliers.copy()
                m_try[c] = v
                s = macro_f1(y, (P * m_try).argmax(axis=1))
                if s > best_s:
                    best_s, best_v = s, v
            multipliers[c] = best_v
    return multipliers


def tune_thresholds(scores: np.ndarray, y: np.ndarray, passes: int = 4, grid_size: int = 25) -> np.ndarray:
    """Coordinate ascent on the 15 ordered cut points of the expected value."""
    cuts = np.arange(1, N_CLASSES) - 0.5  # midpoints == plain rounding
    best = macro_f1(y, predict_with_thresholds(scores, cuts))
    for _ in range(passes):
        for j in range(N_CLASSES - 1):
            lo = cuts[j - 1] if j > 0 else scores.min() - 1.0
            hi = cuts[j + 1] if j < N_CLASSES - 2 else scores.max() + 1.0
            best_v, best_s = cuts[j], best
            for v in np.linspace(lo + 1e-6, hi - 1e-6, grid_size):
                c_try = cuts.copy()
                c_try[j] = v
                s = macro_f1(y, predict_with_thresholds(scores, c_try))
                if s > best_s:
                    best_s, best_v = s, v
            cuts[j] = best_v
            best = best_s
    return cuts


def main() -> None:
    oof = pd.read_csv(RUN / "oof_predictions.csv")
    pcols = [f"proba_{c}" for c in range(N_CLASSES)]
    cal = oof[oof["repeat"] < 2]
    evl = oof[oof["repeat"] == 2]
    y_cal, P_cal = cal["y_true"].to_numpy(), cal[pcols].to_numpy()
    y_evl, P_evl = evl["y_true"].to_numpy(), evl[pcols].to_numpy()
    s_cal = P_cal @ np.arange(N_CLASSES)
    s_evl = P_evl @ np.arange(N_CLASSES)
    print(f"calibration: {len(cal)} rows (repeats 0-1) | held-out evaluation: {len(evl)} rows (repeat 2)")

    multipliers = tune_multipliers(P_cal, y_cal)
    cuts = tune_thresholds(s_cal, y_cal)
    print("learned multipliers:", np.round(multipliers, 2))

    rules = {
        "argmax": (P_cal.argmax(axis=1), P_evl.argmax(axis=1)),
        "multipliers": ((P_cal * multipliers).argmax(axis=1), (P_evl * multipliers).argmax(axis=1)),
        "expected_value+rounding": (
            np.clip(np.rint(s_cal), 0, N_CLASSES - 1).astype(int),
            np.clip(np.rint(s_evl), 0, N_CLASSES - 1).astype(int),
        ),
        "expected_value+thresholds": (
            predict_with_thresholds(s_cal, cuts),
            predict_with_thresholds(s_evl, cuts),
        ),
    }
    rows = [
        {
            "rule": name,
            "cal_macro_f1": macro_f1(y_cal, pred_cal),
            "eval_macro_f1": macro_f1(y_evl, pred_evl),
        }
        for name, (pred_cal, pred_evl) in rules.items()
    ]
    scores = pd.DataFrame(rows)
    print()
    print(scores.to_string(index=False))

    midpoints = np.arange(1, N_CLASSES) - 0.5
    cuts_df = pd.DataFrame(
        {
            "boundary": np.arange(N_CLASSES - 1),
            "midpoint": midpoints,
            "learned": cuts,
        }
    )
    print("\nlearned cut points vs midpoints (boundary j separates band j from j+1):")
    print(cuts_df.to_string(index=False))
    print("\nband widths (midpoint width is always 1.0):")
    for k in range(1, N_CLASSES - 1):
        print(f"  band {k:2d}: learned width {cuts[k] - cuts[k - 1]:.3f}")

    scores_path = OUTPUTS_DIR / "oof_ordinal_rule_scores.csv"
    cuts_path = OUTPUTS_DIR / "oof_ordinal_cuts.csv"
    scores.to_csv(scores_path, index=False)
    cuts_df.to_csv(cuts_path, index=False)
    print(f"\nwrote {scores_path}\nwrote {cuts_path}")


if __name__ == "__main__":
    main()
