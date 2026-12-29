"""Honest row-wise CV evaluation of ensembles and post-processing rules.

The aggregated OOF matrix has exactly one row per training sample (repeats
already averaged), so validation splits ROWS, never repeats: weights,
meta-model, ordinal thresholds and class multipliers are fitted on 80% of the
rows and macro F1 is scored on the remaining 20%, which are never seen during
fitting.  Multipliers are opt-in so historical callers keep their old table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..config import SEED
from ..evaluation.metrics import macro_f1
from .multipliers import fit_multipliers, predict_with_multipliers
from .ordinal import expected_value, predict_with_thresholds, tune_thresholds
from .stacking import StackingMetaModel
from .voting import soft_voting, tune_voting_weights


def _argmax_f1(probs: np.ndarray, y: np.ndarray) -> float:
    return macro_f1(y, np.asarray(probs).argmax(axis=1))


def _ordinal_f1(probs: np.ndarray, y: np.ndarray, cuts: np.ndarray) -> float:
    return macro_f1(y, predict_with_thresholds(expected_value(probs), cuts))


def _multipliers_f1(probs: np.ndarray, y: np.ndarray, multipliers: np.ndarray) -> float:
    return macro_f1(y, predict_with_multipliers(probs, multipliers))


def honest_row_cv(
    model_probs: dict[str, np.ndarray],
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
    threshold_passes: int = 3,
    threshold_grid: int = 15,
    weight_passes: int = 3,
    weight_grid: int = 11,
    include_multipliers: bool = False,
    multiplier_passes: int = 4,
    multiplier_grid: int = 9,
    multiplier_log_bound: float = 2.0,
    multiplier_regularization: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare individual models, soft voting and stacking with honest row CV.

    ``model_probs`` maps model name -> aggregated OOF probability matrix
    (one row per training sample, original row order). Returns
    ``(table, raw)``: ``table`` has one row per configuration with the mean
    and std of macro F1 over the row folds; ``raw`` has the per-fold scores.

    Configurations: each model alone (argmax and +ordinal thresholds),
    soft voting (argmax and +thresholds) and stacking (argmax and
    +thresholds).  When ``include_multipliers=True``, each of those probability
    matrices also gets a ``+multipliers`` row.  Everything fitted (weights,
    meta-model, thresholds and multipliers) is fitted on the training rows of
    each split only; multiplier hyperparameters are exposed so the same
    regularized search is used for every configuration.
    """
    names = list(model_probs)
    probs_list = [np.asarray(model_probs[n], dtype=np.float64) for n in names]
    y = np.asarray(y)
    if any(p.shape[0] != len(y) for p in probs_list):
        raise ValueError("every model matrix must have one row per label")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    records: list[dict] = []
    for fold_no, (train_idx, eval_idx) in enumerate(splitter.split(probs_list[0], y)):
        y_tr, y_ev = y[train_idx], y[eval_idx]
        train_list = [p[train_idx] for p in probs_list]
        eval_list = [p[eval_idx] for p in probs_list]

        def tune(probs, labels=y_tr):
            return tune_thresholds(
                expected_value(probs), labels, passes=threshold_passes, grid_size=threshold_grid
            )

        def tune_multiplier(probs, labels=y_tr):
            return fit_multipliers(
                probs,
                labels,
                passes=multiplier_passes,
                grid_size=multiplier_grid,
                log_bound=multiplier_log_bound,
                regularization=multiplier_regularization,
            )

        # Individual models: argmax needs no fitting; thresholds tune on train rows.
        for name, p_tr, p_ev in zip(names, train_list, eval_list):
            records.append({"config": f"{name} (argmax)", "fold": fold_no, "macro_f1": _argmax_f1(p_ev, y_ev)})
            records.append({"config": f"{name} +ordinal", "fold": fold_no, "macro_f1": _ordinal_f1(p_ev, y_ev, tune(p_tr))})
            if include_multipliers:
                records.append({
                    "config": f"{name} +multipliers",
                    "fold": fold_no,
                    "macro_f1": _multipliers_f1(p_ev, y_ev, tune_multiplier(p_tr)),
                })

        # Soft voting: weights tuned on train rows, then applied to eval rows.
        weights = tune_voting_weights(train_list, y_tr, passes=weight_passes, grid_size=weight_grid)
        vote_tr = soft_voting(train_list, weights)
        vote_ev = soft_voting(eval_list, weights)
        records.append({"config": "soft_voting (argmax)", "fold": fold_no, "macro_f1": _argmax_f1(vote_ev, y_ev)})
        records.append({"config": "soft_voting +ordinal", "fold": fold_no, "macro_f1": _ordinal_f1(vote_ev, y_ev, tune(vote_tr))})
        if include_multipliers:
            records.append({
                "config": "soft_voting +multipliers",
                "fold": fold_no,
                "macro_f1": _multipliers_f1(vote_ev, y_ev, tune_multiplier(vote_tr)),
            })

        # Stacking: meta-model fitted on train rows only.
        meta = StackingMetaModel(names, seed=seed).fit(train_list, y_tr)
        stack_tr = meta.predict_proba(train_list)
        stack_ev = meta.predict_proba(eval_list)
        records.append({"config": "stacking (argmax)", "fold": fold_no, "macro_f1": _argmax_f1(stack_ev, y_ev)})
        records.append({"config": "stacking +ordinal", "fold": fold_no, "macro_f1": _ordinal_f1(stack_ev, y_ev, tune(stack_tr))})
        if include_multipliers:
            records.append({
                "config": "stacking +multipliers",
                "fold": fold_no,
                "macro_f1": _multipliers_f1(stack_ev, y_ev, tune_multiplier(stack_tr)),
            })

    raw = pd.DataFrame(records)
    table = (
        raw.groupby("config")["macro_f1"]
        .agg(mean="mean", std="std", folds="count")
        .reset_index()
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )
    table["std"] = table["std"].fillna(0.0)
    return table, raw
