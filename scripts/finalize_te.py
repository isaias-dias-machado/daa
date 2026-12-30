"""Finalize the TE model phase using existing OOF contracts only.

The script evaluates TE-4/TE-5 and the two historical references with five
shared stratified row folds.  Combiners and post-processors are fitted on the
80% training rows and scored on the untouched 20%; base models are never
retrained.  It then fits the selected TE configuration on all aggregated OOF
rows, writes a manual Kaggle submission, and creates report diagnostics.

The selection pool is deliberately the two requested TE cores.  Champion and
Stack6 are comparators, not silent substitutes.  The one-standard-error rule
selects a stable member of the TE shortlist; L2=0.001 is not evaluated for
selection.  Winner selection on the same row-CV table remains exploratory,
not a nested generalization estimate.

No Kaggle upload is performed.  Existing files are never overwritten: all
new artifacts are staged and published only after validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import overnight_te_evaluation as evaluation
import pandas as pd
import run_overnight_te as overnight
from joblib import Parallel, delayed

from daa.config import SEED, TEST_PATH, TRAIN_PATH
from daa.data import TARGET
from daa.ensemble.meta_models import OrdinalStackingMetaModel, per_band_diagnostics
from daa.ensemble.voting import soft_voting, tune_voting_weights
from daa.evaluation.metrics import macro_f1

N_CLASSES = 16
N_ROW_FOLDS = 5
TE5_MODELS = [
    "lgbm_te_tuned_ordinal",
    "catboost_te_ordinal",
    "lgbm_te_extratrees_ordinal",
    "xgb_te_tuned_ordinal",
    "torch_mlp_fe_ordinal",
]
TE4_MODELS = [
    "lgbm_te_tuned_ordinal",
    "catboost_te_ordinal",
    "xgb_te_tuned_ordinal",
    "torch_mlp_fe_ordinal",
]
SUBSETS = {
    "champion_old": list(evaluation.CHAMPION_MODELS),
    "stack6_old": list(evaluation.STACK6_MODELS),
    "te5_clean": TE5_MODELS,
    "te4_clean": TE4_MODELS,
}
TE_SUBSETS = ("te5_clean", "te4_clean")
NEW_TE_MODELS = (
    "lgbm_te_tuned_ordinal",
    "catboost_te_ordinal",
    "lgbm_te_extratrees_ordinal",
    "xgb_te_tuned_ordinal",
)
RULES = (
    "argmax",
    evaluation.multiplier_rule(0.01),
    evaluation.multiplier_rule(0.005),
    "+prior_matching",
)
SENTINELS = {
    "Sem resposta",
    "Não aplicável",
    "Não aplicável (nunca tentou ou não precisa de o fazer)",
    "NR",
}
MODULE_55PLUS_COLUMNS = (
    *(f"HA1{letter}" for letter in "ABCDEFG"),
    *(f"PC1{letter}" for letter in "ABCDE"),
    "IN15",
)
STUDENT_LABEL = "Aluno, estudante, ou em estágio curricular"
RETIRED_LABEL = "Reformado, com reforma antecipada ou cessou a atividade"
SMALL_BANDS = {0, 1, 4, 13}


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas values and non-finite floats to strict JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is pd.NA:
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_files_under(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory.parent)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def number(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def load_required_contracts(outputs: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Read only the contracts needed by the four comparison subsets."""
    names = list(dict.fromkeys(name for models in SUBSETS.values() for name in models))
    matrices: dict[str, np.ndarray] = {}
    test_matrices: dict[str, np.ndarray] = {}
    metadata: dict[str, dict] = {}
    for name in names:
        directory = outputs / "oof" / name
        oof, test, meta = overnight.read_contract_directory(
            directory, full=name in NEW_TE_MODELS
        )
        if meta.get("n_repeats") != 3 or meta.get("n_folds") != 15:
            raise ValueError(f"{name}: expected a homogeneous 3 x 5 contract")
        if oof.shape != (10962, N_CLASSES) or test.shape != (3655, N_CLASSES):
            raise ValueError(f"{name}: unexpected contract shapes {oof.shape}, {test.shape}")
        matrices[name] = oof
        test_matrices[name] = test
        metadata[name] = meta
    return matrices, test_matrices, metadata


def fit_combiner(
    combiner: str,
    train_list: list[np.ndarray],
    eval_list: list[np.ndarray],
    train_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit one combiner on train rows and return train/eval probabilities."""
    if combiner == evaluation.ORDINAL_COMBINER:
        model = OrdinalStackingMetaModel(
            window=False, logit=True, C=0.1, max_iter=1000, seed=SEED
        ).fit(train_list, train_labels)
        details = {
            "C": 0.1,
            "window": False,
            "logit": True,
            "clip": 1e-6,
            "n_iter": model.n_iter_,
            "feature_counts": model.feature_counts_,
        }
        return model.predict_proba(train_list), model.predict_proba(eval_list), details
    if combiner == evaluation.SOFT_VOTING_COMBINER:
        weights = tune_voting_weights(train_list, train_labels, passes=3, grid_size=11)
        details = {"weights": weights.tolist(), "passes": 3, "grid_size": 11}
        return soft_voting(train_list, weights), soft_voting(eval_list, weights), details
    raise ValueError(f"unknown combiner: {combiner}")


def adjusted_probabilities(
    probs: np.ndarray, rule: str, details: dict[str, Any]
) -> np.ndarray:
    """Return the decision-scale distribution for confidence diagnostics.

    Multipliers are decision weights, not a recalibration.  The raw combined
    probability is therefore retained separately in every output.  This
    adjusted matrix is normalized only to make the second confidence column
    interpretable; the requested high-confidence filter uses the raw column.
    """
    if rule == "argmax":
        return np.asarray(probs, dtype=np.float64)
    multipliers = details.get("multipliers")
    if multipliers is None:
        return np.asarray(probs, dtype=np.float64)
    weighted = np.asarray(probs, dtype=np.float64) * np.asarray(multipliers, dtype=np.float64)[None, :]
    totals = weighted.sum(axis=1, keepdims=True)
    if (totals <= 0).any() or not np.isfinite(totals).all():
        raise ValueError("invalid adjusted probability mass")
    return weighted / totals


def evaluate_fold_task(
    subset: str,
    names: list[str],
    matrices: list[np.ndarray],
    labels: np.ndarray,
    combiner: str,
    fold: int,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> tuple[Any, ...]:
    """Fit all requested rules on one outer-training fold."""
    train_list = [matrix[train_idx] for matrix in matrices]
    eval_list = [matrix[eval_idx] for matrix in matrices]
    train_labels = labels[train_idx]
    train_probs, eval_probs, combiner_details = fit_combiner(
        combiner, train_list, eval_list, train_labels
    )
    fitted_rules = evaluation.fit_rules(
        train_probs, eval_probs, train_labels, RULES
    )
    records = []
    predictions: dict[str, np.ndarray] = {}
    raw_confidence: dict[str, np.ndarray] = {}
    adjusted_confidence: dict[str, np.ndarray] = {}
    for rule, values in fitted_rules.items():
        config_id = f"{subset}:{combiner}:{rule}"
        train_pred = np.asarray(values["train"], dtype=np.int16)
        eval_pred = np.asarray(values["eval"], dtype=np.int16)
        postprocessing = values["details"]
        details = {"combiner": combiner_details, "postprocessing": postprocessing}
        regularization = (
            postprocessing.get("regularization")
            if rule.startswith("+multipliers")
            else np.nan
        )
        records.append(
            {
                "section": "ensemble",
                "config_id": config_id,
                "model": "",
                "subset": subset,
                "models": ";".join(names),
                "combiner": combiner,
                "rule": rule,
                "regularization": regularization,
                "fold": fold,
                "train_macro_f1": macro_f1(train_labels, train_pred),
                "eval_macro_f1": macro_f1(labels[eval_idx], eval_pred),
                "details_json": json.dumps(details, default=str),
            }
        )
        predictions[config_id] = eval_pred
        row_positions = np.arange(len(eval_idx))
        raw_confidence[config_id] = eval_probs[row_positions, eval_pred]
        adjusted = adjusted_probabilities(eval_probs, rule, postprocessing)
        adjusted_confidence[config_id] = adjusted[row_positions, eval_pred]
    return (
        subset,
        combiner,
        fold,
        eval_idx,
        records,
        predictions,
        raw_confidence,
        adjusted_confidence,
        eval_probs,
    )


def collect_evaluation(
    results: list[tuple[Any, ...]], n_rows: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]:
    """Collect fold records, honest predictions, confidences and probabilities."""
    records: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    raw_confidence: dict[str, np.ndarray] = {}
    adjusted_confidence: dict[str, np.ndarray] = {}
    fold_store: dict[str, np.ndarray] = {}
    probability_store: dict[tuple[str, str], np.ndarray] = {}
    for (
        subset,
        combiner,
        fold,
        eval_idx,
        fold_records,
        fold_predictions,
        fold_raw_confidence,
        fold_adjusted_confidence,
        eval_probs,
    ) in results:
        records.extend(fold_records)
        probability_key = (subset, combiner)
        if probability_key not in probability_store:
            probability_store[probability_key] = np.full(
                (n_rows, N_CLASSES), np.nan, dtype=np.float64
            )
        probability_store[probability_key][eval_idx] = eval_probs
        for config_id, values in fold_predictions.items():
            if config_id not in predictions:
                predictions[config_id] = np.full(n_rows, -1, dtype=np.int16)
                raw_confidence[config_id] = np.full(n_rows, np.nan, dtype=np.float64)
                adjusted_confidence[config_id] = np.full(n_rows, np.nan, dtype=np.float64)
                fold_store[config_id] = np.full(n_rows, -1, dtype=np.int16)
            predictions[config_id][eval_idx] = values
            raw_confidence[config_id][eval_idx] = fold_raw_confidence[config_id]
            adjusted_confidence[config_id][eval_idx] = fold_adjusted_confidence[config_id]
            fold_store[config_id][eval_idx] = fold
    for config_id, values in predictions.items():
        if (values < 0).any() or (fold_store[config_id] < 0).any():
            raise RuntimeError(f"incomplete honest predictions: {config_id}")
        if not np.isfinite(raw_confidence[config_id]).all():
            raise RuntimeError(f"incomplete raw confidence: {config_id}")
        if not np.isfinite(adjusted_confidence[config_id]).all():
            raise RuntimeError(f"incomplete adjusted confidence: {config_id}")
    for key, values in probability_store.items():
        if not np.isfinite(values).all() or not np.allclose(values.sum(axis=1), 1.0):
            raise RuntimeError(f"incomplete or invalid honest probabilities: {key}")
    return (
        pd.DataFrame(records),
        predictions,
        raw_confidence,
        adjusted_confidence,
        probability_store,
        fold_store,
    )


def run_comparison(
    matrices: dict[str, np.ndarray], labels: np.ndarray, threads: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[tuple[str, str], np.ndarray], dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    splits = evaluation.row_splits(labels)
    tasks = []
    for subset, names in SUBSETS.items():
        selected = [matrices[name] for name in names]
        for combiner in (evaluation.ORDINAL_COMBINER, evaluation.SOFT_VOTING_COMBINER):
            for fold, (train_idx, eval_idx) in enumerate(splits):
                tasks.append(
                    delayed(evaluate_fold_task)(
                        subset,
                        names,
                        selected,
                        labels,
                        combiner,
                        fold,
                        train_idx,
                        eval_idx,
                    )
                )
    results = Parallel(n_jobs=threads, verbose=5)(tasks)
    raw, predictions, raw_confidence, adjusted_confidence, probability_store, fold_store = collect_evaluation(
        results, len(labels)
    )
    summary = evaluation.summarize(raw, labels, predictions)
    summary = summary.sort_values(["subset", "combiner", "rule"]).reset_index(drop=True)
    return (
        summary,
        raw,
        predictions,
        raw_confidence,
        adjusted_confidence,
        probability_store,
        fold_store,
        splits,
    )


def select_final(summary: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
    """Apply the predeclared one-standard-error stability rule to TE cores."""
    te_rows = summary[summary["subset"].isin(TE_SUBSETS)].copy()
    if te_rows.empty:
        raise RuntimeError("no TE rows were evaluated")
    if te_rows["rule"].str.contains("0.001", regex=False).any():
        raise RuntimeError("L2=0.001 must not be in the final selection pool")
    best = te_rows.sort_values(
        ["row_cv_mean", "config_id"], ascending=[False, True]
    ).iloc[0]
    folds = int(best["folds"])
    threshold = float(best["row_cv_mean"] - best["row_cv_std"] / np.sqrt(folds))
    shortlist = te_rows[te_rows["row_cv_mean"] >= threshold - 1e-12].copy()
    shortlist["absolute_gap"] = shortlist["generalization_gap"].abs()
    shortlist["rule_complexity"] = shortlist["rule"].map(
        {"argmax": 0, evaluation.multiplier_rule(0.01): 1, evaluation.multiplier_rule(0.005): 1, "+prior_matching": 2}
    )
    shortlist["combiner_complexity"] = shortlist["combiner"].map(
        {evaluation.SOFT_VOTING_COMBINER: 0, evaluation.ORDINAL_COMBINER: 1}
    )
    selected = shortlist.sort_values(
        [
            "row_cv_std",
            "absolute_gap",
            "rule_complexity",
            "combiner_complexity",
            "row_cv_mean",
            "config_id",
        ],
        ascending=[True, True, True, True, False, True],
    ).iloc[0]
    details = {
        "rule": "one-standard-error shortlist; minimize row-CV std, then absolute gap, then simplicity",
        "selection_pool": list(TE_SUBSETS),
        "best_te_config_id": str(best["config_id"]),
        "best_te_mean": float(best["row_cv_mean"]),
        "best_te_std": float(best["row_cv_std"]),
        "standard_error_of_best": float(best["row_cv_std"] / np.sqrt(folds)),
        "shortlist_threshold": threshold,
        "shortlist_config_ids": shortlist["config_id"].tolist(),
        "selected_config_id": str(selected["config_id"]),
        "excluded_regularization": 0.001,
        "caveat": "same row-CV table; exploratory selection, not nested generalization",
    }
    return selected, shortlist, details


def individual_argmax_metrics(
    probs: np.ndarray, labels: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, Any]:
    predictions = np.full(len(labels), -1, dtype=np.int16)
    fold_scores = []
    for _train_idx, eval_idx in splits:
        predictions[eval_idx] = probs[eval_idx].argmax(axis=1)
        fold_scores.append(macro_f1(labels[eval_idx], predictions[eval_idx]))
    return {
        "mean": float(np.mean(fold_scores)),
        "std": float(np.std(fold_scores, ddof=1)),
        "pooled": float(macro_f1(labels, predictions)),
        "predictions": predictions,
    }


def cv_metrics(path: Path, *, ddof: int = 1) -> tuple[float, float, int]:
    frame = pd.read_csv(path)
    values = frame["val_macro_f1"].to_numpy(dtype=np.float64)
    if not len(values):
        raise ValueError(f"empty CV file: {path}")
    return float(values.mean()), float(values.std(ddof=ddof)), len(values)


def one_row(frame: pd.DataFrame, **criteria: Any) -> pd.Series:
    selected = frame
    for key, value in criteria.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise ValueError(f"expected one row for {criteria}, got {len(selected)}")
    return selected.iloc[0]


def add_milestone(
    rows: list[dict[str, Any]],
    milestone: str,
    configuration: str,
    protocol: str,
    *,
    mean: Any = None,
    std: Any = None,
    pooled: Any = None,
    train_mean: Any = None,
    gap: Any = None,
    delta: Any = None,
    std_ddof: Any = None,
    source: str,
    notes: str = "",
) -> None:
    rows.append(
        {
            "milestone": milestone,
            "configuration": configuration,
            "protocol": protocol,
            "f1_mean": mean,
            "f1_std": std,
            "f1_pooled": pooled,
            "train_mean": train_mean,
            "generalization_gap": gap,
            "delta_vs_reference": delta,
            "std_ddof": std_ddof,
            "source": source,
            "notes": notes,
        }
    )


def build_milestones(
    outputs: Path,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    matrices: dict[str, np.ndarray],
    comparison: pd.DataFrame,
    selected: pd.Series,
) -> pd.DataFrame:
    """Build a source-linked long table without copying draft LaTeX numbers."""
    rows: list[dict[str, Any]] = []
    leaderboard = pd.read_csv(outputs / "leaderboard.csv")
    for name, label in (("hist_gb_all_recoded", "Hist GB 255"), ("hist_gb_k40", "Hist GB 40")):
        row = one_row(leaderboard, name=name)
        add_milestone(
            rows,
            label,
            name,
            "leaderboard CV; stored mean/std",
            mean=row["macro_f1_mean"],
            std=row["macro_f1_std"],
            std_ddof="stored",
            source="outputs/leaderboard.csv",
        )

    for filename, label, configuration in (
        ("svm_cv.csv", "SVM", "SVM RBF calibrado, 40 colunas, contrato OOF"),
        ("torch_mlp_cv_none.csv", "Torch", "Torch MLP multiclasse sem pesos, 40 colunas"),
        ("torch_mlp_cv_balanced.csv", "Torch com pesos", "Torch MLP multiclasse com pesos"),
    ):
        mean, std, count = cv_metrics(outputs / filename, ddof=1)
        add_milestone(
            rows,
            label,
            configuration,
            f"{count} frozen folds; sample std",
            mean=mean,
            std=std,
            std_ddof=1,
            source=f"outputs/{filename}",
        )
    svm_final = one_row(leaderboard, name="SVM_final")
    add_milestone(
        rows,
        "SVM final (leaderboard)",
        "SVM_final; corrida distinta do contrato OOF",
        "leaderboard CV; stored mean/std",
        mean=svm_final["macro_f1_mean"],
        std=svm_final["macro_f1_std"],
        std_ddof="stored",
        source="outputs/leaderboard.csv",
        notes="Não confundir com svm_cv.csv; ambas as fontes são preservadas.",
    )

    multiplier_history = pd.read_csv(outputs / "ordinal_multipliers_summary.csv")
    for ensemble, config, label in (
        ("anterior", "stacking +ordinal", "Anterior"),
        ("anterior_plus", "stacking +multipliers", "Anterior + ordinais"),
    ):
        row = one_row(multiplier_history, ensemble=ensemble, config=config)
        add_milestone(
            rows,
            label,
            f"{ensemble}; {config}",
            "5-fold row-CV honesto; média/desvio armazenados",
            mean=row["mean"],
            std=row["std"],
            std_ddof=1,
            source="outputs/ordinal_multipliers_summary.csv",
            notes="A fonte não guarda pooled/gap; esses campos ficam vazios em vez de serem inventados.",
        )

    lgbm_mean, lgbm_std, lgbm_count = cv_metrics(
        outputs / "lgbm_255_fe_ordinal_cv.csv", ddof=0
    )
    add_milestone(
        rows,
        "LGBM ordinal (15 folds)",
        "lgbm_255_fe_ordinal; argmax",
        f"{lgbm_count} frozen folds; population std",
        mean=lgbm_mean,
        std=lgbm_std,
        std_ddof=0,
        source="outputs/lgbm_255_fe_ordinal_cv.csv",
    )
    lgbm_row_cv = individual_argmax_metrics(matrices["lgbm_255_fe_ordinal"], labels, splits)
    add_milestone(
        rows,
        "LGBM ordinal (row-CV)",
        "lgbm_255_fe_ordinal; argmax",
        "5-fold row-CV honesto sobre OOF agregado",
        mean=lgbm_row_cv["mean"],
        std=lgbm_row_cv["std"],
        pooled=lgbm_row_cv["pooled"],
        std_ddof=1,
        source="outputs/oof/lgbm_255_fe_ordinal/oof_probs.npy",
    )

    champion = one_row(
        comparison,
        subset="champion_old",
        combiner=evaluation.ORDINAL_COMBINER,
        rule="argmax",
    )
    stack6 = one_row(
        comparison,
        subset="stack6_old",
        combiner=evaluation.ORDINAL_COMBINER,
        rule=evaluation.multiplier_rule(0.01),
    )
    for label, row in (("Champion 3 ordinais", champion), ("Stack6", stack6)):
        add_milestone(
            rows,
            label,
            str(row["config_id"]),
            "5-fold row-CV honesto; combinadores sobre OOF fixo",
            mean=row["row_cv_mean"],
            std=row["row_cv_std"],
            pooled=row["pooled_macro_f1"],
            train_mean=row["train_mean"],
            gap=row["generalization_gap"],
            std_ddof=1,
            source="outputs/final_report/te_core_comparison.csv",
        )

    for subset in TE_SUBSETS:
        best_te = comparison[comparison["subset"] == subset].sort_values(
            ["row_cv_mean", "config_id"], ascending=[False, True]
        ).iloc[0]
        add_milestone(
            rows,
            f"Melhor {subset} por F1",
            str(best_te["config_id"]),
            "5-fold row-CV honesto",
            mean=best_te["row_cv_mean"],
            std=best_te["row_cv_std"],
            pooled=best_te["pooled_macro_f1"],
            train_mean=best_te["train_mean"],
            gap=best_te["generalization_gap"],
            std_ddof=1,
            source="outputs/final_report/te_core_comparison.csv",
        )
    add_milestone(
        rows,
        "TE final selecionado",
        str(selected["config_id"]),
        "seleção one-SE; ajuste final em 100% dos OOF",
        mean=selected["row_cv_mean"],
        std=selected["row_cv_std"],
        pooled=selected["pooled_macro_f1"],
        train_mean=selected["train_mean"],
        gap=selected["generalization_gap"],
        std_ddof=1,
        source="outputs/final_report/te_core_comparison.csv",
        notes="Núcleo TE apenas; as referências antigas são comparadores e podem ter F1 superior.",
    )

    fe2_oof, _fe2_test, _fe2_meta = overnight.read_contract_directory(
        outputs / "oof" / "lgbm_255_fe2_ordinal", full=False
    )
    fe2_metrics = individual_argmax_metrics(fe2_oof, labels, splits)
    baseline_metrics = individual_argmax_metrics(matrices["lgbm_255_fe_ordinal"], labels, splits)
    add_milestone(
        rows,
        "fe2 (resultado negativo)",
        "lgbm_255_fe2_ordinal; argmax",
        "5-fold row-CV recalculado do contrato agregado",
        mean=fe2_metrics["mean"],
        std=fe2_metrics["std"],
        pooled=fe2_metrics["pooled"],
        delta=fe2_metrics["mean"] - baseline_metrics["mean"],
        std_ddof=1,
        source="outputs/oof/lgbm_255_fe2_ordinal/oof_probs.npy",
        notes="O meta.json não conserva fold_scores; não se inventa uma média de 15 folds.",
    )

    levelmaps = json.loads((outputs / "levelmaps_champion_protocol.json").read_text())
    add_milestone(
        rows,
        "level_maps (resultado negativo)",
        "trio level_maps; ordinal_stacking_local_logit + argmax",
        "5-fold row-CV honesto",
        mean=levelmaps["level_maps_champion_mean"],
        std=levelmaps["level_maps_champion_std"],
        pooled=levelmaps["level_maps_champion_pooled"],
        delta=levelmaps["delta_mean"],
        std_ddof=1,
        source="outputs/levelmaps_champion_protocol.json",
        notes=f"Champion antigo={levelmaps['old_champion_mean']:.15f}; a atribuição é ao pipeline, não um efeito puro de encoding.",
    )

    triage = pd.read_csv(outputs / "triage_overnight_summary.csv")
    for front, label in (
        ("catboost_ctr_triage", "CTR (resultado negativo/condicional)"),
        ("catboost_uncertainty_years_triage", "Incerteza em anos (resultado negativo)"),
    ):
        row = one_row(triage, front=front)
        add_milestone(
            rows,
            label,
            front,
            "triagem: 5 folds congelados, repetição 0",
            mean=row["frozen_5fold_argmax_mean"],
            std=row["frozen_5fold_argmax_std"],
            std_ddof="stored",
            source="outputs/triage_overnight_summary.csv",
            notes="Diagnóstico de triagem; não é uma estimativa homogénea de 15 folds.",
        )
        add_milestone(
            rows,
            label + " (row-CV)",
            front + "; argmax",
            "row-CV da triagem; protocolo misto para referências antigas",
            mean=row["row_cv_argmax_mean"],
            std=row["row_cv_argmax_std"],
            std_ddof=1,
            source="outputs/triage_overnight_summary.csv",
            notes="Usar apenas como diagnóstico negativo; não promover por ensemble misto.",
        )
    return pd.DataFrame(rows)


def valid_answer_mask(series: pd.Series) -> pd.Series:
    """True only for a non-null, non-sentinel survey answer."""
    return series.notna() & ~series.astype(str).str.strip().isin(SENTINELS)


def short_mainstat(value: Any) -> str:
    text = "" if pd.isna(value) else str(value)
    if text == STUDENT_LABEL:
        return "estudante"
    if text == RETIRED_LABEL:
        return "reformado"
    if text.startswith("Tem um emprego"):
        return "empregado"
    if text == "Desempregado":
        return "desempregado"
    if text == "Ocupa-se de tarefas domésticas":
        return "tarefas domésticas"
    if text == "Incapacitado permanente para o trabalho":
        return "incapacidade"
    if not text or text == "Sem resposta":
        return "sem resposta"
    return "outro"


def build_anomalies(
    outputs: Path,
    labels: np.ndarray,
    honest_predictions: np.ndarray,
    folds: np.ndarray,
    raw_confidence: np.ndarray,
    adjusted_confidence: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], str]:
    """Quantify extreme confident errors and direct survey inconsistencies."""
    raw = pd.read_csv(TRAIN_PATH, low_memory=False)
    if len(raw) != len(labels) or not np.array_equal(raw[TARGET].to_numpy(dtype=int), labels):
        raise ValueError("raw train rows do not align with the OOF contracts")
    module_valid = pd.DataFrame(
        {column: valid_answer_mask(raw[column]) for column in MODULE_55PLUS_COLUMNS}
    )
    module_count = module_valid.sum(axis=1).astype(int)
    pa7_valid = valid_answer_mask(raw["PA7_NAC"])
    pa8_valid = valid_answer_mask(raw["PA8_NAC"])
    under55 = labels <= 8
    male = raw["SEX"].eq("Homem").to_numpy()
    structural_55 = under55 & (module_count.to_numpy() > 0)
    structural_male_pa7 = male & pa7_valid.to_numpy()
    structural_male_pa8 = male & pa8_valid.to_numpy()
    structural_male = structural_male_pa7 | structural_male_pa8

    absolute_error = np.abs(honest_predictions - labels)
    extreme = absolute_error >= 4
    high_raw = raw_confidence >= 0.50
    high_adjusted = adjusted_confidence >= 0.50
    requested_raw = extreme & high_raw
    requested_adjusted = extreme & high_adjusted
    crosses_55 = ((labels <= 8) & (honest_predictions >= 9)) | ((labels >= 9) & (honest_predictions <= 8))
    student_senior = raw["MAINSTAT"].eq(STUDENT_LABEL).to_numpy() & (labels >= 9)
    retired_young = raw["MAINSTAT"].eq(RETIRED_LABEL).to_numpy() & (labels <= 8)

    base = pd.DataFrame(
        {
            "row_index": np.arange(len(raw), dtype=int),
            "fold": folds,
            "y_true": labels,
            "y_pred": honest_predictions,
            "abs_error": absolute_error,
            "p_pred_raw": raw_confidence,
            "p_pred_adjusted": adjusted_confidence,
            "sex": raw["SEX"].to_numpy(),
            "mainstat": raw["MAINSTAT"].to_numpy(),
            "mainstat_short": raw["MAINSTAT"].map(short_mainstat).to_numpy(),
            "marstalegal": raw["MARSTALEGAL"].to_numpy(),
            "hhtype": raw["HHTYPE"].to_numpy(),
            "hatlevel": raw["HATLEVEL"].to_numpy(),
            "household_size": raw["HHNBPERS_COD"].to_numpy(),
            "children_0_13": raw["HHNBPERS_0_13_COD"].to_numpy(),
            "valid_55plus_module_count": module_count.to_numpy(),
            "pa7_nac": raw["PA7_NAC"].to_numpy(),
            "pa8_nac": raw["PA8_NAC"].to_numpy(),
        }
    )
    base["extreme_error"] = extreme
    base["high_confidence_raw"] = high_raw
    base["high_confidence_adjusted"] = high_adjusted
    base["requested_extreme_high_confidence_raw"] = requested_raw
    base["requested_extreme_high_confidence_adjusted"] = requested_adjusted
    base["structural_55plus_under55"] = structural_55
    base["structural_male_screening"] = structural_male
    base["crosses_55_boundary"] = crosses_55
    base["student_senior"] = student_senior
    base["retired_young"] = retired_young
    base["structural_55plus_columns"] = [
        ";".join(column for column in MODULE_55PLUS_COLUMNS if bool(module_valid.iloc[index][column]))
        for index in range(len(raw))
    ]
    base["structural_male_screening_columns"] = [
        ";".join(
            column
            for column, mask in (("PA7_NAC", structural_male_pa7), ("PA8_NAC", structural_male_pa8))
            if bool(mask[index])
        )
        for index in range(len(raw))
    ]

    def profile(row: pd.Series) -> str:
        return (
            f"{int(row.y_true)}→{int(row.y_pred)}; {row.sex}; {row.mainstat_short}; "
            f"{row.marstalegal}; {row.hhtype}; agregado={row.household_size}; "
            f"crianças0-13={row.children_0_13}; módulos55+={int(row.valid_55plus_module_count)}"
        )

    base["profile_summary"] = base.apply(profile, axis=1)
    anomaly_mask = extreme | structural_55 | structural_male
    anomalies = base.loc[anomaly_mask].copy()
    anomaly_types = []
    for index, row in anomalies.iterrows():
        types = []
        if bool(row["extreme_error"]):
            types.append("extreme_error")
        if bool(row["structural_55plus_under55"]):
            types.append("structural_55plus_under55")
        if bool(row["structural_male_screening"]):
            types.append("structural_male_screening")
        anomaly_types.append("+".join(types))
    anomalies.insert(1, "anomaly_type", anomaly_types)
    anomalies = anomalies.sort_values(
        ["requested_extreme_high_confidence_raw", "abs_error", "p_pred_raw", "row_index"],
        ascending=[False, False, False, True],
    )
    identifier_columns = {"PID", "HHID"}
    if identifier_columns.intersection(anomalies.columns):
        raise RuntimeError("identifiers must not be written to anomaly artifacts")

    summary = {
        "n_train": len(raw),
        "n_extreme_error_abs_ge_4": int(extreme.sum()),
        "n_extreme_high_confidence_raw_p_ge_0_50": int(requested_raw.sum()),
        "n_extreme_high_confidence_adjusted_p_ge_0_50": int(requested_adjusted.sum()),
        "n_structural_55plus_module_under55": int(structural_55.sum()),
        "n_structural_male_pa7_valid": int(structural_male_pa7.sum()),
        "n_structural_male_pa8_valid": int(structural_male_pa8.sum()),
        "n_structural_male_pa7_or_pa8_valid": int(structural_male.sum()),
        "n_extreme_student_senior": int((extreme & student_senior).sum()),
        "n_extreme_retired_young": int((extreme & retired_young).sum()),
        "n_extreme_crosses_55_boundary": int((extreme & crosses_55).sum()),
        "n_requested_raw_student_senior": int((requested_raw & student_senior).sum()),
        "n_requested_raw_retired_young": int((requested_raw & retired_young).sum()),
        "n_requested_raw_crosses_55_boundary": int((requested_raw & crosses_55).sum()),
        "confidence_definition": "requested filter uses raw combined p[y_pred] >= 0.50; adjusted decision-scale confidence is reported separately",
        "valid_answer_definition": "non-null and not Sem resposta/Não aplicável/long NA variant/NR",
        "module_55plus_columns": list(MODULE_55PLUS_COLUMNS),
        "row_identifier": "zero-based positional row_index; PID and HHID are omitted",
    }
    summary_rows = []
    for key, value in summary.items():
        if isinstance(value, (int, np.integer)):
            denominator = len(raw) if key != "n_train" else None
            summary_rows.append(
                {
                    "metric": key,
                    "count": int(value),
                    "denominator": denominator,
                    "percent": (100.0 * float(value) / denominator) if denominator else None,
                }
            )
    for column in MODULE_55PLUS_COLUMNS:
        count = int((under55 & module_valid[column].to_numpy()).sum())
        summary_rows.append(
            {
                "metric": f"structural_under55_valid_{column}",
                "count": count,
                "denominator": int(under55.sum()),
                "percent": 100.0 * count / int(under55.sum()),
            }
        )
    summary_frame = pd.DataFrame(summary_rows)

    profile_pool = base.loc[requested_raw] if requested_raw.any() else base.loc[extreme]
    profile_table = (
        profile_pool.groupby(["mainstat_short", "sex", "y_true", "y_pred"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "mainstat_short", "y_true", "y_pred"], ascending=[False, True, True, True])
        .head(12)
    )
    if len(profile_pool):
        profile_table["percent_of_pool"] = 100.0 * profile_table["count"] / len(profile_pool)
    else:
        profile_table["percent_of_pool"] = np.nan

    example_pool = base.loc[requested_raw] if requested_raw.any() else base.loc[extreme]
    example_label = (
        "erros extremos com p_raw≥0,50"
        if requested_raw.any()
        else "erros extremos (fallback: nenhum cumpre p_raw≥0,50)"
    )
    examples = example_pool.sort_values(
        ["abs_error", "p_pred_raw", "row_index"], ascending=[False, False, True]
    ).head(5)
    structural_examples = base.loc[structural_55 | structural_male].head(5)

    lines = [
        "# Anomalias de perfil — campeão TE selecionado",
        "",
        (
            "Os exemplos usam apenas `row_index` posicional (0…10961); `PID` e `HHID` não são exportados. "
            "As previsões são OOF honestas dos cinco row-folds, não o ajuste em 100% usado para o teste."
        ),
        "",
        "## Critérios",
        "",
        "- Erro extremo: `|y_pred − y_true| ≥ 4` bandas.",
        (
            "- Alta confiança pedida: `p_raw[y_pred] ≥ 0,50`, onde `p_raw` é a probabilidade combinada antes dos multiplicadores. "
            "A confiança depois da escala de decisão normalizada é apresentada separadamente e não é uma recalibração."
        ),
        "- Resposta válida: célula não nula e fora de `Sem resposta`, `Não aplicável`, da variante longa de HA1 e `NR`.",
        "- Módulo 55+: HA1A–HA1G, PC1A–PC1E e IN15; bandas 0–8 correspondem a 15–54 anos na tabela oficial.",
        "- Estudante sénior/reformado jovem usa o `MAINSTAT` e o `AGE_RANGE` verdadeiro; a travessia 8↔9 é um diagnóstico do modelo, não uma prova de erro do inquérito.",
        "",
        "## Contagens exatas",
        "",
        markdown_table(
            ["Métrica", "Contagem", "% de 10962"],
            [
                [key, value, number(100.0 * value / len(raw), 4) if isinstance(value, (int, np.integer)) and key != "n_train" else "—"]
                for key, value in summary.items()
                if isinstance(value, (int, np.integer))
            ],
        ),
        "",
        "## Perfis mais comuns",
        "",
        ("Pool: " + example_label + f" (n={len(profile_pool)})."),
        "",
        markdown_table(
            ["Perfil", "Sexo", "Verdadeiro", "Previsto", "n", "% do pool"],
            [
                [row.mainstat_short, row.sex, int(row.y_true), int(row.y_pred), int(row.count), number(row.percent_of_pool, 3)]
                for row in profile_table.itertuples(index=False)
            ],
        ) if len(profile_table) else "Não há registos no pool.",
        "",
        "## Exemplos anonimizados (até 5)",
        "",
        markdown_table(
            ["Linha", "Verdadeiro", "Previsto", "Abs. erro", "p_raw", "p_ajustado", "Perfil"],
            [
                [int(row.row_index), int(row.y_true), int(row.y_pred), int(row.abs_error), number(row.p_pred_raw, 4), number(row.p_pred_adjusted, 4), row.profile_summary]
                for row in examples.itertuples(index=False)
            ],
        ) if len(examples) else "Não existem erros extremos nem inconsistências estruturais para exemplificar.",
        "",
        "## Inconsistências estruturais diretas",
        "",
        f"- Bandas 0–8 com qualquer resposta válida nos 13 módulos 55+: **{int(structural_55.sum())}**.",
        f"- Homens com PA7_NAC válida: **{int(structural_male_pa7.sum())}**; PA8_NAC válida: **{int(structural_male_pa8.sum())}**; qualquer uma: **{int(structural_male.sum())}**.",
        "- Se a contagem é zero, não existem exemplos verdadeiros dessa classe; não são criados exemplos sintéticos.",
        "",
        markdown_table(
            ["Linha", "Tipo", "Perfil"],
            [
                [int(row.row_index), "estrutura", row.profile_summary]
                for row in structural_examples.itertuples(index=False)
            ],
        ) if len(structural_examples) else "Sem exemplos estruturais: as duas verificações diretas têm contagem zero.",
        "",
        "Estes zeros descrevem o ficheiro de treino atual; não provam que o inquirido não possa ter uma idade ou perfil incoerente noutros módulos.",
        "",
    ]
    return anomalies, summary_frame, summary, "\n".join(lines)


def submission_bytes(predictions: np.ndarray) -> bytes:
    values = np.asarray(predictions, dtype=np.int64)
    lines = ["RowId,AGE_RANGE"]
    lines.extend(f"{index},{int(value)}" for index, value in enumerate(values))
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def validate_submission(
    data: bytes,
    predictions: np.ndarray,
    honest_predictions: np.ndarray,
    labels: np.ndarray,
    example_path: Path,
    test_path: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Validate bytes, IDs, labels and the three distribution columns."""
    expected_rows = 3655
    if not data.startswith(b"RowId,AGE_RANGE\r\n"):
        raise ValueError("submission header or CRLF is invalid")
    if data.count(b"\r\n") != expected_rows + 1 or data.count(b"\n") != expected_rows + 1:
        raise ValueError("submission must contain exactly 3655 CRLF-terminated data rows plus header")
    if b"\n" in data.replace(b"\r\n", b""):
        raise ValueError("submission contains a bare LF")
    text = data.decode("ascii")
    parsed = list(csv.reader(io.StringIO(text, newline="")))
    if parsed and parsed[-1] == []:
        parsed = parsed[:-1]
    if parsed[0] != ["RowId", "AGE_RANGE"] or len(parsed) != expected_rows + 1:
        raise ValueError("submission CSV structure is invalid")
    data_rows = parsed[1:]
    if any(len(row) != 2 for row in data_rows):
        raise ValueError("submission contains extra columns")
    expected_ids = [str(index) for index in range(expected_rows)]
    actual_ids = [row[0] for row in data_rows]
    if actual_ids != expected_ids:
        raise ValueError("RowId is not exactly 0..3654")
    label_text = [row[1] for row in data_rows]
    if any(value not in {str(band) for band in range(N_CLASSES)} for value in label_text):
        raise ValueError("AGE_RANGE contains a non-integer or out-of-range label")
    parsed_predictions = np.asarray([int(value) for value in label_text], dtype=np.int64)
    if not np.array_equal(parsed_predictions, predictions):
        raise ValueError("serialized predictions differ from the fitted predictions")
    example = pd.read_csv(example_path)
    if not np.array_equal(example["RowId"].to_numpy(dtype=int), np.arange(expected_rows)):
        raise ValueError("example submission IDs are not aligned")
    test_rows = len(pd.read_csv(test_path))
    if test_rows != expected_rows:
        raise ValueError(f"test has {test_rows} rows, expected {expected_rows}")
    if len(predictions) != expected_rows or not np.isfinite(predictions).all():
        raise ValueError("invalid prediction vector")
    classes = {int(value) for value in parsed_predictions}
    if classes != set(range(N_CLASSES)):
        raise ValueError(f"submission does not contain all 16 classes: {sorted(classes)}")

    distribution = pd.DataFrame({"band": np.arange(N_CLASSES)})
    for column, values in (
        ("test", parsed_predictions),
        ("oof_honest", honest_predictions),
        ("train_real", labels),
    ):
        counts = pd.Series(values).value_counts().reindex(range(N_CLASSES), fill_value=0)
        distribution[f"{column}_count"] = counts.to_numpy(dtype=int)
        distribution[f"{column}_percent"] = 100.0 * counts.to_numpy(dtype=float) / len(values)
    distribution["test_minus_train_pp"] = distribution["test_percent"] - distribution["train_real_percent"]
    distribution["test_minus_oof_pp"] = distribution["test_percent"] - distribution["oof_honest_percent"]

    def distribution_flag(row: pd.Series) -> str:
        flags = []
        if int(row["test_count"]) == 0:
            flags.append("COLLAPSED")
        if row["test_percent"] > 2.0 * row["train_real_percent"] and row["test_minus_train_pp"] > 2.0:
            flags.append("SPIKE")
        if abs(row["test_minus_train_pp"]) > 5.0:
            flags.append("DRIFT_GT_5PP")
        if int(row["band"]) in SMALL_BANDS and abs(row["test_minus_train_pp"]) > 2.0:
            flags.append("SMALL_BAND_REVIEW_GT_2PP")
        return ";".join(flags)

    distribution["flag"] = distribution.apply(distribution_flag, axis=1)
    sanity = {
        "status": "passed",
        "row_count": expected_rows,
        "header": "RowId,AGE_RANGE",
        "crlf_lines": int(data.count(b"\r\n")),
        "bare_lf": False,
        "ids_exact_0_to_3654": True,
        "example_ids_aligned": True,
        "test_rows_aligned": True,
        "nan_count": int(pd.isna(parsed_predictions).sum()),
        "valid_class_labels_0_to_15": True,
        "all_16_classes_present": True,
        "classes_present": sorted(classes),
        "sha256": hashlib.sha256(data).hexdigest(),
        "distribution_flag_rules": "COLLAPSED=test count 0; SPIKE=>2x train and >2pp; DRIFT_GT_5PP; SMALL_BAND_REVIEW_GT_2PP for bands 0,1,4,13",
        "kaggle_upload": "not performed; manual submission only",
    }
    return sanity, distribution


def write_report(
    path: Path,
    comparison: pd.DataFrame,
    selected: pd.Series,
    selection: dict[str, Any],
    per_band: pd.DataFrame,
    global_metrics: dict[str, Any],
    sanity: dict[str, Any],
    distribution: pd.DataFrame,
    anomaly_summary: dict[str, Any],
    milestones: pd.DataFrame,
) -> None:
    comparison_rows = []
    for row in comparison.itertuples(index=False):
        comparison_rows.append(
            [
                row.subset,
                row.combiner,
                row.rule,
                number(row.row_cv_mean),
                number(row.row_cv_std),
                number(row.pooled_macro_f1),
                number(row.generalization_gap),
                "SIM" if row.config_id == selected["config_id"] else "",
            ]
        )
    band_rows = [
        [
            int(row.band),
            int(row.support),
            number(row.f1),
            number(row.precision),
            number(row.recall),
            number(row.adjacent_error_rate),
            int(row.most_confused_band),
            int(row.most_confused_count),
        ]
        for row in per_band.itertuples(index=False)
    ]
    distribution_rows = [
        [
            int(row.band),
            number(row.test_percent, 3),
            number(row.oof_honest_percent, 3),
            number(row.train_real_percent, 3),
            number(row.test_minus_train_pp, 3),
            row.flag or "—",
        ]
        for row in distribution.itertuples(index=False)
    ]
    milestone_rows = [
        [row.milestone, row.configuration, row.protocol, number(row.f1_mean, 9), number(row.f1_std, 9), number(row.f1_pooled, 9), row.source]
        for row in milestones.itertuples(index=False)
    ]
    text = f"""# Fecho da fase de modelação — TE-4/TE-5

**Sem treino de modelos base. Sem upload Kaggle.** A seleção é feita apenas entre `te4_clean` e `te5_clean`; Champion e Stack6 são comparadores. A regra one-SE está em `final_protocol.json`.

## Comparação honesta (5 row-folds, 80/20)

{markdown_table(["Núcleo", "Combinador", "Regra", "F1 médio", "Desvio", "Pooled", "Gap", "Selecionado"], comparison_rows)}

**Selecionado:** `{selected['config_id']}` — {selected['row_cv_mean']:.9f} ± {selected['row_cv_std']:.9f}; pooled {selected['pooled_macro_f1']:.9f}; gap {selected['generalization_gap']:.9f}.

A melhor média TE é `{selection['best_te_config_id']}` ({selection['best_te_mean']:.9f}); o limiar one-SE é {selection['shortlist_threshold']:.9f}. A seleção reutiliza a mesma tabela e é exploratória, não aninhada.

**Aviso global:** as referências não foram excluídas da comparação. Consultar as linhas `champion_old` e `stack6_old` antes de decidir uma submissão manual; o ficheiro pedido é explicitamente o núcleo TE selecionado, não uma alegação de melhor F1 global.

## Diagnóstico global e por banda

- Acerto exato: **{global_metrics['exact_count']}/{global_metrics['n_rows']} = {global_metrics['exact_rate']:.6%}**.
- Acerto dentro de ±1 banda: **{global_metrics['within_one_count']}/{global_metrics['n_rows']} = {global_metrics['within_one_rate']:.6%}**.
- F1 macro pooled OOF honesto: **{global_metrics['pooled_macro_f1']:.9f}**.

{markdown_table(["Banda", "Suporte", "F1", "Precision", "Recall", "Erro adjacente", "Banda mais confundida", "n"], band_rows)}

A matriz completa está em `final_confusion_matrix.csv`; as previsões e confianças em `final_oof_predictions.csv`.

## Sanity check da submissão manual

Estado: **{sanity['status']}**; linhas: **{sanity['row_count']}**; IDs 0…3654: **{sanity['ids_exact_0_to_3654']}**; CRLF: **{sanity['crlf_lines']}**; NaN: **{sanity['nan_count']}**; 16 classes: **{sanity['all_16_classes_present']}**.

SHA-256: `{sanity['sha256']}`. O ficheiro é `outputs/submissions/sub_final_te_clean.csv`; não foi enviado.

{markdown_table(["Banda", "Teste %", "OOF honesto %", "Treino real %", "Teste−treino pp", "Alerta"], distribution_rows)}

## Anomalias de perfil

- Erros com `abs. erro ≥ 4`: **{anomaly_summary['n_extreme_error_abs_ge_4']}**.
- Erros extremos com `p_raw≥0,50`: **{anomaly_summary['n_extreme_high_confidence_raw_p_ge_0_50']}**.
- Mesma contagem com confiança ajustada: **{anomaly_summary['n_extreme_high_confidence_adjusted_p_ge_0_50']}**.
- Respostas 55+ em bandas 0–8: **{anomaly_summary['n_structural_55plus_module_under55']}**.
- Homens com PA7/PA8 válida: **{anomaly_summary['n_structural_male_pa7_or_pa8_valid']}**.

Detalhes, perfis e exemplos anonimizados: `profile_anomalies.md` e `profile_anomalies.csv`.

## Marcos para o LaTeX

{markdown_table(["Marco", "Configuração", "Protocolo", "F1", "Desvio", "Pooled", "Fonte"], milestone_rows)}

Os valores vazios indicam que a fonte não guarda essa métrica; não foram preenchidos por estimativa. Os rascunhos `main_v2.tex`/`main_v3.tex` não são usados como fonte autoritativa.
"""
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 6:
        raise ValueError("threads must be between 1 and 6")
    outputs = Path(os.environ.get("DAA_OUTPUT_DIR", ROOT / "outputs"))
    final_dir = outputs / "final_report"
    submission_path = outputs / "submissions" / "sub_final_te_clean.csv"
    if final_dir.exists() or submission_path.exists():
        raise FileExistsError("final_report or sub_final_te_clean.csv already exists; refusing to overwrite")
    outputs.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".finalize_te_", dir=outputs))
    published = False
    try:
        contract_hashes_before = hash_files_under(outputs / "oof")
        old_submission_hashes = hash_files_under(outputs / "submissions")
        matrices, test_matrices, metadata = load_required_contracts(outputs)
        labels = evaluation.load_labels()
        if len(labels) != 10962:
            raise ValueError("unexpected training row count")
        (
            comparison,
            raw_scores,
            predictions,
            raw_confidence,
            adjusted_confidence,
            probability_store,
            fold_store,
            splits,
        ) = run_comparison(matrices, labels, args.threads)

        champion_key = f"champion_old:{evaluation.ORDINAL_COMBINER}:argmax"
        stack6_key = f"stack6_old:{evaluation.ORDINAL_COMBINER}:{evaluation.multiplier_rule(0.01)}"
        champion_row = one_row(comparison, config_id=champion_key)
        stack6_row = one_row(comparison, config_id=stack6_key)
        if abs(float(champion_row["row_cv_mean"]) - evaluation.CHAMPION_MEAN) >= 1e-10:
            raise RuntimeError("Champion reference did not reproduce")
        if abs(float(stack6_row["row_cv_mean"]) - evaluation.STACK6_MULTIPLIER_MEAN) >= 1e-10:
            raise RuntimeError("Stack6 reference did not reproduce")
        if abs(float(champion_row["pooled_macro_f1"]) - evaluation.CHAMPION_POOLED) >= 1e-10:
            raise RuntimeError("Champion pooled reference did not reproduce")
        comparison["delta_vs_champion_mean"] = comparison["row_cv_mean"] - float(champion_row["row_cv_mean"])
        comparison["delta_vs_stack6_mean"] = comparison["row_cv_mean"] - float(stack6_row["row_cv_mean"])
        selected, shortlist, selection = select_final(comparison)
        comparison["selection_shortlist"] = comparison["config_id"].isin(shortlist["config_id"])
        comparison["selected_final"] = comparison["config_id"] == selected["config_id"]
        selected_config = str(selected["config_id"])
        selected_subset = str(selected["subset"])
        selected_combiner = str(selected["combiner"])
        selected_rule = str(selected["rule"])
        selected_names = SUBSETS[selected_subset]

        # Fit the selected combiner and post-processor on all aggregated OOF rows.
        full_train_list = [matrices[name] for name in selected_names]
        full_test_list = [test_matrices[name] for name in selected_names]
        full_oof_probs, test_probs, combiner_details = fit_combiner(
            selected_combiner, full_train_list, full_test_list, labels
        )
        final_rule = evaluation.fit_rules(
            full_oof_probs, test_probs, labels, (selected_rule,)
        )[selected_rule]
        test_predictions = np.asarray(final_rule["eval"], dtype=np.int64)
        full_fit_predictions = np.asarray(final_rule["train"], dtype=np.int64)
        honest_predictions = predictions[selected_config].astype(np.int64)
        honest_folds = fold_store[selected_config].astype(np.int64)
        honest_raw_confidence = raw_confidence[selected_config]
        honest_adjusted_confidence = adjusted_confidence[selected_config]
        honest_probabilities = probability_store[(selected_subset, selected_combiner)]
        if not np.allclose(honest_probabilities.sum(axis=1), 1.0):
            raise RuntimeError("honest combined probabilities are not normalized")

        per_band, confusion = per_band_diagnostics(labels, honest_predictions)
        per_band.insert(0, "config_id", selected_config)
        exact_count = int((honest_predictions == labels).sum())
        within_one_count = int((np.abs(honest_predictions - labels) <= 1).sum())
        global_metrics = {
            "config_id": selected_config,
            "n_rows": len(labels),
            "exact_count": exact_count,
            "exact_rate": exact_count / len(labels),
            "within_one_count": within_one_count,
            "within_one_rate": within_one_count / len(labels),
            "pooled_macro_f1": float(macro_f1(labels, honest_predictions)),
            "row_cv_mean": float(selected["row_cv_mean"]),
            "row_cv_std": float(selected["row_cv_std"]),
            "train_mean": float(selected["train_mean"]),
            "generalization_gap": float(selected["generalization_gap"]),
        }
        anomalies, anomaly_summary_frame, anomaly_summary, anomaly_markdown = build_anomalies(
            outputs,
            labels,
            honest_predictions,
            honest_folds,
            honest_raw_confidence,
            honest_adjusted_confidence,
        )
        milestones = build_milestones(
            outputs, labels, splits, matrices, comparison, selected
        )
        serialized_submission = submission_bytes(test_predictions)
        sanity, distribution = validate_submission(
            serialized_submission,
            test_predictions,
            honest_predictions,
            labels,
            ROOT / "data" / "example_submission_10.csv",
            TEST_PATH,
        )

        prediction_frame = pd.DataFrame(
            {
                "row_index": np.arange(len(labels), dtype=int),
                "fold": honest_folds,
                "y_true": labels,
                "y_pred": honest_predictions,
                "abs_error": np.abs(honest_predictions - labels),
                "p_pred_raw": honest_raw_confidence,
                "p_pred_adjusted": honest_adjusted_confidence,
                "config_id": selected_config,
            }
        )
        protocol = {
            "status": "completed",
            "created_utc": utc_now(),
            "base_model_training": "none; existing OOF contracts only",
            "row_cv": "StratifiedKFold(5, shuffle=True, random_state=42); fit 80%, score untouched 20% by rows",
            "selection": selection,
            "selected_config": {
                "config_id": selected_config,
                "subset": selected_subset,
                "models": selected_names,
                "combiner": selected_combiner,
                "rule": selected_rule,
                "row_cv_mean": float(selected["row_cv_mean"]),
                "row_cv_std": float(selected["row_cv_std"]),
                "pooled_macro_f1": float(selected["pooled_macro_f1"]),
                "train_mean": float(selected["train_mean"]),
                "generalization_gap": float(selected["generalization_gap"]),
            },
            "reference_reproduction": {
                "champion_mean": float(champion_row["row_cv_mean"]),
                "champion_std": float(champion_row["row_cv_std"]),
                "champion_pooled": float(champion_row["pooled_macro_f1"]),
                "stack6_mean": float(stack6_row["row_cv_mean"]),
                "stack6_std": float(stack6_row["row_cv_std"]),
                "stack6_pooled": float(stack6_row["pooled_macro_f1"]),
            },
            "global_warning": "TE selection pool excludes historical references; Stack6/Champion may have higher global F1. Read comparison before manual upload.",
            "final_fit": {
                "fit_rows": "100% of aggregated OOF rows",
                "combiner_details": combiner_details,
                "postprocessing_details": final_rule["details"],
                "full_oof_fit_macro_f1_not_honest": float(macro_f1(labels, full_fit_predictions)),
                "test_prediction_counts": {str(key): int(value) for key, value in pd.Series(test_predictions).value_counts().sort_index().items()},
            },
            "global_metrics": global_metrics,
            "submission_sanity": sanity,
            "anomaly_summary": anomaly_summary,
            "contract_hashes_before": contract_hashes_before,
            "old_submission_hashes_before": old_submission_hashes,
            "contract_metadata": {name: {"git_sha": meta.get("git_sha"), "n_train": meta.get("n_train"), "n_test": meta.get("n_test")} for name, meta in metadata.items()},
            "kaggle_upload": "not performed",
            "winner_selection_caveat": "same row-CV table; exploratory, not nested; base models not retrained inside row folds",
        }

        report_staging = staging / "final_report"
        report_staging.mkdir()
        comparison.to_csv(report_staging / "te_core_comparison.csv", index=False, float_format="%.17g")
        raw_scores.to_csv(report_staging / "te_core_per_fold.csv", index=False, float_format="%.17g")
        per_band.to_csv(report_staging / "final_per_band.csv", index=False, float_format="%.17g")
        confusion.to_csv(report_staging / "final_confusion_matrix.csv", index=False)
        prediction_frame.to_csv(report_staging / "final_oof_predictions.csv", index=False, float_format="%.17g")
        distribution.to_csv(report_staging / "submission_distribution.csv", index=False, float_format="%.17g")
        anomalies.to_csv(report_staging / "profile_anomalies.csv", index=False, float_format="%.17g")
        anomaly_summary_frame.to_csv(report_staging / "profile_anomaly_summary.csv", index=False, float_format="%.17g")
        milestones.to_csv(report_staging / "project_milestones.csv", index=False, float_format="%.17g")
        (report_staging / "profile_anomalies.md").write_text(anomaly_markdown, encoding="utf-8")
        write_json(report_staging / "submission_sanity.json", sanity)
        write_json(report_staging / "final_fit.json", protocol["final_fit"])
        write_report(
            report_staging / "final_report.md",
            comparison,
            selected,
            selection,
            per_band,
            global_metrics,
            sanity,
            distribution,
            anomaly_summary,
            milestones,
        )
        contract_hashes_after = hash_files_under(outputs / "oof")
        if contract_hashes_before != contract_hashes_after:
            raise RuntimeError("an existing OOF contract changed during finalization")
        old_submission_hashes_after = hash_files_under(outputs / "submissions")
        if old_submission_hashes != old_submission_hashes_after:
            raise RuntimeError("an existing submission changed during finalization")
        protocol["contract_hashes_after"] = contract_hashes_after
        protocol["old_submission_hashes_after"] = old_submission_hashes_after
        protocol["verification"] = {
            "old_contracts_unchanged": True,
            "old_submissions_unchanged": True,
            "honest_probability_rows_normalized": True,
            "all_16_test_classes_present": True,
            "submission_validated_before_publish": True,
        }
        write_json(report_staging / "final_protocol.json", protocol)
        write_json(report_staging / "contract_hashes_before.json", contract_hashes_before)
        write_json(report_staging / "contract_hashes_after.json", contract_hashes_after)
        staged_submission = staging / "sub_final_te_clean.csv"
        staged_submission.write_bytes(serialized_submission)
        if sha256_file(staged_submission) != sanity["sha256"]:
            raise RuntimeError("staged submission hash mismatch")

        # Both destinations were checked absent at startup; rename publishes only new paths.
        report_staging.rename(final_dir)
        staged_submission.rename(submission_path)
        published = True
        print("SELECTED", selected_config)
        print("ROW_CV", f"{selected['row_cv_mean']:.12f} ± {selected['row_cv_std']:.12f}", "POOLED", f"{selected['pooled_macro_f1']:.12f}", "GAP", f"{selected['generalization_gap']:.12f}")
        print("REFERENCE_CHAMPION", f"{champion_row['row_cv_mean']:.12f} ± {champion_row['row_cv_std']:.12f}")
        print("REFERENCE_STACK6", f"{stack6_row['row_cv_mean']:.12f} ± {stack6_row['row_cv_std']:.12f}")
        print("SUBMISSION", submission_path, json.dumps(json_safe(sanity), ensure_ascii=False))
        print("ANOMALIES", json.dumps(json_safe(anomaly_summary), ensure_ascii=False))
        print("ARTIFACTS", final_dir)
        return 0
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    raise SystemExit(main())
