"""Homogeneous morning evaluation for the controlled overnight TE suite.

Only complete 15-fold (3 repeats x 5) contracts are admitted.  Combiners and
post-processors are fitted on 80% of rows and scored on the untouched 20% in
five shared stratified row folds.  Base models are not retrained inside these
row folds.  The L2 table and winner selection are diagnostics over the same
row-CV, not a nested estimate of generalization.  No submission is created.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import run_overnight_te as overnight
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from daa.config import SEED, TRAIN_PATH
from daa.data import TARGET
from daa.ensemble.meta_models import OrdinalStackingMetaModel, per_band_diagnostics
from daa.ensemble.multipliers import fit_multipliers, predict_with_multipliers
from daa.ensemble.ordinal import (
    expected_value,
    predict_with_thresholds,
    tune_thresholds,
)
from daa.ensemble.voting import soft_voting, tune_voting_weights
from daa.evaluation.metrics import macro_f1

N_CLASSES = 16
CHAMPION_MODELS = ["lgbm_255_fe_ordinal", "catboost_255_fe_ordinal", "torch_mlp_fe_ordinal"]
STACK6_MODELS = [
    *CHAMPION_MODELS,
    "xgb_255_fe_ordinal",
    "svm_fe_ordinal",
    "torch_embed_255_fe_ordinal",
]
REFERENCE_MODELS = [
    "lgbm_255_fe_ordinal",
    "catboost_255_fe_ordinal",
    "xgb_255_fe_ordinal",
    "torch_mlp_fe_ordinal",
]
MULTIPLIER_REGULARIZATIONS = (0.001, 0.005, 0.01, 0.05)
CRITICAL_BANDS = {1, 4, 13, 14, 15}
CHAMPION_MEAN = 0.5084420230373243
CHAMPION_STD = 0.004246858995470805
CHAMPION_POOLED = 0.5087163068326461
STACK6_MULTIPLIER_MEAN = 0.5109245600083142
STACK6_MULTIPLIER_STD = 0.005724261977705214
ORDINAL_COMBINER = "ordinal_stacking_local_logit"
SOFT_VOTING_COMBINER = "soft_voting"


def multiplier_rule(regularization: float) -> str:
    return f"+multipliers_L2_{regularization:g}"


MULTIPLIER_RULES = tuple(
    multiplier_rule(value) for value in MULTIPLIER_REGULARIZATIONS
)
ALL_RULES = ("argmax", "+ordinal", *MULTIPLIER_RULES, "+prior_matching")
SELF_CHECK_RULES = ("argmax", multiplier_rule(0.01))


def emit(message: str) -> None:
    overnight.emit(message)


def fit_prior_matching(train_probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit expected-prior ratios and a shared rare-band boost on train rows only."""
    target_prior = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
    target_prior /= target_prior.sum()
    expected_prior = np.clip(train_probs.mean(axis=0), 1e-6, None)
    expected_prior /= expected_prior.sum()
    ratio = np.clip(target_prior / expected_prior, 0.05, 20.0)
    ratio /= np.exp(np.mean(np.log(ratio)))
    best_score = -np.inf
    best_multipliers = np.ones(N_CLASSES, dtype=np.float64)
    best_strength = 0.0
    best_rare_boost = 1.0
    for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
        for rare_boost in (1.0, 1.25, 1.5):
            multipliers = ratio**strength
            multipliers[[1, 4, 15]] *= rare_boost
            predictions = predict_with_multipliers(train_probs, multipliers)
            score = macro_f1(labels, predictions)
            if score > best_score + 1e-12:
                best_score = score
                best_multipliers = multipliers.copy()
                best_strength = strength
                best_rare_boost = rare_boost
    details = {
        "selected_strength": best_strength,
        "selected_rare_boost": best_rare_boost,
        "train_macro_f1": float(best_score),
        "target_prior": target_prior.tolist(),
        "expected_prior": expected_prior.tolist(),
        "multipliers": best_multipliers.tolist(),
        "rare_bands": [1, 4, 15],
    }
    return best_multipliers, details


def fit_rules(
    train_probs: np.ndarray,
    eval_probs: np.ndarray,
    train_labels: np.ndarray,
    rules: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Fit every requested rule strictly on the supplied 80% training rows."""
    outputs: dict[str, dict[str, Any]] = {}
    if "argmax" in rules:
        outputs["argmax"] = {
            "train": train_probs.argmax(axis=1),
            "eval": eval_probs.argmax(axis=1),
            "details": {},
        }
    if "+ordinal" in rules:
        cuts = tune_thresholds(
            expected_value(train_probs), train_labels, passes=3, grid_size=15
        )
        outputs["+ordinal"] = {
            "train": predict_with_thresholds(expected_value(train_probs), cuts),
            "eval": predict_with_thresholds(expected_value(eval_probs), cuts),
            "details": {"cuts": cuts.tolist()},
        }
    for regularization in MULTIPLIER_REGULARIZATIONS:
        rule = multiplier_rule(regularization)
        if rule not in rules:
            continue
        multipliers = fit_multipliers(
            train_probs,
            train_labels,
            passes=4,
            grid_size=9,
            log_bound=2.0,
            regularization=regularization,
        )
        outputs[rule] = {
            "train": predict_with_multipliers(train_probs, multipliers),
            "eval": predict_with_multipliers(eval_probs, multipliers),
            "details": {
                "regularization": regularization,
                "multipliers": multipliers.tolist(),
            },
        }
    if "+prior_matching" in rules:
        multipliers, details = fit_prior_matching(train_probs, train_labels)
        outputs["+prior_matching"] = {
            "train": predict_with_multipliers(train_probs, multipliers),
            "eval": predict_with_multipliers(eval_probs, multipliers),
            "details": details,
        }
    missing = set(rules) - set(outputs)
    if missing:
        raise ValueError(f"rules were not evaluated: {sorted(missing)}")
    return outputs


def probability_task(
    *,
    section: str,
    name: str,
    models: list[str],
    combiner: str,
    train_probs: np.ndarray,
    eval_probs: np.ndarray,
    train_labels: np.ndarray,
    eval_labels: np.ndarray,
    fold: int,
    rules: tuple[str, ...],
    combiner_details: dict[str, Any] | None = None,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    fitted = fit_rules(train_probs, eval_probs, train_labels, rules)
    records = []
    predictions = {}
    for rule, values in fitted.items():
        config_id = f"{name}:{combiner}:{rule}" if section == "ensemble" else f"{name}:{rule}"
        details = {
            "combiner": combiner_details or {},
            "postprocessing": values["details"],
        }
        records.append(
            {
                "section": section,
                "config_id": config_id,
                "model": name if section == "individual" else "",
                "subset": name if section == "ensemble" else "",
                "models": ";".join(models),
                "combiner": combiner,
                "rule": rule,
                "regularization": (
                    values["details"].get("regularization")
                    if rule.startswith("+multipliers")
                    else np.nan
                ),
                "fold": fold,
                "train_macro_f1": macro_f1(train_labels, values["train"]),
                "eval_macro_f1": macro_f1(eval_labels, values["eval"]),
                "details_json": json.dumps(details, default=str),
            }
        )
        predictions[config_id] = np.asarray(values["eval"], dtype=np.int16)
    return records, predictions


def individual_task(
    model: str,
    probs: np.ndarray,
    labels: np.ndarray,
    fold: int,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    rules: tuple[str, ...],
) -> tuple[int, np.ndarray, list[dict], dict[str, np.ndarray]]:
    records, predictions = probability_task(
        section="individual",
        name=model,
        models=[model],
        combiner="individual",
        train_probs=probs[train_idx],
        eval_probs=probs[eval_idx],
        train_labels=labels[train_idx],
        eval_labels=labels[eval_idx],
        fold=fold,
        rules=rules,
    )
    return fold, eval_idx, records, predictions


def ensemble_task(
    subset: str,
    names: list[str],
    matrices: list[np.ndarray],
    labels: np.ndarray,
    combiner: str,
    fold: int,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    rules: tuple[str, ...],
) -> tuple[int, np.ndarray, list[dict], dict[str, np.ndarray]]:
    train_list = [matrix[train_idx] for matrix in matrices]
    eval_list = [matrix[eval_idx] for matrix in matrices]
    train_labels = labels[train_idx]
    if combiner == ORDINAL_COMBINER:
        model = OrdinalStackingMetaModel(
            window=False, logit=True, C=0.1, max_iter=1000, seed=SEED
        ).fit(train_list, train_labels)
        train_probs = model.predict_proba(train_list)
        eval_probs = model.predict_proba(eval_list)
        details = {"C": 0.1, "window": False, "logit": True}
    elif combiner == SOFT_VOTING_COMBINER:
        weights = tune_voting_weights(train_list, train_labels, passes=3, grid_size=11)
        train_probs = soft_voting(train_list, weights)
        eval_probs = soft_voting(eval_list, weights)
        details = {"weights": weights.tolist()}
    else:
        raise ValueError(f"unknown combiner: {combiner}")
    records, predictions = probability_task(
        section="ensemble",
        name=subset,
        models=names,
        combiner=combiner,
        train_probs=train_probs,
        eval_probs=eval_probs,
        train_labels=train_labels,
        eval_labels=labels[eval_idx],
        fold=fold,
        rules=rules,
        combiner_details=details,
    )
    return fold, eval_idx, records, predictions


def collect_tasks(
    results: list[tuple[int, np.ndarray, list[dict], dict[str, np.ndarray]]],
    n_rows: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    records = []
    prediction_store: dict[str, np.ndarray] = {}
    for _fold, eval_idx, fold_records, fold_predictions in results:
        records.extend(fold_records)
        for config_id, predictions in fold_predictions.items():
            if config_id not in prediction_store:
                prediction_store[config_id] = np.full(n_rows, -1, dtype=np.int16)
            prediction_store[config_id][eval_idx] = predictions
    incomplete = [name for name, values in prediction_store.items() if (values < 0).any()]
    if incomplete:
        raise RuntimeError(f"incomplete honest OOF predictions: {incomplete}")
    return pd.DataFrame(records), prediction_store


def summarize(raw: pd.DataFrame, labels: np.ndarray, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    keys = [
        "section",
        "config_id",
        "model",
        "subset",
        "models",
        "combiner",
        "rule",
        "regularization",
    ]
    summary = (
        raw.groupby(keys, dropna=False, sort=False)
        .agg(
            row_cv_mean=("eval_macro_f1", "mean"),
            row_cv_std=("eval_macro_f1", "std"),
            train_mean=("train_macro_f1", "mean"),
            folds=("eval_macro_f1", "count"),
        )
        .reset_index()
    )
    summary["row_cv_std"] = summary["row_cv_std"].fillna(0.0)
    summary["generalization_gap"] = summary["train_mean"] - summary["row_cv_mean"]
    summary["pooled_macro_f1"] = summary["config_id"].map(
        lambda config: macro_f1(labels, predictions[config])
    )
    return summary


def load_labels() -> np.ndarray:
    labels = pd.read_csv(TRAIN_PATH, usecols=[TARGET])[TARGET].to_numpy(dtype=np.int64)
    if not np.array_equal(np.unique(labels), np.arange(N_CLASSES)):
        raise ValueError("evaluation requires all 16 target bands")
    return labels


def load_old_contract(model: str) -> tuple[np.ndarray, dict]:
    oof, _test, meta = overnight.read_contract_directory(
        overnight.OUTPUTS_DIR / "oof" / model, full=False
    )
    if meta.get("n_repeats") != 3 or meta.get("n_folds") != 15:
        raise ValueError(f"{model}: old contract is not homogeneous 15-fold")
    return oof, meta


def load_new_contracts() -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, str]]:
    matrices = {}
    metadata = {}
    excluded = {}
    for model in overnight.NEW_MODELS:
        state, reason = overnight.contract_state(model)
        if state != "valid":
            excluded[model] = state if not reason else f"{state}: {reason}"
            continue
        oof, _test, meta = overnight.read_contract_directory(
            overnight.OUTPUTS_DIR / "oof" / model, full=True
        )
        matrices[model] = oof
        metadata[model] = meta
    return matrices, metadata, excluded


def frozen_metrics(model: str, meta: dict | None = None) -> dict[str, float | int]:
    if meta is not None and "fold_scores" in meta:
        scores = pd.DataFrame(meta["fold_scores"])
    else:
        path = overnight.OUTPUTS_DIR / f"{model}_cv.csv"
        scores = pd.read_csv(path)
    if len(scores) != 15 or scores.duplicated(["repeat", "fold"]).any():
        raise ValueError(f"{model}: expected 15 unique frozen-fold scores")
    values = scores["val_macro_f1"].to_numpy(dtype=np.float64)
    return {
        "frozen_15_fold_argmax_mean": float(values.mean()),
        "frozen_15_fold_argmax_std": float(values.std(ddof=0)),
        "frozen_15_fold_argmax_folds": len(values),
    }


def build_subsets(completed: list[str]) -> dict[str, list[str]]:
    subsets = {
        "champion_old": list(CHAMPION_MODELS),
        "stack6_old": list(STACK6_MODELS),
    }
    if not completed:
        return subsets
    subsets["te_all"] = list(completed)
    clean4 = [
        "lgbm_te_tuned_ordinal",
        "xgb_te_tuned_ordinal",
        "catboost_te_ordinal",
        "torch_resnet_te_ordinal",
    ]
    if all(model in completed for model in clean4):
        subsets["te_clean4"] = clean4
        if "lgbm_te_extratrees_ordinal" in completed:
            subsets["te_clean4_plus_extratrees"] = [
                *clean4,
                "lgbm_te_extratrees_ordinal",
            ]
    subsets["champion_old_plus_te"] = [*CHAMPION_MODELS, *completed]
    subsets["stack6_old_plus_te"] = [*STACK6_MODELS, *completed]
    return subsets


def row_splits(labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(labels)), labels))


def metric_lookup(summary: pd.DataFrame) -> dict[tuple[str, str], dict]:
    return {
        (row["config_id"], row["rule"]): row.to_dict()
        for _index, row in summary.iterrows()
    }


def evaluation_self_check(threads: int) -> dict[str, Any]:
    """Reproduce both published records before any overnight training starts."""
    started = time.perf_counter()
    labels = load_labels()
    matrices = {name: load_old_contract(name)[0] for name in STACK6_MODELS}
    subsets = {"champion_old": CHAMPION_MODELS, "stack6_old": STACK6_MODELS}
    splits = row_splits(labels)
    tasks = []
    for subset, names in subsets.items():
        selected = [matrices[name] for name in names]
        for fold, (train_idx, eval_idx) in enumerate(splits):
            tasks.append(
                delayed(ensemble_task)(
                    subset,
                    names,
                    selected,
                    labels,
                    ORDINAL_COMBINER,
                    fold,
                    train_idx,
                    eval_idx,
                    SELF_CHECK_RULES,
                )
            )
    results = Parallel(n_jobs=threads, verbose=5)(tasks)
    raw, predictions = collect_tasks(results, len(labels))
    summary = summarize(raw, labels, predictions)
    lookup = metric_lookup(summary)
    champion_key = f"champion_old:{ORDINAL_COMBINER}:argmax"
    stack6_key = f"stack6_old:{ORDINAL_COMBINER}:{multiplier_rule(0.01)}"
    champion_mean = float(lookup[(champion_key, "argmax")]["row_cv_mean"])
    stack6_mean = float(lookup[(stack6_key, multiplier_rule(0.01))]["row_cv_mean"])
    champion_pooled = macro_f1(labels, predictions[champion_key])
    checks = {
        "champion_mean": {
            "actual": champion_mean,
            "expected": CHAMPION_MEAN,
            "passed": abs(champion_mean - CHAMPION_MEAN) < 1e-10,
        },
        "stack6_multiplier_mean": {
            "actual": stack6_mean,
            "expected": STACK6_MULTIPLIER_MEAN,
            "passed": abs(stack6_mean - STACK6_MULTIPLIER_MEAN) < 1e-10,
        },
        "champion_pooled": {
            "actual": float(champion_pooled),
            "expected": CHAMPION_POOLED,
            "passed": abs(champion_pooled - CHAMPION_POOLED) < 1e-10,
        },
    }
    result = {
        "status": "passed" if all(row["passed"] for row in checks.values()) else "failed",
        "checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
        "threads": threads,
        "rules": SELF_CHECK_RULES,
    }
    overnight.json_write(
        overnight.preflight_root() / "evaluation_self_check.json", result
    )
    emit(f"evaluation self-check: {result}")
    if result["status"] != "passed":
        raise RuntimeError(f"evaluation reference reproduction failed: {checks}")
    return result


def format_value(value: Any, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def selected_row(
    summary: pd.DataFrame,
    rule: str,
    *,
    model: str | None = None,
    subset: str | None = None,
    combiner: str | None = None,
) -> pd.Series | None:
    selected = summary[summary["rule"] == rule]
    if model is not None:
        selected = selected[
            (selected["section"] == "individual") & (selected["model"] == model)
        ]
    else:
        selected = selected[
            (selected["section"] == "ensemble")
            & (selected["subset"] == subset)
            & (selected["combiner"] == combiner)
        ]
    return None if selected.empty else selected.iloc[0]


def summary_cell(
    summary: pd.DataFrame,
    rule: str,
    *,
    model: str | None = None,
    subset: str | None = None,
    combiner: str | None = None,
) -> str:
    row = selected_row(summary, rule, model=model, subset=subset, combiner=combiner)
    if row is None:
        return "—"
    return f"{row['row_cv_mean']:.6f} ± {row['row_cv_std']:.6f}"


def gap_cell(
    summary: pd.DataFrame,
    rule: str,
    *,
    model: str | None = None,
    subset: str | None = None,
    combiner: str | None = None,
) -> str:
    row = selected_row(summary, rule, model=model, subset=subset, combiner=combiner)
    return "—" if row is None else f"{row['generalization_gap']:+.6f}"


def write_report(
    summary: pd.DataFrame,
    per_band: pd.DataFrame,
    best_config: str,
    best_row: pd.Series,
    run_state: dict[str, Any],
    excluded: dict[str, str],
    old_verification: dict[str, Any],
    protocol: dict[str, Any],
) -> None:
    individual_models = list(dict.fromkeys(summary.loc[summary["section"] == "individual", "model"]))
    individual_rows = []
    for model in individual_models:
        selected = summary[(summary["section"] == "individual") & (summary["model"] == model)]
        frozen = selected.iloc[0]
        individual_rows.append(
            [
                model,
                f"{frozen['frozen_15_fold_argmax_mean']:.6f} ± {frozen['frozen_15_fold_argmax_std']:.6f}",
                *[summary_cell(summary, rule, model=model) for rule in ALL_RULES],
                gap_cell(summary, multiplier_rule(0.01), model=model),
            ]
        )
    individual_headers = [
        "Modelo",
        "15 folds argmax",
        "Row-CV argmax",
        "+ordinal",
        *[f"L2={value:g}" for value in MULTIPLIER_REGULARIZATIONS],
        "+prior",
        "Gap L2=0.01",
    ]

    ensemble_rows = []
    ensemble_keys = summary.loc[summary["section"] == "ensemble", ["subset", "combiner"]].drop_duplicates()
    for key in ensemble_keys.itertuples(index=False):
        subset, combiner = key.subset, key.combiner
        ensemble_rows.append(
            [
                subset,
                combiner,
                *[
                    summary_cell(summary, rule, subset=subset, combiner=combiner)
                    for rule in ALL_RULES
                ],
                gap_cell(
                    summary,
                    multiplier_rule(0.01),
                    subset=subset,
                    combiner=combiner,
                ),
            ]
        )
    ensemble_headers = [
        "Subconjunto",
        "Combinador",
        "Argmax",
        "+ordinal",
        *[f"L2={value:g}" for value in MULTIPLIER_REGULARIZATIONS],
        "+prior",
        "Gap L2=0.01",
    ]

    band_rows = []
    for row in per_band.itertuples(index=False):
        band = int(row.band)
        label = f"**{band}**" if band in CRITICAL_BANDS else str(band)
        confusion = (
            "—"
            if int(row.most_confused_band) < 0
            else f"{int(row.most_confused_band)} ({int(row.most_confused_count)})"
        )
        band_rows.append(
            [
                label,
                int(row.support),
                format_value(row.f1),
                format_value(row.precision),
                format_value(row.recall),
                format_value(row.adjacent_error_rate),
                confusion,
                format_value(row.champion_f1),
                format_value(row.delta_f1_vs_champion),
            ]
        )

    block_rows = []
    for block in run_state.get("blocks", []):
        active_seconds = block.get("elapsed_seconds")
        wall_seconds = block.get("wall_elapsed_seconds", active_seconds)
        block_rows.append(
            [
                block.get("model"),
                block.get("status"),
                "—" if active_seconds is None else format_value(active_seconds / 60.0, 2),
                "—" if wall_seconds is None else format_value(wall_seconds / 60.0, 2),
                block.get("returncode", "—"),
                format_value(block.get("ram_min_available_gib"), 2),
            ]
        )
    interruption = run_state.get("wall_clock_interruption")
    interruption_note = ""
    if interruption:
        interruption_note = (
            f"\n**Interrupção de wall-clock:** {interruption.get('reason')} "
            f"Paragem registada em `{interruption.get('stopped_utc')}`; "
            f"duração de parede {interruption.get('wall_seconds', 0.0) / 3600.0:.6f} h.\n"
        )
    champion_key = f"champion_old:{ORDINAL_COMBINER}:argmax"
    stack6_key = f"stack6_old:{ORDINAL_COMBINER}:{multiplier_rule(0.01)}"
    champion_row = summary[summary["config_id"] == champion_key].iloc[0]
    stack6_row = summary[summary["config_id"] == stack6_key].iloc[0]
    report = f"""# Relatório matinal — suite noturna de Target Encoding

**Nenhuma submissão Kaggle foi gerada ou enviada.** A avaliação usa apenas contratos homogéneos de 15 folds (3 repetições × 5). Os combinadores e pós-processamentos são ajustados em 80% das linhas e pontuados nas 20% nunca vistas.

## Execução e proteção de RAM

{markdown_table(["Bloco", "Estado", "Minutos ativos", "Minutos parede", "Código", "RAM mínima disponível (GiB)"], block_rows)}
{interruption_note}
Verificação dos contratos antigos: **{old_verification.get('status')}** ({old_verification.get('checked', 0)} ficheiros). Estado no início da avaliação: **{run_state.get('status', 'standalone')}**.

## Resultados individuais

{markdown_table(individual_headers, individual_rows)}

## Ensembles

Referências reproduzidas: Champion argmax = **{champion_row['row_cv_mean']:.9f} ± {champion_row['row_cv_std']:.9f}** (recorde {CHAMPION_MEAN:.9f} ± {CHAMPION_STD:.9f}); Stack6 + multiplicadores L2=0.01 = **{stack6_row['row_cv_mean']:.9f} ± {stack6_row['row_cv_std']:.9f}** (recorde {STACK6_MULTIPLIER_MEAN:.9f} ± {STACK6_MULTIPLIER_STD:.9f}).

{markdown_table(ensemble_headers, ensemble_rows)}

A coluna `Gap L2=0.01` é F1 de treino menos F1 de avaliação; os gaps de todas as regras estão no CSV. O sweep de L2 é uma tabela direta no mesmo row-CV, não uma seleção aninhada de hiperparâmetros.

## Melhor configuração e diagnóstico por banda

Configuração selecionada pelo maior F1 médio no row-CV: **`{best_config}`**, com {best_row['row_cv_mean']:.6f} ± {best_row['row_cv_std']:.6f} e pooled {best_row['pooled_macro_f1']:.6f}. Esta seleção reutiliza a mesma tabela de avaliação e é, portanto, **exploratória**, não uma estimativa aninhada de generalização.

{markdown_table(["Banda", "Suporte", "F1", "Precision", "Recall", "Erro adjacente", "Principal confusão", "F1 Champion", "Δ vs Champion"], band_rows)}

O F1 pooled do Champion reproduzido é {protocol['champion_pooled']:.9f} (referência {CHAMPION_POOLED:.9f}). As bandas 1, 4, 13, 14 e 15 estão destacadas a negrito.

## Contratos excluídos e limites do protocolo

{markdown_table(["Modelo TE", "Motivo de exclusão"], [[model, reason] for model, reason in excluded.items()]) if excluded else "Todos os cinco contratos TE estão válidos e incluídos."}

A avaliação é honesta para combinadores e pós-processamento sobre matriz(es) OOF fixas; não volta a treinar os modelos base dentro de cada row-fold. O `+prior_matching` ajusta rácios entre priors alvo e priors esperados, mais um boost comum às bandas 1, 4 e 15, usando apenas as linhas de treino de cada fold.

## Artefactos

- `outputs/overnight_te_run.log`
- `outputs/overnight_te_summary.csv`
- `outputs/overnight_te_per_band.csv`
- `outputs/overnight_te_report.md`
- tabelas detalhadas e estado em `outputs/overnight_te_runs/`
"""
    (overnight.OUTPUTS_DIR / "overnight_te_report.md").write_text(report, encoding="utf-8")


def full_evaluation(threads: int, run_state_path: Path | None) -> dict[str, Any]:
    started = time.perf_counter()
    labels = load_labels()
    old_loaded = {name: load_old_contract(name) for name in STACK6_MODELS}
    old_matrices = {name: values[0] for name, values in old_loaded.items()}
    old_metadata = {name: values[1] for name, values in old_loaded.items()}
    new_matrices, new_metadata, excluded = load_new_contracts()
    completed = [model for model in overnight.NEW_MODELS if model in new_matrices]
    matrices = {**old_matrices, **new_matrices}
    metadata = {**old_metadata, **new_metadata}
    individual_models = [*REFERENCE_MODELS, *completed]
    subsets = build_subsets(completed)
    splits = row_splits(labels)
    emit(
        f"full evaluation: individual={individual_models}, subsets={list(subsets)}, "
        f"excluded={excluded}, RAM={overnight.memory_status()}"
    )

    individual_tasks = []
    for model in individual_models:
        for fold, (train_idx, eval_idx) in enumerate(splits):
            individual_tasks.append(
                delayed(individual_task)(
                    model,
                    matrices[model],
                    labels,
                    fold,
                    train_idx,
                    eval_idx,
                    ALL_RULES,
                )
            )
    individual_results = Parallel(n_jobs=threads, verbose=5)(individual_tasks)
    individual_raw, individual_predictions = collect_tasks(individual_results, len(labels))

    ensemble_tasks = []
    for subset, names in subsets.items():
        selected = [matrices[name] for name in names]
        for combiner in (ORDINAL_COMBINER, SOFT_VOTING_COMBINER):
            for fold, (train_idx, eval_idx) in enumerate(splits):
                ensemble_tasks.append(
                    delayed(ensemble_task)(
                        subset,
                        names,
                        selected,
                        labels,
                        combiner,
                        fold,
                        train_idx,
                        eval_idx,
                        ALL_RULES,
                    )
                )
    ensemble_results = Parallel(n_jobs=threads, verbose=5)(ensemble_tasks)
    ensemble_raw, ensemble_predictions = collect_tasks(ensemble_results, len(labels))
    raw = pd.concat([individual_raw, ensemble_raw], ignore_index=True)
    predictions = {**individual_predictions, **ensemble_predictions}
    summary = summarize(raw, labels, predictions)

    frozen = {
        model: frozen_metrics(model, metadata.get(model)) for model in individual_models
    }
    for column in (
        "frozen_15_fold_argmax_mean",
        "frozen_15_fold_argmax_std",
        "frozen_15_fold_argmax_folds",
    ):
        summary[column] = np.nan
        for model, values in frozen.items():
            summary.loc[
                (summary["section"] == "individual") & (summary["model"] == model), column
            ] = values[column]
    summary = summary.sort_values(["section", "config_id", "rule"]).reset_index(drop=True)

    champion_key = f"champion_old:{ORDINAL_COMBINER}:argmax"
    stack6_key = f"stack6_old:{ORDINAL_COMBINER}:{multiplier_rule(0.01)}"
    champion_mean = float(summary.loc[summary["config_id"] == champion_key, "row_cv_mean"].iloc[0])
    stack6_mean = float(summary.loc[summary["config_id"] == stack6_key, "row_cv_mean"].iloc[0])
    champion_pooled = macro_f1(labels, predictions[champion_key])
    if abs(champion_mean - CHAMPION_MEAN) >= 1e-10:
        raise RuntimeError(f"champion reproduction changed: {champion_mean}")
    if abs(stack6_mean - STACK6_MULTIPLIER_MEAN) >= 1e-10:
        raise RuntimeError(f"Stack6 reproduction changed: {stack6_mean}")
    if abs(champion_pooled - CHAMPION_POOLED) >= 1e-10:
        raise RuntimeError(f"champion pooled reproduction changed: {champion_pooled}")

    ensemble_summary = summary[summary["section"] == "ensemble"]
    best_row = ensemble_summary.sort_values(
        ["row_cv_mean", "config_id"], ascending=[False, True]
    ).iloc[0]
    best_config = str(best_row["config_id"])
    best_predictions = predictions[best_config]
    champion_predictions = predictions[champion_key]
    best_bands, best_confusion = per_band_diagnostics(labels, best_predictions)
    champion_bands, champion_confusion = per_band_diagnostics(labels, champion_predictions)
    per_band = best_bands.merge(
        champion_bands[["band", "f1"]], on="band", suffixes=("", "_champion")
    ).rename(columns={"f1_champion": "champion_f1"})
    per_band["delta_f1_vs_champion"] = per_band["f1"] - per_band["champion_f1"]
    per_band["highlight_band"] = per_band["band"].isin(CRITICAL_BANDS)
    per_band["best_config"] = best_config

    evaluation_root = overnight.RUN_ROOT / "evaluation"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    raw.to_csv(evaluation_root / "raw_scores.csv", index=False)
    best_confusion.to_csv(evaluation_root / "best_confusion.csv", index=False)
    champion_confusion.to_csv(evaluation_root / "champion_confusion.csv", index=False)
    summary.to_csv(overnight.OUTPUTS_DIR / "overnight_te_summary.csv", index=False)
    per_band.to_csv(overnight.OUTPUTS_DIR / "overnight_te_per_band.csv", index=False)

    if run_state_path is None:
        default_state = overnight.RUN_ROOT / overnight.RUN_STATE_NAME
        run_state_path = default_state if default_state.exists() else None
    run_state = (
        json.loads(run_state_path.read_text(encoding="utf-8"))
        if run_state_path is not None
        else {"status": "standalone", "blocks": []}
    )
    old_verification = overnight.verify_old_contracts()
    protocol = {
        "status": "completed",
        "created_utc": overnight.utc_now(),
        "elapsed_seconds": time.perf_counter() - started,
        "seed": SEED,
        "row_cv": "StratifiedKFold(5, shuffle=True, random_state=42); fit 80%, score 20%",
        "rules": ALL_RULES,
        "multiplier_regularizations": MULTIPLIER_REGULARIZATIONS,
        "multiplier_params": {"passes": 4, "grid_size": 9, "log_bound": 2.0},
        "ordinal_params": {"passes": 3, "grid_size": 15},
        "soft_voting_params": {"passes": 3, "grid_size": 11},
        "ordinal_stacking": {"window": False, "logit": True, "C": 0.1, "max_iter": 1000},
        "completed_te_models": completed,
        "excluded_te_models": excluded,
        "subsets": subsets,
        "best_config": best_config,
        "best_row": best_row.to_dict(),
        "champion_mean": champion_mean,
        "champion_pooled": float(champion_pooled),
        "stack6_multiplier_mean": stack6_mean,
        "old_contract_verification": old_verification,
        "winner_selection_caveat": "same row-CV table; exploratory, not nested",
        "base_model_caveat": "combiners/post-processing honest over fixed OOF; base models not retrained",
        "kaggle_submission": "not generated or sent",
    }
    overnight.json_write(evaluation_root / "protocol.json", protocol)
    write_report(
        summary,
        per_band,
        best_config,
        best_row,
        run_state,
        excluded,
        old_verification,
        protocol,
    )
    emit(
        f"full evaluation completed in {time.perf_counter() - started:.1f}s; "
        f"best={best_config} mean={best_row['row_cv_mean']:.9f}; "
        f"artifacts={overnight.OUTPUTS_DIR}"
    )
    return protocol


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--run-state", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 1 <= args.threads <= 6:
        raise ValueError("threads must be between 1 and 6")
    if args.self_check:
        evaluation_self_check(args.threads)
    else:
        full_evaluation(args.threads, args.run_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
