"""Publish the Stack6 final submission and report artifacts without training.

The six existing ordinal OOF contracts are evaluated with the same five
row-wise folds used for the published Stack6 record.  The reference metrics
must reproduce before any file is published.  The final combiner and L2=0.01
class multipliers are then fitted on all aggregated OOF rows and applied to
the corresponding test matrices.

New report files use the ``stack6_`` prefix; previous TE-4 artifacts remain
as history.  The 21-row milestone table is updated in place only after a
byte-for-byte TE-4 backup has been staged.  No Kaggle upload is performed:
the user's message contains contradictory upload instructions, so external
submission requires separate explicit confirmation.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import finalize_te as common
import numpy as np
import overnight_te_evaluation as evaluation
import pandas as pd
import run_overnight_te as overnight
from joblib import Parallel, delayed

from daa.ensemble.meta_models import per_band_diagnostics
from daa.evaluation.metrics import macro_f1

STACK6_MODELS = list(evaluation.STACK6_MODELS)
SUBSET = "stack6_old"
COMBINER = evaluation.ORDINAL_COMBINER
RULE = evaluation.multiplier_rule(0.01)
CONFIG_ID = f"{SUBSET}:{COMBINER}:{RULE}"
SUBMISSION_NAME = "sub_final_stack6_ordinal_mult.csv"
MILESTONE_NAME = "project_milestones.csv"
TE4_MILESTONE_BACKUP = "project_milestones_te4.csv"
NEW_REPORT_FILES = (
    "stack6_row_cv_summary.csv",
    "stack6_row_cv_per_fold.csv",
    "stack6_final_per_band.csv",
    "stack6_final_confusion_matrix.csv",
    "stack6_final_oof_predictions.csv",
    "stack6_profile_anomalies.md",
    "stack6_profile_anomalies.csv",
    "stack6_profile_anomaly_summary.csv",
    "stack6_submission_distribution.csv",
    "stack6_submission_sanity.json",
    "stack6_final_fit.json",
    "stack6_final_protocol.json",
    "stack6_final_report.md",
    TE4_MILESTONE_BACKUP,
)


def load_stack6_contracts(
    outputs: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, dict]]:
    """Load and validate exactly the six standard ordinal contracts."""
    matrices: list[np.ndarray] = []
    test_matrices: list[np.ndarray] = []
    metadata: dict[str, dict] = {}
    for name in STACK6_MODELS:
        oof, test, meta = overnight.read_contract_directory(
            outputs / "oof" / name, full=False
        )
        if meta.get("n_repeats") != 3 or meta.get("n_folds") != 15:
            raise ValueError(f"{name}: expected a 3 x 5 contract")
        if oof.shape != (10962, 16) or test.shape != (3655, 16):
            raise ValueError(f"{name}: unexpected shapes {oof.shape}, {test.shape}")
        matrices.append(oof)
        test_matrices.append(test)
        metadata[name] = meta
    return matrices, test_matrices, metadata


def stored_reference(outputs: Path) -> dict[str, Any]:
    """Read the authoritative stored Stack6 winner, not a LaTeX draft."""
    path = outputs / "ordinal_family_evaluation_protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    matches = [
        row
        for row in protocol["winners"]
        if abs(float(row["mean"]) - evaluation.STACK6_MULTIPLIER_MEAN) < 1e-12
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one stored Stack6 reference, got {len(matches)}")
    reference = matches[0]
    if abs(float(reference["std"]) - evaluation.STACK6_MULTIPLIER_STD) >= 1e-12:
        raise ValueError("stored Stack6 standard deviation changed")
    reference["source"] = "outputs/ordinal_family_evaluation_protocol.json"
    return reference


def evaluate_stack6(
    matrices: list[np.ndarray], labels: np.ndarray, threads: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[tuple[str, str], np.ndarray], dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Reproduce the Stack6 row-CV and retain honest row-level diagnostics."""
    splits = evaluation.row_splits(labels)
    tasks = [
        delayed(common.evaluate_fold_task)(
            SUBSET,
            STACK6_MODELS,
            matrices,
            labels,
            COMBINER,
            fold,
            train_idx,
            eval_idx,
        )
        for fold, (train_idx, eval_idx) in enumerate(splits)
    ]
    results = Parallel(n_jobs=threads, verbose=5)(tasks)
    (
        raw,
        predictions,
        raw_confidence,
        adjusted_confidence,
        probability_store,
        fold_store,
    ) = common.collect_evaluation(results, len(labels))
    summary = evaluation.summarize(raw, labels, predictions)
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


def assert_reference(row: pd.Series, reference: dict[str, Any]) -> dict[str, float]:
    """Require exact reproduction of mean, std, pooled, train and gap."""
    actual = {
        "mean": float(row["row_cv_mean"]),
        "std": float(row["row_cv_std"]),
        "pooled": float(row["pooled_macro_f1"]),
        "train_fit_mean": float(row["train_mean"]),
        "generalization_gap": float(row["generalization_gap"]),
    }
    expected = {
        "mean": float(reference["mean"]),
        "std": float(reference["std"]),
        "pooled": float(reference["pooled"]),
        "train_fit_mean": float(reference["train_fit_mean"]),
        "generalization_gap": float(reference["generalization_gap"]),
    }
    differences = {key: actual[key] - expected[key] for key in actual}
    if any(abs(value) >= 1e-10 for value in differences.values()):
        raise RuntimeError(f"Stack6 reference reproduction failed: {differences}")
    return differences


def append_note(old_value: Any, new_note: str) -> str:
    old = "" if pd.isna(old_value) else str(old_value).strip().rstrip(".")
    return f"{old}; {new_note}" if old else new_note


def update_milestones(
    path: Path,
) -> tuple[pd.DataFrame, bytes, list[str], bytes]:
    """Update roles as text so every original numeric field stays byte-identical."""
    original_bytes = path.read_bytes()
    rows = list(csv.reader(io.StringIO(original_bytes.decode("utf-8"), newline="")))
    if not rows:
        raise ValueError("empty milestone table")
    original_header = rows[0]
    data = rows[1:]
    if len(data) != 21 or any(len(row) != len(original_header) for row in data):
        raise ValueError("expected exactly 21 well-formed project milestones")
    original_rows = [row.copy() for row in data]
    column = {name: index for index, name in enumerate(original_header)}
    if "selection_status" in column or "selected_for_submission" in column:
        raise ValueError("milestone selection columns already exist; refusing implicit reuse")
    original_names = [row[column["milestone"]] for row in original_rows]
    if len(set(original_names)) != 21:
        raise ValueError("expected distinct project milestones")

    status_index = len(original_header)
    selected_index = status_index + 1
    header = [*original_header, "selection_status", "selected_for_submission"]
    for row in data:
        row.extend(["HISTORICAL_MILESTONE", "False"])
    marked_notes: set[str] = set()

    def mark(milestone: str, status: str, note: str) -> None:
        matches = [row for row in data if row[column["milestone"]] == milestone]
        if len(matches) != 1:
            raise ValueError(f"milestone not found exactly once: {milestone}")
        row = matches[0]
        row[status_index] = status
        row[column["notes"]] = append_note(row[column["notes"]], note)
        marked_notes.add(milestone)

    mark(
        "Stack6",
        "FINAL_SELECTED",
        "Configuração final selecionada para a submissão e para os artefactos stack6_; "
        "melhor F1 global no row-CV honesto avaliado.",
    )
    stack6_row = next(row for row in data if row[column["milestone"]] == "Stack6")
    stack6_row[selected_index] = "True"
    stack6_row[column["source"]] = "outputs/final_report/stack6_row_cv_summary.csv"
    mark(
        "Champion 3 ordinais",
        "PARSIMONIOUS_MIN_VARIANCE_ALTERNATIVE",
        "Alternativa parcimoniosa de mínima variância: argmax com desvio 0,004246859 "
        "e gap 0,000514100, mas F1 médio inferior ao da Stack6.",
    )
    for milestone, status in (
        ("Melhor te5_clean por F1", "NEGATIVE_ENSEMBLE_RESULT_TE5"),
        ("Melhor te4_clean por F1", "NEGATIVE_ENSEMBLE_RESULT_TE4"),
        ("TE final selecionado", "NEGATIVE_ENSEMBLE_RESULT_TE4_HISTORICAL"),
    ):
        mark(
            milestone,
            status,
            "Resultado negativo em ensemble apesar do ganho individual do TE: "
            "não supera a Stack6; mantido para histórico e ablação.",
        )

    # Only source/notes of explicitly marked rows may differ from the input.
    for old_row, new_row in zip(original_rows, data):
        milestone = old_row[column["milestone"]]
        for index, name in enumerate(original_header):
            if name in {"source", "notes"}:
                continue
            if old_row[index] != new_row[index]:
                raise RuntimeError(f"numeric or identity field changed for {milestone}: {name}")
        if old_row[column["source"]] != new_row[column["source"]] and milestone != "Stack6":
            raise RuntimeError(f"unexpected source change for {milestone}")
        if old_row[column["notes"]] != new_row[column["notes"]] and milestone not in marked_notes:
            raise RuntimeError(f"unexpected note change for {milestone}")

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(data)
    updated_bytes = output.getvalue().encode("utf-8")
    frame = pd.read_csv(io.BytesIO(updated_bytes))
    if frame["milestone"].tolist() != original_names:
        raise RuntimeError("milestone order or identities changed")
    if frame["selected_for_submission"].astype(str).eq("True").sum() != 1:
        raise RuntimeError("exactly one final submission configuration must be marked")
    return frame, original_bytes, original_names, updated_bytes


def write_report(
    path: Path,
    selected: pd.Series,
    reference: dict[str, Any],
    differences: dict[str, float],
    global_metrics: dict[str, Any],
    per_band: pd.DataFrame,
    sanity: dict[str, Any],
    distribution: pd.DataFrame,
    anomaly_summary: dict[str, Any],
    milestones: pd.DataFrame,
) -> None:
    """Write a compact human-readable Stack6 report."""
    band_rows = [
        [
            int(row.band),
            int(row.support),
            common.number(row.precision),
            common.number(row.recall),
            common.number(row.f1),
            common.number(row.adjacent_error_rate),
            int(row.most_confused_band),
            int(row.most_confused_count),
        ]
        for row in per_band.itertuples(index=False)
    ]
    distribution_rows = [
        [
            int(row.band),
            int(row.test_count),
            common.number(row.test_percent, 3),
            common.number(row.oof_honest_percent, 3),
            common.number(row.train_real_percent, 3),
            common.number(row.test_minus_train_pp, 3),
            row.flag or "—",
        ]
        for row in distribution.itertuples(index=False)
    ]
    milestone_rows = [
        [row.milestone, row.selection_status, row.selected_for_submission, row.notes]
        for row in milestones.itertuples(index=False)
        if row.selection_status != "HISTORICAL_MILESTONE"
    ]
    text = f"""# Stack6 — configuração final selecionada

**Sem treino de modelos base e sem upload Kaggle.** Os ficheiros TE-4 anteriores são mantidos como histórico; todos os novos artefactos têm prefixo `stack6_`.

## Reprodução do recorde

Configuração: `{CONFIG_ID}`.

- Row-CV: **{selected['row_cv_mean']:.12f} ± {selected['row_cv_std']:.12f}**.
- Pooled: **{selected['pooled_macro_f1']:.12f}**.
- Treino médio: **{selected['train_mean']:.12f}**.
- Gap: **{selected['generalization_gap']:.12f}**.
- Diferenças face à fonte `{reference['source']}`: `{differences}`.

A reprodução é honesta para combinadores/pós-processamento sobre OOF fixo; os modelos base não são retreinados nos row-folds e a seleção continua exploratória, não aninhada.

## Métricas globais e por banda

- Acerto exato: **{global_metrics['exact_count']}/{global_metrics['n_rows']} = {global_metrics['exact_rate']:.6%}**.
- Acerto dentro de ±1 banda: **{global_metrics['within_one_count']}/{global_metrics['n_rows']} = {global_metrics['within_one_rate']:.6%}**.
- F1 macro pooled: **{global_metrics['pooled_macro_f1']:.12f}**.

{common.markdown_table(['Banda', 'Suporte', 'Precision', 'Recall', 'F1', 'Erro adjacente', 'Principal confusão', 'n'], band_rows)}

## Submissão e distribuição

Estado: **{sanity['status']}**; linhas: **{sanity['row_count']}**; CRLF: **{sanity['crlf_lines']}**; NaN: **{sanity['nan_count']}**; 16 classes: **{sanity['all_16_classes_present']}**.

SHA-256: `{sanity['sha256']}`. Ficheiro: `outputs/submissions/{SUBMISSION_NAME}`. Upload: **não realizado**.

{common.markdown_table(['Banda', 'n teste', 'Teste %', 'OOF Stack6 %', 'Treino real %', 'Teste−treino pp', 'Alerta'], distribution_rows)}

Alertas de distribuição: **{sanity['distribution_flag_count']}**. Colapsos: **{sanity['collapsed_class_count']}**.

## Anomalias de perfil

- Erros `|erro| ≥ 4`: **{anomaly_summary['n_extreme_error_abs_ge_4']}**.
- Alta confiança raw ≥ 0,50: **{anomaly_summary['n_extreme_high_confidence_raw_p_ge_0_50']}**.
- Alta confiança ajustada ≥ 0,50: **{anomaly_summary['n_extreme_high_confidence_adjusted_p_ge_0_50']}**.
- Estudantes séniores / reformados jovens nos erros extremos: **{anomaly_summary['n_extreme_student_senior']} / {anomaly_summary['n_extreme_retired_young']}**.
- Erros extremos que cruzam 8↔9: **{anomaly_summary['n_extreme_crosses_55_boundary']}**.
- Inconsistências estruturais 55+ em bandas 0–8 / homens em PA7 ou PA8: **{anomaly_summary['n_structural_55plus_module_under55']} / {anomaly_summary['n_structural_male_pa7_or_pa8_valid']}**.

Cinco exemplos anonimizados e os perfis completos estão em `stack6_profile_anomalies.md` e `stack6_profile_anomalies.csv`.

## Marcos com papel explícito

{common.markdown_table(['Marco', 'Estado', 'Submissão', 'Nota'], milestone_rows)}

O CSV `project_milestones.csv` conserva as 21 linhas; `project_milestones_te4.csv` preserva a versão TE-4 byte-a-byte.
"""
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 6:
        raise ValueError("threads must be between 1 and 6")
    outputs = Path(os.environ.get("DAA_OUTPUT_DIR", ROOT / "outputs"))
    report_dir = outputs / "final_report"
    milestone_path = report_dir / MILESTONE_NAME
    submission_path = outputs / "submissions" / SUBMISSION_NAME
    if not milestone_path.exists():
        raise FileNotFoundError(milestone_path)
    if submission_path.exists():
        raise FileExistsError(f"refusing to overwrite {submission_path}")
    for name in NEW_REPORT_FILES:
        if (report_dir / name).exists():
            raise FileExistsError(f"refusing to overwrite {report_dir / name}")

    contract_hashes_before = common.hash_files_under(outputs / "oof")
    if len(contract_hashes_before) != 60:
        raise ValueError(f"expected 60 OOF files, got {len(contract_hashes_before)}")
    old_submission_hashes = common.hash_files_under(outputs / "submissions")
    old_report_hashes = {
        path.name: common.sha256_file(path)
        for path in report_dir.iterdir()
        if path.is_file()
    }
    staging = Path(tempfile.mkdtemp(prefix=".finalize_stack6_", dir=outputs))
    published_paths: list[Path] = []
    milestone_replaced = False
    original_milestone_bytes = b""
    try:
        matrices, test_matrices, metadata = load_stack6_contracts(outputs)
        labels = evaluation.load_labels()
        reference = stored_reference(outputs)
        (
            summary,
            raw,
            predictions,
            raw_confidence,
            adjusted_confidence,
            probability_store,
            fold_store,
            _splits,
        ) = evaluate_stack6(matrices, labels, args.threads)
        selected = common.one_row(summary, config_id=CONFIG_ID)
        differences = assert_reference(selected, reference)

        honest_predictions = predictions[CONFIG_ID].astype(np.int64)
        honest_folds = fold_store[CONFIG_ID].astype(np.int64)
        honest_raw_confidence = raw_confidence[CONFIG_ID]
        honest_adjusted_confidence = adjusted_confidence[CONFIG_ID]
        honest_probabilities = probability_store[(SUBSET, COMBINER)]
        if not np.allclose(honest_probabilities.sum(axis=1), 1.0):
            raise RuntimeError("honest Stack6 probabilities are not normalized")

        # Fit only now, after the reference has reproduced exactly.
        full_oof_probs, test_probs, combiner_details = common.fit_combiner(
            COMBINER, matrices, test_matrices, labels
        )
        final_rule = evaluation.fit_rules(
            full_oof_probs, test_probs, labels, (RULE,)
        )[RULE]
        test_predictions = np.asarray(final_rule["eval"], dtype=np.int64)
        full_fit_predictions = np.asarray(final_rule["train"], dtype=np.int64)
        serialized_submission = common.submission_bytes(test_predictions)
        sanity, distribution = common.validate_submission(
            serialized_submission,
            test_predictions,
            honest_predictions,
            labels,
            ROOT / "data" / "example_submission_10.csv",
            common.TEST_PATH,
        )
        flagged = distribution[distribution["flag"].ne("")]
        sanity["distribution_flag_count"] = len(flagged)
        sanity["collapsed_class_count"] = int((distribution["test_count"] == 0).sum())
        sanity["distribution_flags"] = flagged[["band", "flag"]].to_dict("records")
        sanity["no_collapses_or_anomalous_deviations"] = bool(len(flagged) == 0)
        if not sanity["no_collapses_or_anomalous_deviations"]:
            raise RuntimeError(f"distribution requires review: {sanity['distribution_flags']}")

        per_band, confusion = per_band_diagnostics(labels, honest_predictions)
        per_band.insert(0, "config_id", CONFIG_ID)
        exact_count = int((honest_predictions == labels).sum())
        within_one_count = int((np.abs(honest_predictions - labels) <= 1).sum())
        global_metrics = {
            "config_id": CONFIG_ID,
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
        prediction_frame = pd.DataFrame(
            {
                "config_id": CONFIG_ID,
                "row_index": np.arange(len(labels), dtype=int),
                "fold": honest_folds,
                "y_true": labels,
                "y_pred": honest_predictions,
                "abs_error": np.abs(honest_predictions - labels),
                "p_pred_raw": honest_raw_confidence,
                "p_pred_adjusted": honest_adjusted_confidence,
            }
        )
        anomalies, anomaly_summary_frame, anomaly_summary, anomaly_markdown = common.build_anomalies(
            outputs,
            labels,
            honest_predictions,
            honest_folds,
            honest_raw_confidence,
            honest_adjusted_confidence,
        )
        anomalies.insert(0, "config_id", CONFIG_ID)
        anomaly_summary["config_id"] = CONFIG_ID
        old_heading = "# Anomalias de perfil — campeão TE selecionado"
        new_heading = "# Anomalias de perfil — Stack6 + ordinal stacking + multiplicadores L2=0,01"
        if old_heading not in anomaly_markdown:
            raise RuntimeError("unexpected anomaly report heading")
        anomaly_markdown = anomaly_markdown.replace(old_heading, new_heading, 1)
        (
            milestones,
            original_milestone_bytes,
            _original_names,
            updated_milestone_bytes,
        ) = update_milestones(milestone_path)

        final_fit = {
            "config_id": CONFIG_ID,
            "models": STACK6_MODELS,
            "fit_rows": "100% of aggregated OOF rows",
            "combiner": COMBINER,
            "combiner_details": combiner_details,
            "seed": 42,
            "rule": RULE,
            "postprocessing_details": final_rule["details"],
            "full_oof_fit_macro_f1_not_honest": float(
                macro_f1(labels, full_fit_predictions)
            ),
            "test_prediction_counts": {
                str(key): int(value)
                for key, value in pd.Series(test_predictions)
                .value_counts()
                .sort_index()
                .items()
            },
        }
        protocol = {
            "status": "completed",
            "created_utc": common.utc_now(),
            "base_model_training": "none; six existing OOF contracts only",
            "models": STACK6_MODELS,
            "config_id": CONFIG_ID,
            "combiner": COMBINER,
            "rule": RULE,
            "row_cv": "StratifiedKFold(5, shuffle=True, random_state=42); fit 80%, score untouched 20% by rows",
            "reference": reference,
            "reference_differences": differences,
            "selected_metrics": {
                "row_cv_mean": float(selected["row_cv_mean"]),
                "row_cv_std": float(selected["row_cv_std"]),
                "pooled_macro_f1": float(selected["pooled_macro_f1"]),
                "train_mean": float(selected["train_mean"]),
                "generalization_gap": float(selected["generalization_gap"]),
            },
            "global_metrics": global_metrics,
            "final_fit": final_fit,
            "submission_sanity": sanity,
            "anomaly_summary": anomaly_summary,
            "contract_metadata": {
                name: {
                    "git_sha": meta.get("git_sha"),
                    "n_train": meta.get("n_train"),
                    "n_test": meta.get("n_test"),
                }
                for name, meta in metadata.items()
            },
            "history": "Previous TE-4 files retained; new artifacts use stack6_ prefix; TE-4 milestones backed up byte-for-byte.",
            "kaggle_upload": "not performed; contradictory user instructions require separate explicit confirmation",
            "winner_selection_caveat": "fixed OOF row-CV is honest for combiners/post-processing, not nested base-model retraining or model-selection estimation",
        }

        # Stage every new file and the updated milestone table before publishing.
        summary.to_csv(staging / "stack6_row_cv_summary.csv", index=False, float_format="%.17g")
        raw.to_csv(staging / "stack6_row_cv_per_fold.csv", index=False, float_format="%.17g")
        per_band.to_csv(staging / "stack6_final_per_band.csv", index=False, float_format="%.17g")
        confusion.to_csv(staging / "stack6_final_confusion_matrix.csv", index=False)
        prediction_frame.to_csv(
            staging / "stack6_final_oof_predictions.csv", index=False, float_format="%.17g"
        )
        anomalies.to_csv(
            staging / "stack6_profile_anomalies.csv", index=False, float_format="%.17g"
        )
        anomaly_summary_frame.to_csv(
            staging / "stack6_profile_anomaly_summary.csv", index=False, float_format="%.17g"
        )
        distribution.to_csv(
            staging / "stack6_submission_distribution.csv", index=False, float_format="%.17g"
        )
        common.write_json(staging / "stack6_submission_sanity.json", sanity)
        common.write_json(staging / "stack6_final_fit.json", final_fit)
        common.write_json(staging / "stack6_final_protocol.json", protocol)
        (staging / "stack6_profile_anomalies.md").write_text(
            anomaly_markdown, encoding="utf-8"
        )
        (staging / MILESTONE_NAME).write_bytes(updated_milestone_bytes)
        (staging / TE4_MILESTONE_BACKUP).write_bytes(original_milestone_bytes)
        write_report(
            staging / "stack6_final_report.md",
            selected,
            reference,
            differences,
            global_metrics,
            per_band,
            sanity,
            distribution,
            anomaly_summary,
            milestones,
        )
        staged_submission = staging / SUBMISSION_NAME
        staged_submission.write_bytes(serialized_submission)
        if common.sha256_file(staged_submission) != sanity["sha256"]:
            raise RuntimeError("staged Stack6 submission hash mismatch")

        # Verify all pre-existing inputs before publishing anything.
        if common.hash_files_under(outputs / "oof") != contract_hashes_before:
            raise RuntimeError("an OOF contract changed during Stack6 finalization")
        if common.hash_files_under(outputs / "submissions") != old_submission_hashes:
            raise RuntimeError("an old submission changed during Stack6 finalization")
        for name, digest in old_report_hashes.items():
            if name != MILESTONE_NAME and common.sha256_file(report_dir / name) != digest:
                raise RuntimeError(f"a previous TE-4 artifact changed: {name}")

        # Publish new files only; the sole intentional replacement is milestones.
        for name in NEW_REPORT_FILES:
            destination = report_dir / name
            (staging / name).rename(destination)
            published_paths.append(destination)
        os.replace(staging / MILESTONE_NAME, milestone_path)
        milestone_replaced = True
        staged_submission.rename(submission_path)
        published_paths.append(submission_path)

        # Post-publish verification, including the intentional milestone update.
        if common.hash_files_under(outputs / "oof") != contract_hashes_before:
            raise RuntimeError("OOF hash mismatch after publication")
        current_old_submissions = {
            key: value
            for key, value in common.hash_files_under(outputs / "submissions").items()
            if key != f"submissions/{SUBMISSION_NAME}"
        }
        if current_old_submissions != old_submission_hashes:
            raise RuntimeError("old submission hash mismatch after publication")
        for name, digest in old_report_hashes.items():
            if name != MILESTONE_NAME and common.sha256_file(report_dir / name) != digest:
                raise RuntimeError(f"TE-4 artifact mismatch after publication: {name}")
        if (report_dir / TE4_MILESTONE_BACKUP).read_bytes() != original_milestone_bytes:
            raise RuntimeError("TE-4 milestone backup differs from the original")
        if len(pd.read_csv(milestone_path)) != 21:
            raise RuntimeError("updated milestone table does not have 21 rows")
        if common.sha256_file(submission_path) != sanity["sha256"]:
            raise RuntimeError("published submission hash mismatch")

        print("REFERENCE_REPRODUCED", json.dumps(common.json_safe(differences)))
        print("SELECTED", CONFIG_ID)
        print(
            "METRICS",
            f"{selected['row_cv_mean']:.12f} ± {selected['row_cv_std']:.12f}",
            f"pooled={selected['pooled_macro_f1']:.12f}",
            f"gap={selected['generalization_gap']:.12f}",
        )
        print("SUBMISSION", submission_path, json.dumps(common.json_safe(sanity), ensure_ascii=False))
        print("GLOBAL", json.dumps(common.json_safe(global_metrics), ensure_ascii=False))
        print("ANOMALIES", json.dumps(common.json_safe(anomaly_summary), ensure_ascii=False))
        print("ARTIFACTS", report_dir)
        return 0
    except Exception:
        # Roll back only files created by this run; restore the one authorized replacement.
        if milestone_replaced:
            milestone_path.write_bytes(original_milestone_bytes)
        for path in reversed(published_paths):
            if path.exists():
                path.unlink()
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    raise SystemExit(main())
