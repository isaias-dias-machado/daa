"""CPU-light directed EDA for the winning ensemble's failing age bands.

Sections: ``excluded`` (raw-column audit), ``sex`` (SEX-stratified response
scan), and ``hard`` (local MI/separation rankings). No model is fitted. MI
rankings are exploratory in-sample diagnostics, not honest CV scores.

Usage::
    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
      .venv/bin/python scripts/hard_bands_eda.py --section all

Existing outputs are never overwritten. Numeric MI inputs use at most ten
quantile bins per local subset; nominal inputs are factorized with missing as
a category. Five target shuffles estimate the MI noise floor.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from daa.config import OUTPUTS_DIR, SEED, TEST_PATH, TRAIN_PATH
from daa.data import (
    EXPLICIT_DROPS,
    ID_COLUMNS,
    TARGET,
    WEIGHT_COLUMN,
    explicit_spec,
    infer_column_spec,
    load_test,
    load_train,
)
from daa.features.engineered import DIFFICULTY_ORDER, add_engineered_features
from daa.features.recode import FLAG_SUFFIX
from daa.features.selection import resolve_feature_set

N_CLASSES = 16
JUMP_THRESHOLD = 0.15
LOW_SUPPORT_ROWS = 30
LOW_SUPPORT_CATEGORY = 5
MI_SHUFFLES = 5
MI_NUMERIC_BINS = 10
MISSING_LEVEL = "__MISSING__"
NOT_APPLICABLE = "Não aplicável"
NO_ANSWER = "Sem resposta"
FOCUS_BANDS = frozenset({1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15})
EXCLUSION_REASONS = {
    "REFYEAR": "Explicit admin drop: interview year, not a person-level attribute.",
    "REFMONTH": "Explicit admin drop: interview month, not a person-level attribute.",
    "IN13": "Explicit drop: almost entirely Não aplicável; only seven informative train rows.",
    "AC1A": "Explicit drop: rare Sim/Sem resposta levels; audit only.",
}
SCAN_OUTPUT_COLUMNS = [
    "sex", "column", "transition", "band_k", "band_k_plus_1", "metric", "rule", "category",
    "rate_band_k", "rate_band_k_plus_1", "jump", "abs_jump", "support_band_k",
    "support_band_k_plus_1", "count_band_k", "count_band_k_plus_1", "modal_band_k",
    "modal_band_k_plus_1", "focus_zone", "touches_focus", "low_support",
    "in_selected_40", "note",
]
HARD_OUTPUT_COLUMNS = [
    "ranking", "zone", "target_definition", "feature_kind", "rank", "feature",
    "source_columns", "candidate_description", "n_rows", "n_classes",
    "min_class_support", "n_unique", "min_category_support", "mi_raw", "mi_noise",
    "mi_noise_std", "mi_adjusted", "separation_metric", "separation_value",
    "separation_p", "direction", "class_summaries", "suggested_feature",
]


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _category_values(series: pd.Series) -> pd.Series:
    return series.map(lambda value: MISSING_LEVEL if _is_missing(value) else str(value))


def _markdown_value(value: Any) -> str:
    if value is None or (not isinstance(value, (list, tuple, dict)) and _is_missing(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6f}"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    text = str(value).replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= 500 else text[:497] + "..."


def _markdown_table(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    selected = frame.loc[:, columns] if columns is not None else frame
    lines = [
        "| " + " | ".join(map(str, selected.columns)) + " |",
        "| " + " | ".join("---" for _ in selected.columns) + " |",
    ]
    for row in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_markdown_value(value) for value in row) + " |")
    return "\n".join(lines)


def _ensure_outputs_absent(paths: list[Path]) -> None:
    for path in paths:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {path}")


def _write_section(csv_path: Path, markdown_path: Path, table: pd.DataFrame, markdown: str) -> None:
    _ensure_outputs_absent([csv_path, markdown_path])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    markdown_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")


def _load_inputs() -> dict[str, Any]:
    raw_train = pd.read_csv(TRAIN_PATH, low_memory=False)
    raw_test = pd.read_csv(TEST_PATH, low_memory=False)
    X, y = load_train()
    X_test, row_ids = load_test()
    spec = explicit_spec(infer_column_spec(X))
    selected = set(resolve_feature_set("selected", spec, target=y))
    return {
        "raw_train": raw_train, "raw_test": raw_test, "X": X,
        "y": y.reset_index(drop=True), "X_test": X_test, "row_ids": row_ids,
        "spec": spec, "selected": selected,
    }


# 2A: excluded/raw-column audit


def _column_role(column: str, raw_train: pd.DataFrame, raw_test: pd.DataFrame) -> tuple[str, str]:
    if column == TARGET:
        return "target", "AGE_RANGE is the prediction target and is absent from test by design."
    if column in ID_COLUMNS:
        return "identifier", "Unique identifier; excluded and not interpreted as a predictor."
    if column == WEIGHT_COLUMN:
        return "survey weight", "WGT is not present in the current raw train or test files."
    if column in EXPLICIT_DROPS:
        return "explicit preprocessing drop", EXCLUSION_REASONS[column]
    if column.endswith(FLAG_SUFFIX):
        return "derived constant flag", "Derived recoding companion excluded because it is constant in train."
    if ((column in raw_train and raw_train[column].nunique(dropna=False) <= 1)
            or (column in raw_test and raw_test[column].nunique(dropna=False) <= 1)):
        return "constant inferred drop", "Constant in at least one current raw frame; no usable variation."
    return "other excluded column", "Present in raw data but outside the explicit 255-input specification."


def _level_summary(series: pd.Series | None, limit: int = 8) -> str:
    if series is None:
        return ""
    counts = series.value_counts(dropna=False).head(limit)
    return "; ".join(f"{level!s}:{int(count)}" for level, count in counts.items())


def _distribution_metrics(column: str, train_series: pd.Series | None,
                          test_series: pd.Series | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "train_n": 0 if train_series is None else len(train_series),
        "test_n": 0 if test_series is None else len(test_series),
        "train_missing_rate": np.nan if train_series is None else float(train_series.isna().mean()),
        "test_missing_rate": np.nan if test_series is None else float(test_series.isna().mean()),
        "train_nunique": np.nan if train_series is None else int(train_series.nunique(dropna=False)),
        "test_nunique": np.nan if test_series is None else int(test_series.nunique(dropna=False)),
        "train_levels": _level_summary(train_series), "test_levels": _level_summary(test_series),
        "drift_metric": "", "drift_value": np.nan, "drift_p": np.nan,
        "max_category_difference_pp": np.nan, "train_only_levels": "",
        "test_only_levels": "", "id_overlap": np.nan, "distribution_status": "",
    }
    if train_series is None and test_series is None:
        result["distribution_status"] = "absent from both current files"
        return result
    if train_series is None or test_series is None:
        result["distribution_status"] = "present in only one frame"
        return result
    if column in ID_COLUMNS:
        overlap = len(set(train_series.dropna()) & set(test_series.dropna()))
        result.update(drift_metric="ID overlap count", drift_value=float(overlap),
                      id_overlap=float(overlap),
                      distribution_status="identifiers: distribution association not interpreted")
        return result
    if pd.api.types.is_numeric_dtype(train_series) and pd.api.types.is_numeric_dtype(test_series):
        train_values = pd.to_numeric(train_series, errors="coerce").to_numpy(dtype=float)
        test_values = pd.to_numeric(test_series, errors="coerce").to_numpy(dtype=float)
        train_values = train_values[np.isfinite(train_values)]
        test_values = test_values[np.isfinite(test_values)]
        result.update(
            train_mean=float(np.mean(train_values)) if len(train_values) else np.nan,
            test_mean=float(np.mean(test_values)) if len(test_values) else np.nan,
            train_median=float(np.median(train_values)) if len(train_values) else np.nan,
            test_median=float(np.median(test_values)) if len(test_values) else np.nan,
        )
        if len(train_values) and len(test_values):
            ks = stats.ks_2samp(train_values, test_values, alternative="two-sided", method="auto")
            result.update(drift_metric="KS statistic", drift_value=float(ks.statistic),
                          drift_p=float(ks.pvalue), distribution_status="numeric complete cases")
        else:
            result["distribution_status"] = "no finite numeric values in at least one frame"
        return result
    train_categories = _category_values(train_series)
    test_categories = _category_values(test_series)
    train_counts = train_categories.value_counts(normalize=True)
    test_counts = test_categories.value_counts(normalize=True)
    levels = sorted(set(train_counts.index) | set(test_counts.index))
    differences = (train_counts.reindex(levels, fill_value=0.0)
                   - test_counts.reindex(levels, fill_value=0.0)).abs()
    train_levels = set(train_categories.unique())
    test_levels = set(test_categories.unique())
    result.update(
        drift_metric="total variation distance", drift_value=float(0.5 * differences.sum()),
        max_category_difference_pp=float(100 * differences.max()) if len(differences) else 0.0,
        train_only_levels=";".join(sorted(train_levels - test_levels))[:500],
        test_only_levels=";".join(sorted(test_levels - train_levels))[:500],
        distribution_status="categorical proportions, missing retained as a level",
    )
    return result


def _cramers_v(table: pd.DataFrame) -> tuple[float, float, float, float]:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0, np.nan, np.nan, np.nan
    chi2, p_value, _dof, expected = stats.chi2_contingency(table.to_numpy(), correction=False)
    n_rows = float(table.to_numpy().sum())
    if n_rows <= 1:
        return 0.0, float(p_value), float(expected.min()), float((expected < 5).mean())
    row_count, column_count = table.shape
    phi2 = float(chi2) / n_rows
    phi2_corrected = max(0.0, phi2 - ((column_count - 1) * (row_count - 1)) / (n_rows - 1))
    corrected_rows = row_count - ((row_count - 1) ** 2) / (n_rows - 1)
    corrected_columns = column_count - ((column_count - 1) ** 2) / (n_rows - 1)
    denominator = min(corrected_rows - 1, corrected_columns - 1)
    value = float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0
    return value, float(p_value), float(expected.min()), float((expected < 5).mean())


def _association_metrics(column: str, series: pd.Series | None, target: pd.Series,
                         mask: np.ndarray, role: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n": int(mask.sum()), "n_classes": int(target.loc[mask].nunique()), "n_complete": 0,
        "mi": np.nan, "cramers_v": np.nan, "association_p": np.nan, "kw_h": np.nan,
        "kw_p": np.nan, "expected_min": np.nan, "expected_sparse_share": np.nan,
        "metric_used": "", "association_status": "",
    }
    if series is None:
        result["association_status"] = "not computable: column absent"
        return result
    if role in {"identifier", "target"}:
        result["association_status"] = f"not interpreted: {role}"
        return result
    values = series.iloc[np.flatnonzero(mask)].reset_index(drop=True)
    labels = target.loc[mask].reset_index(drop=True).to_numpy(dtype=np.int64)
    result["n_complete"] = len(values)
    if len(values) == 0 or len(np.unique(labels)) < 2:
        result["association_status"] = "not computable: fewer than two target classes"
        return result
    if values.nunique(dropna=False) <= 1:
        numeric = pd.api.types.is_numeric_dtype(values)
        result.update(mi=0.0, cramers_v=np.nan if numeric else 0.0,
                      kw_h=0.0 if numeric else np.nan, metric_used="constant column",
                      association_status="constant within this zone")
        return result
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(numeric)
        numeric, numeric_labels = numeric[finite], labels[finite]
        result["n_complete"] = len(numeric)
        if len(numeric) == 0 or len(np.unique(numeric_labels)) < 2 or len(np.unique(numeric)) < 2:
            result["association_status"] = "not computable: insufficient finite numeric variation"
            return result
        mi = mutual_info_classif(numeric.reshape(-1, 1), numeric_labels,
                                 discrete_features=False, random_state=SEED)[0]
        groups = [numeric[numeric_labels == label] for label in np.unique(numeric_labels)]
        groups = [group for group in groups if len(group)]
        try:
            kw = stats.kruskal(*groups)
            kw_h, kw_p = float(kw.statistic), float(kw.pvalue)
        except ValueError:
            kw_h, kw_p = np.nan, np.nan
        result.update(mi=float(mi), kw_h=kw_h, kw_p=kw_p, association_p=kw_p,
                      metric_used="continuous MI + Kruskal-Wallis (complete cases)",
                      association_status="ok")
        return result
    categories = _category_values(values)
    codes, _unique = pd.factorize(categories, sort=False)
    mi = mutual_info_classif(codes.reshape(-1, 1), labels, discrete_features=True,
                             random_state=SEED)[0]
    table = pd.crosstab(categories, labels)
    cramers_v, p_value, expected_min, sparse_share = _cramers_v(table)
    result.update(mi=float(mi), cramers_v=cramers_v, association_p=p_value,
                  expected_min=expected_min, expected_sparse_share=sparse_share,
                  metric_used="discrete MI + bias-corrected Cramér's V (missing as level)",
                  association_status="ok; sparse expected cells caution" if sparse_share > 0.2 else "ok")
    return result


def _format_association(row: pd.Series, prefix: str) -> str:
    status = row.get(f"{prefix}_association_status", "")
    if not status or str(status).startswith("not"):
        return str(status)
    parts = []
    if pd.notna(row.get(f"{prefix}_mi", np.nan)):
        parts.append(f"MI={row[f'{prefix}_mi']:.4f}")
    if pd.notna(row.get(f"{prefix}_cramers_v", np.nan)):
        parts.append(f"V={row[f'{prefix}_cramers_v']:.4f}")
    if pd.notna(row.get(f"{prefix}_kw_h", np.nan)):
        parts.append(f"KW H={row[f'{prefix}_kw_h']:.4f}")
    if pd.notna(row.get(f"{prefix}_association_p", np.nan)):
        parts.append(f"p={row[f'{prefix}_association_p']:.3g}")
    return "; ".join(parts) + (f" ({status})" if status != "ok" else "")


def _format_drift(row: pd.Series) -> str:
    if not row.get("drift_metric"):
        return str(row.get("distribution_status", ""))
    value = row.get("drift_value", np.nan)
    if pd.isna(value):
        return str(row.get("distribution_status", ""))
    text = f"{row['drift_metric']}={value:.4f}"
    if pd.notna(row.get("drift_p", np.nan)):
        text += f" (p={row['drift_p']:.3g})"
    if pd.notna(row.get("max_category_difference_pp", np.nan)):
        text += f"; max level Δ={row['max_category_difference_pp']:.2f} pp"
    return text


def _excluded_verdict(row: pd.Series) -> str:
    column, role = row["column"], row["role"]
    if column == WEIGHT_COLUMN:
        return "Absent in current train and test; no weight, drift, or AGE_RANGE×SEX×REGION conclusion is possible."
    if role == "target":
        return "Target only; correctly excluded from predictors and absent from test."
    if role == "identifier":
        return f"Correctly excluded as an identifier; train/test ID overlap={row.get('id_overlap', np.nan):.0f}."
    if role == "derived constant flag":
        return "Constant derived flag; no variation and no predictive signal in the current train frame."
    if role == "constant inferred drop":
        return "Constant in the current raw frame(s); exclusion is supported by zero usable variation."
    if column == "IN13":
        return "Near-constant routing column (10,955/10,962 Não aplicável in train); too sparse for a reliable split, so the explicit drop is reasonable."
    if column == "AC1A":
        return "Rare response column (86 Sim and 20 Sem resposta in train); audit association is exploratory and support is limited; do not add without domain justification."
    if column in {"REFYEAR", "REFMONTH"}:
        return "Administrative interview metadata; drift/association is audit evidence only, not a person-level age attribute; explicit drop remains the default."
    return "Excluded from the current 255 inputs; measured drift/local association is audit evidence, not an automatic feature recommendation."


def run_excluded_audit(inputs: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    raw_train, raw_test = inputs["raw_train"], inputs["raw_test"]
    X, X_test, y, spec = inputs["X"], inputs["X_test"], inputs["y"], inputs["spec"]
    raw_columns = list(dict.fromkeys([*raw_train.columns, *raw_test.columns]))
    excluded = [column for column in raw_columns if column not in spec.input_columns]
    if WEIGHT_COLUMN not in excluded:
        excluded.append(WEIGHT_COLUMN)
    derived = [column for column in spec.drop
               if column not in raw_columns and column in X.columns and column not in excluded]
    zone_masks = {
        "global": np.ones(len(y), dtype=bool),
        "bands_3_7": y.isin(range(3, 8)).to_numpy(),
        "bands_12_14": y.isin(range(12, 15)).to_numpy(),
    }
    records = []
    for column in excluded + derived:
        role, reason = _column_role(column, raw_train, raw_test)
        origin = "derived" if column in derived else "raw"
        train_series = (X if origin == "derived" else raw_train).get(column)
        test_series = (X_test if origin == "derived" else raw_test).get(column)
        record: dict[str, Any] = {
            "column": column, "origin": origin, "role": role, "exclusion_reason": reason,
            "in_255_inputs": False, "in_raw_train": column in raw_train.columns,
            "in_raw_test": column in raw_test.columns, "in_recoded_train": column in X.columns,
            "in_recoded_test": column in X_test.columns, "in_spec_drop": column in spec.drop,
        }
        record.update(_distribution_metrics(column, train_series, test_series))
        for prefix, mask in zone_masks.items():
            for key, value in _association_metrics(column, train_series, y, mask, role).items():
                record[f"{prefix}_{key}"] = value
        record["verdict"] = _excluded_verdict(record)
        records.append(record)
    table = pd.DataFrame(records)
    display = table.copy()
    display["train/test presence"] = display.apply(
        lambda row: f"train={row['in_raw_train'] or row['in_recoded_train']}; test={row['in_raw_test'] or row['in_recoded_test']}", axis=1)
    display["drift"] = display.apply(_format_drift, axis=1)
    for prefix, label in [("global", "global association"),
                          ("bands_3_7", "bands 3–7 association"),
                          ("bands_12_14", "bands 12–14 association")]:
        display[label] = display.apply(lambda row, p=prefix: _format_association(row, p), axis=1)
    markdown = f"""# Excluded/raw-column audit

Current raw shapes: train **{raw_train.shape[0]:,} × {raw_train.shape[1]}**, test **{raw_test.shape[0]:,} × {raw_test.shape[1]}**. Recoded train/test frames have **{X.shape[1]}** columns each; the explicit spec retains **{len(spec.input_columns)} inputs** ({len(spec.numeric)} numeric + {len(spec.nominal)} nominal) and drops {len(spec.drop)} columns.

## Method

- Inventory = raw train/test columns outside the 255 inputs, plus `WGT` even when absent and derived constant `_FLAG` columns separately. IDs, target, administrative fields, and candidate predictive exclusions are distinct.
- Numeric drift = two-sample KS on finite values; categorical drift = total variation distance (TVD), missing retained as a level. ID overlap is reported instead of interpreting IDs as predictors.
- Association is global and within bands **3–7** and **12–14**. Numeric columns use continuous MI and Kruskal–Wallis on complete cases; categorical columns use discrete MI and bias-corrected Cramér's V, missing as a category. These are univariate diagnostics, not validated feature gains; sparse expected cells/local support are flagged in the CSV.

## Inventory and objective readings

{_markdown_table(display, ['column', 'origin', 'role', 'train/test presence', 'drift', 'global association', 'bands 3–7 association', 'bands 12–14 association', 'verdict'])}

## WGT verdict

**WGT is absent from both current raw files.** Its correlation with `AGE_RANGE`, any `AGE_RANGE × SEX × REGION` association, and whether test weights mirror train weights are **not computable on current data**. This is absence of evidence, not zero correlation. Older `data_v1`/`reports/01` results are not measurements on this dataset.

## Derived exclusions and cautions

- `HHNBPERS_COD_FLAG` and `HHNBPERS_0_13_COD_FLAG` are derived companions, not raw columns; they are constant in current recoded train and listed separately.
- `PID` and `HHID` are unique identifiers; exclusion is correct and no predictor association is claimed.
- `REFYEAR`, `REFMONTH`, `IN13`, and `AC1A` are explicit drops. Measured associations do not by themselves justify adding administrative or extremely sparse columns.
- Full level counts, missing rates, local sample sizes, expected-cell diagnostics, and exact metrics are in `excluded_columns_audit.csv`.
"""
    _write_section(output_dir / "excluded_columns_audit.csv",
                   output_dir / "excluded_columns_audit.md", table, markdown)
    return table


# 2B: SEX-stratified skip/response scan


def _boolean_mask(series: pd.Series, value: str, *, prefix: bool = False) -> np.ndarray:
    strings = series.astype("string")
    mask = strings.str.startswith(value, na=False) if prefix else strings.eq(value).fillna(False)
    return mask.fillna(False).to_numpy(dtype=bool)


def _scan_rates(values: np.ndarray, groups: dict[tuple[str, int], np.ndarray],
                sex: str, band: int) -> tuple[float, int, int]:
    indices = groups.get((sex, band), np.array([], dtype=int))
    if not len(indices):
        return np.nan, 0, 0
    count = int(values[indices].sum())
    return float(count / len(indices)), count, len(indices)


def _focus_transition(band: int) -> tuple[bool, bool, str]:
    young = 1 <= band and band + 1 <= 7
    old = 12 <= band and band + 1 <= 15
    strict = young or old
    touches = band in FOCUS_BANDS or band + 1 in FOCUS_BANDS
    label = "bands_1_7" if young else "bands_12_15" if old else "focus_boundary" if touches else "outside_focus"
    return strict, touches, label


def _scan_record(*, sex: str, column: str, band: int, metric: str, category: str,
                 rate_k: float, rate_next: float, count_k: int, count_next: int,
                 support_k: int, support_next: int, selected: set[str],
                 modal_k: str = "", modal_next: str = "", note: str = "") -> dict[str, Any] | None:
    if not np.isfinite(rate_k) or not np.isfinite(rate_next):
        return None
    jump = float(rate_next - rate_k)
    strict, touches, zone = _focus_transition(band)
    if metric in {"specific_response_rate", "modal_category"} and not strict:
        return None
    rate_jump = abs(jump) + 1e-12 >= JUMP_THRESHOLD
    category_changed = metric == "modal_category" and modal_k != modal_next
    if metric != "modal_category" and not rate_jump:
        return None
    if metric == "modal_category" and not category_changed and not rate_jump:
        return None
    if metric != "modal_category":
        rule = "rate_jump>=0.15"
    elif category_changed and rate_jump:
        rule = "category_change+rate_jump"
    elif category_changed:
        rule = "category_change_only"
    else:
        rule = "rate_jump>=0.15"
    # A zero sentinel count can be a real routing cliff, not sparse evidence.
    # Reserve the category-count warning for specific responses and modes.
    low_support = min(support_k, support_next) < LOW_SUPPORT_ROWS
    if metric in {"specific_response_rate", "modal_category"}:
        low_support = low_support or min(count_k, count_next) < LOW_SUPPORT_CATEGORY
    return {
        "sex": sex, "column": column, "transition": f"{band}->{band + 1}",
        "band_k": band, "band_k_plus_1": band + 1, "metric": metric, "rule": rule, "category": category,
        "rate_band_k": float(rate_k), "rate_band_k_plus_1": float(rate_next),
        "jump": jump, "abs_jump": abs(jump), "support_band_k": int(support_k),
        "support_band_k_plus_1": int(support_next), "count_band_k": int(count_k),
        "count_band_k_plus_1": int(count_next), "modal_band_k": modal_k,
        "modal_band_k_plus_1": modal_next, "focus_zone": zone, "touches_focus": touches,
        "low_support": bool(low_support), "in_selected_40": column in selected, "note": note,
    }


def run_sex_stratified_scan(inputs: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    X = inputs["X"]
    y = inputs["y"].to_numpy(dtype=np.int64)
    spec, selected = inputs["spec"], inputs["selected"]
    sex_values = X["SEX"].astype("string").fillna(MISSING_LEVEL).to_numpy(dtype=str)
    sexes = sorted(pd.unique(sex_values).tolist())
    groups = {(sex, band): np.flatnonzero((sex_values == sex) & (y == band))
              for sex in sexes for band in range(N_CLASSES)}
    records: list[dict[str, Any]] = []
    for column in spec.input_columns:
        series = X[column]
        numeric = pd.api.types.is_numeric_dtype(series)
        flag_name = f"{column}{FLAG_SUFFIX}"
        flag = X[flag_name] if flag_name in X.columns else None
        nan_mask = series.isna().to_numpy(dtype=bool)
        if numeric and flag is not None:
            genuine_nan_mask = _boolean_mask(flag, "missing")
            na_exact_mask = _boolean_mask(flag, NOT_APPLICABLE)
            na_any_mask = na_exact_mask.copy()
            no_answer_mask = _boolean_mask(flag, NO_ANSWER)
        else:
            genuine_nan_mask = nan_mask.copy()
            na_exact_mask = _boolean_mask(series, NOT_APPLICABLE)
            na_any_mask = _boolean_mask(series, NOT_APPLICABLE, prefix=True)
            no_answer_mask = _boolean_mask(series, NO_ANSWER)
        metric_masks = {
            "nan_rate": nan_mask, "genuine_nan_or_missing_flag_rate": genuine_nan_mask,
            "nao_aplicavel_any_rate": na_any_mask, "nao_aplicavel_exact_rate": na_exact_mask,
            "sem_resposta_rate": no_answer_mask,
        }
        for sex in sexes:
            for metric, mask in metric_masks.items():
                for band in range(N_CLASSES - 1):
                    rate_k, count_k, support_k = _scan_rates(mask, groups, sex, band)
                    rate_next, count_next, support_next = _scan_rates(mask, groups, sex, band + 1)
                    record = _scan_record(
                        sex=sex, column=column, band=band, metric=metric, category="",
                        rate_k=rate_k, rate_next=rate_next, count_k=count_k, count_next=count_next,
                        support_k=support_k, support_next=support_next, selected=selected,
                        note="Denominator=all rows in SEX × AGE_RANGE; parsed sentinels recovered from _FLAG where available.")
                    if record is not None:
                        records.append(record)
        if numeric or column.endswith(FLAG_SUFFIX):
            continue
        valid_answer = ~(nan_mask | na_any_mask | no_answer_mask)
        unique_answers = list(pd.unique(series[valid_answer]))
        categories = sorted((str(value) for value in unique_answers), key=str)
        for sex in sexes:
            for category in categories:
                original_values = [value for value in unique_answers if str(value) == category]
                response_mask = series.isin(original_values).to_numpy(dtype=bool)
                for band in range(N_CLASSES - 1):
                    strict, _touches, _zone = _focus_transition(band)
                    if not strict:
                        continue
                    rate_k, count_k, support_k = _scan_rates(response_mask, groups, sex, band)
                    rate_next, count_next, support_next = _scan_rates(response_mask, groups, sex, band + 1)
                    record = _scan_record(
                        sex=sex, column=column, band=band, metric="specific_response_rate",
                        category=category, rate_k=rate_k, rate_next=rate_next,
                        count_k=count_k, count_next=count_next, support_k=support_k,
                        support_next=support_next, selected=selected,
                        note="Specific non-sentinel answer; rates use all rows in the SEX × band cell.")
                    if record is not None:
                        records.append(record)
            modal_by_band: dict[int, tuple[str, float, int, int, int]] = {}
            for band in range(N_CLASSES):
                indices = groups.get((sex, band), np.array([], dtype=int))
                if not len(indices):
                    modal_by_band[band] = ("", np.nan, 0, 0, 0)
                    continue
                local_values = series.iloc[indices]
                answers = local_values[valid_answer[indices]]
                support, valid_count = len(indices), len(answers)
                if not valid_count:
                    modal_by_band[band] = ("", 0.0, 0, support, 0)
                    continue
                counts = answers.value_counts()
                largest = int(counts.max())
                winners = sorted(str(value) for value in counts[counts == largest].index)
                modal = winners[0]
                modal_count = int(counts.loc[next(value for value in counts.index if str(value) == modal)])
                modal_by_band[band] = (modal, float(modal_count / support), modal_count, support, valid_count)
            for band in range(N_CLASSES - 1):
                strict, _touches, _zone = _focus_transition(band)
                if not strict:
                    continue
                modal_k, rate_k, count_k, support_k, valid_k = modal_by_band[band]
                modal_next, rate_next, count_next, support_next, valid_next = modal_by_band[band + 1]
                record = _scan_record(
                    sex=sex, column=column, band=band, metric="modal_category", category="",
                    rate_k=rate_k, rate_next=rate_next, count_k=count_k, count_next=count_next,
                    support_k=support_k, support_next=support_next, selected=selected,
                    modal_k=modal_k, modal_next=modal_next,
                    note=f"Mode excludes NaN/sentinels; valid answer counts={valid_k}/{valid_next}; rate denominator=all cell rows.")
                if record is not None:
                    records.append(record)
    table = pd.DataFrame(records, columns=SCAN_OUTPUT_COLUMNS)
    if len(table):
        table = table.sort_values(["sex", "column", "band_k", "metric", "category", "abs_jump"],
                                  ascending=[True, True, True, True, True, False]).reset_index(drop=True)
    support_table = pd.DataFrame([{"band": band, **{sex: len(groups.get((sex, band), [])) for sex in sexes}}
                                  for band in range(N_CLASSES)])
    if len(table):
        summary = (table.groupby(["sex", "metric", "rule", "focus_zone"], dropna=False).size()
                   .rename("flagged_rows").reset_index().sort_values(["sex", "metric", "rule", "focus_zone"]))
        reliable = table[~table["low_support"]].copy()
        top_reliable = reliable.sort_values(["abs_jump", "support_band_k", "column"],
                                            ascending=[False, False, True]).head(50)
        top_all = table.sort_values(["abs_jump", "support_band_k", "column"],
                                    ascending=[False, False, True]).head(30)
        key_columns = ["PA7_NAC", "PA8_NAC", "AC1B", "AC1C", "AM1", "AM2", "AM4", "IN16", "IN17"]
        key_rows = table[table["column"].isin(key_columns)].sort_values(
            ["column", "sex", "abs_jump"], ascending=[True, True, False])
        key_rows = key_rows.groupby(["column", "sex"], group_keys=False).head(8)
    else:
        summary = pd.DataFrame(columns=["sex", "metric", "rule", "focus_zone", "flagged_rows"])
        top_reliable = top_all = key_rows = table.copy()
    scan_columns = ["sex", "column", "transition", "metric", "rule", "category", "rate_band_k",
                    "rate_band_k_plus_1", "jump", "support_band_k", "support_band_k_plus_1",
                    "count_band_k", "count_band_k_plus_1", "modal_band_k", "modal_band_k_plus_1",
                    "low_support", "in_selected_40"]
    scanned_metrics = (
        "nan_rate", "genuine_nan_or_missing_flag_rate", "nao_aplicavel_any_rate",
        "nao_aplicavel_exact_rate", "sem_resposta_rate", "specific_response_rate", "modal_category",
    )
    zero_result_metrics = [metric for metric in scanned_metrics if metric not in set(table["metric"])]
    zero_result_text = ", ".join(f"`{metric}`" for metric in zero_result_metrics) or "none"
    markdown = f"""# SEX-stratified skip-logic and response cutoffs

The scan uses the same **{len(spec.input_columns)} recoded inputs** as the previous global scan, separately for **{', '.join(sexes)}**. Rate-based scans use **|rate(k+1) − rate(k)| ≥ {JUMP_THRESHOLD:.2f}**. A change in the identity of the modal category is also reported independently of that numeric threshold, and is explicitly labelled in the `rule` column. Specific-response and modal scans are restricted to transitions wholly inside bands **1–7** or **12–15**; sentinel metrics cover all adjacent transitions and are labelled by focus zone.

## Method and cautions

- Denominators are all rows in each `SEX × AGE_RANGE` cell. `nan_rate` is post-recoding, so parsed sentinels can appear as NaN; `genuine_nan_or_missing_flag_rate` separates the `missing` flag where available. `nao_aplicavel_any_rate` includes the long HA1 variant; `nao_aplicavel_exact_rate` retains the old exact definition.
- Specific responses exclude NaN, `Não aplicável` variants, and `Sem resposta`; `Nunca`, `Sim`, and recency categories are found automatically. Modal categories also exclude non-answers, but rates use the full cell denominator.
- `rule=rate_jump>=0.15` marks a thresholded rate jump. `rule=category_change_only` marks a modal identity change with `|Δrate|<0.15`; `rule=category_change+rate_jump` marks both. Thus modal identity changes are not silently presented as thresholded rate jumps.
- Scanned metrics with zero flagged rows: {zero_result_text}. In particular, this explicitly reports the zero-result checks for `Sem resposta` and genuine/missing-flag rates when applicable.
- `low_support=yes` means fewer than {LOW_SUPPORT_ROWS} rows in either cell or, for a specific response/mode, fewer than {LOW_SUPPORT_CATEGORY} occurrences. A zero sentinel count is not by itself marked low-support because it can be a real routing cliff. This is a caution, not a significance test/filter. No multiple-testing correction is applied; support/counts remain in the CSV.
- Exploratory scan only; no model validation. Full results: `sex_stratified_cutoffs.csv`.

## SEX × band support

{_markdown_table(support_table)}

## Flag counts by sex, metric, rule, and zone

{_markdown_table(summary)}

## Largest jumps with adequate descriptive support

{_markdown_table(top_reliable, scan_columns)}

## Largest jumps overall (including low-support warnings)

{_markdown_table(top_all, scan_columns)}

## Screening/health-related columns: strongest rows per sex

{_markdown_table(key_rows, scan_columns)}
"""
    _write_section(output_dir / "sex_stratified_cutoffs.csv",
                   output_dir / "sex_stratified_cutoffs.md", table, markdown)
    return table


# 2C: local discriminative signals and candidate features


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator_values = denominator.astype(float)
    return numerator.astype(float) / denominator_values.where(denominator_values != 0)


def _count_levels(frame: pd.DataFrame, columns: tuple[str, ...], levels: set[str]) -> pd.Series:
    result = pd.Series(0, index=frame.index, dtype="int64")
    for column in columns:
        if column in frame.columns:
            result += frame[column].isin(levels).astype("int64")
    return result


def _add_count_candidate(candidates: dict[str, pd.Series], metadata: dict[str, dict[str, str]],
                         frame: pd.DataFrame, name: str, columns: tuple[str, ...],
                         positive_levels: set[str], answered_levels: set[str], description: str) -> None:
    available = tuple(column for column in columns if column in frame.columns)
    positive = _count_levels(frame, available, positive_levels)
    answered = _count_levels(frame, available, answered_levels)
    candidates[f"{name}_COUNT"] = positive.astype(float)
    candidates[f"{name}_ANSWERED"] = answered.astype(float)
    candidates[f"{name}_RATE"] = _safe_ratio(positive, answered)
    for suffix in ("COUNT", "ANSWERED", "RATE"):
        metadata[f"{name}_{suffix}"] = {
            "kind": "aggregate", "sources": ";".join(available),
            "description": description + f" ({suffix.lower()}; safe zero-denominator handling).",
        }


def _child_band(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series(MISSING_LEVEL, index=series.index, dtype=object)
    result.loc[numeric.eq(0)] = "0"
    result.loc[numeric.eq(1)] = "1"
    result.loc[numeric.eq(2)] = "2"
    result.loc[numeric.ge(3)] = "3+ (parsed floor)"
    return result


def _household_band(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    result = pd.Series(MISSING_LEVEL, index=series.index, dtype=object)
    for value in (1, 2, 3, 4):
        result.loc[numeric.eq(value)] = str(value)
    result.loc[numeric.ge(5)] = "5+ (parsed floor)"
    return result


def _build_candidate_features(base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Build row-wise EDA candidates without changing engineered.py."""
    candidates: dict[str, pd.Series] = {}
    metadata: dict[str, dict[str, str]] = {}
    difficulty_columns = {
        "PC": ("PC1A", "PC1B", "PC1C", "PC1D", "PC1E"),
        "HA": ("HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G"),
        "PL": ("PL2", "PL4", "PL5", "PL6", "PL7", "PL8", "PL9_tot", "IN8", "IN9", "IN15"),
    }
    difficulty_levels = set(DIFFICULTY_ORDER)
    positive_difficulty = {"Alguma dificuldade", "Muita dificuldade", "Não consegue de todo"}
    for prefix, columns in difficulty_columns.items():
        _add_count_candidate(candidates, metadata, base, f"CAND_DIFFICULTY_{prefix}", columns,
                             positive_difficulty, difficulty_levels,
                             f"Count/rate of reported difficulty in documented {prefix} scales; sentinels are not no difficulty")
    all_difficulty = tuple(column for columns in difficulty_columns.values() for column in columns)
    _add_count_candidate(candidates, metadata, base, "CAND_DIFFICULTY_ALL", all_difficulty,
                         positive_difficulty, difficulty_levels,
                         "Combined candidate difficulty count/rate; correlated items are not independent evidence")
    _add_count_candidate(candidates, metadata, base, "CAND_CHRONIC",
                         tuple(f"CD1{letter}" for letter in "ABCDEFGHIJKLMNOP"), {"Sim"}, {"Sim", "Não"},
                         "Candidate Sim count/rate across CD1A–CD1P chronic-condition indicators")
    _add_count_candidate(candidates, metadata, base, "CAND_MD_YES", ("MD1", "MD2"), {"Sim"}, {"Sim", "Não"},
                         "Candidate MD1/MD2 yes-count/rate; medication meaning requires codebook confirmation")
    _add_count_candidate(candidates, metadata, base, "CAND_UTILIZATION_YES",
                         ("IN61", "IN63", "IN64", "IN65", "IN66", "AM6A", "AM6B", "AM7"),
                         {"Sim"}, {"Sim", "Não"},
                         "Candidate health/utilization yes-count/rate; event semantics require codebook confirmation")
    for column in ("HO12_COD", "HO34_COD"):
        if column in base.columns:
            numeric = pd.to_numeric(base[column], errors="coerce")
            candidates[f"CAND_{column}_POSITIVE"] = (numeric > 0).astype(float).where(numeric.notna())
            candidates[f"CAND_{column}_MISSING"] = numeric.isna().astype(float)
            metadata[f"CAND_{column}_POSITIVE"] = {
                "kind": "aggregate", "sources": column,
                "description": "Positive parsed-value indicator; precise event/unit requires codebook confirmation."}
            metadata[f"CAND_{column}_MISSING"] = {
                "kind": "aggregate", "sources": column, "description": "Missingness indicator for parsed numeric column."}
    if "HO12_COD" in base.columns and "HO34_COD" in base.columns:
        ho12 = pd.to_numeric(base["HO12_COD"], errors="coerce")
        ho34 = pd.to_numeric(base["HO34_COD"], errors="coerce")
        candidates["CAND_HO_TOTAL"] = pd.concat([ho12, ho34], axis=1).sum(axis=1, min_count=1)
        metadata["CAND_HO_TOTAL"] = {
            "kind": "aggregate", "sources": "HO12_COD;HO34_COD",
            "description": "Sum of parsed HO counts; all-missing rows remain NaN; event meaning requires confirmation."}
    if "HHNBPERS_0_13_COD" in base.columns:
        children = pd.to_numeric(base["HHNBPERS_0_13_COD"], errors="coerce")
        candidates["CAND_CHILD_ANY"] = (children > 0).astype(float).where(children.notna())
        metadata["CAND_CHILD_ANY"] = {
            "kind": "aggregate", "sources": "HHNBPERS_0_13_COD",
            "description": "Any child aged 0–13 in household, missing preserved."}

    child_band = (_child_band(base["HHNBPERS_0_13_COD"]) if "HHNBPERS_0_13_COD" in base.columns
                  else pd.Series(MISSING_LEVEL, index=base.index))
    household_band = (_household_band(base["HHNBPERS_COD"]) if "HHNBPERS_COD" in base.columns
                      else pd.Series(MISSING_LEVEL, index=base.index))

    def add_pair(name: str, sources: tuple[str, ...], components: tuple[pd.Series | None, ...], description: str) -> None:
        present = [component for component in components if component is not None]
        if not present:
            return
        parts = [_category_values(component) for component in present]
        candidates[name] = pd.Series([" | ".join(values) for values in zip(*parts)],
                                     index=base.index, dtype=object)
        metadata[name] = {
            "kind": "pair", "sources": ";".join(source for source in sources if source in base.columns),
            "description": description + "; joint categorical candidate with missing/sentinel levels preserved"}

    add_pair("CAND_PAIR_MARSTALEGAL_HHTYPE_CHILD", ("MARSTALEGAL", "HHTYPE", "HHNBPERS_0_13_COD"),
             (base.get("MARSTALEGAL"), base.get("HHTYPE"), child_band),
             "Marital status × household type × children 0–13 band")
    add_pair("CAND_PAIR_MARSTALEGAL_HHTYPE", ("MARSTALEGAL", "HHTYPE"),
             (base.get("MARSTALEGAL"), base.get("HHTYPE")), "Marital status × household type")
    add_pair("CAND_PAIR_HHTYPE_CHILD", ("HHTYPE", "HHNBPERS_0_13_COD"),
             (base.get("HHTYPE"), child_band), "Household type × children 0–13 band")
    add_pair("CAND_PAIR_HHTYPE_HHSIZE", ("HHTYPE", "HHNBPERS_COD"),
             (base.get("HHTYPE"), household_band), "Household type × household-size band")
    add_pair("CAND_PAIR_HATLEVEL_MAINSTAT", ("HATLEVEL", "MAINSTAT"),
             (base.get("HATLEVEL"), base.get("MAINSTAT")), "Education × labour status")
    add_pair("CAND_PAIR_HATLEVEL_JOBISCO", ("HATLEVEL", "JOBISCO_COD"),
             (base.get("HATLEVEL"), base.get("JOBISCO_COD")), "Education × occupation")
    add_pair("CAND_PAIR_MAINSTAT_JOBSTAT", ("MAINSTAT", "JOBSTAT_COD"),
             (base.get("MAINSTAT"), base.get("JOBSTAT_COD")), "Labour status × job situation")
    add_pair("CAND_PAIR_MAINSTAT_FT_PT", ("MAINSTAT", "FT_PT"),
             (base.get("MAINSTAT"), base.get("FT_PT")), "Labour status × full/part-time routing")
    add_pair("CAND_PAIR_HHINCOME_HATLEVEL", ("HHINCOME", "HATLEVEL"),
             (base.get("HHINCOME"), base.get("HATLEVEL")), "Income quintile × education")
    add_pair("CAND_PAIR_SEX_PA7", ("SEX", "PA7_NAC"),
             (base.get("SEX"), base.get("PA7_NAC")), "SEX × PA7_NAC screening/routing response")
    add_pair("CAND_PAIR_SEX_PA8", ("SEX", "PA8_NAC"),
             (base.get("SEX"), base.get("PA8_NAC")), "SEX × PA8_NAC screening/routing response")
    add_pair("CAND_PAIR_HS1_HS2", ("HS1", "HS2"),
             (base.get("HS1"), base.get("HS2")), "Self-perceived health × long-standing health problem")
    add_pair("CAND_PAIR_HS2_HS3", ("HS2", "HS3"),
             (base.get("HS2"), base.get("HS3")), "Long-standing health problem × limitation")
    add_pair("CAND_PAIR_AM1_AM2", ("AM1", "AM2"),
             (base.get("AM1"), base.get("AM2")), "Recency-response pair; screening meaning requires confirmation")
    add_pair("CAND_PAIR_AM1_AM4", ("AM1", "AM4"),
             (base.get("AM1"), base.get("AM4")), "Recency-response pair; screening meaning requires confirmation")
    add_pair("CAND_PAIR_IN16_IN17", ("IN16", "IN17"),
             (base.get("IN16"), base.get("IN17")), "Dental-visit reason × unmet-need response from observed labels")
    add_pair("CAND_PAIR_REGION_SEX", ("REGION", "SEX"),
             (base.get("REGION"), base.get("SEX")), "Region × SEX interaction for stratified signal")
    return pd.DataFrame(candidates, index=base.index), metadata


def _encode_local_features(frame: pd.DataFrame, indices: np.ndarray) -> np.ndarray:
    """Encode local features as discrete codes for exploratory MI."""
    local = frame.iloc[indices]
    encoded_columns = []
    for column in frame.columns:
        series = local[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(values)
            unique_values = np.unique(values[finite])
            if len(unique_values) <= 1:
                codes = np.where(finite, 1, 0).astype(np.int64)
            elif len(unique_values) <= MI_NUMERIC_BINS:
                objects = pd.Series(values, dtype=object).where(finite, MISSING_LEVEL)
                codes, _unique = pd.factorize(objects, sort=False)
                codes = codes.astype(np.int64) + 1
            else:
                try:
                    binned = pd.qcut(pd.Series(values), q=MI_NUMERIC_BINS, labels=False, duplicates="drop")
                    numeric_codes = np.asarray(binned, dtype=float)
                    codes = np.where(np.isfinite(numeric_codes), numeric_codes + 1, 0).astype(np.int64)
                except (ValueError, TypeError):
                    objects = pd.Series(values, dtype=object).where(finite, MISSING_LEVEL)
                    codes, _unique = pd.factorize(objects, sort=False)
                    codes = codes.astype(np.int64) + 1
        else:
            codes, _unique = pd.factorize(_category_values(series), sort=False)
            codes = codes.astype(np.int64) + 1
        encoded_columns.append(codes)
    return np.column_stack(encoded_columns)


def _mi_with_noise(codes: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = mutual_info_classif(codes, target, discrete_features=True, random_state=SEED)
    generator = np.random.default_rng(SEED)
    shuffled_scores = []
    for _ in range(MI_SHUFFLES):
        shuffled_scores.append(mutual_info_classif(
            codes, generator.permutation(target), discrete_features=True, random_state=SEED))
    noise = np.asarray(shuffled_scores)
    return raw, noise.mean(axis=0), noise.std(axis=0, ddof=0)


def _numeric_summary(series: pd.Series, target: np.ndarray) -> tuple[str, str, float, float]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(values)
    groups = [values[finite & (target == label)] for label in np.unique(target)]
    groups = [group for group in groups if len(group)]
    try:
        result = stats.kruskal(*groups)
        separation, p_value = float(result.statistic), float(result.pvalue)
    except ValueError:
        separation, p_value = np.nan, np.nan
    summaries, means = [], {}
    for label in np.unique(target):
        local = values[target == label]
        local_finite = local[np.isfinite(local)]
        mean = float(np.mean(local_finite)) if len(local_finite) else np.nan
        median = float(np.median(local_finite)) if len(local_finite) else np.nan
        means[int(label)] = mean
        missing_share = 100 * (1 - len(local_finite) / max(1, len(local)))
        summaries.append(f"class {int(label)}: n={len(local)}, finite={len(local_finite)}, mean={mean:.4g}, median={median:.4g}, missing={missing_share:.1f}%")
    if len(means) == 2:
        labels = sorted(means)
        direction = f"mean class {labels[0]}={means[labels[0]]:.4g} vs class {labels[1]}={means[labels[1]]:.4g}; Δ={means[labels[1]] - means[labels[0]]:.4g}"
    else:
        direction = "; ".join(summaries)
    return direction, " | ".join(summaries), separation, p_value


def _categorical_summary(series: pd.Series, target: np.ndarray) -> tuple[str, str, float, float]:
    categories = _category_values(series.reset_index(drop=True))
    table = pd.crosstab(categories, target)
    value, p_value, _expected_min, _sparse = _cramers_v(table)
    summaries = []
    for label in np.unique(target):
        local = categories[target == label]
        counts = local.value_counts()
        total = max(1, len(local))
        top = counts.head(3)
        summary = ", ".join(f"{level}={100 * count / total:.1f}%" for level, count in top.items())
        summaries.append(f"class {int(label)} (n={len(local)}): {summary}")
    return "; ".join(summaries), " | ".join(summaries), float(value), float(p_value)


def _separation_for_feature(series: pd.Series, target: np.ndarray) -> dict[str, Any]:
    if pd.api.types.is_numeric_dtype(series):
        direction, summaries, value, p_value = _numeric_summary(series.reset_index(drop=True), target)
        metric = "Kruskal-Wallis H"
    else:
        direction, summaries, value, p_value = _categorical_summary(series.reset_index(drop=True), target)
        metric = "bias-corrected Cramér's V"
    return {"separation_metric": metric, "separation_value": value, "separation_p": p_value,
            "direction": direction, "class_summaries": summaries}


def _ranking_definitions(y: pd.Series) -> list[dict[str, Any]]:
    values = y.to_numpy(dtype=np.int64)
    definitions = [
        ("band1_vs_0_2", "bands_0_1_2", np.isin(values, [0, 1, 2]), (values == 1).astype(np.int64), "band 1 vs bands 0+2"),
        ("band1_vs_2", "bands_1_2", np.isin(values, [1, 2]), (values == 1).astype(np.int64), "band 1 vs band 2 (main 1→2 error)"),
        ("adults_3_7_multiclass", "bands_3_7", np.isin(values, range(3, 8)), values.copy(), "five-class AGE_RANGE within bands 3–7"),
        ("band4_vs_3_7", "bands_3_7", np.isin(values, range(3, 8)), (values == 4).astype(np.int64), "band 4 vs bands 3,5,6,7"),
        ("band4_vs_3_5", "bands_3_4_5", np.isin(values, [3, 4, 5]), (values == 4).astype(np.int64), "band 4 vs adjacent bands 3 and 5"),
        ("older_12_15_multiclass", "bands_12_15", np.isin(values, range(12, 16)), values.copy(), "four-class AGE_RANGE within bands 12–15"),
        ("band13_vs_12_15", "bands_12_15", np.isin(values, range(12, 16)), (values == 13).astype(np.int64), "band 13 vs bands 12,14,15"),
        ("band13_vs_12", "bands_12_13", np.isin(values, [12, 13]), (values == 13).astype(np.int64), "band 13 vs adjacent band 12 (main 13→12 error)"),
        ("band14_vs_12_15", "bands_12_15", np.isin(values, range(12, 16)), (values == 14).astype(np.int64), "band 14 vs bands 12,13,15"),
        ("band14_vs_13", "bands_13_14", np.isin(values, [13, 14]), (values == 14).astype(np.int64), "band 14 vs adjacent band 13 (main 14→13 error)"),
    ]
    return [{"name": name, "zone": zone, "mask": mask, "target": full_target[mask],
             "target_definition": definition}
            for name, zone, mask, full_target, definition in definitions]


def run_hard_bands_eda(inputs: dict[str, Any], output_dir: Path) -> pd.DataFrame:
    X, y, spec = inputs["X"], inputs["y"], inputs["spec"]
    engineered = add_engineered_features(X)
    engineered_columns = [column for column in engineered.columns if column not in X.columns]
    original_columns = list(spec.input_columns)
    if len(original_columns) != 255 or len(engineered_columns) != 34:
        raise ValueError(f"expected 255 + 34 columns, got {len(original_columns)} + {len(engineered_columns)}")
    base = engineered.loc[:, original_columns + engineered_columns].copy()
    candidate_frame, candidate_metadata = _build_candidate_features(base)
    all_features = pd.concat([base, candidate_frame], axis=1)
    feature_kinds = {column: "individual" for column in base.columns}
    feature_kinds.update({column: metadata["kind"] for column, metadata in candidate_metadata.items()})
    records: list[dict[str, Any]] = []
    for ranking in _ranking_definitions(y):
        indices = np.flatnonzero(ranking["mask"])
        target = np.asarray(ranking["target"], dtype=np.int64)
        codes = _encode_local_features(all_features, indices)
        raw_mi, noise_mi, noise_std = _mi_with_noise(codes, target)
        scores = pd.DataFrame({
            "feature": all_features.columns,
            "feature_kind": [feature_kinds[column] for column in all_features.columns],
            "mi_raw": raw_mi, "mi_noise": noise_mi, "mi_noise_std": noise_std,
            "mi_adjusted": raw_mi - noise_mi,
        })
        class_counts = pd.Series(target).value_counts()
        for kind in ("individual", "pair", "aggregate"):
            kind_scores = scores[scores["feature_kind"] == kind].sort_values(
                ["mi_adjusted", "mi_raw", "feature"], ascending=[False, False, True])
            for rank, row in enumerate(kind_scores.head(20).itertuples(index=False), start=1):
                feature = row.feature
                local_series = all_features[feature].iloc[indices].reset_index(drop=True)
                separation = _separation_for_feature(local_series, target)
                if feature in candidate_metadata:
                    metadata = candidate_metadata[feature]
                    sources, description = metadata["sources"], metadata["description"]
                else:
                    sources, description = feature, "One of the 255 original inputs or 34 existing engineered columns."
                category_counts = (pd.Series(dtype="int64") if pd.api.types.is_numeric_dtype(local_series)
                                   else _category_values(local_series).value_counts())
                if kind == "individual":
                    suggestion = "Carry into the next fold-local feature test; preserve NaN/sentinel information; univariate rank is not a validated gain."
                elif kind == "pair":
                    suggestion = "Test joint lifecycle/screening interaction with rare-level grouping fitted inside each training fold; inspect cell support."
                else:
                    suggestion = "Test deterministic count/rate with answered denominator and missingness indicator; validate in frozen honest CV."
                records.append({
                    "ranking": ranking["name"], "zone": ranking["zone"],
                    "target_definition": ranking["target_definition"], "feature_kind": kind,
                    "rank": rank, "feature": feature, "source_columns": sources,
                    "candidate_description": description, "n_rows": len(indices),
                    "n_classes": len(class_counts), "min_class_support": int(class_counts.min()),
                    "n_unique": int(local_series.nunique(dropna=False)),
                    "min_category_support": int(category_counts.min()) if len(category_counts) else np.nan,
                    "mi_raw": float(row.mi_raw), "mi_noise": float(row.mi_noise),
                    "mi_noise_std": float(row.mi_noise_std), "mi_adjusted": float(row.mi_adjusted),
                    **separation, "suggested_feature": suggestion,
                })
        top_individual = scores[scores.feature_kind == "individual"].nlargest(1, "mi_adjusted")
        print(f"hard-band ranking {ranking['name']}: n={len(indices)}, features={all_features.shape[1]}, "
              f"top individual={top_individual.feature.iloc[0]}", flush=True)
    table = pd.DataFrame(records, columns=HARD_OUTPUT_COLUMNS)
    repository_per_band = SCRIPT_DIR.parent / "outputs" / "best_ensemble_per_band.csv"
    if repository_per_band.exists():
        per_band = pd.read_csv(repository_per_band)
        failure_table = per_band[per_band["band"].isin([1, 4, 13, 14])][
            ["band", "support", "precision", "recall", "f1", "adjacent_error_rate", "top_confusions"]]
    else:
        failure_table = pd.DataFrame()

    def ranking_table(name: str, kind: str = "individual", limit: int = 20) -> pd.DataFrame:
        selected = table[(table["ranking"] == name) & (table["feature_kind"] == kind)].head(limit).copy()
        return selected[["rank", "feature", "mi_raw", "mi_noise", "mi_adjusted",
                         "separation_metric", "separation_value", "direction"]]

    sections = []
    for name, title in [
        ("band1_vs_0_2", "Band 1 (18–19) vs bands 0/2"),
        ("band1_vs_2", "Band 1 vs band 2 — direct 1→2 contrast"),
        ("adults_3_7_multiclass", "Adults bands 3–7 — five-class local signal"),
        ("band4_vs_3_7", "Band 4 (30–34) vs other bands 3–7"),
        ("band4_vs_3_5", "Band 4 vs adjacent bands 3/5 — direct lifecycle contrast"),
        ("older_12_15_multiclass", "Older adults bands 12–15 — four-class local signal"),
        ("band13_vs_12_15", "Band 13 (75–79) vs other bands 12–15"),
        ("band13_vs_12", "Band 13 vs adjacent band 12 — direct 13→12 contrast"),
        ("band14_vs_12_15", "Band 14 (80–84) vs other bands 12–15"),
        ("band14_vs_13", "Band 14 vs adjacent band 13 — direct 14→13 contrast"),
    ]:
        sections.append(f"## {title}\n\n### Top 20 individual variables\n\n{_markdown_table(ranking_table(name, 'individual', 20))}\n")
        for kind in ("pair", "aggregate"):
            sections.append(f"### Top candidate {kind} features\n\n{_markdown_table(ranking_table(name, kind, 10))}\n")
    markdown = f"""# Directed EDA for the failing bands

This report is **exploratory and in-sample**. No base model, meta-model, or CV trainer is fitted. The starting matrix is exactly **{len(original_columns)} original inputs + {len(engineered_columns)} existing engineered columns = {base.shape[1]} variables**. Candidate pairs/aggregates are additional row-wise diagnostics, not validated features.

## Failure context from the honest winner OOF

{_markdown_table(failure_table) if len(failure_table) else 'The repository per-band artifact was not available in this isolated run.'}

## Local ranking method

- Contrasts: `1 vs 0+2`, `1 vs 2`, five-class bands 3–7, `4 vs 3/5/6/7`, direct `4 vs 3/5`, four-class bands 12–15, `13 vs 12/14/15`, direct `13 vs 12`, `14 vs 12/13/15`, and direct `14 vs 13`.
- Numeric variables use at most {MI_NUMERIC_BINS} quantile bins (or distinct values when fewer), with missing as a separate code; nominal variables are factorized with missing retained. `mi_adjusted = mi_raw − mi_noise`, where noise is the mean of {MI_SHUFFLES} shuffled-target MI scores. This reduces, but does not eliminate, cardinality/multiple-testing optimism.
- Numeric separation = Kruskal–Wallis H on finite values; categorical separation = bias-corrected Cramér's V with missing as a level. Full direction/class summaries and support are in the CSV.
- Candidate aggregates count explicit answer levels and include answered denominators/safe rates. `Não aplicável` is never silently converted to no difficulty. Pair candidates preserve joint missing/sentinel levels and can be sparse; future rare-level grouping must be fitted inside training folds.

## Actionable reading

These tables shortlist the **next** feature experiment, not a conclusion that macro F1 will improve. Prioritize positive adjusted MI, coherent class directions, and adequate local/cell support. Repeated columns from one routing block are one correlated signal, not independent discoveries. Validate lifecycle pairs, sex-conditioned screening responses, and difficulty/chronic/utilization aggregates with frozen honest row-CV before changing the ensemble.

{''.join(sections)}
## Full machine-readable results

`hard_bands_eda.csv` contains top-20 individual and top-20 candidate pair/aggregate variables for every contrast, with sources, support, raw/noise-adjusted MI, separation p-values, direction, class summaries, and next-step suggestions.
"""
    _write_section(output_dir / "hard_bands_eda.csv", output_dir / "hard_bands_eda.md", table, markdown)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "excluded", "sex", "hard"), default="all")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "eda")
    args = parser.parse_args()
    inputs = _load_inputs()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"loaded raw train={inputs['raw_train'].shape}, raw test={inputs['raw_test'].shape}; "
          f"recoded train={inputs['X'].shape}; spec={len(inputs['spec'].input_columns)}", flush=True)
    if args.section in {"all", "excluded"}:
        table = run_excluded_audit(inputs, args.output_dir)
        print(f"excluded audit: {len(table)} rows written", flush=True)
    if args.section in {"all", "sex"}:
        table = run_sex_stratified_scan(inputs, args.output_dir)
        print(f"SEX-stratified scan: {len(table)} flagged rows written", flush=True)
    if args.section in {"all", "hard"}:
        table = run_hard_bands_eda(inputs, args.output_dir)
        print(f"hard-band EDA: {len(table)} ranked rows written", flush=True)


if __name__ == "__main__":
    main()
