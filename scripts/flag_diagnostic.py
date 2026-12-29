"""Diagnostic: which missingness (_FLAG) columns the k=40 shortlist dropped,
and which out-of-k=40 columns carry age-band signal.

Inputs (all produced by the repo's own artifacts):
  * the recoded frame via ``daa.data.load_train`` (255 spec inputs, 29 _FLAGs);
  * the k=40 shortlist via ``daa.features.selection.resolve_feature_set``;
  * ``outputs/lgbm_255_importance.csv`` written by ``scripts/gbm_255_cv.py``
    (mean split-gain importance over the 15 frozen folds).

Outputs (printed + written to ``outputs/``):
  1. ``flag_diagnostic_flags.csv`` — one row per _FLAG column: parent NaN
     rate, flag-level counts, whether the flag and the parent are in k=40.
  2. ``flag_diagnostic_bands.csv`` — for the high-NaN parents named in the
     task (IN4, SK2, IN45, IN47, ...): share of non-answer rows per age band.
  3. ``flag_diagnostic_importance.csv`` — LightGBM top-40 importance with an
     ``in_k40`` marker, plus the top out-of-k=40 columns.
  4. ``flag_diagnostic_band_assoc.csv`` — for the top out-of-k=40 columns:
     overall mutual information with the target and the 3 age bands with the
     highest one-vs-rest MI (which bands each column separates best).

Usage (from this worktree):

    DAA_DATA_DIR=/home/isaias/mestrado/daa/source/data \
        /home/isaias/mestrado/daa/source/.venv/bin/python scripts/flag_diagnostic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from daa.config import OUTPUTS_DIR, SEED
from daa.data import explicit_spec, infer_column_spec, load_train
from daa.features.recode import FLAG_SUFFIX, PARSED_COLUMNS
from daa.features.selection import ordinal_codes, resolve_feature_set

HIGHLIGHT_PARENTS = ("IN4", "SK2", "IN45", "IN47")
TOP_OUT_OF_K40 = 10
TOP_BANDS_PER_COLUMN = 3


def flag_inventory(X: pd.DataFrame, spec, selected: set[str]) -> pd.DataFrame:
    """One row per parsed column's _FLAG: NaN rate, levels, k=40 membership."""
    rows = []
    for parent in PARSED_COLUMNS:
        flag = parent + FLAG_SUFFIX
        if flag not in X.columns:
            continue
        levels = X[flag].value_counts(dropna=False)
        rows.append(
            {
                "parent": parent,
                "flag": flag,
                "parent_nan_rate": X[parent].isna().mean(),
                "flag_in_spec": flag in spec.input_columns,
                "flag_in_k40": flag in selected,
                "parent_in_k40": parent in selected,
                "n_answer": int(levels.get("answer", 0)),
                "n_sem_resposta": int(levels.get("Sem resposta", 0)),
                "n_nao_aplicavel": int(levels.get("Não aplicável", 0)),
                "n_missing": int(levels.get("missing", 0)),
            }
        )
    return pd.DataFrame(rows).sort_values("parent_nan_rate", ascending=False).reset_index(drop=True)


def band_missingness(X: pd.DataFrame, y: pd.Series, parents: tuple[str, ...]) -> pd.DataFrame:
    """Share of non-answer (NaN) rows per age band, for the named parents."""
    table = pd.DataFrame({"band": range(16)})
    table["band_size"] = table["band"].map(y.value_counts().sort_index())
    for parent in parents:
        if parent not in X.columns:
            continue
        rate = X[parent].isna().groupby(y.to_numpy()).mean()
        table[f"{parent}_nan_pct"] = (table["band"].map(rate) * 100).round(1)
    return table


def importance_vs_k40(selected: set[str]) -> pd.DataFrame:
    """LightGBM 255-fold importance joined with k=40 membership."""
    path = OUTPUTS_DIR / "lgbm_255_importance.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/gbm_255_cv.py --model lightgbm first")
    table = pd.read_csv(path)
    table["in_k40"] = table["column"].isin(selected)
    return table


def band_associations(X: pd.DataFrame, y: pd.Series, columns: list[str]) -> pd.DataFrame:
    """Overall MI with the target + top one-vs-rest bands, per column.

    Everything runs on integer codes (NaN -> -1), the same representation
    ``features.selection.mutual_info_screen`` uses, so numeric and nominal
    columns are comparable. One-vs-rest MI per band answers "which age bands
    does this column separate best".
    """
    codes = ordinal_codes(X[columns])
    values = y.to_numpy(dtype=np.int64)
    rows = []
    for column in columns:
        code = codes[column].to_numpy()
        overall = mutual_info_classif(
            code.reshape(-1, 1), values, discrete_features=True, random_state=SEED
        )[0]
        per_band = {}
        for band in range(16):
            indicator = (values == band).astype(np.int64)
            if indicator.sum() == 0 or indicator.sum() == len(indicator):
                continue
            per_band[band] = mutual_info_classif(
                code.reshape(-1, 1), indicator, discrete_features=True, random_state=SEED
            )[0]
        top = sorted(per_band, key=per_band.get, reverse=True)[:TOP_BANDS_PER_COLUMN]
        rows.append(
            {
                "column": column,
                "mi_overall": overall,
                "top_bands": ",".join(str(b) for b in top),
                "top_bands_mi": ",".join(f"{per_band[b]:.4f}" for b in top),
            }
        )
    return pd.DataFrame(rows).sort_values("mi_overall", ascending=False).reset_index(drop=True)


def main() -> None:
    X, y = load_train()
    spec = explicit_spec(infer_column_spec(X))
    selected = set(resolve_feature_set("selected", spec, target=y))
    print(f"spec inputs: {len(spec.input_columns)} | k=40 shortlist: {len(selected)} columns\n")

    # 1. _FLAG inventory vs k=40.
    flags = flag_inventory(X, spec, selected)
    flags.to_csv(OUTPUTS_DIR / "flag_diagnostic_flags.csv", index=False)
    print("=== 1. _FLAG columns vs k=40 (sorted by parent NaN rate) ===")
    print(flags.to_string(index=False))
    in_k40 = flags[flags["flag_in_k40"]]
    print(f"\n_FLAG columns inside k=40: {len(in_k40)} of {len(flags)}")
    print(f"_FLAG columns dropped from the spec entirely: {sorted(flags.loc[~flags['flag_in_spec'], 'flag'])}")
    highlighted = flags[flags["parent"].isin(HIGHLIGHT_PARENTS)]
    print("\nhighlighted parents (IN4, SK2, IN45, IN47):")
    print(highlighted[["parent", "parent_nan_rate", "flag_in_k40", "parent_in_k40"]].to_string(index=False))

    # 2. Per-band missingness for the high-NaN parents.
    parents = tuple(flags.nlargest(8, "parent_nan_rate")["parent"])
    bands = band_missingness(X, y, parents)
    bands.to_csv(OUTPUTS_DIR / "flag_diagnostic_bands.csv", index=False)
    print(f"\n=== 2. non-answer share (%) per age band, top-8 NaN parents: {parents} ===")
    print(bands.to_string(index=False))

    # 3. LightGBM importance vs k=40.
    importance = importance_vs_k40(selected)
    importance.to_csv(OUTPUTS_DIR / "flag_diagnostic_importance.csv", index=False)
    print("\n=== 3. LightGBM (255 inputs) top-40 split-gain importance, * = outside k=40 ===")
    top40 = importance.head(40)
    for row in top40.itertuples():
        marker = " " if row.in_k40 else "*"
        print(f"{row.rank:>3}{marker} {row.column:<24} {row.importance_mean:>12.1f}")
    outside = importance[~importance["in_k40"]]
    print(f"\ntop {TOP_OUT_OF_K40} columns OUTSIDE k=40 by importance:")
    print(outside.head(TOP_OUT_OF_K40)[["rank", "column", "importance_mean"]].to_string(index=False))

    # 4. Band associations of the top out-of-k=40 columns.
    top_outside = outside.head(TOP_OUT_OF_K40)["column"].tolist()
    assoc = band_associations(X, y, top_outside)
    assoc.to_csv(OUTPUTS_DIR / "flag_diagnostic_band_assoc.csv", index=False)
    print("\n=== 4. age-band association of the top out-of-k=40 columns ===")
    print("(MI on integer codes; top_bands = bands with highest one-vs-rest MI)")
    print(assoc.to_string(index=False))


if __name__ == "__main__":
    main()
