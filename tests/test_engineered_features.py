"""Tests for the engineered-feature module.

All tests run on a tiny synthetic frame with hand-computed expectations, so
they need no ``data/`` and train nothing. The fixture mimics the recoded
frame: parsed float columns with ``*_FLAG`` companions, string columns with
sentinel levels, and the household/anthropometric inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daa.features.engineered import (
    DIFFICULTY_COLUMNS,
    HA1_COLUMNS,
    HA1_LONG_NA_COUNT,
    HA1_LONG_NA_VARIANT,
    SKIP_PREFIXES,
    add_engineered_features,
)

SKIP_COLUMNS = [
    f"SKIP_{prefix}_{state}"
    for prefix in (*SKIP_PREFIXES, "ALL")
    for state in ("NA", "SR", "NAN")
]
HOUSEHOLD_COLUMNS = ["HH_ADULTS", "HH_INACT_SHARE", "HH_ACT_SHARE", "HH_CHILD_ADULT_RATIO"]
ORDINAL_COLUMNS = [
    "HATLEVEL_ORD",
    "HHINCOME_ORD",
    "PC1A_ORD",
    "HA1G_ORD",
    "PL5_ORD",
    "IN15_ORD",
    "PL9_tot_ORD",
]


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """Four rows chosen so every rule has a hand-checkable expected value.

    Row 0 is fully answered; row 1 mixes both sentinels and a NaN height;
    row 2 has a zero household size and a NaN weight; row 3 has zero adults,
    a zero height, a genuine NaN string cell, and a flag-"missing" cell.
    """
    return pd.DataFrame(
        {
            "IN1": ["Sim", "Não aplicável", "Sem resposta", None],
            "IN2": [1.0, np.nan, 2.0, np.nan],
            "IN2_FLAG": ["answer", "Sem resposta", "answer", "missing"],
            "IN15": [
                "Nenhuma dificuldade",
                "Não aplicável",
                "Alguma dificuldade",
                "Sem resposta",
            ],
            "PC1A": [
                "Nenhuma dificuldade",
                "Alguma dificuldade",
                "Não aplicável",
                "Muita dificuldade",
            ],
            "HA1G": [
                "Nenhuma dificuldade",
                "Não aplicável (nunca tentou ou não precisa de o fazer)",
                "Sem resposta",
                "Não consegue de todo",
            ],
            # HATLEVEL starts with "HA", so it belongs to the HA* skip group
            # (documented prefix artifact); it has no sentinels, so it adds 0.
            "HATLEVEL": [
                "Secundário",
                "Doutoramento",
                "Nenhum nível completado",
                "Básico 3º ciclo",
            ],
            "PA1": ["Sim", "Não", "Sem resposta", "Não aplicável"],
            "PL5": [
                "Nenhuma dificuldade",
                "Alguma dificuldade",
                "Muita dificuldade",
                "Não consegue de todo",
            ],
            "PL9_tot": [
                "Nenhuma dificuldade",
                "Sem resposta",
                "Alguma dificuldade",
                "Muita dificuldade",
            ],
            "PE1": ["Sim", "Não aplicável", "Não", "Sem resposta"],
            "PE2": [30.0, np.nan, 45.0, 60.0],
            "PE2_FLAG": ["answer", "Não aplicável", "answer", "answer"],
            "HHNBPERS_COD": [2.0, 4.0, 0.0, 1.0],
            "HHNBPERS_0_13_COD": [1.0, 2.0, 0.0, 1.0],
            "HH_ACT": [1.0, 2.0, 0.0, 0.0],
            "HH_INACT": [0.0, 1.0, 0.0, 1.0],
            "BM1": [170.0, np.nan, 160.0, 0.0],
            "BM2": [70.0, 80.0, np.nan, 60.0],
            "HHINCOME": ["1º quintil", "5º quintil", "3º quintil", "2º quintil"],
        }
    )


def assert_values(series: pd.Series, expected: list) -> None:
    """Compare a float column to a list, treating NaN in the same spot as equal."""
    np.testing.assert_array_equal(series.to_numpy(dtype="float64"), np.array(expected, dtype=float))


def test_output_shape_and_original_columns_preserved(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    expected_new = (
        SKIP_COLUMNS + [HA1_LONG_NA_COUNT] + HOUSEHOLD_COLUMNS + ["BMI"] + ORDINAL_COLUMNS
    )
    assert result.shape == (4, len(synthetic_frame.columns) + len(expected_new))
    # Original columns keep their names, order, and values; new ones append.
    assert result.columns.tolist() == synthetic_frame.columns.tolist() + expected_new
    pd.testing.assert_frame_equal(result[synthetic_frame.columns], synthetic_frame)


def test_input_frame_is_not_mutated(synthetic_frame):
    snapshot = synthetic_frame.copy(deep=True)
    add_engineered_features(synthetic_frame)
    pd.testing.assert_frame_equal(synthetic_frame, snapshot)


def test_bmi_nan_preservation(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    assert result["BMI"].iloc[0] == pytest.approx(70.0 / (170.0 / 100.0) ** 2)
    # NaN height, NaN weight, and zero height all give NaN, never inf or 0.
    assert np.isnan(result["BMI"].iloc[1])
    assert np.isnan(result["BMI"].iloc[2])
    assert np.isnan(result["BMI"].iloc[3])
    assert np.isfinite(result["BMI"].iloc[0])


def test_household_ratios_and_zero_division_safety(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    assert_values(result["HH_ADULTS"], [1.0, 2.0, 0.0, 0.0])
    # Row 2 has household size 0: both shares are NaN, not 0 and not inf.
    assert_values(result["HH_INACT_SHARE"], [0.0, 0.25, np.nan, 1.0])
    assert_values(result["HH_ACT_SHARE"], [0.5, 0.5, np.nan, 0.0])
    # Rows 2 and 3 have zero adults: the child-to-adult ratio is NaN.
    assert_values(result["HH_CHILD_ADULT_RATIO"], [1.0, 1.0, np.nan, np.nan])


def test_determinism(synthetic_frame):
    first = add_engineered_features(synthetic_frame)
    second = add_engineered_features(synthetic_frame)
    pd.testing.assert_frame_equal(first, second)


def test_skip_profile_counts(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    expected = {
        # IN group = IN1, IN2 (via its flag), IN15. The *_FLAG columns are not
        # counted as sources: row 1 would show SR=2 and row 3 NAN=3 if they were.
        "SKIP_IN_NA": [0, 2, 0, 0],
        "SKIP_IN_SR": [0, 1, 1, 1],
        "SKIP_IN_NAN": [0, 0, 0, 2],
        "SKIP_PC_NA": [0, 0, 1, 0],
        "SKIP_PC_SR": [0, 0, 0, 0],
        "SKIP_PC_NAN": [0, 0, 0, 0],
        # HA group = HA1G + HATLEVEL (prefix artifact, contributes 0). The long
        # 'Não aplicável (...)' variant in row 1 counts as NA via startswith.
        "SKIP_HA_NA": [0, 1, 0, 0],
        "SKIP_HA_SR": [0, 0, 1, 0],
        "SKIP_HA_NAN": [0, 0, 0, 0],
        "SKIP_PA_NA": [0, 0, 0, 1],
        "SKIP_PA_SR": [0, 0, 1, 0],
        "SKIP_PA_NAN": [0, 0, 0, 0],
        "SKIP_PL_NA": [0, 0, 0, 0],
        "SKIP_PL_SR": [0, 1, 0, 0],
        "SKIP_PL_NAN": [0, 0, 0, 0],
        # PE group = PE1 + PE2 (via its flag); row 1 has both NA.
        "SKIP_PE_NA": [0, 2, 0, 0],
        "SKIP_PE_SR": [0, 0, 0, 1],
        "SKIP_PE_NAN": [0, 0, 0, 0],
        # Global totals over all 18 non-flag columns, household and BM inputs
        # included: row 1 has 5 NA, 2 SR, 1 genuine NaN (BM1); row 2 has BM2
        # NaN; row 3 has IN1 NaN + IN2 flag-"missing". A zero height (row 3,
        # BM1=0.0) is a value, not a NaN.
        "SKIP_ALL_NA": [0, 5, 1, 1],
        "SKIP_ALL_SR": [0, 2, 3, 2],
        "SKIP_ALL_NAN": [0, 1, 1, 2],
    }
    assert set(expected) == set(SKIP_COLUMNS)
    for column, expected_values in expected.items():
        assert result[column].tolist() == expected_values, column
        assert result[column].dtype == "int64"


def test_ha1_long_na_count_only_counts_the_exact_long_variant():
    frame = pd.DataFrame(
        {
            "HA1A": [HA1_LONG_NA_VARIANT, "Não aplicável", None, HA1_LONG_NA_VARIANT],
            "HA1B": [HA1_LONG_NA_VARIANT, HA1_LONG_NA_VARIANT, "Não aplicável", "Não"],
            "HA1C": [HA1_LONG_NA_VARIANT, "Sim", "Não aplicável", "Não"],
            "HA1D": [HA1_LONG_NA_VARIANT, None, "Não aplicável", "Não"],
            "HA1E": [HA1_LONG_NA_VARIANT, HA1_LONG_NA_VARIANT, "Não aplicável", "Não"],
            "HA1F": [HA1_LONG_NA_VARIANT, "Não aplicável", "Não aplicável", "Não"],
            "HA1G": [HA1_LONG_NA_VARIANT, HA1_LONG_NA_VARIANT, "Não aplicável", "Não"],
        }
    )

    result = add_engineered_features(frame)

    assert result[HA1_LONG_NA_COUNT].tolist() == [7, 3, 0, 1]
    assert result[HA1_LONG_NA_COUNT].dtype == "int64"
    assert set(HA1_COLUMNS) == set(frame.columns)


def test_ha1_long_na_count_ignores_absent_source_columns(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    # The fixture has only HA1G; its long variant is in row 1.
    assert result[HA1_LONG_NA_COUNT].tolist() == [0, 1, 0, 0]


def test_ordinal_encodings(synthetic_frame):
    result = add_engineered_features(synthetic_frame)

    assert_values(result["HATLEVEL_ORD"], [3.0, 8.0, 0.0, 2.0])
    assert_values(result["HHINCOME_ORD"], [1.0, 5.0, 3.0, 2.0])
    assert_values(result["PC1A_ORD"], [0.0, 1.0, np.nan, 2.0])
    # Sentinels and the long NA variant map to NaN, never to a false 0.
    assert_values(result["HA1G_ORD"], [0.0, np.nan, np.nan, 3.0])
    assert_values(result["PL5_ORD"], [0.0, 1.0, 2.0, 3.0])
    assert_values(result["IN15_ORD"], [0.0, np.nan, 1.0, np.nan])
    assert_values(result["PL9_tot_ORD"], [0.0, np.nan, 1.0, 2.0])
    # Originals stay intact.
    assert result["PC1A"].iloc[2] == "Não aplicável"
    assert set(DIFFICULTY_COLUMNS) == {"PC1A", "HA1G", "PL5", "IN15", "PL9_tot"}


def test_ordinal_false_adds_no_ordinal_columns(synthetic_frame):
    result = add_engineered_features(synthetic_frame, ordinal=False)

    expected_new = SKIP_COLUMNS + [HA1_LONG_NA_COUNT] + HOUSEHOLD_COLUMNS + ["BMI"]
    assert result.columns.tolist() == synthetic_frame.columns.tolist() + expected_new
    assert not any(column.endswith("_ORD") for column in result.columns)


def test_absent_columns_are_skipped():
    tiny = pd.DataFrame({"IN1": ["Sim", "Não aplicável"], "ZZ": [1.0, 2.0]})

    result = add_engineered_features(tiny)

    # No household, BMI, or ordinal column without its inputs; skip groups
    # with no members emit zeros, so the skip schema stays stable.
    assert result.columns.tolist() == tiny.columns.tolist() + SKIP_COLUMNS
    assert result["SKIP_IN_NA"].tolist() == [0, 1]
    assert result["SKIP_ALL_NA"].tolist() == [0, 1]
    assert result["SKIP_ALL_SR"].tolist() == [0, 0]
    assert result["SKIP_ALL_NAN"].tolist() == [0, 0]
    for column in SKIP_COLUMNS:
        if column not in ("SKIP_IN_NA", "SKIP_ALL_NA"):
            assert result[column].tolist() == [0, 0], column
