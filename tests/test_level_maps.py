"""Tests for the level maps.

Most tests use a tiny frame, so they need no ``data/``. The last tests run on
the real files and are skipped when ``data/`` is absent; the coverage test is
the guard that every level in train *and* test is either mapped or a known
sentinel — the strict counterpart of the old silent ``DataFrame.replace``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daa.config import TEST_PATH, TRAIN_PATH
from daa.data import load_test, load_train
from daa.features.level_maps import (
    CODE_MAPS,
    EXCLUDED_REASONS,
    SENTINELS,
    apply_level_maps,
)
from daa.features.recode import FLAG_ANSWER, FLAG_MISSING, PARSED_COLUMNS, flag_column


@pytest.fixture
def tiny_frame():
    """One row per branch of the rules; values chosen to be easy to check."""
    return pd.DataFrame(
        {
            "PID": [1, 2, 3, 4, 5],
            "SEX": ["Homem", "Mulher", "Homem", "Mulher", "Homem"],
            "HS1": ["Muito mau", "Bom", "Sem resposta", "Razoável", np.nan],
            "CD1A": ["Não", "Sim", "Não aplicável", "Sim", "Não"],
            "HA1A": [
                "Nenhuma dificuldade",
                "Não aplicável (nunca tentou ou não precisa de o fazer)",
                "Alguma dificuldade",
                "Sem resposta",
                "Não consegue de todo",
            ],
            "PA5": ["NR", "Nunca", "Nos últimos 12 meses", "3 anos ou mais", "Sem resposta"],
            "AL3": [
                "0 bebidas por dia",
                "1 bebida por dia",
                "16 ou mais bebidas por dia",
                "Não aplicável",
                "6 a 9 bebidas por dia",
            ],
        }
    )


def test_codes_are_applied(tiny_frame):
    encoded = apply_level_maps(tiny_frame)
    assert encoded["SEX"].tolist()[:2] == [0.0, 1.0]
    assert encoded["HS1"].iloc[[0, 1, 3]].tolist() == [1.0, 4.0, 3.0]
    assert encoded["CD1A"].iloc[[0, 1]].tolist() == [0.0, 1.0]
    for column in CODE_MAPS:
        if column in tiny_frame.columns:
            assert encoded[column].dtype == "float64"


def test_sentinels_become_nan_and_keep_their_flag(tiny_frame):
    encoded = apply_level_maps(tiny_frame)

    # 'Sem resposta' and a real NaN both become NaN, with distinct flags.
    assert np.isnan(encoded["HS1"].iloc[2])
    assert np.isnan(encoded["HS1"].iloc[4])
    assert encoded[flag_column("HS1")].tolist() == [
        FLAG_ANSWER,
        FLAG_ANSWER,
        "Sem resposta",
        FLAG_ANSWER,
        FLAG_MISSING,
    ]

    # 'Não aplicável' is a sentinel everywhere, including binary columns.
    assert np.isnan(encoded["CD1A"].iloc[2])
    assert encoded[flag_column("CD1A")].iloc[2] == "Não aplicável"

    # The long HA1A-HA1G variant is a sentinel too.
    assert np.isnan(encoded["HA1A"].iloc[1])
    assert encoded[flag_column("HA1A")].iloc[1] == SENTINELS[2]

    # 'NR' is a sentinel as well (PA5).
    assert np.isnan(encoded["PA5"].iloc[0])
    assert encoded[flag_column("PA5")].iloc[0] == "NR"


def test_review_fixes_are_in_the_maps():
    # '0 bebidas por dia' is the lowest code, not the maximum.
    assert CODE_MAPS["AL3"]["0 bebidas por dia"] == 0
    assert CODE_MAPS["AL5"]["0 bebidas por dia"] == 0
    assert CODE_MAPS["AL2"]["Em nenhum dos dias"] == 0
    assert CODE_MAPS["AL4"]["Em nenhum dos dias"] == 0
    # PA2-PA4 use contiguous codes 0..4 (the old map skipped 2).
    assert sorted(CODE_MAPS["PA2"].values()) == [0, 1, 2, 3, 4]
    # Yes/no columns use Não=0, Sim=1 everywhere, IN1 included.
    assert CODE_MAPS["IN1"] == {"Não": 0, "Sim": 1}


def test_unknown_level_raises_with_the_value():
    frame = pd.DataFrame({"SEX": ["Homem", "Outro"]})
    with pytest.raises(ValueError, match="Outro"):
        apply_level_maps(frame)


def test_input_is_not_mutated(tiny_frame):
    original = tiny_frame.copy(deep=True)
    apply_level_maps(tiny_frame)
    pd.testing.assert_frame_equal(tiny_frame, original)


def test_absent_columns_are_skipped():
    frame = pd.DataFrame({"PID": [1, 2], "cat": ["a", "b"]})
    encoded = apply_level_maps(frame)
    pd.testing.assert_frame_equal(encoded, frame)
    assert encoded is not frame


def test_input_is_not_a_dataframe_raises():
    with pytest.raises(TypeError, match="DataFrame"):
        apply_level_maps(np.ones((3, 2)))


def test_no_column_has_two_owners():
    # A mapped column must not also be parsed by recode.py ...
    assert set(CODE_MAPS).isdisjoint(PARSED_COLUMNS)
    # ... nor listed as deliberately excluded.
    assert set(CODE_MAPS).isdisjoint(EXCLUDED_REASONS)


@pytest.mark.skipif(not TRAIN_PATH.exists(), reason="data/ is absent")
def test_real_data_levels_are_fully_covered():
    """Every level in train and test is mapped or a known sentinel."""
    for path in (TRAIN_PATH, TEST_PATH):
        frame = pd.read_csv(path, low_memory=False)
        # A mapped column name that does not exist in the data is a typo.
        assert set(CODE_MAPS) <= set(frame.columns), path
        for column, mapping in CODE_MAPS.items():
            levels = set(frame[column].dropna().astype(str).str.strip().unique())
            unknown = levels - set(mapping) - set(SENTINELS)
            assert not unknown, f"{path.name} {column}: unmapped levels {sorted(unknown)}"


@pytest.mark.skipif(not TRAIN_PATH.exists(), reason="data/ is absent")
def test_load_train_applies_the_level_maps():
    features, target = load_train()
    assert len(features) == len(target) == 10_962
    for column in ("SEX", "HS1", "CD1A", "HATLEVEL", "PA2"):
        assert features[column].dtype == "float64"
        assert flag_column(column) in features.columns
    # A sentinel row keeps NaN in the coded column and its text in the flag.
    row = features[features[flag_column("HS1")] == "Sem resposta"]
    assert not row.empty
    assert row["HS1"].isna().all()


@pytest.mark.skipif(not TEST_PATH.exists(), reason="data/ is absent")
def test_load_test_applies_the_level_maps():
    features, row_ids = load_test()
    assert len(features) == len(row_ids) == 3_655
    assert row_ids.tolist() == list(range(3_655))
    assert features["SEX"].dtype == "float64"
    assert flag_column("SEX") in features.columns
