"""Unit tests for leak-free continuous-age target encoding."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from daa.features.target_encoding import (
    MISSING_CATEGORY,
    AgeTargetEncoder,
    fit_age_target_encoding,
    select_categorical_columns,
)


def _subtrain() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = 20
    frame = pd.DataFrame(
        {
            "unique": [f"level_{index}" for index in range(rows)],
            "repeated": ["a", "b", "c", None] * 5,
        },
        index=np.arange(rows) + 100,
    )
    labels = np.arange(rows) % 2
    ages = np.linspace(16.0, 88.0, rows)
    return frame, ages, labels


def test_determinism_and_input_preservation() -> None:
    frame, ages, labels = _subtrain()
    snapshot = frame.copy(deep=True)

    first = fit_age_target_encoding(frame, ages, labels, ["unique", "repeated"])
    second = fit_age_target_encoding(frame, ages, labels, ["unique", "repeated"])

    assert first.columns == second.columns == ["unique", "repeated"]
    assert first.feature_names == second.feature_names
    np.testing.assert_array_equal(first.subtrain_features, second.subtrain_features)
    np.testing.assert_array_equal(first.transform(frame), second.transform(frame))
    pd.testing.assert_frame_equal(frame, snapshot)


def test_oof_encoding_excludes_a_rows_own_age() -> None:
    frame, ages, labels = _subtrain()
    changed_ages = ages.copy()
    changed_ages[0] = 88.0 if ages[0] != 88.0 else 16.0

    original = fit_age_target_encoding(frame, ages, labels, ["unique"])
    changed = fit_age_target_encoding(frame, changed_ages, labels, ["unique"])

    # Row 0 is in an inner evaluation fold.  Its own changed age therefore
    # cannot affect its OOF encoding, although it can affect other rows.
    np.testing.assert_allclose(
        original.subtrain_features[0], changed.subtrain_features[0], rtol=0, atol=0
    )
    assert not np.allclose(
        original.subtrain_features[1:], changed.subtrain_features[1:]
    )


def test_validation_transform_does_not_change_fitted_statistics() -> None:
    frame, ages, labels = _subtrain()
    fitted = fit_age_target_encoding(frame, ages, labels, ["repeated"])
    maps_before = copy.deepcopy(fitted.encoder.maps_)
    global_before = (fitted.encoder.global_mean_, fitted.encoder.global_std_)
    train_before = fitted.transform(frame)
    validation = pd.DataFrame({"repeated": ["new_a", "new_b", None, "a"]})

    validation_encoded = fitted.transform(validation)

    assert validation_encoded.shape == (4, 2)
    assert np.isfinite(validation_encoded).all()
    assert fitted.encoder.maps_ == maps_before
    assert (fitted.encoder.global_mean_, fitted.encoder.global_std_) == global_before
    np.testing.assert_array_equal(fitted.transform(frame), train_before)


def test_nan_is_an_explicit_category_with_smoothed_statistics() -> None:
    frame = pd.DataFrame({"cat": ["a", "a", None, np.nan, pd.NA, "b"]})
    ages = np.array([16.0, 18.5, 22.0, 27.0, 32.0, 37.0])
    encoder = AgeTargetEncoder(["cat"], smoothing=20.0).fit(frame, ages)

    assert MISSING_CATEGORY in encoder.maps_["cat"]
    encoded = encoder.transform(frame)
    np.testing.assert_array_equal(encoded[2], encoded[3])
    np.testing.assert_array_equal(encoded[2], encoded[4])

    missing_values = ages[2:5]
    weight = 3 / (3 + 20.0)
    expected_mean = (
        weight * missing_values.mean() + (1.0 - weight) * ages.mean()
    )
    expected_variance = (
        weight * missing_values.var(ddof=0)
        + (1.0 - weight) * ages.var(ddof=0)
    )
    assert encoded[2, 0] == pytest.approx(expected_mean)
    assert encoded[2, 1] == pytest.approx(np.sqrt(expected_variance))


def test_unknown_level_uses_global_subtrain_statistics() -> None:
    frame = pd.DataFrame({"cat": ["a", "a", "b", "b"]})
    ages = np.array([16.0, 18.5, 82.0, 88.0])
    encoder = AgeTargetEncoder(["cat"]).fit(frame, ages)

    encoded = encoder.transform(pd.DataFrame({"cat": ["never-seen"]}))

    np.testing.assert_allclose(
        encoded[0], [ages.mean(), ages.std(ddof=0)], rtol=0, atol=1e-12
    )


def test_column_selection_counts_nan_but_requires_four_levels() -> None:
    frame = pd.DataFrame(
        {
            "three_plus_nan": ["a", "b", "c", None],
            "two_plus_nan": ["a", "b", None, None],
            "four": ["a", "b", "c", "d"],
        }
    )

    assert select_categorical_columns(frame, list(frame.columns)) == [
        "three_plus_nan",
        "four",
    ]
