"""Leak-free target encoding of categorical levels by continuous age.

The target is the age-band midpoint in years, not the band index.  Every
statistics map is fitted only on rows explicitly supplied to ``fit``.  The
high-level :func:`fit_age_target_encoding` helper creates two representations
of that same subtrain:

* internal five-fold stratified OOF features for the subtrain rows, so a
  row's own age never contributes to its encoded value;
* a full-subtrain encoder for the internal early-stopping split, outer
  validation fold and test rows.

NaN is an explicit category.  Unseen levels use the global mean and standard
deviation of the rows used to fit each encoder.  As in the triage experiment,
the category variance is smoothed with the same Bayesian weight as the mean
before taking its square root.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..config import SEED

AGE_MIDPOINTS = np.array(
    [
        16.0,
        18.5,
        22.0,
        27.0,
        32.0,
        37.0,
        42.0,
        47.0,
        52.0,
        57.0,
        62.0,
        67.0,
        72.0,
        77.0,
        82.0,
        88.0,
    ],
    dtype=np.float64,
)
# Keep the triage sentinel verbatim so maps and encoded matrices are bit-for-bit
# comparable with the experiment that motivated this reusable module.
MISSING_CATEGORY = "__DAA_TRIAGE_MISSING__"


def _is_missing(value: Any) -> bool:
    """Return whether a scalar category is missing, including ``pd.NA``."""
    if value is None:
        return True
    try:
        missing = pd.isna(value)
        return bool(missing) if isinstance(missing, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def category_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Normalize one categorical column, keeping NaN as its own level."""
    if column not in frame.columns:
        raise KeyError(f"categorical column {column!r} is absent from the frame")
    return frame[column].map(
        lambda value: MISSING_CATEGORY if _is_missing(value) else str(value)
    )


class AgeTargetEncoder:
    """Smoothed age mean/std encoding fitted exclusively on supplied rows."""

    def __init__(self, columns: list[str], smoothing: float = 20.0):
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        self.columns = list(columns)
        self.smoothing = float(smoothing)
        self.maps_: dict[str, dict[str, tuple[float, float]]] = {}
        self.global_mean_ = 0.0
        self.global_std_ = 0.0

    def fit(self, frame: pd.DataFrame, ages: np.ndarray) -> AgeTargetEncoder:
        """Fit category statistics without looking at any other rows."""
        values = np.asarray(ages, dtype=np.float64)
        if (
            values.ndim != 1
            or len(values) != len(frame)
            or not np.isfinite(values).all()
        ):
            raise ValueError("ages must be finite, one-dimensional and aligned with frame")
        if len(values) == 0:
            raise ValueError("cannot fit age target encoding on zero rows")

        self.global_mean_ = float(values.mean())
        global_variance = float(values.var(ddof=0))
        self.global_std_ = float(np.sqrt(max(global_variance, 0.0)))
        self.maps_ = {}
        for column in self.columns:
            categories = category_series(frame, column)
            stats: dict[str, tuple[float, float]] = {}
            for category in pd.unique(categories):
                mask = (categories == category).to_numpy()
                count = int(mask.sum())
                category_values = values[mask]
                category_mean = float(category_values.mean())
                category_variance = float(category_values.var(ddof=0))
                weight = count / (count + self.smoothing)
                smoothed_mean = (
                    weight * category_mean + (1.0 - weight) * self.global_mean_
                )
                smoothed_variance = (
                    weight * category_variance
                    + (1.0 - weight) * global_variance
                )
                stats[str(category)] = (
                    smoothed_mean,
                    float(np.sqrt(max(smoothed_variance, 0.0))),
                )
            self.maps_[column] = stats
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Encode rows in their existing order; unknown levels use global stats."""
        if not self.maps_ and self.columns:
            raise RuntimeError("AgeTargetEncoder is not fitted")
        encoded_columns: list[np.ndarray] = []
        default = (self.global_mean_, self.global_std_)
        for column in self.columns:
            categories = category_series(frame, column)
            pairs = categories.map(
                lambda category, column=column: self.maps_[column].get(
                    str(category), default
                )
            )
            encoded_columns.append(
                pairs.map(lambda pair: pair[0]).to_numpy(dtype=np.float64)
            )
            encoded_columns.append(
                pairs.map(lambda pair: pair[1]).to_numpy(dtype=np.float64)
            )
        if not encoded_columns:
            return np.empty((len(frame), 0), dtype=np.float64)
        return np.column_stack(encoded_columns)


def select_categorical_columns(
    frame: pd.DataFrame,
    nominal_columns: list[str],
    *,
    min_levels: int = 4,
) -> list[str]:
    """Select nominal columns by feature-only cardinality on supplied rows."""
    if min_levels < 1:
        raise ValueError("min_levels must be positive")
    return [
        column
        for column in nominal_columns
        if frame[column].nunique(dropna=False) >= min_levels
    ]


def target_encoding_names(columns: list[str]) -> list[str]:
    """Return mean/std names in the exact order produced by ``transform``."""
    return [
        f"TE__{column}__{stat}"
        for column in columns
        for stat in ("MEAN", "STD")
    ]


def oof_age_encoding(
    frame: pd.DataFrame,
    ages: np.ndarray,
    labels: np.ndarray,
    columns: list[str],
    *,
    smoothing: float = 20.0,
    n_splits: int = 5,
    seed: int = SEED,
) -> np.ndarray:
    """Return internal stratified OOF encodings for permitted subtrain rows."""
    values = np.asarray(ages, dtype=np.float64)
    targets = np.asarray(labels)
    if values.ndim != 1 or len(values) != len(frame):
        raise ValueError("ages must be one-dimensional and aligned with frame")
    if targets.ndim != 1 or len(targets) != len(frame):
        raise ValueError("labels must be one-dimensional and aligned with frame")
    if not columns:
        return np.empty((len(frame), 0), dtype=np.float64)

    result = np.zeros((len(frame), 2 * len(columns)), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for inner_train, inner_eval in splitter.split(np.zeros(len(frame)), targets):
        encoder = AgeTargetEncoder(columns, smoothing=smoothing).fit(
            frame.iloc[inner_train], values[inner_train]
        )
        result[inner_eval] = encoder.transform(frame.iloc[inner_eval])
    return result


@dataclass
class FittedAgeTargetEncoding:
    """The OOF subtrain matrix plus the full-subtrain transform for other rows."""

    columns: list[str]
    encoder: AgeTargetEncoder
    subtrain_features: np.ndarray

    @property
    def feature_names(self) -> list[str]:
        return target_encoding_names(self.columns)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.encoder.transform(frame)


def fit_age_target_encoding(
    frame: pd.DataFrame,
    ages: np.ndarray,
    labels: np.ndarray,
    nominal_columns: list[str],
    *,
    smoothing: float = 20.0,
    min_levels: int = 4,
    n_splits: int = 5,
    seed: int = SEED,
) -> FittedAgeTargetEncoding:
    """Fit full and OOF encodings using only the supplied subtrain rows."""
    columns = select_categorical_columns(
        frame, nominal_columns, min_levels=min_levels
    )
    encoder = AgeTargetEncoder(columns, smoothing=smoothing).fit(frame, ages)
    subtrain_features = oof_age_encoding(
        frame,
        ages,
        labels,
        columns,
        smoothing=smoothing,
        n_splits=n_splits,
        seed=seed,
    )
    return FittedAgeTargetEncoding(
        columns=columns,
        encoder=encoder,
        subtrain_features=subtrain_features,
    )
