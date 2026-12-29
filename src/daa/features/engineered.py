"""Engineered features: deterministic, stateless, leak-free row-wise transforms.

This module is the feature-engineering counterpart of ``features/recode.py``.
Recoding parses text into numbers and preserves sentinel answers in ``*_FLAG``
companions; this module derives new columns from the recoded frame. Every rule
here is a fixed, row-wise function of the row's own values: nothing is
estimated from the frame (no mean, no median, no frequency, no category
grouping), so the transform cannot leak and may run at load time, outside the
CV folds -- the same argument as in ``recode.py``. Anything that learns from
data (imputation, scaling, rare-level grouping) stays in ``preprocess.py``
inside the pipeline.

What the recoded frame already provides (verified on train, 10,962 x 265):

- Parsed float columns (``BM1``, ``BM2``, ``HHNBPERS_COD``,
  ``HHNBPERS_0_13_COD``, ``HH_ACT``, ``HH_INACT``, the ``IN*``/``PE*``
  quantities, ...) carry NaN where the raw answer was a sentinel, and their
  ``*_FLAG`` companion records which case happened (``"answer"``,
  ``"Sem resposta"``, ``"Não aplicável"``, ``"missing"``).
- Unparsed string columns keep the sentinel strings as levels; ``HA1A`` -
  ``HA1G`` also carry the long variant
  ``'Não aplicável (nunca tentou ou não precisa de o fazer)'``.
- ``IN16`` is a string column with 5,602 genuine NaN, the only real gaps in
  the frame; no ``*_FLAG`` column uses the ``"missing"`` level yet.

Features emitted (original columns are never modified; new columns append in
the order below):

1. Skip profiles ``SKIP_<P>_NA`` / ``SKIP_<P>_SR`` / ``SKIP_<P>_NAN`` for
   ``<P>`` in ``IN, PC, HA, PA, PL, PE``, plus ``SKIP_ALL_*`` totals over all
   non-flag columns. Row-wise counts of three DISJOINT cell states:

   - ``NA``: the cell is a "Não aplicável" routing skip -- a string cell
     starting with ``"Não aplicável"`` (this deliberately includes the long
     HA1A-HA1G variant) or a parsed cell whose flag is ``"Não aplicável"``.
   - ``SR``: the cell is ``"Sem resposta"`` (string cell or flag).
   - ``NAN``: a genuine gap -- a NaN string cell, a parsed cell whose flag is
     ``"missing"``, or a NaN in a numeric column without a flag companion.

   Each cell contributes to at most one count. Consequence, verified on
   train: no parsed cell has flag ``"missing"``, so ``NAN`` counts genuine
   gaps only (dominated by ``IN16``); a parsed sentinel cell is counted under
   ``NA``/``SR``, never under ``NAN``. ``*_FLAG`` columns are never counted as
   sources (that would double-count their source column); they are only read
   as the sentinel record of parsed columns. Prefix matching is a plain
   ``startswith``: ``HATLEVEL`` falls in ``HA*`` and ``PARTNERS`` in ``PA*``.
   Both are demographic columns rather than block questions; ``HATLEVEL`` has
   no sentinel levels (contributes 0 everywhere) and ``PARTNERS`` adds its
   ``"Sem resposta"`` cells to ``PA*_SR``. Tighten the matcher if the block
   boundary ever matters. A group with no member columns emits zeros, so the
   skip-profile schema is stable across frames.

2. Long HA1 routing answer: ``HA1_LONG_NA_COUNT`` counts, per row, the exact
   long variant ``'Não aplicável (nunca tentou ou não precisa de o fazer)'``
   in the available ``HA1A``--``HA1G`` columns. It is deliberately narrower
   than ``SKIP_HA_NA``: the short ``'Não aplicável'`` sentinel and other
   answers do not contribute. Missing HA1 columns contribute zero; the feature
   is emitted when at least one of the seven source columns is present.

3. Household composition: ``HH_ADULTS`` = ``HHNBPERS_COD`` -
   ``HHNBPERS_0_13_COD``; ``HH_INACT_SHARE`` = ``HH_INACT`` /
   ``HHNBPERS_COD``; ``HH_ACT_SHARE`` = ``HH_ACT`` / ``HHNBPERS_COD``;
   ``HH_CHILD_ADULT_RATIO`` = ``HHNBPERS_0_13_COD`` / ``HH_ADULTS``. All four
   inputs exist post-recoding, so nothing is skipped on train. Zero division
   emits **NaN, never 0**: a 0 share would be a false measurement ("no
   inactive members") where the truth is "undefined", and inf would poison
   downstream scalers. NaN inputs propagate to NaN outputs. On train the
   denominators are never zero (``HHNBPERS_COD`` >= 1, adults >= 1); the guard
   exists for test and synthetic frames.

4. Anthropometrics: ``BMI`` = ``BM2`` / (``BM1`` / 100) ** 2. NaN in either
   input gives NaN; a zero height gives NaN (guard, not inf). Units remain the
   recode module's open question (cm and kg assumed from the value ranges);
   the ratio is only meaningful if BM1 is cm and BM2 is kg.

5. Ordinal encodings (only when ``ordinal=True``): new ``<COL>_ORD`` float
   columns; originals kept intact. The orderings are domain claims, open to
   codebook confirmation, not dtype facts:

   - ``HATLEVEL_ORD``: 0..8 along the Portuguese ISCED-like progression
     Nenhum nível completado < Básico 1º e 2º ciclo < Básico 3º ciclo <
     Secundário < Pós secundário < C.T.Superior Profissional < Bachillerato
     ou licenciatura 1º ciclo < Licenciatura pré-bolonha ou mestrado 2º ciclo
     < Doutoramento. CTeSP sits between pós secundário and 1º ciclo as
     short-cycle tertiary.
   - ``HHINCOME_ORD``: the quintil number itself, 1..5.
   - Difficulty scale (0..3): Nenhuma dificuldade < Alguma dificuldade <
     Muita dificuldade < Não consegue de todo, applied to ``PC1A``, ``HA1G``,
     ``PL5``, ``IN15``, ``PL9_tot``. Any other level -- sentinels, the long
     NA variant, NaN -- maps to NaN, so a skip never becomes a false
     "no difficulty" 0.

   Scope note: 16 further columns carry the same four difficulty levels
   (``PL2``, ``PL4``, ``PL6``, ``PL7``, ``PL8``, ``IN8``, ``IN9``,
   ``PC1B``-``PC1E``, ``HA1A``-``HA1F``). They stay nominal here to keep this
   module's surface as specified; add them to ``DIFFICULTY_COLUMNS`` to
   extend.

Deviations from the task brief, found by inspecting the recoded frame:
``HH_ACT`` and ``PL9_tot`` DO exist (both are encoded); no listed column was
absent on train.

Invariants:
    Pure and stateless: the input frame is never mutated, nothing is fitted,
    there is no randomness. The same input frame always produces the same
    output frame, whatever other rows exist, so this cannot leak. Original
    column names, order, and values are preserved.

Failure modes:
    None raised by design: known input columns absent from ``df`` are skipped
    (so a small test frame works). Non-numeric values where a number is
    expected (e.g. a string ``BM1``) raise from the float conversion.
"""

from __future__ import annotations

import pandas as pd

# Sentinel strings, mirroring features/recode.py. Keep in sync with it.
SENTINEL_NOT_APPLICABLE = "Não aplicável"
SENTINEL_NO_ANSWER = "Sem resposta"
FLAG_MISSING = "missing"
FLAG_SUFFIX = "_FLAG"
ORDINAL_SUFFIX = "_ORD"

# The long HA1A-HA1G routing answer is distinct from the short sentinel:
# it records that the person never tried or does not need to do the activity.
HA1_LONG_NA_VARIANT = "Não aplicável (nunca tentou ou não precisa de o fazer)"
HA1_COLUMNS = tuple(f"HA1{letter}" for letter in "ABCDEFG")
HA1_LONG_NA_COUNT = "HA1_LONG_NA_COUNT"

# Survey-block prefixes for the skip profiles.
SKIP_PREFIXES = ("IN", "PC", "HA", "PA", "PL", "PE")

# Household composition inputs (all parsed to float by recode.py).
HOUSEHOLD_TOTAL = "HHNBPERS_COD"
HOUSEHOLD_CHILDREN = "HHNBPERS_0_13_COD"
HOUSEHOLD_ACTIVE = "HH_ACT"
HOUSEHOLD_INACTIVE = "HH_INACT"

# Anthropometric inputs (parsed to float by recode.py).
HEIGHT_COLUMN = "BM1"
WEIGHT_COLUMN = "BM2"

# Ordinal level orderings. Domain claims, open to codebook confirmation.
HATLEVEL_ORDER = (
    "Nenhum nível completado",
    "Básico 1º e 2º ciclo",
    "Básico 3º ciclo",
    "Secundário",
    "Pós secundário",
    "C.T.Superior Profissional",
    "Bacharelato ou licenciatura 1º ciclo",
    "Licenciatura pré-bolonha ou mestrado 2º ciclo",
    "Doutoramento",
)
HHINCOME_ORDER = (
    "1º quintil",
    "2º quintil",
    "3º quintil",
    "4º quintil",
    "5º quintil",
)
DIFFICULTY_ORDER = (
    "Nenhuma dificuldade",
    "Alguma dificuldade",
    "Muita dificuldade",
    "Não consegue de todo",
)
# Difficulty-scale columns to encode. Sibling columns with the same levels
# (PL2, PL4, PL6, PL7, PL8, IN8, IN9, PC1B-PC1E, HA1A-HA1F) are deliberately
# left nominal; extend this tuple to promote them.
DIFFICULTY_COLUMNS = ("PC1A", "HA1G", "PL5", "IN15", "PL9_tot")


def _levels_to_mapping(levels: tuple[str, ...], *, first_value: float = 0.0) -> dict[str, float]:
    """Map each level to its position in ``levels``; unmapped levels become NaN."""
    return {level: first_value + position for position, level in enumerate(levels)}


def _build_ordinal_mappings() -> dict[str, dict[str, float]]:
    """Column -> level mapping for every ordinal-encoded column."""
    mappings = {
        "HATLEVEL": _levels_to_mapping(HATLEVEL_ORDER),
        # The quintil number itself (1..5), not a 0-based position.
        "HHINCOME": _levels_to_mapping(HHINCOME_ORDER, first_value=1.0),
    }
    for column in DIFFICULTY_COLUMNS:
        mappings[column] = _levels_to_mapping(DIFFICULTY_ORDER)
    return mappings


ORDINAL_MAPPINGS = _build_ordinal_mappings()


def _skip_state_counts(
    frame: pd.DataFrame, columns: list[str]
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Row-wise counts of (not-applicable, no-answer, genuine-NaN) cells.

    The three states are disjoint per cell; see the module docstring for the
    definitions. ``*_FLAG`` columns are skipped as sources -- they are only
    read as the sentinel record of their parsed source column.
    """
    not_applicable = pd.Series(0, index=frame.index, dtype="int64")
    no_answer = pd.Series(0, index=frame.index, dtype="int64")
    genuine_nan = pd.Series(0, index=frame.index, dtype="int64")

    for column in columns:
        if column.endswith(FLAG_SUFFIX):
            continue
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            flag_name = f"{column}{FLAG_SUFFIX}"
            if flag_name in frame.columns:
                flags = frame[flag_name]
                not_applicable += (flags == SENTINEL_NOT_APPLICABLE).astype("int64")
                no_answer += (flags == SENTINEL_NO_ANSWER).astype("int64")
                genuine_nan += (flags == FLAG_MISSING).astype("int64")
            else:
                genuine_nan += series.isna().astype("int64")
        else:
            # startswith (not ==) so the long 'Não aplicável (...)' variant of
            # HA1A-HA1G counts as a routing skip too. na=False: a NaN cell is
            # a genuine gap, not a sentinel.
            not_applicable += series.str.startswith(SENTINEL_NOT_APPLICABLE, na=False).astype(
                "int64"
            )
            no_answer += (series == SENTINEL_NO_ANSWER).astype("int64")
            genuine_nan += series.isna().astype("int64")
    return not_applicable, no_answer, genuine_nan


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Row-wise float division; NaN where the denominator is 0 or NaN.

    Zero division yields NaN, never 0 and never inf: 0 would read as a false
    measurement and inf would poison downstream scalers. NaN inputs propagate.
    """
    numerator_values = numerator.astype("float64")
    denominator_values = denominator.astype("float64")
    # NaN != 0 is True, so a NaN denominator survives .where and the division
    # still yields NaN; only exact zeros are masked out.
    return numerator_values / denominator_values.where(denominator_values != 0)


def add_engineered_features(df: pd.DataFrame, *, ordinal: bool = True) -> pd.DataFrame:
    """Return a new frame: ``df`` plus this module's engineered columns.

    See the module docstring for the feature definitions, the disjoint
    skip-state semantics, and the zero-division policy (NaN, never 0).

    Invariants:
        ``df`` is never mutated. Original columns keep their names, order,
        and values; engineered columns are appended in the fixed order skip
        profiles -> HA1 long-NA count -> household -> BMI -> ordinal. Known
        input columns absent from ``df`` are skipped, so a small test frame
        works; skip-profile groups with no member columns emit zeros, keeping
        that schema stable. The HA1 count is emitted when any HA1A-HA1G source
        is present and treats absent sources as zero.

    Failure modes:
        Only from invalid input dtypes (e.g. a string ``BM1``), via the float
        conversion. Missing columns never raise.
    """
    engineered = df.copy()
    source_columns = [column for column in df.columns if not column.endswith(FLAG_SUFFIX)]

    # 1. Survey-block skip profiles, then global totals over all sources.
    for prefix in SKIP_PREFIXES:
        members = [column for column in source_columns if column.startswith(prefix)]
        not_applicable, no_answer, genuine_nan = _skip_state_counts(df, members)
        engineered[f"SKIP_{prefix}_NA"] = not_applicable
        engineered[f"SKIP_{prefix}_SR"] = no_answer
        engineered[f"SKIP_{prefix}_NAN"] = genuine_nan
    not_applicable, no_answer, genuine_nan = _skip_state_counts(df, source_columns)
    engineered["SKIP_ALL_NA"] = not_applicable
    engineered["SKIP_ALL_SR"] = no_answer
    engineered["SKIP_ALL_NAN"] = genuine_nan

    # 2. Exact long-variant count in HA1A-HA1G. This is intentionally not a
    # startswith count: the short sentinel is already represented by SKIP_HA_NA.
    if any(column in df.columns for column in HA1_COLUMNS):
        long_na_count = pd.Series(0, index=df.index, dtype="int64")
        for column in HA1_COLUMNS:
            if column in df.columns:
                long_na_count += (df[column] == HA1_LONG_NA_VARIANT).astype("int64")
        engineered[HA1_LONG_NA_COUNT] = long_na_count

    # 3. Household composition. Each feature is emitted only when its own
    # inputs exist; adults is computed first because the child ratio needs it.
    adults: pd.Series | None = None
    if HOUSEHOLD_TOTAL in df.columns and HOUSEHOLD_CHILDREN in df.columns:
        adults = df[HOUSEHOLD_TOTAL].astype("float64") - df[HOUSEHOLD_CHILDREN].astype("float64")
        engineered["HH_ADULTS"] = adults
    if HOUSEHOLD_TOTAL in df.columns and HOUSEHOLD_INACTIVE in df.columns:
        engineered["HH_INACT_SHARE"] = _safe_divide(
            df[HOUSEHOLD_INACTIVE], df[HOUSEHOLD_TOTAL]
        )
    if HOUSEHOLD_TOTAL in df.columns and HOUSEHOLD_ACTIVE in df.columns:
        engineered["HH_ACT_SHARE"] = _safe_divide(df[HOUSEHOLD_ACTIVE], df[HOUSEHOLD_TOTAL])
    if adults is not None:
        engineered["HH_CHILD_ADULT_RATIO"] = _safe_divide(df[HOUSEHOLD_CHILDREN], adults)

    # 4. BMI. A zero height is masked to NaN before squaring, so it cannot
    # produce inf; NaN inputs propagate on their own.
    if HEIGHT_COLUMN in df.columns and WEIGHT_COLUMN in df.columns:
        height_m = df[HEIGHT_COLUMN].astype("float64") / 100.0
        height_m = height_m.where(height_m != 0)
        engineered["BMI"] = df[WEIGHT_COLUMN].astype("float64") / height_m**2

    # 5. Explicit ordinal encodings. Unmapped levels (sentinels, NaN) become
    # NaN via Series.map, so a skip never turns into a false low rank.
    if ordinal:
        for column, mapping in ORDINAL_MAPPINGS.items():
            if column not in df.columns:
                continue
            engineered[f"{column}{ORDINAL_SUFFIX}"] = df[column].map(mapping)

    return engineered
