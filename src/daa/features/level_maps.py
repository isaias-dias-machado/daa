"""Level maps: the survey's text levels turned into explicit numeric codes.

Provenance: a team member's ``replace_map_fact`` dictionary (reviewed and
cleaned on 2026-12-29), applied through ``DataFrame.replace``. This module
keeps the useful part of that work and fixes what the review found.

Design, following ``recode.py``'s rule-book argument:

- Every mapping here is a **fixed lookup**, not learned from rows, so applying
  it at load time (in ``load_train``/``load_test``) cannot leak across CV
  folds. Learned transforms (frequency encoding, target encoding, rare-level
  grouping) do **not** belong here; the frequency-encoding snippet that
  accompanied the original dictionary was dropped for two reasons: it was
  computed on the full training frame (leakage under CV), and its five target
  columns (``JOBISCO_COD``, ``LOCNACE_COD``, ``IN62``, ``IN21``, ``IN14``) have
  only 8–15 levels each, where one-hot encoding loses nothing.
- **Sentinels become NaN plus a ``<COL>_FLAG`` companion column**, exactly like
  ``recode.py``: ``'Sem resposta'``, ``'Não aplicável'``, the long
  ``'Não aplicável (nunca tentou...)'`` variant, and ``'NR'`` are routing
  facts, and the flag keeps which one each row had. Their old numeric codes
  (-1, 0, 2, 3 depending on the column) are discarded so every column follows
  one convention.
- **Strict guard**: a non-null level that is neither in the column's map nor a
  known sentinel raises ``ValueError`` listing the values. ``DataFrame.replace``
  silently left such levels as strings; this module refuses instead.
- **Pure**: the input frame is never mutated; a copy is returned. Columns not
  present in the frame are skipped, so small test frames work.

What was changed relative to the original dictionary (all measured against
``data/`` on 2026-12-29):

- **Quantities and buckets stay with ``recode.py``** (``BM1``, ``BM2``,
  ``IN2``–``IN4``, ``AM3``/``AM5``, ``DH2``/``DH4``, ``SK2``, ``PE2``/``PE4``/
  ``PE6``/``PE8``/``PE7``/``PE9``, ``IN29``, ``IN45``/``IN47``,
  ``IN55``/``IN56``/``IN57``/``IN59``, ``HHNBPERS_COD``,
  ``HHNBPERS_0_13_COD``, ``HO12_COD``, ``HO34_COD``, ``IN25``, ``IN26``). The
  original maps covered only their sentinels there, leaving numeric strings
  behind and producing mixed-type columns; ``recode.py`` parses them fully.
- **Nominal columns are left to one-hot encoding** instead of arbitrary codes:
  ``REGION``, ``MARSTALEGAL``, ``HHTYPE``, ``MAINSTAT``, ``IN5``, ``IN44``,
  ``IN49``, ``IN22``, ``BIRTHPLACE_COD``, ``BIRTHPLACEFATH_COD``,
  ``BIRTHPLACEMOTH_COD``, ``CITIZEN_COD``. Coding nominal types 1..7 invents
  an order the data does not support.
- **Left nominal pending their meaning**: ``PA1`` (mixed ``YYYYMM`` and text
  buckets; the old ``'Há mais de 1 ano': 2017`` code was a magic number),
  ``IN24`` (years plus one text level), ``IN19``, ``AL1``, ``AL6`` (recency /
  consumption scales whose "never" or "stopped consuming" state breaks a
  single ordinal code).
- **Ordering bugs fixed**: ``AL2``/``AL4`` coded 'Em nenhum dos dias' as the
  maximum (now 0); ``AL3``/``AL5`` coded '0 bebidas por dia' as 17 (now 0);
  ``PA2``/``PA3``/``PA4`` skipped code 2 (now contiguous 0–4); ``IN1`` had
  Sim=1/Não=2 (now Não=0/Sim=1 like every other yes/no column).
- ``IN13`` and ``AC1A`` stay with the project: ``explicit_spec`` drops them as
  near-constant, so they are not mapped here.

Codes are **labels**, not necessarily contiguous: columns whose codes express
an approximate quantity keep the original numeric values (``AL3``/``AL5``
drinks per day as floors, ``AW2_COD`` bucket floors, ``SS1`` ordinal ranks).
Interpretation of every ordering remains provisional until the survey codebook
confirms it; see ``TODO.md``.
"""

from __future__ import annotations

import pandas as pd

from .recode import FLAG_ANSWER, FLAG_MISSING, flag_column

# Routing / non-answer levels. The long HA1A-HA1G variant and 'NR' appear only
# in specific columns, but listing them here keeps the rule in one place.
SENTINELS = (
    "Sem resposta",
    "Não aplicável",
    "Não aplicável (nunca tentou ou não precisa de o fazer)",
    "NR",
)

# ---------------------------------------------------------------------------
# Shared maps. Columns with the same response scale share one dict object, so
# a correction is made once. Sentinels are never listed in a map: they become
# NaN + flag through SENTINELS above.
# ---------------------------------------------------------------------------

YES_NO = {"Não": 0, "Sim": 1}

# Difficulty scales (none / some / a lot / cannot do at all).
DIFFICULTY = {
    "Nenhuma dificuldade": 1,
    "Alguma dificuldade": 2,
    "Muita dificuldade": 3,
    "Não consegue de todo": 4,
}

# Self-rated health (very bad .. very good).
HEALTH5 = {"Muito mau": 1, "Mau": 2, "Razoável": 3, "Bom": 4, "Muito bom": 5}

# Days per week / per day frequency scales.
FREQ_WEEK5 = {
    "Nunca": 1,
    "Menos de uma vez por semana": 2,
    "1 a 3 vezes por semana": 3,
    "4 a 6 vezes por semana": 4,
    "Uma vez ou mais por dia": 5,
}

# Mental-health days frequency (MH1A-HA1H).
MH_FREQ4 = {
    "Nunca": 1,
    "Vários dias": 2,
    "Mais do que metade dos dias": 3,
    "Quase todos os dias": 4,
}

# Agreement scales (IN50-IN54).
AGREE7 = {
    "Totalmente em desacordo": 1,
    "Em desacordo": 2,
    "Mais ou menos em desacordo": 3,
    "Nem de acordo nem em desacordo": 4,
    "Mais ou menos de acordo": 5,
    "De acordo": 6,
    "Totalmente de acordo": 7,
}

# Recency of an event, fixed contiguous codes (was 0,1,3,4,5 in PA2-PA4).
RECENCY5 = {
    "Nunca": 0,
    "Nos últimos 12 meses": 1,
    "Entre 1 ano e menos de 3 anos": 2,
    "Entre 3 anos e menos de 5 anos": 3,
    "5 anos ou mais": 4,
}

# Recency with a broader scale (PA7_NAC, PA8_NAC); codes kept as designed.
RECENCY_NAC6 = {
    "Nunca": 1,
    "Nos últimos 12 meses": 2,
    "Entre 1 ano e menos de 2 anos": 3,
    "Entre 2 anos e menos de 3 anos": 4,
    "Entre 3 anos e menos de 5 anos": 5,
    "5 anos ou mais": 6,
}

# Sitting-duration buckets (PE3, PE5), in hours.
DURATION_BUCKETS5 = {
    "10 a 29 minutos": 1,
    "30 a 59 minutos": 2,
    "1 hora a menos de 2 horas": 3,
    "2 horas a menos de 3 horas": 4,
    "3 horas ou mais": 5,
}

# Drinks per day as floors (AL3, AL5); '0 bebidas por dia' is now 0, not 17.
DRINKS_FLOOR = {
    "0 bebidas por dia": 0,
    "1 bebida por dia": 1,
    "2 bebidas por dia": 2,
    "3 bebidas por dia": 3,
    "4 a 5 bebidas por dia": 4,
    "6 a 9 bebidas por dia": 6,
    "10 a 15 bebidas por dia": 10,
    "16 ou mais bebidas por dia": 16,
}

# Unmet / met need (UN2A-UN2D).
UN_MET = {
    "Não houve necessidade": 0,
    "Precisou e não satisfez essa necessidade": 1,
    "Precisou e satisfez essa necessidade": 2,
}

BINARY_COLUMNS = (
    "IN1",  # was Sim=1/Não=2; now consistent with every other yes/no column
    "IN6",
    "HS2",
    "AC1B",
    "AC1C",
    "AC_IN1",
    "AC_IN2",
    "AW1",
    "PC2",
    "PC3",
    "HA2",
    "HA3",
    "IN7a",
    "IN7b",
    "IN7c",
    "IN7d",
    "IN7e",
    "IN7f",
    "IN7g",
    "IN7h",
    "IN60",
    "IN61",
    "MD1",
    "MD2",
    "IN63",
    "IN64",
    "IN65",
    "IN66",
    "IN67",
    "NT1",
    "NT2",
    "NT3",
    "IN23",
    "IN28",
    "IN30",
    "IN31",
    "IN32",
    "IN33",
    "IN34",
    "IN35",
    "IN36",
    "IN37",
    "IN38",
    "IN39",
    "IN40",
    "IN41",
    "IN42",
    "SK3",
    "IN461",
    "IN462",
    "IN463",
    "IN464",
    "IN465",
    "IN466",
    "IN467",
    "IN10",
    "IN12",
    *(f"CD1{letter}" for letter in "ABCDEFGHIJKLMNOP"),
)

DIFFICULTY_COLUMNS = (
    "PL2",
    "PL4",
    "PL5",
    "IN8",
    "PL6",
    "IN9",
    "PL7",
    "PL8",
    "PL9_tot",
    "IN15",
    "PC1A",
    "PC1B",
    "PC1C",
    "PC1D",
    "PC1E",
    "HA1A",
    "HA1B",
    "HA1C",
    "HA1D",
    "HA1E",
    "HA1F",
    "HA1G",
)

FREQ_WEEK_COLUMNS = ("DH1", "DH3", "DH5", "DH6", "IN68", "IN69", "IN70", "IN71")
MH_FREQ_COLUMNS = ("MH1A", "MH1B", "MH1C", "MH1D", "MH1E", "MH1F", "MH1G", "MH1H")
AGREE_COLUMNS = ("IN50", "IN51", "IN52", "IN53", "IN54")
RECENCY5_COLUMNS = ("PA2", "PA3", "PA4")
RECENCY_NAC_COLUMNS = ("PA7_NAC", "PA8_NAC")
DURATION_BUCKET_COLUMNS = ("PE3", "PE5")
DRINKS_COLUMNS = ("AL3", "AL5")
UN_MET_COLUMNS = ("UN2A", "UN2B", "UN2C", "UN2D")

CODE_MAPS: dict[str, dict[str, int]] = {
    **{column: YES_NO for column in BINARY_COLUMNS},
    **{column: DIFFICULTY for column in DIFFICULTY_COLUMNS},
    **{column: FREQ_WEEK5 for column in FREQ_WEEK_COLUMNS},
    **{column: MH_FREQ4 for column in MH_FREQ_COLUMNS},
    **{column: AGREE7 for column in AGREE_COLUMNS},
    **{column: RECENCY5 for column in RECENCY5_COLUMNS},
    **{column: RECENCY_NAC6 for column in RECENCY_NAC_COLUMNS},
    **{column: DURATION_BUCKETS5 for column in DURATION_BUCKET_COLUMNS},
    **{column: DRINKS_FLOOR for column in DRINKS_COLUMNS},
    **{column: UN_MET for column in UN_MET_COLUMNS},
    # Binary with a third, non-sentinel state.
    "IN11": {**YES_NO, "Desloca-se em cadeira de rodas": 3},
    "PL1": {**YES_NO, "Cego (não consegue ver de todo)": 2},
    "PL3": {**YES_NO, "Surdo (surdez profunda)": 2},
    "UN1A": {**YES_NO, "Não houve necessidade": 2},
    "UN1B": {**YES_NO, "Não houve necessidade": 2},
    "IN20": {"Não utiliza": 0, "Utiliza": 1},
    # Nominal-looking but ordered by the designer; interpretation provisional.
    "SEX": {"Homem": 0, "Mulher": 1},
    "DEG_URB": {
        "Áreas pouco povoadas": 1,
        "Áreas mediamente povoadas": 2,
        "Áreas densamente povoadas": 3,
    },
    "PARTNERS": {
        "Sem relação de conjugalidade": 2,
        "Com relação de conjugalidade legal ou de facto": 3,
    },
    "FT_PT": {"Tempo parcial": 1, "Tempo completo": 2},
    "JOBSTAT_COD": {
        "Trabalhador por conta própria": 1,
        "Trabalhador por conta de outrem com contrato sem termo": 2,
        "Trabalhador por conta de outrem com trabalho temporário ou a termo": 3,
    },
    "AC2": {
        "Não foi necessária intervenção": 1,
        "Intervenção médica ou de enfermeiro": 2,
        "Cuidados em hospital (com ou sem internamento)": 3,
    },
    "IC2": {"Familiar do respondente": 1, "Não familiar do respondente": 2},
    # Genuine ordinal scales.
    "HATLEVEL": {
        "Nenhum nível completado": 0,
        "Básico 1º e 2º ciclo": 1,
        "Básico 3º ciclo": 2,
        "Secundário": 3,
        "Pós secundário": 4,
        "C.T.Superior Profissional": 5,
        "Bacharelato ou licenciatura 1º ciclo": 6,
        "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7,
        "Doutoramento": 8,
    },
    "HHINCOME": {
        "1º quintil": 1,
        "2º quintil": 2,
        "3º quintil": 3,
        "4º quintil": 4,
        "5º quintil": 5,
    },
    "HS3": {"Nada limitado": 1, "Limitado mas não severamente": 2, "Severamente limitado": 3},
    "HS1": HEALTH5,
    "CD2": HEALTH5,
    "PN1": {
        "Nenhuma": 1,
        "Muito ligeira": 2,
        "Ligeira": 3,
        "Moderada": 4,
        "Intensa": 5,
        "Muito intensa": 6,
    },
    "PN2": {
        "Nada": 1,
        "Um pouco": 2,
        "De forma moderada": 3,
        "Bastante": 4,
        "De forma extrema": 5,
    },
    "AM1": {"Nunca": 1, "Há menos de 6 meses": 2, "6 a menos de 12 meses": 3, "Há 12 meses ou mais": 4},
    "AM2": {"Nunca": 1, "Há menos de 12 meses": 2, "Há 12 meses ou mais": 3},
    "AM4": {"Nunca": 1, "Há menos de 12 meses": 2, "Há 12 meses ou mais": 3},
    "IN18": {
        "Nunca": 1,
        "Menos de uma vez por semana": 2,
        "Algumas vezes por semana": 3,
        "Todos os dias, apenas de manhã": 4,
        "Todos os dias, apenas antes de se deitar": 5,
        "Todos os dias, de manhã e antes de se deitar": 6,
        "Todos os dias, de manhã, após o almoço e antes de se deitar": 7,
    },
    "PA5": {
        "Nunca": 0,
        "Nos últimos 12 meses": 1,
        "Entre 1 ano e menos de 2 anos": 2,
        "Entre 2 anos e menos de 3 anos": 3,
        "3 anos ou mais": 4,
    },
    "PA6": {
        "Nunca": 0,
        "Nos últimos 12 meses": 1,
        "Entre 1 ano e menos de 5 anos": 2,
        "Entre 5 anos e menos de 10 anos": 3,
        "10 anos ou mais": 4,
    },
    "PE1": {
        "Não executa nenhuma das tarefas indicadas": 0,
        "Sentada ou em pé em atividades que envolvem um esforço físico ligeiro": 1,
        "Em movimento ou em tarefas que exigem um esforço físico moderado": 2,
        "Em trabalhos pesados ou fisicamente exigentes": 3,
    },
    "IN27": {
        "Não fumou": 1,
        "Ocasionalmente (menos de uma vez por mês)": 2,
        "Ocasionalmente (uma vez por mês)": 3,
        "Ocasionalmente (alguns dias por mês)": 4,
        "Ocasionalmente (alguns dias por semana)": 5,
        "Diariamente": 6,
    },
    "IN43": {
        "Não fuma": 1,
        "Já fumou, mas atualmente não fuma": 2,
        "Fuma ocasionalmente": 3,
        "Fuma diariamente": 4,
    },
    "SK6": {"Nunca": 1, "Não, mas já utilizou": 2, "Sim, ocasionalmente": 3, "Sim, diariamente": 4},
    "SK5": {
        "Nunca ou quase nunca": 1,
        "Menos de uma vez por semana": 2,
        "Pelo menos uma vez por semana (mas não diariamente)": 3,
        "Diariamente, menos de 1 hora por dia": 4,
        "Diariamente, 1 hora ou mais por dia": 5,
    },
    "AL2": {"Em nenhum dos dias": 0, "1 dia": 1, "2 dias": 2, "3 dias": 3, "4 dias": 4},
    "AL4": {"Em nenhum dos dias": 0, "1 dia": 1, "2 dias": 2, "3 dias": 3},
    "AW2_COD": {"1-7": 1, "8-14": 8, "15-30": 15, "31-180": 31, ">= 181": 181},
    "IC3": {"Menos de 10 horas": 1, "Entre 10 horas e menos de 20 horas": 2, "20 horas ou mais": 3},
    "SS1": {"Nenhuma": 1, "1 ou 2": 2, "3 a 5": 3, "6 ou mais": 6},
    "SS2": {
        "Não consegue avaliar": 1,
        "Nenhuma preocupação e interesse": 2,
        "Pouca preocupação e interesse": 3,
        "Alguma preocupação e interesse": 4,
        "Muita preocupação e interesse": 5,
    },
    "SS3": {"Muito difícil": 1, "Difícil": 2, "Possível": 3, "Fácil": 4, "Muito fácil": 5},
}

# Columns deliberately NOT mapped here, with the reason. Guarded by tests so a
# column cannot end up owned by two layers.
EXCLUDED_REASONS: dict[str, str] = {
    # Owned by recode.py (numeric parsing / buckets / HHMM durations).
    **{column: "recode.py parses this column" for column in (
        "BM1", "BM2", "IN2", "IN3", "IN4", "AM3", "AM5", "DH2", "DH4", "SK2",
        "PE2", "PE4", "PE6", "PE8", "PE7", "PE9", "IN29", "IN45", "IN47",
        "IN55", "IN56", "IN57", "IN59", "HHNBPERS_COD", "HHNBPERS_0_13_COD",
        "HO12_COD", "HO34_COD", "IN25", "IN26",
    )},
    # Nominal: one-hot preserves the levels without inventing an order.
    **{column: "nominal; left to one-hot encoding" for column in (
        "REGION", "MARSTALEGAL", "HHTYPE", "MAINSTAT", "IN5", "IN44", "IN49",
        "IN22", "BIRTHPLACE_COD", "BIRTHPLACEFATH_COD", "BIRTHPLACEMOTH_COD",
        "CITIZEN_COD",
    )},
    # Mixed or non-ordinal scales; meaning pending the codebook.
    "PA1": "mixed YYYYMM and text buckets; left nominal pending its meaning",
    "IN24": "years plus one text level; left nominal pending its meaning",
    "IN19": "recency scale with a 'never' state; left nominal",
    "AL1": "consumption frequency with a 'stopped consuming' state; left nominal",
    "AL6": "consumption frequency with a 'stopped consuming' state; left nominal",
    # Dropped by explicit_spec as near-constant.
    "IN13": "dropped by explicit_spec (near-constant)",
    "AC1A": "dropped by explicit_spec (near-constant)",
}


def _encode_column(series: pd.Series, mapping: dict[str, int], column: str):
    """Return ``(values, flags)`` for one mapped column.

    Mirrors ``recode._parse_column``: NaN becomes the ``missing`` flag, a
    sentinel becomes NaN plus its own flag level, a mapped level becomes its
    code plus the ``answer`` flag, and anything else is collected and raised
    after the loop so one error lists every unknown value of the column.
    """
    values: list[float | None] = []
    flags: list[str] = []
    unknown: set[str] = set()

    for raw in series:
        if pd.isna(raw):
            values.append(None)
            flags.append(FLAG_MISSING)
            continue
        text = str(raw).strip()
        if text in SENTINELS:
            values.append(None)
            flags.append(text)
            continue
        if text in mapping:
            values.append(float(mapping[text]))
            flags.append(FLAG_ANSWER)
            continue
        unknown.add(text)
        values.append(None)
        flags.append(FLAG_MISSING)

    if unknown:
        raise ValueError(
            f"column {column!r} has levels missing from its level map: {sorted(unknown)}"
        )
    return (
        pd.Series(values, index=series.index, dtype="float64"),
        pd.Series(flags, index=series.index, dtype="object"),
    )


def apply_level_maps(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with the level-mapped columns encoded.

    Purpose:
        Apply ``CODE_MAPS`` to every mapped column present in ``frame`` and
        append one ``<COL>_FLAG`` companion per mapped column, following the
        same flag convention as ``recode.py``.

    Invariants:
        Pure: the input is never mutated; the result is a copy with mapped
        columns as ``float64`` (codes plus NaN) and flag columns as text.
        Columns absent from ``frame`` are skipped. Nothing is learned from the
        rows, so this is safe at load time, outside the CV folds.

    Failure modes:
        ``TypeError`` when ``frame`` is not a DataFrame.
        ``ValueError`` when a mapped column contains a level that is neither
        in its map nor a known sentinel (the message lists the levels).
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("apply_level_maps expects a pandas DataFrame with named columns")
    output = frame.copy()
    # Mapped columns are replaced in place; the flag columns are new, so they
    # are added in one concat instead of one insertion per column (which
    # would leave the frame highly fragmented with ~160 new columns).
    flag_columns: dict[str, pd.Series] = {}
    for column, mapping in CODE_MAPS.items():
        if column not in output.columns:
            continue
        values, flags = _encode_column(output[column], mapping, column)
        output[column] = values
        flag_columns[flag_column(column)] = flags
    if flag_columns:
        flags_frame = pd.DataFrame(flag_columns, index=output.index)
        output = pd.concat([output, flags_frame], axis=1)
    return output
