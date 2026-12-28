# TODO — open questions

Only actionable questions. Resolved items are listed at the end.

## For the professor

### 1. What is expected at the 2026-11-30 / 2026-12-03 checkpoint?

The enunciado only says "using the means it considers most appropriate".

**Blocks:** what we prepare, and how much must be finished by then.

### 2. Are the two tasks weighted separately?

Analysis and Validation vs. Competition.

**Blocks:** where effort goes in December.

## For the group

- Re-measure the regional distribution before publishing it; if not re-measured,
  mark it "data-explorer-reported".
- Regenerate `reports/01` outputs on current `data/` (237 columns, no `WGT`) before
  quoting them as current results; until then, label them "stored outputs from
  `data_v1/`".
- The recode landed (`src/daa/features/recode.py`, `notebooks/03_recoding.ipynb`):
  the frame now has 265 columns (29 parsed + 29 flags). Any feature count written
  before 2026-11-03 (e.g. "236/234 features") is stale; re-measure before quoting.

## Resolved

- `AGE_RANGE` band 0 — the official table was confirmed against the live Kaggle
  competition page on 2026-12-28: `0 = 15–17, 1 = 18–19, 2 = 20–24, …, 15 = 85+`.
  The alternative `0 = 0–14` hypothesis is ruled out as the official coding, and
  age labels no longer need a caveat. Sources: `context/competition/kaggle.md`,
  `context/competition/data-dictionary.md`.
- `n_estimators` — number of trees / boosting rounds; see `context/notes/ml-reference.md` §10.
- Thresholds fragment — dropped as unreconstructable; see `context/notes/notas-audit.md`.
- Pair plot — kept as a plot; the "super power" claim was dropped.
- Multiclass logistic regression — multinomial (softmax) / one-vs-rest.
