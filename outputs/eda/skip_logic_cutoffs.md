# Skip-logic & age-cutoff scan — AGE_RANGE bands 0–15

Worker 1 EDA, 2026-12-29. Train frame loaded with `daa.data.load_train()` (recoded by
`daa.features.recode`): **10,962 rows × 255 input columns** (31 numeric + 224 nominal, from
`explicit_spec(infer_column_spec(X)).input_columns`). Target `AGE_RANGE`, 16 bands (0–15).
Full per-flag detail: `skip_logic_cutoffs.csv` (same directory).

## Method

- For every one of the 255 input columns and each band k = 0..15, computed three rates:
  NaN rate, exact-string rate of `"Não aplicável"`, exact-string rate of `"Sem resposta"`.
- **Flag rule:** `|rate(k+1) − rate(k)| >= 0.25` for any metric, adjacent bands only
  (15 transitions per column per metric). `jump` in the CSV is signed (`rate(k+1) − rate(k)`).
- Cross-referenced against the k=40 set in `outputs/selected_features.json` (key `columns`).

## Sentinel handling after recoding (what we found)

- 29 quantity/duration/bucket columns are parsed to `float` at load time; their sentinels
  **became NaN** and survive only in the `<COL>_FLAG` companion columns. 27 of those FLAG
  columns are inputs (`HHNBPERS_COD_FLAG`, `HHNBPERS_0_13_COD_FLAG` were dropped as constant).
  For the 31 numeric input columns the two string-sentinel rates are therefore **0 by
  construction** — their skip signal shows up as NaN-rate jumps (PE7, IN26 flagged this way)
  and via their `_FLAG` companions.
- Among the 224 string input columns, **108 still carry exact `"Não aplicável"`** and **209
  carry exact `"Sem resposta"`** — the sentinels were *not* erased for unparsed columns.
- **Variant caveat:** `HA1A`–`HA1G` also contain the long variant
  `"Não aplicável (nunca tentou ou não precisa de o fazer)"`, which occurs only in bands 9–15
  (e.g. HA1A: 8.1% in band 9 rising to 15.9% in band 15). Exact-match rates understate
  "not applicable" for HA1* in bands 9+, but the flagged 8→9 cliff is unaffected (bands 0–8
  are 100% exact `"Não aplicável"`, band 9+ is 0% exact).

## Results overview

- **51 flagged (column, transition, metric) rows** across **33 distinct columns**.
- Flags by metric: `nao_aplicavel_rate` **49**, `nan_rate` **2**, `sem_resposta_rate` **0**.
  "Não aplicável" is pure skip logic and strongly age-routed; "Sem resposta" (refusal) never
  jumps ≥ 0.25 between adjacent bands in any column.
- **10 of the 33 flagged columns are IN the selected 40**; **23 were DROPPED**.
- Band sizes: min 172 (band 1), max 1,062 (band 10) — small bands make rates noisy (caveat).

## Top transitions (by |jump|; full list in the CSV)

| column | transition | metric | rate k | rate k+1 | jump | in selected 40 |
|---|---|---|---|---|---|---|
| HA1A–HA1G (7 cols) | 8->9 | nao_aplicavel_rate | 1.0000 | 0.0000 | -1.0000 | only HA1G |
| PC1A–PC1E (5 cols) | 8->9 | nao_aplicavel_rate | 1.0000 | 0.0000 | -1.0000 | only PC1A |
| IN15 | 8->9 | nao_aplicavel_rate | 1.0000 | 0.0000 | -1.0000 | yes |
| IN23, IN28, NT1, NT2 | 8->9 | nao_aplicavel_rate | 0.4265 | 0.9004 | +0.4739 | IN28, NT1 |
| IN20 | 8->9 | nao_aplicavel_rate | 0.4276 | 0.9004 | +0.4728 | no |
| AW1, FT_PT, IN60, JOBISCO_COD, JOBSTAT_COD, LOCNACE_COD | 1->2 | nao_aplicavel_rate | 0.8953 | 0.5388 | -0.3565 | FT_PT, JOBISCO_COD, JOBSTAT_COD |
| IN22 | 8->9 | nao_aplicavel_rate | 0.5834 | 0.9162 | +0.3327 | yes |
| AL6 | 0->1 | nao_aplicavel_rate | 0.6667 | 0.3372 | -0.3295 | no |
| IN24 | 8->9 | nao_aplicavel_rate | 0.6210 | 0.9250 | +0.3041 | yes |
| IN26_FLAG, IN27, NT3 | 8->9 | nao_aplicavel_rate | 0.6254 | 0.9260 | +0.3006 | no |
| PE7 | 0->1 | nan_rate | 0.2271 | 0.5233 | +0.2962 | no |
| PE7_FLAG | 0->1 | nao_aplicavel_rate | 0.2077 | 0.5000 | +0.2923 | no |
| AW1, FT_PT, IN60, JOBISCO_COD, JOBSTAT_COD, LOCNACE_COD | 2->3 | nao_aplicavel_rate | 0.5388 | 0.2467 | -0.2922 | FT_PT, JOBISCO_COD, JOBSTAT_COD |
| same 6 employment cols | 9->10 | nao_aplicavel_rate | 0.3215 | 0.5942 | +0.2727 | FT_PT, JOBISCO_COD, JOBSTAT_COD |
| same 6 employment cols | 10->11 | nao_aplicavel_rate | 0.5942 | 0.8625 | +0.2683 | FT_PT, JOBISCO_COD, JOBSTAT_COD |
| IN26 | 8->9 | nan_rate | 0.6840 | 0.9398 | +0.2559 | no |

## The hard cutoffs (notable examples)

1. **Band 8→9 is a hard survey routing boundary.** HA1A–HA1G, PC1A–PC1E and IN15 are 100%
   `"Não aplicável"` in *every* band 0–8, then 0% from band 9 on, where real answers appear
   (e.g. PC1A band 9: 1,010 × `"Nenhuma dificuldade"`). These difficulty-rating questions are
   asked **only from band 9 upward**. |jump| = 1.0 is the maximum possible — yet 10 of these
   13 columns (HA1A–HA1F, PC1B–PC1E) were **dropped** from the selected 40; only HA1G, PC1A,
   IN15 were kept.
2. **The mirror image at 8→9 / 9→10:** IN20, IN22, IN23, IN24, IN26(+_FLAG), IN27, IN28, NT1,
   NT2, NT3 jump *up* in `"Não aplicável"` at band 9 and reach 1.0 by band 10 — these questions
   are asked **only up to band ~8/9** and skipped for older bands. IN26's parsed numeric version
   shows the same routing as a NaN-rate jump (0.684 → 0.940 at 8->9, 1.0 at band 10).
3. **Employment block moves in lockstep:** AW1, FT_PT, IN60, JOBSTAT_COD, JOBISCO_COD,
   LOCNACE_COD have *identical* per-band `"Não aplicável"` rates (0.995 band 0 → 0.247 band 3 →
   0.233 band 8 → 0.977 band 12): labor-module questions asked only of working-age respondents.
   Four adjacent transitions flag (1->2, 2->3, 9->10, 10->11). FT_PT, JOBSTAT_COD, JOBISCO_COD
   are in the selected 40; AW1, IN60, LOCNACE_COD were dropped despite the same signal.
4. **PE7 / PE7_FLAG at 0->1:** time-use question not asked of the youngest band (NaN rate
   0.227 → 0.523; FLAG `"Não aplicável"` 0.208 → 0.500). Both dropped.
5. **AL6 at 0->1:** `"Não aplicável"` 0.667 → 0.337 (alcohol module; small bands — 207 vs 172
   rows — so noisier). Dropped.

## Flagged columns vs the selected 40

- **IN the selected 40 (10):** FT_PT, HA1G, IN15, IN22, IN24, IN28, JOBISCO_COD, JOBSTAT_COD,
  NT1, PC1A.
- **DROPPED (23):** AL6, AW1, HA1A, HA1B, HA1C, HA1D, HA1E, HA1F, IN20, IN23, IN26, IN26_FLAG,
  IN27, IN60, LOCNACE_COD, NT2, NT3, PC1B, PC1C, PC1D, PC1E, PE7, PE7_FLAG.
- High-signal drops worth revisiting: the eight 8→9 cliff columns with |jump| = 1.0
  (HA1A–HA1F, PC1B–PC1E) and the lockstep employment columns AW1 / IN60 / LOCNACE_COD.

## Caveats

- Rates are exact-string matches on the recoded frame; the HA1* long variant (above) is not
  counted in `nao_aplicavel_rate`.
- Band sizes vary 172–1,062 rows; flags on small-band transitions (e.g. 0->1, 1->2) are noisier.
- Bands are the raw `AGE_RANGE` codes 0–15; no codebook age mapping was assumed.
- Single-core scan (OMP/OPENBLAS/MKL = 1); no models trained.
