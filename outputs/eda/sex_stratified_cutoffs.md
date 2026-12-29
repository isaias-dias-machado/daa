# SEX-stratified skip-logic and response cutoffs

The scan uses the same **255 recoded inputs** as the previous global scan, separately for **Homem, Mulher**. Rate-based scans use **|rate(k+1) − rate(k)| ≥ 0.15**. A change in the identity of the modal category is also reported independently of that numeric threshold, and is explicitly labelled in the `rule` column. Specific-response and modal scans are restricted to transitions wholly inside bands **1–7** or **12–15**; sentinel metrics cover all adjacent transitions and are labelled by focus zone.

## Method and cautions

- Denominators are all rows in each `SEX × AGE_RANGE` cell. `nan_rate` is post-recoding, so parsed sentinels can appear as NaN; `genuine_nan_or_missing_flag_rate` separates the `missing` flag where available. `nao_aplicavel_any_rate` includes the long HA1 variant; `nao_aplicavel_exact_rate` retains the old exact definition.
- Specific responses exclude NaN, `Não aplicável` variants, and `Sem resposta`; `Nunca`, `Sim`, and recency categories are found automatically. Modal categories also exclude non-answers, but rates use the full cell denominator.
- `rule=rate_jump>=0.15` marks a thresholded rate jump. `rule=category_change_only` marks a modal identity change with `|Δrate|<0.15`; `rule=category_change+rate_jump` marks both. Thus modal identity changes are not silently presented as thresholded rate jumps.
- Scanned metrics with zero flagged rows: `genuine_nan_or_missing_flag_rate`, `sem_resposta_rate`. In particular, this explicitly reports the zero-result checks for `Sem resposta` and genuine/missing-flag rates when applicable.
- `low_support=yes` means fewer than 30 rows in either cell or, for a specific response/mode, fewer than 5 occurrences. A zero sentinel count is not by itself marked low-support because it can be a real routing cliff. This is a caution, not a significance test/filter. No multiple-testing correction is applied; support/counts remain in the CSV.
- Exploratory scan only; no model validation. Full results: `sex_stratified_cutoffs.csv`.

## SEX × band support

| band | Homem | Mulher |
| --- | --- | --- |
| 0 | 96 | 111 |
| 1 | 91 | 81 |
| 2 | 195 | 204 |
| 3 | 173 | 204 |
| 4 | 182 | 267 |
| 5 | 281 | 366 |
| 6 | 384 | 475 |
| 7 | 390 | 472 |
| 8 | 386 | 519 |
| 9 | 479 | 535 |
| 10 | 440 | 622 |
| 11 | 475 | 565 |
| 12 | 412 | 588 |
| 13 | 301 | 522 |
| 14 | 242 | 408 |
| 15 | 181 | 315 |

## Flag counts by sex, metric, rule, and zone

| sex | metric | rule | focus_zone | flagged_rows |
| --- | --- | --- | --- | --- |
| Homem | modal_category | category_change+rate_jump | bands_1_7 | 3 |
| Homem | modal_category | category_change_only | bands_12_15 | 54 |
| Homem | modal_category | category_change_only | bands_1_7 | 91 |
| Homem | modal_category | rate_jump>=0.15 | bands_12_15 | 15 |
| Homem | modal_category | rate_jump>=0.15 | bands_1_7 | 20 |
| Homem | nan_rate | rate_jump>=0.15 | bands_1_7 | 2 |
| Homem | nan_rate | rate_jump>=0.15 | focus_boundary | 1 |
| Homem | nao_aplicavel_any_rate | rate_jump>=0.15 | bands_12_15 | 6 |
| Homem | nao_aplicavel_any_rate | rate_jump>=0.15 | bands_1_7 | 19 |
| Homem | nao_aplicavel_any_rate | rate_jump>=0.15 | focus_boundary | 7 |
| Homem | nao_aplicavel_any_rate | rate_jump>=0.15 | outside_focus | 25 |
| Homem | nao_aplicavel_exact_rate | rate_jump>=0.15 | bands_12_15 | 6 |
| Homem | nao_aplicavel_exact_rate | rate_jump>=0.15 | bands_1_7 | 19 |
| Homem | nao_aplicavel_exact_rate | rate_jump>=0.15 | focus_boundary | 7 |
| Homem | nao_aplicavel_exact_rate | rate_jump>=0.15 | outside_focus | 25 |
| Homem | specific_response_rate | rate_jump>=0.15 | bands_12_15 | 17 |
| Homem | specific_response_rate | rate_jump>=0.15 | bands_1_7 | 40 |
| Mulher | modal_category | category_change+rate_jump | bands_1_7 | 6 |
| Mulher | modal_category | category_change_only | bands_12_15 | 55 |
| Mulher | modal_category | category_change_only | bands_1_7 | 100 |
| Mulher | modal_category | rate_jump>=0.15 | bands_12_15 | 11 |
| Mulher | modal_category | rate_jump>=0.15 | bands_1_7 | 25 |
| Mulher | nan_rate | rate_jump>=0.15 | bands_1_7 | 4 |
| Mulher | nan_rate | rate_jump>=0.15 | focus_boundary | 2 |
| Mulher | nan_rate | rate_jump>=0.15 | outside_focus | 2 |
| Mulher | nao_aplicavel_any_rate | rate_jump>=0.15 | bands_12_15 | 3 |
| Mulher | nao_aplicavel_any_rate | rate_jump>=0.15 | bands_1_7 | 32 |
| Mulher | nao_aplicavel_any_rate | rate_jump>=0.15 | focus_boundary | 10 |
| Mulher | nao_aplicavel_any_rate | rate_jump>=0.15 | outside_focus | 47 |
| Mulher | nao_aplicavel_exact_rate | rate_jump>=0.15 | bands_12_15 | 3 |
| Mulher | nao_aplicavel_exact_rate | rate_jump>=0.15 | bands_1_7 | 32 |
| Mulher | nao_aplicavel_exact_rate | rate_jump>=0.15 | focus_boundary | 10 |
| Mulher | nao_aplicavel_exact_rate | rate_jump>=0.15 | outside_focus | 47 |
| Mulher | specific_response_rate | rate_jump>=0.15 | bands_12_15 | 17 |
| Mulher | specific_response_rate | rate_jump>=0.15 | bands_1_7 | 54 |

## Largest jumps with adequate descriptive support

| sex | column | transition | metric | rule | category | rate_band_k | rate_band_k_plus_1 | jump | support_band_k | support_band_k_plus_1 | count_band_k | count_band_k_plus_1 | modal_band_k | modal_band_k_plus_1 | low_support | in_selected_40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mulher | HA1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1F | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1G | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | IN15 | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | IN15 | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1A | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1B | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1C | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1D | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Homem | HA1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1F | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1G | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | IN15 | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | IN15 | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | PC1A | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | PC1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | PC1B | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1C | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1D | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | PC1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Mulher | HA1A | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.001869 | -0.998131 | 519 | 535 | 519 | 1 |  |  | no | no |
| Mulher | HA1B | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.001869 | -0.998131 | 519 | 535 | 519 | 1 |  |  | no | no |
| Mulher | HA1C | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.001869 | -0.998131 | 519 | 535 | 519 | 1 |  |  | no | no |
| Mulher | HA1G | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.001869 | -0.998131 | 519 | 535 | 519 | 1 |  |  | no | yes |
| Homem | HA1G | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.004175 | -0.995825 | 386 | 479 | 386 | 2 |  |  | no | yes |
| Homem | HA1B | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.008351 | -0.991649 | 386 | 479 | 386 | 4 |  |  | no | no |
| Mulher | HA1F | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.024299 | -0.975701 | 519 | 535 | 519 | 13 |  |  | no | no |
| Homem | HA1C | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.031315 | -0.968685 | 386 | 479 | 386 | 15 |  |  | no | no |
| Mulher | HA1D | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.037383 | -0.962617 | 519 | 535 | 519 | 20 |  |  | no | no |
| Homem | HA1D | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.087683 | -0.912317 | 386 | 479 | 386 | 42 |  |  | no | no |
| Homem | HA1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.112735 | -0.887265 | 386 | 479 | 386 | 54 |  |  | no | no |

## Largest jumps overall (including low-support warnings)

| sex | column | transition | metric | rule | category | rate_band_k | rate_band_k_plus_1 | jump | support_band_k | support_band_k_plus_1 | count_band_k | count_band_k_plus_1 | modal_band_k | modal_band_k_plus_1 | low_support | in_selected_40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mulher | HA1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1F | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | HA1G | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | IN15 | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | IN15 | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1A | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | yes |
| Mulher | PC1B | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1C | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1D | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1E | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Mulher | PC1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 519 | 535 | 519 | 0 |  |  | no | no |
| Homem | HA1A | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1B | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1C | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1D | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1E | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1F | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | no |
| Homem | HA1G | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | IN15 | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | IN15 | 8->9 | nao_aplicavel_exact_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |
| Homem | PC1A | 8->9 | nao_aplicavel_any_rate | rate_jump>=0.15 |  | 1.000000 | 0.000000 | -1.000000 | 386 | 479 | 386 | 0 |  |  | no | yes |

## Screening/health-related columns: strongest rows per sex

| sex | column | transition | metric | rule | category | rate_band_k | rate_band_k_plus_1 | jump | support_band_k | support_band_k_plus_1 | count_band_k | count_band_k_plus_1 | modal_band_k | modal_band_k_plus_1 | low_support | in_selected_40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Homem | AM1 | 2->3 | modal_category | category_change_only |  | 0.374359 | 0.427746 | 0.053387 | 195 | 173 | 73 | 74 | Há menos de 6 meses | Há 12 meses ou mais | no | no |
| Homem | AM1 | 4->5 | modal_category | category_change_only |  | 0.423077 | 0.377224 | -0.045853 | 182 | 281 | 77 | 106 | Há 12 meses ou mais | Há menos de 6 meses | no | no |
| Homem | AM1 | 5->6 | modal_category | category_change_only |  | 0.377224 | 0.419271 | 0.042047 | 281 | 384 | 106 | 161 | Há menos de 6 meses | Há 12 meses ou mais | no | no |
| Homem | AM2 | 3->4 | modal_category | category_change_only |  | 0.520231 | 0.582418 | 0.062186 | 173 | 182 | 90 | 106 | Há 12 meses ou mais | Há menos de 12 meses | no | no |
| Homem | AM2 | 2->3 | modal_category | category_change_only |  | 0.543590 | 0.520231 | -0.023359 | 195 | 173 | 106 | 90 | Há menos de 12 meses | Há 12 meses ou mais | no | no |
| Mulher | AM4 | 14->15 | modal_category | category_change_only |  | 0.553922 | 0.507937 | -0.045985 | 408 | 315 | 226 | 160 | Há menos de 12 meses | Há 12 meses ou mais | no | no |
| Mulher | AM4 | 1->2 | modal_category | category_change_only |  | 0.481481 | 0.485294 | 0.003813 | 81 | 204 | 39 | 99 | Há 12 meses ou mais | Há menos de 12 meses | no | no |
| Homem | IN16 | 14->15 | modal_category | category_change_only |  | 0.074380 | 0.049724 | -0.024656 | 242 | 181 | 18 | 9 | Extração de um dente | Fazer uma prótese dentária fixa ou removível | no | yes |
| Homem | IN16 | 12->13 | modal_category | category_change_only |  | 0.087379 | 0.073090 | -0.014289 | 412 | 301 | 36 | 22 | Fazer uma prótese dentária fixa ou removível | Vigilância / Rotina | no | yes |
| Homem | IN16 | 2->3 | modal_category | category_change_only |  | 0.189744 | 0.202312 | 0.012569 | 195 | 173 | 37 | 35 | Vigilância / Rotina | Higienização | no | yes |
| Homem | IN16 | 13->14 | modal_category | category_change_only |  | 0.073090 | 0.074380 | 0.001290 | 301 | 242 | 22 | 18 | Vigilância / Rotina | Extração de um dente | no | yes |
| Mulher | IN16 | 5->6 | modal_category | category_change_only |  | 0.254098 | 0.191579 | -0.062519 | 366 | 475 | 93 | 91 | Vigilância / Rotina | Higienização | no | yes |
| Mulher | IN16 | 4->5 | modal_category | category_change_only |  | 0.198502 | 0.254098 | 0.055596 | 267 | 366 | 53 | 93 | Higienização | Vigilância / Rotina | no | yes |
| Mulher | IN16 | 2->3 | modal_category | category_change_only |  | 0.250000 | 0.205882 | -0.044118 | 204 | 204 | 51 | 42 | Vigilância / Rotina | Higienização | no | yes |
| Mulher | IN16 | 13->14 | modal_category | category_change_only |  | 0.063218 | 0.044118 | -0.019101 | 522 | 408 | 33 | 18 | Vigilância / Rotina | Extração de um dente | no | yes |
| Mulher | IN16 | 12->13 | modal_category | category_change_only |  | 0.066327 | 0.063218 | -0.003108 | 588 | 522 | 39 | 33 | Higienização | Vigilância / Rotina | no | yes |
| Mulher | IN17 | 6->7 | modal_category | category_change_only |  | 0.147368 | 0.165254 | 0.017886 | 475 | 472 | 70 | 78 | Porque não precisou | Porque é muito caro | no | no |
| Mulher | PA7_NAC | 5->6 | modal_category | rate_jump>=0.15 |  | 0.653005 | 0.345263 | -0.307742 | 366 | 475 | 239 | 164 | Nunca | Nunca | no | yes |
| Mulher | PA7_NAC | 5->6 | specific_response_rate | rate_jump>=0.15 | Nunca | 0.653005 | 0.345263 | -0.307742 | 366 | 475 | 239 | 164 |  |  | no | yes |
| Mulher | PA7_NAC | 6->7 | specific_response_rate | rate_jump>=0.15 | Nunca | 0.345263 | 0.146186 | -0.199077 | 475 | 472 | 164 | 69 |  |  | no | yes |
| Mulher | PA7_NAC | 14->15 | specific_response_rate | rate_jump>=0.15 | Nunca | 0.164216 | 0.355556 | 0.191340 | 408 | 315 | 67 | 112 |  |  | no | yes |
| Mulher | PA7_NAC | 12->13 | specific_response_rate | rate_jump>=0.15 | 5 anos ou mais | 0.137755 | 0.318008 | 0.180253 | 588 | 522 | 81 | 166 |  |  | no | yes |
| Mulher | PA7_NAC | 6->7 | specific_response_rate | rate_jump>=0.15 | Nos últimos 12 meses | 0.258947 | 0.413136 | 0.154188 | 475 | 472 | 123 | 195 |  |  | no | yes |
| Mulher | PA7_NAC | 6->7 | modal_category | category_change_only |  | 0.345263 | 0.413136 | 0.067872 | 475 | 472 | 164 | 195 | Nunca | Nos últimos 12 meses | no | yes |
| Mulher | PA7_NAC | 12->13 | modal_category | category_change_only |  | 0.270408 | 0.318008 | 0.047599 | 588 | 522 | 159 | 166 | Entre 1 ano e menos de 2 anos | 5 anos ou mais | no | yes |
| Mulher | PA8_NAC | 2->3 | modal_category | rate_jump>=0.15 |  | 0.710784 | 0.308824 | -0.401961 | 204 | 204 | 145 | 63 | Nunca | Nunca | no | no |
| Mulher | PA8_NAC | 2->3 | specific_response_rate | rate_jump>=0.15 | Nunca | 0.710784 | 0.308824 | -0.401961 | 204 | 204 | 145 | 63 |  |  | no | no |
| Mulher | PA8_NAC | 1->2 | modal_category | rate_jump>=0.15 |  | 0.925926 | 0.710784 | -0.215142 | 81 | 204 | 75 | 145 | Nunca | Nunca | no | no |
| Mulher | PA8_NAC | 1->2 | specific_response_rate | rate_jump>=0.15 | Nunca | 0.925926 | 0.710784 | -0.215142 | 81 | 204 | 75 | 145 |  |  | no | no |
| Mulher | PA8_NAC | 3->4 | modal_category | category_change_only |  | 0.308824 | 0.348315 | 0.039491 | 204 | 267 | 63 | 93 | Nunca | Nos últimos 12 meses | no | no |
