# Excluded/raw-column audit

Current raw shapes: train **10,962 × 237**, test **3,655 × 236**. Recoded train/test frames have **265** columns each; the explicit spec retains **255 inputs** (31 numeric + 224 nominal) and drops 10 columns.

## Method

- Inventory = raw train/test columns outside the 255 inputs, plus `WGT` even when absent and derived constant `_FLAG` columns separately. IDs, target, administrative fields, and candidate predictive exclusions are distinct.
- Numeric drift = two-sample KS on finite values; categorical drift = total variation distance (TVD), missing retained as a level. ID overlap is reported instead of interpreting IDs as predictors.
- Association is global and within bands **3–7** and **12–14**. Numeric columns use continuous MI and Kruskal–Wallis on complete cases; categorical columns use discrete MI and bias-corrected Cramér's V, missing as a category. These are univariate diagnostics, not validated feature gains; sparse expected cells/local support are flagged in the CSV.

## Inventory and objective readings

| column | origin | role | train/test presence | drift | global association | bands 3–7 association | bands 12–14 association | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PID | raw | identifier | train=True; test=True | ID overlap count=0.0000 | not interpreted: identifier | not interpreted: identifier | not interpreted: identifier | Correctly excluded as an identifier; train/test ID overlap=0. |
| HHID | raw | identifier | train=True; test=True | ID overlap count=0.0000 | not interpreted: identifier | not interpreted: identifier | not interpreted: identifier | Correctly excluded as an identifier; train/test ID overlap=0. |
| PROXY | raw | constant inferred drop | train=True; test=True | KS statistic=0.0000 (p=1) | MI=0.0000; KW H=0.0000 (constant within this zone) | MI=0.0000; KW H=0.0000 (constant within this zone) | MI=0.0000; KW H=0.0000 (constant within this zone) | Constant in the current raw frame(s); exclusion is supported by zero usable variation. |
| REFYEAR | raw | explicit preprocessing drop | train=True; test=True | KS statistic=0.0018 (p=1) | MI=0.0069; KW H=29.5748; p=0.0136 | MI=0.0000; KW H=5.2278; p=0.265 | MI=0.0000; KW H=0.9528; p=0.621 | Administrative interview metadata; drift/association is audit evidence only, not a person-level age attribute; explicit drop remains the default. |
| REFMONTH | raw | explicit preprocessing drop | train=True; test=True | KS statistic=0.0162 (p=0.464) | MI=0.0000; KW H=14.3408; p=0.5 | MI=0.0000; KW H=3.7833; p=0.436 | MI=0.0000; KW H=0.4656; p=0.792 | Administrative interview metadata; drift/association is audit evidence only, not a person-level age attribute; explicit drop remains the default. |
| COUNTRY | raw | constant inferred drop | train=True; test=True | total variation distance=0.0000; max level Δ=0.00 pp | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | Constant in the current raw frame(s); exclusion is supported by zero usable variation. |
| AGE_RANGE | raw | target | train=True; test=False | present in only one frame | not interpreted: target | not interpreted: target | not interpreted: target | Target only; correctly excluded from predictors and absent from test. |
| AC1A | raw | explicit preprocessing drop | train=True; test=True | total variation distance=0.0026; max level Δ=0.26 pp | MI=0.0024; V=0.0349; p=0.00231 (ok; sparse expected cells caution) | MI=0.0014; V=0.0000; p=0.561 (ok; sparse expected cells caution) | MI=0.0009; V=0.0000; p=0.432 (ok; sparse expected cells caution) | Rare response column (86 Sim and 20 Sem resposta in train); audit association is exploratory and support is limited; do not add without domain justification. |
| IN13 | raw | explicit preprocessing drop | train=True; test=True | total variation distance=0.0006; max level Δ=0.05 pp | MI=0.0013; V=0.0174; p=0.147 (ok; sparse expected cells caution) | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0009; V=0.0075; p=0.37 (ok; sparse expected cells caution) | Near-constant routing column (10,955/10,962 Não aplicável in train); too sparse for a reliable split, so the explicit drop is reasonable. |
| WGT | raw | survey weight | train=False; test=False | absent from both current files | not computable: column absent | not computable: column absent | not computable: column absent | Absent in current train and test; no weight, drift, or AGE_RANGE×SEX×REGION conclusion is possible. |
| HHNBPERS_0_13_COD_FLAG | derived | derived constant flag | train=True; test=True | total variation distance=0.0000; max level Δ=0.00 pp | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | Constant derived flag; no variation and no predictive signal in the current train frame. |
| HHNBPERS_COD_FLAG | derived | derived constant flag | train=True; test=True | total variation distance=0.0000; max level Δ=0.00 pp | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | MI=0.0000; V=0.0000 (constant within this zone) | Constant derived flag; no variation and no predictive signal in the current train frame. |

## WGT verdict

**WGT is absent from both current raw files.** Its correlation with `AGE_RANGE`, any `AGE_RANGE × SEX × REGION` association, and whether test weights mirror train weights are **not computable on current data**. This is absence of evidence, not zero correlation. Older `data_v1`/`reports/01` results are not measurements on this dataset.

## Derived exclusions and cautions

- `HHNBPERS_COD_FLAG` and `HHNBPERS_0_13_COD_FLAG` are derived companions, not raw columns; they are constant in current recoded train and listed separately.
- `PID` and `HHID` are unique identifiers; exclusion is correct and no predictor association is claimed.
- `REFYEAR`, `REFMONTH`, `IN13`, and `AC1A` are explicit drops. Measured associations do not by themselves justify adding administrative or extremely sparse columns.
- Full level counts, missing rates, local sample sizes, expected-cell diagnostics, and exact metrics are in `excluded_columns_audit.csv`.
