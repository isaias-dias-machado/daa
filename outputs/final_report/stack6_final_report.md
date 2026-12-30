# Stack6 — configuração final selecionada

**Sem treino de modelos base.** Os ficheiros TE-4 anteriores são mantidos como histórico; todos os novos artefactos têm prefixo `stack6_`. O upload Kaggle foi autorizado separadamente e está registado na adenda final.

## Reprodução do recorde

Configuração: `stack6_old:ordinal_stacking_local_logit:+multipliers_L2_0.01`.

- Row-CV: **0.510924560008 ± 0.005724261978**.
- Pooled: **0.511600600134**.
- Treino médio: **0.514918775727**.
- Gap: **0.003994215719**.
- Diferenças face à fonte `outputs/ordinal_family_evaluation_protocol.json`: `{'mean': 0.0, 'std': 0.0, 'pooled': 0.0, 'train_fit_mean': 0.0, 'generalization_gap': 0.0}`.

A reprodução é honesta para combinadores/pós-processamento sobre OOF fixo; os modelos base não são retreinados nos row-folds e a seleção continua exploratória, não aninhada.

## Métricas globais e por banda

- Acerto exato: **5630/10962 = 51.359241%**.
- Acerto dentro de ±1 banda: **9746/10962 = 88.907134%**.
- F1 macro pooled: **0.511600600134**.

| Banda | Suporte | Precision | Recall | F1 | Erro adjacente | Principal confusão | n |
|---|---|---|---|---|---|---|---|
| 0 | 207 | 0.835556 | 0.908213 | 0.870370 | 0.062802 | 1 | 13 |
| 1 | 172 | 0.459119 | 0.424419 | 0.441088 | 0.546512 | 2 | 63 |
| 2 | 399 | 0.626703 | 0.576441 | 0.600522 | 0.330827 | 1 | 68 |
| 3 | 377 | 0.435961 | 0.469496 | 0.452107 | 0.374005 | 4 | 91 |
| 4 | 449 | 0.310573 | 0.314031 | 0.312292 | 0.454343 | 5 | 113 |
| 5 | 647 | 0.407155 | 0.369397 | 0.387358 | 0.485317 | 6 | 195 |
| 6 | 859 | 0.394273 | 0.416764 | 0.405207 | 0.391153 | 7 | 192 |
| 7 | 862 | 0.443262 | 0.435035 | 0.439110 | 0.486079 | 6 | 213 |
| 8 | 905 | 0.664865 | 0.679558 | 0.672131 | 0.228729 | 7 | 207 |
| 9 | 1014 | 0.698935 | 0.712032 | 0.705423 | 0.272189 | 10 | 276 |
| 10 | 1062 | 0.694553 | 0.672316 | 0.683254 | 0.326742 | 9 | 304 |
| 11 | 1040 | 0.593204 | 0.587500 | 0.590338 | 0.318269 | 12 | 297 |
| 12 | 1000 | 0.386576 | 0.455000 | 0.418006 | 0.441000 | 11 | 249 |
| 13 | 823 | 0.333333 | 0.290401 | 0.310390 | 0.541920 | 12 | 287 |
| 14 | 650 | 0.385093 | 0.381538 | 0.383308 | 0.416923 | 13 | 151 |
| 15 | 496 | 0.537281 | 0.493952 | 0.514706 | 0.290323 | 14 | 144 |

## Submissão e distribuição

Estado: **passed**; linhas: **3655**; CRLF: **3656**; NaN: **0**; 16 classes: **True**.

SHA-256: `ebdf7cbac613c318a24b6ed0c3cd0071c557d54f9db6eed4f4d380091f00b302`. Ficheiro: `outputs/submissions/sub_final_stack6_ordinal_mult.csv`. Upload: **realizado após autorização explícita**; ver adenda final.

| Banda | n teste | Teste % | OOF Stack6 % | Treino real % | Teste−treino pp | Alerta |
|---|---|---|---|---|---|---|
| 0 | 67 | 1.833 | 2.053 | 1.888 | -0.055 | — |
| 1 | 46 | 1.259 | 1.450 | 1.569 | -0.311 | — |
| 2 | 123 | 3.365 | 3.348 | 3.640 | -0.275 | — |
| 3 | 161 | 4.405 | 3.704 | 3.439 | 0.966 | — |
| 4 | 190 | 5.198 | 4.142 | 4.096 | 1.102 | — |
| 5 | 145 | 3.967 | 5.355 | 5.902 | -1.935 | — |
| 6 | 309 | 8.454 | 8.283 | 7.836 | 0.618 | — |
| 7 | 288 | 7.880 | 7.718 | 7.864 | 0.016 | — |
| 8 | 297 | 8.126 | 8.438 | 8.256 | -0.130 | — |
| 9 | 352 | 9.631 | 9.423 | 9.250 | 0.381 | — |
| 10 | 327 | 8.947 | 9.378 | 9.688 | -0.741 | — |
| 11 | 360 | 9.850 | 9.396 | 9.487 | 0.362 | — |
| 12 | 402 | 10.999 | 10.737 | 9.122 | 1.876 | — |
| 13 | 251 | 6.867 | 6.541 | 7.508 | -0.640 | — |
| 14 | 199 | 5.445 | 5.875 | 5.930 | -0.485 | — |
| 15 | 138 | 3.776 | 4.160 | 4.525 | -0.749 | — |

Alertas de distribuição: **0**. Colapsos: **0**.

## Anomalias de perfil

- Erros `|erro| ≥ 4`: **62**.
- Alta confiança raw ≥ 0,50: **13**.
- Alta confiança ajustada ≥ 0,50: **14**.
- Estudantes séniores / reformados jovens nos erros extremos: **0 / 2**.
- Erros extremos que cruzam 8↔9: **0**.
- Inconsistências estruturais 55+ em bandas 0–8 / homens em PA7 ou PA8: **0 / 0**.

Cinco exemplos anonimizados e os perfis completos estão em `stack6_profile_anomalies.md` e `stack6_profile_anomalies.csv`.

## Marcos com papel explícito

| Marco | Estado | Submissão | Nota |
|---|---|---|---|
| Champion 3 ordinais | PARSIMONIOUS_MIN_VARIANCE_ALTERNATIVE | False | Alternativa parcimoniosa de mínima variância: argmax com desvio 0,004246859 e gap 0,000514100, mas F1 médio inferior ao da Stack6. |
| Stack6 | FINAL_SELECTED | True | Configuração final selecionada para a submissão e para os artefactos stack6_; melhor F1 global no row-CV honesto avaliado. |
| Melhor te5_clean por F1 | NEGATIVE_ENSEMBLE_RESULT_TE5 | False | Resultado negativo em ensemble apesar do ganho individual do TE: não supera a Stack6; mantido para histórico e ablação. |
| Melhor te4_clean por F1 | NEGATIVE_ENSEMBLE_RESULT_TE4 | False | Resultado negativo em ensemble apesar do ganho individual do TE: não supera a Stack6; mantido para histórico e ablação. |
| TE final selecionado | NEGATIVE_ENSEMBLE_RESULT_TE4_HISTORICAL | False | Núcleo TE apenas; as referências antigas são comparadores e podem ter F1 superior; Resultado negativo em ensemble apesar do ganho individual do TE: não supera a Stack6; mantido para histórico e ablação. |

O CSV `project_milestones.csv` conserva as 21 linhas; `project_milestones_te4.csv` preserva a versão TE-4 byte-a-byte.

## Adenda — resultado do upload Kaggle autorizado

Depois da autorização explícita, o ficheiro foi enviado uma única vez via CLI para a competição `DAA`.

- **Ref:** `60721852`.
- **Estado:** `SubmissionStatus.COMPLETE`.
- **Data devolvida pela CLI:** `2026-12-30T13:36:06.643000` (fuso não indicado pela CLI).
- **Pontuação pública:** **0,50**, tal como apresentada pela CLI.
- **Pontuação privada:** não fornecida na resposta da CLI; não foi estimada.
- **Submissões restantes após o envio:** 2 no próprio dia.
- **SHA-256 do ficheiro enviado:** `ebdf7cbac613c318a24b6ed0c3cd0071c557d54f9db6eed4f4d380091f00b302`.

| Avaliação | F1 macro |
|---|---:|
| Row-CV honesto, média ± desvio | 0,510924560008 ± 0,005724261978 |
| OOF honesto pooled | 0,511600600134 |
| Kaggle público | 0,50 (valor apresentado pela CLI) |

Fonte estruturada: `stack6_kaggle_submission.json`, obtida com `kaggle competitions submissions DAA --page-size 1 --format json`. Não foi feita qualquer nova submissão durante esta consulta.
