# Relatório matinal — suite noturna de Target Encoding

**Nenhuma submissão Kaggle foi gerada ou enviada.** A avaliação usa apenas contratos homogéneos de 15 folds (3 repetições × 5). Os combinadores e pós-processamentos são ajustados em 80% das linhas e pontuados nas 20% nunca vistas.

## Execução e proteção de RAM

| Bloco | Estado | Minutos ativos | Minutos parede | Código | RAM mínima disponível (GiB) |
|---|---|---|---|---|---|
| lgbm_te_tuned_ordinal | completed | 18.06 | 18.06 | 0 | 5.67 |
| lgbm_te_extratrees_ordinal | completed | 23.61 | 513.97 | 0 | 8.63 |
| xgb_te_tuned_ordinal | stopped_wall_clock_budget | — | 8.24 | — | — |
| catboost_te_ordinal | not_started_wall_clock_budget | 0.00 | 0.00 | — | — |
| torch_resnet_te_ordinal | not_started_wall_clock_budget | 0.00 | 0.00 | — | — |

**Interrupção de wall-clock:** Suspensão/salto do relógio do sistema avançou cerca de 8 h de parede enquanto os timeouts monotónicos mediram menos tempo ativo; o orquestrador e o worker foram terminados manualmente no limite de 9 h. Paragem registada em `2026-12-30T09:35:38.545+00:00`; duração de parede 9.004596 h.

Verificação dos contratos antigos: **passed** (45 ficheiros). Estado no início da avaliação: **stopped_wall_clock_budget**.

## Resultados individuais

| Modelo | 15 folds argmax | Row-CV argmax | +ordinal | L2=0.001 | L2=0.005 | L2=0.01 | L2=0.05 | +prior | Gap L2=0.01 |
|---|---|---|---|---|---|---|---|---|---|
| catboost_255_fe_ordinal | 0.480203 ± 0.010237 | 0.486334 ± 0.012253 | 0.487033 ± 0.007063 | 0.491843 ± 0.013926 | 0.491843 ± 0.013926 | 0.491843 ± 0.013926 | 0.493468 ± 0.013584 | 0.492551 ± 0.013797 | +0.003095 |
| lgbm_255_fe_ordinal | 0.480933 ± 0.007749 | 0.491396 ± 0.004623 | 0.493456 ± 0.008192 | 0.490843 ± 0.008765 | 0.490843 ± 0.008765 | 0.491252 ± 0.009310 | 0.492876 ± 0.008078 | 0.493398 ± 0.010776 | +0.007295 |
| lgbm_te_extratrees_ordinal | 0.486420 ± 0.008231 | 0.490210 ± 0.009062 | 0.487026 ± 0.012995 | 0.491687 ± 0.005616 | 0.491438 ± 0.004652 | 0.492680 ± 0.005091 | 0.493557 ± 0.008010 | 0.492416 ± 0.006322 | +0.003110 |
| lgbm_te_tuned_ordinal | 0.488865 ± 0.008583 | 0.495623 ± 0.007513 | 0.487443 ± 0.012620 | 0.490204 ± 0.005360 | 0.490204 ± 0.005360 | 0.490204 ± 0.005360 | 0.493974 ± 0.007680 | 0.496696 ± 0.009550 | +0.009779 |
| torch_mlp_fe_ordinal | 0.469641 ± 0.011706 | 0.481928 ± 0.013851 | 0.469921 ± 0.006466 | 0.481237 ± 0.011957 | 0.481237 ± 0.011957 | 0.480896 ± 0.012306 | 0.480896 ± 0.012306 | 0.480925 ± 0.009768 | +0.002301 |
| xgb_255_fe_ordinal | 0.483360 ± 0.011633 | 0.488400 ± 0.007448 | 0.491794 ± 0.005366 | 0.492166 ± 0.010714 | 0.490988 ± 0.010353 | 0.489772 ± 0.008434 | 0.488851 ± 0.011239 | 0.489787 ± 0.008370 | +0.006597 |

## Ensembles

Referências reproduzidas: Champion argmax = **0.508442023 ± 0.004246859** (recorde 0.508442023 ± 0.004246859); Stack6 + multiplicadores L2=0.01 = **0.510924560 ± 0.005724262** (recorde 0.510924560 ± 0.005724262).

| Subconjunto | Combinador | Argmax | +ordinal | L2=0.001 | L2=0.005 | L2=0.01 | L2=0.05 | +prior | Gap L2=0.01 |
|---|---|---|---|---|---|---|---|---|---|
| champion_old | ordinal_stacking_local_logit | 0.508442 ± 0.004247 | 0.495943 ± 0.008780 | 0.505087 ± 0.001771 | 0.505087 ± 0.001771 | 0.504347 ± 0.002882 | 0.507986 ± 0.003872 | 0.506313 ± 0.002531 | +0.008352 |
| champion_old | soft_voting | 0.504221 ± 0.007192 | 0.489805 ± 0.005134 | 0.506446 ± 0.006692 | 0.506446 ± 0.006692 | 0.506446 ± 0.006692 | 0.506446 ± 0.006692 | 0.505742 ± 0.008622 | +0.003110 |
| champion_old_plus_te | ordinal_stacking_local_logit | 0.503806 ± 0.006447 | 0.498422 ± 0.011925 | 0.502844 ± 0.006623 | 0.502468 ± 0.006201 | 0.502468 ± 0.006201 | 0.503226 ± 0.006943 | 0.503284 ± 0.008218 | +0.009225 |
| champion_old_plus_te | soft_voting | 0.508076 ± 0.005953 | 0.491777 ± 0.012787 | 0.508181 ± 0.004783 | 0.508181 ± 0.004783 | 0.508181 ± 0.004783 | 0.507531 ± 0.005587 | 0.506033 ± 0.006837 | +0.003664 |
| stack6_old | ordinal_stacking_local_logit | 0.507471 ± 0.005374 | 0.503200 ± 0.006885 | 0.510722 ± 0.004667 | 0.510341 ± 0.005126 | 0.510925 ± 0.005724 | 0.509488 ± 0.003930 | 0.505751 ± 0.004731 | +0.003994 |
| stack6_old | soft_voting | 0.502601 ± 0.007478 | 0.492223 ± 0.007340 | 0.505669 ± 0.006993 | 0.505669 ± 0.006993 | 0.505669 ± 0.006993 | 0.507017 ± 0.006516 | 0.506254 ± 0.011353 | +0.005696 |
| stack6_old_plus_te | ordinal_stacking_local_logit | 0.509278 ± 0.008909 | 0.501035 ± 0.010555 | 0.510667 ± 0.011859 | 0.509779 ± 0.010659 | 0.511527 ± 0.007474 | 0.511457 ± 0.007167 | 0.507465 ± 0.007883 | +0.005140 |
| stack6_old_plus_te | soft_voting | 0.504636 ± 0.005194 | 0.494542 ± 0.007585 | 0.505950 ± 0.006112 | 0.505950 ± 0.006112 | 0.504777 ± 0.007602 | 0.504669 ± 0.006134 | 0.506349 ± 0.006829 | +0.008617 |
| te_all | ordinal_stacking_local_logit | 0.498141 ± 0.010842 | 0.491251 ± 0.017541 | 0.497334 ± 0.008440 | 0.497785 ± 0.008102 | 0.497391 ± 0.008344 | 0.499602 ± 0.009584 | 0.496578 ± 0.011621 | +0.006105 |
| te_all | soft_voting | 0.493424 ± 0.006096 | 0.489195 ± 0.016014 | 0.492176 ± 0.005413 | 0.490484 ± 0.005076 | 0.490484 ± 0.005076 | 0.490020 ± 0.004407 | 0.495081 ± 0.008821 | +0.010412 |

A coluna `Gap L2=0.01` é F1 de treino menos F1 de avaliação; os gaps de todas as regras estão no CSV. O sweep de L2 é uma tabela direta no mesmo row-CV, não uma seleção aninhada de hiperparâmetros.

## Melhor configuração e diagnóstico por banda

Configuração selecionada pelo maior F1 médio no row-CV: **`stack6_old_plus_te:ordinal_stacking_local_logit:+multipliers_L2_0.01`**, com 0.511527 ± 0.007474 e pooled 0.512236. Esta seleção reutiliza a mesma tabela de avaliação e é, portanto, **exploratória**, não uma estimativa aninhada de generalização.

| Banda | Suporte | F1 | Precision | Recall | Erro adjacente | Principal confusão | F1 Champion | Δ vs Champion |
|---|---|---|---|---|---|---|---|---|
| 0 | 207 | 0.874704 | 0.856481 | 0.893720 | 0.077295 | 1 (16) | 0.865471 | 0.009234 |
| **1** | 172 | 0.444444 | 0.473684 | 0.418605 | 0.558140 | 2 (69) | 0.380952 | 0.063492 |
| 2 | 399 | 0.620347 | 0.614251 | 0.626566 | 0.290727 | 1 (59) | 0.619684 | 0.000663 |
| 3 | 377 | 0.438830 | 0.440000 | 0.437666 | 0.371353 | 4 (80) | 0.438247 | 0.000583 |
| **4** | 449 | 0.278388 | 0.308108 | 0.253898 | 0.503341 | 5 (140) | 0.296029 | -0.017641 |
| 5 | 647 | 0.399383 | 0.398462 | 0.400309 | 0.459042 | 6 (199) | 0.399378 | 0.000005 |
| 6 | 859 | 0.414023 | 0.396588 | 0.433062 | 0.422584 | 7 (210) | 0.416898 | -0.002875 |
| 7 | 862 | 0.453099 | 0.429761 | 0.479118 | 0.452436 | 6 (220) | 0.435540 | 0.017559 |
| 8 | 905 | 0.657326 | 0.696782 | 0.622099 | 0.286188 | 7 (259) | 0.668149 | -0.010823 |
| 9 | 1014 | 0.700930 | 0.695821 | 0.706114 | 0.278107 | 10 (282) | 0.707827 | -0.006897 |
| 10 | 1062 | 0.680973 | 0.689855 | 0.672316 | 0.326742 | 9 (306) | 0.685523 | -0.004550 |
| 11 | 1040 | 0.589831 | 0.594146 | 0.585577 | 0.318269 | 12 (296) | 0.584586 | 0.005245 |
| 12 | 1000 | 0.417980 | 0.389465 | 0.451000 | 0.449000 | 11 (248) | 0.428109 | -0.010129 |
| **13** | 823 | 0.309751 | 0.325737 | 0.295261 | 0.534629 | 12 (282) | 0.328784 | -0.019033 |
| **14** | 650 | 0.391001 | 0.394366 | 0.387692 | 0.420000 | 13 (157) | 0.385392 | 0.005608 |
| **15** | 496 | 0.524763 | 0.549669 | 0.502016 | 0.272177 | 14 (135) | 0.498891 | 0.025872 |

O F1 pooled do Champion reproduzido é 0.508716307 (referência 0.508716307). As bandas 1, 4, 13, 14 e 15 estão destacadas a negrito.

## Contratos excluídos e limites do protocolo

| Modelo TE | Motivo de exclusão |
|---|---|
| xgb_te_tuned_ordinal | absent |
| catboost_te_ordinal | absent |
| torch_resnet_te_ordinal | absent |

A avaliação é honesta para combinadores e pós-processamento sobre matriz(es) OOF fixas; não volta a treinar os modelos base dentro de cada row-fold. O `+prior_matching` ajusta rácios entre priors alvo e priors esperados, mais um boost comum às bandas 1, 4 e 15, usando apenas as linhas de treino de cada fold.

## Artefactos

- `outputs/overnight_te_run.log`
- `outputs/overnight_te_summary.csv`
- `outputs/overnight_te_per_band.csv`
- `outputs/overnight_te_report.md`
- tabelas detalhadas e estado em `outputs/overnight_te_runs/`
