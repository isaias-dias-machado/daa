# Fecho da fase de modelação — TE-4/TE-5

**Sem treino de modelos base. Sem upload Kaggle.** A seleção é feita apenas entre `te4_clean` e `te5_clean`; Champion e Stack6 são comparadores. A regra one-SE está em `final_protocol.json`.

## Comparação honesta (5 row-folds, 80/20)

| Núcleo | Combinador | Regra | F1 médio | Desvio | Pooled | Gap | Selecionado |
|---|---|---|---|---|---|---|---|
| champion_old | ordinal_stacking_local_logit | +multipliers_L2_0.005 | 0.505087 | 0.001771 | 0.506644 | 0.007511 |  |
| champion_old | ordinal_stacking_local_logit | +multipliers_L2_0.01 | 0.504347 | 0.002882 | 0.505777 | 0.008352 |  |
| champion_old | ordinal_stacking_local_logit | +prior_matching | 0.506313 | 0.002531 | 0.506615 | 0.003627 |  |
| champion_old | ordinal_stacking_local_logit | argmax | 0.508442 | 0.004247 | 0.508716 | 0.000514 |  |
| champion_old | soft_voting | +multipliers_L2_0.005 | 0.506446 | 0.006692 | 0.506746 | 0.003110 |  |
| champion_old | soft_voting | +multipliers_L2_0.01 | 0.506446 | 0.006692 | 0.506746 | 0.003110 |  |
| champion_old | soft_voting | +prior_matching | 0.505742 | 0.008622 | 0.505887 | 0.003894 |  |
| champion_old | soft_voting | argmax | 0.504221 | 0.007192 | 0.504398 | 0.004262 |  |
| stack6_old | ordinal_stacking_local_logit | +multipliers_L2_0.005 | 0.510341 | 0.005126 | 0.511107 | 0.004688 |  |
| stack6_old | ordinal_stacking_local_logit | +multipliers_L2_0.01 | 0.510925 | 0.005724 | 0.511601 | 0.003994 |  |
| stack6_old | ordinal_stacking_local_logit | +prior_matching | 0.505751 | 0.004731 | 0.505778 | 0.005483 |  |
| stack6_old | ordinal_stacking_local_logit | argmax | 0.507471 | 0.005374 | 0.507593 | 0.002581 |  |
| stack6_old | soft_voting | +multipliers_L2_0.005 | 0.505669 | 0.006993 | 0.506015 | 0.005696 |  |
| stack6_old | soft_voting | +multipliers_L2_0.01 | 0.505669 | 0.006993 | 0.506015 | 0.005696 |  |
| stack6_old | soft_voting | +prior_matching | 0.506254 | 0.011353 | 0.506974 | 0.004259 |  |
| stack6_old | soft_voting | argmax | 0.502601 | 0.007478 | 0.502722 | 0.006489 |  |
| te4_clean | ordinal_stacking_local_logit | +multipliers_L2_0.005 | 0.506934 | 0.009781 | 0.507631 | 0.003635 |  |
| te4_clean | ordinal_stacking_local_logit | +multipliers_L2_0.01 | 0.505976 | 0.008647 | 0.506787 | 0.004527 | SIM |
| te4_clean | ordinal_stacking_local_logit | +prior_matching | 0.501554 | 0.009317 | 0.502038 | 0.005479 |  |
| te4_clean | ordinal_stacking_local_logit | argmax | 0.503097 | 0.011360 | 0.503267 | 0.003224 |  |
| te4_clean | soft_voting | +multipliers_L2_0.005 | 0.500055 | 0.008154 | 0.500399 | 0.008172 |  |
| te4_clean | soft_voting | +multipliers_L2_0.01 | 0.500055 | 0.008154 | 0.500399 | 0.008172 |  |
| te4_clean | soft_voting | +prior_matching | 0.501507 | 0.006183 | 0.501599 | 0.002891 |  |
| te4_clean | soft_voting | argmax | 0.500893 | 0.007241 | 0.500977 | 0.003477 |  |
| te5_clean | ordinal_stacking_local_logit | +multipliers_L2_0.005 | 0.505770 | 0.009119 | 0.506609 | 0.005287 |  |
| te5_clean | ordinal_stacking_local_logit | +multipliers_L2_0.01 | 0.506158 | 0.009538 | 0.506966 | 0.004881 |  |
| te5_clean | ordinal_stacking_local_logit | +prior_matching | 0.503382 | 0.009880 | 0.503558 | 0.003964 |  |
| te5_clean | ordinal_stacking_local_logit | argmax | 0.504367 | 0.011076 | 0.504499 | 0.001790 |  |
| te5_clean | soft_voting | +multipliers_L2_0.005 | 0.499968 | 0.005552 | 0.500481 | 0.007235 |  |
| te5_clean | soft_voting | +multipliers_L2_0.01 | 0.499968 | 0.005552 | 0.500481 | 0.007235 |  |
| te5_clean | soft_voting | +prior_matching | 0.499513 | 0.007971 | 0.499516 | 0.006159 |  |
| te5_clean | soft_voting | argmax | 0.499543 | 0.007618 | 0.499563 | 0.005730 |  |

**Selecionado:** `te4_clean:ordinal_stacking_local_logit:+multipliers_L2_0.01` — 0.505975992 ± 0.008646781; pooled 0.506787459; gap 0.004527169.

A melhor média TE é `te4_clean:ordinal_stacking_local_logit:+multipliers_L2_0.005` (0.506933944); o limiar one-SE é 0.502559872. A seleção reutiliza a mesma tabela e é exploratória, não aninhada.

**Aviso global:** as referências não foram excluídas da comparação. Consultar as linhas `champion_old` e `stack6_old` antes de decidir uma submissão manual; o ficheiro pedido é explicitamente o núcleo TE selecionado, não uma alegação de melhor F1 global.

## Diagnóstico global e por banda

- Acerto exato: **5569/10962 = 50.802773%**.
- Acerto dentro de ±1 banda: **9746/10962 = 88.907134%**.
- F1 macro pooled OOF honesto: **0.506787459**.

| Banda | Suporte | F1 | Precision | Recall | Erro adjacente | Banda mais confundida | n |
|---|---|---|---|---|---|---|---|
| 0 | 207 | 0.855072 | 0.855072 | 0.855072 | 0.115942 | 1 | 24 |
| 1 | 172 | 0.452722 | 0.446328 | 0.459302 | 0.511628 | 2 | 62 |
| 2 | 399 | 0.596129 | 0.614362 | 0.578947 | 0.343358 | 3 | 69 |
| 3 | 377 | 0.446452 | 0.434673 | 0.458886 | 0.355438 | 4 | 78 |
| 4 | 449 | 0.290244 | 0.320755 | 0.265033 | 0.487751 | 5 | 133 |
| 5 | 647 | 0.405573 | 0.406202 | 0.404946 | 0.455951 | 6 | 200 |
| 6 | 859 | 0.405702 | 0.383420 | 0.430733 | 0.424913 | 7 | 206 |
| 7 | 862 | 0.437116 | 0.421791 | 0.453596 | 0.475638 | 6 | 231 |
| 8 | 905 | 0.646853 | 0.684340 | 0.613260 | 0.280663 | 7 | 254 |
| 9 | 1014 | 0.701362 | 0.691939 | 0.711045 | 0.271203 | 10 | 275 |
| 10 | 1062 | 0.675250 | 0.684058 | 0.666667 | 0.333333 | 9 | 311 |
| 11 | 1040 | 0.578278 | 0.588645 | 0.568269 | 0.329808 | 12 | 297 |
| 12 | 1000 | 0.428112 | 0.395922 | 0.466000 | 0.431000 | 11 | 233 |
| 13 | 823 | 0.331878 | 0.341026 | 0.323208 | 0.510328 | 12 | 272 |
| 14 | 650 | 0.369788 | 0.378422 | 0.361538 | 0.427692 | 13 | 166 |
| 15 | 496 | 0.488069 | 0.528169 | 0.453629 | 0.302419 | 14 | 150 |

A matriz completa está em `final_confusion_matrix.csv`; as previsões e confianças em `final_oof_predictions.csv`.

## Sanity check da submissão manual

Estado: **passed**; linhas: **3655**; IDs 0…3654: **True**; CRLF: **3656**; NaN: **0**; 16 classes: **True**.

SHA-256: `41abc6734adfdb58e01606707bc042a258d634701646d9377a46d16a5bf8d879`. O ficheiro é `outputs/submissions/sub_final_te_clean.csv`; não foi enviado.

| Banda | Teste % | OOF honesto % | Treino real % | Teste−treino pp | Alerta |
|---|---|---|---|---|---|
| 0 | 1.450 | 1.888 | 1.888 | -0.438 | — |
| 1 | 2.025 | 1.615 | 1.569 | 0.456 | — |
| 2 | 2.982 | 3.430 | 3.640 | -0.658 | — |
| 3 | 4.104 | 3.631 | 3.439 | 0.665 | — |
| 4 | 3.803 | 3.384 | 4.096 | -0.293 | — |
| 5 | 5.062 | 5.884 | 5.902 | -0.841 | — |
| 6 | 9.302 | 8.803 | 7.836 | 1.466 | — |
| 7 | 7.715 | 8.456 | 7.864 | -0.148 | — |
| 8 | 8.044 | 7.398 | 8.256 | -0.212 | — |
| 9 | 9.685 | 9.506 | 9.250 | 0.435 | — |
| 10 | 9.166 | 9.442 | 9.688 | -0.522 | — |
| 11 | 9.384 | 9.159 | 9.487 | -0.103 | — |
| 12 | 10.862 | 10.737 | 9.122 | 1.739 | — |
| 13 | 7.606 | 7.115 | 7.508 | 0.098 | — |
| 14 | 5.116 | 5.665 | 5.930 | -0.813 | — |
| 15 | 3.694 | 3.886 | 4.525 | -0.831 | — |

## Anomalias de perfil

- Erros com `abs. erro ≥ 4`: **78**.
- Erros extremos com `p_raw≥0,50`: **12**.
- Mesma contagem com confiança ajustada: **11**.
- Respostas 55+ em bandas 0–8: **0**.
- Homens com PA7/PA8 válida: **0**.

Detalhes, perfis e exemplos anonimizados: `profile_anomalies.md` e `profile_anomalies.csv`.

## Marcos para o LaTeX

| Marco | Configuração | Protocolo | F1 | Desvio | Pooled | Fonte |
|---|---|---|---|---|---|---|
| Hist GB 255 | hist_gb_all_recoded | leaderboard CV; stored mean/std | 0.453067537 | 0.009584877 | — | outputs/leaderboard.csv |
| Hist GB 40 | hist_gb_k40 | leaderboard CV; stored mean/std | 0.451887914 | 0.010353246 | — | outputs/leaderboard.csv |
| SVM | SVM RBF calibrado, 40 colunas, contrato OOF | 15 frozen folds; sample std | 0.468085066 | 0.006911170 | — | outputs/svm_cv.csv |
| Torch | Torch MLP multiclasse sem pesos, 40 colunas | 15 frozen folds; sample std | 0.459052034 | 0.010112897 | — | outputs/torch_mlp_cv_none.csv |
| Torch com pesos | Torch MLP multiclasse com pesos | 15 frozen folds; sample std | 0.457121609 | 0.010272077 | — | outputs/torch_mlp_cv_balanced.csv |
| SVM final (leaderboard) | SVM_final; corrida distinta do contrato OOF | leaderboard CV; stored mean/std | 0.469961179 | 0.006311729 | — | outputs/leaderboard.csv |
| Anterior | anterior; stacking +ordinal | 5-fold row-CV honesto; média/desvio armazenados | 0.498558727 | 0.010818060 | — | outputs/ordinal_multipliers_summary.csv |
| Anterior + ordinais | anterior_plus; stacking +multipliers | 5-fold row-CV honesto; média/desvio armazenados | 0.506232167 | 0.003922709 | — | outputs/ordinal_multipliers_summary.csv |
| LGBM ordinal (15 folds) | lgbm_255_fe_ordinal; argmax | 15 frozen folds; population std | 0.480933122 | 0.007748872 | — | outputs/lgbm_255_fe_ordinal_cv.csv |
| LGBM ordinal (row-CV) | lgbm_255_fe_ordinal; argmax | 5-fold row-CV honesto sobre OOF agregado | 0.491395734 | 0.004623035 | 0.491655076 | outputs/oof/lgbm_255_fe_ordinal/oof_probs.npy |
| Champion 3 ordinais | champion_old:ordinal_stacking_local_logit:argmax | 5-fold row-CV honesto; combinadores sobre OOF fixo | 0.508442023 | 0.004246859 | 0.508716307 | outputs/final_report/te_core_comparison.csv |
| Stack6 | stack6_old:ordinal_stacking_local_logit:+multipliers_L2_0.01 | 5-fold row-CV honesto; combinadores sobre OOF fixo | 0.510924560 | 0.005724262 | 0.511600600 | outputs/final_report/te_core_comparison.csv |
| Melhor te5_clean por F1 | te5_clean:ordinal_stacking_local_logit:+multipliers_L2_0.01 | 5-fold row-CV honesto | 0.506158023 | 0.009537507 | 0.506965704 | outputs/final_report/te_core_comparison.csv |
| Melhor te4_clean por F1 | te4_clean:ordinal_stacking_local_logit:+multipliers_L2_0.005 | 5-fold row-CV honesto | 0.506933944 | 0.009780724 | 0.507631045 | outputs/final_report/te_core_comparison.csv |
| TE final selecionado | te4_clean:ordinal_stacking_local_logit:+multipliers_L2_0.01 | seleção one-SE; ajuste final em 100% dos OOF | 0.505975992 | 0.008646781 | 0.506787459 | outputs/final_report/te_core_comparison.csv |
| fe2 (resultado negativo) | lgbm_255_fe2_ordinal; argmax | 5-fold row-CV recalculado do contrato agregado | 0.490987979 | 0.006291137 | 0.491059931 | outputs/oof/lgbm_255_fe2_ordinal/oof_probs.npy |
| level_maps (resultado negativo) | trio level_maps; ordinal_stacking_local_logit + argmax | 5-fold row-CV honesto | 0.501499938 | 0.007291606 | 0.501458445 | outputs/levelmaps_champion_protocol.json |
| CTR (resultado negativo/condicional) | catboost_ctr_triage | triagem: 5 folds congelados, repetição 0 | 0.458145097 | 0.003524284 | — | outputs/triage_overnight_summary.csv |
| CTR (resultado negativo/condicional) (row-CV) | catboost_ctr_triage; argmax | row-CV da triagem; protocolo misto para referências antigas | 0.458145097 | 0.003940269 | — | outputs/triage_overnight_summary.csv |
| Incerteza em anos (resultado negativo) | catboost_uncertainty_years_triage | triagem: 5 folds congelados, repetição 0 | 0.371004792 | 0.013600229 | — | outputs/triage_overnight_summary.csv |
| Incerteza em anos (resultado negativo) (row-CV) | catboost_uncertainty_years_triage; argmax | row-CV da triagem; protocolo misto para referências antigas | 0.371004792 | 0.015205519 | — | outputs/triage_overnight_summary.csv |

Os valores vazios indicam que a fonte não guarda essa métrica; não foram preenchidos por estimativa. Os rascunhos `main_v2.tex`/`main_v3.tex` não são usados como fonte autoritativa.
