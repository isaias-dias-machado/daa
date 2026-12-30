# Triagem para treino noturno — repetição 0, folds 0–4

Gerado em 2026-12-30T00:04:15+00:00. **Não foi iniciado treino noturno e não foi gerada/enviada submissão Kaggle.**

## 0. Hardware e ambiente

| Recurso | Resultado |
|---|---|
| CPU | 8 núcleos lógicos |
| RAM | 15.4 GiB total; 2.4 GiB disponíveis no momento do relatório |
| GPU/CUDA | disponível: False; nvidia-smi indisponível e torch CPU |

| Pacote | Versão | Disponível |
|---|---|---|
| torch | 2.16.0+cpu | sim |
| lightgbm | 4.7.0 | sim |
| catboost | 1.2.10 | sim |
| xgboost | 3.4.1 | sim |
| sklearn | 1.9.1 | sim |
| scipy | 1.15.3 | sim |
| pytabkit | — | não |
| autogluon | — | não |
| tabpfn | — | não |

**Frente 1:** skipped: CPU-only torch 2.16.0+cpu; no GPU/CUDA; pytabkit 1.8.0 installation completed within the installation cap but import failed because torch.jit.script is unavailable; AutoGluon dry-run required pandas 2.3.3 downgrade from 3.0.6; tabpfn unavailable. Installed packages were reverted; no training was started. Missing now: pytabkit, autogluon, tabpfn

## Protocolos e limitação das referências

- Modelos novos: uma repetição, folds congeladas 0–4; OOF `(10962, 16)` e teste `(3655, 16)` em `outputs/oof_triage/`.
- Split interno estratificado de 12%; preprocessing, vocabulários, TE e calibração apenas no subtrain permitido.
- Referências antigas: os CSVs permitem extrair as métricas `repeat=0` das folds 0–4, mas as matrizes OOF persistidas agregam 3 repetições.
- Por isso, a tabela de métricas das folds antigas é uma comparação justa em 5 folds; qualquer ensemble que misture matrizes antigas e novas está marcado **mixed_repeat_diagnostic** e não é uma estimativa homogénea nem deve ser usado isoladamente para promover um modelo.

## 1. Resultado individual

| Modelo | Protocolo das folds | n | F1 folds média | desv. | row-CV argmax | desv. | row-CV +16D | desv. |
|---|---|---|---|---|---|---|---|---|
| lgbm_255_fe_ordinal | ref. repeat-0 (5 folds; run de 15) | 5 | 0.481914 | 0.002375 | 0.491396 | 0.004623 | 0.491252 | 0.009310 |
| catboost_255_fe_ordinal | ref. repeat-0 (5 folds; run de 15) | 5 | 0.480486 | 0.011804 | 0.486334 | 0.012253 | 0.491843 | 0.013926 |
| xgb_255_fe_ordinal | ref. repeat-0 (5 folds; run de 15) | 5 | 0.485437 | 0.009020 | 0.488400 | 0.007448 | 0.489772 | 0.008434 |
| torch_mlp_fe_ordinal | ref. repeat-0 (5 folds; run de 15) | 5 | 0.472916 | 0.010668 | 0.481928 | 0.013851 | 0.480896 | 0.012306 |
| catboost_ctr_triage | novo repeat-0 (5 folds) | 5 | 0.458145 | 0.003524 | 0.458145 | 0.003940 | 0.463844 | 0.004978 |
| catboost_uncertainty_years_triage | novo repeat-0 (5 folds) | 5 | 0.371005 | 0.013600 | 0.371005 | 0.015206 | 0.394098 | 0.005176 |
| lgbm_te_tuned_triage | novo repeat-0 (5 folds) | 5 | 0.490609 | 0.010028 | 0.490609 | 0.011211 | 0.490225 | 0.012908 |

Nos modelos antigos, as colunas row-CV usam as OOF agregadas de 15 folds/3 repetições; nos novos usam apenas repetição 0. Não são colunas homogéneas entre si.

## 2. Impacto no ensemble

Stacking = `ordinal_stacking_local_logit` (local, logit, C=0.1). Os valores são médias no row-CV de 5 folds por linhas, honesto para os combinadores sobre as matrizes fornecidas. `old` = só contratos antigos; `mixed` = antigos + novo repeat-0 (não homogéneo); `new` = só contratos novos repeat-0.

| Subconjunto | Protocolo | Regra | F1 médio | desv. |
|---|---|---|---|---|
| champion_old_15fold | old | +multipliers | 0.504347 | 0.002882 |
| champion_old_15fold | old | argmax | 0.508442 | 0.004247 |
| champion_plus__catboost_ctr_triage | mixed | +multipliers | 0.507818 | 0.004772 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 0.507246 | 0.003072 |
| champion_plus__catboost_uncertainty_years_triage | mixed | +multipliers | 0.504345 | 0.003127 |
| champion_plus__catboost_uncertainty_years_triage | mixed | argmax | 0.508456 | 0.005217 |
| champion_plus__lgbm_te_tuned_triage | mixed | +multipliers | 0.507001 | 0.007994 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 0.503817 | 0.007280 |
| champion_plus_all_new | mixed | +multipliers | 0.509404 | 0.007409 |
| champion_plus_all_new | mixed | argmax | 0.506211 | 0.007106 |
| new_only_all | new | +multipliers | 0.488901 | 0.012762 |
| new_only_all | new | argmax | 0.490400 | 0.013843 |
| six_old_15fold | old | +multipliers | 0.510925 | 0.005724 |
| six_old_15fold | old | argmax | 0.507471 | 0.005374 |
| six_plus__catboost_ctr_triage | mixed | +multipliers | 0.510477 | 0.005242 |
| six_plus__catboost_ctr_triage | mixed | argmax | 0.509446 | 0.007662 |
| six_plus__catboost_uncertainty_years_triage | mixed | +multipliers | 0.509946 | 0.006064 |
| six_plus__catboost_uncertainty_years_triage | mixed | argmax | 0.507859 | 0.005427 |
| six_plus__lgbm_te_tuned_triage | mixed | +multipliers | 0.509545 | 0.003380 |
| six_plus__lgbm_te_tuned_triage | mixed | argmax | 0.506875 | 0.005244 |
| six_plus_all_new | mixed | +multipliers | 0.508990 | 0.005582 |
| six_plus_all_new | mixed | argmax | 0.508097 | 0.004347 |
| champion_plus_positive_new | mixed | +multipliers | 0.506171 | 0.008085 |
| champion_plus_positive_new | mixed | argmax | 0.503413 | 0.006357 |
| new_only_positive | new | +multipliers | 0.489530 | 0.009658 |
| new_only_positive | new | argmax | 0.493127 | 0.011994 |
| six_plus_positive_new | mixed | +multipliers | 0.508696 | 0.004310 |
| six_plus_positive_new | mixed | argmax | 0.507953 | 0.005937 |

Combinações com sinal positivo: catboost_ctr_triage, lgbm_te_tuned_triage. `all_new` inclui todos os contratos concluídos e é apenas secundário.

Reprodução de controlo: champion argmax=0.508442023 (referência 0.508442023); stack de 6 +16D=0.510924560 (referência 0.510924560).

Leitura objetiva: champion+positives argmax=0.503413 vs. champion=0.508442; champion+positives +16D=0.506171 vs. champion +16D=0.504347; stack6+positives +16D=0.508696 vs. stack6=0.510925. Não há ganho de ensemble ≥+0,002 na combinação positiva nem superioridade consistente; o sinal do TE é individual e o do CTR é apenas condicional.

## 3. Bandas críticas

| Configuração | Protocolo | Regra | Banda | Suporte | F1 | Δ F1 vs champion old* | Recall | Erro adjacente | Confusões |
|---|---|---|---|---|---|---|---|---|---|
| new_only_positive | new | argmax | 1 | 172 | 0.375000 | — | 0.313953 | 0.645349 | 2:69;0:42;3:5 |
| new_only_positive | new | argmax | 4 | 449 | 0.290739 | — | 0.276169 | 0.483296 | 5:135;3:82;6:62 |
| new_only_positive | new | argmax | 13 | 823 | 0.322148 | — | 0.320778 | 0.509113 | 12:264;14:155;11:85 |
| new_only_positive | new | argmax | 14 | 650 | 0.361934 | — | 0.356923 | 0.435385 | 13:173;15:110;12:107 |
| new_only_positive | new | argmax | 15 | 496 | 0.479737 | — | 0.441532 | 0.286290 | 14:142;13:89;12:35 |
| new_only_positive | new | +multipliers | 1 | 172 | 0.406780 | — | 0.418605 | 0.540698 | 2:68;0:25;3:4 |
| new_only_positive | new | +multipliers | 4 | 449 | 0.319920 | — | 0.354120 | 0.407572 | 5:119;3:64;6:62 |
| new_only_positive | new | +multipliers | 13 | 823 | 0.322148 | — | 0.320778 | 0.509113 | 12:264;14:155;11:85 |
| new_only_positive | new | +multipliers | 14 | 650 | 0.361934 | — | 0.356923 | 0.435385 | 13:173;15:110;12:107 |
| new_only_positive | new | +multipliers | 15 | 496 | 0.479737 | — | 0.441532 | 0.286290 | 14:142;13:89;12:35 |
| champion_plus_positive_new | mixed | argmax | 1 | 172 | 0.363014 | -0.017939 | 0.308140 | 0.674419 | 2:75;0:41;3:3 |
| champion_plus_positive_new | mixed | argmax | 4 | 449 | 0.317912 | 0.021883 | 0.298441 | 0.465479 | 5:125;3:84;6:66 |
| champion_plus_positive_new | mixed | argmax | 13 | 823 | 0.319255 | -0.009529 | 0.312272 | 0.515188 | 12:273;14:151;11:86 |
| champion_plus_positive_new | mixed | argmax | 14 | 650 | 0.374224 | -0.011169 | 0.370769 | 0.421538 | 13:171;12:105;15:103 |
| champion_plus_positive_new | mixed | argmax | 15 | 496 | 0.488987 | -0.009905 | 0.447581 | 0.304435 | 14:151;13:83;12:31 |
| champion_plus_positive_new | mixed | +multipliers | 1 | 172 | 0.446927 | 0.056395 | 0.465116 | 0.511628 | 2:59;0:29;3:3 |
| champion_plus_positive_new | mixed | +multipliers | 4 | 449 | 0.316397 | 0.001522 | 0.305122 | 0.452116 | 5:113;3:90;6:73 |
| champion_plus_positive_new | mixed | +multipliers | 13 | 823 | 0.319255 | -0.009529 | 0.312272 | 0.515188 | 12:273;14:151;11:86 |
| champion_plus_positive_new | mixed | +multipliers | 14 | 650 | 0.374224 | -0.011169 | 0.370769 | 0.421538 | 13:171;12:105;15:103 |
| champion_plus_positive_new | mixed | +multipliers | 15 | 496 | 0.488987 | -0.009905 | 0.447581 | 0.304435 | 14:151;13:83;12:31 |
| six_plus_positive_new | mixed | argmax | 1 | 172 | 0.400000 | 0.019048 | 0.348837 | 0.633721 | 2:67;0:42;3:2 |
| six_plus_positive_new | mixed | argmax | 4 | 449 | 0.294190 | -0.001839 | 0.265033 | 0.492205 | 5:134;3:87;6:68 |
| six_plus_positive_new | mixed | argmax | 13 | 823 | 0.315315 | -0.013469 | 0.297691 | 0.527339 | 12:282;14:152;11:83 |
| six_plus_positive_new | mixed | argmax | 14 | 650 | 0.380805 | -0.004587 | 0.378462 | 0.416923 | 13:154;15:117;12:105 |
| six_plus_positive_new | mixed | argmax | 15 | 496 | 0.511628 | 0.012737 | 0.487903 | 0.294355 | 14:146;13:71;12:31 |
| six_plus_positive_new | mixed | +multipliers | 1 | 172 | 0.437126 | 0.046593 | 0.424419 | 0.552326 | 2:65;0:30;3:3 |
| six_plus_positive_new | mixed | +multipliers | 4 | 449 | 0.282803 | -0.032073 | 0.247216 | 0.516704 | 5:132;3:100;6:67 |
| six_plus_positive_new | mixed | +multipliers | 13 | 823 | 0.315315 | -0.013469 | 0.297691 | 0.527339 | 12:282;14:152;11:83 |
| six_plus_positive_new | mixed | +multipliers | 14 | 650 | 0.380805 | -0.004587 | 0.378462 | 0.416923 | 13:154;15:117;12:105 |
| six_plus_positive_new | mixed | +multipliers | 15 | 496 | 0.511628 | 0.012737 | 0.487903 | 0.294355 | 14:146;13:71;12:31 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 1 | 172 | 0.366782 | -0.014170 | 0.308140 | 0.668605 | 2:75;0:40;3:3 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 4 | 449 | 0.322657 | 0.026628 | 0.302895 | 0.463252 | 5:127;3:81;6:63 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 13 | 823 | 0.329036 | 0.000252 | 0.325638 | 0.509113 | 12:270;14:149;11:87 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 14 | 650 | 0.390054 | 0.004662 | 0.386154 | 0.426154 | 13:178;15:99;12:91 |
| champion_plus__catboost_ctr_triage | mixed | argmax | 15 | 496 | 0.488839 | -0.010052 | 0.441532 | 0.298387 | 14:148;13:87;12:33 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 1 | 172 | 0.370370 | -0.010582 | 0.319767 | 0.656977 | 2:74;0:39;3:3 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 4 | 449 | 0.283966 | -0.012063 | 0.258352 | 0.510022 | 5:143;3:86;6:64 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 13 | 823 | 0.320346 | -0.008438 | 0.314702 | 0.516403 | 12:269;14:156;11:86 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 14 | 650 | 0.374415 | -0.010977 | 0.369231 | 0.429231 | 13:172;15:107;12:103 |
| champion_plus__lgbm_te_tuned_triage | mixed | argmax | 15 | 496 | 0.501089 | 0.002198 | 0.463710 | 0.288306 | 14:143;13:81;12:33 |

*Delta só é apresentado para configurações `mixed`; é um diagnóstico de protocolo misto, não um ganho homogéneo confirmado. Para `new`, o delta fica em —. O CSV completo `outputs/triage_runs/band_diagnostics.csv` contém as 16 bandas para todos os modelos e ensembles.

## 4. Decisão Go/No-Go e alocação das 9 horas

Cortes aplicados ao F1 argmax das 5 folds: árvores ≈0,483; neural-SOTA >0,470. Ou ganho ≥+0,002 no stacking ordinal. Os ganhos de ensemble que envolvem contratos antigos são apenas diagnóstico misto e estão sinalizados.

| Frente | Estado | Decisão | Base | Tempo 5 folds (s) | Projeção 15 (s, ×3) | F1 individual | Δ champion argmax | Δ champion +16D | Δ 6 argmax | Δ 6 +16D | Horas propostas | Motivo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| triage_sota | skipped | NO-GO | unavailable | 0.0 | 0.0 | — | — | — | — | — | 0.0 | skipped: CPU-only torch 2.16.0+cpu; no GPU/CUDA; pytabkit 1.8.0 installation completed within the installation cap but import failed because torch.jit.script is unavailable; AutoGluon dry-run required pandas 2.3.3 downgrade from 3.0.6; tabpfn unavailable. Installed packages were reverted; no training was started. Missing now: pytabkit, autogluon, tabpfn |
| catboost_ctr_triage | completed | GO (conditional) | mixed_ensemble_only | 546.9 | 1640.6 | 0.458145 | -0.001196 | 0.003470 | 0.001975 | -0.000447 | 3.0 | individual below cutoff; only mixed-repeat ensemble diagnostic passed; conditional GO, not confirmed |
| catboost_uncertainty_years_triage | completed | NO-GO | none | 32.4 | 97.3 | 0.371005 | 0.000014 | -0.000003 | 0.000388 | -0.000979 | 0.0 | below individual cutoff and below +0.002 ensemble diagnostic threshold |
| lgbm_te_tuned_triage | completed | GO (provisional) | individual+mixed_ensemble | 407.8 | 1223.5 | 0.490609 | -0.004625 | 0.002653 | -0.000596 | -0.001380 | 5.0 | individual cutoff passed; mixed ensemble diagnostic also passed; confirm with homogeneous repeat-0 references |

A alocação reserva **1 hora de folga**. Se há 2 frentes GO: 5 h para a mais forte + 3 h para a segunda; se há 3: 4 h + 2,5 h + 1,5 h; se há 1: 8 h. Os blocos destinam-se a confirmação completa/tuning, não apenas à projeção mínima de 15 folds. Um GO condicional baseado apenas em `mixed` deve ser confirmado com referências repeat-0 homogéneas antes de consumir o bloco; se não há GO, não se recomenda consumir as 9 horas.

## 5. Verificações e ficheiros

- Champion e stack de 6 reproduzidos antes do relatório; avaliação demorou 178.3s.
- Contratos novos validados: formas, finito, não negatividade e soma das linhas; contratos antigos apenas lidos.
- `outputs/triage_overnight_summary.csv` é o resumo legível por máquina; tabelas detalhadas e status ficam em `outputs/triage_runs/`.
- Verificação final: `py_compile`, Ruff e `git diff --check` passaram; contratos, métricas argmax independentes, TE e hashes antigos foram verificados.
- **Parar aqui:** nenhum treino noturno foi lançado; nenhuma submissão Kaggle foi gerada ou enviada.
