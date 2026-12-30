# Anomalias de perfil — campeão TE selecionado

Os exemplos usam apenas `row_index` posicional (0…10961); `PID` e `HHID` não são exportados. As previsões são OOF honestas dos cinco row-folds, não o ajuste em 100% usado para o teste.

## Critérios

- Erro extremo: `|y_pred − y_true| ≥ 4` bandas.
- Alta confiança pedida: `p_raw[y_pred] ≥ 0,50`, onde `p_raw` é a probabilidade combinada antes dos multiplicadores. A confiança depois da escala de decisão normalizada é apresentada separadamente e não é uma recalibração.
- Resposta válida: célula não nula e fora de `Sem resposta`, `Não aplicável`, da variante longa de HA1 e `NR`.
- Módulo 55+: HA1A–HA1G, PC1A–PC1E e IN15; bandas 0–8 correspondem a 15–54 anos na tabela oficial.
- Estudante sénior/reformado jovem usa o `MAINSTAT` e o `AGE_RANGE` verdadeiro; a travessia 8↔9 é um diagnóstico do modelo, não uma prova de erro do inquérito.

## Contagens exatas

| Métrica | Contagem | % de 10962 |
|---|---|---|
| n_train | 10962 | — |
| n_extreme_error_abs_ge_4 | 78 | 0.7115 |
| n_extreme_high_confidence_raw_p_ge_0_50 | 12 | 0.1095 |
| n_extreme_high_confidence_adjusted_p_ge_0_50 | 11 | 0.1003 |
| n_structural_55plus_module_under55 | 0 | 0.0000 |
| n_structural_male_pa7_valid | 0 | 0.0000 |
| n_structural_male_pa8_valid | 0 | 0.0000 |
| n_structural_male_pa7_or_pa8_valid | 0 | 0.0000 |
| n_extreme_student_senior | 1 | 0.0091 |
| n_extreme_retired_young | 3 | 0.0274 |
| n_extreme_crosses_55_boundary | 0 | 0.0000 |
| n_requested_raw_student_senior | 0 | 0.0000 |
| n_requested_raw_retired_young | 1 | 0.0091 |
| n_requested_raw_crosses_55_boundary | 0 | 0.0000 |

## Perfis mais comuns

Pool: erros extremos com p_raw≥0,50 (n=12).

| Perfil | Sexo | Verdadeiro | Previsto | n | % do pool |
|---|---|---|---|---|---|
| reformado | Homem | 11 | 15 | 2 | 16.667 |
| reformado | Mulher | 15 | 11 | 2 | 16.667 |
| desempregado | Mulher | 2 | 8 | 1 | 8.333 |
| desempregado | Mulher | 6 | 2 | 1 | 8.333 |
| empregado | Mulher | 3 | 7 | 1 | 8.333 |
| empregado | Mulher | 8 | 4 | 1 | 8.333 |
| empregado | Mulher | 15 | 11 | 1 | 8.333 |
| incapacidade | Homem | 3 | 7 | 1 | 8.333 |
| reformado | Homem | 3 | 8 | 1 | 8.333 |
| reformado | Mulher | 11 | 15 | 1 | 8.333 |

## Exemplos anonimizados (até 5)

| Linha | Verdadeiro | Previsto | Abs. erro | p_raw | p_ajustado | Perfil |
|---|---|---|---|---|---|---|
| 151 | 2 | 8 | 6 | 0.9829 | 0.9722 | 2→8; Mulher; desempregado; Casado; Casal sem filhos; agregado=2.0; crianças0-13=0.0; módulos55+=0 |
| 4886 | 3 | 8 | 5 | 0.8011 | 0.7098 | 3→8; Homem; reformado; Casado; Outro tipo de agregado; agregado=2.0; crianças0-13=0.0; módulos55+=0 |
| 8064 | 15 | 11 | 4 | 0.8649 | 0.8649 | 15→11; Mulher; empregado; Divorciado; Agregado unipessoal; agregado=1.0; crianças0-13=0.0; módulos55+=13 |
| 9582 | 15 | 11 | 4 | 0.6519 | 0.6519 | 15→11; Mulher; reformado; Casado; Casal com todos os filhos >= 25 anos; agregado=3.0; crianças0-13=0.0; módulos55+=13 |
| 465 | 15 | 11 | 4 | 0.6277 | 0.6277 | 15→11; Mulher; reformado; Divorciado; Agregado unipessoal; agregado=1.0; crianças0-13=0.0; módulos55+=13 |

## Inconsistências estruturais diretas

- Bandas 0–8 com qualquer resposta válida nos 13 módulos 55+: **0**.
- Homens com PA7_NAC válida: **0**; PA8_NAC válida: **0**; qualquer uma: **0**.
- Se a contagem é zero, não existem exemplos verdadeiros dessa classe; não são criados exemplos sintéticos.

Sem exemplos estruturais: as duas verificações diretas têm contagem zero.

Estes zeros descrevem o ficheiro de treino atual; não provam que o inquirido não possa ter uma idade ou perfil incoerente noutros módulos.
