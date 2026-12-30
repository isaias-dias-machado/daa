# Anomalias de perfil — Stack6 + ordinal stacking + multiplicadores L2=0,01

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
| n_extreme_error_abs_ge_4 | 62 | 0.5656 |
| n_extreme_high_confidence_raw_p_ge_0_50 | 13 | 0.1186 |
| n_extreme_high_confidence_adjusted_p_ge_0_50 | 14 | 0.1277 |
| n_structural_55plus_module_under55 | 0 | 0.0000 |
| n_structural_male_pa7_valid | 0 | 0.0000 |
| n_structural_male_pa8_valid | 0 | 0.0000 |
| n_structural_male_pa7_or_pa8_valid | 0 | 0.0000 |
| n_extreme_student_senior | 0 | 0.0000 |
| n_extreme_retired_young | 2 | 0.0182 |
| n_extreme_crosses_55_boundary | 0 | 0.0000 |
| n_requested_raw_student_senior | 0 | 0.0000 |
| n_requested_raw_retired_young | 1 | 0.0091 |
| n_requested_raw_crosses_55_boundary | 0 | 0.0000 |

## Perfis mais comuns

Pool: erros extremos com p_raw≥0,50 (n=13).

| Perfil | Sexo | Verdadeiro | Previsto | n | % do pool |
|---|---|---|---|---|---|
| reformado | Homem | 11 | 15 | 2 | 15.385 |
| reformado | Mulher | 15 | 11 | 2 | 15.385 |
| desempregado | Mulher | 2 | 8 | 1 | 7.692 |
| desempregado | Mulher | 6 | 2 | 1 | 7.692 |
| empregado | Mulher | 3 | 7 | 1 | 7.692 |
| empregado | Mulher | 4 | 8 | 1 | 7.692 |
| empregado | Homem | 6 | 2 | 1 | 7.692 |
| empregado | Mulher | 15 | 11 | 1 | 7.692 |
| incapacidade | Homem | 9 | 15 | 1 | 7.692 |
| reformado | Homem | 3 | 8 | 1 | 7.692 |
| reformado | Mulher | 11 | 15 | 1 | 7.692 |

## Exemplos anonimizados (até 5)

| Linha | Verdadeiro | Previsto | Abs. erro | p_raw | p_ajustado | Perfil |
|---|---|---|---|---|---|---|
| 151 | 2 | 8 | 6 | 0.9658 | 0.9659 | 2→8; Mulher; desempregado; Casado; Casal sem filhos; agregado=2.0; crianças0-13=0.0; módulos55+=0 |
| 3736 | 9 | 15 | 6 | 0.5175 | 0.5175 | 9→15; Homem; incapacidade; Solteiro; Casal com todos os filhos >= 25 anos; agregado=3.0; crianças0-13=0.0; módulos55+=12 |
| 4886 | 3 | 8 | 5 | 0.8153 | 0.8154 | 3→8; Homem; reformado; Casado; Outro tipo de agregado; agregado=2.0; crianças0-13=0.0; módulos55+=0 |
| 8064 | 15 | 11 | 4 | 0.8725 | 0.8724 | 15→11; Mulher; empregado; Divorciado; Agregado unipessoal; agregado=1.0; crianças0-13=0.0; módulos55+=13 |
| 10187 | 6 | 2 | 4 | 0.6747 | 0.5578 | 6→2; Mulher; desempregado; Solteiro; Casal com pelo menos um filho < 25 anos; agregado=6.0; crianças0-13=0.0; módulos55+=0 |

## Inconsistências estruturais diretas

- Bandas 0–8 com qualquer resposta válida nos 13 módulos 55+: **0**.
- Homens com PA7_NAC válida: **0**; PA8_NAC válida: **0**; qualquer uma: **0**.
- Se a contagem é zero, não existem exemplos verdadeiros dessa classe; não são criados exemplos sintéticos.

Sem exemplos estruturais: as duas verificações diretas têm contagem zero.

Estes zeros descrevem o ficheiro de treino atual; não provam que o inquirido não possa ter uma idade ou perfil incoerente noutros módulos.
