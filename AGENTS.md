# Project context

Read `context/README.md` first.

- Do not bulk-load `context/`; open only what the task needs. Default-loaded: this file
  and `context/README.md` (≤ 5 KB total); everything else is on demand.
- PDFs under `context/slides/` are binary; text extraction loses diagrams. Use
  `context/notes/slides-index.md` to pick the deck and page range, then extract only
  those pages: `pdftotext -layout -f N -l M "context/slides/<file>" -`.
- `context/notes/` is study material, not requirements. For requirements use
  `context/assignment/enunciado.md`; for competition rules use
  `context/competition/kaggle.md`; for data facts use `data/` and
  `context/competition/data-dictionary.md`.
- `data/` is local-only and not version-controlled. If it is missing, stop and ask;
  do not synthesize data. In use: `dataset_train.csv` (10,962 × 237),
  `dataset_test_X.csv` (3,655 × 236), `example_submission_10.csv` (format template;
  every value is a placeholder). `data_v1/` does not exist.
- The `AGE_RANGE` band coding is open; see `TODO.md`. Do not state a band mapping as
  fact.

## Relatório

- Fonte: este ficheiro; limite: 20 páginas.
- Resultados baseados no Kaggle; avisar experiências em falta.
- Resultado em falta: `TODO` descritivo ou comentário LaTeX (`% TODO:`).
- Metodologia: validação cruzada; resultados na secção própria.
- Não referenciar código; não será avaliado.
- Texto direto, sem ruído; na dúvida, parágrafos curtos.
- Evitar «A exportação bruta do inquérito»; preferir «dataset original» ou «dataset raw».
- Exemplo a evitar: «A seleção de variáveis teve como objetivo obter um conjunto mais
  pequeno de entradas preditivas, e não fatores causais da idade».
- Exemplo de ruído: «Sem o alvo, as tabelas de treino e de teste ficam com 265 colunas cada».
