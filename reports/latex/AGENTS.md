# Regras do relatório

- Requisitos e limite de 20 páginas: `context/assignment/enunciado.md` (caminho
  relativo à raiz do repositório).
- Escrever em português europeu, com texto direto e sem rodeios; na dúvida, usar
  frases e parágrafos curtos.
- Descrever a validação cruzada na metodologia e os respetivos resultados na
  secção de resultados.
- Na secção da competição, usar as pontuações públicas reais do Kaggle e
  apresentá-las sempre lado a lado com os valores locais correspondentes de
  `outputs/leaderboard.csv` (F1 macro médio ± desvio padrão na validação
  cruzada), para permitir a comparação entre CV e Kaggle. Se faltar um dos
  resultados de uma experiência relevante, avisar o utilizador e deixar um
  comentário LaTeX descritivo: `% TODO: ...`.
- Evitar detalhes de implementação na análise. Na reprodutibilidade, incluir os
  passos e comandos exigidos pelo enunciado.
