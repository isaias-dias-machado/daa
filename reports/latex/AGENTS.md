# Regras do relatório

- Requisitos e limite de 20 páginas: `context/assignment/enunciado.md` (caminho
  relativo à raiz do repositório).
- Escrever em português europeu, com texto direto e sem rodeios; na dúvida, usar
  frases e parágrafos curtos.
- Descrever a validação cruzada na metodologia e os respetivos resultados na
  secção de resultados.
- Na secção da competição, usar as pontuações públicas reais do Kaggle e
  apresentá-las lado a lado com os valores locais correspondentes de
  `outputs/leaderboard.csv` (F1 macro médio ± desvio padrão na validação
  cruzada).
- Se faltar um resultado:
  - não mencionar a falta nem deixar TODOs ou marcadores no relatório;
  - perguntar ao utilizador: «Gerar resultado», «Ignorar» ou «Anotar no
    relatório»;
  - aplicar a escolha: gerar o resultado, ignorar a falta ou anotá-la no
    relatório, respetivamente. «Anotar no relatório» é uma exceção explícita à
    regra de omissão; submissões externas exigem confirmação separada.
- Evitar detalhes de implementação na análise. Na reprodutibilidade, incluir os
  passos e comandos exigidos pelo enunciado.
