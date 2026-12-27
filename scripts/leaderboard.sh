#!/usr/bin/env sh
# Wrapper: imprime o leaderboard formatado sem argumentos.
# Funciona a partir de qualquer diretório; resolve a root do repo sozinho.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec awk -f "$REPO/scripts/pretty_leaderboard.awk" "$REPO/outputs/leaderboard.csv"
