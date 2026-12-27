# pretty_leaderboard.awk — imprime name, macro_f1_mean e git_sha do leaderboard.csv
# ordenado por f1 macro (maior primeiro), em colunas formatadas.
# Uso: awk -f pretty_leaderboard.awk outputs/leaderboard.csv

BEGIN {
    FS = ","
    OFS = ""
    printf "%-32s %10s  %s\n", "model", "f1_macro", "git_sha"
    printf "%s\n", "---------------------------------------------------------------"
}

NR == 1 { next }   # header
$1 == "" { next }  # linhas vazias (ex.: newline final extra)


{
    n++
    model[n] = $3
    f1[n]    = $5 + 0
    sha[n]   = $10
}

END {
    # selection sort decrescente por f1
    for (i = 1; i <= n; i++) {
        best = i
        for (j = i + 1; j <= n; j++)
            if (f1[j] > f1[best]) best = j
        tmp = f1[best];  f1[best]  = f1[i];  f1[i]  = tmp
        tmp = model[best]; model[best] = model[i]; model[i] = tmp
        tmp = sha[best];  sha[best]  = sha[i];  sha[i]  = tmp
    }
    for (i = 1; i <= n; i++)
        printf "%-32s %10.4f  %s\n", model[i], f1[i], sha[i]
}
