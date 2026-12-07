#!/bin/sh
# roda tudo do projeto 01 (executar dentro de 01/)
set -e
export N_JOBS=${N_JOBS:-2} OMP_NUM_THREADS=1
for s in svm regressao knn comparacao; do
    nice ../.venv/bin/python -u $s.py > saida_$s.txt 2>&1
done
