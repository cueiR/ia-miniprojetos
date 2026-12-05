#!/bin/sh
# roda tudo do projeto 02 (executar dentro de 02/, depois do 01)
set -e
export N_JOBS=${N_JOBS:-2} OMP_NUM_THREADS=1
nice ../.venv/bin/python -u modelos.py > saida_modelos.txt 2>&1
nice ../.venv/bin/python -u analise.py > saida_analise.txt 2>&1
