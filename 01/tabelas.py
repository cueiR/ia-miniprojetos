"""Gera as tabelas do relatorio a partir dos resultados."""
import ast

import pandas as pd

from experimento import DADOS
from avalia import metricas
from dados import divide, limpa

NOMES = {"cdc": "CDC", "bean": "Dry Bean", "svm": "SVM", "logistica": "Log.", "knn": "$k$-NN"}
MET = ["acuracia", "precisao", "revocacao", "f1"]
COLUNAS = {"cdc": ["BMI", "Age", "GenHlth", "Income"],
           "bean": ["Area", "Perimeter", "Compactness", "roundness"]}


def num(v):
    return f"{v:.3f}".replace(".", ",")


def valor(v):
    """Sem notacao cientifica, com virgula decimal."""
    casas = 0 if abs(v) >= 1000 else 2 if abs(v) >= 1 else 4
    return f"{v:,.{casas}f}".replace(",", " ").replace(".", "{,}").replace(" ", r"\,")


def grava(arq, formato, cabecalho, linhas):
    corpo = "\n".join(" & ".join(l) + r" \\" for l in linhas)
    with open(f"relatorio/{arq}.tex", "w") as f:
        f.write(f"\\begin{{tabular}}{{{formato}}}\n\\hline\n{cabecalho} \\\\\n\\hline\n"
                f"{corpo}\n\\hline\n\\end{{tabular}}\n")


# uma tabela de estatisticas por conjunto
for nome, carrega in DADOS.items():
    df, alvo = carrega()
    df = limpa(df, alvo)
    linhas = [[c] + [f"${valor(v)}$" for v in (s.mean(), s.median(), s.std(), s.var(), s.min(), s.max())]
              for c, s in ((c, df[c]) for c in COLUNAS[nome])]
    grava(f"tab_{nome}", "lrrrrrr", "Atributo & Média & Med. & Desv. & Var. & Mín. & Máx.", linhas)

