"""Tabelas e figuras do relatorio 02 (executar dentro de 02/)."""
import ast

import comum  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from avalia import metricas
from dados import divide, limpa
from experimento import DADOS

MET = ["acuracia", "precisao", "revocacao", "f1"]
ROT = {"arvore": "Árvore", "floresta": "Floresta", "xgboost": "XGBoost"}


def num(v, c=3):
    return f"{v:.{c}f}".replace(".", ",")


def grava(arq, formato, cabecalho, linhas):
    corpo = "\n".join(" & ".join(l) + r" \\" for l in linhas)
    with open(f"relatorio/{arq}.tex", "w") as f:
        f.write(f"\\begin{{tabular}}{{{formato}}}\n\\hline\n{cabecalho} \\\\\n\\hline\n"
                f"{corpo}\n\\hline\n\\end{{tabular}}\n")


tab = pd.concat(pd.read_csv(f"resultados/{m}_metricas.csv") for m in ROT)
esc = tab[tab.escolhido]


def dic(metodo, nome):
    return ast.literal_eval(esc[(esc.dados == nome) & (esc.metodo == metodo) & (esc.parte == "teste")].params.iloc[0])


def bal(p):
    return p.get("class_weight") == "balanced" or p.get("balanceado") is True


def texto(metodo, p):
    b = ", bal." if bal(p) else ""
    if metodo == "arvore":
        return f"{p['criterion']}, prof.={p['max_depth']}, folha={p['min_samples_leaf']}{b}"
    if metodo == "floresta":
        mf = {0.5: "0,5"}.get(p["max_features"], p["max_features"])
        return (f"$n$={p['n_estimators']}, prof.={p['max_depth']}, feat.={mf}, "
                f"folha={p['min_samples_leaf']}{b}")
    return (f"$n$={p['n_estimators']}, $\\eta$={str(p['learning_rate']).replace('.', ',')}, "
            f"prof.={p['max_depth']}, sub.={str(p['subsample']).replace('.', ',')}{b}")


# hiperparametros escolhidos
linhas = []
for m in ROT:
    linha = [ROT[m]]
    for nome in DADOS:
        t = esc[(esc.dados == nome) & (esc.metodo == m) & (esc.parte == "teste")].iloc[0]
        linha += [texto(m, dic(m, nome)), num(t.f1_cv)]
    linhas.append(linha)
grava("tab_hiper", "lp{3.2cm}rp{3.2cm}r",
      r"& \multicolumn{2}{c}{CDC} & \multicolumn{2}{c}{Dry Bean} \\" "\n"
      r"Modelo & Hiperparâmetros & F1 CV & Hiperparâmetros & F1 CV", linhas)

# treino x teste por conjunto
for nome, carrega in DADOS.items():
    df, alvo = carrega()
    _, _, y_tr, y_te = divide(limpa(df, alvo), alvo)
    t = metricas(y_te, [y_tr.mode()[0]] * len(y_te))
    linhas = [["Classe majoritária"] + [num(t[m]) for m in MET] + ["--", "--"]]
    for m in ROT:
        q = esc[(esc.dados == nome) & (esc.metodo == m)].set_index("parte")
        linhas.append([ROT[m]] + [num(q.loc["teste", c]) for c in MET] + [num(q.loc["treino", "f1"]),
                      num(q.loc["teste", "t_treino_s"], 1)])
    grava(f"tab_{nome}", "lrrrrrr", "Modelo & Acur. & Prec. & Rev. & F1 & F1 tr. & Tempo (s)", linhas)

