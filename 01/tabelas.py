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

tab = pd.concat(pd.read_csv(f"resultados/{m}_metricas.csv") for m in ("svm", "logistica", "knn"))
# na SVM, a melhor variante (pela CV) de cada kernel
tab["modelo"] = tab.apply(lambda r: f"SVM {r.grupo.split()[0].replace('rbf', 'RBF')}" if r.metodo == "svm"
                          else {"logistica": "Reg. logística", "knn": "$k$-NN"}[r.metodo], axis=1)
MODELOS = ["SVM linear", "SVM RBF", "Reg. logística", "$k$-NN"]
ROTULOS = {"C": "$C$", "gamma": r"$\gamma$", "n_neighbors": "$k$", "weights": "voto", "class_weight": "peso"}
VALORES = {"uniform": "uniforme", "distance": "distância", "balanced": "bal.", None: "--"}


def melhor(nome, modelo, parte):
    t = tab[(tab.dados == nome) & (tab.modelo == modelo) & (tab.parte == parte)]
    return t.sort_values("f1_cv", ascending=False).iloc[0]


def hiper(r):
    itens = []
    for k, v in ast.literal_eval(r.params).items():
        k = k.split("__")[1]
        if k == "kernel" or (k == "class_weight" and v is None):
            continue
        v = VALORES.get(v, str(v).replace(".", ","))
        itens.append(VALORES["balanced"] if k == "class_weight" else f"{ROTULOS[k]}={v}")
    return ", ".join(itens)


hip, teste = [], []
for m in MODELOS:
    c, b = melhor("cdc", m, "teste"), melhor("bean", m, "teste")
    hip.append([m, hiper(c), num(c.f1_cv), hiper(b), num(b.f1_cv)])
    linha = [m]
    for nome, r in (("cdc", c), ("bean", b)):
        linha += [num(r[x]) for x in MET] + [num(melhor(nome, m, "treino").f1)]
    teste.append(linha)

grava("tab_hiper", "llrlr", r"& \multicolumn{2}{c}{CDC} & \multicolumn{2}{c}{Dry Bean} \\" "\n"
      "Modelo & Hiperparâmetros & F1 CV & Hiperparâmetros & F1 CV", hip)
grava("tab_teste", "l|rrrrr|rrrrr",
      r"& \multicolumn{5}{c|}{CDC} & \multicolumn{5}{c}{Dry Bean} \\" "\n"
      "Modelo" + " & Acur. & Prec. & Rev. & F1 & F1 tr." * 2, teste)

