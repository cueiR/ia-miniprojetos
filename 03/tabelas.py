"""Tabelas do relatorio 03 (executar dentro de 03/)."""
import json

import torch

from dados import SAIDA, carrega


def num(v, c=3):
    return f"{v:.{c}f}".replace(".", ",")


def grava(arq, formato, cabecalho, linhas):
    corpo = "\n".join(" & ".join(l) + r" \\" for l in linhas)
    with open(f"relatorio/{arq}.tex", "w") as f:
        f.write(f"\\begin{{tabular}}{{{formato}}}\n\\hline\n{cabecalho} \\\\\n\\hline\n"
                f"{corpo}\n\\hline\n\\end{{tabular}}\n")


def milhar(n):
    return f"{n:,}".replace(",", r"\,")


partes, _, _ = carrega()
cont = {k: torch.bincount(y, minlength=10).tolist() for k, (_, y) in partes.items()}
linhas = [[str(c)] + [milhar(cont[k][c]) for k in ("treino", "val", "teste")] for c in range(10)]
linhas.append(["Total"] + [milhar(sum(cont[k])) for k in ("treino", "val", "teste")])
grava("tab_dados", "rrrr", "Dígito & Treino & Validação & Teste", linhas)

mlp = json.loads((SAIDA / "mlp.json").read_text())
cnn = json.loads((SAIDA / "cnn.json").read_text())
LRS = [0.1, 0.05, 0.01, 0.005]


def celula(busca, lr, minimo):
    for b in busca:
        if b["lr"] == lr:
            t = num(b["perda_val"], 4)
            return f"\\textbf{{{t}}}" if b["perda_val"] == minimo else t
    return "--"


linhas = []
min_mlp = min(b["perda_val"] for b in mlp["busca"])
for camadas in ([128], [256], [256, 128], [512, 256, 128]):
    b = [x for x in mlp["busca"] if x["camadas"] == camadas]
    linhas.append(["MLP " + "-".join(map(str, camadas))] + [celula(b, lr, min_mlp) for lr in LRS])
min_cnn = min(b["perda_val"] for b in cnn["busca"])
linhas.append(["CNN (LeNet)"] + [celula(cnn["busca"], lr, min_cnn) for lr in LRS])
grava("tab_busca", "lrrrr", "Modelo & 0,1 & 0,05 & 0,01 & 0,005", linhas)

an = json.loads((SAIDA / "analise.json").read_text())
linhas = []
for nome, res in (("MLP", mlp), ("CNN", cnn)):
    t = res["melhor"]["teste"]
    linhas.append([nome] + [num(t[m], 4) for m in ("acuracia", "precisao", "revocacao", "f1")]
                  + [milhar(res["melhor"]["parametros"]), num(res["melhor"]["tempo_s"], 0),
                     str(an[nome.lower()]["erros"])])
grava("tab_teste", "lrrrrrrr", "Modelo & Acur. & Prec. & Rev. & F1 & Parâm. & Tempo (s) & Erros", linhas)

# cinco sementes dos modelos escolhidos
sem = json.loads((SAIDA / "sementes.json").read_text())
linhas = []
for nome in ("mlp", "cnn"):
    r = sem[nome]["resumo"]
    linhas.append([nome.upper(),
                   f"{num(r['acuracia']['media'], 4)} $\\pm$ {num(r['acuracia']['desvio'], 4)}",
                   f"{num(r['f1']['media'], 4)} $\\pm$ {num(r['f1']['desvio'], 4)}",
                   f"{num(r['erros']['media'], 1)} ({int(r['erros']['min'])}--{int(r['erros']['max'])})",
                   f"{num(r['tempo_s']['media'], 1)}"])
grava("tab_sementes", "lrrrr", "Modelo & Acurácia & F1 & Erros (mín.--máx.) & Tempo (s)", linhas)

# erros por digito verdadeiro
linhas = []
for nome in ("mlp", "cnn"):
    e = an[nome]["erros_por_classe"]
    linhas.append([nome.upper()] + [str(v) for v in e] + [str(sum(e))])
grava("tab_erros", "l" + "r" * 11, "Modelo & " + " & ".join(str(d) for d in range(10)) + " & Total", linhas)

# parametros por camada da LeNet e do MLP
from modelos import lenet, mlp, n_parametros  # noqa: E402
from torch import nn  # noqa: E402

linhas = []
for rotulo, rede in (("LeNet", lenet()), ("MLP 256", mlp((256,)))):
    camadas = [m for m in rede if isinstance(m, (nn.Conv2d, nn.Linear))]
    total = n_parametros(rede)
    for i, m in enumerate(camadas, 1):
        n = sum(p.numel() for p in m.parameters())
        tipo = "convolução" if isinstance(m, nn.Conv2d) else "linear"
        linhas.append([rotulo if i == 1 else "", f"{tipo} {i}", milhar(n), num(100 * n / total, 1)])
grava("tab_params", "llrr", "Modelo & Camada & Parâmetros & \\% do total", linhas)
