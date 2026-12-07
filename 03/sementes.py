"""Repete o treino dos dois modelos escolhidos com 5 sementes (inicializacao e ordem
dos lotes); a divisao treino/validacao/teste continua a mesma."""
import json

import numpy as np
import torch

import main  # noqa: F401  (liga o modo deterministico)
from dados import SAIDA, carrega
from modelos import lenet, mlp
from treino import avalia, metricas, treina

SEMENTES = [42, 43, 44, 45, 46]
PARTES, _, _ = carrega()
ESC = {n: json.loads((SAIDA / f"{n}.json").read_text())["melhor"]["config"] for n in ("mlp", "cnn")}


def cria(nome, semente):
    torch.manual_seed(semente)
    return mlp(ESC["mlp"]["camadas"]) if nome == "mlp" else lenet()


def principal():
    saida = {}
    for nome in ESC:
        linhas = []
        for s in SEMENTES:
            modelo = cria(nome, s)
            hist, l_val, tempo = treina(modelo, PARTES, ESC[nome]["lr"], 15)
            x, y = PARTES["teste"]
            _, pred = avalia(modelo, x, y)
            m = metricas(y, pred)
            linhas.append({"semente": s, "perda_val": l_val, "melhor_epoca": int(np.argmin(hist["val"])) + 1,
                           "erros": int((pred != y).sum()), "tempo_s": tempo, **m})
            print(nome, linhas[-1], flush=True)
        resumo = {k: {"media": float(np.mean([l[k] for l in linhas])),
                      "desvio": float(np.std([l[k] for l in linhas], ddof=1)),
                      "min": float(min(l[k] for l in linhas)), "max": float(max(l[k] for l in linhas))}
                  for k in ("acuracia", "f1", "erros", "tempo_s", "perda_val")}
        saida[nome] = {"execucoes": linhas, "resumo": resumo}
    (SAIDA / "sementes.json").write_text(json.dumps(saida, indent=1))


if __name__ == "__main__":
    principal()
