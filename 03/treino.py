import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def avalia(modelo, x, y, lote=1000):
    """Retorna a perda media e as predicoes."""
    modelo.eval()
    saida = torch.cat([modelo(b.to(DEVICE)).cpu() for b in x.split(lote)])
    return nn.functional.cross_entropy(saida, y).item(), saida.argmax(1)


def treina(modelo, partes, lr, epocas, lote=64, momento=0.9):
    modelo.to(DEVICE)
    x, y = partes["treino"]
    otim = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=momento)
    perda = nn.CrossEntropyLoss()
    hist = {"treino": [], "val": []}
    melhor, pesos, tempo = float("inf"), None, 0.0

    for epoca in range(epocas):
        modelo.train()
        t = time.time()
        soma = 0.0
        for i in torch.randperm(len(y)).split(lote):
            xb, yb = x[i].to(DEVICE), y[i].to(DEVICE)
            otim.zero_grad()
            l = perda(modelo(xb), yb)
            l.backward()
            otim.step()
            soma += l.item() * len(i)
        tempo += time.time() - t  # so o treino, sem a validacao

        l_val, _ = avalia(modelo, *partes["val"])
        hist["treino"].append(soma / len(y))
        hist["val"].append(l_val)
        print(f"  epoca {epoca + 1}: treino {hist['treino'][-1]:.4f} val {l_val:.4f}")
        if l_val < melhor:
            melhor, pesos = l_val, copy.deepcopy(modelo.state_dict())

    modelo.load_state_dict(pesos)
    return hist, melhor, tempo


def metricas(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"acuracia": accuracy_score(y, pred), "precisao": p, "revocacao": r, "f1": f}


def figuras(nome, hist, y, pred, pasta):
    fig, ax = plt.subplots()
    epocas = range(1, len(hist["val"]) + 1)
    ax.plot(epocas, hist["treino"], label="treino")
    ax.plot(epocas, hist["val"], label="validação")
    ax.set_xlabel("época")
    ax.set_ylabel("perda")
    ax.legend()
    fig.savefig(pasta / f"{nome}_perda.png", dpi=150)
    plt.close(fig)

    d = ConfusionMatrixDisplay.from_predictions(y, pred)
    d.figure_.savefig(pasta / f"{nome}_matriz.png", dpi=150)
    plt.close(d.figure_)
