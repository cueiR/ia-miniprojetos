"""Reajusta os dois modelos escolhidos e extrai o que o relatorio usa:
curvas de perda, matrizes de confusao e os pares de digitos mais confundidos."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

import main  # noqa: F401  (liga o modo deterministico)
from dados import SAIDA, carrega
from main import cria
from treino import avalia, treina

PARTES, _, _ = carrega()
ESCOLHIDOS = {"mlp": {"camadas": json.loads((SAIDA / "mlp.json").read_text())["melhor"]["config"]["camadas"],
                      "lr": json.loads((SAIDA / "mlp.json").read_text())["melhor"]["config"]["lr"]},
              "cnn": {"lr": json.loads((SAIDA / "cnn.json").read_text())["melhor"]["config"]["lr"]}}
TITULO = {"mlp": "MLP", "cnn": "CNN"}


def main_analise():
    hists, mats, saida, certos = {}, {}, {}, {}
    for nome, cfg in ESCOLHIDOS.items():
        modelo = cria(nome, cfg)
        hist, l_val, _ = treina(modelo, PARTES, cfg["lr"], 15)
        x, y = PARTES["teste"]
        _, pred = avalia(modelo, x, y)
        m = confusion_matrix(y, pred)
        certos[nome] = (pred == y).numpy()
        hists[nome], mats[nome] = hist, m
        fora = m - np.diag(np.diag(m))
        pares = sorted(((int(fora[i, j]), i, j) for i in range(10) for j in range(10) if i != j), reverse=True)[:6]
        por_classe = (np.diag(m) / m.sum(1)).round(4).tolist()
        epoca_val = int(np.argmin(hist["val"])) + 1
        saida[nome] = {"erros": int(fora.sum()), "melhor_epoca": epoca_val, "perda_val": l_val,
                       "erros_por_classe": (m.sum(1) - np.diag(m)).tolist(), "matriz": m.tolist(),
                       "pares_verdadeiro_previsto": pares, "revocacao_por_classe": por_classe}
        print(nome, json.dumps(saida[nome]))
    so_mlp = int((certos["mlp"] & ~certos["cnn"]).sum())
    so_cnn = int((~certos["mlp"] & certos["cnn"]).sum())
    saida["mcnemar"] = {"ambos_acertam": int((certos["mlp"] & certos["cnn"]).sum()),
                        "ambos_erram": int((~certos["mlp"] & ~certos["cnn"]).sum()),
                        "so_mlp_acerta": so_mlp, "so_cnn_acerta": so_cnn,
                        "p": binomtest(min(so_mlp, so_cnn), so_mlp + so_cnn, 0.5).pvalue}
    print(saida["mcnemar"])
    (SAIDA / "analise.json").write_text(json.dumps(saida, indent=1))

    x, y = PARTES["treino"]
    fig, eixos = plt.subplots(3, 10, figsize=(7, 2.3))
    for classe in range(10):
        for j, i in enumerate((y == classe).nonzero()[:3, 0]):
            eixos[j, classe].imshow(x[i, 0], cmap="gray")
            eixos[j, classe].axis("off")
        eixos[0, classe].set_title(str(classe), fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(SAIDA / "exemplos_painel.png", dpi=200)
    plt.close(fig)

    fig, eixos = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for ax, nome in zip(eixos, hists):
        ep = range(1, len(hists[nome]["val"]) + 1)
        ax.plot(ep, hists[nome]["treino"], "o--", color="#888", ms=3, label="treino")
        ax.plot(ep, hists[nome]["val"], "o-", color="#1f6fb2", ms=3, label="validação")
        ax.set_title(TITULO[nome], fontsize=9)
        ax.set_xlabel("época", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.3)
    eixos[0].set_ylabel("perda", fontsize=8)
    eixos[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SAIDA / "perda_painel.png", dpi=200)

    fig, eixos = plt.subplots(1, 2, figsize=(7, 3.4))
    for ax, nome in zip(eixos, mats):
        ax.imshow(np.log1p(mats[nome]), cmap="Blues")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, mats[nome][i, j], ha="center", va="center", fontsize=5.5,
                        color="white" if mats[nome][i, j] > 300 else "black")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=7)
        ax.set_title(TITULO[nome], fontsize=9)
        ax.set_xlabel("previsto", fontsize=8)
    eixos[0].set_ylabel("verdadeiro", fontsize=8)
    fig.tight_layout()
    fig.savefig(SAIDA / "matriz_painel.png", dpi=200)


if __name__ == "__main__":
    main_analise()
