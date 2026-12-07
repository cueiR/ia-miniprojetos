from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.datasets import MNIST

SEED = 42
AQUI = Path(__file__).parent
SAIDA = AQUI / "resultados"


def carrega(n_val=10000):
    """Treino, validacao e teste como tensores (N, 1, 28, 28) normalizados."""
    tr = MNIST(AQUI / "data", train=True, download=True)
    te = MNIST(AQUI / "data", train=False, download=True)

    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(len(tr), generator=g)
    i_val, i_tr = idx[:n_val], idx[n_val:]

    x = tr.data.float().unsqueeze(1) / 255
    # media e desvio calculados so no treino
    media, desvio = x[i_tr].mean().item(), x[i_tr].std().item()
    x = (x - media) / desvio
    x_te = (te.data.float().unsqueeze(1) / 255 - media) / desvio

    partes = {"treino": (x[i_tr], tr.targets[i_tr]),
              "val": (x[i_val], tr.targets[i_val]),
              "teste": (x_te, te.targets)}
    return partes, media, desvio


if __name__ == "__main__":
    partes, media, desvio = carrega()
    SAIDA.mkdir(exist_ok=True)
    print(f"media={media:.4f} desvio={desvio:.4f}")
    for nome, (x, y) in partes.items():
        print(nome, len(y), "por classe:", torch.bincount(y).tolist())

    x, y = partes["treino"]
    fig, eixos = plt.subplots(10, 8, figsize=(8, 10))
    for classe in range(10):
        for j, i in enumerate((y == classe).nonzero()[:8, 0]):
            eixos[classe, j].imshow(x[i, 0], cmap="gray")
            eixos[classe, j].axis("off")
    fig.tight_layout()
    fig.savefig(SAIDA / "exemplos.png", dpi=150)
