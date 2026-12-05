import argparse
import json
import os

import torch

from dados import SAIDA, SEED, carrega
from modelos import lenet, mlp, n_parametros
from treino import DEVICE, avalia, figuras, metricas, treina

# resultados reproduziveis na GPU (a variavel e exigida pelo cuBLAS)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False

# a escolha e feita pela perda de validacao; o teste so entra no final
GRADE = {
    "mlp": [{"camadas": c, "lr": lr}
            for c in [(128,), (256,), (256, 128), (512, 256, 128)]
            for lr in [0.1, 0.01, 0.005]],
    "cnn": [{"lr": lr} for lr in [0.1, 0.05, 0.01, 0.005]],
}


def cria(nome, cfg):
    torch.manual_seed(SEED)
    return mlp(cfg["camadas"]) if nome == "mlp" else lenet()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", choices=GRADE)
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--rapido", action="store_true", help="so testa se o codigo roda")
    args = ap.parse_args()

    partes, _, _ = carrega()
    grade, epocas, saida = GRADE[args.modelo], args.epocas, SAIDA
    if args.rapido:
        partes = {k: (x[:512], y[:512]) for k, (x, y) in partes.items()}
        grade, epocas, saida = grade[:1], 1, SAIDA / "rapido"
    saida.mkdir(parents=True, exist_ok=True)
    print("dispositivo:", DEVICE)

    busca, melhor = [], None
    for cfg in grade:
        print(cfg)
        modelo = cria(args.modelo, cfg)
        hist, l_val, tempo = treina(modelo, partes, cfg["lr"], epocas)
        busca.append({**cfg, "perda_val": l_val, "tempo_s": tempo,
                      "parametros": n_parametros(modelo)})
        if melhor is None or l_val < melhor[0]:
            melhor = (l_val, cfg, modelo, hist, tempo)

    _, cfg, modelo, hist, tempo = melhor
    x, y = partes["teste"]
    _, pred = avalia(modelo, x, y)
    res = {"config": cfg, "parametros": n_parametros(modelo), "tempo_s": tempo,
           "epocas": epocas, "dispositivo": DEVICE, "teste": metricas(y, pred)}
    figuras(args.modelo, hist, y, pred, saida)
    (saida / f"{args.modelo}.json").write_text(
        json.dumps({"melhor": res, "busca": busca}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
