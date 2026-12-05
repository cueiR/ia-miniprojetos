"""Curva de numero de arvores, arvore visualizada, comparacao e McNemar."""
import ast

import comum  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.tree import plot_tree

from avalia import metricas, subamostra
from comparacao import mcnemar
from experimento import DADOS, prepara
from modelos import MODELOS

ARVORES = [1, 5, 10, 25, 50, 100, 200, 300, 500]


def main():
    tab = pd.concat(pd.read_csv(f"resultados/{m}_metricas.csv") for m in MODELOS)
    esc = tab[tab.escolhido & (tab.parte == "teste")]
    cols = ["dados", "metodo", "f1_cv", "acuracia", "precisao", "revocacao", "f1", "t_treino_s"]
    print(esc[cols].sort_values(["dados", "f1"]).to_string(index=False))

    def params(metodo, nome):
        return ast.literal_eval(esc[(esc.dados == nome) & (esc.metodo == metodo)].params.iloc[0])

    for nome in DADOS:
        X_tr, X_te, y_tr, y_te = prepara(nome)
        X_m, y_m = subamostra(X_tr, y_tr, 20000)

        curva = []
        for n in ARVORES:
            rf = clone(MODELOS["floresta"][0]).set_params(**params("floresta", nome))
            rf.set_params(n_estimators=n, n_jobs=2).fit(X_tr, y_tr)
            curva.append({"arvores": n, "treino": metricas(y_m, rf.predict(X_m))["f1"],
                          "teste": metricas(y_te, rf.predict(X_te))["f1"]})
        curva = pd.DataFrame(curva)
        curva.to_csv(f"resultados/curva_{nome}.csv", index=False)
        ax = curva.plot(x="arvores", marker="o")
        ax.set_ylabel("F1 macro")
        ax.set_xlabel("número de árvores")
        ax.figure.savefig(f"resultados/curva_{nome}.png", dpi=150)
        plt.close(ax.figure)

        arv = clone(MODELOS["arvore"][0]).set_params(**params("arvore", nome)).fit(X_tr, y_tr)
        print(nome, "arvore: profundidade", arv.get_depth(), "folhas", arv.get_n_leaves())
        fig, ax = plt.subplots(figsize=(14, 6))
        plot_tree(arv, max_depth=2, feature_names=list(X_tr.columns), filled=True,
                  class_names=[str(c) for c in arv.classes_], fontsize=8, ax=ax)
        fig.savefig(f"resultados/arvore_{nome}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        y = np.asarray(y_te, dtype=str)
        pred = {m: np.load(f"resultados/{m}_{nome}_pred.npy") for m in MODELOS}
        for a, b in (("floresta", "xgboost"), ("floresta", "arvore"), ("xgboost", "arvore")):
            print(nome, a, "x", b, "so_a=%d so_b=%d p=%.4g" % mcnemar(y, pred[a], pred[b]))


if __name__ == "__main__":
    main()
