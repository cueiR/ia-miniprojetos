import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

import knn
import regressao
import svm
from avalia import subamostra
from experimento import DADOS, prepara

PIPES = {"svm": svm.PIPE, "logistica": regressao.PIPE, "knn": knn.PIPE}


def mcnemar(y, a, b):
    """Teste exato nos exemplos em que so um dos dois acerta."""
    so_a = int(((a == y) & (b != y)).sum())
    so_b = int(((a != y) & (b == y)).sum())
    p = binomtest(so_a, so_a + so_b).pvalue if so_a + so_b else 1.0
    return so_a, so_b, p


def main():
    tab = pd.concat(pd.read_csv(f"resultados/{m}_metricas.csv") for m in PIPES)
    esc = tab[tab.escolhido & (tab.parte == "teste")]
    cols = ["dados", "metodo", "f1_cv", "acuracia", "precisao", "revocacao", "f1"]
    print(esc[cols].sort_values(["dados", "f1"]).to_string(index=False))
    esc.to_csv("resultados/comparacao.csv", index=False)

    ax = esc.pivot(index="dados", columns="metodo", values="f1").plot.bar(rot=0)
    ax.set_ylabel("F1 macro (teste)")
    ax.figure.savefig("resultados/comparacao_f1.png", dpi=150)

    for nome in DADOS:
        X_tr, X_te, y_tr, y_te = prepara(nome)
        y = np.asarray(y_te, dtype=str)
        pred = {m: np.load(f"resultados/{m}_{nome}_pred.npy") for m in PIPES}
        for a, b in (("svm", "logistica"), ("svm", "knn"), ("logistica", "knn")):
            print(nome, a, "x", b, "so_a=%d so_b=%d p=%.4g" % mcnemar(y, pred[a], pred[b]))

        # fronteira: reajuste em 2 componentes principais, so como ilustracao
        enc = LabelEncoder().fit(y_tr)
        escala = StandardScaler().fit(X_tr)
        pca = PCA(2).fit(escala.transform(X_tr))
        Z_tr = pca.transform(escala.transform(X_tr))
        Z = np.vstack([Z_tr, pca.transform(escala.transform(X_te))])
        yz = enc.transform(np.concatenate([y_tr, y_te]))
        Zs, ys = subamostra(Z_tr, enc.transform(y_tr))
        print(nome, "variancia explicada:", pca.explained_variance_ratio_.sum().round(3))

        fig, eixos = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, (m, pipe) in zip(eixos, PIPES.items()):
            params = ast.literal_eval(esc[(esc.dados == nome) & (esc.metodo == m)].params.iloc[0])
            modelo = clone(pipe).set_params(**params).fit(Zs, ys)
            # grade feita a mao para o fundo usar as mesmas cores dos pontos
            gx, gy = np.meshgrid(*[np.linspace(Z[:, i].min() - 0.5, Z[:, i].max() + 0.5, 250)
                                   for i in (0, 1)])
            regiao = modelo.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
            ax.pcolormesh(gx, gy, regiao, alpha=0.3, cmap="tab10", vmin=0, vmax=9, shading="auto")
            ax.scatter(Z[:, 0], Z[:, 1], c=yz, s=1, cmap="tab10", vmin=0, vmax=9,
                       alpha=0.15 if nome == "cdc" else 1)
            for k, classe in enumerate(enc.classes_):
                ax.plot([], [], "o", color=plt.cm.tab10(k), label=str(classe))
            ax.set_title(m)
        eixos[-1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.savefig(f"resultados/fronteira_{nome}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
