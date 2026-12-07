"""SVM (linear e gaussiana) e regressao logistica em torch, comparadas ao sklearn.

Usa os hiperparametros ja escolhidos pela validacao cruzada.
"""
import ast
import time

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import regressao
import svm
from avalia import metricas, subamostra
from experimento import DADOS, prepara

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def tensor(a, tipo=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=tipo, device=DEV)


def pesos_classe(y, modo):
    k = len(np.unique(y))
    return compute_class_weight(modo, classes=np.arange(k), y=y) if modo else np.ones(k)


def nucleo(A, B, tipo, gamma):
    if tipo == "linear":
        return A @ B.T
    return torch.exp(-gamma * torch.cdist(A, B).pow(2))


def svm_torch(X, y, C, tipo, gamma=None, peso=None, max_iter=20000, tol=1e-5):
    """Dual da SVM por gradiente projetado acelerado (FISTA).

    O vies entra somando 1 ao nucleo (fica regularizado, diferenca em relacao
    ao SVC). Com mais de duas classes usa um contra todos.
    """
    k = int(y.max()) + 1
    w = tensor(pesos_classe(y, peso))[tensor(y, torch.long)]
    colunas = [1] if k == 2 else list(range(k))
    Y = torch.stack([tensor(np.where(y == c, 1.0, -1.0)) for c in colunas], 1)
    teto = (C * w)[:, None]
    K = nucleo(X, X, tipo, gamma) + 1

    # maior autovalor de K (metodo da potencia) define o passo
    v = torch.ones(len(X), 1, device=DEV)
    for _ in range(50):
        v = K @ v
        L = v.norm()
        v /= L
    passo = 1 / (1.01 * L)

    a = torch.zeros_like(Y)
    z, t = a.clone(), 1.0
    for it in range(max_iter):
        grad = Y * (K @ (z * Y)) - 1
        novo = torch.minimum((z - passo * grad).clamp(min=0), teto)
        # reinicia a aceleracao quando ela aponta na direcao errada
        if ((z - novo) * (novo - a)).sum() > 0:
            t = 1.0
        prox = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = novo + (t - 1) / prox * (novo - a)
        if it % 100 == 99 and (novo - a).abs().max() < tol * C:
            a = novo
            break
        a, t = novo, prox
    coef = a * Y

    def prediz(Xn, lote=4096):
        s = torch.cat([(nucleo(b, X, tipo, gamma) + 1) @ coef for b in Xn.split(lote)])
        return (s[:, 0] > 0).long() if k == 2 else s.argmax(1)

    return prediz, it + 1


def logistica_torch(X, y, C, peso=None, max_iter=2000):
    """Mesmo objetivo do sklearn: C * entropia cruzada + ||w||^2 / 2, com LBFGS."""
    X = X.double()
    k = int(y.max()) + 1
    alvo = tensor(y, torch.long)
    w_cl = tensor(pesos_classe(y, peso), torch.float64)
    saidas = 1 if k == 2 else k
    W = torch.zeros(X.shape[1], saidas, dtype=torch.float64, device=DEV, requires_grad=True)
    b = torch.zeros(saidas, dtype=torch.float64, device=DEV, requires_grad=True)
    otim = torch.optim.LBFGS([W, b], max_iter=max_iter, tolerance_grad=1e-9,
                             tolerance_change=1e-12, history_size=50,
                             line_search_fn="strong_wolfe")
    amostra = w_cl[alvo]

    def fecha():
        otim.zero_grad()
        s = X @ W + b
        if k == 2:
            ce = torch.nn.functional.binary_cross_entropy_with_logits(
                s[:, 0], alvo.double(), reduction="none")
        else:
            ce = torch.nn.functional.cross_entropy(s, alvo, reduction="none")
        # dividido por C*n para a escala nao atrapalhar o criterio de parada
        n = len(alvo)
        perda = (amostra * ce).sum() / n + W.pow(2).sum() / (2 * C * n)
        perda.backward()
        return perda

    otim.step(fecha)

    @torch.no_grad()
    def prediz(Xn):
        s = Xn.double() @ W + b
        return (s[:, 0] > 0).long() if k == 2 else s.argmax(1)

    return prediz, otim.state[W]["n_iter"]


def melhor_params(metodo, nome, kernel=None):
    t = pd.read_csv(f"resultados/{metodo}_metricas.csv")
    t = t[(t.dados == nome) & (t.parte == "teste")]
    if kernel:
        t = t[t.grupo.str.startswith(kernel)]
    return ast.literal_eval(t.sort_values("f1_cv", ascending=False).params.iloc[0])


def main():
    linhas = []
    for nome in DADOS:
        X_tr, X_te, y_tr, y_te = prepara(nome)
        enc = LabelEncoder().fit(y_tr)
        Xs, ys = subamostra(X_tr, y_tr)
        casos = [("SVM linear", "svm", "linear", Xs, ys),
                 ("SVM RBF", "svm", "rbf", Xs, ys),
                 ("Reg. logistica", "logistica", None, X_tr, y_tr)]
        for rotulo, metodo, kernel, Xf, yf in casos:
            p = melhor_params(metodo, nome, kernel)
            pipe = svm.PIPE if metodo == "svm" else regressao.PIPE
            ref = clone(pipe).set_params(**p).fit(Xf, yf)
            pred_sk = enc.transform(ref.predict(X_te))

            escala = StandardScaler().fit(Xf)
            A, B = tensor(escala.transform(Xf)), tensor(escala.transform(X_te))
            yn = enc.transform(yf)
            t = time.time()
            if metodo == "svm":
                gamma = p.get("svc__gamma")
                if kernel == "rbf" and gamma == "scale":
                    gamma = 1 / (A.shape[1] * A.var(correction=0).item())
                prediz, it = svm_torch(A, yn, p["svc__C"], kernel, gamma, p["svc__class_weight"])
            else:
                prediz, it = logistica_torch(A, yn, p["lr__C"], p["lr__class_weight"])
            tempo = time.time() - t
            pred = prediz(B).cpu().numpy()

            y_num = enc.transform(y_te)
            for impl, saida in (("sklearn", pred_sk), ("torch", pred)):
                linhas.append({"dados": nome, "modelo": rotulo, "impl": impl,
                               **metricas(y_num, saida),
                               "concordancia": (pred == pred_sk).mean(),
                               "iteracoes": it, "tempo_torch_s": tempo})
            print(pd.DataFrame(linhas[-2:]).to_string(index=False), flush=True)
            torch.cuda.empty_cache()

    pd.DataFrame(linhas).to_csv("resultados/torch_metricas.csv", index=False)


if __name__ == "__main__":
    main()
