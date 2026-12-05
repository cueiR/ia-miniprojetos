import os
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold)

from avalia import metricas, salva_matriz, subamostra
from dados import SEED, carrega_bean, carrega_cdc, divide, limpa

DADOS = {"cdc": carrega_cdc, "bean": carrega_bean}
N_JOBS = int(os.environ.get("N_JOBS", 2))


def prepara(nome):
    df, alvo = DADOS[nome]()
    return divide(limpa(df, alvo), alvo)


def roda(metodo, pipe, grade, grupos, final_no_treino_todo, n_iter=None):
    """Busca na subamostra de 10 mil e avalia o melhor de cada grupo.

    grupos: nomes de parametros a comparar entre si (ex.: kernel).
    O modelo escolhido de cada dataset (pela CV) tem as predicoes salvas.
    """
    os.makedirs("resultados", exist_ok=True)
    linhas = []
    for nome in DADOS:
        X_tr, X_te, y_tr, y_te = prepara(nome)
        Xs, ys = subamostra(X_tr, y_tr)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        opcoes = {"scoring": "f1_macro", "cv": cv, "n_jobs": N_JOBS}
        if n_iter:
            busca = RandomizedSearchCV(pipe, grade, n_iter=n_iter, random_state=SEED, **opcoes)
        else:
            busca = GridSearchCV(pipe, grade, **opcoes)
        t = time.time()
        busca.fit(Xs, ys)
        t_busca = time.time() - t
        print(metodo, nome, f"busca {t_busca:.0f}s", flush=True)

        res = pd.DataFrame(busca.cv_results_)
        res.to_csv(f"resultados/{metodo}_{nome}_cv.csv", index=False)
        chave = res["params"].apply(lambda p: " ".join(str(p.get(g)) for g in grupos))

        X_fit, y_fit = (X_tr, y_tr) if final_no_treino_todo else (Xs, ys)
        # metricas de treino em ate 20 mil exemplos
        X_m, y_m = subamostra(X_fit, y_fit, 20000)

        for grupo in chave.unique():
            melhor = res[chave == grupo].sort_values("rank_test_score").iloc[0]
            escolhido = melhor["params"] == busca.best_params_
            t = time.time()
            modelo = clone(pipe).set_params(**melhor["params"]).fit(X_fit, y_fit)
            t_treino = time.time() - t
            for parte, Xp, yp in (("treino", X_m, y_m), ("teste", X_te, y_te)):
                pred = modelo.predict(Xp)
                linhas.append({"dados": nome, "metodo": metodo, "grupo": grupo,
                               "escolhido": escolhido, "parte": parte,
                               "f1_cv": melhor["mean_test_score"], **metricas(yp, pred),
                               "t_treino_s": t_treino, "params": melhor["params"]})
            sufixo = grupo.replace(" ", "_")
            salva_matriz(y_te, pred, f"resultados/{metodo}_{nome}_{sufixo}.png")
            if escolhido:
                np.save(f"resultados/{metodo}_{nome}_pred.npy", np.asarray(pred, dtype=str))

    tab = pd.DataFrame(linhas)
    tab.to_csv(f"resultados/{metodo}_metricas.csv", index=False)
    print(tab.drop(columns="params").to_string(index=False))
    print(tab[tab.parte == "teste"][["dados", "grupo", "params"]].to_string(index=False))
