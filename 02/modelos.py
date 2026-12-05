"""Busca de hiperparametros: arvore, floresta aleatoria e XGBoost."""
import sys

import comum  # noqa: F401
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from dados import SEED
from experimento import roda
from xgb_modelo import XGB

# arvores nao precisam de padronizacao
MODELOS = {
    "arvore": (DecisionTreeClassifier(random_state=SEED),
               {"criterion": ["gini", "entropy"], "max_depth": [3, 5, 7, 10, 15, None],
                "min_samples_leaf": [1, 5, 20], "class_weight": [None, "balanced"]},
               ["class_weight"], None),
    "floresta": (RandomForestClassifier(random_state=SEED, n_jobs=1),
                 {"n_estimators": [100, 200, 300], "max_depth": [5, 10, 15, None],
                  "max_features": ["sqrt", "log2", 0.5], "min_samples_leaf": [1, 5, 20],
                  "class_weight": [None, "balanced"]},
                 ["class_weight"], 30),
    "xgboost": (XGB(),
                {"n_estimators": [100, 200, 400], "learning_rate": [0.01, 0.05, 0.1, 0.3],
                 "max_depth": [3, 5, 7], "subsample": [0.7, 1.0], "balanceado": [False, True]},
                ["balanceado"], 30),
}

if __name__ == "__main__":
    for nome in sys.argv[1:] or MODELOS:
        pipe, grade, grupos, n_iter = MODELOS[nome]
        roda(nome, pipe, grade, grupos, True, n_iter)
