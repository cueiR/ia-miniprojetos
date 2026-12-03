import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from dados import SEED


def subamostra(X, y, n=10000):
    if len(X) <= n:
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=SEED)
    return Xs, ys


def metricas(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"acuracia": accuracy_score(y, pred), "precisao": p, "revocacao": r, "f1": f}


def salva_matriz(y, pred, arq):
    d = ConfusionMatrixDisplay.from_predictions(y, pred, xticks_rotation=45)
    d.figure_.tight_layout()
    d.figure_.savefig(arq, dpi=150)
    plt.close(d.figure_)
