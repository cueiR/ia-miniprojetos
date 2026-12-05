from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experimento import roda

# com mais de 2 classes o lbfgs usa a formulacao softmax
GRADE = {"lr__C": [0.01, 0.1, 1, 10, 100], "lr__class_weight": [None, "balanced"]}
PIPE = Pipeline([("escala", StandardScaler()), ("lr", LogisticRegression(max_iter=5000))])

if __name__ == "__main__":
    roda("logistica", PIPE, GRADE, ["lr__class_weight"], True)
