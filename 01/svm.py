from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from experimento import roda

GRADE = [
    {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10, 100],
     "svc__class_weight": [None, "balanced"]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1],
     "svc__class_weight": [None, "balanced"]},
]
PIPE = Pipeline([("escala", StandardScaler()), ("svc", SVC(cache_size=500))])

if __name__ == "__main__":
    roda("svm", PIPE, GRADE, ["svc__kernel", "svc__class_weight"], False)
