from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experimento import roda

GRADE = {"knn__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31, 51],
         "knn__weights": ["uniform", "distance"]}
PIPE = Pipeline([("escala", StandardScaler()), ("knn", KNeighborsClassifier())])

if __name__ == "__main__":
    roda("knn", PIPE, GRADE, [], True)
