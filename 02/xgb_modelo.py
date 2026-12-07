from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class XGB(ClassifierMixin, BaseEstimator):
    """XGBClassifier que aceita rotulos em texto e pesos balanceados."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=6,
                 subsample=1.0, balanceado=False):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.balanceado = balanceado

    def fit(self, X, y):
        self.enc_ = LabelEncoder().fit(y)
        self.classes_ = self.enc_.classes_
        yn = self.enc_.transform(y)
        peso = compute_sample_weight("balanced", yn) if self.balanceado else None
        self.modelo_ = XGBClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, subsample=self.subsample,
            n_jobs=1, random_state=42)
        self.modelo_.fit(X, yn, sample_weight=peso)
        return self

    def predict(self, X):
        return self.enc_.inverse_transform(self.modelo_.predict(X))
