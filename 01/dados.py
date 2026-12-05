import io
import os
from pathlib import Path
import zipfile
from urllib.request import urlopen, urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
PASTA = Path(__file__).parent / "data"

# o ARFF do OpenML retorna 404, entao baixa o parquet
URL_CDC = "https://openml.org/datasets/0004/46841/dataset_46841.pq"
URL_BEAN = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"


def carrega_cdc():
    arq = PASTA / "cdc_diabetes.pq"
    if not os.path.exists(arq):
        os.makedirs(PASTA, exist_ok=True)
        urlretrieve(URL_CDC, arq)
    df = pd.read_parquet(arq)
    # o alvo vem como texto/categoria, e a floresta com class_weight falha assim
    df["Diabetes_binary"] = df["Diabetes_binary"].astype(str).astype(int)
    return df, "Diabetes_binary"


def carrega_bean():
    arq = PASTA / "dry_bean.csv"
    if not os.path.exists(arq):
        os.makedirs(PASTA, exist_ok=True)
        z = zipfile.ZipFile(io.BytesIO(urlopen(URL_BEAN).read()))
        nome = next(n for n in z.namelist() if n.endswith(".xlsx"))
        pd.read_excel(io.BytesIO(z.read(nome))).to_csv(arq, index=False)
    return pd.read_csv(arq), "Class"


def limpa(df, alvo):
    """Remove faltantes, infinitos e linhas duplicadas e informa quantos eram."""
    n = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"linhas com faltantes/infinitos: {n - len(df)}")
    n = len(df)
    df = df.drop_duplicates()
    print(f"duplicadas removidas: {n - len(df)}")
    conflito = df.drop(columns=alvo).duplicated(keep=False).sum()
    print(f"linhas com atributos iguais e rotulos diferentes: {conflito}")
    return df.reset_index(drop=True)


def outliers_iqr(df, alvo):
    # so para o relatorio, nao remove nada
    X = df.drop(columns=alvo)
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()


def divide(df, alvo):
    X = df.drop(columns=alvo)
    y = df[alvo]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


if __name__ == "__main__":
    for carrega in (carrega_cdc, carrega_bean):
        df, alvo = carrega()
        print(f"\n== {carrega.__name__} {df.shape}")
        df = limpa(df, alvo)
        print(df.shape)
        print(df[alvo].value_counts(normalize=True))
        print(df.describe().T[["mean", "std", "min", "max"]])
        print("outliers (1.5 IQR):")
        print(outliers_iqr(df, alvo))
