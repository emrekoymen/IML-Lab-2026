"""
Reads an ARFF dataset and turns it into the numeric matrix every algorithm works on.

Numeric columns get median imputation and StandardScaler, nominal columns get most-frequent
imputation and one-hot encoding. The class column is kept apart and only used for the external
metrics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_arff(name):
    df = pd.DataFrame(arff.loadarff(DATA_DIR / f"{name}.arff")[0])
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.decode("utf-8").replace("?", np.nan)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    #the class is always the last column
    return df.iloc[:, :-1].copy(), df.iloc[:, -1].to_numpy(dtype=str)


def load_preprocessed(name):
    """Loads a dataset and returns X ready for clustering, the true labels and some basic info
    about the dataset.
    """
    X_raw, y_true = load_arff(name)
    if name == "hypothyroid":
        #TBG is always missing, TBG_measured is constant and age=455 is a typo
        X_raw = X_raw.drop(columns=["TBG", "TBG_measured"])
        X_raw.loc[X_raw["age"] == 455, "age"] = np.nan

    numeric = X_raw.select_dtypes(include="number").columns.tolist()
    nominal = X_raw.select_dtypes(exclude="number").columns.tolist()
    parts, feature_names = [], []
    if numeric:
        num = SimpleImputer(strategy="median").fit_transform(X_raw[numeric])
        parts.append(StandardScaler().fit_transform(num))
        feature_names += numeric
    if nominal:
        cat = SimpleImputer(strategy="most_frequent").fit_transform(X_raw[nominal])
        encoder = OneHotEncoder(sparse_output=False, dtype=np.float64, handle_unknown="ignore")
        parts.append(encoder.fit_transform(cat))
        feature_names += encoder.get_feature_names_out(nominal).tolist()

    X = np.hstack(parts).astype(np.float64)
    meta = {
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_classes": len(np.unique(y_true)),
        "feature_names": feature_names,
    }
    return X, y_true, meta
