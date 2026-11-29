"""
Shared preprocessing for the CP322 rice classification project (Member 1).

Everything downstream (logistic regression, non-linear models, feature
experiments) should import from here so all members use the same data,
encoding, split, seed and scaling.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CLASS_ENCODING = {"Cammeo": 0, "Osmancik": 1}
TARGET = "Class"


def load_rice(path):
    """Load the ARFF file, decode byte labels, return a DataFrame."""
    data, _ = arff.loadarff(Path(path))
    df = pd.DataFrame(data)
    df[TARGET] = df[TARGET].str.decode("utf-8")
    return df


def encode_xy(df):
    """Return X (features) and y (0 = Cammeo, 1 = Osmancik)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].map(CLASS_ENCODING)
    assert y.notna().all(), "Unexpected class labels found."
    return X, y.astype(int)


def make_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified 80/20 split. Original row indices are preserved."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def make_cv(n_splits=CV_FOLDS, random_state=RANDOM_STATE):
    """Stratified, shuffled k-fold used for all tuning on the training set."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def scaler_pipeline(model):
    """StandardScaler + model. The scaler is fit inside each fit() call, so
    during cross-validation it only ever sees that fold's training rows."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def vif_table(X):
    """Variance inflation factors from the inverse correlation matrix."""
    corr = np.corrcoef(X.values, rowvar=False)
    vif = np.diag(np.linalg.inv(corr))
    return pd.DataFrame({"Feature": X.columns, "VIF": vif}).sort_values(
        "VIF", ascending=False
    ).reset_index(drop=True)


def high_corr_pairs(corr, threshold=0.90):
    """Unique feature pairs with |r| >= threshold, sorted by |r|."""
    rows = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                rows.append((cols[i], cols[j], r))
    out = pd.DataFrame(rows, columns=["Feature_1", "Feature_2", "Pearson_r"])
    return out.reindex(out["Pearson_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
