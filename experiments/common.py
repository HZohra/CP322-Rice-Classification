"""Shared utilities: data loading, split, model factories.
Keep in sync with Member 1 (split/seed/preprocessing) and Member 2 (model settings).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_SIZE = 0.20
FEATURES = ["Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
            "Eccentricity", "Convex_Area", "Extent"]
TARGET = "Class"
POSITIVE = "Osmancik"  # class 1; Cammeo = class 0

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def load_rice(path):
    """Load the ARFF file, decode byte labels, encode Osmancik=1 / Cammeo=0."""
    data, _ = arff.loadarff(str(path))
    df = pd.DataFrame(data)
    df.columns = [c.strip() for c in df.columns]
    df[TARGET] = df[TARGET].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    df["y"] = (df[TARGET] == POSITIVE).astype(int)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Expected columns not found: {missing}. Got {list(df.columns)}")
    return df


def get_split(df):
    """80/20 stratified split, seed 42 (same as Member 1's split)."""
    X, y = df[FEATURES], df["y"]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def make_lr(kind, C=1.0):
    """Logistic regression settings matching the report's Methods section.
    kind: 'unreg' (lbfgs, 1e4 iter, tol 1e-8), 'l2' (lbfgs, 1e4 iter, tol 1e-8),
          'l1' (saga, 5e4 iter, tol 1e-6)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "unreg":
            return LogisticRegression(penalty=None, solver="lbfgs", max_iter=10_000,
                                      tol=1e-8, random_state=SEED)
        if kind == "l2":
            return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=10_000,
                                      tol=1e-8, random_state=SEED)
        if kind == "l1":
            return LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=50_000,
                                      tol=1e-6, random_state=SEED)
    raise ValueError(kind)


def make_pipe(model):
    """Scaler lives inside the pipeline so it is refit on every training fold/resample."""
    return Pipeline([("scaler", StandardScaler()), ("clf", model)])


# Same C grid as Member 2's notebook (src/lr_models.py: C_VALUES) so L1/L2 tuning matches.
C_GRID = np.array([0.001, 0.01, 0.1, 1, 10, 100, 1000])
