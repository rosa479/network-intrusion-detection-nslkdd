"""Load and preprocess NSL-KDD."""
from pathlib import Path

import pandas as pd

from columns import COLUMNS, CATEGORICAL, ATTACK_CATEGORY

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def load(split: str) -> pd.DataFrame:
    """split = 'train' or 'test'. Returns raw dataframe with named columns."""
    fname = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}[split]
    df = pd.read_csv(RAW / fname, names=COLUMNS)
    df = df.drop(columns=["difficulty"])  # difficulty score is metadata, not a feature
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add two targets: binary (attack vs normal) and 5-class category."""
    # Unseen attack labels in the test set map to 'attack' family; keep them as
    # an attack rather than dropping (this is the point of NSL-KDD's test set).
    df = df.copy()
    df["category"] = df["label"].map(ATTACK_CATEGORY).fillna("attack")
    df["is_attack"] = (df["label"] != "normal").astype(int)
    return df


def split_xy(df: pd.DataFrame, target: str):
    """target = 'is_attack' (binary) or 'category' (multiclass)."""
    drop = ["label", "category", "is_attack"]
    X = df.drop(columns=[c for c in drop if c in df])
    y = df[target]
    return X, y


def feature_lists(X: pd.DataFrame):
    """Return (numeric_cols, categorical_cols) for a ColumnTransformer."""
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return num, cat
