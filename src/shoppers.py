"""Reusable helpers for the Online Shoppers Purchasing Intention project.

The notebook defines the same logic inline so it runs standalone on Google Colab.
Use this module from scripts, or run the whole comparison from the repo root:

    python -m src.shoppers
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "Revenue"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "online_shoppers_intention.csv"

NUMERIC_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
# Integer-coded columns are IDs, not quantities, so they are treated as categories.
CATEGORICAL_COLS = [
    "Month", "VisitorType", "Weekend",
    "OperatingSystems", "Browser", "Region", "TrafficType",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str)
    return df


def build_models(numeric_cols, categorical_cols):
    """Return {name: unfitted Pipeline}. Preprocessing lives inside each pipeline,
    so it is fitted on training data only (no leakage into the test set)."""
    ohe = OneHotEncoder(handle_unknown="ignore")
    lr_prep = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", ohe, categorical_cols),
    ])
    rf_prep = ColumnTransformer([
        ("num", "passthrough", numeric_cols),  # trees do not need scaling
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])
    return {
        "Majority baseline": Pipeline([
            ("prep", rf_prep), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic regression": Pipeline([
            ("prep", lr_prep),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE))]),
        "Random forest": Pipeline([
            ("prep", rf_prep),
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           min_samples_leaf=2, n_jobs=-1,
                                           random_state=RANDOM_STATE))]),
    }


def score(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def run_experiment(df, drop=()):
    num = [c for c in NUMERIC_COLS if c not in drop]
    cat = [c for c in CATEGORICAL_COLS if c not in drop]
    X, y = df[num + cat], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    rows = {}
    for name, model in build_models(num, cat).items():
        model.fit(X_tr, y_tr)
        rows[name] = score(y_te, model.predict(X_te), model.predict_proba(X_te)[:, 1])
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    data = load_data()
    pd.set_option("display.precision", 3)
    print("== All features ==")
    print(run_experiment(data))
    print("\n== Without PageValues ==")
    print(run_experiment(data, drop=("PageValues",)))
