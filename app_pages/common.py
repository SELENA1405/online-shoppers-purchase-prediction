"""Shared data, models and chart helpers for the Streamlit pages.

The models are exactly those in notebooks/02_full_analysis.ipynb:
majority baseline, logistic regression and random forest, trained WITHOUT PageValues
(target leakage), with a stratified 80/20 split and random_state=42.
"""

import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from sklearn.exceptions import UndefinedMetricWarning

from src.shoppers import CATEGORICAL_COLS, NUMERIC_COLS, RANDOM_STATE, TARGET, load_data

# The baseline never predicts "purchase", so its precision is undefined (reported as 0).
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

BLUE, ORANGE, GREY = "#2b6cb0", "#ed8936", "#9aa5b1"
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODEL_NAMES = ["Majority baseline", "Logistic regression", "Random forest"]
MODEL_COLORS = alt.Scale(domain=MODEL_NAMES, range=[GREY, ORANGE, BLUE])
MODEL_NUMERIC = [c for c in NUMERIC_COLS if c != "PageValues"]   # PageValues excluded (leakage)
MODEL_FEATURES = MODEL_NUMERIC + CATEGORICAL_COLS
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                 "f1": "F1", "roc_auc": "ROC-AUC"}

PAGES = {  # file paths used by st.page_link
    "home": "app_pages/home.py",
    "dataset": "app_pages/dataset.py",
    "explore": "app_pages/exploration.py",
    "pagevalues": "app_pages/pagevalues.py",
    "method": "app_pages/methodology.py",
    "evaluation": "app_pages/evaluation.py",
    "drivers": "app_pages/drivers.py",
    "predict": "app_pages/predict.py",
    "limits": "app_pages/limitations.py",
}

DATA_CITATION = (
    "Data: Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. "
    "UCI Machine Learning Repository. [doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) (CC BY 4.0)."
)


# --------------------------------------------------------------------------- data & models
@st.cache_data
def get_raw():
    from src.shoppers import DATA_PATH
    return pd.read_csv(DATA_PATH)


@st.cache_data
def get_data():
    return load_data()


def build_models():
    lr_prep = ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), MODEL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    rf_prep = ColumnTransformer([
        ("num", "passthrough", MODEL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ])
    return {
        "Majority baseline": Pipeline([("prep", rf_prep),
                                       ("model", DummyClassifier(strategy="most_frequent"))]),
        "Logistic regression": Pipeline([("prep", lr_prep),
                                         ("model", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "Random forest": Pipeline([("prep", rf_prep),
                                   ("model", RandomForestClassifier(
                                       n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                       n_jobs=-1, random_state=RANDOM_STATE))]),
    }


def scores(y_true, pred, prob):
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
    }


def _nice(name):
    return name.replace("num__", "").replace("cat__", "")


@st.cache_resource(show_spinner="Training the models (first visit only, about 20 seconds)...")
def get_results():
    df = get_data()
    X, y = df[MODEL_FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    cv_mean, cv_sd, test, prob, pred = {}, {}, {}, {}, {}
    for name, model in models.items():
        s = cross_validate(model, X_train, y_train, cv=cv, scoring=METRICS)
        cv_mean[name] = {m: s[f"test_{m}"].mean() for m in METRICS}
        cv_sd[name] = {m: s[f"test_{m}"].std() for m in METRICS}
        model.fit(X_train, y_train)
        prob[name] = model.predict_proba(X_test)[:, 1]
        pred[name] = model.predict(X_test)
        test[name] = scores(y_test, pred[name], prob[name])

    rf, lr = models["Random forest"], models["Logistic regression"]
    importance = pd.Series(rf.named_steps["model"].feature_importances_,
                           index=[_nice(n) for n in rf.named_steps["prep"].get_feature_names_out()])
    coefs = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
    keep = [n for n in coefs.index if n.startswith("num__") or n.startswith(("cat__Month_", "cat__VisitorType_"))]
    coefs = coefs[keep].rename(index=_nice)

    return {
        "models": models, "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "cv_mean": pd.DataFrame(cv_mean).T, "cv_sd": pd.DataFrame(cv_sd).T,
        "test": pd.DataFrame(test).T, "prob": prob, "pred": pred,
        "importance": importance.sort_values(ascending=False), "coefs": coefs.sort_values(),
    }


# --------------------------------------------------------------------------- layout helpers
def takeaways(items):
    st.info("**Key takeaways**\n\n" + "\n".join(f"- {i}" for i in items), icon=":material/lightbulb:")


def next_page(key, label):
    st.divider()
    st.page_link(PAGES[key], label=f"Next: {label}", icon=":material/arrow_forward:")


def footer():
    st.caption(DATA_CITATION)


# --------------------------------------------------------------------------- charts
def rate_bar(data, x, avg, x_title, sort=None, height=280):
    """Purchase rate per category, with a dashed line at the overall rate."""
    bars = alt.Chart(data).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f"{x}:N", sort=sort, title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="Purchase rate", axis=alt.Axis(format=".0%")),
        tooltip=[alt.Tooltip(f"{x}:N", title=x_title), alt.Tooltip("rate:Q", title="Purchase rate", format=".1%"),
                 alt.Tooltip("sessions:Q", title="Sessions", format=",")],
    )
    rule = alt.Chart(pd.DataFrame({"avg": [avg]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(
        y="avg:Q", tooltip=[alt.Tooltip("avg:Q", title="Overall purchase rate", format=".1%")])
    return (bars + rule).properties(height=height)


def confusion_chart(y_true, pred):
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    labels = ["No purchase", "Purchase"]
    d = pd.DataFrame([{"Actual": labels[i], "Predicted": labels[j], "Sessions": int(cm[i, j])}
                      for i in range(2) for j in range(2)])
    base = alt.Chart(d).encode(x=alt.X("Predicted:N", sort=labels, axis=alt.Axis(labelAngle=0)),
                               y=alt.Y("Actual:N", sort=labels))
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Sessions:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Actual", "Predicted", alt.Tooltip("Sessions:Q", format=",")])
    text = base.mark_text(fontSize=18).encode(
        text=alt.Text("Sessions:Q", format=","),
        color=alt.condition(alt.datum.Sessions > cm.max() / 2, alt.value("white"), alt.value("#1a202c")))
    # Fixed size so the heatmap never depends on the container width.
    return (rect + text).properties(width=320, height=240)


def roc_chart(y_true, probs):
    rows = []
    for name in MODEL_NAMES:
        fpr, tpr, _ = roc_curve(y_true, probs[name])
        auc = roc_auc_score(y_true, probs[name])
        rows.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Model": name, "AUC": auc}))
    d = pd.concat(rows)
    lines = alt.Chart(d).mark_line(strokeWidth=2).encode(
        x=alt.X("FPR:Q", title="False positive rate (non-buyers wrongly flagged)"),
        y=alt.Y("TPR:Q", title="True positive rate (buyers found)"),
        color=alt.Color("Model:N", scale=MODEL_COLORS, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Model", alt.Tooltip("AUC:Q", title="ROC-AUC", format=".3f"),
                 alt.Tooltip("FPR:Q", format=".2f"), alt.Tooltip("TPR:Q", format=".2f")])
    diag = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
        color=GREY, strokeDash=[4, 4]).encode(x="FPR:Q", y="TPR:Q")
    return (diag + lines).properties(height=380)
