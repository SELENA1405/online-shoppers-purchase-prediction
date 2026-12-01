"""Streamlit app: Predicting Online Purchases from Browsing Sessions.

Interactive companion to notebooks/02_full_analysis.ipynb. Run from the repo root:

    streamlit run streamlit_app.py

The models use the hyperparameters chosen by GridSearchCV in the notebook (Section 6),
so the app starts in ~30 s instead of re-running the full grid search.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.shoppers import CATEGORICAL_COLS, NUMERIC_COLS, RANDOM_STATE, TARGET, load_data

BLUE, ORANGE, GREY = "#2b6cb0", "#ed8936", "#9aa5b1"
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FEATURE_SETS = {
    "All features": (),
    "Without PageValues": ("PageValues",),
}
# Best random-forest settings found by 5-fold GridSearchCV (PR-AUC) in the notebook.
RF_PARAMS = {
    "All features": dict(max_depth=None, max_features=0.3, min_samples_leaf=3),
    "Without PageValues": dict(max_depth=None, max_features="sqrt", min_samples_leaf=3),
}
DT_LEAF = {"All features": 50, "Without PageValues": 100}

st.set_page_config(page_title="Purchase Prediction", page_icon="🛒", layout="wide")


# --------------------------------------------------------------------------- models
def preprocessor(num, cat, scale):
    if scale:  # logistic regression: log1p + standardise skewed numerics
        num_tf = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
    else:      # trees do not need scaling
        num_tf = "passthrough"
    return ColumnTransformer([("num", num_tf, num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])


def build_models(label):
    num = [c for c in NUMERIC_COLS if c not in FEATURE_SETS[label]]
    cat = CATEGORICAL_COLS
    models = {
        "Majority baseline": Pipeline([("prep", preprocessor(num, cat, False)),
                                       ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic regression": Pipeline([
            ("prep", preprocessor(num, cat, True)),
            ("clf", LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))]),
        "Decision tree": Pipeline([
            ("prep", preprocessor(num, cat, False)),
            ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=DT_LEAF[label],
                                           class_weight="balanced", random_state=RANDOM_STATE))]),
        "Random forest": Pipeline([
            ("prep", preprocessor(num, cat, False)),
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                           random_state=RANDOM_STATE, **RF_PARAMS[label]))]),
    }
    return models, num + cat


def metrics(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, prob),
        "PR-AUC": average_precision_score(y_true, prob),
    }


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Training models (first load only, about 30 seconds)...")
def train_everything():
    df = get_data()
    X, y = df[NUMERIC_COLS + CATEGORICAL_COLS], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out = {"X_test": X_te, "y_test": y_te, "X_train": X_tr}
    for label in FEATURE_SETS:
        models, cols = build_models(label)
        comparison = {}
        for name, m in models.items():
            m.fit(X_tr[cols], y_tr)
            comparison[name] = metrics(y_te, m.predict_proba(X_te[cols])[:, 1], 0.5)
        rf = models["Random forest"]
        # Threshold chosen on out-of-fold TRAINING predictions (never on the test set).
        oof = cross_val_predict(build_models(label)[0]["Random forest"], X_tr[cols], y_tr,
                                cv=cv, method="predict_proba")[:, 1]
        p, r, t = precision_recall_curve(y_tr, oof)
        f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
        thr = float(t[np.argmax(f1[:-1])])
        pi = permutation_importance(rf, X_te[cols], y_te, scoring="average_precision",
                                    n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        out[label] = {
            "model": rf, "cols": cols, "threshold": thr,
            "test_prob": rf.predict_proba(X_te[cols])[:, 1],
            "comparison": pd.DataFrame(comparison).T,
            "importance": pd.DataFrame({"feature": cols, "importance": pi.importances_mean,
                                        "sd": pi.importances_std}),
        }
    return out


def segment(prob, thr):
    if prob >= thr:
        return "High intent"
    return "Medium intent" if prob >= 0.2 else "Low intent"


# --------------------------------------------------------------------------- charts
def bar_with_avg(data, x, y, avg, x_title, y_title, sort=None, fmt=".0%"):
    bars = alt.Chart(data).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X(f"{x}:N", sort=sort, title=x_title, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip(f"{x}:N", title=x_title), alt.Tooltip(f"{y}:Q", title=y_title, format=".1%"),
                 *([alt.Tooltip("sessions:Q", title="Sessions", format=",")] if "sessions" in data else [])],
    )
    rule = alt.Chart(pd.DataFrame({"avg": [avg]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(
        y="avg:Q", tooltip=[alt.Tooltip("avg:Q", title="Overall average", format=".1%")])
    return (bars + rule).properties(height=300)


def confusion_chart(y_true, prob, thr):
    cm = confusion_matrix(y_true, (prob >= thr).astype(int))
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
    # Fixed size: a heatmap with categorical axes must not depend on the container width,
    # which can be 0 px while its tab is hidden or the column is narrow.
    return (rect + text).properties(width=300, height=240)


def confusion_table(y_true, prob, thr):
    tn, fp, fn, tp = confusion_matrix(y_true, (prob >= thr).astype(int)).ravel()
    return pd.DataFrame(
        {"Predicted: no purchase": [tn, fn], "Predicted: purchase": [fp, tp]},
        index=["Actual: no purchase", "Actual: purchase"])


def curve_chart(df_curve, x, y, point, x_title, y_title, diagonal=None):
    line = alt.Chart(df_curve).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title, format=".2f"),
                 alt.Tooltip(f"{y}:Q", title=y_title, format=".2f"),
                 alt.Tooltip("threshold:Q", title="Threshold", format=".2f")])
    pt = alt.Chart(pd.DataFrame([point])).mark_point(
        color=ORANGE, filled=True, size=140, stroke="white", strokeWidth=2).encode(
        x=f"{x}:Q", y=f"{y}:Q", tooltip=[alt.Tooltip(f"{x}:Q", format=".2f"), alt.Tooltip(f"{y}:Q", format=".2f")])
    layers = [line, pt]
    if diagonal is not None:
        layers.insert(0, alt.Chart(diagonal).mark_line(color=GREY, strokeDash=[4, 4]).encode(x=f"{x}:Q", y=f"{y}:Q"))
    return alt.layer(*layers).properties(height=320)


# --------------------------------------------------------------------------- layout
df = get_data()
R = train_everything()
X_test, y_test = R["X_test"], R["y_test"]
base_rate = df[TARGET].mean()

with st.sidebar:
    st.header("Settings")
    label = st.radio(
        "Feature set", list(FEATURE_SETS),
        help="`PageValues` may partly leak the outcome (it reflects pages on the way to checkout). "
             "'Without PageValues' is the realistic estimate for predicting early in a session.")
    M = R[label]
    thr = st.slider("Decision threshold", 0.05, 0.95, round(M["threshold"], 2), 0.01,
                    help="Sessions with a predicted score at or above this are flagged as likely buyers. "
                         f"Default = F1-optimal threshold from training-set cross-validation ({M['threshold']:.2f}).")
    st.caption(f"Final model: **random forest** (best by cross-validated PR-AUC). "
               f"Test set: {len(y_test):,} sessions, {y_test.mean():.1%} buyers.")
    st.divider()
    st.caption("Data: Sakar et al. (2019), UCI Online Shoppers Purchasing Intention Dataset, "
               "[doi.org/10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), CC BY 4.0.")

st.title("Predicting online purchases from browsing sessions")
st.markdown("Can session-level browsing behaviour predict whether a visitor buys, and how much of "
            "the performance comes from the potentially leaky `PageValues` feature?")

tabs = st.tabs(["Overview", "Explore data", "Model performance", "What drives predictions",
                "Predict a session", "Batch predictions", "Limitations & ethics"])

# ---- Overview
with tabs[0]:
    m_all, m_no = R["All features"], R["Without PageValues"]
    pr_all = average_precision_score(y_test, m_all["test_prob"])
    pr_no = average_precision_score(y_test, m_no["test_prob"])
    c = st.columns(4)
    c[0].metric("Sessions", f"{len(df):,}")
    c[1].metric("Purchase rate", f"{base_rate:.1%}")
    c[2].metric("PR-AUC, all features", f"{pr_all:.2f}", f"{pr_all / base_rate:.1f}× chance", delta_color="off")
    c[3].metric("PR-AUC, without PageValues", f"{pr_no:.2f}", f"{pr_no / base_rate:.1f}× chance", delta_color="off")
    st.markdown(f"""
**Task:** binary classification (purchase vs no purchase) of 12,330 sessions from one online retailer over one year.

**Key findings**
- Only {base_rate:.1%} of sessions buy, so a model that always says "no" is already ~85% accurate. We therefore
  judge models by **PR-AUC** (random guessing ≈ {base_rate:.3f}), recall and precision.
- The tuned **random forest** beats the baseline, logistic regression and a single decision tree.
- **`PageValues` carries most of the signal**: dropping it roughly halves PR-AUC. The results *without* it are the
  honest estimate for predicting a purchase early in a session.
- Without `PageValues`, the useful signals are the **month** (November converts best), **time on product pages**,
  **low exit/bounce rates** and **visitor type**.

Use the sidebar to switch feature sets and move the decision threshold; every tab updates.
""")

# ---- Explore
with tabs[1]:
    col = st.selectbox("Purchase rate by", ["Month", "VisitorType", "Weekend", "TrafficType",
                                            "Region", "Browser", "OperatingSystems"])
    g = df.groupby(col)[TARGET].agg(rate="mean", sessions="size").reset_index()
    if col == "Weekend":
        g[col] = g[col].map({"0": "Weekday", "1": "Weekend"})
    sort = MONTH_ORDER if col == "Month" else ("-y" if col in ("TrafficType", "Region", "Browser", "OperatingSystems") else None)
    st.altair_chart(bar_with_avg(g, col, "rate", base_rate, col, "Purchase rate", sort=sort),
                    width="stretch")
    st.caption("Dashed line = overall purchase rate. Hover a bar for the number of sessions; "
               "small categories give noisy rates.")

    num_col = st.selectbox("Numeric feature by outcome", NUMERIC_COLS, index=NUMERIC_COLS.index("PageValues"))
    d = pd.DataFrame({"value": np.log1p(df[num_col]),
                      "Outcome": df[TARGET].map({0: "No purchase", 1: "Purchase"})})
    box = alt.Chart(d).mark_boxplot(extent="min-max", size=60).encode(
        x=alt.X("Outcome:N", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=f"log(1 + {num_col})"),
        color=alt.Color("Outcome:N", scale=alt.Scale(range=[GREY, BLUE]), legend=None),
    ).properties(height=320)
    st.altair_chart(box, width="stretch")
    st.caption("Values are log-transformed because durations and PageValues are extremely right-skewed.")

# ---- Performance
with tabs[2]:
    prob = M["test_prob"]
    s = metrics(y_test, prob, thr)
    c = st.columns(6)
    for col_, (k, v) in zip(c, s.items()):
        col_.metric(k, f"{v:.3f}")
    st.caption(f"Random forest, {label.lower()}, threshold {thr:.2f}, held-out test set. "
               "Precision = share of flagged sessions that really buy; recall = share of buyers we flag.")

    left, mid, right = st.columns(3)
    with left:
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(y_test, prob, thr), width="content")
        st.dataframe(confusion_table(y_test, prob, thr), width="stretch")
    p, r, t = precision_recall_curve(y_test, prob)
    pr_df = pd.DataFrame({"Recall": r[:-1], "Precision": p[:-1], "threshold": t})
    i = int(np.argmin(np.abs(t - thr)))
    with mid:
        st.subheader("Precision–recall curve")
        st.altair_chart(curve_chart(pr_df, "Recall", "Precision", {"Recall": r[i], "Precision": p[i]},
                                    "Recall", "Precision",
                                    diagonal=pd.DataFrame({"Recall": [0, 1], "Precision": [y_test.mean()] * 2})),
                        width="stretch")
    fpr, tpr, rt = roc_curve(y_test, prob)
    j = int(np.argmin(np.abs(rt - thr)))
    with right:
        st.subheader("ROC curve")
        st.altair_chart(curve_chart(pd.DataFrame({"FPR": fpr, "TPR": tpr, "threshold": rt}), "FPR", "TPR",
                                    {"FPR": fpr[j], "TPR": tpr[j]}, "False positive rate", "True positive rate",
                                    diagonal=pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})),
                        width="stretch")
    st.caption("Orange dot = current threshold. Dashed line = random guessing.")

    st.subheader("Model comparison (threshold 0.5)")
    st.dataframe(M["comparison"].style.format("{:.3f}").highlight_max(
        subset=["PR-AUC", "ROC-AUC", "F1"], color="#dbeafe"), width="stretch")

    st.subheader("Who buys? Purchase rate by predicted-score decile")
    dec = pd.DataFrame({"prob": prob, "y": y_test.values})
    dec["Decile"] = pd.qcut(dec["prob"].rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    lift = dec.groupby("Decile").agg(rate=("y", "mean"), buyers=("y", "sum"), sessions=("y", "size")).reset_index()
    lift["cum"] = lift["buyers"].cumsum() / lift["buyers"].sum()
    st.altair_chart(bar_with_avg(lift, "Decile", "rate", y_test.mean(),
                                 "Decile (1 = highest predicted score)", "Actual purchase rate"),
                    width="stretch")
    st.markdown(f"The top 10% of sessions buy at **{lift.rate[0]:.0%}** "
                f"(**{lift.rate[0] / y_test.mean():.1f}×** the average) and contain **{lift.cum[0]:.0%}** of all buyers; "
                f"the top 30% contain **{lift.cum[2]:.0%}**.")

# ---- Drivers
with tabs[3]:
    imp = M["importance"].sort_values("importance", ascending=False)
    chart = alt.Chart(imp).mark_bar(color=BLUE if label == "All features" else ORANGE,
                                    cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        x=alt.X("importance:Q", title="Drop in test PR-AUC when the column is shuffled"),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".3f"), alt.Tooltip("sd:Q", title="SD", format=".3f")],
    ).properties(height=420)
    st.altair_chart(chart, width="stretch")
    st.markdown("""
**Permutation importance**: shuffle one column at a time on the test set and measure how much PR-AUC drops.
A big drop means the model relies on that column. Correlated columns (page counts vs durations, bounce vs exit
rates) share credit, so a low score does not mean a column is useless on its own. Importance shows what the model
*uses*, not what *causes* purchases.
""")

# ---- Predict a session
PRESETS = {
    "Typical session": {},
    "Quick bounce": dict(ProductRelated=1, ProductRelated_Duration=5.0, Administrative=0,
                         Administrative_Duration=0.0, BounceRates=0.2, ExitRates=0.2),
    "Engaged browser in November": dict(ProductRelated=60, ProductRelated_Duration=2700.0,
                                        BounceRates=0.003, ExitRates=0.012, Month="Nov"),
    "Engaged + reached valued pages": dict(ProductRelated=60, ProductRelated_Duration=2700.0,
                                           BounceRates=0.003, ExitRates=0.012, Month="Nov", PageValues=30.0),
}
with tabs[4]:
    X_tr = R["X_train"]
    typical = {c: float(X_tr[c].median()) for c in NUMERIC_COLS} | {c: X_tr[c].mode()[0] for c in CATEGORICAL_COLS}
    preset = st.selectbox("Start from an example", list(PRESETS))
    vals = typical | PRESETS[preset]
    with st.form("session"):
        st.markdown("**Browsing behaviour**")
        c = st.columns(3)
        inp = {}
        num_inputs = [
            ("ProductRelated", "Product pages viewed", 1.0), ("ProductRelated_Duration", "Seconds on product pages", 30.0),
            ("Administrative", "Account/admin pages", 1.0), ("Administrative_Duration", "Seconds on admin pages", 10.0),
            ("Informational", "Info pages", 1.0), ("Informational_Duration", "Seconds on info pages", 10.0),
            ("BounceRates", "Avg bounce rate (0–0.2)", 0.005), ("ExitRates", "Avg exit rate (0–0.2)", 0.005),
            ("PageValues", "PageValues", 1.0), ("SpecialDay", "Closeness to special day (0–1)", 0.2),
        ]
        for k, (name, text, step) in enumerate(num_inputs):
            maxv = 0.2 if name in ("BounceRates", "ExitRates") else (1.0 if name == "SpecialDay" else None)
            inp[name] = c[k % 3].number_input(
                text, min_value=0.0, max_value=maxv, value=float(min(vals[name], maxv or vals[name])),
                step=step, format="%.3f" if step < 1 else "%.0f", key=f"{preset}-{name}",
                disabled=(name == "PageValues" and label == "Without PageValues"),
                help="Ignored by the 'Without PageValues' model." if name == "PageValues" else None)
        st.markdown("**Visit context**")
        c = st.columns(4)
        for k, name in enumerate(CATEGORICAL_COLS):
            opts = sorted(df[name].unique(), key=lambda v: (MONTH_ORDER.index(v) if name == "Month"
                                                             else int(v) if v.isdigit() else v))
            fmt = (lambda v: {"0": "No", "1": "Yes"}[v]) if name == "Weekend" else str
            inp[name] = c[k % 4].selectbox(name, opts, index=opts.index(vals[name]), format_func=fmt,
                                           key=f"{preset}-{name}")
        submitted = st.form_submit_button("Predict", type="primary")

    row = pd.DataFrame([inp])
    score_ = float(M["model"].predict_proba(row[M["cols"]])[:, 1][0])
    pct = (M["test_prob"] < score_).mean()
    seg = segment(score_, thr)
    seg_rate = {s_: y_test.values[np.array([segment(p_, thr) for p_ in M["test_prob"]]) == s_].mean()
                for s_ in ["High intent", "Medium intent", "Low intent"]}
    c = st.columns(3)
    c[0].metric("Model score", f"{score_:.2f}", f"threshold {thr:.2f}", delta_color="off")
    c[1].metric("Segment", seg, f"{seg_rate[seg]:.0%} of such test sessions bought", delta_color="off")
    c[2].metric("Ranks above", f"{pct:.0%}", "of test sessions", delta_color="off")
    if score_ >= thr:
        st.success("**Flagged as a likely buyer.** For example: offer help or a free-shipping reminder.")
    else:
        st.info("**Not flagged.** No intervention suggested.")
    st.caption("The score is for *ranking* sessions. Because the model uses balanced class weights, it is not a "
               "calibrated probability. Use the segment's observed purchase rate for a realistic estimate.")

# ---- Batch
with tabs[5]:
    st.markdown("Upload a CSV with the same columns as the UCI dataset (`Revenue` optional). "
                "Each row gets a score, a yes/no flag at the current threshold, and an intent segment.")
    sample = X_test.head(25).copy()
    sample["Weekend"] = sample["Weekend"].map({"0": False, "1": True})
    st.download_button("Download a sample file (25 test sessions)", sample.to_csv(index=False),
                       "sample_sessions.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing = [c_ for c_ in M["cols"] if c_ not in raw.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X_up = raw.copy()
            X_up["Weekend"] = X_up["Weekend"].astype(str).str.lower().map(
                {"true": "1", "false": "0", "1": "1", "0": "0"}).fillna("0")
            for c_ in CATEGORICAL_COLS:
                if c_ != "Weekend":
                    X_up[c_] = X_up[c_].astype(str)
            scores = M["model"].predict_proba(X_up[M["cols"]])[:, 1]
            res = raw.copy()
            res["score"] = scores.round(4)
            res["flag_likely_buyer"] = (scores >= thr).astype(int)
            res["segment"] = [segment(s_, thr) for s_ in scores]
            c = st.columns(3)
            c[0].metric("Rows scored", f"{len(res):,}")
            c[1].metric("Flagged as likely buyers", f"{res.flag_likely_buyer.mean():.0%}")
            if TARGET in raw:
                yt = raw[TARGET].astype(str).str.lower().isin(["true", "1"]).astype(int)
                if yt.nunique() == 2:
                    c[2].metric("PR-AUC on this file", f"{average_precision_score(yt, scores):.3f}")
            st.dataframe(res, width="stretch", height=360)
            st.download_button("Download predictions", res.to_csv(index=False), "predictions.csv", "text/csv",
                               type="primary")

# ---- Limitations & ethics
with tabs[6]:
    st.markdown("""
### Limitations
- **Possible leakage in `PageValues`.** It reflects pages on paths to past purchases and is only fully known at the end
  of a session. Treat "All features" results as an upper bound.
- **Whole-session features.** A real-time system only sees the session *so far*; this data cannot tell us how early a
  prediction becomes reliable.
- **One retailer, one year, no January/April data.** In the notebook's time-based test (train Feb–Oct, test Nov–Dec),
  performance drops and recall falls because the holiday purchase rate is much higher.
- **Anonymised codes** (`Browser`, `Region`, `TrafficType`, `OperatingSystems`) cannot be interpreted.
- **Correlation, not causation.** Long browsing is associated with buying; pushing people to browse longer will not
  necessarily cause purchases. Interventions need an A/B test.
- **Scores are not calibrated probabilities** (balanced class weights).

### Responsible use
- **Use for help, not for price discrimination.** Offering support to high-intent sessions is low-risk; charging
  them more or withholding discounts is unfair and may be unlawful.
- **Unequal performance.** The model finds a larger share of buyers among new visitors than among returning
  visitors, so returning customers are overlooked more often. Region/browser/OS codes may proxy for location or income
  and should be audited.
- **Privacy.** Live deployment relies on behavioural tracking, so it needs consent, data minimisation and
  limited retention.
- **Over-trust.** Communicate the "Without PageValues" numbers as the realistic expectation.

Full analysis: `notebooks/02_full_analysis.ipynb`.
""")
