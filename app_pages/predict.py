import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import (
    CATEGORICAL_COLS, MODEL_FEATURES, MODEL_NUMERIC, MONTH_ORDER, footer, get_data, get_results,
    next_page, takeaways,
)

R = get_results()
df = get_data()
X_train = R["X_train"]
rf_model, lr_model = R["models"]["Random forest"], R["models"]["Logistic regression"]
test_prob = R["prob"]["Random forest"]
y_test = R["y_test"].values

st.title("Try a Prediction")
st.write("Describe a browsing session and see what the trained models predict. Start from an example and change "
         "the values.")
takeaways([
    "Predictions come from the **same models** as the notebook, trained without `PageValues`.",
    "A session is predicted as **Purchase** when its probability is **0.5 or higher**.",
    "Because of balanced class weights, the probability is a **score for ranking**, not a real chance of buying. "
    "The *observed purchase rate* below gives a realistic estimate.",
])

typical = {c: float(X_train[c].median()) for c in MODEL_NUMERIC} | {c: X_train[c].mode()[0] for c in CATEGORICAL_COLS}
PRESETS = {
    "Typical session (median values)": {},
    "Quick bounce": dict(ProductRelated=1, ProductRelated_Duration=5.0, Administrative=0,
                         Administrative_Duration=0.0, BounceRates=0.2, ExitRates=0.2),
    "Engaged browser in November": dict(ProductRelated=60, ProductRelated_Duration=2700.0,
                                        BounceRates=0.003, ExitRates=0.012, Month="Nov"),
    "Engaged new visitor in November": dict(ProductRelated=60, ProductRelated_Duration=2700.0, BounceRates=0.003,
                                            ExitRates=0.012, Month="Nov", VisitorType="New_Visitor"),
}
preset = st.selectbox("Start from an example", list(PRESETS))
vals = typical | PRESETS[preset]

NUM_INPUTS = [
    ("ProductRelated", "Product pages viewed", 1.0, None), ("ProductRelated_Duration", "Seconds on product pages", 30.0, None),
    ("Administrative", "Account pages viewed", 1.0, None), ("Administrative_Duration", "Seconds on account pages", 10.0, None),
    ("Informational", "Info pages viewed", 1.0, None), ("Informational_Duration", "Seconds on info pages", 10.0, None),
    ("BounceRates", "Avg bounce rate (0–0.2)", 0.005, 0.2), ("ExitRates", "Avg exit rate (0–0.2)", 0.005, 0.2),
    ("SpecialDay", "Closeness to special day (0–1)", 0.2, 1.0),
]
LABELS = {"Month": "Month", "VisitorType": "Visitor type", "Weekend": "Weekend", "OperatingSystems": "Operating system code",
          "Browser": "Browser code", "Region": "Region code", "TrafficType": "Traffic type code"}

with st.form("session"):
    st.subheader("Browsing behaviour")
    c = st.columns(3)
    inp = {}
    for k, (name, label, step, maxv) in enumerate(NUM_INPUTS):
        inp[name] = c[k % 3].number_input(
            label, min_value=0.0, max_value=maxv, value=float(vals[name]), step=step,
            format="%.3f" if step < 1 else "%.0f", key=f"{preset}-{name}")
    st.subheader("Visit context")
    c = st.columns(3)
    for k, name in enumerate(CATEGORICAL_COLS):
        opts = sorted(df[name].unique(), key=lambda v: (MONTH_ORDER.index(v) if name == "Month"
                                                         else int(v) if v.isdigit() else v))
        fmt = {"Weekend": lambda v: {"0": "No", "1": "Yes"}[v],
               "VisitorType": lambda v: v.replace("_", " ")}.get(name, str)
        inp[name] = c[k % 3].selectbox(LABELS[name], opts, index=opts.index(vals[name]), format_func=fmt,
                                       key=f"{preset}-{name}")
    st.form_submit_button("Predict", type="primary")

row = pd.DataFrame([inp])[MODEL_FEATURES]
p_rf = float(rf_model.predict_proba(row)[:, 1][0])
p_lr = float(lr_model.predict_proba(row)[:, 1][0])
band = np.abs(test_prob - p_rf) <= 0.1
band_rate, band_n = (y_test[band].mean() if band.any() else float("nan")), int(band.sum())

st.header("Prediction")
show = lambda p: f"{np.floor(p * 100) / 100:.2f}"  # truncate so 0.499 never displays as 0.50
c = st.columns(3)
# Labels go in captions, not metric deltas: deltas draw an arrow, and hiding it
# (delta_arrow) needs Streamlit >= 1.6x, which breaks older installs such as Anaconda's.
c[0].metric("Random forest score", show(p_rf))
c[0].caption("Purchase" if p_rf >= 0.5 else "No purchase")
c[1].metric("Logistic regression score", show(p_lr))
c[1].caption("Purchase" if p_lr >= 0.5 else "No purchase")
c[2].metric("Observed purchase rate", f"{band_rate:.0%}" if band_n else "–",
            help="Share of test sessions with a random-forest score within ±0.10 of this one that actually bought.")
c[2].caption(f"{band_n} similar test sessions")
if p_rf >= 0.5:
    st.success(f"**Likely buyer** (final model). Among test sessions with a similar score, {band_rate:.0%} actually "
               "bought. A shop could offer low-cost help, such as live chat or delivery information.")
else:
    st.info(f"**Unlikely to buy** (final model). Among test sessions with a similar score, "
            f"{band_rate:.0%} actually bought. No action suggested.")
st.caption("Try lowering the exit rate or increasing time on product pages, or switching the month to November, "
           "to see how the prediction changes.")

footer()
next_page("limits", "Limitations & Ethics")
