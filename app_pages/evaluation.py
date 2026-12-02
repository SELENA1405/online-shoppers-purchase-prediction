import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from app_pages.common import (
    METRIC_LABELS, MODEL_COLORS, MODEL_NAMES, confusion_chart, footer, get_results, next_page,
    roc_chart, takeaways,
)

R = get_results()
y_test, T = R["y_test"], R["test"]
rf, lr, base = T.loc["Random forest"], T.loc["Logistic regression"], T.loc["Majority baseline"]
n_buy = int(y_test.sum())
cms = {m: confusion_matrix(y_test, R["pred"][m], labels=[0, 1]).ravel() for m in MODEL_NAMES}  # tn, fp, fn, tp

st.title("Model Evaluation")
st.write(f"How the trained models perform on the **{len(y_test):,} test sessions** they have never seen "
         f"({n_buy} buyers).")
takeaways([
    f"The baseline is **{base.accuracy:.1%} accurate** but finds **0 of {n_buy} buyers**.",
    f"**Logistic regression** finds the most buyers (recall **{lr.recall:.2f}**) but raises many false alarms "
    f"(precision {lr.precision:.2f}).",
    f"**Random forest** is more balanced (recall {rf.recall:.2f}, precision **{rf.precision:.2f}**) with the best F1 "
    f"(**{rf.f1:.2f}**) and ROC-AUC (**{rf.roc_auc:.2f}**). It is our **final model**.",
    "Both models are *less accurate* than the baseline, yet far more useful: accuracy is the wrong measure here.",
])

c = st.columns(5)
for col, m in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
    col.metric(METRIC_LABELS[m], f"{rf[m]:.3f}")
st.caption("Random forest on the test set.")

with st.expander("What do these measures mean?"):
    st.markdown("""
| Measure | Meaning in our problem |
|---|---|
| **Accuracy** | share of all sessions predicted correctly (misleading here because of imbalance) |
| **Precision** | of the sessions we predict as "purchase", how many really bought |
| **Recall** | of all real buyers, how many we found |
| **F1** | balance of precision and recall in one number |
| **ROC-AUC** | how well the model *ranks* buyers above non-buyers: 0.5 = random guessing, 1 = perfect |
""")

st.header("Model comparison")
long = T.reset_index(names="Model").melt(id_vars="Model", var_name="metric", value_name="score")
long["Measure"] = long["metric"].map(METRIC_LABELS)
chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X("Measure:N", sort=list(METRIC_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Model:N", sort=MODEL_NAMES),
    y=alt.Y("score:Q", title="Score (test set)", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Model:N", scale=MODEL_COLORS, legend=alt.Legend(orient="bottom", title=None)),
    tooltip=["Model", "Measure", alt.Tooltip("score:Q", format=".3f")],
).properties(height=320)
st.altair_chart(chart, width="stretch")
st.dataframe(T.rename(columns=METRIC_LABELS).style.format("{:.3f}"), width="stretch")

st.header("Confusion matrices")
st.caption("Counts of the four possible outcomes: correctly found buyers, missed buyers, false alarms, and "
           "correctly ignored non-buyers.")
cm_order = ["Random forest", "Logistic regression", "Majority baseline"]  # final model first
tabs = st.tabs(cm_order)
for tab, m in zip(tabs, cm_order):
    tn, fp, fn, tp = cms[m]
    with tab:
        st.altair_chart(confusion_chart(y_test, R["pred"][m]), width="content")
        cc = st.columns(4)
        cc[0].metric("Buyers found", f"{tp}", help="True positives")
        cc[1].metric("Buyers missed", f"{fn}", help="False negatives")
        cc[2].metric("False alarms", f"{fp}", help="False positives: non-buyers flagged as buyers")
        cc[3].metric("Non-buyers ignored", f"{tn:,}", help="True negatives")

st.header("ROC curves")
st.caption("For every possible probability cut-off: buyers found (up) against non-buyers wrongly flagged (right). "
           "Closer to the top-left corner is better; the dashed diagonal is random guessing.")
st.altair_chart(roc_chart(y_test, R["prob"]), width="stretch")

st.header("Example predictions (random forest)")
st.caption("The 4 test sessions with the highest predicted probability, the 4 with the lowest, and 4 random ones.")
X_test = R["X_test"]
ex = X_test[["ProductRelated", "ProductRelated_Duration", "ExitRates", "Month", "VisitorType"]].copy()
ex["P(purchase)"] = R["prob"]["Random forest"].round(2)
ex["Predicted"] = np.where(R["pred"]["Random forest"] == 1, "Purchase", "No purchase")
ex["Actual"] = np.where(y_test == 1, "Purchase", "No purchase")
order = ex["P(purchase)"].sort_values()
rows = list(order.index[-4:][::-1]) + list(order.index[:4]) + list(ex.sample(4, random_state=42).index)
ex["VisitorType"] = ex["VisitorType"].str.replace("_Visitor", "")
ex = ex.rename(columns={"ProductRelated": "Product pages", "ProductRelated_Duration": "Product time (s)",
                        "ExitRates": "Exit rate", "VisitorType": "Visitor"})
st.dataframe(ex.loc[rows].style.format({"Product time (s)": "{:,.0f}", "Exit rate": "{:.3f}",
                                        "P(purchase)": "{:.2f}"}),
             width="stretch", hide_index=True)

st.header("What the evaluation tells us")
tn, fp, fn, tp = cms["Random forest"]
ltn, lfp, lfn, ltp = cms["Logistic regression"]
cv_rf = R["cv_mean"].loc["Random forest"]
st.markdown(f"""
- **The baseline is {base.accuracy:.1%} accurate but useless:** it never predicts a purchase, so it finds **0 of the {n_buy} buyers**.
- **Both models are *less* accurate than the baseline** (random forest {rf.accuracy:.1%}, logistic regression
  {lr.accuracy:.1%}), because `class_weight="balanced"` makes them accept more false alarms in order to find buyers.
- **Logistic regression** finds {ltp} of {n_buy} buyers but raises {lfp} false alarms; only {lr.precision:.0%} of its flags buy.
- **Random forest** finds {tp} buyers with {fp} false alarms, so its precision is higher ({rf.precision:.2f}). It has the
  best F1 and ROC-AUC, and also scored best in cross-validation, so **it is our final model**.
- **ROC-AUC {rf.roc_auc:.2f}:** given one random buyer and one random non-buyer, the random forest gives the buyer the higher
  probability about {rf.roc_auc:.0%} of the time. Better than guessing (50%), far from perfect.
- **Test scores are close to cross-validation** (F1 {rf.f1:.2f} vs {cv_rf.f1:.2f}; ROC-AUC {rf.roc_auc:.2f} vs
  {cv_rf.roc_auc:.2f}), so the model is not overfitting badly.
- In the examples, long product browsing with low exit rates (often in November) gets the highest probabilities, yet some
  of those sessions still did not buy: behaviour alone cannot fully tell a serious browser from a buyer.
""")

footer()
next_page("drivers", "Drivers & Interpretation")
