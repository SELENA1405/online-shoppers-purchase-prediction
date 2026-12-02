import streamlit as st

from app_pages.common import PAGES, TARGET, footer, get_data, get_results, next_page

df = get_data()
R = get_results()
rf, lr = R["test"].loc["Random forest"], R["test"].loc["Logistic regression"]
rate = df[TARGET].mean()
n_buy = int(df[TARGET].sum())
cm_rf_flagged = int(R["pred"]["Random forest"].sum())

st.markdown("<h1 style='text-align:center'>PREDICTING ONLINE PURCHASES FROM BROWSING SESSIONS</h1>",
            unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center'>Can we predict whether an online shopper will make a purchase, "
    f"based on how they browse the website? {len(df):,} browsing sessions from one online shop "
    "over one year.</p>", unsafe_allow_html=True)

st.info(
    f"**Short answer: partly.** From browsing behaviour alone, a random forest finds about half of all "
    f"buyers (recall {rf.recall:.2f}) and ranks a buyer above a non-buyer {rf.roc_auc:.0%} of the time "
    f"(ROC-AUC {rf.roc_auc:.2f}). That is clearly better than guessing, but about 2 out of 3 of its "
    "\"purchase\" predictions are wrong.")

c = st.columns(4)
c[0].metric("Sessions analysed", f"{len(df):,}", help="One row = one browsing session; each session is a different user.")
c[1].metric("Purchase rate", f"{rate:.1%}", help=f"{n_buy:,} of {len(df):,} sessions ended in a purchase (Sakar & Kastro, 2018).")
c[2].metric("Buyers found", f"{rf.recall:.0%}", help="Recall of the random forest on the test set: share of real buyers it finds.")
c[3].metric("ROC-AUC", f"{rf.roc_auc:.2f}", help="0.5 = random guessing, 1 = perfect ranking of buyers above non-buyers.")

st.divider()
st.header("Key findings at a glance")
st.markdown(f"""
| # | Question | Answer |
|---|---|---|
| 1 | How often do sessions end in a purchase? | **Only {rate:.1%}** ({n_buy:,} of {len(df):,}). The data are imbalanced, so accuracy alone is misleading. |
| 2 | Which sessions buy more often? | **November** (25%) vs February (1.6%); **new visitors** (25%) vs returning (14%); buyers view **more product pages**, **stay longer** and **leave less**. |
| 3 | Can we use `PageValues`? | **No.** It reflects pages on the way to checkout, so it partly contains the answer (**target leakage**). We analyse it but do not train on it. |
| 4 | How well can we predict a purchase? | **Moderately.** Random forest: recall {rf.recall:.2f}, precision {rf.precision:.2f}, F1 {rf.f1:.2f}, ROC-AUC {rf.roc_auc:.2f}. The baseline finds **0** buyers. |
| 5 | Which behaviours drive the prediction? | **Exit rate**, **time on product pages** and **number of product pages**, plus the **month** (November). |
| 6 | Does the data contain private information? | **No.** No names, IDs, IP addresses or exact times; device and region are anonymised codes. |
""")

st.header("Details by research question")
st.caption("Choose a question to see the numbers behind the answer.")
t = st.tabs(["1 · Purchases", "2 · Who buys", "3 · PageValues", "4 · Prediction", "5 · Drivers"])
with t[0]:
    st.markdown(f"""**How often do sessions end in a purchase?**

Only **{rate:.1%}** of sessions end in a purchase: {n_buy:,} buyers vs {len(df) - n_buy:,} non-buyers.
- A "model" that always says *no purchase* is already {1 - rate:.1%} accurate, but finds no buyers.
- So we judge models by **precision, recall, F1 and ROC-AUC**, not accuracy alone.
""")
    st.page_link(PAGES["dataset"], label="Dataset page", icon=":material/arrow_forward:")
with t[1]:
    st.markdown("""**Which sessions buy more often?**

- **November** converts best (25%), **February** worst (1.6%). January and April are missing.
- **New visitors** buy more often (25%) than returning visitors (14%), which is surprising.
- Buyers view **more product pages**, spend **more time** on them, and have **lower exit and bounce rates**.
- Weekend vs weekday makes little difference.
""")
    st.page_link(PAGES["explore"], label="Data Exploration page", icon=":material/arrow_forward:")
with t[2]:
    st.markdown("""**Can we use `PageValues`?**

`PageValues` is the strongest single signal: **81%** of buyers have a value above 0, but only **11%** of non-buyers.
- A page only gets a value if it appeared on the way to past purchases (e.g. cart and checkout pages).
- So the feature partly **contains the answer** and is only complete at the end of the session.
- **Decision:** we keep it as a feature analysis but **exclude it from model training**.
""")
    st.page_link(PAGES["pagevalues"], label="PageValues & Leakage page", icon=":material/arrow_forward:")
with t[3]:
    st.markdown(f"""**How well can we predict a purchase?**

On {len(R['y_test']):,} test sessions the models had never seen ({int(R['y_test'].sum())} buyers):
- **Random forest** (final model): finds **{rf.recall:.0%}** of buyers, and **{rf.precision:.0%}** of its flags really buy
  (2× the {rate:.1%} average). F1 {rf.f1:.2f}, ROC-AUC {rf.roc_auc:.2f}.
- **Logistic regression** finds more buyers ({lr.recall:.0%}) but with more false alarms (precision {lr.precision:.0%}).
- Both are *less accurate* than the baseline ({R['test'].loc['Majority baseline', 'accuracy']:.1%}) but far more
  useful, because the baseline finds **no buyers at all**.
""")
    st.page_link(PAGES["evaluation"], label="Model Evaluation page", icon=":material/arrow_forward:")
with t[4]:
    top = R["importance"].head(3).index.tolist()
    st.markdown(f"""**Which behaviours drive the prediction?**

The random forest relies most on **{top[0]}**, **{top[1]}** and **{top[2]}**.
- A **higher exit rate** lowers the chance of buying; **more time on product pages** raises it.
- **November** raises the chance of buying; **February** lowers it.
- These are associations, not causes: making visitors browse longer would not necessarily make them buy.
""")
    st.page_link(PAGES["drivers"], label="Drivers & Interpretation page", icon=":material/arrow_forward:")

st.divider()
st.header("Conclusion")
st.success(
    "Buyers behave differently from non-buyers: they leave pages less often, look at more products for "
    "longer, and shop more in November. Using this behaviour alone (without the leaky `PageValues`), a "
    "random forest predicts purchases clearly better than chance and finds about half of all buyers. "
    "However, many of its \"purchase\" predictions are wrong, so it is a helpful **ranking tool** for "
    "low-cost actions (such as offering help), not a reliable yes/no predictor.")
footer()
next_page("dataset", "Dataset")
