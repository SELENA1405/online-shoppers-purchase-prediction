import altair as alt
import pandas as pd
import streamlit as st

from app_pages.common import BLUE, ORANGE, TARGET, footer, get_data, get_results, next_page, takeaways

R = get_results()
df = get_data()
rf, rate = R["test"].loc["Random forest"], df[TARGET].mean()
imp = R["importance"]
top = imp.head(3).index.tolist()

st.title("Drivers & Interpretation")
st.write("Which features the models rely on, what that tells us about buyers, and how useful and reliable the "
         "results are.")
takeaways([
    f"The random forest relies most on **{top[0]}**, **{top[1]}** and **{top[2]}**: signals of engagement.",
    "A **higher exit rate** lowers the chance of buying; **more time on product pages** raises it.",
    "**November** raises the chance of buying and **February** lowers it.",
    f"Useful as a **ranking tool**: flagged sessions buy at {rf.precision:.0%}, about 2× the {rate:.1%} average, "
    "but most flags are still wrong.",
])

t = st.tabs(["Random forest importance", "Logistic regression effects"])
with t[0]:
    st.caption("How much each feature helps the trees separate buyers from non-buyers (higher = more useful). "
               "It shows usefulness, not direction or cause.")
    d = imp.head(12).rename_axis("Feature").reset_index(name="Importance")
    st.altair_chart(alt.Chart(d).mark_bar(color=BLUE, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        x=alt.X("Importance:Q"), y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")]).properties(height=380), width="stretch")
with t[1]:
    st.caption("Direction of each effect. Positive (blue) = more likely to buy, negative (orange) = less likely. "
               "Numeric features are scaled, so their sizes can be compared. Anonymised codes (browser, region, OS, "
               "traffic type) are left out because their meaning is unknown.")
    d = R["coefs"].rename_axis("Feature").reset_index(name="Coefficient")
    d["Effect"] = d["Coefficient"].map(lambda v: "More likely to buy" if v > 0 else "Less likely to buy")
    st.altair_chart(alt.Chart(d).mark_bar(cornerRadius=3).encode(
        x=alt.X("Coefficient:Q", title="Coefficient (log-odds)"),
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["More likely to buy", "Less likely to buy"],
                                                     range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Feature", alt.Tooltip("Coefficient:Q", format=".2f")]).properties(height=520), width="stretch")
    st.warning("**Careful with correlated features.** `BounceRates` gets a small *positive* coefficient and the "
               "number of product pages a small *negative* one, even though buyers bounce *less* and view *more* "
               "pages. These features are strongly correlated with exit rate (ρ = 0.60) and with product time "
               "(ρ = 0.88), so the model splits their shared effect. Don't read the signs of correlated features "
               "one by one.", icon=":material/warning:")

st.header("Main findings")
st.markdown(f"""
1. **Browsing behaviour predicts purchases better than chance, but only moderately.** Without `PageValues`, the random
   forest finds about half of the buyers (recall {rf.recall:.2f}) with ROC-AUC {rf.roc_auc:.2f}.
2. **Engagement matters most:** exit rate, time on product pages and number of product pages.
3. **Timing matters:** November raises the chance of buying (pre-Christmas shopping and sales); February lowers it.
4. **`PageValues` is the strongest single signal** but largely reflects that the visitor has already reached the
   checkout path, so we left it out on purpose.
""")

st.header("Were the results surprising?")
st.markdown("""
- **Our models are less accurate than "always say no".** Expected once you see the imbalance: the baseline's accuracy
  comes only from the 84.5% non-buyers.
- **New visitors buy more often than returning visitors** (25% vs 14%), against the common idea that loyal customers buy more.
- **Sessions close to a special day buy *less* often**, not more.
""")

st.header("How useful and reliable are the results?")
st.markdown(f"""
- **Useful as a ranking tool, not a certain yes/no answer.** Flagged sessions are about twice as likely to buy as an
  average session, which could help a shop decide where to offer help. But about 2 of 3 flags do not buy, so actions
  must be cheap and not annoying (e.g. a chat offer, not an aggressive pop-up).
- **Reliable within this dataset:** cross-validation and test scores agree, and variation between folds is small.
- **Not proven for other settings:** one shop, one year, no January or April.
- **Correlation, not causation:** long browsing is *associated* with buying; making visitors browse longer would not
  necessarily *cause* more purchases. That would need an experiment (A/B test).
""")

footer()
next_page("predict", "Try a Prediction")
