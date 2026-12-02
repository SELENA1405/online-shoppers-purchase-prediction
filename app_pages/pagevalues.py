import pandas as pd
import streamlit as st

from app_pages.common import TARGET, footer, get_data, next_page, rate_bar, takeaways

df = get_data()
avg = df[TARGET].mean()
has_pv = df["PageValues"] > 0
share_buy = has_pv[df[TARGET] == 1].mean()
share_nobuy = has_pv[df[TARGET] == 0].mean()
rate_pv0 = df.loc[~has_pv, TARGET].mean()
rate_pv1 = df.loc[has_pv, TARGET].mean()

st.title("PageValues & Leakage")
st.write("A closer look at `PageValues`, the feature most strongly linked to purchases, and why we do **not** use it "
         "to train the models.")
takeaways([
    f"**{share_buy:.0%}** of buyers have `PageValues` above 0, but only **{share_nobuy:.0%}** of non-buyers.",
    f"When `PageValues` is above 0, **{rate_pv1:.0%}** of sessions buy; when it is 0, only **{rate_pv0:.1%}** do.",
    "A page only gets a value if it appeared **on the way to past purchases**, so the feature partly contains the answer.",
    "**Decision:** we keep `PageValues` as a feature analysis but **exclude it from model training** (target leakage).",
])

c = st.columns(4)
c[0].metric("Buyers with value > 0", f"{share_buy:.0%}")
c[1].metric("Non-buyers with value > 0", f"{share_nobuy:.0%}")
c[2].metric("Purchase rate if > 0", f"{rate_pv1:.0%}")
c[3].metric("Purchase rate if = 0", f"{rate_pv0:.1%}")

st.header("What is PageValues?")
st.write("`PageValues` comes from Google Analytics. It is the average value of the pages a visitor viewed, where a "
         "page only gets a value if it has appeared on the path to past purchases, for example cart and checkout "
         "pages. Most sessions (78%) have a value of 0.")

st.header("Purchase rate with and without a page value")
g = pd.DataFrame({
    "PageValues": ["= 0", "> 0"],
    "rate": [rate_pv0, rate_pv1],
    "sessions": [int((~has_pv).sum()), int(has_pv.sum())],
})
st.altair_chart(rate_bar(g, "PageValues", avg, "PageValues", height=260), width="stretch")
st.caption(f"The dashed line is the overall purchase rate ({avg:.1%}).")

st.header("Why this is target leakage")
st.markdown("""
- A high page value mostly means the visitor has **already reached** pages on the way to checkout. The feature
  partly **contains the answer** we want to predict.
- It is only complete **at the end of the session**, so it would not be available when a shop wants to act,
  that is, *before* the purchase decision.
- A model using it would look very accurate but would tell us little about predicting a purchase **in advance**.
""")
st.success("**Decision:** all models in this project are trained on the other 16 features. Our results show what "
           "can be predicted from **browsing behaviour**, not from the answer itself.")

footer()
next_page("method", "Methodology")
