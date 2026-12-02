import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import (
    BLUE, GREY, MODEL_NUMERIC, MONTH_ORDER, TARGET, footer, get_data, next_page, rate_bar, takeaways,
)

df = get_data()
avg = df[TARGET].mean()

st.title("Data Exploration")
st.write("How often sessions end in a purchase, which months and visitors buy more often, and how buyers browse "
         "differently from non-buyers.")
takeaways([
    f"Only **{avg:.1%}** of sessions end in a purchase, so a model that always says \"no\" is already "
    f"{1 - avg:.1%} accurate.",
    "**November** converts best (25%) and **February** worst (1.6%); January and April are missing.",
    "**New visitors** buy more often (25%) than returning visitors (14%).",
    "Buyers view **more product pages**, **stay longer**, and have **lower exit and bounce rates**.",
])

st.header("Purchases vs no purchases")
counts = df[TARGET].map({0: "No purchase", 1: "Purchase"}).value_counts().rename_axis("Outcome").reset_index(name="Sessions")
counts["Share"] = counts["Sessions"] / counts["Sessions"].sum()
bar = alt.Chart(counts).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=90).encode(
    x=alt.X("Outcome:N", sort=["No purchase", "Purchase"], axis=alt.Axis(labelAngle=0), title=None),
    y=alt.Y("Sessions:Q"),
    color=alt.Color("Outcome:N", scale=alt.Scale(domain=["No purchase", "Purchase"], range=[GREY, BLUE]), legend=None),
    tooltip=["Outcome", alt.Tooltip("Sessions:Q", format=","), alt.Tooltip("Share:Q", format=".1%")])
labels = bar.mark_text(dy=-8, color="#1a202c").encode(text=alt.Text("Sessions:Q", format=","))
st.altair_chart((bar + labels).properties(height=280), width="stretch")
st.caption("The data are imbalanced. This is why we use precision, recall, F1 and ROC-AUC, not accuracy alone.")

st.header("Purchase rate by group")
st.caption("Share of sessions in each group that end in a purchase. The dashed line is the overall rate "
           f"({avg:.1%}). Hover a bar to see how many sessions it is based on; small groups are less reliable.")
t = st.tabs(["Month", "Visitor type", "Weekend", "Special day"])
for tab, col in zip(t, ["Month", "VisitorType", "Weekend", "SpecialDay"]):
    with tab:
        g = df.groupby(col)[TARGET].agg(rate="mean", sessions="size").reset_index()
        g[col] = g[col].astype(str)
        if col == "Weekend":
            g[col] = g[col].map({"0": "Weekday", "1": "Weekend"})
        if col == "VisitorType":
            g[col] = g[col].str.replace("_", " ")
        st.altair_chart(rate_bar(g, col, avg, col, sort=MONTH_ORDER if col == "Month" else None), width="stretch")
        if col == "Month":
            st.caption("No data for January and April. February has only 184 sessions; May has 3,364.")
        if col == "SpecialDay":
            st.caption("SpecialDay = closeness to a holiday (1 = the day itself). Surprisingly, sessions close to a "
                       "special day buy *less* often.")

st.header("Buyers vs non-buyers")
st.caption("Box plots: the line in each box is the median, the box covers the middle 50% of sessions, and the "
           "whiskers show the range. Values are shown as log(1 + value) because they are very skewed.")
feature = st.selectbox("Feature", MODEL_NUMERIC, index=MODEL_NUMERIC.index("ProductRelated_Duration"))
d = pd.DataFrame({"value": np.log1p(df[feature]), "Outcome": df[TARGET].map({0: "No purchase", 1: "Purchase"})})
box = alt.Chart(d).mark_boxplot(extent="min-max", size=70).encode(
    x=alt.X("Outcome:N", axis=alt.Axis(labelAngle=0), title=None),
    y=alt.Y("value:Q", title=f"log(1 + {feature})"),
    color=alt.Color("Outcome:N", scale=alt.Scale(domain=["No purchase", "Purchase"], range=[GREY, BLUE]), legend=None),
).properties(height=320)
st.altair_chart(box, width="stretch")
med = df.groupby(TARGET)[feature].median()
c = st.columns(2)
fmt = "{:.3f}" if feature in ("BounceRates", "ExitRates", "SpecialDay") else "{:,.0f}"
unit = " s" if feature.endswith("_Duration") else (" pages" if feature in ("Administrative", "Informational", "ProductRelated") else "")
c[0].metric("Median, no purchase", fmt.format(med[0]) + unit)
c[1].metric("Median, purchase", fmt.format(med[1]) + unit)
st.caption("`PageValues` is analysed separately on the next page, because we do not use it in the models.")

footer()
next_page("pagevalues", "PageValues & Leakage")
