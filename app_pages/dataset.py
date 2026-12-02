import streamlit as st

from app_pages.common import NUMERIC_COLS, TARGET, footer, get_data, get_raw, next_page, takeaways

raw = get_raw()
df = get_data()
n, n_buy = len(df), int(df[TARGET].sum())

st.title("Dataset")
st.write("Where the data came from, what each column means, how large the sample is, its limitations, "
         "whether it contains private information, and how clean it is.")
takeaways([
    f"**{n:,} browsing sessions** from one online shop over one year; each session belongs to a different user.",
    "**17 features** (10 numeric, 7 categorical) and one target: `Revenue` (purchase yes/no).",
    f"Only **{n_buy:,} sessions ({n_buy / n:.1%}) end in a purchase**, so the data are imbalanced.",
    "**No missing values** and **no identifiable private information**. 125 duplicate rows are real short visits, so we keep them.",
])

t = st.tabs(["Overview", "Variables", "Sample size & limitations", "Privacy check", "Data quality", "View the data"])

with t[0]:
    st.subheader("Dataset overview")
    c = st.columns(3)
    c[0].metric("Sessions", f"{n:,}")
    c[1].metric("Purchases", f"{n_buy:,}", f"{n_buy / n:.1%} of sessions", delta_color="off", delta_arrow="off")
    c[2].metric("No purchase", f"{n - n_buy:,}", f"{1 - n_buy / n:.1%} of sessions", delta_color="off", delta_arrow="off")
    st.subheader("Dataset source")
    st.markdown("""
The **Online Shoppers Purchasing Intention Dataset** is publicly available on the UCI Machine Learning Repository under a
**CC BY 4.0** licence, which allows use with attribution.

- Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5F88Q
- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers'
  purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and
  Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
""")
    st.subheader("How the sessions were chosen")
    st.write("The dataset creators selected sessions so that **each session belongs to a different user** over a "
             "one-year period, to avoid bias towards one campaign, special day, user profile or period. The page "
             "metrics come from Google Analytics.")

with t[1]:
    st.subheader("Data dictionary")
    st.markdown("""
| Group | Columns | Meaning |
|---|---|---|
| Pages and time | `Administrative`, `Informational`, `ProductRelated` (+ `_Duration`, seconds) | pages of each type viewed in the session and total time on them |
| Google Analytics metrics | `BounceRates`, `ExitRates`, `PageValues` | average bounce rate, exit rate and "page value" of the pages visited |
| Calendar | `Month`, `Weekend`, `SpecialDay` | `SpecialDay` = closeness to a holiday such as Mother's Day (0 to 1) |
| Visitor & technology | `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType` | new / returning visitor; the last four are anonymised number codes |
| **Target** | `Revenue` | **True if the session ended in a purchase** |
""")
    st.caption("`OperatingSystems`, `Browser`, `Region` and `TrafficType` are stored as numbers but are codes "
               "(Browser 4 is not \"twice\" Browser 2), so we treat them as categories.")

with t[2]:
    st.subheader("Sample size")
    st.write(f"{n:,} sessions with 17 features is plenty for logistic regression and a random forest. However, only "
             f"**{n_buy:,} sessions are purchases**, so the test set (20%) contains only about 380 buyers and test "
             "scores carry some uncertainty. We therefore also report 5-fold cross-validation.")
    st.subheader("Limitations")
    st.markdown("""
- **One shop, one year.** Results may not hold for other shops, countries or years. The collection year is not stated
  (the dataset was published in 2018).
- **Missing and uneven months.** No data for January or April; May has 3,364 sessions but February only 184.
- **One session per user.** We cannot follow a customer across several visits.
- **Session summaries only.** Each row summarises the *whole* session; we do not know the order of pages, and values
  are only complete once the session ends.
- **Anonymised codes.** We cannot tell which browser, region or traffic source a code means.
- **No customer or product information** (age, price, basket, past purchases).
- **Class imbalance.** Only 15.5% of sessions are purchases.
""")

with t[3]:
    st.subheader("Does the dataset contain identifiable private information?")
    st.markdown("""
| Check | Result |
|---|---|
| Names, e-mail, user IDs, IP addresses | **None.** There is no ID column of any kind. |
| Exact time or location | **None.** Only `Month` and a weekend flag; `Region` is an anonymised code. |
| Device details | Only anonymised codes for operating system and browser. |
| Level of the data | Each row is a summary of one session, not a click-by-click log. |
| Linking sessions to people | Not possible: each session is a different user and there is no identifier. |
| Permission to use | Public on UCI under **CC BY 4.0**. |
""")
    st.success("**Conclusion:** the dataset does **not** contain identifiable private information, and we are "
               "permitted to analyse it.")
    st.caption("The UCI page does not describe how the data were anonymised; this conclusion is based on our own "
               "check of the columns. We do not link it with any other data.")

with t[4]:
    st.subheader("Data quality")
    c = st.columns(3)
    c[0].metric("Missing values", f"{int(raw.isna().sum().sum())}")
    c[1].metric("Duplicate rows", f"{int(raw.duplicated().sum())}")
    c[2].metric("Longest product browsing", f"{raw.ProductRelated_Duration.max() / 3600:.1f} hrs",
                help="Probably a browser tab left open. The median is about 10 minutes.")
    st.markdown("""
- **No missing values.**
- **Duplicates: we keep them.** All 125 are very short visits (1–2 product pages, 0 seconds, no purchase). With no user
  ID or timestamp, two different visitors who leave immediately produce the same row, so they are real visits.
- **Skewed values.** Time columns have a few huge values. We keep them because they are real, and use a
  `log(1 + x)` transform for logistic regression so they do not dominate.
""")
    st.dataframe(raw[NUMERIC_COLS].describe(percentiles=[.5, .99]).T[["min", "50%", "99%", "max"]]
                 .rename(columns={"50%": "median", "99%": "99th percentile"}).style.format("{:,.3f}"),
                 width="stretch")

with t[5]:
    st.subheader("Raw data")
    st.caption(f"All {n:,} sessions exactly as downloaded from UCI.")
    st.dataframe(raw, width="stretch", height=400)

footer()
next_page("explore", "Data Exploration")
