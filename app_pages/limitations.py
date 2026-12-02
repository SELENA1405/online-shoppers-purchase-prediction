import streamlit as st

from app_pages.common import footer, next_page, takeaways

st.title("Limitations & Ethics")
st.write("What the data and methods cannot tell us, how predictions like these should and should not be used, and "
         "what we learned.")
takeaways([
    "The data come from **one shop in one year**, so results may not transfer elsewhere.",
    "Features summarise the **whole session**; real-time prediction during a visit would be weaker.",
    "Use predictions to **offer help, not to change prices**, and only with visitors' consent to tracking.",
    "The model should **support** decisions, not make them automatically.",
])

t = st.tabs(["Data", "Methods", "Ethics & fairness", "What we learned"])
with t[0]:
    st.subheader("Limitations of the data")
    st.markdown("""
- **One shop, one year**, collection year not stated; results may not hold for other shops, countries or years.
- **No January or April data**, and very uneven months (February 184 sessions, May 3,364).
- **One session per user**: we cannot follow customers across visits.
- **Session summaries only**: no page order, and values are only complete at the end of the session.
- **Anonymised codes** for browser, region, OS and traffic type cannot be interpreted.
- **No customer or product information** (age, price, basket, past purchases).
- **Imbalance**: only 15.5% purchases, about 380 buyers in the test set.
""")
with t[1]:
    st.subheader("Limitations of the methods")
    st.markdown("""
- **Real-time use:** a real system would predict *during* the visit with less information, so performance would likely be lower.
- **Logistic regression** assumes a straight-line effect of each feature on the log-odds, which is too simple for our
  skewed, interacting features.
- **Random forest** is harder to explain than a single equation, and its importances are shared between correlated
  features, so they show *usefulness*, not *cause*.
- **Fixed cut-off of 0.5** and simple model settings without systematic tuning; other choices would change the balance
  between precision and recall.
- **Correlation, not causation:** proving that an action raises sales would need an A/B test.
""")
with t[2]:
    st.subheader("Ethical, fairness and privacy concerns")
    st.markdown("""
- **Privacy:** the dataset has no identifiable information, but a real system would track visitor behaviour. It would
  need clear consent (cookie consent, data-protection laws such as GDPR or PDPA) and should store as little data as possible.
- **Fairness:** region, browser and operating system could indirectly reflect location or income (e.g. expensive
  devices). If predictions were used to show **different prices or discounts**, some groups could be treated unfairly.
  We recommend using predictions only to offer *help*.
- **Manipulation:** targeting people exactly when they are most likely to buy could push impulse purchases; pressure
  tactics such as fake urgency should be avoided.
- **Over-trust:** a model that is wrong in about 2 out of 3 "purchase" predictions should support decisions, not make
  them automatically.
""")
with t[3]:
    st.subheader("What we learned")
    st.markdown("""
1. With imbalanced data, **accuracy is misleading**; precision, recall, F1 and ROC-AUC tell the real story.
2. A feature that predicts "too well" (`PageValues`) must be checked for **target leakage** before it is used.
3. A correct workflow (train/test split, preprocessing inside pipelines, cross-validation on training data only) makes
   test results trustworthy.
4. A more flexible model (random forest) worked better than a linear model for these skewed, interacting features,
   while logistic regression was still useful for understanding the *direction* of effects.
""")

st.divider()
st.subheader("References")
st.markdown("""
- Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5F88Q (CC BY 4.0)
- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing
  intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31,
  6893–6908. https://doi.org/10.1007/s00521-018-3523-0
""")
st.caption("Full analysis: `notebooks/02_full_analysis.ipynb`. AI use: _TODO, add the group's AI-use acknowledgement._")

footer()
next_page("home", "Back to Home")
