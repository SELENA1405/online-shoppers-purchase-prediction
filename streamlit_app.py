"""Streamlit app: Predicting Online Purchases from Browsing Sessions.

Interactive companion to notebooks/02_full_analysis.ipynb (same data, models and results).
Run from the repo root:

    streamlit run streamlit_app.py
"""

import sklearn
import streamlit as st

st.set_page_config(page_title="Online Purchase Prediction", page_icon="🛒", layout="centered")

# scikit-learn < 1.9 builds a different random forest with class_weight="balanced", so the
# app would show numbers that do not match the notebook. Warn instead of failing silently.
if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) < (1, 9):
    st.warning(
        f"This app is running with scikit-learn {sklearn.__version__}. The results in the notebook were produced "
        "with scikit-learn 1.9, and older versions give a different random forest (far fewer sessions predicted "
        "as \"purchase\"), so numbers here will not match. Run the app from the project environment: "
        "`.venv/bin/streamlit run streamlit_app.py` (or `pip install -U \"scikit-learn>=1.9\"`).",
        icon=":material/warning:")

pages = [
    st.Page("app_pages/home.py", title="Home", default=True),
    st.Page("app_pages/dataset.py", title="Dataset", url_path="dataset"),
    st.Page("app_pages/exploration.py", title="Data Exploration", url_path="exploration"),
    st.Page("app_pages/pagevalues.py", title="PageValues & Leakage", url_path="pagevalues"),
    st.Page("app_pages/methodology.py", title="Methodology", url_path="methodology"),
    st.Page("app_pages/evaluation.py", title="Model Evaluation", url_path="evaluation"),
    st.Page("app_pages/drivers.py", title="Drivers & Interpretation", url_path="drivers"),
    st.Page("app_pages/predict.py", title="Try a Prediction", url_path="predict"),
    st.Page("app_pages/limitations.py", title="Limitations & Ethics", url_path="limitations"),
]
st.navigation(pages).run()
