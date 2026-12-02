import streamlit as st

from app_pages.common import METRIC_LABELS, METRICS, footer, get_results, next_page, takeaways

R = get_results()

st.title("Methodology")
st.write("Which models we chose and why they suit our problem, how we prepared the data, and how we trained and "
         "checked the models.")
takeaways([
    "**Task:** binary classification (purchase / no purchase).",
    "**Models:** a majority-class baseline, **logistic regression** and a **random forest**.",
    "Both models use `class_weight=\"balanced\"` because buyers are rare (15.5%).",
    "Stratified **80/20 train/test split**, preprocessing inside pipelines, and **5-fold cross-validation** on the "
    "training set. The test set is used only once, at the end.",
])

t = st.tabs(["Our problem", "Model choice", "Workflow", "Cross-validation"])

with t[0]:
    st.subheader("Four properties of our problem guide the choice")
    st.markdown("""
1. **The target is yes/no** (purchase or not) → a **classification** method.
2. **We want to explain *which* behaviours are linked to buying**, not just predict → the model should be interpretable.
3. **The features are very skewed and probably interact.** For example, long browsing may only signal buying when the
   visitor is also not leaving quickly, or mainly in November.
4. **Buyers are rare (15.5%)** → the model must not simply predict "no purchase" for everyone.
""")

with t[1]:
    st.subheader("Why these models fit our problem")
    st.markdown("""
| Model | Why it fits *our* problem |
|---|---|
| **Majority baseline** (always "no purchase") | 84.5% of sessions do not buy, so this trivial rule is already 84.5% accurate. It is the minimum our models must beat at *finding buyers*. |
| **Logistic regression** | Gives the probability of a purchase (property 1). Each coefficient shows whether a behaviour **raises or lowers** the chance of buying (property 2). It assumes a straight-line effect on the log-odds, so we log-transform the skewed features first (property 3). |
| **Random forest** | Handles skewed values and interactions without scaling, by learning rules such as "exit rate below X *and* product time above Y" (property 3). Averaging 300 trees makes it much less likely to overfit than a single tree, and it reports which features it relies on (property 2). |
""")
    st.subheader("Handling the imbalance")
    st.write("Both models use `class_weight=\"balanced\"`: during training, a missed buyer counts about **5.5×** as "
             "much as a wrong guess on a non-buyer (property 4). For a shop, missing a likely buyer is usually the "
             "more costly mistake.")
    st.subheader("Settings")
    st.write("We keep the models simple. Logistic regression uses default regularisation (`C = 1`). The random "
             "forest uses 300 trees and `min_samples_leaf = 3`, so each rule must apply to at least 3 training "
             "sessions and the trees cannot memorise single sessions.")

with t[2]:
    st.subheader("Machine-learning workflow")
    st.markdown(f"""
1. **Load and check the data:** missing values, duplicates, skewed values.
2. **Explore** purchase rates and behaviour of buyers vs non-buyers.
3. **Drop `PageValues`** (target leakage) → 16 features.
4. **Stratified 80/20 split:** {len(R['X_train']):,} training and {len(R['X_test']):,} test sessions, both with a 15.5% purchase rate.
5. **Preprocessing inside a pipeline:** one-hot encode categories; for logistic regression also `log(1 + x)` and
   standardise numeric features. The pipeline is fitted on training data only, so nothing leaks from the test set.
6. **5-fold cross-validation** on the training set to compare the models.
7. **Train** each model on the full training set.
8. **Evaluate once** on the test set.
""")

with t[3]:
    st.subheader("5-fold cross-validation on the training set")
    st.write("The training data is split into 5 parts; each model is trained on 4 parts and tested on the 5th, five "
             "times. The mean shows how well a model performs, and the standard deviation (±) how *consistently*.")
    table = R["cv_mean"].copy()
    for m in METRICS:
        table[m] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(R["cv_mean"][m], R["cv_sd"][m])]
    st.dataframe(table.rename(columns=METRIC_LABELS), width="stretch")
    rf, lr = R["cv_mean"].loc["Random forest"], R["cv_mean"].loc["Logistic regression"]
    st.write(f"Both models find far more buyers than the baseline (which finds none). The random forest has the best "
             f"F1 ({rf.f1:.2f} vs {lr.f1:.2f}) and ROC-AUC ({rf.roc_auc:.2f} vs {lr.roc_auc:.2f}). The standard "
             "deviations are small, so results are stable across different parts of the data.")

footer()
next_page("evaluation", "Model Evaluation")
