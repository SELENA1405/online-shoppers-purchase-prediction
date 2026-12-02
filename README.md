# Predicting Online Purchases from Browsing Sessions

Course ML group project. We predict whether an e-commerce browsing session ends in a purchase, using logistic regression and a random forest compared against a majority-class baseline.

## Research question

Can we predict whether an online shopper will make a purchase, based on how they browse the website?

## Data

**Online Shoppers Purchasing Intention Dataset**, 12,330 sessions from one online retailer over a year; 17 features plus the target `Revenue` (15.5% positive).

> Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
>
> Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0

The CSV is included at `data/raw/online_shoppers_intention.csv` (unchanged from UCI) so the project runs without downloads. Please keep the attribution above if you redistribute it.

| Type | Columns |
|---|---|
| Numeric | Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay |
| Categorical | Month, VisitorType, Weekend, and the integer-coded OperatingSystems, Browser, Region, TrafficType |
| Target | Revenue (True/False) |

## Approach

Main notebook: `notebooks/02_full_analysis.ipynb`.

1. Understand the data: variables, sample size and limitations, privacy check (no identifiable information).
2. Data quality (missing values, duplicates, skewed values) and EDA.
3. `PageValues` is analysed but **excluded from the models** because of target leakage.
4. Stratified 80/20 train/test split (`random_state=42`); preprocessing in sklearn pipelines (one-hot encoding; log + scaling for logistic regression).
5. Models: majority-class baseline, logistic regression, random forest (both with `class_weight="balanced"`), with 5-fold stratified CV on the training set.
6. Evaluation on the test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves.
7. Interpretation: feature importance / coefficients, findings, limitations, ethics.

**Headline results (test set):** the random forest finds 54% of buyers with 31% precision (F1 0.40, ROC-AUC 0.76); logistic regression finds 74% of buyers with 26% precision (F1 0.39, ROC-AUC 0.74). The most important signals are exit rate and time on product pages.

## Project layout

```
.
├── data/
│   └── raw/online_shoppers_intention.csv   # original data, never edited
├── notebooks/
│   ├── 01_starter_analysis.ipynb           # original starter notebook
│   └── 02_full_analysis.ipynb              # main analysis notebook
├── reports/figures/                        # exported plots for the slides (recreated by the notebook)
├── src/
│   └── shoppers.py                         # same helpers as the notebook, for scripts
├── streamlit_app.py                        # Streamlit entry point (page navigation)
├── app_pages/                              # one file per app page + common.py (data, models, charts)
├── .streamlit/config.toml                  # app theme
├── .vscode/                                # editor settings + recommended extensions
├── requirements.txt
└── README.md
```

## How to run

### Option A: Google Colab
1. Open https://colab.research.google.com → **GitHub** tab → paste this repo's URL → open `notebooks/01_starter_analysis.ipynb`.
2. Run the data cell. If the repo isn't cloned, the notebook tries to download the CSV from UCI, and if that fails it asks you to upload `online_shoppers_intention.csv`.
   *Alternative:* in the first cell run `!git clone <repo-url>` and `%cd <repo-name>`, so the bundled CSV is found.
3. **Runtime → Run all.**

### Option B: Locally in VS Code
```bash
git clone <repo-url>
cd online-shoppers-purchase-prediction
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Then open the folder in VS Code (`code .`), install the recommended extensions when prompted, open the notebook, choose the `.venv` kernel (top right) and click **Run All**.

Quick check from the terminal (prints the results tables):
```bash
python -m src.shoppers
```

### Option C: Interactive Streamlit app
After installing the requirements (Option B), from the repo root:
```bash
streamlit run streamlit_app.py
```
It opens in the browser (use the *Local URL* it prints; 8501 by default). The first load trains the models (~20 s). The app is a multi-page companion to `02_full_analysis.ipynb` with the same models and results (no `PageValues`): Home (short answer, key findings), Dataset, Data Exploration, PageValues & Leakage, Methodology, Model Evaluation, Drivers & Interpretation, Try a Prediction, and Limitations & Ethics.

Tested with Python 3.13, pandas 3.1, scikit-learn 1.9. A full run takes about a minute on a laptop.

## Team workflow tips
- Clear notebook outputs before committing (**Clear All Outputs** in VS Code) to keep diffs small and avoid merge conflicts. Notebooks merge badly, so agree who edits which notebook, or copy to `02_<topic>_<name>.ipynb` for experiments.
- Never edit files in `data/raw/`; write any cleaned data to `data/processed/` (git-ignored, recreated by the notebook).

## Contributions
_TODO: who did what (required contribution statement)._

## AI use
_TODO: acknowledge AI assistance, e.g. "The initial project scaffold and starter notebook were generated with Claude (Anthropic) and reviewed, run and modified by the group."_
