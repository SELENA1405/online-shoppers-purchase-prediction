# Predicting Online Purchases from Browsing Sessions

Course ML group project. We predict whether an e-commerce browsing session ends in a purchase, compare simple and ensemble models against a baseline, and test how much the results depend on a potentially leaky feature (`PageValues`).

## Research question

Can session-level browsing behaviour predict whether a visitor makes a purchase (`Revenue`), and how much of the predictive performance comes from `PageValues`?

## Data

**Online Shoppers Purchasing Intention Dataset**, 12,330 sessions from one online retailer over a year; 17 features plus the target `Revenue` (15.5% positive).

> Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
>
> Dataset: UCI Machine Learning Repository, https://doi.org/10.24432/C5F88Q. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The CSV is included at `data/raw/online_shoppers_intention.csv` (unchanged from UCI) so the project runs without downloads. Please keep the attribution above if you redistribute it.

| Type | Columns |
|---|---|
| Numeric | Administrative, Administrative_Duration, Informational, Informational_Duration, ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay |
| Categorical | Month, VisitorType, Weekend, and the integer-coded OperatingSystems, Browser, Region, TrafficType |
| Target | Revenue (True/False) |

## Approach

1. EDA: class balance, purchase rate by category, numeric distributions.
2. Stratified 80/20 train/test split (`random_state=42`).
3. sklearn pipelines: one-hot encoding for categoricals, scaling for logistic regression.
4. Models: majority-class baseline, logistic regression, random forest (both with `class_weight="balanced"`).
5. Metrics suited to imbalance: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix; 5-fold stratified CV on the training set plus held-out test scores.
6. Ablation: the same models without `PageValues`.
7. (`02_full_analysis.ipynb`) Hyperparameter tuning with `GridSearchCV`, a decision tree, decision-threshold choice from out-of-fold predictions, permutation importance, lift/gains and intent segments, predictions for new sessions, a time-based (Feb–Oct → Nov–Dec) robustness check, and a subgroup check by visitor type.

**Headline results (test set):** the random forest reaches PR-AUC 0.74 / ROC-AUC 0.93 with all features (chance PR-AUC = 0.155), but only 0.36 / 0.76 without `PageValues`. The top 10% of scored sessions contain 50% of buyers.

## Project layout

```
.
├── data/
│   └── raw/online_shoppers_intention.csv   # original data, never edited
├── notebooks/
│   ├── 01_starter_analysis.ipynb           # original starter notebook
│   └── 02_full_analysis.ipynb              # complete analysis: tuning, threshold, importance, predictions, interpretation
├── reports/
│   ├── figures/                            # exported plots for the slides (01_…13_*.png)
│   └── test_predictions.csv                # per-session test-set purchase probabilities
├── src/
│   └── shoppers.py                         # same helpers as the notebook, for scripts
├── streamlit_app.py                        # interactive app (explore, evaluate, predict)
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
It opens in the browser (http://localhost:8501). The first load trains the models (~15–30 s). Tabs: overview, data exploration, model performance with an adjustable decision threshold, permutation importance, a form to predict a single session, CSV batch predictions with download, and limitations/ethics. The sidebar switches between the all-features and the without-`PageValues` model. The app uses the hyperparameters tuned in `02_full_analysis.ipynb`.

Tested with Python 3.13, pandas 3.1, scikit-learn 1.9. A full run takes about a minute on a laptop.

## Team workflow tips
- Clear notebook outputs before committing (**Clear All Outputs** in VS Code) to keep diffs small and avoid merge conflicts. Notebooks merge badly, so agree who edits which notebook, or copy to `02_<topic>_<name>.ipynb` for experiments.
- Never edit files in `data/raw/`; write any cleaned data to `data/processed/` (git-ignored, recreated by the notebook).

## Contributions
_TODO: who did what (required contribution statement)._

## AI use
_TODO: acknowledge AI assistance, e.g. "The initial project scaffold and starter notebook were generated with Claude (Anthropic) and reviewed, run and modified by the group."_
