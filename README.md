# Churn Prediction (Kaggle, 2026–27)

Predict whether each test user visits the **Cancellation Confirmation** page in the
**10 days after 2018-11-20**. Metric: **balanced accuracy** on 0/1 labels.

## Setup

```bash
pip install -r requirements.txt
```

> **macOS note**: the pip wheel of LightGBM loads Homebrew's `libomp` while XGBoost loads the one shipped
> with the Python environment. With two OpenMP runtimes in one process, fitting XGBoost after LightGBM can
> hang forever (0% CPU). With Anaconda, install LightGBM from conda-forge instead:
> `pip uninstall lightgbm && conda install -c conda-forge lightgbm`.

Download `train.parquet`, `test.parquet` and `example_submission.csv` from Kaggle into `data/`
(the data is git-ignored).

## How to run

Run the notebooks in order from the `notebooks/` folder (02b and 02c only when changing features; they expect the
previous version's table from 02):

| # | Notebook | Owner | Output |
|---|---|---|---|
| 01 | `01_eda.ipynb` | B | figures for the report → `figures/` |
| 02 | `02_build_dataset.ipynb` | A | `data/features_train.parquet`, `data/features_test.parquet` |
| 02b | `02b_feature_lab.ipynb` | A | batch 0 feature ablation (unused raw columns) → `config.FEATURE_GROUPS` |
| 02c | `02c_feature_lab_batch1.ipynb` | A | batch 1 feature ablation (ratio / trend / intent) → `config.FEATURE_GROUPS` |
| 02d | `02d_feature_lab_hazard.ipynb` | A | churn mechanism (which pages lead to Cancel) → hazard features |
| 02e | `02e_cutoff_density.ipynb` | A | training cutoffs every 5 days vs daily (CV + Kaggle) → `config.CUTOFFS` |
| 03 | `03_baseline.ipynb` | B | logistic regression with time CV → `results/logreg_cv.json` |
| 04 | `04_gbm.ipynb` | B | Optuna tuning of LightGBM / XGBoost, model comparison → `results/best_model.json` |
| 04b | `04b_new_models.ipynb` | B | Random Forest, Extra Trees, CatBoost, HistGradientBoosting, AdaBoost + ensembles (run on v4) |
| 05 | `05_submission.ipynb` | B | retrain LightGBM on all cutoffs → `submissions/submission_<version>_<model>.csv` |
| 05b | `05b_submission_rf.ipynb` | B | Random Forest submission from 04b |

To reproduce the submission: **02 → 04 → 05** (04 can be skipped if `results/best_model.json` already exists).

## Repository layout

```
data/          raw parquet + generated feature tables (not committed)
src/
  config.py      paths, cutoffs, CV folds, constants
  features.py    clean_events, make_labels, feature groups, build_features, build_dataset
  feature_lab.py ablation helpers for 02b / 02c
  models.py      model factory (logreg / lgbm / xgb), class imbalance handling
  cv.py          rolling time-based cross-validation shared by all models
  evaluation.py  threshold tuning for balanced accuracy
notebooks/     01–05, run in order
results/       CV scores, tuned parameters, chosen model (committed)
submissions/   generated CSVs (not committed)
```

## Method overview

1. **Cleaning**: test contains `Logged Out` / `Guest` events and Login/Register pages that never
   appear in train, so only `auth == "Logged In"` events are kept.
2. **Labels**: the train and test periods overlap (both 2018-10-01 → 2018-11-20), so we create our
   own cutoffs inside train. For each cutoff, eligible users are active before it and have not
   churned yet; `y = 1` if they churn within the next 10 days.
3. **Multiple cutoffs**: rows are stacked over one cutoff per day from 10-16 to 11-10 (26 cutoffs; every 5 days up to v4)
   to get more positive examples.
4. **Validation**: rolling time-based CV with 3 folds (validate on 10-31, 11-05, 11-10). A training cutoff is
   used only if its 10-day label window ends before the validation cutoff, to avoid label leakage.
5. **Features**: only events before the cutoff, mostly fixed-length windows and ratios so that
   features are comparable across cutoffs.
6. **Models**: logistic regression, LightGBM and XGBoost (tuned with Optuna on mean CV AUC), plus
   probability-averaging ensembles, compared in 04. LightGBM and the ensembles score within noise on CV; the submission
   uses **LightGBM alone** (higher on Kaggle, simpler, and the model explained with SHAP). Class weights: square root of
   n_stay / n_churn (`config.CLASS_WEIGHT`); probabilities are reported on the balanced scale so thresholds stay near 0.5.
7. **Threshold**: chosen on out-of-fold predictions to maximise balanced accuracy.

## Results

| Version | Model | CV AUC | CV balanced accuracy | Kaggle public |
|---|---|---|---|---|
| v0 | logistic regression (single split) | 0.705 | 0.659 | 0.624 |
| v1 | LightGBM (Optuna) | 0.721 ± 0.010 | 0.667 ± 0.010 | 0.641 |
| v1 | logreg + LightGBM + XGBoost (average) | 0.723 ± 0.010 | 0.668 ± 0.004 | 0.644 |
| v2 | logreg + LightGBM + XGBoost, + plan-dynamics features (02b) | 0.727 ± 0.010 | 0.670 ± 0.003 | 0.642 |
| v2 | LightGBM, + plan-dynamics features (02b) | 0.725 ± 0.010 | 0.671 ± 0.007 | 0.647 |
| v3 | LightGBM, + ratio features (02c), retuned | 0.732 ± 0.012 | 0.672 ± 0.007 | 0.650 |
| v4 | LightGBM, + churn-hazard features (02d), retuned | 0.754 ± 0.010 | 0.690 ± 0.005 | 0.669 |
| v6 | LightGBM, v4 features, **daily cutoffs** (02e) + √ class weights | 0.751 ± 0.009 | 0.688 ± 0.010 | 0.679 |

Other models (04b, v4 setup): HistGradientBoosting tuned for balanced accuracy 0.673, LightGBM + logistic regression
weighted 0.672, Random Forest 0.666, Extra Trees 0.662, CatBoost 0.660 (Kaggle public) — none above LightGBM v6.

Full comparison: `results/model_comparison.csv` (older versions archived in `results/v1/` … `results/v6/`). Feature ablations: `results/feature_ablation_batch0.csv`,
`results/feature_ablation_batch1.csv`.

**Current pipeline: v6 LightGBM** (`submission_v6_lgbm.csv`, Kaggle 0.679); the code in this repository reproduces it byte for byte.
The CV of v6 is not higher than v4 — the daily grid helps on the test set only (see 02e §5).

## Feature table contract

One row per `(userId, cutoff)`:

| column | meaning |
|---|---|
| `userId` | user id (string) |
| `cutoff` | cutoff timestamp |
| `y` | 1 = churn in next 10 days, 0 = not; NaN for test |
| `...` | features |

## Team

- **A** — data cleaning, labels, feature engineering
- **B** — EDA, validation, models, threshold, submission

## Use of AI

AI assistants (Claude) were used to help design the pipeline and write code. All methods were
reviewed and are understood by both team members. Details are in the report and slides.
