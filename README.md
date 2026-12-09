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

Run the notebooks in order from the `notebooks/` folder (02b–02f only when changing features or cutoffs; they document
how the features and the cutoff grid were chosen):

| # | Notebook | Owner | What it does | Output |
|---|---|---|---|---|
| 01 | `01_eda.ipynb` | B | exploratory analysis | `figures/01_*` |
| 02 | `02_build_dataset.ipynb` | A | labels + 49 features on 26 daily cutoffs | `data/features_train.parquet`, `data/features_test.parquet` |
| 02b | `02b_features_batch0.ipynb` | A | feature batch 0 (unused raw columns): only the plan group kept → v2 | `results/02b_features_batch0/` |
| 02c | `02c_features_batch1.ipynb` | A | feature batch 1 (ratio / trend / intent): only ratios kept → v3 | `results/02c_features_batch1/` |
| 02d | `02d_features_hazard.ipynb` | A | churn mechanism (which pages lead to Cancel) → hazard features, v4 | `results/02d_features_hazard/` |
| 02e | `02e_cutoffs.ipynb` | A | training cutoffs every 5 days vs daily (CV + Kaggle) → daily, v6 | `results/02e_cutoffs/` |
| 02f | `02f_features_shrink.ipynb` | A | hazard rates shrunk towards the mean (kept) and return-visit features (not kept) → v8 | `results/02f_features_shrink/` |
| 03 | `03_models.ipynb` | B | 8 models × 2 cutoff grids, tuning steps, ensembles, class weights, re-tuning, seeds, comparison, SHAP | `results/03_models/`, `figures/03_*` |
| 04 | `04_submission.ipynb` | B | retrain the chosen model on all cutoffs | `submissions/submission_<grid>_<class weights>_<model>[_<features>][_<n>seeds].csv` |

To reproduce the final submission: **02 → 03 → 04** (03 can be skipped: its results are committed in `results/03_models/`).

## Repository layout

```
data/          raw parquet + generated feature tables (not committed)
src/
  config.py      paths, cutoff grids (5-day / daily), feature sets (v4 / v8), class weights, final model, CV folds
  features.py    clean_events, make_labels, feature groups, build_dataset, load_train(grid) / load_test, feature_columns(set)
  feature_lab.py ablation helpers for 02b–02f
  models.py      model factory (8 models), class weights and random seed (arguments of fit_model), tuned parameters
  cv.py          rolling time-based cross-validation shared by all models
  evaluation.py  threshold tuning for balanced accuracy
notebooks/     01–04, run in order
results/       one folder per notebook (CV scores, chosen features, tuned parameters, model comparison);
               archive/v1 … v6 = model results of earlier versions (used in the Results table below)
figures/       figures for the report, prefixed with the notebook number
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
   features are comparable across cutoffs. The key ones follow the churn mechanism found in 02d: `Cancel` is only
   reached from four pages, each with a fixed probability per plan, so a user's risk is their rate of visits to these
   pages weighted by those probabilities (hazard). In 02f the rates are shrunk towards the population mean, because
   short histories give extreme estimates.
6. **Models** (03): logistic regression, LightGBM, XGBoost, Random Forest, Extra Trees, CatBoost and
   HistGradientBoosting (AdaBoost tried, too slow to tune), each tuned with Optuna on the 5-day grid and compared on
   both cutoff grids with **balanced class weights** for every model. Ensembles: all subsets with equal weights, and
   Optuna-tuned weights. LightGBM is the best single model; ensembles look slightly better on CV but scored lower on
   Kaggle.
7. **Class weights** (03 §6): for the final LightGBM only, the weight of a churner is reduced from n_stay / n_churn
   (~20×) to its square root (~4.5×); probabilities are converted back to the balanced scale so thresholds stay near
   0.5. Same CV, +0.007 on Kaggle.
8. **Final model** (03 §6.2–6.3): LightGBM re-tuned on the daily grid with balanced accuracy as the Optuna objective,
   with the 5 shrunk hazard rates (49 features), probabilities averaged over 5 random seeds. Second final submission
   (hedge, 03 §6.4): the same model blended with logistic regression (0.6 / 0.4).
9. **Threshold**: chosen on out-of-fold predictions to maximise balanced accuracy.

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
| v7 | v6, LightGBM **re-tuned for balanced accuracy** on the daily grid (03 §6.2) | 0.750 ± 0.008 | 0.692 ± 0.009 | 0.686 |
| v7 | same, averaged over 5 seeds (03 §6.3) | 0.751 ± 0.008 | 0.690 ± 0.010 | 0.682 |
| **v8** | v7 (5 seeds) + **shrunk hazard rates** (02f), 49 features | **0.758 ± 0.008** | **0.695 ± 0.010** | **0.692** |
| **v8 hedge** | v8 blended with logistic regression, 0.6 / 0.4 (03 §6.4) | 0.761 ± 0.007 | 0.698 ± 0.008 | 0.691 |

Model comparison (03): same 44 features, **balanced class weights** for every model; full table in
`results/03_models/model_comparison.csv`. A Kaggle score is shown only if the uploaded file is exactly what this
table produces (same threshold); other uploads are listed in `results/03_models/kaggle_scores.csv`.

| Model | CV BA 5-day | CV BA daily | Kaggle 5-day | Kaggle daily |
|---|---|---|---|---|
| **LightGBM** | **0.690** | **0.688** | 0.669 | 0.673 |
| XGBoost | 0.686 | 0.685 | – | – |
| HistGradientBoosting (tuned for AUC) | 0.683 | 0.687 | – | 0.674 |
| HistGradientBoosting (tuned for balanced accuracy) | 0.684 | 0.681 | 0.673 | 0.667 |
| CatBoost | 0.683 | 0.682 | 0.660 | – |
| Random Forest | 0.681 | 0.684 | – | – |
| Extra Trees | 0.679 | 0.681 | 0.662 | – |
| Logistic regression | 0.682 | 0.680 | – | – |
| best ensemble: LightGBM 0.82 + logistic regression 0.18 | 0.692 | 0.691 | 0.671 | – |

Ensembles look slightly better on CV but not on Kaggle (best CV entry 0.671; 5 models with Optuna weights, first run of
03, 0.667).

Class weights of LightGBM (03 §6), CV BA / Kaggle:

| | balanced | √ |
|---|---|---|
| 5-day cutoffs | 0.690 / 0.669 (v4) | 0.688 / 0.673 |
| daily cutoffs | 0.688 / 0.673 | 0.688 / **0.679** (v6, final) |

The CV of v6 is not higher than v4 — daily cutoffs and √ weights help on the test set only (see 02e §5).

**Final pipeline (v8): LightGBM re-tuned for balanced accuracy, daily cutoffs, √ class weights, 49 features, 5 seeds**
(Kaggle 0.692). `04_submission` reproduces the uploaded v8 file byte for byte; with `MODEL = "lgbm"`, `FEATURES = "v4"`,
`SEEDS = 1` it reproduces `submission_v6_lgbm.csv` (and `submission_v4_lgbm.csv` with `GRID = "5day"`,
`CLASS_WEIGHT = "balanced"`). The single-seed v7 scored higher on Kaggle than its 5-seed average (0.686 vs 0.682),
but on CV that seed was the luckiest of five (03 §6.3), so the final model averages seeds. The shrunk hazard rates are
the only change after v4 that improved both the CV and Kaggle.

**The two final submissions: v8 and the v8 hedge** (`04_submission` with `MODEL = config.HEDGE_MODEL` reproduces the
hedge file byte for byte). Other uploads score as high on the public leaderboard (HistGradientBoosting-BA with the v8
features: 0.692), but they are again shallow boosted trees on the same features and agree with v8 on 93% of the test
users. The hedge adds a linear model; it has the best CV (0.698), and its public score (0.691) is within the
leaderboard noise of v8.

Feature ablations: `results/02b_features_batch0/`, `results/02c_features_batch1/`, `results/02d_features_hazard/`,
`results/02f_features_shrink/`.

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
