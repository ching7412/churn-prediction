# Churn Prediction

**A Temporal Machine Learning Pipeline for User Churn Prediction**

A machine learning project developed for a Kaggle competition (2026–2027), focused on predicting whether a user will visit the Cancellation Confirmation page within the next 10 days.

The project explores temporal feature engineering, behavioral churn signals, class imbalance, and model selection under time-dependent validation.

## Overview

| Item | Description |
|---|---|
| Task | Binary classification |
| Target | Whether a user churns within the next 10 days |
| Prediction unit | User × observation cutoff |
| Evaluation metric | Balanced Accuracy |
| Best public score | **0.69209** |
| Final model | LightGBM, averaged over 5 random seeds |
| Feature set | 49 features |
| Validation | Rolling temporal cross-validation |

The final model averages LightGBM predictions across five random seeds and achieved a public leaderboard Balanced Accuracy of **0.69209**. A second final submission blends the same model with logistic regression (0.6 / 0.4) and scored 0.691.

## Project Highlights

- **Temporal validation:** Built a rolling temporal validation framework that prevents training label windows from extending into validation cutoffs.
- **Behavioral feature engineering:** Developed churn-hazard features based on users' navigation patterns and page-level transition probabilities.
- **Shrinkage estimation:** Applied shrinkage to hazard estimates to reduce instability caused by users with limited interaction histories.
- **Class imbalance:** Experimented with different positive-class weighting strategies and found that square-root weighting matched balanced weighting on CV and scored higher on the public leaderboard.
- **Model experimentation:** Compared linear models, tree-based models, gradient boosting, and ensembles.
- **Reproducibility:** Verified that the final pipeline reproduces both submitted prediction files byte for byte.

## Results

### Experiment Progression

The following table summarizes the main experiments and their performance.

| Version | Main Change | CV AUC | CV Balanced Accuracy | Public LB |
|---|---|---:|---:|---:|
| v0 | Logistic Regression baseline | 0.705 | 0.659 | 0.624 |
| v1 | LightGBM with Optuna tuning | 0.721 ± 0.010 | 0.667 ± 0.010 | 0.641 |
| v1 | LR + LightGBM + XGBoost | 0.723 ± 0.010 | 0.668 ± 0.004 | 0.644 |
| v2 | LR + LightGBM + XGBoost, + plan-dynamics features | 0.727 ± 0.010 | 0.670 ± 0.003 | 0.642 |
| v2 | LightGBM with plan features | 0.725 ± 0.010 | 0.671 ± 0.007 | 0.647 |
| v3 | Behavioral ratio features | 0.732 ± 0.012 | 0.672 ± 0.007 | 0.650 |
| v4 | Churn-hazard features | 0.754 ± 0.010 | 0.690 ± 0.005 | 0.669 |
| v6 | Daily cutoffs + square-root class weights | 0.751 ± 0.009 | 0.688 ± 0.010 | 0.679 |
| v7 | Balanced Accuracy-oriented tuning | 0.750 ± 0.008 | 0.692 ± 0.009 | 0.686 |
| v7 | Same, averaged over five seeds | 0.751 ± 0.008 | 0.690 ± 0.010 | 0.682 |
| v8 | Five seeds + shrunk hazard features | 0.758 ± 0.008 | 0.695 ± 0.010 | **0.692** |
| v8 Hedge | LightGBM + Logistic Regression | 0.761 ± 0.007 | 0.698 ± 0.008 | 0.691 |

*Note: Cross-validation scores are reported from the original validation procedure. They may be optimistic because threshold selection, hyperparameter tuning, and ensemble weighting use the same validation folds. See Validation Limitations below.*

### Model Comparison

Seven model families were tuned with Optuna and compared on the same 44 features (v4), with balanced class weights for every model, on both cutoff grids (every 5 days and daily). AdaBoost was also tried but was too slow to tune. The full table is in `results/03_models/model_comparison.csv`.

| Model | CV BA 5-day | CV BA daily | Public LB 5-day | Public LB daily |
|---|---:|---:|---:|---:|
| **LightGBM** | **0.690** | **0.688** | 0.669 | 0.673 |
| XGBoost | 0.686 | 0.685 | – | – |
| HistGradientBoosting (tuned for AUC) | 0.683 | 0.687 | – | 0.674 |
| HistGradientBoosting (tuned for BA) | 0.684 | 0.681 | 0.673 | 0.667 |
| CatBoost | 0.683 | 0.682 | 0.660 | – |
| Random Forest | 0.681 | 0.684 | – | – |
| Extra Trees | 0.679 | 0.681 | 0.662 | – |
| Logistic Regression | 0.682 | 0.680 | – | – |
| Best ensemble: LightGBM 0.82 + LR 0.18 | 0.692 | 0.691 | 0.671 | – |

A public score is shown only if the uploaded file is exactly what this table produces (same threshold); other uploads are listed in `results/03_models/kaggle_scores.csv`.

LightGBM provided the strongest individual-model performance. Although ensembles achieved slightly higher cross-validation scores, their public leaderboard performance was not consistently better. This highlighted the importance of evaluating model complexity and ensemble gains against generalization performance.

## Methodology

### 1. Dataset Construction

The original event logs were transformed into a user-level temporal dataset.

Two properties of the data shaped this step:

- **Only logged-in events (`auth == "Logged In"`) are kept.** The test data contains `Logged Out` / `Guest` events and Login/Register pages that never appear in the training data.
- **Labels are built from cutoffs inside the training period.** The training and test periods overlap (both run from 2018-10-01 to 2018-11-20), so the training labels cannot come from a period after the training data. Instead, several observation cutoffs are placed inside the training period, and the test prediction targets the 10 days after 2018-11-20.

For each observation cutoff:

- Only users who were active before the cutoff and had not yet churned were included.
- Behavioral features were calculated using events observed strictly before the cutoff.
- The target was defined as whether the user visited the Cancellation Confirmation page within the following 10 days.

Formally:

- Feature window: `event_time < cutoff`
- Label window: `[cutoff, cutoff + 10 days)`
- Target: `1` if a cancellation event occurred during the label window, otherwise `0`.

The final dataset contains 26 daily observation cutoffs, from October 16 to November 10.

### 2. Temporal Cross-Validation

A rolling temporal validation strategy was implemented to reflect the time-dependent nature of user behavior.

The validation cutoffs were:

- October 31
- November 5
- November 10

For each validation cutoff, training samples were restricted to those satisfying:

`training_cutoff + 10 days <= validation_cutoff`

This ensures that all training labels are fully observed before the validation period begins.

Unlike random splitting, this approach better reflects the chronological prediction setting and avoids overlap between training label windows and validation cutoffs.

### 3. Behavioral Churn-Hazard Features

A major improvement came from incorporating behavioral signals related to cancellation.

The event log shows that the Cancellation Confirmation page is only ever reached from four pages, and that the probability of moving from each of these pages to Cancel is roughly fixed per subscription plan (free / paid). These probabilities are stored as `CANCEL_PROB` in `src/features.py`.

A user's churn hazard is therefore their rate of visits to these four pages, each visit weighted by its cancellation probability. Rather than relying only on raw page counts, the features capture how often users reach a point from which cancellation is possible.

To reduce noisy estimates from users with limited interaction histories, shrinkage was applied to the hazard estimates.

The final feature set contains 49 features, including five shrunk hazard features:

- `hz_shrunk_day_k7`
- `hz_shrunk_day_k21`
- `hz_per_event_k200`
- `hz_per_event_k1000`
- `hz_per_event_now_k500`

These features helped improve the model's ability to distinguish users with different levels of cancellation intent.

### 4. Class Imbalance

The dataset contains substantially more non-churning users than churning users.

Several positive-class weighting strategies were evaluated.

Conventional balanced weighting assigns a positive-class weight approximately equal to:

`n_stay / n_churn`

A less aggressive square-root transformation was also tested:

`sqrt(n_stay / n_churn)`

This reduced the positive-class weight from approximately 20 to 4.5.

The predicted probabilities are then converted back to the balanced-weight scale. A model trained with churner weight `w` sees churners at odds `(n_churn · w) / n_stay`, so its predicted odds are multiplied by `n_stay / (n_churn · w)`:

`odds = p / (1 − p) × n_stay / (n_churn · w)`, `p_balanced = odds / (1 + odds)`

This keeps the decision threshold near 0.5 and puts every model on the same scale, so their probabilities can be averaged in ensembles (`_to_balanced_scale` in `src/models.py`).

On the daily cutoff grid, this kept the CV Balanced Accuracy unchanged (0.688) and improved the public leaderboard Balanced Accuracy from **0.673 to 0.679**.

### 5. Model Optimization and Ensembling

Optuna was used for hyperparameter optimization.

Experiments included:

- Five-day and daily cutoff grids.
- Different class-weighting strategies.
- Balanced Accuracy-oriented tuning.
- Single-model and ensemble comparisons.
- Multiple random seeds.

The final LightGBM pipeline uses:

- 49 features.
- Daily observation cutoffs.
- Square-root class weighting.
- Five random seeds.
- Averaged predictions across seeds.

The single-seed v7 model scored higher on the public leaderboard than its five-seed average (0.686 vs 0.682). On CV, however, that seed was the luckiest of five, so the final model averages seeds rather than relying on one fortunate run.

Among the post-v4 feature engineering experiments, adding shrunk hazard features was the only change that improved both cross-validation and public leaderboard performance.

A logistic regression hedge was also evaluated. It combines LightGBM and logistic regression predictions with a 0.6 / 0.4 weighting scheme.

Although the hedge achieved a higher cross-validation Balanced Accuracy, the standalone LightGBM model performed slightly better on the public leaderboard.

## Validation Limitations

The validation design has several known sources of optimism.

**Global cancellation probabilities**

`CANCEL_PROB` was estimated using the full training dataset, including cancellation events within validation periods. An additional experiment estimated these probabilities using only data available before October 31 and produced the same results.

Therefore, individual-level behavioral features respect their observation cutoffs, but this global statistic is not fully isolated within each validation fold. A fold-specific estimation procedure would provide a stricter validation design.

**Threshold selection**

The original threshold was selected using the combined out-of-fold predictions and evaluated on those same predictions. This introduces selection bias.

Hyperparameter tuning and ensemble weighting also used the same validation folds, so the reported CV scores should be interpreted as potentially optimistic.

**Repeated users across validation folds**

Most validation users also appear in the training data at earlier observation cutoffs.

The model does not use `userId` as a predictive feature and instead relies on behavioral features.

However, the validation folds contain largely overlapping users. Consequently, the reported fold-level standard deviation may underestimate the true uncertainty because the folds are not independent.

## Reproducibility

The final submission pipeline is implemented in `notebooks/04_submission.ipynb`.

The generated v8 and hedge submission files were verified against the corresponding Kaggle submissions and matched byte for byte.

The following configurations reproduce earlier experiments:

| Configuration | Reproduces |
|---|---|
| Default configuration | v8 LightGBM submission |
| `MODEL = config.HEDGE_MODEL` | Hedge submission |
| `MODEL="lgbm"`, `FEATURES="v4"`, `SEEDS=1` | v6 |
| v6 settings + `GRID="5day"`, `CLASS_WEIGHT="balanced"` | v4 |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/ching7412/churn-prediction.git
cd churn-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

The committed results and both final submissions were produced with **Python 3.14**, LightGBM 4.7.0 and scikit-learn 1.9.0; `requirements.txt` pins the exact version of every package. Other versions run, but Random Forest and HistGradientBoosting scores can differ by up to 0.002.

### 3. Prepare the Data

Download the competition data files and place them in the `data/` directory:

```text
data/
├── train.parquet
├── test.parquet
└── example_submission.csv
```

The raw competition data is not included in this repository.

### 4. Run the Notebooks

Run the notebooks in the `notebooks/` folder in order. 02b–02f are only needed when changing features or cutoffs; they document how the features and the cutoff grid were chosen.

| # | Notebook | What it does | Output |
|---|---|---|---|
| 01 | `01_eda.ipynb` | Exploratory data analysis | `figures/01_*` |
| 02 | `02_build_dataset.ipynb` | Labels + 49 features on 26 daily cutoffs | `data/features_train.parquet`, `data/features_test.parquet` |
| 02b | `02b_features_batch0.ipynb` | Feature batch 0 (unused raw columns): only the plan group kept → v2 | `results/02b_features_batch0/` |
| 02c | `02c_features_batch1.ipynb` | Feature batch 1 (ratio / trend / intent): only ratios kept → v3 | `results/02c_features_batch1/` |
| 02d | `02d_features_hazard.ipynb` | Churn mechanism (which pages lead to Cancel) → hazard features, v4 | `results/02d_features_hazard/` |
| 02e | `02e_cutoffs.ipynb` | Training cutoffs every 5 days vs daily → daily, v6 | `results/02e_cutoffs/` |
| 02f | `02f_features_shrink.ipynb` | Hazard rates shrunk towards the mean (kept), return-visit features (not kept) → v8 | `results/02f_features_shrink/` |
| 03 | `03_models.ipynb` | Model comparison, tuning, ensembles, class weights, seeds, SHAP | `results/03_models/`, `figures/03_*` |
| 04 | `04_submission.ipynb` | Retrain the chosen model on all cutoffs | `submissions/*.csv` |

To reproduce the final submission, run notebooks **02 and 04**. Notebook 04 reads the tuned parameters, thresholds and ensemble weights committed in `results/03_models/`, so notebook 03 is only required when retraining or modifying the experiments.

*Note: On macOS, the pip wheel of LightGBM loads Homebrew's `libomp`, while XGBoost loads the OpenMP runtime shipped with the Python environment. With two OpenMP runtimes in one process, fitting XGBoost after LightGBM can hang (0% CPU). With Anaconda, install LightGBM from conda-forge instead: `pip uninstall lightgbm && conda install -c conda-forge lightgbm`.*

## Repository Structure

```text
churn-prediction/
├── data/                 # Competition data (not tracked)
├── figures/              # Visualizations and analysis outputs
├── notebooks/            # EDA, feature engineering, experiments
├── results/              # Model evaluation and experiment results
├── src/                  # Reusable source code
├── submissions/          # Generated Kaggle submissions (not tracked)
├── .gitignore
├── requirements.txt
└── README.md
```

`results/` has one folder per notebook; `results/archive/` keeps the model results of earlier versions (v1–v6) used in the Results table. Figures are prefixed with the notebook number.

### Source Code

| File | Contents |
|---|---|
| `src/config.py` | Paths, cutoff grids (5-day / daily), feature sets (v4 / v8), class weights, final model, CV folds |
| `src/features.py` | Event cleaning, labels, feature groups, `build_dataset`, `load_train(grid)` / `load_test`, `feature_columns(set)` |
| `src/feature_lab.py` | Ablation helpers for 02b–02f |
| `src/models.py` | Model factory (8 models), class weights and random seed, tuned parameters |
| `src/cv.py` | Rolling time-based cross-validation shared by all models |
| `src/evaluation.py` | Threshold tuning for balanced accuracy |

### Feature Table Format

The feature tables contain one row per `(userId, cutoff)`:

| Column | Meaning |
|---|---|
| `userId` | User ID (string) |
| `cutoff` | Observation cutoff timestamp |
| `y` | 1 = churns in the next 10 days, 0 = does not; NaN for test |
| ... | Features |

## Team Contributions

The project was developed collaboratively.

- **Data preparation and feature engineering:** Data cleaning, label construction, and feature development.
- **Modeling and evaluation:** Exploratory analysis, temporal validation, model experimentation, threshold selection, and submission generation.

AI assistants, including Claude, were used to support pipeline design and code development. All generated code and methodological decisions were reviewed and understood by the team.

## Acknowledgements

Developed as part of the 2026–2027 Kaggle competition.

