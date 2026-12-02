# Churn Prediction (Kaggle, 2026–27)

Predict whether each test user visits the **Cancellation Confirmation** page in the
**10 days after 2018-11-20**. Metric: **balanced accuracy** on 0/1 labels.

## Setup

```bash
pip install -r requirements.txt
```

Download `train.parquet`, `test.parquet` and `example_submission.csv` from Kaggle into `data/`
(the data is git-ignored).

## How to run

Run the notebooks in order from the `notebooks/` folder:

| # | Notebook | Owner | Output |
|---|---|---|---|
| 01 | `01_eda.ipynb` | B | figures for the report |
| 02 | `02_build_dataset.ipynb` | A | `data/features_train.parquet`, `data/features_test.parquet` |
| 03 | `03_baseline.ipynb` | B | logistic regression baseline, validation score |
| 04 | `04_gbm.ipynb` | B | gradient boosting, tuning, feature importance |
| 05 | `05_submission.ipynb` | B | `submissions/submission.csv` |

To reproduce the submission only: **02 → 05**.

## Repository layout

```
data/          raw parquet + generated feature tables (not committed)
src/
  config.py      paths, cutoffs, constants
  features.py    clean_events, make_labels, build_features, build_dataset
  evaluation.py  threshold tuning for balanced accuracy
notebooks/     01–05, run in order
submissions/   generated CSVs (not committed)
```

## Method overview

1. **Cleaning**: test contains `Logged Out` / `Guest` events and Login/Register pages that never
   appear in train, so only `auth == "Logged In"` events are kept.
2. **Labels**: the train and test periods overlap (both 2018-10-01 → 2018-11-20), so we create our
   own cutoffs inside train. For each cutoff, eligible users are active before it and have not
   churned yet; `y = 1` if they churn within the next 10 days.
3. **Multiple cutoffs**: training rows are stacked over several cutoffs (`src/config.py`) to get more
   positive examples. Validation uses the last cutoff (2018-11-10), split by time.
4. **Features**: only events before the cutoff, mostly fixed-length windows and ratios so that
   features are comparable across cutoffs.
5. **Model + threshold**: models output probabilities; the decision threshold is tuned on the
   validation fold to maximise balanced accuracy.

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
