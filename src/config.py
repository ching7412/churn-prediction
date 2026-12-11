"""Shared paths and constants. Import this everywhere instead of hard-coding values."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SUBMISSION_DIR = ROOT / "submissions"

TRAIN_RAW = DATA_DIR / "train.parquet"
TEST_RAW = DATA_DIR / "test.parquet"
SAMPLE_SUBMISSION = DATA_DIR / "example_submission.csv"

FEATURES_TRAIN = DATA_DIR / "features_train.parquet"
FEATURES_TEST = DATA_DIR / "features_test.parquet"

CHURN_PAGE = "Cancellation Confirmation"
HORIZON_DAYS = 10  # predict churn in [cutoff, cutoff + 10 days)

# Test cutoff given by the competition; both train and test events start on DATA_START.
TEST_CUTOFF = pd.Timestamp("2018-11-20")
DATA_START = pd.Timestamp("2018-10-01")

# Cutoffs inside train, every day from 10-16 to 11-10 (26 cutoffs). The feature table built in 02 uses all of them.
# - First one leaves >= 14 days of history (longest feature window).
# - Last one (11-10) still has a full 10-day label window before 2018-11-20.
CUTOFFS = list(pd.date_range("2018-10-16", "2018-11-10", freq="D"))
# Until v4 the grid was every 5 days (6 cutoffs). They are a subset of the daily ones, so the 5-day table is just a
# filter of the daily table. Daily cutoffs give a slightly lower CV score but scored higher on Kaggle for LightGBM (02e §5).
CUTOFFS_5D = list(pd.date_range("2018-10-16", "2018-11-10", freq="5D"))
# Training cutoff grids compared in 03 (features.load_train): which rows the models are trained on.
CUTOFF_GRIDS = {"5day": CUTOFFS_5D, "daily": CUTOFFS}

# Rolling time-based CV. A training cutoff c is only allowed if c + HORIZON_DAYS <= valid cutoff,
# otherwise its label window overlaps the validation label window (the same churn event would be
# a positive in both train and valid -> leakage).
VALID_CUTOFFS = [pd.Timestamp(d) for d in ["2018-10-31", "2018-11-05", "2018-11-10"]]


def folds(cutoffs: list[pd.Timestamp] | None = None) -> list[tuple[list[pd.Timestamp], pd.Timestamp]]:
    """[(train_cutoffs, valid_cutoff), ...] with a >= HORIZON_DAYS gap.

    cutoffs: training cutoffs available in the data (default CUTOFFS); validation cutoffs never change,
    so scores stay comparable when the training grid changes (e.g. daily cutoffs in 02e).
    """
    cutoffs = CUTOFFS if cutoffs is None else cutoffs
    gap = pd.Timedelta(days=HORIZON_DAYS)
    return [([c for c in cutoffs if c + gap <= v], v) for v in VALID_CUTOFFS]

# Extra feature groups on top of the v0 base (see src/features.py FEATURE_FUNCTIONS), chosen in 02b, 02c, 02d, 02f.
# The feature table built in 02 contains all of them; a feature set selects columns from it (features.feature_columns):
#   "v4" = 44 features (level + ratio + hazard), used for the model comparison in 03 and for v4-v7,
#   "v8" = 49 features (+ shrunk hazard rates, 02f), the final model.
FEATURE_GROUPS: list[str] = ["level", "ratio", "hazard", "shrink"]
FEATURE_SETS = {"v4": ["level", "ratio", "hazard"], "v8": ["level", "ratio", "hazard", "shrink"]}
USE_STATIC = False  # device + region one-hot (build_user_static)

# Class weights of LightGBM / XGBoost (a model setting, independent of the cutoff grid):
#   "balanced" = n_stay / n_churn (~20x), "sqrt" = its square root (~4.5x). The other models always use balanced.
# fit_model / time_cv take class_weight as an argument; this is the default (the final model).
CLASS_WEIGHT = "sqrt"

# Final submission (04) = v8: LightGBM re-tuned for balanced accuracy on the daily grid (03 §6.2), sqrt class weights,
# 49 features, probabilities averaged over FINAL_SEEDS random seeds (03 §6.3). Kaggle public 0.692.
# Earlier: v4 = 5-day grid, balanced weights, lgbm (0.669); v6 = daily grid, sqrt weights, lgbm (0.679).
FINAL_GRID = "daily"
FINAL_FEATURES = "v8"
FINAL_MODEL = "lgbm_daily_ba_sqrt"
FINAL_SEEDS = 5  # seeds RANDOM_STATE, RANDOM_STATE + 1, ...
# Second final submission (hedge, 03 §6.4): the final model's probabilities blended with logistic regression on the same
# 49 features, so the two picks do not both rest on one family of tree models. Kaggle public 0.691.
HEDGE_LOGREG_WEIGHT = 0.4
HEDGE_MODEL = f"{FINAL_MODEL} + logreg ({1 - HEDGE_LOGREG_WEIGHT:.1f} / {HEDGE_LOGREG_WEIGHT:.1f})"

RANDOM_STATE = 42
RESULTS_DIR = ROOT / "results"  # small CSV/JSON outputs (committed, used in the report)
MODELS_DIR = RESULTS_DIR / "03_models"  # tuned parameters, model comparison, ensemble weights
TUNED_PARAMS = MODELS_DIR / "tuned_params.json"
FIGURES_DIR = ROOT / "figures"
