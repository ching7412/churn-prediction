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

# Test cutoff given by the competition.
TEST_CUTOFF = pd.Timestamp("2018-11-20")

# Cutoffs inside train. The last one must leave 10 days of labels before 2018-11-20.
TRAIN_CUTOFFS = [
    pd.Timestamp(d)
    for d in ["2018-10-15", "2018-10-20", "2018-10-25", "2018-10-30", "2018-11-04"]
]
VALID_CUTOFF = pd.Timestamp("2018-11-10")  # time-based validation fold

# Lookback windows (days) for recent-activity features.
WINDOWS = [3, 7, 14, 21]

RANDOM_STATE = 42
