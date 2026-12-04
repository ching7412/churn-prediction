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

# Cutoffs inside train, every 5 days.
# - First one leaves >= 14 days of history (longest feature window).
# - Last one (11-10) still has a full 10-day label window before 2018-11-20.
CUTOFFS = [
    pd.Timestamp(d)
    for d in ["2018-10-16", "2018-10-21", "2018-10-26", "2018-10-31", "2018-11-05", "2018-11-10"]
]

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

# Feature version: used in submission file names so new versions never overwrite old ones.
FEATURE_VERSION = "v4"
# Extra feature groups on top of the v0 base (see src/features.py FEATURE_FUNCTIONS).
FEATURE_GROUPS: list[str] = ["level", "ratio", "hazard"]  # chosen in 02b, 02c, 02d
USE_STATIC = False  # device + region one-hot (build_user_static)

RANDOM_STATE = 42
RESULTS_DIR = ROOT / "results"  # small CSV/JSON outputs (committed, used in the report)
