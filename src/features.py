"""Label and feature construction shared by train and test.

Both train and test MUST go through the same functions here so the
features are computed identically.

Output contract (one row per user x cutoff):
    userId | cutoff | y | feat_1 ... feat_n
For the test set, cutoff = TEST_CUTOFF and y is NaN.
"""

import pandas as pd

from src.config import CHURN_PAGE, HORIZON_DAYS


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """Make train and test events comparable.

    Test contains 'Logged Out' / 'Guest' events and Login / Register pages
    that never appear in train, so keep only logged-in activity.
    """
    # TODO(A): filter auth, drop unused columns, sort by userId/time
    raise NotImplementedError


def make_labels(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Eligible users at `cutoff` and their 10-day churn label.

    Eligible = at least one event before cutoff AND no churn before cutoff.
    y = 1 if CHURN_PAGE is visited in [cutoff, cutoff + HORIZON_DAYS).

    Returns columns: userId, cutoff, y
    """
    _ = (CHURN_PAGE, HORIZON_DAYS)  # used in the implementation
    # TODO(A)
    raise NotImplementedError


def build_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per-user features using ONLY events strictly before `cutoff`.

    Prefer fixed-length windows (last 3/7/14/21 days) and ratios over
    cumulative totals, because the observed history length depends on the
    cutoff (data always starts on 2018-10-01).

    Ideas:
      - recency: days since last event / last song
      - activity per window: events, songs, sessions, listening time
      - trend: last 7 days vs previous 7 days
      - page counts and ratios: Thumbs Down, Roll Advert, Downgrade, Error, Help, ...
      - account: tenure (cutoff - registration), current level, recent level change
      - static: gender, device from userAgent

    Returns columns: userId, cutoff, feat_1 ... feat_n
    """
    # TODO(A)
    raise NotImplementedError


def build_dataset(df: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> pd.DataFrame:
    """Stack labels + features over several cutoffs (training data)."""
    parts = []
    for c in cutoffs:
        labels = make_labels(df, c)
        feats = build_features(df, c)
        parts.append(labels.merge(feats, on=["userId", "cutoff"], how="left"))
    return pd.concat(parts, ignore_index=True)
