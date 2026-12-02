"""Label and feature construction shared by train and test.

Both train and test MUST go through the same functions here so the
features are computed identically.

Output contract (one row per user x cutoff):
    userId | cutoff | y | feat_1 ... feat_n
For the test set, cutoff = TEST_CUTOFF and y is NaN.
"""

import pandas as pd

from src.config import CHURN_PAGE, HORIZON_DAYS

KEEP_COLS = ["userId", "time", "page", "sessionId", "level", "registration", "gender", "auth"]


def load_events(path) -> pd.DataFrame:
    """Read only the columns we need (the raw files are large)."""
    return pd.read_parquet(path, columns=KEEP_COLS)


def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """Make train and test events comparable.

    Test contains 'Logged Out' / 'Guest' events and Login / Register pages
    that never appear in train, so keep only logged-in activity
    ('Cancelled' is the auth value of the churn event itself in train).
    """
    df = df[df["auth"].isin(["Logged In", "Cancelled"])].drop(columns="auth")
    df = df.astype({"page": "category", "level": "category", "gender": "category"})
    return df.sort_values(["userId", "time"]).reset_index(drop=True)


def make_labels(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Eligible users at `cutoff` and their 10-day churn label.

    Eligible = at least one event before cutoff AND no churn before cutoff.
    y = 1 if CHURN_PAGE is visited in [cutoff, cutoff + HORIZON_DAYS).

    Returns columns: userId, cutoff, y
    """
    churn_time = df.loc[df["page"] == CHURN_PAGE].groupby("userId", observed=True)["time"].min()
    active_before = df.loc[df["time"] < cutoff, "userId"].unique()

    users = pd.Index(active_before)
    users = users[~users.isin(churn_time[churn_time < cutoff].index)]

    end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
    t = churn_time.reindex(users)
    y = ((t >= cutoff) & (t < end)).astype(int)
    return pd.DataFrame({"userId": users, "cutoff": cutoff, "y": y.to_numpy()})


def build_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per-user features using ONLY events strictly before `cutoff`.

    Uses fixed-length windows (last 7/14 days) rather than cumulative totals,
    because the observed history length depends on the cutoff
    (data always starts on 2018-10-01).

    Returns columns: userId, cutoff, feat_1 ... feat_n
    """
    hist = df[df["time"] < cutoff]
    g = hist.groupby("userId", observed=True)
    day = pd.Timedelta(days=1)

    last = g.agg(last_time=("time", "max"), registration=("registration", "first"))
    last_row = hist.drop_duplicates("userId", keep="last").set_index("userId")

    feats = pd.DataFrame(index=last.index)
    feats["days_since_last"] = (cutoff - last["last_time"]) / day
    feats["tenure_days"] = (cutoff - last["registration"]) / day
    feats["is_paid"] = (last_row["level"] == "paid").astype(int)
    feats["is_male"] = (last_row["gender"] == "M").astype(int)

    for w in (7, 14):
        win = hist[hist["time"] >= cutoff - pd.Timedelta(days=w)]
        win = win.assign(date=win["time"].dt.normalize())
        gw = win.groupby("userId", observed=True)
        feats[f"events_{w}d"] = gw.size()
        feats[f"sessions_{w}d"] = gw["sessionId"].nunique()
        feats[f"active_days_{w}d"] = gw["date"].nunique()
        counts = pd.crosstab(win["userId"], win["page"])
        for page, name in [
            ("NextSong", "songs"),
            ("Thumbs Down", "thumbs_down"),
            ("Thumbs Up", "thumbs_up"),
            ("Roll Advert", "adverts"),
        ]:
            feats[f"{name}_{w}d"] = counts[page] if page in counts else 0

    feats = feats.fillna(0)  # no activity in a window -> 0
    feats.insert(0, "cutoff", cutoff)
    return feats.rename_axis("userId").reset_index()


def build_dataset(df: pd.DataFrame, cutoffs: list[pd.Timestamp]) -> pd.DataFrame:
    """Stack labels + features over several cutoffs (training data)."""
    parts = []
    for c in cutoffs:
        labels = make_labels(df, c)
        feats = build_features(df, c)
        parts.append(labels.merge(feats, on=["userId", "cutoff"], how="left"))
    return pd.concat(parts, ignore_index=True)
