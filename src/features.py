"""Label and feature construction shared by train and test.

Both train and test MUST go through the same functions here so the
features are computed identically.

Output contract (one row per user x cutoff):
    userId | cutoff | y | feat_1 ... feat_n
For the test set, cutoff = TEST_CUTOFF and y is NaN.

Feature groups
--------------
- base (v0): recency, tenure, level, gender, 7/14-day activity and page counts
- batch 0 (columns not used in v0), each a function of (events, cutoff):
    listening  - listening time from `length`
    session    - actions and minutes per session
    diversity  - distinct artists / songs, share of repeated songs
    level      - plan dynamics: paid share, changes, upgrades, downgrades
  plus per-user static attributes (`build_user_static`): device and US region.
Which groups are used is set by `config.FEATURE_GROUPS` / `config.USE_STATIC`.
"""

import numpy as np
import pandas as pd

from src import config
from src.config import CHURN_PAGE, HORIZON_DAYS

KEEP_COLS = [
    "userId", "time", "page", "sessionId", "level", "registration", "gender", "auth",
    "length", "artist", "song",
]
DAY = pd.Timedelta(days=1)
WINDOW_DAYS = 14  # batch-0 features use the last 14 days only
LEVEL_CHANGE_CAP = 30  # days_since_level_change is capped so all cutoffs share one scale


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
    cats = [c for c in ("page", "level", "gender", "artist", "song") if c in df]
    df = df.astype({c: "category" for c in cats})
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


# --------------------------------------------------------------------------- base (v0)


def base_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """v0 features, indexed by userId, using ONLY events strictly before `cutoff`.

    Uses fixed-length windows (last 7/14 days) rather than cumulative totals,
    because the observed history length depends on the cutoff
    (data always starts on 2018-10-01).
    """
    hist = df[df["time"] < cutoff]
    g = hist.groupby("userId", observed=True)

    last = g.agg(last_time=("time", "max"), registration=("registration", "first"))
    last_row = hist.drop_duplicates("userId", keep="last").set_index("userId")

    feats = pd.DataFrame(index=last.index)
    feats["days_since_last"] = (cutoff - last["last_time"]) / DAY
    feats["tenure_days"] = (cutoff - last["registration"]) / DAY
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

    return feats.fillna(0)  # no activity in a window -> 0


# --------------------------------------------------------------------------- batch 0


def _window(df: pd.DataFrame, cutoff: pd.Timestamp, days: int = WINDOW_DAYS) -> pd.DataFrame:
    return df[(df["time"] < cutoff) & (df["time"] >= cutoff - pd.Timedelta(days=days))]


def listening_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Listening time from `length` (only NextSong events have a length)."""
    songs = _window(df, cutoff)
    songs = songs[songs["page"] == "NextSong"]
    g = songs.groupby("userId", observed=True)["length"]
    return pd.DataFrame({
        "listen_minutes_14d": g.sum() / 60,
        "avg_song_minutes_14d": g.mean() / 60,
    })


def session_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Average actions and minutes per session.

    Actions are counted as logged-in events per session (not `itemInSession`, whose
    numbering in test also includes logged-out events that are removed by cleaning).
    """
    win = _window(df, cutoff)
    per_session = win.groupby(["userId", "sessionId"], observed=True)["time"].agg(["size", "min", "max"])
    per_session["minutes"] = (per_session["max"] - per_session["min"]) / pd.Timedelta(minutes=1)
    g = per_session.groupby(level="userId")
    return pd.DataFrame({
        "avg_session_actions_14d": g["size"].mean(),
        "avg_session_minutes_14d": g["minutes"].mean(),
    })


def diversity_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Distinct artists and songs, and the share of plays that are repeats."""
    songs = _window(df, cutoff)
    songs = songs[songs["page"] == "NextSong"]
    # a song is identified by (artist, title): titles alone are not unique
    n_titles = max(len(df["song"].cat.categories), 1)
    key = songs["artist"].cat.codes.astype(np.int64) * n_titles + songs["song"].cat.codes.astype(np.int64)
    songs = songs.assign(song_key=key.to_numpy())
    g = songs.groupby("userId", observed=True)
    out = pd.DataFrame({
        "unique_artists_14d": g["artist"].nunique(),
        "unique_songs_14d": g["song_key"].nunique(),
        "plays": g.size(),
    })
    out["repeat_share_14d"] = 1 - out["unique_songs_14d"] / out["plays"]
    return out.drop(columns="plays")


def level_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Plan dynamics. A level change is two consecutive events of a user with different `level`."""
    hist = df[df["time"] < cutoff][["userId", "time", "level"]]
    level = hist["level"].astype(str)
    prev = level.groupby(hist["userId"], observed=True).shift()
    change = prev.notna() & (level != prev)
    changes = hist.loc[change, ["userId", "time"]].assign(
        up=(level[change] == "paid").to_numpy(), down=(level[change] == "free").to_numpy()
    )

    start = cutoff - pd.Timedelta(days=WINDOW_DAYS)
    recent = changes[changes["time"] >= start].groupby("userId", observed=True)
    win = hist[hist["time"] >= start]

    out = pd.DataFrame(index=hist["userId"].unique())
    out["paid_share_14d"] = (win["level"] == "paid").groupby(win["userId"], observed=True).mean()
    out["level_changes_14d"] = recent.size()
    out["upgraded_14d"] = recent["up"].any().astype(int)
    out["downgraded_14d"] = recent["down"].any().astype(int)
    out = out.fillna(0)

    last_change = changes.groupby("userId", observed=True)["time"].max()
    since = ((cutoff - last_change) / DAY).reindex(out.index)
    out["days_since_level_change"] = since.fillna(LEVEL_CHANGE_CAP).clip(upper=LEVEL_CHANGE_CAP)
    return out


FEATURE_FUNCTIONS = {
    "listening": listening_features,
    "session": session_features,
    "diversity": diversity_features,
    "level": level_features,
}

# US Census divisions: 50 states + DC -> 9 regions (low cardinality, avoids overfitting rare states)
CENSUS_DIVISIONS = {
    "new_england": ["CT", "ME", "MA", "NH", "RI", "VT"],
    "mid_atlantic": ["NJ", "NY", "PA"],
    "east_north_central": ["IL", "IN", "MI", "OH", "WI"],
    "west_north_central": ["IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "south_atlantic": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV"],
    "east_south_central": ["AL", "KY", "MS", "TN"],
    "west_south_central": ["AR", "LA", "OK", "TX"],
    "mountain": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY"],
    "pacific": ["AK", "CA", "HI", "OR", "WA"],
}
STATE_TO_DIVISION = {s: d for d, states in CENSUS_DIVISIONS.items() for s in states}
DEVICES = ["windows", "mac", "linux", "iphone", "ipad"]


def _device(user_agent: str) -> str:
    for token, name in [("iPhone", "iphone"), ("iPad", "ipad"), ("Windows", "windows"),
                        ("Macintosh", "mac"), ("Linux", "linux")]:
        if token in user_agent:
            return name
    return "other"


def build_user_static(path) -> pd.DataFrame:
    """Per-user device and region, one-hot encoded, indexed by userId.

    Each user has a single userAgent and location in the data, so these do not
    depend on the cutoff. Metro areas spanning several states take the first state.
    """
    raw = pd.read_parquet(path, columns=["userId", "userAgent", "location", "auth"])
    users = raw[raw["auth"].isin(["Logged In", "Cancelled"])].drop_duplicates("userId").set_index("userId")
    device = users["userAgent"].astype(str).map(_device)
    state = users["location"].astype(str).str.split(", ").str[-1].str.split("-").str[0]
    region = state.map(STATE_TO_DIVISION).fillna("other")

    out = pd.DataFrame(index=users.index)
    for d in DEVICES:
        out[f"device_{d}"] = (device == d).astype(int)
    for r in CENSUS_DIVISIONS:
        out[f"region_{r}"] = (region == r).astype(int)
    return out


# --------------------------------------------------------------------------- assembly


def build_features(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
    static: pd.DataFrame | None = None,
    groups: list[str] | None = None,
) -> pd.DataFrame:
    """All selected features at `cutoff`, using ONLY events strictly before it.

    groups : names from FEATURE_FUNCTIONS (default: config.FEATURE_GROUPS)
    static : output of build_user_static, joined if config.USE_STATIC (or if given explicitly)

    Returns columns: userId, cutoff, feat_1 ... feat_n
    """
    groups = config.FEATURE_GROUPS if groups is None else groups
    feats = base_features(df, cutoff)
    for name in groups:
        feats = feats.join(FEATURE_FUNCTIONS[name](df, cutoff))
    if static is not None:
        feats = feats.join(static)
    feats = feats.fillna(0)  # no activity in a window -> 0
    feats.insert(0, "cutoff", cutoff)
    return feats.rename_axis("userId").reset_index()


def build_dataset(
    df: pd.DataFrame,
    cutoffs: list[pd.Timestamp],
    static: pd.DataFrame | None = None,
    groups: list[str] | None = None,
) -> pd.DataFrame:
    """Stack labels + features over several cutoffs (training data)."""
    parts = []
    for c in cutoffs:
        labels = make_labels(df, c)
        feats = build_features(df, c, static=static, groups=groups)
        parts.append(labels.merge(feats, on=["userId", "cutoff"], how="left"))
    return pd.concat(parts, ignore_index=True)
