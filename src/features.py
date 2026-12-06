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
- batch 1 (new features built from the same events):
    ratio   - behaviour per song / session / day, so heavy and light users are comparable
    trend   - last 7 days vs the 7 days before, last 3 days vs the rest of the 14 days
    intent  - share of visits to pages that hint at leaving (Downgrade, Help, Error, Settings)
- shrink (02f): the hazard rates of 02d pulled towards the population mean when a user has little history
  (empirical-Bayes shrinkage), so that a few risky visits in a short history are not over-trusted.
- return (02f, not kept): will the user come back in the next 10 days (active-day share, gaps, overdue ratio).
- hazard (02d): the churn mechanism itself. In train, `Cancel` is only ever reached from four pages
  (Downgrade, Settings, Roll Advert, Thumbs Down), each with a fixed transition probability that
  depends on the plan. A user's churn risk is therefore their *rate* of visits to these pages
  weighted by those probabilities, best estimated over their whole observed history.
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


# --------------------------------------------------------------------------- batch 1


def _page_counts(win: pd.DataFrame) -> pd.DataFrame:
    """events per user x page (all pages present as columns)."""
    return pd.crosstab(win["userId"], win["page"]).reindex(columns=win["page"].cat.categories, fill_value=0)


def ratio_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Behaviour normalised by activity (last 14 days).

    Counts like thumbs_down_14d grow with activity, so a heavy user looks "risky" just for
    being active. Ratios compare users with different activity levels on one scale.
    """
    win = _window(df, cutoff)
    pc = _page_counts(win)
    g = win.groupby("userId", observed=True)
    sessions = g["sessionId"].nunique()
    days = win["time"].dt.normalize().groupby(win["userId"], observed=True).nunique()
    songs = pc["NextSong"]
    up, down = pc["Thumbs Up"], pc["Thumbs Down"]
    return pd.DataFrame({
        "thumbs_down_per_song_14d": down / (songs + 1),
        "thumbs_up_per_song_14d": up / (songs + 1),
        "thumbs_up_share_14d": (up + 1) / (up + down + 2),  # Laplace smoothing: no thumbs -> 0.5
        "adverts_per_song_14d": pc["Roll Advert"] / (songs + 1),
        "playlist_per_song_14d": pc["Add to Playlist"] / (songs + 1),
        "friends_per_song_14d": pc["Add Friend"] / (songs + 1),
        "songs_per_session_14d": songs / sessions,
        "songs_per_active_day_14d": songs / days,
    })


def trend_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Is activity going down? Compares recent windows with earlier ones (all within 14 days).

    log ratios: log1p(recent) - log1p(earlier); < 0 means less activity recently.
    """
    win = _window(df, cutoff)
    recent7 = win["time"] >= cutoff - pd.Timedelta(days=7)
    recent3 = win["time"] >= cutoff - pd.Timedelta(days=3)
    is_song = win["page"] == "NextSong"
    day = win["time"].dt.normalize()
    u = win["userId"]

    def count(mask):
        return mask.groupby(u, observed=True).sum()

    def ndays(mask):
        return day[mask].groupby(u[mask], observed=True).nunique()

    out = pd.DataFrame(index=u.unique())
    out["songs_trend_7d"] = np.log1p(count(is_song & recent7)) - np.log1p(count(is_song & ~recent7))
    out["events_trend_7d"] = np.log1p(count(recent7)) - np.log1p(count(~recent7))
    out["active_days_trend_7d"] = ndays(recent7).reindex(out.index, fill_value=0) - ndays(~recent7).reindex(out.index, fill_value=0)
    # last 3 days per day vs the 11 days before per day
    out["events_trend_3d"] = np.log1p(count(recent3) / 3) - np.log1p(count(~recent3) / 11)
    return out.fillna(0)


INTENT_PAGES = {
    "downgrade": ["Downgrade"],
    "help": ["Help"],
    "error": ["Error"],
    "settings": ["Settings", "Save Settings"],
    "upgrade": ["Upgrade"],
}
INTENT_CAP = 30


def intent_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Visits to pages that may signal dissatisfaction or plans to leave.

    Shares of all events (last 14 days), so they do not just measure activity, plus days
    since the last Downgrade page visit (capped; never visited -> cap).
    """
    win = _window(df, cutoff)
    pc = _page_counts(win)
    total = pc.sum(axis=1)
    out = pd.DataFrame(index=pc.index)
    for name, pages in INTENT_PAGES.items():
        out[f"{name}_page_share_14d"] = pc[pages].sum(axis=1) / total

    hist = df[(df["time"] < cutoff) & (df["page"] == "Downgrade")]
    last = hist.groupby("userId", observed=True)["time"].max()
    users = df.loc[df["time"] < cutoff, "userId"].unique()
    out = out.reindex(users).fillna(0)
    since = ((cutoff - last) / DAY).reindex(out.index)
    out["days_since_downgrade_page"] = since.fillna(INTENT_CAP).clip(upper=INTENT_CAP)
    return out


# --------------------------------------------------------------------------- hazard (02d)

# P(next page = Cancel | page, level), estimated on train (see 02d). Pages not listed have probability 0.
CANCEL_PROB = {
    ("Downgrade", "paid"): 0.01439,
    ("Settings", "free"): 0.00796, ("Settings", "paid"): 0.00674,
    ("Roll Advert", "free"): 0.00363, ("Roll Advert", "paid"): 0.02110,
    ("Thumbs Down", "free"): 0.00480, ("Thumbs Down", "paid"): 0.00216,
}
# P(next page = Cancel | level) over all events of that plan (activity-based hazard).
CANCEL_PROB_PER_EVENT = {"free": 0.000349, "paid": 0.000213}
HAZARD_PAGES = {"Downgrade": "downgrade", "Settings": "settings", "Roll Advert": "advert", "Thumbs Down": "thumbs_down"}


def estimate_cancel_prob(df: pd.DataFrame) -> pd.DataFrame:
    """P(next page = Cancel | page, level) from the event log (used in 02d to derive CANCEL_PROB)."""
    nxt = df.groupby("userId", observed=True)["page"].shift(-1)
    t = pd.DataFrame({"page": df["page"].astype(str), "level": df["level"].astype(str),
                      "to_cancel": (nxt == "Cancel").to_numpy()})
    return t.groupby(["page", "level"])["to_cancel"].agg(visits="size", p_cancel="mean").reset_index()


def _cancel_weight(pages: pd.Series, levels: pd.Series) -> pd.Series:
    keys = pd.Series(list(zip(pages.astype(str), levels.astype(str))), index=pages.index)
    return keys.map(CANCEL_PROB).fillna(0.0)


def hazard_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Churn hazard per day = sum of CANCEL_PROB over visits / days observed.

    Rates (per day) instead of counts so users with different history lengths (and train vs
    test cutoffs) are on one scale. Several estimates of the same quantity:
      - hazard_rate_all / _30d / _14d : over all history, last 30 and last 14 days
      - hazard_decay14  : exponentially weighted, half-life 14 days (recent visits count more)
      - hazard_rate_current_level : past visits re-weighted as if made at the *current* plan
        (a user who just upgraded will see Downgrade pages from now on)
      - activity_hazard : events per day x per-event cancel probability of the current plan
        (some pages, e.g. Settings, show no per-user preference: only activity matters)
      - p_churn_10d     : 1 - exp(-10 * hazard_rate_all), churn probability if the rate stays
    plus per-page visit rates and the number of days observed.
    """
    hist = df[df["time"] < cutoff]
    first = hist.groupby("userId", observed=True)["time"].min()
    span = ((cutoff - first) / DAY).clip(lower=1)
    current_level = hist.drop_duplicates("userId", keep="last").set_index("userId")["level"].astype(str)

    risky = hist[hist["page"].isin(list(HAZARD_PAGES))]
    uid, page = risky["userId"], risky["page"].astype(str)
    w = _cancel_weight(risky["page"], risky["level"])
    age = (cutoff - risky["time"]) / DAY

    def per_user(values):
        return values.groupby(uid, observed=True).sum().reindex(first.index, fill_value=0)

    out = pd.DataFrame(index=first.index)
    out["hazard_rate_all"] = per_user(w) / span
    for d in (30, WINDOW_DAYS):
        out[f"hazard_rate_{d}d"] = per_user(w.where(age <= d, 0.0)) / span.clip(upper=d)
    half_life = np.log(2) / 14
    norm = (1 - np.exp(-half_life * span)) / half_life
    out["hazard_decay14"] = per_user(w * np.exp(-half_life * age)) / norm
    w_now = _cancel_weight(risky["page"], uid.map(current_level))
    out["hazard_rate_current_level"] = per_user(w_now) / span
    events_per_day = hist.groupby("userId", observed=True).size() / span
    out["events_per_day_all"] = events_per_day
    out["activity_hazard"] = events_per_day * current_level.map(CANCEL_PROB_PER_EVENT)
    out["p_churn_10d"] = 1 - np.exp(-HORIZON_DAYS * out["hazard_rate_all"])
    for p, name in HAZARD_PAGES.items():
        out[f"{name}_per_day_all"] = per_user((page == p).astype(float)) / span
    out["days_observed"] = span.clip(upper=50)
    return out


# --------------------------------------------------------------------------- shrink / return (02f)

# Prior strength of the shrinkage, in days (rate per day) or in events (rate per event). Chosen by hand in 02f.
SHRINK_DAYS = (7, 21)
SHRINK_EVENTS = (200, 1000)
SHRINK_EVENTS_CURRENT_LEVEL = 500


def shrink_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Hazard rates shrunk towards the population mean (empirical Bayes).

    W = sum of CANCEL_PROB over the user's risky-page visits (as in hazard_features). The plain rate W / days is
    extreme for short histories: 2 Downgrade visits in 3 days look like a very high risk. With a prior worth k days
    (or k events) at the population mean rate mu, the estimate becomes (W + k * mu) / (days + k): users with a long
    history keep their own rate, users with a short one are pulled towards mu. mu is computed over all users at this
    cutoff (no labels involved), so train and test are treated the same way.
      - hz_shrunk_day_k7 / _k21       : rate per day, prior of 7 / 21 days
      - hz_per_event_k200 / _k1000    : rate per event (propensity to go to a risky page), prior of 200 / 1000 events
      - hz_per_event_now_k500         : per event, past visits weighted as if made at the current plan
    """
    hist = df[df["time"] < cutoff]
    g = hist.groupby("userId", observed=True)
    span = ((cutoff - g["time"].min()) / DAY).clip(lower=1)
    n_events = g.size()
    current_level = hist.drop_duplicates("userId", keep="last").set_index("userId")["level"].astype(str)

    risky = hist[hist["page"].isin(list(HAZARD_PAGES))]
    w = _cancel_weight(risky["page"], risky["level"])
    w_now = _cancel_weight(risky["page"], risky["userId"].map(current_level))
    W = w.groupby(risky["userId"], observed=True).sum().reindex(span.index, fill_value=0)
    W_now = w_now.groupby(risky["userId"], observed=True).sum().reindex(span.index, fill_value=0)

    mu_day, mu_event, mu_event_now = W.sum() / span.sum(), W.sum() / n_events.sum(), W_now.sum() / n_events.sum()
    out = pd.DataFrame(index=span.index)
    for k in SHRINK_DAYS:
        out[f"hz_shrunk_day_k{k}"] = (W + k * mu_day) / (span + k)
    for k in SHRINK_EVENTS:
        out[f"hz_per_event_k{k}"] = (W + k * mu_event) / (n_events + k)
    k = SHRINK_EVENTS_CURRENT_LEVEL
    out[f"hz_per_event_now_k{k}"] = (W_now + k * mu_event_now) / (n_events + k)
    return out


def return_features(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Will the user be active in the next 10 days? (A user must come back to cancel.)

    - active_days_all / active_share_all : days with activity, and their share of the observed days
    - active_share_shrunk : the share shrunk towards the population mean with a prior of 7 days
    - active_share_14d    : share of active days in the last 14 days
    - mean_gap_days       : average gap between active days (one active day: the history length)
    - overdue_ratio       : days since the last event / mean gap (> 1 = later than usual)
    - events_per_active_day_all
    """
    hist = df[df["time"] < cutoff]
    g = hist.groupby("userId", observed=True)
    span = ((cutoff - g["time"].min()) / DAY).clip(lower=1)
    days_obs = np.ceil(span)
    since_last = (cutoff - g["time"].max()) / DAY
    days = hist[["userId"]].assign(d=hist["time"].dt.normalize()).drop_duplicates()
    gd = days.groupby("userId", observed=True)["d"]
    n_active = gd.size().reindex(span.index)

    out = pd.DataFrame(index=span.index)
    out["active_days_all"] = n_active
    out["active_share_all"] = (n_active / days_obs).clip(upper=1)
    out["active_share_shrunk"] = (n_active + 7 * n_active.sum() / days_obs.sum()) / (days_obs + 7)
    recent = days[days["d"] >= cutoff - pd.Timedelta(days=WINDOW_DAYS)].groupby("userId", observed=True).size()
    out["active_share_14d"] = recent.reindex(span.index, fill_value=0) / np.ceil(span.clip(upper=WINDOW_DAYS))
    gap = ((gd.max() - gd.min()) / DAY).reindex(span.index) / (n_active - 1)
    out["mean_gap_days"] = gap.where(n_active > 1, span)
    out["overdue_ratio"] = since_last / out["mean_gap_days"].clip(lower=1)
    out["events_per_active_day_all"] = g.size() / n_active
    return out


FEATURE_FUNCTIONS = {
    "listening": listening_features,
    "session": session_features,
    "diversity": diversity_features,
    "level": level_features,
    "ratio": ratio_features,
    "trend": trend_features,
    "intent": intent_features,
    "hazard": hazard_features,
    "shrink": shrink_features,
    "return": return_features,
}
# Columns of the groups that a feature set (config.FEATURE_SETS) can leave out.
GROUP_COLUMNS = {
    "shrink": [f"hz_shrunk_day_k{k}" for k in SHRINK_DAYS] + [f"hz_per_event_k{k}" for k in SHRINK_EVENTS]
              + [f"hz_per_event_now_k{SHRINK_EVENTS_CURRENT_LEVEL}"],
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


# --------------------------------------------------------------------------- loading (03, 04)


def feature_columns(table: pd.DataFrame, feature_set: str | None = None) -> list[str]:
    """Feature columns of a table; with feature_set (key of config.FEATURE_SETS) only the columns of that set."""
    cols = [c for c in table.columns if c not in ("userId", "cutoff", "y")]
    if feature_set is not None:
        groups = config.FEATURE_SETS[feature_set]
        dropped = {c for g, gc in GROUP_COLUMNS.items() if g not in groups for c in gc}
        cols = [c for c in cols if c not in dropped]
    return cols


def load_train(grid: str = config.FINAL_GRID) -> pd.DataFrame:
    """Training table on one cutoff grid of config.CUTOFF_GRIDS ("5day" or "daily").

    The 5-day grid is a subset of the daily table built in 02, so this is only a filter on the cutoff.
    """
    cutoffs = config.CUTOFF_GRIDS[grid]
    data = pd.read_parquet(config.FEATURES_TRAIN)
    data = data[data["cutoff"].isin(cutoffs)].reset_index(drop=True)
    assert data["cutoff"].nunique() == len(cutoffs), "feature table does not contain all cutoffs of the grid"
    return data


def load_test(feature_cols: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    """Test users in the order of the sample submission, and their features.

    One test user has no logged-in events (only Logged Out / Guest), so no features were built: they get zero
    activity, maximal recency and history, and the neutral value of the features where 0 would mean something
    (thumbs-up share 0.5, no plan change; shrunk hazard rates: the median of the other test users, as a user
    without history gets the population value).
    """
    ids = pd.read_csv(config.SAMPLE_SUBMISSION, dtype={"id": str})["id"]
    X = pd.read_parquet(config.FEATURES_TEST).set_index("userId").reindex(ids)[feature_cols]
    missing = X.isna().any(axis=1)
    assert missing.sum() <= 1, f"{missing.sum()} test users without features (userId dtype mismatch?)"
    X = X.fillna(0)
    days = (config.TEST_CUTOFF - config.DATA_START).days
    neutral = {"days_since_last": days, "days_observed": days, "thumbs_up_share_14d": 0.5,
               "days_since_level_change": LEVEL_CHANGE_CAP}
    for col, value in neutral.items():
        if col in X:
            X.loc[missing, col] = value
    for col in GROUP_COLUMNS["shrink"]:
        if col in X:
            X.loc[missing, col] = X.loc[~missing, col].median()
    assert X.index.equals(pd.Index(ids)) and not X.isna().any().any()
    return ids, X
