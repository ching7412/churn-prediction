"""Quick evaluation of candidate features (used in notebooks 02b-02e).

`compare` adds a block of candidate features to the current feature table and reruns the
rolling time CV with *fixed* model settings (the LightGBM parameters tuned in 03_models, and the
logistic regression). Only the features change, so the score difference is the effect of
the new block. Logistic regression is included to catch preprocessing problems that tree
models would hide (scale, missing values, sign).
"""

import json

import pandas as pd

from src import config
from src.cv import summarize, time_cv
from src.features import feature_columns

KEYS = ["userId", "cutoff"]


def tuned_lgbm_params() -> dict:
    return json.loads(config.TUNED_PARAMS.read_text())["lgbm"]


def per_cutoff(fn, events: pd.DataFrame, cutoffs) -> pd.DataFrame:
    """Run a feature function fn(events, cutoff) on every cutoff and stack the blocks (userId, cutoff, features...)."""
    parts = []
    for c in cutoffs:
        block = fn(events, c).rename_axis("userId").reset_index()
        block.insert(1, "cutoff", c)
        parts.append(block)
    return pd.concat(parts, ignore_index=True)


def add_block(base: pd.DataFrame, block: pd.DataFrame | None) -> pd.DataFrame:
    """Left-join a (userId, cutoff, features...) block; users missing from the block get 0."""
    if block is None or block.empty:
        return base
    new_cols = [c for c in block.columns if c not in KEYS]
    out = base.merge(block, on=KEYS, how="left")
    out[new_cols] = out[new_cols].fillna(0)
    return out


def score(table: pd.DataFrame, label: str, models=("lgbm", "logreg")) -> list[dict]:
    """Time CV for each model; one row per model with mean and per-fold AUC.

    The feature experiments (02b-02e) were run with balanced class weights.
    """
    cols = feature_columns(table)
    params = {"lgbm": tuned_lgbm_params(), "logreg": None}
    rows = []
    for m in models:
        fold_scores, oof = time_cv(m, params[m], table, cols, class_weight="balanced")
        s = summarize(m, fold_scores, oof)
        row = {"features": label, "model": m, "n_features": len(cols),
               "auc_mean": s["auc_mean"], "ba_mean": s["ba_mean"]}
        row.update({f"auc_fold{i + 1}": a for i, a in enumerate(fold_scores["auc"])})
        rows.append(row)
    return rows


def compare(base: pd.DataFrame, blocks: dict[str, pd.DataFrame], models=("lgbm", "logreg")) -> pd.DataFrame:
    """Baseline + each block added on its own (ablation). Adds deltas vs the baseline."""
    rows = score(base, "baseline", models)
    for name, block in blocks.items():
        rows += score(add_block(base, block), f"+ {name}", models)
    res = pd.DataFrame(rows)
    ref = res[res["features"] == "baseline"].set_index("model")
    for col in ["auc_mean", "ba_mean"] + [c for c in res.columns if c.startswith("auc_fold")]:
        res[f"d_{col}"] = res[col] - res["model"].map(ref[col])
    return res


def folds_improved(res: pd.DataFrame) -> pd.Series:
    """How many of the 3 folds improved (AUC) for each row."""
    fold_deltas = res[[c for c in res.columns if c.startswith("d_auc_fold")]]
    return (fold_deltas > 0).sum(axis=1)
