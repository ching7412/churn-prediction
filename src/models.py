"""Model factory: every model is created and fitted the same way everywhere (03, 04, 05)."""

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config
from src.config import RANDOM_STATE

MODEL_NAMES = ["logreg", "lgbm", "xgb", "rf", "et", "catboost", "hgb", "ada"]
# Only lgbm / xgb take the class_weight argument of fit_model; the other models use balanced class weights.

# Models compared in 03_models: label -> (name for make_model, key in config.TUNED_PARAMS or None = defaults).
# HistGradientBoosting appears twice: tuned for mean CV AUC and tuned for mean CV balanced accuracy.
# AdaBoost is left out (too slow to tune, see 03_models §4).
MODELS = {
    "logreg": ("logreg", None),
    "lgbm": ("lgbm", "lgbm"),
    "xgb": ("xgb", "xgb"),
    "rf": ("rf", "rf"),
    "et": ("et", "et"),
    "catboost": ("catboost", "catboost"),
    "hgb_auc": ("hgb", "hgb_auc"),
    "hgb_ba": ("hgb", "hgb_ba"),
}


# LightGBM re-tuned on the daily grid (03 §6.1 / §6.2), one search per class weighting. Not part of the model comparison.
RETUNED = {
    "lgbm_daily_balanced": ("lgbm", "lgbm_daily_balanced"),
    "lgbm_daily_sqrt": ("lgbm", "lgbm_daily_sqrt"),
    # same, but objective = mean CV balanced accuracy and first trial = the original parameters (as for HGB in §4)
    "lgbm_daily_ba_balanced": ("lgbm", "lgbm_daily_ba_balanced"),
    "lgbm_daily_ba_sqrt": ("lgbm", "lgbm_daily_ba_sqrt"),
}


def model_spec(label: str) -> tuple[str, dict | None]:
    """(name, params) of a label in MODELS or RETUNED, with the tuned parameters from config.TUNED_PARAMS."""
    name, key = {**MODELS, **RETUNED}[label]
    params = json.loads(config.TUNED_PARAMS.read_text())[key] if key else None
    return name, params


class LogCounts(BaseEstimator, TransformerMixin):
    """log1p on count-like columns only (only the linear model needs this).

    A column is treated as count-like if, on the training data, it is never negative and
    goes above 1 (counts, days, minutes). Binary flags, ratios in [0, 1] and differences
    that can be negative are left unchanged — clipping them at 0 would destroy information.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.log_cols_ = (np.nanmin(X, axis=0) >= 0) & (np.nanmax(X, axis=0) > 1)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.log_cols_] = np.log1p(np.clip(X[:, self.log_cols_], 0, None))
        return X


def make_model(name: str, params: dict | None = None, seed: int | None = None):
    """Untrained model with class imbalance handled. seed: random seed (default config.RANDOM_STATE)."""
    params = params or {}
    seed = RANDOM_STATE if seed is None else seed

    if name == "logreg":
        return make_pipeline(
            LogCounts(),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, **params),
        )

    if name == "lgbm":
        return LGBMClassifier(
            objective="binary",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            **params,
        )

    if name == "xgb":
        # scale_pos_weight is set in fit_model from the training labels.
        return XGBClassifier(
            tree_method="hist",
            eval_metric="auc",
            random_state=seed,
            n_jobs=-1,
            **params,
        )

    if name == "rf":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **params)

    if name == "et":
        return ExtraTreesClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **params)

    if name == "catboost":
        from catboost import CatBoostClassifier  # imported here: only needed for 04b (pip install catboost)

        return CatBoostClassifier(auto_class_weights="Balanced", random_seed=seed, verbose=False,
                                  allow_writing_files=False, **params)

    if name == "hgb":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed, **params)

    if name == "ada":
        return AdaBoostClassifier(random_state=seed, **params)

    raise ValueError(f"unknown model {name!r}")


def positive_weight(y: pd.Series, class_weight: str) -> float:
    """Weight of a churner relative to a non-churner: "balanced" = n_stay / n_churn, "sqrt" = its square root."""
    ratio = (y == 0).sum() / max((y == 1).sum(), 1)
    assert class_weight in ("balanced", "sqrt"), class_weight
    return float(np.sqrt(ratio)) if class_weight == "sqrt" else float(ratio)


def fit_model(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series, class_weight: str | None = None,
              seed: int | None = None):
    """Fit one model. class_weight ("balanced" / "sqrt", default config.CLASS_WEIGHT) only affects lgbm and xgb.

    seed: random seed of the model (default config.RANDOM_STATE); used to average several seeds (03 §6.3, 04).
    """
    class_weight = class_weight or config.CLASS_WEIGHT
    model = make_model(name, params, seed)

    if name == "xgb":
        model.set_params(scale_pos_weight=positive_weight(y, class_weight))

    if name == "lgbm" and class_weight != "balanced":
        model.set_params(class_weight={0: 1.0, 1: positive_weight(y, class_weight)})

    if name == "ada":  # AdaBoost has no class_weight: balanced sample weights instead
        n_pos = max((y == 1).sum(), 1)
        weights = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * max((y == 0).sum(), 1)))
        model.fit(X, y, sample_weight=weights)
        return model
    model.fit(X, y)

    if name in ("lgbm", "xgb"):
        ratio = (y == 0).sum() / max((y == 1).sum(), 1)
        _to_balanced_scale(model, ratio / positive_weight(y, class_weight))

    return model


def _to_balanced_scale(model, factor: float) -> None:
    """Report probabilities on the scale of a 50/50 class balance, whatever the class weights.

    With weights w the model sees churners at odds (n_churn * w) / n_stay; multiplying its odds by
    n_stay / (n_churn * w) gives the odds under balanced weights. All models then have thresholds near 0.5 and
    their probabilities can be averaged. Only `predict_proba` of this instance is replaced, so the object stays
    an LGBMClassifier / XGBClassifier (SHAP, booster_ and feature importances are unchanged). factor = 1 for
    "balanced" weights, i.e. no change.
    """
    if factor == 1:
        return
    raw = model.predict_proba

    def predict_proba(X, *args, **kwargs):
        p = raw(X, *args, **kwargs)[:, 1]
        odds = p / np.clip(1 - p, 1e-12, None) * factor
        q = odds / (1 + odds)
        return np.column_stack([1 - q, q])

    model.predict_proba = predict_proba
