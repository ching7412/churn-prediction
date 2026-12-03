"""Model factory: every model is created and fitted the same way everywhere (03, 04, 05)."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

MODEL_NAMES = ["logreg", "lgbm", "xgb"]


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


def make_model(name: str, params: dict | None = None):
    """Untrained model with class imbalance handled."""
    params = params or {}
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
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    if name == "xgb":
        # scale_pos_weight is set in fit_model from the training labels.
        return XGBClassifier(
            tree_method="hist",
            eval_metric="auc",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f"unknown model {name!r}")


def fit_model(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series):
    model = make_model(name, params)
    if name == "xgb":
        model.set_params(scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
    model.fit(X, y)
    return model
