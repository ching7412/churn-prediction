"""Model factory: every model is created and fitted the same way everywhere (03, 04, 05)."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

MODEL_NAMES = ["logreg", "lgbm", "xgb"]


def _log1p(X):
    # Count features are heavy-tailed; only the linear model needs this.
    return np.log1p(np.clip(X, 0, None))


def make_model(name: str, params: dict | None = None):
    """Untrained model with class imbalance handled."""
    params = params or {}
    if name == "logreg":
        return make_pipeline(
            FunctionTransformer(_log1p),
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
