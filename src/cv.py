"""Rolling time-based cross-validation shared by all models.

Each fold trains on earlier cutoffs and validates on a later one, with a gap of at
least HORIZON_DAYS so that training labels never look into the validation period
(see config.folds). Every model and every tuning trial goes through `time_cv`, so
comparisons are fair.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src import config
from src.evaluation import best_threshold
from src.models import fit_model


def time_cv(name: str, params: dict | None, data: pd.DataFrame, feature_cols: list[str],
            class_weight: str | None = None, seed: int | None = None):
    """Run all folds (class_weight, seed: see models.fit_model).

    Returns
    -------
    fold_scores : DataFrame, one row per fold (AUC, sizes, churn rate)
    oof : DataFrame of out-of-fold predictions (userId, cutoff, y, proba)
    """
    rows, oof = [], []
    for train_cutoffs, valid_cutoff in config.folds(sorted(data["cutoff"].unique())):
        tr = data[data["cutoff"].isin(train_cutoffs)]
        va = data[data["cutoff"] == valid_cutoff]
        model = fit_model(name, params, tr[feature_cols], tr["y"], class_weight, seed)
        proba = model.predict_proba(va[feature_cols])[:, 1]
        rows.append(
            {
                "valid_cutoff": valid_cutoff.date(),
                "n_train": len(tr),
                "n_valid": len(va),
                "valid_churn_rate": va["y"].mean(),
                "auc": roc_auc_score(va["y"], proba),
            }
        )
        oof.append(va[["userId", "cutoff", "y"]].assign(proba=proba))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def mean_auc(name: str, params: dict | None, data: pd.DataFrame, feature_cols: list[str],
             class_weight: str | None = None) -> float:
    """Objective for hyperparameter tuning (AUC is threshold-free, so less noisy than BA)."""
    fold_scores, _ = time_cv(name, params, data, feature_cols, class_weight)
    return float(fold_scores["auc"].mean())


def summarize(label: str, fold_scores: pd.DataFrame, oof: pd.DataFrame) -> dict:
    """One threshold chosen on all out-of-fold predictions, then BA per fold at that threshold."""
    thr, oof_ba = best_threshold(oof["y"], oof["proba"])
    fold_ba = [
        balanced_accuracy_score(g["y"], (g["proba"] >= thr).astype(int))
        for _, g in oof.groupby("cutoff")
    ]
    return {
        "model": label,
        "auc_mean": fold_scores["auc"].mean(),
        "auc_std": fold_scores["auc"].std(),
        "ba_mean": float(np.mean(fold_ba)),
        "ba_std": float(np.std(fold_ba, ddof=1)),
        "threshold": thr,
        "oof_ba": oof_ba,
    }
