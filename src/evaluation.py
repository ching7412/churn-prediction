"""Metric and threshold helpers."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def best_threshold(y_true, proba, grid=None) -> tuple[float, float]:
    """Return (threshold, balanced_accuracy) maximising balanced accuracy."""
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)
    scores = [balanced_accuracy_score(y_true, (proba >= t).astype(int)) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])
