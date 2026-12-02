"""Regression metrics (pure functions, no bus, no I/O).

Shared by the Evaluator (authoritative CV decision) and the sklearn adapter
(per-model CV ranking and the single hold-out measurement).  The classification
paths never call this module.

Decision metric: R² (coefficient of determination).  0 means "no better than
predicting the mean", 1 is perfect, it can be negative.  RMSE and MAE are
reported in the target unit.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

METRIC = "r2"
METRIC_LABEL = "R²"
# R² <= 0: not better than the mean → recommendation "non_exploitable".
MIN_USABLE_R2 = 0.0


def regression_metrics(y_true, y_pred) -> dict:
    """Return ``{r2, rmse, mae}`` for two aligned numeric sequences."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "mae": float(mean_absolute_error(y, p)),
    }


def target_stats(y) -> dict:
    """Simple statistics of the (training) target, to situate RMSE/MAE."""
    values = np.asarray(y, dtype=float)
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std()),
    }
