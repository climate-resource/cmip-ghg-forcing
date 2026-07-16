"""
Shared train/test split and evaluation utilities for the fit_*.py scripts.

Every fit script splits its paired data the same way and reports the
same metrics, so results are directly comparable across fit types.
"""

import numpy as np
import xarray as xr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

RANDOM_STATE = 0


def split_paired(paired: xr.Dataset, test_size: float = 0.2):
    """Split a paired dataset's points into train/test subsets.

    Uses a fixed random_state so every fit script splits the same way.
    """
    n = paired.sizes["points"]
    train_idx, test_idx = train_test_split(
        np.arange(n), test_size=test_size, random_state=RANDOM_STATE
    )
    return paired.isel(points=train_idx), paired.isel(points=test_idx)


def evaluate(y_true, y_pred, weight):
    """Weighted RMSE, R2 and MAE -- the shared metrics for all fits."""
    return {
        "rmse": root_mean_squared_error(y_true, y_pred, sample_weight=weight),
        "r2": r2_score(y_true, y_pred, sample_weight=weight),
        "mae": mean_absolute_error(y_true, y_pred, sample_weight=weight),
    }


def print_metrics(name: str, metrics: dict):
    """Consistent one-line metric printout."""
    print(
        f"  {name}: RMSE={metrics['rmse']:.3e}  "
        f"R2={metrics['r2']:.4f}  MAE={metrics['mae']:.3e}"
    )
