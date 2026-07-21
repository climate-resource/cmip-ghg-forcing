"""
Shared train/test split and evaluation utilities for the fit_*.py scripts.

Every fit script splits its paired data the same way and reports the
same metrics, so results are directly comparable across fit types.
"""

from pathlib import Path

import numpy as np
import pandas as pd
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


def save_eval_csv(eval_dir: Path, fit_name: str, gas: str, rows: list[dict]) -> None:
    """Write one row per (dataset, split) to results/eval/<gas>/<fit_name>.csv."""
    df = pd.DataFrame(rows)
    df.insert(0, "fit_name", fit_name)
    df.insert(1, "gas", gas)
    df.to_csv(eval_dir / f"{fit_name}.csv", index=False)


def build_eval_rows(name: str, train: xr.Dataset, train_metrics: dict, test: xr.Dataset, test_metrics: dict):
    """Train/test row-dicts for one dataset, ready to hand to save_eval_csv."""
    train_row = {"dataset": name, "split": "train", "n_points": train.sizes["points"], **train_metrics}
    test_row = {"dataset": name, "split": "test", "n_points": test.sizes["points"], **test_metrics}
    return train_row, test_row


def run_all_datasets(  # noqa: PLR0913
    fit_name: str,
    gas: str,
    paired_datasets: dict,
    plots_dir: Path,
    eval_dir: Path,
    fit_and_report,
    combined_kwargs: dict | None = None,
):
    """Run fit_and_report on each dataset plus the combined pool, and save metrics.

    Every fit_*.py script runs the same way: once per ground dataset, once
    more on all of them pooled together, then persists the returned metric
    rows. This shares that control flow so each script only has to define
    its own fit_and_report().
    """
    rows = []
    for name, paired in paired_datasets.items():
        rows.extend(fit_and_report(paired, gas, name, f"fit_{fit_name}_{name}_{gas}", plots_dir))

    combined = xr.concat(paired_datasets.values(), dim="points")
    rows.extend(
        fit_and_report(
            combined,
            gas,
            "all datasets combined",
            f"fit_{fit_name}_all_{gas}",
            plots_dir,
            **(combined_kwargs or {}),
        )
    )

    save_eval_csv(eval_dir, fit_name, gas, rows)
