"""
Shared train/test split and evaluation utilities for the fit_*.py scripts.

Every fit script splits its paired data the same way and reports the
same metrics, so results are directly comparable across fit types.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cloudpickle
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

RANDOM_STATE = 0

FITS_DIR = Path("data/fits")


def get_fits_dir(gas: str) -> Path:
    """Return data/fits/<gas>/, creating it if missing."""
    fits_dir = FITS_DIR / gas
    fits_dir.mkdir(parents=True, exist_ok=True)
    return fits_dir


def _as_tuple(x):
    """Normalize a fit_*() return value (scalar, model, or tuple) to a tuple."""
    return x if isinstance(x, tuple) else (x,)


@dataclass
class FitResult:
    """A fitted model, ready to be applied to new data without re-fitting.

    Pickled to data/fits/<gas>/<fit_name>.pkl by save_fit_result() and
    loaded back by the scaling step -- see save_fit_result()'s docstring
    for the full rationale.
    """

    fit_name: str
    gas: str
    params: tuple
    predict: Callable
    description: str
    n_points: int
    generated: str


def save_fit_result(  # noqa: PLR0913
    gas: str,
    fit_name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    describe_fn: Callable,
    combined_paired: xr.Dataset,
) -> FitResult:
    """Fit once on all available paired data and persist the result.

    Every fit_*.py script already fits on a train split for honest
    evaluation (see evaluate()/split_paired() above). That fitted model
    is deliberately *not* what gets used for production scaling, since
    throwing away a test split's worth of data would make the final
    scaled product worse for no reason -- production scaling should use
    every paired point available.

    So this performs that second, full-data fit exactly once, right
    here in the fit step, and writes it to
    data/fits/<gas>/<fit_name>.pkl as a FitResult. The scaling step
    (scale_satellite_data.py) then just loads this file -- it no longer
    needs to import fit_*.py modules or know how to call their fit
    functions at all, which is the whole point: adding a new fit no
    longer means also editing the scaling script.

    predict_fn is pickled with cloudpickle rather than the standard
    library's pickle. fit_<name>.py scripts are run directly
    (`python3 fit_linear.py`), which makes Python treat them as module
    "__main__" -- plain pickle would then only store "look up predict
    in module __main__", which fails to resolve in any other process
    (e.g. when scale_satellite_data.py loads the file back). cloudpickle
    detects that predict_fn isn't in a normally-importable module and
    serializes its actual code instead of a by-name reference, so it
    unpickles correctly regardless of how the fit script was invoked.
    """
    params = _as_tuple(fit_fn(combined_paired))
    result = FitResult(
        fit_name=fit_name,
        gas=gas,
        params=params,
        predict=predict_fn,
        description=describe_fn(params),
        n_points=combined_paired.sizes["points"],
        generated=datetime.now(timezone.utc).isoformat(),
    )
    with (get_fits_dir(gas) / f"{fit_name}.pkl").open("wb") as f:
        cloudpickle.dump(result, f)
    return result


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
    line = (
        f"  {name}: RMSE={metrics['rmse']:.3e}  "
        f"R2={metrics['r2']:.4f}  MAE={metrics['mae']:.3e}"
    )
    if "chi2_red" in metrics:
        line += f"  chi2_red={metrics['chi2_red']:.3f}"
    print(line)


def filter_valid_sigma(paired: xr.Dataset):
    """Drop points without a usable (finite, positive) sigma_ground.

    Points with missing, zero, or negative ground measurement
    uncertainty can't be inverse-variance weighted.
    """
    sigma = paired["sigma_ground"]
    valid = np.isfinite(sigma) & (sigma > 0)
    return paired.where(valid, drop=True)


def compute_fit_weight(paired: xr.Dataset):
    """weight / sigma_ground**2.

    Combines the existing coverage weight (fraction of the month
    sampled) with inverse-variance weighting from the ground
    measurement uncertainty.
    """
    return paired["weight"] / paired["sigma_ground"] ** 2


def reduced_chi_squared(residual, sigma_ground, n_params: int) -> float:
    """Chi-squared of residuals against sigma_ground, normalized by degrees of freedom.

    ~1 means sigma_ground is well-calibrated for this model; >>1 flags
    either underestimated uncertainty or unmodeled structure; <<1 flags
    overestimated uncertainty.
    """
    residual = np.asarray(residual)
    sigma_ground = np.asarray(sigma_ground)
    return float(np.sum((residual / sigma_ground) ** 2) / (len(residual) - n_params))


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
