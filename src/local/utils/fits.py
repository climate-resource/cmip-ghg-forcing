"""
Shared train/test split and evaluation utilities for the fit_*.py scripts.

Every fit script splits its paired data the same way and reports the
same metrics, so results are directly comparable across fit types.
"""

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from local.utils.fit_types import FitResult, WeightStrategy

RANDOM_STATE = 0

FITS_DIR = Path("data/fits")


def check_valid_fit_name(fit_name: str, config: dict) -> None:
    """Exit early if fit_name isn't configured to run for this gas."""
    if fit_name not in config["fits"]:
        print(f"{fit_name} not in fits for this config, skipping")
        raise SystemExit(0)


def get_paired_datasets(FIT_NAME, PAIRED_DIR, config, gas):
    """Get all paired datasets in the config. Returns dictionary"""
    paired_datasets = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            paired_datasets[name] = xr.open_dataset(path)
        else:
            print(f"No paired data at {path}, skipping {name}")

    if not paired_datasets:
        print(f"No paired data available for {gas}, skipping {FIT_NAME} fit")
        raise SystemExit(0)
    return paired_datasets


def get_fits_dir(gas: str) -> Path:
    """Return data/fits/<gas>/, creating it if missing."""
    fits_dir = FITS_DIR / gas
    fits_dir.mkdir(parents=True, exist_ok=True)
    return fits_dir


def _as_tuple(x):
    """Normalize a fit_*() return value (scalar, model, or tuple) to a tuple."""
    return x if isinstance(x, tuple) else (x,)


def split_paired(paired: xr.Dataset, test_size: float = 0.2):
    """Split a paired dataset's points into train/test subsets.

    Uses a fixed random_state so every fit script splits the same way.
    """
    n = paired.sizes["points"]
    train_idx, test_idx = train_test_split(
        np.arange(n), test_size=test_size, random_state=RANDOM_STATE
    )
    return paired.isel(points=train_idx), paired.isel(points=test_idx)


def evaluate(  # noqa: PLR0913
    y_true, y_pred, weight, sigma_ground=None, sigma_satellite=None, n_params=None
):
    """Weighted RMSE, R2 and MAE -- the shared metrics for all fits.

    If sigma_ground is given (along with n_params, the number of fitted
    parameters), also includes chi2_red: residuals measured against
    sigma_ground alone, normalized by the degrees of freedom (see
    reduced_chi_squared). If sigma_satellite is given too, also includes
    chi2_red_sat: the same, but against sigma_ground and sigma_satellite
    combined in quadrature -- since the regression's predictor
    (satellite) has retrieval uncertainty of its own, not just the
    target (ground).
    """
    metrics = {
        "rmse": root_mean_squared_error(y_true, y_pred, sample_weight=weight),
        "r2": r2_score(y_true, y_pred, sample_weight=weight),
        "mae": mean_absolute_error(y_true, y_pred, sample_weight=weight),
    }
    if sigma_ground is not None:
        metrics["chi2_red"] = reduced_chi_squared(
            y_true - y_pred, sigma_ground, n_params
        )
        if sigma_satellite is not None:
            sigma_combined = np.sqrt(
                np.asarray(sigma_ground) ** 2 + np.asarray(sigma_satellite) ** 2
            )
            metrics["chi2_red_sat"] = reduced_chi_squared(
                y_true - y_pred, sigma_combined, n_params
            )
    return metrics


def print_metrics(name: str, metrics: dict):
    """Consistent one-line metric printout."""
    line = (
        f"  {name}: RMSE={metrics['rmse']:.3e}  "
        f"R2={metrics['r2']:.4f}  MAE={metrics['mae']:.3e}"
    )
    if "chi2_red" in metrics:
        line += f"  chi2_red={metrics['chi2_red']:.3f}"
    if "chi2_red_sat" in metrics:
        line += f"  chi2_red_sat={metrics['chi2_red_sat']:.3f}"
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
    """Weight / sigma_ground**2.

    Combines the existing coverage weight (fraction of the month
    sampled) with inverse-variance weighting from the ground
    measurement uncertainty.
    """
    return paired["weight"] / paired["sigma_ground"] ** 2


def compute_std_weight(paired: xr.Dataset):
    """1 / sigma_ground**2, ignoring the coverage weight entirely.

    Pure inverse-variance weighting -- unlike unc_weight, a
    partially-sampled flask month isn't downweighted relative to a
    fully-sampled one, only measurement uncertainty matters.
    """
    return 1.0 / paired["sigma_ground"] ** 2


def weight_to_alpha(weight) -> np.ndarray:
    """Scale a fit weight array to [0, 1] for use as scatter-plot opacity.

    Coverage weights are already capped at 1, but unc_weight weights
    (weight / sigma_ground**2) are unbounded, so both are divided by
    their own max: the most-weighted point is always fully opaque, and
    plots stay comparable across weight strategies.
    """
    weight = np.asarray(weight)
    return weight / np.nanmax(weight)


WEIGHT_STRATEGIES: dict[str, WeightStrategy] = {
    "coverage": WeightStrategy(
        suffix="",
        label_suffix="",
        filter=lambda paired: paired,
        apply_weight=lambda paired: paired["weight"].to_numpy(),
        report_chi2=False,
    ),
    "unc_weight": WeightStrategy(
        suffix="_unc_weight",
        label_suffix=" (uncertainty-weighted)",
        filter=filter_valid_sigma,
        apply_weight=lambda paired: compute_fit_weight(paired).to_numpy(),
        report_chi2=True,
    ),
    "std_weight": WeightStrategy(
        suffix="_std_weight",
        label_suffix=" (std-weighted, no coverage)",
        filter=filter_valid_sigma,
        apply_weight=lambda paired: compute_std_weight(paired).to_numpy(),
        report_chi2=True,
    ),
}


def fit_name_for(base_name: str, weight_strategy: str) -> str:
    """e.g. ("linear", "unc_weight") -> "linear_unc_weight"."""
    return base_name + WEIGHT_STRATEGIES[weight_strategy].suffix


def split_fit_name(fit_name: str) -> tuple[str, str]:
    """Inverse of fit_name_for: an expanded fit_name -> (base_name, weight_strategy).

    Names with no recognized weight-strategy suffix (e.g. "ml") are
    treated as "coverage", which has an empty suffix.
    """
    for key, strategy in WEIGHT_STRATEGIES.items():
        if strategy.suffix and fit_name.endswith(strategy.suffix):
            return fit_name[: -len(strategy.suffix)], key
    return fit_name, "coverage"


def expand_fit_names(config: dict) -> list[str]:
    """Every exact fit_name config["fits"] produces once expanded by weight strategy.

    "ml" has no weight-strategy variants (see fit_ml.py) and expands to
    itself; every other configured fit expands to one name per entry in
    config["weight_strategies"].
    """
    strategies = config.get("weight_strategies", list(WEIGHT_STRATEGIES))
    names = []
    for base_name in config["fits"]:
        if base_name == "ml":
            names.append(base_name)
        else:
            names.extend(fit_name_for(base_name, s) for s in strategies)
    return names


def bootstrap_params(
    fit_fn: Callable, paired: xr.Dataset, n_iterations: int, rng: np.random.Generator
) -> list[tuple]:
    """Refit n_iterations times on resampled, noise-perturbed paired data.

    Each trial resamples points with replacement, then adds Gaussian
    noise to "ground" and "satellite" drawn from sigma_ground/
    sigma_satellite -- so the resulting spread of params captures both
    the paired sample's finite size and each measurement's own
    uncertainty. Requires valid sigma_ground/sigma_satellite, so paired
    is filtered the same way filter_valid_sigma does for the
    unc_weight/std_weight strategies first.
    """
    paired = filter_valid_sigma(paired)
    valid_sat_sigma = np.isfinite(paired["sigma_satellite"])
    paired = paired.where(valid_sat_sigma, drop=True)
    n = paired.sizes["points"]

    samples = []
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        trial = paired.isel(points=idx)
        noisy = trial.copy()
        noisy["ground"] = trial["ground"] + rng.normal(0, trial["sigma_ground"])
        noisy["satellite"] = trial["satellite"] + rng.normal(
            0, trial["sigma_satellite"]
        )
        samples.append(_as_tuple(fit_fn(noisy)))
    return samples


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
    """Write one row per (dataset, split) to <eval_dir>/<fit_name>.csv."""
    df = pd.DataFrame(rows)
    df.insert(0, "fit_name", fit_name)
    df.insert(1, "gas", gas)
    df.to_csv(eval_dir / f"{fit_name}.csv", index=False)


def build_eval_rows(
    name: str,
    train: xr.Dataset,
    train_metrics: dict,
    test: xr.Dataset,
    test_metrics: dict,
):
    """Train/test row-dicts for one dataset, ready to hand to save_eval_csv."""
    train_row = {
        "dataset": name,
        "split": "train",
        "n_points": train.sizes["points"],
        **train_metrics,
    }
    test_row = {
        "dataset": name,
        "split": "test",
        "n_points": test.sizes["points"],
        **test_metrics,
    }
    return train_row, test_row


def run_all_datasets(  # noqa: PLR0913
    fit_name: str,
    gas: str,
    paired_datasets: dict,
    plots_dir: Path,
    eval_dir: Path,
    validation_fit,
    combined_kwargs: dict | None = None,
):
    """Run validation_fit on each dataset plus the combined pool and save metrics."""
    rows = []
    for name, paired in paired_datasets.items():
        rows.extend(
            validation_fit(paired, gas, name, f"fit_{fit_name}_{name}_{gas}", plots_dir)
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    rows.extend(
        validation_fit(
            combined,
            gas,
            "all datasets combined",
            f"fit_{fit_name}_all_{gas}",
            plots_dir,
            **(combined_kwargs or {}),
        )
    )

    save_eval_csv(eval_dir, fit_name, gas, rows)


def final_fit(  # noqa: PLR0913, PLR0917
    gas: str,
    fit_name: str,
    fit_fn: Callable,
    predict_fn: Callable,
    describe_fn: Callable,
    combined_paired: xr.Dataset,
    n_bootstrap: int = 0,
) -> FitResult:
    """Fit once on all available paired data and pickles the result.

    NOTE: predict_fn is pickled with cloudpickle rather than the
    standard library's pickle. fit_<name>.py scripts are run directly
    (`python3 fit_linear.py`), which makes Python treat them as module
    "__main__" -- plain pickle would then only store "look up predict
    in module __main__", which fails to resolve in any other process
    (e.g. when scale_satellite_data.py loads the file back). cloudpickle
    detects that predict_fn isn't in a normally-importable module and
    serializes its actual code instead of a by-name reference, so it
    unpickles correctly regardless of how the fit script was invoked.

    If n_bootstrap > 0, also runs bootstrap_params to attach a
    param_samples ensemble to the result, letting downstream code (e.g.
    scale_satellite_data.py) propagate this uncertainty onto the scaled
    output via Monte Carlo.
    """
    params = _as_tuple(fit_fn(combined_paired))

    param_samples = None
    if n_bootstrap:
        rng = np.random.default_rng(RANDOM_STATE)
        param_samples = bootstrap_params(fit_fn, combined_paired, n_bootstrap, rng)

    result = FitResult(
        fit_name=fit_name,
        gas=gas,
        params=params,
        predict=predict_fn,
        description=describe_fn(params),
        n_points=combined_paired.sizes["points"],
        generated=datetime.now(timezone.utc).isoformat(),
        param_samples=param_samples,
    )
    with (get_fits_dir(gas) / f"{fit_name}.pkl").open("wb") as f:
        cloudpickle.dump(result, f)
    return result
