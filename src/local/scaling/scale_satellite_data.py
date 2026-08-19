"""
Apply each configured fit's persisted result to the full OBS4MIPs satellite grid.

For every fit in expand_fit_names(config), loads the FitResult from

data/fits/<gas>/<fit_name>.pkl

then applies the loaded predict() to the full satellite dataset,
saves the scaled result with fit metadata attached,
and plots the scaled-vs-original diff.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

from local.config import load_config
from local.utils.fits import (
    RANDOM_STATE,
    expand_fit_names,
    filter_valid_sigma,
    get_fits_dir,
)
from local.utils.general import (
    EVAL_DIR,
    get_clean_sat_data,
    get_plots_dir,
    get_sat_filename_stem,
)

SCALED_DIR = Path("data/scaled")
PAIRED_DIR = Path("data/paired")


def apply_fit_to_grid(predict_fn, params, sat_da: xr.DataArray) -> xr.DataArray:
    """Apply a fit's predict() to the full satellite grid."""
    full = xr.Dataset({"satellite": sat_da}).stack(points=("time", "lat", "lon"))

    valid_idx = np.flatnonzero(np.isfinite(full["satellite"].to_numpy()))
    predicted = predict_fn(*params, full.isel(points=valid_idx))

    scaled_flat = np.full(full.sizes["points"], np.nan)
    scaled_flat[valid_idx] = predicted

    return xr.DataArray(
        scaled_flat, dims="points", coords={"points": full["points"]}
    ).unstack("points")


def apply_fit_ensemble_to_grid(
    predict_fn,
    param_samples: list[tuple],
    sat_da: xr.DataArray,
    sat_stderr_da: xr.DataArray,
    rng: np.random.Generator,
) -> xr.DataArray:
    """Monte Carlo standard deviation of the scaled grid.

    For each bootstrap-refit param set in param_samples, perturbs the
    grid's own satellite value by its retrieval uncertainty
    (x{gas}_stderr) and applies predict(). Accumulates the running
    mean/variance across trials with Welford's algorithm rather than
    holding every trial's full grid in memory, then returns the
    resulting per-point standard deviation: the propagated uncertainty
    on the scaled output. Points with a missing retrieval uncertainty
    get no injected noise (treated as 0), rather than propagating NaN.
    """
    full = xr.Dataset({"satellite": sat_da, "stderr": sat_stderr_da}).stack(
        points=("time", "lat", "lon")
    )
    valid_idx = np.flatnonzero(np.isfinite(full["satellite"].to_numpy()))
    valid = full.isel(points=valid_idx)
    stderr = np.nan_to_num(valid["stderr"].to_numpy())

    n_samples = len(param_samples)
    mean = np.zeros(len(valid_idx))
    m2 = np.zeros(len(valid_idx))

    for i, params in enumerate(param_samples, start=1):
        noisy_satellite = valid["satellite"].to_numpy() + rng.normal(0, stderr)
        trial = valid.assign(satellite=("points", noisy_satellite))
        predicted = predict_fn(*params, trial)

        delta = predicted - mean
        mean += delta / i
        m2 += delta * (predicted - mean)

    if n_samples > 1:
        std = np.sqrt(m2 / (n_samples - 1))
    else:
        std = np.full(len(valid_idx), np.nan)

    std_flat = np.full(full.sizes["points"], np.nan)
    std_flat[valid_idx] = std

    return xr.DataArray(
        std_flat, dims="points", coords={"points": full["points"]}
    ).unstack("points")


def get_test_metrics(gas: str, fit_name: str) -> dict:
    """rmse/r2/mae for this fit's "all datasets combined" test split, if available."""
    path = EVAL_DIR / gas / f"{fit_name}.csv"
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    row = df[(df["dataset"] == "all datasets combined") & (df["split"] == "test")]
    if row.empty:
        return {}

    return {
        "eval_test_rmse": float(row["rmse"].iloc[0]),
        "eval_test_r2": float(row["r2"].iloc[0]),
        "eval_test_mae": float(row["mae"].iloc[0]),
    }


def plot_diff(
    scaled_da: xr.DataArray,
    sat_da: xr.DataArray,
    gas: str,
    fit_name: str,
    plots_dir: Path,
):
    """Zonal-mean-over-time plot of scaled minus original, matching the raw plot."""
    diff = scaled_da - sat_da
    diff.mean("lon").plot()
    plt.title(f"x{gas} scaled - original zonal mean ({fit_name})")
    save_file = f"OBS4MIPs_diff_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_uncertainty_comparison(
    scaled_stderr_da: xr.DataArray,
    sat_stderr_da: xr.DataArray,
    gas: str,
    fit_name: str,
    plots_dir: Path,
):
    """Compare the satellite's native uncertainty to the Monte
    Carlo-propagated scaled uncertainty: zonal-mean difference (matching
    plot_diff's layout), and both global means over time on one plot.
    """
    diff = scaled_stderr_da - sat_stderr_da
    diff.mean("lon").plot()
    plt.title(f"x{gas} scaled - satellite uncertainty, zonal mean ({fit_name})")
    zonal_file = f"OBS4MIPs_uncertainty_zonal_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{zonal_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{zonal_file}")

    sat_stderr_da.mean(("lat", "lon")).plot(label="satellite native uncertainty")
    scaled_stderr_da.mean(("lat", "lon")).plot(label="scaled uncertainty (Monte Carlo)")
    plt.title(f"x{gas} global mean uncertainty over time ({fit_name})")
    plt.ylabel(f"x{gas} uncertainty")
    plt.legend()
    trend_file = f"OBS4MIPs_uncertainty_trend_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{trend_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{trend_file}")


def plot_satellite_uncertainty_trend(
    sat_stderr_da: xr.DataArray, gas: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of the satellite's native uncertainty.

    Fit-independent, so this is generated once per gas rather than once
    per fit (see plot_uncertainty_comparison for the version overlaid
    with a specific fit's scaled uncertainty).
    """
    sat_stderr_da.mean(("lat", "lon")).plot()
    plt.title(f"Satellite x{gas} uncertainty, global mean over time")
    plt.ylabel(f"x{gas}_stderr")
    save_file = f"OBS4MIPs_uncertainty_trend_satellite_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_scaled_uncertainty_trend(
    scaled_stderr_da: xr.DataArray, gas: str, fit_name: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of one fit's scaled uncertainty."""
    scaled_stderr_da.mean(("lat", "lon")).plot()
    plt.title(f"Scaled x{gas} uncertainty, global mean over time ({fit_name})")
    plt.ylabel(f"x{gas}_scaled_stderr")
    save_file = f"OBS4MIPs_uncertainty_trend_scaled_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def load_combined_sigma_ground(config: dict, gas: str) -> xr.DataArray | None:
    """sigma_ground pooled across every configured ground dataset, filtered
    the same way filter_valid_sigma does for the std_weight fits -- i.e.
    the ground-side uncertainty that actually went into their Monte Carlo
    ensembles. None if no paired data is available.
    """
    frames = []
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            frames.append(xr.open_dataset(path))
    if not frames:
        return None

    combined = filter_valid_sigma(xr.concat(frames, dim="points"))
    return combined["sigma_ground"]


def plot_ground_uncertainty_trend(
    sigma_ground: xr.DataArray, gas: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of ground measurement uncertainty,
    pooled across all paired ground datasets (see load_combined_sigma_ground).
    """
    df = pd.DataFrame(
        {
            "time": sigma_ground["time"].to_numpy(),
            "sigma_ground": sigma_ground.to_numpy(),
        }
    )
    monthly_mean = df.groupby("time")["sigma_ground"].mean().sort_index()
    monthly_mean.plot()
    plt.title(f"Ground-based x{gas} uncertainty, global mean over time (all datasets)")
    plt.ylabel("sigma_ground")
    save_file = f"paired_uncertainty_trend_ground_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    sat_data = get_clean_sat_data(gas)
    sat_da = sat_data[f"x{gas}"]
    sat_stderr_da = sat_data[f"x{gas}_stderr"]
    rng = np.random.default_rng(RANDOM_STATE)

    scaled_dir = SCALED_DIR / gas
    scaled_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = get_plots_dir(gas, "scaling")
    fits_dir = get_fits_dir(gas)
    sat_file_stem = get_sat_filename_stem(gas)
    any_mc = False

    for fit_name in expand_fit_names(config):
        artifact_path = fits_dir / f"{fit_name}.pkl"
        if not artifact_path.exists():
            print(
                f"No persisted fit at {artifact_path}, "
                f"run `make fit` first, skipping {fit_name}"
            )
            continue

        with artifact_path.open("rb") as f:
            result = cloudpickle.load(f)
        scaled_da = apply_fit_to_grid(result.predict, result.params, sat_da)

        output = sat_data.copy()
        output[f"x{gas}"] = scaled_da
        if result.param_samples:
            scaled_stderr_da = apply_fit_ensemble_to_grid(
                result.predict, result.param_samples, sat_da, sat_stderr_da, rng
            )
            output[f"x{gas}_scaled_stderr"] = scaled_stderr_da
        output.attrs["fit_name"] = fit_name
        output.attrs["fit_description"] = result.description
        output.attrs["fit_generated"] = result.generated
        output.attrs["gas"] = gas
        output.attrs["scaling_generated"] = datetime.now(timezone.utc).isoformat()
        for key, value in get_test_metrics(gas, fit_name).items():
            output.attrs[key] = value

        output_path = scaled_dir / f"{sat_file_stem}_{fit_name.upper()}_FIT.nc"
        output.to_netcdf(output_path)
        print(f"Scaled data saved to {output_path}")

        plot_diff(scaled_da, sat_da, gas, fit_name, plots_dir)
        if result.param_samples:
            any_mc = True
            plot_uncertainty_comparison(
                scaled_stderr_da, sat_stderr_da, gas, fit_name, plots_dir
            )
            plot_scaled_uncertainty_trend(scaled_stderr_da, gas, fit_name, plots_dir)

    if any_mc:
        plot_satellite_uncertainty_trend(sat_stderr_da, gas, plots_dir)
        sigma_ground = load_combined_sigma_ground(config, gas)
        if sigma_ground is not None:
            plot_ground_uncertainty_trend(sigma_ground, gas, plots_dir)
