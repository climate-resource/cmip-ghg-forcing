"""
Apply each configured fit's persisted result to the full OBS4MIPs satellite grid.

For every fit in config["fits"], loads the FitResult that fit's own
fit_<name>.py run already fit (on all available paired data) and
persisted to data/fits/<gas>/<fit_name>.pkl -- see
local.processing.utils_fits.save_fit_result for why that fit is done
once, there, rather than here. This script just applies the loaded
predict() to the full satellite dataset, saves the scaled result with
fit metadata attached, and plots the scaled-vs-original diff.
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
from local.processing.utils import (
    EVAL_DIR,
    get_clean_sat_data,
    get_plots_dir,
    get_sat_filename_stem,
)
from local.processing.utils_fits import get_fits_dir

SCALED_DIR = Path("data/scaled")


def apply_fit_to_grid(predict_fn, params, sat_da: xr.DataArray) -> xr.DataArray:
    """Apply a fit's predict() to the full satellite grid.

    predict() is written for flat "points"-dimensioned paired data, so the
    grid is stacked into that same shape (matching collocate_ground_satellite),
    predicted on only the finite points (sklearn models reject NaN input),
    then unstacked back into (time, lat, lon). The "points" multi-index is
    kept intact (unlike collocate_ground_satellite, which resets it) since
    unstack() needs it to reconstruct the grid.
    """
    full = xr.Dataset({"satellite": sat_da}).stack(points=("time", "lat", "lon"))

    valid_idx = np.flatnonzero(np.isfinite(full["satellite"].to_numpy()))
    predicted = predict_fn(*params, full.isel(points=valid_idx))

    scaled_flat = np.full(full.sizes["points"], np.nan)
    scaled_flat[valid_idx] = predicted

    return xr.DataArray(scaled_flat, dims="points", coords={"points": full["points"]}).unstack("points")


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


def plot_diff(scaled_da: xr.DataArray, sat_da: xr.DataArray, gas: str, fit_name: str, plots_dir: Path):
    """Zonal-mean-over-time plot of scaled minus original, same style as the raw OBS4MIPs zonal plot."""
    diff = scaled_da - sat_da
    diff.mean("lon").plot()
    plt.title(f"x{gas} scaled - original zonal mean ({fit_name})")
    save_file = f"OBS4MIPs_diff_{fit_name}_{gas}"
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

    scaled_dir = SCALED_DIR / gas
    scaled_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = get_plots_dir(gas, "scaling")

    for fit_name in config["fits"]:
        artifact_path = get_fits_dir(gas) / f"{fit_name}.pkl"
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
        output.attrs["fit_name"] = fit_name
        output.attrs["fit_description"] = result.description
        output.attrs["fit_generated"] = result.generated
        output.attrs["gas"] = gas
        output.attrs["scaling_generated"] = datetime.now(timezone.utc).isoformat()
        for key, value in get_test_metrics(gas, fit_name).items():
            output.attrs[key] = value

        output_path = scaled_dir / f"{get_sat_filename_stem(gas)}_{fit_name.upper()}_FIT.nc"
        output.to_netcdf(output_path)
        print(f"Scaled data saved to {output_path}")

        plot_diff(scaled_da, sat_da, gas, fit_name, plots_dir)
