"""
Visualize paired ground vs satellite data pooled across all configured
ground datasets for one gas, complementing the per-dataset pairing plots
produced by pair_selection_*.py.
"""

import argparse
from pathlib import Path

import xarray as xr

from local.config import load_config
from local.utils.fits import filter_valid_sigma
from local.utils.general import get_plots_dir
from local.utils.plots import (
    plot_paired_scatter_by_dataset,
    plot_paired_scatter_by_lat,
    plot_paired_scatter_by_lat_multiplot,
    plot_paired_timeseries,
)

PAIRED_DIR = Path("data/paired")


def load_paired_datasets(config: dict, gas: str) -> dict[str, xr.Dataset]:
    """Paired ground vs satellite data per configured ground dataset,
    filtered to points with valid sigma_ground -- needed for the
    uncertainty-based point opacity used in these plots.
    """
    result = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            result[name] = filter_valid_sigma(xr.open_dataset(path))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    paired_datasets = load_paired_datasets(config, gas)
    if not paired_datasets:
        print(f"No paired data available for {gas}, skipping")
        raise SystemExit(0)

    plots_dir = get_plots_dir(gas, "pairing")

    plot_paired_scatter_by_dataset(
        paired_datasets,
        gas,
        f"Paired ground vs satellite data, all datasets ({gas})",
        f"paired_scatter_by_dataset_{gas}",
        plots_dir,
    )
    plot_paired_scatter_by_lat(
        paired_datasets,
        gas,
        f"Paired ground vs satellite data by latitude, all datasets ({gas})",
        f"paired_scatter_by_lat_{gas}",
        plots_dir,
    )
    plot_paired_scatter_by_lat_multiplot(
        paired_datasets,
        gas,
        f"Paired ground vs satellite data by latitude, per dataset ({gas})",
        f"paired_scatter_by_lat_multiplot_{gas}",
        plots_dir,
    )
    plot_paired_timeseries(
        paired_datasets,
        gas,
        f"Ground and satellite x{gas} over time, all datasets combined ({gas})",
        f"paired_timeseries_{gas}",
        plots_dir,
    )
