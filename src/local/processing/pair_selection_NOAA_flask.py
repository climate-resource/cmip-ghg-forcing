"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from NOAA flask sampling.

Flask samples are collected from moving ships, so unlike the fixed
ground stations, each observation is collocated using its own
lat/lon rather than a single per-station coordinate.

"""

import argparse
import sys
from pathlib import Path

from local.config import load_config
from local.processing.utils import (
    collocate_flask_ground_satellite,
    get_clean_sat_data,
    get_noaa_flask_files,
    get_plots_dir,
)
from local.processing.utils_plots import plot_paired_map, plot_paired_scatter

PAIRED_DIR = Path("data/paired")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    if "NOAA_flask" not in config["ground_datasets"]:
        print("NOAA_flask not in ground_datasets for this config, skipping")
        sys.exit(0)

    flask_files = get_noaa_flask_files(gas)

    if not flask_files:
        print(f"No NOAA flask data available for {gas}, skipping")
        sys.exit(0)

    sat_data = get_clean_sat_data(gas)
    paired = collocate_flask_ground_satellite(flask_files, sat_data, gas)

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"NOAA_flask_{gas}_paired.nc")

    plots_dir = get_plots_dir(gas, "pairing")

    plot_paired_scatter(
        paired,
        gas,
        "Paired ground vs satellite data (NOAA flask)",
        f"NOAA_flask_paired_scatter_{gas}",
        plots_dir=plots_dir,
    )
    plot_paired_map(
        paired,
        gas,
        "Paired satellite data (NOAA flask)",
        f"NOAA_flask_paired_map_{gas}",
        plots_dir=plots_dir,
    )
