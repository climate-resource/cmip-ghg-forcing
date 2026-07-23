"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from NOAA in-situ stations

"""

import argparse
import sys
from pathlib import Path

from local.config import load_config
from local.processing.utils import (
    collocate_ground_satellite,
    get_clean_sat_data,
    get_noaa_gb_files,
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

    if "NOAA_insitu" not in config["ground_datasets"]:
        print("NOAA_insitu not in ground_datasets for this config, skipping")
        sys.exit(0)

    noaa_files = get_noaa_gb_files(gas)

    if not noaa_files:
        print(f"No NOAA in-situ data available for {gas}, skipping")
        sys.exit(0)

    sat_data = get_clean_sat_data(gas)
    paired = collocate_ground_satellite(
        noaa_files,
        sat_data,
        gas,
        lat_attr="site_latitude",
        lon_attr="site_longitude",
        value_var="value",
        qc_filter=True,
        std_dev_var="value_std_dev",
        count_var="nvalue",
    )

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"NOAA_insitu_{gas}_paired.nc")

    plots_dir = get_plots_dir(gas, "pairing")

    plot_paired_scatter(
        paired,
        gas,
        "Paired ground vs satellite data (NOAA in-situ)",
        f"NOAA_insitu_paired_scatter_{gas}",
        plots_dir=plots_dir,
    )
    plot_paired_map(
        paired,
        gas,
        "Paired satellite data (NOAA in-situ)",
        f"NOAA_insitu_paired_map_{gas}",
        plots_dir=plots_dir,
    )
