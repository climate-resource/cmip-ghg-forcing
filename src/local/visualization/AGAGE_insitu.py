"""
Plotting trends and locations for all ground based observation stations from AGAGE

"""

import argparse
import sys

from local.config import load_config
from local.processing.utils import get_agage_files, get_plots_dir
from local.processing.utils_plots import (
    plot_station_locations,
    plot_trends,
    plot_zonal_trends,
)

parser = argparse.ArgumentParser()

parser.add_argument("--config", required=True)
parser.add_argument("--trends", action="store_true")
parser.add_argument("--locations", action="store_true")
parser.add_argument("--zonal", action="store_true")

args = parser.parse_args()

config = load_config(args.config)
gas = config["gas"]

if "AGAGE" not in config["ground_datasets"]:
    print("AGAGE not in ground_datasets for this config, skipping")
    sys.exit(0)

gb_files = get_agage_files(gas)

if not gb_files:
    print(f"No AGAGE data available for {gas}, skipping")
    sys.exit(0)

plots_dir = get_plots_dir(gas, "raw")

# Plot the trends in time of all datasets
if args.trends:
    plot_trends(
        gb_files,
        f"Trends of ground based datasets for {gas}",
        f"AGAGE_gb_trends_{gas}",
        flask=False,
        plots_dir=plots_dir,
    )

if args.locations:
    plot_station_locations(
        gb_files,
        "Locations of AGAGE gb stations",
        f"AGAGE_gb_locations_{gas}",
        plots_dir=plots_dir,
    )


# Plot the trends over latitude and time
if args.zonal:
    plot_zonal_trends(
        gb_files,
        gas,
        f"AGAGE_gb_zonal_trends_{gas}",
        plots_dir=plots_dir,
    )
