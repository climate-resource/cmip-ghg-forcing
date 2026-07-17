"""
Plotting trends and locations for all flask observation stations from NOAA

"""

import argparse
import sys

from local.config import load_config
from local.processing.utils import get_noaa_flask_files, get_plots_dir
from local.processing.utils_plots import (
    plot_flask_trajectories,
    plot_station_locations,
    plot_trends,
    plot_zonal_trends,
)

parser = argparse.ArgumentParser()

parser.add_argument("--config", required=True)
parser.add_argument("--trends", action="store_true")
parser.add_argument("--locations", action="store_true")
parser.add_argument("--trajectories", action="store_true")
parser.add_argument("--zonal", action="store_true")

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

plots_dir = get_plots_dir(gas, "raw")

## Plot the trends in time of all datasets
if args.trends:
    plot_trends(
        flask_files,
        f"Trends of flask datasets for {gas}",
        f"NOAA_flask_trends_{gas}",
        flask=True,
        plots_dir=plots_dir,
    )


# Plot the locations of the flask stations as stationary
if args.locations:
    plot_station_locations(
        flask_files,
        "STATIONARY location of flask measurements",
        f"NOAA_flask_stationary_locations_{gas}",
        plots_dir=plots_dir,
        flask=True,
    )


# Plot the trajectories

if args.trajectories:
    plot_flask_trajectories(flask_files, gas, plots_dir=plots_dir)


# Plot the trends over latitude and time
# but how?
if args.zonal:
    plot_zonal_trends(
        flask_files,
        gas,
        f"NOAA_flasl_zonal_trends_{gas}",
        plots_dir=plots_dir,
        flask=True,
    )
