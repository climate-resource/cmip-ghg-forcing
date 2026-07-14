"""
Plotting trends and locations for all flask observation stations from NOAA

"""
import argparse

from local.processing.utils import get_noaa_flask_files
from local.processing.utils_plots import (
    plot_flask_trajectories,
    plot_station_locations,
    plot_trends,
    plot_zonal_trends,
)

parser = argparse.ArgumentParser()

parser.add_argument("--gas")
parser.add_argument("--trends", action="store_true")
parser.add_argument("--locations", action="store_true")
parser.add_argument("--trajectories", action="store_true")
parser.add_argument("--zonal", action="store_true")

args = parser.parse_args()

gas = args.gas

flask_files = get_noaa_flask_files(gas)

## Plot the trends in time of all datasets
if args.trends:
    plot_trends(flask_files,
            f"Trends of flask datasets for {gas}",
            f"NOAA_flask_trends_{gas}",
            flask = True)


# Plot the locations of the flask stations as stationary
if args.locations:
    plot_station_locations(
        flask_files,
        'STATIONARY location of flask measurements',
        f"NOAA_flask_stationary_locations_{gas}",
        flask = True)


# Plot the trajectories

if args.trajectories:
    plot_flask_trajectories(flask_files, gas)


# Plot the trends over latitude and time
# but how?
if args.zonal:
    plot_zonal_trends(
        flask_files,
        gas,
        f"NOAA_flasl_zonal_trends_{gas}",
        flask = True
    )
