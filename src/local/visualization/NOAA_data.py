"""
Plotting trends and locations for all ground based observation stations from NOAA

* Mauna Loa, Hawaii, 01/1987
* Mauna Kea, Hawaii, 12/2022
* American Samoa, 04/2025
* Utqiaġvik, Alaska, 04/1987

"""

import argparse

from local.processing.utils import get_noaa_gb_files
from local.processing.utils_plots import (
    plot_station_locations,
    plot_trends,
    plot_zonal_trends,
)

parser = argparse.ArgumentParser()

parser.add_argument("--gas")
parser.add_argument("--trends", action="store_true")
parser.add_argument("--locations", action="store_true")
parser.add_argument("--zonal", action="store_true")

args = parser.parse_args()

gas = args.gas

gb_files = get_noaa_gb_files(gas)

# Plot the trends in time of all datasets
if args.trends:
    plot_trends(gb_files,
            f"Trends of ground based datasets for {gas}",
             f"NOAA_gb_trends_{gas}",
             flask = False)

if args.locations:
    plot_station_locations(
        gb_files,
        'Locations of NOAA gb stations',
        f"NOAA_gb_locations_{gas}"
        )


# Plot the trends over latitude and time
if args.zonal:
    plot_zonal_trends(
        gb_files,
        gas,
        f"NOAA_gb_zonal_trends_{gas}",
    )
