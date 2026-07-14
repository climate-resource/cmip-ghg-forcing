"""
Plotting trends and locations for all ground based observation stations from NOAA

* Mauna Loa, Hawaii, 01/1987
* Mauna Kea, Hawaii, 12/2022
* American Samoa, 04/2025
* Utqiaġvik, Alaska, 04/1987

"""

from local.processing.utils import get_noaa_gb_files
from local.processing.utils_plots import (
    plot_station_locations,
    plot_trends,
    plot_zonal_trends,
)

GAS = "co2"

do_plot_trends = False
do_plot_locations = False
do_plot_zonal_trends = True

gb_files = get_noaa_gb_files(GAS)

# Plot the trends in time of all datasets
if do_plot_trends:
    plot_trends(gb_files,
            f"Trends of ground based datasets for {GAS}",
             f"NOAA_gb_trends_{GAS}",
             flask = False)

if do_plot_locations:
    plot_station_locations(
        gb_files,
        'Locations of NOAA gb stations',
        f"NOAA_gb_locations_{GAS}"
        )


# Plot the trends over latitude and time

if do_plot_zonal_trends:
    plot_zonal_trends(
        gb_files,
        GAS,
        f"NOAA_gb_zonal_trends_{GAS}",
    )
