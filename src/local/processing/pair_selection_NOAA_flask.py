"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from NOAA flask sampling.

Flask samples are collected from moving ships, so unlike the fixed
ground stations, each observation is collocated using its own
lat/lon rather than a single per-station coordinate.

"""

from pathlib import Path

from local.processing.utils import (
    collocate_flask_ground_satellite,
    get_clean_sat_data,
    get_noaa_flask_files,
)
from local.processing.utils_plots import plot_paired_map, plot_paired_scatter

PAIRED_DIR = Path("data/paired")

if __name__ == "__main__":
    gas = "ch4"

    flask_files = get_noaa_flask_files(gas)
    sat_data = get_clean_sat_data(gas)
    paired = collocate_flask_ground_satellite(flask_files, sat_data, gas)

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"NOAA_flask_{gas}_paired.nc")

    plot_paired_scatter(
        paired,
        gas,
        "Paired ground vs satellite data (NOAA flask)",
        f"NOAA_flask_paired_scatter_{gas}",
    )
    plot_paired_map(
        paired,
        gas,
        "Paired satellite data (NOAA flask)",
        f"NOAA_flask_paired_map_{gas}",
    )
