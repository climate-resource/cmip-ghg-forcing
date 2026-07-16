"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from NOAA in-situ stations

"""

from pathlib import Path

from local.processing.utils import (
    collocate_ground_satellite,
    get_clean_sat_data,
    get_noaa_gb_files,
)
from local.processing.utils_plots import plot_paired_map, plot_paired_scatter

PAIRED_DIR = Path("data/paired")

if __name__ == "__main__":
    gas = "ch4"

    noaa_files = get_noaa_gb_files(gas)
    sat_data = get_clean_sat_data(gas)
    paired = collocate_ground_satellite(
        noaa_files,
        sat_data,
        gas,
        lat_attr="site_latitude",
        lon_attr="site_longitude",
        value_var="value",
        qc_filter=True,
    )

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"NOAA_insitu_{gas}_paired.nc")

    plot_paired_scatter(
        paired,
        gas,
        "Paired ground vs satellite data (NOAA in-situ)",
        f"NOAA_insitu_paired_scatter_{gas}",
    )
    plot_paired_map(
        paired,
        gas,
        "Paired satellite data (NOAA in-situ)",
        f"NOAA_insitu_paired_map_{gas}",
    )
