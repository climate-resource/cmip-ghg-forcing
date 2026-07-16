"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from AGAGE

"""

from pathlib import Path

from local.processing.utils import (
    collocate_ground_satellite,
    get_agage_files,
    get_clean_sat_data,
)
from local.processing.utils_plots import plot_paired_map, plot_paired_scatter

PAIRED_DIR = Path("data/paired")

if __name__ == "__main__":
    gas = "ch4"

    agage_files = get_agage_files(gas)
    sat_data = get_clean_sat_data(gas)
    paired = collocate_ground_satellite(
        agage_files,
        sat_data,
        gas,
        lat_attr="inlet_latitude",
        lon_attr="inlet_longitude",
        value_var="mf",
    )

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"AGAGE_{gas}_paired.nc")

    plot_paired_scatter(
        paired,
        gas,
        "Paired ground vs satellite data (AGAGE)",
        f"AGAGE_paired_scatter_{gas}",
    )
    plot_paired_map(
        paired,
        gas,
        "Paired satellite data (AGAGE)",
        f"AGAGE_paired_map_{gas}",
    )
