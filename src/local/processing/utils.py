"""
New utils using the power of xarrays better
"""

from pathlib import Path

import pandas as pd
import xarray as xr

DATA_DIR = Path("data")

SAT_DIR = DATA_DIR / "satellite_data" / "OBS4MIPs/"
AGAGE_DIR = DATA_DIR / "ground_based_data" / "AGAGE/"
NOAA_DIR = DATA_DIR / "ground_based_data" / "NOAA"

SAT_DEFAULT = 1.0e20


def get_clean_sat_data(gas: str):
    """Get sat data of given specie"""
    file_end = "-GHG_PRODUCTS-MERGED-MERGED-OBS4MIPS-MERGED-v4.6.nc"

    sat_data = xr.open_dataset(
        f"{SAT_DIR}/200301_202312-C3S-L3_X{gas.upper()}{file_end}"
    )
    sat_data = clean_sat(sat_data, gas)
    sat_data = set_time_at_start_of_month(sat_data)
    return sat_data


def clean_sat(sat: xr.Dataset, gas: str):
    """Clean sat data"""
    sat = sat.copy()

    name = "x" + gas
    sat[name] = sat[name].where(sat[name] >= 0)
    sat[name] = sat[name].where(sat[name] != SAT_DEFAULT)

    return sat


def set_time_at_start_of_month(ds: xr.Dataset):
    """Return sat data with timestamps at beginning of month"""
    return ds.assign_coords(
        time=pd.DatetimeIndex(ds.time.values).to_period("M").to_timestamp()
    )


def get_agage_files(gas: str):
    """Get AGAGE data for a given specie"""
    agage_files = sorted(AGAGE_DIR.glob("*" + gas + "*-20251230.nc"))
    if gas == "ch4":
        agage_files.append(AGAGE_DIR / f"agage_cgo_{gas}_monthly-baseline-20250123.nc")
    return agage_files


def get_noaa_gb_files(gas: str):
    """Get NOAA data for a given specie"""
    method = "insitu"
    return sorted(
        NOAA_DIR.glob(f"{gas}_surface-{method}_ccgg_netCDF/{gas}_*_MonthlyData.nc")
    )


def get_noaa_flask_files(gas: str):
    """Get NOAA flask data for a given specie"""
    method = "flask"

    data_path = Path(f"data/ground_based_data/NOAA/{gas}_surface-{method}_ccgg_netCDF/")

    return sorted(data_path.glob(f"{gas}_*_event.nc"))


def filter_qc(ds, qc_var="qcflag"):
    """
    Filter an xarray Dataset based on NOAA 3-character QC flags.
    """
    flags = ds[qc_var].astype(str)

    # This is our current decision.
    #  - We exclude of course rejected data
    #  - We keep non-background values
    #  - We exclude non-checked values, in case they would be rejected
    filter_config = {
        "reject": True,
        "background": False,
        "unchecked": True,
    }

    mask = xr.ones_like(flags, dtype=bool)

    if filter_config["reject"]:
        mask &= flags.str[0] == "."

    if filter_config["background"]:
        mask &= flags.str[1] == "."

    if filter_config["unchecked"]:
        mask &= flags.str[2] == "."

    return ds.where(mask, drop=True)


def get_scaling(gas: str):
    """Scaling factor for the gas between satellite and gb"""
    if gas == "ch4":
        scaling = 1e9
    elif gas == "co2":
        scaling = 1e6
    else:
        raise ValueError("gas_not_supported")
    return scaling


def get_station_code(filename: str):
    """Return station code after first _"""
    return Path(filename).stem.split("_")[1]
