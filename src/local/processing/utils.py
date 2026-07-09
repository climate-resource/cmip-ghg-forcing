"""
Utils for processing data
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATA_DIR = Path("data")

SAT_DIR = DATA_DIR / "satellite_data" / "OBS4MIPs"
AGAGE_DIR = DATA_DIR / "ground_based_data" / "AGAGE"
NOAA_DIR = DATA_DIR / "ground_based_data" / "NOAA"

SAT_DEFAULT = 1.0e20

def get_sat_data(gas:str):
    """Get sat data of given specie"""
    file_end = "-GHG_PRODUCTS-MERGED-MERGED-OBS4MIPS-MERGED-v4.6.nc"

    gas = "x" + gas

    sat_data = xr.open_dataset(
        f"{SAT_DIR}/200301_202312-C3S-L3_{gas.upper()}{file_end}"
    )
    sat_data[gas] = sat_data[gas].where(sat_data[gas] != SAT_DEFAULT, np.nan)
    sat_data[gas] = sat_data[gas].where(sat_data[gas] > 0, np.nan)

    return sat_data


def get_agage_files(gas:str):
    """Get AGAGE data for a given specie"""
    agage_files = sorted(AGAGE_DIR.glob("*" + gas + "*-20251230.nc"))
    if gas =='ch4':
        agage_files.append(
            AGAGE_DIR / f"agage_cgo_{gas}_monthly-baseline-20250123.nc"
        )
    return agage_files


def get_noaa_files(gas:str):
    """Get NOAA data for a given specie"""
    return sorted(NOAA_DIR.glob(f"{gas}_*_MonthlyData.nc"))

def get_noaa_flask_files(gas:str):
    """Get NOAA flask data for a given specie"""
    method = "flask"

    data_path = Path(
        f"data/ground_based_data/NOAA/{gas}_surface-{method}_ccgg_netCDF/"
    )

    return sorted(data_path.glob(f"{gas}_*_event.nc"))

def filter_qc(
    ds,
    filter_config,
    qc_var="qcflag"
):
    """
    Filter an xarray Dataset based on NOAA 3-character QC flags.
    """
    # Convert bytes -> unicode strings if needed
    flags = ds[qc_var].astype(str)

    mask = xr.ones_like(flags, dtype=bool)

    if filter_config['reject']:
        mask &= flags.str[0] == "."

    if filter_config['selection']:
        mask &= flags.str[1] == "."

    if filter_config['information']:
        mask &= flags.str[2] == "."

    return ds.where(mask, drop=True)


# This is our current decision.
#  - We exclude of course rejected data
#  - We keep non-background values
#  - We exclude non-checked values, in case they would be rejected
filter_config = {
    'reject':True,
    'selection':False,
    'information':True,
}


def get_scaling(gas:str):
    """Scaling factor for the gas between satellite and gb"""
    if gas == "ch4":
        scaling = 1e9
    elif gas == "co2":
        scaling = 1e6
    else:
        raise ValueError("gas_not_supported")
    return scaling


# TODO: clean function, return the same type, split it into two functions
def get_matched_data(gb:xr.Dataset, sat:xr.Dataset, gas:str):
    """Get matched data for one set of gb data"""
    scaling = get_scaling(gas)
    sat_gas = "x" + gas

    sat[sat_gas] = sat[sat_gas].where(sat[sat_gas] >= 0, np.nan)
    sat[sat_gas] = sat[sat_gas].where(sat[sat_gas] != SAT_DEFAULT, np.nan)

    if "mf" in gb:
        # AGAGE style
        lat_name = "inlet_latitude"
        sat_matched, gb_matched = get_matching_data(gb, sat, gas=gas)
        station_lat = float(gb.attrs[lat_name])

        return (
            gb_matched,
            sat_matched.squeeze(),
            station_lat,
        )

    elif "value" in gb:
        gb["value"] = gb["value"].where(gb["value"] >= 0, np.nan)
        lat_name = "site_latitude"
        station_lat = float(gb.attrs[lat_name])

        sat_ground = get_sat_data_at_ground_coords(gb, sat)

        gb_monthly = (
            gb["value"]
            .assign_coords(time=gb["time"])
            .resample(time="MS")
            .mean()
            / scaling
        )

        sat_monthly = sat_ground[sat_gas]

        gb_monthly, sat_monthly = xr.align(
            gb_monthly,
            sat_monthly,
            join="inner",
        )

        valid = (~gb_monthly.isnull()) & (~sat_monthly.isnull())

        gb_matched = gb_monthly.where(valid, drop=True)
        sat_matched = sat_monthly.where(valid, drop=True)

        print("checking selection: should be the same")
        print(sat_matched.size)
        print(gb_matched.size)

        return (
            gb_matched.values,
            sat_matched.values,
            station_lat,
        )

    else:
        return np.nan, np.nan, np.nan


def get_all_matched_data(files:list[str], sat:xr.Dataset, gas:str, flask:bool = False):
    """Get all matched satellite and ground obs"""
    all_sat = []
    all_gb = []
    all_lat = []

    if len(files) == 0:
        return all_sat, all_gb, all_lat

    for file in files:
        gb = xr.open_dataset(file)
        if flask:
            gb = filter_qc(gb, filter_config)
        try:
            gb_matched, sat_matched, station_lat = get_matched_data(gb, sat, gas, flask)

            if not sat_matched.size == 0:
                all_sat.append(np.asarray(sat_matched).ravel())
                all_gb.append(np.asarray(gb_matched).ravel())
                n = len(sat_matched)
                all_lat.append(np.full(n, station_lat))

        finally:
            gb.close()

    all_sat = np.concatenate(all_sat)
    all_gb = np.concatenate(all_gb)
    all_lat = np.concatenate(all_lat)

    mask = np.isfinite(all_sat) & np.isfinite(all_gb)

    return all_sat[mask], all_gb[mask], all_lat[mask]

def get_matching_data(gb, sat, gas):
    """Return matched satellite and ground observations."""
    sat_ground = get_sat_data_at_ground_coords(gb, sat)

    gb_times, gb_values = extract_ground_data(gb, gas)

    valid_sat = np.isfinite(sat_ground["x" + gas].values)

    sat_times = sat_ground.time.values[valid_sat]
    sat_values = sat_ground["x" + gas].values[valid_sat]

    common_times = np.intersect1d(gb_times, sat_times)

    gb_mask = np.isin(gb_times, common_times)
    sat_mask = np.isin(sat_times, common_times)

    gb_matched = gb_values[gb_mask]
    sat_matched = sat_values[sat_mask]

    valid = np.isfinite(gb_matched) & np.isfinite(sat_matched)

    return sat_matched[valid], gb_matched[valid]


def get_sat_data_at_ground_coords(gb:xr.Dataset, sat:xr.Dataset):
    """Return sat data overlapping with coordinates of ground data"""
    if "mf" in gb:
        lat_name = 'inlet_latitude'
        lon_name = 'inlet_longitude'
    elif "value" in gb:
        lat_name = 'site_latitude'
        lon_name = 'site_longitude'

    gb_lat = gb.attrs[lat_name]
    gb_lon = gb.attrs[lon_name]

    aligned = sat.sel(lat=gb_lat, lon=gb_lon, method="nearest")
    return set_time_at_start_of_month(aligned)


def set_time_at_start_of_month(ds:xr.Dataset):
    """Return sat data with timestamps at beginning of month"""
    return ds.assign_coords(
        time=pd.DatetimeIndex(ds.time.values).to_period("M").to_timestamp()
    )

def extract_ground_data(gb:xr.Dataset, gas: str):
    """Return (times, values) regardless of dataset structure."""
    scaling = get_scaling(gas)

    if "mf" in gb:
        # AGAGE style
        times = gb.time.values
        values = gb["mf"].values / scaling

    elif "value" in gb:
        # NOAA style
        times = gb["time"].values
        values = gb["value"].values / scaling

    else:
        raise ValueError("Unknown ground dataset format")  # noqa: TRY003

    return times, values


def get_station_code(filename:str):
    """Return station code after first _"""
    return Path(filename).stem.split("_")[1]
