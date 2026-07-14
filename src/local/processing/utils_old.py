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

def get_matched_data(gb:xr.Dataset, sat:xr.Dataset, gas:str, flask:str):
    """Get matched data for one set of gb data"""
    sat = clean_sat(sat, gas)

    if "mf" in gb:
        return match_agage(gb, sat, gas)

    elif "value" in gb:
        return match_noaa(gb, sat, gas, flask)

    return np.array([]), np.array([]), np.array([])

def clean_sat(sat:xr.Dataset, gas:str):
    """Clean sat data"""
    sat = sat.copy()

    name = "x" + gas
    sat[name] = sat[name].where(sat[name] >= 0)
    sat[name] = sat[name].where(sat[name] != SAT_DEFAULT)

    return sat

def match_agage(gb:xr.Dataset, sat:xr.Dataset, gas:str):
    """Get matched data for AGAGE data"""
    sat_matched, gb_matched = get_matching_data(gb, sat, gas=gas)
    station_lat = np.full(gb_matched.size, float(gb.attrs["inlet_latitude"]))
    return gb_matched, sat_matched, station_lat

def get_data_at_flask_coords(
    gb: xr.Dataset,
    sat: xr.Dataset,
    gas: str,
) -> xr.Dataset:
    """Match every flask observation to the satellite field from the same month."""
    obs_month = (
        pd.DatetimeIndex(gb["time"].values)
        .to_period("M")
        .to_timestamp()
    )

    sat = set_time_at_start_of_month(sat)

    matched = []

    sat_times = set(sat.time.values)

    for month in np.unique(obs_month):

        if np.datetime64(month) not in sat_times:
            continue

        obs_mask = obs_month == month

        sat_month = sat.sel(time=month)

        sat_match = sat_month.sel(
            lat=xr.DataArray(
                gb["latitude"].values[obs_mask],
                dims="obs",
            ),
            lon=xr.DataArray(
                gb["longitude"].values[obs_mask],
                dims="obs",
            ),
            method="nearest",
        )

        matched.append(
            xr.Dataset(
                {
                    "sat": (
                        "obs",
                        sat_match["x" + gas].values,
                    ),
                    "flask": (
                        "obs",
                        gb["value"].values[obs_mask],
                    ),
                    "latitude": (
                        "obs",
                        gb["latitude"].values[obs_mask],
                    ),
                },
                coords={
                    "time": (
                        "obs",
                        np.full(obs_mask.sum(), month),
                    ),
                    "sat_lat": (
                        "obs",
                        sat_match["lat"].values,
                    ),
                    "sat_lon": (
                        "obs",
                        sat_match["lon"].values,
                    ),
                },
            )
        )

    if not matched:
        return xr.Dataset(
            {
                "sat": ("obs", np.array([])),
                "flask": ("obs", np.array([])),
                "latitude": ("obs", np.array([])),
         },
            coords={
                "time": ("obs", np.array([], dtype="datetime64[ns]")),
                "sat_lat": ("obs", np.array([])),
                "sat_lon": ("obs", np.array([])),
            },
        )
    return xr.concat(matched, dim="obs")

def match_noaa(
    gb: xr.Dataset,
    sat: xr.Dataset,
    gas: str,
    flask: bool,
):
    """Match NOAA observations to monthly satellite data."""
    if flask:
        gb = filter_qc(gb, filter_config)

    gb["value"] = gb["value"].where(gb["value"] >= 0)

    if not flask:

        sat_ground = get_sat_data_at_ground_coords(gb, sat)

        gb_monthly = (
            gb["value"]
            .assign_coords(time=gb["time"])
            .resample(time="MS")
            .mean()
        )

        sat_monthly = sat_ground["x" + gas]

        gb_monthly, sat_monthly = xr.align(
            gb_monthly,
            sat_monthly,
            join="inner",
        )

        valid = np.isfinite(gb_monthly) & np.isfinite(sat_monthly)

        return (
            gb_monthly.where(valid, drop=True),
            sat_monthly.where(valid, drop=True),
            np.full(valid.sum(), float(gb.attrs["site_latitude"])),
        )

    # ------------------------------------------------------------------
    # Flask observations
    # ------------------------------------------------------------------

    sat_match = get_data_at_flask_coords(gb, sat, gas)


    df = pd.DataFrame(
        {
            "month": sat_match["time"].values,
            "sat_lat": sat_match["sat_lat"].values,
            "sat_lon": sat_match["sat_lon"].values,
            "flask": sat_match["flask"].values,
            "sat": sat_match["sat"].values,
            "latitude": sat_match["latitude"].values,
        }
)

    df = df.dropna(subset=["flask", "sat"])

    grouped = (
        df.groupby(
            ["month", "sat_lat", "sat_lon"],
            as_index=False,
        )
        .agg(
            flask=("flask", "mean"),
            sat=("sat", "mean"),
            latitude=("latitude", "mean"),
        )
    )

    return (
        grouped["flask"].to_numpy(),
        grouped["sat"].to_numpy(),
        grouped["latitude"].to_numpy(),
    )


def get_all_matched_data(files:list[str], sat:xr.Dataset, gas:str, flask:bool = False):
    """Get all matched satellite and ground obs"""
    all_sat = []
    all_gb = []
    all_lat = []
    scaling = get_scaling(gas)

    if len(files) == 0:
        return all_sat, all_gb, all_lat

    for file in files:
        gb = xr.open_dataset(file)
        try:
            gb_matched, sat_matched, lat_matched = get_matched_data(gb, sat, gas, flask)

            if not sat_matched.size == 0:
                all_sat.append(np.asarray(sat_matched).ravel())
                all_gb.append(np.asarray(gb_matched).ravel())
                all_lat.append(np.asarray(lat_matched))

        finally:
            gb.close()

    all_sat = np.concatenate(all_sat)
    all_gb = np.concatenate(all_gb)
    all_lat = np.concatenate(all_lat)

    mask = np.isfinite(all_sat) & np.isfinite(all_gb)

    return all_sat[mask], all_gb[mask]/scaling, all_lat[mask]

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

def extract_ground_data(gb:xr.Dataset):
    """Return (times, values) regardless of dataset structure."""
    if "mf" in gb:
        # AGAGE style
        times = gb.time.values
        values = gb["mf"].values

    elif "value" in gb:
        # NOAA style
        times = gb["time"].values
        values = gb["value"].values

    else:
        raise ValueError("Unknown ground dataset format")  # noqa: TRY003

    return times, values


def get_station_code(filename:str):
    """Return station code after first _"""
    return Path(filename).stem.split("_")[1]
