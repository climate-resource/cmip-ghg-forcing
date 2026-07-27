"""
New utils using the power of xarrays better
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATA_DIR = Path("data")

SAT_DIR = DATA_DIR / "satellite_data" / "OBS4MIPs/"
AGAGE_DIR = DATA_DIR / "ground_based_data" / "AGAGE/"
NOAA_DIR = DATA_DIR / "ground_based_data" / "NOAA"

SAT_DEFAULT = 1.0e20

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
EVAL_DIR = RESULTS_DIR / "eval"
REPORT_DIR = RESULTS_DIR / "report"


def get_plots_dir(gas: str, stage: str) -> Path:
    """Return results/plots/<gas>/<stage>/, creating it if missing."""
    plots_dir = PLOTS_DIR / gas / stage
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def get_eval_dir(gas: str) -> Path:
    """Return results/eval/<gas>/, creating it if missing."""
    eval_dir = EVAL_DIR / gas
    eval_dir.mkdir(parents=True, exist_ok=True)
    return eval_dir


def get_sat_filename_stem(gas: str) -> str:
    """Filename (no extension) of the OBS4MIPs file for this gas."""
    file_end = "-GHG_PRODUCTS-MERGED-MERGED-OBS4MIPS-MERGED-v4.6"
    return f"200301_202312-C3S-L3_X{gas.upper()}{file_end}"


def get_clean_sat_data(gas: str):
    """Get sat data of given specie"""
    sat_data = xr.open_dataset(f"{SAT_DIR}/{get_sat_filename_stem(gas)}.nc")
    sat_data = clean_sat(sat_data, gas)
    sat_data = set_time_at_start_of_month(sat_data)
    return sat_data


def clean_sat(sat: xr.Dataset, gas: str):
    """Clean sat data"""
    sat = sat.copy()

    name = "x" + gas
    valid = (sat[name] >= 0) & (sat[name] != SAT_DEFAULT)
    sat[name] = sat[name].where(valid)

    stderr_name = f"{name}_stderr"
    sat[stderr_name] = sat[stderr_name].where(valid)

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


def collocate_ground_satellite(  # noqa: PLR0913
    file_names,
    sat_ds,
    gas,
    lat_attr,
    lon_attr,
    value_var,
    sigma_var,
    qc_filter=False,
):
    """
    Collocate fixed-location ground station data onto the satellite grid.

    Each station's observations are placed at their nearest satellite
    grid cell. Grid cells and months where either ground or satellite
    data is missing are dropped. Only suitable for stations with a
    single, fixed lat/lon per file (e.g. AGAGE, NOAA in-situ) -- not
    for moving platforms like NOAA flask ships.

    Parameters
    ----------
    file_names : list[str] or list[Path]
        Ground-based NetCDF files, one fixed station per file.
    sat_ds : xr.Dataset
        Satellite dataset containing x{gas} and x{gas}_stderr.
    gas : str
        Gas name, e.g. "ch4".
    lat_attr, lon_attr : str
        Names of the dataset attrs holding the station's fixed lat/lon.
    value_var : str
        Name of the ground measurement variable.
    sigma_var : str
        Name of the ground measurement uncertainty variable, used directly
        as sigma_ground -- not further divided by an observation count,
        since neither dataset's count represents independent samples
        (AGAGE: near-continuous, highly autocorrelated readings; NOAA:
        daily points read off an already-smoothed curve fit, per the CH4
        in-situ README). AGAGE uses mf_variability (the observed spread of
        readings within the month) rather than mf_repeatability, which is
        an instrument-repeatability figure too small to reflect real
        atmospheric variability. NOAA in-situ uses value_std_dev directly.
        See pair_selection_AGAGE.py and pair_selection_NOAA.py.
    qc_filter : bool
        If True, drop observations rejected by NOAA's qcflag variable.

    Returns
    -------
    xr.Dataset
        Dataset with a single "points" dimension holding only the
        (time, lat, lon) combinations where both ground and satellite
        data exist, both in satellite mole fraction units. Includes a
        "weight" variable, always 1 since these are already genuine
        monthly values, plus "sigma_ground" and "sigma_satellite"
        (standard errors, same units as "ground"/"satellite").
    """
    station_grids = []
    station_sigma_grids = []

    for fname in file_names:
        obs = xr.open_dataset(fname)

        if qc_filter:
            obs = filter_qc(obs)

        # NOAA in-situ data store time as a plain data
        # variable on an unindexed "obs" dim rather than a coordinate;
        # make it the indexed time dimension so reindexing below works
        if "time" not in obs.coords:
            obs_dim = obs[value_var].dims[0]
            obs = obs.assign_coords(time=(obs_dim, obs["time"].values))
            obs = obs.swap_dims({obs_dim: "time"})

        lat = obs.attrs[lat_attr]
        lon = obs.attrs[lon_attr]

        # nearest satellite grid point
        nearest = sat_ds.sel(lat=lat, lon=lon, method="nearest")

        # drop non-physical readings, then scale ground data (ppb) down
        # to match the satellite's raw mole fraction units
        values = obs[value_var].where(obs[value_var] > 0)
        values = values / get_scaling(gas)
        values.attrs["units"] = sat_ds[f"x{gas}"].attrs.get("units", "1")
        values = values.expand_dims(lat=[nearest.lat.item()], lon=[nearest.lon.item()])

        # place onto the full satellite grid, nan everywhere else
        station_grids.append(
            values.reindex(lat=sat_ds.lat, lon=sat_ds.lon, time=sat_ds.time)
        )

        # ground measurement uncertainty, same units as "values"
        sigma = obs[sigma_var] / get_scaling(gas)
        sigma = sigma.expand_dims(lat=[nearest.lat.item()], lon=[nearest.lon.item()])
        station_sigma_grids.append(
            sigma.reindex(lat=sat_ds.lat, lon=sat_ds.lon, time=sat_ds.time)
        )

        obs.close()

    # combine stations, averaging where two stations share a grid cell
    ground = xr.concat(station_grids, dim="station").mean(dim="station", skipna=True)
    ground = ground.transpose(*sat_ds[f"x{gas}"].dims)

    # these are already genuine monthly values, so weight them fully
    weight = xr.ones_like(ground)

    # combine stations sharing a grid cell via RMS, same simplification
    # level as the plain mean used for "ground" above
    sigma_ground = xr.concat(station_sigma_grids, dim="station")
    sigma_ground = np.sqrt((sigma_ground**2).mean(dim="station", skipna=True))
    sigma_ground = sigma_ground.transpose(*sat_ds[f"x{gas}"].dims)

    paired = xr.Dataset(
        data_vars=dict(
            satellite=sat_ds[f"x{gas}"],
            ground=ground,
            weight=weight,
            sigma_ground=sigma_ground,
            sigma_satellite=sat_ds[f"x{gas}_stderr"],
        )
    )

    # keep only points where both ground and satellite exist -- restricted
    # to these three so adding sigma_ground/sigma_satellite doesn't change
    # which points survive
    paired = paired.stack(points=("time", "lat", "lon"))
    paired = paired.dropna(
        dim="points", how="any", subset=["satellite", "ground", "weight"]
    )
    return paired.reset_index("points")


def collocate_flask_ground_satellite(file_names, sat_ds, gas):
    """
    Collocate moving-platform (flask) observations onto the satellite grid.

    Flask samples (e.g. from ships) move, so unlike fixed ground
    stations, each observation is snapped to its own nearest satellite
    grid cell using its own lat/lon rather than a single per-file
    station coordinate. Observations landing in the same month and
    grid cell (from one or several files) are averaged. Months/cells
    where either ground or satellite data is missing are dropped.

    Parameters
    ----------
    file_names : list[str] or list[Path]
        Ground-based NetCDF event files, one flask observation per row.
    sat_ds : xr.Dataset
        Satellite dataset containing x{gas}.
    gas : str
        Gas name, e.g. "ch4".

    Returns
    -------
    xr.Dataset
        Dataset with a single "points" dimension holding only the
        (time, lat, lon) combinations where both ground and satellite
        data exist, both in satellite mole fraction units. Includes a
        "weight" variable: the fraction of days in that month with a
        contributing observation, capped at 1; plus "sigma_ground" and
        "sigma_satellite" standard errors (same units as "ground"/
        "satellite"). sigma_ground combines each event's own instrument
        uncertainty (value_unc) with the natural spread of the events
        landing in the same month/grid cell, in quadrature; for months
        with a single flask event, only the instrument term is available
        (a likely underestimate of the true uncertainty).
    """
    rows = []

    for fname in file_names:
        obs = xr.open_dataset(fname)
        obs = filter_qc(obs)

        # drop non-physical readings, then scale ground data (ppb) down
        # to match the satellite's raw mole fraction units
        value = obs["value"].where(obs["value"] > 0) / get_scaling(gas)
        value_unc = obs["value_unc"] / get_scaling(gas)

        obs_lat = xr.DataArray(obs["latitude"].values, dims="obs")
        obs_lon = xr.DataArray(obs["longitude"].values, dims="obs")

        # each observation's own nearest satellite grid cell
        nearest_lat = sat_ds.lat.sel(lat=obs_lat, method="nearest").values
        nearest_lon = sat_ds.lon.sel(lon=obs_lon, method="nearest").values

        time = pd.DatetimeIndex(obs["time"].values)
        month = time.to_period("M").to_timestamp()

        rows.append(
            pd.DataFrame(
                {
                    "time": month,
                    "lat": nearest_lat,
                    "lon": nearest_lon,
                    "ground": value.values,
                    "value_unc": value_unc.values,
                    "day": time.normalize(),
                }
            )
        )

        obs.close()

    all_obs = pd.concat(rows, ignore_index=True)
    all_obs = all_obs.dropna(subset=["ground"])

    def combine_sigma(group: pd.DataFrame) -> float:
        n = len(group)
        if n == 1:
            return float(group["value_unc"].iloc[0])
        sigma_instr = np.sqrt(np.mean(group["value_unc"].to_numpy() ** 2)) / np.sqrt(n)
        sigma_natural = group["ground"].std(ddof=1) / np.sqrt(n)
        return float(np.sqrt(sigma_instr**2 + sigma_natural**2))

    # average observations that land in the same month and grid cell; weight
    # by the fraction of the month's days that were actually sampled
    groups = all_obs.groupby(["time", "lat", "lon"])
    grouped = groups.agg(
        ground=("ground", "mean"), n_days=("day", "nunique")
    ).reset_index()
    sigma_ground = groups.apply(combine_sigma).rename("sigma_ground").reset_index()
    grouped = grouped.merge(sigma_ground, on=["time", "lat", "lon"])

    grouped["weight"] = (grouped["n_days"] / grouped["time"].dt.days_in_month).clip(
        upper=1.0
    )

    # only look up satellite values for months the satellite dataset covers
    grouped = grouped[grouped["time"].isin(sat_ds.time.values)]

    satellite = sat_ds[f"x{gas}"].sel(
        time=xr.DataArray(grouped["time"].to_numpy(), dims="points"),
        lat=xr.DataArray(grouped["lat"].to_numpy(), dims="points"),
        lon=xr.DataArray(grouped["lon"].to_numpy(), dims="points"),
    )
    sigma_satellite = sat_ds[f"x{gas}_stderr"].sel(
        time=xr.DataArray(grouped["time"].to_numpy(), dims="points"),
        lat=xr.DataArray(grouped["lat"].to_numpy(), dims="points"),
        lon=xr.DataArray(grouped["lon"].to_numpy(), dims="points"),
    )

    paired = xr.Dataset(
        data_vars=dict(
            satellite=("points", satellite.data, sat_ds[f"x{gas}"].attrs),
            ground=(
                "points",
                grouped["ground"].to_numpy(),
                {"units": satellite.attrs.get("units", "1")},
            ),
            weight=("points", grouped["weight"].to_numpy()),
            sigma_ground=("points", grouped["sigma_ground"].to_numpy()),
            sigma_satellite=("points", sigma_satellite.data),
        ),
        coords=dict(
            time=("points", grouped["time"].to_numpy()),
            lat=("points", grouped["lat"].to_numpy()),
            lon=("points", grouped["lon"].to_numpy()),
        ),
    )

    return paired.dropna(
        dim="points", how="any", subset=["satellite", "ground", "weight"]
    )


def seasonal_angle(time):
    """Cyclical encoding of month as an angle in [0, 2*pi).

    January maps to 0, December to 11/12 * 2*pi -- the wrap-around
    makes December and January direct neighbors instead of a 12-to-1
    jump.
    """
    month = pd.DatetimeIndex(time).month
    return 2 * np.pi * (month - 1) / 12


def seasonal_peak(sin_coeff: float, cos_coeff: float):
    """Amplitude and calendar month of the peak of a sin/cos seasonal fit.

    For sin_coeff*sin(angle) + cos_coeff*cos(angle). Returns
    (amplitude, peak_month), with peak_month fractional in [1, 13).
    """
    amplitude = np.hypot(sin_coeff, cos_coeff)
    phase = np.arctan2(cos_coeff, sin_coeff)
    theta_peak = (np.pi / 2 - phase) % (2 * np.pi)
    peak_month = 1 + theta_peak * 12 / (2 * np.pi)
    return amplitude, peak_month
