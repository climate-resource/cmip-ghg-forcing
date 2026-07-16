"""
Utils for plotting data
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from local.processing.utils import filter_qc, get_station_code
from local.processing.utils_old import (
    get_matching_data,
    get_sat_data_at_ground_coords,
    get_scaling,
)

PLOTS_DIR = Path("plots/")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_fit(sat: xr.Dataset, gb: xr.Dataset, sf: float, gas: str, station_name: str):
    """Plot the fit against scatterplot"""
    plt.scatter(sat, gb, label=f"measurements: {gb.size}", alpha=0.2)

    x = np.linspace(sat.min(), sat.max(), 100)
    plt.plot(x, sf * x, "r-", label=f"fit: gb = {sf} * sat")

    plt.xlabel(f"Satellite X{gas.upper()}")
    plt.ylabel(f"{station_name} {gas.upper()}")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"{PLOTS_DIR}{station_name}_vs_sat_fit_{gas}.png", dpi=300)
    plt.close()


def plot_fit_intercept(  # noqa: PLR0913
    sat: xr.Dataset,
    gb: xr.Dataset,
    sf: float,
    intercept: float,
    gas: str,
    station_name: str,
):
    """Plot the fit with the intercept"""
    plt.scatter(sat, gb, label="measurements")

    x = np.linspace(sat.min(), sat.max(), 100)
    y = sf * x + intercept

    plt.plot(
        x,
        y,
        "r-",
        label=f"fit: gb = {sf:.3f} * sat + {intercept:.3f}",
    )

    plt.xlabel(f"Satellite X{gas.upper()}")
    plt.ylabel(f"{station_name} {gas.upper()}")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"{PLOTS_DIR}{station_name}_vs_sat_fit_{gas}.png", dpi=300)
    plt.close()


def plot_fit_to_obs(obs, fit, gas, title="observed_vs_fitted_latfit"):
    """Plot fit against observations"""
    print("uhhhh")
    print(gas)
    plt.figure()
    plt.scatter(
        obs,
        fit,
        s=5,
        alpha=0.5,
    )
    lims = [
        min(obs.min(), fit.min()),
        max(obs.max(), fit.max()),
    ]
    plt.plot(
        lims,
        lims,
        "k--",
    )
    plt.xlabel("Observed GB")
    plt.ylabel("Fitted GB")
    plt.savefig(
        f"{PLOTS_DIR}{title}_{gas}.png",
        dpi=300,
    )
    plt.tight_layout()
    plt.close()


def plot_residual(all_gb, all_sat, all_lat, sf, title_appendix):
    """Plot residuals dependence on latitude"""
    residual_all = all_gb - sf * all_sat

    plt.scatter(all_lat, residual_all)
    plt.xlabel("Latitude")
    plt.ylabel("Residual")
    plt.savefig(f"{PLOTS_DIR}residuals_lineat_fit_{title_appendix}.png", dpi=300)
    plt.close()


def scatter_plot(gb, sat, gas, station_name):
    """Plot scatter plot ground vs sat"""
    gb["value"] = gb["value"].where(gb["value"] >= 0, np.nan)

    gb_matched, sat_matched = get_matching_data(gb, sat, gas)

    plt.scatter(gb_matched, sat_matched, alpha=0.7)

    plt.xlabel(f"{station_name} {gas}")
    plt.ylabel(f"Satellite x{gas}")
    plt.title(f"Satellite vs {station_name} {gas}")
    plt.grid(True)
    plt.savefig(f"{PLOTS_DIR}sat_vs_AGAGE_{station_name}_scatter_{gas}.png", dpi=300)
    plt.close()


def plot_matching_data(gb, sat, gas, station_name):
    """Plot matching points in over time"""
    scaling = get_scaling(gas)

    sat = get_sat_data_at_ground_coords(gb, sat)

    mask = make_sat_times_mask(gb, sat, gas)

    gb_time = gb["time"][mask]
    gb_gas = gb["value"][mask] / scaling

    sat[f"x{gas}"].plot(
        label=f"sat over {station_name} coords",
        marker="o",
        linestyle="None",
    )
    plt.plot(
        gb_time,
        gb_gas,
        label=f"{station_name}",
        marker="o",
        linestyle="None",
    )
    plt.legend()
    plt.title(f"Comparing OBS4MIPs over {station_name} coords and ground based data")
    plt.savefig(
        f"{PLOTS_DIR}sat_over_{station_name}_and_gb_AGAGE_{gas}.png", format="png"
    )
    plt.close()


def make_sat_times_mask(gb: xr.Dataset, sat: xr.Dataset, gas):
    """Return mask of valid times with sat values"""
    valid_sat_times = sat.time.values[~np.isnan(sat["x" + gas].values)]
    gb_time = gb["time"]

    return np.isin(gb_time, valid_sat_times)


## CLEAN UP


def plot_trends(files: list[str], title: str, save_file: str, flask: bool):
    """Plot trends obs"""
    fig, ax = plt.subplots()

    for file in files:
        ds = xr.open_dataset(file)
        if "value" in ds:
            var = "value"
            if flask:
                ds = filter_qc(ds, qc_var="qcflag")
                unc_name = "value_unc"
            else:
                unc_name = "value_std_dev"

        elif "mf" in ds:
            var = "mf"
            unc_name = "mf_variability"

        ds[var] = ds[var].where(ds[var] >= 0, np.nan)

        (line,) = ax.plot(ds["time"], ds[var], label=get_station_code(file))
        color = line.get_color()

        ax.fill_between(
            ds["time"],
            ds[var] - ds[unc_name],
            ds[var] + ds[unc_name],
            color=color,
            alpha=0.2,
        )

    if not flask:
        ax.legend()  # Legend is too huge for flask data

    ax.set_title(title)

    fig.savefig(f"{PLOTS_DIR}/{save_file}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved as {PLOTS_DIR}/{save_file}")


def plot_station_locations(files, title, save_file_name, flask=False):
    """Plot location of stations"""
    stations = []

    for file in files:
        ds = xr.open_dataset(file)
        if "mf" in ds:
            lat_name = "inlet_latitude"
            lon_name = "inlet_longitude"

        elif "value" in ds:
            lat_name = "site_latitude"
            lon_name = "site_longitude"

        lat = float(ds.attrs.get(lat_name))
        lon = float(ds.attrs.get(lon_name))

        stations.append({"name": get_station_code(file), "lat": lat, "lon": lon})

        ds.close()

    # fig = plt.figure(figsize=(14, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())

    ax.set_global()
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")
    ax.add_feature(cfeature.OCEAN, facecolor="white")

    for station in stations:
        ax.scatter(
            station["lon"],
            station["lat"],
            s=50,
            color="red",
            transform=ccrs.PlateCarree(),
        )

        if not flask:
            ax.text(
                station["lon"] + 2,
                station["lat"] + 2,
                station["name"],
                fontsize=12,
                transform=ccrs.PlateCarree(),
            )

    plt.title(title)
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {PLOTS_DIR}/{save_file_name}")


def plot_flask_trajectories(files, gas):
    """
    Plot trajectories of flask observations

    Limited to flask measurements!
    """
    datasets = []

    for file in files:
        ds = xr.open_dataset(file)
        ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
        ds = filter_qc(ds)
        datasets.append(ds)

    ds_all = xr.concat(datasets, dim="obs")
    ds_all = ds_all.sortby("time")
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())

    ax.coastlines()

    sc = ax.scatter(
        ds_all.longitude,
        ds_all.latitude,
        c=ds_all.value,
        s=8,
        alpha=0.3,
        cmap="viridis",
        transform=ccrs.PlateCarree(),
    )

    plt.colorbar(sc, ax=ax, label=ds["value"].attrs.get("units", ""))

    ax.set_title(f"NOAA flask trajectories for {gas} measurements")

    fig.savefig(
        f"{PLOTS_DIR}/NOAA_flask_trajectories_{gas}.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Plot saved as {PLOTS_DIR}/NOAA_flask_trajectories_{gas}")


def plot_zonal_trends(files, gas, output_file, flask=False):
    """
    Plot the zonal trends of obs over time
    """
    if flask:
        plot_zonal_trends_flask(files, gas, output_file)
    else:
        plot_zonal_trends_gb(files, gas, output_file)


def plot_zonal_trends_flask(files, gas, output_file, lat_bin_width=5):
    """
    Plot zonal trends from NOAA flask observations.

    Parameters
    ----------
    files : iterable
        List of NetCDF files.
    gas : str
        Gas name for the title.
    output_file : str or Path
        PNG file name.
    lat_bin_width : float
        Width of latitude bins in degrees.
    """
    dfs = []

    for file in files:
        ds = xr.open_dataset(file)

        ds = filter_qc(ds)

        ds["value"] = ds["value"].where(ds["value"] >= 0)

        df = pd.DataFrame(
            {
                "time": pd.to_datetime(ds["time"].values),
                "latitude": ds["latitude"].values,
                "value": ds["value"].values,
            }
        )

        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # remove invalid values
    df = df.dropna(subset=["time", "latitude", "value"])

    # latitude bins
    bins = np.arange(-90, 90 + lat_bin_width, lat_bin_width)
    centers = bins[:-1] + lat_bin_width / 2

    df["lat_bin"] = pd.cut(
        df["latitude"],
        bins=bins,
        labels=centers,
        include_lowest=True,
    )

    df["lat_bin"] = df["lat_bin"].astype(float)

    # monthly averages
    df["month"] = df["time"].dt.to_period("M").dt.to_timestamp()

    zonal = df.pivot_table(
        index="lat_bin",
        columns="month",
        values="value",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    im = ax.pcolormesh(
        zonal.columns,
        zonal.index,
        zonal.values,
        shading="auto",
        cmap="viridis",
    )

    plt.colorbar(im, ax=ax, label="Mole fraction")

    ax.set_xlabel("Time")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f"Zonal trend for {gas}")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{output_file}.png", dpi=300)
    plt.close(fig)


def plot_zonal_trends_gb(files, gas, output_file):
    """
    Plot the zonal trends of obs over time for ground based
    """
    datasets = []

    for file in files:
        ds = xr.open_dataset(file)

        if "mf" in ds:
            lat_name = "inlet_latitude"
            var_name = "mf"
            ds[var_name] = ds[var_name].where(ds[var_name] >= 0, np.nan)

        elif "value" in ds:
            lat_name = "site_latitude"
            var_name = "value"
            ds[var_name] = ds[var_name].where(ds[var_name] >= 0, np.nan)
            ds = ds.set_coords("time")
            ds = ds.swap_dims({"obs": "time"})

        lat = float(ds.attrs[lat_name])
        ds = ds.expand_dims(station_latitude=[lat])

        datasets.append(ds)

    combined = xr.concat(datasets, dim="station_latitude", join="outer")
    combined = combined.sortby("station_latitude")

    fig, ax = plt.subplots(figsize=(12, 5))

    combined[var_name].plot(
        ax=ax,
        x="time",
        y="station_latitude",
        cmap="viridis",
        add_colorbar=True,
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(f" Zonal trend for {gas}")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{output_file}.png", dpi=300)
    plt.close(fig)


def plot_paired_scatter(paired: xr.Dataset, gas: str, title: str, save_file_name: str):
    """Scatter plot of matched ground vs satellite values."""
    plt.scatter(paired["satellite"], paired["ground"], alpha=0.3)
    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground x{gas}")
    plt.title(title)
    plt.grid(True)
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300)
    plt.close()


def plot_paired_map(paired: xr.Dataset, gas: str, title: str, save_file_name: str):
    """Plot paired satellite values on a global map, as a sanity check."""
    ax = plt.axes(projection=ccrs.PlateCarree())

    ax.set_global()
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.LAND, facecolor="lightgray")
    ax.add_feature(cfeature.OCEAN, facecolor="white")

    sc = ax.scatter(
        paired["lon"],
        paired["lat"],
        c=paired["satellite"],
        s=40,
        cmap="viridis",
        transform=ccrs.PlateCarree(),
    )
    plt.colorbar(sc, ax=ax, label=f"x{gas}")
    plt.title(title)
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
