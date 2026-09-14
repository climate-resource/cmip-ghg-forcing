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

from local.utils.general import filter_qc, get_station_code


def plot_trends(
    files: list[str], title: str, save_file: str, flask: bool, plots_dir: Path
):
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

    fig.savefig(plots_dir / f"{save_file}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_station_locations(files, title, save_file_name, plots_dir: Path, flask=False):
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
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file_name}")


def plot_flask_trajectories(files, gas, plots_dir: Path):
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

    save_file = f"NOAA_flask_trajectories_{gas}"
    fig.savefig(plots_dir / f"{save_file}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_zonal_trends(files, gas, output_file, plots_dir: Path, flask=False):
    """
    Plot the zonal trends of obs over time
    """
    if flask:
        plot_zonal_trends_flask(files, gas, output_file, plots_dir)
    else:
        plot_zonal_trends_gb(files, gas, output_file, plots_dir)


def plot_zonal_trends_flask(files, gas, output_file, plots_dir: Path, lat_bin_width=5):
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
    plots_dir : Path
        Directory to save the plot to.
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
    plt.savefig(plots_dir / f"{output_file}.png", dpi=300)
    plt.close(fig)


def plot_zonal_trends_gb(files, gas, output_file, plots_dir: Path):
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
    plt.savefig(plots_dir / f"{output_file}.png", dpi=300)
    plt.close(fig)


def plot_paired_scatter(
    paired: xr.Dataset, gas: str, title: str, save_file_name: str, plots_dir: Path
):
    """Scatter plot of matched ground vs satellite values."""
    plt.scatter(paired["satellite"], paired["ground"], alpha=0.3)
    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground {gas}")
    plt.title(title)
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def _uncertainty_alpha(
    paired_datasets: dict[str, xr.Dataset], percentile: float = 95
) -> dict[str, np.ndarray]:
    """1/sigma_ground per dataset, scaled to [0, 1] by that dataset's own precision.

    Scaled by the `percentile`-th precision (not its max, which a
    single near-zero-sigma outlier could dominate) and clipped.
    Normalizing per dataset rather than by a pooled max keeps every
    dataset's own spread visible even when their typical uncertainty
    differs by orders of magnitude.
    """
    alphas = {}
    for name, ds in paired_datasets.items():
        precision = 1.0 / ds["sigma_ground"].to_numpy()
        scale = np.nanpercentile(precision, percentile)
        alphas[name] = np.clip(precision / scale, 0, 1)
    return alphas


def plot_paired_scatter_by_dataset(
    paired_datasets: dict[str, xr.Dataset],
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """Paired ground vs satellite scatter pooled across ground datasets.

    Color-coded and labelled by source dataset. Point opacity is
    proportional to measurement precision (1/sigma_ground), so
    uncertain points fade out.
    """
    alphas = _uncertainty_alpha(paired_datasets)
    for name, paired in paired_datasets.items():
        plt.scatter(
            paired["satellite"], paired["ground"], alpha=alphas[name], label=name
        )
    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground {gas}")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_paired_scatter_by_lat(
    paired_datasets: dict[str, xr.Dataset],
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """Paired ground vs satellite scatter pooled across ground datasets.

    Colored by latitude. Point opacity is proportional to measurement
    precision (1/sigma_ground), matching plot_paired_scatter_by_dataset.
    """
    alphas = _uncertainty_alpha(paired_datasets)
    combined = xr.concat(list(paired_datasets.values()), dim="points")
    alpha = np.concatenate([alphas[name] for name in paired_datasets])

    sc = plt.scatter(
        combined["satellite"],
        combined["ground"],
        c=combined["lat"],
        cmap="coolwarm",
        alpha=alpha,
    )
    plt.colorbar(sc, label="Latitude")
    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground {gas}")
    plt.title(title)
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


# (conversion factor from mole fraction, unit label) -- the conventional
# reporting unit per gas, ppb for CH4 and ppm for CO2.
_UNIT_CONVERSION = {
    "ch4": (1e9, "ppb"),
    "co2": (1e6, "ppm"),
}


def plot_paired_timeseries(
    paired_datasets: dict[str, xr.Dataset],
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """Ground and satellite mixing ratios over time, pooled across all datasets.

    Converted to this gas's conventional reporting unit (see
    _UNIT_CONVERSION). No transparency and circular markers for both
    series, so individual points stay directly comparable.
    """
    combined = xr.concat(list(paired_datasets.values()), dim="points")
    factor, unit = _UNIT_CONVERSION[gas]
    # s=9 is a quarter of the default scatter marker size (36), to cut
    # down on overlap between the two series.
    plt.scatter(
        combined["time"],
        combined["ground"] * factor,
        marker="o",
        s=9,
        label="Ground",
    )
    plt.scatter(
        combined["time"],
        combined["satellite"] * factor,
        marker="o",
        s=9,
        label="Satellite",
    )
    plt.xlabel("Time")
    plt.ylabel(f"x{gas} ({unit})")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_paired_scatter_by_lat_multiplot(
    paired_datasets: dict[str, xr.Dataset],
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """One subplot per ground dataset, colored by latitude, sharing scales.

    Opacity is proportional to measurement precision (1/sigma_ground);
    subplots share a color scale, opacity scale, and y-axis so datasets
    are directly comparable.
    """
    alphas = _uncertainty_alpha(paired_datasets)
    all_lat = np.concatenate([ds["lat"].to_numpy() for ds in paired_datasets.values()])
    # Symmetric around 0 (rather than the data's raw min/max) so the
    # diverging colormap centers its white midpoint on the equator.
    lat_abs_max = np.nanmax(np.abs(all_lat))
    vmin, vmax = -lat_abs_max, lat_abs_max
    all_ground = np.concatenate(
        [ds["ground"].to_numpy() for ds in paired_datasets.values()]
    )
    ymin, ymax = np.nanmin(all_ground), np.nanmax(all_ground)

    n = len(paired_datasets)
    # sharey=True is avoided here: combined with these datasets' mismatched
    # y-ranges it triggers a matplotlib rendering bug that silently drops
    # the title on every subplot but the first. Setting a matching ylim on
    # each axis by hand gives the same shared-axis look without it. (For
    # the same reason, tick_params(labelleft=False) -- to hide the
    # redundant y-tick labels on the non-first panels -- is avoided too;
    # it alone reproduces the same bug.)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    axes = np.atleast_1d(axes)

    sc = None
    for ax, (name, paired) in zip(axes, paired_datasets.items(), strict=True):
        sc = ax.scatter(
            paired["satellite"],
            paired["ground"],
            c=paired["lat"],
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            alpha=alphas[name],
        )
        ax.set_xlabel(f"Satellite x{gas}")
        ax.set_title(name)
        ax.grid(True)
        ax.set_ylim(ymin, ymax)

    axes[0].set_ylabel(f"Ground {gas}")
    fig.colorbar(sc, ax=list(axes), label="Latitude")
    fig.suptitle(title)
    fig.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_map(
    paired: xr.Dataset, gas: str, title: str, save_file_name: str, plots_dir: Path
):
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
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
