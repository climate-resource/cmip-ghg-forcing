"""
Plotting trends for CH4 for all ground based observation stations from NOAA

"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

gas = "co2"
method = "flask"

data_path = Path(
    f"data/ground_based_data/NOAA/{gas}_surface-{method}_ccgg_netCDF/"
)

plots_path = "plots/"


def plot_trends(files, title, save_file):
    """Plot trends of NOAA ground based obs"""
    fig, ax = plt.subplots()

    for file in files:
        ds = xr.open_dataset(file)
        ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
        ds = filter_qc(ds, filter_config, qc_var="qcflag")

        line, = ax.plot(ds["time"], ds["value"], label=file.stem)
        color = line.get_color()

        ax.fill_between(
            ds["time"],
            ds["value"] - ds["value_unc"],
            ds["value"] + ds["value_unc"],
            color=color,
            alpha=0.2,
        )

    #ax.legend() # Legend is too huge
    ax.set_title(title)

    fig.savefig(f"{plots_path}{save_file}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)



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


filter_config = {
    'reject':True,
    'selection':False,
    'information':True,
}

files = sorted(data_path.glob(f"{gas}_*_event.nc"))

#plot_trends(files, title="Ground based obs, selecting TFF", save_file="NOAA_flask_trends_TFF")

datasets = []

for file in files:
    ds = xr.open_dataset(file)
    ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
    ds = filter_qc(ds, filter_config, qc_var="qcflag")
    datasets.append(ds)


ds_all = xr.concat(datasets, dim="obs")
ds_all = ds_all.sortby("time")


## Plot monthly averages over lat bands

lat_edges = np.arange(-90, 91, 10)
lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2

lat_band = xr.DataArray(
    pd.cut(
        ds["latitude"].values,
        bins=lat_edges,
        labels=lat_centers,
    ).astype(float),
    dims="obs",
)

ds = ds.assign_coords(lat_band=lat_band)

ds = ds.assign_coords(
    month=ds["time"].dt.floor("MS")
)

df = ds[["value"]].to_dataframe().reset_index()

monthly = (
    df.groupby(["month", "lat_band"])["value"]
      .mean()
      .unstack()
)

fig, ax = plt.subplots(figsize=(10, 8))

pcm = ax.pcolormesh(
    monthly.columns,
    monthly.index,
    monthly.values,
    shading="nearest",
)

plt.colorbar(pcm, ax=ax, label="CO₂")

ax.set_xlabel("Latitude")
ax.set_ylabel("Month")


ax.set_title(f"{gas} NOAA flask data mothly averaged per lat band")


fig.savefig(f"{plots_path}{gas}_NOAA_flask_monthly_lat_bands.png", dpi=300, bbox_inches="tight")
plt.close(fig)

"""
## Plot all


fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.coastlines()

sc = ax.scatter(
    ds_all.longitude,
    ds_all.latitude,
    c=ds_all.value,
    s=8,
    alpha = 0.3,
    cmap="viridis",
    transform=ccrs.PlateCarree(),
)

plt.colorbar(sc, ax=ax, label=ds["value"].attrs.get("units", ""))


ax.set_title(f"{gas} NOAA flask locations")


fig.savefig(f"{plots_path}{gas}_NOAA_flask_distribution.png", dpi=300, bbox_inches="tight")
plt.close(fig)

"""


"""
## plot monthly means: this is a bad idea bc, like one can see from the plot, the ships are simply too fast. 
# the whole campaign might be in the month

monthly_datasets = []

for file in files:
    ds = xr.open_dataset(file)
    ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
    ds = filter_qc(ds, filter_config, qc_var="qcflag")

    ds = (
        ds
        .assign_coords(time=ds["time"])
        .resample(time="MS")
        .mean()
    )

    monthly_datasets.append(ds)


ds_all_monthly = xr.concat(monthly_datasets, dim="obs")
ds_all_monthly = ds_all_monthly.sortby("time")


fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.coastlines()

sc = ax.scatter(
    ds_all_monthly["longitude"],
    ds_all_monthly["latitude"],
    c= ds_all_monthly["value"],
    s=8,
    alpha = 0.3,
    cmap="viridis",
    transform=ccrs.PlateCarree(),
)

plt.colorbar(sc, ax=ax, label=ds["value"].attrs.get("units", ""))

ax.set_title(f"{gas} NOAA flask locations")


fig.savefig(f"{plots_path}{gas}_NOAA_flask_monthly_dist.png", dpi=300, bbox_inches="tight")
plt.close(fig)
"""