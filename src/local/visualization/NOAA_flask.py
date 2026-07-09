"""
Plotting trends for CH4 for all ground based observation stations from NOAA

"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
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


        # Plot the line and get its color
        line, = ax.plot(ds["time"], ds["value"], label=file.stem)
        color = line.get_color()

        # Use the same color for the uncertainty band
        ax.fill_between(
            ds["time"],
            ds["value"] - ds["value_unc"],
            ds["value"] + ds["value_unc"],
            color=color,
            alpha=0.2,
        )
        print('one down')

    #ax.legend()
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
    'selection':True,
    'information':True,
}

files = sorted(data_path.glob(f"{gas}_*_event.nc"))

#plot_trends(files, title="Ground based obs, selecting TFF", save_file="NOAA_flask_trends_TFF")

# TODO: the latitude is actually a variable, but they also keep
#       it as an attr, making it so that I assign the wrong lat
#       at the moment. Fix this and plot the actual positions




datasets = []

for file in files:
    ds = xr.open_dataset(file)
    ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
    ds = filter_qc(ds, filter_config, qc_var="qcflag")
    datasets.append(ds)


ds_all = xr.concat(datasets, dim="obs")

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
