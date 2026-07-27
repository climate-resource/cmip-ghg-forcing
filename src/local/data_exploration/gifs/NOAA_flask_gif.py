"""
Gif of NOAA flask measurement data, built up point by point over time.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.animation import FuncAnimation, PillowWriter

from local.utils.general import filter_qc

gas = "co2"
method = "flask"
step = 400  # new measurements shown per frame

data_path = Path(f"data/ground_based_data/NOAA/{gas}_surface-{method}_ccgg_netCDF/")
plots_path = Path("plots/")

files = sorted(data_path.glob(f"{gas}_*_event.nc"))

datasets = []
for file in files:
    ds = xr.open_dataset(file)
    ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
    ds = filter_qc(ds)
    datasets.append(ds)

ds_all = xr.concat(datasets, dim="obs")
ds_all = ds_all.sortby("time")

lon = ds_all["longitude"].values
lat = ds_all["latitude"].values
value = ds_all["value"].values
time = ds_all["time"].values

fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_global()
ax.coastlines()
ax.add_feature(cfeature.BORDERS, linewidth=0.5)
ax.add_feature(cfeature.LAND, facecolor="lightgray")
ax.add_feature(cfeature.OCEAN, facecolor="white")

sc = ax.scatter(
    [],
    [],
    c=[],
    s=15,
    cmap="viridis",
    vmin=np.nanpercentile(value, 1),
    vmax=np.nanpercentile(value, 99),
    transform=ccrs.PlateCarree(),
)
plt.colorbar(sc, ax=ax, label=ds_all["value"].attrs.get("units", ""))

title = ax.set_title("")

n_frames = int(np.ceil(len(time) / step))


def update(frame):
    """Advance the animation to show all points up to the given frame."""
    end = min((frame + 1) * step, len(time))

    sc.set_offsets(np.column_stack((lon[:end], lat[:end])))
    sc.set_array(value[:end])
    title.set_text(np.datetime_as_string(time[end - 1], unit="D"))

    return sc, title


anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=True)

plots_path.mkdir(parents=True, exist_ok=True)
anim.save(
    plots_path / f"{gas}/raw/NOAA_flask_accumulating.gif",
    writer=PillowWriter(fps=20),
    dpi=80,
)
