"""
Gif of NOAAFlask measurement data
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from local.processing.utils_old import filter_qc

gas = "co2"
method = "flask"

data_path = Path(
    f"data/ground_based_data/NOAA/{gas}_surface-{method}_ccgg_netCDF/"
)

plots_path = "plots/"

files = sorted(data_path.glob(f"{gas}_*_event.nc"))

filter_config = {
    'reject':True,
    'selection':False,
    'information':True,
}

datasets = []

for file in files:
    ds = xr.open_dataset(file)
    ds["value"] = ds["value"].where(ds["value"] >= 0, np.nan)
    ds = filter_qc(ds, filter_config=filter_config)
    datasets.append(ds)

print('ieuf')

ds_all = xr.concat(datasets, dim="obs")
ds_all = ds_all.sortby("time")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Sort chronologically
lon = ds_all["longitude"].values
lat = ds_all["latitude"].values
value = ds_all["value"].values
time = ds_all["time"].values

fig, ax = plt.subplots(figsize=(12, 6))
print('ieuf')

sc = ax.scatter(
    [],
    [],
    c=[],
    s=15,
    cmap="viridis",
    vmin=np.nanpercentile(value, 1),
    vmax=np.nanpercentile(value, 99),
)

plt.colorbar(sc, ax=ax, label="Value")

ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

title = ax.set_title("")

step = 200  # show N new measurements per frame
print('ieuf')

n_frames = int(np.ceil(len(time) / step))

def update(frame):

    end = min((frame + 1) * step, len(time))

    sc.set_offsets(
        np.column_stack((lon[:end], lat[:end]))
    )
    sc.set_array(value[:end])

    title.set_text(
        np.datetime_as_string(time[end-1], unit="D")
    )

    return sc, title
print('ieuf')

anim = FuncAnimation(
    fig,
    update,
    frames=n_frames,
    interval=50,
    blit=True,
)
print('last ieuf')

anim.save(
    "plots/noaa_flask_accumulating.gif",
    writer=PillowWriter(fps=20),
    dpi=80,
)

print('done')
