"""

Select points

Brutal selection of points that have both satellite value and
ground based measurements from AGAGE

"""

from pathlib import Path

import xarray as xr
from matplotlib import pyplot as plt

from local.processing.utils import get_agage_files, get_clean_sat_data, get_scaling

PAIRED_DIR = Path("data/paired")
PLOTS_DIR = Path("plots")


def collocate_ground_satellite(file_names, sat_ds, gas):
    """
    Collocate ground-based observations onto the satellite grid.

    Each station's observations are placed at their nearest satellite
    grid cell. Grid cells and months where either ground or satellite
    data is missing are dropped.

    Parameters
    ----------
    file_names : list[str] or list[Path]
        Ground-based NetCDF files.
    sat_ds : xr.Dataset
        Satellite dataset containing x{gas}.
    gas : str
        Gas name, e.g. "ch4".

    Returns
    -------
    xr.Dataset
        Dataset with a single "points" dimension holding only the
        (time, lat, lon) combinations where both ground and satellite
        data exist, both in satellite mole fraction units.
    """
    station_grids = []

    for fname in file_names:
        obs = xr.open_dataset(fname)

        lat = obs.attrs["inlet_latitude"]
        lon = obs.attrs["inlet_longitude"]

        # nearest satellite grid point
        nearest = sat_ds.sel(lat=lat, lon=lon, method="nearest")

        # ground data is in units of 1e-9 (ppb); satellite is a raw mole
        # fraction, so scale ground down to match
        mf = obs["mf"] / get_scaling(gas)
        mf.attrs["units"] = sat_ds[f"x{gas}"].attrs.get("units", "1")
        mf = mf.expand_dims(lat=[nearest.lat.item()], lon=[nearest.lon.item()])

        # place onto the full satellite grid, nan everywhere else
        station_grids.append(
            mf.reindex(lat=sat_ds.lat, lon=sat_ds.lon, time=sat_ds.time)
        )

        obs.close()

    # combine stations, averaging where two stations share a grid cell
    ground = xr.concat(station_grids, dim="station").mean(dim="station", skipna=True)
    ground = ground.transpose(*sat_ds[f"x{gas}"].dims)

    paired = xr.Dataset(
        data_vars=dict(
            satellite=sat_ds[f"x{gas}"],
            ground=ground,
        )
    )

    # keep only points where both ground and satellite exist
    paired = paired.stack(points=("time", "lat", "lon"))
    paired = paired.dropna(dim="points", how="any")
    return paired.reset_index("points")


def plot_paired_data(paired, gas):
    """Scatter plot of matched ground vs satellite values."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.scatter(paired["satellite"], paired["ground"], alpha=0.3)
    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground x{gas}")
    plt.title("Paired ground vs satellite data (AGAGE)")
    plt.grid(True)
    plt.savefig(PLOTS_DIR / f"AGAGE_paired_scatter_{gas}.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    gas = "ch4"

    agage_files = get_agage_files(gas)
    sat_data = get_clean_sat_data(gas)
    paired = collocate_ground_satellite(agage_files, sat_data, gas)

    PAIRED_DIR.mkdir(parents=True, exist_ok=True)
    paired.to_netcdf(PAIRED_DIR / f"AGAGE_{gas}_paired.nc")

    plot_paired_data(paired, gas)
