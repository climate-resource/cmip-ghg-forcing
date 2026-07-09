"""
Utils for plotting data
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from local.processing.pair_selection_NOAA_flask import get_matching_data
from local.processing.utils import get_sat_data_at_ground_coords, get_scaling

PLOTS_DIR = "plots"

def plot_fit(sat:xr.Dataset, gb:xr.Dataset, sf:float, gas:str, station_name:str):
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


def plot_fit_intercept(sat:xr.Dataset, gb:xr.Dataset, sf:float, intercept:float, gas:str, station_name:str):  # noqa: E501, PLR0913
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
    print('uhhhh')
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
    sat[f"x{gas}"] = sat[f"x{gas}"].where(sat[f"x{gas}"] >= 0, np.nan)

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

def make_sat_times_mask(gb:xr.Dataset, sat:xr.Dataset, gas):
    """Return mask of valid times with sat values"""
    valid_sat_times = sat.time.values[~np.isnan(sat["x" + gas].values)]
    gb_time = gb["time"]

    return np.isin(gb_time, valid_sat_times)
