"""
Plots for quick visualization of L3 data from OBS4MIP
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

SAT_DEFAULT = 1.0e20
gas = "co2"
sat_gas = f"x{gas}"


PLOTS_PATH = "plots/"

sat_path = "data/satellite_data/OBS4MIPs/"
sat_data = xr.open_dataset(
    f"{sat_path}/200301_202312-C3S-L3_X{gas.upper()}-GHG_PRODUCTS-MERGED-MERGED-OBS4MIPS-MERGED-v4.6.nc"
)


sat_data[sat_gas] = sat_data[sat_gas].where(sat_data[sat_gas] != SAT_DEFAULT, np.nan)
sat_data[f"{sat_gas}_stderr"] = sat_data[f"{sat_gas}_stderr"].where(
    sat_data[f"{sat_gas}_stderr"] != SAT_DEFAULT, np.nan
)

sat_data[sat_gas].mean("lon").plot()
plt.title(f"{sat_gas} zonal averaged")
plt.savefig(f"{PLOTS_PATH}{sat_gas}_zonal.png", format="png", bbox_inches="tight")
plt.close()

sat_data[f"{sat_gas}_stderr"].mean("lon").plot()
plt.title(f"{sat_gas} stderr ")
plt.savefig(f"{PLOTS_PATH}{sat_gas}_std.png", format="png", bbox_inches="tight")
plt.close()
