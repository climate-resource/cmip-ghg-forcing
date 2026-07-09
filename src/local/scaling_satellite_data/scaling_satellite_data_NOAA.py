"""
Scaling with factor fro linear fit
"""

import numpy as np
import xarray as xr

gas = 'ch4'

scaling_factor = 1.045947 # CH4
#scaling_factor = 1.005264 # CO2

SAT_DEFAULT = 1.0e20
SAT_GAS = 'x' + gas

PLOTS_PATH = "plots/"
DATA_PATH = "data/"
GROUND_PATH = f"{DATA_PATH}ground_based_data/NOAA/{gas}_surface-insitu_ccgg_netCDF/"
SAT_PATH = f"{DATA_PATH}/satellite_data/OBS4MIPs/"
OUTPUT_FILE = f"{DATA_PATH}/scaled/{gas}_OBS4MIPs_to_all_gb_flask_linear_fit.nc"

sat_data = xr.open_dataset(
    f"{SAT_PATH}/200301_202312-C3S-L3_X{gas.upper()}-GHG_PRODUCTS-MERGED-MERGED-OBS4MIPS-MERGED-v4.6.nc"
)
sat_data[SAT_GAS] = sat_data[SAT_GAS].where(sat_data[SAT_GAS] != SAT_DEFAULT, np.nan)

# Using scaling from linear fit
sat_data[SAT_GAS] = sat_data[SAT_GAS] * scaling_factor

sat_data.attrs["Scaling"] = [
    "Fit: linear",
    "Data: All ground and flask observation",
]

# NOTE: a difference with the original sat file is that my def value is nan
#       as god intended

sat_data.to_netcdf(OUTPUT_FILE)
