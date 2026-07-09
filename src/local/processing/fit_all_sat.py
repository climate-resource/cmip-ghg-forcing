"""

Calculate scaling factor for all ground based datasets and flask data
"""

import numpy as np

from local.processing.utils import (
    get_agage_files,
    get_all_matched_data,
    get_noaa_files,
    get_noaa_flask_files,
    get_sat_data,
)
from local.processing.utils_fits import linear_fit, nonlinear_fit_lat
from local.processing.utils_plots import plot_fit, plot_fit_to_obs

if __name__ == "__main__":
    gas = "ch4"

    sat_data = get_sat_data(gas)
    agage_files = get_agage_files(gas)
    noaa_gb_files = get_noaa_files(gas)
    noaa_flask_files = get_noaa_flask_files(gas)

    all_AGAGE_sat, all_AGAGE_gb, all_AGAGE_lat = get_all_matched_data(
        agage_files, sat_data, gas
    )
    all_NOAA_gb_sat, all_NOAA_gb, all_NOAA_gb_lat = get_all_matched_data(
        noaa_gb_files, sat_data, gas
    )
    all_NOAA_flask_sat, all_NOAA_flask, all_NOAA_flask_lat = get_all_matched_data(
        noaa_flask_files, sat_data, gas, flask=True
    )

    # Bet this could be more elegant,
    # but basically we don't have agage data for co2
    if gas == 'ch4':
        all_sat = np.concatenate([all_AGAGE_sat, all_NOAA_gb_sat, all_NOAA_flask_sat])
        all_gb = np.concatenate([all_AGAGE_gb, all_NOAA_gb, all_NOAA_flask])
        all_lat = np.concatenate([all_AGAGE_lat, all_NOAA_gb_lat, all_NOAA_flask_lat])

        mask = np.isfinite(all_sat) & np.isfinite(all_gb)
        all_sat = all_sat[mask]
        all_gb = all_gb[mask]
        all_lat = all_lat[mask]

        #sf_agage = linear_fit(all_AGAGE_gb, all_AGAGE_sat)
        #print(f"Global scaling factor for AGAGE = {sf_agage}")
        #plot_fit(all_AGAGE_sat, all_AGAGE_gb, sf_agage, gas, "AGAGE_all")
    else:
        all_sat = np.concatenate([all_NOAA_gb_sat, all_NOAA_flask_sat])
        all_gb = np.concatenate([all_NOAA_gb, all_NOAA_flask])
        all_lat = np.concatenate([all_NOAA_gb_lat, all_NOAA_flask_lat])

        mask = np.isfinite(all_sat) & np.isfinite(all_gb)
        all_sat = all_sat[mask]
        all_gb = all_gb[mask]
        all_lat = all_lat[mask]


    ## Linear fits
    sf_noaa = linear_fit(all_NOAA_gb, all_NOAA_gb_sat)
    sf_flask = linear_fit(all_NOAA_flask, all_NOAA_flask_sat)
    sf = linear_fit(all_gb, all_sat)

    print(f"Global scaling factor for NOAA = {sf_noaa}")
    print(f"Global scaling factor for NOAA flask = {sf_flask}")
    print(f"Global scaling factor for AGAGE and NOAA = {sf}")

    plot_fit(all_NOAA_gb_sat, all_NOAA_gb, sf_noaa, gas, "NOAA_gb")
    plot_fit(all_NOAA_flask_sat, all_NOAA_flask, sf_noaa,  gas, "NOAA_flask")
    plot_fit(all_sat, all_gb, sf, gas, "all")


    ## Fit dependent on lat
    a, b = nonlinear_fit_lat(
        all_gb,
        all_sat,
        all_lat,
    )
    print(f"sf(lat) = {a:.6f} + {b:.6e} * lat")
    gb_fit = (a + b * all_lat) * all_sat

    plot_fit_to_obs(all_gb, gb_fit, gas, title="nonlinear_observed_vs_fitted_latfit_all")

    ## TODO: Fit dependend on seasonality

    ## TODO: more complex fits, maybe adding the averaging kernels? 


# todo tomorrow: clean up that monstruosity that is the get_all_matched_data function
# todo tomorrow: gotta try more complex fits for all data, there really looks to be two clumps of data, let's go