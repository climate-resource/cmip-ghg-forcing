"""
Flask data is a bit tricky: let's check it
"""

from local.processing.utils import (
    get_all_matched_data,
    get_noaa_flask_files,
    get_sat_data,
)

gas = "ch4"
sat_data = get_sat_data(gas)
noaa_flask_files = get_noaa_flask_files(gas)

all_NOAA_flask_sat, all_NOAA_flask, all_NOAA_flask_lat = get_all_matched_data(
    noaa_flask_files, sat_data, gas, flask=True
)
print(all_NOAA_flask)
print(all_NOAA_flask_sat)

