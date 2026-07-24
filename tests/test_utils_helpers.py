"""
Tests for the smaller shared helpers in utils.py:

filter_qc, get_scaling,
clean_sat, set_time_at_start_of_month.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from local.utils.general import (
    SAT_DEFAULT,
    clean_sat,
    filter_qc,
    get_scaling,
    set_time_at_start_of_month,
)


def make_qc_dataset(qcflags):
    n = len(qcflags)
    return xr.Dataset(
        {
            "value": ("obs", np.arange(n, dtype=float)),
            "qcflag": ("obs", np.asarray(qcflags)),
        }
    )


def test_filter_qc_keeps_clean_flags():
    ds = make_qc_dataset(["...", "..."])
    filtered = filter_qc(ds)
    assert filtered.sizes["obs"] == 2


def test_filter_qc_rejects_flagged_first_character():
    ds = make_qc_dataset(["...", "R.."])
    filtered = filter_qc(ds)
    assert filtered.sizes["obs"] == 1
    assert filtered["value"].to_numpy()[0] == 0.0


def test_filter_qc_second_character_does_not_exclude():
    # filter_config["background"] is False -- a non-"." second character
    # must NOT cause the observation to be dropped.
    ds = make_qc_dataset(["...", ".X."])
    filtered = filter_qc(ds)
    assert filtered.sizes["obs"] == 2


def test_filter_qc_rejects_unchecked_third_character():
    ds = make_qc_dataset(["...", "..X"])
    filtered = filter_qc(ds)
    assert filtered.sizes["obs"] == 1
    assert filtered["value"].to_numpy()[0] == 0.0


@pytest.mark.parametrize("gas,expected", [("ch4", 1e9), ("co2", 1e6)])
def test_get_scaling_known_gases(gas, expected):
    assert get_scaling(gas) == expected


def test_get_scaling_unknown_gas_raises():
    with pytest.raises(ValueError):
        get_scaling("n2o")


def test_clean_sat_masks_default_and_negative_values():
    da = xr.DataArray(
        [1.5e-6, -1.0, SAT_DEFAULT, 0.0],
        dims="points",
    )
    sat = xr.Dataset({"xch4": da})

    cleaned = clean_sat(sat, "ch4")
    values = cleaned["xch4"].to_numpy()

    assert values[0] == pytest.approx(1.5e-6)
    assert np.isnan(values[1])  # negative
    assert np.isnan(values[2])  # fill value
    assert values[3] == 0.0  # zero is physically valid, must survive


def test_set_time_at_start_of_month_snaps_to_month_start():
    ds = xr.Dataset(coords={"time": pd.to_datetime(["2020-01-15", "2020-02-20"])})
    snapped = set_time_at_start_of_month(ds)

    assert list(snapped["time"].to_numpy()) == list(
        pd.to_datetime(["2020-01-01", "2020-02-01"])
    )
