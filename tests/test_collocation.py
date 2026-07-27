"""
Tests for collocate_ground_satellite / collocate_flask_ground_satellite.

These are the pipeline's most consequential functions: they decide which
ground observation gets paired with which satellite grid cell. A silent
mistake here (wrong nearest-neighbour, wrong scaling, wrong averaging)
would not crash anything -- it would just quietly feed wrong pairs into
every fit downstream.
"""

import numpy as np
import pandas as pd
import xarray as xr

from local.utils.general import (
    collocate_flask_ground_satellite,
    collocate_ground_satellite,
)

TIMES = pd.to_datetime(["2020-01-01", "2020-02-01"])
LATS = [-10.0, 10.0]
LONS = [-10.0, 10.0]


def make_sat_ds(gas="ch4"):
    """2x2x2 satellite grid (time, lat, lon) with distinct known values."""
    data = np.array(
        [
            [
                [1.80e-6, 1.81e-6],
                [1.82e-6, 1.83e-6],
            ],  # Jan: [lat=-10, lat=10] x [lon=-10, lon=10]
            [[1.84e-6, 1.85e-6], [1.86e-6, 1.87e-6]],  # Feb
        ]
    )
    da = xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
    )
    stderr_da = xr.DataArray(
        np.full_like(data, 1e-8),
        dims=("time", "lat", "lon"),
        coords={"time": TIMES, "lat": LATS, "lon": LONS},
    )
    return xr.Dataset({f"x{gas}": da, f"x{gas}_stderr": stderr_da})


def test_collocate_ground_satellite_basic(tmp_path):
    """A single fixed station (AGAGE-style: time already a coordinate)."""
    sat_ds = make_sat_ds("ch4")

    station = xr.Dataset(
        {
            "mf": ("time", np.array([1900.0, 1910.0])),
            "mf_repeatability": ("time", np.array([0.5, 0.5])),
        },
        coords={"time": TIMES},
        attrs={"inlet_latitude": 10.0, "inlet_longitude": -10.0},
    )
    path = tmp_path / "agage_station.nc"
    station.to_netcdf(path)

    paired = collocate_ground_satellite(
        [path],
        sat_ds,
        gas="ch4",
        lat_attr="inlet_latitude",
        lon_attr="inlet_longitude",
        value_var="mf",
        sigma_var="mf_repeatability",
    )
    df = paired.to_dataframe().sort_values("time").reset_index(drop=True)

    assert len(df) == 2
    assert np.allclose(df["ground"], [1900.0 / 1e9, 1910.0 / 1e9])
    assert np.allclose(df["satellite"], [1.82e-6, 1.86e-6])
    assert (df["weight"] == 1.0).all()


def test_collocate_ground_satellite_noaa_time_variable(tmp_path):
    """NOAA in-situ style: time is a plain data variable on an unindexed dim."""
    sat_ds = make_sat_ds("ch4")

    station = xr.Dataset(
        {
            "value": ("obs", np.array([1900.0, 1910.0])),
            "value_std_dev": ("obs", np.array([0.5, 0.5])),
            "time": ("obs", TIMES),
        },
        attrs={"site_latitude": 10.0, "site_longitude": -10.0},
    )
    path = tmp_path / "noaa_station.nc"
    station.to_netcdf(path)

    paired = collocate_ground_satellite(
        [path],
        sat_ds,
        gas="ch4",
        lat_attr="site_latitude",
        lon_attr="site_longitude",
        value_var="value",
        sigma_var="value_std_dev",
    )
    df = paired.to_dataframe().sort_values("time").reset_index(drop=True)

    assert len(df) == 2
    assert np.allclose(df["ground"], [1900.0 / 1e9, 1910.0 / 1e9])
    assert np.allclose(df["satellite"], [1.82e-6, 1.86e-6])


def test_collocate_ground_satellite_averages_colocated_stations(tmp_path):
    """Two stations on the same grid cell are averaged, not summed or overwritten."""
    sat_ds = make_sat_ds("ch4")

    jan = TIMES[:1]
    station_a = xr.Dataset(
        {
            "mf": ("time", np.array([2000.0])),
            "mf_repeatability": ("time", np.array([0.5])),
        },
        coords={"time": jan},
        attrs={"inlet_latitude": 10.0, "inlet_longitude": -10.0},
    )
    station_b = xr.Dataset(
        {
            "mf": ("time", np.array([2200.0])),
            "mf_repeatability": ("time", np.array([0.5])),
        },
        coords={"time": jan},
        attrs={"inlet_latitude": 10.0, "inlet_longitude": -10.0},
    )
    path_a = tmp_path / "station_a.nc"
    path_b = tmp_path / "station_b.nc"
    station_a.to_netcdf(path_a)
    station_b.to_netcdf(path_b)

    paired = collocate_ground_satellite(
        [path_a, path_b],
        sat_ds,
        gas="ch4",
        lat_attr="inlet_latitude",
        lon_attr="inlet_longitude",
        value_var="mf",
        sigma_var="mf_repeatability",
    )
    df = paired.to_dataframe()

    # Only January survives: February has no data from either station, so
    # after combining and dropping incomplete points that grid cell is nan.
    assert len(df) == 1
    assert np.isclose(df["ground"].iloc[0], (2000.0 + 2200.0) / 2 / 1e9)


def test_collocate_ground_satellite_drops_invalid_values(tmp_path):
    """Non-physical (<=0) readings are masked out, not paired as zero/negative."""
    sat_ds = make_sat_ds("ch4")

    station = xr.Dataset(
        {
            "mf": ("time", np.array([-999.0, 1910.0])),
            "mf_repeatability": ("time", np.array([0.5, 0.5])),
        },
        coords={"time": TIMES},
        attrs={"inlet_latitude": 10.0, "inlet_longitude": -10.0},
    )
    path = tmp_path / "station.nc"
    station.to_netcdf(path)

    paired = collocate_ground_satellite(
        [path],
        sat_ds,
        gas="ch4",
        lat_attr="inlet_latitude",
        lon_attr="inlet_longitude",
        value_var="mf",
        sigma_var="mf_repeatability",
    )
    df = paired.to_dataframe()

    assert len(df) == 1
    assert np.isclose(df["ground"].iloc[0], 1910.0 / 1e9)


def make_flask_file(path, lats, lons, times, values, qcflags=None):  # noqa: PLR0913
    """Write a minimal NOAA-flask-style event file: one row per observation."""
    n = len(values)
    ds = xr.Dataset(
        {
            "value": ("obs", np.asarray(values, dtype=float)),
            "latitude": ("obs", np.asarray(lats, dtype=float)),
            "longitude": ("obs", np.asarray(lons, dtype=float)),
            "time": ("obs", pd.to_datetime(times)),
            "qcflag": (
                "obs",
                np.asarray(qcflags if qcflags is not None else ["..."] * n),
            ),
        }
    )
    ds.to_netcdf(path)
    return path


def test_collocate_flask_ground_satellite_basic(tmp_path):
    """Two observations in the same month/grid-cell are averaged and weighted.

    Weighted by the fraction of the month's days that were actually sampled.
    """
    sat_ds = make_sat_ds("ch4")

    path = make_flask_file(
        tmp_path / "flask.nc",
        lats=[10.0, 10.0],
        lons=[-10.0, -10.0],
        times=["2020-01-05", "2020-01-15"],
        values=[1900.0, 1910.0],
    )

    paired = collocate_flask_ground_satellite([path], sat_ds, gas="ch4")
    df = paired.to_dataframe()

    assert len(df) == 1
    assert np.isclose(df["ground"].iloc[0], (1900.0 + 1910.0) / 2 / 1e9)
    assert np.isclose(df["satellite"].iloc[0], 1.82e-6)
    # 2 distinct sampled days in a 31-day January
    assert np.isclose(df["weight"].iloc[0], 2 / 31)


def test_collocate_flask_ground_satellite_applies_qc_filter(tmp_path):
    """Observations flagged as rejected (non-'.' first qcflag) are excluded."""
    sat_ds = make_sat_ds("ch4")

    path = make_flask_file(
        tmp_path / "flask_qc.nc",
        lats=[10.0, 10.0],
        lons=[-10.0, -10.0],
        times=["2020-01-05", "2020-01-15"],
        values=[1900.0, 999999.0],
        qcflags=["...", "R.."],  # second observation rejected
    )

    paired = collocate_flask_ground_satellite([path], sat_ds, gas="ch4")
    df = paired.to_dataframe()

    assert len(df) == 1
    assert np.isclose(df["ground"].iloc[0], 1900.0 / 1e9)
    assert np.isclose(df["weight"].iloc[0], 1 / 31)
