"""
Tests for the shared fit-evaluation infrastructure in utils_fits.py.

evaluate() is the source of truth every fit_*.py script trusts when
comparing strategies, and save_eval_csv/build_eval_rows/run_all_datasets
are what actually persists those numbers for the report -- bugs here
would silently corrupt every fit comparison, not just one.
"""

import cloudpickle
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import local.utils.fits as utils_fits
from local.utils.fits import (
    FitResult,
    build_eval_rows,
    evaluate,
    final_fit,
    run_all_datasets,
    save_eval_csv,
    split_paired,
)


def make_paired(n, gas="ch4"):
    """Build a minimal paired-style xr.Dataset with a "points" dimension."""
    return xr.Dataset(
        {
            "satellite": ("points", np.linspace(1.0, 2.0, n)),
            "ground": ("points", np.linspace(1.0, 2.0, n)),
            "weight": ("points", np.ones(n)),
        }
    )


def test_evaluate_perfect_prediction_is_zero_error_and_r2_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = evaluate(y, y, weight=np.ones_like(y))

    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_evaluate_matches_hand_computed_formulas():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    weight = np.ones_like(y_true)

    errors = y_true - y_pred
    expected_rmse = np.sqrt(np.mean(errors**2))
    expected_mae = np.mean(np.abs(errors))
    ss_res = np.sum(errors**2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    expected_r2 = 1 - ss_res / ss_tot

    metrics = evaluate(y_true, y_pred, weight)

    assert metrics["rmse"] == pytest.approx(expected_rmse)
    assert metrics["mae"] == pytest.approx(expected_mae)
    assert metrics["r2"] == pytest.approx(expected_r2)


def test_evaluate_zero_weight_point_is_ignored():
    y_true = np.array([1.0, 2.0, 3.0, 100.0])
    y_pred = np.array([1.0, 2.0, 3.0, -100.0])
    weight = np.array([1.0, 1.0, 1.0, 0.0])

    weighted = evaluate(y_true, y_pred, weight)
    without_outlier = evaluate(y_true[:3], y_pred[:3], weight[:3])

    assert weighted["rmse"] == pytest.approx(without_outlier["rmse"])
    assert weighted["mae"] == pytest.approx(without_outlier["mae"])


def test_split_paired_is_deterministic_and_covers_all_points():
    paired = make_paired(20)

    train_a, test_a = split_paired(paired, test_size=0.25)
    train_b, test_b = split_paired(paired, test_size=0.25)

    assert train_a.sizes["points"] == 15
    assert test_a.sizes["points"] == 5
    # same random_state every call -> identical split
    assert np.array_equal(
        train_a["satellite"].to_numpy(), train_b["satellite"].to_numpy()
    )
    assert np.array_equal(
        test_a["satellite"].to_numpy(), test_b["satellite"].to_numpy()
    )
    # every point appears in exactly one of train/test
    combined = np.concatenate(
        [train_a["satellite"].to_numpy(), test_a["satellite"].to_numpy()]
    )
    assert sorted(combined) == sorted(paired["satellite"].to_numpy())


def test_build_eval_rows_shape_and_values():
    train = make_paired(8)
    test = make_paired(2)
    train_metrics = {"rmse": 1.0, "r2": 0.9, "mae": 0.5}
    test_metrics = {"rmse": 1.5, "r2": 0.8, "mae": 0.7}

    train_row, test_row = build_eval_rows(
        "AGAGE", train, train_metrics, test, test_metrics
    )

    assert train_row == {
        "dataset": "AGAGE",
        "split": "train",
        "n_points": 8,
        **train_metrics,
    }
    assert test_row == {
        "dataset": "AGAGE",
        "split": "test",
        "n_points": 2,
        **test_metrics,
    }


def test_save_eval_csv_writes_expected_columns(tmp_path):
    rows = [
        {
            "dataset": "AGAGE",
            "split": "train",
            "n_points": 8,
            "rmse": 1.0,
            "r2": 0.9,
            "mae": 0.5,
        },
        {
            "dataset": "AGAGE",
            "split": "test",
            "n_points": 2,
            "rmse": 1.5,
            "r2": 0.8,
            "mae": 0.7,
        },
    ]

    save_eval_csv(tmp_path, "linear", "ch4", rows)
    df = pd.read_csv(tmp_path / "linear.csv")

    assert list(df["fit_name"]) == ["linear", "linear"]
    assert list(df["gas"]) == ["ch4", "ch4"]
    assert list(df["dataset"]) == ["AGAGE", "AGAGE"]
    assert list(df["split"]) == ["train", "test"]
    assert df["n_points"].tolist() == [8, 2]


def _fake_fit(paired):
    return 2.0


def _fake_predict(sf, paired):
    return sf * paired["satellite"].to_numpy()


def _fake_describe(params):
    (sf,) = params
    return f"ground = {sf} * satellite"


def _fake_multi_fit(paired):
    return (1.0, 2.0, 3.0)


def test_run_all_datasets_runs_each_dataset_plus_combined_and_saves(tmp_path):
    paired_datasets = {"AGAGE": make_paired(4), "NOAA_flask": make_paired(6)}
    calls = []

    def fake_validation_fit(paired, gas, name, save_file_name, plots_dir, **kwargs):
        calls.append((name, paired.sizes["points"], kwargs))
        return build_eval_rows(
            name,
            paired,
            {"rmse": 0.0, "r2": 1.0, "mae": 0.0},
            paired,
            {"rmse": 0.0, "r2": 1.0, "mae": 0.0},
        )

    run_all_datasets(
        "linear",
        "ch4",
        paired_datasets,
        plots_dir=tmp_path,
        eval_dir=tmp_path,
        validation_fit=fake_validation_fit,
        combined_kwargs={"plot_by_lat": True},
    )

    called_names = [c[0] for c in calls]
    assert called_names == ["AGAGE", "NOAA_flask", "all datasets combined"]
    # combined_kwargs is only threaded through to the combined call
    assert calls[0][2] == {}
    assert calls[1][2] == {}
    assert calls[2][2] == {"plot_by_lat": True}
    # combined pool size is the sum of the individual datasets
    assert calls[2][1] == 4 + 6

    df = pd.read_csv(tmp_path / "linear.csv")
    assert (
        len(df) == 6
    )  # 3 groups (AGAGE, NOAA_flask, combined) x 2 splits (train/test)


def test_save_fit_result_persists_a_loadable_artifact(tmp_path, monkeypatch):
    """Check the artifact round-trips through a fresh process.

    save_fit_result's whole point: scale_satellite_data.py should be able to
    joblib.load the file back and call predict() without importing anything
    fit-specific -- this checks that round trip end to end.
    """
    monkeypatch.setattr(utils_fits, "FITS_DIR", tmp_path)
    paired = make_paired(6)

    result = final_fit(
        "ch4", "fake_fit", _fake_fit, _fake_predict, _fake_describe, paired
    )

    assert isinstance(result, FitResult)
    assert result.params == (2.0,)
    assert result.description == "ground = 2.0 * satellite"
    assert result.n_points == 6

    with (tmp_path / "ch4" / "fake_fit.pkl").open("rb") as f:
        loaded = cloudpickle.load(f)
    assert loaded.fit_name == "fake_fit"
    assert loaded.params == (2.0,)
    assert loaded.description == "ground = 2.0 * satellite"
    assert np.array_equal(
        loaded.predict(*loaded.params, paired), _fake_predict(2.0, paired)
    )


def test_save_fit_result_does_not_wrap_an_already_tuple_result(tmp_path, monkeypatch):
    """Check that already-tuple fit_fn results aren't wrapped again.

    fit_fn results that are already tuples (e.g. (a, b, c)) shouldn't become
    ((a, b, c),) -- predict() expects the params unpacked as *params.
    """
    monkeypatch.setattr(utils_fits, "FITS_DIR", tmp_path)
    paired = make_paired(4)

    # describe_fn is only ever called, never persisted, so a local lambda is fine here
    result = final_fit(
        "ch4", "fake_multi", _fake_multi_fit, _fake_predict, lambda p: "", paired
    )

    assert result.params == (1.0, 2.0, 3.0)
