"""
Apply each configured fit's persisted result to the full OBS4MIPs satellite grid.

For every fit in expand_fit_names(config), loads the FitResult from

data/fits/<gas>/<fit_name>.pkl

then applies the loaded predict() to the full satellite dataset,
saves the scaled result with fit metadata attached,
and plots the scaled-vs-original diff.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

from local.config import load_config
from local.utils.fits import (
    RANDOM_STATE,
    expand_fit_names,
    filter_valid_sigma,
    get_fits_dir,
)
from local.utils.general import (
    EVAL_DIR,
    get_clean_sat_data,
    get_plots_dir,
    get_sat_filename_stem,
)

SCALED_DIR = Path("data/scaled")
PAIRED_DIR = Path("data/paired")

# (conversion factor from mole fraction, unit label) -- the conventional
# reporting unit per gas, ppb for CH4 and ppm for CO2.
_UNIT_CONVERSION = {
    "ch4": (1e9, "ppb"),
    "co2": (1e6, "ppm"),
}


def apply_fit_to_grid(predict_fn, params, sat_da: xr.DataArray) -> xr.DataArray:
    """Apply a fit's predict() to the full satellite grid."""
    full = xr.Dataset({"satellite": sat_da}).stack(points=("time", "lat", "lon"))

    valid_idx = np.flatnonzero(np.isfinite(full["satellite"].to_numpy()))
    predicted = predict_fn(*params, full.isel(points=valid_idx))

    scaled_flat = np.full(full.sizes["points"], np.nan)
    scaled_flat[valid_idx] = predicted

    return xr.DataArray(
        scaled_flat, dims="points", coords={"points": full["points"]}
    ).unstack("points")


def apply_fit_ensemble_to_grid(
    predict_fn,
    param_samples: list[tuple],
    sat_da: xr.DataArray,
    sat_stderr_da: xr.DataArray,
    rng: np.random.Generator,
) -> xr.DataArray:
    """Monte Carlo standard deviation of the scaled grid.

    For each bootstrap-refit param set in param_samples, perturbs the
    grid's own satellite value by its retrieval uncertainty
    (x{gas}_stderr) and applies predict(). Accumulates the running
    mean/variance across trials with Welford's algorithm rather than
    holding every trial's full grid in memory, then returns the
    resulting per-point standard deviation: the propagated uncertainty
    on the scaled output. Points with a missing retrieval uncertainty
    get no injected noise (treated as 0), rather than propagating NaN.
    """
    full = xr.Dataset({"satellite": sat_da, "stderr": sat_stderr_da}).stack(
        points=("time", "lat", "lon")
    )
    valid_idx = np.flatnonzero(np.isfinite(full["satellite"].to_numpy()))
    valid = full.isel(points=valid_idx)
    stderr = np.nan_to_num(valid["stderr"].to_numpy())

    n_samples = len(param_samples)
    mean = np.zeros(len(valid_idx))
    m2 = np.zeros(len(valid_idx))

    for i, params in enumerate(param_samples, start=1):
        noisy_satellite = valid["satellite"].to_numpy() + rng.normal(0, stderr)
        trial = valid.assign(satellite=("points", noisy_satellite))
        predicted = predict_fn(*params, trial)

        delta = predicted - mean
        mean += delta / i
        m2 += delta * (predicted - mean)

    if n_samples > 1:
        std = np.sqrt(m2 / (n_samples - 1))
    else:
        std = np.full(len(valid_idx), np.nan)

    std_flat = np.full(full.sizes["points"], np.nan)
    std_flat[valid_idx] = std

    return xr.DataArray(
        std_flat, dims="points", coords={"points": full["points"]}
    ).unstack("points")


def get_test_metrics(gas: str, fit_name: str) -> dict:
    """rmse/r2/mae for this fit's "all datasets combined" test split, if available."""
    path = EVAL_DIR / gas / f"{fit_name}.csv"
    if not path.exists():
        return {}

    df = pd.read_csv(path)
    row = df[(df["dataset"] == "all datasets combined") & (df["split"] == "test")]
    if row.empty:
        return {}

    metrics = {
        "eval_test_rmse": float(row["rmse"].iloc[0]),
        "eval_test_r2": float(row["r2"].iloc[0]),
        "eval_test_mae": float(row["mae"].iloc[0]),
    }
    if "chi2_red_sat" in row.columns and pd.notna(row["chi2_red_sat"].iloc[0]):
        metrics["eval_test_chi2_red_sat"] = float(row["chi2_red_sat"].iloc[0])
    return metrics


def chi2_scale_factor(chi2_red_sat: float | None) -> float:
    """sqrt(chi2_red_sat), floored at 1.0.

    Standard "scale factor" calibration for a weighted fit: chi2_red_sat
    ~1 means the test-set residual scatter is already fully explained by
    sigma_ground/sigma_satellite, so the Monte Carlo propagated
    uncertainty (which only captures parameter/input uncertainty) needs
    no correction. >1 means real scatter exceeds what those inputs alone
    predict -- unmodeled structure, underestimated inputs, or both --
    so the propagated uncertainty is inflated by sqrt(chi2_red_sat) to
    match. Never scales down (<1 left alone): a below-1 value more often
    reflects a small test set than genuinely overestimated uncertainty.
    """
    if chi2_red_sat is None or not np.isfinite(chi2_red_sat) or chi2_red_sat <= 1:
        return 1.0
    return float(np.sqrt(chi2_red_sat))


def plot_diff(
    scaled_da: xr.DataArray,
    sat_da: xr.DataArray,
    gas: str,
    fit_name: str,
    plots_dir: Path,
):
    """Zonal-mean-over-time plot of scaled minus original, matching the raw plot."""
    diff = scaled_da - sat_da
    diff.mean("lon").plot()
    plt.title(f"x{gas} scaled - original zonal mean ({fit_name})")
    save_file = f"OBS4MIPs_diff_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_uncertainty_comparison(  # noqa: PLR0913, PLR0917
    scaled_stderr_da: xr.DataArray,
    sat_stderr_da: xr.DataArray,
    gas: str,
    fit_name: str,
    plots_dir: Path,
    variant_suffix: str = "",
    variant_label: str = "scaled uncertainty (Monte Carlo)",
):
    """Compare the satellite's native uncertainty to a scaled
    uncertainty: zonal-mean difference (matching plot_diff's layout),
    and both global means over time on one plot. Converted to this gas's
    conventional reporting unit (see _UNIT_CONVERSION).

    variant_suffix/variant_label let this run for more than one scaled
    uncertainty (e.g. the raw Monte Carlo one, and separately the
    chi2_red_sat-calibrated one), each writing to its own filenames.
    """
    factor, unit = _UNIT_CONVERSION[gas]
    scaled_stderr_conv = scaled_stderr_da * factor
    sat_stderr_conv = sat_stderr_da * factor

    diff = scaled_stderr_conv - sat_stderr_conv
    diff.mean("lon").plot()
    plt.title(f"x{gas} scaled - satellite uncertainty, zonal mean ({fit_name})")
    zonal_file = f"OBS4MIPs_uncertainty_zonal{variant_suffix}_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{zonal_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{zonal_file}")

    sat_stderr_conv.mean(("lat", "lon")).plot(label="satellite native uncertainty")
    scaled_stderr_conv.mean(("lat", "lon")).plot(label=variant_label)
    plt.title(f"x{gas} global mean uncertainty over time ({fit_name})")
    plt.ylabel(f"uncertainty [{unit}]")
    plt.legend()
    trend_file = f"OBS4MIPs_uncertainty_trend{variant_suffix}_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{trend_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{trend_file}")


def plot_satellite_uncertainty_trend(
    sat_stderr_da: xr.DataArray, gas: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of the satellite's native uncertainty.

    Fit-independent, so this is generated once per gas rather than once
    per fit (see plot_uncertainty_comparison for the version overlaid
    with a specific fit's scaled uncertainty). Converted to this gas's
    conventional reporting unit (see _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    (sat_stderr_da.mean(("lat", "lon")) * factor).plot()
    plt.title(f"Satellite x{gas} uncertainty, global mean over time")
    plt.ylabel(f"uncertainty [{unit}]")
    save_file = f"OBS4MIPs_uncertainty_trend_satellite_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_scaled_uncertainty_trend(
    scaled_stderr_da: xr.DataArray, gas: str, fit_name: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of one fit's scaled
    uncertainty. Converted to this gas's conventional reporting unit
    (see _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    (scaled_stderr_da.mean(("lat", "lon")) * factor).plot()
    plt.title(f"Scaled x{gas} uncertainty, global mean over time ({fit_name})")
    plt.ylabel(f"uncertainty [{unit}]")
    save_file = f"OBS4MIPs_uncertainty_trend_scaled_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_rchi2_uncertainty_trend(  # noqa: PLR0913, PLR0917
    scaled_stderr_da: xr.DataArray,
    scaled_stderr_rchi2_da: xr.DataArray,
    gas: str,
    fit_name: str,
    factor: float,
    plots_dir: Path,
):
    """Global-mean-over-time trend comparing the raw Monte Carlo scaled
    uncertainty to its chi2_red_sat-calibrated version (see
    chi2_scale_factor), so the size of the calibration is visible.
    Converted to this gas's conventional reporting unit (see
    _UNIT_CONVERSION).
    """
    unit_factor, unit = _UNIT_CONVERSION[gas]
    (scaled_stderr_da.mean(("lat", "lon")) * unit_factor).plot(
        label="Monte Carlo (raw)"
    )
    (scaled_stderr_rchi2_da.mean(("lat", "lon")) * unit_factor).plot(
        label=f"chi2-calibrated (x{factor:.2f})"
    )
    plt.title(f"Scaled x{gas} uncertainty: raw vs chi2-calibrated ({fit_name})")
    plt.ylabel(f"uncertainty [{unit}]")
    plt.legend()
    save_file = f"OBS4MIPs_uncertainty_trend_rchi2_{fit_name}_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def load_sigma_ground_by_dataset(config: dict, gas: str) -> dict[str, xr.DataArray]:
    """sigma_ground per ground dataset, filtered the same way filter_valid_sigma
    does for the std_weight fits -- i.e. the ground-side uncertainty that
    actually went into their Monte Carlo ensembles. Datasets without paired
    data available are omitted.
    """
    result = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            paired = filter_valid_sigma(xr.open_dataset(path))
            result[name] = paired["sigma_ground"]
    return result


def _monthly_mean_sigma(sigma_ground: xr.DataArray) -> pd.Series:
    """sigma_ground averaged across all points sharing the same month."""
    df = pd.DataFrame(
        {
            "time": sigma_ground["time"].to_numpy(),
            "sigma_ground": sigma_ground.to_numpy(),
        }
    )
    return df.groupby("time")["sigma_ground"].mean().sort_index()


def plot_ground_uncertainty_trend(
    sigma_by_dataset: dict[str, xr.DataArray], gas: str, plots_dir: Path
):
    """Standalone global-mean-over-time trend of ground measurement
    uncertainty, pooled across all paired ground datasets (see
    load_sigma_ground_by_dataset). Converted to this gas's conventional
    reporting unit (see _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    sigma_ground = xr.concat(list(sigma_by_dataset.values()), dim="points")
    (_monthly_mean_sigma(sigma_ground) * factor).plot()
    plt.title(f"Ground-based {gas} uncertainty, global mean over time (all datasets)")
    plt.ylabel(f"sigma_ground [mixing ratio, {unit}]")
    save_file = f"paired_uncertainty_trend_ground_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_ground_uncertainty_trend_by_dataset(
    sigma_by_dataset: dict[str, xr.DataArray], gas: str, plots_dir: Path
):
    """Global-mean-over-time trend of ground measurement uncertainty, one
    line per ground dataset, to compare uncertainty across data sources.
    Converted to this gas's conventional reporting unit (see
    _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    for name, sigma_ground in sigma_by_dataset.items():
        (_monthly_mean_sigma(sigma_ground) * factor).plot(label=name)
    plt.title(f"Ground-based {gas} uncertainty by dataset, global mean over time")
    plt.ylabel(f"sigma_ground [mixing ratio, {unit}]")
    plt.legend()
    save_file = f"paired_uncertainty_trend_ground_by_dataset_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def plot_ground_satellite_uncertainty_trend_by_dataset(
    sigma_by_dataset: dict[str, xr.DataArray],
    sat_stderr_da: xr.DataArray,
    gas: str,
    plots_dir: Path,
):
    """Same as plot_ground_uncertainty_trend_by_dataset, plus the
    satellite's own native uncertainty trend on the same axes, so ground
    and satellite uncertainty can be compared directly at a glance.

    Every series is drawn with plain plt.plot() against its raw
    time/value arrays rather than pandas' Series.plot(): pandas infers a
    calendar frequency from whichever series is plotted first and reuses
    it to place the rest, so a later series on a different or irregular
    schedule (the ground datasets have gaps; the satellite record
    doesn't) silently gets mis-scaled and truncated. Plain plt.plot()
    positions each series independently and sidesteps that entirely.

    Values are converted to this gas's conventional reporting unit (see
    _UNIT_CONVERSION) before plotting.
    """
    factor, unit = _UNIT_CONVERSION[gas]
    for name, sigma_ground in sigma_by_dataset.items():
        s = _monthly_mean_sigma(sigma_ground) * factor
        plt.plot(s.index, s.to_numpy(), label=name)
    sat_trend = sat_stderr_da.mean(("lat", "lon")) * factor
    plt.plot(
        sat_trend["time"].to_numpy(),
        sat_trend.to_numpy(),
        label="Satellite",
        linestyle="--",
    )
    plt.title(
        f"Ground {gas} and satellite x{gas} uncertainty by dataset, "
        "global mean over time"
    )
    plt.ylabel(f"uncertainty [mixing ratio, {unit}]")
    plt.legend()
    save_file = f"paired_uncertainty_trend_ground_satellite_by_dataset_{gas}"
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def load_ground_and_sigma_by_dataset(config: dict, gas: str) -> dict[str, xr.Dataset]:
    """ground value + sigma_ground per ground dataset, filtered the same way
    filter_valid_sigma does -- companion to load_sigma_ground_by_dataset,
    but keeps the "ground" value itself too, for value+uncertainty-band
    plots rather than uncertainty-only trends.
    """
    result = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            paired = filter_valid_sigma(xr.open_dataset(path))
            result[name] = paired[["ground", "sigma_ground"]]
    return result


def _monthly_mean_value_and_sigma(
    paired: xr.Dataset, value_var: str, sigma_var: str
) -> pd.DataFrame:
    """value and sigma both averaged across all points sharing the same month.

    Companion to _monthly_mean_sigma, keeping value and sigma paired in
    one groupby so the two stay index-aligned.
    """
    df = pd.DataFrame(
        {
            "time": paired["time"].to_numpy(),
            "value": paired[value_var].to_numpy(),
            "sigma": paired[sigma_var].to_numpy(),
        }
    )
    return df.groupby("time")[["value", "sigma"]].mean().sort_index()


def plot_value_with_uncertainty_bands(  # noqa: PLR0913, PLR0917
    series: dict[str, tuple],
    gas: str,
    title: str,
    ylabel: str,
    save_file: str,
    plots_dir: Path,
    colors: dict[str, str] | None = None,
):
    """Time series of value with its uncertainty shown as a shaded band,
    one line+band per named series.

    series maps a label to (time, value, sigma) arrays. Plotted with
    plain plt.plot()/fill_between() rather than pandas' Series.plot(),
    same reasoning as plot_ground_satellite_uncertainty_trend_by_dataset:
    series here can have different/irregular time coverage, and pandas
    would otherwise infer a shared calendar frequency from whichever is
    plotted first and mis-place the rest.

    colors optionally pins specific series (by label) to a fixed color
    instead of the default color cycle, so e.g. the satellite series
    stays the same color across plots regardless of how many ground
    datasets are cycled through before it.
    """
    colors = colors or {}
    for label, (time, value, sigma) in series.items():
        (line,) = plt.plot(time, value, label=label, color=colors.get(label))
        plt.fill_between(
            time, value - sigma, value + sigma, alpha=0.2, color=line.get_color()
        )
    plt.title(title)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(plots_dir / f"{save_file}.png", format="png", bbox_inches="tight")
    plt.close()
    print(f"Plot saved as {plots_dir}/{save_file}")


def _ground_value_series(
    ground_and_sigma: dict[str, xr.Dataset], factor: float
) -> dict[str, tuple]:
    """Per-dataset (time, mean ground value, mean sigma_ground) series,
    converted by factor (see _UNIT_CONVERSION), ready to hand to
    plot_value_with_uncertainty_bands.
    """
    series = {}
    for name, paired in ground_and_sigma.items():
        monthly = _monthly_mean_value_and_sigma(paired, "ground", "sigma_ground")
        series[name] = (
            monthly.index.to_numpy(),
            monthly["value"].to_numpy() * factor,
            monthly["sigma"].to_numpy() * factor,
        )
    return series


def plot_ground_satellite_value_bands(
    ground_and_sigma: dict[str, xr.Dataset],
    sat_da: xr.DataArray,
    sat_stderr_da: xr.DataArray,
    gas: str,
    plots_dir: Path,
):
    """Ground datasets and the raw satellite record, values with
    uncertainty bands, global mean over time. Fit-independent (the raw
    satellite record doesn't depend on any fit), so generated once per
    gas. Converted to this gas's conventional reporting unit (see
    _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    series = _ground_value_series(ground_and_sigma, factor)
    sat_mean = sat_da.mean(("lat", "lon")) * factor
    sat_sigma_mean = sat_stderr_da.mean(("lat", "lon")) * factor
    series["Satellite"] = (
        sat_mean["time"].to_numpy(),
        sat_mean.to_numpy(),
        sat_sigma_mean.to_numpy(),
    )
    plot_value_with_uncertainty_bands(
        series,
        gas,
        f"Ground {gas} and satellite x{gas} values with uncertainty bands, "
        "global mean over time",
        f"{gas} ({unit})",
        f"paired_value_uncertainty_bands_ground_satellite_{gas}",
        plots_dir,
        colors={"Satellite": "red"},
    )


def plot_ground_scaled_value_bands(  # noqa: PLR0913, PLR0917
    ground_and_sigma: dict[str, xr.Dataset],
    scaled_da: xr.DataArray,
    scaled_stderr_rchi2_da: xr.DataArray,
    gas: str,
    fit_name: str,
    plots_dir: Path,
):
    """Ground datasets and this fit's scaled satellite output, values
    with uncertainty bands, global mean over time. Uses the
    chi2_red_sat-calibrated scaled uncertainty (see chi2_scale_factor)
    as the scaled series' band, since the raw Monte Carlo uncertainty
    alone understates it (see the chi2 calibration plots). Converted to
    this gas's conventional reporting unit (see _UNIT_CONVERSION).
    """
    factor, unit = _UNIT_CONVERSION[gas]
    series = _ground_value_series(ground_and_sigma, factor)
    scaled_mean = scaled_da.mean(("lat", "lon")) * factor
    scaled_sigma_mean = scaled_stderr_rchi2_da.mean(("lat", "lon")) * factor
    series["Scaled satellite"] = (
        scaled_mean["time"].to_numpy(),
        scaled_mean.to_numpy(),
        scaled_sigma_mean.to_numpy(),
    )
    plot_value_with_uncertainty_bands(
        series,
        gas,
        f"Ground {gas} and scaled satellite x{gas} values with uncertainty bands\n"
        f"({fit_name})",
        f"{gas} ({unit})",
        f"paired_value_uncertainty_bands_ground_scaled_{fit_name}_{gas}",
        plots_dir,
        colors={"Scaled satellite": "red"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    sat_data = get_clean_sat_data(gas)
    sat_da = sat_data[f"x{gas}"]
    sat_stderr_da = sat_data[f"x{gas}_stderr"]
    rng = np.random.default_rng(RANDOM_STATE)
    ground_and_sigma = load_ground_and_sigma_by_dataset(config, gas)

    scaled_dir = SCALED_DIR / gas
    scaled_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = get_plots_dir(gas, "scaling")
    fits_dir = get_fits_dir(gas)
    sat_file_stem = get_sat_filename_stem(gas)
    any_mc = False

    for fit_name in expand_fit_names(config):
        artifact_path = fits_dir / f"{fit_name}.pkl"
        if not artifact_path.exists():
            print(
                f"No persisted fit at {artifact_path}, "
                f"run `make fit` first, skipping {fit_name}"
            )
            continue

        with artifact_path.open("rb") as f:
            result = cloudpickle.load(f)
        scaled_da = apply_fit_to_grid(result.predict, result.params, sat_da)
        test_metrics = get_test_metrics(gas, fit_name)

        output = sat_data.copy()
        output[f"x{gas}"] = scaled_da
        rchi2_factor = None
        if result.param_samples:
            scaled_stderr_da = apply_fit_ensemble_to_grid(
                result.predict, result.param_samples, sat_da, sat_stderr_da, rng
            )
            output[f"x{gas}_scaled_stderr"] = scaled_stderr_da

            rchi2_factor = chi2_scale_factor(
                test_metrics.get("eval_test_chi2_red_sat")
            )
            scaled_stderr_rchi2_da = scaled_stderr_da * rchi2_factor
            output[f"x{gas}_scaled_stderr_rchi2"] = scaled_stderr_rchi2_da
            output.attrs["scaled_stderr_rchi2_factor"] = rchi2_factor
        output.attrs["fit_name"] = fit_name
        output.attrs["fit_description"] = result.description
        output.attrs["fit_generated"] = result.generated
        output.attrs["gas"] = gas
        output.attrs["scaling_generated"] = datetime.now(timezone.utc).isoformat()
        for key, value in test_metrics.items():
            output.attrs[key] = value

        output_path = scaled_dir / f"{sat_file_stem}_{fit_name.upper()}_FIT.nc"
        output.to_netcdf(output_path)
        print(f"Scaled data saved to {output_path}")

        plot_diff(scaled_da, sat_da, gas, fit_name, plots_dir)
        if result.param_samples:
            any_mc = True
            plot_uncertainty_comparison(
                scaled_stderr_da, sat_stderr_da, gas, fit_name, plots_dir
            )
            plot_scaled_uncertainty_trend(scaled_stderr_da, gas, fit_name, plots_dir)
            plot_rchi2_uncertainty_trend(
                scaled_stderr_da,
                scaled_stderr_rchi2_da,
                gas,
                fit_name,
                rchi2_factor,
                plots_dir,
            )
            plot_uncertainty_comparison(
                scaled_stderr_rchi2_da,
                sat_stderr_da,
                gas,
                fit_name,
                plots_dir,
                variant_suffix="_sat_rchi2",
                variant_label="scaled uncertainty (chi2-calibrated)",
            )
            if ground_and_sigma:
                plot_ground_scaled_value_bands(
                    ground_and_sigma,
                    scaled_da,
                    scaled_stderr_rchi2_da,
                    gas,
                    fit_name,
                    plots_dir,
                )

    if any_mc:
        plot_satellite_uncertainty_trend(sat_stderr_da, gas, plots_dir)
        sigma_by_dataset = load_sigma_ground_by_dataset(config, gas)
        if sigma_by_dataset:
            plot_ground_uncertainty_trend(sigma_by_dataset, gas, plots_dir)
            plot_ground_uncertainty_trend_by_dataset(sigma_by_dataset, gas, plots_dir)
            plot_ground_satellite_uncertainty_trend_by_dataset(
                sigma_by_dataset, sat_stderr_da, gas, plots_dir
            )
        if ground_and_sigma:
            plot_ground_satellite_value_bands(
                ground_and_sigma, sat_da, sat_stderr_da, gas, plots_dir
            )
