"""

Linear fit with seasonal and latitude dependence, weighted by ground measurement uncertainty

Fit a scaling factor that varies linearly with both the time of year
and latitude,
ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite,
between paired ground-based and satellite data, using scikit-learn,
weighted by weight / sigma_ground**2 -- the existing coverage weight
combined with inverse-variance weighting from the ground measurement
uncertainty (sigma_ground, computed at pairing time from each source's
own uncertainty fields). Points without a usable sigma_ground
(missing, zero, or negative) are dropped before fitting. The month is
encoded as an angle = 2*pi*(month-1)/12 so that December and January
are direct neighbors instead of jumping from 12 back to 1.

Also reports the reduced chi-squared of the fit: residuals measured
against sigma_ground, normalized by the degrees of freedom. Close to 1
means sigma_ground is well-calibrated for this model; much greater
than 1 flags either underestimated uncertainty or a model that's
missing structure; much less than 1 flags overestimated uncertainty.

Otherwise identical to fit_linear_seasonal_lat.py: run separately on
each paired dataset and once more on all of them pooled together, same
train/test split and RMSE/R2/MAE reporting (now weighted by the
combined weight).

"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.config import load_config
from local.processing.utils import (
    get_eval_dir,
    get_plots_dir,
    seasonal_angle,
    seasonal_peak,
)
from local.processing.utils_fits import (
    build_eval_rows,
    compute_fit_weight,
    evaluate,
    filter_valid_sigma,
    print_metrics,
    reduced_chi_squared,
    run_all_datasets,
    save_fit_result,
    split_paired,
)

FIT_NAME = "linear_seasonal_lat_unc_weight"
PAIRED_DIR = Path("data/paired")


def design_matrix(paired: xr.Dataset) -> np.ndarray:
    """Design matrix for ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite."""
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    lat = paired["lat"].to_numpy()
    return np.column_stack([sat * np.sin(angle), sat * np.cos(angle), sat * lat, sat])


def fit_linear_seasonal_lat_unc_weight(paired: xr.Dataset):
    """Fit ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite.

    Forced through zero. Weighted by weight / sigma_ground**2 (see
    module docstring).
    """
    paired = filter_valid_sigma(paired)
    x = design_matrix(paired)
    y = paired["ground"].to_numpy()
    fit_weight = compute_fit_weight(paired)

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=fit_weight)

    a, b, c, d = model.coef_
    return a, b, c, d


def predict(a: float, b: float, c: float, d: float, paired: xr.Dataset):
    """Predicted ground values for a fitted (a, b, c, d)."""
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    lat = paired["lat"].to_numpy()
    return (a * np.sin(angle) + b * np.cos(angle) + c * lat + d) * sat


def describe(params: tuple) -> str:
    """Human-readable formula string for the persisted fit result."""
    a, b, c, d = params
    return f"ground = ({a:.4g}*sin + {b:.4g}*cos + {c:.4g}*lat + {d:.4g}) * satellite"


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    a: float,
    b: float,
    c: float,
    d: float,
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to paired["weight"] (coverage) --
    unrelated to the sigma_ground-based weighting used to fit.
    """
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()
    fitted = predict(a, b, c, d, paired)

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: sf = {a:.4g}*sin + {b:.4g}*cos + {c:.4g}*lat + {d:.4g}")
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300)
    plt.close()


def fit_and_report(  # noqa: PLR0913
    paired: xr.Dataset, gas: str, name: str, save_file_name: str, plots_dir: Path
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    paired = filter_valid_sigma(paired)
    train, test = split_paired(paired)
    a, b, c, d = fit_linear_seasonal_lat_unc_weight(train)
    amplitude, peak_month = seasonal_peak(a, b)

    train_weight = compute_fit_weight(train)
    test_weight = compute_fit_weight(test)
    train_pred = predict(a, b, c, d, train)
    test_pred = predict(a, b, c, d, test)

    train_metrics = evaluate(train["ground"], train_pred, train_weight)
    test_metrics = evaluate(test["ground"], test_pred, test_weight)

    n_params = design_matrix(train).shape[1]
    train_metrics["chi2_red"] = reduced_chi_squared(
        train["ground"].to_numpy() - train_pred, train["sigma_ground"].to_numpy(), n_params
    )
    test_metrics["chi2_red"] = reduced_chi_squared(
        test["ground"].to_numpy() - test_pred, test["sigma_ground"].to_numpy(), n_params
    )

    print(
        f"{name}: sf = {a:.4g}*sin + {b:.4g}*cos + {c:.4g}*lat + {d:.4g} "
        f"(seasonal amplitude {amplitude:.4g}, peak month {peak_month:.1f})"
    )
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    plot_fit(
        test,
        a,
        b,
        c,
        d,
        gas,
        f"Linear seasonal+lat fit (unc weighted): {name} ({gas}, test set)",
        save_file_name,
        plots_dir,
    )

    return build_eval_rows(name, train, train_metrics, test, test_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    if FIT_NAME not in config["fits"]:
        print(f"{FIT_NAME} not in fits for this config, skipping")
        raise SystemExit(0)

    paired_datasets = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            paired_datasets[name] = xr.open_dataset(path)
        else:
            print(f"No paired data at {path}, skipping {name}")

    if not paired_datasets:
        print(f"No paired data available for {gas}, skipping {FIT_NAME} fit")
        raise SystemExit(0)

    plots_dir = get_plots_dir(gas, "fit")
    run_all_datasets(FIT_NAME, gas, paired_datasets, plots_dir, get_eval_dir(gas), fit_and_report)

    combined = xr.concat(paired_datasets.values(), dim="points")
    save_fit_result(
        gas, FIT_NAME, fit_linear_seasonal_lat_unc_weight, predict, describe, combined
    )
