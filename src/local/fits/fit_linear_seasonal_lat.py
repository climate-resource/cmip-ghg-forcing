"""

Linear fit with seasonal and latitude dependence

Fit a scaling factor that varies linearly with both the time of year
and latitude,
ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite

between paired ground-based and satellite data

The month is encoded as an angle = 2*pi*(month-1)/12 so that December
and January are direct neighbors instead of jumping from 12 back to 1;
sin and cos together let the fit find any seasonal amplitude and
phase.

TODO: experiment and compare with a phase approach: a*sin(angle + b)
      This might help to keep a and b orthogonal by design

"""

import argparse
import functools
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.config import load_config
from local.utils.fits import (
    WEIGHT_STRATEGIES,
    build_eval_rows,
    check_valid_fit_name,
    evaluate,
    final_fit,
    fit_name_for,
    get_paired_datasets,
    print_metrics,
    run_all_datasets,
    split_paired,
    weight_to_alpha,
)
from local.utils.general import (
    get_eval_dir,
    get_plots_dir,
    seasonal_angle,
    seasonal_peak,
)

FIT_NAME = "linear_seasonal_lat"
PAIRED_DIR = Path("data/paired")


def design_matrix(paired: xr.Dataset) -> np.ndarray:
    """Design matrix for ground = (a*sin(angle)+b*cos(angle)+c*lat+d)*satellite."""
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    lat = paired["lat"].to_numpy()
    return np.column_stack([sat * np.sin(angle), sat * np.cos(angle), sat * lat, sat])


def fit_linear_seasonal_lat(paired: xr.Dataset, weight_strategy: str):
    """Fit ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite.

    Forced through zero. Lets the satellite-to-ground scaling factor vary
    with both time of year (freely-fitted amplitude and phase) and latitude.
    """
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    x = design_matrix(paired)
    y = paired["ground"].to_numpy()
    weight = strategy.apply_weight(paired)

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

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
    alpha: np.ndarray,
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to alpha (the weight actually used to
    fit, per the active weight strategy), so poorly-weighted points
    fade out.
    """
    y = paired["ground"].to_numpy()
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


def validation_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    gas: str,
    name: str,
    save_file_name: str,
    plots_dir: Path,
    weight_strategy: str,
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    train, test = split_paired(paired)
    a, b, c, d = fit_linear_seasonal_lat(train, weight_strategy)
    amplitude, peak_month = seasonal_peak(a, b)

    train_weight = strategy.apply_weight(train)
    test_weight = strategy.apply_weight(test)
    train_pred = predict(a, b, c, d, train)
    test_pred = predict(a, b, c, d, test)

    n_params = design_matrix(train).shape[1] if strategy.report_chi2 else None
    train_sigma = train["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    test_sigma = test["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    train_metrics = evaluate(
        train["ground"], train_pred, train_weight, train_sigma, n_params
    )
    test_metrics = evaluate(
        test["ground"], test_pred, test_weight, test_sigma, n_params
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
        f"Linear seasonal+lat fit{strategy.label_suffix}: {name} ({gas}, test set)",
        save_file_name,
        plots_dir,
        weight_to_alpha(test_weight),
    )

    return build_eval_rows(name, train, train_metrics, test, test_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    check_valid_fit_name(FIT_NAME, config)

    paired_datasets = get_paired_datasets(FIT_NAME, PAIRED_DIR, config, gas)
    combined = xr.concat(paired_datasets.values(), dim="points")

    plots_dir = get_plots_dir(gas, "fit")
    for weight_strategy in config.get("weight_strategies", list(WEIGHT_STRATEGIES)):
        fit_name = fit_name_for(FIT_NAME, weight_strategy)
        run_all_datasets(
            fit_name,
            gas,
            paired_datasets,
            plots_dir,
            get_eval_dir(gas),
            functools.partial(validation_fit, weight_strategy=weight_strategy),
        )
        final_fit(
            gas,
            fit_name,
            functools.partial(fit_linear_seasonal_lat, weight_strategy=weight_strategy),
            predict,
            describe,
            combined,
        )
