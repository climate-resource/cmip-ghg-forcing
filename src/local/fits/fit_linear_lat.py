"""

Linear fit with latitude dependence

Fit a scaling factor that varies linearly with latitude,
ground = (a + b*lat) * satellite, between paired ground-based and
satellite data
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
from local.utils.general import get_eval_dir, get_plots_dir

FIT_NAME = "linear_lat"
PAIRED_DIR = Path("data/paired")


def design_matrix(paired: xr.Dataset) -> np.ndarray:
    """Design matrix for ground = (a + b*lat) * satellite."""
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    return np.column_stack([sat, sat * lat])


def fit_linear_lat(
    paired: xr.Dataset, weight_strategy: str, fit_intercept: bool = False
):
    """Fit ground = (a + b*lat) * satellite (+ intercept) with scikit-learn.

    Forced through zero unless fit_intercept is set. Lets the
    satellite-to-ground scaling factor vary linearly with latitude,
    rather than assuming a single global scaling factor.
    """
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    x = design_matrix(paired)
    y = paired["ground"].to_numpy()
    weight = strategy.apply_weight(paired)

    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(x, y, sample_weight=weight)

    a, b = model.coef_
    return a, b, model.intercept_


def predict(a: float, b: float, intercept: float, paired: xr.Dataset):
    """Predicted ground values for a fitted (a, b, intercept)."""
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    return (a + b * lat) * sat + intercept


def describe(params: tuple) -> str:
    """Human-readable formula string for the persisted fit result."""
    a, b, intercept = params
    if intercept:
        return f"ground = ({a:.4f} + {b:.6f}*lat) * satellite + {intercept:.3e}"
    return f"ground = ({a:.4f} + {b:.6f}*lat) * satellite"


def _fit_formula(a: float, b: float, intercept: float) -> str:
    """Make formula string for plot titles, matching describe()'s formatting."""
    if intercept:
        return f"sf(lat) = {a:.4f} + {b:.6f} * lat, intercept = {intercept:.3e}"
    return f"sf(lat) = {a:.4f} + {b:.6f} * lat"


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    a: float,
    b: float,
    intercept: float,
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
    fitted = predict(a, b, intercept, paired)

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: {_fit_formula(a, b, intercept)}")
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
    fit_intercept: bool = False,
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    train, test = split_paired(paired)
    a, b, intercept = fit_linear_lat(train, weight_strategy, fit_intercept)

    train_weight = strategy.apply_weight(train)
    test_weight = strategy.apply_weight(test)
    train_pred = predict(a, b, intercept, train)
    test_pred = predict(a, b, intercept, test)

    n_params = design_matrix(train).shape[1] if strategy.report_chi2 else None
    train_sigma = train["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    test_sigma = test["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    train_sigma_sat = (
        train["sigma_satellite"].to_numpy() if strategy.report_chi2 else None
    )
    test_sigma_sat = (
        test["sigma_satellite"].to_numpy() if strategy.report_chi2 else None
    )
    train_metrics = evaluate(
        train["ground"],
        train_pred,
        train_weight,
        train_sigma,
        train_sigma_sat,
        n_params,
    )
    test_metrics = evaluate(
        test["ground"], test_pred, test_weight, test_sigma, test_sigma_sat, n_params
    )

    print(f"{name}: {_fit_formula(a, b, intercept)}")
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    plot_fit(
        test,
        a,
        b,
        intercept,
        gas,
        f"Linear lat fit{strategy.label_suffix}: {name} ({gas}, test set)",
        save_file_name,
        plots_dir,
        weight_to_alpha(test_weight),
    )

    return build_eval_rows(name, train, train_metrics, test, test_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--intercept",
        action="store_true",
        help="Fit an additive intercept instead of forcing the fit through zero.",
    )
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
            functools.partial(
                validation_fit,
                weight_strategy=weight_strategy,
                fit_intercept=args.intercept,
            ),
        )
        final_fit(
            gas,
            fit_name,
            functools.partial(
                fit_linear_lat,
                weight_strategy=weight_strategy,
                fit_intercept=args.intercept,
            ),
            predict,
            describe,
            combined,
            n_bootstrap=config.get("monte_carlo_n", 0)
            if weight_strategy == "std_weight"
            else 0,
        )
