"""
Linear fit

Fit a linear scaling factor (ground = sf * satellite) between paired
ground-based and satellite data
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

FIT_NAME = "linear"
PAIRED_DIR = Path("data/paired")


def design_matrix(paired: xr.Dataset) -> np.ndarray:
    """Design matrix for ground = sf * satellite."""
    return paired["satellite"].to_numpy().reshape(-1, 1)


def fit_linear(paired: xr.Dataset, weight_strategy: str, fit_intercept: bool = False):
    """Fit ground = sf * satellite (+ intercept) with scikit-learn.

    Forced through the origin unless fit_intercept is set.
    """
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    x = design_matrix(paired)
    y = paired["ground"].to_numpy()
    weight = strategy.apply_weight(paired)

    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(x, y, sample_weight=weight)

    return model.coef_[0], model.intercept_


def predict(sf: float, intercept: float, paired: xr.Dataset):
    """Predicted ground values for a fitted scaling factor (+ intercept)."""
    return sf * paired["satellite"].to_numpy() + intercept


def describe(params: tuple) -> str:
    """Human-readable formula string for the persisted fit result."""
    sf, intercept = params
    if intercept:
        return f"ground = {sf:.4f} * satellite + {intercept:.3e}"
    return f"ground = {sf:.4f} * satellite"


def _fit_line_label(sf: float, intercept: float) -> str:
    """Legend label for the fitted line, matching describe()'s formatting."""
    if intercept:
        return f"fit: ground = {sf:.4f} * satellite + {intercept:.3e}"
    return f"fit: ground = {sf:.4f} * satellite"


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    sf: float,
    intercept: float,
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
    alpha: np.ndarray,
):
    """Scatter plot of paired data with the fitted scaling line overlaid.

    Point opacity is proportional to alpha (the weight actually used to
    fit, per the active weight strategy), so poorly-weighted points
    fade out.
    """
    x = paired["satellite"].to_numpy()
    y = paired["ground"].to_numpy()

    plt.scatter(x, y, alpha=alpha, label=f"paired data (n={len(x)})")

    x_line = np.linspace(x.min(), x.max(), 100)
    plt.plot(
        x_line, sf * x_line + intercept, "r-", label=_fit_line_label(sf, intercept)
    )

    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground {gas}")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_fit_by_lat(  # noqa: PLR0913
    paired: xr.Dataset,
    sf: float,
    intercept: float,
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
    alpha: np.ndarray,
):
    """Scatter plot of paired data colored by latitude, fit line overlaid.

    Point opacity is still proportional to alpha (the weight actually
    used to fit, per the active weight strategy); color (not opacity)
    shows paired["lat"], to check whether clusters visible in the plain
    scatter split along latitude.
    """
    x = paired["satellite"].to_numpy()
    y = paired["ground"].to_numpy()
    lat = paired["lat"].to_numpy()

    # Symmetric around 0 (rather than the data's raw min/max) so the
    # diverging colormap centers its white midpoint on the equator.
    lat_abs_max = np.nanmax(np.abs(lat))
    sc = plt.scatter(
        x,
        y,
        c=lat,
        cmap="coolwarm",
        vmin=-lat_abs_max,
        vmax=lat_abs_max,
        alpha=alpha,
        label=f"n={len(x)}",
    )
    plt.colorbar(sc, label="Latitude")

    x_line = np.linspace(x.min(), x.max(), 100)
    plt.plot(
        x_line, sf * x_line + intercept, "r-", label=_fit_line_label(sf, intercept)
    )

    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground {gas}")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300, bbox_inches="tight")
    plt.close()


def validation_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    gas: str,
    name: str,
    save_file_name: str,
    plots_dir: Path,
    weight_strategy: str,
    plot_by_lat: bool = False,
    fit_intercept: bool = False,
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    train, test = split_paired(paired)
    sf, intercept = fit_linear(train, weight_strategy, fit_intercept)

    train_weight = strategy.apply_weight(train)
    test_weight = strategy.apply_weight(test)
    train_pred = predict(sf, intercept, train)
    test_pred = predict(sf, intercept, test)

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

    print(f"{name}: {_fit_line_label(sf, intercept)}")
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    alpha = weight_to_alpha(test_weight)
    plot_fit(
        test,
        sf,
        intercept,
        gas,
        f"Linear fit{strategy.label_suffix}: {name} ({gas}, test set)",
        save_file_name,
        plots_dir,
        alpha,
    )

    if plot_by_lat:
        plot_fit_by_lat(
            test,
            sf,
            intercept,
            gas,
            f"Linear fit{strategy.label_suffix}: {name} ({gas}, test set) by latitude",
            f"{save_file_name}_by_lat",
            plots_dir,
            alpha,
        )

    return build_eval_rows(name, train, train_metrics, test, test_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--intercept",
        action="store_true",
        help="Fit an additive intercept instead of forcing the line through zero.",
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
            combined_kwargs={"plot_by_lat": True},
        )
        final_fit(
            gas,
            fit_name,
            functools.partial(
                fit_linear,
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
