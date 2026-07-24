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


def fit_linear(paired: xr.Dataset, weight_strategy: str):
    """Fit ground = sf * satellite with scikit-learn, forced through the origin."""
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    x = design_matrix(paired)
    y = paired["ground"].to_numpy()
    weight = strategy.apply_weight(paired)

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

    return model.coef_[0]


def predict(sf: float, paired: xr.Dataset):
    """Predicted ground values for a fitted scaling factor."""
    return sf * paired["satellite"].to_numpy()


def describe(params: tuple) -> str:
    """Human-readable formula string for the persisted fit result."""
    (sf,) = params
    return f"ground = {sf:.4f} * satellite"


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    sf: float,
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
    plt.plot(x_line, sf * x_line, "r-", label=f"fit: ground = {sf:.4f} * satellite")

    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground x{gas}")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300)
    plt.close()


def plot_fit_by_lat(  # noqa: PLR0913
    paired: xr.Dataset,
    sf: float,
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

    sc = plt.scatter(x, y, c=lat, cmap="coolwarm", alpha=alpha, label=f"n={len(x)}")
    plt.colorbar(sc, label="Latitude")

    x_line = np.linspace(x.min(), x.max(), 100)
    plt.plot(x_line, sf * x_line, "r-", label=f"fit: ground = {sf:.4f} * satellite")

    plt.xlabel(f"Satellite x{gas}")
    plt.ylabel(f"Ground x{gas}")
    plt.title(title)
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
    plot_by_lat: bool = False,
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    strategy = WEIGHT_STRATEGIES[weight_strategy]
    paired = strategy.filter(paired)
    train, test = split_paired(paired)
    sf = fit_linear(train, weight_strategy)

    train_weight = strategy.apply_weight(train)
    test_weight = strategy.apply_weight(test)
    train_pred = predict(sf, train)
    test_pred = predict(sf, test)

    n_params = design_matrix(train).shape[1] if strategy.report_chi2 else None
    train_sigma = train["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    test_sigma = test["sigma_ground"].to_numpy() if strategy.report_chi2 else None
    train_metrics = evaluate(
        train["ground"], train_pred, train_weight, train_sigma, n_params
    )
    test_metrics = evaluate(
        test["ground"], test_pred, test_weight, test_sigma, n_params
    )

    print(f"{name}: scaling factor = {sf:.4f}")
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    alpha = weight_to_alpha(test_weight)
    plot_fit(
        test,
        sf,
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
            combined_kwargs={"plot_by_lat": True},
        )
        final_fit(
            gas,
            fit_name,
            functools.partial(fit_linear, weight_strategy=weight_strategy),
            predict,
            describe,
            combined,
        )
