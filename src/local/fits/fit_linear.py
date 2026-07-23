"""

Linear fit

Fit a linear scaling factor (ground = sf * satellite) between paired
ground-based and satellite data, using scikit-learn. Run separately on
each paired dataset, and once more on all of them pooled together.

Follows the same train/test split and evaluation strategy as the other
fit_*.py scripts (see local.processing.utils_fits): fit on a training
split, report weighted RMSE/R2/MAE on both train and a held-out test
split, and plot performance on the test split only.

"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.config import load_config
from local.processing.utils import get_eval_dir, get_plots_dir
from local.processing.utils_fits import (
    build_eval_rows,
    evaluate,
    print_metrics,
    run_all_datasets,
    save_fit_result,
    split_paired,
)

FIT_NAME = "linear"
PAIRED_DIR = Path("data/paired")


def fit_linear(paired: xr.Dataset):
    """Fit ground = sf * satellite with scikit-learn, forced through the origin.

    Points are weighted by paired["weight"] (coverage of the month the
    point represents), so partially-sampled flask months count for less
    than genuine monthly values.
    """
    x = paired["satellite"].to_numpy().reshape(-1, 1)
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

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
    paired: xr.Dataset, sf: float, gas: str, title: str, save_file_name: str, plots_dir: Path
):
    """Scatter plot of paired data with the fitted scaling line overlaid.

    Point opacity is proportional to paired["weight"], so poorly-covered
    points fade out.
    """
    x = paired["satellite"].to_numpy()
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()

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
    paired: xr.Dataset, sf: float, gas: str, title: str, save_file_name: str, plots_dir: Path
):
    """Scatter plot of paired data colored by latitude, fit line overlaid.

    Point opacity is still proportional to paired["weight"]; color (not
    opacity) shows paired["lat"], to check whether clusters visible in
    the plain scatter split along latitude.
    """
    x = paired["satellite"].to_numpy()
    y = paired["ground"].to_numpy()
    lat = paired["lat"].to_numpy()
    alpha = paired["weight"].to_numpy()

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


def fit_and_report(  # noqa: PLR0913
    paired: xr.Dataset,
    gas: str,
    name: str,
    save_file_name: str,
    plots_dir: Path,
    plot_by_lat: bool = False,
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    train, test = split_paired(paired)
    sf = fit_linear(train)

    train_metrics = evaluate(train["ground"], predict(sf, train), train["weight"])
    test_metrics = evaluate(test["ground"], predict(sf, test), test["weight"])

    print(f"{name}: scaling factor = {sf:.4f}")
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    plot_fit(
        test, sf, gas, f"Linear fit: {name} ({gas}, test set)", save_file_name, plots_dir
    )

    if plot_by_lat:
        plot_fit_by_lat(
            test,
            sf,
            gas,
            f"Linear fit: {name} ({gas}, test set) by latitude",
            f"{save_file_name}_by_lat",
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
    run_all_datasets(
        FIT_NAME,
        gas,
        paired_datasets,
        plots_dir,
        get_eval_dir(gas),
        fit_and_report,
        combined_kwargs={"plot_by_lat": True},
    )

    combined = xr.concat(paired_datasets.values(), dim="points")
    save_fit_result(gas, FIT_NAME, fit_linear, predict, describe, combined)
