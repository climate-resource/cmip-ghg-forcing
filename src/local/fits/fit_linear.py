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

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.processing.utils_fits import evaluate, print_metrics, split_paired
from local.processing.utils_plots import PLOTS_DIR

PAIRED_DIR = Path("data/paired")

DATASETS = {
    "AGAGE": "AGAGE_ch4_paired.nc",
    "NOAA_insitu": "NOAA_insitu_ch4_paired.nc",
    "NOAA_flask": "NOAA_flask_ch4_paired.nc",
}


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


def plot_fit(paired: xr.Dataset, sf: float, gas: str, title: str, save_file_name: str):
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
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300)
    plt.close()


def plot_fit_by_lat(paired: xr.Dataset, sf: float, gas: str, title: str, save_file_name: str):  # noqa: E501, PLR0913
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
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300)
    plt.close()


def fit_and_report(  # noqa: PLR0913
    paired: xr.Dataset,
    gas: str,
    name: str,
    save_file_name: str,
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

    plot_fit(test, sf, gas, f"Linear fit: {name} ({gas}, test set)", save_file_name)

    if plot_by_lat:
        plot_fit_by_lat(
            test,
            sf,
            gas,
            f"Linear fit: {name} ({gas}, test set) by latitude",
            f"{save_file_name}_by_lat",
        )


if __name__ == "__main__":
    gas = "ch4"

    paired_datasets = {
        name: xr.open_dataset(PAIRED_DIR / filename)
        for name, filename in DATASETS.items()
    }

    for name, paired in paired_datasets.items():
        fit_and_report(paired, gas, name, f"fit_linear_{name}_{gas}")

    combined = xr.concat(paired_datasets.values(), dim="points")
    fit_and_report(
        combined,
        gas,
        "all datasets combined",
        f"fit_linear_all_{gas}",
        plot_by_lat=True,
    )
