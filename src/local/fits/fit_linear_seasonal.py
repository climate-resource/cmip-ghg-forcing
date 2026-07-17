"""

Linear fit with seasonal dependence

Fit a scaling factor that varies with the time of year,
ground = (a*sin(angle) + b*cos(angle) + c) * satellite, between paired
ground-based and satellite data, using scikit-learn. The month is
encoded as an angle = 2*pi*(month-1)/12 so that December and January
are direct neighbors instead of jumping from 12 back to 1. Using both
sin and cos (rather than sin alone) lets the fit find any seasonal
amplitude and phase, instead of assuming where in the year the peak
falls. Run separately on each paired dataset, and once more on all of
them pooled together.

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

from local.processing.utils import seasonal_angle, seasonal_peak
from local.processing.utils_fits import evaluate, print_metrics, split_paired
from local.processing.utils_plots import PLOTS_DIR

PAIRED_DIR = Path("data/paired")

DATASETS = {
    "AGAGE": "AGAGE_ch4_paired.nc",
    "NOAA_insitu": "NOAA_insitu_ch4_paired.nc",
    "NOAA_flask": "NOAA_flask_ch4_paired.nc",
}


def fit_linear_seasonal(paired: xr.Dataset):
    """Fit ground = (a*sin(angle) + b*cos(angle) + c) * satellite, forced through zero.

    Lets the satellite-to-ground scaling factor vary with the time of year,
    with a freely-fitted amplitude and phase.
    """
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

    x = np.column_stack([sat * np.sin(angle), sat * np.cos(angle), sat])

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

    a, b, c = model.coef_
    return a, b, c


def predict(a: float, b: float, c: float, paired: xr.Dataset):
    """Predicted ground values for a fitted (a, b, c)."""
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    return (a * np.sin(angle) + b * np.cos(angle) + c) * sat


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    a: float,
    b: float,
    c: float,
    gas: str,
    title: str,
    save_file_name: str,
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to paired["weight"], so poorly-covered
    points fade out.
    """
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()
    fitted = predict(a, b, c, paired)

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: sf = {a:.4f}*sin + {b:.4f}*cos + {c:.4f}")
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300)
    plt.close()


def fit_and_report(paired: xr.Dataset, gas: str, name: str, save_file_name: str):
    """Split, fit, evaluate on train/test, and plot the test set."""
    train, test = split_paired(paired)
    a, b, c = fit_linear_seasonal(train)
    amplitude, peak_month = seasonal_peak(a, b)

    train_metrics = evaluate(train["ground"], predict(a, b, c, train), train["weight"])
    test_metrics = evaluate(test["ground"], predict(a, b, c, test), test["weight"])

    print(
        f"{name}: sf = {a:.4f}*sin + {b:.4f}*cos + {c:.4f} "
        f"(amplitude {amplitude:.4f}, peak month {peak_month:.1f})"
    )
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    plot_fit(
        test,
        a,
        b,
        c,
        gas,
        f"Linear seasonal fit: {name} ({gas}, test set)",
        save_file_name,
    )


if __name__ == "__main__":
    gas = "ch4"

    paired_datasets = {
        name: xr.open_dataset(PAIRED_DIR / filename)
        for name, filename in DATASETS.items()
    }

    for name, paired in paired_datasets.items():
        fit_and_report(paired, gas, name, f"fit_linear_seasonal_{name}_{gas}")

    combined = xr.concat(paired_datasets.values(), dim="points")
    fit_and_report(
        combined, gas, "all datasets combined", f"fit_linear_seasonal_all_{gas}"
    )
