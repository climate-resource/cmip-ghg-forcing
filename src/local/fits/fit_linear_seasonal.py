"""

Linear fit with seasonal dependence

Fit a scaling factor that varies with the time of year,
ground = (a*sin(angle) + c*cos(angle) + b) * satellite, between paired
ground-based and satellite data, using scikit-learn. The month is
encoded as an angle = 2*pi*(month-1)/12 so that December and January
are direct neighbors instead of jumping from 12 back to 1. Using both
sin and cos (rather than sin alone) lets the fit find any seasonal
amplitude and phase, instead of assuming where in the year the peak
falls. Run separately on each paired dataset, and once more on all of
them pooled together.

"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.processing.utils_plots import PLOTS_DIR

PAIRED_DIR = Path("data/paired")

DATASETS = {
    "AGAGE": "AGAGE_ch4_paired.nc",
    "NOAA_insitu": "NOAA_insitu_ch4_paired.nc",
    "NOAA_flask": "NOAA_flask_ch4_paired.nc",
}


def seasonal_angle(time):
    """Cyclical encoding of month as an angle in [0, 2*pi).

    January maps to 0, December to 11/12 * 2*pi -- the wrap-around
    makes December and January direct neighbors instead of a 12-to-1
    jump.
    """
    month = pd.DatetimeIndex(time).month
    return 2 * np.pi * (month - 1) / 12


def seasonal_peak(a: float, c: float):
    """Amplitude and calendar month (1-12, fractional) of the peak scaling factor."""
    amplitude = np.hypot(a, c)
    phase = np.arctan2(c, a)
    theta_peak = (np.pi / 2 - phase) % (2 * np.pi)
    peak_month = 1 + theta_peak * 12 / (2 * np.pi)
    return amplitude, peak_month


def fit_linear_seasonal(paired: xr.Dataset):
    """Fit ground = (a*sin(angle) + c*cos(angle) + b) * satellite, forced through zero.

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

    a, c, b = model.coef_
    return a, c, b


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    a: float,
    c: float,
    b: float,
    gas: str,
    title: str,
    save_file_name: str,
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to paired["weight"], so poorly-covered
    points fade out.
    """
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()

    fitted = (a * np.sin(angle) + c * np.cos(angle) + b) * sat

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: sf = {a:.4f}*sin + {c:.4f}*cos + {b:.4f}")
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOTS_DIR / f"{save_file_name}.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    gas = "ch4"

    paired_datasets = {
        name: xr.open_dataset(PAIRED_DIR / filename)
        for name, filename in DATASETS.items()
    }

    for name, paired in paired_datasets.items():
        a, c, b = fit_linear_seasonal(paired)
        amplitude, peak_month = seasonal_peak(a, c)
        print(
            f"{name}: sf = {a:.4f}*sin + {c:.4f}*cos + {b:.4f} "
            f"(amplitude {amplitude:.4f}, peak month {peak_month:.1f})"
        )
        plot_fit(
            paired,
            a,
            c,
            b,
            gas,
            f"Linear seasonal fit: {name} ({gas})",
            f"fit_linear_seasonal_{name}_{gas}",
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    a_combined, c_combined, b_combined = fit_linear_seasonal(combined)
    amplitude_combined, peak_month_combined = seasonal_peak(a_combined, c_combined)
    print(
        f"All datasets combined: sf = {a_combined:.4f}*sin + {c_combined:.4f}*cos "
        f"+ {b_combined:.4f} "
        f"(amplitude {amplitude_combined:.4f}, peak month {peak_month_combined:.1f})"
    )
    plot_fit(
        combined,
        a_combined,
        c_combined,
        b_combined,
        gas,
        f"Linear seasonal fit: all datasets combined ({gas})",
        f"fit_linear_seasonal_all_{gas}",
    )
