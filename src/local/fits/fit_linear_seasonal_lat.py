"""

Linear fit with seasonal and latitude dependence

Fit a scaling factor that varies linearly with both the time of year
and latitude,
ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite,
between paired ground-based and satellite data, using scikit-learn.
The month is encoded as an angle = 2*pi*(month-1)/12 so that December
and January are direct neighbors instead of jumping from 12 back to 1;
sin and cos together let the fit find any seasonal amplitude and
phase. Run separately on each paired dataset, and once more on all of
them pooled together.

"""

from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

from local.processing.utils import seasonal_angle, seasonal_peak
from local.processing.utils_plots import PLOTS_DIR

PAIRED_DIR = Path("data/paired")

DATASETS = {
    "AGAGE": "AGAGE_ch4_paired.nc",
    "NOAA_insitu": "NOAA_insitu_ch4_paired.nc",
    "NOAA_flask": "NOAA_flask_ch4_paired.nc",
}


def fit_linear_seasonal_lat(paired: xr.Dataset):
    """Fit ground = (a*sin(angle) + b*cos(angle) + c*lat + d) * satellite.

    Forced through zero. Lets the satellite-to-ground scaling factor vary
    with both time of year (freely-fitted amplitude and phase) and latitude.
    """
    sat = paired["satellite"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

    x = np.column_stack(
        [sat * np.sin(angle), sat * np.cos(angle), sat * lat, sat]
    )

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

    a, b, c, d = model.coef_
    return a, b, c, d


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    a: float,
    b: float,
    c: float,
    d: float,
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
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()

    fitted = (a * np.sin(angle) + b * np.cos(angle) + c * lat + d) * sat

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(
        f"{title}\nfit: sf = {a:.4g}*sin + {b:.4g}*cos + {c:.4g}*lat + {d:.4g}"
    )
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
        a, b, c, d = fit_linear_seasonal_lat(paired)
        amplitude, peak_month = seasonal_peak(a, b)
        print(
            f"{name}: sf = {a:.4g}*sin + {b:.4g}*cos + {c:.4g}*lat + {d:.4g} "
            f"(seasonal amplitude {amplitude:.4g}, peak month {peak_month:.1f})"
        )
        plot_fit(
            paired,
            a,
            b,
            c,
            d,
            gas,
            f"Linear seasonal+lat fit: {name} ({gas})",
            f"fit_linear_seasonal_lat_{name}_{gas}",
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    a_c, b_c, c_c, d_c = fit_linear_seasonal_lat(combined)
    amplitude_c, peak_month_c = seasonal_peak(a_c, b_c)
    print(
        f"All datasets combined: sf = {a_c:.4g}*sin + {b_c:.4g}*cos + {c_c:.4g}*lat "
        f"+ {d_c:.4g} "
        f"(seasonal amplitude {amplitude_c:.4g}, peak month {peak_month_c:.1f})"
    )
    plot_fit(
        combined,
        a_c,
        b_c,
        c_c,
        d_c,
        gas,
        f"Linear seasonal+lat fit: all datasets combined ({gas})",
        f"fit_linear_seasonal_lat_all_{gas}",
    )
