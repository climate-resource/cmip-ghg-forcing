"""

Non-linear fit with latitude dependence

Fit a scaling factor that varies quadratically with latitude,
ground = (a + b*lat + c*lat^2) * satellite, between paired ground-based
and satellite data, using scikit-learn. Run separately on each paired
dataset, and once more on all of them pooled together.

"""

from pathlib import Path

import numpy as np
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


def fit_nonlinear_lat(paired: xr.Dataset):
    """Fit ground = (a + b*lat + c*lat^2) * satellite, forced through zero.

    Lets the satellite-to-ground scaling factor vary quadratically with
    latitude, rather than assuming a straight-line dependence.
    """
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

    x = np.column_stack([sat, sat * lat, sat * lat**2])

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

    a, b, c = model.coef_
    return a, b, c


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
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()

    fitted = (a + b * lat + c * lat**2) * sat

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: sf(lat) = {a:.4g} + {b:.4g}*lat + {c:.4g}*lat^2")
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
        a, b, c = fit_nonlinear_lat(paired)
        print(f"{name}: sf(lat) = {a:.4g} + {b:.4g}*lat + {c:.4g}*lat^2")
        plot_fit(
            paired,
            a,
            b,
            c,
            gas,
            f"Non-linear lat fit: {name} ({gas})",
            f"fit_nonlinear_lat_{name}_{gas}",
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    a_combined, b_combined, c_combined = fit_nonlinear_lat(combined)
    print(
        f"All datasets combined: sf(lat) = {a_combined:.4g} + {b_combined:.4g}*lat "
        f"+ {c_combined:.4g}*lat^2"
    )
    plot_fit(
        combined,
        a_combined,
        b_combined,
        c_combined,
        gas,
        f"Non-linear lat fit: all datasets combined ({gas})",
        f"fit_nonlinear_lat_all_{gas}",
    )
