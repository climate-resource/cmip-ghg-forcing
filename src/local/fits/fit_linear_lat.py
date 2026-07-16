"""

Linear fit with latitude dependence

Fit a scaling factor that varies linearly with latitude,
ground = (a + b*lat) * satellite, between paired ground-based and
satellite data, using scikit-learn. Run separately on each paired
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


def fit_linear_lat(paired: xr.Dataset):
    """Fit ground = (a + b*lat) * satellite with scikit-learn, forced through zero.

    Lets the satellite-to-ground scaling factor vary linearly with latitude,
    rather than assuming a single global scaling factor.
    """
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

    x = np.column_stack([sat, sat * lat])

    model = LinearRegression(fit_intercept=False)
    model.fit(x, y, sample_weight=weight)

    a, b = model.coef_
    return a, b


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset, a: float, b: float, gas: str, title: str, save_file_name: str
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to paired["weight"], so poorly-covered
    points fade out.
    """
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()

    fitted = (a + b * lat) * sat

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(f"{title}\nfit: sf(lat) = {a:.4f} + {b:.6f} * lat")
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
        a, b = fit_linear_lat(paired)
        print(f"{name}: sf(lat) = {a:.4f} + {b:.6f} * lat")
        plot_fit(
            paired,
            a,
            b,
            gas,
            f"Linear lat fit: {name} ({gas})",
            f"fit_linear_lat_{name}_{gas}",
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    a_combined, b_combined = fit_linear_lat(combined)
    print(f"All datasets combined: sf(lat) = {a_combined:.4f} + {b_combined:.6f} * lat")
    plot_fit(
        combined,
        a_combined,
        b_combined,
        gas,
        f"Linear lat fit: all datasets combined ({gas})",
        f"fit_linear_lat_all_{gas}",
    )
