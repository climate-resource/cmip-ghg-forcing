"""

Linear fit

Fit a linear scaling factor (ground = sf * satellite) between paired
ground-based and satellite data, using scikit-learn. Run separately on
each paired dataset, and once more on all of them pooled together.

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


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    sf: float,
    gas: str,
    title: str,
    save_file_name: str,
    alpha_by_weight: bool = False,
):
    """Scatter plot of paired data with the fitted scaling line overlaid.

    If alpha_by_weight, point opacity is set proportional to paired["weight"]
    instead of a fixed value, so poorly-covered points fade out.
    """
    x = paired["satellite"].to_numpy()
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy() if alpha_by_weight else 0.3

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


if __name__ == "__main__":
    gas = "ch4"

    paired_datasets = {
        name: xr.open_dataset(PAIRED_DIR / filename)
        for name, filename in DATASETS.items()
    }

    for name, paired in paired_datasets.items():
        sf = fit_linear(paired)
        print(f"{name}: scaling factor = {sf:.4f}")
        plot_fit(
            paired, sf, gas, f"Linear fit: {name} ({gas})", f"fit_linear_{name}_{gas}"
        )

    combined = xr.concat(paired_datasets.values(), dim="points")
    sf_combined = fit_linear(combined)
    print(f"All datasets combined: scaling factor = {sf_combined:.4f}")
    plot_fit(
        combined,
        sf_combined,
        gas,
        f"Linear fit: all datasets combined ({gas})",
        f"fit_linear_all_{gas}",
        alpha_by_weight=True,
    )
