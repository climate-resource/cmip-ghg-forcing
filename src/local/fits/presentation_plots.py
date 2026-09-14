"""Presentation-only diff-vs-original plots: a multiplot, plus single-fit versions.

Not part of the pipeline -- no Makefile target, not imported by any
pipeline script. Run directly with:

    pixi run python3 src/local/fits/presentation_plots.py

Combines the "scaled minus original, zonal mean" diff (see plot_diff in
scale_satellite_data.py) for three std_weight fits into one multiplot,
one such multiplot per gas (saved separately). Each gas's three fits
share one color scale/colorbar, so they're visually comparable to each
other -- the two gases don't share a scale with each other, since xch4
and xco2 differ by orders of magnitude and a single shared scale would
wash one of them out.

Also produces one single-fit plot per gas (SINGLE_FIT_PLOTS), reusing
that gas's multiplot color scale so it stays visually comparable to it.

Values are converted from raw mole fraction to the conventional
reporting unit per gas (ppb for CH4, ppm for CO2) before plotting.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from local.utils.general import PLOTS_DIR, get_clean_sat_data, get_sat_filename_stem

SCALED_DIR = Path("data/scaled")
OUT_DIR = PLOTS_DIR / "presentation"

GASES = ["ch4", "co2"]
FIT_NAMES = [
    "linear_std_weight",
    "linear_lat_std_weight",
    "linear_seasonal_std_weight",
]
FIT_LABELS = {
    "linear_std_weight": "Linear",
    "linear_lat_std_weight": "Linear + latitude",
    "linear_seasonal_std_weight": "Linear + seasonal",
}

# (conversion factor from mole fraction, unit label)
UNIT_CONVERSION = {
    "ch4": (1e9, "ppb"),
    "co2": (1e6, "ppm"),
}

# Extra single-fit plot to generate per gas, on that gas's multiplot scale.
SINGLE_FIT_PLOTS = {
    "ch4": "nonlinear_lat_std_weight",
    "co2": "linear_seasonal_lat_std_weight",
}


def load_zonal_diff(gas: str, fit_name: str, sat_da: xr.DataArray) -> xr.DataArray:
    """Zonal-mean (scaled - original) for one fit, in this gas's unit.

    Converted to this gas's conventional reporting unit (see
    UNIT_CONVERSION). Matches plot_diff in scale_satellite_data.py,
    aside from the unit conversion.
    """
    scaled_path = (
        SCALED_DIR / gas / f"{get_sat_filename_stem(gas)}_{fit_name.upper()}_FIT.nc"
    )
    scaled_ds = xr.open_dataset(scaled_path)
    diff = scaled_ds[f"x{gas}"] - sat_da
    factor, _ = UNIT_CONVERSION[gas]
    return diff.mean("lon") * factor


def plot_gas_multiplot(gas: str) -> float:
    """One multiplot for this gas: its three fits, side by side.

    They share one color scale/colorbar. Returns that shared vmax, so a
    matching single-fit plot can reuse the same scale.
    """
    sat_da = get_clean_sat_data(gas)[f"x{gas}"]
    zonal_diffs = [load_zonal_diff(gas, fit_name, sat_da) for fit_name in FIT_NAMES]
    vmax = max(float(np.nanmax(np.abs(d.to_numpy()))) for d in zonal_diffs)
    unit = UNIT_CONVERSION[gas][1]

    fig, axes = plt.subplots(1, len(FIT_NAMES), figsize=(6.5 * len(FIT_NAMES), 4.5))

    images = []
    for col, (fit_name, zonal_diff) in enumerate(
        zip(FIT_NAMES, zonal_diffs, strict=True)
    ):
        ax = axes[col]
        img = zonal_diff.plot(
            ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax, add_colorbar=False
        )
        images.append(img)
        ax.set_title(FIT_LABELS[fit_name], fontsize=14)
        # dims after .mean("lon") are (time, lat); xarray puts the
        # first dim on the y-axis and the second on the x-axis.
        ax.set_xlabel("lat")
        ax.set_ylabel("time" if col == 0 else "")

    fig.colorbar(
        images[-1], ax=axes.tolist(), label=f"{gas} mixing ratio, {unit}", shrink=0.85
    )

    fig.suptitle(
        f"Scaled minus original, zonal mean ({gas}, std-weighted fits)", fontsize=18
    )
    save_path = OUT_DIR / f"diff_multiplot_presentation_{gas}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved as {save_path}")
    return vmax


def plot_single_fit(gas: str, fit_name: str, vmax: float) -> None:
    """One fit's diff plot, on a caller-supplied vmax.

    See plot_gas_multiplot -- this keeps it visually comparable to that
    gas's multiplot.
    """
    sat_da = get_clean_sat_data(gas)[f"x{gas}"]
    zonal_diff = load_zonal_diff(gas, fit_name, sat_da)
    unit = UNIT_CONVERSION[gas][1]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    img = zonal_diff.plot(
        ax=ax, cmap="RdBu_r", vmin=-vmax, vmax=vmax, add_colorbar=False
    )
    ax.set_xlabel("lat")
    ax.set_ylabel("time")
    ax.set_title(f"Scaled minus original, zonal mean\n({gas}, {fit_name})", fontsize=14)
    fig.colorbar(img, ax=ax, label=f"{gas} mixing ratio, {unit}")

    save_path = OUT_DIR / f"diff_single_presentation_{fit_name}_{gas}.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved as {save_path}")


def main() -> None:
    """Generate all presentation plots for both gases."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for gas in GASES:
        vmax = plot_gas_multiplot(gas)
        plot_single_fit(gas, SINGLE_FIT_PLOTS[gas], vmax)


if __name__ == "__main__":
    main()
