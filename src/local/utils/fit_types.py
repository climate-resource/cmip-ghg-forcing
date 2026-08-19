"""
Shared dataclasses for the fit_*.py scripts and local.utils.fits.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import xarray as xr


@dataclass
class FitResult:
    """A fitted model, ready to be applied to new data without re-fitting."""

    fit_name: str
    gas: str
    params: tuple
    predict: Callable
    description: str
    n_points: int
    generated: str
    param_samples: list[tuple] | None = None


@dataclass
class WeightStrategy:
    """A way of turning paired data into per-point fit weights.

    suffix is appended to a fit's base name for every output it
    produces (fit_name, plot filenames, eval csv row); label_suffix is
    appended to its human-readable report label.
    """

    suffix: str
    label_suffix: str
    filter: Callable[[xr.Dataset], xr.Dataset]
    apply_weight: Callable[[xr.Dataset], np.ndarray]
    report_chi2: bool
