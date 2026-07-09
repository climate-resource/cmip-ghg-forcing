"""
Utils for fitting data
"""

import numpy as np
import xarray as xr

# What fits are we interested in?
# We want to see what happens with a linear fit, as a baseline.
# Then we want to increase complexity a little bit: we can take
#   a dependency on lat, both linear and not, exp since
#   looking at residuals it looks like there is some sort of x^4
#    dependency.
# Then I personally want to try some SUPER BASIC ml algorithms, I
# am talking linear and non linear regressors.
# A cool thing might be adding the averaging kernels at surface
# information to the fit

def linear_fit(gb:xr.Dataset, sat:xr.Dataset):
    """
    Fit:

    gb = sf * sat
    """
    return np.sum(sat * gb) / np.sum(sat**2)


def linear_fit_intercept(gb:xr.Dataset, sat:xr.Dataset):
    """
    Fit:

    gb = sf * sat + inter
    """
    x = sat
    y = gb

    x_mean = np.mean(x)
    y_mean = np.mean(y)

    sf = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    intercept = y_mean - sf * x_mean

    return sf.values, intercept.values


def linear_fit_lat(gb:xr.Dataset, sat:xr.Dataset, lat:xr.Dataset):
    """
    Fit:

    gb = (a + b*lat) * sat
    """
    X = np.column_stack(
        [
            sat,
            sat * lat,
        ]
    )

    coef, *_ = np.linalg.lstsq(X, gb, rcond=None)

    return coef


def nonlinear_fit_lat(gb:xr.Dataset, sat:xr.Dataset, lat:xr.Dataset):
    """
    Fit:

    gb = (a + b*lat) * sat
    """
    X = np.column_stack(
        [
            sat,
            sat * np.pow(lat, 3),
        ]
    )

    coef, *_ = np.linalg.lstsq(X, gb, rcond=None)

    return coef
