"""
Tests for seasonal_angle / seasonal_peak in utils.py.

This is exactly the kind of angle math (arctan2, mod-2*pi wraparound)
that's easy to get subtly wrong while still "looking reasonable" on a
plot -- verified here against independently-computed reference values
rather than just checked for not crashing.
"""

import numpy as np
import pandas as pd
import pytest

from local.processing.utils import seasonal_angle, seasonal_peak


def test_seasonal_angle_january_is_zero():
    angle = seasonal_angle(pd.to_datetime(["2020-01-15"]))
    assert angle[0] == pytest.approx(0.0)


def test_seasonal_angle_matches_month_formula():
    times = pd.to_datetime([f"2020-{m:02d}-01" for m in range(1, 13)])
    angle = seasonal_angle(times)
    expected = 2 * np.pi * (np.arange(1, 13) - 1) / 12
    assert np.allclose(angle, expected)


def test_seasonal_angle_december_is_almost_a_full_circle():
    angle = seasonal_angle(pd.to_datetime(["2020-12-25"]))
    assert angle[0] == pytest.approx(2 * np.pi * 11 / 12)


@pytest.mark.parametrize("a,b", [(1.0, 0.0), (0.0, 1.0), (0.6, -0.8), (-2.0, 3.0)])
def test_seasonal_peak_matches_true_maximum_of_the_wave(a, b):
    amplitude, peak_month = seasonal_peak(a, b)

    # the amplitude of a*sin(theta) + b*cos(theta) is always hypot(a, b)
    assert amplitude == pytest.approx(np.hypot(a, b))

    # peak_month should be where the wave actually attains its maximum
    thetas = np.linspace(0, 2 * np.pi, 100_000, endpoint=False)
    values = a * np.sin(thetas) + b * np.cos(thetas)
    theta_at_max = thetas[np.argmax(values)]
    month_at_max = 1 + theta_at_max * 12 / (2 * np.pi)

    assert peak_month == pytest.approx(month_at_max, abs=0.01)
