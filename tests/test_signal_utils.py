"""Tests for axis selection, stride-period estimation, and crossings."""

import numpy as np

from imu_gait_events.signal_utils import (
    anteroposterior_signal,
    estimate_stride_period,
    long_axis_signal,
    rising_crossings,
)


def test_long_axis_flips_negative_gravity():
    n = 500
    acc = np.zeros((n, 3))
    acc[:, 0] = -1.02  # x points up; gravity reads −1 g
    acc[:, 1] = 0.15
    acc[:, 2] = 0.05
    along, axis = long_axis_signal(acc)
    assert axis == 0
    np.testing.assert_allclose(along, 1.02)


def test_ap_axis_is_largest_non_longitudinal_variance():
    n = 1000
    acc = np.zeros((n, 3))
    acc[:, 0] = -1.0
    acc[:, 1] = 0.4 * np.sin(np.linspace(0, 20, n))  # larger variance
    acc[:, 2] = 0.05 * np.sin(np.linspace(0, 20, n))
    ap, axis = anteroposterior_signal(acc)
    assert axis == 1
    np.testing.assert_allclose(ap, acc[:, 1])


def test_stride_period_from_autocorrelation():
    fs = 100.0
    t = np.arange(0, 30, 1 / fs)
    period = 1.20
    # Dominant step harmonic at 2 / period, plus a weaker stride component.
    sig = 0.3 * np.sin(2 * np.pi * t / period) + 0.8 * np.sin(4 * np.pi * t / period)
    estimated = estimate_stride_period(sig, fs)
    assert abs(estimated - period) <= 0.03


def test_rising_crossing_interpolation():
    # Linear ramp: x[0]=0.8, x[1]=1.2, crosses 1.0 at fractional sample 0.5.
    x = np.array([0.0, 0.8, 1.2, 1.4])
    crosses = rising_crossings(x, 1.0)
    assert crosses.size == 1
    np.testing.assert_allclose(crosses[0], 1.5)
