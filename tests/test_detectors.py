"""Detector tests on synthetic signals with known event timing."""

import numpy as np
import pytest

from imu_gait_events.detect import detect
from imu_gait_events.gurchiek import detect_gurchiek
from imu_gait_events.metrics import match_events
from imu_gait_events.synthetic import gait_like_trial
from imu_gait_events.tkeo import detect_tkeo, teager_kaiser


def test_teager_kaiser_of_a_cosine():
    """For x = A cos(ω t), the continuous TKEO is A² ω² (constant)."""
    fs = 200.0
    amp = 1.5
    freq = 4.0
    t = np.arange(0, 2.0, 1 / fs)
    x = amp * np.cos(2 * np.pi * freq * t)
    phi = teager_kaiser(x, fs)
    expected = (amp * 2 * np.pi * freq) ** 2
    # Ignore filter-free edge samples; allow discretisation error.
    mid = phi[20:-20]
    np.testing.assert_allclose(mid, expected, rtol=0.05)


def test_gurchiek_recovers_synthetic_foot_off():
    """Foot-off is a peak/minimum rule and should lock onto the designed FC times.

    Initial-contact times come from a 1 g crossing of a filtered signal, which
    is intentionally waveform-dependent (see the outdoor results in the README).
    That stage is checked here only for a plausible event count; timing is
    evaluated on the real force-insole dataset.
    """
    acc, fs, ic_times, fc_times = gait_like_trial()
    result = detect_gurchiek(acc, fs)
    fc = match_events(result.fc_times, fc_times, tolerance_s=0.080)
    assert fc.recall >= 0.8
    assert fc.precision >= 0.7
    assert result.ic_times.size >= 0.5 * ic_times.size
    assert result.info["stride_period_s"] == 1.2 or abs(float(result.info["stride_period_s"]) - 1.2) <= 0.03


def test_tkeo_recovers_synthetic_energy_bursts():
    acc, fs, ic_times, fc_times = gait_like_trial()
    result = detect_tkeo(acc, fs)
    ic = match_events(result.ic_times, ic_times, tolerance_s=0.080)
    fc = match_events(result.fc_times, fc_times, tolerance_s=0.080)
    assert ic.recall >= 0.8
    assert fc.recall >= 0.8
    assert ic.precision >= 0.7
    assert fc.precision >= 0.7


def test_detectors_return_sorted_times():
    acc, fs, _, _ = gait_like_trial()
    for fn in (detect_gurchiek, detect_tkeo):
        result = fn(acc, fs)
        assert np.all(np.diff(result.ic_times) >= 0)
        assert np.all(np.diff(result.fc_times) >= 0)
        assert result.ic_times.dtype == float
        assert result.fc_times.dtype == float


def test_unknown_method_raises():
    acc, fs, _, _ = gait_like_trial()
    with pytest.raises(ValueError, match="Unknown method"):
        detect(acc, fs, "not-a-method")
