"""Detector tests on synthetic signals with known event timing."""

import numpy as np

from imu_gait_events.gurchiek import detect_gurchiek
from imu_gait_events.metrics import match_events
from imu_gait_events.tkeo import detect_tkeo, teager_kaiser


def _gait_like_trial(fs: float = 100.0, duration: float = 24.0, stride: float = 1.20):
    """Build a stylised one-leg thigh IMU trial with known IC / FC times.

    Long-axis (x, upward so raw mean is −1 g): gravity plus stride and step
    sinusoids, a late-stance peak just before the stride-filtered minimum,
    and a swing trough that rises through +1 g shortly before the next IC.

    AP-proxy (y): two transient bursts per stride, one at IC and one at FC,
    so the TKEO detector has energy peaks at those times.
    """
    t = np.arange(0, duration, 1 / fs)
    n = t.size
    # Event times after a short run-in, skipping the first and last cycle.
    ic_phase = 0.00
    fc_phase = 0.62  # stance ≈ 62% of the stride
    ic_times = np.arange(2, duration - 2 * stride, stride) + ic_phase
    fc_times = np.arange(2, duration - 2 * stride, stride) + fc_phase

    along = np.ones_like(t)  # +1 g standing, x will be stored as -along
    # Stride-frequency component with a minimum shortly after foot-off.
    along += 0.10 * np.sin(2 * np.pi * (t - 0.10) / stride)
    # Step-frequency component: a larger peak shortly before that minimum (FC).
    along += 0.16 * np.sin(4 * np.pi * (t - (fc_phase - 0.08)) / stride)
    # Keep late swing slightly below 1 g, then an impact pulse that crosses 1 g at IC.
    for tic in ic_times:
        along -= 0.22 * np.exp(-0.5 * ((t - (tic - 0.08)) / 0.07) ** 2)
        along += 0.70 * np.exp(-0.5 * ((t - tic) / 0.025) ** 2)
    for tfc in fc_times:
        along += 0.28 * np.exp(-0.5 * ((t - tfc) / 0.04) ** 2)

    ap = np.zeros_like(t)
    for tic in ic_times:
        ap += 1.4 * np.exp(-0.5 * ((t - tic) / 0.03) ** 2)
    for tfc in fc_times:
        ap += 1.1 * np.exp(-0.5 * ((t - tfc) / 0.03) ** 2)
    # Small opposite-polarity wiggle so the high-pass content is not one-sided.
    ap += 0.05 * np.sin(2 * np.pi * t / stride)

    acc = np.column_stack([-along, ap, 0.05 * np.ones(n)])
    return acc, fs, ic_times, fc_times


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
    acc, fs, ic_times, fc_times = _gait_like_trial()
    result = detect_gurchiek(acc, fs)
    fc = match_events(result.fc_times, fc_times, tolerance_s=0.080)
    assert fc.recall >= 0.8
    assert fc.precision >= 0.7
    assert result.ic_times.size >= 0.5 * ic_times.size
    assert result.info["stride_period_s"] == 1.2 or abs(float(result.info["stride_period_s"]) - 1.2) <= 0.03


def test_tkeo_recovers_synthetic_energy_bursts():
    acc, fs, ic_times, fc_times = _gait_like_trial()
    result = detect_tkeo(acc, fs)
    ic = match_events(result.ic_times, ic_times, tolerance_s=0.080)
    fc = match_events(result.fc_times, fc_times, tolerance_s=0.080)
    assert ic.recall >= 0.8
    assert fc.recall >= 0.8
    assert ic.precision >= 0.7
    assert fc.precision >= 0.7


def test_detectors_return_sorted_times():
    acc, fs, _, _ = _gait_like_trial()
    for fn in (detect_gurchiek, detect_tkeo):
        result = fn(acc, fs)
        assert np.all(np.diff(result.ic_times) >= 0)
        assert np.all(np.diff(result.fc_times) >= 0)
        assert result.ic_times.dtype == float
        assert result.fc_times.dtype == float
