"""Shared digital-signal utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt, find_peaks

Array = NDArray[np.floating]


def butter_lowpass(x: Array, fs: float, cutoff_hz: float, order: int = 4) -> Array:
    """Zero-phase Butterworth low-pass filter. Cutoff is clamped below Nyquist."""
    x = np.asarray(x, dtype=float)
    cutoff_hz = min(max(float(cutoff_hz), 1e-6), 0.45 * fs)
    b, a = butter(order, cutoff_hz, btype="low", fs=fs)
    return filtfilt(b, a, x, padtype="odd")


def butter_highpass(x: Array, fs: float, cutoff_hz: float, order: int = 4) -> Array:
    """Zero-phase Butterworth high-pass filter. Cutoff is clamped below Nyquist."""
    x = np.asarray(x, dtype=float)
    cutoff_hz = min(max(float(cutoff_hz), 1e-6), 0.45 * fs)
    b, a = butter(order, cutoff_hz, btype="high", fs=fs)
    return filtfilt(b, a, x, padtype="odd")


def estimate_stride_period(
    signal: Array,
    fs: float,
    min_period_s: float = 0.55,
    max_period_s: float = 2.20,
) -> float:
    """Estimate the stride period (seconds) from the first strong autocorrelation peak.

    The power spectrum of a single-thigh accelerometer is often dominated by the
    step-frequency harmonic (about twice the stride frequency), especially in slow
    walking. The autocorrelation of the same signal usually peaks at the true
    stride period, which is the implementation used here.
    """
    x = np.asarray(signal, dtype=float)
    x = x - np.mean(x)
    if x.size < int(fs * 2):
        return 1.0
    ac = np.correlate(x, x, mode="full")[x.size - 1 :]
    if ac[0] == 0:
        return 1.0
    ac = ac / ac[0]
    i0 = int(min_period_s * fs)
    i1 = min(int(max_period_s * fs), ac.size - 1)
    if i1 <= i0 + 1:
        return 1.0
    peaks, _ = find_peaks(ac[i0:i1], height=0.1, distance=max(1, int(0.3 * fs)))
    lags = peaks + i0
    if lags.size == 0:
        lag = i0 + int(np.argmax(ac[i0:i1]))
    else:
        lag = int(lags[np.argmax(ac[lags])])
    return float(lag / fs)


def rising_crossings(signal: Array, threshold: float) -> Array:
    """Return fractional sample indices of positive-going threshold crossings."""
    x = np.asarray(signal, dtype=float)
    times: list[float] = []
    for k in range(1, x.size):
        if x[k - 1] < threshold <= x[k]:
            denom = x[k] - x[k - 1]
            frac = 0.0 if denom == 0 else (threshold - x[k - 1]) / denom
            times.append((k - 1) + frac)
    return np.asarray(times, dtype=float)


def long_axis_signal(acc_xyz: Array) -> tuple[Array, int]:
    """Return the thigh long-axis acceleration with standing gravity ≈ +1 g.

    The long axis is the accelerometer axis whose trial mean is closest to ±1 g.
    The polarity is flipped when that mean is negative so that a vertical thigh
    in quiet standing would read approximately +1 g (the convention used by
    Gurchiek et al., 2020, for the 1 g crossing rule).
    """
    acc = np.asarray(acc_xyz, dtype=float)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc_xyz must have shape (n_samples, 3)")
    means = acc.mean(axis=0)
    axis = int(np.argmax(np.abs(means)))
    along = acc[:, axis].copy()
    if means[axis] < 0:
        along = -along
    return along, axis


def anteroposterior_signal(acc_xyz: Array) -> tuple[Array, int]:
    """Return a sagittal-plane proxy: the non-longitudinal axis with largest SD.

    The Lendt (2025) CSVs do not name the y/z axes. A laterally mounted thigh
    IMU records the larger walking-related variance in the sagittal
    (anteroposterior / flexion–extension) direction, so that axis is used as the
    AP input required by Lozano-García et al. (2024) and Johnson et al. (2025).
    """
    acc = np.asarray(acc_xyz, dtype=float)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acc_xyz must have shape (n_samples, 3)")
    means = acc.mean(axis=0)
    long_ax = int(np.argmax(np.abs(means)))
    others = [i for i in range(3) if i != long_ax]
    sd = acc[:, others].std(axis=0, ddof=0)
    ap_ax = others[int(np.argmax(sd))]
    return acc[:, ap_ax].astype(float), ap_ax
