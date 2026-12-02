"""A clearly licensed synthetic thigh-IMU trial with known IC / FC times.

The signal is a stylised one-leg walking pattern, not a recording of a person.
It exists so ``imu-gait-events demo`` and the unit tests can recover known
event times without downloading the Lendt (2025) archive.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


def gait_like_trial(
    fs: float = 100.0, duration: float = 24.0, stride: float = 1.20
) -> tuple[Array, float, Array, Array]:
    """Build a stylised one-leg thigh IMU trial with known IC / FC times.

    Long-axis (x, upward so raw mean is -1 g): gravity plus stride and step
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
