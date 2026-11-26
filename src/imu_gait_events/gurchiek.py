"""Gurchiek, Garabed & McGinnis (2020) thigh long-axis gait-event detector.

Source
------
Gurchiek, R. D., Garabed, C. P., & McGinnis, R. S. (2020). Gait event
detection using a thigh-worn accelerometer. Gait & Posture, 80, 214–216.
https://doi.org/10.1016/j.gaitpost.2020.06.004

The published rule, applied to the thigh long-axis acceleration, is:

1. Estimate the step frequency f_stp and the stride frequency f_str.
2. Low-pass the long-axis signal at f_stp, f_str, and 5 f_str.
3. Foot-off (final contact) is the *larger* peak in the f_stp-filtered
   signal just prior to a local minimum of the f_str-filtered signal.
4. Foot-contact (initial contact) is the positive-going 1 g crossing of
   the 5 f_str-filtered signal after each foot-off, with linear
   interpolation of the crossing time.

Implementation notes (not specified in the short communication, so they
are fixed a priori and documented rather than tuned on this dataset):

* Stride period is taken from the autocorrelation of the long-axis
  signal; f_str = 1 / T_str and f_stp = 2 f_str. A naïve PSD peak is
  often the step-frequency harmonic rather than the stride fundamental.
* The long-axis polarity is chosen so that the trial mean is positive
  (≈ +1 g), matching the paper's 1 g crossing convention.
* Low-pass filters are 4th-order, zero-phase Butterworth filters.
* Local minima of the stride-filtered signal are at least 0.6 T_str
  apart. The "larger peak just prior" is the highest peak of the
  step-filtered signal in the 0.8 T_str window before each minimum.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from imu_gait_events.detect import DetectionResult
from imu_gait_events.signal_utils import (
    butter_lowpass,
    estimate_stride_period,
    long_axis_signal,
)

Array = NDArray[np.floating]


def detect_gurchiek(acc_xyz: Array, fs: float) -> DetectionResult:
    """Detect IC and FC times (seconds) with the Gurchiek et al. (2020) rules."""
    along, long_ax = long_axis_signal(acc_xyz)
    t_str = estimate_stride_period(along, fs)
    f_str = 1.0 / t_str
    f_stp = 2.0 * f_str

    lp_stp = butter_lowpass(along, fs, f_stp)
    lp_str = butter_lowpass(along, fs, f_str)
    lp_5 = butter_lowpass(along, fs, 5.0 * f_str)

    min_dist = max(1, int(0.6 * t_str * fs))
    minima, _ = find_peaks(-lp_str, distance=min_dist)

    lookback = max(2, int(0.8 * t_str * fs))
    peak_sep = max(1, int(0.15 * t_str * fs))
    fc_idx: list[int] = []
    for minimum in minima:
        lo = max(0, int(minimum) - lookback)
        window = lp_stp[lo:int(minimum)]
        if window.size < 3:
            continue
        peaks, _ = find_peaks(window, distance=peak_sep)
        if peaks.size == 0:
            peak = int(np.argmax(window))
        else:
            peak = int(peaks[np.argmax(window[peaks])])
        fc_idx.append(lo + peak)

    # Unique, sorted sample indices of foot-off.
    if fc_idx:
        fc_idx = sorted(set(fc_idx))
    fc_times = np.asarray(fc_idx, dtype=float) / fs

    ic_times: list[float] = []
    horizon = int(1.2 * t_str * fs)
    for i, fo in enumerate(fc_idx):
        hi = fc_idx[i + 1] if i + 1 < len(fc_idx) else min(lp_5.size - 1, fo + horizon)
        for k in range(fo + 1, int(hi)):
            if lp_5[k - 1] < 1.0 <= lp_5[k]:
                denom = lp_5[k] - lp_5[k - 1]
                frac = 0.0 if denom == 0 else (1.0 - lp_5[k - 1]) / denom
                ic_times.append((k - 1 + frac) / fs)
                break

    info: dict[str, float | int | str] = {
        "stride_period_s": float(t_str),
        "f_str_hz": float(f_str),
        "f_stp_hz": float(f_stp),
        "long_axis": int(long_ax),
        "n_stride_minima": int(minima.size),
    }
    return DetectionResult(
        ic_times=np.asarray(ic_times, dtype=float),
        fc_times=fc_times,
        method="gurchiek2020",
        info=info,
    )
