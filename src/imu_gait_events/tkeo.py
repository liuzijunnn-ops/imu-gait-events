"""Teager–Kaiser energy-operator gait-event detector for a thigh accelerometer.

Source
------
The processing chain follows Lozano-García et al. (2024), who extended a
shank TKEO detector to thigh anteroposterior acceleration. Johnson et al.
(2025) applied the same chain to a thigh-worn ActivPAL.

* Lozano-García, M., Doheny, E. P., Mann, E., Morgan-Jones, P., Drew, C.,
  Busse-Morris, M., & Lowery, M. M. (2024). Estimation of gait parameters
  in Huntington's disease using wearable sensors in the clinic and
  free-living conditions. IEEE Transactions on Neural Systems and
  Rehabilitation Engineering, 32, 2239–2249.
  https://doi.org/10.1109/TNSRE.2024.3407887
* Johnson, T., Kuntapun, J., Childs, C., & Kerr, A. (2025). Thigh-worn
  sensor for measuring initial and final contact during gait in a
  mobility impaired population: Validation study. JMIR Biomedical
  Engineering, 10, e80308. https://doi.org/10.2196/80308

Pipeline (Lozano-García et al., 2024):

1. High-pass the anteroposterior acceleration at 0.5 Hz (4th-order
   Butterworth).
2. Compute the discrete Teager–Kaiser energy operator.
3. Half-wave rectify, apply a 75 ms moving maximum and a 125 ms moving
   average.
4. Estimate stride time from a moving autocorrelation of the high-passed
   AP signal.
5. Two-pass peak picking on the smoothed TKE (thresholds 0.4 × the mean;
   minimum separations 0.6 and 0.4 stride times).
6. Characterise each peak with interval and local-AP features, initialise
   two clusters with Otsu's method, and assign peaks by squared Euclidean
   distance.
7. The cluster with the lower median of (time-to-next) / (time-since-
   previous) is labelled final contact, i.e. the event followed by the
   shorter interval. If this assignment would make the median IC→FC
   interval shorter than FC→IC, the labels are swapped (walking stance
   is longer than swing). Consecutive same-type peaks are reduced to the
   one with larger TKE.

The discrete TKEO is the central-difference realisation of
ψ = (dx/dt)² − x d²x/dt², which expands to

    φ[n] = [2 x[n]² + (x[n+1] − x[n−1])² − x[n] (x[n+2] + x[n−2])]
           / (4 Ts²)

This matches Lozano-García et al., Eq. (1). Johnson et al., Eq. (2)
writes a minus in the last term; that sign does not follow from the
central-difference expansion, so the plus form is used here.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks

from imu_gait_events.detect import DetectionResult
from imu_gait_events.signal_utils import (
    anteroposterior_signal,
    butter_highpass,
    estimate_stride_period,
)

Array = NDArray[np.floating]


def teager_kaiser(x: Array, fs: float) -> Array:
    """Discrete Teager–Kaiser energy of a 1-D signal (central differences)."""
    x = np.asarray(x, dtype=float)
    phi = np.zeros_like(x)
    ts = 1.0 / fs
    n = np.arange(2, x.size - 2)
    phi[n] = (
        2.0 * x[n] ** 2
        + (x[n + 1] - x[n - 1]) ** 2
        - x[n] * (x[n + 2] + x[n - 2])
    ) / (4.0 * ts * ts)
    return phi


def _otsu_split(values: Array, n_bins: int = 10) -> tuple[float, float]:
    """Return (threshold, intra-class variance) for a [0, 1] feature."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.5, float("inf")
    hist, edges = np.histogram(values, bins=n_bins, range=(0.0, 1.0 + 1e-12))
    total = int(hist.sum())
    if total == 0:
        return 0.5, float("inf")
    centers = 0.5 * (edges[:-1] + edges[1:])
    best_var = float("inf")
    best_t = 0.5
    for i in range(1, n_bins):
        w0 = int(hist[:i].sum())
        w1 = int(hist[i:].sum())
        if w0 == 0 or w1 == 0:
            continue
        mu0 = float(np.sum(hist[:i] * centers[:i]) / w0)
        mu1 = float(np.sum(hist[i:] * centers[i:]) / w1)
        var0 = float(np.sum(hist[:i] * (centers[:i] - mu0) ** 2) / w0)
        var1 = float(np.sum(hist[i:] * (centers[i:] - mu1) ** 2) / w1)
        intra = (w0 * var0 + w1 * var1) / total
        if intra < best_var:
            best_var = intra
            best_t = float(edges[i])
    return best_t, best_var


def _stride_time_moving_acorr(az: Array, fs: float) -> float:
    """Lozano-García moving-window autocorrelation stride-time estimate."""
    win = int(6.0 * fs)
    step = int(3.0 * fs)
    if az.size < win:
        return estimate_stride_period(az, fs)
    estimates: list[float] = []
    for start in range(0, az.size - win + 1, step):
        seg = az[start : start + win]
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
        if ac[0] == 0:
            continue
        ac = ac / ac[0]
        min_lag = int(0.5 * fs)
        max_lag = min(int(3.0 * fs), ac.size - 1)
        if max_lag <= min_lag + 1:
            continue
        region = ac[min_lag:max_lag]
        peaks, _ = find_peaks(region, height=0.1)
        if peaks.size == 0:
            continue
        peak_lags = peaks + min_lag
        order = np.argsort(ac[peak_lags])[::-1]
        top = peak_lags[order[: min(2, order.size)]]
        if top.size >= 2:
            a, b = int(min(top)), int(max(top))
            if abs(b - 2 * a) <= 0.1 * b:
                lag = a if (a / fs) > 0.75 else b
            else:
                lag = int(top[0])
        else:
            lag = int(top[0])
        estimates.append(lag / fs)
    if not estimates:
        return estimate_stride_period(az, fs)
    arr = np.asarray(estimates, dtype=float)
    hist, edges = np.histogram(arr, bins=np.arange(0.5, 3.05, 0.1))
    bin_i = int(np.argmax(hist))
    in_bin = arr[(arr >= edges[bin_i]) & (arr < edges[bin_i + 1])]
    if in_bin.size == 0:
        return float(np.median(arr))
    return float(np.median(in_bin))


def _normalise_max(v: Array) -> Array:
    m = float(np.max(v))
    return v / m if m > 0 else v


def detect_tkeo(acc_xyz: Array, fs: float) -> DetectionResult:
    """Detect IC and FC times (seconds) with the TKEO thigh-AP pipeline."""
    ap, ap_ax = anteroposterior_signal(acc_xyz)
    az = butter_highpass(ap, fs, 0.5, order=4)
    energy = np.maximum(teager_kaiser(az, fs), 0.0)

    w_max = max(1, int(round(0.075 * fs)))
    w_avg = max(1, int(round(0.125 * fs)))
    tke = uniform_filter1d(
        maximum_filter1d(energy, size=w_max, mode="nearest"),
        size=w_avg,
        mode="nearest",
    )

    str_t = _stride_time_moving_acorr(az, fs)
    min_sep1 = max(1, int(0.6 * str_t * fs))
    peaks_a, _ = find_peaks(tke, height=0.4 * float(np.mean(tke)), distance=min_sep1)

    tke_masked = tke.copy()
    half = int(0.3 * str_t * fs)
    for peak in peaks_a:
        tke_masked[max(0, peak - half) : min(tke.size, peak + half + 1)] = 0.0
    min_sep2 = max(1, int(0.4 * str_t * fs))
    height_b = 0.4 * float(np.mean(tke_masked) + 1e-12)
    peaks_b, _ = find_peaks(tke_masked, height=height_b, distance=min_sep2)
    peaks = np.array(sorted(set(peaks_a.tolist()) | set(peaks_b.tolist())), dtype=int)

    empty_info: dict[str, float | int | str] = {
        "stride_period_s": float(str_t),
        "ap_axis": int(ap_ax),
        "n_peaks": int(peaks.size),
    }
    if peaks.size < 2:
        return DetectionResult(
            ic_times=np.asarray([], dtype=float),
            fc_times=np.asarray([], dtype=float),
            method="tkeo_lozano2024",
            info=empty_info,
        )

    times = peaks / fs
    dt_prev = np.empty(peaks.size, dtype=float)
    dt_next = np.empty(peaks.size, dtype=float)
    dt_prev[0] = times[1] - times[0]
    dt_prev[1:] = np.diff(times)
    dt_next[:-1] = np.diff(times)
    dt_next[-1] = dt_next[-2] if peaks.size > 2 else dt_prev[0]
    # p3 = time-to-next / time-since-previous. A smaller value means the
    # following interval is shorter, which for walking is the swing after FC.
    p3 = dt_next / np.maximum(dt_prev, 1e-9)

    half_feat = int(0.25 * fs)
    p4 = np.zeros(peaks.size)
    p5 = np.zeros(peaks.size)
    p6 = np.zeros(peaks.size)
    for i, peak in enumerate(peaks):
        lo, hi = max(0, peak - half_feat), min(az.size, peak + half_feat + 1)
        seg = az[lo:hi]
        p4[i] = float(seg.max() - seg.min())
        p5[i] = float(np.count_nonzero(np.diff(np.signbit(seg))))
        local_peaks, _ = find_peaks(seg, height=0.5)
        p6[i] = float(local_peaks.size)

    feats = np.stack(
        [_normalise_max(p3), _normalise_max(p4), _normalise_max(p5), _normalise_max(p6)],
        axis=1,
    )
    init_mask = (dt_prev <= 1.25 * str_t) & (dt_next <= 1.25 * str_t)
    init = feats[init_mask] if int(init_mask.sum()) >= 2 else feats

    best_j, best_intra, best_t = 0, float("inf"), 0.5
    for j in range(4):
        threshold, intra = _otsu_split(init[:, j], n_bins=10)
        if intra < best_intra:
            best_j, best_intra, best_t = j, intra, threshold
    c0 = init[init[:, best_j] <= best_t]
    c1 = init[init[:, best_j] > best_t]
    if c0.size == 0 or c1.size == 0:
        med = float(np.median(init[:, best_j]))
        c0 = init[init[:, best_j] <= med]
        c1 = init[init[:, best_j] > med]
    mu0 = c0.mean(axis=0) if c0.size else feats.mean(axis=0)
    mu1 = c1.mean(axis=0) if c1.size else feats.mean(axis=0)
    d0 = np.sum((feats - mu0) ** 2, axis=1)
    d1 = np.sum((feats - mu1) ** 2, axis=1)
    lab = np.where(d0 <= d1, 0, 1)

    med0 = float(np.median(p3[lab == 0])) if np.any(lab == 0) else float("inf")
    med1 = float(np.median(p3[lab == 1])) if np.any(lab == 1) else float("inf")
    fc_lab = 0 if med0 <= med1 else 1
    is_fc = lab == fc_lab

    # Drop a consecutive same-type detection, keeping the larger TKE peak.
    keep = np.ones(peaks.size, dtype=bool)
    for i in range(1, peaks.size):
        prev = i - 1
        while prev >= 0 and not keep[prev]:
            prev -= 1
        if prev < 0:
            continue
        if is_fc[i] == is_fc[prev]:
            if tke[peaks[i]] < tke[peaks[prev]]:
                keep[i] = False
            else:
                keep[prev] = False
    peaks = peaks[keep]
    is_fc = is_fc[keep]

    ic_times = peaks[~is_fc] / fs
    fc_times = peaks[is_fc] / fs

    # Biomechanical consistency for walking: stance (IC→FC) > swing (FC→IC).
    if ic_times.size and fc_times.size:
        stance: list[float] = []
        swing: list[float] = []
        for t_ic in ic_times:
            later = fc_times[fc_times > t_ic]
            if later.size:
                stance.append(float(later[0] - t_ic))
        for t_fc in fc_times:
            later = ic_times[ic_times > t_fc]
            if later.size:
                swing.append(float(later[0] - t_fc))
        if stance and swing and float(np.median(stance)) < float(np.median(swing)):
            ic_times, fc_times = fc_times, ic_times

    info: dict[str, float | int | str] = {
        "stride_period_s": float(str_t),
        "ap_axis": int(ap_ax),
        "n_peaks": int(peaks.size),
    }
    return DetectionResult(
        ic_times=np.asarray(ic_times, dtype=float),
        fc_times=np.asarray(fc_times, dtype=float),
        method="tkeo_lozano2024",
        info=info,
    )
