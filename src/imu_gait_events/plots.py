"""Publication-style figures for the evaluation report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import os
import matplotlib

# These modules only write PNG files. Use a non-interactive backend unless
# the caller already chose one (e.g. MPLBACKEND=TkAgg).
if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from imu_gait_events.data import Trial
from imu_gait_events.detect import METHOD_LABELS, DetectionResult
from imu_gait_events.signal_utils import anteroposterior_signal, long_axis_signal

METHOD_COLORS = {
    "gurchiek2020": "#0072B2",
    "tkeo_lozano2024": "#E69F00",
}

REF_COLOR = "#000000"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_example_trial(
    trial: Trial,
    detections: dict[str, DetectionResult],
    dest: Path,
    *,
    t0: float | None = None,
    window_s: float = 8.0,
) -> Path:
    """Overlay detected and reference events on long-axis, AP, and GRF traces."""
    _apply_style()
    n = trial.n_samples
    t = np.arange(n) / trial.fs
    if t0 is None:
        # Mid-trial window that contains several reference events.
        mid = 0.45 * trial.duration_s
        t0 = max(0.0, mid - window_s / 2.0)
    t1 = min(trial.duration_s, t0 + window_s)
    mask = (t >= t0) & (t <= t1)

    along, _ = long_axis_signal(trial.acc_xyz)
    ap, _ = anteroposterior_signal(trial.acc_xyz)

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.2), sharex=True)
    series = [
        (along, "Thigh long-axis acceleration (g)"),
        (ap, "Thigh AP-proxy acceleration (g)"),
        (trial.grf, "Insole vertical GRF (N)"),
    ]
    for ax, (y, ylabel) in zip(axes, series):
        ax.plot(t[mask], y[mask], color="#4D4D4D", lw=1.0, zorder=2)
        ax.set_ylabel(ylabel)

        def _marks(times: np.ndarray, color: str, marker: str, size: float, z: int) -> None:
            sel = times[(times >= t0) & (times <= t1)]
            if sel.size:
                ax.scatter(
                    sel,
                    np.interp(sel, t, y),
                    s=size,
                    c=color,
                    marker=marker,
                    zorder=z,
                    linewidths=0.6,
                    edgecolors="white",
                )
                for s in sel:
                    ax.axvline(s, color=color, alpha=0.25, lw=0.8, zorder=1)

        _marks(trial.ic_times, REF_COLOR, "v", 36, 5)
        _marks(trial.fc_times, REF_COLOR, "^", 36, 5)
        for method, det in detections.items():
            color = METHOD_COLORS.get(method, "#009E73")
            _marks(det.ic_times, color, "v", 22, 4)
            _marks(det.fc_times, color, "^", 22, 4)

    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(
        f"{trial.subject} — {trial.condition_label}  "
        f"(triangles down = IC / heel strike, up = FC / toe-off)"
    )
    handles = [
        Line2D([0], [0], marker="v", color="none", markerfacecolor=REF_COLOR, markersize=8, label="Reference"),
    ]
    for method in detections:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="v",
                color="none",
                markerfacecolor=METHOD_COLORS.get(method, "#009E73"),
                markersize=8,
                label=METHOD_LABELS.get(method, method),
            )
        )
    axes[0].legend(handles=handles, loc="upper right", frameon=True, fontsize=8)
    fig.tight_layout()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_synthetic_demo(
    acc_xyz,
    fs: float,
    ic_times,
    fc_times,
    detections: dict,
    dest: Path,
    *,
    t0: float = 6.0,
    window_s: float = 8.0,
) -> Path:
    """Two-panel overlay of synthetic reference events and detections (no GRF)."""
    _apply_style()
    n = acc_xyz.shape[0]
    t = np.arange(n) / fs
    duration = n / fs
    t1 = min(duration, t0 + window_s)
    mask = (t >= t0) & (t <= t1)
    along, _ = long_axis_signal(acc_xyz)
    ap, _ = anteroposterior_signal(acc_xyz)

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.4), sharex=True)
    series = [
        (along, "Thigh long-axis acceleration (g)"),
        (ap, "Thigh AP-proxy acceleration (g)"),
    ]
    for ax, (y, ylabel) in zip(axes, series):
        ax.plot(t[mask], y[mask], color="#4D4D4D", lw=1.0, zorder=2)
        ax.set_ylabel(ylabel)

        def _marks(times, color: str, marker: str, size: float, z: int) -> None:
            sel = times[(times >= t0) & (times <= t1)]
            if sel.size:
                ax.scatter(
                    sel,
                    np.interp(sel, t, y),
                    s=size,
                    c=color,
                    marker=marker,
                    zorder=z,
                    linewidths=0.6,
                    edgecolors="white",
                )
                for s in sel:
                    ax.axvline(s, color=color, alpha=0.25, lw=0.8, zorder=1)

        _marks(ic_times, REF_COLOR, "v", 36, 5)
        _marks(fc_times, REF_COLOR, "^", 36, 5)
        for method, det in detections.items():
            color = METHOD_COLORS.get(method, "#009E73")
            _marks(det.ic_times, color, "v", 22, 4)
            _marks(det.fc_times, color, "^", 22, 4)

    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(
        "Synthetic thigh IMU  (triangles down = IC / heel strike, up = FC / toe-off)"
    )
    handles = [
        Line2D([0], [0], marker="v", color="none", markerfacecolor=REF_COLOR, markersize=8, label="Reference"),
    ]
    for method in detections:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="v",
                color="none",
                markerfacecolor=METHOD_COLORS.get(method, "#009E73"),
                markersize=8,
                label=METHOD_LABELS.get(method, method),
            )
        )
    axes[0].legend(handles=handles, loc="upper right", frameon=True, fontsize=8)
    fig.tight_layout()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_error_histograms(
    errors: pd.DataFrame,
    dest: Path,
    *,
    tolerance_ms: float = 60.0,
) -> Path:
    """Histogram of true-positive timing errors (ms) by method and event type."""
    _apply_style()
    methods = list(errors["method"].unique())
    events = ["IC", "FC"]
    fig, axes = plt.subplots(len(methods), 2, figsize=(9.5, 3.3 * len(methods)), sharex=True, sharey=False)
    if len(methods) == 1:
        axes = np.array([axes])
    bins = np.arange(-tolerance_ms - 5, tolerance_ms + 10, 5)
    for row, method in enumerate(methods):
        for col, event in enumerate(events):
            ax = axes[row, col]
            subset = errors[(errors["method"] == method) & (errors["event"] == event)]["error_ms"]
            color = METHOD_COLORS.get(method, "#009E73")
            ax.hist(subset, bins=bins, color=color, edgecolor="white", linewidth=0.4)
            if len(subset):
                ax.axvline(subset.median(), color="#222222", ls="--", lw=1.0, label="median")
            ax.axvline(0.0, color="#888888", lw=0.8)
            label = METHOD_LABELS.get(method, method)
            ax.set_title(f"{label} — {event}")
            ax.set_xlabel("Timing error (detected − reference, ms)")
            if col == 0:
                ax.set_ylabel("True-positive events")
            ax.set_xlim(-tolerance_ms - 5, tolerance_ms + 5)
            if len(subset):
                ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest


def plot_metrics_by_condition(summary: pd.DataFrame, dest: Path) -> Path:
    """Grouped bars of F1 and MAE by condition, method, and event type."""
    _apply_style()
    conditions = [c for c in summary["condition_label"].unique()]
    methods = list(summary["method"].unique())
    x = np.arange(len(conditions))
    width = 0.18
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)

    def _vals(method: str, event: str, col: str) -> np.ndarray:
        out = []
        for cond in conditions:
            hit = summary[
                (summary["method"] == method)
                & (summary["event"] == event)
                & (summary["condition_label"] == cond)
            ]
            out.append(float(hit[col].iloc[0]) if len(hit) else np.nan)
        return np.asarray(out, dtype=float)

    for col, event in enumerate(["IC", "FC"]):
        ax_f1 = axes[0, col]
        ax_mae = axes[1, col]
        for i, method in enumerate(methods):
            offset = (i - (len(methods) - 1) / 2) * width
            color = METHOD_COLORS.get(method, "#009E73")
            label = METHOD_LABELS.get(method, method)
            ax_f1.bar(x + offset, _vals(method, event, "f1"), width=width, color=color, label=label)
            ax_mae.bar(x + offset, _vals(method, event, "mae_ms"), width=width, color=color, label=label)
        ax_f1.set_ylim(0, 1.05)
        ax_f1.set_title(f"{event} F1 (±60 ms)")
        ax_mae.set_title(f"{event} MAE (true positives, ms)")
        ax_f1.set_ylabel("F1")
        ax_mae.set_ylabel("MAE (ms)")
        ax_mae.set_xticks(x, conditions, rotation=20, ha="right")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return dest
