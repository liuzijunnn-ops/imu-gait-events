"""Run both detectors on every trial and write tables plus figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from imu_gait_events.data import CONDITION_ORDER, Trial, iter_trials
from imu_gait_events.detect import METHOD_LABELS, METHOD_ORDER, detect
from imu_gait_events.metrics import EventScores, aggregate_scores, match_events
from imu_gait_events.plots import (
    plot_error_histograms,
    plot_example_trial,
    plot_metrics_by_condition,
)

TOLERANCE_DEFAULT_S = 0.060


def _score_row(
    trial: Trial,
    method: str,
    event: str,
    scores: EventScores,
    tolerance_s: float,
) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {
        "subject": trial.subject,
        "condition": trial.condition,
        "condition_label": trial.condition_label,
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "event": event,
        "tolerance_ms": int(round(tolerance_s * 1000)),
        "fs": trial.fs,
        "duration_s": trial.duration_s,
    }
    row.update(scores.as_dict())
    return row


def evaluate_trials(
    trials: list[Trial],
    *,
    methods: tuple[str, ...] = METHOD_ORDER,
    tolerance_s: float = TOLERANCE_DEFAULT_S,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]]]:
    """Return (per-trial table, TP error table, example detections)."""
    rows: list[dict[str, float | int | str]] = []
    error_rows: list[dict[str, float | int | str]] = []
    examples: dict[str, dict[str, object]] = {}

    for i, trial in enumerate(trials, start=1):
        print(
            f"[{i}/{len(trials)}] {trial.subject} {trial.condition} "
            f"({trial.duration_s:.0f}s, {len(trial.ic_times)} IC, {len(trial.fc_times)} FC)"
        )
        detections = {}
        for method in methods:
            result = detect(trial.acc_xyz, trial.fs, method)
            detections[method] = result
            ic_scores = match_events(result.ic_times, trial.ic_times, tolerance_s)
            fc_scores = match_events(result.fc_times, trial.fc_times, tolerance_s)
            rows.append(_score_row(trial, method, "IC", ic_scores, tolerance_s))
            rows.append(_score_row(trial, method, "FC", fc_scores, tolerance_s))
            for scores, event in ((ic_scores, "IC"), (fc_scores, "FC")):
                for err in scores.errors_ms:
                    error_rows.append(
                        {
                            "subject": trial.subject,
                            "condition": trial.condition,
                            "condition_label": trial.condition_label,
                            "method": method,
                            "event": event,
                            "error_ms": float(err),
                        }
                    )
        key = f"{trial.subject}_{trial.condition}"
        if key in {"P1_walking_4", "P1_walking_fl"} or (
            trial.subject == "P1" and trial.condition in {"walking_4", "walking_fl"}
        ):
            examples[trial.condition] = {"trial": trial, "detections": detections}

    trial_table = pd.DataFrame(rows)
    error_table = pd.DataFrame(error_rows)
    return trial_table, error_table, examples


def _aggregate_group(group: pd.DataFrame) -> dict[str, float | int | str]:
    scores = []
    for _, row in group.iterrows():
        # Reconstruct enough of EventScores for pooling. errors_ms is not in
        # the trial table; timing stats are recomputed by the caller when
        # the error table is available. Here we pool counts only.
        scores.append(
            EventScores(
                n_ref=int(row["n_ref"]),
                n_pred=int(row["n_pred"]),
                tp=int(row["tp"]),
                fp=int(row["fp"]),
                fn=int(row["fn"]),
                precision=float(row["precision"]),
                recall=float(row["recall"]),
                f1=float(row["f1"]),
                mean_error_ms=float("nan"),
                median_error_ms=float("nan"),
                mae_ms=float("nan"),
                n_errors=int(row["n_errors"]),
                errors_ms=np.asarray([], dtype=float),
            )
        )
    pooled = aggregate_scores(scores)
    first = group.iloc[0]
    return {
        "method": first["method"],
        "method_label": first["method_label"],
        "event": first["event"],
        "tolerance_ms": first["tolerance_ms"],
        **pooled.as_dict(),
    }


def summarise(
    trial_table: pd.DataFrame,
    error_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build overall, by-condition, and by-subject summary tables."""

    def with_timing(summary: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        mae = error_table.groupby(keys)["error_ms"].agg(
            mean_error_ms="mean",
            median_error_ms="median",
            mae_ms=lambda s: float(np.mean(np.abs(s))),
            n_errors="count",
        )
        out = summary.drop(columns=["mean_error_ms", "median_error_ms", "mae_ms", "n_errors"], errors="ignore")
        out = out.merge(mae.reset_index(), on=keys, how="left")
        return out

    overall_rows = []
    for (method, event), group in trial_table.groupby(["method", "event"], sort=False):
        overall_rows.append(_aggregate_group(group))
    overall = pd.DataFrame(overall_rows)
    overall = with_timing(overall, ["method", "event"])

    cond_rows = []
    for (method, event, cond), group in trial_table.groupby(
        ["method", "event", "condition"], sort=False
    ):
        row = _aggregate_group(group)
        row["condition"] = cond
        row["condition_label"] = group["condition_label"].iloc[0]
        cond_rows.append(row)
    by_condition = pd.DataFrame(cond_rows)
    by_condition = with_timing(by_condition, ["method", "event", "condition"])
    # Stable condition order.
    if "condition" in by_condition.columns:
        by_condition["_ord"] = by_condition["condition"].map(
            {c: i for i, c in enumerate(CONDITION_ORDER)}
        )
        by_condition = by_condition.sort_values(["method", "event", "_ord"]).drop(columns="_ord")

    subj_rows = []
    for (method, event, subject), group in trial_table.groupby(
        ["method", "event", "subject"], sort=False
    ):
        row = _aggregate_group(group)
        row["subject"] = subject
        subj_rows.append(row)
    by_subject = pd.DataFrame(subj_rows)
    by_subject = with_timing(by_subject, ["method", "event", "subject"])
    return overall, by_condition, by_subject


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:.{digits}f}"


def write_markdown_summary(
    overall: pd.DataFrame,
    by_condition: pd.DataFrame,
    dest: Path,
    *,
    n_subjects: int,
    n_trials: int,
    tolerance_ms: int,
) -> Path:
    """Write a compact Markdown summary that can be pasted into the README."""
    lines = [
        f"Evaluation used all {n_trials} available trials from {n_subjects} subjects.",
        "No parameters were trained, so there is no train/test split and no subject leakage.",
        f"A detection is a true positive if it falls within ±{tolerance_ms} ms of a unique reference event.",
        "Timing errors are computed only on true-positive events, as (detected − reference) in milliseconds (positive = late).",
        "",
        "### Overall",
        "",
        "| Method | Event | N ref | Precision | Recall | F1 | Mean error (ms) | Median error (ms) | MAE (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in overall.iterrows():
        lines.append(
            "| {method} | {event} | {n_ref} | {precision} | {recall} | {f1} | {mean} | {median} | {mae} |".format(
                method=row["method_label"],
                event=row["event"],
                n_ref=int(row["n_ref"]),
                precision=_fmt(row["precision"]),
                recall=_fmt(row["recall"]),
                f1=_fmt(row["f1"]),
                mean=_fmt(row["mean_error_ms"], 1),
                median=_fmt(row["median_error_ms"], 1),
                mae=_fmt(row["mae_ms"], 1),
            )
        )
    lines += ["", "### By condition", ""]
    lines.append(
        "| Method | Event | Condition | N ref | Precision | Recall | F1 | MAE (ms) |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for _, row in by_condition.iterrows():
        lines.append(
            "| {method} | {event} | {cond} | {n_ref} | {precision} | {recall} | {f1} | {mae} |".format(
                method=row["method_label"],
                event=row["event"],
                cond=row["condition_label"],
                n_ref=int(row["n_ref"]),
                precision=_fmt(row["precision"]),
                recall=_fmt(row["recall"]),
                f1=_fmt(row["f1"]),
                mae=_fmt(row["mae_ms"], 1),
            )
        )
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def run_evaluation(
    data_dir: Path,
    output_dir: Path,
    figure_dir: Path,
    *,
    tolerance_s: float = TOLERANCE_DEFAULT_S,
) -> dict[str, Path]:
    """Evaluate every trial and write CSV tables, a Markdown summary, and figures."""
    trials = iter_trials(data_dir)
    trial_table, error_table, examples = evaluate_trials(trials, tolerance_s=tolerance_s)
    overall, by_condition, by_subject = summarise(trial_table, error_table)

    output_dir = Path(output_dir)
    figure_dir = Path(figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "trial_metrics": output_dir / "trial_metrics.csv",
        "timing_errors": output_dir / "timing_errors.csv",
        "summary_overall": output_dir / "summary_overall.csv",
        "summary_by_condition": output_dir / "summary_by_condition.csv",
        "summary_by_subject": output_dir / "summary_by_subject.csv",
        "summary_md": output_dir / "summary.md",
    }
    trial_table.to_csv(paths["trial_metrics"], index=False)
    error_table.to_csv(paths["timing_errors"], index=False)
    overall.to_csv(paths["summary_overall"], index=False)
    by_condition.to_csv(paths["summary_by_condition"], index=False)
    by_subject.to_csv(paths["summary_by_subject"], index=False)

    n_subjects = int(trial_table["subject"].nunique())
    n_trials = int(trial_table.groupby(["subject", "condition"]).ngroups)
    write_markdown_summary(
        overall,
        by_condition,
        paths["summary_md"],
        n_subjects=n_subjects,
        n_trials=n_trials,
        tolerance_ms=int(round(tolerance_s * 1000)),
    )

    if "walking_4" in examples:
        paths["fig_treadmill"] = plot_example_trial(
            examples["walking_4"]["trial"],  # type: ignore[arg-type]
            examples["walking_4"]["detections"],  # type: ignore[arg-type]
            figure_dir / "example_treadmill.png",
        )
    if "walking_fl" in examples:
        paths["fig_outdoor"] = plot_example_trial(
            examples["walking_fl"]["trial"],  # type: ignore[arg-type]
            examples["walking_fl"]["detections"],  # type: ignore[arg-type]
            figure_dir / "example_outdoor.png",
        )
    paths["fig_hist"] = plot_error_histograms(
        error_table,
        figure_dir / "error_histograms.png",
        tolerance_ms=tolerance_s * 1000,
    )
    paths["fig_by_condition"] = plot_metrics_by_condition(
        by_condition,
        figure_dir / "metrics_by_condition.png",
    )
    print(f"Wrote tables to {output_dir}")
    print(f"Wrote figures to {figure_dir}")
    return paths
