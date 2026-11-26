"""One-to-one event matching and detection / timing scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


@dataclass(frozen=True)
class EventScores:
    """Scores for one event type (IC or FC) on one trial or aggregate.

    Timing errors are (t_detected − t_reference) for true-positive events
    only, in milliseconds. A positive mean error means detections are late.
    """

    n_ref: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_error_ms: float
    median_error_ms: float
    mae_ms: float
    n_errors: int
    errors_ms: Array

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_ref": self.n_ref,
            "n_pred": self.n_pred,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mean_error_ms": self.mean_error_ms,
            "median_error_ms": self.median_error_ms,
            "mae_ms": self.mae_ms,
            "n_errors": self.n_errors,
        }


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def match_events(
    predicted: Array,
    reference: Array,
    tolerance_s: float = 0.060,
) -> EventScores:
    """Greedy one-to-one matching within a symmetric tolerance window.

    Each reference event is considered in time order and assigned the
    nearest unused prediction within ``tolerance_s``, or counted as a
    false negative if none exists.
    """
    pred = np.sort(np.asarray(predicted, dtype=float).ravel())
    ref = np.sort(np.asarray(reference, dtype=float).ravel())
    used = np.zeros(pred.size, dtype=bool)
    errors: list[float] = []
    tp = 0
    for r in ref:
        if pred.size == 0:
            break
        delta = np.abs(pred - r)
        delta[used] = np.inf
        j = int(np.argmin(delta))
        if np.isfinite(delta[j]) and delta[j] <= tolerance_s:
            used[j] = True
            tp += 1
            errors.append((pred[j] - r) * 1000.0)
    fp = int(np.count_nonzero(~used)) if pred.size else 0
    fn = int(ref.size - tp)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    err = np.asarray(errors, dtype=float)
    if err.size:
        mean_e = float(np.mean(err))
        median_e = float(np.median(err))
        mae = float(np.mean(np.abs(err)))
    else:
        mean_e = median_e = mae = float("nan")
    return EventScores(
        n_ref=int(ref.size),
        n_pred=int(pred.size),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        mean_error_ms=mean_e,
        median_error_ms=median_e,
        mae_ms=mae,
        n_errors=int(err.size),
        errors_ms=err,
    )


def aggregate_scores(parts: list[EventScores], total_pred: int | None = None) -> EventScores:
    """Pool true positives / false positives / false negatives and TP errors."""
    if not parts:
        return match_events(np.array([]), np.array([]))
    n_ref = sum(p.n_ref for p in parts)
    n_pred = sum(p.n_pred for p in parts) if total_pred is None else total_pred
    tp = sum(p.tp for p in parts)
    fn = sum(p.fn for p in parts)
    fp = n_pred - tp
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    err = np.concatenate([p.errors_ms for p in parts]) if parts else np.asarray([], dtype=float)
    if err.size:
        mean_e = float(np.mean(err))
        median_e = float(np.median(err))
        mae = float(np.mean(np.abs(err)))
    else:
        mean_e = median_e = mae = float("nan")
    return EventScores(
        n_ref=n_ref,
        n_pred=n_pred,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prec,
        recall=rec,
        f1=f1,
        mean_error_ms=mean_e,
        median_error_ms=median_e,
        mae_ms=mae,
        n_errors=int(err.size),
        errors_ms=err,
    )
