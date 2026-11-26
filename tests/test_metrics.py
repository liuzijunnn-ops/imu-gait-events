"""Tests for one-to-one event matching."""

import numpy as np

from imu_gait_events.metrics import aggregate_scores, match_events


def test_perfect_match():
    times = np.array([0.20, 1.40, 2.60])
    scores = match_events(times, times, tolerance_s=0.060)
    assert scores.tp == 3
    assert scores.fp == 0
    assert scores.fn == 0
    assert scores.f1 == 1.0
    assert scores.mae_ms == 0.0
    assert scores.mean_error_ms == 0.0


def test_tolerance_and_error_sign():
    # Predictions are 50 ms late and 20 ms early. Both within ±60 ms.
    pred = np.array([0.05, 1.00])
    ref = np.array([0.00, 1.02])
    scores = match_events(pred, ref, tolerance_s=0.060)
    assert scores.tp == 2
    assert scores.fp == 0
    assert scores.fn == 0
    np.testing.assert_allclose(scores.errors_ms, [50.0, -20.0])
    np.testing.assert_allclose(scores.mean_error_ms, 15.0)
    np.testing.assert_allclose(scores.mae_ms, 35.0)
    np.testing.assert_allclose(scores.median_error_ms, 15.0)


def test_outside_tolerance_is_fn_and_fp():
    pred = np.array([0.20])
    ref = np.array([0.00])
    scores = match_events(pred, ref, tolerance_s=0.060)
    assert scores.tp == 0
    assert scores.fp == 1
    assert scores.fn == 1
    assert scores.f1 == 0.0
    assert np.isnan(scores.mae_ms)


def test_one_to_one_does_not_reuse_a_prediction():
    pred = np.array([0.03])
    ref = np.array([0.00, 0.05])
    scores = match_events(pred, ref, tolerance_s=0.060)
    assert scores.tp == 1
    assert scores.fp == 0
    assert scores.fn == 1


def test_aggregate_pools_counts_and_errors():
    a = match_events(np.array([0.05]), np.array([0.00]), tolerance_s=0.060)
    b = match_events(np.array([1.00]), np.array([1.02]), tolerance_s=0.060)
    pooled = aggregate_scores([a, b])
    assert pooled.tp == 2
    assert pooled.n_ref == 2
    np.testing.assert_allclose(pooled.mean_error_ms, 15.0)
