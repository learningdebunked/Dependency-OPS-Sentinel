"""Tests for context-aware adaptive thresholding (MAD-based)."""

from datetime import datetime, timedelta

import pytest

from dos_sentinel.core.thresholding.adaptive_threshold import AdaptiveThreshold

MONDAY_10AM = datetime(2023, 1, 2, 10, 0)
SUNDAY_10AM = datetime(2023, 1, 1, 10, 0)
VALUES = [0.10, 0.20, 0.15, 0.18, 0.25, 0.12, 0.22, 0.17, 0.14, 0.19]


def _feed(thresholder, values, end):
    """Feed values one minute apart, ending at `end`; return the last update result."""
    result = None
    for i, value in enumerate(values):
        result = thresholder.update(value, timestamp=end - timedelta(minutes=len(values) - 1 - i))
    return result


def test_no_threshold_during_warmup():
    thresholder = AdaptiveThreshold(warmup_period=5)
    result = thresholder.update(0.5, timestamp=MONDAY_10AM)
    assert result["threshold"] is None
    assert result["is_anomaly"] is False


def test_adaptive_threshold_basic():
    """After warm-up the threshold sits above the median and flags outliers."""
    thresholder = AdaptiveThreshold(window_size=20, lambda_val=3.0, warmup_period=5)
    result = _feed(thresholder, VALUES, MONDAY_10AM)

    assert result["threshold"] is not None
    assert result["median"] < result["threshold"] < 0.5

    outlier = thresholder.update(5.0, timestamp=MONDAY_10AM + timedelta(minutes=1))
    assert outlier["is_anomaly"] is True


def test_time_based_adjustment():
    """Weekend thresholds are lower (more sensitive) than business-hours thresholds."""
    weekday = _feed(AdaptiveThreshold(warmup_period=5), VALUES, MONDAY_10AM)
    weekend = _feed(AdaptiveThreshold(warmup_period=5), VALUES, SUNDAY_10AM)
    assert weekday["threshold"] > weekend["threshold"]


def test_deployment_adjustment():
    """Thresholds are relaxed right after a deployment."""
    normal = AdaptiveThreshold(warmup_period=5)
    deploying = AdaptiveThreshold(warmup_period=5)

    _feed(normal, VALUES[:-1], MONDAY_10AM)
    _feed(deploying, VALUES[:-1], MONDAY_10AM)
    deploying.update_context(MONDAY_10AM, is_deployment=True)

    normal_result = normal.update(VALUES[-1], timestamp=MONDAY_10AM)
    deploy_result = deploying.update(VALUES[-1], timestamp=MONDAY_10AM)
    assert deploy_result["threshold"] > normal_result["threshold"]


def test_mad_calculation():
    """MAD is robust to a single outlier."""
    thresholder = AdaptiveThreshold(window_size=100, lambda_val=3.0)
    for value in VALUES:
        thresholder.update(value, timestamp=MONDAY_10AM)
    thresholder.update(0.9, timestamp=MONDAY_10AM)  # outlier

    stats = thresholder.get_current_stats()
    assert 0.0 < stats["mad"] < 0.2


def test_window_is_bounded():
    thresholder = AdaptiveThreshold(window_size=5)
    _feed(thresholder, VALUES, MONDAY_10AM)
    assert thresholder.get_current_stats()["history_size"] == 5


def test_custom_context_factor_weight_and_persistence():
    """Custom factor weights apply linearly (1 + w) and survive update() calls."""
    thresholder = AdaptiveThreshold(warmup_period=5)
    thresholder.update_context(MONDAY_10AM, custom_factors={"a": 0.5})

    assert thresholder.get_context_factor() == pytest.approx(1.5)

    result = _feed(thresholder, VALUES, MONDAY_10AM)
    assert thresholder.get_context_factor() == pytest.approx(1.5)
    assert result["context_factor"] == pytest.approx(1.5)

    # Passing an explicit empty dict clears custom factors
    thresholder.update_context(MONDAY_10AM, custom_factors={})
    assert thresholder.get_context_factor() == pytest.approx(1.0)


def test_warmup_consistency():
    """Both update() and get_current_stats() return None during warm-up."""
    thresholder = AdaptiveThreshold(warmup_period=5)

    empty_stats = thresholder.get_current_stats()
    assert empty_stats["threshold"] is None
    assert empty_stats["context_factor"] is None

    result = thresholder.update(0.5, timestamp=MONDAY_10AM)
    stats = thresholder.get_current_stats()
    assert result["threshold"] is None
    assert result["context_factor"] is None
    assert stats["threshold"] is None
    assert stats["context_factor"] is None
