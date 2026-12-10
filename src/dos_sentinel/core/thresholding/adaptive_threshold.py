# src/dos_sentinel/core/thresholding/adaptive_threshold.py
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np


class AdaptiveThreshold:
    """
    Implements adaptive thresholding with context awareness.
    Threshold calculation: τt(v) = μt + λ · MADt · f(contextt)
    Where:
    - μt: Rolling median
    - MADt: Median Absolute Deviation
    - λ: Sensitivity parameter
    - f(contextt): Contextual adjustment factor
    """

    def __init__(
        self,
        window_size: int = 60,
        lambda_val: float = 3.5,
        min_mad: float = 1e-6,
        warmup_period: int = 10,
    ):
        self.window_size = window_size
        self.lambda_val = lambda_val
        self.min_mad = min_mad
        self.warmup_period = warmup_period
        self.values: List[float] = []
        self.timestamps: List[datetime] = []
        self._init_context_factors()

    def _init_context_factors(self) -> None:
        """Initialize context factors with default values"""
        # Time-of-day pattern (24 hours)
        self.hourly_pattern = np.ones(24)
        # Reduce sensitivity during off-hours (10 PM - 6 AM)
        for h in list(range(0, 6)) + list(range(22, 24)):
            self.hourly_pattern[h] = 0.8

        # Day-of-week pattern (0=Monday to 6=Sunday)
        self.daily_pattern = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.5])

        # Deployment context
        self.deployment_multiplier = 1.0
        self.last_deployment_time: Optional[datetime] = None
        self.deployment_decay = 0.9

        self.current_hour: int = 0
        self.current_weekday: int = 0
        self.custom_factors: Dict[str, float] = {}

    def update_context(
        self,
        timestamp: Optional[datetime] = None,
        is_deployment: bool = False,
        custom_factors: Optional[Dict[str, float]] = None,
    ) -> None:
        """Update context factors based on the current state."""
        if timestamp is None:
            timestamp = datetime.now()

        self.current_hour = timestamp.hour
        self.current_weekday = timestamp.weekday()

        if is_deployment:
            self.last_deployment_time = timestamp
            self.deployment_multiplier = 1.5
        elif self.last_deployment_time:
            hours_since_deployment = (timestamp - self.last_deployment_time).total_seconds() / 3600
            self.deployment_multiplier = max(
                1.0, 1.5 * (self.deployment_decay**hours_since_deployment)
            )

        if custom_factors is not None:
            self.custom_factors = dict(custom_factors)

    def get_context_factor(self) -> float:
        """Calculate the combined context factor f(contextt)"""
        time_factor = (
            self.hourly_pattern[self.current_hour]
            * self.daily_pattern[min(self.current_weekday, 6)]
        )
        context_factor = time_factor * self.deployment_multiplier

        if self.custom_factors:
            for weight in self.custom_factors.values():
                context_factor *= 1 + weight

        return float(max(0.5, min(2.0, context_factor)))

    def update(self, value: float, timestamp: Optional[datetime] = None) -> Dict[str, Any]:
        """Update the threshold with a new value and return threshold info."""
        if timestamp is None:
            timestamp = datetime.now()

        self.update_context(timestamp)
        self._update_history(value, timestamp)
        stats = self._calculate_stats()

        if len(self.values) >= self.warmup_period:
            context_factor = self.get_context_factor()
            threshold = stats["median"] + self.lambda_val * stats["mad"] * context_factor
            stats.update(
                {
                    "threshold": threshold,
                    "context_factor": context_factor,
                    "is_anomaly": bool(value > threshold),
                    "z_score": (value - stats["mean"]) / max(stats["std"], self.min_mad),
                }
            )
        else:
            stats.update(
                {"threshold": None, "context_factor": None, "is_anomaly": False, "z_score": 0.0}
            )

        return stats

    def _update_history(self, value: float, timestamp: datetime) -> None:
        """Update the sliding window of values and timestamps."""
        self.values.append(value)
        self.timestamps.append(timestamp)

        if len(self.values) > self.window_size:
            self.values.pop(0)
            self.timestamps.pop(0)

    def _calculate_stats(self) -> Dict[str, Any]:
        """Calculate statistics on the current window"""
        if not self.values:
            return {
                "mean": 0.0,
                "median": 0.0,
                "std": 0.0,
                "mad": 0.0,
                "min": 0.0,
                "max": 0.0,
                "count": 0,
            }

        values = np.array(self.values)
        median = np.median(values)
        mad = np.median(np.abs(values - median))

        return {
            "mean": float(np.mean(values)),
            "median": float(median),
            "std": float(np.std(values)),
            "mad": float(max(mad, self.min_mad)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "count": len(values),
        }

    def get_current_stats(self) -> Dict[str, Any]:
        """Get current statistics for monitoring."""
        stats = self._calculate_stats()
        if len(self.values) >= self.warmup_period:
            context_factor = self.get_context_factor()
            stats["threshold"] = stats["median"] + self.lambda_val * stats["mad"] * context_factor
            stats["context_factor"] = context_factor
        else:
            stats["threshold"] = None  # Default threshold
            stats["context_factor"] = None
        stats["history_size"] = len(self.values)
        return stats

    def reset(self) -> None:
        """Reset the threshold state"""
        self.values = []
        self.timestamps = []
        self._init_context_factors()
