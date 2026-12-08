"""Performance benchmarks (pytest-benchmark).

Skipped in normal runs (`--benchmark-skip` is in pytest's addopts). Run them with:

    pytest tests/benchmark --benchmark-only
"""

from datetime import datetime, timedelta

import numpy as np
import pytest

from dos_sentinel.core.alerting.alert_manager import AlertManager
from dos_sentinel.core.causal.pc_algorithm import PCAlgorithm
from dos_sentinel.core.simulation import MicroserviceSimulator


def test_simulation_throughput(benchmark):
    """Generate one minute of per-second metrics for a 20-service system."""
    sim = MicroserviceSimulator(num_services=20)
    start = datetime(2025, 1, 6, 12, 0)

    def run_simulation():
        for second in range(60):
            sim.generate_metrics(start + timedelta(seconds=second))

    benchmark(run_simulation)


@pytest.mark.parametrize("n_vars", [10, 20])
def test_pc_algorithm_scaling(benchmark, n_vars):
    """Causal discovery time as the number of variables grows."""
    data = np.random.default_rng(0).standard_normal((1000, n_vars))
    benchmark(lambda: PCAlgorithm().fit(data))


def test_alert_manager_latency(benchmark):
    """Add 1,000 alerts (with deduplication) to the alert manager."""

    def generate_alerts(n=1000):
        alert_manager = AlertManager()
        alert_manager.register_notification_channel("mock", lambda alert: None)
        for i in range(n):
            alert_manager.add_alert(
                name=f"test_alert_{i % 10}",
                severity="warning",
                message=f"Test alert {i}",
                metadata={"iteration": i},
            )

    benchmark(generate_alerts)
