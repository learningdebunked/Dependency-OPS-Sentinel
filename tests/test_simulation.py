"""Reproducibility and simulated-time tests for MicroserviceSimulator."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from dos_sentinel.core.simulation import FailureMode, MicroserviceSimulator

START = datetime(2025, 1, 6)  # a Monday, outside the special-event windows
STEP = timedelta(seconds=15)


def _run(seed, steps=120, num_services=12):
    sim = MicroserviceSimulator(num_services=num_services, seed=seed)
    return [sim.generate_metrics(START + STEP * t) for t in range(steps)]


def _row(sim, service, timestamp):
    return next(r for r in sim.generate_metrics(timestamp) if r["service"] == service)


def test_same_seed_gives_the_same_metrics():
    assert _run(seed=7) == _run(seed=7)


def test_different_seeds_give_different_metrics():
    assert _run(seed=7) != _run(seed=8)


def test_traffic_pattern_comes_from_the_seed():
    a = MicroserviceSimulator(num_services=6, seed=3)
    b = MicroserviceSimulator(num_services=6, seed=3)
    assert a.traffic_patterns["hourly"] == b.traffic_patterns["hourly"]


def test_dependency_order_does_not_depend_on_the_hash_seed():
    # A set's iteration order changes with PYTHONHASHSEED, so the service graph (and the
    # edge order used for training) used to differ between processes with the same seed.
    script = (
        "import json; from dos_sentinel.core.simulation import MicroserviceSimulator; "
        "s = MicroserviceSimulator(num_services=30, seed=5); "
        "print(json.dumps({n: v.dependencies for n, v in s.service_registry.items()}))"
    )
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        outputs.append(json.loads(result.stdout))
    assert outputs[0] == outputs[1]


def test_dependency_graph_matches_service_dependencies():
    sim = MicroserviceSimulator(num_services=15, seed=1)
    expected = {
        (name, dep)
        for name, service in sim.service_registry.items()
        for dep in service.dependencies
    }
    assert set(sim.dependency_graph.nodes) == set(sim.service_registry)
    assert set(sim.dependency_graph.edges) == expected


def test_services_right_after_the_core_ones_can_depend_on_the_data_stores():
    # Only nodes above 10 used to get core dependencies, though there are 4 core services.
    sim = MicroserviceSimulator(num_services=11, seed=0)
    early = [sim.service_registry[f"service-{n}"] for n in range(4, 11)]
    assert any({"db", "cache"} & set(s.dependencies) for s in early)


def test_injected_failure_follows_simulated_time():
    sim = MicroserviceSimulator(num_services=8, seed=0)
    for service in sim.service_registry.values():
        service.failure_rate = 0.0  # no spontaneous incidents
    incident_start = START + timedelta(minutes=10)
    assert sim.inject_failure(
        "db", FailureMode.ERROR_RATE, timedelta(minutes=5), severity=1.0, start=incident_start
    )

    assert not _row(sim, "db", START)["incident"]
    assert not sim.get_system_health()["active_incidents"]  # not started yet at START
    assert _row(sim, "db", incident_start + timedelta(minutes=1))["incident"]
    assert sim.get_service_health("db")["status"] == "degraded"
    assert not _row(sim, "db", incident_start + timedelta(minutes=6))["incident"]


def test_inject_failure_defaults_to_the_current_simulated_time():
    sim = MicroserviceSimulator(num_services=8, seed=0)
    sim.generate_metrics(START)
    assert sim.inject_failure("db", FailureMode.ERROR_RATE, timedelta(minutes=5))
    assert sim.active_incidents["db"]["started_at"] == START


def test_memory_leak_grows_with_simulated_time():
    sim = MicroserviceSimulator(num_services=8, seed=0)
    for service in sim.service_registry.values():
        service.failure_rate = 0.0
    sim.inject_failure(
        "cache", FailureMode.MEMORY_LEAK, timedelta(hours=1), severity=1.0, start=START
    )

    early = _row(sim, "cache", START + timedelta(minutes=1))["memory_usage"]
    late = _row(sim, "cache", START + timedelta(minutes=20))["memory_usage"]
    # The leak adds 2 %/min at severity 1 (capped at 50); noise is about 1 %.
    assert late - early == pytest.approx(38, abs=6)


def test_network_partition_affects_metrics():
    sim = MicroserviceSimulator(num_services=8, seed=0)
    for service in sim.service_registry.values():
        service.failure_rate = 0.0
    healthy = _row(sim, "auth", START)
    sim.inject_failure(
        "auth", FailureMode.NETWORK_PARTITION, timedelta(minutes=5), severity=1.0, start=START
    )
    partitioned = _row(sim, "auth", START + STEP)
    assert partitioned["error_rate"] > 0.5 > healthy["error_rate"]
    assert partitioned["latency_ms"] > 10 * healthy["latency_ms"]


def test_memory_leak_can_happen_without_injection():
    sim = MicroserviceSimulator(num_services=8, seed=0)
    assert all(
        s.failure_modes.get(FailureMode.MEMORY_LEAK, 0) > 0 for s in sim.service_registry.values()
    )
