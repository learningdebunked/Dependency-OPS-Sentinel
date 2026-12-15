"""Tests for the one-command demo's simulator (dos_sentinel.demo)."""

import numpy as np
import pytest

from dos_sentinel import demo
from dos_sentinel.api.app import ServiceMetrics


def _mean(sim: demo.ShopSimulator, ticks, service: str, metric: str) -> float:
    return float(np.mean([sim.snapshot(t)[service][metric] for t in ticks]))


def test_snapshot_matches_the_analyze_schema():
    snapshot = demo.ShopSimulator(demo.Fault("payments", start=0)).snapshot(0)
    assert set(snapshot) == set(demo.SERVICES)
    for metrics in snapshot.values():
        ServiceMetrics(**metrics)  # raises if a value is out of range


def test_edges_only_name_known_services():
    for caller, dependency in demo.EDGES:
        assert caller in demo.SERVICES and dependency in demo.SERVICES


@pytest.mark.parametrize("service", ["payments", "db"])
def test_a_fault_spreads_to_callers_but_not_to_unrelated_services(service):
    healthy = demo.ShopSimulator(demo.Fault(service, start=10**6), seed=3)
    broken = demo.ShopSimulator(demo.Fault(service, start=0), seed=3)
    ticks = range(20)

    def callers_of(name):
        direct = [c for c, deps in demo.DEPENDENCIES.items() if name in deps]
        return set(direct).union(*(callers_of(c) for c in direct)) if direct else set()

    affected = {service} | callers_of(service)
    for name in demo.SERVICES:
        before = _mean(healthy, ticks, name, "latency_ms")
        after = _mean(broken, ticks, name, "latency_ms")
        if name in affected:
            assert after > before * 1.3, f"{name} should slow down when {service} breaks"
        else:
            assert after == pytest.approx(before, rel=0.1), f"{name} should be unaffected"
    assert _mean(broken, ticks, service, "error_rate") > 0.2


def test_dashboard_view_uses_dashboard_units():
    snapshot = demo.ShopSimulator(demo.Fault("payments", start=0)).snapshot(0)
    view = demo._dashboard_view(snapshot)
    assert view["payments"]["latency"] == snapshot["payments"]["latency_ms"]
    assert view["payments"]["error_rate"] == pytest.approx(snapshot["payments"]["error_rate"] * 100)
