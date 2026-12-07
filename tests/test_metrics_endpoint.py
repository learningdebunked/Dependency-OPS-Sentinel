"""Tests for the Prometheus /metrics endpoint."""

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

import dos_sentinel.api.app as app_module

client = TestClient(app_module.app)

SNAPSHOT = {
    "metrics": {
        "gateway": {
            "rps": 900,
            "error_rate": 0.01,
            "latency_ms": 40,
            "cpu_usage": 30,
            "memory_usage": 40,
        }
    },
    "edges": [],
}


def _samples():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(response.text)
        for s in family.samples
    }


def _value(samples, name, **labels):
    return samples.get((name, tuple(sorted(labels.items()))), 0.0)


def test_metrics_endpoint_is_public(monkeypatch):
    monkeypatch.setattr(app_module.config.auth, "enabled", True)
    monkeypatch.setattr(app_module.config.auth, "api_key", "k")
    assert client.get("/metrics").status_code == 200


def test_request_counter_uses_route_templates():
    before = _samples()
    client.get("/health")
    client.get("/no/such/path/12345")
    after = _samples()

    key = dict(method="GET", route="/health", status="200")
    assert _value(after, "dos_http_requests_total", **key) == (
        _value(before, "dos_http_requests_total", **key) + 1
    )
    unmatched = dict(method="GET", route="unmatched", status="404")
    assert _value(after, "dos_http_requests_total", **unmatched) >= 1
    # raw paths never become labels
    assert not any("12345" in str(labels) for _, labels in after)


def test_analyze_updates_model_metrics():
    before = _samples()
    assert client.post("/analyze", json=SNAPSHOT).status_code == 200
    after = _samples()

    assert _value(after, "dos_analyze_runs_total") == _value(before, "dos_analyze_runs_total") + 1
    assert _value(after, "dos_analyze_duration_seconds_count") > _value(
        before, "dos_analyze_duration_seconds_count"
    )
    assert _value(after, "dos_tracked_graphs") >= 1
    assert _value(after, "dos_model_trained") in (0.0, 1.0)


def test_websocket_clients_gauge():
    with client.websocket_connect("/ws/metrics"):
        assert _value(_samples(), "dos_websocket_clients") >= 1
