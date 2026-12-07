"""Tests for PrometheusIngestor against a fake Prometheus HTTP API (no live server)."""

import pytest
import pytest_asyncio
from aiohttp import web

from dos_sentinel.core.training import FEATURES as MODEL_FEATURES
from dos_sentinel.ingestion.data_ingestor import DataIngestionManager
from dos_sentinel.ingestion.prometheus import (
    DEFAULT_QUERIES,
    FEATURES,
    PrometheusError,
    PrometheusIngestor,
    _clean,
)

# Recorded-style responses keyed by the (formatted) default query for each feature
SERIES = {
    "rps": {"gateway": "950", "orders": "120", "payments": "110"},
    "error_rate": {"orders": "0.18"},  # gateway/payments have no 5xx series at all
    "latency_ms": {"gateway": "40", "orders": "900", "payments": "NaN"},
    "cpu_usage": {"gateway": "35", "orders": "92", "payments": "40"},
    "memory_usage": {"gateway": "40", "orders": "71", "payments": "50"},
}
EDGES_QUERY = "sum by (source_workload, destination_workload) (rate(istio_requests_total[5m]))"
EDGE_SERIES = [("gateway", "orders"), ("orders", "payments"), ("gateway", "gateway")]


def _vector(labels_values):
    return [{"metric": labels, "value": [1733500000.0, value]} for labels, value in labels_values]


def _fake_prometheus(requests):
    by_query = {
        DEFAULT_QUERIES[f].format(label="service"): _vector(
            ({"service": svc}, val) for svc, val in SERIES[f].items()
        )
        for f in FEATURES
    }
    by_query[EDGES_QUERY] = _vector(
        ({"source_workload": a, "destination_workload": b}, "1") for a, b in EDGE_SERIES
    )

    async def handler(request):
        requests.append(request)
        query = request.query.get("query")
        if query == "bad(":
            return web.json_response(
                {"status": "error", "errorType": "bad_data", "error": "parse error"}, status=400
            )
        result = by_query.get(query, [])
        return web.json_response(
            {"status": "success", "data": {"resultType": "vector", "result": result}}
        )

    app = web.Application()
    app.router.add_get("/api/v1/query", handler)
    return app


@pytest_asyncio.fixture
async def prometheus_url():
    requests = []
    runner = web.AppRunner(_fake_prometheus(requests))
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}", requests
    await runner.cleanup()


def test_features_match_the_model():
    assert FEATURES == MODEL_FEATURES


def test_url_is_required(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    with pytest.raises(ValueError):
        PrometheusIngestor({})


@pytest.mark.asyncio
async def test_snapshot_matches_analyze_format(prometheus_url):
    url, requests = prometheus_url
    ingestor = PrometheusIngestor(
        {"url": url, "edges_query": EDGES_QUERY, "bearer_token": "secret"}
    )
    snapshot = await ingestor.fetch_snapshot()

    # payments is dropped: its latency is NaN and latency has no fill value
    assert set(snapshot["metrics"]) == {"gateway", "orders"}
    assert snapshot["metrics"]["orders"] == {
        "rps": 120.0,
        "error_rate": 0.18,
        "latency_ms": 900.0,
        "cpu_usage": 92.0,
        "memory_usage": 71.0,
    }
    assert snapshot["metrics"]["gateway"]["error_rate"] == 0.0  # filled
    # edges to dropped services and self-loops are removed
    assert snapshot["edges"] == [["gateway", "orders"]]
    assert all(r.headers.get("Authorization") == "Bearer secret" for r in requests)


def test_service_label_is_used_in_default_queries():
    ingestor = PrometheusIngestor({"url": "http://x", "service_label": "app"})
    assert "by (app)" in ingestor.queries["rps"]
    assert "by (app, le)" in ingestor.queries["latency_ms"]
    custom = PrometheusIngestor({"url": "http://x", "queries": {"rps": "my_rps"}})
    assert custom.queries["rps"] == "my_rps"  # overrides are used verbatim


@pytest.mark.asyncio
async def test_fill_values_and_static_edges(prometheus_url):
    url, _ = prometheus_url
    ingestor = PrometheusIngestor(
        {"url": url, "fill": {"latency_ms": 0.0}, "edges": [["gateway", "payments"]]}
    )
    snapshot = await ingestor.fetch_snapshot()
    assert set(snapshot["metrics"]) == {"gateway", "orders", "payments"}
    assert snapshot["metrics"]["payments"]["latency_ms"] == 0.0
    assert snapshot["edges"] == [["gateway", "payments"]]


@pytest.mark.asyncio
async def test_query_errors_are_raised(prometheus_url):
    url, _ = prometheus_url
    ingestor = PrometheusIngestor({"url": url, "queries": {"rps": "bad("}})
    with pytest.raises(PrometheusError, match="parse error"):
        await ingestor.fetch_snapshot()


def test_values_are_clipped_to_api_ranges():
    ingestor = PrometheusIngestor({"url": "http://x"})
    raw = {
        "features": {
            f: _vector([({"service": "svc"}, v)])
            for f, v in zip(FEATURES, ["10", "1.7", "5", "350", "120"])
        },
        "timestamp": "t",
    }
    record = ingestor.normalize_data(raw)[0]
    assert record["component_id"] == "svc"
    clean = _clean(record["metrics"])
    assert clean["error_rate"] == 1.0 and clean["cpu_usage"] == 100.0
    assert clean["memory_usage"] == 100.0


@pytest.mark.asyncio
async def test_manager_collects_from_prometheus_when_enabled(prometheus_url):
    url, _ = prometheus_url
    manager = DataIngestionManager(
        {
            "kubernetes": {"enabled": False},
            "cloud_metrics": {"enabled": False},
            "prometheus_source": {"enabled": True, "url": url},
        }
    )
    results = await manager.collect_data()
    assert {r["component_id"] for r in results["prometheus"]} == {"gateway", "orders"}


def test_snapshot_is_accepted_by_the_api():
    """A snapshot built from Prometheus-style values passes /analyze validation."""
    from fastapi.testclient import TestClient

    import dos_sentinel.api.app as app_module

    snapshot = {
        "metrics": {
            "gateway": {
                "rps": 950.0,
                "error_rate": 0.0,
                "latency_ms": 40.0,
                "cpu_usage": 35.0,
                "memory_usage": 40.0,
            }
        },
        "edges": [],
        "timestamp": "2026-12-07T10:00:00+00:00",
    }
    response = TestClient(app_module.app).post("/analyze", json=snapshot)
    assert response.status_code == 200
