"""
Prometheus metrics for the DOS API, served at ``GET /metrics``.

Metric names start with ``monitoring.metrics_prefix`` (default ``dos_``). A dedicated
registry is used so importing the app twice (e.g. in tests) doesn't register
duplicate collectors in the global default registry.
"""

from __future__ import annotations

import time
from typing import Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


class APIMetrics:
    """All metrics the API exports, on their own registry."""

    def __init__(self, prefix: str = "dos_") -> None:
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)
        p = prefix

        self.http_requests = Counter(
            f"{p}http_requests_total",
            "HTTP requests handled, by route template",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.http_latency = Histogram(
            f"{p}http_request_duration_seconds",
            "HTTP request latency, by route template",
            ["method", "route"],
            registry=self.registry,
        )
        self.websocket_clients = Gauge(
            f"{p}websocket_clients",
            "Dashboards connected to /ws/metrics",
            registry=self.registry,
        )
        self.alerts_created = Counter(
            f"{p}alerts_created_total",
            "Alerts created by POST /analyze, by severity",
            ["severity"],
            registry=self.registry,
        )
        self.analyze_runs = Counter(
            f"{p}analyze_runs_total",
            "Snapshots analyzed by POST /analyze",
            registry=self.registry,
        )
        self.anomalies_detected = Counter(
            f"{p}anomalies_detected_total",
            "Services flagged as anomalous by POST /analyze (one per service per snapshot)",
            registry=self.registry,
        )
        self.analyze_duration = Histogram(
            f"{p}analyze_duration_seconds",
            "Time spent in the analyzer per snapshot",
            registry=self.registry,
        )
        self.model_trained = Gauge(
            f"{p}model_trained",
            "1 if a trained analyzer checkpoint is loaded, else 0",
            registry=self.registry,
        )
        self.tracked_graphs = Gauge(
            f"{p}tracked_graphs",
            "Distinct service graphs with history kept by POST /analyze",
            registry=self.registry,
        )

    def render(self) -> Response:
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


class MetricsMiddleware(BaseHTTPMiddleware):
    """Count requests and time them, labelled by route template (not raw path)."""

    def __init__(self, app, metrics: APIMetrics) -> None:
        super().__init__(app)
        self.metrics = metrics

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            # Unmatched paths share one label so random URLs can't explode cardinality
            template = getattr(route, "path", None) or "unmatched"
            if template != "/metrics":
                self.metrics.http_requests.labels(request.method, template, str(status)).inc()
                self.metrics.http_latency.labels(request.method, template).observe(
                    time.perf_counter() - start
                )
