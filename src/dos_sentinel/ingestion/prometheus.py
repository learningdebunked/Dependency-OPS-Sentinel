"""
Read per-service metrics from a Prometheus server.

:class:`PrometheusIngestor` runs one PromQL query per model feature (see
:data:`dos_sentinel.core.training.FEATURES`), groups the results by a service label,
and turns them into the snapshot format that ``POST /analyze`` accepts::

    ingestor = PrometheusIngestor({"url": "http://prometheus:9090"})
    snapshot = await ingestor.fetch_snapshot()
    # {"metrics": {"orders": {"rps": ..., ...}, ...}, "edges": [["gateway", "orders"], ...]}

The default queries assume common metric names (``http_requests_total``,
``http_request_duration_seconds_bucket`` and cAdvisor container metrics). Every
installation names things differently, so override ``queries`` to match yours; each
query must return one series per service, labelled with ``service_label``.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from .ingestor_base import DataIngestor

FEATURES = ["rps", "error_rate", "latency_ms", "cpu_usage", "memory_usage"]

#: Starting-point PromQL per feature. ``{label}`` is replaced with ``service_label``.
DEFAULT_QUERIES: Dict[str, str] = {
    "rps": "sum by ({label}) (rate(http_requests_total[1m]))",
    "error_rate": (
        'sum by ({label}) (rate(http_requests_total{{status=~"5.."}}[1m]))'
        " / sum by ({label}) (rate(http_requests_total[1m]))"
    ),
    "latency_ms": (
        "1000 * histogram_quantile(0.95, "
        "sum by ({label}, le) (rate(http_request_duration_seconds_bucket[1m])))"
    ),
    "cpu_usage": "100 * sum by ({label}) (rate(container_cpu_usage_seconds_total[1m]))",
    "memory_usage": (
        "100 * sum by ({label}) (container_memory_working_set_bytes)"
        " / sum by ({label}) (container_spec_memory_limit_bytes)"
    ),
}

#: Value used when a query returns nothing for a service. A missing error-rate series
#: usually just means "no 5xx responses". Features without a default cause the service
#: to be left out of the snapshot (with a warning) rather than guessed.
DEFAULT_FILL: Dict[str, float] = {"error_rate": 0.0}


class PrometheusError(RuntimeError):
    """Prometheus returned an error or an unexpected response."""


class PrometheusIngestor(DataIngestor):
    """
    Collect per-service metrics from the Prometheus HTTP API.

    Config keys (all optional except ``url``):

    - ``url``: Prometheus base URL, e.g. ``http://prometheus:9090``
      (env ``PROMETHEUS_URL``).
    - ``service_label``: label that identifies the service (default ``service``).
    - ``queries``: ``{feature: PromQL}`` overrides for :data:`DEFAULT_QUERIES`.
    - ``fill``: ``{feature: value}`` for missing series (default :data:`DEFAULT_FILL`).
    - ``edges``: static dependencies as ``[[caller, dependency], ...]``.
    - ``edges_query``: PromQL returning one series per call path, e.g. Istio's
      ``sum by (source_workload, destination_workload) (rate(istio_requests_total[5m]))``,
      with ``edge_source_label`` / ``edge_target_label`` naming the two labels.
    - ``bearer_token``: sent as ``Authorization: Bearer`` (env ``PROMETHEUS_TOKEN``).
    - ``timeout``: request timeout in seconds (default 10).
    - ``verify_tls``: verify HTTPS certificates (default true).
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        url = self.config.get("url") or os.getenv("PROMETHEUS_URL")
        if not url:
            raise ValueError("PrometheusIngestor needs a url (config 'url' or PROMETHEUS_URL)")
        self.url = url.rstrip("/")
        self.service_label = self.config.get("service_label", "service")
        self.queries = {
            feature: query.format(label=self.service_label)
            for feature, query in DEFAULT_QUERIES.items()
        }
        self.queries.update(self.config.get("queries") or {})
        self.fill = {**DEFAULT_FILL, **(self.config.get("fill") or {})}
        self.static_edges = [list(edge) for edge in self.config.get("edges") or []]
        self.edges_query = self.config.get("edges_query")
        self.edge_source_label = self.config.get("edge_source_label", "source_workload")
        self.edge_target_label = self.config.get("edge_target_label", "destination_workload")
        self.timeout = aiohttp.ClientTimeout(total=float(self.config.get("timeout", 10)))
        self.verify_tls = bool(self.config.get("verify_tls", True))
        token = self.config.get("bearer_token") or os.getenv("PROMETHEUS_TOKEN")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    # -- HTTP ---------------------------------------------------------------------------

    async def _get(
        self, session: aiohttp.ClientSession, path: str, params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        async with session.get(f"{self.url}{path}", params=params) as response:
            try:
                body = await response.json(content_type=None)
            except Exception as e:
                raise PrometheusError(f"{path}: HTTP {response.status}, not JSON") from e
            if response.status != 200 or body.get("status") != "success":
                raise PrometheusError(
                    f"{path}: HTTP {response.status}: {body.get('error', 'unknown error')}"
                )
            result: List[Dict[str, Any]] = body["data"]["result"]
            return result

    def _session(self) -> aiohttp.ClientSession:
        connector = aiohttp.TCPConnector(ssl=None if self.verify_tls else False)
        return aiohttp.ClientSession(
            timeout=self.timeout, headers=self.headers, connector=connector
        )

    async def query(self, promql: str, at: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Run an instant query (``/api/v1/query``) and return the raw result list."""
        params: Dict[str, Any] = {"query": promql}
        if at is not None:
            params["time"] = at.timestamp()
        async with self._session() as session:
            return await self._get(session, "/api/v1/query", params)

    # -- DataIngestor interface ---------------------------------------------------------

    async def fetch_data(self, *args, **kwargs) -> Dict[str, Any]:
        """Run every feature query (and the edges query) as instant queries."""
        at: Optional[datetime] = kwargs.get("at")
        params_time = {"time": at.timestamp()} if at else {}
        raw: Dict[str, Any] = {"features": {}, "edges": None}
        async with self._session() as session:
            for feature in FEATURES:
                raw["features"][feature] = await self._get(
                    session, "/api/v1/query", {"query": self.queries[feature], **params_time}
                )
            if self.edges_query:
                raw["edges"] = await self._get(
                    session, "/api/v1/query", {"query": self.edges_query, **params_time}
                )
        raw["timestamp"] = (at or datetime.now(timezone.utc)).isoformat()
        return raw

    def normalize_data(self, raw_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert raw query results into one record per complete service."""
        values: Dict[str, Dict[str, float]] = {}
        for feature in FEATURES:
            for series in raw_data["features"].get(feature, []):
                service = series.get("metric", {}).get(self.service_label)
                value = _sample_value(series.get("value"))
                if service is not None and value is not None:
                    values.setdefault(service, {})[feature] = value

        records = []
        for service in sorted(values):
            metrics = {f: values[service].get(f, self.fill.get(f)) for f in FEATURES}
            missing = [f for f, v in metrics.items() if v is None]
            if missing:
                self.logger.warning(
                    "Skipping service %r: no data for %s", service, ", ".join(missing)
                )
                continue
            records.append(
                {
                    "source": "prometheus",
                    "component_type": "service",
                    "component_id": service,
                    "metrics": metrics,
                    "timestamp": raw_data.get("timestamp"),
                }
            )
        return records

    # -- Snapshot for POST /analyze ------------------------------------------------------

    async def fetch_snapshot(self, at: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Collect one snapshot in the ``POST /analyze`` request format.

        Edges come from ``edges`` and/or ``edges_query``; edges that mention a service
        without complete metrics are dropped so the request stays valid.
        """
        raw = await self.fetch_data(at=at)
        records = self.normalize_data(raw)
        metrics = {r["component_id"]: _clean(r["metrics"]) for r in records}
        edges = self.static_edges + self._parse_edges(raw.get("edges") or [])
        edges = sorted({(a, b) for a, b in edges if a in metrics and b in metrics and a != b})
        return {
            "metrics": metrics,
            "edges": [list(edge) for edge in edges],
            "timestamp": raw["timestamp"],
        }

    def _parse_edges(self, series_list: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
        edges = []
        for series in series_list:
            labels = series.get("metric", {})
            source = labels.get(self.edge_source_label)
            target = labels.get(self.edge_target_label)
            if source and target:
                edges.append((source, target))
        return edges


def _sample_value(sample: Any) -> Optional[float]:
    """Parse Prometheus's ``[timestamp, "value"]`` pair; NaN/Inf count as missing."""
    try:
        value = float(sample[1])
    except (TypeError, ValueError, IndexError):
        return None
    return value if math.isfinite(value) else None


def _clean(metrics: Dict[str, float]) -> Dict[str, float]:
    """Clip values into the ranges ``POST /analyze`` validates."""
    out = {f: max(0.0, float(v)) for f, v in metrics.items()}
    out["error_rate"] = min(out["error_rate"], 1.0)
    out["cpu_usage"] = min(out["cpu_usage"], 100.0)
    out["memory_usage"] = min(out["memory_usage"], 100.0)
    return out
