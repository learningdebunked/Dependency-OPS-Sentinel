import asyncio
import json
import logging
import math
import os
import re
import secrets
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Security, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Dashboard pages ship inside the package so they work from any install
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

from dos_sentinel import __version__
from dos_sentinel.api.metrics import APIMetrics, MetricsMiddleware
from dos_sentinel.config import Config, get_config
from dos_sentinel.core.alerting import AlertManager, create_notifier
from dos_sentinel.core.analyzer import DependencyGraphAnalyzer, ImpactAnalyzer, TemporalAnalyzer
from dos_sentinel.core.training import FEATURES
from dos_sentinel.ingestion.data_ingestor import DataIngestionManager

# Load configuration
try:
    config = get_config()
except Exception as e:
    print(f"Error loading configuration: {e}")
    print("Using default configuration")
    from dos_sentinel.config import Config

    config = Config()

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.app.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

logger.info(f"Starting DOS API in {config.app.environment} mode")
logger.info(
    f"Auth {'enabled' if config.auth.enabled else 'DISABLED'}; "
    f"CORS origins: {config.app.cors_origins}; "
    f"auto-remediation {'ENABLED' if config.features.enable_auto_remediation else 'disabled'}"
)

# Refuse to start a production deployment with unsafe settings
if config.app.environment == "production":
    _problems = config.security_problems()
    if _problems:
        raise RuntimeError(
            "Refusing to start in production with unsafe configuration:\n  - "
            + "\n  - ".join(_problems)
        )
elif config.auth.enabled and not config.auth.api_key:
    raise RuntimeError("auth.enabled is true but no API key is set (set AUTH_API_KEY)")
elif not config.auth.enabled:
    logger.warning(
        "API authentication is disabled. Write endpoints are open to anyone who can reach "
        "this server. Keep it bound to localhost, or set AUTH_ENABLED=true and AUTH_API_KEY."
    )

app = FastAPI(
    title=config.openapi.title,
    description=config.openapi.description,
    version=__version__,
    debug=config.app.debug,
)

# Prometheus metrics (GET /metrics) and per-request instrumentation
api_metrics = APIMetrics(prefix=config.monitoring.metrics_prefix)
if config.monitoring.prometheus.enabled:
    app.add_middleware(MetricsMiddleware, metrics=api_metrics)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        """Prometheus scrape endpoint. Public by design (no API key), like most exporters."""
        return api_metrics.render()


# CORS: only the configured origins may call the API from a browser
_cors_wildcard = "*" in config.app.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.app.cors_origins,
    allow_credentials=not _cors_wildcard,  # browsers reject credentials with a wildcard
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# API key authentication for write / data-collection endpoints
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: Optional[str] = Security(_api_key_header)) -> None:
    """Reject the request unless auth is disabled or a valid X-API-Key header is sent."""
    if not config.auth.enabled:
        return
    if not api_key or not secrets.compare_digest(api_key, config.auth.api_key or ""):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# Initialize core components
# Get analyzer configuration from config
analyzer_config = config.ml_models.analyzer

logger.info(
    f"Initializing analyzers with num_nodes={analyzer_config.num_nodes}, input_dim={analyzer_config.input_dim}"
)


def _load_analyzer() -> tuple:
    """
    Load a trained analyzer from ``ml_models.anomaly_detection.model_path`` if the file
    exists (create one with ``scripts/train_analyzer.py``); otherwise build an untrained
    one from ``ml_models.analyzer``. Returns ``(analyzer, trained)``.
    """
    model_path = Path(config.ml_models.anomaly_detection.model_path)
    if model_path.is_file():
        try:
            from dos_sentinel.core.training import load_checkpoint

            loaded, info = load_checkpoint(
                model_path, auto_remediate=config.features.enable_auto_remediation
            )
            if info["features"] != FEATURES:
                raise ValueError(f"checkpoint features {info['features']} != {FEATURES}")
            logger.info(f"Loaded trained analyzer from {model_path} ({info['metrics']})")
            return loaded, True
        except Exception as e:  # a bad checkpoint should not stop the API
            logger.error(f"Could not load {model_path}: {e}; using an untrained analyzer")
    else:
        logger.warning(
            f"No trained model at {model_path}: anomaly scores are not meaningful. "
            "Train one with `python scripts/train_analyzer.py`."
        )
    untrained = DependencyGraphAnalyzer(
        num_nodes=analyzer_config.num_nodes,
        input_dim=len(FEATURES),  # must match the metrics POST /analyze accepts
        hidden_dim=analyzer_config.hidden_dim,
        window_size=analyzer_config.window_size,
        use_specialized_gat=analyzer_config.use_specialized_gat,
        auto_remediate=config.features.enable_auto_remediation,
    )
    return untrained, False


analyzer, analyzer_trained = _load_analyzer()
api_metrics.model_trained.set(1 if analyzer_trained else 0)


class GraphAnalyzers:
    """
    One analyzer per distinct service graph, sharing the loaded weights.

    The analyzer keeps a sliding window of past snapshots, so its state only makes sense
    for one fixed set of services and dependencies. Each distinct graph sent to
    ``POST /analyze`` gets its own copy; the least recently used is dropped beyond
    ``max_graphs``. Access is serialized with a lock (inference is CPU-bound and the
    analyzer is stateful).
    """

    def __init__(self, base: DependencyGraphAnalyzer, max_graphs: int, min_anomaly_score: float):
        self.base = base
        self.max_graphs = max_graphs
        self.min_anomaly_score = min_anomaly_score
        self.lock = threading.Lock()
        self._graphs: "OrderedDict[tuple, DependencyGraphAnalyzer]" = OrderedDict()

    def get(self, services: tuple, edges: tuple) -> DependencyGraphAnalyzer:
        key = (services, edges)
        if key in self._graphs:
            self._graphs.move_to_end(key)
            return self._graphs[key]
        graph_analyzer = DependencyGraphAnalyzer(
            num_nodes=len(services),
            input_dim=self.base.input_dim,
            hidden_dim=self.base.scorer.in_features,
            window_size=self.base.window_size,
            alpha=self.base.alpha,
            use_specialized_gat=self.base.use_specialized_gat,
            auto_remediate=self.base.auto_remediate,
            remediation_actions=self.base.remediation_actions,
            min_anomaly_score=self.min_anomaly_score,
        )
        graph_analyzer.load_state_dict(self.base.state_dict())
        graph_analyzer.eval()
        self._graphs[key] = graph_analyzer
        if len(self._graphs) > self.max_graphs:
            self._graphs.popitem(last=False)
        return graph_analyzer


graph_analyzers = GraphAnalyzers(
    analyzer,
    max_graphs=analyzer_config.max_tracked_graphs,
    min_anomaly_score=analyzer_config.min_anomaly_score,
)
impact_analyzer = ImpactAnalyzer()

# Note: DependencyGraphAnalyzer already contains a TemporalAnalyzer internally
# This standalone instance is for direct temporal analysis if needed
temporal_analyzer = TemporalAnalyzer(
    input_dim=analyzer_config.input_dim,
    hidden_dim=analyzer_config.hidden_dim // 2,  # Use half the hidden dim for standalone analyzer
)

# Initialize data ingestion manager
ingestion_config = {
    "kubernetes": {
        "enabled": config.kubernetes.enabled,
        "namespace": config.kubernetes.namespaces[0] if config.kubernetes.namespaces else "default",
        "in_cluster": config.kubernetes.in_cluster,
        "config_file": config.kubernetes.config_file,
    },
    "cloud_metrics": {
        "enabled": config.cloud_metrics.enabled,
        "provider": config.cloud_metrics.provider,
        "regions": config.cloud_metrics.regions,
    },
    "prometheus_source": config.prometheus_source.model_dump(),
}

data_manager = DataIngestionManager(ingestion_config)

# Initialize Alert Manager
alert_manager = AlertManager(suppression_window=300, dedupe_window=60)  # 5 minutes  # 1 minute

# Register notification channels if configured
if config.alerting.enabled:
    logger.info("Alerting is enabled, registering notification channels")

    # Register email notifier if configured
    try:
        email_config = {
            "smtp_host": os.getenv("SMTP_HOST", "smtp.example.com"),
            "smtp_port": int(os.getenv("SMTP_PORT", 587)),
            "smtp_user": os.getenv("SMTP_USER", ""),
            "smtp_password": os.getenv("SMTP_PASSWORD", ""),
            "from_email": os.getenv("SMTP_FROM", "dos-alerts@example.com"),
            "to_emails": os.getenv("SMTP_TO", "team@example.com").split(","),
            "use_tls": True,
        }

        if email_config["smtp_user"] and email_config["smtp_password"]:
            email_notifier = create_notifier("email", email_config)
            alert_manager.register_notification_channel("email", email_notifier.send)
            logger.info("Email notifications registered")
        else:
            logger.warning("Email credentials not configured, skipping email notifications")
    except Exception as e:
        logger.error(f"Failed to register email notifier: {e}")
else:
    logger.info("Alerting is disabled")


# Models
class HealthCheckResponse(BaseModel):
    status: str
    version: str
    timestamp: str
    model_trained: bool


# Service names end up in logs and alerts, so restrict them to a safe character set
SERVICE_NAME = re.compile(r"[A-Za-z0-9._:/-]{1,128}")


class ServiceMetrics(BaseModel):
    """One service's current metrics. Units match the simulator used for training."""

    rps: float = Field(..., ge=0, description="Requests per second")
    error_rate: float = Field(..., ge=0, le=1, description="Fraction of failed requests (0-1)")
    latency_ms: float = Field(..., ge=0, description="Latency in milliseconds")
    cpu_usage: float = Field(..., ge=0, le=100, description="CPU usage in percent (0-100)")
    memory_usage: float = Field(..., ge=0, le=100, description="Memory usage in percent (0-100)")


class AnalysisRequest(BaseModel):
    """
    A snapshot of the whole system. Send one per scrape interval; the analyzer builds up a
    history window per graph (see ``warming_up`` in the response).
    """

    metrics: Dict[str, ServiceMetrics] = Field(
        ..., min_length=1, description="Current metrics for every service, keyed by name"
    )
    edges: List[List[str]] = Field(
        default_factory=list,
        description='Dependencies as [caller, dependency] pairs, e.g. [["orders", "payments"]]',
    )
    timestamp: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description='Context, e.g. {"is_deployment": true} right after a deploy'
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "metrics": {
                        "api-gateway": {
                            "rps": 950,
                            "error_rate": 0.01,
                            "latency_ms": 40,
                            "cpu_usage": 35,
                            "memory_usage": 40,
                        },
                        "orders": {
                            "rps": 120,
                            "error_rate": 0.18,
                            "latency_ms": 900,
                            "cpu_usage": 92,
                            "memory_usage": 71,
                        },
                    },
                    "edges": [["api-gateway", "orders"]],
                }
            ]
        }
    }


class ServiceScore(BaseModel):
    name: str
    anomaly_score: float = Field(description="Probability (0-1) that the service is anomalous")
    is_anomaly: bool


class RootCause(BaseModel):
    service: str
    score: float = Field(description="Relative root-cause score; higher is more likely")


class AnalysisResponse(BaseModel):
    model_trained: bool = Field(description="False means scores come from untrained weights")
    warming_up: bool = Field(description="True until enough history exists to flag anomalies")
    threshold: Optional[float] = Field(description="Adaptive threshold used for this snapshot")
    services: List[ServiceScore]
    root_causes: List[RootCause]
    severity: str
    recommendations: List[str]
    timestamp: str


# Routes
@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": __version__,
        "timestamp": datetime.utcnow().isoformat(),
        "model_trained": analyzer_trained,
    }


@app.post("/analyze", response_model=AnalysisResponse, dependencies=[Depends(require_api_key)])
def analyze_system(request: AnalysisRequest):
    """
    Score a snapshot of the whole service graph for anomalies and likely root causes.

    Runs Algorithm 1 (temporal + graph scoring with an adaptive threshold) and, when
    something is anomalous, root cause analysis. Call it once per scrape interval with
    the same services and edges: each graph keeps its own history window, and
    ``warming_up`` stays true until there is enough history to flag anything.
    """
    services = list(request.metrics)
    invalid = [name for name in services if not SERVICE_NAME.fullmatch(name)]
    if invalid:
        raise HTTPException(
            status_code=422,
            detail="service names may only contain letters, digits and . _ : / - "
            "(max 128 characters)",
        )
    known = set(services)
    unknown = sorted({name for edge in request.edges for name in edge} - known)
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"edges reference services without metrics: {unknown}"
        )
    if any(len(edge) != 2 for edge in request.edges):
        raise HTTPException(status_code=422, detail="each edge must be [caller, dependency]")

    index = {name: i for i, name in enumerate(services)}
    edges = sorted({(a, b) for a, b in request.edges})
    edge_index = (
        torch.tensor([[index[a], index[b]] for a, b in edges], dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    x = torch.tensor(
        [[getattr(request.metrics[name], f) for f in FEATURES] for name in services],
        dtype=torch.float32,
    )
    metadata = dict(request.metadata or {})
    if request.timestamp:
        metadata["timestamp"] = request.timestamp.replace(tzinfo=None)

    try:
        with graph_analyzers.lock, torch.no_grad(), api_metrics.analyze_duration.time():
            graph_analyzer = graph_analyzers.get(tuple(services), tuple(edges))
            result = graph_analyzer(x, edge_index, metadata=metadata)
            api_metrics.tracked_graphs.set(len(graph_analyzers._graphs))
    except Exception as e:
        logger.error(f"Error in analysis: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Analysis failed; see server logs")

    scores = result["scores"].tolist()
    flags = result["is_anomaly"].tolist()
    api_metrics.analyze_runs.inc()
    api_metrics.anomalies_detected.inc(sum(flags))
    threshold = result["threshold"]
    warming_up = not math.isfinite(threshold) or len(graph_analyzer.metrics_buffer) < 2
    # Algorithm 2 ranks every service; report only services that are themselves flagged,
    # so a healthy service is never named as the likely root cause
    root_causes = [
        {"service": services[int(node)], "score": float(score)}
        for node, score in result["root_causes"]
        if flags[int(node)]
    ]
    if any(flags) and not root_causes:
        # Algorithm 2 only returns its top 5; fall back to the flagged services by score
        root_causes = sorted(
            (
                {"service": name, "score": score}
                for name, score, flag in zip(services, scores, flags)
                if flag
            ),
            key=lambda rc: rc["score"],
            reverse=True,
        )

    # Severity reflects the most anomalous flagged service; nothing flagged means "low"
    flagged = [score for score, flag in zip(scores, flags) if flag]
    top_cause = root_causes[0]["service"] if root_causes else None
    impact = impact_analyzer.analyze_impact(
        anomaly_scores=np.array(flagged or [0.0]),
        root_cause_probs=np.array([scores[index[top_cause]]] if top_cause else [0.0]),
        metadata={**metadata, **({"component": top_cause} if top_cause else {})},
    )

    if flagged and impact["severity"] in ("high", "critical") and config.alerting.enabled:
        anomalous = [name for name, flag in zip(services, flags) if flag]
        alert = alert_manager.add_alert(
            name=f"Anomaly detected in {', '.join(anomalous)}",
            severity=impact["severity"],
            message=(
                f"Max anomaly score {max(flagged):.2f}; "
                f"likely root cause: {top_cause or 'unknown'}"
            ),
            metadata={
                "services": anomalous,
                "root_causes": root_causes,
                "recommendations": impact["recommendations"],
                "model_trained": analyzer_trained,
            },
            dedupe_key=f"{top_cause or anomalous[0]}-{impact['severity']}",
        )
        if alert:
            api_metrics.alerts_created.labels(impact["severity"]).inc()
            logger.info(f"Alert created: {alert.id} for {anomalous}")

    return {
        "model_trained": analyzer_trained,
        "warming_up": warming_up,
        "threshold": threshold if math.isfinite(threshold) else None,
        "services": [
            {"name": name, "anomaly_score": score, "is_anomaly": flag}
            for name, score, flag in zip(services, scores, flags)
        ],
        "root_causes": root_causes,
        "severity": impact["severity"],
        "recommendations": impact["recommendations"],
        "timestamp": (request.timestamp or datetime.utcnow()).isoformat(),
    }


@app.get("/collect-metrics", dependencies=[Depends(require_api_key)])
async def collect_metrics():
    """
    Collect metrics from all configured data sources.
    """
    try:
        metrics = await data_manager.collect_data()
        return {"status": "success", "data": metrics}
    except Exception as e:
        logger.error(f"Error collecting metrics: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Metric collection failed; see server logs")


# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        api_metrics.websocket_clients.set(len(self.active_connections))

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        api_metrics.websocket_clients.set(len(self.active_connections))

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                # The client went away without a clean close; stop sending to it
                self.disconnect(connection)


manager = ConnectionManager()


@app.websocket("/ws/metrics")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time metrics streaming."""
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive and wait for messages
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.post("/broadcast", dependencies=[Depends(require_api_key)])
async def broadcast_metrics(data: dict):
    """Broadcast metrics to all connected WebSocket clients."""
    await manager.broadcast(data)
    return {"status": "broadcasted"}


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Serve the live monitoring dashboard (service health, incidents, and signal charts)."""
    dashboard = WEB_DIR / "dashboard.html"
    if not dashboard.exists():
        raise HTTPException(status_code=404, detail="dashboard.html not found")
    return FileResponse(dashboard)


@app.get("/performance", response_class=HTMLResponse)
async def get_performance_dashboard():
    """Serve the live per-signal performance charts dashboard."""
    chart_page = WEB_DIR / "performance_dashboard.html"
    if not chart_page.exists():
        raise HTTPException(status_code=404, detail="performance_dashboard.html not found")
    return FileResponse(chart_page)


if __name__ == "__main__":
    uvicorn.run(
        "dos_sentinel.api.app:app",
        host=config.app.host,
        port=config.app.port,
        reload=config.app.debug,
        workers=1 if config.app.debug else config.app.workers,
    )
