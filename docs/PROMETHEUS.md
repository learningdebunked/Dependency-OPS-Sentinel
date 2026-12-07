# Analyzing a real system with Prometheus

DOS can read live per-service metrics from Prometheus and analyze them with `POST /analyze`. This page shows how to connect it to your own Prometheus.

> **Read first:** the bundled model is trained on the **simulator**. Your services' traffic levels and latencies will differ, so expect false alarms until you retrain on your own data. Use this to try DOS on real metrics, not as a production alerting system yet.

## 1. Check the queries

DOS needs five values per service, the same features the model is trained on:

| Feature | Meaning | Default PromQL (`service` label) |
|---|---|---|
| `rps` | requests per second | `sum by (service) (rate(http_requests_total[1m]))` |
| `error_rate` | fraction of 5xx responses, 0–1 | 5xx rate ÷ total rate |
| `latency_ms` | p95 latency in ms | `1000 * histogram_quantile(0.95, …http_request_duration_seconds_bucket…)` |
| `cpu_usage` | CPU in percent, 0–100 | `100 * sum by (service) (rate(container_cpu_usage_seconds_total[1m]))` |
| `memory_usage` | memory in percent of limit, 0–100 | working set ÷ memory limit |

The full default queries are in [`src/dos_sentinel/ingestion/prometheus.py`](../src/dos_sentinel/ingestion/prometheus.py).

Your metric and label names are probably different. Each query must return **one series per service**, carrying the label set in `service_label`. Try them in the Prometheus UI first.

Rules for missing data:

- A missing `error_rate` series is treated as 0 (no 5xx responses).
- A service missing any other feature is left out of the snapshot, with a warning.
- Values outside the API's ranges are clipped. For example, `cpu_usage` above 100% happens on multi-core containers.

## 2. Configure

In `config.yaml`:

```yaml
prometheus_source:
  enabled: true
  url: "http://prometheus:9090"        # or env PROMETHEUS_URL
  service_label: "app"                  # the label that names your services
  queries:                              # override only what differs from the defaults
    rps: 'sum by (app) (rate(http_server_requests_seconds_count[1m]))'
  # Dependencies: list them...
  edges:
    - ["frontend", "checkout"]
    - ["checkout", "payments"]
  # ...and/or derive them from a service mesh (Istio example)
  edges_query: 'sum by (source_workload, destination_workload) (rate(istio_requests_total[5m]))'
  edge_source_label: "source_workload"
  edge_target_label: "destination_workload"
  scrape_interval: 15
```

If your Prometheus needs a token, set `PROMETHEUS_TOKEN`; it's sent as a bearer token and never logged.

## 3. Run

```bash
# Terminal 1: the API (with a trained model in models/, see the training guide)
python -m uvicorn dos_sentinel.api.app:app

# Terminal 2: preview what DOS will send, then start watching
python scripts/watch_prometheus.py --config config.yaml --dry-run --once
python scripts/watch_prometheus.py --config config.yaml
```

Output looks like this:

```
2026-12-07T18:34:35+00:00  12 services  warming up
...
2026-12-07T18:39:02+00:00  12 services  CRITICAL: checkout (0.97); likely root cause: checkout
```

If authentication is on, set `AUTH_API_KEY` for the watcher too. With `prometheus_source.enabled: true`, `GET /collect-metrics` also returns the normalized Prometheus records.

## Using it from Python

```python
from dos_sentinel.ingestion.prometheus import PrometheusIngestor

ingestor = PrometheusIngestor({"url": "http://localhost:9090", "service_label": "app"})
snapshot = await ingestor.fetch_snapshot()   # ready to POST to /analyze
```
