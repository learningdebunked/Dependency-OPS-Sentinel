# Deploying to Kubernetes with Helm

The Helm chart in [`deploy/helm/dependency-ops-sentinel`](../deploy/helm/dependency-ops-sentinel) deploys the DOS API (dashboard, `/analyze`, `/metrics`) with production-safe defaults. CI lints it, validates it against Kubernetes schemas, and installs it in a kind cluster on every pull request.

## Install

```bash
git clone https://github.com/learningdebunked/Dependency-OPS-Sentinel.git
helm install dos Dependency-OPS-Sentinel/deploy/helm/dependency-ops-sentinel \
  --namespace dos --create-namespace

kubectl -n dos port-forward svc/dos-dependency-ops-sentinel 8000:8000
# dashboard: http://localhost:8000/   API docs: http://localhost:8000/docs
```

The image is `ghcr.io/learningdebunked/dependency-ops-sentinel`, tagged with the chart's `appVersion` by default.

## What you get by default

- **API keys on.** The chart generates an API key and a secret key into a Secret, and keeps them on upgrade. Read the key with:
  ```bash
  kubectl -n dos get secret dos-dependency-ops-sentinel-auth -o jsonpath='{.data.api-key}' | base64 -d
  ```
  Bring your own with `auth.existingSecret` (keys `api-key` and `secret-key`), or set `auth.apiKey`.
- **`APP_ENV=production`.** The API refuses to start with unsafe settings. If you turn `auth.enabled` off, also set `environment: development`.
- **Hardened pod.** Non-root (UID 10001), read-only root filesystem, all capabilities dropped, `RuntimeDefault` seccomp, no service-account token.
- **Probes and metrics.** Startup, liveness and readiness probes on `/health`. Prometheus annotations for `/metrics`; set `metrics.serviceMonitor.enabled=true` if you use the Prometheus Operator.

## Common settings

| Value | Default | Purpose |
|---|---|---|
| `image.tag` | chart `appVersion` | Image version |
| `auth.enabled` / `auth.existingSecret` | `true` / `""` | API-key protection |
| `corsOrigins` | `[http://localhost:8000]` | Browser origins allowed to call the API |
| `config` | `{}` | Any `config.yaml` setting, merged over the chart's defaults |
| `model.existingClaim` | `""` | PVC holding `anomaly_detection.pt` (mounted at `/app/models`) |
| `ingress.*` | disabled | Expose the API through an Ingress |
| `metrics.serviceMonitor.enabled` | `false` | Create a ServiceMonitor |
| `resources` | 250m CPU / 1–2 Gi | PyTorch needs about 1 Gi |

The full list, with comments, is in [`values.yaml`](../deploy/helm/dependency-ops-sentinel/values.yaml).

### Analyze your cluster's metrics

Point DOS at your Prometheus through `config` (see [PROMETHEUS.md](PROMETHEUS.md) for the queries), then run `scripts/watch_prometheus.py` against the service:

```yaml
config:
  prometheus_source:
    enabled: true
    url: http://prometheus-server.monitoring:9090
    service_label: app
```

### Use a trained model

Without a model the API runs untrained (`"model_trained": false` in `/health`). To use one:

1. Train it with `python scripts/train_analyzer.py`.
2. Copy `models/anomaly_detection.pt` into a PersistentVolumeClaim.
3. Install with `--set model.existingClaim=<claim>`.

## Limitations

- **Keep one replica.** `POST /analyze` keeps each graph's history in memory, so with more than one replica, requests for the same graph must reach the same pod.
- **The image is large** (~2 GB, mostly PyTorch). Expect a slow first start on new nodes; the startup probe allows up to 5 minutes.
