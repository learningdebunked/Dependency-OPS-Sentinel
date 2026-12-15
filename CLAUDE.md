# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Dependency Ops Sentinel (DOS) — a dependency monitoring and incident-response system combining graph neural networks, temporal models, and causal inference for anomaly detection, root cause analysis, and automated remediation across distributed services. Python 3.10+, packaged as `dependency-ops-sentinel` (import name `dos_sentinel`) using a `src/` layout.

## Environment Setup

The package uses a `src/` layout, so it **must be installed in editable mode** before `import dos_sentinel` resolves or the API/scripts can run:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
```

`pyproject.toml` is the single source of dependencies (there are no requirements files). Extras: `viz` (matplotlib/seaborn/plotly/statsmodels for figures and `core/rca/`), `modeling` (the experimental `src/dos_sentinel/modeling` training stack — torch vision/audio, mlflow, tensorboard), `dev` (test/lint), `docs`, and `all`. The version lives in `src/dos_sentinel/__init__.py`.

## Common Commands

```bash
# Run the API server (serves dashboard at / and exposes /ws/metrics)
python -m uvicorn dos_sentinel.api.app:app --reload

# Drive the live dashboard with mock metrics (API server must already be running)
python simulations/monitor_simulation.py --duration 10

# Tests — pytest config in pyproject.toml already adds -v and coverage (--cov=dos_sentinel)
pytest                                   # full suite
pytest tests/test_analyzer.py            # single file
pytest tests/test_analyzer.py::TestX::test_y   # single test

# Lint / format (line length 100, isort black profile) — same hooks CI runs
pre-commit run --all-files
mypy src          # not enforced yet

# Benchmarks are skipped by default (--benchmark-skip in addopts)
pytest tests/benchmark --benchmark-only

# One-command demo: break payments, check DOS names it (builds a demo image with a trained model)
docker compose up demo                    # or: python -m dos_sentinel.demo against a running API

# RootBench: score DOS and baselines on fault scenarios (needs models/anomaly_detection.pt)
python -m dos_sentinel.bench run          # see docs/ROOTBENCH.md

# Docker stack (app + redis + prometheus + grafana)
docker compose up
```

`scripts/run_dashboard.py` and `scripts/start_dashboard.sh` launch the API server **and** `simulations/web_simulation.py` together — note these use the richer `web_simulation.py`, not the lighter standalone `simulations/monitor_simulation.py`.

## Architecture

There are **two largely independent data paths**; do not conflate them.

### 1. Live dashboard / demo path (no ML)
`simulations/monitor_simulation.py` (or `simulations/web_simulation.py`) generates synthetic per-service metrics and `POST`s them to the API's `/broadcast` endpoint. `app.py`'s `ConnectionManager` fans them out over the `/ws/metrics` WebSocket to the browser dashboard. This path is pure simulation — it never touches the ML models. Health classification (healthy/degraded/critical) is done client-side in JavaScript by simple metric thresholds.

The dashboard pages live in `src/dos_sentinel/web/` (package data): `GET /` serves `src/dos_sentinel/web/dashboard.html` and `GET /performance` serves `src/dos_sentinel/web/performance_dashboard.html` (see [src/dos_sentinel/api/app.py](src/dos_sentinel/api/app.py)). Both connect to `/ws/metrics` on the host they were loaded from, falling back to `localhost:8000` when opened as files.

### 2. ML analysis path
The core engine lives in a single module, [src/dos_sentinel/core/analyzer.py](src/dos_sentinel/core/analyzer.py), which bundles four cooperating pieces that map to numbered algorithms from the research paper (`paper/paper.tex`):

- **`DependencyGraphAnalyzer`** (Algorithm 1) — the orchestrator, an `nn.Module`. Maintains a sliding `metrics_buffer`, computes a temporal score and a graph score, and blends them as `alpha * temporal + (1 - alpha) * graph` (default `alpha=0.7`). Uses either standard `GATv2Conv` or `SpecializedGATv2` depending on `use_specialized_gat`.
- **`TemporalAnalyzer`** — bidirectional LSTM + multi-head self-attention producing the temporal score.
- **`PCAlgorithm`** (Algorithm 2 support) — lives in `core/causal/pc_algorithm.py` (re-exported from `analyzer.py`; one implementation). PC-stable skeleton with Fisher-z tests and stored `sepsets`, v-structures, Meek R1–R3; returns a CPDAG as a `DiGraph` (undirected edges appear in both directions). Depth capped by `max_cond_size`. `_build_causal_graph` then removes edges contradicting the known dependencies; root cause ranking (`_identify_root_causes(..., candidates=is_anomaly)`) only ranks anomalous services.
- **`RemediationManager`** (Algorithm 3) — guarded remediation with precondition checks, verify-with-timeout, and rollback/snapshot restore.

`SpecializedGATv2` ([src/dos_sentinel/core/graph_models.py](src/dos_sentinel/core/graph_models.py)) uses four parallel attention heads specialized for performance / error-propagation / resource-contention / traffic dependency types. `ImpactAnalyzer` (also in `analyzer.py`) maps anomaly scores to severity tiers and generates remediation recommendations.

**Training:** `scripts/train_analyzer.py` / `dos_sentinel.core.training` train `DependencyGraphAnalyzer` on `MicroserviceSimulator` incidents and write `models/anomaly_detection.pt` (gitignored; no weights ship). The app loads it at startup if present (`_load_analyzer`, `/health` → `model_trained`); otherwise it runs untrained and logs a warning. `score_windows()` is the batched scoring path shared by `forward()` and training; inputs are normalized with `feature_mean`/`feature_std` buffers saved in the checkpoint. Metrics are on simulated data only. `POST /analyze` takes a whole-system snapshot (`metrics` keyed by service with the `FEATURES` fields, plus `edges`) and runs `forward()`. `GraphAnalyzers` in `app.py` keeps one stateful analyzer per distinct (services, edges) graph (LRU, `max_tracked_graphs`), copied from the loaded weights, behind a lock; the endpoint is a sync `def` so FastAPI runs it in a threadpool.

### Supporting subsystems
- **RootBench** ([src/dos_sentinel/bench/](src/dos_sentinel/bench/)) — benchmark: YAML scenarios (`bench/scenarios/`, shared `topologies/` via `extends`), a propagating simulator (`engine.py`: capacity/queueing, retries, timeouts, link faults, change events), adapters (`DOSAdapter`, `HTTPAdapter`, baselines), scoring and an RCAEval replay loader. Independent of `core/simulation.py`, which only feeds training.
- **Config** ([src/dos_sentinel/config.py](src/dos_sentinel/config.py)) — Pydantic models loaded from `config.yaml` then **overridden by environment variables** (env always wins; see `_override_with_env_vars`, e.g. `APP_PORT`, `K8S_ENABLED`, `CLOUD_PROVIDER`). Access via the cached `get_config()` singleton; `reload_config()` rebuilds it. The analyzer's shape (`num_nodes`, `input_dim`, `hidden_dim`, `window_size`) comes from `config.ml_models.analyzer`.
- **Ingestion** ([src/dos_sentinel/ingestion/](src/dos_sentinel/ingestion/)) — `DataIngestor` ABC coordinated by `DataIngestionManager`. `PrometheusIngestor` (`ingestion/prometheus.py`) is real: one instant PromQL query per model feature grouped by `service_label`, `fetch_snapshot()` returns the `/analyze` request format; configured via `prometheus_source` (off by default) and driven by `scripts/watch_prometheus.py`. Its `FEATURES` list duplicates `core.training.FEATURES` to avoid importing torch (a test keeps them equal). `KubernetesIngestor` / cloud-metrics still return **mock data**.
- **Alerting** ([src/dos_sentinel/core/alerting/](src/dos_sentinel/core/alerting/)) — `AlertManager` with fingerprint-based dedup and time-window suppression, plus `EmailNotifier`/`SlackNotifier`/`PagerDutyNotifier` (only email is fully implemented). Notifiers are registered in `app.py` from `SMTP_*` env vars at startup.
- **Modeling** ([src/dos_sentinel/modeling/](src/dos_sentinel/modeling/)) — a **separate, experimental** training stack (LSTM autoencoder, TCN, transformer) with its own `ModelTrainer` (TensorBoard logging, Adam/MSE), distributed DDP support, and dataset utilities. Independent of the live `core/analyzer.py` inference path. See `examples/modeling/train_example.py`.

## Metrics

`src/dos_sentinel/api/metrics.py` defines `APIMetrics` (own `CollectorRegistry`, prefix `monitoring.metrics_prefix`) and `MetricsMiddleware` (labels by route *template*, unmatched paths → `unmatched`). `GET /metrics` is public and registered only when `monitoring.prometheus.enabled` (default true). Update `api_metrics` counters when adding analysis or alert paths.

## CI

`.github/workflows/ci.yml` runs pre-commit, pytest on Python 3.10–3.13 (plus macOS/Windows on 3.12) with CPU-only torch, and builds the wheel then starts the API from it. `codeql.yml` runs security analysis. flake8 only enforces `E9,F63,F7,F82` for now (see `.pre-commit-config.yaml`).

## Conventions

- Line length **100** across black, isort (black profile), and the codebase generally.
- The model-facing code mixes `torch`/`torch_geometric` tensors with `numpy`/`networkx` for causal graph work — root cause analysis converts the metrics buffer to numpy and the edge index to an adjacency matrix.
- Security defaults: auth is off by default but `require_api_key` (an `X-API-Key` dependency in `app.py`) guards `POST /analyze`, `POST /broadcast` and `GET /collect-metrics` when `AUTH_ENABLED=true`. `Config.security_problems()` lists unsafe settings and the app refuses to start with any of them when `APP_ENV=production`. CORS origins come from `app.cors_origins`. New write endpoints must add `dependencies=[Depends(require_api_key)]`.
- `DependencyGraphAnalyzer` never remediates unless constructed with `auto_remediate=True` **and** a non-empty `remediation_actions` list (wired to `features.enable_auto_remediation`). Do not add default actions that execute commands.
- Mock/stub seams are deliberate (ingestion fetchers, `RemediationManager._save_state`); when extending, replace the stub rather than wrapping it.

## Repository layout

- `deploy/helm/dependency-ops-sentinel/` — Helm chart; `.github/workflows/helm.yml` lints it, validates with kubeconform and installs it in kind (built image, `helm test`, auth check). Its templates are excluded from pre-commit's `check-yaml`.

- `src/dos_sentinel/web/` — dashboard HTML served by the API (shipped as package data)
- `scripts/` — launchers (`run_dashboard.py`, `start_dashboard.sh`) and `generate_visualizations.py` (writes to `docs/images/`)
- `paper/` — `paper.tex`, `generate_figures.py` and its output in `paper/figures/`
- `docs/` — documentation; `docs/README.md` is the index, images in `docs/images/`
