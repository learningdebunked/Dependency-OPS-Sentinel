# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the version is `0.x`, minor releases may include breaking changes; they are always listed below.

## [Unreleased]

### Added
- One-command demo: `docker compose up demo` builds a demo image with a model trained on simulated incidents, runs a six-service shop where failures spread to callers, breaks `payments` and reports whether DOS names it as the root cause, in the terminal and on the dashboard. Without Docker: `python -m dos_sentinel.demo`. CI runs the command and fails if the root cause is wrong.
- README: new top section with a demo GIF and the one-command quick start.
- Helm chart (`deploy/helm/dependency-ops-sentinel`): API keys generated into a Secret and kept on upgrade, `APP_ENV=production`, non-root read-only pod, probes, Prometheus annotations or ServiceMonitor, optional Ingress and model volume. CI lints it, validates it with kubeconform and installs it in kind (#20).
- Prometheus metrics at `GET /metrics` (on by default, `monitoring.prometheus.enabled`): HTTP requests and latency by route template, analyzer runs, duration and anomalies, alerts by severity, model-loaded and tracked-graph gauges, WebSocket clients (#19).
- Prometheus ingestion: `PrometheusIngestor` reads per-service metrics (configurable PromQL, service label, static or service-mesh edges, bearer token) into the `/analyze` snapshot format, and `scripts/watch_prometheus.py` streams them to the API. Configure it in the new `prometheus_source` section or with `PROMETHEUS_URL`/`PROMETHEUS_TOKEN` (#18).
- `POST /analyze` now runs the analyzer on a snapshot of the whole service graph (`metrics` per service plus `edges`) and returns per-service anomaly probabilities, root causes by service name, severity and recommendations. Each distinct graph keeps its own history window (#17).
- Training for `DependencyGraphAnalyzer`: `scripts/train_analyzer.py` and `dos_sentinel.core.training` generate labelled data from the simulator, train with class-weighted BCE, evaluate on an unseen simulated system (precision, recall, F1, AUROC) and save a checkpoint. The API loads it from `ml_models.anomaly_detection.model_path`, and `/health` reports `model_trained` (#16).

### Changed
- **Breaking:** removed config settings nothing read: `database`, `cache`, `rate_limiting`, `auth.secret_key`/`algorithm`/`access_token_expire_minutes`, three unused feature flags, `alerting.default_notification_channels`, `ml_models.anomaly_detection.threshold`/`retrain_interval`, `ml_models.root_cause_analysis`, the `metrics`/`scan_interval` keys of `kubernetes` and `cloud_metrics`, `monitoring.health_check_interval`, `openapi.version` and `ml_models.analyzer.input_dim` (the API always uses `len(FEATURES)`). Old config files still load; the removed keys are ignored. Production startup no longer requires `AUTH_SECRET_KEY`, the Helm chart no longer generates a `secret-key` (chart 0.2.0), and the unused Redis service is gone from `docker-compose.yml`. `.env.example` and `config.example.yaml` list only what is read. Also removed the unused `core/anomaly_detector.py` and a standalone `TemporalAnalyzer` in `api/app.py` (#45).
- `simulations/demo_simulation.py`, `simulations/ecommerce_case_study.py`, `scripts/generate_visualizations.py` and `examples/hello_world/hello_dos.py` now say at the top and when run that their output is random or rule-based, not DOS model output; the docs that show their numbers say the same (#47).
- The Dockerfile has `demo` and `app` stages; `app` (no model weights) is still the default target. `models/` is excluded from the build context.
- Removed the obsolete `version` key from `docker-compose.yml`.
- The Docker image runs as an unprivileged user (UID 10001) instead of root.
- `monitoring.prometheus.port` was removed (it was never used); metrics are served on the API port.
- **Breaking:** `POST /analyze` takes a system snapshot instead of `{component_id, metrics}`, and its response format changed accordingly (#17).
- The adaptive threshold now tracks the distribution of all services' scores instead of the per-step maximum, which drove it to ~1 whenever any service had an incident. Services are flagged above both the adaptive threshold and `min_anomaly_score` (default 0.5 in the API).
- PC causal discovery caps conditioning sets at 3 variables; unbounded search took ~20 s per call on a 20-service graph.
- Requires pydantic 2.
- The temporal model now scores each service's history window instead of only the latest snapshot, and the analyzer normalizes inputs with statistics stored in its checkpoint. Combined scores are probabilities in [0, 1].

### Fixed
- Advanced RCA results (#35): the impact graph read `self.causal_graph`, which was never set, so it had no edges, every confidence score was 0 and supporting metrics were empty; it now holds each root cause's edges in the causal graph. A `topology` replaced the learned causal graph instead of being combined with it. Temporal correlation was looked up in the causal graph's node order instead of the metrics' column order, and candidates missing from the graph were dropped with an error. The Granger cache was keyed by data length and the community cache by node name, so different data or graphs got stale results. Granger causality now counts toward the score (`granger_score`), community evidence uses the detected communities, and Louvain is seeded. Importing the module no longer ignores `RuntimeWarning` for the whole process, and the Granger progress bar is off unless `AdvancedRCA(progress=True)`. CI now installs the `viz` extra so these tests run.
- Causal effect estimates in advanced RCA (#36): `AdvancedRCACausal`'s propensity-score and matching estimators used every column except the outcome as covariates, so the treatment was among them and the estimates were meaningless (matching found no controls and returned 0). `estimate_intervention_effects` now adjusts for the treatment's parents in the causal graph (returned as `covariates`), direct calls adjust for every column except the treatment and outcome, matching searches only control units, and the propensity estimate is the weighted difference between the above- and below-median groups. The propensity and regression estimators, and `AdvancedRCA`'s own effect estimates, never returned a result: `params[1]` raises on pandas 3 and `conf_int().iloc` fails on numpy input. `estimate_heterogeneous_effects` added no interaction terms (the modifier columns were gone after one-hot encoding); it now returns one per numeric modifier and per categorical level (`"<modifier>_<level>"`). Bootstrap intervals are reproducible (`random_state`), and `estimate_counterfactual` takes `covariates`. CI now installs the `viz` extra so these tests run.
- `MicroserviceSimulator` is reproducible from its seed (#39): the hourly traffic pattern used the global `np.random`, so `generate_dataset(seed=...)` gave different data on every run, and dependency lists were de-duplicated through a `set`, so their order changed with `PYTHONHASHSEED`. Injected failures and memory-leak growth now use simulated time (the last `generate_metrics` timestamp; `inject_failure` takes an optional `start`) instead of the wall clock, and an injected failure only shows up once its start time is reached. `dependency_graph` is now built from the services' `dependencies` instead of a separate Barabási–Albert graph on integer nodes. Services 4–10 can now depend on `db`/`cache` like the rest (the check assumed 10 core services; there are 4), `MEMORY_LEAK` can happen without injection, and `NETWORK_PARTITION` raises error rate and latency. Simulated data, and so a model trained on it, differs from before.
- Pin `torch<2.16`: PyTorch 2.16 removed `torch.jit.script`, which `torch-geometric` 2.8.1 calls at import, so installs picked up 2.16 and DOS failed to start.
- PC causal discovery (#21): `core.causal.PCAlgorithm.fit()` called methods that didn't exist, so it always raised (breaking `analyze_root_causes()` and advanced RCA's `estimate_dag()`). The analyzer's own copy never actually oriented an edge, so its causal graph was fully bidirected. There is now one PC-stable implementation with separating sets, v-structure orientation and Meek rules R1–R3, used by both. Root cause ranking in `DependencyGraphAnalyzer` now only ranks anomalous services, as Algorithm 2 specifies.
- WebSocket clients that disconnected without a clean close were never removed, so every broadcast kept trying to send to them.
- The docker-compose Prometheus config scraped an Alertmanager, Redis exporter and node exporter that aren't part of the stack, and a missing rules file.
- `DependencyGraphAnalyzer.forward()` crashed from its second call onward: the adaptive threshold was called with an unsupported argument and its result dict was compared to a tensor, root cause scoring called `.numpy()` on a tensor that required grad, and the PC algorithm treated time samples as variables (producing root causes for services that don't exist). Tests now run the full pipeline without mocks.
- `metadata={"is_deployment": True}` now relaxes the anomaly threshold after deployments, as the paper describes.
- Docker image moved back to Python 3.12: the container did not start on the Python 3.15 base image introduced in #11.

## [0.2.0] - 2026-12-06

First public release as an open-source project.

### Added
- MIT `LICENSE` file and `CITATION.cff` (#4).
- API-key authentication (`AUTH_ENABLED`, `AUTH_API_KEY`, `X-API-Key` header) for `POST /analyze`, `POST /broadcast` and `GET /collect-metrics` (#8).
- Configurable CORS origins (`app.cors_origins` / `APP_CORS_ORIGINS`) (#8).
- Production safety check: with `APP_ENV=production` the server refuses to start with unsafe settings (#8).
- Optional dependency groups: `viz`, `modeling`, `dev`, `docs`, `all` (#7).
- Documentation index (`docs/README.md`) and a single dashboard guide (`docs/DASHBOARD.md`) (#6).
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and pull request templates (#9).
- GitHub Actions CI (pre-commit, tests on Python 3.10–3.13 and macOS/Windows, package build), CodeQL, Dependabot and pre-commit hooks (#10).
- Release workflow: tagging `vX.Y.Z` publishes to PyPI, creates a GitHub release and pushes a Docker image to GHCR.
- `.dockerignore`, so local `.env`/`config.yaml` files and the `.git` directory are no longer copied into Docker images.

### Changed
- README rewritten: clearer pitch, one-command quick start, architecture diagram and an honest project status table (#12).
- **Breaking:** Python 3.10 or newer is required (3.9 is end-of-life).
- Code formatted with black and isort across the repository.
- Docker image uses Python 3.12 and CPU-only PyTorch.
- **Breaking:** the package is now published as `dependency-ops-sentinel` and imported as `dos_sentinel` (was `dos`). Update imports and run the server with `uvicorn dos_sentinel.api.app:app` (#7).
- **Breaking:** automated remediation is opt-in. `DependencyGraphAnalyzer` only remediates when created with `auto_remediate=True` and explicit `remediation_actions`; the built-in `systemctl restart` action was removed and is available as `example_systemd_restart_action()` (#8).
- `pyproject.toml` is the single source of dependencies; `setup.py` and `requirements*.txt` were removed. Unused core dependencies (kafka-python, redis, kubernetes, prometheus-client, pytorch-lightning) were dropped (#7).
- The server binds to `127.0.0.1` by default; `docker-compose.yml` publishes ports on localhost only (#8).
- Dashboard pages moved into the package (`src/dos_sentinel/web/`) so they work from a regular install (#7).
- Repository reorganized into `scripts/`, `paper/`, `docs/images/` and `simulations/` (#6).

### Fixed
- `scripts/run_dashboard.py` and `scripts/start_dashboard.sh` crashed on startup: `web_simulation.py` called a non-existent `check_incident_status()` and read missing incident fields. The launcher could also hang once the server's unread output pipe filled up (#12).
- `dos_sentinel.modeling` could not be imported (syntax errors, missing imports and package files).
- The microservice simulator crashed whenever a spontaneous incident started.
- `core.rca.advanced_rca` referenced `StandardScaler` and `RandomForestRegressor` without importing them.
- Stale tests that targeted removed or renamed APIs were rewritten.
- `pip install .` did not install any dependencies (#7).
- The full configuration, including the secret key, was written to the startup log (#8).
- API error responses exposed internal exception messages (#8).
- `docker-compose.yml` used environment variable names the app ignored (#8).
- `scripts/generate_visualizations.py` crashed on current pandas (#6).
- `config.yaml` was committed despite being listed in `.gitignore` (#5).
- Deprecated `datetime.utcnow()` usage in `monitor_simulation.py` (#3).

### Removed
- Stray, empty and generated files from the repository root; internal fix notes from `docs/` (#5, #6).

## 0.1.0 (untagged)

The research prototype accompanying the paper, as it stood before this changelog was started. It was never tagged or published.

### Added
- Dependency graph analyzer combining GATv2 graph attention with a bidirectional LSTM temporal model.
- Root cause analysis with the PC causal discovery algorithm and graph propagation.
- Guarded remediation manager with verification and rollback.
- Alert manager with deduplication and suppression; email notifier.
- FastAPI server with a live WebSocket dashboard driven by microservice simulations.
- Experimental training stack (LSTM autoencoder, TCN, Transformer).
- E-commerce case study and publication figures.

[Unreleased]: https://github.com/learningdebunked/Dependency-OPS-Sentinel/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/learningdebunked/Dependency-OPS-Sentinel/releases/tag/v0.2.0
