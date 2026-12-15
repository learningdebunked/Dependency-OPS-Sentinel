# Dependency Ops Sentinel (DOS)

[![CI](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/dependency-ops-sentinel.svg)](https://pypi.org/project/dependency-ops-sentinel/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CodeQL](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/codeql.yml/badge.svg)](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/codeql.yml)

**When one microservice breaks, every service that calls it looks broken too. DOS tells you which one actually broke.**

DOS is an open-source root-cause finder for microservices. It reads per-service metrics and your dependency graph, flags what's anomalous with a graph neural network and a temporal model, and uses causal discovery to name the service where the problem started.

![A bad deploy hits payments; DOS flags payments, orders and gateway and names payments as the root cause](docs/images/demo.gif)

*Above: a bad deploy makes `payments` fail. `orders` and `gateway` call it, so they turn red too. DOS names `payments`.*

## ⚡ See it in one command

Requires Docker.

```bash
git clone https://github.com/learningdebunked/Dependency-OPS-Sentinel.git
cd Dependency-OPS-Sentinel
docker compose up demo
```

Open **http://localhost:8000** and watch. A simulated shop of six services runs healthy for about 30 seconds, then a broken version of `payments` is deployed and DOS reports the root cause in the dashboard and in the terminal. The first run builds the image and trains the model on simulated incidents, which takes a few minutes; after that the demo starts in seconds. CI runs this exact command and fails if DOS blames the wrong service.

<details>
<summary>Without Docker</summary>

Requires **Python 3.10+**.

```bash
python3 -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, smaller download
pip install -e .

python scripts/train_analyzer.py                     # ~1 minute, writes models/anomaly_detection.pt
python -m uvicorn dos_sentinel.api.app:app &         # API + dashboard on http://localhost:8000
python -m dos_sentinel.demo                          # break payments; try --service inventory
```
</details>

<details>
<summary>Other ways to run it</summary>

- **Live dashboard with random incidents:** `python scripts/run_dashboard.py 10` (11 simulated services for 10 minutes; this path doesn't use the model).
- **Your own metrics:** send snapshots to `POST /analyze` ([example](docs/MODEL_TRAINING_GUIDE.md#analyze-a-snapshot-through-the-api)), or stream them from Prometheus ([guide](docs/PROMETHEUS.md)).
- **Full stack** (API, Redis, Prometheus, Grafana): `docker compose up` ([Docker guide](docs/DOCKER_DEPLOYMENT_GUIDE.md)).
- **Kubernetes:** the [Helm chart](docs/KUBERNETES.md).
- **From PyPI:** `pip install dependency-ops-sentinel`.
</details>

> **Status: alpha / research prototype.** Detection and root-cause analysis run end to end and are trained and tested on simulated incidents only; they haven't been evaluated on real systems yet. Some connectors are still stubs. See [Project status](#-project-status) for exactly what works today, and the [open issues](https://github.com/learningdebunked/Dependency-OPS-Sentinel/issues) for what's next.

**How good is it?** [RootBench](docs/ROOTBENCH.md), our open benchmark, breaks services in ten scenarios (bad deploys, configuration changes, scale-downs, slow links) and scores DOS against simple baselines. Today's results, including where DOS falls short, are on that page; run them yourself with `python -m dos_sentinel.bench run`.

If DOS is useful to you, a ⭐ helps other people find it.

---

## 🧭 How it works

```mermaid
flowchart LR
    A["Service metrics<br/>CPU, memory, latency, errors"] --> B["Temporal model<br/>BiLSTM + attention"]
    A --> C["Graph model<br/>GATv2 over the dependency graph"]
    B --> D["Combined anomaly score<br/>α·temporal + (1−α)·graph"]
    C --> D
    D --> E["Adaptive threshold<br/>median + λ·MAD, context-aware"]
    E -->|anomaly| F["Root cause analysis<br/>PC causal discovery + graph propagation"]
    F --> G["Impact and severity"]
    G --> H["Alerts<br/>dedup + suppression"]
    G -.->|opt-in| I["Guarded remediation<br/>verify + rollback"]
```

1. **Detect.** Each service's metrics are scored by a bidirectional LSTM with attention, which looks for temporal patterns, and by a graph attention network over the service dependency graph, which looks for how anomalies spread. The two scores are blended.
2. **Threshold.** The cut-off adapts to the data. It uses the median plus a multiple of the median absolute deviation, adjusted for time of day, weekends and recent deployments, to cut false alarms.
3. **Explain.** When something is anomalous, the PC causal-discovery algorithm, constrained by the known dependency graph, ranks the likely root causes.
4. **Act.** Alerts are deduplicated and suppressed according to rules. Remediation actions, if you register any, run with precondition checks, verification and automatic rollback.

Each step corresponds to an algorithm in the [research paper](paper/paper.tex). [System Overview](docs/SYSTEM_OVERVIEW.md) goes deeper.

---

## 📋 Project status

| Component | Status | Notes |
|-----------|--------|-------|
| Graph + temporal anomaly detection (`core/analyzer.py`) | ✅ Trainable | GATv2/specialized GAT + BiLSTM with attention. `python scripts/train_analyzer.py` trains it on simulated incidents in ~1 minute (held-out AUROC 0.99 on simulated data). No pretrained weights ship, and it hasn't been evaluated on real incidents yet. See the [training guide](docs/MODEL_TRAINING_GUIDE.md#-training-the-core-analyzer-used-by-the-api) |
| Adaptive thresholding | ✅ Implemented | MAD-based, time-of-day/deployment aware |
| Root cause analysis | ✅ Implemented | PC algorithm + graph propagation; advanced RCA (Granger causality, interventions) needs the `viz` extra |
| Alert manager | 🟡 Partial | Alerts and acknowledgement work; deduplication is broken ([#32](https://github.com/learningdebunked/Dependency-OPS-Sentinel/issues/32)) |
| Notifications | 🟡 Partial | Email works; Slack and PagerDuty are stubs |
| Guarded remediation | 🟡 Opt-in | Framework works; no actions ship by default ([why](#-security)) |
| Live dashboard + WebSocket API | ✅ Implemented | Driven by simulated data |
| Microservice simulator | ✅ Implemented | Traffic patterns and failure modes for training; failures don't yet spread between services ([#43](https://github.com/learningdebunked/Dependency-OPS-Sentinel/issues/43)) |
| One-command demo (`dos_sentinel.demo`) | ✅ Implemented | Six-service shop where failures spread to callers; checked in CI |
| `POST /analyze` endpoint | ✅ Implemented | Scores a snapshot of your service graph: per-service anomaly probabilities and root causes by name. See the [example](docs/MODEL_TRAINING_GUIDE.md#analyze-a-snapshot-through-the-api) |
| Prometheus metric ingestion | ✅ Implemented | Reads per-service metrics with configurable PromQL and streams them to `/analyze`. See [docs/PROMETHEUS.md](docs/PROMETHEUS.md) |
| Kubernetes deployment (Helm chart) | ✅ Implemented | Hardened, auth-on-by-default chart, tested in a kind cluster in CI. See [docs/KUBERNETES.md](docs/KUBERNETES.md) |
| Kubernetes / cloud metric ingestion | 🔴 Stub | Connectors return mock data |
| Prometheus `/metrics` endpoint | ✅ Implemented | Request, analyzer, alert and WebSocket metrics; scraped by the docker-compose Prometheus. See the [Docker guide](docs/DOCKER_DEPLOYMENT_GUIDE.md#-monitoring--metrics) |
| Training stack (`modeling/`) | 🧪 Experimental | LSTM autoencoder, TCN, Transformer, multi-GPU training |

Want to help close a gap? These make great first contributions. See [Contributing](#-contributing).

---

## 📦 Installation options

```bash
pip install -e .                # core: API, dashboard, detection engine
pip install -e ".[viz]"         # + figures and advanced RCA (matplotlib, plotly, statsmodels)
pip install -e ".[modeling]"    # + experimental training stack (tensorboard, mlflow)
pip install -e ".[dev]"         # + tests and linters
```

The package is `dependency-ops-sentinel` and is imported as `dos_sentinel`. Details are in [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

Configuration comes from `config.yaml` (copy [`config.example.yaml`](config.example.yaml)) and environment variables (see [`.env.example`](.env.example)); environment variables win. Without a config file, built-in defaults are used.

---

## 🔒 Security

The defaults are meant for running locally:

- The server binds to `127.0.0.1` and accepts browser requests only from `localhost:8000`.
- **API keys are off by default.** To require one on write endpoints (`POST /analyze`, `POST /broadcast`, `GET /collect-metrics`):
  ```bash
  export AUTH_ENABLED=true
  export AUTH_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
  ```
  Clients send it as an `X-API-Key` header; the bundled simulations pick up `AUTH_API_KEY` automatically.
- With `APP_ENV=production` the server **refuses to start** unless auth is enabled with a key, `AUTH_SECRET_KEY` is changed, debug is off and CORS is not `*`.
- **Automated remediation is off.** No remediation actions are registered by default. If you register your own and set `FEATURE_AUTO_REMEDIATION=true`, they will run automatically on detected anomalies, so review them carefully first.

Found a vulnerability? Please report it privately; see [SECURITY.md](SECURITY.md).

---

## 📚 Documentation

| Guide | What's in it |
|-------|--------------|
| [Live Dashboard](docs/DASHBOARD.md) | Running the dashboard, what it shows, troubleshooting |
| [Quick Start Guide](docs/QUICKSTART_GUIDE.md) | End-to-end walkthrough with mock data and the e-commerce case study |
| [System Overview](docs/SYSTEM_OVERVIEW.md) | Architecture, simulation environment, ML techniques |
| [Model Training](docs/MODEL_TRAINING_GUIDE.md) | Training and running the ML models |
| [Docker Deployment](docs/DOCKER_DEPLOYMENT_GUIDE.md) | Full stack with Redis, Prometheus and Grafana |
| [All docs →](docs/README.md) | Documentation index |

---

## 🔬 Research

DOS accompanies the paper *"Dependency-OPS-Sentinel: An Intelligent Graph Neural Network-Based Anomaly Detection and Automated Remediation System for Cloud-Native Microservices"*. The LaTeX source is in [`paper/`](paper/), and the figures can be regenerated with `python paper/generate_figures.py` (needs the `viz` extra).

If you use DOS in your research, please cite it. GitHub's **"Cite this repository"** button (from [CITATION.cff](CITATION.cff)) gives you BibTeX and APA.

---

## 🤝 Contributing

Contributions of all sizes are welcome: bug reports, docs, tests, and especially the 🔴 items in [Project status](#-project-status).

1. Read the [contributing guide](CONTRIBUTING.md) for setup and checks.
2. Pick an issue labelled [`good first issue`](https://github.com/learningdebunked/Dependency-OPS-Sentinel/labels/good%20first%20issue), or open one to discuss your idea.
3. Open a pull request. CI runs the tests on Python 3.10–3.13, Linux, macOS and Windows.

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md). Notable changes are listed in the [Changelog](CHANGELOG.md).

### Contributors

- **Kapil Kumar Reddy Poreddy** ([@learningdebunked](https://github.com/learningdebunked)): creator and maintainer
- **Ajit Sahu** : Maintainer
- **Jyotheeswara Gottam ** : ([@gjreddy](https://github.com/gjreddy/)): Maintainer


---

## 📄 License

[MIT](LICENSE) © 2025 Kapil Kumar Reddy Poreddy
