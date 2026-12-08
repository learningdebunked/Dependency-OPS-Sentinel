# Dependency Ops Sentinel (DOS)

[![CI](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/ci.yml)
[![CodeQL](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/codeql.yml/badge.svg)](https://github.com/learningdebunked/Dependency-OPS-Sentinel/actions/workflows/codeql.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Find out which service broke and why, before your users do.**

DOS watches a microservice system as a *dependency graph*. It combines graph neural networks, which see how services affect each other, with temporal models, which see how each metric changes over time. It uses them to detect anomalies, trace them back to a likely root cause, and optionally trigger guarded remediation.

![Live dashboard](docs/images/dashboard.png)

> **Status: alpha / research prototype.** The detection and causal-analysis pipeline runs end to end and can be trained on simulated incidents, but it hasn't been evaluated on real systems, live data connectors are still stubs, and the dashboard runs on simulated data. See [Project status](#-project-status) for exactly what works today.

---

## ⚡ Quick start

Requires **Python 3.10+**.

```bash
git clone https://github.com/learningdebunked/Dependency-OPS-Sentinel.git
cd Dependency-OPS-Sentinel
python3 -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate

# Optional: CPU-only PyTorch is a much smaller download
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e .
python scripts/run_dashboard.py 10    # API + simulated system for 10 minutes
```

Then open **http://localhost:8000**. You'll see 11 simulated microservices with live CPU, memory, latency and error rates, with incidents injected at random.

<details>
<summary>Prefer two terminals, or Docker?</summary>

```bash
# Terminal 1: API server (serves the dashboard)
python -m uvicorn dos_sentinel.api.app:app --reload

# Terminal 2: feed it simulated metrics
python simulations/monitor_simulation.py --duration 10
```

Or run the full stack (API, Redis, Prometheus, Grafana) with `docker-compose up` (see the [Docker guide](docs/DOCKER_DEPLOYMENT_GUIDE.md)), or deploy to Kubernetes with the [Helm chart](docs/KUBERNETES.md).
</details>

Next steps: the [dashboard guide](docs/DASHBOARD.md), the [quick start guide](docs/QUICKSTART_GUIDE.md) for the e-commerce case study, and the interactive API docs at http://localhost:8000/docs.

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
| Alert manager | ✅ Implemented | Fingerprint dedup, suppression rules, acknowledgement |
| Notifications | 🟡 Partial | Email works; Slack and PagerDuty are stubs |
| Guarded remediation | 🟡 Opt-in | Framework works; no actions ship by default ([why](#-security)) |
| Live dashboard + WebSocket API | ✅ Implemented | Driven by simulated data |
| Microservice simulator | ✅ Implemented | Realistic traffic, failure modes, cascading incidents |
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
- **Susri** ([@susrita345](https://github.com/susrita345)): local setup testing on Windows, issue reporting, open-source community lead

---

## 📄 License

[MIT](LICENSE) © 2025 Kapil Kumar Reddy Poreddy
