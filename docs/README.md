# Documentation

Start with the [project README](../README.md) for installation. Then pick what you need:

## Getting started

- [Quick Start Guide](QUICKSTART_GUIDE.md): run DOS end to end with mock data, including the e-commerce case study
- [Live Dashboard](DASHBOARD.md): start the real-time monitoring dashboard and understand what it shows
- [Dependencies](DEPENDENCIES.md): which requirements file or extra to install for what

## How it works

- [System Overview](SYSTEM_OVERVIEW.md): features, architecture, simulation environment and the ML techniques
- [Data Flow](DATA_FLOW_EXPLANATION.md): where the dashboard's data comes from
- [Incident Management Flow](INCIDENT_MANAGEMENT_FLOW.md): from detection to alerting and remediation
- [ML Models for Monitoring](ML_MODELS_MONITORING_GUIDE.md): how the models work together

## Guides

- [Model Training](MODEL_TRAINING_GUIDE.md): train and run the ML models
- [Docker Deployment](DOCKER_DEPLOYMENT_GUIDE.md): run the full stack with Docker Compose
- [Prometheus](PROMETHEUS.md): analyze a real system's metrics from your Prometheus
- [RootBench](ROOTBENCH.md): the open benchmark for root-cause analysis, its scenarios and results
- [Kubernetes (Helm)](KUBERNETES.md): deploy DOS to a cluster with the Helm chart
- [Visualizations](VISUALIZATION_GUIDE.md): the figures produced by `scripts/generate_visualizations.py`
- [Paper Figures](PAPER_FIGURES_GUIDE.md): regenerate the research paper's figures with `paper/generate_figures.py`

## Design notes

- [Dashboard onboarding](design/dashboard-onboarding.md)

## API reference

With the API server running, interactive docs are at http://localhost:8000/docs.

## For maintainers

- [Releasing](../RELEASING.md): how versions are published to PyPI, GitHub and GHCR
