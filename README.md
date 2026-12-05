# Dependency Ops Sentinel (DOS)

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**An intelligent dependency monitoring and incident response system that provides real-time anomaly detection, root cause analysis, and automated remediation for complex distributed systems.**

---

## 🚀 Quick Start - Live Dashboard

Get the live monitoring dashboard running in 3 steps:

### Terminal 1: Start API Server
```bash
python -m uvicorn dos.api.app:app --reload
```

### Browser: Open Dashboard
```bash
open dashboard.html
```

### Terminal 2: Start Monitoring
```bash
python monitor_simulation.py --duration 10
```

**That's it!** Your dashboard is now live showing real-time metrics for 11 microservices.

📖 **Full guide:** [docs/QUICK_START_DASHBOARD.md](docs/QUICK_START_DASHBOARD.md)

---

## 📚 Documentation

- **[Quick Start Dashboard](docs/QUICK_START_DASHBOARD.md)** - Get the live dashboard running in 2 minutes
- **[Quick Start Guide](docs/QUICKSTART_GUIDE.md)** - Get running with mock data in 10 minutes
- **[Model Training Guide](docs/MODEL_TRAINING_GUIDE.md)** - Train and deploy ML models
- **[Dashboard Documentation](docs/DASHBOARD_README.md)** - Complete dashboard guide
- **[API Documentation](http://localhost:8000/docs)** - Interactive API docs (when server is running)

---

## ✨ Features

### 🎯 Core Capabilities

- **Real-time Anomaly Detection**: ML-powered detection using LSTM, Transformer, and Graph Neural Networks
- **Root Cause Analysis**: Advanced causal inference with PC algorithm and Bayesian networks
- **Dependency Graph Analysis**: Specialized GATv2 with multi-head attention for different dependency types
- **Impact Assessment**: Automatic severity classification and business impact evaluation
- **Automated Remediation**: Self-healing actions with rollback capabilities
- **Live Web Dashboard**: Beautiful real-time monitoring interface with WebSocket updates

### 🔔 Alerting & Notifications

- **Multi-Channel Alerts**: Email, Slack, PagerDuty integration (Email fully implemented)
- **Smart Deduplication**: Prevents alert storms with fingerprint-based deduplication
- **Alert Suppression**: Time-based and condition-based suppression rules
- **Severity-Based Routing**: Critical alerts to multiple channels automatically
- **Alert Acknowledgment**: Track alert status and resolution

### 🧠 Machine Learning Models

- **LSTM Autoencoder**: Time series anomaly detection with reconstruction error
- **Transformer Models**: Attention-based sequence modeling for long-range dependencies
- **Graph Neural Networks**: SpecializedGATv2 with 4 attention heads
- **Temporal Analyzer**: Bidirectional LSTM with multi-head attention
- **Distributed Training**: Multi-GPU support with PyTorch DDP

---

## 📊 Live Dashboard

The live dashboard provides:

- **11 Microservices**: Real-time monitoring of all services
- **Visual Health Indicators**: Color-coded status (🟢 Healthy, 🟡 Degraded, 🔴 Critical)
- **Live Metrics**: CPU, Memory, Latency, Error Rate with animated progress bars
- **Incident Alerts**: Banner notifications for active incidents
- **Streaming Logs**: Real-time system event log
- **Auto-Updates**: WebSocket-based updates every 2 seconds

![Dashboard Features](https://img.shields.io/badge/Dashboard-Live-brightgreen)

---

## 💻 Installation

```bash
# 1. Clone and setup
git clone https://github.com/learningdebunked/Dependency-OPS-Sentinel.git
cd Dependency-OPS-Sentinel
python3 -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
pip install -e .

# 3. Start the dashboard
python -m uvicorn dos.api.app:app --reload
open dashboard.html
python monitor_simulation.py --duration 10
```

---

## 🎮 What You'll See

### Services Monitored (11 total)
- API Gateway - Entry point for all requests
- User Service - Authentication & profiles
- Product Service - Product catalog
- Order Service - Order processing
- Payment Service - Payment processing
- Inventory Service - Stock management
- Notification Service - Email/SMS notifications
- Analytics Service - Usage analytics
- Search Service - Product search
- Database - Data storage
- Cache - Redis cache

### Incident Types (Random, ~10% probability)
- **CPU Spike**: 85-95% usage for 60-180s
- **Memory Leak**: Gradual increase over 120-300s
- **Network Latency**: 500-2000ms delays
- **Error Rate Increase**: 15-30% errors

---

## 📁 Project Structure

```
DOS/
├── dashboard.html              # Live monitoring dashboard
├── monitor_simulation.py       # Monitoring script
├── src/dos/
│   ├── api/                    # FastAPI application with WebSocket
│   ├── core/                   # Core analysis engine
│   │   ├── analyzer.py        # Dependency graph analyzer
│   │   ├── graph_models.py    # Graph neural networks
│   │   ├── anomaly_detector.py # Anomaly detection
│   │   └── alerting/          # Alert management
│   ├── ingestion/             # Data collection
│   └── modeling/              # ML model training
├── simulations/               # Mock data generators
├── docs/                      # Documentation
└── tests/                     # Unit tests
```

---

## 🔧 Troubleshooting

**Dashboard shows "Disconnected"?**
- Check API server is running: `curl http://localhost:8000/health`

**No metrics appearing?**
- Check monitor is running: `ps aux | grep monitor_simulation`

**Port 8000 in use?**
```bash
lsof -ti:8000 | xargs kill -9
```

---

## 📖 Additional Documentation

- [Dashboard README](docs/DASHBOARD_README.md) - Complete dashboard documentation
- [Live Dashboard Instructions](docs/LIVE_DASHBOARD_INSTRUCTIONS.md) - Detailed setup
- [Docker Deployment](docs/DOCKER_DEPLOYMENT_GUIDE.md) - Container deployment
- [Visualization Guide](docs/VISUALIZATION_GUIDE.md) - Creating visualizations
- [Model Training](docs/MODEL_TRAINING_GUIDE.md) - Training ML models

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 👥 Contributors

- **Susri** ([@susrita345](https://github.com/susrita345)): local setup testing on Windows, issue reporting, open-source community lead

---

## 📄 License

MIT License - see LICENSE file for details

---

## 🙏 Acknowledgments

- FastAPI for the excellent web framework
- PyTorch for ML capabilities
- The open-source community

---

**Made with ❤️ by the DOS Team**

**Enjoy monitoring your distributed system!** 🚀
