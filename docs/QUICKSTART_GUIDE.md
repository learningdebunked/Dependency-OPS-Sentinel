# 🚀 Dependency Ops Sentinel (DOS) - Quick Start Guide

**Complete Guide to Running DOS with Mock Data**

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Running with Mock Data](#running-with-mock-data)
5. [Understanding the Output](#understanding-the-output)
6. [API Usage](#api-usage)
7. [Advanced Features](#advanced-features)
8. [Troubleshooting](#troubleshooting)

---

## 🎯 Prerequisites

### Required Software
- **Python 3.10 or higher** (Check: `python3 --version`)
- **pip** (Python package installer)
- **Git** (for cloning the repository)

### Optional (for full features)
- Docker & Docker Compose
- Kubernetes cluster (minikube for local testing)
- Redis (for caching)

---

## 📦 Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/learningdebunked/Dependency-OPS-Sentinel.git
cd Dependency-OPS-Sentinel
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate

# On Windows:
.\venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Install the package with its core dependencies
pip install -e .

# Optional extras: figures/analysis, development tools
pip install -e ".[viz]"
pip install -e ".[dev]"
```

**Note:** If you encounter PyTorch installation issues, visit [pytorch.org](https://pytorch.org) for platform-specific instructions.

---

## ⚙️ Configuration

### Step 1: Create Configuration File

```bash
# Copy the example configuration
cp config.example.yaml config.yaml
```

### Step 2: Create Environment File

```bash
# Copy the example environment file
cp .env.example .env
```

### Step 3: Basic Configuration (Optional)

Edit `config.yaml` for basic settings:

```yaml
# Application settings
app:
  environment: "development"
  log_level: "INFO"
  debug: true
  host: "127.0.0.1"
  port: 8000

# ML Models
ml_models:
  analyzer:
    num_nodes: 10          # Number of services to monitor
    input_dim: 10          # Feature dimensions
    hidden_dim: 128        # Neural network hidden size
    window_size: 60        # Time window (seconds)
    use_specialized_gat: false  # Use advanced graph models

# Alerting (optional)
alerting:
  enabled: false  # Set to true to enable email alerts
```

**For most testing, the default configuration works perfectly!**

---

## 🎮 Running with Mock Data

DOS provides several ways to run with simulated/mock data:

### Option 1: Quick Demo Simulation (Recommended for First Time)

This runs a complete microservices simulation with realistic incidents:

```bash
python simulations/demo_simulation.py
```

**What you'll see:**
```
================================================================================
🚀 DEPENDENCY OPS SENTINEL (DOS) - SIMULATION MODE
================================================================================
Duration: 5 minutes
Services: 11
Incident Probability: 10.0%
================================================================================

[14:30:00] ✅ All services operating normally
[14:30:15] 📊 Metrics: api-gateway CPU=35% | Memory=45% | Latency=50ms
[14:31:20] 🚨 INCIDENT: CPU spike detected in payment-service (Duration: 180s)
[14:31:25] 🔄 payment-service: CPU=85% | Latency=200ms | Errors=2%
[14:34:20] ✅ INCIDENT RESOLVED: payment-service CPU spike
```

**Customization:**
```bash
# Run for 10 minutes
python simulations/demo_simulation.py --duration 10

# Increase incident frequency
python simulations/demo_simulation.py --incident-probability 0.2
```

### Option 2: E-commerce Case Study

Run a realistic 7-day e-commerce platform simulation:

```bash
# Generate the dataset
python simulations/ecommerce_case_study.py

# Analyze the results
python simulations/analyze_case_study.py
```

**Generated Files:**
- `case_study_data/ecommerce_metrics.csv` - 7 days of metrics
- `incident_timeline.png` - Visual timeline of incidents
- `cpu_usage.png` - CPU usage patterns
- `incident_impact_report.csv` - Detailed impact analysis

### Option 3: API Server with Mock Data

Start the FastAPI server and send mock requests:

```bash
# Start the API server
python -m uvicorn dos_sentinel.api.app:app --reload --host 127.0.0.1 --port 8000
```

**In another terminal, send test requests:**

```bash
# Health check
curl http://localhost:8000/health

# Analyze a component (mock data)
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "component_id": "payment-service",
    "metrics": {
      "cpu_usage": 0.85,
      "memory_usage": 0.65,
      "latency_ms": 250,
      "error_rate": 0.05
    },
    "metadata": {
      "environment": "production",
      "region": "us-east-1"
    }
  }'
```

**Expected Response:**
```json
{
  "component_id": "payment-service",
  "anomaly_score": 0.85,
  "root_cause_confidence": 0.75,
  "severity": "high",
  "recommendations": [
    "Scale service horizontally",
    "Check for resource leaks",
    "Review recent deployments"
  ],
  "timestamp": "2025-10-19T14:30:00.000Z"
}
```

---

## 📊 Understanding the Output

### Simulation Output Explained

#### 1. Service Metrics
```
[14:30:15] 📊 api-gateway: CPU=35% | Memory=45% | Latency=50ms | Errors=0.1%
```
- **CPU**: CPU usage percentage (0-100%)
- **Memory**: Memory usage percentage (0-100%)
- **Latency**: Response time in milliseconds
- **Errors**: Error rate as percentage

#### 2. Incident Alerts
```
[14:31:20] 🚨 INCIDENT: CPU spike in payment-service (Duration: 180s)
```
- **Type**: What kind of incident (CPU spike, memory leak, etc.)
- **Service**: Which service is affected
- **Duration**: How long the incident will last

#### 3. Incident Types

| Type | Description | Typical Impact |
|------|-------------|----------------|
| **CPU Spike** | Sudden CPU usage increase | High latency, slow responses |
| **Memory Leak** | Gradual memory consumption | Pod restarts, OOM errors |
| **Network Latency** | Increased response times | Timeouts, cascading delays |
| **Error Rate Increase** | More failed requests | User-facing errors |
| **Cascading Failure** | Multi-service impact | System-wide degradation |
| **Deployment Issue** | Pod startup problems | Service unavailability |
| **Config Mismatch** | Configuration errors | Inconsistent behavior |

#### 4. Service Dependencies

The simulation includes these services with realistic dependencies:

```
api-gateway
    ├── user-service
    ├── product-service
    ├── order-service
    └── search-service

order-service
    ├── payment-service
    ├── inventory-service
    └── notification-service

database (shared)
    └── affects all services

cache (shared)
    └── affects api-gateway, user-service, product-service
```

---

## 🔌 API Usage

### Available Endpoints

#### 1. Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "0.2.0",
  "timestamp": "2025-10-19T14:30:00.000Z"
}
```

#### 2. Analyze Component
```bash
POST /analyze
```

**Request Body:**
```json
{
  "component_id": "string",
  "metrics": {
    "cpu_usage": 0.85,
    "memory_usage": 0.65,
    "latency_ms": 250,
    "error_rate": 0.05
  },
  "metadata": {
    "environment": "production",
    "region": "us-east-1"
  }
}
```

**Response:**
```json
{
  "component_id": "payment-service",
  "anomaly_score": 0.85,
  "root_cause_confidence": 0.75,
  "severity": "high|medium|low|critical",
  "recommendations": ["action1", "action2"],
  "timestamp": "2025-10-19T14:30:00.000Z"
}
```

#### 3. Collect Metrics
```bash
GET /collect-metrics
```

**Response:**
```json
{
  "status": "success",
  "data": {
    "kubernetes": [...],
    "cloud_metrics": [...]
  }
}
```

### Interactive API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 🎨 Advanced Features

### 1. Enable Email Alerts

Edit `.env`:
```bash
# Email Configuration
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-email@gmail.com
SMTP_PASSWORD=your-app-password
SMTP_FROM=dos-alerts@example.com
SMTP_TO=team@example.com
```

Edit `config.yaml`:
```yaml
alerting:
  enabled: true
```

**Restart the API server to apply changes.**

### 2. Use Specialized Graph Models

For advanced graph neural network analysis:

Edit `config.yaml`:
```yaml
ml_models:
  analyzer:
    use_specialized_gat: true  # Enable specialized GAT
```

This enables:
- Multi-head attention for different dependency types
- Performance dependency analysis
- Error propagation tracking
- Resource contention detection
- Traffic pattern analysis

### 3. Custom Simulation Scenarios

Create your own simulation:

```python
# custom_simulation.py
from simulations.demo_simulation import DOSSimulation

# Create custom services
services = [
    "frontend",
    "backend-api",
    "database",
    "cache",
    "auth-service"
]

# Run simulation
sim = DOSSimulation(
    services=services,
    incident_probability=0.15,  # 15% chance
    duration_minutes=10
)

asyncio.run(sim.run_simulation(duration_minutes=10))
```

### 4. Export Metrics

The simulation automatically saves metrics:

```python
# Access metrics history
metrics_df = sim.get_metrics_dataframe()
metrics_df.to_csv('my_metrics.csv', index=False)
```

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Import Errors

**Problem:**
```
ModuleNotFoundError: No module named 'torch'
```

**Solution:**
```bash
pip install torch torchvision
# Or visit pytorch.org for specific installation
```

#### 2. Port Already in Use

**Problem:**
```
ERROR: Address already in use
```

**Solution:**
```bash
# Use a different port
uvicorn dos_sentinel.api.app:app --port 8001

# Or kill the process using port 8000
lsof -ti:8000 | xargs kill -9
```

#### 3. Configuration Not Found

**Problem:**
```
WARNING: Configuration file config.yaml not found
```

**Solution:**
```bash
cp config.example.yaml config.yaml
```

#### 4. PyTorch Geometric Installation

**Problem:**
```
ERROR: Could not find a version that satisfies torch-geometric
```

**Solution:**
```bash
# Install PyTorch first
pip install torch

# Then install PyTorch Geometric
pip install torch-geometric
```

#### 5. Permission Denied

**Problem:**
```
PermissionError: [Errno 13] Permission denied
```

**Solution:**
```bash
# Use virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

---

## 📈 Next Steps

### 1. Explore the Codebase

```
DOS/
├── src/dos_sentinel/
│   ├── api/              # FastAPI application
│   ├── core/             # Core analysis engine
│   │   ├── analyzer.py   # Main analyzer
│   │   ├── graph_models.py  # Graph neural networks
│   │   └── alerting/     # Alert management
│   ├── ingestion/        # Data collection
│   └── config.py         # Configuration management
├── simulations/          # Mock data generators
├── tests/                # Unit tests
└── config.yaml           # Configuration file
```

### 2. Run Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_analyzer.py -v
```

### 3. Customize for Your Environment

- Add your own services to the simulation
- Integrate with real Kubernetes clusters
- Connect to cloud provider APIs
- Build custom dashboards

### 4. Deploy to Production

See deployment guides:
- [Docker Compose](DOCKER_DEPLOYMENT_GUIDE.md)
- [Kubernetes (Helm)](KUBERNETES.md)

---

## 📚 Additional Resources

- **Full Documentation**: [README.md](README.md)
- **API Reference**: http://localhost:8000/docs (when running)
- **Configuration Guide**: [config.example.yaml](../config.example.yaml)
- **Examples**: [examples/](../examples/)
- **GitHub Issues**: https://github.com/learningdebunked/Dependency-OPS-Sentinel/issues

---

## 🎯 Quick Reference

### Essential Commands

```bash
# Start simulation (5 minutes)
python simulations/demo_simulation.py

# Start API server
python -m uvicorn dos_sentinel.api.app:app --reload

# Run tests
pytest tests/

# Generate case study
python simulations/ecommerce_case_study.py

# Check health
curl http://localhost:8000/health
```

### Configuration Files

| File | Purpose |
|------|---------|
| `config.yaml` | Main configuration |
| `.env` | Environment variables |
| `pyproject.toml` | Project metadata and dependencies |

### Key Metrics

| Metric | Normal Range | Alert Threshold |
|--------|--------------|-----------------|
| CPU Usage | 20-60% | >80% |
| Memory Usage | 30-70% | >85% |
| Latency | <100ms | >500ms |
| Error Rate | <1% | >5% |

---

## 💡 Tips for Success

1. **Start Simple**: Run the basic simulation first
2. **Read the Logs**: They contain valuable debugging information
3. **Experiment**: Try different incident probabilities and durations
4. **Monitor Resources**: Watch your system's CPU/memory during simulations
5. **Use Virtual Environment**: Always work in a virtual environment
6. **Check Configuration**: Verify config.yaml before running
7. **Test Incrementally**: Start with short simulations, then increase duration

---

## 🤝 Getting Help

- **Documentation**: Check README.md and this guide
- **Issues**: Open an issue on GitHub
- **Email**: poreddykapil@ieee.org
- **Logs**: Check application logs for detailed error messages

---

## ✅ Verification Checklist

Before reporting issues, verify:

- [ ] Python 3.10+ installed
- [ ] Virtual environment activated
- [ ] All dependencies installed (`pip install -e .`)
- [ ] Configuration files created (config.yaml, .env)
- [ ] No port conflicts (8000 is free)
- [ ] Sufficient disk space for logs/metrics
- [ ] Correct working directory

---

**Happy Monitoring! 🚀**

For the latest updates and features, visit the [GitHub repository](https://github.com/learningdebunked/Dependency-OPS-Sentinel).
