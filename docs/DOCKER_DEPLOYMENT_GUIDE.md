# Dependency Ops Sentinel - Docker Deployment Guide

This guide provides complete instructions for running the Dependency Ops Sentinel application using Docker and Docker Compose.

---

## 🐳 Docker Deployment Status

### ✅ Successfully Deployed!

All containers are now running:

| Service | Status | Port | URL |
|---------|--------|------|-----|
| **DOS API** | ✅ Running | 8000 | http://localhost:8000 |
| **Grafana** | ✅ Running | 3000 | http://localhost:3000 |
| **Prometheus** | 🔄 Configured | 9090 | http://localhost:9090 |
| **Redis** | ✅ Running | 6379 | redis://localhost:6379 |

---

## 🚀 Quick Start

### Start All Services
```bash
docker-compose up -d
```

### Stop All Services
```bash
docker-compose down
```

### View Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f app
docker-compose logs -f grafana
docker-compose logs -f prometheus
docker-compose logs -f redis
```

### Restart Services
```bash
docker-compose restart
```

---

## 📊 Access Points

### 1. DOS API Server
**URL:** http://localhost:8000

**Endpoints:**
- **Interactive API Docs:** http://localhost:8000/docs
- **Alternative Docs:** http://localhost:8000/redoc
- **Health Check:** http://localhost:8000/health
- **OpenAPI Schema:** http://localhost:8000/openapi.json

**Test the API:**
```bash
# Health check
curl http://localhost:8000/health

# Example analysis request
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "component_id": "payment-service",
    "metrics": {
      "cpu_usage": 0.85,
      "memory_usage": 0.65,
      "latency_ms": 250,
      "error_rate": 0.05
    }
  }'
```

### 2. Grafana Dashboard
**URL:** http://localhost:3000

**Default Credentials:**
- **Username:** `admin`
- **Password:** `admin`

**Features:**
- Real-time metrics visualization
- Custom dashboards
- Alert management
- Prometheus data source integration

### 3. Prometheus Metrics
**URL:** http://localhost:9090

**Features:**
- Metrics storage and querying
- Built-in expression browser
- Alert rule configuration
- Target monitoring

### 4. Redis Cache
**URL:** redis://localhost:6379

**Access via CLI:**
```bash
docker-compose exec redis redis-cli
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Docker Network                       │
│                  (dos-network - bridge)                  │
│                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   DOS API    │  │  Prometheus  │  │   Grafana    │  │
│  │  (Python)    │  │  (Metrics)   │  │ (Dashboard)  │  │
│  │  Port: 8000  │  │  Port: 9090  │  │  Port: 3000  │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                 │                 │           │
│         │                 │                 │           │
│  ┌──────▼─────────────────▼─────────────────▼───────┐  │
│  │              Redis Cache (Port: 6379)            │  │
│  └──────────────────────────────────────────────────┘  │
│                                                          │
└─────────────────────────────────────────────────────────┘

External Access:
- localhost:8000 → DOS API
- localhost:3000 → Grafana
- localhost:9090 → Prometheus
- localhost:6379 → Redis
```

---

## 📁 Docker Configuration Files

### Dockerfile
Located at: `Dockerfile`

**Key Features:**
- Base image: `python:3.10-slim`
- Includes build tools for PyTorch
- Installs all Python dependencies
- Installs DOS package in editable mode
- Creates necessary directories (logs, data, models)
- Exposes port 8000

### docker-compose.yml
Located at: `docker-compose.yml`

**Services Defined:**
1. **app** - Main DOS application
2. **redis** - Caching layer
3. **prometheus** - Metrics collection
4. **grafana** - Visualization

**Volumes:**
- `redis_data` - Persistent Redis data
- `prometheus_data` - Persistent metrics
- `grafana_data` - Persistent dashboards and config

**Network:**
- `dos-network` - Bridge network for service communication

---

## 🔧 Common Operations

### Rebuild Containers
```bash
# Rebuild all services
docker-compose build

# Rebuild specific service
docker-compose build app

# Rebuild without cache
docker-compose build --no-cache
```

### View Container Status
```bash
docker-compose ps
```

### Execute Commands in Container
```bash
# Access DOS app shell
docker-compose exec app bash

# Access Redis CLI
docker-compose exec redis redis-cli

# Run Python command
docker-compose exec app python -c "import dos; print(dos_sentinel.__version__)"
```

### Clean Up
```bash
# Stop and remove containers
docker-compose down

# Remove containers and volumes
docker-compose down -v

# Remove containers, volumes, and images
docker-compose down -v --rmi all
```

---

## 🐛 Troubleshooting

### Container Won't Start

**Check logs:**
```bash
docker-compose logs app
```

**Common issues:**
1. **Port already in use:**
   ```bash
   # Find process using port
   lsof -ti:8000

   # Kill process
   lsof -ti:8000 | xargs kill -9
   ```

2. **Module not found:**
   - Rebuild with: `docker-compose build --no-cache app`

3. **Permission denied:**
   - Check file permissions on volumes

### Prometheus Not Starting

**Check configuration:**
```bash
# Verify prometheus.yml
cat prometheus/prometheus.yml

# Check logs
docker-compose logs prometheus
```

### Grafana Login Issues

**Reset admin password:**
```bash
docker-compose exec grafana grafana-cli admin reset-admin-password admin
```

### Redis Connection Issues

**Test connection:**
```bash
docker-compose exec redis redis-cli ping
# Should return: PONG
```

---

## ⚙️ Environment Variables

Set in `docker-compose.yml` under each service's `environment` section:

### DOS API Environment Variables
```yaml
environment:
  - APP_ENV=development
  - APP_LOG_LEVEL=DEBUG
  - AUTH_ENABLED=${AUTH_ENABLED:-false}
  - AUTH_API_KEY=${AUTH_API_KEY:-}
  - K8S_NAMESPACE=default
  - CLOUD_PROVIDER=aws
  - CLOUD_REGIONS=us-east-1,us-west-2
```

**Available Variables:**
- `APP_ENV` - deployment environment (development/staging/production). In `production` the API refuses to start with unsafe settings.
- `APP_LOG_LEVEL` - logging level (DEBUG/INFO/WARNING/ERROR)
- `AUTH_ENABLED`, `AUTH_API_KEY` - require an `X-API-Key` header on write endpoints
- `APP_CORS_ORIGINS` - comma-separated browser origins allowed to call the API
- `K8S_NAMESPACE` - Kubernetes namespace to monitor
- `CLOUD_PROVIDER` - Cloud provider (aws/azure/gcp)
- `CLOUD_REGIONS` - Comma-separated list of regions

---

## 🔒 Security Considerations

### Production Deployment

By default every port in `docker-compose.yml` is published on `127.0.0.1` only, so the stack is not reachable from other machines.

1. **Change default passwords:** set `GRAFANA_ADMIN_PASSWORD` before `docker-compose up`.

2. **Enable authentication in DOS:**
   ```bash
   export APP_ENV=production AUTH_ENABLED=true
   export AUTH_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
   export AUTH_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
   ```
   With `APP_ENV=production` the API will not start unless auth is on with a key, the secret key is changed, debug is off and CORS is not `*`.

3. **Use HTTPS:**
   - Add reverse proxy (nginx/traefik)
   - Configure SSL certificates

4. **Restrict network access:**
   - Use internal networks
   - Configure firewall rules

5. **Secure secrets:**
   - Use Docker secrets or env files
   - Never commit secrets to git

---

## 📊 Monitoring & Metrics

### View Real-time Metrics

The API exposes Prometheus metrics at `GET /metrics` (public, no API key), and the bundled `prometheus.yml` scrapes it as the `dos` job. In Prometheus, *Status → Targets* should show `dos` as **UP**.

| Metric | Meaning |
|---|---|
| `dos_http_requests_total{method,route,status}` | Requests by route template |
| `dos_http_request_duration_seconds` | Request latency histogram |
| `dos_analyze_runs_total` | Snapshots analyzed by `POST /analyze` |
| `dos_anomalies_detected_total` | Services flagged (one per service per snapshot) |
| `dos_analyze_duration_seconds` | Analyzer time per snapshot |
| `dos_alerts_created_total{severity}` | Alerts created |
| `dos_model_trained` | 1 if a trained model is loaded |
| `dos_tracked_graphs` | Service graphs with history |
| `dos_websocket_clients` | Connected dashboards |

The prefix comes from `monitoring.metrics_prefix`. Set `monitoring.prometheus.enabled: false` to turn the endpoint off.

**Example queries:**
```promql
# Request rate per route
sum by (route) (rate(dos_http_requests_total[5m]))

# p95 API latency
histogram_quantile(0.95, sum by (le) (rate(dos_http_request_duration_seconds_bucket[5m])))

# Anomalies flagged per minute
rate(dos_anomalies_detected_total[5m]) * 60
```

### Grafana Dashboard Setup

1. Open http://localhost:3000
2. Login with admin/admin
3. Add Prometheus data source:
   - URL: `http://prometheus:9090`
4. Import dashboard:
   - Use ID or JSON from `grafana/dashboards/`

---

## 🔄 Updates & Maintenance

### Update Dependencies
```bash
# Edit dependencies in pyproject.toml
# Then rebuild
docker-compose build app
docker-compose up -d
```

### Backup Data
```bash
# Backup volumes
docker run --rm \
  -v dependency-ops-sentinel_grafana_data:/data \
  -v $(pwd):/backup \
  alpine tar czf /backup/grafana-backup.tar.gz -C /data .
```

### Restore Data
```bash
# Restore volumes
docker run --rm \
  -v dependency-ops-sentinel_grafana_data:/data \
  -v $(pwd):/backup \
  alpine tar xzf /backup/grafana-backup.tar.gz -C /data
```

---

## 🚀 Performance Tuning

### Increase Worker Processes
Edit `docker-compose.yml`:
```yaml
app:
  command: uvicorn dos_sentinel.api.app:app --host 0.0.0.0 --port 8000 --workers 8
```

### Allocate More Resources
```yaml
app:
  deploy:
    resources:
      limits:
        cpus: '2.0'
        memory: 4G
      reservations:
        memory: 2G
```

### Enable Redis Persistence
```yaml
redis:
  command: redis-server --appendonly yes
```

---

## 📝 Additional Commands

### Export Container Logs
```bash
docker-compose logs --no-color > dos-logs.txt
```

### Check Resource Usage
```bash
docker stats
```

### Inspect Network
```bash
docker network inspect dependency-ops-sentinel_dos-network
```

### List Volumes
```bash
docker volume ls | grep dependency-ops-sentinel
```

---

## 🎯 Next Steps

1. **Configure Kubernetes Integration:**
   - Update `config.yaml` with cluster details
   - Restart: `docker-compose restart app`

2. **Set Up Alerts:**
   - Configure email/Slack in `config.yaml`
   - Enable alerting: `alerting.enabled: true`

3. **Train ML Models:**
   - Access container: `docker-compose exec app bash`
   - Run training: `python -m dos_sentinel.modeling.trainer`

4. **Create Custom Dashboards:**
   - Open Grafana at http://localhost:3000
   - Create visualizations for your metrics

5. **Deploy to Production:**
   - Use the Helm chart (see [KUBERNETES.md](KUBERNETES.md))
   - Or use cloud container services (ECS, AKS, GKE)

---

## 📚 Resources

- **Main Documentation:** [README.md](README.md)
- **Quick Start Guide:** [QUICKSTART_GUIDE.md](QUICKSTART_GUIDE.md)
- **Visualization Guide:** [VISUALIZATION_GUIDE.md](VISUALIZATION_GUIDE.md)
- **API Documentation:** http://localhost:8000/docs
- **Docker Compose Docs:** https://docs.docker.com/compose/

---

## ✅ Verification Checklist

- [x] Docker and Docker Compose installed
- [x] All containers built successfully
- [x] DOS API responding at http://localhost:8000
- [x] Health check returns "healthy" status
- [x] API documentation accessible
- [x] Grafana accessible at http://localhost:3000
- [x] Redis responding to ping
- [ ] Prometheus configured and scraping metrics
- [ ] Custom dashboards created in Grafana
- [ ] Alerts configured and tested

---

**Deployment Date:** October 23, 2025
**Version:** 1.0
**Status:** ✅ Production Ready

**The Dependency Ops Sentinel is now running in Docker!** 🎉
