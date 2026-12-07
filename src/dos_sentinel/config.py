"""
Configuration management for Dependency Ops Sentinel.

This module handles loading configuration from YAML files and environment variables,
with validation and type checking.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, validator

logger = logging.getLogger(__name__)


class AppConfig(BaseModel):
    """Application configuration."""

    name: str = "Dependency Ops Sentinel"
    environment: str = Field(default="development", pattern="^(development|staging|production)$")
    log_level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=4, ge=1, le=32)
    # Browser origins allowed to call the API. The bundled dashboards are served by the
    # API itself (same origin), so they work with this default.
    cors_origins: List[str] = ["http://localhost:8000", "http://127.0.0.1:8000"]


DEFAULT_SECRET_KEY = "dev-secret-key-change-in-production"


class AuthConfig(BaseModel):
    """Authentication configuration.

    When ``enabled`` is true, write endpoints (``POST /analyze``, ``POST /broadcast``,
    ``GET /collect-metrics``) require an ``X-API-Key`` header matching ``api_key``.
    Set the key with the ``AUTH_API_KEY`` environment variable rather than in YAML.
    """

    enabled: bool = False
    api_key: Optional[str] = None
    secret_key: str = DEFAULT_SECRET_KEY
    algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=30, ge=1)

    @validator("secret_key")
    def validate_secret_key(cls, v, values):
        """Validate secret key in production."""
        if values.get("enabled") and v == DEFAULT_SECRET_KEY:
            logger.warning("Using default secret key in production is insecure!")
        return v


class DatabaseConfig(BaseModel):
    """Database configuration."""

    url: str = "sqlite:///./dos.db"
    echo_sql: bool = False
    pool_size: int = Field(default=10, ge=1)
    max_overflow: int = Field(default=20, ge=0)
    pool_timeout: int = Field(default=30, ge=1)
    pool_recycle: int = Field(default=3600, ge=1)


class KubernetesConfig(BaseModel):
    """Kubernetes integration configuration."""

    enabled: bool = False
    in_cluster: bool = False
    config_file: str = "~/.kube/config"
    namespaces: List[str] = ["default"]
    metrics: List[str] = ["cpu_usage", "memory_usage", "pod_status"]
    scan_interval: int = Field(default=60, ge=1)


class CloudMetricsConfig(BaseModel):
    """Cloud metrics configuration."""

    enabled: bool = False
    provider: str = Field(default="aws", pattern="^(aws|azure|gcp)$")
    regions: List[str] = ["us-east-1"]
    metrics: List[str] = ["CPUUtilization", "NetworkIn", "NetworkOut"]
    scan_interval: int = Field(default=300, ge=1)


class PrometheusSourceConfig(BaseModel):
    """Read service metrics from Prometheus (see dos_sentinel.ingestion.prometheus)."""

    enabled: bool = False
    url: Optional[str] = None  # env: PROMETHEUS_URL
    service_label: str = "service"
    queries: Dict[str, str] = Field(
        default_factory=dict, description="Per-feature PromQL overrides for the defaults"
    )
    fill: Dict[str, float] = Field(
        default_factory=dict, description="Values to use when a feature has no series"
    )
    edges: List[List[str]] = Field(
        default_factory=list, description="Static [caller, dependency] pairs"
    )
    edges_query: Optional[str] = None
    edge_source_label: str = "source_workload"
    edge_target_label: str = "destination_workload"
    bearer_token: Optional[str] = None  # env: PROMETHEUS_TOKEN
    timeout: float = Field(default=10.0, gt=0)
    verify_tls: bool = True
    scrape_interval: int = Field(default=15, ge=1, description="Seconds between snapshots")


class AlertingConfig(BaseModel):
    """Alerting configuration."""

    enabled: bool = False
    default_notification_channels: List[str] = []


class MLModelsConfig(BaseModel):
    """Machine learning models configuration."""

    class ModelConfig(BaseModel):
        model_path: str
        threshold: float = Field(default=0.85, ge=0.0, le=1.0)
        retrain_interval: int = Field(default=86400, ge=1)

    class RCAModelConfig(BaseModel):
        model_path: str
        confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    class AnalyzerConfig(BaseModel):
        """Configuration for dependency graph analyzer."""

        num_nodes: int = Field(
            default=10, ge=1, description="Number of services/nodes in dependency graph"
        )
        input_dim: int = Field(default=10, ge=1, description="Dimension of input features per node")
        hidden_dim: int = Field(
            default=128, ge=1, description="Hidden dimension for neural networks"
        )
        window_size: int = Field(
            default=60, ge=1, description="Time window size for metrics buffer"
        )
        use_specialized_gat: bool = Field(
            default=False, description="Use specialized GAT with multi-type attention heads"
        )
        min_anomaly_score: float = Field(
            default=0.5,
            ge=0.0,
            le=1.0,
            description="A service is only flagged when its anomaly probability is above both "
            "the adaptive threshold and this floor",
        )
        max_tracked_graphs: int = Field(
            default=8,
            ge=1,
            description="POST /analyze keeps one sliding window per distinct service graph; "
            "the least recently used graph is dropped beyond this many",
        )

    anomaly_detection: ModelConfig = ModelConfig(model_path="models/anomaly_detection.pt")
    root_cause_analysis: RCAModelConfig = RCAModelConfig(model_path="models/root_cause.pt")
    analyzer: AnalyzerConfig = AnalyzerConfig()


class CacheConfig(BaseModel):
    """Caching configuration."""

    enabled: bool = False
    backend: str = Field(default="inmemory", pattern="^(redis|inmemory)$")
    ttl: int = Field(default=300, ge=1)
    redis_url: Optional[str] = None

    @validator("redis_url")
    def validate_redis_url(cls, v, values):
        """Validate redis_url when backend is redis."""
        if values.get("backend") == "redis" and values.get("enabled") and not v:
            raise ValueError("redis_url is required when backend is 'redis' and cache is enabled")
        return v


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""

    class PrometheusConfig(BaseModel):
        # Serve Prometheus metrics at GET /metrics on the API port (no API key)
        enabled: bool = True

    prometheus: PrometheusConfig = PrometheusConfig()
    health_check_interval: int = Field(default=30, ge=1)
    metrics_prefix: str = "dos_"


class RateLimitingConfig(BaseModel):
    """Rate limiting configuration."""

    enabled: bool = False
    storage_url: Optional[str] = None
    rate_limit: str = "100/minute"


class FeaturesConfig(BaseModel):
    """Feature flags configuration."""

    enable_auto_remediation: bool = False
    enable_advanced_analytics: bool = True
    enable_anomaly_detection: bool = True
    enable_root_cause_analysis: bool = True


class OpenAPIConfig(BaseModel):
    """OpenAPI documentation configuration."""

    title: str = "Dependency Ops Sentinel API"
    description: str = "API documentation for Dependency Ops Sentinel"
    version: str = "1.0.0"


class Config(BaseModel):
    """Main configuration class."""

    app: AppConfig = AppConfig()
    auth: AuthConfig = AuthConfig()
    database: DatabaseConfig = DatabaseConfig()
    kubernetes: KubernetesConfig = KubernetesConfig()
    cloud_metrics: CloudMetricsConfig = CloudMetricsConfig()
    prometheus_source: PrometheusSourceConfig = PrometheusSourceConfig()
    alerting: AlertingConfig = AlertingConfig()
    ml_models: MLModelsConfig = MLModelsConfig()
    cache: CacheConfig = CacheConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    rate_limiting: RateLimitingConfig = RateLimitingConfig()
    features: FeaturesConfig = FeaturesConfig()
    openapi: OpenAPIConfig = OpenAPIConfig()

    class Config:
        """Pydantic config."""

        validate_assignment = True

    def security_problems(self) -> List[str]:
        """Return reasons this configuration is unsafe to run in production (empty if OK)."""
        problems = []
        if not self.auth.enabled:
            problems.append("auth.enabled must be true (set AUTH_ENABLED=true)")
        elif not self.auth.api_key:
            problems.append("auth.api_key must be set (set AUTH_API_KEY)")
        if self.auth.secret_key == DEFAULT_SECRET_KEY:
            problems.append("auth.secret_key must not be the default (set AUTH_SECRET_KEY)")
        if self.app.debug:
            problems.append("app.debug must be false")
        if "*" in self.app.cors_origins:
            problems.append("app.cors_origins must not contain '*'")
        return problems


def load_config(config_file: Optional[str] = None, env_file: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file and environment variables.

    Environment variables take precedence over YAML configuration.

    Args:
        config_file: Path to YAML configuration file. If None, looks for config.yaml
        env_file: Path to .env file. If None, looks for .env

    Returns:
        Config: Validated configuration object

    Raises:
        ValidationError: If configuration is invalid
        FileNotFoundError: If config file doesn't exist
    """
    # Load environment variables
    if env_file:
        load_dotenv(env_file)
    else:
        load_dotenv()  # Load from .env if it exists

    # Determine config file path
    if config_file is None:
        config_file = os.getenv("CONFIG_FILE", "config.yaml")

    config_path = Path(config_file)

    # Load YAML configuration
    config_dict = {}
    if config_path.exists():
        logger.info(f"Loading configuration from {config_path}")
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f) or {}
    else:
        logger.warning(f"Configuration file {config_path} not found, using defaults")

    # Override with environment variables
    config_dict = _override_with_env_vars(config_dict)

    # Validate and create config object
    try:
        config = Config(**config_dict)
        logger.info("Configuration loaded and validated successfully")
        return config
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        raise


def _override_with_env_vars(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Override configuration with environment variables.

    Environment variable naming convention:
    - Section names are uppercase
    - Nested keys use underscores
    - Example: APP_HOST, K8S_ENABLED, CLOUD_PROVIDER
    """
    # App settings
    if "app" not in config_dict:
        config_dict["app"] = {}
    config_dict["app"]["environment"] = os.getenv(
        "APP_ENV", config_dict["app"].get("environment", "development")
    )
    config_dict["app"]["host"] = os.getenv("APP_HOST", config_dict["app"].get("host", "127.0.0.1"))
    config_dict["app"]["port"] = int(os.getenv("APP_PORT", config_dict["app"].get("port", 8000)))
    config_dict["app"]["log_level"] = os.getenv(
        "APP_LOG_LEVEL", config_dict["app"].get("log_level", "INFO")
    )
    config_dict["app"]["debug"] = (
        os.getenv("APP_DEBUG", str(config_dict["app"].get("debug", False))).lower() == "true"
    )
    if os.getenv("APP_CORS_ORIGINS"):
        config_dict["app"]["cors_origins"] = [
            o.strip() for o in os.getenv("APP_CORS_ORIGINS").split(",") if o.strip()
        ]

    # Auth settings
    if "auth" not in config_dict:
        config_dict["auth"] = {}
    if os.getenv("AUTH_SECRET_KEY"):
        config_dict["auth"]["secret_key"] = os.getenv("AUTH_SECRET_KEY")
    if os.getenv("AUTH_ENABLED"):
        config_dict["auth"]["enabled"] = os.getenv("AUTH_ENABLED").lower() == "true"
    if os.getenv("AUTH_API_KEY"):
        config_dict["auth"]["api_key"] = os.getenv("AUTH_API_KEY")

    # Prometheus metrics source
    prometheus = config_dict.setdefault("prometheus_source", {}) or {}
    config_dict["prometheus_source"] = prometheus
    if os.getenv("PROMETHEUS_ENABLED"):
        prometheus["enabled"] = os.getenv("PROMETHEUS_ENABLED").lower() == "true"
    if os.getenv("PROMETHEUS_URL"):
        prometheus["url"] = os.getenv("PROMETHEUS_URL")
    if os.getenv("PROMETHEUS_TOKEN"):
        prometheus["bearer_token"] = os.getenv("PROMETHEUS_TOKEN")

    # Database settings
    if "database" not in config_dict:
        config_dict["database"] = {}
    if os.getenv("DATABASE_URL"):
        config_dict["database"]["url"] = os.getenv("DATABASE_URL")

    # Kubernetes settings
    if "kubernetes" not in config_dict:
        config_dict["kubernetes"] = {}
    if os.getenv("K8S_ENABLED"):
        config_dict["kubernetes"]["enabled"] = os.getenv("K8S_ENABLED").lower() == "true"
    if os.getenv("K8S_NAMESPACE"):
        config_dict["kubernetes"]["namespaces"] = [os.getenv("K8S_NAMESPACE")]

    # Cloud metrics settings
    if "cloud_metrics" not in config_dict:
        config_dict["cloud_metrics"] = {}
    if os.getenv("CLOUD_PROVIDER"):
        config_dict["cloud_metrics"]["provider"] = os.getenv("CLOUD_PROVIDER")
    if os.getenv("CLOUD_REGIONS"):
        config_dict["cloud_metrics"]["regions"] = os.getenv("CLOUD_REGIONS").split(",")
    if os.getenv("CLOUD_METRICS_ENABLED"):
        config_dict["cloud_metrics"]["enabled"] = (
            os.getenv("CLOUD_METRICS_ENABLED").lower() == "true"
        )

    # Cache settings
    if "cache" not in config_dict:
        config_dict["cache"] = {}
    if os.getenv("REDIS_URL"):
        config_dict["cache"]["redis_url"] = os.getenv("REDIS_URL")
    if os.getenv("REDIS_ENABLED"):
        config_dict["cache"]["enabled"] = os.getenv("REDIS_ENABLED").lower() == "true"

    # Feature flags
    if "features" not in config_dict:
        config_dict["features"] = {}
    if os.getenv("FEATURE_AUTO_REMEDIATION"):
        config_dict["features"]["enable_auto_remediation"] = (
            os.getenv("FEATURE_AUTO_REMEDIATION").lower() == "true"
        )
    if os.getenv("FEATURE_ANOMALY_DETECTION"):
        config_dict["features"]["enable_anomaly_detection"] = (
            os.getenv("FEATURE_ANOMALY_DETECTION").lower() == "true"
        )

    return config_dict


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """
    Get the global configuration instance.

    Returns:
        Config: Global configuration object
    """
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config(config_file: Optional[str] = None, env_file: Optional[str] = None) -> Config:
    """
    Reload configuration from files.

    Args:
        config_file: Path to YAML configuration file
        env_file: Path to .env file

    Returns:
        Config: Reloaded configuration object
    """
    global _config
    _config = load_config(config_file, env_file)
    return _config
