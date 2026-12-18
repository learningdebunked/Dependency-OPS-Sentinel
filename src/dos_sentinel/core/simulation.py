# src/dos_sentinel/core/simulation.py
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np


class ServiceType(Enum):
    WEB_SERVER = "web_server"
    DATABASE = "database"
    CACHE = "cache"
    MESSAGE_QUEUE = "message_queue"
    EXTERNAL_API = "external_api"
    AUTH_SERVICE = "auth_service"
    PAYMENT_PROCESSOR = "payment_processor"


class FailureMode(Enum):
    LATENCY_SPIKE = "latency_spike"
    ERROR_RATE = "error_rate"
    RESOURCE_CONTENTION = "resource_contention"
    CASCADING_FAILURE = "cascading_failure"
    PARTIAL_OUTAGE = "partial_outage"
    NETWORK_PARTITION = "network_partition"
    THROTTLING = "throttling"
    MEMORY_LEAK = "memory_leak"


@dataclass
class ServiceNode:
    name: str
    service_type: ServiceType
    criticality: str
    baseline_rps: float
    failure_rate: float
    dependencies: List[str] = None
    failure_modes: Dict[FailureMode, float] = None
    health: float = 1.0
    last_failure: Optional[datetime] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []
        if self.failure_modes is None:
            self.failure_modes = self._init_failure_modes()

    def _init_failure_modes(self) -> Dict[FailureMode, float]:
        """Initialize failure mode probabilities based on service type."""
        base = {
            FailureMode.LATENCY_SPIKE: 0.1,
            FailureMode.ERROR_RATE: 0.05,
            FailureMode.RESOURCE_CONTENTION: 0.1,
            FailureMode.CASCADING_FAILURE: 0.02,
            FailureMode.PARTIAL_OUTAGE: 0.01,
            FailureMode.NETWORK_PARTITION: 0.005,
            FailureMode.THROTTLING: 0.03,
            FailureMode.MEMORY_LEAK: 0.02,
        }

        # Adjust probabilities based on service type
        if self.service_type == ServiceType.DATABASE:
            base[FailureMode.RESOURCE_CONTENTION] *= 2.5
            base[FailureMode.CASCADING_FAILURE] *= 1.5
        elif self.service_type == ServiceType.EXTERNAL_API:
            base[FailureMode.ERROR_RATE] *= 2.0
            base[FailureMode.THROTTLING] *= 3.0
        elif self.service_type == ServiceType.AUTH_SERVICE:
            base[FailureMode.LATENCY_SPIKE] *= 1.5
            base[FailureMode.PARTIAL_OUTAGE] *= 1.2

        # Scale by criticality
        if self.criticality == "high":
            base = {k: v * 1.5 for k, v in base.items()}

        return base


class MicroserviceSimulator:
    """Enhanced microservice simulator with realistic traffic patterns and failure modes."""

    def __init__(self, num_services: int = 50, seed: int = 42):
        self.num_services = num_services
        self.rng = np.random.RandomState(seed)
        self.traffic_patterns = defaultdict(dict)
        self.incident_history = []
        self.service_registry: Dict[str, ServiceNode] = {}
        # Latest timestamp passed to generate_metrics(); injected failures and memory
        # leaks are timed against it so they line up with the simulated clock.
        self.current_time: Optional[datetime] = None
        self._init_services()
        self._init_traffic_patterns()
        self.failure_modes = {mode: False for mode in FailureMode}
        self.active_incidents: Dict[str, Dict] = {}

    def _init_services(self):
        """Initialize service dependencies with enhanced metadata."""
        core_services = self._init_core_services()
        self.service_registry.update(core_services)

        # Add microservices with realistic dependencies
        for node in range(len(core_services), self.num_services):
            service_type = self.rng.choice(list(ServiceType))
            service_name = f"service-{node}"
            criticality = self.rng.choice(["low", "medium", "high"], p=[0.6, 0.3, 0.1])

            # Generate dependencies (prefer core services)
            dependencies = self._generate_dependencies(node)

            service = ServiceNode(
                name=service_name,
                service_type=service_type,
                criticality=criticality,
                baseline_rps=self.rng.lognormal(3, 1),
                failure_rate=self.rng.beta(1, 99),
                dependencies=dependencies,
            )

            self.service_registry[service_name] = service

        # Edges point from a service to the services it depends on, matching
        # ``ServiceNode.dependencies`` (which is what training and /analyze use).
        self.dependency_graph = nx.DiGraph()
        self.dependency_graph.add_nodes_from(self.service_registry)
        self.dependency_graph.add_edges_from(
            (name, dep)
            for name, service in self.service_registry.items()
            for dep in service.dependencies
        )

    def _init_core_services(self) -> Dict[str, ServiceNode]:
        """Initialize core infrastructure services."""
        core_services = {
            "web": ServiceNode(
                name="web",
                service_type=ServiceType.WEB_SERVER,
                criticality="high",
                baseline_rps=1000,
                failure_rate=0.005,
            ),
            "db": ServiceNode(
                name="db",
                service_type=ServiceType.DATABASE,
                criticality="high",
                baseline_rps=5000,
                failure_rate=0.001,
            ),
            "cache": ServiceNode(
                name="cache",
                service_type=ServiceType.CACHE,
                criticality="high",
                baseline_rps=10000,
                failure_rate=0.0001,
            ),
            "auth": ServiceNode(
                name="auth",
                service_type=ServiceType.AUTH_SERVICE,
                criticality="high",
                baseline_rps=2000,
                failure_rate=0.01,
            ),
        }
        return core_services

    def _generate_dependencies(self, node: int) -> List[str]:
        """Generate realistic service dependencies."""
        dependencies = []

        # Most services depend on the core data stores (every node here comes after them)
        core_services = [
            s
            for s in self.service_registry.values()
            if s.service_type in (ServiceType.DATABASE, ServiceType.CACHE)
        ]
        if core_services and self.rng.random() < 0.8:
            deps = self.rng.choice(core_services, size=min(2, len(core_services)), replace=False)
            dependencies.extend([d.name for d in deps])

        # Add some random dependencies
        if node > 1 and self.rng.random() < 0.4:
            possible_deps = [
                s
                for s in self.service_registry.values()
                if s.name not in dependencies and s.name != f"service-{node}"
            ]
            if possible_deps:
                deps = self.rng.choice(
                    possible_deps, size=min(2, len(possible_deps)), replace=False
                )
                dependencies.extend([d.name for d in deps])

        # Remove duplicates, keeping order: a set's order depends on PYTHONHASHSEED
        return list(dict.fromkeys(dependencies))

    def _init_traffic_patterns(self):
        """Initialize time-based traffic patterns with more realistic variations."""
        # Daily patterns (24 hours) with smooth transitions
        for hour in range(24):
            # Base pattern with morning/afternoon peaks
            if 8 <= hour <= 10:  # Morning ramp-up
                factor = 0.5 + 1.5 * (hour - 7) / 3
            elif 11 <= hour <= 14:  # Lunch dip
                factor = 1.8 - 0.4 * np.sin((hour - 11) * np.pi / 3)
            elif 15 <= hour <= 18:  # Afternoon peak
                factor = 1.4 + 0.6 * np.sin((hour - 15) * np.pi / 6)
            elif hour < 6 or hour > 22:  # Night
                factor = 0.3 + 0.1 * self.rng.randn()
            else:  # Evening
                factor = 1.0

            # Add some random variation
            factor *= 0.9 + 0.2 * self.rng.random()
            self.traffic_patterns["hourly"][hour] = max(0.1, factor)  # Never go below 10%

        # Weekly patterns with day-of-week variations
        self.traffic_patterns["daily"] = {
            "monday": 0.9,  # Post-weekend ramp-up
            "tuesday": 1.0,  # Peak productivity
            "wednesday": 1.1,  # Mid-week peak
            "thursday": 1.0,  # Steady
            "friday": 0.8,  # Weekend anticipation
            "saturday": 0.5,  # Weekend
            "sunday": 0.4,  # Weekend
        }

        # Monthly/seasonal patterns
        self.traffic_patterns["monthly"] = {
            "jan": 0.9,
            "feb": 0.95,
            "mar": 1.0,
            "apr": 1.05,
            "may": 1.1,
            "jun": 1.0,
            "jul": 0.95,
            "aug": 0.9,
            "sep": 1.0,
            "oct": 1.1,
            "nov": 1.2,
            "dec": 1.3,  # Holiday season
        }

    def generate_metrics(self, timestamp: datetime) -> List[Dict]:
        """Generate enhanced metrics with realistic patterns and failures."""
        metrics = []
        self.current_time = timestamp

        # Get time-based factors
        hour = timestamp.hour
        day_of_week = timestamp.strftime("%A").lower()
        month = timestamp.strftime("%b").lower()

        time_factor = self.traffic_patterns["hourly"].get(hour, 1.0)
        day_factor = self.traffic_patterns["daily"].get(day_of_week, 1.0)
        month_factor = self.traffic_patterns["monthly"].get(month, 1.0)

        # Check for special events (e.g., flash sales, outages)
        event_factor = self._check_special_events(timestamp)

        for service in self.service_registry.values():
            # Apply all traffic modifiers
            base_rps = service.baseline_rps * time_factor * day_factor * month_factor * event_factor

            # Add random noise and potential bursts
            noise = self.rng.normal(0, 0.1)
            burst = self._check_for_traffic_burst(service, timestamp)
            current_rps = max(0, base_rps * burst + noise)

            # Check for active incidents
            incident_impact = self._get_incident_impact(service.name, timestamp)

            metrics.append(
                {
                    "timestamp": timestamp.isoformat(),
                    "service": service.name,
                    "service_type": service.service_type.value,
                    "rps": current_rps,
                    "error_rate": self._calculate_error_rate(service, incident_impact),
                    "latency_ms": self._generate_latency(service, current_rps, incident_impact),
                    "cpu_usage": self._generate_cpu_usage(service, current_rps, incident_impact),
                    "memory_usage": self._generate_memory_usage(
                        service, current_rps, incident_impact
                    ),
                    "incident": bool(incident_impact),
                    "incident_severity": (
                        incident_impact.get("severity", 0) if incident_impact else 0
                    ),
                }
            )

        return metrics

    def _check_special_events(self, timestamp: datetime) -> float:
        """Check for special events that might affect traffic."""
        # Example: Flash sale every 2 weeks on Tuesday at 10 AM
        if (
            timestamp.weekday() == 1  # Tuesday
            and 10 <= timestamp.hour < 12  # 10 AM - 12 PM
            and timestamp.day // 7 == 2
        ):  # 2nd Tuesday of the month
            return 3.0  # 3x traffic

        # Example: Weekly maintenance
        if timestamp.weekday() == 6 and 2 <= timestamp.hour < 6:  # Sunday  # 2 AM - 6 AM
            return 0.1  # 10% of normal traffic

        return 1.0  # No special event

    def _check_for_traffic_burst(self, service: ServiceNode, timestamp: datetime) -> float:
        """Simulate traffic bursts and retries."""
        burst_factor = 1.0

        # Random traffic spikes
        if self.rng.random() < 0.01:  # 1% chance of traffic spike
            burst_factor += self.rng.exponential(5.0)

        # Retry storms
        if service.last_failure and (timestamp - service.last_failure) < timedelta(minutes=5):
            burst_factor += 2.0  # Additional load from retries

        return burst_factor

    def _get_incident_impact(self, service_name: str, timestamp: datetime) -> Dict:
        """Check for active incidents and their impact on the service."""
        # Check for existing active incidents
        if service_name in self.active_incidents:
            incident = self.active_incidents[service_name]
            if timestamp < incident["started_at"]:
                return {}  # injected for later; nothing happens until it starts
            if timestamp < incident["resolved_at"]:
                return {
                    "type": incident["type"],
                    "severity": incident["severity"],
                    "started_at": incident["started_at"],
                    "expected_duration": incident["expected_duration"],
                }
            else:
                # Incident has been resolved
                del self.active_incidents[service_name]

        # Check if a new incident should start
        service = self.service_registry.get(service_name)
        if not service:
            return {}

        # Base failure probability
        failure_prob = service.failure_rate

        # Increase probability if dependencies are failing
        ongoing = self._ongoing(timestamp)
        for dep in service.dependencies:
            if dep in ongoing:
                failure_prob *= 2  # Double failure probability if dependency is down

        if self.rng.random() < failure_prob:
            # Trigger a new incident
            # failure_modes holds relative weights; normalize them into probabilities
            modes = list(service.failure_modes.keys())
            weights = np.array(list(service.failure_modes.values()), dtype=float)
            incident_type = modes[self.rng.choice(len(modes), p=weights / weights.sum())]

            incident = {
                "type": incident_type,
                "severity": self.rng.uniform(0.5, 1.0),
                "started_at": timestamp,
                "expected_duration": timedelta(
                    minutes=self.rng.lognormal(3, 1)  # Most incidents last minutes to hours
                ),
            }

            # Some incidents might be resolved quickly
            if self.rng.random() < 0.7:  # 70% chance of quick resolution
                incident["expected_duration"] = min(
                    incident["expected_duration"],
                    timedelta(seconds=self.rng.exponential(30)),  # Most resolved in seconds
                )

            incident["resolved_at"] = incident["started_at"] + incident["expected_duration"]

            self.active_incidents[service_name] = incident
            service.last_failure = timestamp
            self.incident_history.append(incident)

            return {
                "type": incident["type"],
                "severity": incident["severity"],
                "started_at": incident["started_at"],
                "expected_duration": incident["expected_duration"],
            }

        return {}

    def _calculate_error_rate(self, service: ServiceNode, incident_impact: Dict) -> float:
        """Calculate error rate based on service health and incidents."""
        base_error_rate = service.failure_rate

        if not incident_impact:
            return base_error_rate

        # Increase error rate based on incident type and severity
        incident_type = incident_impact["type"]
        severity = incident_impact["severity"]

        if incident_type == FailureMode.ERROR_RATE:
            return min(1.0, base_error_rate + (0.5 * severity))
        elif incident_type == FailureMode.PARTIAL_OUTAGE:
            return 0.5 * severity  # 0-50% error rate
        elif incident_type == FailureMode.CASCADING_FAILURE:
            return 0.8 * severity  # 0-80% error rate
        elif incident_type == FailureMode.NETWORK_PARTITION:
            return 0.9 * severity  # most calls across the partition fail
        else:
            return base_error_rate * (1 + severity)

    def _generate_latency(self, service: ServiceNode, rps: float, incident_impact: Dict) -> float:
        """Generate realistic latency values with degradation."""
        # Base latency depends on service type
        base_latency = {
            ServiceType.WEB_SERVER: 20,
            ServiceType.DATABASE: 5,
            ServiceType.CACHE: 1,
            ServiceType.MESSAGE_QUEUE: 2,
            ServiceType.EXTERNAL_API: 100,
            ServiceType.AUTH_SERVICE: 10,
            ServiceType.PAYMENT_PROCESSOR: 50,
        }.get(service.service_type, 30)

        # Add load-based degradation (non-linear)
        load_factor = 1.0 + (rps / 1000) ** 1.5  # Exponential backoff

        # Add jitter
        jitter = self.rng.normal(0, base_latency * 0.1)

        # Apply incident impact
        incident_penalty = 0
        if incident_impact:
            incident_type = incident_impact["type"]
            severity = incident_impact["severity"]

            if incident_type == FailureMode.LATENCY_SPIKE:
                incident_penalty = base_latency * 10 * severity
            elif incident_type == FailureMode.RESOURCE_CONTENTION:
                incident_penalty = base_latency * 5 * severity
            elif incident_type == FailureMode.THROTTLING:
                incident_penalty = base_latency * 20 * severity
            elif incident_type == FailureMode.NETWORK_PARTITION:
                incident_penalty = base_latency * 30 * severity  # calls hang until timeout

        # Calculate final latency
        latency = (base_latency * load_factor) + jitter + incident_penalty

        # Add network latency between services (simplified)
        network_latency = self.rng.exponential(5)  # Mean 5ms
        latency += network_latency

        return max(1, latency)  # Never below 1ms

    def _generate_cpu_usage(self, service: ServiceNode, rps: float, incident_impact: Dict) -> float:
        """Generate realistic CPU usage metrics."""
        # Base CPU usage (10-40%)
        base_usage = 10 + (30 * (rps / (service.baseline_rps * 2)))

        # Add noise
        noise = self.rng.normal(0, 2)

        # Apply incident impact
        incident_penalty = 0
        if incident_impact:
            incident_type = incident_impact["type"]
            severity = incident_impact["severity"]

            if incident_type in [FailureMode.RESOURCE_CONTENTION, FailureMode.CASCADING_FAILURE]:
                incident_penalty = 30 * severity
            elif incident_type == FailureMode.THROTTLING:
                incident_penalty = -10 * severity  # CPU might drop if throttling

        usage = base_usage + noise + incident_penalty
        return max(0, min(100, usage))  # Clamp to 0-100%

    def _generate_memory_usage(
        self, service: ServiceNode, rps: float, incident_impact: Dict
    ) -> float:
        """Generate realistic memory usage metrics."""
        # Base memory usage (20-60%)
        base_usage = 20 + (40 * (rps / (service.baseline_rps * 3)))

        # Add noise (memory is less volatile than CPU)
        noise = self.rng.normal(0, 1)

        # Apply incident impact
        incident_penalty = 0
        if incident_impact:
            incident_type = incident_impact["type"]
            severity = incident_impact["severity"]

            if incident_type == FailureMode.MEMORY_LEAK:
                # Memory leak grows over time
                time_since_incident = (
                    self._now() - incident_impact["started_at"]
                ).total_seconds() / 60  # simulated minutes
                incident_penalty = min(50, time_since_incident * severity * 2)
            elif incident_type == FailureMode.CASCADING_FAILURE:
                incident_penalty = 20 * severity

        usage = base_usage + noise + incident_penalty
        return max(0, min(100, usage))  # Clamp to 0-100%

    def inject_failure(
        self,
        service_name: str,
        failure_type: FailureMode,
        duration: timedelta = None,
        severity: float = 1.0,
        start: Optional[datetime] = None,
    ) -> bool:
        """
        Manually inject a failure for testing purposes.

        ``start`` is in simulated time and defaults to the last timestamp passed to
        :meth:`generate_metrics` (or the wall clock if it hasn't been called yet).
        """
        if service_name not in self.service_registry:
            return False

        if not duration:
            duration = timedelta(minutes=self.rng.lognormal(3, 1))
        if start is None:
            start = self._now()

        incident = {
            "type": failure_type,
            "severity": min(1.0, max(0.1, severity)),
            "started_at": start,
            "expected_duration": duration,
            "resolved_at": start + duration,
            "manual": True,
        }

        self.active_incidents[service_name] = incident
        self.incident_history.append(incident)
        return True

    def _now(self) -> datetime:
        """Current simulated time, or the wall clock before any metrics are generated."""
        return self.current_time if self.current_time is not None else datetime.now()

    def _ongoing(self, now: datetime) -> Dict[str, Dict]:
        """Incidents in progress at ``now`` (not injected for later, not yet resolved)."""
        return {
            name: inc
            for name, inc in self.active_incidents.items()
            if inc["started_at"] <= now < inc["resolved_at"]
        }

    def get_service_health(self, service_name: str) -> Dict:
        """Get current health status of a service."""
        if service_name not in self.service_registry:
            return {"status": "not_found"}

        service = self.service_registry[service_name]
        ongoing = self._ongoing(self._now())
        incident = ongoing.get(service_name)

        status = {
            "name": service.name,
            "type": service.service_type.value,
            "status": "degraded" if incident else "healthy",
            "incident": incident,
            "dependencies": service.dependencies,
            "dependencies_status": [
                {"name": dep, "status": "degraded" if dep in ongoing else "healthy"}
                for dep in service.dependencies
            ],
        }

        return status

    def get_system_health(self) -> Dict:
        """Get overall system health status."""
        now = self._now()
        ongoing = self._ongoing(now)
        total_services = len(self.service_registry)
        healthy_services = total_services - len(ongoing)

        return {
            "timestamp": now.isoformat(),
            "total_services": total_services,
            "healthy_services": healthy_services,
            "health_percentage": (healthy_services / total_services) * 100,
            "active_incidents": [
                {
                    "service": name,
                    "type": inc["type"].value,
                    "severity": inc["severity"],
                    "duration": (now - inc["started_at"]).total_seconds(),
                    "is_manual": inc.get("manual", False),
                }
                for name, inc in ongoing.items()
            ],
        }
