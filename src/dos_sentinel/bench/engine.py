"""
The RootBench simulation engine.

Each tick, traffic enters at one service and flows down the dependency graph. A service's
latency is its own processing time, stretched by queueing as it nears capacity, plus the
time it waits on each dependency. Errors travel the other way: a failed or timed-out call
fails the caller's request unless a retry succeeds, and retries multiply the load on the
dependency. That is how one broken service makes its callers look broken too.

Faults change a service's code (errors, latency, CPU), its configuration (capacity,
timeouts, retries), its replica count, or the latency and loss of one link. Code,
configuration and scaling faults also emit a change event, as a deploy tool would.
"""

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

import numpy as np

from .scenario import Edge, Scenario, ServiceSpec

# The metrics every snapshot carries, in the units POST /analyze expects
METRICS = ("rps", "error_rate", "latency_ms", "cpu_usage", "memory_usage")

EVENT_TYPES = {"code_change": "deploy", "config_change": "config", "scale_down": "scale"}


@dataclass
class _ServiceState:
    spec: ServiceSpec
    error_add: float = 0.0
    latency_factor: float = 1.0
    cpu_add: float = 0.0
    memory_add: float = 0.0
    capacity_factor: float = 1.0


@dataclass
class Tick:
    """What the outside world can observe at one tick."""

    tick: int
    metrics: Dict[str, Dict[str, float]]  # service -> METRICS
    edges: Dict[str, Dict[str, float]]  # "caller->dependency" -> rps, latency_ms, error_rate
    events: List[dict]  # change events that happened at this tick


class Simulator:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.rng = np.random.default_rng(scenario.seed)
        self.order = scenario.topological_order()  # dependencies first
        self._call_errors: Dict[str, float] = {e.id: 0.0 for e in scenario.edges}

    def _states(self, tick: int) -> Tuple[Dict[str, _ServiceState], Dict[str, Tuple[float, float]]]:
        states = {name: _ServiceState(spec=spec) for name, spec in self.scenario.services.items()}
        links: Dict[str, Tuple[float, float]] = {}  # edge id -> (extra latency ms, loss)
        for fault in self.scenario.faults:
            if not fault.active(tick):
                continue
            p = fault.params
            if fault.type == "network_latency":
                extra, loss = links.get(fault.target, (0.0, 0.0))
                links[fault.target] = (
                    extra + float(p.get("latency_ms", 0)),
                    loss + float(p.get("loss", 0)),
                )
                continue
            state = states[fault.target]
            if fault.type == "code_change":
                state.error_add += float(p.get("error_rate", 0))
                state.latency_factor *= float(p.get("latency_factor", 1))
                state.cpu_add += float(p.get("cpu_add", 0))
                state.memory_add += float(p.get("memory_add", 0))
            elif fault.type == "config_change":
                state.capacity_factor *= float(p.get("capacity_factor", 1))
                changes = {k: p[k] for k in ("timeout_ms", "retries") if k in p}
                if changes:
                    state.spec = replace(state.spec, **changes)
            elif fault.type == "scale_down":
                state.spec = replace(state.spec, replicas=int(p["replicas"]))
        return states, links

    def _events(self, tick: int) -> List[dict]:
        events = []
        for fault in self.scenario.faults:
            if fault.start != tick or fault.type not in EVENT_TYPES:
                continue
            spec = self.scenario.services[fault.target]
            details = {k: v for k, v in fault.params.items() if k != "description"}
            if fault.type == "scale_down":
                details = {
                    "replicas_from": spec.replicas,
                    "replicas_to": int(fault.params["replicas"]),
                }
            events.append(
                {
                    "tick": tick,
                    "type": EVENT_TYPES[fault.type],
                    "service": fault.target,
                    "details": details,
                }
            )
        return events

    def step(self, tick: int) -> Tick:
        scenario, rng = self.scenario, self.rng
        states, links = self._states(tick)
        traffic = scenario.traffic

        # 1. Load flows from the entry point down to dependencies (callers first).
        #    Retries multiply calls, using last tick's failure rate on each link.
        rps = {name: 0.0 for name in scenario.services}
        rps[traffic.entry] = (
            traffic.rps
            * (1 + traffic.daily_amplitude * math.sin(2 * math.pi * tick / traffic.period))
            * rng.normal(1, traffic.noise)
        )
        edge_rps: Dict[str, float] = {}
        for name in reversed(self.order):
            retries = states[name].spec.retries
            for edge in scenario.dependencies(name):
                failure = self._call_errors[edge.id]
                attempts = _expected_attempts(failure, retries)
                edge_rps[edge.id] = rps[name] * edge.calls * attempts
                rps[edge.dependency] += edge_rps[edge.id]

        # 2. Latency and errors flow back up (dependencies first).
        metrics: Dict[str, Dict[str, float]] = {}
        edge_metrics: Dict[str, Dict[str, float]] = {}
        for name in self.order:
            state = states[name]
            spec = state.spec
            capacity = max(spec.replicas, 1) * spec.capacity_rps * state.capacity_factor
            utilisation = rps[name] / capacity if capacity > 0 else math.inf
            queueing = 1 / (1 - min(utilisation, 0.92))
            dropped = max(0.0, 1 - 1 / utilisation) if utilisation > 1 else 0.0

            latency = spec.latency_ms * state.latency_factor * queueing * rng.normal(1, 0.05)
            own_errors = min(1.0, spec.error_rate * rng.uniform(0.7, 1.3) + state.error_add)
            ok = (1 - own_errors) * (1 - dropped)

            for edge in scenario.dependencies(name):
                call_latency, call_errors = self._call(edge, metrics, links, spec)
                self._call_errors[edge.id] = call_errors
                attempts = _expected_attempts(call_errors, spec.retries)
                failure_after_retries = call_errors ** (spec.retries + 1)
                latency += edge.calls * call_latency * attempts
                ok *= (1 - failure_after_retries) ** edge.calls
                edge_metrics[edge.id] = {
                    "rps": round(edge_rps.get(edge.id, 0.0), 2),
                    "latency_ms": round(call_latency, 2),
                    "error_rate": round(call_errors, 4),
                }

            cpu = spec.cpu_base + 70 * min(utilisation, 1.3) + state.cpu_add + rng.normal(0, 0.5)
            metrics[name] = {
                "rps": round(rps[name], 2),
                "error_rate": round(min(1.0, max(0.0, 1 - ok)), 4),
                "latency_ms": round(latency, 2),
                "cpu_usage": round(min(100.0, max(0.0, cpu)), 2),
                "memory_usage": round(
                    min(100.0, max(0.0, spec.memory + state.memory_add + rng.normal(0, 0.3))), 2
                ),
            }

        ordered = {name: metrics[name] for name in scenario.services}
        return Tick(tick, ordered, edge_metrics, self._events(tick))

    def _call(
        self,
        edge: Edge,
        metrics: Dict[str, Dict[str, float]],
        links: Dict[str, Tuple[float, float]],
        caller: ServiceSpec,
    ) -> Tuple[float, float]:
        """Latency the caller waits and the share of calls that fail, for one link."""
        dependency = metrics[edge.dependency]
        extra, loss = links.get(edge.id, (0.0, 0.0))
        latency = dependency["latency_ms"] + extra
        errors = 1 - (1 - dependency["error_rate"]) * (1 - min(loss, 1.0))
        if caller.timeout_ms:
            # Latencies are roughly exponential: some calls run past the timeout and fail,
            # and the caller never waits longer than the timeout
            timed_out = math.exp(-caller.timeout_ms / max(latency, 1e-6))
            errors = 1 - (1 - errors) * (1 - timed_out)
            latency = latency * (1 - timed_out)
        return latency, min(errors, 1.0)

    def run(self) -> List[Tick]:
        return [self.step(t) for t in range(self.scenario.ticks)]


def _expected_attempts(failure: float, retries: int) -> float:
    """Expected number of attempts per call with ``retries`` retries on failure."""
    failure = min(max(failure, 0.0), 0.999)
    return sum(failure**k for k in range(retries + 1))
