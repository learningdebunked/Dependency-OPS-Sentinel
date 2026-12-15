"""
RootBench scenarios: a service graph, each service's configuration, traffic, the faults to
inject and the answer a root-cause tool should give.

Scenarios are YAML files; see ``docs/ROOTBENCH.md`` for the format and
``src/dos_sentinel/bench/scenarios/`` for examples.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml

FAULT_TYPES = ("code_change", "config_change", "scale_down", "network_latency")

# Which knobs each fault type may turn
FAULT_PARAMS = {
    "code_change": {"version", "error_rate", "latency_factor", "cpu_add", "memory_add"},
    "config_change": {"capacity_factor", "timeout_ms", "retries", "description"},
    "scale_down": {"replicas"},
    "network_latency": {"latency_ms", "loss"},
}


@dataclass
class ServiceSpec:
    name: str
    replicas: int = 2
    capacity_rps: float = 100.0  # requests per second one replica handles before queueing
    latency_ms: float = 10.0  # own processing time at low load
    error_rate: float = 0.002  # own failure rate
    cpu_base: float = 8.0  # CPU % of an idle replica; a fully loaded one adds 70
    memory: float = 25.0  # memory %
    timeout_ms: Optional[float] = None  # how long it waits for a dependency
    retries: int = 0  # how many times it retries a failed call to a dependency


@dataclass
class Edge:
    caller: str
    dependency: str
    calls: float = 1.0  # calls to the dependency per request the caller handles

    @property
    def id(self) -> str:
        return f"{self.caller}->{self.dependency}"


@dataclass
class Traffic:
    entry: str
    rps: float = 100.0
    daily_amplitude: float = 0.1  # +- share of rps, over ``period`` ticks
    period: int = 40
    noise: float = 0.03


@dataclass
class Fault:
    type: str
    target: str  # a service name, or "caller->dependency" for network faults
    start: int
    end: Optional[int] = None  # exclusive; None lasts until the end of the scenario
    params: Dict[str, Union[float, int, str]] = field(default_factory=dict)

    def active(self, tick: int) -> bool:
        return tick >= self.start and (self.end is None or tick < self.end)


@dataclass
class Expected:
    root_cause: str  # a service, or "caller->dependency"
    fault_type: str
    also_accept: List[str] = field(default_factory=list)

    @property
    def answers(self) -> List[str]:
        return [self.root_cause] + list(self.also_accept)


@dataclass
class Scenario:
    name: str
    description: str
    services: Dict[str, ServiceSpec]
    edges: List[Edge]
    traffic: Traffic
    faults: List[Fault]
    expected: Expected
    ticks: int = 60
    seed: int = 0
    tags: List[str] = field(default_factory=list)

    @property
    def fault_start(self) -> int:
        return min(f.start for f in self.faults)

    @property
    def edge_pairs(self) -> List[Tuple[str, str]]:
        return [(e.caller, e.dependency) for e in self.edges]

    def dependencies(self, service: str) -> List[Edge]:
        return [e for e in self.edges if e.caller == service]

    def topological_order(self) -> List[str]:
        """Services ordered so that every dependency comes before its callers."""
        order: List[str] = []
        state: Dict[str, int] = {}

        def visit(name: str, path: Tuple[str, ...]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                raise ValueError(f"{self.name}: dependency cycle {' -> '.join(path + (name,))}")
            state[name] = 1
            for edge in self.dependencies(name):
                visit(edge.dependency, path + (name,))
            state[name] = 2
            order.append(name)

        for name in self.services:
            visit(name, ())
        return order

    def validate(self) -> "Scenario":
        names = set(self.services)
        for edge in self.edges:
            for end in (edge.caller, edge.dependency):
                if end not in names:
                    raise ValueError(f"{self.name}: edge {edge.id} names unknown service {end}")
        if self.traffic.entry not in names:
            raise ValueError(f"{self.name}: traffic entry {self.traffic.entry} is not a service")
        edge_ids = {e.id for e in self.edges}
        for fault in self.faults:
            if fault.type not in FAULT_TYPES:
                raise ValueError(f"{self.name}: unknown fault type {fault.type}")
            unknown = set(fault.params) - FAULT_PARAMS[fault.type]
            if unknown:
                raise ValueError(f"{self.name}: {fault.type} does not take {sorted(unknown)}")
            if fault.type == "network_latency":
                if fault.target not in edge_ids:
                    raise ValueError(
                        f"{self.name}: network fault needs an edge, got {fault.target}"
                    )
            elif fault.target not in names:
                raise ValueError(f"{self.name}: fault target {fault.target} is not a service")
            if not 0 < fault.start < self.ticks:
                raise ValueError(f"{self.name}: fault start {fault.start} outside 1..{self.ticks}")
        targets = names | edge_ids
        for answer in self.expected.answers:
            if answer not in targets:
                raise ValueError(f"{self.name}: expected answer {answer} is not a service or edge")
        self.topological_order()
        return self


def scenario_from_dict(data: dict) -> Scenario:
    defaults = data.get("defaults", {})
    services = {}
    for name, spec in (data.get("services") or {}).items():
        services[name] = ServiceSpec(name=name, **{**defaults, **(spec or {})})
    edges = []
    for entry in data.get("edges", []):
        if isinstance(entry, str):
            caller, dependency = (part.strip() for part in entry.split("->"))
            edges.append(Edge(caller, dependency))
        else:
            edges.append(Edge(**entry))
    faults = []
    for entry in data.get("faults", []):
        entry = dict(entry)
        fault_type, target, start = entry.pop("type"), entry.pop("target"), entry.pop("start")
        end = entry.pop("end", None)
        faults.append(Fault(fault_type, target, start, end, params=entry))
    scenario = Scenario(
        name=data["name"],
        description=data.get("description", "").strip(),
        services=services,
        edges=edges,
        traffic=Traffic(**data["traffic"]),
        faults=faults,
        expected=Expected(**data["expected"]),
        ticks=data.get("ticks", 60),
        seed=data.get("seed", 0),
        tags=data.get("tags", []),
    )
    return scenario.validate()


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_scenario(path: Union[str, Path]) -> Scenario:
    """Load a scenario; ``extends: other.yaml`` (relative path) inherits a shared topology."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)
    parent = data.pop("extends", None)
    if parent:
        with open(path.parent / parent) as f:
            data = _merge(yaml.safe_load(f), data)
    return scenario_from_dict(data)


def builtin_scenario_dir() -> Path:
    return Path(__file__).parent / "scenarios"


def load_suite(path: Union[str, Path, None] = None) -> List[Scenario]:
    """Load every ``*.yaml`` scenario in a folder (the built-in suite by default)."""
    folder = Path(path) if path else builtin_scenario_dir()
    if folder.is_file():
        return [load_scenario(folder)]
    return [load_scenario(p) for p in sorted(folder.glob("*.yaml"))]  # topologies/ is skipped
