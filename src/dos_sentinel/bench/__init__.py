"""
RootBench: an open, reproducible benchmark for root-cause analysis in microservices.

Simulated scenarios where failures spread through the dependency graph (bad deploys,
configuration changes, scale-downs, slow network links), plus a loader that replays
RCAEval's recorded failure cases. Any tool can be scored through an :class:`Adapter`.

See ``docs/ROOTBENCH.md``.
"""

from .adapters import (
    ADAPTERS,
    Adapter,
    Diagnosis,
    DOSAdapter,
    HTTPAdapter,
    RandomBaseline,
    ZScoreBaseline,
)
from .engine import METRICS, Simulator, Tick
from .runner import Case, run, run_case, scenario_case
from .scenario import Scenario, load_scenario, load_suite, scenario_from_dict
from .scoring import CaseResult, score_case, summarize

__all__ = [
    "ADAPTERS",
    "Adapter",
    "Case",
    "CaseResult",
    "DOSAdapter",
    "Diagnosis",
    "HTTPAdapter",
    "METRICS",
    "RandomBaseline",
    "Scenario",
    "Simulator",
    "Tick",
    "ZScoreBaseline",
    "load_scenario",
    "load_suite",
    "run",
    "run_case",
    "scenario_case",
    "scenario_from_dict",
    "score_case",
    "summarize",
]
