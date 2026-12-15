"""Run adapters over RootBench cases and collect scores."""

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from .adapters import Adapter
from .engine import Simulator
from .scenario import Scenario
from .scoring import CaseResult, score_case


@dataclass
class Case:
    """One benchmark case: a graph, a stream of snapshots and the right answer."""

    name: str
    services: List[str]
    edges: List[Tuple[str, str]]
    fault_start: int
    answers: List[str]
    fault_type: str
    source: str
    snapshots: Callable[[], Iterable[Tuple[int, dict, List[dict]]]]  # (tick, metrics, events)
    tags: List[str] = field(default_factory=list)
    description: str = ""


def scenario_case(scenario: Scenario) -> Case:
    def snapshots() -> Iterator[Tuple[int, dict, List[dict]]]:
        sim = Simulator(scenario)
        for t in range(scenario.ticks):
            tick = sim.step(t)
            yield tick.tick, tick.metrics, tick.events

    return Case(
        name=scenario.name,
        services=list(scenario.services),
        edges=scenario.edge_pairs,
        fault_start=scenario.fault_start,
        answers=scenario.expected.answers,
        fault_type=scenario.expected.fault_type,
        source="simulated",
        snapshots=snapshots,
        tags=scenario.tags,
        description=scenario.description,
    )


def run_case(adapter: Adapter, case: Case) -> CaseResult:
    adapter.reset(case.services, case.edges)
    history = []
    for tick, metrics, events in case.snapshots():
        diagnosis = adapter.observe(tick, metrics, events)
        history.append(
            (tick, list(diagnosis.flagged), list(diagnosis.ranking), diagnosis.fault_type)
        )
    return score_case(
        case=case.name,
        adapter=adapter.name,
        source=case.source,
        fault_type=case.fault_type,
        answers=case.answers,
        fault_start=case.fault_start,
        edges=case.edges,
        history=history,
        tags=case.tags,
    )


def run(
    adapters: Sequence[Adapter],
    cases: Sequence[Case],
    progress: Optional[Callable[[str], None]] = None,
) -> List[CaseResult]:
    results = []
    for adapter in adapters:
        for case in cases:
            started = time.time()
            result = run_case(adapter, case)
            results.append(result)
            if progress:
                verdict = "✓" if result.ac(1) else "✗"
                progress(
                    f"{adapter.name:>8}  {verdict} {case.name:<40} top-1: {result.top1}"
                    f"  ({time.time() - started:.1f}s)"
                )
    return results
