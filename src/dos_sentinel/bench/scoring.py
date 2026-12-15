"""
Scoring for RootBench.

For each case the runner records the adapter's answer at the first tick after the fault
where it flagged anything (what an on-call engineer would see first), or its last answer if
it never flagged anything. From that:

- **AC@k**: 1 if an accepted root cause is in the top k of the ranking.
- **Avg@5**: mean of AC@1..AC@5.
- **Detected / time to detect**: whether, and how many ticks after the fault started, the
  adapter first flagged anything.
- **False alarms**: whether it flagged anything before the fault started.
- **Blamed a victim**: its top answer was a service that only suffered because it depends,
  directly or not, on the real root cause.
"""

from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class CaseResult:
    case: str
    adapter: str
    source: str  # "simulated" or "rcaeval"
    fault_type: str
    answers: List[str]
    fault_start: int
    ranking: List[str]
    rank: Optional[int]  # 1-based position of the first accepted answer, None if absent
    detected_tick: Optional[int]
    false_alarm_ticks: int
    blamed_victim: bool
    predicted_type: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    @property
    def top1(self) -> Optional[str]:
        return self.ranking[0] if self.ranking else None

    def ac(self, k: int) -> float:
        return 1.0 if self.rank is not None and self.rank <= k else 0.0

    @property
    def avg5(self) -> float:
        return mean(self.ac(k) for k in range(1, 6))

    @property
    def detected(self) -> bool:
        return self.detected_tick is not None

    @property
    def time_to_detect(self) -> Optional[int]:
        return None if self.detected_tick is None else self.detected_tick - self.fault_start

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            top1=self.top1,
            ac1=self.ac(1),
            ac3=self.ac(3),
            avg5=self.avg5,
            time_to_detect=self.time_to_detect,
        )
        return data


def victims(root_cause: str, edges: Sequence[Tuple[str, str]]) -> set:
    """Services that depend, directly or not, on ``root_cause`` (a service or an edge)."""
    if "->" in root_cause:
        caller, _ = root_cause.split("->")
        start = {caller}
        found = {caller}
    else:
        start = {root_cause}
        found = set()
    frontier = set(start)
    while frontier:
        callers = {a for a, b in edges if b in frontier} - found
        found |= callers
        frontier = callers
    return found


def score_case(
    *,
    case: str,
    adapter: str,
    source: str,
    fault_type: str,
    answers: List[str],
    fault_start: int,
    edges: Sequence[Tuple[str, str]],
    history: List[Tuple[int, List[str], List[str], Optional[str]]],
    tags: Optional[List[str]] = None,
) -> CaseResult:
    """``history`` holds (tick, flagged, ranking, fault_type) for every tick."""
    false_alarms = sum(1 for tick, flagged, _, _ in history if tick < fault_start and flagged)
    detected = next(
        ((t, r, ft) for t, flagged, r, ft in history if t >= fault_start and flagged), None
    )
    if detected:
        detected_tick, ranking, predicted = detected
    else:
        detected_tick = None
        _, _, ranking, predicted = history[-1] if history else (0, [], [], None)
    rank = next((i + 1 for i, name in enumerate(ranking) if name in answers), None)
    harmed = set().union(*(victims(a, edges) for a in answers)) if answers else set()
    blamed_victim = bool(ranking) and detected_tick is not None and ranking[0] in harmed
    return CaseResult(
        case=case,
        adapter=adapter,
        source=source,
        fault_type=fault_type,
        answers=list(answers),
        fault_start=fault_start,
        ranking=list(ranking),
        rank=rank,
        detected_tick=detected_tick,
        false_alarm_ticks=false_alarms,
        blamed_victim=blamed_victim,
        predicted_type=predicted,
        tags=list(tags or []),
    )


def summarize(results: List[CaseResult]) -> Dict[str, float]:
    if not results:
        return {"cases": 0}
    detected = [r for r in results if r.detected]
    return {
        "cases": len(results),
        "ac1": mean(r.ac(1) for r in results),
        "ac3": mean(r.ac(3) for r in results),
        "avg5": mean(r.avg5 for r in results),
        "detection_rate": len(detected) / len(results),
        "mean_time_to_detect": mean(r.time_to_detect for r in detected) if detected else None,
        "false_alarm_rate": mean(1.0 if r.false_alarm_ticks else 0.0 for r in results),
        "victim_rate": mean(1.0 if r.blamed_victim else 0.0 for r in results),
    }
