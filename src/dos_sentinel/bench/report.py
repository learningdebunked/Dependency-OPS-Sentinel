"""Markdown and JSON reports for RootBench results."""

import json
from typing import Dict, List

from .scoring import CaseResult, summarize


def _pct(value) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def summary_table(results: List[CaseResult]) -> str:
    adapters = list(dict.fromkeys(r.adapter for r in results))
    sources = list(dict.fromkeys(r.source for r in results))
    lines = [
        "| Tool | Cases | AC@1 | AC@3 | Avg@5 | Detected | Ticks to detect | False alarms | Blamed a victim |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for source in sources:
        for adapter in adapters:
            subset = [r for r in results if r.adapter == adapter and r.source == source]
            if not subset:
                continue
            s = summarize(subset)
            ttd = "–" if s["mean_time_to_detect"] is None else f"{s['mean_time_to_detect']:.1f}"
            label = adapter if len(sources) == 1 else f"{adapter} ({source})"
            lines.append(
                f"| {label} | {s['cases']} | {_pct(s['ac1'])} | {_pct(s['ac3'])} "
                f"| {_pct(s['avg5'])} | {_pct(s['detection_rate'])} | {ttd} "
                f"| {_pct(s['false_alarm_rate'])} | {_pct(s['victim_rate'])} |"
            )
    return "\n".join(lines)


def case_table(results: List[CaseResult]) -> str:
    adapters = list(dict.fromkeys(r.adapter for r in results))
    by_case: Dict[str, Dict[str, CaseResult]] = {}
    for r in results:
        by_case.setdefault(r.case, {})[r.adapter] = r
    lines = [
        "| Case | Fault | Root cause | " + " | ".join(adapters) + " |",
        "|---|---|---|" + "---|" * len(adapters),
    ]
    for case, per_adapter in by_case.items():
        first = next(iter(per_adapter.values()))
        cells = []
        for adapter in adapters:
            r = per_adapter.get(adapter)
            if r is None:
                cells.append("")
                continue
            mark = "✅" if r.ac(1) else ("🟡" if r.ac(3) else "❌")
            note = r.top1 or "–"
            if not r.detected:
                note += ", not detected"
            elif r.false_alarm_ticks:
                note += ", false alarm"
            cells.append(f"{mark} {note}")
        lines.append(
            f"| {case} | {first.fault_type} | {first.answers[0]} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def markdown(results: List[CaseResult]) -> str:
    return (
        summary_table(results)
        + "\n\n"
        + "✅ right at first alert · 🟡 in the top 3 · ❌ wrong\n\n"
        + case_table(results)
        + "\n"
    )


def to_json(results: List[CaseResult]) -> str:
    adapters = list(dict.fromkeys(r.adapter for r in results))
    return json.dumps(
        {
            "summary": {a: summarize([r for r in results if r.adapter == a]) for a in adapters},
            "cases": [r.to_dict() for r in results],
        },
        indent=2,
    )
