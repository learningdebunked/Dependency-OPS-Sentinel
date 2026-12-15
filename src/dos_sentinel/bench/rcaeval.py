"""
Replay RCAEval failure cases through RootBench adapters.

RCAEval (Pham et al., WWW 2025, https://github.com/phamquiluan/RCAEval) publishes 735
failure cases recorded on real microservice systems (Online Boutique, Sock Shop, Train
Ticket) with injected CPU, memory, disk, network and code faults. Download it with their
tools (it is several GB), then point ``python -m dos_sentinel.bench run --rcaeval DIR``
at the folder.

Each case is ``<service>_<fault>/<n>/`` holding ``inject_time.txt`` (Unix seconds) and a
metrics CSV (``simple_data.csv``, ``data.csv`` or ``simple_metrics.csv``) with a ``time``
column and one column per ``<service>_<metric>``. This loader:

1. keeps the metrics DOS understands (throughput, errors, latency, CPU, memory), matched
   by suffix; anything missing for a service is filled with a constant;
2. averages them over ``step`` seconds, so a 20-minute case becomes ~80 snapshots;
3. **calibrates units**: RCAEval's raw units (CPU seconds, bytes, ...) differ from the
   simulated units DOS was trained on, so each series is shifted and scaled so that its
   pre-fault median and spread match those of the training data. Only data from before
   the fault is used, so no answer leaks in.

RCAEval doesn't ship call graphs; pass ``--edges`` with a JSON list of
``[caller, dependency]`` pairs for the system if you have one.
"""

import glob
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .runner import Case

FEATURES = ("rps", "error_rate", "latency_ms", "cpu_usage", "memory_usage")

# Metric-name suffixes in RCAEval files, most preferred first
ALIASES = {
    "rps": ("workload", "load", "rps", "qps", "requests"),
    "error_rate": ("error", "errors", "error_rate", "err"),
    "latency_ms": ("latency-90", "latency", "latency-50", "lat"),
    "cpu_usage": ("cpu",),
    "memory_usage": ("mem", "memory"),
}

# Median and interquartile range of each feature in the simulated training data
# (dos_sentinel.core.training.generate_dataset); calibrated series are mapped onto these.
TRAINING_MEDIAN = {
    "rps": 9.5,
    "error_rate": 0.0077,
    "latency_ms": 18.1,
    "cpu_usage": 14.5,
    "memory_usage": 23.8,
}
TRAINING_IQR = {
    "rps": 20.4,
    "error_rate": 0.0123,
    "latency_ms": 29.4,
    "cpu_usage": 3.7,
    "memory_usage": 1.8,
}
LIMITS = {
    "rps": (0.0, None),
    "error_rate": (0.0, 1.0),
    "latency_ms": (0.0, None),
    "cpu_usage": (0.0, 100.0),
    "memory_usage": (0.0, 100.0),
}

FAULT_TYPES = {
    "cpu": "resource",
    "mem": "resource",
    "disk": "resource",
    "socket": "resource",
    "delay": "network_latency",
    "loss": "network_latency",
}


@dataclass
class RCAEvalCase:
    name: str
    service: str
    fault: str
    path: Path


def find_cases(root: str) -> List[RCAEvalCase]:
    """Every case under ``root`` (any of RE1, RE2, RE3), sorted by name."""
    files = glob.glob(os.path.join(root, "**", "inject_time.txt"), recursive=True)
    cases = []
    for inject in sorted(files):
        folder = Path(inject).parent
        group = folder.parent.name  # <service>_<fault>[_<batch>]
        parts = group.split("_")
        if len(parts) < 2:
            continue
        service, fault = parts[0], parts[1]
        name = f"{folder.parent.parent.name}/{group}/{folder.name}".strip("/")
        cases.append(RCAEvalCase(name=name, service=service, fault=fault, path=folder))
    return cases


def _metrics_file(folder: Path) -> Optional[Path]:
    for name in ("simple_data.csv", "data.csv", "simple_metrics.csv"):
        if (folder / name).is_file():
            return folder / name
    return None


def _columns(columns: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """Map service -> feature -> column, using the most preferred alias present."""
    found: Dict[str, Dict[str, Tuple[int, str]]] = {}
    for column in columns:
        if column == "time" or "_" not in column:
            continue
        service, metric = column.split("_", 1)
        for feature, names in ALIASES.items():
            if metric in names:
                rank = names.index(metric)
                current = found.setdefault(service, {}).get(feature)
                if current is None or rank < current[0]:
                    found[service][feature] = (rank, column)
    return {s: {f: c for f, (_, c) in feats.items()} for s, feats in found.items()}


def load_case(
    case: RCAEvalCase,
    step: int = 15,
    window: int = 600,
    edges: Optional[List[Tuple[str, str]]] = None,
) -> Optional[Case]:
    """Turn one RCAEval case into a RootBench :class:`Case` (None if it can't be used)."""
    import pandas as pd

    path = _metrics_file(case.path)
    if path is None:
        return None
    inject = int((case.path / "inject_time.txt").read_text().split()[0])
    data = pd.read_csv(path)
    data = data.loc[:, [c for c in data.columns if c != "time.1"]]
    if "time" not in data:
        return None
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    data = data[(data["time"] >= inject - window) & (data["time"] < inject + window)]
    if data.empty:
        return None
    columns = _columns(list(data.columns))
    if case.service not in columns:
        return None
    services = sorted(columns)

    data = data.assign(bucket=((data["time"] - (inject - window)) // step).astype(int))
    grouped = data.groupby("bucket").mean(numeric_only=True)
    fault_tick = window // step
    normal = grouped[grouped.index < fault_tick]
    if len(normal) < 4:
        return None

    series: Dict[str, Dict[str, np.ndarray]] = {}
    for service in services:
        series[service] = {}
        for feature in FEATURES:
            column = columns[service].get(feature)
            if column is None:
                values = np.full(len(grouped), TRAINING_MEDIAN[feature])
            else:
                raw = grouped[column].to_numpy(dtype=float)
                before = normal[column].to_numpy(dtype=float)
                median = float(np.median(before))
                spread = float(np.subtract(*np.percentile(before, [75, 25])))
                spread = max(spread, 0.05 * abs(median), 1e-9)
                values = TRAINING_MEDIAN[feature] + (raw - median) / spread * TRAINING_IQR[feature]
            low, high = LIMITS[feature]
            series[service][feature] = np.clip(values, low, high)

    ticks = list(range(len(grouped)))
    known = set(services)
    graph = [(a, b) for a, b in (edges or []) if a in known and b in known]

    def snapshots():
        for i in ticks:
            yield i, {s: {f: float(series[s][f][i]) for f in FEATURES} for s in services}, []

    return Case(
        name=f"rcaeval/{case.name}",
        services=services,
        edges=graph,
        fault_start=fault_tick,
        answers=[case.service],
        fault_type=FAULT_TYPES.get(
            case.fault, "code_change" if case.fault.startswith("f") else case.fault
        ),
        source="rcaeval",
        snapshots=snapshots,
        tags=[case.fault],
    )


def load_cases(
    root: str,
    step: int = 15,
    window: int = 600,
    edges: Optional[List[Tuple[str, str]]] = None,
    limit: Optional[int] = None,
) -> Tuple[List[Case], int]:
    """Load usable cases under ``root``; also return how many were skipped."""
    cases, skipped = [], 0
    for found in find_cases(root)[: limit or None]:
        case = load_case(found, step=step, window=window, edges=edges)
        if case is None:
            skipped += 1
        else:
            cases.append(case)
    return cases, skipped
