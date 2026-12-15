"""
Adapters connect a root-cause tool to RootBench.

An adapter is told the service graph once per case, then sees one snapshot per tick
(per-service metrics plus any change events) and answers with a :class:`Diagnosis`:
which services look anomalous right now, and its ranking of likely root causes. A ranking
entry is a service name or, for a broken link, ``"caller->dependency"``.

To benchmark another tool, subclass :class:`Adapter` (see ``docs/ROOTBENCH.md``).
"""

import json
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

Metrics = Dict[str, Dict[str, float]]


@dataclass
class Diagnosis:
    flagged: List[str] = field(default_factory=list)  # anomalous right now; empty = all clear
    ranking: List[str] = field(default_factory=list)  # most likely root cause first
    fault_type: Optional[str] = None  # code_change, config_change, scale_down, network_latency


class Adapter:
    """Base class: override :meth:`reset` and :meth:`observe`."""

    name = "adapter"

    def reset(self, services: Sequence[str], edges: Sequence[Tuple[str, str]]) -> None:
        """Start a new case with this service graph (edges are caller -> dependency)."""

    def observe(self, tick: int, metrics: Metrics, events: List[dict]) -> Diagnosis:
        raise NotImplementedError


class RandomBaseline(Adapter):
    """Flags nothing until the fault starts, then ranks services at random: the floor."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, services, edges):
        self.services = list(services)
        self.rng = random.Random(self.seed)

    def observe(self, tick, metrics, events):
        ranking = self.services[:]
        self.rng.shuffle(ranking)
        return Diagnosis(flagged=[], ranking=ranking)


class ZScoreBaseline(Adapter):
    """
    The simplest sensible detector: learn each service's normal mean and spread during a
    warm-up, then flag services whose latency, error rate or CPU moves more than
    ``threshold`` standard deviations, and blame the one that moved most.
    """

    name = "z-score"

    def __init__(self, warmup: int = 10, threshold: float = 6.0):
        self.warmup = warmup
        self.threshold = threshold

    def reset(self, services, edges):
        self.services = list(services)
        self.history: List[np.ndarray] = []

    def observe(self, tick, metrics, events):
        keys = ("latency_ms", "error_rate", "cpu_usage")
        x = np.array([[metrics[s][k] for k in keys] for s in self.services], dtype=float)
        if len(self.history) < self.warmup:
            self.history.append(x)
            return Diagnosis(ranking=list(self.services))
        base = np.stack(self.history)
        mean, std = base.mean(axis=0), base.std(axis=0)
        # floor the spread at 5% of the mean (or a small constant) so flat series don't explode
        std = np.maximum(std, np.maximum(0.05 * np.abs(mean), 1e-3))
        score = (np.abs(x - mean) / std).max(axis=1)
        order = np.argsort(-score)
        flagged = [self.services[i] for i in order if score[i] > self.threshold]
        return Diagnosis(flagged=flagged, ranking=[self.services[i] for i in order])


class DOSAdapter(Adapter):
    """
    Dependency Ops Sentinel, run in-process from a trained checkpoint.

    With ``calibrate=True`` (adapter name ``dos-calibrated``) the adapter first watches
    ``warmup`` snapshots without scoring them, then maps each service's metrics so that
    their median and spread over that warm-up match the data the model was trained on.
    That tests whether DOS's ranking works once its inputs are in a familiar range; it only
    uses data seen before the snapshot being scored.
    """

    name = "dos"

    def __init__(
        self,
        checkpoint: Union[str, Path] = "models/anomaly_detection.pt",
        min_anomaly_score: Optional[float] = None,
        calibrate: bool = False,
        warmup: int = 10,
    ):
        self.calibrate = calibrate
        self.warmup = warmup
        if calibrate:
            self.name = "dos-calibrated"
        from dos_sentinel.core.training import FEATURES, load_checkpoint

        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(
                f"No trained model at {path}. Train one with `python scripts/train_analyzer.py`."
            )
        base, info = load_checkpoint(path)
        self.features = info["features"]
        if self.features != FEATURES:
            raise ValueError(f"checkpoint features {self.features} != {FEATURES}")
        self.base = base
        if min_anomaly_score is None:
            from dos_sentinel.config import get_config

            min_anomaly_score = get_config().ml_models.analyzer.min_anomaly_score
        self.min_anomaly_score = min_anomaly_score

    def reset(self, services, edges):
        import torch

        from dos_sentinel.core.analyzer import DependencyGraphAnalyzer

        self.services = list(services)
        index = {name: i for i, name in enumerate(self.services)}
        pairs = sorted({(a, b) for a, b in edges})
        self.edge_index = (
            torch.tensor([[index[a], index[b]] for a, b in pairs], dtype=torch.long)
            .t()
            .contiguous()
            if pairs
            else torch.empty((2, 0), dtype=torch.long)
        )
        b = self.base
        self.analyzer = DependencyGraphAnalyzer(
            num_nodes=len(self.services),
            input_dim=b.input_dim,
            hidden_dim=b.scorer.in_features,
            window_size=b.window_size,
            alpha=b.alpha,
            use_specialized_gat=b.use_specialized_gat,
            min_anomaly_score=self.min_anomaly_score,
        )
        self.analyzer.load_state_dict(b.state_dict())
        self.analyzer.eval()
        self.seen: List[np.ndarray] = []
        self.scale: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def _calibrated(self, raw: np.ndarray) -> Optional[np.ndarray]:
        from .rcaeval import LIMITS, TRAINING_IQR, TRAINING_MEDIAN

        if self.scale is None:
            self.seen.append(raw)
            if len(self.seen) < self.warmup:
                return None
            history = np.stack(self.seen)
            median = np.median(history, axis=0)
            iqr = np.subtract(*np.percentile(history, [75, 25], axis=0))
            spread = np.maximum(iqr, np.maximum(0.05 * np.abs(median), 1e-6))
            target_median = np.array([TRAINING_MEDIAN[f] for f in self.features])
            target_iqr = np.array([TRAINING_IQR[f] for f in self.features])
            self.scale = (median, spread, target_median, target_iqr)
            return None
        median, spread, target_median, target_iqr = self.scale
        x = target_median + (raw - median) / spread * target_iqr
        low = np.array([LIMITS[f][0] for f in self.features])
        high = np.array(
            [LIMITS[f][1] if LIMITS[f][1] is not None else np.inf for f in self.features]
        )
        return np.clip(x, low, high)

    def observe(self, tick, metrics, events):
        import torch

        raw = np.array([[metrics[s][f] for f in self.features] for s in self.services], dtype=float)
        if self.calibrate:
            values = self._calibrated(raw)
            if values is None:
                return Diagnosis(ranking=list(self.services))
        else:
            values = raw
        x = torch.tensor(values, dtype=torch.float32)
        with torch.no_grad():
            result = self.analyzer(x, self.edge_index)
        scores = result["scores"].tolist()
        flags = result["is_anomaly"].tolist()
        # Same reporting rule as POST /analyze: only flagged services are named as causes
        causes = [self.services[int(n)] for n, _ in result["root_causes"] if flags[int(n)]]
        flagged_by_score = sorted(
            (s for s, f in zip(self.services, flags) if f),
            key=lambda s: -scores[self.services.index(s)],
        )
        for name in flagged_by_score:
            if name not in causes:
                causes.append(name)
        # Rank the rest by anomaly score so top-k accuracy is always defined
        rest = sorted(
            (s for s in self.services if s not in causes),
            key=lambda s: -scores[self.services.index(s)],
        )
        return Diagnosis(flagged=flagged_by_score, ranking=causes + rest)


class HTTPAdapter(Adapter):
    """Any server that speaks DOS's ``POST /analyze`` API, such as a running DOS."""

    name = "http"

    def __init__(self, url: str = "http://localhost:8000", api_key: Optional[str] = None):
        self.url = url.rstrip("/")
        self.api_key = api_key

    def reset(self, services, edges):
        self.services = list(services)
        self.edges = [list(e) for e in edges]

    def observe(self, tick, metrics, events):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        body = json.dumps({"metrics": metrics, "edges": self.edges}).encode()
        request = urllib.request.Request(self.url + "/analyze", data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read())
        scores = {s["name"]: s["anomaly_score"] for s in result["services"]}
        flagged = [s["name"] for s in result["services"] if s["is_anomaly"]]
        causes = [rc["service"] for rc in result["root_causes"]]
        rest = sorted((s for s in self.services if s not in causes), key=lambda s: -scores[s])
        return Diagnosis(flagged=flagged, ranking=causes + rest)


ADAPTERS = {
    "dos": DOSAdapter,
    "dos-calibrated": lambda **kw: DOSAdapter(calibrate=True, **kw),
    "z-score": ZScoreBaseline,
    "random": RandomBaseline,
    "http": HTTPAdapter,
}
