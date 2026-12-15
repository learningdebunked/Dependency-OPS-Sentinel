"""
A one-minute demo: break one service and watch DOS name it as the root cause.

It simulates a small shop whose failures spread the way real ones do: when a
dependency slows down or starts failing, every service that calls it gets slower
and sees errors too. After a healthy warm-up, a bad deploy hits ``payments``.
Every tick the demo sends a snapshot of all services to ``POST /analyze`` and
mirrors the metrics to the live dashboard, then reports whether DOS blamed
the right service.

Run the API first (with a trained model, see ``scripts/train_analyzer.py``)::

    python -m dos_sentinel.demo --api http://localhost:8000

or everything at once with ``docker compose --profile demo up``.
"""

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# caller -> dependencies; a failure in a dependency spreads to its callers
DEPENDENCIES: Dict[str, List[str]] = {
    "gateway": ["auth", "orders"],
    "auth": [],
    "orders": ["payments", "inventory"],
    "payments": ["db"],
    "inventory": ["db"],
    "db": [],
}
SERVICES = list(DEPENDENCIES)
EDGES = [[caller, dep] for caller, deps in DEPENDENCIES.items() for dep in deps]


@dataclass
class Profile:
    share: float  # fraction of gateway traffic that reaches this service
    latency_ms: float  # own processing time
    error_rate: float  # own failure rate
    cpu_base: float  # CPU % when idle
    cpu_per_rps: float
    memory: float  # memory %


PROFILES = {
    "gateway": Profile(1.0, 6, 0.002, 8, 0.05, 22),
    "auth": Profile(0.9, 4, 0.001, 7, 0.04, 20),
    "orders": Profile(0.5, 8, 0.002, 9, 0.06, 24),
    "payments": Profile(0.3, 9, 0.002, 8, 0.06, 23),
    "inventory": Profile(0.4, 5, 0.001, 8, 0.05, 21),
    "db": Profile(0.7, 3, 0.001, 10, 0.05, 26),
}


@dataclass
class Fault:
    service: str
    start: int
    error_rate: float = 0.25  # the bad deploy fails a quarter of requests
    latency_factor: float = 8.0  # and handles each one eight times slower
    cpu_add: float = 20.0


class ShopSimulator:
    """Six services whose latency and errors propagate from dependencies to callers."""

    def __init__(self, fault: Fault, seed: int = 7, base_rps: float = 120.0):
        self.fault = fault
        self.rng = np.random.default_rng(seed)
        self.base_rps = base_rps

    def snapshot(self, tick: int) -> Dict[str, Dict[str, float]]:
        rps_total = self.base_rps * (1 + 0.1 * math.sin(tick / 6)) * self.rng.normal(1, 0.03)
        broken = tick >= self.fault.start
        result: Dict[str, Dict[str, float]] = {}

        def visit(name: str) -> Tuple[float, float]:
            """Return (latency_ms, error_rate) as seen by a caller of ``name``."""
            if name in result:
                return result[name]["latency_ms"], result[name]["error_rate"]
            p = PROFILES[name]
            latency = p.latency_ms * self.rng.normal(1, 0.05)
            errors = p.error_rate * self.rng.uniform(0.5, 1.5)
            cpu_extra = 0.0
            if broken and name == self.fault.service:
                latency *= self.fault.latency_factor
                errors = self.fault.error_rate * self.rng.uniform(0.9, 1.1)
                cpu_extra = self.fault.cpu_add
            ok = 1 - errors
            for dep in DEPENDENCIES[name]:
                dep_latency, dep_errors = visit(dep)
                latency += dep_latency  # calls are made one after another
                ok *= 1 - dep_errors
            rps = rps_total * p.share
            result[name] = {
                "rps": round(rps, 2),
                "error_rate": round(min(1.0, 1 - ok), 4),
                "latency_ms": round(latency, 2),
                "cpu_usage": round(
                    min(
                        100.0,
                        p.cpu_base + p.cpu_per_rps * rps + cpu_extra + self.rng.normal(0, 0.5),
                    ),
                    2,
                ),
                "memory_usage": round(p.memory + self.rng.normal(0, 0.3), 2),
            }
            return result[name]["latency_ms"], result[name]["error_rate"]

        for service in SERVICES:
            visit(service)
        return result


def _post(api: str, path: str, payload: dict, api_key: Optional[str]) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(
        api.rstrip("/") + path, data=json.dumps(payload).encode(), headers=headers
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read() or b"{}")


def _get(api: str, path: str) -> dict:
    with urllib.request.urlopen(api.rstrip("/") + path, timeout=5) as response:
        return json.loads(response.read())


def _wait_for_api(api: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while True:
        try:
            return _get(api, "/health")
        except (urllib.error.URLError, ConnectionError, OSError):
            if time.time() > deadline:
                raise SystemExit(f"API at {api} did not answer within {timeout:.0f}s")
            time.sleep(1)


def _dashboard_view(metrics: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """The dashboard shows latency as ``latency`` and the error rate in percent."""
    return {
        name: {
            "cpu_usage": m["cpu_usage"],
            "memory_usage": m["memory_usage"],
            "latency": m["latency_ms"],
            "error_rate": round(m["error_rate"] * 100, 2),
        }
        for name, m in metrics.items()
    }


def run(
    api: str,
    fault_service: str = "payments",
    healthy_ticks: int = 20,
    max_ticks: int = 60,
    interval: float = 1.0,
    api_key: Optional[str] = None,
    dashboard: bool = True,
    seed: int = 7,
    linger: float = 0.0,
) -> dict:
    """Run the scenario against a DOS API and return what happened."""
    fault = Fault(fault_service, start=healthy_ticks)
    sim = ShopSimulator(fault, seed=seed)

    def tell_dashboard(message: dict) -> None:
        if dashboard:
            try:
                _post(api, "/broadcast", message, api_key)
            except Exception:  # the dashboard is optional
                pass

    def log(text: str, level: str = "info") -> None:
        print(text, flush=True)
        tell_dashboard({"type": "log", "message": text, "level": level})

    log(f"Shop with {len(SERVICES)} services: {', '.join(SERVICES)}")
    log(f"Healthy for {healthy_ticks} ticks, then a bad deploy hits '{fault_service}'.")

    detected_at = None
    blamed = None
    response: dict = {}
    for tick in range(max_ticks):
        metrics = sim.snapshot(tick)
        if tick == fault.start:
            log(f"💥 tick {tick}: deploying a broken version of {fault_service}", "warning")
        tell_dashboard({"type": "metrics", "services": _dashboard_view(metrics)})
        response = _post(api, "/analyze", {"metrics": metrics, "edges": EDGES}, api_key)

        flagged = [s["name"] for s in response["services"] if s["is_anomaly"]]
        if flagged and response["root_causes"]:
            top = response["root_causes"][0]["service"]
            if tick < fault.start:
                log(f"⚠️ tick {tick}: false alarm on {', '.join(flagged)}", "warning")
            else:
                detected_at, blamed = tick, top
                tell_dashboard(
                    {
                        "type": "incident",
                        "incident": {
                            "type": "root cause found by DOS",
                            "service": top,
                            "duration": 0,
                        },
                    }
                )
                others = [s for s in flagged if s != top]
                log(
                    f"🔍 tick {tick}: DOS flags {', '.join(flagged)} "
                    f"and names {top} as the root cause"
                    + (f" ({', '.join(others)} are affected)" if others else ""),
                    "success" if top == fault_service else "warning",
                )
                break
        if interval:
            time.sleep(interval)

    outcome = {
        "fault_service": fault_service,
        "fault_tick": fault.start,
        "detected_tick": detected_at,
        "root_cause": blamed,
        "correct": blamed == fault_service,
        "model_trained": response.get("model_trained"),
        "severity": response.get("severity"),
    }
    if blamed is None:
        log(f"❌ DOS did not flag anything within {max_ticks} ticks", "error")
    elif outcome["correct"]:
        delay = detected_at - fault.start
        log(
            f"✅ Correct: the root cause is {fault_service}, found {delay} tick(s) after the deploy"
        )
    else:
        log(f"❌ Wrong: DOS blamed {blamed}, but the broken service was {fault_service}", "error")

    # Keep the broken system on the dashboard for a while so people can look around
    tick = (detected_at if detected_at is not None else max_ticks) + 1
    until = time.time() + linger
    while dashboard and time.time() < until:
        tell_dashboard({"type": "metrics", "services": _dashboard_view(sim.snapshot(tick))})
        tick += 1
        time.sleep(max(interval, 1.0))
    return outcome


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Break one service and see whether DOS finds it.")
    parser.add_argument("--api", default=os.environ.get("DOS_API_URL", "http://localhost:8000"))
    parser.add_argument("--service", default="payments", choices=SERVICES, help="service to break")
    parser.add_argument("--healthy-ticks", type=int, default=20)
    parser.add_argument("--max-ticks", type=int, default=60)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between snapshots")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait", type=float, default=120, help="seconds to wait for the API")
    parser.add_argument(
        "--dashboard-url",
        default=os.environ.get("DOS_DASHBOARD_URL"),
        help="where people open the dashboard, if not at --api (e.g. inside Docker)",
    )
    parser.add_argument("--no-dashboard", action="store_true", help="don't mirror to the dashboard")
    parser.add_argument("--json", action="store_true", help="print the outcome as JSON")
    parser.add_argument(
        "--linger",
        type=float,
        default=0,
        help="seconds to keep streaming the broken system to the dashboard afterwards",
    )
    args = parser.parse_args(argv)

    if args.healthy_ticks < 12:
        parser.error("--healthy-ticks must be at least 12: DOS needs about 10 snapshots of warm-up")
    health = _wait_for_api(args.api, args.wait)
    if not health.get("model_trained"):
        print(
            "⚠️ The API has no trained model, so its scores are meaningless. "
            "Run scripts/train_analyzer.py first.",
            file=sys.stderr,
        )
    dashboard_url = (args.dashboard_url or args.api).rstrip("/") + "/"
    print(f"Open the dashboard to watch: {dashboard_url}\n", flush=True)

    outcome = run(
        args.api,
        fault_service=args.service,
        healthy_ticks=args.healthy_ticks,
        max_ticks=args.max_ticks,
        interval=args.interval,
        api_key=os.environ.get("AUTH_API_KEY") or None,
        dashboard=not args.no_dashboard,
        seed=args.seed,
        linger=args.linger,
    )
    if args.json:
        print(json.dumps(outcome))
    return 0 if outcome["correct"] else 1


if __name__ == "__main__":
    sys.exit(main())
