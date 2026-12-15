"""Tests for RootBench (dos_sentinel.bench)."""

import json

import numpy as np
import pytest

from dos_sentinel.bench import (
    Diagnosis,
    RandomBaseline,
    Simulator,
    ZScoreBaseline,
)
from dos_sentinel.bench import __main__ as cli
from dos_sentinel.bench import (
    load_suite,
    run_case,
    scenario_case,
    scenario_from_dict,
    score_case,
    summarize,
)
from dos_sentinel.bench.rcaeval import load_cases
from dos_sentinel.bench.scoring import victims


def _scenario(fault: dict, expected: dict, **extra) -> "object":
    data = {
        "name": "t",
        "traffic": {"entry": "a", "rps": 100},
        "ticks": 40,
        "services": {
            "a": {"replicas": 2, "capacity_rps": 100},
            "b": {"replicas": 2, "capacity_rps": 100},
            "c": {"replicas": 2, "capacity_rps": 100},
            "d": {"replicas": 2, "capacity_rps": 100},
        },
        "edges": ["a -> b", "b -> c", "a -> d"],
        "faults": [{"start": 20, **fault}],
        "expected": expected,
        **extra,
    }
    return scenario_from_dict(data)


def _mean(ticks, service, metric, window):
    return float(np.mean([t.metrics[service][metric] for t in ticks[window]]))


BEFORE, AFTER = slice(10, 20), slice(25, 35)


def test_builtin_suite_loads_and_is_valid():
    suite = load_suite()
    assert len(suite) >= 10
    names = [s.name for s in suite]
    assert len(names) == len(set(names))
    assert {s.expected.fault_type for s in suite} == {
        "code_change",
        "config_change",
        "scale_down",
        "network_latency",
    }


def test_simulation_is_deterministic_for_a_seed():
    scenario = load_suite()[0]
    first = [t.metrics for t in Simulator(scenario).run()]
    second = [t.metrics for t in Simulator(scenario).run()]
    assert first == second


def test_code_change_spreads_to_callers_only_and_emits_a_deploy_event():
    s = _scenario(
        {"type": "code_change", "target": "c", "error_rate": 0.3, "latency_factor": 6},
        {"root_cause": "c", "fault_type": "code_change"},
    )
    ticks = Simulator(s).run()
    for name in ("c", "b", "a"):  # c and everything that calls it
        assert _mean(ticks, name, "latency_ms", AFTER) > 1.3 * _mean(
            ticks, name, "latency_ms", BEFORE
        )
        assert _mean(ticks, name, "error_rate", AFTER) > 0.2
    assert _mean(ticks, "d", "error_rate", AFTER) < 0.02
    events = [e for t in ticks for e in t.events]
    assert events == [
        {"tick": 20, "type": "deploy", "service": "c", "details": events[0]["details"]}
    ]


def test_scale_down_saturates_the_service():
    s = _scenario(
        {"type": "scale_down", "target": "b", "replicas": 1},
        {"root_cause": "b", "fault_type": "scale_down"},
        traffic={"entry": "a", "rps": 150},
    )
    ticks = Simulator(s).run()
    assert _mean(ticks, "b", "cpu_usage", AFTER) > _mean(ticks, "b", "cpu_usage", BEFORE) + 20
    assert _mean(ticks, "b", "error_rate", AFTER) > 0.2  # past capacity, requests are dropped
    assert _mean(ticks, "b", "latency_ms", AFTER) > _mean(ticks, "b", "latency_ms", BEFORE)
    assert ticks[20].events[0]["details"] == {"replicas_from": 2, "replicas_to": 1}


def test_network_fault_slows_the_caller_not_the_dependency():
    s = _scenario(
        {"type": "network_latency", "target": "a->b", "latency_ms": 100},
        {"root_cause": "a->b", "fault_type": "network_latency"},
    )
    ticks = Simulator(s).run()
    assert _mean(ticks, "a", "latency_ms", AFTER) > _mean(ticks, "a", "latency_ms", BEFORE) + 80
    assert _mean(ticks, "b", "latency_ms", AFTER) == pytest.approx(
        _mean(ticks, "b", "latency_ms", BEFORE), rel=0.15
    )
    assert ticks[25].edges["a->b"]["latency_ms"] > 100
    assert not any(t.events for t in ticks)  # nobody announces a network problem


def test_retries_multiply_load_on_the_dependency():
    s = _scenario(
        {"type": "config_change", "target": "b", "timeout_ms": 5, "retries": 3},
        {"root_cause": "b", "fault_type": "config_change"},
    )
    ticks = Simulator(s).run()
    assert _mean(ticks, "c", "rps", AFTER) > 1.5 * _mean(ticks, "c", "rps", BEFORE)


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "code_change", "target": "nope"},
        {"type": "network_latency", "target": "b->a"},
        {"type": "teleport", "target": "a"},
        {"type": "scale_down", "target": "a", "replicas": 1, "colour": "red"},
    ],
)
def test_invalid_faults_are_rejected(bad):
    with pytest.raises(ValueError):
        _scenario(bad, {"root_cause": "a", "fault_type": "code_change"})


def test_dependency_cycles_are_rejected():
    with pytest.raises(ValueError, match="cycle"):
        scenario_from_dict(
            {
                "name": "loop",
                "traffic": {"entry": "a"},
                "services": {"a": {}, "b": {}},
                "edges": ["a -> b", "b -> a"],
                "faults": [{"type": "code_change", "target": "a", "start": 5}],
                "expected": {"root_cause": "a", "fault_type": "code_change"},
            }
        )


def test_victims_are_everything_upstream():
    edges = [("a", "b"), ("b", "c"), ("a", "d")]
    assert victims("c", edges) == {"a", "b"}
    assert victims("b->c", edges) == {"a", "b"}
    assert victims("d", edges) == {"a"}


def test_scoring_uses_the_first_alert_after_the_fault():
    history = [
        (0, [], ["x"], None),
        (1, ["b"], ["b", "a"], None),  # false alarm before the fault
        (5, [], ["a"], None),
        (6, ["a"], ["a", "c"], None),  # first alert after the fault: blames a victim
        (7, ["c"], ["c", "a"], None),
    ]
    r = score_case(
        case="t",
        adapter="x",
        source="simulated",
        fault_type="code_change",
        answers=["c"],
        fault_start=5,
        edges=[("a", "b"), ("b", "c")],
        history=history,
    )
    assert r.detected_tick == 6 and r.time_to_detect == 1
    assert r.false_alarm_ticks == 1
    assert r.rank == 2 and r.ac(1) == 0 and r.ac(3) == 1
    assert r.avg5 == pytest.approx(0.8)
    assert r.blamed_victim


def test_z_score_baseline_finds_a_clear_fault():
    scenario = load_suite()[0]  # payments bad deploy
    result = run_case(ZScoreBaseline(), scenario_case(scenario))
    assert result.detected and result.false_alarm_ticks == 0
    assert result.top1 == scenario.expected.root_cause


def test_random_baseline_never_detects():
    result = run_case(RandomBaseline(), scenario_case(load_suite()[0]))
    assert not result.detected
    assert sorted(result.ranking) == sorted(load_suite()[0].services)
    assert summarize([result])["detection_rate"] == 0


def test_cli_runs_baselines_and_writes_reports(tmp_path, capsys):
    out_json, out_md = tmp_path / "r.json", tmp_path / "r.md"
    code = cli.main(
        [
            "run",
            "--adapter",
            "z-score",
            "--adapter",
            "random",
            "--scenarios",
            str(
                load_suite.__globals__["builtin_scenario_dir"]()
                / "01-shop-payments-bad-deploy.yaml"
            ),
            "--quiet",
            "--json",
            str(out_json),
            "--markdown",
            str(out_md),
        ]
    )
    assert code == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(data["summary"]) == {"z-score", "random"}
    assert "| z-score | 1 | 100%" in out_md.read_text(encoding="utf-8")


def _write_rcaeval_case(root, service="cart", fault="cpu", n=1, inject=1_700_000_600):
    folder = root / "RE1-OB" / f"{service}_{fault}" / str(n)
    folder.mkdir(parents=True)
    (folder / "inject_time.txt").write_text(f"{inject}\n")
    rng = np.random.default_rng(n)
    rows = ["time,cart_cpu,cart_mem,cart_latency-90,frontend_cpu,frontend_latency-90,unrelated"]
    for t in range(inject - 600, inject + 600):
        broken = t >= inject
        cart_cpu = 0.2 + rng.normal(0, 0.01) + (0.6 if broken else 0)
        cart_lat = 0.010 + rng.normal(0, 0.001) + (0.05 if broken else 0)
        front_lat = 0.030 + rng.normal(0, 0.002) + (0.05 if broken else 0)
        rows.append(
            f"{t},{cart_cpu},{5e8 + rng.normal(0, 1e6)},{cart_lat},"
            f"{0.3 + rng.normal(0, 0.01)},{front_lat},1"
        )
    (folder / "data.csv").write_text("\n".join(rows))
    return folder


def test_rcaeval_cases_load_and_calibrate(tmp_path):
    _write_rcaeval_case(tmp_path)
    cases, skipped = load_cases(str(tmp_path), edges=[("frontend", "cart")])
    assert skipped == 0 and len(cases) == 1
    case = cases[0]
    assert case.services == ["cart", "frontend"]
    assert case.answers == ["cart"] and case.fault_type == "resource"
    assert case.edges == [("frontend", "cart")]
    snapshots = list(case.snapshots())
    assert len(snapshots) == 80 and case.fault_start == 40
    before = np.median([m["cart"]["cpu_usage"] for _, m, _ in snapshots[:40]])
    after = np.median([m["cart"]["cpu_usage"] for _, m, _ in snapshots[40:]])
    assert before == pytest.approx(14.5, abs=1.0)  # mapped onto the training range
    assert after > before + 20
    assert all(0 <= m["cart"]["memory_usage"] <= 100 for _, m, _ in snapshots)


def test_rcaeval_replay_scores_a_baseline(tmp_path):
    _write_rcaeval_case(tmp_path)
    cases, _ = load_cases(str(tmp_path))
    result = run_case(ZScoreBaseline(), cases[0])
    assert result.source == "rcaeval"
    assert result.top1 == "cart"


def test_rcaeval_skips_cases_without_the_root_cause_service(tmp_path):
    _write_rcaeval_case(tmp_path, service="checkout")
    cases, skipped = load_cases(str(tmp_path))
    assert cases == [] and skipped == 1


class _Echo:
    """An adapter written by someone else: only needs reset() and observe()."""

    name = "echo"

    def reset(self, services, edges):
        self.services = services

    def observe(self, tick, metrics, events):
        worst = max(self.services, key=lambda s: metrics[s]["error_rate"])
        flagged = [worst] if metrics[worst]["error_rate"] > 0.1 else []
        return Diagnosis(flagged=flagged, ranking=[worst])


def test_third_party_adapters_can_be_scored():
    result = run_case(_Echo(), scenario_case(load_suite()[0]))
    assert result.adapter == "echo" and result.detected


def test_dos_adapter_runs_from_a_checkpoint(tmp_path):
    """Plumbing only: an untrained model, so the answers themselves are meaningless."""
    from types import SimpleNamespace

    from dos_sentinel.bench import DOSAdapter
    from dos_sentinel.core.analyzer import DependencyGraphAnalyzer
    from dos_sentinel.core.training import FEATURES, save_checkpoint

    analyzer = DependencyGraphAnalyzer(num_nodes=6, input_dim=len(FEATURES), window_size=12)
    dataset = SimpleNamespace(features=list(FEATURES), services=[], edges=[])
    path = save_checkpoint(analyzer, tmp_path / "m.pt", dataset)
    scenario = load_suite()[0]
    for calibrate in (False, True):
        adapter = DOSAdapter(path, calibrate=calibrate)
        result = run_case(adapter, scenario_case(scenario))
        assert result.adapter == ("dos-calibrated" if calibrate else "dos")
        assert sorted(result.ranking) == sorted(scenario.services)


def test_dos_adapter_needs_a_model(tmp_path):
    from dos_sentinel.bench import DOSAdapter

    with pytest.raises(FileNotFoundError, match="train_analyzer"):
        DOSAdapter(tmp_path / "missing.pt")
