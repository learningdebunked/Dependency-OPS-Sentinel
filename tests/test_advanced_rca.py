"""AdvancedRCA.analyze: impact graph, topology, scoring inputs and caches."""

import subprocess
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("seaborn")

from dos_sentinel.core.rca.advanced_rca import AdvancedRCA, RCAResult  # noqa: E402

ANOMALIES = {"a": 0.95, "b": 0.9, "c": 0.85, "d": 0.1}


def _incident(seed=0, n=300):
    """``a`` drives ``b`` (lag 1) and ``c`` (lag 2); ``d`` is unrelated noise."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n).cumsum() * 0.1 + rng.normal(size=n)
    b = np.r_[0, a[:-1]] * 0.9 + rng.normal(size=n) * 0.3
    c = np.r_[0, 0, a[:-2]] * 0.8 + rng.normal(size=n) * 0.3
    d = rng.normal(size=n)
    return {"a": a, "b": b, "c": c, "d": d}


@pytest.fixture
def rca():
    return AdvancedRCA(max_lag=3)


@pytest.fixture
def result(rca):
    return rca.analyze(_incident(), ANOMALIES)


def test_impact_graph_follows_the_causal_graph(rca, result):
    assert rca.causal_graph is result.causal_graph
    assert result.impact_graph.number_of_edges() > 0
    for rc in result.root_causes:
        node = rc["node"]
        assert set(result.impact_graph.successors(node)) == set(
            result.causal_graph.successors(node)
        )


def test_confidence_and_evidence_come_from_the_impact_graph(result):
    assert set(result.confidence_scores) == {rc["node"] for rc in result.root_causes}
    assert result.confidence_scores["a"] > 0
    assert any(e.startswith("affects_") for e in result.supporting_metrics["a"])
    summary = result.get_root_cause_summary()
    assert all(item["impact"] > 0 for item in summary)


def test_topology_is_combined_with_the_learned_graph(rca, result):
    learned = set(result.causal_graph.edges())
    topology = nx.DiGraph([("d", "a")])  # a known dependency the data doesn't show

    combined = rca.analyze(_incident(), ANOMALIES, topology=topology).causal_graph

    assert ("d", "a") in combined.edges()
    assert learned <= set(combined.edges())


def test_candidates_outside_the_causal_graph_are_still_scored(rca):
    graph = nx.DiGraph([("a", "b")])
    corr = np.eye(3)
    scores = rca._score_root_causes(
        ["a", "x"], {"a": 0.9, "x": 0.8}, graph, corr, columns=["a", "b", "x"]
    )
    assert {s["node"] for s in scores} == {"a", "x"}
    assert next(s for s in scores if s["node"] == "x")["impact"] == 0


def test_temporal_correlation_is_indexed_by_column_order(rca):
    # The causal graph lists nodes in a different order than the metrics columns.
    columns = ["a", "b", "c"]
    graph = nx.DiGraph([("c", "b"), ("b", "a")])
    corr = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])

    scores = rca._score_root_causes(["a"], {"a": 0.9, "b": 0.8}, graph, corr, columns=columns)

    assert scores[0]["temporal_correlation"] == pytest.approx(0.9)


def test_granger_results_feed_the_score(rca):
    graph = nx.DiGraph([("a", "b"), ("c", "b")])
    corr = np.eye(3)
    granger = {("a", "b"): {"significant": True}, ("a", "c"): {"significant": True}}
    scores = rca._score_root_causes(
        ["a", "b", "c"],
        {"a": 0.9, "b": 0.9, "c": 0.9},
        graph,
        corr,
        columns=["a", "b", "c"],
        granger_causality=granger,
    )
    by_node = {s["node"]: s for s in scores}
    assert by_node["a"]["granger_score"] == pytest.approx(1.0)
    assert by_node["b"]["granger_score"] == 0
    assert by_node["a"]["score"] > by_node["c"]["score"]


def test_granger_cache_is_keyed_by_the_data(rca):
    first = rca._compute_granger_causality(pd.DataFrame(_incident(seed=0)))
    second = rca._compute_granger_causality(pd.DataFrame(_incident(seed=1)))  # same length

    assert second is not first
    assert len(rca._granger_cache) == 2
    again = rca._compute_granger_causality(pd.DataFrame(_incident(seed=0)))
    assert again is first


def test_community_cache_is_keyed_by_the_graph(rca):
    star = nx.DiGraph([("a", "b"), ("a", "c"), ("a", "d")])
    chain = nx.DiGraph([("b", "a"), ("c", "b"), ("d", "c"), ("e", "d"), ("f", "e")])
    on_star = rca._compute_community_score("a", star)
    on_chain = rca._compute_community_score("a", chain)
    assert on_star != on_chain
    assert rca._compute_community_score("a", star) == on_star


def test_no_progress_bar_by_default(rca, capsys):
    rca._compute_granger_causality(pd.DataFrame(_incident()))
    assert "Granger" not in capsys.readouterr().err


def test_importing_does_not_set_warning_filters():
    # The module used to ignore RuntimeWarning for the whole process at import. Other
    # libraries (torch) add filters of their own, so only count calls made from DOS.
    script = (
        "import sys, warnings\n"
        "calls = []\n"
        "original = warnings.filterwarnings\n"
        "def record(*a, **k):\n"
        "    if 'dos_sentinel' in sys._getframe(1).f_code.co_filename:\n"
        "        calls.append(a)\n"
        "    return original(*a, **k)\n"
        "warnings.filterwarnings = record\n"
        "import dos_sentinel.core.rca.advanced_rca\n"
        "print(len(calls))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip().splitlines()[-1] == "0"


def test_get_intervention_effect_without_effects():
    empty = RCAResult(
        root_causes=[], impact_graph=nx.DiGraph(), confidence_scores={}, supporting_metrics={}
    )
    assert empty.get_intervention_effect("a", "b") is None
