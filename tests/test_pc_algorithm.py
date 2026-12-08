"""Tests for PC causal discovery on data with a known causal structure."""

import networkx as nx
import numpy as np
import pytest

from dos_sentinel.core.analyzer import PCAlgorithm as AnalyzerPC
from dos_sentinel.core.causal.pc_algorithm import PCAlgorithm

N = 2000


def _edges(pc):
    return {(pc.var_names[u], pc.var_names[v]) for u, v in pc.get_causal_graph().edges()}


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_chain_skeleton_and_separating_set(rng):
    """X -> Y -> Z: X and Z are separated by Y; direction is not identifiable."""
    x = rng.normal(size=N)
    y = x + 0.5 * rng.normal(size=N)
    z = y + 0.5 * rng.normal(size=N)
    pc = PCAlgorithm().fit(np.c_[x, y, z], ["X", "Y", "Z"])

    assert _edges(pc) == {("X", "Y"), ("Y", "X"), ("Y", "Z"), ("Z", "Y")}
    assert pc.sepsets[frozenset((0, 2))] == (1,)


def test_collider_is_oriented(rng):
    """X -> Z <- Y is a v-structure, so both edges get a direction."""
    x, y = rng.normal(size=N), rng.normal(size=N)
    z = x + y + 0.5 * rng.normal(size=N)
    pc = PCAlgorithm().fit(np.c_[x, y, z], ["X", "Y", "Z"])
    assert _edges(pc) == {("X", "Z"), ("Y", "Z")}


def test_meek_rule_propagates_orientation(rng):
    """X -> Z <- Y and Z - W, W not adjacent to X or Y  =>  Z -> W (Meek R1)."""
    x, y = rng.normal(size=N), rng.normal(size=N)
    z = x + y + 0.5 * rng.normal(size=N)
    w = z + 0.5 * rng.normal(size=N)
    pc = PCAlgorithm().fit(np.c_[x, y, z, w], ["X", "Y", "Z", "W"])
    assert _edges(pc) == {("X", "Z"), ("Y", "Z"), ("Z", "W")}


def test_independent_variables_have_no_edges(rng):
    # 10 pairs are tested; at alpha=0.001 a chance false edge is very unlikely
    pc = PCAlgorithm(alpha=0.001).fit(rng.normal(size=(N, 5)))
    assert pc.get_causal_graph().number_of_edges() == 0


def test_result_does_not_depend_on_column_order(rng):
    """PC-stable: permuting the columns gives the same graph."""
    x, y = rng.normal(size=N), rng.normal(size=N)
    z = x + y + 0.5 * rng.normal(size=N)
    w = z + 0.5 * rng.normal(size=N)
    names = ["X", "Y", "Z", "W"]
    data = np.c_[x, y, z, w]
    order = [3, 1, 0, 2]
    a = PCAlgorithm().fit(data, names)
    b = PCAlgorithm().fit(data[:, order], [names[i] for i in order])
    assert _edges(a) == _edges(b)


def test_constant_column_and_small_samples_are_handled(rng):
    data = np.c_[rng.normal(size=10), np.ones(10), rng.normal(size=10)]
    graph = PCAlgorithm().fit(data).get_causal_graph()
    assert set(graph.nodes()) == {0, 1, 2}
    assert not graph.has_edge(0, 1) and not graph.has_edge(1, 2)


def test_estimate_dag_returns_named_graph(rng):
    x = rng.normal(size=N)
    y = x + 0.5 * rng.normal(size=N)
    dag = PCAlgorithm().estimate_dag(np.c_[x, y], ["cpu", "latency"])
    assert isinstance(dag, nx.DiGraph)
    assert set(dag.nodes()) == {"cpu", "latency"}
    assert dag.has_edge("cpu", "latency") or dag.has_edge("latency", "cpu")


def test_analyze_root_causes_end_to_end(rng):
    """The previously broken public entry point now runs and names the spiking metric."""
    n = 300
    x, y = rng.normal(size=n), rng.normal(size=n)
    z = x + y + 0.5 * rng.normal(size=n)
    x[-5:] += 8  # spike in X propagates into Z
    z[-5:] += 8
    timestamps = np.arange(n) * 1_000_000_000
    result = PCAlgorithm().analyze_root_causes({"X": x, "Y": y, "Z": z}, timestamps)

    assert {"root_causes", "impact_sets", "graph", "anomalies"} <= set(result)
    assert "X" in result["anomalies"]
    assert {rc["node"] for rc in result["root_causes"]} <= set(result["anomalies"])


def test_get_causal_graph_requires_fit():
    with pytest.raises(ValueError):
        PCAlgorithm().get_causal_graph()


def test_analyzer_uses_the_same_implementation():
    assert AnalyzerPC is PCAlgorithm
