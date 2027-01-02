"""End-to-end tests for POST /analyze with a trained analyzer."""

import pytest
import torch
from fastapi.testclient import TestClient

import dos_sentinel.api.app as app_module
from dos_sentinel.core.training import (
    FEATURES,
    build_analyzer,
    generate_dataset,
    train_analyzer,
)

client = TestClient(app_module.app)


@pytest.fixture(scope="module")
def trained():
    """A small analyzer trained on one simulated system, plus a different one to query."""
    torch.manual_seed(0)
    train = generate_dataset(num_services=20, steps=800, seed=1)
    analyzer = build_analyzer(train, window_size=6, hidden_dim=16)
    train_analyzer(analyzer, train, epochs=4, batch_size=32)
    query = generate_dataset(num_services=20, steps=400, seed=2)
    return analyzer, query


@pytest.fixture
def use_trained(trained, monkeypatch):
    analyzer, query = trained
    graphs = app_module.GraphAnalyzers(analyzer, max_graphs=4, min_anomaly_score=0.5)
    monkeypatch.setattr(app_module, "graph_analyzers", graphs)
    monkeypatch.setattr(app_module, "analyzer_trained", True)
    monkeypatch.setattr(app_module.config.auth, "enabled", False)
    return query


def _snapshot(query, t):
    return {
        "metrics": {
            name: dict(zip(FEATURES, map(float, query.metrics[t, i])))
            for i, name in enumerate(query.services)
        },
        "edges": query.edges,
    }


def test_trained_model_flags_incidents_and_names_root_causes(use_trained):
    query = use_trained
    hits = misses = false_alarms = 0
    saw_root_cause = False
    for t in range(60):
        response = client.post("/analyze", json=_snapshot(query, t))
        assert response.status_code == 200
        data = response.json()
        assert data["model_trained"] is True
        if data["warming_up"]:
            continue
        for i, service in enumerate(data["services"]):
            assert service["name"] == query.services[i]
            incident = bool(query.labels[t, i])
            hits += service["is_anomaly"] and incident
            misses += (not service["is_anomaly"]) and incident
            false_alarms += service["is_anomaly"] and not incident
        if any(s["is_anomaly"] for s in data["services"]):
            assert data["root_causes"], "flagged anomalies must come with root causes"
            assert all(rc["service"] in query.services for rc in data["root_causes"])
            saw_root_cause = True

    assert hits > 0 and saw_root_cause
    assert hits / (hits + misses) > 0.5, "should catch most incident time steps"
    assert false_alarms <= hits, "false alarms should not dominate"


def test_each_graph_keeps_its_own_history(use_trained):
    query = use_trained
    first = client.post("/analyze", json=_snapshot(query, 0)).json()
    assert first["warming_up"] is True

    # A different graph starts its own warm-up instead of reusing the first one's window
    other = _snapshot(query, 0)
    other["edges"] = []
    assert client.post("/analyze", json=other).json()["warming_up"] is True
    assert len(app_module.graph_analyzers._graphs) == 2


def test_least_recently_used_graph_is_dropped(use_trained):
    query = use_trained
    for k in range(6):  # max_graphs=4 in the fixture
        snapshot = _snapshot(query, 0)
        snapshot["edges"] = query.edges[:k]
        client.post("/analyze", json=snapshot)
    assert len(app_module.graph_analyzers._graphs) == 4


def test_analyze_requires_api_key_when_enabled(use_trained, monkeypatch):
    monkeypatch.setattr(app_module.config.auth, "enabled", True)
    monkeypatch.setattr(app_module.config.auth, "api_key", "k")
    snapshot = _snapshot(use_trained, 0)
    assert client.post("/analyze", json=snapshot).status_code == 401
    ok = client.post("/analyze", json=snapshot, headers={"X-API-Key": "k"})
    assert ok.status_code == 200


def test_repeated_incident_sends_one_alert_per_dedupe_key(use_trained, monkeypatch):
    query = use_trained
    manager = app_module.AlertManager(dedupe_window=60)
    sent = []
    manager.register_notification_channel("test", sent.append)
    monkeypatch.setattr(app_module, "alert_manager", manager)
    monkeypatch.setattr(app_module.config.alerting, "enabled", True)

    alerting_responses = []
    for t in range(60):
        data = client.post("/analyze", json=_snapshot(query, t)).json()
        flagged = [s["name"] for s in data["services"] if s["is_anomaly"]]
        if flagged and data["severity"] in ("high", "critical"):
            top_cause = data["root_causes"][0]["service"] if data["root_causes"] else flagged[0]
            alerting_responses.append(f"{top_cause}-{data['severity']}")

    keys = set(alerting_responses)
    assert len(alerting_responses) > len(keys), "the incident should repeat across snapshots"
    # Each ongoing incident is sent once, not once per snapshot.
    assert len(sent) == len(keys)
    assert len({alert.fingerprint for alert in sent}) == len(keys)
