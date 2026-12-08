"""Tests for secure defaults: API key auth, CORS, production checks, opt-in remediation."""

from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

import dos_sentinel.api.app as app_module
from dos_sentinel.config import DEFAULT_SECRET_KEY, Config
from dos_sentinel.core.analyzer import DependencyGraphAnalyzer

client = TestClient(app_module.app)
PAYLOAD = {"type": "metrics_update", "data": {}}


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(app_module.config.auth, "enabled", True)
    monkeypatch.setattr(app_module.config.auth, "api_key", "test-key")


def test_broadcast_open_when_auth_disabled(monkeypatch):
    monkeypatch.setattr(app_module.config.auth, "enabled", False)
    assert client.post("/broadcast", json=PAYLOAD).status_code == 200


@pytest.mark.parametrize(
    "method,path",
    [("post", "/broadcast"), ("post", "/analyze"), ("get", "/collect-metrics")],
)
def test_protected_endpoints_reject_missing_key(auth_on, method, path):
    if method == "post":
        response = client.post(path, json=PAYLOAD)
    else:
        response = client.get(path)
    assert response.status_code == 401


def test_protected_endpoint_rejects_wrong_key(auth_on):
    response = client.post("/broadcast", json=PAYLOAD, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_protected_endpoint_accepts_valid_key(auth_on):
    response = client.post("/broadcast", json=PAYLOAD, headers={"X-API-Key": "test-key"})
    assert response.status_code == 200


def test_read_only_endpoints_stay_public(auth_on):
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_cors_allows_only_configured_origins():
    allowed = client.options(
        "/broadcast",
        headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"

    blocked = client.options(
        "/broadcast",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_default_config_is_not_production_safe():
    problems = Config().security_problems()
    assert any("auth.enabled" in p for p in problems)
    assert any("secret_key" in p for p in problems)


def test_hardened_config_passes_production_checks():
    config = Config(
        app={"environment": "production", "debug": False},
        auth={"enabled": True, "api_key": "k", "secret_key": "not-the-default"},
    )
    assert config.security_problems() == []
    assert config.auth.secret_key != DEFAULT_SECRET_KEY


def test_wildcard_cors_flagged_for_production():
    config = Config(app={"cors_origins": ["*"]})
    assert any("cors_origins" in p for p in config.security_problems())


def _anomalous_analyzer(**kwargs):
    analyzer = DependencyGraphAnalyzer(num_nodes=3, input_dim=4, hidden_dim=8, **kwargs)
    analyzer.remediation_manager.execute_remediation = MagicMock(return_value=True)
    # Force every node to look anomalous
    analyzer._compute_threshold = lambda scores, metadata: -1.0
    analyzer._identify_root_causes = lambda *args, **kwargs: ["service_failure:0"]
    return analyzer


def _run(analyzer):
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    for _ in range(3):
        analyzer(torch.rand(3, 4), edge_index)


def test_remediation_is_off_by_default():
    analyzer = _anomalous_analyzer()
    assert analyzer.auto_remediate is False
    assert analyzer.remediation_actions == []
    _run(analyzer)
    analyzer.remediation_manager.execute_remediation.assert_not_called()


def test_remediation_runs_only_when_enabled_with_actions():
    action = {"name": "noop", "execute": lambda x: None, "verify": lambda x: True}
    analyzer = _anomalous_analyzer(auto_remediate=True, remediation_actions=[action])
    _run(analyzer)
    analyzer.remediation_manager.execute_remediation.assert_called()
