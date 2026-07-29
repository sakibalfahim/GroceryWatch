"""HTTP smoke tests (no model weights required)."""

from __future__ import annotations

import importlib

from fastapi.testclient import TestClient


def test_health_and_home(tmp_runtime):
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "artifacts_ready" in body
        assert body["artifacts_ready"] is False

        home = client.get("/")
        assert home.status_code == 200
        assert b"GroceryWatch" in home.content


def test_audits_empty_list(tmp_runtime):
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client:
        res = client.get("/api/audits")
        assert res.status_code == 200
        assert res.json() == []


def test_missing_audit_404(tmp_runtime):
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as client:
        res = client.get("/api/audits/999999")
        assert res.status_code == 404
