# Issue #2018: /props exposes loaded_engines execution-identity descriptors.
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.middleware.auth import verify_api_key
from fusion_mlx.routes_internal import parity


def _client(monkeypatch, descriptors, loaded_ids):
    from types import SimpleNamespace

    pool = MagicMock()
    pool.get_loaded_model_ids.return_value = loaded_ids
    pool.get_loaded_engine_descriptors.return_value = descriptors
    cfg = SimpleNamespace(
        scheduler=None,
        memory=None,
        bind_host="127.0.0.1",
        bind_port=11434,
        model_dir=None,
    )
    monkeypatch.setattr("fusion_mlx.config.get_config", lambda: cfg)
    monkeypatch.setattr("fusion_mlx.server._server_state", {"engine_pool": pool})
    app = FastAPI()
    app.include_router(parity.router)
    app.dependency_overrides[verify_api_key] = lambda: True
    return TestClient(app)


def test_props_reports_loaded_engines(monkeypatch):
    desc = {
        "model_id": "m",
        "model_path": "/models/m",
        "resolved_model_path": "/models/m",
        "snapshot_revision": None,
        "engine_generation": 1,
        "loaded_at": 123.0,
        "adapter_path": None,
        "adapter_sha256": None,
    }
    client = _client(monkeypatch, [desc], ["m"])
    body = client.get("/props").json()
    assert body["loaded_models"] == ["m"]
    assert body["loaded_engines"][0]["engine_generation"] == 1
    assert body["loaded_engines"][0]["model_id"] == "m"


def test_props_loaded_engines_empty_without_pool(monkeypatch):
    client = _client(monkeypatch, [], [])
    body = client.get("/props").json()
    assert body["loaded_engines"] == []
