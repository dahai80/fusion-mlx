# SPDX-License-Identifier: Apache-2.0
"""Route wiring for adapter provenance confirmation (P49)."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin import adapter_pool_route
from fusion_mlx.admin.adapter_pool_route import router
from fusion_mlx.pool.adapter_provenance import AdapterProvenanceError


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    calls = {}

    class StubPool:
        async def load_adapter_with_identity(
            self,
            base_model_id,
            adapter_path,
            expected_adapter_sha256,
            reload=True,
            provenance_confirmed=False,
        ):
            calls["provenance_confirmed"] = provenance_confirmed
            calls["adapter_path"] = adapter_path
            if not provenance_confirmed:
                raise AdapterProvenanceError(
                    field="data_sources",
                    reason="live-traffic-derived data sources require confirmation",
                )
            return SimpleNamespace(
                to_dict=lambda: {
                    "model_id": base_model_id,
                    "adapter_path": adapter_path,
                }
            )

    monkeypatch.setattr(adapter_pool_route, "_get_engine_pool", lambda: StubPool())
    from fusion_mlx.admin.auth import require_admin

    app.dependency_overrides[require_admin] = lambda: True
    return TestClient(app), calls


def test_load_without_confirmation_maps_to_409(client):
    tc, calls = client
    resp = tc.post(
        "/api/adapters/load",
        json={
            "base_model_id": "m",
            "adapter_path": "/tmp/a",
            "expected_adapter_sha256": "a" * 64,
        },
    )
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["error"]["code"] == "adapter_provenance_mismatch"
    assert detail["error"]["field"] == "data_sources"


def test_load_with_confirmation_passes_flag(client):
    tc, calls = client
    resp = tc.post(
        "/api/adapters/load",
        json={
            "base_model_id": "m",
            "adapter_path": "/tmp/a",
            "expected_adapter_sha256": "a" * 64,
            "provenance_confirmed": True,
        },
    )
    assert resp.status_code == 200
    assert calls["provenance_confirmed"] is True
    body = resp.json()
    assert body["status"] == "loaded"
    assert body["execution_identity"]["adapter_path"] == "/tmp/a"
