# SPDX-License-Identifier: Apache-2.0
"""#1975: fencing-token fail-closed checks on adapter hot-load/unload.

The lease plane mints a monotonic fencing token per acquire; adapter
serve/unload requests that claim a lease must present a live lease_id
whose minted token matches, both before and after the swap. Stale or
revoked holders are rejected (409/410) and a swap that completed under a
revoked lease is compensated by unloading the adapter. Legacy requests
without lease fields keep the open path.
"""

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin.memory_lease import MANAGER


@pytest.fixture
def client(monkeypatch):
    from fusion_mlx.admin.auth import require_admin
    from fusion_mlx.admin.fine_tune_route import _router

    app = FastAPI()
    app.include_router(_router)
    app.dependency_overrides[require_admin] = lambda: True
    return TestClient(app)


@pytest.fixture
def stub_service(monkeypatch):
    class _StubService:
        def __init__(self):
            self.serve_calls = []
            self.unload_calls = []
            self.serve_hook = None
            self.unload_hook = None

        async def serve_adapter(self, model_id, adapter_name):
            self.serve_calls.append((model_id, adapter_name))
            if self.serve_hook is not None:
                self.serve_hook()
            return {"served_model_id": f"{model_id}::lora::{adapter_name}"}

        async def unload_adapter_engine(self, model_id, adapter_name):
            self.unload_calls.append((model_id, adapter_name))
            if self.unload_hook is not None:
                self.unload_hook()
            return True

    stub = _StubService()
    import fusion_mlx.admin.fine_tune_route as route_mod

    monkeypatch.setattr(route_mod, "_fine_tune_service", stub)
    return stub


def _acquire(job_id: str) -> tuple[str, int]:
    rec = MANAGER.acquire(job_id=job_id, requested_gb=1, min_gb=0, pid=os.getpid())
    return rec.lease_id, rec.fencing_token


def _release(lease_id: str) -> None:
    MANAGER.release(lease_id)


def test_acquire_mints_monotonic_fencing_tokens():
    lid1, tok1 = _acquire("fence-1975-a")
    lid2, tok2 = _acquire("fence-1975-b")
    try:
        assert tok1 > 0 and tok2 > 0 and tok2 > tok1
    finally:
        _release(lid1)
        _release(lid2)


def test_check_fencing_accepts_live_holder():
    lease_id, token = _acquire("fence-1975-live")
    try:
        rec = MANAGER.check_fencing(lease_id, token)
        assert rec.lease_id == lease_id
    finally:
        _release(lease_id)


def test_check_fencing_rejects_unknown_lease():
    before = MANAGER.fencing_rejections_total
    with pytest.raises(Exception) as ei:
        MANAGER.check_fencing("no-such-lease-1975", 1)
    assert getattr(ei.value, "status_code", None) == 410
    assert MANAGER.fencing_rejections_total == before + 1


def test_check_fencing_rejects_stale_token():
    lease_id, token = _acquire("fence-1975-stale")
    try:
        before = MANAGER.fencing_rejections_total
        with pytest.raises(Exception) as ei:
            MANAGER.check_fencing(lease_id, token + 1000)
        assert getattr(ei.value, "status_code", None) == 409
        assert MANAGER.fencing_rejections_total == before + 1
    finally:
        _release(lease_id)


def test_check_fencing_rejects_released_lease():
    lease_id, token = _acquire("fence-1975-released")
    _release(lease_id)
    with pytest.raises(Exception) as ei:
        MANAGER.check_fencing(lease_id, token)
    assert getattr(ei.value, "status_code", None) == 410


def test_serve_with_stale_token_rejected_fail_closed(client, stub_service):
    lease_id, token = _acquire("fence-1975-serve-stale")
    _release(lease_id)
    resp = client.post(
        "/api/fine-tune/adapters/m1/adapter-a/serve",
        json={"lease_id": lease_id, "fencing_token": token},
    )
    assert resp.status_code == 410
    assert stub_service.serve_calls == []


def test_serve_with_wrong_token_rejected(client, stub_service):
    lease_id, token = _acquire("fence-1975-serve-wrong")
    try:
        resp = client.post(
            "/api/fine-tune/adapters/m1/adapter-a/serve",
            json={"lease_id": lease_id, "fencing_token": token + 7},
        )
        assert resp.status_code == 409
        assert stub_service.serve_calls == []
    finally:
        _release(lease_id)


def test_serve_with_valid_token_proceeds(client, stub_service):
    lease_id, token = _acquire("fence-1975-serve-ok")
    try:
        resp = client.post(
            "/api/fine-tune/adapters/m1/adapter-a/serve",
            json={"lease_id": lease_id, "fencing_token": token},
        )
        assert resp.status_code == 200
        assert resp.json()["served_model_id"] == "m1::lora::adapter-a"
        assert stub_service.unload_calls == []
    finally:
        _release(lease_id)


def test_serve_without_lease_fields_keeps_legacy_path(client, stub_service):
    resp = client.post("/api/fine-tune/adapters/m1/adapter-a/serve", json={})
    assert resp.status_code == 200
    assert len(stub_service.serve_calls) == 1


def test_serve_lease_revoked_mid_swap_compensates(client, stub_service):
    lease_id, token = _acquire("fence-1975-midswap")

    def _revoke_during_serve():
        MANAGER.release(lease_id)

    stub_service.serve_hook = _revoke_during_serve
    resp = client.post(
        "/api/fine-tune/adapters/m1/adapter-a/serve",
        json={"lease_id": lease_id, "fencing_token": token},
    )
    assert resp.status_code == 410
    # Fail closed: the swap applied under a now-revoked lease, so the
    # endpoint unloads the adapter it just served.
    assert stub_service.unload_calls == [("m1", "adapter-a")]


def test_unload_with_revoked_lease_rejected(client, stub_service):
    lease_id, token = _acquire("fence-1975-unload")
    _release(lease_id)
    resp = client.post(
        "/api/fine-tune/adapters/m1/adapter-a/unload",
        json={"lease_id": lease_id, "fencing_token": token},
    )
    assert resp.status_code == 410
    assert stub_service.unload_calls == []


def test_unload_lease_revoked_mid_swap_restores_previous_engine(client, stub_service):
    lease_id, token = _acquire("fence-1975-unload-midswap")
    stub_service.unload_hook = lambda: MANAGER.release(lease_id)
    response = client.post(
        "/api/fine-tune/adapters/m1/adapter-a/unload",
        json={"lease_id": lease_id, "fencing_token": token},
    )
    assert response.status_code == 410
    assert stub_service.serve_calls == [("m1", "adapter-a")]
    assert stub_service.unload_calls == [("m1", "adapter-a")]


def test_fencing_rejection_counter_renders_on_metrics(client, stub_service):

    from fusion_mlx.routes_internal.metrics import _render_queue_metrics

    lease_id, token = _acquire("fence-1975-metric")
    _release(lease_id)
    client.post(
        "/api/fine-tune/adapters/m1/adapter-a/serve",
        json={"lease_id": lease_id, "fencing_token": token},
    )
    body = "\n".join(_render_queue_metrics())
    assert "fusion_mlx_lease_fencing_rejections_total" in body
    sample = next(
        line
        for line in body.splitlines()
        if line.startswith("fusion_mlx_lease_fencing_rejections_total ")
    )
    assert int(sample.rsplit(" ", 1)[1]) >= 1
