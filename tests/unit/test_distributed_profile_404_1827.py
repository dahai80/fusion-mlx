# SPDX-License-Identifier: Apache-2.0
"""#1827: /distributed/* routes under a profile that disables multitenant
must answer with a specific, actionable 404 body — not the generic
Starlette {"detail": "Not Found"} that is indistinguishable from a wrong
URL. Exercises the fallback mount helper directly on a bare FastAPI app.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")


def _app_with_skip(skipped: list[str]):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fusion_mlx.server import _mount_distributed_profile_404

    app = FastAPI()
    if "distributed" in {s.split("(")[0] for s in skipped}:
        _mount_distributed_profile_404(app, "standard")
    return TestClient(app, raise_server_exceptions=False)


def test_profile_disabled_distributed_returns_specific_404():
    client = _app_with_skip(["distributed(modality=multitenant)"])
    for method, path in [
        ("get", "/distributed/shards"),
        ("post", "/distributed/load_shard"),
        ("post", "/distributed/pipeline_step"),
        ("delete", "/distributed/shards/shard-abc"),
    ]:
        resp = getattr(client, method)(path)
        assert resp.status_code == 404, f"{method} {path}: {resp.status_code}"
        body = resp.json()
        err = body["error"]
        assert err["code"] == "route_disabled_by_profile"
        assert err["profile"] == "standard"
        # #621: distributed rides its own modality name now.
        assert "distributed" in err["message"]
        assert "--profile standard" in err["message"]


def test_distributed_router_mounted_has_no_fallback_shadow():
    # With the real router mounted (full profile), the fallback must not be
    # installed: /distributed/unmatched-path falls through to the app-level
    # generic 404, not the profile-disabled body.
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fusion_mlx.server import _mount_distributed_profile_404

    app = FastAPI()
    # Simulate the real router being mounted: register a real route first.
    from fastapi import APIRouter

    real = APIRouter(prefix="/distributed")

    @real.get("/shards")
    async def _shards():
        return {"shards": []}

    app.include_router(real)
    _mount_distributed_profile_404(app, "full")

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/distributed/shards")
    assert resp.status_code == 200
    assert resp.json() == {"shards": []}


def test_no_fallback_when_distributed_mounted():
    # Skipped list without distributed: no fallback mounted — /distributed/*
    # stays a plain unknown route.
    client = _app_with_skip(["images(modality=image)"])
    resp = client.get("/distributed/shards")
    assert resp.status_code == 404
    body = resp.json()
    assert "error" not in body or body.get("error", {}).get("code") != (
        "route_disabled_by_profile"
    )
