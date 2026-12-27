# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin.auth import require_admin
from fusion_mlx.admin.operations_route import router
from fusion_mlx.cache.radix_forest import NamespacedRadixForest


def test_quota_evicts_oldest_prefix_and_release_forgets_ownership():
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    assert forest.admit(b"old", 32)
    assert forest.admit(b"new", 32)
    assert forest.evict_for(b"new", 16) == [b"old"]
    assert forest.admit(b"new", 32)
    forest.release(b"old", 32)
    assert forest._prefix_zone == {b"new": 0}


def test_quota_eviction_is_fifo_and_accounts_cumulative_reservations():
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    assert forest.admit(b"first", 8)
    assert forest.admit(b"second", 8)
    assert forest.admit(b"first", 8)
    assert forest.admit(b"new", 16)
    assert forest.zones[0].used_bytes == 40
    assert forest.evict_for(b"new", 48) == [b"first", b"second"]
    assert forest._prefix_zone == {b"new": 0}
    assert forest._prefix_sizes == {b"new": 16}
    assert forest.zones[0].used_bytes == 16
    assert forest.admit(b"new", 48)


def test_failed_admission_does_not_create_ownership():
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    assert forest.admit(b"old", 64)
    assert forest.admit(b"new", 16) is False
    assert forest.zones[0].used_bytes == 64
    assert forest._prefix_zone == {b"old": 0}
    assert forest._prefix_sizes == {b"old": 64}


def test_zone_for_does_not_reserve_or_assign_ownership():
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    forest.zone_for(b"new")
    assert forest.zones[0].used_bytes == 0
    assert forest._prefix_zone == {}
    assert forest._prefix_sizes == {}


def test_quota_admits_oversized_prefix_after_evicting_zone():
    # Oversize entries are admitted as zone-exclusive (quota overshoot)
    # instead of being refused forever while the incumbent pins the zone.
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    assert forest.admit(b"old", 32)
    assert forest.evict_for(b"oversized", 128) == [b"old"]
    assert forest.admit(b"oversized", 128) is True
    assert forest._prefix_zone == {b"oversized": 0}


def test_operations_exposes_live_zone_accounting_without_reservation_keys(
    monkeypatch,
):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=4)
    assert forest.admit(b"secret-prefix", 8)
    cache = SimpleNamespace(radix_forest=forest, _prefix_pins=None)
    scheduler = SimpleNamespace(block_aware_cache=cache)
    engine = SimpleNamespace(scheduler=scheduler, _engine=None)
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    response = _app(monkeypatch, pool=pool).get("/api/operations")
    assert response.status_code == 200
    payload = response.json()
    used_zone = next(zone.zone_id for zone in forest.zones if zone.used_bytes)
    assert payload["zones"] == [
        {
            "model": "m1",
            "zone_id": zone_id,
            "quota_bytes": 16,
            "used_bytes": 8 if zone_id == used_zone else 0,
            "utilization": 0.5 if zone_id == used_zone else 0.0,
        }
        for zone_id in range(4)
    ]
    assert "secret-prefix" not in json.dumps(payload)


def test_operations_exposes_zone_accounting_from_radix_delegate(monkeypatch):
    forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    assert forest.admit(b"secret-prefix", 8)
    delegate = SimpleNamespace(radix_forest=forest)
    cache = SimpleNamespace(_kv_cache=delegate, _prefix_pins=None)
    scheduler = SimpleNamespace(block_aware_cache=cache)
    engine = SimpleNamespace(scheduler=scheduler, _engine=None)
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    response = _app(monkeypatch, pool=pool).get("/api/operations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["zones"] == [
        {
            "model": "m1",
            "zone_id": 0,
            "quota_bytes": 64,
            "used_bytes": 8,
            "utilization": 0.125,
        }
    ]
    assert "secret-prefix" not in json.dumps(payload)


def test_operations_exposes_real_routing_and_model_runtime(monkeypatch):
    request = SimpleNamespace(_active_spec_method="mtp")
    scheduler = SimpleNamespace(
        block_aware_cache=None,
        snapshot_for_admin=lambda: {"running_by_id": {"req-1": request}, "waiting": []},
        config=SimpleNamespace(max_concurrent_requests=7),
    )
    engine = SimpleNamespace(scheduler=scheduler, _engine=None)
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    routing = {
        "pressure_level": 0,
        "headroom_bytes": 0,
        "prefix_cache_hit_ratio": 0.0,
        "kv_hot_blocks_free": 0,
        "kv_cold_tier_bytes": 0,
        "running_batch": 0,
        "max_batch": 0,
        "waiting_queue_len": 0,
        "queued_prompt_tokens": 0,
        "hol_wait_p50_ms": 0.0,
        "hol_wait_p95_ms": 0.0,
    }
    monkeypatch.setattr(
        "fusion_mlx.routes_internal.route_snapshot.collect_snapshot", lambda: routing
    )
    monkeypatch.setattr(
        "fusion_mlx.prefill_progress.get_prefill_tracker",
        lambda: SimpleNamespace(
            get_model_progress=lambda model: [{"speed": 128.0}] if model == "m1" else []
        ),
    )
    response = _app(monkeypatch, pool=pool).get("/api/operations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["routing"] == routing
    assert payload["models"] == [
        {
            "model": "m1",
            "concurrency_limit": 7,
            "active_requests": 1,
            "waiting_requests": 0,
            "prefill_tokens_per_second": 128.0,
            "speculative_method": "mtp",
        }
    ]


def test_operations_unavailable_routing_and_idle_model_stay_explicit(monkeypatch):
    def unavailable():
        raise RuntimeError("no routing source")

    monkeypatch.setattr(
        "fusion_mlx.routes_internal.route_snapshot.collect_snapshot", unavailable
    )
    scheduler = SimpleNamespace(
        block_aware_cache=None,
        snapshot_for_admin=lambda: {"running_by_id": {}, "waiting": []},
    )
    engine = SimpleNamespace(scheduler=scheduler, _engine=None)
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    response = _app(monkeypatch, pool=pool).get("/api/operations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["routing"] is None
    assert payload["availability"]["routing"] == "unavailable"
    assert payload["models"][0]["speculative_method"] is None
    assert payload["models"][0]["prefill_tokens_per_second"] is None
    assert payload["models"][0]["active_requests"] == 0


def _app(monkeypatch, pool=None, leases=None, metrics=None, training=None):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin import operations_route as route_mod
    from fusion_mlx.api.cache_usage import reset_request_evidence

    reset_request_evidence()
    monkeypatch.setitem(server_mod._server_state, "engine_pool", pool)
    monkeypatch.setattr(
        route_mod, "_lease_manager", SimpleNamespace(snapshot=lambda: leases or [])
    )
    monkeypatch.setattr(
        route_mod,
        "_build_cache_observability",
        lambda: metrics or {"prefix_cache": {"hits": 0, "misses": 0}},
    )
    monkeypatch.setattr(route_mod, "_training_snapshot", lambda: training)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    return TestClient(app)


def test_operations_missing_pool_is_explicitly_unavailable(monkeypatch):
    response = _app(monkeypatch).get("/api/operations")
    assert response.status_code == 200
    payload = response.json()
    assert payload["availability"]["prefixes"] == "unavailable"
    assert payload["prefixes"] == []
    assert payload["leases"] == []
    assert payload["training_active"] is None


def test_operations_leases_pass_through_real_manager_snapshot_fields(monkeypatch):
    # The leases allowlist must match what MemoryLeaseManager.snapshot()
    # actually emits — a stale allowlist silently drops the fields the
    # Operations screen renders (lease_id, granted_gb, step, heartbeat age).
    from fusion_mlx.admin.memory_lease import MemoryLeaseManager

    _GB = 1024**3
    mgr = MemoryLeaseManager(free_headroom_fn=lambda: 10 * _GB, ttl_s=30)
    import os as _os

    rec = mgr.acquire("job-ops-1", requested_gb=2.0, min_gb=1.0, pid=_os.getpid())
    mgr.heartbeat(rec.lease_id, step=7)
    response = _app(monkeypatch, leases=mgr.snapshot()).get("/api/operations")
    assert response.status_code == 200
    leases = response.json()["leases"]
    assert len(leases) == 1
    lease = leases[0]
    for field in (
        "lease_id",
        "job_id",
        "requested_gb",
        "granted_gb",
        "step",
        "directive",
        "heartbeat_age_s",
        "age_s",
    ):
        assert field in lease, f"operations dropped real lease field {field}"
    raw = json.dumps(leases)
    assert "fencing_token" not in raw


def test_operations_empty_records_do_not_invent_health(monkeypatch):
    response = _app(monkeypatch, pool=SimpleNamespace(_entries={})).get(
        "/api/operations"
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["prefixes"] == []
    assert payload["requests"] == []
    assert payload["availability"]["prefixes"] == "empty"
    assert payload["metrics"] == {"prefix_cache": {"hits": 0, "misses": 0}}


def test_operations_older_metrics_are_preserved(monkeypatch):
    response = _app(
        monkeypatch,
        pool=SimpleNamespace(_entries={}),
        metrics={"prefix_cache": None},
    ).get("/api/operations")
    assert response.status_code == 200
    assert response.json()["availability"]["metrics"] == "unavailable"


def test_operations_bounds_and_sanitizes_live_records(monkeypatch):
    pin_records = [
        {
            "prefix_id": "shared",
            "cache_namespace": "canary",
            "role": "system",
            "blocks": 1,
            "tokens": 4,
            "block_ids": [42],
        }
    ]
    cache = SimpleNamespace(snapshot=lambda limit: pin_records)
    scheduler = SimpleNamespace(block_aware_cache=cache)
    engine = SimpleNamespace(scheduler=scheduler, _engine=None)
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    response = _app(
        monkeypatch,
        pool=pool,
        leases=[
            {
                "job_id": "job-1",
                "fencing_token": 99,
                "requested_gb": 1.0,
            }
        ],
        training={"active": 1},
    ).get("/api/operations", params={"limit": 1})
    assert response.status_code == 200
    payload = response.json()
    assert payload["prefixes"][0]["prefix_id"] == "shared"
    assert payload["training_active"] == 1
    raw = json.dumps(payload)
    for forbidden in (
        "block_ids",
        "fencing_token",
        "prompt_text",
        "token_ids",
        "authorization",
        "cookie",
        "api_key",
    ):
        assert forbidden not in raw
    assert payload["requests"] == []


def test_terminal_request_evidence_is_bounded_and_sanitized(monkeypatch):
    from fusion_mlx.api.cache_usage import (
        log_prompt_cache_usage,
        request_evidence_snapshot,
        reset_request_evidence,
    )

    reset_request_evidence()
    log_prompt_cache_usage(
        request_id="request-1",
        model="model-1",
        prompt_tokens=100,
        cached_tokens=64,
        completion_tokens=7,
        cache_namespace="canary",
        finish_reason="abort",
        prompt_text="secret prompt",
        output_token_ids=[1, 2, 3],
        authorization="secret",
    )
    records = request_evidence_snapshot(limit=1)
    assert records == [
        {
            "request_id": "request-1",
            "model": "model-1",
            "cached_tokens": 64,
            "prompt_cache_hit_tokens": 64,
            "prompt_cache_miss_tokens": 36,
            "prompt_tokens": 100,
            "completion_tokens": 7,
            "status": "aborted",
            "aborted": True,
            "partial": True,
            "cache_namespace": "canary",
            "timestamp": records[0]["timestamp"],
        }
    ]
    raw = json.dumps(records)
    for forbidden in ("secret", "token_ids", "authorization", "prompt_text"):
        assert forbidden not in raw
    reset_request_evidence()
