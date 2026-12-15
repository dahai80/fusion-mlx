# SPDX-License-Identifier: Apache-2.0
import asyncio
import gc
import threading
import weakref
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from fusion_mlx.middleware.probe_fastpath import install_probe_fastpath_middleware


class _ProbePool:
    loaded_model_count = 1

    def __init__(self, engine):
        self._entries = {"test-model": SimpleNamespace(engine=engine)}

    def get_loaded_model_ids(self):
        return ["test-model"]

    def get_entries_snapshot(self):
        return list(self._entries.items())

    async def iter_entries(self):
        return self.get_entries_snapshot()


class _HealthyEngine:
    __module__ = "fusion_mlx.test_doubles"

    def is_dead(self):
        return False

    def is_degraded(self):
        return False


class _ChangingEngine:
    def __init__(self):
        self.dead = False

    def is_dead(self):
        return self.dead

    def is_degraded(self):
        return False


class _BlockedEngine:
    def __init__(self):
        self.gate = threading.Event()

    def is_dead(self):
        self.gate.wait(10)
        return False


def _make_probe_app():
    from fusion_mlx.routes_internal.health import probe_router

    app = FastAPI()
    app.include_router(probe_router)
    install_probe_fastpath_middleware(app)
    return app


@pytest.fixture
def isolated_server_state():
    import fusion_mlx.server as server

    old_pool = server._server_state.get("engine_pool")
    old_preloading = server._server_state.get("preloading")
    server._server_state.pop("engine_pool", None)
    server._server_state["preloading"] = False
    yield server._server_state
    if old_pool is None:
        server._server_state.pop("engine_pool", None)
    else:
        server._server_state["engine_pool"] = old_pool
    server._server_state["preloading"] = old_preloading


def test_healthz_uses_pool_state_instead_of_stale_config(isolated_server_state):
    from fusion_mlx.config import get_config

    cfg = get_config()
    old_ready, old_engine = cfg.ready, cfg.engine
    cfg.ready, cfg.engine = False, None
    isolated_server_state["engine_pool"] = _ProbePool(_HealthyEngine())
    try:
        response = TestClient(_make_probe_app()).get("/healthz")
    finally:
        cfg.ready, cfg.engine = old_ready, old_engine
    assert response.status_code == 200
    assert response.json()["ready"] is True
    assert response.json()["model_loaded"] is True


def test_healthz_rejects_dead_engine(isolated_server_state):
    engine = _HealthyEngine()
    engine.is_dead = lambda: True
    isolated_server_state["engine_pool"] = _ProbePool(engine)
    response = TestClient(_make_probe_app()).get("/healthz")
    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_health_ready_fails_closed_on_probe_error(isolated_server_state):
    pool = _ProbePool(_HealthyEngine())

    def fail_probe():
        raise RuntimeError("pool probe failed")

    pool.get_entries_snapshot = fail_probe
    isolated_server_state["engine_pool"] = pool
    response = TestClient(_make_probe_app()).get("/health/ready")
    assert response.status_code == 503


def test_health_ready_rejects_draining_pool(isolated_server_state):
    from fusion_mlx.config import get_config

    cfg = get_config()
    old_draining = cfg.draining
    cfg.draining = True
    isolated_server_state["engine_pool"] = _ProbePool(_HealthyEngine())
    try:
        response = TestClient(_make_probe_app()).get("/health/ready")
    finally:
        cfg.draining = old_draining
    assert response.status_code == 503


def test_fastpath_fallback_preserves_handler_failure_status(
    isolated_server_state, monkeypatch
):
    from fusion_mlx.middleware import probe_fastpath
    from fusion_mlx.routes_internal.health import probe_router

    isolated_server_state["engine_pool"] = _ProbePool(_HealthyEngine())

    def fail_snapshot():
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(
        "fusion_mlx.routes_internal.health._pool_health_snapshot", fail_snapshot
    )
    monkeypatch.setattr(probe_fastpath, "_FAST_PATHS", frozenset())
    app = FastAPI()
    app.include_router(probe_router)
    response = TestClient(app, raise_server_exceptions=False).get("/healthz")
    assert response.status_code == 503
    assert response.json()["ready"] is False


def _probe_legacy_until_ready():
    client = TestClient(_make_probe_app())
    try:
        for _ in range(100):
            response = client.get("/healthz")
            if response.status_code == 200:
                return
            threading.Event().wait(0.005)
        assert response.status_code == 200
    finally:
        client.close()
        del response


def _legacy_probe_lifecycle(state):
    from fusion_mlx.routes_internal import health

    engine = _ChangingEngine()
    engine_ref = weakref.ref(engine)
    state["engine_pool"] = _ProbePool(engine)
    _probe_legacy_until_ready()
    key = id(engine)
    if key not in health._LEGACY_PROBES:
        raise AssertionError("legacy probe state missing")
    del engine
    state["engine_pool"]._entries.clear()
    for _ in range(5):
        gc.collect()
    return engine_ref() is None, key not in health._LEGACY_PROBES


def test_completed_legacy_probe_does_not_retain_engine(isolated_server_state):
    collected, removed = _legacy_probe_lifecycle(isolated_server_state)
    assert collected
    assert removed


def test_scheduler_cache_stats_snapshot_skips_maintenance_collection():
    from fusion_mlx.scheduler.sched_misc import get_ssd_cache_stats_snapshot

    def fail_collection():
        raise AssertionError("metrics snapshot performed maintenance collection")

    scheduler = SimpleNamespace(
        _step_profile={},
        paged_ssd_cache_manager=None,
        paged_cache_manager=None,
        block_aware_cache=SimpleNamespace(
            get_stats_snapshot=lambda: {"hits": 4, "misses": 1}
        ),
        _collect_cache_counters=fail_collection,
        _cache_rate_tracker=SimpleNamespace(
            get_rates=lambda: {"windows": {}, "cumulative": {"prefix_hits": 4}}
        ),
        _tiered_cache_manager=None,
    )
    result = get_ssd_cache_stats_snapshot(scheduler)
    assert result["prefix_cache"]["hits"] == 4
    assert result["cache_rates"]["cumulative"]["prefix_hits"] == 4


def test_spec_metrics_uses_bounded_pool_snapshot():
    from fusion_mlx.routes_internal.metrics import _render_spec_decode_metrics
    from fusion_mlx.scheduler.spec_decode import DSparkSpecState

    state = DSparkSpecState(SimpleNamespace())
    state.total_spec_steps = 1
    state.total_draft_proposed = 2
    state.total_draft_accepted = 1
    state.accept_histogram = {1: 1}
    scheduler = SimpleNamespace(_dspark_spec_state=state)
    core = SimpleNamespace(scheduler=scheduler)
    entry = SimpleNamespace(engine=SimpleNamespace(engine=core))

    class MutatingEntries:
        def items(self):
            raise RuntimeError("dictionary changed size during iteration")

    pool = SimpleNamespace(
        _entries=MutatingEntries(),
        get_entries_snapshot=lambda: [("test-model", entry)],
    )

    from fusion_mlx import server

    old_pool = server._server_state.get("engine_pool")
    server._server_state["engine_pool"] = pool
    try:
        body = "\n".join(_render_spec_decode_metrics())
    finally:
        server._server_state["engine_pool"] = old_pool
    assert 'fusion_mlx_spec_decode_cycles_total{strategy="dspark_serve"} 1' in body


def test_healthz_dead_engine_check_is_bounded(isolated_server_state):
    async def exercise():
        app = FastAPI()

        @app.get("/healthz")
        async def endpoint():
            from fusion_mlx.routes_internal.health import healthz

            result = await healthz()
            if isinstance(result, JSONResponse):
                return result
            return JSONResponse(result)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            response = await asyncio.wait_for(client.get("/healthz"), timeout=0.5)
            assert response.status_code == 503
            assert response.json()["ready"] is False
            engine.gate.set()
            for _ in range(20):
                await asyncio.sleep(0.01)
                response = await asyncio.wait_for(client.get("/healthz"), timeout=0.5)
                if response.status_code == 200:
                    break
            assert response.status_code == 200

    engine = _BlockedEngine()
    isolated_server_state["engine_pool"] = _ProbePool(engine)
    try:
        asyncio.run(exercise())
    finally:
        engine.gate.set()


def test_healthz_does_not_cache_legacy_engine_health_forever(isolated_server_state):
    import time

    engine = _ChangingEngine()
    isolated_server_state["engine_pool"] = _ProbePool(engine)
    client = TestClient(_make_probe_app())
    for _ in range(50):
        response = client.get("/healthz")
        if response.status_code == 200:
            break
        time.sleep(0.01)
    assert response.status_code == 200
    engine.dead = True
    for _ in range(50):
        response = client.get("/healthz")
        if response.status_code == 503:
            break
        time.sleep(0.01)
    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_scheduler_cache_stats_snapshot_preserves_read_only_fields():
    from fusion_mlx.scheduler.sched_misc import get_ssd_cache_stats_snapshot

    tracker = SimpleNamespace()
    tracker.maybe_snapshot = lambda counters: False
    tracker.get_rates = lambda: {"windows": {}, "cumulative": {"prefix_hits": 4}}
    tiered = SimpleNamespace(
        get_tier_stats=lambda: {"tiered": {"hot_hits": 7, "cold_hits": 2}}
    )
    scheduler = SimpleNamespace(
        _step_profile={},
        paged_ssd_cache_manager=SimpleNamespace(get_stats=lambda: {"loads": 2}),
        paged_cache_manager=SimpleNamespace(cold_block_count=3),
        config=SimpleNamespace(paged_cache_block_size=16),
        block_aware_cache=SimpleNamespace(
            get_stats_snapshot=lambda: {"hits": 4, "misses": 1}
        ),
        _collect_cache_counters=lambda: {"prefix_hits": 4},
        _cache_rate_tracker=tracker,
        _tiered_cache_manager=tiered,
    )
    result = get_ssd_cache_stats_snapshot(scheduler)
    assert result["indexed_blocks"] == 3
    assert result["tiered"] == {"tiered": {"hot_hits": 7, "cold_hits": 2}}
    assert result["cache_rates"] == {
        "windows": {},
        "cumulative": {"prefix_hits": 4},
    }


def test_metrics_does_not_wait_for_paged_cache_locks(isolated_server_state):
    from fusion_mlx.routes_internal.metrics import render_prometheus_metrics

    gate = threading.Event()

    class BusyLock:
        def __enter__(self):
            gate.wait(5)

        def __exit__(self, *args):
            return False

    cache = SimpleNamespace(
        _block_table_lock=BusyLock(),
        _free_queue_lock=BusyLock(),
        stats=SimpleNamespace(
            total_blocks=8,
            allocated_blocks=2,
            free_blocks=6,
            total_tokens_cached=32,
            cow_copies=0,
        ),
        allocated_blocks={},
        free_block_queue=SimpleNamespace(num_free_blocks=6),
    )
    cache.get_stats_snapshot = lambda: cache.stats
    scheduler = SimpleNamespace(
        block_aware_cache=SimpleNamespace(paged_cache=cache),
        get_ssd_cache_stats=lambda: cache.get_stats(),
    )
    isolated_server_state["engine_pool"] = SimpleNamespace(
        _entries={
            "test-model": SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
        },
        get_entries_snapshot=lambda: [
            ("test-model", SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler)))
        ],
    )
    result = []

    def render():
        result.append(render_prometheus_metrics())

    worker = threading.Thread(target=render, daemon=True)
    worker.start()
    worker.join(0.5)
    gate.set()
    worker.join(1)
    assert (
        not worker.is_alive()
    ), "metrics renderer remained blocked on paged-cache locks"
    assert "fusion_mlx_paged_kv_total_blocks 8" in result[0]


def test_repeated_metrics_timeouts_use_one_bounded_renderer(monkeypatch):
    from fusion_mlx.routes_internal import metrics

    release = threading.Event()

    def blocked_render():
        release.wait(2)
        return "late"

    async def exercise():
        monkeypatch.setattr(metrics, "render_prometheus_metrics", blocked_render)
        monkeypatch.setattr(metrics, "_METRICS_RENDER_TIMEOUT_S", 0.01)
        for _ in range(8):
            with pytest.raises(Exception) as exc_info:
                await metrics.prometheus_metrics(_auth=True)
            assert getattr(exc_info.value, "status_code", None) == 503
        return threading.active_count()

    before = threading.active_count()
    after = asyncio.run(exercise())
    release.set()
    assert after - before <= 1, "each timed-out scrape leaked another render thread"
