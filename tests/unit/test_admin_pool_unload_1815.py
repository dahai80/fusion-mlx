# SPDX-License-Identifier: Apache-2.0
"""#1815: prefill memory guard deadlock recovery.

Two fixes:
- check_ttl_expirations must fall back to _DEFAULT_TTL_SECONDS when neither
  per-model ttl_seconds nor global idle_timeout is set (parity with
  _resolve_effective_ttl) — otherwise idle engines stay resident forever
  while the guard rejects all requests.
- POST /admin/api/pool/unload exposes unload_if_idle_unpinned (force=true
  falls back to a hard unload) for operator recovery.
"""

import asyncio
import time
import types

import pytest

from fusion_mlx.pool import engine_pool as ep


class _Settings:
    ttl_seconds = None


class _Manager:
    def get_settings(self, model_id):
        return _Settings()


def _make_sweep_pool(entries, settings_manager=None):
    pool = ep.EnginePool.__new__(ep.EnginePool)
    pool._settings_manager = (
        settings_manager if settings_manager is not None else _Manager()
    )
    pool._suppress_ttl = False
    pool._ttl_overrides = {}
    pool._entries = entries
    pool._lock = asyncio.Lock()
    return pool


def _make_entry(idle_seconds):
    entry = types.SimpleNamespace(
        engine=types.SimpleNamespace(has_active_requests=lambda: False),
        is_loading=False,
        is_pinned=False,
        last_access=time.time() - idle_seconds,
        in_use=0,
    )
    return entry


class TestSweepDefaultTtlFallback:
    @pytest.mark.asyncio
    async def test_idle_engine_evicted_with_default_ttl(self):
        # #1815 repro: per-model ttl None, global idle None, engine idle 600s+
        # — the sweep must evict via the #1172 default TTL.
        pool = _make_sweep_pool({"m-a": _make_entry(idle_seconds=3600)})
        unloaded = []

        async def _fake_unload(model_id):
            unloaded.append(model_id)

        pool.unload_engine_async = _fake_unload
        expired = await pool.check_ttl_expirations(
            _Manager(), global_idle_timeout_seconds=None
        )
        assert expired == ["m-a"]
        assert unloaded == ["m-a"]

    @pytest.mark.asyncio
    async def test_fresh_engine_not_evicted_with_default_ttl(self):
        pool = _make_sweep_pool({"m-a": _make_entry(idle_seconds=10)})
        expired = await pool.check_ttl_expirations(
            _Manager(), global_idle_timeout_seconds=None
        )
        assert expired == []

    @pytest.mark.asyncio
    async def test_active_engine_last_access_refreshed_not_evicted(self):
        entry = _make_entry(idle_seconds=3600)
        entry.engine.has_active_requests = lambda: True
        pool = _make_sweep_pool({"m-a": entry})
        before = entry.last_access
        expired = await pool.check_ttl_expirations(
            _Manager(), global_idle_timeout_seconds=None
        )
        assert expired == []
        assert entry.last_access > before

    @pytest.mark.asyncio
    async def test_pinned_engine_not_evicted_with_default_ttl(self):
        entry = _make_entry(idle_seconds=3600)
        entry.is_pinned = True
        pool = _make_sweep_pool({"m-a": entry})
        expired = await pool.check_ttl_expirations(
            _Manager(), global_idle_timeout_seconds=None
        )
        assert expired == []

    @pytest.mark.asyncio
    async def test_per_model_ttl_still_wins_over_default(self):
        class Manager:
            def get_settings(self, model_id):
                s = _Settings()
                s.ttl_seconds = 30
                return s

        pool = _make_sweep_pool(
            {"m-a": _make_entry(idle_seconds=60)}, settings_manager=Manager()
        )
        expired = await pool.check_ttl_expirations(
            Manager(), global_idle_timeout_seconds=None
        )
        assert expired == ["m-a"]


class TestAdminPoolUnloadRoute:
    def _make_app_pool(self, entry):
        pool = types.SimpleNamespace(
            get_entry=lambda model_id: entry,
            unload_if_idle_unpinned=None,
            unload_engine_async=None,
        )
        return pool

    @pytest.mark.asyncio
    async def test_safe_unload_success(self, monkeypatch):
        from fusion_mlx.admin import pool_route

        calls = {"safe": 0, "hard": 0}
        pool = self._make_app_pool(entry=types.SimpleNamespace(engine=object()))

        async def _safe(model_id):
            calls["safe"] += 1
            return True

        async def _hard(model_id):
            calls["hard"] += 1

        pool.unload_if_idle_unpinned = _safe
        pool.unload_engine_async = _hard
        monkeypatch.setattr(pool_route, "_get_engine_pool", lambda: pool)

        resp = await pool_route.unload_pool_model(
            pool_route.PoolUnloadRequest(model="m-a", force=False), is_admin=True
        )
        assert resp["unloaded"] is True
        assert resp["forced"] is False
        assert calls == {"safe": 1, "hard": 0}

    @pytest.mark.asyncio
    async def test_safe_refused_without_force_raises_409(self, monkeypatch):
        from fastapi import HTTPException

        from fusion_mlx.admin import pool_route

        pool = self._make_app_pool(entry=types.SimpleNamespace(engine=object()))

        async def _safe(model_id):
            return False

        async def _hard(model_id):
            raise AssertionError("hard unload must not run without force")

        pool.unload_if_idle_unpinned = _safe
        pool.unload_engine_async = _hard
        monkeypatch.setattr(pool_route, "_get_engine_pool", lambda: pool)

        with pytest.raises(HTTPException) as exc:
            await pool_route.unload_pool_model(
                pool_route.PoolUnloadRequest(model="m-a", force=False), is_admin=True
            )
        assert exc.value.status_code == 409

    @pytest.mark.asyncio
    async def test_force_falls_back_to_hard_unload(self, monkeypatch):
        from fusion_mlx.admin import pool_route

        pool = self._make_app_pool(entry=types.SimpleNamespace(engine=object()))

        async def _safe(model_id):
            return False

        async def _hard(model_id):
            pool.hard_called = True

        pool.unload_if_idle_unpinned = _safe
        pool.unload_engine_async = _hard
        monkeypatch.setattr(pool_route, "_get_engine_pool", lambda: pool)

        resp = await pool_route.unload_pool_model(
            pool_route.PoolUnloadRequest(model="m-a", force=True), is_admin=True
        )
        assert resp["unloaded"] is True
        assert resp["forced"] is True
        assert pool.hard_called is True

    @pytest.mark.asyncio
    async def test_unknown_model_404(self, monkeypatch):
        from fastapi import HTTPException

        from fusion_mlx.admin import pool_route

        pool = self._make_app_pool(entry=None)
        monkeypatch.setattr(pool_route, "_get_engine_pool", lambda: pool)

        with pytest.raises(HTTPException) as exc:
            await pool_route.unload_pool_model(
                pool_route.PoolUnloadRequest(model="ghost"), is_admin=True
            )
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_not_loaded_is_noop_ok(self, monkeypatch):
        from fusion_mlx.admin import pool_route

        pool = self._make_app_pool(entry=types.SimpleNamespace(engine=None))

        async def _safe(model_id):
            raise AssertionError("must not touch a non-loaded entry")

        pool.unload_if_idle_unpinned = _safe
        monkeypatch.setattr(pool_route, "_get_engine_pool", lambda: pool)

        resp = await pool_route.unload_pool_model(
            pool_route.PoolUnloadRequest(model="m-a"), is_admin=True
        )
        assert resp["unloaded"] is False
