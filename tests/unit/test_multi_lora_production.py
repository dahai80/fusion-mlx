import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.adapter.multi_lora import AdapterState, MultiLoRARegistry
from fusion_mlx.admin.auth import require_admin
from fusion_mlx.admin.fine_tune_route import _router

logger = logging.getLogger(__name__)


class FakePool:
    def __init__(self, model_id="base", **kwargs):
        self.model_id = model_id
        self.engines = {}
        self.mounts = []
        self.unloads = []
        self.fail_mount = False
        self.process_memory_enforcer = None

    def set_process_memory_enforcer(self, enforcer):
        self.process_memory_enforcer = enforcer

    def set_final_ceiling_callback(self, callback):
        pass

    def set_tier_budget(self, tier, budget):
        pass

    def set_engine_detached_callback(self, callback):
        pass

    def set_settings_manager(self, manager):
        pass

    def get_entry(self, model_id):
        if model_id == self.model_id:
            return SimpleNamespace(model_path="/models/base", engine=object())
        return self.engines.get(model_id)

    async def get_engine(self, model_id, adapter_path=None, **kwargs):
        self.mounts.append((model_id, adapter_path))
        if self.fail_mount:
            raise RuntimeError("mount failed")
        if model_id != self.model_id:
            raise ValueError("unknown model")
        key = f"{model_id}::lora::{adapter_path}"
        engine = SimpleNamespace(adapter_path=adapter_path, running=True)
        self.engines[key] = SimpleNamespace(engine=engine, adapter_path=adapter_path)
        return engine

    async def unload_engine_async(self, model_id):
        self.unloads.append(model_id)
        self.engines.pop(model_id, None)

    async def discover_models_async(self, directories):
        self.discovered_directories = list(directories)

    @property
    def model_count(self):
        return len(self.engines) + int(self.model_id == "base")


@pytest.fixture(autouse=True)
def isolate_adapter_globals(monkeypatch):
    import fusion_mlx.admin.fine_tune_route as routes
    import fusion_mlx.admin.helpers as helpers
    import fusion_mlx.api.openai._common as common
    from fusion_mlx.adapter import multi_lora

    monkeypatch.setitem(helpers._admin_getters, "engine_pool", None)
    monkeypatch.setattr(routes, "_engine_pool_ref", None)
    monkeypatch.setattr(routes, "_fine_tune_service", None)
    monkeypatch.setattr(routes, "_adapter_registry", None)
    monkeypatch.setattr(common, "_adapter_registry", None)
    monkeypatch.setattr(
        multi_lora, "DEFAULT_REGISTRY", multi_lora.LazyDefaultRegistry()
    )
    monkeypatch.delenv("FUSION_LORA_ALLOWED_DIRS", raising=False)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import fusion_mlx.training.service as training_service

    monkeypatch.setattr(training_service, "ADAPTER_BASE_DIR", tmp_path / "none")
    return MultiLoRARegistry(str(tmp_path / "adapters.jsonl"))


@pytest.fixture
def adapter_path(tmp_path):
    path = tmp_path / "adapter"
    path.mkdir()
    (path / "adapters.safetensors").write_bytes(b"weights")
    return str(path)


async def test_register_mount_activate_retire_mutates_live_pool(registry, adapter_path):
    pool = FakePool()
    entry = await registry.mount(pool, "canary", adapter_path, "base")
    assert entry.state == AdapterState.REGISTERED
    assert pool.mounts == [("base", adapter_path)]
    await registry.activate_live(pool, "canary", 0.0)
    assert registry.get("canary").state == AdapterState.ACTIVE
    await registry.retire_live(pool, "canary")
    assert pool.unloads == [f"base::lora::{adapter_path}"]
    assert registry.get("canary").state == AdapterState.RETIRED


async def test_mount_failure_leaves_no_registry_or_engine_state(registry, adapter_path):
    pool = FakePool()
    pool.fail_mount = True
    with pytest.raises(RuntimeError, match="mount failed"):
        await registry.mount(pool, "canary", adapter_path, "base")
    assert registry.get("canary") is None
    assert registry.list_adapters() == []


async def test_mount_rejects_missing_path_and_unknown_model(registry, adapter_path):
    with pytest.raises(ValueError, match="path"):
        await registry.mount(FakePool(), "missing", "/does/not/exist", "base")
    with pytest.raises(ValueError, match="model"):
        await registry.mount(FakePool(), "wrong", adapter_path, "unknown")


async def test_persistence_reload_restores_lifecycle(registry, adapter_path):
    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    await registry.activate_live(pool, "canary", 0.0)
    reloaded = MultiLoRARegistry(registry._path)
    assert reloaded.get("canary").state == AdapterState.ACTIVE
    await reloaded.retire_live(pool, "canary")
    assert pool.unloads


def test_selection_requires_explicit_id_or_unambiguous_positive_share(
    registry, adapter_path
):
    registry.register("off", adapter_path, "base")
    registry.activate("off", 0.0)
    assert registry.resolve("base") is None
    assert registry.resolve("base", adapter_id="off").adapter_id == "off"
    registry.register("on", adapter_path, "base")
    registry.activate("on", 1.0)
    assert registry.resolve("base").adapter_id == "on"
    registry.register("second", adapter_path, "base")
    registry.activate("second", 0.5)
    with pytest.raises(ValueError, match="ambiguous"):
        registry.resolve("base")


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_activate_rejects_invalid_share(registry, adapter_path, share):
    registry.register("canary", adapter_path, "base")
    with pytest.raises(ValueError, match="traffic_share"):
        registry.activate("canary", share)


def _client(registry, pool):
    import fusion_mlx.admin.fine_tune_route as routes

    app = FastAPI()

    app.include_router(_router, prefix="/admin")
    app.dependency_overrides[require_admin] = lambda: True
    app.state.adapter_registry = registry
    routes.set_fine_tune_context(pool, adapter_registry=registry)
    return TestClient(app)


def test_adapter_api_uses_live_pool_and_persists(registry, adapter_path):
    pool = FakePool()
    client = _client(registry, pool)
    response = client.post(
        "/admin/api/adapters",
        json={
            "adapter_id": "canary",
            "adapter_path": adapter_path,
            "base_model": "base",
        },
    )
    assert response.status_code == 200, response.text
    assert pool.mounts == [("base", adapter_path)]
    assert response.json()["state"] == AdapterState.REGISTERED
    assert (
        client.get("/admin/api/adapters").json()["adapters"][0]["adapter_id"]
        == "canary"
    )
    assert (
        client.post(
            "/admin/api/adapters/canary/activate", json={"traffic_share": 0}
        ).status_code
        == 200
    )
    assert client.post("/admin/api/adapters/canary/retire").status_code == 200
    assert pool.unloads == [f"base::lora::{adapter_path}"]
    assert (
        client.post(
            "/admin/api/adapters",
            json={
                "adapter_id": "canary",
                "adapter_path": adapter_path,
                "base_model": "base",
            },
        ).status_code
        == 409
    )


def test_adapter_api_mount_failure_is_not_success(registry, adapter_path):
    pool = FakePool()
    pool.fail_mount = True
    response = _client(registry, pool).post(
        "/admin/api/adapters",
        json={
            "adapter_id": "canary",
            "adapter_path": adapter_path,
            "base_model": "base",
        },
    )
    assert response.status_code == 503
    assert registry.get("canary") is None


def test_adapter_api_requires_auth():
    app = FastAPI()
    app.include_router(_router, prefix="/admin")
    response = TestClient(app).get("/admin/api/adapters")
    assert response.status_code in (401, 403)


async def test_openai_adapter_id_resolves_registry_path(
    registry, adapter_path, monkeypatch
):
    import fusion_mlx.api.openai._common as common

    registry.register("off", adapter_path, "base")
    registry.activate("off", 0.0)
    monkeypatch.setattr(common, "_adapter_registry", registry)
    monkeypatch.setattr(common, "_pool", FakePool())

    async def fake_resolve(model, pool, adapter_path=None):
        return adapter_path

    monkeypatch.setattr(common, "_shared_resolve", fake_resolve)
    assert await common._resolve_engine("base") is None
    assert await common._resolve_engine("base", adapter_id="off") == adapter_path


def test_adapter_model_signature_separates_base_and_variants(adapter_path, tmp_path):
    from pathlib import Path

    from fusion_mlx.cache.model_fingerprint import adapter_model_cache_identity

    base = adapter_model_cache_identity("/models/base")
    first = adapter_model_cache_identity("/models/base", adapter_path)
    assert base != first
    (Path(adapter_path) / "adapters.safetensors").write_bytes(b"changed")
    second = adapter_model_cache_identity("/models/base", adapter_path)
    assert first != second


def test_chat_adapter_id_is_resolved_once_for_acquire_and_release(
    adapter_path, monkeypatch
):
    import fusion_mlx.api.openai.chat as chat
    from fusion_mlx.adapter import multi_lora

    class SelectionRegistry:
        def resolve(self, model_name, adapter_id=None):
            assert model_name == "base"
            assert adapter_id == "canary"
            return SimpleNamespace(adapter_path=adapter_path)

    calls = []

    async def resolve(model, adapter_path=None, expected=None):
        calls.append(("resolve", adapter_path, None))
        return None, None

    async def release(model, adapter_path=None):
        calls.append(("release", adapter_path))

    monkeypatch.setattr(multi_lora, "DEFAULT_REGISTRY", SelectionRegistry())
    monkeypatch.setitem(
        chat._select_adapter_path.__globals__, "_adapter_registry", None
    )
    monkeypatch.setattr(chat, "_resolve_engine_with_identity", resolve)
    monkeypatch.setattr(chat, "_release_engine", release)
    monkeypatch.setattr(
        "fusion_mlx.server.resolve_model_with_profile",
        lambda model: (model, {}),
    )
    request = SimpleNamespace(
        model="base",
        adapters=None,
        adapter_id="canary",
    )
    import asyncio

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(chat._run_chat(request, _skip_cap_check=True))
    assert exc_info.value.status_code == 404
    assert calls == [
        ("resolve", adapter_path, None),
        ("release", adapter_path),
    ]


async def test_streaming_adapter_id_is_resolved_once_for_acquire_and_release(
    adapter_path, monkeypatch
):
    import fusion_mlx.api.openai.streaming as streaming
    from fusion_mlx.adapter import multi_lora

    class SelectionRegistry:
        def resolve(self, model_name, adapter_id=None):
            assert model_name == "base"
            assert adapter_id == "canary"
            return SimpleNamespace(adapter_path=adapter_path)

    calls = []

    async def resolve(model, adapter_path=None, expected=None):
        calls.append(("resolve", adapter_path, None))
        return None, None

    async def release(model, adapter_path=None):
        calls.append(("release", adapter_path))

    monkeypatch.setattr(multi_lora, "DEFAULT_REGISTRY", SelectionRegistry())
    monkeypatch.setitem(
        streaming._select_adapter_path.__globals__, "_adapter_registry", None
    )
    monkeypatch.setattr(streaming, "_resolve_engine_with_identity", resolve)
    monkeypatch.setattr(streaming, "_release_engine", release)
    monkeypatch.setattr(
        "fusion_mlx.server.resolve_model_with_profile",
        lambda model: (model, {}),
    )
    request = SimpleNamespace(
        model="base",
        adapters=None,
        adapter_id="canary",
    )
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await streaming._stream_chat(request, _skip_cap_check=True)
    assert exc_info.value.status_code == 404
    assert calls == [
        ("resolve", adapter_path, None),
        ("release", adapter_path),
    ]


async def test_engine_core_preserves_adapter_cache_identity(mock_model, mock_tokenizer):
    from fusion_mlx.engine_core import EngineCore
    from fusion_mlx.request import SamplingParams

    engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
    engine._running = True
    captured = {}

    def capture(request):
        captured["identity"] = request.adapter_cache_identity

    engine.scheduler.add_request = capture
    await engine.add_request(
        "hello",
        sampling_params=SamplingParams(),
        adapter_cache_identity="adapter-signature",
    )
    assert captured["identity"] == "adapter-signature"


def test_batched_engine_config_isolates_adapter_model_content(adapter_path):
    from fusion_mlx.engines.batched import BatchedEngine

    base = BatchedEngine("base", lora_path="")
    adapted = BatchedEngine("base", lora_path=adapter_path)
    assert base._adapter_cache_identity == ""
    assert adapted._adapter_cache_identity


def test_request_cache_key_includes_adapter_identity():
    from fusion_mlx.request import Request, SamplingParams

    def make(adapter_identity="", image_hash=""):
        return Request(
            request_id="r",
            prompt=[1],
            sampling_params=SamplingParams(),
            adapter_cache_identity=adapter_identity,
            vlm_image_hash=image_hash,
        )

    assert make().vlm_extra_keys_for_cache is None
    assert make("adapter-signature").vlm_extra_keys_for_cache == (
        "adapter:adapter-signature",
    )
    combined = make("adapter-signature", "image-signature").vlm_extra_keys_for_cache
    assert "adapter:adapter-signature" in combined
    assert "image-signature" in combined
    ranged = Request(
        request_id="r",
        prompt=[1],
        sampling_params=SamplingParams(),
        adapter_cache_identity="adapter-signature",
        vlm_cache_key_ranges=[(0, "image-signature")],
    )
    assert ranged.vlm_extra_key_ranges_for_cache == [
        (0, ("adapter:adapter-signature", "image-signature"))
    ]
    ranged.vlm_image_hash = "whole-image"
    assert ranged.vlm_extra_key_ranges_for_cache == [
        (0, ("adapter:adapter-signature", "image-signature"))
    ]


async def test_derived_engine_uses_base_model_for_adapter_identity(
    adapter_path, tmp_path, monkeypatch
):
    from fusion_mlx.cache.model_fingerprint import adapter_model_cache_identity
    from fusion_mlx.engines.batched import BatchedEngine
    from fusion_mlx.pool.engine_pool import EnginePool

    pool = EnginePool()
    base_path = tmp_path / "base"
    base_path.mkdir()
    entry = pool._make_adapter_entry(
        SimpleNamespace(
            model_id="base",
            model_path=str(base_path),
            model_type="llm",
            engine_type="batched",
            estimated_size=1,
            config_model_type="llama",
            thinking_default=None,
            preserve_thinking_default=None,
            model_context_length=128,
            source_repo_id="org/base",
        ),
        adapter_path,
        f"base::lora::{adapter_path}",
    )
    with monkeypatch.context() as patch:
        pool._entries[entry.model_id] = entry
        patch.setattr("fusion_mlx.pool.engine_pool.BatchedEngine", BatchedEngine)
        patch.setattr(BatchedEngine, "start", AsyncMock())
        await pool._load_engine(entry.model_id)
        engine = entry.engine
    assert engine._adapter_cache_identity == adapter_model_cache_identity(
        str(tmp_path / "base"), adapter_path
    )


async def test_legacy_alias_cache_identity_uses_base_model(
    registry, adapter_path, monkeypatch
):
    from starlette.requests import Request as StarletteRequest

    import fusion_mlx.api.openai.chat as chat
    from fusion_mlx.api.openai_models import ChatCompletionRequest

    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    await registry.activate_live(pool, "canary", 0.0)
    import fusion_mlx.api.openai._common as common

    monkeypatch.setattr(common, "_adapter_registry", registry)
    alias = f"base::lora::{adapter_path}"
    request = ChatCompletionRequest(
        model=alias, messages=[{"role": "user", "content": "hello"}]
    )
    seen = {}

    async def run_chat(*args, **kwargs):
        return None

    class Cache:
        def resolve_policy(self, temperature, headers):
            from fusion_mlx.cache.response_cache import CachePolicy

            return CachePolicy.FORCE

        def fingerprint(self, **kwargs):
            seen.update(kwargs)
            return "alias-key"

        def get(self, key):
            return {"id": "cached", "choices": []}

    monkeypatch.setattr(chat, "_run_chat", run_chat)
    monkeypatch.setattr(
        "fusion_mlx.cache.response_cache.get_response_cache", lambda: Cache()
    )
    scope = {"type": "http", "headers": [], "client": ("127.0.0.1", 1)}
    await chat.chat_completions(request, StarletteRequest(scope))
    from fusion_mlx.cache.model_fingerprint import adapter_model_cache_identity

    assert (
        seen["adapters"]
        == f"adapter:{adapter_model_cache_identity('base', adapter_path)}"
    )

    import fusion_mlx.api.openai._common as common
    from fusion_mlx.training.service import FineTuneService

    service = FineTuneService()
    pool = FakePool()
    from fusion_mlx.admin.fine_tune_route import set_fine_tune_context

    set_fine_tune_context(pool, service, adapter_registry=registry)
    common.set_openai_adapter_registry(registry)
    assert service._adapter_registry is common._adapter_registry is registry


def test_fine_tune_context_reuses_resolved_registry_when_omitted(registry, monkeypatch):
    from fusion_mlx.admin import fine_tune_route
    from fusion_mlx.training.service import FineTuneService

    service = FineTuneService()
    monkeypatch.setattr(fine_tune_route, "_adapter_registry", registry)
    fine_tune_route.set_fine_tune_context(FakePool(), service)
    assert service._adapter_registry is registry
    assert fine_tune_route._get_adapter_registry() is registry


def test_scheduler_adapter_identity_scopes_paged_prefix_and_boundary_caches(
    mock_model, mock_tokenizer, tmp_path
):
    from fusion_mlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
    from fusion_mlx.cache.model_fingerprint import adapter_model_cache_identity
    from fusion_mlx.config import SchedulerConfig
    from fusion_mlx.scheduler import Scheduler

    def scheduler(adapter=""):
        config = SchedulerConfig(
            model_name="base",
            max_cache_blocks=8,
            initial_cache_blocks=2,
            adapter_cache_identity=adapter_model_cache_identity("base", adapter),
        )
        return Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)

    base = scheduler()
    first = scheduler("adapter-a")
    second = scheduler("adapter-b")
    assert base._model_cache_sig != first._model_cache_sig != second._model_cache_sig
    assert first.paged_cache_manager.model_name != second.paged_cache_manager.model_name
    tokens = list(range(64))
    hashes = {
        tuple(
            BoundarySnapshotSSDStore.compute_prefix_chain_hashes(
                tokens, 32, item._model_cache_sig, cache_namespace="same"
            )
        )
        for item in (base, first, second)
    }
    assert len(hashes) == 3


def test_response_cache_uses_combined_base_and_adapter_content(adapter_path):
    from fusion_mlx.cache.model_fingerprint import adapter_model_cache_identity
    from fusion_mlx.cache.response_cache import ResponseCache

    cache = ResponseCache()
    messages = [{"role": "user", "content": "hello"}]
    identity = adapter_model_cache_identity("base", adapter_path)
    first = cache.fingerprint("base", messages, adapters=identity)
    second = cache.fingerprint("base", messages, adapters=identity)
    assert first == second
    other = cache.fingerprint(
        "base",
        messages,
        adapters=adapter_model_cache_identity("other-base", adapter_path),
    )
    assert first != other
    unadapted = cache.fingerprint("base", messages)
    assert len(unadapted) == 64
    assert cache.fingerprint(
        "base", messages, cache_namespace="tenant-a"
    ) != cache.fingerprint("base", messages, cache_namespace="tenant-b")


async def test_chat_response_cache_includes_namespace_and_combined_adapter_identity(
    adapter_path, monkeypatch
):
    from starlette.requests import Request as StarletteRequest

    import fusion_mlx.api.openai.chat as chat
    import fusion_mlx.cache.response_cache as response_cache
    from fusion_mlx.admin.cache_namespaces import REGISTRY
    from fusion_mlx.api.openai_models import ChatCompletionRequest

    seen = []

    class Cache:
        def resolve_policy(self, temperature, headers):
            from fusion_mlx.cache.response_cache import CachePolicy

            return CachePolicy.FORCE

        def fingerprint(self, **kwargs):
            seen.append(kwargs)
            return "adapter-key"

        def get(self, key):
            return {"id": "cached", "choices": []}

    async def run_chat(*args, **kwargs):
        raise AssertionError("cache hit must not dispatch inference")

    monkeypatch.setattr(chat, "_run_chat", run_chat)
    monkeypatch.setattr(chat, "_select_adapter_path", lambda *args: adapter_path)
    monkeypatch.setattr(response_cache, "get_response_cache", lambda: Cache())
    monkeypatch.setattr(REGISTRY, "resolve", lambda principal: f"tenant-{principal}")
    request = ChatCompletionRequest(
        model="base", messages=[{"role": "user", "content": "hello"}]
    )
    scope = {"type": "http", "headers": [], "client": ("127.0.0.1", 1)}
    result = await chat.chat_completions(request, StarletteRequest(scope))
    assert result.headers["X-Cache"] == "HIT"
    assert seen[0]["cache_namespace"] == "tenant-127.0.0.0"
    assert seen[0]["adapters"].startswith("adapter:")
    assert seen[0]["adapters"] != adapter_path


async def test_openai_uses_admin_registry_and_legacy_alias(
    registry, adapter_path, monkeypatch
):
    import fusion_mlx.api.openai._common as common

    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    from fusion_mlx.admin import fine_tune_route

    monkeypatch.setattr(fine_tune_route, "_adapter_registry", registry)
    common.set_openai_adapter_registry(registry)
    alias = f"base::lora::{adapter_path}"
    assert common._select_adapter_path(alias) == adapter_path
    await registry.activate_live(pool, "canary", 0.0)
    assert common._select_adapter_path(alias) == adapter_path
    await registry.retire_live(pool, "canary")
    with pytest.raises(ValueError, match="retired adapter alias"):
        common._select_adapter_path(alias)
    assert common._adapter_registry is fine_tune_route._get_adapter_registry()


async def test_legacy_disk_adapter_records_migrate_on_registry_load(
    registry, tmp_path, monkeypatch
):
    import fusion_mlx.training.service as training_service

    adapter_path = tmp_path / "base" / "adapter"
    adapter_path.mkdir(parents=True)
    (adapter_path / "adapters.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(training_service, "ADAPTER_BASE_DIR", tmp_path)
    migrated = MultiLoRARegistry(str(Path(registry._path).parent / "migrated.jsonl"))
    entry = migrated.get("adapter")
    assert entry is not None
    assert entry.base_model == "base"
    assert entry.adapter_path == str(adapter_path)
    assert entry.state == AdapterState.REGISTERED
    assert entry.traffic_share == 0.0
    assert migrated.get("adapter").to_dict()["registered_at"] > 0
    assert (
        json.loads(Path(migrated._path).read_text().splitlines()[0])["state"]
        == "registered"
    )
    restarted = MultiLoRARegistry(migrated._path)
    assert [item.adapter_id for item in restarted.list_adapters()] == ["adapter"]


def test_legacy_disk_adapter_name_collision_is_logged_and_skipped(
    registry, tmp_path, monkeypatch, caplog
):
    import fusion_mlx.training.service as training_service

    for base_model in ("base-a", "base-b"):
        adapter_path = tmp_path / base_model / "shared"
        adapter_path.mkdir(parents=True)
        (adapter_path / "adapters.safetensors").write_bytes(base_model.encode())
    monkeypatch.setattr(training_service, "ADAPTER_BASE_DIR", tmp_path)
    registry_path = Path(registry._path).parent / "collision.jsonl"
    with caplog.at_level(logging.ERROR):
        migrated = MultiLoRARegistry(str(registry_path))
    assert len(migrated.list_adapters()) == 1
    assert migrated.get("shared").base_model == "base-a"
    assert "conflicting legacy adapter" in caplog.text
    persisted = json.loads(registry_path.read_text().splitlines()[0])
    assert persisted["base_model"] == "base-a"


async def test_server_startup_wires_and_reconciles_one_live_registry(
    registry, adapter_path, tmp_path, monkeypatch
):
    import fusion_mlx.api.openai._common as common
    import fusion_mlx.server as server_module
    import fusion_mlx.training.service as training_service
    from fusion_mlx.admin import fine_tune_route
    from fusion_mlx.config import ServerConfig

    monkeypatch.setattr(training_service, "ADAPTER_BASE_DIR", tmp_path / "none")
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", "")
    monkeypatch.setattr(fine_tune_route, "_adapter_registry", registry)
    monkeypatch.setattr(common, "_adapter_registry", None)
    monkeypatch.setattr(server_module, "_pending_single_model", None)
    server = server_module.Server(
        ServerConfig(
            model_dir=str(tmp_path / "models"),
            settings_dir=str(tmp_path / "settings"),
        )
    )
    server._profile_mounted_routes = []
    monkeypatch.setattr(server_module, "EnginePool", FakePool)
    enforcer = SimpleNamespace(start=lambda: None, get_final_ceiling=lambda: 0)
    monkeypatch.setattr(
        server_module, "ProcessMemoryEnforcer", lambda **kwargs: enforcer
    )
    server._training_services = []
    await server._startup()
    service = fine_tune_route._get_service()
    assert common._adapter_registry is service._adapter_registry is registry
    assert registry.list_adapters() == []
    await registry.mount(server.pool, "canary", adapter_path, "base")
    await server._startup()
    # #2081: boot-path reconcile registers the persisted adapter but must
    # NOT pull the base model into memory — engine loads on first request.
    assert server.pool.mounts == []
    assert registry.get("canary") is not None


async def test_completion_adapter_id_forwards_to_chat(monkeypatch):
    import importlib

    from starlette.requests import Request as StarletteRequest

    from fusion_mlx.api.openai_models import CompletionRequest

    completions = importlib.import_module("fusion_mlx.api.openai.completions")
    captured = {}

    async def run_chat(chat_request, **kwargs):
        captured["adapter_id"] = chat_request.adapter_id
        return {"id": "completion", "created": 1, "choices": []}

    monkeypatch.setattr(completions, "_run_chat", run_chat)
    request = CompletionRequest(model="base", prompt="hello", adapter_id="canary")
    scope = {"type": "http", "headers": [], "client": ("127.0.0.1", 1)}
    await completions.completions(request, StarletteRequest(scope))
    assert captured == {"adapter_id": "canary"}


async def test_restart_reconcile_remounts_only_mounted_persisted_adapters(
    registry, adapter_path
):
    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    await registry.mount(pool, "retired", adapter_path, "base")
    await registry.retire_live(pool, "retired")
    before = {entry.adapter_id: entry.to_dict() for entry in registry.list_adapters()}
    restarted_pool = FakePool()
    reloaded = MultiLoRARegistry(registry._path)
    await reloaded.reconcile(restarted_pool)
    assert restarted_pool.mounts == [("base", adapter_path)]
    assert restarted_pool.get_entry(f"base::lora::{adapter_path}") is not None
    assert {
        entry.adapter_id: entry.to_dict() for entry in reloaded.list_adapters()
    } == before
    skipped = MultiLoRARegistry(str(registry._path) + ".offline")
    skipped.register("offline", adapter_path, "not-loaded")
    await skipped.reconcile(restarted_pool)
    assert restarted_pool.mounts == [("base", adapter_path)]
    with pytest.raises(ValueError, match="base model not loaded"):
        await skipped.reconcile(restarted_pool, strict=True)
    await reloaded.reconcile(restarted_pool)
    assert restarted_pool.mounts == [("base", adapter_path)]


async def test_batched_engine_kv_handoff_uses_adapter_cache_identity(
    adapter_path, monkeypatch
):
    from fusion_mlx.engines.batched import BatchedEngine

    engine = BatchedEngine("base", lora_path=adapter_path)
    engine._loaded = True
    engine._tokenizer = SimpleNamespace(encode=lambda text: [1])
    engine._preprocess_messages = lambda messages: messages
    engine._sort_system_first = lambda messages: messages
    engine._apply_chat_template = lambda *args, **kwargs: "prompt"
    captured = {}

    async def add_request(**kwargs):
        captured.update(kwargs)
        return "request-1"

    async def empty_outputs(request_id):
        if False:
            yield None

    async def abort_request(request_id):
        return None

    engine._engine = SimpleNamespace(
        add_request=add_request,
        abort_request=abort_request,
        scheduler=SimpleNamespace(import_kv_state=lambda *args: None),
        stream_outputs=empty_outputs,
    )
    async for _ in engine.stream_chat(
        [{"role": "user", "content": "hello"}],
        kv_handoff=SimpleNamespace(kv_buffers=[]),
    ):
        pass
    assert captured["adapter_cache_identity"] == engine._adapter_cache_identity


def test_adapter_snapshot_restores_original_entry_without_pool_mutation(
    registry, adapter_path
):
    registry.register("canary", adapter_path, "base")
    registry.activate("canary", 0.25)
    before = registry.get("canary").to_dict()
    snapshot = registry.snapshot("canary")
    registry.retire("canary")
    assert registry.get("canary").state == AdapterState.RETIRED
    registry.restore(snapshot)
    assert registry.get("canary").to_dict() == before


async def test_admin_mount_revoked_lease_removes_new_adapter(
    registry, adapter_path, monkeypatch
):
    pool = FakePool()
    client = _client(registry, pool)
    from fusion_mlx.admin.memory_lease import MANAGER

    lease = MANAGER.acquire(job_id="mount-lease", requested_gb=1, min_gb=0, pid=0)
    original_get_engine = pool.get_engine

    async def revoke_lease(*args, **kwargs):
        engine = await original_get_engine(*args, **kwargs)
        MANAGER.release(lease.lease_id)
        return engine

    pool.get_engine = revoke_lease
    response = client.post(
        "/admin/api/adapters",
        json={
            "adapter_id": "canary",
            "adapter_path": adapter_path,
            "base_model": "base",
            "lease_id": lease.lease_id,
            "fencing_token": lease.fencing_token,
        },
    )
    assert response.status_code == 410
    assert response.json()["detail"]["error"] == "lease_gone"
    assert registry.list_adapters() == []
    assert pool.engines == {}


async def test_admin_activate_revoked_lease_restores_timestamps(
    registry, adapter_path, monkeypatch
):
    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    before = registry.get("canary").to_dict()
    client = _client(registry, pool)
    import fusion_mlx.admin.fine_tune_route as route_module
    from fusion_mlx.admin.memory_lease import MANAGER

    original_check = route_module._check_adapter_lease
    checks = 0
    lease = MANAGER.acquire(job_id="activate-lease", requested_gb=1, min_gb=0, pid=0)

    def revoke_on_second_check(body):
        nonlocal checks
        checks += 1
        if checks == 2:
            MANAGER.release(lease.lease_id)
        return original_check(body)

    monkeypatch.setattr(route_module, "_check_adapter_lease", revoke_on_second_check)
    response = client.post(
        "/admin/api/adapters/canary/activate",
        json={
            "traffic_share": 0.5,
            "lease_id": lease.lease_id,
            "fencing_token": lease.fencing_token,
        },
    )
    assert response.status_code == 410
    assert registry.get("canary").to_dict() == before


async def test_admin_retire_revoked_lease_restores_entry_and_live_engine(
    registry, adapter_path, monkeypatch
):
    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    await registry.activate_live(pool, "canary", 0.25)
    before = registry.get("canary").to_dict()
    client = _client(registry, pool)
    import fusion_mlx.admin.fine_tune_route as route_module
    from fusion_mlx.admin.memory_lease import MANAGER

    original_check = route_module._check_adapter_lease
    checks = 0
    lease = MANAGER.acquire(job_id="retire-lease", requested_gb=1, min_gb=0, pid=0)

    def revoke_on_second_check(body):
        nonlocal checks
        checks += 1
        if checks == 2:
            MANAGER.release(lease.lease_id)
        return original_check(body)

    monkeypatch.setattr(route_module, "_check_adapter_lease", revoke_on_second_check)
    response = client.post(
        "/admin/api/adapters/canary/retire",
        json={
            "lease_id": lease.lease_id,
            "fencing_token": lease.fencing_token,
        },
    )
    assert response.status_code == 410
    assert registry.get("canary").to_dict() == before
    assert pool.get_entry(f"base::lora::{adapter_path}") is not None


async def test_legacy_unload_revoked_lease_restores_exact_live_entry(
    registry, adapter_path, tmp_path, monkeypatch
):
    import fusion_mlx.admin.fine_tune_route as routes
    from fusion_mlx.admin.memory_lease import MANAGER
    from fusion_mlx.training.service import FineTuneService

    pool = FakePool()
    svc = FineTuneService()
    svc.set_engine_pool(pool)
    svc.set_adapter_registry(registry)
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    adapter_dir = tmp_path / "base" / "canary"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights")
    await svc.serve_adapter("base", "canary")
    await registry.activate_live(pool, "canary", 0.25)
    before = registry.get("canary").to_dict()
    _client(registry, pool)
    routes.set_fine_tune_context(pool, svc, adapter_registry=registry)
    lease = MANAGER.acquire(
        job_id="legacy-unload-rollback", requested_gb=1, min_gb=0, pid=0
    )
    original_unload = pool.unload_engine_async

    async def revoke_lease(model_id):
        await original_unload(model_id)
        MANAGER.release(lease.lease_id)

    pool.unload_engine_async = revoke_lease
    app = FastAPI()
    app.include_router(_router, prefix="/admin")
    app.dependency_overrides[require_admin] = lambda: True
    response = TestClient(app).post(
        "/admin/api/fine-tune/adapters/base/canary/unload",
        json={"lease_id": lease.lease_id, "fencing_token": lease.fencing_token},
    )
    assert response.status_code == 410
    assert registry.get("canary").to_dict() == before
    assert pool.get_entry(f"base::lora::{adapter_dir}") is not None


async def test_legacy_unload_rejects_adapter_owned_by_other_base(
    registry, adapter_path
):
    from fusion_mlx.training.service import FineTuneService

    pool = FakePool(model_id="other-base")
    await registry.mount(pool, "canary", adapter_path, "other-base")
    service = FineTuneService()
    service.set_engine_pool(pool)
    service.set_adapter_registry(registry)
    service.get_adapter_path = lambda model_id, adapter_name: adapter_path
    assert not await service.unload_adapter_engine("base", "canary")
    assert registry.get("canary").state == AdapterState.REGISTERED
    assert pool.unloads == []


async def test_legacy_aliases_use_same_registry_lifecycle(
    registry, adapter_path, tmp_path, monkeypatch
):

    from fusion_mlx.training.service import FineTuneService

    pool = FakePool()
    svc = FineTuneService()
    svc.set_engine_pool(pool)
    svc.set_adapter_registry(registry)
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    adapter_dir = tmp_path / "base" / "canary"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights")
    result = await svc.serve_adapter("base", "canary")
    assert registry.get("canary") is not None
    assert result["served_model_id"] == f"base::lora::{adapter_dir}"
    assert await svc.unload_adapter_engine("base", "canary")
    assert registry.get("canary").state == AdapterState.RETIRED


async def test_reconcile_remount_false_defers_engine_load(registry, adapter_path):
    # #2081 part 2: boot-path reconcile must not pull full base-model loads
    # (a persisted 27B LoRA adapter jetsam-killed 14 consecutive boots on a
    # memory-pressured host). With remount=False the registry verifies state
    # and defers engine load to the first request.
    pool = FakePool()
    await registry.mount(pool, "canary", adapter_path, "base")
    restarted_pool = FakePool()
    reloaded = MultiLoRARegistry(registry._path)
    await reloaded.reconcile(restarted_pool, remount=False)
    assert restarted_pool.mounts == []
    assert restarted_pool.engines == {}
    assert reloaded.get("canary") is not None
    # Explicit remount on demand still works afterwards.
    await reloaded.reconcile(restarted_pool, remount=True)
    assert restarted_pool.mounts == [("base", adapter_path)]


async def test_mount_idempotent_for_legacy_migrated_entry(registry, adapter_path):
    # #2162 follow-up: _migrate_legacy_adapters pre-registers on-disk
    # adapters at registry init; a later serve_adapter mount of the same
    # (base_model, adapter_path) must be an idempotent no-op that still
    # ensures the engine, not a duplicate-registration failure. Observed:
    # POST /api/fine-tune/adapters/.../serve returned 404 "already
    # registered" for every legacy-migrated adapter.
    pool = FakePool()
    migrated = registry.register("canary", adapter_path, "base")
    entry = await registry.mount(pool, "canary", adapter_path, "base")
    assert entry is migrated
    assert pool.mounts == [("base", adapter_path)]
    assert registry.get("canary") is migrated


async def test_mount_still_rejects_conflicting_duplicate(registry, adapter_path):
    # A same-id entry pointing elsewhere stays a hard error — the operator
    # asked to mount a different adapter under a taken id.
    other = tmp_subdir(adapter_path)
    registry.register("canary", other, "base")
    with pytest.raises(ValueError, match="already registered"):
        await registry.mount(FakePool(), "canary", adapter_path, "base")


def tmp_subdir(adapter_path: str) -> str:
    from pathlib import Path

    sibling = Path(adapter_path).parent / "other"
    sibling.mkdir()
    (sibling / "adapters.safetensors").write_bytes(b"weights")
    return str(sibling)
