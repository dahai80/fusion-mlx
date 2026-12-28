import hashlib
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from fusion_mlx.cache.content_block_index import (
    ContentBlockIndex,
    ContentCacheAdapter,
    rope_bhsd,
)
from fusion_mlx.cache.paged_cache import PagedCacheManager, compute_block_hash
from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache


class MockModel:
    def __init__(self, num_layers=1):
        self._num_layers = num_layers
        self.layers = [MagicMock() for _ in range(num_layers)]

    @property
    def args(self):
        args = MagicMock()
        args.num_hidden_layers = self._num_layers
        return args


@pytest.fixture
def mx():
    try:
        import mlx.core as mx

        return mx
    except ImportError:
        pytest.skip("MLX not available")


def _kv_cache_data(mx, num_tokens):
    return [
        {
            "state": (
                mx.ones((1, 8, num_tokens, 64)),
                mx.ones((1, 8, num_tokens, 64)),
            ),
            "cache_type": "KVCache",
            "class_name": "KVCache",
        }
    ]


def _make_cache():
    paged = PagedCacheManager(
        block_size=4,
        max_blocks=100,
        model_name="test-model",
        initial_blocks=100,
    )
    return BlockAwarePrefixCache(model=MockModel(), paged_cache_manager=paged)


def test_scheduler_request_output_preserves_cache_namespace():
    from fusion_mlx.request import Request, SamplingParams
    from fusion_mlx.scheduler import Scheduler

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.uid_to_request_id = {1: "req-1"}
    scheduler._pending_abort_ids = set()
    scheduler.running = {}
    scheduler.tokenizer = SimpleNamespace(decode=MagicMock(return_value="x"))
    scheduler._output_parser_factory = None
    scheduler._output_parser_sessions = {}
    scheduler._request_detokenizers = {}
    scheduler._get_detokenizer = lambda request_id: None
    scheduler._maybe_capture_boundary_snapshot = lambda *args, **kwargs: None
    request = Request(
        request_id="req-1",
        prompt="hello",
        sampling_params=SamplingParams(),
        cache_namespace="canary",
    )
    scheduler.running["req-1"] = request
    response = SimpleNamespace(uid=1, token=42, finish_reason=None, logprobs=None)
    outputs, _ = scheduler._process_batch_responses([response])
    assert outputs[0].cache_namespace == "canary"


def test_real_block_cache_isolates_terminal_partial_by_namespace(mx):
    cache = _make_cache()
    tokens = list(range(10))
    cache.store_cache(
        "canary-store", tokens, _kv_cache_data(mx, 10), cache_namespace="canary"
    )
    miss, miss_remaining = cache.fetch_cache(
        "default-fetch", tokens, cache_namespace="default"
    )
    assert miss is None
    assert miss_remaining == tokens
    hit, hit_remaining = cache.fetch_cache(
        "canary-fetch", tokens, cache_namespace="canary"
    )
    assert hit is not None
    assert hit.num_tokens == 10
    assert hit_remaining == []


def test_live_cache_initializes_zone_quota_from_existing_hot_budget(mx):
    paged = PagedCacheManager(
        block_size=4,
        max_blocks=100,
        model_name="test-model",
        initial_blocks=100,
    )
    cache = BlockAwarePrefixCache(
        model=MockModel(), paged_cache_manager=paged, prefix_quota_bytes=4096
    )
    assert cache.radix_forest is not None
    assert [zone.quota_bytes for zone in cache.radix_forest.zones] == [1024] * 4


def test_real_store_enforces_zone_quota_and_detaches_evicted_prefix(mx, tmp_path):
    from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest, zone_for_prefix

    cache = _make_cache()
    cache.paged_ssd_cache = PagedSSDCacheManager(tmp_path)
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=4)
    first = next(
        tokens
        for tokens in ([token] for token in range(256))
        if zone_for_prefix(cache._radix_reservation_key(tokens)) == 0
    )
    second = next(
        tokens
        for tokens in ([token] for token in range(256, 512))
        if zone_for_prefix(cache._radix_reservation_key(tokens)) == 0
    )
    third = next(
        tokens
        for tokens in ([token] for token in range(512, 768))
        if zone_for_prefix(cache._radix_reservation_key(tokens)) == 0
    )
    cache._radix_reservation_size = lambda data: 8
    cache.store_cache("first", first, _kv_cache_data(mx, 1))
    cache.clear_request_entry_no_free("first")
    assert cache._find_best_prefix_match(first) is not None
    with patch.object(cache.paged_ssd_cache, "save_block", return_value=True) as save:
        cache.store_cache("second", second, _kv_cache_data(mx, 1))
        cache.store_cache("third", third, _kv_cache_data(mx, 1))
    assert save.called
    assert cache._find_best_prefix_match(first) is None
    assert cache._find_best_prefix_match(second) is not None
    assert cache._find_best_prefix_match(third) is not None
    assert cache.radix_forest.zones[0].used_bytes == 16


def test_quota_eviction_detaches_every_prefix_in_the_evicted_sequence(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=16, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    first = list(range(1, 9))
    second = list(range(101, 109))
    cache.store_cache("first", first, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("first")
    assert len(cache._prefix_index) == 2
    table = cache.store_cache("second", second, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("second")
    assert len(table.block_ids) == 2
    assert cache.radix_forest.zones[0].used_bytes == 16
    assert cache._find_best_prefix_match(first) is None
    assert len(cache._prefix_index) == 2
    assert sum(len(refs) for refs in cache._block_id_to_hashes.values()) == 2


def test_block_invalidation_releases_stale_quota_reservation(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    table = cache.store_cache("request", list(range(1, 9)), _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("request")
    assert cache.radix_forest.zones[0].used_bytes == 16
    cache._on_block_freed(table.block_ids[0])
    assert cache.radix_forest.zones[0].used_bytes == 0
    assert cache.radix_forest._prefix_sizes == {}
    assert cache._radix_prefix_hashes == {}
    assert cache._prefix_index == {}


def test_quota_eviction_preserves_blocks_shared_with_live_reservation(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=16, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    first = list(range(1, 9))
    second = [1, 2, 3, 4, 20, 21, 22, 23]
    cache.store_cache("first", first, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("first")
    cache.store_cache("second", second, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("second")
    shared = cache._find_best_prefix_match(first)
    live = cache._find_best_prefix_match(second)
    assert shared is not None
    assert shared[0] == 4
    assert live is not None
    assert live[0] == 8


def test_duplicate_store_does_not_double_charge_quota(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    tokens = list(range(1, 9))
    cache.store_cache("first", tokens, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("first")
    cache.store_cache("duplicate", tokens, _kv_cache_data(mx, 8))
    cache.clear_request_entry_no_free("duplicate")
    assert cache.radix_forest.zones[0].used_bytes == 16
    assert len(cache.radix_forest._prefix_sizes) == 1


def test_oversize_prefix_admitted_and_reusable_through_paged_lookup(mx, tmp_path):
    from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.paged_ssd_cache = PagedSSDCacheManager(tmp_path)
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=4)
    cache._radix_reservation_size = lambda data: 1024
    tokens = [1, 2, 3, 4]
    with patch.object(cache.paged_ssd_cache, "save_block", return_value=True):
        table = cache.store_cache("spill", tokens, _kv_cache_data(mx, 4))
        cache.clear_request_entry_no_free("spill")
    assert table is not None
    # Oversize entries are now admitted as zone-exclusive (quota overshoot),
    # so the blocks are legitimately fetchable; an unadmitted entry would
    # still never be reusable through the paged lookup path.
    assert cache.radix_forest._prefix_sizes
    hit, remaining = cache.fetch_cache("spill-fetch", tokens)
    assert hit is not None


def test_release_prefix_concurrent_with_insertions_is_thread_safe(mx):
    cache = _make_cache()
    tokens = list(range(1, 9))
    table = cache.store_cache("pinned", tokens, _kv_cache_data(mx, 8))
    assert cache.pin_prefix("pin", table)
    barrier = threading.Barrier(9)
    errors = []

    def insert(index):
        try:
            barrier.wait()
            request_id = f"concurrent-{index}"
            values = list(range(100 + index * 8, 108 + index * 8))
            cache.store_cache(request_id, values, _kv_cache_data(mx, 8))
            cache.clear_request_entry_no_free(request_id)
        except Exception as exc:
            errors.append(exc)

    def release():
        try:
            barrier.wait()
            assert cache.release_prefix("pin")
        except Exception as exc:
            errors.append(exc)

    workers = [threading.Thread(target=insert, args=(index,)) for index in range(8)]
    workers.append(threading.Thread(target=release))
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=20)
        assert not worker.is_alive()
    assert errors == []


def test_release_prefix_scans_index_under_cache_lock(mx):
    cache = _make_cache()
    tokens = list(range(1, 5))
    table = cache.store_cache("pinned", tokens, _kv_cache_data(mx, 4))
    assert cache.pin_prefix("pin", table)

    class LockedItems(dict):
        def items(self):
            assert cache._cache_lock._is_owned()
            return super().items()

    cache._prefix_index = LockedItems(cache._prefix_index)
    assert cache.release_prefix("pin")


def test_release_prefix_releases_forest_under_cache_lock(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    table = cache.store_cache("pinned", [1, 2, 3, 4], _kv_cache_data(mx, 4))
    assert cache.pin_prefix("shared", table)
    original = cache.radix_forest.release

    def locked_release(*args, **kwargs):
        assert cache._cache_lock._is_owned()
        return original(*args, **kwargs)

    cache.radix_forest.release = locked_release
    assert cache.release_prefix("shared")


def test_release_prefix_releases_only_matching_reservation(mx):
    from fusion_mlx.cache.radix_forest import NamespacedRadixForest

    cache = _make_cache()
    cache.radix_forest = NamespacedRadixForest(total_quota_bytes=64, n_zones=1)
    cache._radix_reservation_size = lambda data: 16
    pinned_tokens = [1, 2, 3, 4]
    live_tokens = [10, 11, 12, 13]
    table = cache.store_cache("pinned", pinned_tokens, _kv_cache_data(mx, 4))
    cache.clear_request_entry_no_free("pinned")
    cache.store_cache("live", live_tokens, _kv_cache_data(mx, 4))
    cache.clear_request_entry_no_free("live")
    assert cache.pin_prefix("shared", table)
    assert cache.radix_forest.zones[0].used_bytes == 32
    assert cache.release_prefix("shared")
    assert cache.radix_forest.zones[0].used_bytes == 16
    assert cache._find_best_prefix_match(pinned_tokens) is None
    assert cache._find_best_prefix_match(live_tokens) is not None


def test_release_prefix_removes_pinned_prefix_index_ownership(mx):
    cache = _make_cache()
    tokens = [1, 2, 3, 4]
    table = cache.store_cache(
        "pin-source", tokens, _kv_cache_data(mx, 4), cache_namespace="canary"
    )
    assert cache.pin_prefix("shared", table, cache_namespace="canary")
    assert cache._find_best_prefix_match(tokens, cache_namespace="canary") is not None
    assert cache.release_prefix("shared", cache_namespace="canary") is True
    assert cache._find_best_prefix_match(tokens, cache_namespace="canary") is None
    assert cache._prefix_pins.get("shared", cache_namespace="canary") is None


def test_real_named_pin_respects_namespace_and_release():
    cache = _make_cache()
    table = MagicMock(
        block_ids=[cache.paged_cache.allocate_block().block_id],
        generation=cache.paged_cache._generation,
    )
    assert cache.pin_prefix(
        "shared", table, cache_namespace="canary", prefix_role="system"
    )
    assert (
        cache._prefix_pins.get("shared", cache_namespace="canary", prefix_role="system")
        is not None
    )
    assert (
        cache._prefix_pins.get(
            "shared", cache_namespace="default", prefix_role="system"
        )
        is None
    )
    assert not cache.release_prefix("shared", cache_namespace="default")
    assert cache.release_prefix("shared", cache_namespace="canary")


def test_real_content_adapter_warm_start_is_namespace_isolated(mx):
    model = MagicMock()
    model.config = SimpleNamespace(
        rope_theta=10000.0,
        num_key_value_heads=8,
        head_dim=64,
        rope_scaling=None,
    )

    def build_cache(self, prompt, prefix_hits, first_miss, suffix_start, suffix_hits):
        return [object()]

    with patch.object(ContentCacheAdapter, "_build_cache", build_cache):
        adapter = ContentCacheAdapter(
            model, block_size=4, min_weight_bytes=0, min_prompt_tokens=0
        )
        for block_start in (0, 4, 8):
            adapter.store_block(
                list(range(block_start, block_start + 4)),
                _kv_cache_data(mx, 4),
                block_start,
                ["KVCache"],
                cache_namespace="canary",
            )
        edited = [1, 2, 3, 4, 100, 101, 102, 103, 8, 9, 10, 11, 12]
        assert adapter.warm_start(edited) is None
        result = adapter.warm_start(edited, cache_namespace="canary")
        assert result is not None
        cache_list, cached_tokens = result
        assert len(cache_list) == 1
        assert cached_tokens == 12


def test_default_block_hash_matches_legacy_unsalted_hash():
    parent = b"parent"
    tokens = [1, 2, 3, 4]
    legacy = hashlib.sha256()
    legacy.update(b"test-model")
    legacy.update(parent)
    legacy.update(bytes(str(tuple(tokens)), "utf-8"))
    assert (
        compute_block_hash(parent, tokens, model_name="test-model") == legacy.digest()
    )
    assert (
        compute_block_hash(
            parent, tokens, model_name="test-model", cache_namespace="canary"
        )
        != legacy.digest()
    )


def test_content_block_index_isolates_namespaces(mx):
    index = ContentBlockIndex()
    raw = mx.random.normal((1, 4, 4, 32)).astype(mx.float32)
    rotated = rope_bhsd(raw, 0, 10000.0)
    index.store(
        [1, 2, 3, 4],
        rotated,
        raw,
        4,
        32,
        10000.0,
        1.0,
        0,
        cache_namespace="canary",
    )
    assert index.lookup([1, 2, 3, 4], 4, 32, 10000.0, 1.0) is None
    assert (
        index.lookup([1, 2, 3, 4], 4, 32, 10000.0, 1.0, cache_namespace="canary")
        is not None
    )


def test_namespace_registry_bounds_explicit_namespaces():
    from fusion_mlx.admin.cache_namespaces import CacheNamespaceRegistry

    registry = CacheNamespaceRegistry(max_namespaces=2)
    registry.create("canary")
    with pytest.raises(ValueError, match="limit"):
        registry.create("overflow")


def test_server_owned_namespace_registry_maps_only_assigned_principals():
    from fusion_mlx.admin.cache_namespaces import CacheNamespaceRegistry

    registry = CacheNamespaceRegistry()
    assert registry.resolve("unassigned") == "default"
    registry.create("canary")
    registry.assign("principal-a", "canary")
    assert registry.resolve("principal-a") == "canary"
    with pytest.raises(ValueError):
        registry.assign("principal-b", "unknown")


def test_operations_and_namespace_management_mounted_on_production_app():
    from fusion_mlx.server import Server

    app = Server().app
    paths = app.openapi()["paths"]
    assert "/admin/api/operations" in paths
    assert "/admin/api/cache/namespaces" in paths
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/admin/api/operations").status_code == 401


async def test_openai_nonstream_uses_principal_namespace_not_body(monkeypatch):
    import types

    from fusion_mlx.api import openai_models
    from fusion_mlx.api.adapters.base import InternalResponse
    from fusion_mlx.api.adapters.openai import OpenAIAdapter
    from fusion_mlx.api.openai import chat
    from fusion_mlx.engines.base import GenerationOutput

    registry = MagicMock()
    registry.resolve.return_value = "canary"
    monkeypatch.setattr("fusion_mlx.admin.cache_namespaces.REGISTRY", registry)
    fake_server = types.ModuleType("fusion_mlx.server")
    fake_server.resolve_model_with_profile = lambda model: (model, {})
    fake_server.get_max_context_window = lambda model: 0
    monkeypatch.setitem(__import__("sys").modules, "fusion_mlx.server", fake_server)

    captured = {}

    class Engine:
        is_mllm = False

        async def chat(self, **kwargs):
            captured.update(kwargs)
            return GenerationOutput(
                text="ok", prompt_tokens=1, completion_tokens=1, finish_reason="stop"
            )

    async def resolve_engine(*args, **kwargs):
        return Engine()

    async def release_engine(*args, **kwargs):
        return None

    monkeypatch.setattr(chat, "_resolve_engine", resolve_engine)
    monkeypatch.setattr(chat, "_release_engine", release_engine)
    monkeypatch.setattr(chat, "_compile_grammar_for_request", lambda *args: None)
    monkeypatch.setattr(chat, "record_llm_metrics", lambda **kwargs: None)
    monkeypatch.setattr(chat, "record_chat_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(chat, "_adapter", OpenAIAdapter())
    monkeypatch.setattr(
        chat,
        "_gen_to_internal",
        lambda gen, model, request_id: InternalResponse(
            text=gen.text,
            finish_reason=gen.finish_reason,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            request_id=request_id,
            model=model,
        ),
    )
    request = openai_models.ChatCompletionRequest(
        model="test-model", messages=[{"role": "user", "content": "hi"}]
    )
    request.cache_namespace = "cross-namespace-forgery"
    await chat._run_chat(request, principal="principal-a", _skip_cap_check=True)
    registry.resolve.assert_called_with("principal-a")
    assert captured["cache_namespace"] == "canary"


async def test_openai_streaming_uses_principal_namespace_not_body(monkeypatch):
    import types

    from fusion_mlx.admin.cache_namespaces import CacheNamespaceRegistry
    from fusion_mlx.api import openai_models
    from fusion_mlx.engines.base import GenerationOutput

    registry = CacheNamespaceRegistry()
    registry.create("canary")
    registry.assign("principal-a", "canary")
    monkeypatch.setattr("fusion_mlx.admin.cache_namespaces.REGISTRY", registry)
    fake_server = types.ModuleType("fusion_mlx.server")
    fake_server.resolve_model_with_profile = lambda model: (model, {})
    fake_server.get_max_context_window = lambda model: 0
    fake_server.get_settings = lambda: MagicMock(sse_keepalive_seconds=0)
    monkeypatch.setitem(__import__("sys").modules, "fusion_mlx.server", fake_server)
    captured = {}

    class StreamEngine:
        is_mllm = False
        supports_guided_generation = False

        async def stream_chat(self, messages, **kwargs):
            captured.update(kwargs)
            yield GenerationOutput(
                text="ok",
                new_text="ok",
                prompt_tokens=1,
                completion_tokens=1,
                finish_reason="stop",
                finished=True,
            )

    monkeypatch.setattr(
        "fusion_mlx.service.helpers.compute_prompt_tokens_for_messages",
        lambda *args, **kwargs: 1,
    )
    monkeypatch.setattr(
        "fusion_mlx.api.openai.streaming._resolve_streaming_reasoning_parser",
        lambda model: None,
    )
    monkeypatch.setattr(
        "fusion_mlx.api.openai.streaming._resolve_streaming_tool_parser",
        lambda engine, model: None,
    )
    monkeypatch.setattr(
        "fusion_mlx.api.openai.streaming._compile_grammar_for_request",
        lambda *args: None,
    )
    request = openai_models.ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    request.cache_namespace = "cross-namespace-forgery"
    from fusion_mlx.api.openai import streaming

    async for _ in streaming._stream_chat_generator(
        request, StreamEngine(), "test-model", None, principal="principal-a"
    ):
        pass
    assert captured["cache_namespace"] == "canary"
