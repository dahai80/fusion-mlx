# SPDX-License-Identifier: Apache-2.0
import json
from contextlib import nullcontext
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin.auth import require_admin
from fusion_mlx.api.adapters.base import InternalResponse, StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.openai_models import ChatCompletionRequest
from fusion_mlx.cache.pinned_prefix import PinnedPrefixRegistry
from fusion_mlx.scheduler.core import Scheduler
from fusion_mlx.scheduler.sched_admission import _prepare_prefix_cache_for_request
from fusion_mlx.scheduler.sched_cache import _async_store_cache_worker


def _request(prefix_id=None):
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        prefix_id=prefix_id,
    )


class FakePagedCache:
    def __init__(self):
        self.allocated_blocks = {
            1: SimpleNamespace(token_count=256),
            2: SimpleNamespace(token_count=256),
        }
        self.refs = {1: 0, 2: 0}

    def increment_ref(self, block_id):
        if block_id not in self.refs:
            return False
        self.refs[block_id] += 1
        return True

    def release_for_eviction(self, ids):
        for block_id in ids:
            self.refs[block_id] = max(0, self.refs[block_id] - 1)
        return len(ids)


def test_named_pin_keeps_reference_until_explicit_release():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    assert registry.pin("spec-hash", [1, 2]).tokens == 512
    assert cache.refs == {1: 1, 2: 1}
    assert registry.stats() == {"count": 1, "blocks": 2, "tokens": 512}
    assert registry.release("unknown") is False
    assert registry.release("spec-hash") is True
    assert cache.refs == {1: 0, 2: 0}
    assert registry.stats()["count"] == 0


def test_repin_is_idempotent_without_releasing_references():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    assert registry.pin("spec-hash", [1])
    assert registry.pin("spec-hash", [1]).tokens == 256
    assert cache.refs == {1: 1, 2: 0}
    assert registry.release("spec-hash")


def test_same_pin_name_is_isolated_by_namespace_and_role():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    first = registry.pin("shared", [1], cache_namespace="default", prefix_role="system")
    second = registry.pin("shared", [2], cache_namespace="canary", prefix_role="system")
    third = registry.pin(
        "shared", [1, 2], cache_namespace="default", prefix_role="assistant"
    )
    assert first is not None and second is not None and third is not None
    assert cache.refs == {1: 2, 2: 2}
    assert registry.release("shared", cache_namespace="canary", prefix_role="system")
    assert registry.get(
        "shared", cache_namespace="default", prefix_role="system"
    ).block_ids == (1,)
    assert registry.release("shared", cache_namespace="default", prefix_role="system")
    assert registry.get(
        "shared", cache_namespace="default", prefix_role="assistant"
    ).block_ids == (1, 2)


def test_pin_snapshot_is_bounded_and_sanitized():
    registry = PinnedPrefixRegistry(FakePagedCache())
    registry.pin("shared", [1], cache_namespace="canary", prefix_role="system")
    records = registry.snapshot(limit=1)
    assert records == [
        {
            "prefix_id": "shared",
            "cache_namespace": "canary",
            "role": "system",
            "blocks": 1,
            "tokens": 256,
        }
    ]


def test_async_store_pins_before_releasing_request_reference():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table, **kwargs):
        calls.append(("pin", kwargs.get("cache_namespace", "default")))
        return True

    def release(ids):
        calls.append("release")
        return len(ids)

    sched.block_aware_cache = SimpleNamespace(
        store_cache=lambda *args, **kwargs: SimpleNamespace(block_ids=[1, 2]),
        pin_prefix=pin,
        clear_request_entry_no_free=lambda request_id: None,
    )
    sched.paged_cache_manager = SimpleNamespace(release_for_eviction=release)
    sched._stream = None
    sched.requests = {
        "request-1": SimpleNamespace(prefix_id=None, cache_namespace="canary")
    }
    sched._phase_timer = lambda name: nullcontext()
    _async_store_cache_worker(
        sched,
        "request-1",
        [1, 2],
        [],
        None,
        None,
        None,
        None,
        None,
        "spec-hash",
        cache_namespace="canary",
    )
    assert calls == [("pin", "canary"), "release"]
    assert sched.requests["request-1"].prefix_id == "spec-hash"


def test_prepare_forwards_namespace_to_lookup_and_tagged_probe():
    request = SimpleNamespace(
        request_id="r1",
        prefix_id="spec-hash",
        cache_namespace="canary",
        prompt_token_ids=list(range(8)),
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
    )
    namespaces = []

    def fetch(request_id, tokens, **kwargs):
        namespaces.append(kwargs["cache_namespace"])
        return (None, tokens)

    sched = object.__new__(Scheduler)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=fetch,
        clear_request_entry=lambda request_id: None,
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert namespaces == ["canary", "canary"]


def test_prepare_reports_tagged_prefix_even_on_cold_miss():
    request = SimpleNamespace(
        request_id="r1",
        prefix_id="spec-hash",
        prompt_token_ids=list(range(512)),
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
    )
    sched = object.__new__(Scheduler)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=lambda *args, **kwargs: (
            (SimpleNamespace(num_tokens=512), [])
            if args[0].startswith("prefix-probe-")
            else (None, request.prompt_token_ids)
        ),
        clear_request_entry=lambda request_id: None,
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert request.cached_prefix_tokens == 512


def test_generation_output_conversion_preserves_namespace():
    from fusion_mlx.api.openai.grammar import _gen_to_internal
    from fusion_mlx.engines.base import GenerationOutput

    internal = _gen_to_internal(
        GenerationOutput(
            text="ok",
            prompt_tokens=100,
            completion_tokens=7,
            cache_namespace="canary",
        ),
        "test-model",
        "r1",
    )
    assert internal.cache_namespace == "canary"


def test_tagged_response_terminal_evidence():
    from fusion_mlx.api.cache_usage import (
        request_evidence_snapshot,
        reset_request_evidence,
    )

    reset_request_evidence()
    response = InternalResponse(
        text="ok",
        request_id="r1",
        prompt_tokens=100,
        completion_tokens=7,
        cached_tokens=100,
        finish_reason="stop",
        cache_namespace="canary",
        prefix_id="spec-hash",
        prefix_cache_hit=True,
        cached_prefix_tokens=96,
    )
    OpenAIAdapter().format_response(response, _request("spec-hash"))
    evidence = request_evidence_snapshot()[-1]
    assert evidence["cache_namespace"] == "canary"
    assert evidence["completion_tokens"] == 7
    assert evidence["status"] == "succeeded"


def test_tagged_response_usage():
    response = InternalResponse(
        text="ok",
        request_id="r1",
        prompt_tokens=100,
        cached_tokens=80,
        prefix_id="spec-hash",
        prefix_cache_hit=True,
        cached_prefix_tokens=96,
    )
    usage = OpenAIAdapter().format_response(response, _request("spec-hash")).usage
    assert usage.prefix_id == "spec-hash"
    assert usage.prefix_cache_hit is True
    assert usage.cached_prefix_tokens == 96
    assert usage.prompt_cache_hit_tokens == 80
    assert usage.prompt_cache_miss_tokens == 20
    assert usage.prompt_tokens_details.cached_tokens == 96
    assert usage.total_tokens == 100


def test_tagged_stream_usage():
    chunk = StreamChunk(
        is_last=True,
        prompt_tokens=100,
        cached_tokens=80,
        prefix_id="spec-hash",
        prefix_cache_hit=True,
        cached_prefix_tokens=96,
    )
    wire = OpenAIAdapter().format_stream_chunk(chunk, _request("spec-hash"))
    usage = json.loads(wire.removeprefix("data: ").strip())["usage"]
    assert usage["prefix_id"] == "spec-hash"
    assert usage["prefix_cache_hit"] is True
    assert usage["cached_prefix_tokens"] == 96
    assert usage["prompt_cache_hit_tokens"] == 80
    assert usage["prompt_cache_miss_tokens"] == 20
    assert usage["prompt_tokens_details"]["cached_tokens"] == 80
    assert "prefix_cache_miss_tokens" not in usage


def test_tagged_stream_terminal_evidence():
    from fusion_mlx.api.cache_usage import (
        request_evidence_snapshot,
        reset_request_evidence,
    )

    reset_request_evidence()
    chunk = StreamChunk(
        is_last=True,
        prompt_tokens=100,
        completion_tokens=3,
        cached_tokens=96,
        finish_reason="abort",
        cache_namespace="canary",
        prefix_id="spec-hash",
        prefix_cache_hit=True,
        cached_prefix_tokens=96,
    )
    OpenAIAdapter().format_stream_chunk(chunk, _request("spec-hash"))
    evidence = request_evidence_snapshot()[-1]
    assert evidence["cache_namespace"] == "canary"
    assert evidence["completion_tokens"] == 3
    assert evidence["status"] == "aborted"
    assert evidence["partial"] is True


def test_admin_release_rejects_unassigned_namespace(monkeypatch):
    from fusion_mlx.admin.cache_namespaces import CacheNamespaceRegistry
    from fusion_mlx.admin.prefix_cache_route import router

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    registry = CacheNamespaceRegistry()
    monkeypatch.setattr("fusion_mlx.admin.prefix_cache_route.REGISTRY", registry)
    response = TestClient(app).request(
        "DELETE",
        "/api/prefix-cache/pins",
        headers={"Authorization": "Bearer test-key"},
        json={"prefix_id": "shared", "cache_namespace": "canary"},
    )
    assert response.status_code == 403


def test_prepare_forwards_namespace_to_lookup_probe_and_warm_start():
    from fusion_mlx.request import Request, SamplingParams
    from fusion_mlx.scheduler.sched_admission import SchedulingPolicy

    request = Request(
        request_id="r1",
        prompt=list(range(8)),
        sampling_params=SamplingParams(),
        prefix_id="spec-hash",
        cache_namespace="canary",
    )
    request.prompt_token_ids = list(range(8))
    namespaces = []
    warm_namespaces = []

    def fetch(request_id, tokens, **kwargs):
        namespaces.append(kwargs["cache_namespace"])
        return (None, tokens)

    def warm_start(tokens, **kwargs):
        warm_namespaces.append(kwargs["cache_namespace"])
        return None

    sched = object.__new__(Scheduler)
    sched.config = SimpleNamespace(
        max_waiting=32, policy=SchedulingPolicy.FCFS, model_name="test"
    )
    sched._emit_batch_status = lambda: None
    sched.waiting = []
    sched.running = {}
    sched.requests = {}
    sched._has_unfinished_store_futures = lambda: False
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=fetch,
        content_warm_start=warm_start,
        clear_request_entry=lambda request_id: None,
    )
    sched.add_request(request)
    assert namespaces == ["canary"]
    assert warm_namespaces == ["canary"]


def test_admin_release_pin_routes_to_cache(monkeypatch):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin.prefix_cache_route import router

    cache = SimpleNamespace(
        release_prefix=lambda prefix, **kwargs: prefix == "spec-hash"
    )
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(block_aware_cache=cache),
        _engine=None,
    )
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    monkeypatch.setitem(server_mod._server_state, "engine_pool", pool)
    from fusion_mlx.admin.cache_namespaces import REGISTRY

    REGISTRY.create("canary")
    REGISTRY.assign("testclient", "default")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    client = TestClient(app)
    assert (
        client.request(
            "DELETE", "/api/prefix-cache/pins", json={"prefix_id": "spec-hash"}
        ).status_code
        == 200
    )
    REGISTRY.assign("testclient", "canary")
    assert (
        client.request(
            "DELETE",
            "/api/prefix-cache/pins",
            json={
                "prefix_id": "missing",
                "cache_namespace": "canary",
                "role": "system",
            },
        ).status_code
        == 404
    )


def test_admin_release_pin_missing_pool_returns_503(monkeypatch):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin.prefix_cache_route import router

    monkeypatch.setitem(server_mod._server_state, "engine_pool", None)
    from fusion_mlx.admin.cache_namespaces import REGISTRY

    REGISTRY.assign("testclient", "default")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    response = TestClient(app).request(
        "DELETE", "/api/prefix-cache/pins", json={"prefix_id": "missing"}
    )
    assert response.status_code == 503


def test_admin_release_forwards_namespace_and_role(monkeypatch):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin.prefix_cache_route import router

    calls = []

    def release(prefix, **kwargs):
        calls.append((prefix, kwargs))
        return True

    cache = SimpleNamespace(release_prefix=release)
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(block_aware_cache=cache), _engine=None
    )
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    monkeypatch.setitem(server_mod._server_state, "engine_pool", pool)
    from fusion_mlx.admin.cache_namespaces import REGISTRY

    REGISTRY.create("canary")
    REGISTRY.assign("testclient", "canary")
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    response = TestClient(app).request(
        "DELETE",
        "/api/prefix-cache/pins",
        json={
            "prefix_id": "shared",
            "cache_namespace": "canary",
            "role": "system",
        },
    )
    assert response.status_code == 200
    assert calls == [("shared", {"cache_namespace": "canary", "prefix_role": "system"})]
