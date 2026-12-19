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


def test_async_store_pins_before_releasing_request_reference():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table):
        calls.append("pin")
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
    sched.requests = {"request-1": SimpleNamespace(prefix_id=None)}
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
    )
    assert calls == ["pin", "release"]
    assert sched.requests["request-1"].prefix_id == "spec-hash"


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


def test_admin_release_pin_routes_to_cache(monkeypatch):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin.prefix_cache_route import router

    cache = SimpleNamespace(release_prefix=lambda prefix: prefix == "spec-hash")
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(block_aware_cache=cache),
        _engine=None,
    )
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    monkeypatch.setitem(server_mod._server_state, "engine_pool", pool)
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
    assert (
        client.request(
            "DELETE", "/api/prefix-cache/pins", json={"prefix_id": "missing"}
        ).status_code
        == 404
    )
