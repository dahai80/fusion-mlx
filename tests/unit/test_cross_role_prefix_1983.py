# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import threading
import types
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fusion_mlx.admin.auth import require_admin
from fusion_mlx.api.adapters.base import InternalResponse, StreamChunk
from fusion_mlx.api.adapters.openai import OpenAIAdapter
from fusion_mlx.api.openai_models import ChatCompletionRequest
from fusion_mlx.cache.paged_cache import (
    PagedCacheManager,
    compute_block_hash,
    resolve_block_extra_keys,
)
from fusion_mlx.cache.pinned_prefix import PinnedPrefixRegistry
from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache
from fusion_mlx.cache.radix_prefix_cache import RadixPrefixCache
from fusion_mlx.request import Request, SamplingParams
from fusion_mlx.scheduler.core import Scheduler
from fusion_mlx.scheduler.sched_admission import (
    _discard_fetched_prefix,
    _drop_terminal_partial_for_stateful,
    _prepare_prefix_cache_for_request,
    add_request,
)
from fusion_mlx.scheduler.sched_cache import _async_store_cache_worker
from fusion_mlx.scheduler.sched_query import fail_all_requests
from fusion_mlx.scheduler.sched_response import (
    _cleanup_finished,
    _reschedule_running_requests,
)
from fusion_mlx.scheduler.sched_trim import _do_abort_request


def _request(prefix_id=None, prefix_tokens=None):
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        prefix_id=prefix_id,
        prefix_tokens=prefix_tokens,
    )


def _pin(cache, prefix_id, block_ids, prefix_tokens=None, generation=None, **kwargs):
    tokens = list(range(len(block_ids) * cache.block_size))
    return cache.pin_named_prefix(
        prefix_id,
        SimpleNamespace(
            block_ids=list(block_ids),
            num_tokens=len(tokens),
            generation=generation,
        ),
        prefix_tokens=prefix_tokens if prefix_tokens is not None else len(tokens),
        tokens=tokens,
        **kwargs,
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

    def release_for_eviction(self, ids, generation=None):
        for block_id in ids:
            self.refs[block_id] = max(0, self.refs[block_id] - 1)
        return len(ids)

    def truncate_table_for_eviction(self, table, keep_blocks, num_tokens):
        table.block_ids = table.block_ids[:keep_blocks]
        table.num_tokens = num_tokens
        return 0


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
            "generation": None,
        }
    ]


def test_named_pin_rejects_non_aligned_shared_prefix_boundary():
    cache = FakePagedCache()
    prefix_cache = object.__new__(BlockAwarePrefixCache)
    prefix_cache.paged_cache = cache
    prefix_cache.block_size = 256
    prefix_cache._prefix_pins = None
    prefix_cache._prefix_pins_lock = threading.Lock()
    table = SimpleNamespace(block_ids=[1, 2], generation=None)
    assert (
        prefix_cache.pin_named_prefix(
            "spec-hash", table, prefix_tokens=300, tokens=list(range(512))
        )
        is False
    )
    assert cache.refs == {1: 0, 2: 0}


def test_named_pin_rejects_changed_content_for_same_id():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    first = registry.pin(
        "spec-hash", [1, 2], tokens=list(range(512)), prefix_tokens=512
    )
    assert first is not None
    changed = list(range(512))
    changed[-1] = 999
    assert registry.pin("spec-hash", [1, 2], tokens=changed, prefix_tokens=512) is None
    assert cache.refs == {1: 1, 2: 1}


def test_chat_request_prefix_fields_are_independent():
    # Main tagged-probe semantics: prefix_id alone is valid (whole-table
    # pin path); prefix_tokens alone is rejected by the gt=0 field bound.
    assert _request("spec-hash").prefix_tokens is None
    with pytest.raises(ValidationError):
        _request(prefix_tokens=0)
    assert _request("spec-hash", 256).prefix_tokens == 256


def test_async_store_pins_before_releasing_request_reference():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table, **kwargs):
        table.block_ids = table.block_ids[:1]
        table.num_tokens = kwargs["prefix_tokens"]
        calls.append(
            (
                "pin",
                kwargs.get("cache_namespace", "default"),
                table.block_ids,
                kwargs["prefix_tokens"],
            )
        )
        return True

    def release(ids, generation=None):
        calls.append(("release", list(ids), generation))
        return len(ids)

    sched.block_aware_cache = SimpleNamespace(
        store_cache=lambda *args, **kwargs: SimpleNamespace(block_ids=[1, 2]),
        pin_named_prefix=pin,
        clear_request_entry_no_free=lambda request_id: None,
    )
    sched.paged_cache_manager = SimpleNamespace(
        block_size=256, release_for_eviction=release
    )
    sched._stream = None
    sched.requests = {
        "request-1": SimpleNamespace(prefix_id=None, cache_namespace="canary")
    }
    sched._phase_timer = lambda name: nullcontext()
    _async_store_cache_worker(
        sched,
        "request-1",
        [1, 2] * 256,
        [],
        None,
        None,
        None,
        None,
        None,
        "spec-hash",
        cache_namespace="canary",
        prefix_tokens=256,
    )
    # Reviewer finding (PR #1989): pin truncated the table to the shared
    # head ([1]) and released the tail claim (block 2); the worker releases
    # only the retained head instead of double-releasing the tail.
    assert calls == [("pin", "canary", [1], 256), ("release", [1], None)]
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
        prefix_tokens=256,
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
        prompt_token_ids=list(range(512)),
        cached_tokens=0,
        prompt_cache=None,
        remaining_tokens=[],
    )
    sched = object.__new__(Scheduler)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=lambda *args, **kwargs: (
            (SimpleNamespace(num_tokens=512), [])
            if args[0].startswith("prefix-probe-")
            else (None, request.prompt_token_ids)
        ),
        clear_request_entry=lambda request_id: None,
        tagged_hits=0,
        tagged_misses=0,
        tagged_tokens_saved=0,
    )
    _prepare_prefix_cache_for_request(sched, request)
    # Main-tagged-probe semantics: the probe reports the longest
    # token-aligned match independently of the named-prefix settlement.
    assert request.cached_prefix_tokens == 512
    assert sched.block_aware_cache.tagged_misses == 1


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
    usage = OpenAIAdapter().format_response(response, _request("spec-hash", 96)).usage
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
    wire = OpenAIAdapter().format_stream_chunk(chunk, _request("spec-hash", 96))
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


def test_named_pin_supports_cache_block_tables_and_token_pin_api():
    cache = FakePagedCache()
    prefix_cache = object.__new__(BlockAwarePrefixCache)
    prefix_cache.paged_cache = cache
    prefix_cache.block_size = 256
    prefix_cache._find_best_prefix_match = lambda tokens: (2, (1,), 1)
    prefix_cache._pinned_blocks = {}
    prefix_cache._expire_pinned_blocks = lambda: 0
    prefix_cache._cache_lock = nullcontext()
    prefix_cache._prefix_pins = None
    prefix_cache._prefix_pins_lock = __import__("threading").Lock()
    assert _pin(prefix_cache, "spec-hash", [1]) is True
    assert cache.refs[1] == 1
    assert prefix_cache.release_prefix("spec-hash") is True
    assert prefix_cache.pin_prefix([1, 2]) == 1
    assert cache.refs[1] == 1


def test_named_pin_budget_is_fail_closed_without_leaking_references():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache, max_prefixes=1)
    assert registry.pin("one", [1]) is not None
    assert registry.pin("two", [2]) is None
    assert cache.refs == {1: 1, 2: 0}
    assert registry.stats() == {"count": 1, "blocks": 1, "tokens": 256}
    assert registry.pin("one", [1]) is not None
    cache.refs[1] = 0
    registry = PinnedPrefixRegistry(cache, max_blocks=1)
    assert registry.pin("too-large", [1, 2]) is None
    assert cache.refs[1] == 0


def test_named_pin_rejects_whitespace_id():
    registry = PinnedPrefixRegistry(FakePagedCache())
    assert registry.pin("   ", [1]) is None


def test_chat_request_rejects_whitespace_prefix_id():
    with pytest.raises(ValidationError, match="prefix_id"):
        _request("   ", 96)
    assert _request(" spec-hash ", 96).prefix_id == " spec-hash "


def test_reschedule_resets_tagged_prefix_accounting_for_fresh_probe():
    request = Request(
        request_id="retry-prefix",
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
    )
    request.prefix_id = "spec-hash"
    request.cached_prefix_tokens = 96
    request.cached_tokens = 64
    sched = object.__new__(Scheduler)
    sched.running = {request.request_id: request}
    sched.requests = {request.request_id: request}
    sched.waiting = deque()
    sched._prefix_cache_prepared = {request.request_id}

    assert _reschedule_running_requests(sched) == []
    assert request.cached_tokens == 0
    assert request.cached_prefix_tokens == 0
    assert request.request_id not in sched._prefix_cache_prepared
    assert sched.waiting == deque([request])


def test_named_pin_rejects_duplicate_block_ids():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    assert registry.pin("spec-hash", [1, 1]) is None
    assert cache.refs == {1: 0, 2: 0}
    assert registry.stats() == {"count": 0, "blocks": 0, "tokens": 0}


def _clearable_cache(cache_type, paged_cache):
    cache = object.__new__(cache_type)
    cache.paged_cache = paged_cache
    cache._prefix_pins = None
    cache._prefix_pins_lock = threading.Lock()
    cache.block_size = 256
    cache._request_tables = {}
    cache._cache_lock = threading.RLock()
    return cache


def test_block_cache_clear_discards_stale_pin_without_releasing_recycled_block():
    cache = FakePagedCache()
    prefix_cache = _clearable_cache(BlockAwarePrefixCache, cache)
    prefix_cache._prefix_index = {}
    prefix_cache._block_id_to_hashes = {}
    prefix_cache._pinned_blocks = {}
    assert _pin(prefix_cache, "spec-hash", [1])
    assert cache.refs[1] == 1
    cache.clear = lambda: setattr(cache, "refs", {1: 1, 2: 0})
    prefix_cache.reset_stats = lambda: None
    assert prefix_cache.clear() == 0
    assert prefix_cache.get_pinned_prefix_stats()["count"] == 0
    assert prefix_cache.release_prefix("spec-hash") is False
    assert cache.refs[1] == 1


def test_radix_cache_clear_discards_outer_and_inner_pins():
    cache = FakePagedCache()
    radix_cache = _clearable_cache(RadixPrefixCache, cache)
    inner = _clearable_cache(BlockAwarePrefixCache, cache)
    radix_cache._kv_cache = inner
    inner._prefix_index = {}
    inner._block_id_to_hashes = {}
    inner._pinned_blocks = {}
    inner.reset_stats = lambda: None
    cache.clear = lambda: None
    radix_cache._node_index = {}
    radix_cache._roots = {"default": None}
    radix_cache._block_tokens = {}
    radix_cache._block_token_paths = {}
    radix_cache._tenant_nodes = {}
    radix_cache._shared_prefixes = {}
    radix_cache._hits = 0
    radix_cache._misses = 0
    radix_cache._tokens_saved = 0
    radix_cache._tokens_matched_total = 0
    radix_cache._tokens_requested_total = 0
    radix_cache._lookup_latencies = deque()
    assert _pin(radix_cache, "outer", [1])
    assert _pin(inner, "inner", [2])
    radix_cache.clear()
    assert radix_cache.get_pinned_prefix_stats()["count"] == 0
    assert inner.get_pinned_prefix_stats()["count"] == 0
    assert cache.refs == {1: 1, 2: 1}


def _cow_request():
    return SimpleNamespace(
        request_id="r1",
        prefix_id="spec-hash",
        prefix_tokens=256,
        prompt_token_ids=list(range(512)),
        cached_prefix_tokens=0,
        vlm_extra_keys_for_cache=None,
    )


def _cow_scheduler():
    sched = object.__new__(Scheduler)
    sched.model = SimpleNamespace(
        _fusion_paged_pool=SimpleNamespace(block_size=256),
        _fusion_paged_binder=object(),
    )
    sched.block_aware_cache = SimpleNamespace(
        model_name="test-model", tagged_hits=0, tagged_misses=0, tagged_tokens_saved=0
    )
    return sched


def test_cow_donation_records_tagged_prefix(monkeypatch):
    import fusion_mlx.custom_kernels.fusion_paged_kv as paged_kv

    request = _cow_request()
    sched = _cow_scheduler()
    sched.block_aware_cache.match_named_prefix = lambda *args, **kwargs: 256
    monkeypatch.setattr(
        paged_kv, "try_donate_prefix", lambda *args, **kwargs: ([], 256)
    )
    assert sched._try_cow_donate(request)
    assert request.cached_prefix_tokens == 256
    assert request.cached_tokens == 256
    assert request.remaining_tokens == list(range(256, 512))
    assert request.block_table is None
    assert request.shared_prefix_blocks == 1
    assert sched.block_aware_cache.tagged_hits == 1
    assert sched.block_aware_cache.tagged_misses == 0


def _admission_scheduler(request):
    sched = object.__new__(Scheduler)
    sched.requests = {}
    sched.waiting = deque()
    sched.prefilling = deque()
    sched.running = {}
    sched.config = SimpleNamespace(
        max_waiting=32,
        policy="fifo",
        model_name="test-model",
    )
    sched.tokenizer = SimpleNamespace(encode=lambda text: request.prompt_token_ids)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._has_unfinished_store_futures = lambda: False
    sched._should_defer_for_cache_freshness = lambda request: False
    sched.block_aware_cache = SimpleNamespace(
        tagged_hits=0,
        tagged_misses=0,
        tagged_tokens_saved=0,
        content_warm_start=lambda tokens, **kwargs: None,
    )
    return sched


def _named_admission_request(request_id="r1"):
    return Request(
        request_id=request_id,
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=list(range(256)),
        num_prompt_tokens=256,
        prefix_id="spec-hash",
        prefix_tokens=256,
    )


def test_add_request_cow_donation_settles_named_attempt_once(monkeypatch):
    import fusion_mlx.custom_kernels.fusion_paged_kv as paged_kv

    request = _named_admission_request()
    sched = _admission_scheduler(request)
    sched.model = SimpleNamespace(
        _fusion_paged_pool=SimpleNamespace(block_size=256),
        _fusion_paged_binder=object(),
    )
    sched.block_aware_cache.model_name = "test-model"
    sched.block_aware_cache.match_named_prefix = lambda *args, **kwargs: 256
    sched._try_cow_donate = Scheduler._try_cow_donate.__get__(sched)
    monkeypatch.setattr(
        paged_kv, "try_donate_prefix", lambda *args, **kwargs: ([], 256)
    )
    add_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 1
    assert sched.block_aware_cache.tagged_misses == 0
    assert request.cached_prefix_tokens == 256


def test_add_request_deferred_store_defers_named_settlement(monkeypatch):
    import fusion_mlx.service.kv_resume as kv_resume

    monkeypatch.setattr(
        kv_resume, "find_resumable_kv_for_prompt", lambda *args, **kwargs: None
    )
    request = _named_admission_request()
    sched = _admission_scheduler(request)
    sched._has_unfinished_store_futures = lambda: True
    add_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 0
    assert sched.block_aware_cache.tagged_misses == 0
    assert request.request_id not in sched._prefix_cache_prepared


def test_add_request_disk_resume_settles_named_miss_once(monkeypatch):
    import fusion_mlx.service.kv_resume as kv_resume

    monkeypatch.setattr(
        kv_resume,
        "find_resumable_kv_for_prompt",
        lambda *args, **kwargs: SimpleNamespace(cache=[object()], token_offset=128),
    )
    request = _named_admission_request()
    sched = _admission_scheduler(request)
    add_request(sched, request)
    # #1989 review: settlement for prep-bound requests moved to
    # _prepare_prefix_cache_for_request (dedupe — prep re-settled otherwise).
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    sched.block_aware_cache.fetch_cache = lambda *args, **kwargs: (
        None,
        request.prompt_token_ids,
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 0
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_add_request_content_warm_start_settles_named_miss_once(monkeypatch):
    import fusion_mlx.service.kv_resume as kv_resume

    monkeypatch.setattr(
        kv_resume, "find_resumable_kv_for_prompt", lambda *args, **kwargs: None
    )
    request = _named_admission_request()
    sched = _admission_scheduler(request)
    sched.block_aware_cache.content_warm_start = lambda tokens, **kwargs: (
        [object()],
        128,
    )
    add_request(sched, request)
    # #1989 review: settlement for prep-bound requests moved to
    # _prepare_prefix_cache_for_request (dedupe — prep re-settled otherwise).
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    sched.block_aware_cache.fetch_cache = lambda *args, **kwargs: (
        None,
        request.prompt_token_ids,
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 0
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


async def test_strict_repair_preserves_prefix_id(monkeypatch):
    import sys

    from fusion_mlx.api.openai import chat as routes
    from fusion_mlx.engine.base import GenerationOutput

    class RepairEngine:
        is_mllm = False
        supports_guided_generation = False

        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kwargs):
            self.calls.append(kwargs)
            text = '{"value": 200}' if len(self.calls) == 1 else '{"value": 42}'
            return GenerationOutput(text=text, prompt_tokens=4, completion_tokens=5)

    engine = RepairEngine()
    fake_server = types.ModuleType("fusion_mlx.server")
    fake_server.resolve_model_with_profile = lambda model_id: (model_id, {})
    fake_server.get_max_context_window = lambda model_id: 0
    monkeypatch.setitem(sys.modules, "fusion_mlx.server", fake_server)
    monkeypatch.setattr(
        routes, "_resolve_engine", lambda *args, **kwargs: _async_value(engine)
    )
    monkeypatch.setattr(
        routes, "_release_engine", lambda *args, **kwargs: _async_value(None)
    )
    monkeypatch.setattr(routes, "record_llm_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(routes, "record_chat_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        routes, "_compile_grammar_for_request", lambda *args, **kwargs: None
    )
    import fusion_mlx.service.helpers as helpers

    monkeypatch.setattr(
        helpers, "compute_prompt_tokens_for_messages", lambda *args, **kwargs: 0
    )
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "produce a number"}],
        prefix_id="spec-hash",
        prefix_tokens=96,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "NumberOnly",
                "schema": {
                    "type": "object",
                    "properties": {"value": {"type": "integer", "maximum": 100}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        },
    )
    await routes._run_chat(request, _skip_cap_check=True)
    assert len(engine.calls) == 2
    assert [call.get("prefix_id") for call in engine.calls] == [
        "spec-hash",
        "spec-hash",
    ]
    assert [call.get("prefix_tokens") for call in engine.calls] == [96, 96]


async def _async_value(value):
    return value


def _minimal_block_cache(paged_cache):
    cache = object.__new__(BlockAwarePrefixCache)
    cache.paged_cache = paged_cache
    cache.block_size = 256
    cache._prefix_pins = None
    cache._prefix_pins_lock = threading.Lock()
    cache.block_size = 256
    cache._cache_lock = threading.RLock()
    cache.expected_num_layers = 1
    cache._pinned_blocks = {}
    cache._last_pin_expiry_check = float("inf")
    cache._hits = 0
    cache._misses = 0
    cache._tokens_saved = 0
    cache._partial_block_skips = 0
    cache._partial_tokens_skipped = 0
    cache._tokens_matched_total = 0
    cache._tokens_requested_total = 0
    cache._last_partial_tokens_skipped = 0
    cache._last_tokens_to_next_block = 0
    cache._request_tables = {}
    cache._hit_buckets = {
        "<1k": (0, 0),
        "1k-8k": (0, 0),
        "8k-32k": (0, 0),
        "32k+": (0, 0),
    }
    cache._lookup_latencies_ms = deque()
    cache.tagged_hits = 0
    cache.tagged_misses = 0
    cache.tagged_tokens_saved = 0
    cache.paged_cache.reset_stats = lambda: None
    return cache


def test_reset_stats_clears_named_attempt_accounting():
    cache = _minimal_block_cache(FakePagedCache())
    cache.tagged_hits = 2
    cache.tagged_misses = 3
    cache.tagged_tokens_saved = 512
    cache.reset_stats()
    assert cache.tagged_hits == 0
    assert cache.tagged_misses == 0
    assert cache.tagged_tokens_saved == 0


def test_radix_clear_resets_named_attempt_accounting():
    cache = object.__new__(RadixPrefixCache)
    cache._cache_lock = threading.Lock()
    cache._prefix_pins_lock = threading.Lock()
    cache._prefix_pins = None
    cache._request_tables = {}
    cache._node_index = {}
    cache._block_tokens = {}
    cache._block_token_paths = {}
    cache._tenant_nodes = {}
    cache._shared_prefixes = {}
    cache._hits = 2
    cache._misses = 3
    cache._tokens_saved = 512
    cache._tokens_matched_total = 512
    cache._tokens_requested_total = 1024
    cache._lookup_latencies = deque()
    cache.tagged_hits = 2
    cache.tagged_misses = 3
    cache.tagged_tokens_saved = 512
    cache._kv_cache = SimpleNamespace(clear=lambda: 0)
    cache.clear()
    assert cache.tagged_hits == 0
    assert cache.tagged_misses == 0
    assert cache.tagged_tokens_saved == 0


def test_radix_reset_stats_clears_named_attempt_accounting():
    cache = object.__new__(RadixPrefixCache)
    cache._hits = 0
    cache._misses = 0
    cache._tokens_saved = 0
    cache._tokens_matched_total = 0
    cache._tokens_requested_total = 0
    cache._lookup_latencies = deque()
    cache.tagged_hits = 2
    cache.tagged_misses = 3
    cache.tagged_tokens_saved = 512
    cache.reset_stats()
    assert cache.tagged_hits == 0
    assert cache.tagged_misses == 0
    assert cache.tagged_tokens_saved == 0


def test_production_block_cache_reports_named_pin_metrics():
    paged_cache = FakePagedCache()
    paged_cache.get_memory_usage = lambda: {}
    cache = _minimal_block_cache(paged_cache)
    assert _pin(cache, "spec-hash", [1, 2])
    assert cache.get_stats_dict()["pinned"] == {
        "count": 1,
        "blocks": 2,
        "tokens": 512,
    }
    assert cache.release_prefix("spec-hash")


def test_production_radix_cache_reports_named_pin_metrics():
    paged_cache = FakePagedCache()
    paged_cache.get_memory_usage = lambda: {}
    cache = object.__new__(RadixPrefixCache)
    cache.paged_cache = paged_cache
    cache._prefix_pins = None
    cache._prefix_pins_lock = threading.Lock()
    cache.block_size = 256
    cache._hits = 0
    cache._misses = 0
    cache._tokens_saved = 0
    cache._tokens_matched_total = 0
    cache._tokens_requested_total = 0
    cache.tagged_hits = 0
    cache.tagged_misses = 0
    cache.tagged_tokens_saved = 0
    cache._request_tables = {}
    cache._lookup_latencies = deque()
    cache.block_size = 256
    assert _pin(cache, "spec-hash", [1, 2])
    assert cache.get_stats_dict()["pinned"] == {
        "count": 1,
        "blocks": 2,
        "tokens": 512,
    }


def test_named_pin_rolls_back_on_concurrent_conflict():
    cache = FakePagedCache()
    registry = PinnedPrefixRegistry(cache)
    first = registry.pin("spec-hash", [1])
    assert first is not None
    original_increment = cache.increment_ref

    def conflicting_pin(block_id):
        registry._pins["spec-hash"] = first
        return original_increment(block_id)

    cache.increment_ref = conflicting_pin
    assert registry.pin("spec-hash", [2]) is None
    assert cache.refs == {1: 1, 2: 0}


def test_sync_store_pins_before_releasing_request_reference():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table, **kwargs):
        calls.append(("pin", prefix, table.block_ids, kwargs["prefix_tokens"]))
        return True

    sched.block_aware_cache = SimpleNamespace(
        store_cache=lambda *args, **kwargs: SimpleNamespace(block_ids=[1, 2]),
        pin_named_prefix=pin,
        clear_request_entry_no_free=lambda request_id: None,
    )
    sched.paged_cache_manager = SimpleNamespace(
        block_size=256,
        release_for_eviction=lambda ids, generation=None: calls.append(
            ("release", list(ids), generation)
        ),
    )
    sched._stream = None
    sched.requests = {"request-1": SimpleNamespace(prefix_id=None)}
    sched._phase_timer = lambda name: nullcontext()
    _async_store_cache_worker(
        sched,
        "request-1",
        [1, 2] * 256,
        [],
        None,
        None,
        None,
        None,
        None,
        "spec-hash",
        prefix_tokens=512,
    )
    # Full boundary (512 tokens = both blocks retained): the pin's truncate
    # releases nothing, so the worker releases the whole retained head.
    assert calls == [
        ("pin", "spec-hash", [1, 2], 512),
        ("release", [1, 2], None),
    ]


def test_prepare_probes_after_named_settlement():
    request = SimpleNamespace(
        request_id="r1",
        prefix_id="spec-hash",
        prefix_tokens=256,
        prompt_token_ids=list(range(512)),
        cached_tokens=0,
        prompt_cache=None,
        remaining_tokens=[],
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
    sched._specprefill_draft_model = None
    sched._find_relevant_inflight_store = lambda request: None
    sched._bypass_hot_cache_under_pressure = lambda: False
    sched._cache_list_needs_boundary_snapshot = lambda cache: False
    sched._trim_prompt_cache_for_generation = lambda cache: False
    sched.paged_cache_manager = SimpleNamespace(
        delete_block_table=lambda request_id: None
    )
    lookups = []

    def fetch(request_id, *args, **kwargs):
        lookups.append(request_id)
        return SimpleNamespace(block_ids=[], num_tokens=512), []

    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=fetch,
        reconstruct_cache=lambda *args, **kwargs: [],
        preload_blocks_async=lambda table: None,
        clear_request_entry_no_free=lambda request_id: None,
        clear_request_entry=lambda request_id: None,
    )
    _prepare_prefix_cache_for_request(sched, request)
    # Main tagged-probe semantics: prep always probes the longest
    # token-aligned match after named-prefix settlement.
    assert lookups == ["r1", "prefix-probe-r1"]
    assert request.cached_prefix_tokens == 512
    assert sched.block_aware_cache.tagged_misses == 1


def test_prepare_without_block_cache_does_not_probe_none():
    request = SimpleNamespace(
        request_id="r1",
        prefix_id="spec-hash",
        prefix_tokens=1,
        prompt_token_ids=[1],
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
        cached_tokens=0,
        prompt_cache=None,
        remaining_tokens=[],
    )
    sched = object.__new__(Scheduler)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    sched.block_aware_cache = None
    _prepare_prefix_cache_for_request(sched, request)
    assert request.cached_prefix_tokens == 0


def test_tagged_usage_keeps_automatic_cache_accounting_separate():
    response = InternalResponse(
        text="ok",
        request_id="r1",
        prompt_tokens=100,
        cached_tokens=80,
        prefix_id="spec-hash",
        prefix_cache_hit=True,
        cached_prefix_tokens=96,
    )
    usage = OpenAIAdapter().format_response(response, _request("spec-hash", 96)).usage
    # Main tagged semantics: with a prefix boundary the details report the
    # tag-scoped cached_prefix_tokens; the automatic split stays in
    # prompt_cache_hit_tokens / prompt_cache_miss_tokens.
    assert usage.prompt_tokens_details.cached_tokens == 96
    assert usage.prompt_cache_hit_tokens == 80
    assert usage.cached_prefix_tokens == 96


def test_admin_release_uses_production_scheduler_resolver(monkeypatch):
    import fusion_mlx.server as server_mod
    from fusion_mlx.admin.prefix_cache_route import router
    from fusion_mlx.pool.engine_pool import EnginePool

    cache = SimpleNamespace(
        release_prefix=lambda prefix, **kwargs: prefix == "spec-hash"
    )
    scheduler = SimpleNamespace(block_aware_cache=cache)
    engine = SimpleNamespace(
        _engine=SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
    )
    pool = SimpleNamespace(_entries={"m1": SimpleNamespace(engine=engine)})
    monkeypatch.setitem(server_mod._server_state, "engine_pool", pool)
    original = EnginePool._resolve_scheduler_from_engine
    calls = []

    def resolve(candidate):
        calls.append(candidate)
        return original(candidate)

    monkeypatch.setattr(EnginePool, "_resolve_scheduler_from_engine", resolve)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    client = TestClient(app)
    response = client.request(
        "DELETE", "/api/prefix-cache/pins", json={"prefix_id": "spec-hash"}
    )
    assert response.status_code == 200
    assert calls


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
            "DELETE", "/api/prefix-cache/pins", json={"prefix_id": "   "}
        ).status_code
        == 422
    )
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


def _block_ssd_payload(paged_cache):
    import mlx.core as mx

    keys = mx.zeros((1, 1, 4, 1), dtype=mx.float16)
    values = mx.zeros((1, 1, 4, 1), dtype=mx.float16)
    return (
        [(keys, values)],
        {
            "model_name": paged_cache.model_name,
            "num_layers": 1,
            "block_size": 4,
            "layer_cache_types": ["KVCache"],
        },
    )


def test_reconstruction_rejects_rehashed_block_same_generation():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 4
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    original = paged_cache.allocate_block()
    assert original is not None
    paged_cache.register_block_hash(original, [1, 2, 3, 4])
    original_load = lambda block_hash: _block_ssd_payload(paged_cache)
    cache.paged_ssd_cache = SimpleNamespace(load_block_with_metadata=original_load)

    def load_then_rehash(block_hash):
        original.block_hash = b"replacement"
        return original_load(block_hash)

    cache.paged_ssd_cache.load_block_with_metadata = load_then_rehash
    table, _ = cache.fetch_cache("rehashed-restore", [1, 2, 3, 4])
    assert table.block_hashes
    assert original.ref_count == 2
    assert cache.reconstruct_cache(table) is None
    assert table.block_ids == []
    assert original.ref_count == 1


def test_reconstruction_partial_truncation_never_frees_replacement_owner():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 4
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    first = paged_cache.allocate_block()
    dropped = paged_cache.allocate_block()
    assert first is not None and dropped is not None
    paged_cache.register_block_hash(first, [1, 2, 3, 4])
    paged_cache.register_block_hash(dropped, [5, 6, 7, 8], first.block_hash)
    table, _ = cache.fetch_cache("partial-stale-restore", [1, 2, 3, 4, 5, 6, 7, 8])
    original_load = lambda block_hash: _block_ssd_payload(paged_cache)
    cache.paged_ssd_cache = SimpleNamespace(load_block_with_metadata=original_load)
    replacement = None

    original_dropped_hash = dropped.block_hash

    def recycle_dropped_block(block_hash):
        nonlocal replacement
        if block_hash == original_dropped_hash:
            table.block_ids.pop()
            table.block_hashes.pop()
            table.block_epochs.pop()
            paged_cache.free_block(dropped.block_id)
            replacement = paged_cache.allocate_block()
            replacement.block_hash = b"replacement"
            table.block_ids.append(replacement.block_id)
        return original_load(block_hash)

    cache.paged_ssd_cache.load_block_with_metadata = recycle_dropped_block
    reconstructed = cache.reconstruct_cache(table)
    assert reconstructed is not None
    assert reconstructed[0].offset == 4
    assert replacement is not None
    assert replacement.ref_count == 1
    assert table.block_ids == [first.block_id]
    assert table.block_hashes == [first.block_hash]
    assert first.ref_count == 2


def test_discard_releases_valid_claim_before_later_stale_block():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.clear_request_entry_no_free = lambda request_id: None
    blocks = paged_cache.get_new_blocks(2)
    for block in blocks:
        paged_cache.register_block_hash(block, [1, 2, 3, 4])
    table = paged_cache.create_block_table("partial-discard")
    for block in blocks:
        paged_cache.add_block_to_table(table, block, 4)
        paged_cache.increment_ref(block.block_id)
    blocks[1].ref_count = 0
    paged_cache.free_block(blocks[1].block_id)
    replacement = paged_cache.allocate_block()
    replacement.block_hash = b"replacement"
    sched = SimpleNamespace(paged_cache_manager=paged_cache, block_aware_cache=cache)
    request = SimpleNamespace(request_id="partial-discard")

    _discard_fetched_prefix(sched, request, table)

    assert blocks[0].ref_count == 1
    assert replacement.ref_count == 1
    assert table.block_ids == []


def test_stateful_partial_drop_tolerates_legacy_table_metadata():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    blocks = paged_cache.get_new_blocks(2)
    blocks[0].token_count = 4
    blocks[1].token_count = 2
    for block in blocks:
        paged_cache.register_block_hash(block, [1, 2, 3, 4])
    table = SimpleNamespace(
        request_id="legacy-partial",
        block_ids=[block.block_id for block in blocks],
        block_hashes=[block.block_hash for block in blocks],
        num_tokens=6,
    )
    sched = SimpleNamespace(
        paged_cache_manager=paged_cache,
        _model_has_stateful_non_sliceable_cache=lambda: True,
    )

    result = _drop_terminal_partial_for_stateful(sched, table, [1, 2, 3, 4, 5, 6])

    assert result.block_ids == [blocks[0].block_id]
    assert result.num_tokens == 4
    assert blocks[1].ref_count == 0


def test_named_pin_truncation_releases_dropped_table_claim():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 4
    blocks = paged_cache.get_new_blocks(2)
    table = paged_cache.create_block_table("named-truncate-valid")
    for index, block in enumerate(blocks):
        paged_cache.register_block_hash(block, [index * 4 + 1])
        paged_cache.add_block_to_table(table, block, 4)
        paged_cache.increment_ref(block.block_id)

    assert cache.pin_named_prefix(
        "named-truncate-valid",
        table,
        prefix_tokens=4,
        tokens=list(range(8)),
    )
    assert table.block_ids == [blocks[0].block_id]
    assert blocks[0].ref_count == 3
    assert blocks[1].ref_count == 1


def test_named_pin_truncation_releases_only_matching_table_claims():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 4
    blocks = paged_cache.get_new_blocks(2)
    table = paged_cache.create_block_table("named-truncate")
    for index, block in enumerate(blocks):
        paged_cache.register_block_hash(block, [index * 4 + 1])
        paged_cache.add_block_to_table(table, block, 4)
        paged_cache.increment_ref(block.block_id)
    paged_cache.free_block_queue.popleft_n(paged_cache.free_block_queue.num_free_blocks)
    paged_cache.free_block(blocks[1].block_id)
    assert paged_cache.free_block(blocks[1].block_id) is True
    replacement = paged_cache.allocate_block()
    replacement.block_hash = b"replacement"

    assert cache.pin_named_prefix(
        "named-truncate",
        table,
        prefix_tokens=4,
        tokens=list(range(8)),
    )
    assert table.block_ids == [blocks[0].block_id]
    assert blocks[0].ref_count == 3
    assert replacement.ref_count == 1


def test_named_prep_losing_kv_resume_releases_fetched_table_claims(monkeypatch):
    paged_cache = PagedCacheManager(block_size=256, max_blocks=4, initial_blocks=4)
    block = paged_cache.allocate_block()
    assert block is not None
    block.token_count = 256
    paged_cache.register_block_hash(block, list(range(256)))
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 256
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    cache._find_best_prefix_match = lambda *args, **kwargs: None
    cache.preload_blocks_async = lambda table: None
    cache.reconstruct_cache = lambda table: [object()]
    cache.match_named_prefix = lambda *args, **kwargs: 256
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    sched.block_aware_cache = cache
    sched.paged_cache_manager = paged_cache
    request.kv_resume_seeded = True
    request.prompt_cache = [object()]
    request.cached_tokens = 512
    original_prompt_cache = request.prompt_cache
    _prepare_prefix_cache_for_request(sched, request)
    assert block.ref_count == 1
    assert request.block_table is None
    assert request.prompt_cache is original_prompt_cache
    assert cache.tagged_misses == 1


def test_stale_reconstruction_rejects_recycled_block_without_releasing_new_owner():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = 4
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    original = paged_cache.allocate_block()
    assert original is not None
    paged_cache.register_block_hash(original, [1, 2, 3, 4])
    cache.paged_ssd_cache = SimpleNamespace(
        load_block_with_metadata=lambda block_hash: _block_ssd_payload(paged_cache)
    )
    original_load = cache.paged_ssd_cache.load_block_with_metadata

    def load_then_clear(block_hash):
        paged_cache.clear()
        replacement = paged_cache.allocate_block()
        replacement.block_hash = b"replacement"
        return original_load(block_hash)

    cache.paged_ssd_cache.load_block_with_metadata = load_then_clear
    table, _ = cache.fetch_cache("stale-restore", [1, 2, 3, 4])
    assert table.block_hashes
    assert original.ref_count == 2
    result = cache.reconstruct_cache(table)
    assert result is None
    assert table.block_ids == []
    assert paged_cache.allocated_blocks[original.block_id].block_hash == b"replacement"
    assert paged_cache.allocated_blocks[original.block_id].ref_count == 1


def test_real_paged_clear_does_not_release_recycled_block_reference():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=4, initial_blocks=4)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = paged_cache.block_size
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    old_block = paged_cache.allocate_block()
    assert old_block is not None
    old_block.token_count = 4
    assert _pin(cache, "stale", [1], generation=paged_cache._generation)
    assert old_block.ref_count == 2
    cache.clear()
    new_block = paged_cache.allocate_block()
    assert new_block is not None
    assert new_block.block_id == old_block.block_id
    assert new_block is not old_block
    assert new_block.ref_count == 1
    assert cache.release_prefix("stale") is False
    assert new_block.ref_count == 1


def test_real_paged_clear_serializes_with_named_pin_release():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=4, initial_blocks=4)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = paged_cache.block_size
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    block = paged_cache.allocate_block()
    assert block is not None
    block.token_count = 4
    assert _pin(cache, "spec-hash", [1], generation=paged_cache._generation)
    cache.clear()
    assert paged_cache.allocate_block() is not None
    started = threading.Barrier(3)
    outcomes = []
    lock = threading.Lock()

    def release():
        started.wait()
        outcome = cache.release_prefix("spec-hash")
        with lock:
            outcomes.append(("release", outcome))

    def clear_again():
        started.wait()
        cache.clear()
        with lock:
            outcomes.append(("clear", True))

    threads = [threading.Thread(target=release), threading.Thread(target=clear_again)]
    for thread in threads:
        thread.start()
    started.wait()
    for thread in threads:
        thread.join(timeout=4)
        assert not thread.is_alive()
    assert ("release", False) in outcomes
    assert ("clear", True) in outcomes
    assert paged_cache.allocate_block().ref_count == 1


def test_abort_rejects_stale_table_after_clear_recycles_block():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    request = Request(
        request_id="stale-abort",
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
    )
    table = paged_cache.create_block_table(request.request_id)
    paged_cache.add_block_to_table(table, paged_cache.allocate_block(), 4)
    paged_cache.clear()
    replacement = paged_cache.allocate_block()
    assert replacement.block_id == table.block_ids[0]
    assert replacement.ref_count == 1
    sched = object.__new__(Scheduler)
    sched.requests = {request.request_id: request}
    sched.waiting = deque()
    sched.prefilling = deque()
    sched.running = {}
    sched.finished_req_ids = set()
    sched.request_id_to_uid = {}
    sched.uid_to_request_id = {}
    sched._prefill_states = {}
    sched._pending_abort_ids = set()
    sched._deferred_clear_at = None
    sched._pending_async_removes = []
    sched._inflight_store_futures = {}
    sched._specprefill_active_request_id = None
    sched._boundary_cache_snapshots = {}
    sched._boundary_snapshot_store = None
    sched._stream = None
    sched._closing = True
    sched._vlm_mtp_active = {}
    sched._spec_decode_state = None
    sched._dspark_spec_state = None
    sched._inkling2_dspark_state = None
    sched._dflash_spec_state = None
    sched._dflash2_spec_state = None
    sched._ngram_spec_state = None
    sched.model = SimpleNamespace()
    sched.paged_cache_manager = paged_cache
    sched.block_aware_cache = SimpleNamespace(
        clear_request_entry_no_free=lambda request_id: None
    )
    sched._cleanup_detokenizer = lambda request_id: None
    sched._cleanup_output_parser_session = lambda request_id: None
    assert _do_abort_request(sched, request.request_id)
    assert replacement.ref_count == 1


def test_fail_all_rejects_stale_table_after_clear_recycles_block():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    request = Request(
        request_id="stale-failure",
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
    )
    table = paged_cache.create_block_table(request.request_id)
    paged_cache.add_block_to_table(table, paged_cache.allocate_block(), 4)
    paged_cache.clear()
    replacement = paged_cache.allocate_block()
    assert replacement.block_id == table.block_ids[0]
    assert replacement.ref_count == 1
    sched = object.__new__(Scheduler)
    sched.requests = {request.request_id: request}
    sched.waiting = deque()
    sched.prefilling = deque()
    sched.running = {request.request_id: request}
    sched.request_id_to_uid = {}
    sched.uid_to_request_id = {}
    sched._prefill_states = {}
    sched._deferred_clear_at = None
    sched._pending_async_removes = []
    sched._inflight_store_futures = {}
    sched._current_sampler_params = None
    sched.batch_generator = None
    sched._stream = None
    sched.model = SimpleNamespace()
    sched.paged_cache_manager = paged_cache
    sched.paged_cache_manager.get_block_table = lambda request_id: table
    sched.block_aware_cache = SimpleNamespace(
        clear_request_entry_no_free=lambda request_id: None
    )
    assert fail_all_requests(sched) == [request.request_id]
    assert replacement.ref_count == 1


def test_finish_without_extracted_cache_rejects_stale_request_table():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    request = Request(
        request_id="stale-finish",
        prompt="hello",
        sampling_params=SamplingParams(max_tokens=1),
        prompt_token_ids=[1],
        num_prompt_tokens=1,
    )
    table = paged_cache.create_block_table(request.request_id)
    paged_cache.add_block_to_table(table, paged_cache.allocate_block(), 4)
    request.block_table = table
    paged_cache.clear()
    replacement = paged_cache.allocate_block()
    assert replacement.block_id == table.block_ids[0]
    assert replacement.ref_count == 1
    sched = object.__new__(Scheduler)
    sched.requests = {request.request_id: request}
    sched.running = {request.request_id: request}
    sched.request_id_to_uid = {}
    sched.uid_to_request_id = {}
    sched._stream = None
    sched.model = SimpleNamespace()
    sched._cleanup_specprefill = lambda request_id: None
    sched._stale_reschedule_counts = {}
    sched._free_paged_pool_cache = lambda request: None
    sched._cleanup_detokenizer = lambda request_id: None
    sched._cleanup_output_parser_session = lambda request_id: None
    sched._spec_decode_state = None
    request._warm_request = True
    sched._boundary_cache_snapshots = {}
    sched._boundary_prompt_end_tcs = {}
    sched._boundary_snapshot_store = None
    sched.paged_cache_manager = paged_cache
    sched.block_aware_cache = SimpleNamespace(
        clear_request_entry_no_free=lambda request_id: None
    )
    _cleanup_finished(sched, {request.request_id})
    assert replacement.ref_count == 1


def test_real_paged_concurrent_pin_and_clear_have_no_refcount_leaks():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = paged_cache.block_size
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    started = threading.Barrier(3)
    errors = []

    def pin_loop():
        started.wait()
        try:
            for _ in range(100):
                block = paged_cache.allocate_block()
                if block is None:
                    continue
                block.token_count = 4
                block_id = block.block_id
                if _pin(
                    cache,
                    f"spec-{block_id}",
                    [block_id],
                    generation=paged_cache._generation,
                ):
                    cache.release_prefix(f"spec-{block_id}")
                paged_cache.release_for_eviction([block_id])
        except Exception as exc:
            errors.append(exc)

    def clear_loop():
        started.wait()
        try:
            for _ in range(50):
                cache.clear()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=pin_loop), threading.Thread(target=clear_loop)]
    for thread in threads:
        thread.start()
    started.wait()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert not errors
    assert cache.get_pinned_prefix_stats()["count"] == 0
    assert all(
        block.ref_count == 0
        for block in paged_cache.allocated_blocks.values()
        if not block.is_null
    )


def _output(**kwargs):
    from fusion_mlx.request import RequestOutput

    values = {
        "request_id": "request-1",
        "new_text": "ok",
        "new_token_ids": [],
        "output_token_ids": [],
        "prompt_tokens": 100,
        "completion_tokens": 4,
        "cached_tokens": 32,
        "cached_prefix_tokens": 96,
        "prefix_id": "spec-hash",
        "finished": True,
    }
    values.update(kwargs)
    return RequestOutput(**values)


def _buffered_engine(engine_type):
    from fusion_mlx.engine_core import EngineCore
    from fusion_mlx.request import SamplingParams

    core = object.__new__(EngineCore)
    core.calls = []
    core._running = True
    core._active_contexts = {}
    core._finished_at = {}
    core._request_terminal_usage = {}
    core.scheduler = None
    core._cleanup_request = lambda request_id: None

    async def add_request(prompt, sampling_params, **kwargs):
        core.calls.append(kwargs)
        request_id = "request-1"
        core._active_contexts[request_id] = SimpleNamespace(
            collector=SimpleNamespace(
                get_nowait=iter([_output(), None]).__next__,
            ),
            finished_event=asyncio.Event(),
        )
        core._active_contexts[request_id].finished_event.set()
        return request_id

    core.add_request = add_request
    core.sampling_params = SamplingParams(max_tokens=4)
    engine = object.__new__(engine_type)
    engine._loaded = True
    engine._engine = core
    engine._model_load_duration = None
    engine._vlm_model = None
    engine._tokenizer = None
    engine._adapter_cache_identity = None
    return engine, core


async def test_batched_buffered_generate_forwards_and_preserves_prefix_tags():
    from fusion_mlx.engines.batched import BatchedEngine

    engine, core = _buffered_engine(BatchedEngine)
    output = await engine.generate(
        "hello", max_tokens=4, prefix_id="spec-hash", prefix_tokens=96
    )
    assert core.calls[0]["prefix_id"] == "spec-hash"
    assert core.calls[0]["prefix_tokens"] == 96
    assert output.prefix_id == "spec-hash"
    assert output.cached_prefix_tokens == 96
    assert output.cached_tokens == 32


async def test_vlm_buffered_generate_forwards_and_preserves_prefix_tags():
    from fusion_mlx.engines.vlm import VLMBatchedEngine

    engine, core = _buffered_engine(VLMBatchedEngine)
    output = await engine.generate(
        "hello", max_tokens=4, prefix_id="spec-hash", prefix_tokens=96
    )
    assert core.calls[0]["prefix_id"] == "spec-hash"
    assert core.calls[0]["prefix_tokens"] == 96
    assert output.prefix_id == "spec-hash"
    assert output.cached_prefix_tokens == 96
    assert output.cached_tokens == 32


async def test_vlm_stream_generate_forwards_and_preserves_prefix_tags():
    from fusion_mlx.engines.vlm import VLMBatchedEngine

    engine = object.__new__(VLMBatchedEngine)
    engine._loaded = True
    engine._model_load_duration = None
    engine._vlm_model = None
    engine._tokenizer = None
    calls = []

    class Core:
        async def add_request(self, **kwargs):
            calls.append(kwargs)
            return "request-1"

        async def stream_outputs(self, request_id):
            yield _output(new_text="done", output_text="done")

        async def abort_request(self, request_id):
            raise AssertionError("finished stream must not abort")

    engine._engine = Core()
    outputs = [
        output
        async for output in engine.stream_generate(
            "hello", max_tokens=4, prefix_id="spec-hash", prefix_tokens=96
        )
    ]
    assert calls[0]["prefix_id"] == "spec-hash"
    assert calls[0]["prefix_tokens"] == 96
    assert outputs[-1].prefix_id == "spec-hash"
    assert outputs[-1].cached_prefix_tokens == 96
    assert outputs[-1].cached_tokens == 32


async def test_batched_stream_supports_legacy_output_without_prefix_fields():
    from fusion_mlx.engines.batched import BatchedEngine

    engine = object.__new__(BatchedEngine)
    engine._loaded = True
    engine._model_load_duration = None
    engine._adapter_cache_identity = None

    class Core:
        async def add_request(self, **kwargs):
            return "request-1"

        async def stream_outputs(self, request_id):
            yield SimpleNamespace(
                new_text="done",
                output_text="done",
                prompt_tokens=100,
                completion_tokens=4,
                cached_tokens=32,
                finished=True,
                finish_reason="stop",
                tool_calls=[],
                logprobs=None,
                new_token_ids=[],
            )

        async def abort_request(self, request_id):
            raise AssertionError("finished stream must not abort")

    engine._engine = Core()
    outputs = [output async for output in engine.stream_generate("hello", max_tokens=4)]
    assert outputs[-1].prefix_id is None
    assert outputs[-1].cached_prefix_tokens == 0
    assert outputs[-1].cached_tokens == 32


async def test_openai_adapter_supports_legacy_tagged_response():
    response = SimpleNamespace(
        text="ok",
        request_id="request-1",
        prompt_tokens=100,
        completion_tokens=4,
        cached_tokens=32,
        prefix_id="spec-hash",
        finish_reason="stop",
        tool_calls=[],
        model_load_duration=None,
        time_to_first_token=None,
        generation_tokens_per_second=None,
    )
    usage = OpenAIAdapter().format_response(response, _request("spec-hash", 96)).usage
    assert usage.prefix_id == "spec-hash"
    assert usage.prefix_cache_hit is False
    assert usage.cached_prefix_tokens == 0
    assert usage.prompt_tokens_details.cached_tokens == 32


def test_openai_stream_adapter_supports_legacy_tagged_chunk():
    chunk = SimpleNamespace(
        is_first=False,
        is_last=True,
        text="",
        reasoning_content="",
        tool_call_delta=[],
        logprobs=None,
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=4,
        cached_tokens=32,
        prefix_id="spec-hash",
        reasoning_tokens=0,
        model_load_duration=None,
        time_to_first_token=None,
        generation_tokens_per_second=None,
        generation_duration=None,
    )
    wire = OpenAIAdapter().format_stream_chunk(chunk, _request("spec-hash", 96))
    usage = json.loads(wire.removeprefix("data: ").strip())["usage"]
    assert usage["prefix_id"] == "spec-hash"
    assert usage["prefix_cache_hit"] is False
    assert usage["cached_prefix_tokens"] == 0
    assert usage["prompt_tokens_details"]["cached_tokens"] == 32


def test_finalized_spec_outputs_preserve_tagged_prefix_usage(monkeypatch):
    from fusion_mlx.scheduler.sched_response import _finalize_spec_outputs

    sched = object.__new__(Scheduler)
    request = SimpleNamespace(
        request_id="request-1",
        first_token_at=None,
        num_output_tokens=1,
        arrival_time=1.0,
        generation_started_at=1.0,
        _admit_time=1.0,
        cached_tokens=32,
        cached_prefix_tokens=96,
        prefix_id="spec-hash",
        finished=True,
        finish_reason="stop",
        num_prompt_tokens=100,
        prompt_token_ids=list(range(100)),
        output_token_ids=[42],
    )
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_response._log_completion_summary",
        lambda *args: None,
    )
    monkeypatch.setattr(
        "fusion_mlx.usage_audit.audit_from_completion_summary",
        lambda *args: None,
    )
    outputs = _finalize_spec_outputs(
        sched, request, [_output(cached_prefix_tokens=0, prefix_id=None)]
    )
    assert outputs[-1].cached_tokens == 32
    assert outputs[-1].cached_prefix_tokens == 96
    assert outputs[-1].prefix_id == "spec-hash"


def test_finalized_spec_outputs_support_legacy_output(monkeypatch):
    from fusion_mlx.scheduler.sched_response import _finalize_spec_outputs

    sched = object.__new__(Scheduler)
    request = SimpleNamespace(
        request_id="request-1",
        first_token_at=None,
        num_output_tokens=1,
        arrival_time=1.0,
        generation_started_at=1.0,
        _admit_time=1.0,
        cached_tokens=32,
        prefix_id="spec-hash",
    )
    output = SimpleNamespace(time_to_first_token=None, finished=False, cached_tokens=32)
    outputs = _finalize_spec_outputs(sched, request, [output])
    assert outputs[-1].cached_tokens == 32
    assert outputs[-1].cached_prefix_tokens == 0
    assert outputs[-1].prefix_id == "spec-hash"


def test_radix_store_rejects_stale_table_after_clear_recycles_block():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=4, initial_blocks=4)
    cache = object.__new__(RadixPrefixCache)
    cache.paged_cache = paged_cache
    cache.block_size = 4
    cache._prefix_pins = None
    cache._prefix_pins_lock = threading.Lock()
    cache._cache_lock = threading.Lock()
    cache._request_tables = {}
    cache._node_index = {}
    cache._roots = {"default": SimpleNamespace(children={})}
    cache._block_tokens = {}
    cache._block_token_paths = {}
    cache._tenant_nodes = {}
    cache._shared_prefixes = {}
    cache._hits = 0
    cache._misses = 0
    cache._tokens_saved = 0
    cache._tokens_matched_total = 0
    cache._tokens_requested_total = 0
    cache._lookup_latencies = deque()
    stored = threading.Event()
    resume = threading.Event()

    store_result = []

    def store(*args, **kwargs):
        table = paged_cache.create_block_table("request-1")
        block = paged_cache.allocate_block()
        assert block is not None
        paged_cache.add_block_to_table(table, block, 4)
        return table

    inner = _minimal_block_cache(paged_cache)
    inner._prefix_index = {}
    inner._block_id_to_hashes = {}
    inner.store_cache = store
    inner.reset_stats = lambda: None
    cache._kv_cache = inner
    original_is_current = paged_cache.is_current_table
    checks = 0

    def is_current(table):
        nonlocal checks
        current = original_is_current(table)
        checks += 1
        if checks == 1:
            assert current
            stored.set()
            assert resume.wait(timeout=4)
        return current

    paged_cache.is_current_table = is_current

    def run_store():
        store_result.append(cache.store_cache("request-1", [1, 2, 3, 4], []))

    worker = threading.Thread(target=run_store)
    worker.start()
    assert stored.wait(timeout=4)
    cache.clear()
    new_block = paged_cache.allocate_block()
    assert new_block is not None
    assert new_block.block_id == 1
    assert new_block.ref_count == 1
    resume.set()
    worker.join(timeout=4)
    assert not worker.is_alive()
    assert checks == 2
    assert store_result == [None]
    assert cache._node_index == {}
    assert cache._request_tables == {}
    assert cache._root.children == {}
    assert new_block.ref_count == 1


def _real_named_cache():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = paged_cache.block_size
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    table = paged_cache.create_block_table("pin-request")
    block = paged_cache.allocate_block()
    assert block is not None
    paged_cache.add_block_to_table(table, block, 4)
    return cache, paged_cache, table


def _set_named_block_hash(paged_cache, table, tokens, **extra_key_fields):
    parent_hash = b""
    for index, block_id in enumerate(table.block_ids):
        start = index * paged_cache.block_size
        end = start + paged_cache.block_size
        block = paged_cache.allocated_blocks[block_id]
        block_keys = resolve_block_extra_keys(end, **extra_key_fields)
        parent_hash = compute_block_hash(
            parent_hash,
            tokens[start:end],
            extra_keys=block_keys,
            model_name=paged_cache.model_name,
        )
        block.block_hash = parent_hash


def test_named_matcher_verifies_real_block_hashes_and_vlm_ranges():
    cache, paged_cache, table = _real_named_cache()
    tokens = [1, 2, 3, 4]
    fields = {
        "extra_keys": None,
        "extra_key_token_start": 2,
        "extra_key_ranges": [(0, ("text",)), (2, ("image",))],
    }
    _set_named_block_hash(paged_cache, table, tokens, **fields)
    assert _pin(cache, "vlm-prefix", table.block_ids, generation=table.generation)
    assert cache.match_named_prefix("vlm-prefix", tokens, **fields) == 4
    assert cache.match_named_prefix("vlm-prefix", [1, 2, 3, 5], **fields) == 0
    assert cache.match_named_prefix("vlm-prefix", [1, 2, 3], **fields) == 0
    changed_ranges = dict(fields, extra_key_ranges=[(0, ("other-image",))])
    assert cache.match_named_prefix("vlm-prefix", tokens, **changed_ranges) == 0
    paged_cache.allocated_blocks[table.block_ids[0]].block_hash = None
    assert cache.match_named_prefix("vlm-prefix", tokens, **fields) == 0
    paged_cache._generation += 1
    assert cache.match_named_prefix("vlm-prefix", tokens, **fields) == 0
    paged_cache.allocated_blocks.pop(table.block_ids[0])
    assert cache.match_named_prefix("vlm-prefix", tokens, **fields) == 0


def test_radix_named_pin_uses_only_outer_registry():
    cache, paged_cache, table = _real_named_cache()
    inner = _minimal_block_cache(paged_cache)
    inner._prefix_index = {}
    inner._block_id_to_hashes = {}
    cache._kv_cache = inner
    cache = object.__new__(RadixPrefixCache)
    cache.paged_cache = paged_cache
    cache.block_size = paged_cache.block_size
    cache._prefix_pins = None
    cache._prefix_pins_lock = threading.Lock()
    cache._cache_lock = threading.Lock()
    cache._kv_cache = inner
    _set_named_block_hash(paged_cache, table, list(range(4)))
    assert _pin(cache, "single-owner", table.block_ids, generation=table.generation)
    assert cache.get_pinned_prefix_stats()["count"] == 1
    assert inner.get_pinned_prefix_stats()["count"] == 0
    assert paged_cache.allocated_blocks[table.block_ids[0]].ref_count == 2


def test_sync_store_releases_original_request_references_after_pin_truncation():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table, **kwargs):
        table.block_ids = table.block_ids[:1]
        table.num_tokens = kwargs["prefix_tokens"]
        calls.append(("pin", list(table.block_ids)))
        return True

    sched.block_aware_cache = SimpleNamespace(
        store_cache=lambda *args, **kwargs: SimpleNamespace(
            block_ids=[1, 2], generation=7
        ),
        pin_named_prefix=pin,
        clear_request_entry_no_free=lambda request_id: None,
    )
    sched.paged_cache_manager = SimpleNamespace(
        block_size=256,
        release_for_eviction=lambda ids, generation=None: calls.append(
            ("release", list(ids), generation)
        ),
    )
    sched._stream = None
    sched.requests = {"request-1": SimpleNamespace(prefix_id=None)}
    sched._phase_timer = lambda name: nullcontext()
    _async_store_cache_worker(
        sched,
        "request-1",
        list(range(512)),
        [],
        None,
        None,
        None,
        None,
        None,
        "spec-hash",
        prefix_tokens=256,
    )
    # Reviewer finding (PR #1989): after a successful pin, the pin's
    # truncate_table_for_eviction already released the tail claim (block 2).
    # The worker must release only the retained head ([1]) — releasing [1, 2]
    # would double-decrement a tail block the executor may have already
    # recycled for a new owner.
    assert calls == [("pin", [1]), ("release", [1], 7)]


def test_sync_store_releases_full_list_when_pin_fails():
    sched = object.__new__(Scheduler)
    calls = []

    def pin(prefix, table, **kwargs):
        return False

    sched.block_aware_cache = SimpleNamespace(
        store_cache=lambda *args, **kwargs: SimpleNamespace(
            block_ids=[1, 2], generation=7
        ),
        pin_named_prefix=pin,
        clear_request_entry_no_free=lambda request_id: None,
    )
    sched.paged_cache_manager = SimpleNamespace(
        block_size=256,
        release_for_eviction=lambda ids, generation=None: calls.append(
            ("release", list(ids), generation)
        ),
    )
    sched._stream = None
    sched.requests = {"request-1": SimpleNamespace(prefix_id=None)}
    sched._phase_timer = lambda name: nullcontext()
    _async_store_cache_worker(
        sched,
        "request-1",
        list(range(512)),
        [],
        None,
        None,
        None,
        None,
        None,
        "spec-hash",
        256,
    )
    # Pin failure = no truncate happened = the full pre-pin list must be
    # released, otherwise the tail blocks leak their table references.
    assert calls == [("release", [1, 2], 7)]


def test_named_prep_disabled_config_settles_one_miss():
    request = SimpleNamespace(
        request_id="disabled",
        prefix_id="spec-hash",
        prefix_tokens=256,
        prompt_token_ids=list(range(512)),
        cached_tokens=0,
        prompt_cache=None,
        remaining_tokens=[],
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
    )
    sched = object.__new__(Scheduler)
    sched.config = SimpleNamespace(enable_prefix_cache=False)
    sched.block_aware_cache = SimpleNamespace(
        tagged_hits=0, tagged_misses=0, tagged_tokens_saved=0
    )
    sched._prefix_cache_prepared = set()
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def _named_prep_fallback_scheduler(monkeypatch):
    request = SimpleNamespace(
        request_id="fallback",
        prefix_id="spec-hash",
        prefix_tokens=256,
        prompt_token_ids=list(range(512)),
        cached_tokens=0,
        block_table=None,
        prompt_cache=None,
        remaining_tokens=[],
        cached_prefix_tokens=0,
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
    )
    table = SimpleNamespace(
        block_ids=[1], block_hashes=[], block_epochs=[], num_tokens=256
    )
    sched = object.__new__(Scheduler)
    sched.config = SimpleNamespace(enable_prefix_cache=True)
    sched._prefix_cache_prepared = set()
    sched._try_cow_donate = lambda request: False
    sched._inflight_store_futures = {}
    sched._prefill_memory_guard = False
    sched._try_specprefill_scoring = lambda request: None
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    sched._bypass_hot_cache_under_pressure = lambda: False
    sched._drop_terminal_partial_for_stateful = lambda table, tokens: table
    sched._cache_list_needs_boundary_snapshot = lambda cache: False
    sched._trim_prompt_cache_for_generation = lambda cache: False
    sched.paged_cache_manager = SimpleNamespace(
        delete_block_table=lambda request_id: None,
        release_table_for_eviction=lambda table: None,
        detach_request_table=lambda request_id: None,
    )
    sched.block_aware_cache = SimpleNamespace(
        fetch_cache=lambda *args, **kwargs: (table, request.prompt_token_ids[256:]),
        match_named_prefix=lambda *args, **kwargs: 256,
        clear_request_entry=lambda request_id: None,
        clear_request_entry_no_free=lambda request_id: None,
        preload_blocks_async=lambda table: None,
        reconstruct_cache=lambda table: [],
        estimate_restore_bytes=lambda table: 1024,
        tagged_hits=0,
        tagged_misses=0,
        tagged_tokens_saved=0,
    )
    sched._find_relevant_inflight_store = lambda request: None
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_admission._drop_terminal_partial_for_stateful",
        lambda sched, table, tokens: table,
    )
    return sched, request


def test_named_prep_inflight_store_settles_one_miss(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    sched._find_relevant_inflight_store = lambda request: ("store", None, 512)
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_named_prep_reconstruct_cap_settles_one_miss(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_admission._SSD_RECONSTRUCT_MAX_TOKENS", 128
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_named_prep_restore_byte_cap_settles_one_miss(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_admission._PREFIX_RESTORE_MAX_BYTES", 512
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_named_prep_preload_timeout_settles_one_miss(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    sched.block_aware_cache.preload_blocks_async = lambda table: SimpleNamespace(
        result=lambda timeout: (_ for _ in ()).throw(TimeoutError())
    )
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_named_prep_kv_resume_wins_without_reporting_named_reuse(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    request.kv_resume_seeded = True
    request.prompt_cache = [object()]
    request.cached_tokens = 512
    sched.block_aware_cache.reconstruct_cache = lambda table: [object()]
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 0
    assert sched.block_aware_cache.tagged_misses == 1
    assert request.cached_prefix_tokens == 0


def test_legacy_and_named_pin_stats_remain_independent():
    cache = _minimal_block_cache(SimpleNamespace(get_memory_usage=lambda: {}))
    cache._pinned_blocks = {11: 0.0}
    cache.get_pinned_prefix_stats = lambda: {
        "count": 1,
        "blocks": 4,
        "tokens": 16,
    }
    stats = cache.get_stats_dict()
    assert stats["pinned_blocks"] == 1
    assert stats["pinned"] == {"count": 1, "blocks": 4, "tokens": 16}


def test_named_prep_exact_trim_caps_tagged_tokens(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    request.prompt_token_ids = list(range(256))
    sched.block_aware_cache.reconstruct_cache = lambda table: [object()]
    sched._trim_prompt_cache_for_generation = lambda cache: True
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_hits == 1
    assert request.cached_tokens == 255
    # Probe (main semantics) reports the aligned table length after settle.
    assert request.cached_prefix_tokens == 256
    assert request.remaining_tokens == [255]


def test_named_prep_untrimmable_exact_hit_settles_one_miss(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    request.prompt_token_ids = list(range(256))
    sched.block_aware_cache.reconstruct_cache = lambda table: [object()]
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    # Untrimmable exact hit settles one miss; the probe still reports the
    # aligned match length (main semantics).
    assert request.cached_prefix_tokens == 256
    assert request.remaining_tokens == request.prompt_token_ids


def test_named_prep_prompt_too_short_does_not_settle(monkeypatch):
    sched, request = _named_prep_fallback_scheduler(monkeypatch)
    request.prompt_token_ids = [1]
    with pytest.raises(ValueError, match="prefix_tokens"):
        _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 0
    assert request.request_id not in sched._prefix_cache_prepared


def test_async_store_rejects_stale_table_after_clear_recycles_block():
    paged_cache = PagedCacheManager(block_size=4, max_blocks=4, initial_blocks=4)
    cache = _minimal_block_cache(paged_cache)
    cache.block_size = paged_cache.block_size
    cache._prefix_index = {}
    cache._block_id_to_hashes = {}
    stored = threading.Event()
    resume = threading.Event()

    def store(*args, **kwargs):
        table = paged_cache.create_block_table("request-1")
        block = paged_cache.allocate_block()
        assert block is not None
        paged_cache.add_block_to_table(table, block, 4)
        stored.set()
        assert resume.wait(timeout=4)
        return table

    cache.store_cache = store
    cache.clear_request_entry_no_free = lambda request_id: None
    sched = object.__new__(Scheduler)
    sched.block_aware_cache = cache
    sched.paged_cache_manager = paged_cache
    sched._stream = None
    sched.requests = {"request-1": SimpleNamespace(prefix_id=None)}
    sched._phase_timer = lambda name: nullcontext()
    worker = threading.Thread(
        target=_async_store_cache_worker,
        args=(sched, "request-1", [1, 2, 3, 4], [], None, None, None, None, None),
        kwargs={"prefix_id": "stale"},
    )
    worker.start()
    assert stored.wait(timeout=4)
    cache.clear()
    new_block = paged_cache.allocate_block()
    assert new_block is not None
    assert new_block.block_id == 1
    assert new_block.ref_count == 1
    resume.set()
    worker.join(timeout=4)
    assert not worker.is_alive()
    assert cache.get_pinned_prefix_stats()["count"] == 0
    assert cache.release_prefix("stale") is False
    assert new_block.ref_count == 1
    assert sched.requests["request-1"].prefix_id is None


def test_inline_fetch_miss_then_deferred_prep_settles_miss_once(monkeypatch):
    # #1989 review finding 5: add_request's inline fetch miss settled a
    # tagged miss, then _schedule_waiting's prefix prep (guard: prompt_cache
    # is None or cached_tokens == 0 or kv_resume_seeded) settled the same
    # request again — inflating tagged_misses. add_request must leave
    # settlement to prep whenever prep will run.
    import fusion_mlx.service.kv_resume as kv_resume

    monkeypatch.setattr(
        kv_resume, "find_resumable_kv_for_prompt", lambda *args, **kwargs: None
    )
    request = _named_admission_request()
    sched = _admission_scheduler(request)
    sched.block_aware_cache.fetch_cache = lambda *args, **kwargs: (
        None,
        request.prompt_token_ids,
    )
    add_request(sched, request)

    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
    assert sched.block_aware_cache.tagged_hits == 0


def test_disk_resume_seed_settles_miss_once_across_prep(monkeypatch):
    import fusion_mlx.service.kv_resume as kv_resume

    monkeypatch.setattr(
        kv_resume,
        "find_resumable_kv_for_prompt",
        lambda *args, **kwargs: SimpleNamespace(cache=[object()], token_offset=128),
    )
    request = _named_admission_request()
    sched = _admission_scheduler(request)
    add_request(sched, request)
    sched.block_aware_cache.fetch_cache = lambda *args, **kwargs: (
        None,
        request.prompt_token_ids,
    )
    sched._try_tail_snapshot_warm_start = lambda request: False
    sched._try_prefix_snapshot_warm_start = lambda request: False
    sched._specprefill_draft_model = None
    _prepare_prefix_cache_for_request(sched, request)
    assert sched.block_aware_cache.tagged_misses == 1
