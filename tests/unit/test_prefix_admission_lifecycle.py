# SPDX-License-Identifier: Apache-2.0

import time
import types
from unittest.mock import MagicMock

import pytest

from fusion_mlx.cache.paged_cache import PagedCacheManager
from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache, BlockCacheEntry
from fusion_mlx.cache.radix_prefix_cache import RadixPrefixCache
from fusion_mlx.scheduler import sched_admission, sched_boundary

pytest.importorskip("mlx.core")


@pytest.fixture(params=("hash", "radix"))
def prefix_cache(request):
    model = MagicMock()
    model.layers = []
    paged = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        model_name="test-model",
        initial_blocks=8,
    )
    cache_type = BlockAwarePrefixCache if request.param == "hash" else RadixPrefixCache
    cache = cache_type(model=model, paged_cache_manager=paged)
    yield cache, paged
    inner_cache = cache._kv_cache if request.param == "radix" else cache
    inner_cache._preload_executor.shutdown(wait=True, cancel_futures=True)


def _scheduler(cache, paged):
    return types.SimpleNamespace(
        block_aware_cache=cache,
        paged_cache_manager=paged,
        config=types.SimpleNamespace(enable_prefix_cache=True),
        _prefix_cache_prepared=set(),
        _model_has_stateful_non_sliceable_cache=None,
        _find_relevant_inflight_store=lambda request: None,
        _has_unfinished_store_futures=lambda: False,
        _bypass_hot_cache_under_pressure=lambda: True,
        _try_cow_donate=lambda request: False,
        _cache_list_needs_boundary_snapshot=lambda caches: False,
        _trim_prompt_cache_for_generation=lambda caches: True,
        _try_specprefill_scoring=lambda request: None,
    )


def _request(request_id="abandoned"):
    return types.SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
        cached_tokens=0,
        prompt_cache=None,
        block_table=None,
        kv_resume_seeded=False,
        remaining_tokens=None,
        cache_source=None,
        shared_prefix_blocks=0,
        vlm_extra_keys_for_cache=None,
        vlm_extra_key_token_start_for_cache=None,
        vlm_extra_key_ranges_for_cache=None,
    )


def _seed_abandoned_fetch(cache, paged, request_id="abandoned"):
    table = paged.create_block_table(request_id)
    block = paged.allocate_block()
    block.token_count = 4
    block.block_hash = b"abandoned-block"
    table.block_ids.append(block.block_id)
    # Real fetched tables carry block_hashes; the hash-equality claim path
    # needs it because allocation epochs are nonzero past the first block.
    table.block_hashes.append(block.block_hash)
    table.num_tokens = 4
    paged.increment_ref(block.block_id)
    cache._request_tables[request_id] = BlockCacheEntry(table, time.monotonic())
    cache.fetch_cache = lambda *args, **kwargs: (table, [])
    cache.reconstruct_cache = lambda *args, **kwargs: []
    return table, block


def _assert_abandoned_fetch_cleared(cache, paged, block, ref_before):
    assert block.ref_count == ref_before - 1
    assert block.ref_count >= 0
    assert "abandoned" not in cache._request_tables
    assert "abandoned" not in paged.request_tables


def test_clear_request_entry_no_free_detaches_paged_metadata_without_entry(
    prefix_cache,
):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache._request_tables.pop("abandoned")
    ref_before = block.ref_count

    cache.clear_request_entry_no_free("abandoned")

    assert block.ref_count == ref_before
    assert "abandoned" not in paged.request_tables


def test_abandoned_fetch_releases_refs_and_clears_metadata(prefix_cache, monkeypatch):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    scheduler = _scheduler(cache, paged)
    request = _request()
    monkeypatch.setattr(sched_admission, "_SSD_RECONSTRUCT_MAX_TOKENS", 1)
    ref_before = block.ref_count

    sched_admission._prepare_prefix_cache_for_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)


def test_restore_budget_refusal_releases_fetch_ownership(prefix_cache, monkeypatch):
    cache, paged = prefix_cache
    inner_cache = cache._kv_cache if isinstance(cache, RadixPrefixCache) else cache
    inner_cache.paged_ssd_cache = types.SimpleNamespace(
        _index=types.SimpleNamespace(
            get=lambda block_hash: types.SimpleNamespace(file_size=1024)
        )
    )
    _, block = _seed_abandoned_fetch(cache, paged)
    scheduler = _scheduler(cache, paged)
    request = _request()
    monkeypatch.setattr(sched_admission, "_PREFIX_RESTORE_MAX_BYTES", 1)
    ref_before = block.ref_count

    sched_admission._prepare_prefix_cache_for_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)


def test_add_request_preload_timeout_releases_fetch_ownership(
    prefix_cache, monkeypatch
):
    import concurrent.futures

    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)

    class _TimedOutPreload:
        def result(self, timeout):
            raise concurrent.futures.TimeoutError("test preload timeout")

    cache.preload_blocks_async = lambda block_table: _TimedOutPreload()
    scheduler = _scheduler(cache, paged)
    scheduler._bypass_hot_cache_under_pressure = lambda: False
    scheduler.requests = {}
    scheduler.waiting = []
    scheduler.running = []
    scheduler.config.max_waiting = 32
    scheduler.config.policy = sched_admission.SchedulingPolicy.FCFS
    scheduler._try_tail_snapshot_warm_start = lambda request: False
    scheduler._try_prefix_snapshot_warm_start = lambda request: False
    scheduler._try_specprefill_scoring = lambda request: None
    request = _request()
    request.num_prompt_tokens = len(request.prompt_token_ids)
    monkeypatch.setattr(
        "fusion_mlx.service.kv_resume.find_resumable_kv_for_prompt",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_response._emit_batch_status",
        lambda self: None,
    )
    ref_before = block.ref_count

    sched_admission.add_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)


def test_prepare_reconstruct_failure_clears_request_metadata(prefix_cache):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    scheduler = _scheduler(cache, paged)
    request = _request()
    ref_before = block.ref_count

    sched_admission._prepare_prefix_cache_for_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)


def test_prepare_exact_hit_untrimmable_clears_request_metadata(prefix_cache):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache.reconstruct_cache = lambda *args, **kwargs: [object()]
    scheduler = _scheduler(cache, paged)
    scheduler._trim_prompt_cache_for_generation = lambda caches: False
    request = _request()
    ref_before = block.ref_count

    sched_admission._prepare_prefix_cache_for_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)
    assert request.remaining_tokens == request.prompt_token_ids
    assert request.cached_tokens == 0


def test_prepare_exact_hit_stateful_clears_request_metadata(prefix_cache):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache.reconstruct_cache = lambda *args, **kwargs: [object()]
    scheduler = _scheduler(cache, paged)
    scheduler._cache_list_needs_boundary_snapshot = lambda caches: True
    request = _request()
    ref_before = block.ref_count

    sched_admission._prepare_prefix_cache_for_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)
    assert request.remaining_tokens == request.prompt_token_ids
    assert request.cached_tokens == 0


def _add_request_scheduler(cache, paged, monkeypatch):
    scheduler = _scheduler(cache, paged)
    scheduler.requests = {}
    scheduler.waiting = []
    scheduler.running = []
    scheduler.config.max_waiting = 32
    scheduler.config.policy = sched_admission.SchedulingPolicy.FCFS
    scheduler._try_tail_snapshot_warm_start = lambda request: False
    scheduler._try_prefix_snapshot_warm_start = lambda request: False
    monkeypatch.setattr(
        "fusion_mlx.service.kv_resume.find_resumable_kv_for_prompt",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_response._emit_batch_status",
        lambda self: None,
    )
    return scheduler


def _add_request(prefix_cache, monkeypatch):
    cache, paged = prefix_cache
    scheduler = _add_request_scheduler(cache, paged, monkeypatch)
    request = _request()
    request.num_prompt_tokens = len(request.prompt_token_ids)
    sched_admission.add_request(scheduler, request)
    return cache, paged, scheduler, request


def test_add_request_reconstruct_failure_clears_request_metadata(
    prefix_cache, monkeypatch
):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    ref_before = block.ref_count

    _add_request(prefix_cache, monkeypatch)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)


def test_add_request_exact_hit_untrimmable_clears_request_metadata(
    prefix_cache, monkeypatch
):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache.reconstruct_cache = lambda *args, **kwargs: [object()]
    scheduler = _add_request_scheduler(cache, paged, monkeypatch)
    scheduler._trim_prompt_cache_for_generation = lambda caches: False
    request = _request()
    request.num_prompt_tokens = len(request.prompt_token_ids)
    ref_before = block.ref_count

    sched_admission.add_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)
    assert request.remaining_tokens == request.prompt_token_ids
    assert request.cached_tokens == 0


def test_add_request_exact_hit_stateful_clears_request_metadata(
    prefix_cache, monkeypatch
):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache.reconstruct_cache = lambda *args, **kwargs: [object()]
    scheduler = _add_request_scheduler(cache, paged, monkeypatch)
    scheduler._cache_list_needs_boundary_snapshot = lambda caches: True
    request = _request()
    request.num_prompt_tokens = len(request.prompt_token_ids)
    ref_before = block.ref_count

    sched_admission.add_request(scheduler, request)

    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)
    assert request.remaining_tokens == request.prompt_token_ids
    assert request.cached_tokens == 0


def _boundary_scheduler(cache, paged):
    store = types.SimpleNamespace(
        compute_prefix_chain_hashes=lambda tokens, block_size, model_sig, cache_namespace="default": [
            "prefix"
        ],
        find_prefix_snapshot=lambda hashes: ("prefix", 4),
        load_prefix=lambda prefix_hash, token_count: [
            {
                "state": (object(), object()),
                "meta_state": (),
                "cache_type": "KVCache",
            }
        ],
    )
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            boundary_prefix_persist=True,
            paged_cache_block_size=4,
            model_name="test-model",
        ),
        _model_cache_sig="test-model",
        _boundary_snapshot_store=store,
        block_aware_cache=cache,
        paged_cache_manager=paged,
    )


def test_boundary_partial_materialization_releases_store_ownership(prefix_cache):
    cache, paged = prefix_cache
    scheduler = _boundary_scheduler(cache, paged)
    request = _request()
    real_store = cache.store_cache
    stored_tables = []

    def record_store(*args, **kwargs):
        table = real_store(*args, **kwargs)
        stored_tables.append(table)
        return table

    cache.store_cache = record_store
    request.prompt_token_ids = [1, 2, 3, 4, 5, 6]
    scheduler._boundary_snapshot_store.find_prefix_snapshot = lambda hashes: (
        "prefix",
        8,
    )

    assert not sched_boundary._try_prefix_snapshot_warm_start(scheduler, request)
    # #2050 release contract: clear_request_entry zeroes the released table
    # object; the blocks stay findable through the hash index.
    assert stored_tables[0].num_tokens == 0
    assert stored_tables[0].block_ids == []
    assert not paged.allocated_blocks.keys() - {paged.null_block.block_id}
    assert "abandoned" not in cache._request_tables
    assert "abandoned" not in paged.request_tables


def test_boundary_reconstruct_failure_releases_store_ownership(prefix_cache):
    cache, paged = prefix_cache
    cache.reconstruct_cache = lambda *args, **kwargs: []
    scheduler = _boundary_scheduler(cache, paged)
    request = _request()

    assert not sched_boundary._try_prefix_snapshot_warm_start(scheduler, request)

    assert not paged.allocated_blocks.keys() - {paged.null_block.block_id}
    assert "abandoned" not in cache._request_tables
    assert "abandoned" not in paged.request_tables


def test_add_request_tail_snapshot_releases_block_fetch_ownership(
    prefix_cache, monkeypatch
):
    cache, paged = prefix_cache
    _, block = _seed_abandoned_fetch(cache, paged)
    cache.reconstruct_cache = lambda *args, **kwargs: [object()]
    scheduler = _add_request_scheduler(cache, paged, monkeypatch)
    tail_calls = []

    def adopt_tail_snapshot(request):
        tail_calls.append(request.cached_tokens)
        request.prompt_cache = [object()]
        request.cached_tokens = len(request.prompt_token_ids) - 1
        request.shared_prefix_blocks = 0
        request.remaining_tokens = request.prompt_token_ids[-1:]
        return True

    scheduler._try_tail_snapshot_warm_start = adopt_tail_snapshot
    request = _request()
    request.prompt_token_ids = [1, 2, 3, 4, 5, 6]
    request.num_prompt_tokens = len(request.prompt_token_ids)
    ref_before = block.ref_count

    sched_admission.add_request(scheduler, request)

    assert tail_calls == [4]
    _assert_abandoned_fetch_cleared(cache, paged, block, ref_before)
    assert request.block_table is None
