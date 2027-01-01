# SPDX-License-Identifier: Apache-2.0

import time

from fusion_mlx.cache.paged_cache import PagedCacheManager
from fusion_mlx.request import Request, SamplingParams


def _cached_block(mgr, idx, tag, tokens=4):
    block = mgr.blocks[idx]
    block.block_hash = tag * 32
    block.token_count = tokens
    mgr.cached_block_hash_to_block.insert(block.block_hash, block)
    return block


def test_pressure_eviction_records_ledger_and_refetch_latency():
    mgr = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    block = _cached_block(mgr, 1, b"E")
    evicted_hash = block.block_hash
    evicted = mgr._evict_lru_blocks_locked(1)
    assert evicted == 1
    entry = mgr._evicted_prefix_ledger.get(evicted_hash)
    assert entry is not None
    tokens, ts = entry
    assert tokens == 4
    assert ts <= time.monotonic()

    time.sleep(0.01)
    refetched = _cached_block(mgr, 1, b"E")
    hit = mgr.cached_block_hash_to_block.get_block(refetched.block_hash)
    assert hit is not None
    mgr.record_prefix_refetch(refetched.block_hash)

    assert mgr.stats.evicted_refetch_count == 1
    assert mgr.stats.evicted_refetch_tokens == 4
    assert mgr.stats.evicted_refetch_latency_ms_sum > 0.0


def test_refetch_counted_once_per_eviction():
    mgr = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    block = _cached_block(mgr, 1, b"F")
    evicted_hash = block.block_hash
    mgr._evict_lru_blocks_locked(1)
    _cached_block(mgr, 1, b"F")
    mgr.record_prefix_refetch(evicted_hash)
    mgr.record_prefix_refetch(evicted_hash)
    assert mgr.stats.evicted_refetch_count == 1


def test_request_free_does_not_count_as_eviction():
    mgr = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
    block = _cached_block(mgr, 1, b"G")
    block.ref_count = 1
    mgr.allocated_blocks[block.block_id] = block
    mgr.stats.allocated_blocks += 1
    freed_hash = block.block_hash
    mgr._free_block_locked(block)
    assert mgr._evicted_prefix_ledger.get(freed_hash) is None
    assert mgr.stats.evicted_refetch_count == 0


def test_ledger_bounded():
    mgr = PagedCacheManager(block_size=4, max_blocks=64, initial_blocks=64)
    small = PagedCacheManager.__new__(PagedCacheManager)
    small.__dict__.update(mgr.__dict__)
    small._init_eviction_ledger(cap=2)
    for i in range(4):
        small._record_evicted_prefix(bytes([i]) * 32, 4)
    assert len(small._evicted_prefix_ledger) == 2
    assert bytes([3]) * 32 in small._evicted_prefix_ledger
    assert bytes([0]) * 32 not in small._evicted_prefix_ledger


def test_request_has_loss_ledger_fields():
    req = Request(request_id="r1", prompt="hi", sampling_params=SamplingParams())
    assert req.admitted_at is None
    assert req.cache_recovery_source == ""
    assert req.cache_recovery_ms == 0.0
    assert req.tokens_recomputed == 0
    assert req.admission_fallback_reason == ""


def test_settle_stamps_admission_and_recovery_fields():
    import types

    from fusion_mlx.scheduler.sched_admission import _settle_tagged_prefix

    req = Request(request_id="r1", prompt=[1], sampling_params=SamplingParams())
    req.prompt_token_ids = list(range(10))
    req.num_prompt_tokens = 10
    req._cache_recovery_started_at = time.monotonic() - 0.05
    sched = types.SimpleNamespace(block_aware_cache=None)
    _settle_tagged_prefix(sched, req)
    assert req.admitted_at is not None
    assert req.cache_recovery_source == "recompute"
    assert req.cache_recovery_ms > 0.0
    assert req.tokens_recomputed == 10

    before = req.admitted_at
    _settle_tagged_prefix(sched, req)
    assert req.admitted_at == before


def test_settle_cold_start_has_zero_recovery_ms():
    import types

    from fusion_mlx.scheduler.sched_admission import _settle_tagged_prefix

    req = Request(request_id="r2", prompt=[1], sampling_params=SamplingParams())
    req.prompt_token_ids = list(range(10))
    req.num_prompt_tokens = 10
    sched = types.SimpleNamespace(block_aware_cache=None)
    _settle_tagged_prefix(sched, req)
    assert req.cache_recovery_ms == 0.0
    assert req.cache_recovery_source == "recompute"
    assert req.tokens_recomputed == 10
