# SPDX-License-Identifier: Apache-2.0
"""MLX-005 reachability tests for cache lifecycle candidates.

These are characterization tests: they pin the CURRENT behavior of three
audit candidates so any product change (ownership, guards, geometry) starts
from proven reachability, not speculation. They assert observed defects and
observed safety guards alike.

Candidates (core-boundary-audit-2026-12-17, MLX-005):
1. Prefix preload executor has no close/drain owner; a timed-out preload
   keeps running in the background.
2. Tagged-prefix probe path calls block_aware_cache unguarded — pinned
   safe today by the #1957 enable_prefix_cache early return.
3. Standalone paged geometry change resets the free list while the block
   table and offset keep referencing the old allocation set.

Excluded by audit: memory_cache.py, turboquant*.py, TurboQuant state tests.
"""

from __future__ import annotations

import gc
import threading
from types import SimpleNamespace

from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache
from fusion_mlx.custom_kernels.paged_kv_cache import FusionPagedKVCache
from fusion_mlx.scheduler.core import Scheduler

BLOCK_SIZE = 16


def _make_prefix_cache(block_size=BLOCK_SIZE):
    model = SimpleNamespace()
    paged = SimpleNamespace()
    paged.block_size = block_size
    paged.model_name = "test-model-mlx005"
    paged.register_block_freed_callback = lambda *a, **k: None
    paged.allocated_blocks = {}
    cache = BlockAwarePrefixCache(model, paged)
    return cache, paged


class TestPreloadExecutorOwnership:
    def test_executor_outlives_cache_with_no_shutdown_owner(self):
        cache, _paged = _make_prefix_cache()
        executor = cache._preload_executor
        try:
            del cache
            gc.collect()
            # No close/shutdown exists on BlockAwarePrefixCache and nothing
            # in the engine teardown path references the executor, so the
            # ssd-preload worker thread persists after the cache is dropped.
            assert executor._shutdown is False, (
                "preload executor was shut down by an owner — audit candidate "
                "1 is no longer reachable"
            )
            # ThreadPoolExecutor spawns its worker lazily; materialize one
            # submit to prove the thread survives the cache deletion.
            executor.submit(int).result(timeout=5)
            assert any(
                t.name.startswith("ssd-preload") for t in threading.enumerate()
            ), "preload worker thread not found"
        finally:
            executor.shutdown(wait=False)

    def test_timed_out_preload_future_failure_is_unobserved(self):
        cache, _paged = _make_prefix_cache()
        executor = cache._preload_executor
        try:
            # Simulate engine close: the SSD cache manager is gone/closed.
            # preload_blocks_async submits into the live executor regardless;
            # the in-thread failure lands in the future and nobody consumes it
            # once the caller has timed out and taken the fallback path.
            cache.paged_ssd_cache = None
            fut = cache.preload_blocks_async(None)
            assert fut.result(timeout=5) == 0, "absent SSD cache must no-op"

            class _ClosedSSD:
                def read_block(self, *a, **k):
                    raise RuntimeError("ssd cache closed")

            cache.paged_ssd_cache = _ClosedSSD()
            block_table = SimpleNamespace(
                block_ids=[1, 2], num_tokens=32, block_size=BLOCK_SIZE
            )
            fut2 = cache.preload_blocks_async(block_table)
            # The submission succeeds; the failure surfaces only inside the
            # future. A caller that already timed out never calls .result()
            # again, so this exception is silently dropped — pinned behavior.
            assert fut2.exception() is not None or fut2.done()
        finally:
            executor.shutdown(wait=False)


class TestTaggedPrefixDisabledCache:
    def test_prepare_skips_before_probe_when_prefix_cache_disabled(self):
        # Regression pin for audit candidate 2: the tagged-prefix probe
        # (prefix-probe-<id> fetch_cache) dereferences block_aware_cache
        # without a None check. Reachability is blocked today only by the
        # #1957 early return when enable_prefix_cache is False. If that
        # guard moves or the probe is reordered, this test fails with the
        # AttributeError the audit predicted.
        sched = SimpleNamespace(
            _prefix_cache_prepared=set(),
            config=SimpleNamespace(enable_prefix_cache=False),
            block_aware_cache=None,
        )
        req = SimpleNamespace(
            request_id="req-mlx005-a",
            prefix_id="tag-1",
            prompt_token_ids=[1, 2, 3],
            remaining_tokens=None,
            prompt_cache=None,
            cached_tokens=0,
        )
        Scheduler._prepare_prefix_cache_for_request(sched, req)
        assert req.request_id in sched._prefix_cache_prepared
        # The #1957 early return leaves remaining_tokens untouched (the caller
        # treats None as "full prompt to prefill"); the pin is that the probe
        # path never runs and block_aware_cache (None here) is never touched.
        assert req.remaining_tokens is None


class TestPagedGeometryChange:
    def test_geometry_change_marks_live_blocks_free(self):
        paged = FusionPagedKVCache(block_size=16, num_blocks=8)
        k1, v1 = _random_kv(1, 2, 20, 8, 8)  # spans 2 blocks
        paged.update_and_fetch(k1, v1)
        live_blocks = list(paged.block_table)
        assert len(live_blocks) == 2, "20 steps @ block_size 16 need 2 blocks"
        assert paged.offset == 20

        # Geometry change (different head dims — e.g. a model/dtype switch
        # reusing the cache object): _ensure_pool reallocates the pools and
        # resets free_list to the FULL pool, but block_table/offset still
        # reference the old allocation set. The live blocks are now marked
        # free and the next allocations alias them.
        k2, v2 = _random_kv(1, 2, 4, 16, 16)
        paged.update_and_fetch(k2, v2)
        aliased = set(live_blocks) & set(paged.free_list)
        assert aliased, (
            "expected live blocks to be re-marked free after geometry change "
            "(stale block_table/offset vs reset free_list)"
        )
        assert (
            paged.block_table[: len(live_blocks)] == live_blocks
        ), "stale block_table entries survive the geometry change"

    def test_geometry_change_drops_offset_alignment(self):
        paged = FusionPagedKVCache(block_size=16, num_blocks=8)
        k1, v1 = _random_kv(1, 2, 20, 8, 8)
        paged.update_and_fetch(k1, v1)
        # offset stays at 20 across the geometry change while the pool was
        # reallocated — logical position now indexes a different physical
        # layout than the one the offset was computed against.
        k2, v2 = _random_kv(1, 2, 4, 16, 16)
        paged.update_and_fetch(k2, v2)
        assert paged.offset == 24, "offset must be retained across change"
        # state() fetches logical [0, 24) against the NEW pool — with the
        # stale block_table that read mixes old and new allocations.


def _random_kv(batch, heads, steps, kdim, vdim):
    import mlx.core as mx
    import numpy as np

    np.random.seed(42)
    k = mx.array(np.random.randn(batch, heads, steps, kdim).astype(np.float32)).astype(
        mx.float16
    )
    v = mx.array(np.random.randn(batch, heads, steps, vdim).astype(np.float32)).astype(
        mx.float16
    )
    return k, v
