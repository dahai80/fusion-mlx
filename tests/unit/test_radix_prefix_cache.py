# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the radix-tree prefix KV cache."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import pytest

from fusion_mlx.cache.paged_cache import PagedCacheManager
from fusion_mlx.cache.prefix_cache import BlockCacheEntry
from fusion_mlx.cache.radix_prefix_cache import RadixPrefixCache, _RadixNode


def _make_paged(block_size: int = 4, max_blocks: int = 64):
    mgr = MagicMock()
    mgr.block_size = block_size
    mgr.model_name = "test-model"
    # real PagedCacheManager keeps a list of block-freed callbacks; mirror it
    # so RadixPrefixCache registration + manual firing works in tests.
    mgr._block_freed_callbacks = []

    def _register(cb):
        mgr._block_freed_callbacks.append(cb)

    mgr.register_block_freed_callback = _register

    class _Block:
        def __init__(self, bid, token_count=0):
            self.block_id = bid
            self.token_count = token_count
            # chain hash sentinel so fetch_cache's KV-backed guard matches.
            self.block_hash = f"hash-{bid}".encode()

    counter = {"n": 0}
    mgr.allocated_blocks = {}

    def _create_block_table(request_id):
        from fusion_mlx.cache.paged_cache import BlockTable

        return BlockTable(request_id=request_id)

    def _allocate_block():
        bid = counter["n"]
        counter["n"] += 1
        if bid >= max_blocks:
            return None
        blk = _Block(bid, token_count=block_size)
        mgr.allocated_blocks[bid] = blk
        return blk

    def _increment_ref(bid):
        return True

    def _delete_block_table(request_id):
        return None

    def _free_block(bid):
        mgr.allocated_blocks.pop(bid, None)
        return True

    def _get_block_table(request_id):
        return None

    mgr.create_block_table = _create_block_table
    mgr.allocate_block = _allocate_block
    mgr.increment_ref = _increment_ref
    mgr.delete_block_table = _delete_block_table
    mgr.free_block = _free_block
    mgr.get_block_table = _get_block_table
    mgr.handle_memory_pressure = lambda n: True
    mgr.find_cached_block = lambda tokens, parent_hash, **kw: None
    mgr.register_block_hash = lambda *a, **kw: None
    mgr.get_memory_usage = lambda: {"blocks": len(mgr.allocated_blocks)}
    mgr.clear = lambda: mgr.allocated_blocks.clear()
    return mgr


class _FakeKV:
    # Lightweight stand-in for the BlockAware KV delegate. The radix trie
    # under test is a pure token-id index over block_ids; KV persistence is
    # BlockAware's responsibility and is covered by its own tests. This fake
    # allocates blocks via the paged manager and returns a BlockTable so the
    # trie indexing / fetch matching logic can be exercised in isolation.

    def __init__(self, paged, block_size):
        self.paged_cache = paged
        self.block_size = block_size
        self.paged_ssd_cache = None
        self._request_tables = {}

    def store_cache(self, request_id, tokens, cache_data, **kw):
        import time

        from fusion_mlx.cache.paged_cache import BlockTable
        from fusion_mlx.cache.prefix_cache import BlockCacheEntry

        if not tokens:
            return None
        block_table = BlockTable(request_id=request_id)
        n_full = len(tokens) // self.block_size
        for i in range(n_full):
            blk = self.paged_cache.allocate_block()
            if blk is None:
                break
            blk.token_count = self.block_size
            self.paged_cache.increment_ref(blk.block_id)
            block_table.block_ids.append(blk.block_id)
            block_table.num_tokens += self.block_size
        self._request_tables[request_id] = BlockCacheEntry(
            block_table=block_table, last_access=time.time()
        )
        return block_table

    def fetch_cache(self, request_id, tokens, **kw):
        return None, tokens

    def reconstruct_cache(self, block_table, promote_to_hot_cache=True):
        return []

    def preload_blocks(self, block_table):
        return 0

    def release_cache(self, request_id):
        self._request_tables.pop(request_id, None)
        self.paged_cache.delete_block_table(request_id)

    def pin_prefix(
        self,
        prefix_id: str,
        block_table,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        from fusion_mlx.cache.pinned_prefix import PinnedPrefixRegistry

        if getattr(self, "_prefix_pins", None) is None:
            self._prefix_pins = PinnedPrefixRegistry(self.paged_cache)
        return (
            self._prefix_pins.pin(
                prefix_id,
                list(block_table.block_ids),
                cache_namespace=cache_namespace,
                prefix_role=prefix_role,
            )
            is not None
        )

    def release_prefix(
        self,
        prefix_id: str,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        return self._prefix_pins.release(
            prefix_id,
            cache_namespace=cache_namespace,
            prefix_role=prefix_role,
        )

    def clear_request_entry(self, request_id):
        self._request_tables.pop(request_id, None)

    def fork_cache(self, src, new_id):
        import time

        from fusion_mlx.cache.paged_cache import BlockTable
        from fusion_mlx.cache.prefix_cache import BlockCacheEntry

        entry = self._request_tables.get(src)
        if entry is None:
            return None
        new_table = BlockTable(request_id=new_id)
        for bid in entry.block_table.block_ids:
            self.paged_cache.increment_ref(bid)
            blk = self.paged_cache.allocated_blocks.get(bid)
            if blk:
                new_table.block_ids.append(bid)
                new_table.num_tokens += blk.token_count
        self._request_tables[new_id] = BlockCacheEntry(
            block_table=new_table, last_access=time.time()
        )
        return new_table

    def clear(self):
        self._request_tables.clear()

    def set_paged_ssd_cache_manager(self, mgr):
        self.paged_ssd_cache = mgr

    def set_cold_restore_callback(self, cb):
        pass


def _make_cache(block_size: int = 4, max_blocks: int = 64):
    model = MagicMock()
    paged = _make_paged(block_size, max_blocks)
    cache = RadixPrefixCache(model=model, paged_cache_manager=paged)
    # Replace the real BlockAware delegate with the lightweight fake so the
    # trie logic is tested without a full paged-cache + SSD stack.
    cache._kv_cache = _FakeKV(paged, block_size)
    cache.paged_ssd_cache = None
    return cache, paged


@pytest.fixture
def mx():
    try:
        import mlx.core as mx

        return mx
    except ImportError:
        pytest.skip("MLX not available")


def _make_real_cache():
    model = MagicMock()
    model.layers = []
    paged = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        model_name="test-model",
        initial_blocks=8,
    )
    cache = RadixPrefixCache(model=model, paged_cache_manager=paged)
    return cache, paged


def _close_real_cache(cache):
    cache._kv_cache._preload_executor.shutdown(wait=True, cancel_futures=True)


def _make_cached_request(paged, request_id):
    table = paged.create_block_table(request_id)
    block = paged.allocate_block()
    block.token_count = 4
    block.block_hash = b"cached-request-block"
    table.block_ids.append(block.block_id)
    table.num_tokens = 4
    # #2050 release contract: a ref is only released with its table if the
    # table owns the claim (block_hashes entry). claim_block_for_table does
    # the increment and records ownership in one call.
    paged.claim_block_for_table(table, block)
    return table, block


class TestRealRequestLifecycle:
    def test_post_store_detach_clears_all_tables_without_double_decrement(self):
        cache, paged = _make_real_cache()
        try:
            table, block = _make_cached_request(paged, "post-store")
            entry = BlockCacheEntry(block_table=table, last_access=time.monotonic())
            cache._request_tables["post-store"] = entry
            cache._kv_cache._request_tables["post-store"] = entry
            ref_before = block.ref_count

            paged.release_for_eviction(table.block_ids)
            cache.clear_request_entry_no_free("post-store")

            assert block.ref_count == ref_before - 1
            assert "post-store" not in cache._request_tables
            assert "post-store" not in cache._kv_cache._request_tables
            assert "post-store" not in paged.request_tables
        finally:
            _close_real_cache(cache)

    def test_abandoned_fetch_clear_releases_refs_and_all_tables(self):
        cache, paged = _make_real_cache()
        try:
            table, block = _make_cached_request(paged, "abandoned")
            entry = BlockCacheEntry(block_table=table, last_access=time.monotonic())
            cache._request_tables["abandoned"] = entry
            ref_before = block.ref_count

            cache.clear_request_entry("abandoned")

            assert block.ref_count == ref_before - 1
            assert block.ref_count >= 0
            assert "abandoned" not in cache._request_tables
            assert "abandoned" not in paged.request_tables
        finally:
            _close_real_cache(cache)

    def test_direct_no_free_detach_preserves_refs(self):
        cache, paged = _make_real_cache()
        try:
            table, block = _make_cached_request(paged, "detach-only")
            entry = BlockCacheEntry(block_table=table, last_access=time.monotonic())
            cache._request_tables["detach-only"] = entry
            ref_before = block.ref_count

            cache.clear_request_entry_no_free("detach-only")

            assert block.ref_count == ref_before
            assert "detach-only" not in cache._request_tables
            assert "detach-only" not in paged.request_tables
        finally:
            _close_real_cache(cache)

    def test_no_ssd_preload_async_returns_completed_future(self):
        cache, paged = _make_real_cache()
        try:
            table, _block = _make_cached_request(paged, "preload")

            assert cache.estimate_restore_bytes(table) == 0
            future = cache.preload_blocks_async(table)

            assert future.result(timeout=1) == 0
        finally:
            paged.delete_block_table("preload")
            _close_real_cache(cache)


class TestInsertAndLookup:
    def test_miss_on_empty(self):
        cache, _ = _make_cache()
        bt, remaining = cache.fetch_cache("r1", [1, 2, 3, 4])
        assert bt is None
        assert remaining == [1, 2, 3, 4]
        assert cache.get_stats()["misses"] == 1

    def test_empty_tokens_returns_none(self):
        cache, _ = _make_cache()
        bt, remaining = cache.fetch_cache("r1", [])
        assert bt is None
        assert remaining == []

    def test_store_then_fetch_full_hit(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("r1", tokens, cache_data=[])
        bt, remaining = cache.fetch_cache("r2", tokens)
        assert bt is not None
        assert remaining == []
        assert bt.num_tokens == 8
        assert len(bt.block_ids) == 2
        assert cache.get_stats()["hits"] == 1

    def test_same_namespace_hits_but_other_namespace_misses(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13]
        cache.store_cache("r1", tokens, cache_data=[], cache_namespace="canary")
        bt, remaining = cache.fetch_cache("r2", tokens, cache_namespace="canary")
        assert bt is not None
        assert remaining == []
        other, remaining = cache.fetch_cache("r3", tokens, cache_namespace="default")
        assert other is None
        assert remaining == tokens

    def test_legacy_calls_share_default_namespace(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13]
        cache.store_cache("r1", tokens, cache_data=[], cache_namespace="default")
        bt, remaining = cache.fetch_cache("r2", tokens)
        assert bt is not None
        assert remaining == []

    def test_partial_prefix_hit_returns_remaining(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [10, 11, 12, 13, 14, 15, 16, 17], cache_data=[])
        bt, remaining = cache.fetch_cache(
            "r2", [10, 11, 12, 13, 14, 15, 16, 17, 99, 98, 97, 96]
        )
        assert bt is not None
        assert remaining == [99, 98, 97, 96]
        assert bt.num_tokens == 8

    def test_no_false_match_on_divergent_prefix(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [10, 11, 12, 13], cache_data=[])
        bt, remaining = cache.fetch_cache("r2", [10, 11, 12, 99])
        assert bt is None
        assert remaining == [10, 11, 12, 99]
        assert cache.get_stats()["misses"] == 1

    def test_concurrent_namespaced_insertions_keep_independent_roots(self):
        cache, _ = _make_cache(block_size=4)
        barrier = threading.Barrier(3)

        def store(namespace, token):
            barrier.wait()
            cache.store_cache(
                f"request-{namespace}",
                [token, token + 1, token + 2, token + 3],
                cache_data=[],
                cache_namespace=namespace,
            )

        workers = [
            threading.Thread(target=store, args=("default", 10)),
            threading.Thread(target=store, args=("canary", 20)),
        ]
        for worker in workers:
            worker.start()
        barrier.wait()
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive()
        for namespace, token in (("default", 10), ("canary", 20)):
            bt, remaining = cache.fetch_cache(
                f"lookup-{namespace}",
                [token, token + 1, token + 2, token + 3],
                cache_namespace=namespace,
            )
            assert bt is not None
            assert remaining == []

    def test_subblock_tokens_not_cached(self):
        cache, _ = _make_cache(block_size=4)
        # 5 tokens -> only first block (4) materialized
        cache.store_cache("r1", [1, 2, 3, 4, 5], cache_data=[])
        bt, remaining = cache.fetch_cache("r2", [1, 2, 3, 4, 5, 6, 7, 8])
        assert bt is not None
        assert remaining == [5, 6, 7, 8]
        assert bt.num_tokens == 4


class TestEvictionAndRelease:
    def test_evict_releases_only_matching_request(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [1, 2, 3, 4], cache_data=[])
        cache.store_cache("r2", [5, 6, 7, 8], cache_data=[])

        assert cache.evict("r1") is True
        assert cache.evict("r1") is False
        assert cache.evict(123) is False
        assert "r1" not in cache._request_tables
        assert "r1" not in cache._kv_cache._request_tables
        assert "r2" in cache._request_tables
        assert "r2" in cache._kv_cache._request_tables

    def test_release_clears_request_table(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [1, 2, 3, 4], cache_data=[])
        assert "r1" in cache._request_tables
        cache.release_cache("r1")
        assert "r1" not in cache._request_tables

    def test_clear_request_entry_retains_blocks(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [1, 2, 3, 4], cache_data=[])
        cache.clear_request_entry("r1")
        assert "r1" not in cache._request_tables
        # block should still be reusable for a future fetch
        bt, remaining = cache.fetch_cache("r2", [1, 2, 3, 4])
        assert bt is not None
        assert remaining == []

    def test_block_exhaustion_stops_store(self):
        cache, _ = _make_cache(block_size=4, max_blocks=2)
        # 8 tokens need 2 blocks — fills the pool
        cache.store_cache("r1", [1, 2, 3, 4, 5, 6, 7, 8], cache_data=[])
        # another store with new tokens cannot allocate -> stops gracefully
        cache.store_cache("r2", [9, 10, 11, 12, 13, 14, 15, 16], cache_data=[])
        # first request's prefix still fetchable
        bt, _ = cache.fetch_cache("r3", [1, 2, 3, 4])
        assert bt is not None

    def test_named_release_removes_only_owned_radix_chain(self):
        cache, _ = _make_cache(block_size=4)
        shared = [1, 2, 3, 4]
        owned = [5, 6, 7, 8]
        sibling = [20, 21, 22, 23]
        cache.store_cache("owner", shared + owned, cache_data=[])
        cache.store_cache("sibling", shared + sibling, cache_data=[])
        table = cache._kv_cache._request_tables["owner"].block_table
        assert cache.pin_prefix("pinned", table)
        assert cache.release_prefix("pinned")
        miss, remaining = cache.fetch_cache("owner-fetch", shared + owned)
        assert miss is not None
        assert miss.num_tokens == 4
        assert remaining == owned
        hit, remaining = cache.fetch_cache("sibling-fetch", shared + sibling)
        assert hit is not None
        assert hit.num_tokens == 8
        assert remaining == []

    def test_named_release_uses_namespace_identity(self):
        cache, _ = _make_cache(block_size=4)
        tokens = [1, 2, 3, 4]
        cache.store_cache("default", tokens, cache_data=[])
        cache.store_cache("canary", tokens, cache_data=[], cache_namespace="canary")
        default_table = cache._kv_cache._request_tables["default"].block_table
        canary_table = cache._kv_cache._request_tables["canary"].block_table
        assert cache.pin_prefix("default-pin", default_table)
        assert cache.pin_prefix("canary-pin", canary_table, cache_namespace="canary")
        assert cache.release_prefix("canary-pin", cache_namespace="canary")
        assert cache.fetch_cache("default-hit", tokens)[0] is not None
        assert cache.fetch_cache("canary-miss", tokens, cache_namespace="canary") == (
            None,
            tokens,
        )


class TestFork:
    def test_fork_copies_block_ids(self):
        cache, _ = _make_cache(block_size=4)
        cache.store_cache("r1", [1, 2, 3, 4, 5, 6, 7, 8], cache_data=[])
        forked = cache.fork_cache("r1", "r2")
        assert forked is not None
        assert forked.num_tokens == 8
        assert len(forked.block_ids) == 2
        assert "r2" in cache._request_tables

    def test_fork_missing_source_returns_none(self):
        cache, _ = _make_cache()
        assert cache.fork_cache("nope", "r2") is None


class TestInterfaceParity:
    def test_has_block_size_attr(self):
        cache, _ = _make_cache(block_size=8)
        assert cache.block_size == 8

    def test_has_fetch_store_release_fork(self):
        cache, _ = _make_cache()
        for meth in (
            "fetch_cache",
            "store_cache",
            "release_cache",
            "fork_cache",
            "clear_request_entry",
            "clear_request_entry_no_free",
            "preload_blocks_async",
            "estimate_restore_bytes",
        ):
            assert callable(getattr(cache, meth))

    def test_root_is_radix_node(self):
        cache, _ = _make_cache()
        assert isinstance(cache._root, _RadixNode)


def test_real_radix_named_release_uses_delegate_pin_registry(mx, tmp_path):
    from fusion_mlx.cache.paged_cache import PagedCacheManager
    from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager

    paged = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        model_name="test-model",
        initial_blocks=16,
    )
    cache = RadixPrefixCache(
        model=MagicMock(),
        paged_cache_manager=paged,
        paged_ssd_cache_manager=PagedSSDCacheManager(tmp_path),
    )
    tokens = list(range(4))
    table = cache.store_cache(
        "pinned",
        tokens,
        [
            {
                "state": (
                    mx.ones((1, 8, 4, 64)),
                    mx.ones((1, 8, 4, 64)),
                ),
                "cache_type": "KVCache",
                "class_name": "KVCache",
            }
        ],
    )
    assert cache.pin_prefix("pin", table)
    assert cache.release_prefix("pin")
    assert cache.fetch_cache("released", tokens) == (None, tokens)


def test_real_radix_store_forwards_zone_quota_and_admits_oversize(mx, tmp_path):
    from fusion_mlx.cache.paged_cache import PagedCacheManager
    from fusion_mlx.cache.paged_ssd_cache import PagedSSDCacheManager

    paged = PagedCacheManager(
        block_size=4,
        max_blocks=16,
        model_name="test-model",
        initial_blocks=16,
    )
    cache = RadixPrefixCache(
        model=MagicMock(),
        paged_cache_manager=paged,
        paged_ssd_cache_manager=PagedSSDCacheManager(tmp_path),
        prefix_quota_bytes=64,
    )
    cache._kv_cache._radix_reservation_size = lambda data: 1024
    tokens = list(range(8))
    table = cache.store_cache(
        "spill",
        tokens,
        [
            {
                "state": (
                    mx.ones((1, 8, 8, 64)),
                    mx.ones((1, 8, 8, 64)),
                ),
                "cache_type": "KVCache",
                "class_name": "KVCache",
            }
        ],
    )
    assert table is not None
    # Oversize entries are admitted as zone-exclusive (quota overshoot)
    # instead of being spilled and dropped.
    assert cache._node_index
    assert cache.fetch_cache("miss", tokens)[0] is not None


class TestSharedPrefixAcrossRequests:
    def test_two_requests_share_prefix_blocks(self):
        cache, _ = _make_cache(block_size=4)
        # request A
        cache.store_cache("a", [1, 2, 3, 4, 5, 6, 7, 8], cache_data=[])
        # request B shares first block, diverges second
        bt, remaining = cache.fetch_cache("b", [1, 2, 3, 4, 20, 21, 22, 23])
        assert bt is not None
        assert bt.num_tokens == 4
        assert remaining == [20, 21, 22, 23]
        # then B stores its divergence
        cache.store_cache("b", [1, 2, 3, 4, 20, 21, 22, 23], cache_data=[])
        # request C with B's full prefix hits both blocks
        bt2, rem2 = cache.fetch_cache("c", [1, 2, 3, 4, 20, 21, 22, 23, 30, 31, 32, 33])
        assert bt2 is not None
        assert bt2.num_tokens == 8
        assert rem2 == [30, 31, 32, 33]


class TestBlockFreedCallback:
    def test_callback_detaches_trie_node(self):
        # P0-1 regression: PagedCacheManager fires the block-freed callback
        # when a block's content is invalidated. The trie node must detach
        # (block_id=None, dropped from _node_index) so a later reallocation
        # of the same block_id for different content cannot be served as a
        # hit for the old token edge.
        cache, paged = _make_cache(block_size=4)
        cache.store_cache("a", [1, 2, 3, 4, 5, 6, 7, 8], cache_data=[])
        node_ids = [nid for nid in cache._node_index if nid is not None]
        assert node_ids, "trie should have indexed blocks"
        freed = node_ids[0]
        # the callback RadixPrefixCache registered on the paged manager:
        callbacks = paged._block_freed_callbacks
        assert callbacks, "radix should have registered a block-freed callback"
        for cb in callbacks:
            cb(freed)
        # trie node for that block_id must be detached
        assert freed not in cache._node_index
        # simulate block_id reuse for different content: re-add a block dict
        # entry under the same id with a fresh hash (as PagedCacheManager
        # would on reallocation). The detached trie node must NOT re-link.
        from fusion_mlx.cache.paged_cache import BlockTable  # noqa: F401

        class _Other:
            block_id = freed
            token_count = 4
            block_hash = b"hash-other"

        paged.allocated_blocks[freed] = _Other()
        # fetch the OLD prefix: the node for `freed` was detached, so descent
        # must break at that edge -> miss (no false hit on reused block_id).
        bt, remaining = cache.fetch_cache("c", [1, 2, 3, 4, 5, 6, 7, 8])
        assert bt is None, "detached node must not serve reallocated block_id"
        assert remaining == [1, 2, 3, 4, 5, 6, 7, 8]


class TestBlockClaimOwnership:
    def test_multi_block_fetch_claims_each_matching_block(self):
        paged = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
        blocks = paged.get_new_blocks(2)
        for block in blocks:
            block.token_count = 4
            block.block_hash = b"hash-" + bytes([block.block_id])
        cache, _ = _make_cache(block_size=4)
        cache.paged_cache = paged
        cache._kv_cache.paged_cache = paged
        first = _RadixNode(key=(1, 2, 3, 4), block_id=blocks[0].block_id)
        second = _RadixNode(key=(5, 6, 7, 8), block_id=blocks[1].block_id)
        first.children[(5, 6, 7, 8)] = second
        cache._root.children[(1, 2, 3, 4)] = first

        table, remaining = cache.fetch_cache("r2", [1, 2, 3, 4, 5, 6, 7, 8])

        assert remaining == []
        assert table.block_ids == [block.block_id for block in blocks]
        assert table.block_hashes == [block.block_hash for block in blocks]
        assert table.block_epochs == [
            paged._block_allocation_epochs[block.block_id] for block in blocks
        ]
        assert [block.ref_count for block in blocks] == [2, 2]
        assert paged.release_table_for_eviction(table) == 2
        assert [block.ref_count for block in blocks] == [1, 1]

    def test_clear_releases_valid_claim_without_touching_recycled_tail(self):
        paged = PagedCacheManager(block_size=4, max_blocks=8, initial_blocks=8)
        blocks = paged.get_new_blocks(2)
        for index, block in enumerate(blocks):
            paged.register_block_hash(block, [index * 4 + 1])
            block.token_count = 4
        first = _RadixNode(key=(1, 2, 3, 4), block_id=blocks[0].block_id)
        second = _RadixNode(key=(5, 6, 7, 8), block_id=blocks[1].block_id)
        cache, _ = _make_cache(block_size=4)
        cache.paged_cache = paged
        cache._kv_cache.paged_cache = paged
        cache._root.children[1] = first
        cache._root.children[5] = second
        table = paged.create_block_table("r2")
        for block in blocks:
            paged.claim_block_for_table(table, block)
            table.block_ids.append(block.block_id)
            table.num_tokens += block.token_count
        cache._request_tables["r2"] = BlockCacheEntry(
            block_table=table, last_access=cache._now()
        )
        paged.free_block_queue.popleft_n(paged.free_block_queue.num_free_blocks)
        paged.free_block(blocks[1].block_id)
        assert paged.free_block(blocks[1].block_id) is True
        replacement = paged.allocate_block()
        paged.register_block_hash(replacement, [9, 10, 11, 12])

        cache.clear_request_entry("r2")

        assert blocks[0].ref_count == 1
        assert replacement.ref_count == 1
        assert paged.get_block_table("r2") is None
        assert table.block_ids == []


class _RacyAllocated(dict):
    # Simulates the eviction race: pops the victim block on its second
    # .get() call. The fetch walk is the first reader, the claim loop the
    # second — exactly the interleaving the #1989 review flagged.
    def __init__(self, victim, source):
        super().__init__(source)
        self.victim = victim
        self.victim_gets = 0

    def get(self, key, default=None):
        if key == self.victim:
            self.victim_gets += 1
            if self.victim_gets == 2:
                super().pop(self.victim, None)
        return super().get(key, default)


class TestMidClaimEvictionTruncation:
    def test_evicted_tail_block_truncates_match_instead_of_raising(self):
        # #1989 review: eviction frees a matched block between the trie walk
        # and the claim loop (paged hash lock is outside the radix cache
        # lock). The fetch must keep the certified prefix, not raise
        # ValueError into add_request.
        cache, paged = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        cache.store_cache("r1", tokens, cache_data=[])
        paged.allocated_blocks = _RacyAllocated(victim=1, source=paged.allocated_blocks)

        bt, remaining = cache.fetch_cache("r2", tokens)
        assert bt is not None
        assert len(bt.block_ids) == 1
        assert bt.num_tokens == 4
        assert remaining == tokens[4:]
        assert cache.get_stats()["hits"] == 1

    def test_evicted_head_block_falls_back_to_miss(self):
        cache, paged = _make_cache(block_size=4)
        tokens = [10, 11, 12, 13]
        cache.store_cache("r1", tokens, cache_data=[])
        paged.allocated_blocks = _RacyAllocated(victim=0, source=paged.allocated_blocks)

        bt, remaining = cache.fetch_cache("r2", tokens)
        assert bt is None
        assert remaining == tokens
        assert cache.get_stats()["misses"] == 1
