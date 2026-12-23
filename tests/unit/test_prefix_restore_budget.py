# SPDX-License-Identifier: Apache-2.0
"""Issue #1957: modeled-bytes admission for SSD prefix restore.

Covers: fp16 contract of rebuild_dequantized_kv (pinned codec dequantize
returns float32), estimate_restore_bytes metadata model, budget refusal
before payload reads, explicit prefix-reuse disable winning over a
configured SSD directory, and a permitted small warm restore proceeding.
"""

import types

import pytest

from fusion_mlx.scheduler import sched_admission

pytest.importorskip("mlx.core")


def _request(rid="r1", prompt_len=4096):
    req = types.SimpleNamespace()
    req.request_id = rid
    req.prompt_token_ids = list(range(prompt_len))
    req.cached_tokens = 0
    req.prompt_cache = None
    req.block_table = None
    req.kv_resume_seeded = False
    req.remaining_tokens = None
    req.cache_source = None
    req.shared_prefix_blocks = 0
    req.vlm_extra_keys_for_cache = None
    req.vlm_extra_key_token_start_for_cache = None
    req.vlm_extra_key_ranges_for_cache = None
    return req


def _block_table(num_tokens=4096, block_ids=("b1",)):
    bt = types.SimpleNamespace()
    bt.num_tokens = num_tokens
    bt.block_ids = list(block_ids)
    bt.block_hashes = []
    bt.block_epochs = []
    return bt


class _FakeIndex:
    def __init__(self, sizes):
        self._sizes = sizes

    def get(self, block_hash):
        size = self._sizes.get(block_hash)
        if size is None:
            return None
        return types.SimpleNamespace(file_size=size)


class _FakeSSD:
    def __init__(self, sizes):
        self._index = _FakeIndex(sizes)


class _FakeBlock:
    def __init__(self, block_hash):
        self.block_hash = block_hash


class _FakePaged:
    def __init__(self, blocks):
        self.allocated_blocks = blocks
        self.released_tables = []
        self.detached_requests = []

    def release_table_for_eviction(self, table):
        self.released_tables.append(table)

    def detach_request_table(self, request_id):
        self.detached_requests.append(request_id)


class _FakeBlockAwareCache:
    def __init__(self, ssd=None, paged=None):
        self.paged_ssd_cache = ssd
        self.paged_cache = paged or _FakePaged({})
        self.fetch_called = False
        self.reconstruct_called = False
        self.preload_called = False
        self.clear_called = False
        self.reconstruct_result = []

    def fetch_cache(self, request_id, prompt_ids, **kwargs):
        self.fetch_called = True
        return _block_table(len(prompt_ids)), []

    def estimate_restore_bytes(self, block_table):
        from fusion_mlx.cache.prefix_cache import PREFIX_RESTORE_BYTES_EXPANSION

        if self.paged_ssd_cache is None:
            return 0
        total = 0
        for bid in block_table.block_ids:
            block = self.paged_cache.allocated_blocks.get(bid)
            meta = self.paged_ssd_cache._index.get(block.block_hash)
            if meta is not None:
                total += int(meta.file_size)
        return total * PREFIX_RESTORE_BYTES_EXPANSION

    def preload_blocks_async(self, block_table):
        self.preload_called = True
        fut = __import__("concurrent").futures.Future()
        fut.set_result(0)
        return fut

    def reconstruct_cache(self, block_table, **kwargs):
        self.reconstruct_called = True
        return self.reconstruct_result

    def clear_request_entry(self, request_id):
        self.clear_called = True

    def clear_request_entry_no_free(self, request_id):
        # #2050: the abandon path pairs release_table_for_eviction with the
        # no-free detach; ownership release still counts as cleared.
        self.clear_called = True


def _fake_self(cache, enable_prefix_cache=True, restore_budget=0):
    self = types.SimpleNamespace()
    self.block_aware_cache = cache
    self.config = types.SimpleNamespace(
        enable_prefix_cache=enable_prefix_cache,
        paged_ssd_cache_dir="/tmp/ssd",
    )
    self._prefix_cache_prepared = set()
    self.paged_cache_manager = cache.paged_cache
    self._model_has_stateful_non_sliceable_cache = None
    self._find_relevant_inflight_store = lambda request: None
    self._has_unfinished_store_futures = lambda: False
    self._bypass_hot_cache_under_pressure = lambda: True
    self._try_cow_donate = lambda request: False
    self._cache_list_needs_boundary_snapshot = lambda caches: False
    self._trim_prompt_cache_for_generation = lambda caches: True
    self._try_specprefill_scoring = lambda request: None
    self._ensure_batch_generator = lambda params: None
    return self


def test_rebuild_dequantized_kv_returns_fp16():
    mx = pytest.importorskip("mlx.core")
    from fusion_mlx.turboquant_kv import rebuild_dequantized_kv

    turboquant = pytest.importorskip("mlx_vlm.turboquant")
    TurboQuantMSEState = turboquant.TurboQuantMSEState
    # norms (B,H,T) + indices (B,H,T,G): 4 positions, group width 2
    ks = TurboQuantMSEState(
        norms=mx.ones((1, 1, 4), dtype=mx.float16),
        indices=mx.zeros((1, 1, 4, 2), dtype=mx.int32),
    )
    vs = TurboQuantMSEState(
        norms=mx.ones((1, 1, 4), dtype=mx.float16),
        indices=mx.zeros((1, 1, 4, 2), dtype=mx.int32),
    )
    keys, values = rebuild_dequantized_kv("K8V4TurboQuantKVCache", ks, vs, 4.0, 0)
    assert keys.dtype == mx.float16, (
        "issue #1957: pinned codec dequantize returns float32; the restore "
        "helper must hold the documented fp16 contract"
    )
    assert values.dtype == mx.float16


def test_estimate_restore_bytes_uses_metadata_and_expansion():
    from fusion_mlx.cache.prefix_cache import PREFIX_RESTORE_BYTES_EXPANSION

    paged = _FakePaged({"b1": _FakeBlock("h1"), "b2": _FakeBlock("h2")})
    ssd = _FakeSSD({"h1": 1000, "h2": 2000})
    cache = _FakeBlockAwareCache(ssd=ssd, paged=paged)
    modeled = cache.estimate_restore_bytes(_block_table(block_ids=["b1", "b2"]))
    assert modeled == 3000 * PREFIX_RESTORE_BYTES_EXPANSION


def test_budget_refusal_happens_before_payload_reads(monkeypatch):
    cache = _FakeBlockAwareCache(
        ssd=_FakeSSD({"h1": 10**9}), paged=_FakePaged({"b1": _FakeBlock("h1")})
    )
    self = _fake_self(cache)
    req = _request()
    monkeypatch.setattr(sched_admission, "_PREFIX_RESTORE_MAX_BYTES", 1024)
    sched_admission._prepare_prefix_cache_for_request(self, req)
    assert cache.fetch_called, "fetch (metadata lookup) must still run"
    assert not cache.reconstruct_called, "refusal must precede reconstruct reads"
    assert not cache.preload_called, "refusal must precede preload payload reads"
    assert cache.clear_called
    assert req.remaining_tokens == req.prompt_token_ids
    assert req.cached_tokens == 0
    assert req.request_id in self._prefix_cache_prepared


def test_disabled_prefix_cache_wins_over_ssd_dir():
    cache = _FakeBlockAwareCache()
    self = _fake_self(cache, enable_prefix_cache=False)
    req = _request()
    sched_admission._prepare_prefix_cache_for_request(self, req)
    assert not cache.fetch_called, "explicit disable must skip fetch entirely"
    assert not cache.reconstruct_called
    assert not cache.preload_called


def test_small_restore_within_budget_proceeds(monkeypatch):
    restored = [
        types.SimpleNamespace(
            keys=types.SimpleNamespace(nbytes=4096),
            values=types.SimpleNamespace(nbytes=4096),
        )
    ]
    cache = _FakeBlockAwareCache(
        ssd=_FakeSSD({"h1": 100}), paged=_FakePaged({"b1": _FakeBlock("h1")})
    )
    cache.reconstruct_result = restored
    self = _fake_self(cache)
    req = _request(prompt_len=4096)
    monkeypatch.setattr(sched_admission, "_PREFIX_RESTORE_MAX_BYTES", 10**9)
    sched_admission._prepare_prefix_cache_for_request(self, req)
    assert cache.reconstruct_called
    assert req.prompt_cache is restored
    assert req.cached_tokens == 4095
    assert req.cache_source == "paged_prefix"
    assert req.remaining_tokens == req.prompt_token_ids[-1:]
