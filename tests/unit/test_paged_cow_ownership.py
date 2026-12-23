from __future__ import annotations

import copy
import logging
import threading
import types

import mlx.core as mx
import numpy as np
import pytest

from fusion_mlx.custom_kernels import fusion_paged_kv as registry
from fusion_mlx.custom_kernels.fusion_paged_kv import install_paged_kv
from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache
from fusion_mlx.custom_kernels.paged_kv_pool import FusionPagedKVPool
from fusion_mlx.scheduler.sched_response import _free_paged_pool_cache
from fusion_mlx.scheduler.sched_step import _sync_paged_pool_active

logger = logging.getLogger(__name__)


def _pool(cap=8):
    pool = FusionPagedKVPool(
        block_size=4,
        num_blocks=cap,
        n_kv_heads=1,
        head_dim=4,
        dtype=mx.float32,
    )
    pool._cow_enabled = True
    return pool


def _kv(length, value):
    return (
        mx.full((1, 1, length, 4), value, dtype=mx.float32),
        mx.full((1, 1, length, 4), -value, dtype=mx.float32),
    )


def _model(cap=8):
    model = types.SimpleNamespace(
        args=types.SimpleNamespace(n_kv_heads=1, head_dim=4),
        layers=[object()],
    )
    config = types.SimpleNamespace(
        paged_kv_block_size=4,
        paged_kv_num_blocks=cap,
        pool_enabled=True,
        pool_num_blocks=cap,
    )
    install_paged_kv(model, config)
    return model


def _scheduler(model, request):
    return types.SimpleNamespace(
        model=model,
        running={request.request_id: request},
    )


def test_merged_split_copy_retains_live_slabs_when_original_is_cleared():
    pool = _pool(cap=3)
    first = CoWPagedRequestCache(pool, "first")
    second = CoWPagedRequestCache(pool, "second")
    first.update_and_fetch(*_kv(4, 1))
    second.update_and_fetch(*_kv(4, 2))
    merged = first.merge([first, second])
    copied = copy.deepcopy(merged)
    blocks = [cache.block_table[0] for cache in copied.constituents]

    merged.filter([])

    assert blocks == [cache.block_table[0] for cache in copied.constituents]
    assert all(block not in pool.free_list for block in blocks)
    assert all(pool._refcount[block] == 1 for block in blocks)
    copied.update_and_fetch(
        mx.full((2, 1, 1, 4), 3, dtype=mx.float32),
        mx.full((2, 1, 1, 4), -3, dtype=mx.float32),
    )
    copied.update_and_fetch(
        mx.full((2, 1, 1, 4), 4, dtype=mx.float32),
        mx.full((2, 1, 1, 4), -4, dtype=mx.float32),
    )
    assert copied.constituents[0].offset == 4
    copied.clear()
    assert pool.available() == pool.num_blocks


def test_partial_merged_split_balances_duplicate_and_dropped_references():
    pool = _pool(cap=5)
    caches = []
    for index in range(3):
        cache = CoWPagedRequestCache(pool, f"request-{index}")
        cache.update_and_fetch(*_kv(4, index + 1))
        caches.append(cache)
    merged = caches[0].merge(caches)
    copied = copy.deepcopy(merged)
    original_kept = [merged.constituents[i] for i in (0, 2)]
    dropped_block = merged.constituents[1].block_table[0]

    merged.filter([0, 2])
    copied.filter([1])

    assert pool._refcount[caches[0].block_table[0]] == 1
    assert pool._refcount[caches[2].block_table[0]] == 1
    assert pool._refcount[dropped_block] == 1
    assert dropped_block not in pool.free_list
    for cache in original_kept:
        cache.clear()
    copied.clear()
    assert pool.available() == pool.num_blocks


def test_partial_split_cleanup_releases_exact_blocks_for_reuse():
    pool = _pool(cap=3)
    caches = []
    for index in range(3):
        cache = CoWPagedRequestCache(pool, f"request-{index}")
        cache.update_and_fetch(*_kv(4, index + 1))
        caches.append(cache)
    merged = caches[0].merge(caches)
    copied = copy.deepcopy(merged)
    split_blocks = [cache.block_table[0] for cache in copied.constituents]

    merged.filter([])
    copied.clear()
    replacement = CoWPagedRequestCache(pool, "replacement")
    replacement.update_and_fetch(*_kv(12, 9))
    mx.eval(replacement.state)

    assert set(replacement.block_table) == set(split_blocks)
    assert len(replacement.block_table) == len(set(replacement.block_table))
    assert np.array_equal(np.array(replacement.state[0]), np.full((1, 1, 12, 4), 9))


def test_split_cleanup_releases_exact_blocks_for_reuse():
    pool = _pool(cap=3)
    first = CoWPagedRequestCache(pool, "first")
    second = CoWPagedRequestCache(pool, "second")
    first.update_and_fetch(*_kv(4, 1))
    second.update_and_fetch(*_kv(4, 2))
    merged = first.merge([first, second])
    copied = copy.deepcopy(merged)
    split_blocks = [cache.block_table[0] for cache in copied.constituents]

    merged.filter([])
    copied.clear()
    replacement = CoWPagedRequestCache(pool, "replacement")
    replacement.update_and_fetch(*_kv(8, 9))
    mx.eval(replacement.state)

    assert set(replacement.block_table) == set(split_blocks)
    assert len(replacement.block_table) == len(set(replacement.block_table))
    assert np.array_equal(np.array(replacement.state[0]), np.full((1, 1, 8, 4), 9))


def test_stale_donor_mapping_cannot_donate_reused_foreign_block():
    pool = _pool(cap=1)
    binder = __import__(
        "fusion_mlx.custom_kernels.paged_kv_cow", fromlist=["PoolPrefixPageBinder"]
    ).PoolPrefixPageBinder(pool)
    donor = CoWPagedRequestCache(pool, "donor")
    donor.update_and_fetch(*_kv(4, 1))
    generation = pool.note_request_registered("donor")
    binder.register_prefix(
        b"prefix", [donor.block_table], request_id="donor", generation=generation
    )
    donor.clear()
    foreign = CoWPagedRequestCache(pool, "foreign")
    foreign.update_and_fetch(*_kv(4, 9))

    assert binder.donate(b"prefix", "receiver") == []
    assert pool._owners[foreign.block_table[0]] == {"foreign": 1}
    assert np.array_equal(np.array(foreign.state[0]), np.full((1, 1, 4, 4), 9))


def test_same_id_replacement_donor_cannot_overwrite_new_prefix_mapping():
    pool = _pool(cap=2)
    binder = __import__(
        "fusion_mlx.custom_kernels.paged_kv_cow", fromlist=["PoolPrefixPageBinder"]
    ).PoolPrefixPageBinder(pool)
    old = CoWPagedRequestCache(pool, "donor")
    old.update_and_fetch(*_kv(4, 1))
    old_generation = pool.note_request_registered("donor")
    replacement = CoWPagedRequestCache(pool, "donor")
    replacement.update_and_fetch(*_kv(4, 2))
    replacement_generation = pool.note_request_registered("donor")
    binder.register_prefix(
        b"prefix",
        [replacement.block_table],
        request_id="donor",
        generation=replacement_generation,
    )

    binder.register_prefix(
        b"prefix",
        [old.block_table],
        request_id="donor",
        generation=old_generation,
    )

    assert binder.donate(b"prefix", "receiver") == [replacement.block_table]


def test_older_different_donor_cannot_overwrite_newer_prefix_mapping():
    pool = _pool(cap=2)
    binder = __import__(
        "fusion_mlx.custom_kernels.paged_kv_cow", fromlist=["PoolPrefixPageBinder"]
    ).PoolPrefixPageBinder(pool)
    old = CoWPagedRequestCache(pool, "old")
    old.update_and_fetch(*_kv(4, 1))
    old_generation = pool.note_request_registered("old")
    replacement = CoWPagedRequestCache(pool, "replacement")
    replacement.update_and_fetch(*_kv(4, 2))
    replacement_generation = pool.note_request_registered("replacement")
    binder.register_prefix(
        b"prefix",
        [replacement.block_table],
        request_id="replacement",
        generation=replacement_generation,
    )

    binder.register_prefix(
        b"prefix",
        [old.block_table],
        request_id="old",
        generation=old_generation,
    )

    assert binder.donate(b"prefix", "receiver") == [replacement.block_table]


def test_new_same_id_generation_refreshes_owned_prefix_mapping():
    pool = _pool(cap=2)
    binder = __import__(
        "fusion_mlx.custom_kernels.paged_kv_cow", fromlist=["PoolPrefixPageBinder"]
    ).PoolPrefixPageBinder(pool)
    old = CoWPagedRequestCache(pool, "donor")
    old.update_and_fetch(*_kv(4, 1))
    old_generation = pool.note_request_registered("donor")
    binder.register_prefix(
        b"prefix",
        [old.block_table],
        request_id="donor",
        generation=old_generation,
    )
    replacement = CoWPagedRequestCache(pool, "donor")
    replacement.update_and_fetch(*_kv(4, 2))
    replacement_generation = pool.note_request_registered("donor")

    binder.register_prefix(
        b"prefix",
        [replacement.block_table],
        request_id="donor",
        generation=replacement_generation,
    )

    assert binder.donate(b"prefix", "receiver") == [replacement.block_table]


def test_stale_same_id_registration_does_not_retire_newer_prefix_mapping():
    pool = _pool(cap=3)
    binder = __import__(
        "fusion_mlx.custom_kernels.paged_kv_cow", fromlist=["PoolPrefixPageBinder"]
    ).PoolPrefixPageBinder(pool)
    old = CoWPagedRequestCache(pool, "donor")
    old.update_and_fetch(*_kv(4, 1))
    old_generation = pool.note_request_registered("donor")
    replacement = CoWPagedRequestCache(pool, "donor")
    replacement.update_and_fetch(*_kv(4, 2))
    replacement_generation = pool.note_request_registered("donor")

    binder.register_prefix(
        b"prefix",
        [old.block_table],
        request_id="donor",
        generation=old_generation,
    )
    binder.register_prefix(
        b"prefix",
        [replacement.block_table],
        request_id="donor",
        generation=replacement_generation,
    )

    assert binder.donate(b"prefix", "receiver") == [replacement.block_table]


def test_prefix_donation_adopts_before_releasing_pool_lock(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    binder = registry.get_prefix_binder(model)
    donor = model.make_cache()
    donor[0].update_and_fetch(*_kv(4, 1))
    binder.register_prefix(
        b"prefix",
        [donor[0].block_table],
        request_id=donor[0].request_id,
        generation=donor[0]._registry_generation,
    )
    monkeypatch.setattr(registry, "_compute_pool_prefix_hash", lambda *args: b"prefix")
    original_share = pool.share_block
    observed_lock = []

    def share_block(request_id, phys):
        observed_lock.append(pool._lock._is_owned())
        assert pool._lock._is_owned(), "binder released lock before caller adoption"
        original_share(request_id, phys)

    monkeypatch.setattr(pool, "share_block", share_block)
    result = registry.try_donate_prefix(model, "receiver", [1, 2, 3, 4], 4)

    assert result is not None
    assert observed_lock == [True]
    assert result[0][0].block_table == donor[0].block_table
    assert pool._refcount[donor[0].block_table[0]] == 2


def test_donor_registration_rejects_release_before_publication(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    binder = registry.get_prefix_binder(model)
    donor = model.make_cache()
    donor[0].update_and_fetch(*_kv(4, 1))
    donor_id = donor[0].request_id
    block = donor[0].block_table[0]
    generation = donor[0]._registry_generation
    original_normalize = binder._normalize
    validation_finished = threading.Event()
    allow_registration = threading.Event()
    checked = []

    def pause_before_publication_lock(layer_pages):
        checked.append(layer_pages)
        validation_finished.set()
        assert allow_registration.wait(timeout=30)
        return original_normalize(layer_pages)

    monkeypatch.setattr(binder, "_normalize", pause_before_publication_lock)
    monkeypatch.setattr(registry, "_compute_pool_prefix_hash", lambda *args: b"prefix")
    result = []
    registrar = threading.Thread(
        target=lambda: result.append(
            registry.register_donor_prefix(model, donor, [1, 2, 3, 4], 4)
        )
    )
    registrar.start()
    assert validation_finished.wait(timeout=2)
    try:
        assert (
            registry.release_pool_request(
                pool, donor_id, expected_generation=generation
            )
            == 1
        )
        assert block in pool.free_list
        replacement = CoWPagedRequestCache(pool, donor_id)
        replacement.update_and_fetch(*_kv(4, 2))
        assert replacement.block_table == [block]
    finally:
        allow_registration.set()
        registrar.join(timeout=2)

    assert not registrar.is_alive()
    assert checked == [[[block]]]
    assert binder.donate(b"prefix", "receiver") == []


def test_atomic_donation_rolls_back_if_receiver_layer_fails(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    binder = registry.get_prefix_binder(model)
    donor = model.make_cache()
    donor[0].update_and_fetch(*_kv(4, 1))
    donor_block = donor[0].block_table[0]
    binder.register_prefix(
        b"prefix",
        [donor[0].block_table],
        request_id=donor[0].request_id,
        generation=donor[0]._registry_generation,
    )
    monkeypatch.setattr(registry, "_compute_pool_prefix_hash", lambda *args: b"prefix")

    def fail_after_share(self, phys_blocks):
        receiver_id = self.request_id
        pool.share_block(receiver_id, phys_blocks[0])
        raise RuntimeError("receiver allocation failed")

    monkeypatch.setattr(CoWPagedRequestCache, "adopt_donated", fail_after_share)
    with pytest.raises(RuntimeError, match="receiver allocation failed"):
        registry.try_donate_prefix(model, "receiver", [1, 2, 3, 4], 4)

    assert pool._refcount[donor_block] == 1
    assert pool._owners[donor_block] == {donor[0].request_id: 1}


def test_prefill_and_cow_cannot_evict_current_request():
    pool = _pool(cap=2)
    current = CoWPagedRequestCache(pool, "current")
    peer = CoWPagedRequestCache(pool, "peer")
    current.update_and_fetch(*_kv(4, 1))
    peer.update_and_fetch(*_kv(4, 2))
    pool.set_active_ids({"peer"})

    with pytest.raises(RuntimeError, match="pool exhausted"):
        current.update_and_fetch(*_kv(1, 3))

    assert current.block_table
    assert current.offset == 4
    assert peer.block_table


def test_cow_copy_cannot_evict_its_donor_or_self():
    pool = _pool(cap=2)
    donor = CoWPagedRequestCache(pool, "donor")
    peer = CoWPagedRequestCache(pool, "peer")
    donor.update_and_fetch(*_kv(4, 1))
    peer.update_and_fetch(*_kv(4, 2))
    receiver = CoWPagedRequestCache(pool, "receiver")
    receiver.adopt_donated(list(donor.block_table))
    pool.set_active_ids({"peer"})

    with pytest.raises(RuntimeError, match="pool exhausted"):
        receiver.update_and_fetch(*_kv(1, 3))

    assert donor.block_table
    assert receiver.block_table == donor.block_table
    assert peer.block_table


def test_fail_all_releases_pool_handles_before_dropping_requests(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    from collections import deque

    from fusion_mlx.scheduler.sched_query import fail_all_requests

    model = _model()
    pool = model._fusion_paged_pool
    handles = model.make_cache()
    handles[0].update_and_fetch(*_kv(4, 1))
    returned = [copy.deepcopy(handles[0])]
    request = types.SimpleNamespace(
        request_id="failed",
        prompt_cache=handles,
        _extracted_cache=returned,
        _fusion_pool_id=handles[0].request_id,
        _fusion_pool_generation=handles[0]._registry_generation,
    )
    scheduler = _scheduler(model, request)
    scheduler.requests = {"failed": request}
    scheduler.waiting = deque()
    scheduler.prefilling = deque()
    scheduler._prefill_states = {}
    scheduler._inflight_store_futures = {}
    scheduler.request_id_to_uid = {}
    scheduler.uid_to_request_id = {}
    scheduler.batch_generator = None
    scheduler._current_sampler_params = None
    scheduler.paged_cache_manager = None
    scheduler.block_aware_cache = None
    scheduler._stream = None
    scheduler._free_paged_pool_cache = types.MethodType(
        _free_paged_pool_cache, scheduler
    )
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_query._sync_and_clear_cache", lambda _: None
    )

    assert fail_all_requests(scheduler) == ["failed"]
    assert pool.available() == pool.num_blocks
    assert registry.registry_handles(pool, handles[0].request_id) is None
    assert handles[0].block_table == []
    assert returned[0].block_table == []


def test_reschedule_releases_returned_handles_before_prefill_reset(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    from collections import deque

    from fusion_mlx.scheduler.sched_response import _reschedule_running_requests

    model = _model()
    pool = model._fusion_paged_pool
    handles = model.make_cache()
    registry.register_cache(model, handles[0].request_id, handles)
    handles[0].update_and_fetch(*_kv(4, 1))
    returned = [copy.deepcopy(handles[0])]
    request = types.SimpleNamespace(
        request_id="retry",
        prompt_cache=handles,
        _extracted_cache=returned,
        _fusion_pool_id="pool_0",
        _fusion_pool_generation=handles[0]._registry_generation,
        prompt_token_ids=[1, 2, 3, 4],
        output_token_ids=[5],
        output_text="partial",
        num_computed_tokens=4,
        _model_cache_config=None,
        think_prefix_sent=False,
    )
    scheduler = types.SimpleNamespace(
        model=model,
        running={"retry": request},
        waiting=deque(),
        _prefix_cache_prepared={"retry"},
    )
    scheduler._free_paged_pool_cache = types.MethodType(
        _free_paged_pool_cache, scheduler
    )

    assert _reschedule_running_requests(scheduler) == []
    assert pool.available() == pool.num_blocks
    assert registry.registry_handles(pool, "pool_0") is None
    assert handles[0].block_table == []
    assert returned[0].block_table == []


def _failure_scheduler(model, requests):
    from collections import deque

    scheduler = types.SimpleNamespace(
        model=model,
        requests={request.request_id: request for request in requests},
        running={},
        waiting=deque(),
        prefilling=deque(),
        _prefill_states={},
        _inflight_store_futures={},
        request_id_to_uid={},
        uid_to_request_id={},
        batch_generator=None,
        _current_sampler_params=None,
        paged_cache_manager=None,
        block_aware_cache=None,
        _stream=None,
    )
    scheduler._free_paged_pool_cache = types.MethodType(
        _free_paged_pool_cache, scheduler
    )
    return scheduler


def _failed_request(model, request_id, value):
    handles = model.make_cache()
    handles[0].update_and_fetch(*_kv(4, value))
    returned = [copy.deepcopy(handles[0])]
    return (
        handles,
        returned,
        types.SimpleNamespace(
            request_id=request_id,
            prompt_cache=handles,
            _extracted_cache=returned,
            _fusion_pool_id=handles[0].request_id,
            _fusion_pool_generation=handles[0]._registry_generation,
        ),
    )


@pytest.mark.parametrize("queue_name", ["prefilling", "waiting", "orphan"])
def test_fail_all_releases_each_non_running_request_location(monkeypatch, queue_name):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    from fusion_mlx.scheduler.sched_query import fail_all_requests

    model = _model()
    pool = model._fusion_paged_pool
    handles, returned, request = _failed_request(model, queue_name, 1)
    scheduler = _failure_scheduler(model, [request])
    if queue_name != "orphan":
        getattr(scheduler, queue_name).append(request)
    monkeypatch.setattr(
        "fusion_mlx.scheduler.sched_query._sync_and_clear_cache", lambda _: None
    )

    assert fail_all_requests(scheduler) == [queue_name]
    assert pool.available() == pool.num_blocks
    assert registry.registry_handles(pool, handles[0].request_id) is None
    assert handles[0].block_table == []
    assert returned[0].block_table == []


def test_terminal_corruption_releases_original_and_returned_aliases(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    from fusion_mlx.scheduler.sched_response import _reschedule_running_requests

    model = _model()
    pool = model._fusion_paged_pool
    handles, returned, request = _failed_request(model, "corrupt", 1)
    request.cache_corruption_retries = 0
    scheduler = _failure_scheduler(model, [request])
    scheduler.running = {request.request_id: request}

    assert _reschedule_running_requests(
        scheduler, is_corruption=True, max_corruption_retries=0
    ) == [request.request_id]
    assert pool.available() == pool.num_blocks
    assert registry.registry_handles(pool, handles[0].request_id) is None
    assert handles[0].block_table == []
    assert returned[0].block_table == []


def test_cow_full_pool_without_active_ids_preserves_donor_and_receiver():
    pool = _pool(cap=2)
    donor = CoWPagedRequestCache(pool, "donor")
    donor.update_and_fetch(*_kv(4, 1))
    receiver = CoWPagedRequestCache(pool, "receiver")
    receiver.adopt_donated(list(donor.block_table))
    filler = CoWPagedRequestCache(pool, "filler")
    filler.update_and_fetch(*_kv(4, 2))
    shared_block = receiver.block_table[0]
    filler_block = filler.block_table[0]
    assert pool._active_ids is None
    assert not pool.free_list

    new_block = pool.ensure_writable(donor.request_id, shared_block)

    assert new_block == filler_block
    assert pool._owners[shared_block] == {"receiver": 1}
    assert pool._refcount[shared_block] == 1
    assert shared_block not in pool.free_list
    assert receiver.block_table == [shared_block]
    assert np.array_equal(np.array(receiver.state[0]), np.ones((1, 1, 4, 4)))


def test_cow_full_pool_without_idle_victim_preserves_shared_slab():
    pool = _pool(cap=1)
    donor = CoWPagedRequestCache(pool, "donor")
    donor.update_and_fetch(*_kv(4, 1))
    receiver = CoWPagedRequestCache(pool, "receiver")
    receiver.adopt_donated(list(donor.block_table))
    shared_block = receiver.block_table[0]
    assert pool._active_ids is None
    assert not pool.free_list

    with pytest.raises(RuntimeError, match="pool exhausted"):
        pool.ensure_writable(donor.request_id, shared_block)

    assert pool._owners[shared_block] == {"donor": 1, "receiver": 1}
    assert pool._refcount[shared_block] == 2
    assert shared_block not in pool.free_list
    assert receiver.block_table == [shared_block]
    assert np.array_equal(np.array(receiver.state[0]), np.ones((1, 1, 4, 4)))


def test_state_replacement_cannot_evict_its_own_history(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=3)
    pool = model._fusion_paged_pool
    cache = model.make_cache()[0]
    cache.update_and_fetch(*_kv(4, 1))
    peer = model.make_cache()[0]
    peer.update_and_fetch(*_kv(8, 2))
    old_block = cache.block_table[0]
    pool.set_active_ids({peer.request_id})

    with pytest.raises(RuntimeError, match="paged_kv pool exhausted"):
        cache.state = _kv(8, 7)

    assert cache.block_table == [old_block]
    assert old_block not in pool.free_list
    assert pool._refcount.get(old_block) == 1
    assert np.array_equal(np.array(cache.state[0]), np.ones((1, 1, 4, 4)))


def test_state_replacement_pins_self_during_successful_eviction(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=4)
    pool = model._fusion_paged_pool
    cache = model.make_cache()[0]
    cache.update_and_fetch(*_kv(4, 1))
    peer = model.make_cache()[0]
    peer.update_and_fetch(*_kv(4, 2))
    idle = model.make_cache()[0]
    idle.update_and_fetch(*_kv(4, 3))
    idle_block = idle.block_table[0]
    pool.set_active_ids({peer.request_id})

    cache.state = _kv(8, 7)

    assert len(cache.block_table) == 2
    assert len(set(cache.block_table)) == 2
    assert idle_block in cache.block_table
    assert np.array_equal(np.array(cache.state[0]), np.full((1, 1, 8, 4), 7))


def test_lru_eviction_retires_registration_after_stale_completion(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=1)
    pool = model._fusion_paged_pool
    victim_handles = model.make_cache()
    victim_handles[0].update_and_fetch(*_kv(4, 1))
    victim_generation = victim_handles[0]._registry_generation
    pool.set_active_ids({"incoming"})
    pool.set_evict_callback(
        lambda request_id, generation: registry.invalidate_request(
            request_id, pool=pool, generation=generation
        )
    )

    incoming = model.make_cache()[0]
    incoming.update_and_fetch(*_kv(4, 2))

    assert victim_handles[0].block_table == []
    for _ in range(2):
        registry.sweep_registry({"incoming"}, pool=pool)
    registry.release_pool_request(
        pool,
        victim_handles[0].request_id,
        expected_generation=victim_generation,
        expected_handles=victim_handles,
    )
    registry.sweep_registry({"incoming"}, pool=pool)

    assert registry.registry_handles(pool, victim_handles[0].request_id) is None
    assert pool.current_generation(victim_handles[0].request_id) != victim_generation
    assert pool._request_generation_history.get(victim_handles[0].request_id, []) == []


def test_donated_waiting_request_survives_stale_sweep(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    running_handles = model.make_cache()
    running_handles[0].update_and_fetch(*_kv(4, 1))
    running = types.SimpleNamespace(
        request_id="running",
        prompt_cache=running_handles,
        _fusion_pool_id=running_handles[0].request_id,
    )
    scheduler = _scheduler(model, running)
    waiting_handles = model.make_cache()
    waiting_handles[0].update_and_fetch(*_kv(4, 2))
    waiting = types.SimpleNamespace(
        request_id="waiting",
        prompt_cache=waiting_handles,
        _fusion_pool_id=waiting_handles[0].request_id,
        cached_tokens=4,
    )
    scheduler.waiting = [waiting]
    waiting_block = waiting_handles[0].block_table[0]

    _sync_paged_pool_active(scheduler)

    assert waiting_handles[0].block_table == [waiting_block]
    assert waiting_block in pool._owners
    assert (
        registry.registry_handles(pool, waiting_handles[0].request_id)
        is waiting_handles
    )


def test_donor_completion_then_stale_sweep_preserves_receiver(monkeypatch, caplog):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    donor_handles = model.make_cache()
    donor = donor_handles[0]
    donor.update_and_fetch(*_kv(4, 1))
    donor_request = types.SimpleNamespace(
        request_id="donor",
        prompt_cache=None,
        _fusion_pool_id=donor.request_id,
    )
    scheduler = _scheduler(model, donor_request)
    receiver = CoWPagedRequestCache(model._fusion_paged_pool, "pool_1")
    receiver.adopt_donated(list(donor.block_table))
    receiver_request = types.SimpleNamespace(
        request_id="receiver",
        prompt_cache=[receiver],
        _fusion_pool_id=receiver.request_id,
    )
    scheduler.running[receiver_request.request_id] = receiver_request
    block = receiver.block_table[0]

    with caplog.at_level(logging.INFO):
        _free_paged_pool_cache(scheduler, donor_request)
        scheduler.running.pop(donor_request.request_id)
        _sync_paged_pool_active(scheduler)
    pool = model._fusion_paged_pool
    stale_handle = CoWPagedRequestCache(pool, donor.request_id)
    stale_handle.block_table = [block]
    stale_handle.offset = 4
    registry.register_cache(model, donor.request_id, [stale_handle])
    with caplog.at_level(logging.INFO):
        assert registry.evict_request_by_id(donor.request_id) == 0
    assert any("free request" in record.message for record in caplog.records)
    assert pool._owners.get(block) == {receiver.request_id: 1}
    assert pool._refcount.get(block) == 1
    assert block not in pool.free_list

    third = CoWPagedRequestCache(pool, "pool_2")
    third.update_and_fetch(*_kv(4, 3))
    mx.eval(pool.keys_pool)
    assert block not in third.block_table
    assert np.array_equal(np.array(receiver.state[0]), np.ones((1, 1, 4, 4)))


def test_callback_internal_type_error_is_not_retried(caplog):
    pool = _pool()
    calls = []

    def broken_callback(request_id, generation=None):
        calls.append((request_id, generation))
        raise TypeError("callback body failed")

    pool.set_evict_callback(broken_callback)
    with caplog.at_level(logging.WARNING):
        pool._notify_evicted("pool_0", 1)
    assert calls == [("pool_0", 1)]
    assert "callback body failed" in caplog.text


def test_eviction_uses_callback_snapshot_after_lock_release(monkeypatch, caplog):
    pool = _pool(cap=1)
    calls = []

    def callback(request_id, generation=None):
        calls.append((request_id, generation))

    def legacy_callback(request_id):
        calls.append(("legacy", request_id))

    pool.set_evict_callback(callback)
    pool.set_active_ids({"incoming"})
    pool.alloc_block("victim")
    real_notify = pool._notify_evicted
    callback_replaced = threading.Event()
    allow_notification = threading.Event()

    def delayed_notify(request_id, generation, **kwargs):
        callback_replaced.set()
        assert allow_notification.wait(timeout=2)
        real_notify(request_id, generation, **kwargs)

    monkeypatch.setattr(pool, "_notify_evicted", delayed_notify)

    def replace_callback_after_allocation():
        assert callback_replaced.wait(timeout=2)
        pool.set_evict_callback(legacy_callback)
        allow_notification.set()

    replacer = threading.Thread(target=replace_callback_after_allocation)
    replacer.start()
    try:
        with caplog.at_level(logging.WARNING):
            pool.alloc_block("incoming")
        assert calls == [("victim", pool.current_generation("victim"))]
        assert "positional argument" not in caplog.text
    finally:
        allow_notification.set()
        replacer.join(timeout=2)
    assert not replacer.is_alive()


def test_delayed_model_eviction_preserves_replacement_same_id(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    registry.register_cache(model, "pool_0", old_handles)
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    original_free = pool.free_request

    def replace_before_free(request_id, **kwargs):
        registry.register_cache(model, "pool_0", replacement)
        replacement[0].block_table = [old_block]
        replacement[0].offset = 4
        pool.in_use[replacement[0].block_table[0]] = "pool_0"
        pool._owners[replacement[0].block_table[0]] = {"pool_0"}
        return original_free(request_id, **kwargs)

    monkeypatch.setattr(pool, "free_request", replace_before_free)
    assert registry.evict_request(model, "pool_0") == 0
    assert model._fusion_paged_kv_registry["pool_0"] == replacement
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert replacement[0].block_table
    assert replacement[0].offset == 4
    assert pool.available() == pool.num_blocks - 1


def test_delayed_id_eviction_preserves_replacement_same_id(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    original_free = pool.free_request

    def replace_before_free(request_id, **kwargs):
        registry.register_cache(model, "pool_0", replacement)
        replacement[0].block_table = [old_block]
        replacement[0].offset = 4
        pool.in_use[replacement[0].block_table[0]] = "pool_0"
        pool._owners[replacement[0].block_table[0]] = {"pool_0"}
        return original_free(request_id, **kwargs)

    monkeypatch.setattr(pool, "free_request", replace_before_free)
    assert registry.evict_request_by_id("pool_0") == 0
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert replacement[0].block_table
    assert replacement[0].offset == 4
    assert pool.available() == pool.num_blocks - 1


def test_delayed_id_eviction_reclaims_distinct_old_block(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    replacement[0].update_and_fetch(*_kv(4, 2))
    replacement_block = replacement[0].block_table[0]
    original_free = pool.free_request

    def replace_before_free(request_id, **kwargs):
        registry.register_cache(model, "pool_0", replacement)
        return original_free(request_id, **kwargs)

    monkeypatch.setattr(pool, "free_request", replace_before_free)

    assert registry.evict_request_by_id("pool_0") == 1
    assert old_block in pool.free_list
    assert replacement[0].block_table == [replacement_block]
    assert replacement_block not in pool.free_list
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert old_handles[0].block_table == []


def test_shared_only_active_slab_exhaustion_is_explicit_for_alloc_and_cow():
    pool = _pool(cap=1)
    pool.set_active_ids({"receiver"})
    donor = CoWPagedRequestCache(pool, "donor")
    donor.update_and_fetch(*_kv(4, 1))
    receiver = CoWPagedRequestCache(pool, "receiver")
    receiver.adopt_donated(list(donor.block_table))
    block = donor.block_table[0]

    with pytest.raises(RuntimeError, match="pool exhausted"):
        pool.alloc_block("incoming")
    assert pool._owners[block] == {"donor": 1, "receiver": 1}
    assert pool._refcount[block] == 2
    assert block not in pool.free_list

    donor_again = CoWPagedRequestCache(pool, "donor_again")
    donor_again.adopt_donated([block])
    with pytest.raises(RuntimeError, match="pool exhausted"):
        pool.ensure_writable("receiver", block)
    assert pool._owners[block] == {"donor": 1, "donor_again": 1, "receiver": 1}
    assert pool._refcount[block] == 3
    assert block not in pool.free_list


def test_stale_sweep_preserves_already_registered_replacement(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    block = old_handles[0].block_table[0]
    active_request = types.SimpleNamespace(
        request_id="old",
        prompt_cache=None,
        _fusion_pool_id="pool_0",
    )
    scheduler = _scheduler(model, active_request)
    replacement = [CoWPagedRequestCache(pool, "pool_1")]
    replacement[0].adopt_donated([block])
    registry.register_cache(model, "pool_0", replacement)
    scheduler.running[active_request.request_id] = types.SimpleNamespace(
        request_id="new",
        prompt_cache=None,
        _fusion_pool_id="pool_1",
    )
    scheduler.running["other"] = types.SimpleNamespace(
        request_id="other",
        prompt_cache=None,
        _fusion_pool_id="pool_2",
    )

    _sync_paged_pool_active(scheduler)

    assert registry.registry_handles(pool, "pool_0") == replacement
    assert replacement[0].block_table == [block]
    assert replacement[0].offset == 4
    assert pool._owners[block] == {"pool_0": 1, "pool_1": 1}
    assert block not in pool.free_list


def test_stale_completion_cannot_free_registered_replacement(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    registry.register_cache(model, "pool_0", replacement)
    replacement[0].block_table = [old_block]
    replacement[0].offset = 4
    request = types.SimpleNamespace(
        request_id="old",
        prompt_cache=old_handles,
        _fusion_pool_id="pool_0",
    )

    assert _free_paged_pool_cache(_scheduler(model, request), request) == 0
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert replacement[0].block_table == [old_block]
    assert replacement[0].offset == 4
    assert pool._owners[old_block] == {"pool_0": 1}
    assert old_block not in pool.free_list
    assert old_handles[0].block_table == []


def test_stale_completion_releases_old_blocks_not_replacement(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    replacement[0].update_and_fetch(*_kv(4, 2))
    registry.register_cache(model, "pool_0", replacement)
    replacement_block = replacement[0].block_table[0]
    request = types.SimpleNamespace(
        request_id="old",
        prompt_cache=old_handles,
        _fusion_pool_id="pool_0",
        _fusion_pool_generation=old_handles[0]._registry_generation,
    )

    assert _free_paged_pool_cache(_scheduler(model, request), request) == 1
    assert old_block in pool.free_list
    assert replacement[0].block_table == [replacement_block]
    assert pool._owners[replacement_block] == {"pool_0": 1}
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert old_handles[0].block_table == []


def test_stale_completion_releases_shared_old_ownership(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    replacement[0].adopt_donated([old_block])
    replacement[0].update_and_fetch(*_kv(4, 2))
    registry.register_cache(model, "pool_0", replacement)
    new_block = replacement[0].block_table[1]
    request = types.SimpleNamespace(
        request_id="old",
        prompt_cache=old_handles,
        _fusion_pool_id="pool_0",
        _fusion_pool_generation=old_handles[0]._registry_generation,
    )

    assert _free_paged_pool_cache(_scheduler(model, request), request) == 1
    assert pool._owners[old_block] == {"pool_0": 1}
    assert old_block not in pool.free_list
    assert replacement[0].block_table == [old_block, new_block]
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert old_handles[0].block_table == []

    assert registry.release_pool_request(pool, "pool_0") == 2
    assert old_block in pool.free_list
    assert new_block in pool.free_list
    assert registry.registry_handles(pool, "pool_0") is None


def test_stale_completion_reclaims_old_blocks_during_replacement(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, "pool_0")]
    replacement[0].update_and_fetch(*_kv(4, 2))
    replacement_block = replacement[0].block_table[0]
    original_free = pool.free_request

    def replace_before_free(request_id, **kwargs):
        registry.register_cache(model, "pool_0", replacement)
        return original_free(request_id, **kwargs)

    monkeypatch.setattr(pool, "free_request", replace_before_free)
    request = types.SimpleNamespace(
        request_id="old",
        prompt_cache=old_handles,
        _fusion_pool_id="pool_0",
        _fusion_pool_generation=old_handles[0]._registry_generation,
    )

    assert _free_paged_pool_cache(_scheduler(model, request), request) == 1
    assert old_block in pool.free_list
    assert replacement[0].block_table == [replacement_block]
    assert replacement_block not in pool.free_list
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert old_handles[0].block_table == []


def test_state_replacement_failure_preserves_history_and_ownership():

    pool = _pool(cap=2)
    pool.set_active_ids({"cache", "peer"})
    cache = CoWPagedRequestCache(pool, "cache")
    cache.update_and_fetch(*_kv(4, 1))
    peer = CoWPagedRequestCache(pool, "peer")
    peer.update_and_fetch(*_kv(4, 2))
    old_block = cache.block_table[0]
    peer_block = peer.block_table[0]

    with pytest.raises(RuntimeError, match="pool exhausted"):
        cache.state = _kv(8, 3)

    assert cache.block_table == [old_block]
    assert cache.offset == 4
    assert pool._owners[old_block] == {"cache": 1}
    assert pool._owners[peer_block] == {"peer": 1}
    assert not pool.free_list
    assert np.array_equal(np.array(cache.state[0]), np.ones((1, 1, 4, 4)))


def test_ensure_writable_eviction_invalidates_victim_handles():
    pool = _pool(cap=2)
    pool.set_active_ids({"writer"})
    donor = CoWPagedRequestCache(pool, "donor")
    receiver = CoWPagedRequestCache(pool, "receiver")
    donor.update_and_fetch(*_kv(4, 1))
    receiver.adopt_donated(list(donor.block_table))
    donor.block_table = []
    donor.offset = 0
    incoming = CoWPagedRequestCache(pool, "incoming")
    incoming.update_and_fetch(*_kv(4, 2))
    invalidated = []
    pool.set_evict_callback(
        lambda request_id, generation=None: invalidated.append((request_id, generation))
    )
    pool.touch("donor")

    new_block = pool.ensure_writable("receiver", receiver.block_table[0])

    assert new_block == incoming.block_table[0]
    assert invalidated[0][0] == "incoming"
    assert invalidated[0][1] is not None
    receiver.block_table[0] = new_block
    assert pool._owners[receiver.block_table[0]] == {"receiver": 1}
    assert pool._refcount[receiver.block_table[0]] == 1


def test_lru_callback_clears_only_dangling_handles():
    pool = _pool(cap=1)
    pool.set_active_ids({"incoming"})
    victim = CoWPagedRequestCache(pool, "victim")
    victim.update_and_fetch(*_kv(4, 1))
    block = victim.block_table[0]
    pool.note_request_registered("victim")
    generation = pool.current_generation("victim")
    registry._SCOPED_CACHE_REGISTRY[(id(pool), "victim")] = [victim]
    try:
        assert pool.free_request("victim") == 1
        assert (
            registry.invalidate_request("victim", pool=pool, generation=generation) == 1
        )
        assert victim.block_table == []
        assert victim.offset == 0
        assert pool._refcount.get(block, 0) == 0
        assert list(pool.free_list) == [block]
    finally:
        registry._SCOPED_CACHE_REGISTRY.pop((id(pool), "victim"), None)


def test_deferred_sweep_protects_registration_during_fence_setup(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    original_fence = pool.sweep_eviction_fence
    snapshot_taken = threading.Event()
    allow_fence = threading.Event()

    def delayed_fence(request_ids):
        snapshot_taken.set()
        assert allow_fence.wait(timeout=2)
        return original_fence(request_ids)

    monkeypatch.setattr(pool, "sweep_eviction_fence", delayed_fence)
    result = []
    sweeper = threading.Thread(
        target=lambda: result.append(registry.sweep_active_pool(set(), pool))
    )
    sweeper.start()
    assert snapshot_taken.wait(timeout=2)
    handles = model.make_cache()
    handles[0].update_and_fetch(*_kv(4, 1))
    block = handles[0].block_table[0]
    allow_fence.set()
    sweeper.join(timeout=3)

    assert not sweeper.is_alive()
    assert registry.registry_handles(pool, handles[0].request_id) == handles
    assert handles[0].block_table == [block]
    assert block not in pool.free_list


def test_released_generation_history_survives_predecessor_retirement():
    pool = _pool()
    first = pool.note_request_registered("request")
    second = pool.note_request_registered("request")
    pool.release_registration_generation("request", first)

    assert pool.generation_released("request", first)
    assert not pool.has_unreleased_predecessor("request", second)


def test_deferred_sweep_registration_starvation_returns_without_freeing(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    stale = model.make_cache()
    stale[0].update_and_fetch(*_kv(4, 1))
    original_sweep = registry.sweep_registry
    sweeps = 0
    new_handles = []
    release_attempts = []

    def register_on_every_sweep(active_request_ids, pool=None, **kwargs):
        nonlocal sweeps
        sweeps += 1
        new_handles.append(model.make_cache())
        new_handles[-1][0].update_and_fetch(*_kv(4, sweeps + 1))
        return original_sweep(active_request_ids, pool=pool, **kwargs)

    monkeypatch.setattr(registry, "sweep_registry", register_on_every_sweep)
    original_release = registry.release_pool_request

    def record_release(pool, request_id, **kwargs):
        release_attempts.append(request_id)
        return original_release(pool, request_id, **kwargs)

    monkeypatch.setattr(registry, "release_pool_request", record_release)

    reclaimed = registry.sweep_active_pool(set(), pool)

    assert sweeps == 1
    assert new_handles[-1][0].request_id not in release_attempts
    assert registry.registry_handles(pool, new_handles[-1][0].request_id) is not None
    assert new_handles[-1][0].block_table
    assert stale[0].block_table == []
    assert pool.available() == pool.num_blocks - 1
    assert reclaimed == 1, (reclaimed, release_attempts)


def test_empty_active_set_sweeps_scoped_pool_registrations(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    handles = model.make_cache()
    handles[0].update_and_fetch(*_kv(4, 1))
    block = handles[0].block_table[0]

    assert registry.sweep_registry(set(), pool=pool) == 1
    assert registry.registry_handles(pool, handles[0].request_id) is None
    assert handles[0].block_table == []
    assert block in pool.free_list


def test_legacy_sweep_preserves_pool_scoped_registrations(monkeypatch):
    legacy_active = types.SimpleNamespace(free_all=lambda: 0)
    legacy_stale = types.SimpleNamespace(free_all=lambda: 2)
    scoped_pool = _pool()
    scoped_active = types.SimpleNamespace(free_all=lambda: 4)
    scoped_stale = types.SimpleNamespace(free_all=lambda: 8)
    monkeypatch.setattr(
        registry,
        "_GLOBAL_CACHE_REGISTRY",
        {"active": [legacy_active], "stale": [legacy_stale]},
    )
    monkeypatch.setattr(
        registry,
        "_SCOPED_CACHE_REGISTRY",
        {
            (id(scoped_pool), "active"): [scoped_active],
            (id(scoped_pool), "stale"): [scoped_stale],
        },
        raising=False,
    )

    assert registry.sweep_registry({"active"}) == 1
    assert {"active": [legacy_active]} == registry._GLOBAL_CACHE_REGISTRY
    assert registry.registry_handles(scoped_pool, "active") == [scoped_active]
    assert registry.registry_handles(scoped_pool, "stale") == [scoped_stale]


def test_stale_lru_callback_preserves_new_same_id_handles(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=1)
    pool = model._fusion_paged_pool
    evicted_handles = [CoWPagedRequestCache(pool, "pool_0")]
    evicted_handles[0].update_and_fetch(*_kv(4, 1))
    registry.register_cache(model, "pool_0", evicted_handles)
    callback_started = threading.Event()
    allow_callback = threading.Event()
    real_invalidate = registry.invalidate_request
    callback_result = []

    def delayed_invalidate(request_id, pool=None, generation=None):
        callback_started.set()
        assert allow_callback.wait(timeout=2)
        callback_result.append(
            real_invalidate(request_id, pool=pool, generation=generation)
        )

    monkeypatch.setattr(registry, "invalidate_request", delayed_invalidate)
    original_sweep = registry.sweep_registry
    observed_sweep = []

    def observe_sweep(active_request_ids, pool=None, **kwargs):
        observed_sweep.append(
            (
                getattr(pool, "_sweep_eviction_fence_active", False),
                dict(registry._SCOPED_CACHE_REGISTRY),
            )
        )
        return original_sweep(active_request_ids, pool=pool, **kwargs)

    monkeypatch.setattr(registry, "sweep_registry", observe_sweep)
    _sync_paged_pool_active(
        _scheduler(
            model,
            types.SimpleNamespace(request_id="old", _fusion_pool_id="pool_0"),
        )
    )
    assert observed_sweep[0][0]
    assert registry.registry_handles(pool, "pool_0") == evicted_handles
    assert evicted_handles[0].block_table
    pool.set_active_ids({"new"})

    replacement = {}

    def replace_same_request_id():
        assert callback_started.wait(timeout=2)
        replacement["handles"] = [
            CoWPagedRequestCache(pool, evicted_handles[0].request_id)
        ]
        replacement["handles"][0].block_table = [incoming_block]
        replacement["handles"][0].offset = 4
        registry.register_cache(
            model, evicted_handles[0].request_id, replacement["handles"]
        )
        allow_callback.set()

    replacement_thread = threading.Thread(target=replace_same_request_id)
    replacement_thread.start()
    incoming = CoWPagedRequestCache(pool, "pool_1")
    incoming_block = evicted_handles[0].block_table[0]
    incoming.update_and_fetch(*_kv(4, 3))
    replacement_thread.join(timeout=2)
    assert not replacement_thread.is_alive()
    assert callback_result == [0]
    assert replacement["handles"][0].block_table == [incoming_block]
    assert replacement["handles"][0].offset == 4


def test_registry_scopes_colliding_local_ids_by_pool(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model_a = _model()
    model_b = _model()
    handles_a = model_a.make_cache()
    handles_b = model_b.make_cache()
    request_a = types.SimpleNamespace(
        request_id="a",
        prompt_cache=handles_a,
        _fusion_pool_id="pool_0",
    )
    active_a = types.SimpleNamespace(
        request_id="a-active",
        prompt_cache=None,
        _fusion_pool_id="pool_1",
    )
    request_b = types.SimpleNamespace(
        request_id="b",
        prompt_cache=handles_b,
        _fusion_pool_id="pool_0",
    )
    scheduler_a = _scheduler(model_a, request_a)
    scheduler_b = _scheduler(model_b, request_b)
    handles_a[0].update_and_fetch(*_kv(4, 1))
    handles_b[0].update_and_fetch(*_kv(4, 2))

    assert registry.registry_handles(model_a._fusion_paged_pool, "pool_0") == handles_a
    assert registry.registry_handles(model_b._fusion_paged_pool, "pool_0") == handles_b

    scheduler_a.running.pop("a")
    scheduler_a.running[active_a.request_id] = active_a
    _sync_paged_pool_active(scheduler_a)
    assert registry.registry_handles(model_a._fusion_paged_pool, "pool_0") is None
    assert registry.registry_handles(model_b._fusion_paged_pool, "pool_0") == handles_b
    assert model_b._fusion_paged_pool._owners.get(handles_b[0].block_table[0]) == {
        "pool_0": 1
    }
    assert handles_b[0].block_table
    assert np.array_equal(np.array(handles_b[0].state[0]), np.full((1, 1, 4, 4), 2))

    _sync_paged_pool_active(scheduler_b)
    assert registry.registry_handles(model_a._fusion_paged_pool, "pool_0") is None


def test_lru_invalidation_is_scoped_to_evicting_pool(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model_a = _model(cap=1)
    model_b = _model()
    handles_a = model_a.make_cache()
    handles_b = model_b.make_cache()
    request_a = types.SimpleNamespace(
        request_id="a",
        prompt_cache=None,
        _fusion_pool_id="pool_0",
    )
    active_a = types.SimpleNamespace(
        request_id="a-active",
        prompt_cache=None,
        _fusion_pool_id="pool_1",
    )
    request_b = types.SimpleNamespace(
        request_id="b",
        prompt_cache=None,
        _fusion_pool_id="pool_0",
    )
    scheduler_a = _scheduler(model_a, request_a)
    scheduler_a.running[active_a.request_id] = active_a
    _sync_paged_pool_active(scheduler_a)
    _sync_paged_pool_active(_scheduler(model_b, request_b))
    model_a._fusion_paged_pool.set_active_ids({"pool_1"})
    handles_a[0].update_and_fetch(*_kv(4, 1))
    handles_b[0].update_and_fetch(*_kv(4, 2))

    incoming = CoWPagedRequestCache(model_a._fusion_paged_pool, "pool_2")
    incoming.update_and_fetch(*_kv(4, 3))
    assert registry.registry_handles(model_a._fusion_paged_pool, "pool_0") == handles_a
    assert handles_a[0].block_table == []
    assert handles_b[0].block_table
    assert np.array_equal(np.array(handles_b[0].state[0]), np.full((1, 1, 4, 4), 2))


def test_delayed_release_preserves_replacement_same_id(monkeypatch):
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = [CoWPagedRequestCache(pool, "pool_0")]
    registry.register_cache(model, "pool_0", old_handles)
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    original_free = pool.free_request
    replacement = [CoWPagedRequestCache(pool, "pool_0")]

    def replace_before_free(request_id, **kwargs):
        registry.register_cache(model, "pool_0", replacement)
        replacement[0].block_table = [old_block]
        replacement[0].offset = 4
        pool.in_use[replacement[0].block_table[0]] = "pool_0"
        pool._owners[replacement[0].block_table[0]] = {"pool_0"}
        return original_free(request_id, **kwargs)

    monkeypatch.setattr(pool, "free_request", replace_before_free)
    assert registry.release_pool_request(pool, "pool_0") == 0
    assert registry.registry_handles(pool, "pool_0") == replacement
    assert replacement[0].block_table
    assert replacement[0].offset == 4
    assert pool.available() == pool.num_blocks - 1


def test_release_does_not_hold_registry_lock_across_pool_free(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    handles = model.make_cache()
    handles[0].update_and_fetch(*_kv(4, 1))
    original_free_request = pool.free_request
    reverse_order_completed = threading.Event()

    def free_request_with_reverse_order_contender(request_id, **kwargs):
        freed = original_free_request(request_id, **kwargs)

        def acquire_pool_then_registry():
            with pool._lock:
                with registry._REGISTRY_LOCK:
                    reverse_order_completed.set()

        contender = threading.Thread(
            target=acquire_pool_then_registry,
            name="paged-pool-then-registry",
            daemon=True,
        )
        contender.start()
        contender.join(timeout=1)
        return freed

    monkeypatch.setattr(pool, "free_request", free_request_with_reverse_order_contender)
    assert registry.release_pool_request(pool, "pool_0") == 1
    assert (
        reverse_order_completed.is_set()
    ), "registry lock remained held while pool ownership was released"
    assert handles[0].block_table == []
    assert pool.available() == pool.num_blocks


def test_model_eviction_removes_local_and_pool_scoped_entries(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    handles = model.make_cache()
    registry.register_cache(model, "pool_0", handles)
    handles[0].update_and_fetch(*_kv(4, 1))
    assert model._fusion_paged_kv_registry["pool_0"] == handles

    assert registry.evict_request(model, "pool_0") == 1
    assert "pool_0" not in model._fusion_paged_kv_registry
    assert registry.registry_handles(model._fusion_paged_pool, "pool_0") is None
    assert handles[0].block_table == []
    assert registry.evict_request(model, "pool_0") == 0


def test_completion_frees_returned_generation_handles_not_empty_inputs(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    original = model.make_cache()
    generation = original[0]._registry_generation
    returned = [copy.deepcopy(original[0])]
    returned[0].update_and_fetch(*_kv(4, 1))
    request = types.SimpleNamespace(
        request_id="completed",
        prompt_cache=original,
        _extracted_cache=returned,
        _fusion_pool_id=original[0].request_id,
        _fusion_pool_generation=generation,
    )

    freed = _free_paged_pool_cache(_scheduler(model, request), request)

    assert freed == 1
    assert pool.available() == pool.num_blocks
    assert original[0].block_table == []
    assert returned[0].block_table == []


def test_repeated_completion_retires_registry_and_generation_metadata(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    scheduler = _scheduler(model, types.SimpleNamespace(request_id="unused"))

    for _ in range(3):
        original = model.make_cache()
        generation = original[0]._registry_generation
        returned = [copy.deepcopy(original[0])]
        returned[0].update_and_fetch(*_kv(4, 1))
        request = types.SimpleNamespace(
            request_id="completed",
            prompt_cache=original,
            _extracted_cache=returned,
            _fusion_pool_id=original[0].request_id,
            _fusion_pool_generation=generation,
        )
        assert _free_paged_pool_cache(scheduler, request) == 1
        assert registry.registry_handles(pool, original[0].request_id) is None
        assert original[0].request_id not in pool.in_use.values()
        assert original[0].request_id not in pool._request_generations
        assert original[0].request_id not in pool._request_generation_history
        assert original[0].request_id not in pool._released_generations


def test_returned_handles_retain_generation_against_later_registration(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=2)
    pool = model._fusion_paged_pool
    original = model.make_cache()
    generation = original[0]._registry_generation
    returned = [copy.deepcopy(original[0])]
    returned[0].update_and_fetch(*_kv(4, 1))
    old_block = returned[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, original[0].request_id)]
    registry.register_cache(model, original[0].request_id, replacement)
    replacement[0].update_and_fetch(*_kv(4, 2))
    replacement_block = replacement[0].block_table[0]

    freed = registry.release_pool_request(
        pool,
        original[0].request_id,
        expected_generation=returned[0]._registry_generation,
        stale_handles=returned,
    )

    assert generation != replacement[0]._registry_generation
    assert freed == 1
    assert old_block in pool.free_list
    assert replacement_block not in pool.free_list
    assert replacement[0].block_table == [replacement_block]


def test_returned_donor_release_preserves_shared_prefix():
    pool = _pool()
    original = CoWPagedRequestCache(pool, "pool_0")
    registry.register_cache(types.SimpleNamespace(), original.request_id, [original])
    donor = copy.deepcopy(original)
    donor.update_and_fetch(*_kv(8, 1))
    receiver = CoWPagedRequestCache(pool, "pool_1")
    receiver.adopt_donated(donor.block_table[:1])
    shared_block = receiver.block_table[0]
    private_block = donor.block_table[1]

    freed = registry.release_pool_request(
        pool,
        donor.request_id,
        expected_generation=donor._registry_generation,
        stale_handles=[donor],
    )

    assert freed == 2
    assert donor.block_table == []
    assert receiver.block_table == [shared_block]
    assert pool._owners[shared_block] == {receiver.request_id: 1}
    assert pool._refcount[shared_block] == 1
    assert shared_block not in pool.free_list
    assert private_block in pool.free_list


def test_merged_cow_history_survives_decode_and_extract():
    pool = _pool(cap=16)
    donor = CoWPagedRequestCache(pool, "donor")
    donor.update_and_fetch(*_kv(4, 1))
    receiver = CoWPagedRequestCache(pool, "receiver")
    receiver.adopt_donated(list(donor.block_table))
    assert receiver._flat_keys is None
    merged = CoWPagedRequestCache.merge([donor, receiver])
    out_k, out_v = merged.update_and_fetch(
        mx.broadcast_to(mx.array([2.0, 3.0]).reshape((2, 1, 1, 1)), (2, 1, 1, 4)),
        mx.broadcast_to(mx.array([-2.0, -3.0]).reshape((2, 1, 1, 1)), (2, 1, 1, 4)),
    )
    mx.eval(out_k, out_v)
    actual = np.array(out_k)
    expected = np.stack(
        [
            np.concatenate([np.ones(4), [2.0]]),
            np.concatenate([np.ones(4), [3.0]]),
        ]
    )[:, None, :, None].repeat(4, axis=-1)
    assert np.array_equal(actual, expected)
    assert merged._left_padding.tolist() == [0, 0]

    extracted = merged.extract(1)
    assert np.array_equal(np.array(extracted.state[0]), expected[1:2])
    extracted.update_and_fetch(*_kv(1, 4))
    assert np.array_equal(np.array(extracted.state[0])[0, 0, :, 0], [1, 1, 1, 1, 3, 4])
    merged.extend(receiver)
    expected_after_decode = np.concatenate([expected[1, 0, :, 0], [4.0]])
    assert np.array_equal(np.array(merged._bkeys[2, 0, :6, 0]), expected_after_decode)
    assert int(merged._left_padding[2].item()) == 0
    assert int(np.count_nonzero(np.array(merged._bkeys[2, :, 6:, :]))) == 0


def test_merged_cow_unequal_prefixes_and_missing_history_fail_loudly():
    pool = _pool(cap=16)
    first = CoWPagedRequestCache(pool, "first")
    second = CoWPagedRequestCache(pool, "second")
    first.update_and_fetch(*_kv(8, 1))
    second.update_and_fetch(*_kv(4, 2))
    merged = CoWPagedRequestCache.merge([first, second])
    out_k, out_v = merged.update_and_fetch(
        mx.full((2, 1, 1, 4), 3, dtype=mx.float32),
        mx.full((2, 1, 1, 4), -3, dtype=mx.float32),
    )
    mx.eval(out_k, out_v)
    actual = np.array(out_k)
    assert merged._left_padding.tolist() == [0, 4]
    assert np.array_equal(actual[0, 0, :8, 0], np.ones(8))
    assert np.array_equal(actual[1, 0, 4:8, 0], np.full(4, 2))
    assert np.array_equal(
        np.array(merged.extract(1).state[0])[0, 0, :, 0], [2, 2, 2, 2, 3]
    )

    stale = CoWPagedRequestCache(pool, "stale")
    stale.offset = 4
    broken = CoWPagedRequestCache.merge([first, stale])
    try:
        broken.update_and_fetch(
            mx.full((2, 1, 1, 4), 4, dtype=mx.float32),
            mx.full((2, 1, 1, 4), -4, dtype=mx.float32),
        )
    except RuntimeError as exc:
        assert "cannot materialize positive history" in str(exc)
    else:
        raise AssertionError("positive history must not silently become zeros")


def test_generation_less_stale_release_refused(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model()
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    replacement = [CoWPagedRequestCache(pool, old_handles[0].request_id)]
    replacement[0].update_and_fetch(*_kv(4, 2))
    registry.register_cache(model, old_handles[0].request_id, replacement)
    old_handles[0]._registry_generation = None

    freed = registry.release_pool_request(
        pool,
        old_handles[0].request_id,
        expected_handles=old_handles,
    )

    assert freed == 0
    assert replacement[0].block_table
    assert pool.available() < pool.num_blocks


def test_mixed_generation_stale_release_refused(monkeypatch):
    monkeypatch.setenv("FUSION_SHIM_TWO_LEVEL_KV", "1")
    monkeypatch.setattr(registry, "_GLOBAL_CACHE_REGISTRY", {})
    monkeypatch.setattr(registry, "_SCOPED_CACHE_REGISTRY", {}, raising=False)
    model = _model(cap=1)
    pool = model._fusion_paged_pool
    old_handles = model.make_cache()
    old_handles[0].update_and_fetch(*_kv(4, 1))
    old_block = old_handles[0].block_table[0]
    pool.free_request(old_handles[0].request_id)
    replacement = [CoWPagedRequestCache(pool, old_handles[0].request_id)]
    replacement[0].update_and_fetch(*_kv(4, 2))
    registry.register_cache(model, old_handles[0].request_id, replacement)
    assert replacement[0].block_table[0] == old_block
    old_handles[0]._registry_generation = 1

    freed = registry.release_pool_request(
        pool,
        old_handles[0].request_id,
        expected_handles=old_handles,
    )

    assert freed == 0
    assert replacement[0].block_table == [old_block]
    assert old_block not in pool.free_list


def test_deepcopy_alias_same_request_no_use_after_free():
    import copy

    from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache

    pool = _model(cap=4)._fusion_paged_pool
    original = CoWPagedRequestCache(pool, "req_0")
    original.update_and_fetch(*_kv(4, 1))
    assert original.block_table, "must have allocated blocks"
    block = original.block_table[0]

    alias = copy.deepcopy(original)
    assert alias.request_id == original.request_id
    assert alias.block_table == original.block_table

    freed = pool.free_request(original.request_id)

    assert alias.block_table, "alias must still hold block references"
    assert (
        block not in pool.free_list
    ), "freed block still referenced by deepcopy alias — use-after-free"


def test_deepcopy_alias_free_one_then_other():
    import copy

    from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache

    pool = _model(cap=4)._fusion_paged_pool
    original = CoWPagedRequestCache(pool, "req_0")
    original.update_and_fetch(*_kv(4, 1))
    block = original.block_table[0]

    alias = copy.deepcopy(original)

    freed_first = pool.free_request(original.request_id)
    assert block not in pool.free_list, "alias still references block"

    freed_second = pool.free_request(alias.request_id)
    assert block in pool.free_list, "all aliases freed, block must return"
    assert freed_second > 0


def test_deepcopy_alias_ensure_writable_after_original_free():
    import copy

    from fusion_mlx.custom_kernels.paged_kv_cow import CoWPagedRequestCache

    pool = _model(cap=4)._fusion_paged_pool
    original = CoWPagedRequestCache(pool, "req_0")
    original.update_and_fetch(*_kv(4, 1))
    block = original.block_table[0]

    alias = copy.deepcopy(original)

    pool.free_request(original.request_id)

    new_block = pool.ensure_writable(alias.request_id, block)
    assert (
        new_block != block or block not in pool.free_list
    ), "ensure_writable must not return a freed block"
