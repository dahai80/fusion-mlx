# SPDX-License-Identifier: Apache-2.0
"""Issue #2021: long-prefill boundary-snapshot memory bounds.

Two failure modes on a ~90k-token chunked prefill of a hybrid
(Gated DeltaNet + full-attention) model:

1. The RuntimeError / PrefillMemoryExceededError handlers in
   _advance_chunked_prefills released the prefill state but left the
   request's _boundary_cache_snapshots entries behind — tens of GB of
   fallback deepcopy snapshots stayed live, so the next request in the
   same process started from the inflated baseline ("Emergency reclaim
   high residual ... active_memory=65.58GB").
2. The in-memory fallback (snapshot store unavailable) deep-copies and
   retains EVERY block boundary snapshot. For a hybrid model whose
   full-attention layers are CacheList(KVCache, KVCache) — a top-level
   non-sliceable type — each copy carries data that grows with the
   context length, so retention grows quadratically with the prompt
   (~21.65GB by 88k tokens) until the guard aborts the request.

Tests pin: failure paths discard the snapshot state, and in-memory
retention is bounded to the newest snapshots (plus prompt-end ones).
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fusion_mlx.exceptions import PrefillMemoryExceededError
from fusion_mlx.scheduler import sched_batch, sched_boundary
from fusion_mlx.scheduler.core import Scheduler


def _prefill_state(rid):
    return SimpleNamespace(
        request=SimpleNamespace(request_id=rid),
        cache=[],
        tokens_remaining=None,
        last_token=[4],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=True,
        block_size=64,
        total_length=128,
    )


def _advance_ns(rid):
    request = SimpleNamespace(request_id=rid, priority=0)
    ns = SimpleNamespace(
        prefilling=deque([request]),
        waiting=deque(),
        running={},
        requests={rid: request},
        _prefill_states={rid: _prefill_state(rid)},
        _boundary_cache_snapshots={rid: {64: object(), 128: object(), 192: object()}},
        _boundary_prompt_end_tcs={rid: {128}},
        _release_paged_cache_for_request=MagicMock(),
        _sync_and_clear_cache=MagicMock(),
    )
    return ns


def _run_advance(ns, exc):
    def _step(state):
        raise exc

    ns._step_prefill_chunk = _step
    with (
        patch.object(sched_batch, "get_prefill_tracker") as tracker,
        patch.object(sched_batch, "_sync_and_clear_cache"),
    ):
        tracker.return_value = MagicMock()
        rejected = []
        Scheduler._advance_chunked_prefills(ns, [], rejected)
        return rejected


def test_runtime_error_discards_boundary_snapshots():
    rid = "req-leak"
    ns = _advance_ns(rid)
    rejected = _run_advance(ns, RuntimeError("Memory limit exceeded"))
    assert len(rejected) == 1
    assert rejected[0].finish_reason == "error"
    assert rid not in ns._boundary_cache_snapshots
    assert rid not in ns._boundary_prompt_end_tcs


def test_prefill_memory_exceeded_discards_boundary_snapshots():
    rid = "req-cap"
    ns = _advance_ns(rid)
    rejected = _run_advance(ns, PrefillMemoryExceededError("prefill peak over ceiling"))
    assert len(rejected) == 1
    assert rejected[0].error_code == "prefill_memory_exceeded"
    assert rid not in ns._boundary_cache_snapshots
    assert rid not in ns._boundary_prompt_end_tcs


class _Blob:
    """Non-sliceable stand-in cache layer (type name not in the set)."""


def _snapshot_ns(store=None):
    return SimpleNamespace(
        block_aware_cache=MagicMock(),
        config=SimpleNamespace(paged_cache_block_size=64),
        _cache_list_needs_boundary_snapshot=lambda cache: True,
        _boundary_snapshot_store=store,
        _extract_cache_states=MagicMock(return_value=([], None)),
        _boundary_cache_snapshots={},
        _boundary_prompt_end_tcs={},
        _boundary_snapshot_required=None,
    )


def test_in_memory_boundary_snapshots_bounded():
    ns = _snapshot_ns()
    for tc in range(64, 64 * 12, 64):
        Scheduler._on_prefill_boundary_snapshot(ns, "rid", [_Blob()], tc)
    entries = ns._boundary_cache_snapshots["rid"]
    cap = sched_boundary._MAX_IN_MEMORY_BOUNDARY_SNAPSHOTS
    assert len(entries) <= cap
    newest = max(entries)
    assert newest == 64 * 11
    assert entries[newest] is not None


def test_prompt_end_snapshots_survive_eviction():
    ns = _snapshot_ns()
    Scheduler._on_prefill_boundary_snapshot(ns, "rid", [_Blob()], 64, prompt_end=True)
    for tc in range(128, 64 * 12, 64):
        Scheduler._on_prefill_boundary_snapshot(ns, "rid", [_Blob()], tc)
    entries = ns._boundary_cache_snapshots["rid"]
    assert 64 in entries, "prompt-end snapshot must not be evicted"


def test_ssd_store_path_keeps_marker_only():
    store = MagicMock()
    store.save.return_value = True
    ns = _snapshot_ns(store=store)
    for tc in range(64, 64 * 40, 64):
        Scheduler._on_prefill_boundary_snapshot(ns, "rid", [_Blob()], tc)
    entries = ns._boundary_cache_snapshots["rid"]
    assert len(entries) == 39
    assert all(v is None for v in entries.values())
