# SPDX-License-Identifier: Apache-2.0
"""
Scheduler for FusionMLX continuous batching.

This module provides a Scheduler class that manages request scheduling
using mlx-lm's BatchGenerator for efficient continuous batching.

The scheduler follows vLLM's design with:
- Waiting queue for pending requests
- Running set for active requests
- Continuous batching via BatchGenerator
"""

import logging

logger = logging.getLogger(__name__)
from collections import deque
from typing import Any

from ..prefill_progress import get_prefill_tracker
from ..request import Request, RequestStatus

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .helpers import (
    _safe_sync_stream,
)
from .monkeypatches import _unregister_uid_row


def _trim_prompt_cache_for_generation(self, cache_list: list[Any]) -> bool:
    """Trim each cache layer by one token for exact-hit generation kickoff."""
    if not cache_list:
        return False

    for cache_obj in cache_list:
        if not self._trim_cache_tree_by_one(cache_obj):
            return False
    return True


def _trim_cache_tree_by_one(self, cache_obj: Any) -> bool:
    """Trim one token from cache object (recursively for CacheList)."""
    sub_caches = getattr(cache_obj, "caches", None)
    if isinstance(sub_caches, (list, tuple)):
        return all(self._trim_cache_tree_by_one(sub_cache) for sub_cache in sub_caches)

    trim_fn = getattr(cache_obj, "trim", None)
    if not callable(trim_fn):
        return False

    try:
        trimmed = trim_fn(1)
        if trimmed is None:
            return True
        return int(trimmed) >= 1
    except Exception:
        return False


def _remove_uid_from_active_batch(self, uid: int) -> None:
    """Remove UID from BatchGenerator safely.

    vlm_mtp uses negative uids that BatchGenerator never sees; the
    per-uid generator state is owned by ``_vlm_mtp_active`` and gets
    dropped when ``_step_vlm_mtp`` marks the entry finished.
    """
    if uid < 0:
        return
    if self.batch_generator is None:
        return

    self.batch_generator.remove([uid])


def _check_pending_aborts_for_uids(self, uids: list[int]) -> list[int]:
    """Return UIDs that have pending aborts.

    Called during prefill to detect aborted
    requests between chunks. GIL guarantees thread-safe reads of
    _pending_abort_ids from the executor thread.
    """
    if not self._pending_abort_ids:
        return []
    aborted = []
    for uid in uids:
        request_id = self.uid_to_request_id.get(uid)
        if request_id and request_id in self._pending_abort_ids:
            aborted.append(uid)
    return aborted


def abort_request(self, request_id: str) -> bool:
    """Enqueue a request for deferred abort.

    The actual abort is processed at the start of the next step() call,
    ensuring thread safety with the hybrid executor pattern. CPython GIL
    guarantees set.add() is atomic.

    Returns False if the request ID is unknown (never admitted or already
    finished) so the /v1/requests/{id}/cancel route can 404. Returns True
    for known requests, including ones already in _pending_abort_ids
    (idempotent double-cancel does not 404 the second caller).
    """
    if request_id not in self.requests and request_id not in self.finished_req_ids:
        logger.debug(f"abort_request: unknown request {request_id}")
        return False
    self._pending_abort_ids.add(request_id)
    logger.debug(f"Enqueued deferred abort for request {request_id}")
    return True


def _process_pending_aborts(self) -> None:
    """Drain and process pending abort requests.

    Called from step() to ensure aborts are processed in the same
    execution context as generation (thread-safe).
    """
    while self._pending_abort_ids:
        request_id = self._pending_abort_ids.pop()
        self._do_abort_request(request_id)


def queue_kv_drop(self, request_id: str, start_token: int, end_token: int) -> None:
    """Queue an agent-driven KV segment drop (M9, arXiv 2610.28577).

    Deferred like aborts: the caller (API/executor thread) only appends
    to the pending dict — GIL-atomic — and the drop is applied inside
    the step() context on the engine thread, the same execution context
    that mutates the cache. Re-checked at apply time; unknown/gone
    requests are skipped.
    """
    segs = self._pending_kv_drops.setdefault(request_id, [])
    segs.append((int(start_token), int(end_token)))
    logger.debug(
        "queue_kv_drop: request=%s [%d,%d) queued (%d pending)",
        request_id,
        start_token,
        end_token,
        len(segs),
    )


def _process_pending_kv_drops(self) -> None:
    """Drain pending KV drops inside the step() context (thread-safe)."""
    while self._pending_kv_drops:
        request_id, segs = next(iter(self._pending_kv_drops.items()))
        del self._pending_kv_drops[request_id]
        bac = getattr(self, "block_aware_cache", None)
        if bac is None or request_id not in self.requests:
            logger.debug(
                "kv_drop skipped: request %s gone or no cache manager",
                request_id,
            )
            continue
        for start_token, end_token in segs:
            try:
                detached = bac.drop_request_segments(request_id, start_token, end_token)
                logger.info(
                    "kv_drop applied: request=%s [%d,%d) detached=%d",
                    request_id,
                    start_token,
                    end_token,
                    detached,
                )
            except Exception as exc:
                # Drop is an optimization — never fail the request.
                logger.warning(
                    "kv_drop failed for %s [%d,%d): %s",
                    request_id,
                    start_token,
                    end_token,
                    exc,
                )


def _do_abort_request(self, request_id: str, pause: bool = False) -> bool:
    """
    Actually abort a request. Must be called from the step() context.

    Args:
        request_id: The request ID to abort
        pause: #2111 pause-resume teardown. Shares the batch/block/spec
            cleanup but keeps the request registered and unfinished
            (status PREEMPTED) so _resume_paused_requests can re-admit
            it; the client stream stalls instead of erroring.

    Returns:
        True if request was found and aborted, False otherwise
    """
    request = self.requests.get(request_id)
    if request is None:
        return False

    # #1915 RFC-012 stage 1a: cancelled requests keep their known lower
    # bound in the usage audit (tokens generated so far, provenance=partial)
    # — never a silent zero. Single chokepoint for every cancel surface
    # (client disconnect, timeout, engine abort). Best-effort, before any
    # state is torn down.
    try:
        from ..usage_audit import audit_cancelled_request
        from .sched_response import _model_label

        audit_cancelled_request(
            request,
            _model_label(
                str(getattr(getattr(self, "config", None), "model_name", "") or "")
            ),
            request_id,
        )
    except Exception:
        logger.debug("cancelled-request usage audit failed", exc_info=True)

    # Remove from waiting queue
    if request.status == RequestStatus.WAITING:
        try:
            self.waiting.remove(request)
        except ValueError:
            pass

    # Remove from chunked-prefill queue (if mid-prefill)
    prefill_state = self._prefill_states.pop(request_id, None)
    if prefill_state is not None:
        self.prefilling = deque(
            r for r in self.prefilling if r.request_id != request_id
        )

    # Remove from running (BatchGenerator)
    if request.request_id in self.request_id_to_uid:
        uid = self.request_id_to_uid[request.request_id]
        # Synchronize in-flight GPU work before modifying batch state.
        # batch_generator.remove() triggers lazy KV cache array slicing
        # that replaces references to arrays still used by in-flight
        # Metal command buffers.  Without this barrier the Metal driver
        # can hit 'completeMemory() prepare count underflow'.
        _safe_sync_stream(self._stream)
        self._remove_uid_from_active_batch(uid)
        # vlm_mtp uses negative uids that BatchGenerator never sees; the
        # per-uid drafter generator + prompt_cache live in _vlm_mtp_active
        # and are only dropped by _step_vlm_mtp on NORMAL finish. On abort
        # that path never runs, so release the serialized drafter here to
        # avoid leaking the generator and its cache.
        if uid < 0 and uid in self._vlm_mtp_active:
            state = self._vlm_mtp_active.pop(uid)
            gen = getattr(state, "generator", None)
            close_fn = getattr(gen, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.debug("vlm_mtp generator close failed for uid %d", uid)
            logger.info("Released vlm_mtp drafter for aborted uid %d", uid)
        if hasattr(self.model, "unregister_rope_delta"):
            self.model.unregister_rope_delta(uid)
        _unregister_uid_row(self.model, uid)
        del self.uid_to_request_id[uid]
        del self.request_id_to_uid[request.request_id]

    if request_id in self.running:
        del self.running[request_id]

    # R-3 (#811 audit 0906): if this is the active specprefill request, clear
    # the admission gate + RoPE patches. _cleanup_specprefill otherwise only
    # runs on the normal-finish path; an aborted specprefill request would
    # leave _specprefill_active_request_id set and block all non-specprefill
    # admission forever (queue deadlock).
    if getattr(self, "_specprefill_active_request_id", None) == request_id:
        self._cleanup_specprefill(request_id)

    # Release blocks for eviction (same as _cleanup_finished)
    if self.paged_cache_manager is not None:
        block_table = self.paged_cache_manager.get_block_table(request_id)
        if block_table is None and hasattr(request, "block_table"):
            block_table = request.block_table
        if block_table:
            release_table = getattr(
                self.paged_cache_manager, "release_table_for_eviction", None
            )
            if callable(release_table):
                released = release_table(block_table)
            else:
                released = self.paged_cache_manager.release_for_eviction(
                    block_table.block_ids
                )
            if released > 0:
                logger.debug(
                    f"Released {released} blocks for eviction on abort "
                    f"(request {request_id})"
                )

    # Clear request entry from block_aware_cache.
    # #1007: release_for_eviction above already decremented block refs to
    # 0; clear_request_entry would call delete_block_table -> free_block
    # and decrement again (double-free). Exclusive blocks go to ref -1;
    # shared blocks (ref=2) hit 0 and get recycled while another live
    # request still reads them -> corrupt KV. Use the no-free variant
    # (detach request table only, blocks stay in the hash index for
    # prefix reuse), matching the store_cache worker idiom.
    if self.block_aware_cache is not None:
        self.block_aware_cache.clear_request_entry_no_free(request_id)

    # Clean up streaming detokenizer to prevent state contamination
    if not pause:
        self._cleanup_detokenizer(request_id)

        # Clean up protocol-specific output parser session
        self._cleanup_output_parser_session(request_id)

    # Clean up VLM adapter state to prevent contamination
    if hasattr(self.model, "clear_vlm_position_state"):
        self.model.clear_vlm_position_state()
    if hasattr(self.model, "clear_pending_embeddings"):
        self.model.clear_pending_embeddings()

    # Drop any boundary snapshot for this request.
    self._boundary_cache_snapshots.pop(request_id, None)
    if self._boundary_snapshot_store is not None:
        self._boundary_snapshot_store.cleanup_request(request_id)

    from .sched_batch import _dflash_release_request

    _dflash_release_request(self, request_id, tokens=None)

    # F3 (#0910 audit): close DSpark spec-decode session to prevent
    # generator leak. The session holds a DSpark generator iterator with
    # target+draft model state; without cleanup it leaks on abort.
    # #1038: warn (not silently skip) when a present state object lacks
    # cleanup_request — that indicates a drifted state class and a likely
    # generator/draft-KV leak.
    for attr in ("_dspark_spec_state", "_inkling2_dspark_state"):
        dspark_state = getattr(self, attr, None)
        if dspark_state is not None:
            if hasattr(dspark_state, "cleanup_request"):
                dspark_state.cleanup_request(request_id)
            else:
                logger.warning(
                    "%s present but lacks cleanup_request for "
                    "aborted %s — draft state may leak",
                    attr,
                    request_id,
                )
    dflash_state = getattr(self, "_dflash_spec_state", None)
    if dflash_state is not None and hasattr(dflash_state, "cleanup_request"):
        dflash_state.cleanup_request(request_id)
    elif dflash_state is not None:
        logger.warning(
            "dflash spec state present but lacks cleanup_request for "
            "aborted %s — draft state may leak",
            request_id,
        )
    dflash2_state = getattr(self, "_dflash2_spec_state", None)
    if dflash2_state is not None and hasattr(dflash2_state, "cleanup_request"):
        dflash2_state.cleanup_request(request_id)
    elif dflash2_state is not None:
        logger.warning(
            "dflash2 spec state present but lacks cleanup_request for "
            "aborted %s — draft state may leak",
            request_id,
        )
    ngram_state = getattr(self, "_ngram_spec_state", None)
    if ngram_state is not None and hasattr(ngram_state, "cleanup_request"):
        ngram_state.cleanup_request(request_id)
    elif ngram_state is not None:
        logger.warning(
            "ngram spec state present but lacks cleanup_request for "
            "aborted %s — draft state may leak",
            request_id,
        )

    # #1054: reset eagle3 spec decode state (draft_model._draft_cache +
    # _prefill_hidden) when the aborted request was the active spec
    # request. The normal finish path resets in _cleanup_finished, but
    # only when _last_request_id == request_id — an aborted request that
    # WAS the spec request, or one aborted mid spec_verify (verify
    # forward already wrote K draft KV tokens that trim never ran on),
    # would leave K stale draft KV tokens in the prompt_cache until the
    # next request overwrote them. Mirror the finish-path condition.
    spec_state = getattr(self, "_spec_decode_state", None)
    if spec_state is not None:
        if getattr(spec_state, "_last_request_id", None) == request_id:
            spec_state.reset()

    # Remove from prefill progress tracker.
    get_prefill_tracker().remove(request_id)

    # Mark as aborted — unless this is a #2111 pause teardown: keep the
    # request registered, unfinished (PREEMPTED) and streamable, so
    # _resume_paused_requests can re-admit it with the prompt extended
    # by its already-delivered output tokens.
    if pause:
        request.status = RequestStatus.PREEMPTED
        logger.info(
            "pause teardown complete for %s (kept registered for resume)",
            request_id,
        )
        return True
    request.set_finished(RequestStatus.FINISHED_ABORTED)
    self.finished_req_ids.add(request_id)

    # Remove from requests dict and clear cache references to release
    # MLX arrays promptly (mirrors _cleanup_finished behavior).
    # _cleanup_request (engine_core) no longer calls remove_finished_request,
    # so this is the single cleanup point for aborted requests.
    req_to_remove = self.requests.pop(request_id, None)
    if req_to_remove is not None:
        # Disconnect KV two-end sync — persist end: snapshot the live KV
        # tail to disk BEFORE nulling the cache refs so a resumed request
        # can re-seed instead of re-prefilling. Best-effort; a write
        # failure is logged inside the helper and never blocks abort.
        # Mid-prefill aborts have request.prompt_cache None (the KV lives
        # in the in-flight _PrefillState.cache) — fall back to that so the
        # most expensive case (82k-token prompt, minutes of prefill work)
        # is exactly the one that gets persisted.
        try:
            from ..service.kv_resume import persist_request_kv

            decode_phase = int(req_to_remove.num_output_tokens or 0) > 0
            if self._closing:
                # #1429: teardown is waiting on THIS step thread. A 71k-token
                # save_prompt_cache took ~11s inline here and turned an engine
                # eviction into a 60s teardown timeout + process-wide
                # fatal_exit. A resumable checkpoint is worthless for an
                # engine that is being unloaded — skip it.
                logger.info(
                    "KV persist skipped for %s: scheduler closing/teardown",
                    request_id,
                )
            elif decode_phase:
                logger.debug(
                    "KV persist skipped for %s: decode-phase abort "
                    "(%d output tokens); prefill checkpoint kept",
                    request_id,
                    int(req_to_remove.num_output_tokens or 0),
                )
            live_cache = req_to_remove.prompt_cache
            live_tokens = int(req_to_remove.num_computed_tokens or 0)
            if prefill_state is not None and getattr(prefill_state, "cache", None):
                # Absolute token offset: tokens_processed is relative to the
                # prefill start; the seed offset comes from base_size (cache
                # offsets) or request.cached_tokens (set by the kv_resume
                # re-seed), whichever is larger. Persisting only
                # tokens_processed or a stale num_computed_tokens would
                # REGRESS a re-seeded request's checkpoint (40k -> 1.5k
                # observed) or silently skip the write (offset 0), and
                # break retry convergence.
                seed = max(
                    int(getattr(prefill_state, "base_size", 0) or 0),
                    int(req_to_remove.cached_tokens or 0),
                )
                state_tokens = seed + int(
                    getattr(prefill_state, "tokens_processed", 0) or 0
                )
                if not live_cache or state_tokens > live_tokens:
                    live_cache = prefill_state.cache
                    live_tokens = state_tokens
            if live_cache and not decode_phase and not self._closing:
                persist_request_kv(
                    request_id,
                    live_cache,
                    live_tokens,
                    model_name=getattr(
                        getattr(self, "config", None), "model_name", None
                    ),
                    prompt_token_ids=list(req_to_remove.prompt_token_ids or []),
                )
        except Exception as persist_exc:
            logger.debug(
                "KV persist on abort failed for %s: %s", request_id, persist_exc
            )
        req_to_remove._extracted_cache = None
        req_to_remove.prompt_cache = None

    logger.debug(f"Aborted request {request_id}")
    return True


def _cleanup_prefill_abort_request(
    self, request: Request, temp_uid: int | None = None
) -> None:
    request_id = request.request_id
    request.set_finished(RequestStatus.FINISHED_ABORTED)
    self.requests.pop(request_id, None)
    self.request_id_to_uid.pop(request_id, None)
    if temp_uid is not None:
        self.uid_to_request_id.pop(temp_uid, None)
    self._pending_abort_ids.discard(request_id)
    # RFC-012 stage 1a (#1915): mid-prefill aborts also leave usage
    # evidence (prompt tokens + any computed prefix), never a silent zero.
    try:
        from ..usage_audit import audit_cancelled_request

        model_name = getattr(getattr(self, "config", None), "model_name", None)
        if model_name:
            audit_cancelled_request(request, model_name)
    except Exception:
        logger.debug("prefill-abort usage audit skipped", exc_info=True)
    logger.info(
        "Cleaned up prefill-abort request %s (temp_uid=%s)",
        request_id,
        temp_uid,
    )
