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

import concurrent.futures
import logging
import os
import time

logger = logging.getLogger(__name__)
from typing import Any

from ..cache.validate import log_reject_restored_cache, validate_restored_cache
from ..prefill_progress import get_prefill_tracker
from ..request import Request, RequestOutput, RequestStatus
from ..speculative.vlm_mtp import VLMMTPDrafter
from .config import SchedulingPolicy
from .helpers import _tenant_cache_kwargs_for
from .types import _CacheFreshnessWait, _InflightStoreInfo

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.


def _model_has_stateful_non_sliceable_cache(self) -> bool:
    # #1532: the layer-type mix is fixed after model load; probe once and
    # cache the verdict on the scheduler instance.
    cached = getattr(self, "_stateful_non_sliceable_model", None)
    if cached is not None:
        return cached
    flag = False
    make_cache = getattr(self.model, "make_cache", None)
    if callable(make_cache):
        try:
            cache_list = list(make_cache())
            flag = any(
                self._cache_tree_has_stateful_non_sliceable(c) for c in cache_list
            )
        except Exception as exc:
            logger.debug("stateful-cache probe failed: %s", exc)
            flag = False
    self._stateful_non_sliceable_model = flag
    return flag


def _discard_fetched_prefix(self, request: Request, block_table) -> None:
    paged = getattr(self, "paged_cache_manager", None)
    cache_paged = getattr(self.block_aware_cache, "paged_cache", None)
    release = getattr(cache_paged, "release_table_for_eviction", None)
    if callable(release) and block_table is not None:
        release(block_table)
        cache_paged.detach_request_table(request.request_id)
    elif paged is not None and block_table is not None:
        paged.release_table_for_eviction(block_table)
        paged.detach_request_table(request.request_id)
    detach = getattr(self.block_aware_cache, "clear_request_entry_no_free", None)
    if callable(detach):
        detach(request.request_id)
    block_table.block_ids.clear()
    if hasattr(block_table, "block_hashes"):
        block_table.block_hashes.clear()
    if hasattr(block_table, "block_epochs"):
        block_table.block_epochs.clear()
    block_table.num_tokens = 0


def _drop_terminal_partial_for_stateful(self, block_table, prompt_token_ids):
    # #1532: an exact hit that ends in a terminal partial block leaves a
    # stateful (non-sliceable) cache nothing to trim from N to N-1, and the
    # exact-hit fallback would then discard the entire match — worse than
    # the pre-#1532 behavior of matching full blocks only. Drop the partial
    # block before reconstruct so the reconstructed state stops at the last
    # full boundary and the tail (>= 1 token) prefills normally. Sliceable
    # models keep the partial: _trim_prompt_cache_for_generation handles
    # the N -> N-1 kickoff.
    paged = getattr(self, "paged_cache_manager", None)
    probe = getattr(self, "_model_has_stateful_non_sliceable_cache", None)
    if (
        paged is None
        or not block_table.block_ids
        or block_table.num_tokens != len(prompt_token_ids)
        or probe is None
        or not probe()
    ):
        return block_table
    last_block = paged.allocated_blocks.get(block_table.block_ids[-1])
    if (
        last_block is None
        or not (0 < last_block.token_count < paged.block_size)
        or block_table.num_tokens - last_block.token_count <= 0
    ):
        return block_table
    if not paged.is_current_table(block_table):
        logger.warning(
            "Skipped terminal partial drop for %s: stale block table",
            block_table.request_id,
        )
        return block_table
    last_index = len(block_table.block_ids) - 1
    if not paged.validate_table_block_claim(block_table, last_index, last_block):
        logger.warning(
            "Skipped terminal partial drop for %s: stale block claim",
            block_table.request_id,
        )
        return block_table
    paged.release_table_blocks_for_eviction(block_table, last_index)
    if hasattr(block_table, "block_hashes") and block_table.block_hashes:
        block_table.block_hashes.pop()
    if hasattr(block_table, "block_epochs") and block_table.block_epochs:
        block_table.block_epochs.pop()
    block_table.block_ids.pop()
    block_table.num_tokens -= last_block.token_count
    logger.debug(
        "Dropped terminal partial block for %s: stateful cache, %d tokens "
        "kept, %d-token tail re-prefills",
        block_table.request_id,
        block_table.num_tokens,
        last_block.token_count,
    )
    return block_table


def _settle_tagged_prefix(self, request: Request, tagged_candidate: int = 0) -> None:
    prefix_id = getattr(request, "prefix_id", None)
    cache = self.block_aware_cache
    request.cached_prefix_tokens = min(
        tagged_candidate, getattr(request, "cached_tokens", 0)
    )
    # EvolvingInfra P0 loss ledger: stamp admission once and account the
    # recovery this request actually needed. Observation only.
    now = time.monotonic()
    if getattr(request, "admitted_at", None) is None:
        request.admitted_at = now
    recovery_t0 = getattr(request, "_cache_recovery_started_at", None)
    if recovery_t0 is not None:
        request.cache_recovery_ms = (now - recovery_t0) * 1000.0
    if not getattr(request, "cache_recovery_source", ""):
        if getattr(request, "_cow_donated", False):
            request.cache_recovery_source = "cow_donate"
        else:
            request.cache_recovery_source = getattr(request, "cache_source", "") or (
                "prefix_cache" if request.cached_prefix_tokens > 0 else "recompute"
            )
    request.tokens_recomputed = max(
        0,
        int(getattr(request, "num_prompt_tokens", 0))
        - int(request.cached_prefix_tokens),
    )
    if not prefix_id or cache is None:
        request.cached_prefix_tokens = 0
        return
    if request.cached_prefix_tokens > 0:
        cache.tagged_hits = getattr(cache, "tagged_hits", 0) + 1
        cache.tagged_tokens_saved = (
            getattr(cache, "tagged_tokens_saved", 0) + request.cached_prefix_tokens
        )
    else:
        cache.tagged_misses = getattr(cache, "tagged_misses", 0) + 1
    logger.info(
        "prefix cache tagged result: request=%s prefix_id=%s tokens=%d "
        "queue_ms=%.1f recovery=%s/%.1fms recomputed=%d",
        request.request_id,
        prefix_id,
        request.cached_prefix_tokens,
        (now - getattr(request, "arrival_time", now)) * 1000.0,
        getattr(request, "cache_recovery_source", ""),
        getattr(request, "cache_recovery_ms", 0.0),
        getattr(request, "tokens_recomputed", 0),
    )


def _try_cow_donate(self, request: Request) -> bool:
    """CoW concurrent-donation fast path. If a live donor request shares this
    request's prefix chain-hash and its GPU slabs are still resident, adopt
    them (refcount-shared) into fresh CoWPagedRequestCache handles and skip
    the SSD fetch+reconstruct path. Returns True on donation, False otherwise
    (no binder / no live donor). No-op when CoW two-level KV is OFF.
    """
    pool = getattr(self.model, "_fusion_paged_pool", None)
    binder = getattr(self.model, "_fusion_paged_binder", None)
    if pool is None or binder is None:
        return False
    bs = pool.block_size
    bac_name = getattr(self.block_aware_cache, "model_name", None)
    _cow_t0 = time.monotonic()
    try:
        from ..custom_kernels.fusion_paged_kv import try_donate_prefix

        result = try_donate_prefix(
            self.model,
            request.request_id,
            request.prompt_token_ids,
            bs,
            model_name=bac_name,
            extra_keys=request.vlm_extra_keys_for_cache,
        )
    except Exception as exc:
        logger.debug("CoW try_donate_prefix failed for %s: %s", request.request_id, exc)
        return False
    if result is None:
        return False
    handles, n_donated = result
    request._cow_donated = True
    request.cache_recovery_ms = (time.monotonic() - _cow_t0) * 1000.0
    request.prompt_cache = handles
    if handles:
        request._fusion_pool_id = getattr(handles[0], "request_id", None)
        request._fusion_pool_generation = getattr(
            handles[0], "_registry_generation", None
        )
    request.cached_tokens = n_donated
    request.block_table = None
    request.shared_prefix_blocks = (n_donated // bs) if bs else 0
    request.remaining_tokens = request.prompt_token_ids[n_donated:]
    tagged_candidate = 0
    if getattr(request, "prefix_id", None):
        matcher = getattr(self.block_aware_cache, "match_named_prefix", None)
        if callable(matcher):
            tagged_candidate = matcher(
                request.prefix_id,
                request.prompt_token_ids,
                extra_keys=request.vlm_extra_keys_for_cache,
                extra_key_token_start=getattr(
                    request, "vlm_extra_key_token_start_for_cache", None
                ),
                extra_key_ranges=getattr(
                    request, "vlm_extra_key_ranges_for_cache", None
                ),
            )
        tagged_candidate = min(tagged_candidate, n_donated)
    _settle_tagged_prefix(self, request, tagged_candidate)
    logger.info(
        "CoW donate hit for %s: %d tokens donated (GPU slabs, skipped SSD)",
        request.request_id,
        n_donated,
    )
    return True


def add_request(self, request: Request) -> None:
    """
    Add a new request to the scheduler.

    Raises SchedulerQueueFullError when the waiting queue is at or above
    the configured cap (max(max_num_seqs * 4, 32)). Server layer maps
    this to HTTP 503 + Retry-After.

    Args:
        request: The request to add
    """
    if request.request_id in self.requests:
        raise ValueError(f"Request {request.request_id} already exists")

    # #2101 Gap 2: steer-in-place epoch cancellation. A new request with
    # session_id + epoch_id aborts same-session in-flight requests holding
    # a strictly lower epoch, before admission. The aborted request leaves
    # the active set via the standard abort path, so it can never emit a
    # late payload to the caller.
    req_session = getattr(request, "session_id", None)
    req_epoch = getattr(request, "epoch_id", None)
    if req_session is not None and req_epoch is not None:
        for other_id, other in list(self.requests.items()):
            if other_id == request.request_id:
                continue
            if getattr(other, "session_id", None) != req_session:
                continue
            if other.status > RequestStatus.PREEMPTED:
                continue
            if (getattr(other, "epoch_id", None) or 0) < req_epoch:
                logger.info(
                    "epoch cancel: %s (epoch %s) aborts %s (epoch %s) session=%s",
                    request.request_id,
                    req_epoch,
                    other_id,
                    getattr(other, "epoch_id", None),
                    req_session,
                )
                self._do_abort_request(other_id)

    # Cap in-flight work so client-side polling can't accumulate unbounded
    # requests and the scheduler can apply backpressure via 503. Count
    # waiting + prefilling + running, not just waiting: a flood of prefills
    # already admitted to the active set still consumes KV memory, so capping
    # only `waiting` would let total in-flight grow unbounded while the
    # waiting queue stays small (P3-2 memory-flood backpressure gap).
    # D2.3/G7: max_inflight is now the configurable max_waiting field
    # (defaults to max(max_num_seqs*4, 32) — same formula as before, but
    # operator-tunable instead of hardcoded).
    max_inflight = self.config.max_waiting
    # `prefilling` is lazily initialized (sched_trim), not set in __init__,
    # so getattr with an empty-deque default keeps add_request safe on a fresh
    # scheduler that has never run a step.
    inflight = (
        len(self.waiting) + len(getattr(self, "prefilling", ())) + len(self.running)
    )
    if inflight >= max_inflight:
        from ..exceptions import SchedulerQueueFullError

        raise SchedulerQueueFullError(
            current_depth=inflight,
            max_depth=max_inflight,
        )

    # Tokenize if needed
    if request.prompt_token_ids is None:
        if isinstance(request.prompt, str):
            request.prompt_token_ids = self.tokenizer.encode(request.prompt)
        else:
            request.prompt_token_ids = list(request.prompt)
        request.num_prompt_tokens = len(request.prompt_token_ids)

    prefix_id = getattr(request, "prefix_id", None)
    prefix_tokens = getattr(request, "prefix_tokens", None)
    # prefix_tokens is optional: absent means whole-table pin semantics.
    if prefix_tokens is not None and (
        prefix_tokens <= 0 or prefix_tokens > len(request.prompt_token_ids)
    ):
        raise ValueError(
            "prefix_tokens must be positive and no greater than the tokenized prompt"
        )
    tagged_candidate = 0
    request.cached_prefix_tokens = 0
    tagged_settled = False

    # Abort re-seed hook: fetch_cache would miss here, but a PRIOR request
    # with the same prompt may have persisted its live KV to disk when it
    # was aborted (kv_resume disconnect-persist). A client retry arrives
    # with a NEW request_id so request_id-keyed lookup can't match; match
    # by prompt content instead. Seeds request.prompt_cache so the branch
    # below treats it like an externally-seeded resume.
    if request.prompt_cache is None and request.prompt_token_ids:
        _reseed_t0 = time.monotonic()
        try:
            from ..service.kv_resume import find_resumable_kv_for_prompt

            loaded = find_resumable_kv_for_prompt(
                list(request.prompt_token_ids),
                model_name=getattr(getattr(self, "config", None), "model_name", None),
            )
        except Exception as exc:
            logger.debug("kv_resume re-seed lookup failed: %s", exc)
            loaded = None
        if loaded is not None:
            request.prompt_cache = list(loaded.cache)
            request.cached_tokens = int(loaded.token_offset)
            # #1299: mark the hook seed so the scheduler still runs prefix
            # prep; the paged block table upgrades the seed when it covers
            # more tokens than this checkpoint.
            request.kv_resume_seeded = True
            # RFC-012 stage 1a (#1915): per-request cache provenance.
            request.cache_source = "kv_resume_disk"
            request.cache_recovery_ms = (
                getattr(request, "cache_recovery_ms", 0.0)
                + (time.monotonic() - _reseed_t0) * 1000.0
            )
            if request.remaining_tokens is None:
                request.remaining_tokens = request.prompt_token_ids[
                    request.cached_tokens :
                ]

    if request.prompt_cache is not None and request.cached_tokens > 0:
        model = getattr(self, "model", None)
        if hasattr(type(model), "_fusion_checkpoint_cache"):
            try:
                request.prompt_cache = model._fusion_checkpoint_cache(
                    request.prompt_cache,
                    to_disk=False,
                    expected_tokens=request.cached_tokens,
                )
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                logger.warning("Ignoring incompatible resume checkpoint: %s", exc)
                request.prompt_cache = None
                request.cached_tokens = 0
                request.remaining_tokens = None
                request.kv_resume_seeded = False
                request.cache_source = ""

    # #1862 serve wiring: content-addressed warm start. After a mid-prompt
    # edit the chained paged hashes miss every later block; the content
    # index still matches them and the adapter assembles a full-prefix cache
    # (prefix blocks remapped, edited middle prefilled synchronously, suffix
    # blocks remapped and spliced in). The request then flows exactly like a
    # kv_resume seed — no scheduler state machine changes. VLM requests are
    # excluded (content hash has no image keys).
    if (
        request.prompt_cache is None
        and request.prompt_token_ids
        and getattr(request, "vlm_extra_keys_for_cache", None) is None
        and self.block_aware_cache is not None
    ):
        # getattr + tuple check: test fakes and partial mocks may not
        # implement content_warm_start; absence must be a clean no-op.
        _warm_fn = getattr(self.block_aware_cache, "content_warm_start", None)
        _warm = (
            _warm_fn(
                request.prompt_token_ids,
                cache_namespace=getattr(request, "cache_namespace", "default"),
            )
            if callable(_warm_fn)
            else None
        )
        if isinstance(_warm, tuple) and len(_warm) == 2:
            _warm_cache, _warm_tokens = _warm
            request.prompt_cache = _warm_cache
            request.cached_tokens = _warm_tokens
            request.remaining_tokens = request.prompt_token_ids[_warm_tokens:]
            # RFC-012 stage 1a (#1915): per-request cache provenance.
            request.cache_source = "content_warm_start"
            # Reuse the #1299 seed protocol: prefix prep may still upgrade
            # the seed when the paged table covers more tokens.
            request.kv_resume_seeded = True
            logger.info(
                "Content warm start for %s: %d/%d tokens reused, %d remaining",
                request.request_id,
                _warm_tokens,
                request.num_prompt_tokens,
                len(request.remaining_tokens),
            )

    # Disconnect KV resume: the caller (kv_resume endpoint) already seeded
    # request.prompt_cache / cached_tokens from a disk checkpoint. Skip the
    # prefix-cache-prep branches so the externally-loaded KV survives into
    # _schedule_waiting instead of being overwritten by a fresh fetch_cache.
    if request.prompt_cache is not None and request.cached_tokens > 0:
        if request.remaining_tokens is None:
            request.remaining_tokens = request.prompt_token_ids[request.cached_tokens :]
        # RFC-012 stage 1a (#1915): seeded outside the disk hook (caller
        # supplied KV) — label only when no earlier mechanism claimed it.
        if not getattr(request, "cache_source", ""):
            request.cache_source = "kv_resume_external"
        logger.info(
            "Resume hit for %s: using seeded KV (%d cached tokens, %d remaining)",
            request.request_id,
            request.cached_tokens,
            len(request.remaining_tokens),
        )
    # Cache freshness: if a store_cache is in flight, defer the prefix
    # lookup to _schedule_waiting so add_request never races an in-flight
    # store_cache and reads stale KV. add_request runs on the same MLX
    # executor thread as step() (max_workers=1), so they cannot run
    # concurrently (RT-03). _should_defer registers a freshness wait for
    # relevant stores (above thresholds); either way prep is deferred to
    # _schedule_waiting.
    elif self._try_cow_donate(request):
        # CoW concurrent donation succeeded — request.prompt_cache /
        # cached_tokens / remaining_tokens set in the helper. SSD
        # fetch+reconstruct skipped. Falls through to enqueue below.
        tagged_settled = True
        logger.debug(
            "CoW donation path taken for %s (%d cached tokens)",
            request.request_id,
            request.cached_tokens,
        )
    elif self._has_unfinished_store_futures():
        self._should_defer_for_cache_freshness(request)
        request.remaining_tokens = request.prompt_token_ids
        tagged_settled = True
        logger.debug(
            "Deferring prefix-cache prep for %s to _schedule_waiting "
            "(in-flight store_cache present)",
            request.request_id,
        )
    elif self.block_aware_cache is not None:
        # Use paged cache
        block_table, remaining = self.block_aware_cache.fetch_cache(
            request.request_id,
            request.prompt_token_ids,
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            cache_namespace=getattr(request, "cache_namespace", "default"),
            **_tenant_cache_kwargs_for(
                self.block_aware_cache, getattr(request, "tenant_id", None)
            ),
        )
        if block_table and block_table.num_tokens > 0:
            # #1532: keep stateful exact hits from regressing (see helper).
            block_table = _drop_terminal_partial_for_stateful(
                self, block_table, request.prompt_token_ids
            )
        if block_table and block_table.num_tokens > 0:
            prefix_id = getattr(request, "prefix_id", None)
            tagged_candidate = 0
            if prefix_id:
                matcher = getattr(self.block_aware_cache, "match_named_prefix", None)
                tagged_candidate = (
                    matcher(
                        prefix_id,
                        request.prompt_token_ids,
                        extra_keys=request.vlm_extra_keys_for_cache,
                        extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
                        extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
                    )
                    if callable(matcher)
                    else 0
                )
            if _ssd_reconstruct_cap_exceeded(
                block_table.num_tokens, _SSD_RECONSTRUCT_MAX_TOKENS
            ):
                # Operator-configured cap (default 0 = unlimited). Only a
                # deployment that measured a slow reconstruct path sets this;
                # post-#1286 reconstruct is ~65x faster than re-prefill.
                logger.info(
                    "Skipping SSD prefix reuse for %s: %d tokens > cap %d",
                    request.request_id,
                    block_table.num_tokens,
                    _SSD_RECONSTRUCT_MAX_TOKENS,
                )
                _discard_fetched_prefix(self, request, block_table)
                request.remaining_tokens = request.prompt_token_ids
            else:
                bypass_hot_cache = self._bypass_hot_cache_under_pressure()
                if bypass_hot_cache:
                    logger.info(
                        "Skipping hot-cache preload for %s under memory pressure",
                        request.request_id,
                    )
                    _preload_fut = None
                else:
                    _preload_fut = self.block_aware_cache.preload_blocks_async(
                        block_table
                    )
                _preload_timed_out = False
                if _preload_fut is not None:
                    try:
                        _preload_fut.result(timeout=_SSD_PRELOAD_TIMEOUT_S)
                    except TimeoutError:
                        _preload_timed_out = True
                        logger.warning(
                            "SSD preload timed out after %.0fs for %s — "
                            "skipping prefix reuse for this request "
                            "(background preload continues; a retry can hit)",
                            _SSD_PRELOAD_TIMEOUT_S,
                            request.request_id,
                        )
                    except Exception as exc:
                        logger.warning(
                            "async SSD preload failed for %s: %s",
                            request.request_id,
                            exc,
                        )
                if _preload_timed_out:
                    _discard_fetched_prefix(self, request, block_table)
                    request.remaining_tokens = request.prompt_token_ids
                else:
                    _reconstruct_t0 = time.monotonic()
                    original_tokens = block_table.num_tokens
                    if bypass_hot_cache:
                        reconstructed = self.block_aware_cache.reconstruct_cache(
                            block_table,
                            promote_to_hot_cache=False,
                        )
                    else:
                        reconstructed = self.block_aware_cache.reconstruct_cache(
                            block_table
                        )
                    if reconstructed:
                        # Corrupted restores (racy walk-back truncation +
                        # CacheList last-block interplay) crash the next
                        # update_and_fetch with a broadcast shape error.
                        # Validate before accepting; on failure fall through
                        # to the reconstruction-failed path (full reprocess).
                        _recon_problems = validate_restored_cache(
                            reconstructed, block_table.num_tokens
                        )
                        if _recon_problems:
                            log_reject_restored_cache(
                                request.request_id, _recon_problems
                            )
                            reconstructed = None
                    if reconstructed:
                        request.prompt_cache = reconstructed
                        request.block_table = block_table
                        request.cached_tokens = block_table.num_tokens
                        request.cache_source = "paged_prefix"
                        request.cache_recovery_ms = (
                            getattr(request, "cache_recovery_ms", 0.0)
                            + (time.monotonic() - _reconstruct_t0) * 1000.0
                        )
                        request.shared_prefix_blocks = len(block_table.block_ids)
                        # Recalculate remaining_tokens in case block_table was truncated
                        request.remaining_tokens = request.prompt_token_ids[
                            block_table.num_tokens :
                        ]
                        # #1532: a tail snapshot may cover tokens beyond the
                        # block chain (up to prompt_len - 1). When it does,
                        # it supersedes the block reconstruction — release
                        # the shared block table and adopt the snapshot.
                        if (
                            request.cached_tokens < len(request.prompt_token_ids) - 1
                            and self._try_tail_snapshot_warm_start(request)
                            and self.block_aware_cache is not None
                        ):
                            self.block_aware_cache.clear_request_entry(
                                request.request_id
                            )
                            request.block_table = None
                        # For exact prefix hits we need cache state at (N-1) and the
                        # last prompt token as input to produce the first decode logit.
                        # Reusing cache state at N and feeding the last token again
                        # shifts the model state and can change greedy output.
                        if (
                            len(request.remaining_tokens) == 0
                            and request.cached_tokens > 0
                        ):
                            if self._cache_list_needs_boundary_snapshot(
                                request.prompt_cache
                            ):
                                # Stateful non-sliceable caches (Rotating/Arrays)
                                # cannot be safely converted from N to N-1 state
                                # without cache-type-specific logic.
                                if self.block_aware_cache is not None:
                                    self.block_aware_cache.clear_request_entry(
                                        request.request_id
                                    )
                                request.prompt_cache = None
                                request.block_table = None
                                request.cached_tokens = 0
                                request.shared_prefix_blocks = 0
                                request.remaining_tokens = request.prompt_token_ids
                                logger.debug(
                                    f"Request {request.request_id}: exact cache hit with "
                                    f"stateful cache type, falling back to full prefill "
                                    f"for deterministic kickoff"
                                )
                            elif self._trim_prompt_cache_for_generation(
                                request.prompt_cache
                            ):
                                request.cached_tokens = max(
                                    0, request.cached_tokens - 1
                                )
                                request.remaining_tokens = request.prompt_token_ids[-1:]
                                logger.debug(
                                    f"Request {request.request_id}: exact cache hit adjusted "
                                    f"to N-1 state for generation kickoff "
                                    f"(cached_tokens={request.cached_tokens}, "
                                    f"remaining={len(request.remaining_tokens)})"
                                )
                            else:
                                # Fallback to full recompute when cache layers cannot
                                # be safely trimmed by one token (e.g., non-trimmable
                                # recurrent state caches).
                                if self.block_aware_cache is not None:
                                    self.block_aware_cache.clear_request_entry(
                                        request.request_id
                                    )
                                request.prompt_cache = None
                                request.block_table = None
                                request.cached_tokens = 0
                                request.shared_prefix_blocks = 0
                                request.remaining_tokens = request.prompt_token_ids
                                logger.debug(
                                    f"Request {request.request_id}: exact cache hit could "
                                    f"not be trimmed safely, falling back to full prefill"
                                )
                        if block_table.num_tokens < original_tokens:
                            logger.debug(
                                f"Request {request.request_id}: partial cache hit, "
                                f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks "
                                f"(originally {original_tokens} tokens), "
                                f"{len(request.remaining_tokens)} tokens remaining"
                            )
                        else:
                            logger.debug(
                                f"Request {request.request_id}: paged cache hit, "
                                f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks, "
                                f"{len(request.remaining_tokens)} tokens remaining, cache reconstructed"
                            )
                    else:
                        # Reconstruction failed, treat as cache miss. Fall back
                        # to snapshot warm-start (mirrors the fetch-miss branch
                        # below): a failed block reconstruction must not discard
                        # a persisted tail/prefix snapshot that can still cover
                        # the prompt (issue #1543 follow-up).
                        if self.block_aware_cache is not None:
                            self.block_aware_cache.clear_request_entry(
                                request.request_id
                            )
                        request.block_table = None
                        request.cached_tokens = 0
                        request.shared_prefix_blocks = 0
                        if (
                            not self._try_tail_snapshot_warm_start(request)
                            and not self._try_prefix_snapshot_warm_start(request)
                            and not (
                                getattr(request, "kv_resume_seeded", False)
                                and request.prompt_cache is not None
                                and request.cached_tokens > 0
                            )
                        ):
                            request.remaining_tokens = request.prompt_token_ids
                        logger.debug(
                            f"Request {request.request_id}: paged cache reconstruction failed, "
                            "released shared blocks"
                        )
        else:
            request.remaining_tokens = request.prompt_token_ids
    else:
        # No paged SSD cache configured - process all tokens
        request.remaining_tokens = request.prompt_token_ids

    if not tagged_settled and not (
        request.prompt_cache is None
        or request.cached_tokens == 0
        or getattr(request, "kv_resume_seeded", False)
    ):
        # #1989 review: skip settlement when _schedule_waiting's prefix prep
        # will run for this request (same guard as sched_schedule.py) —
        # settling here AND in prep double-counted tagged_misses.
        _settle_tagged_prefix(self, request, tagged_candidate)

    # SpecPrefill scoring is deferred to _schedule_waiting (executor thread).
    # Scoring is a full draft-model forward pass (10-30s for 128k tokens)
    # and must not block the FastAPI event loop.

    # Add to tracking
    self.requests[request.request_id] = request
    # RT-10 (#0909 audit): record enqueue time for anti-starvation aging.
    request._admit_time = time.monotonic()
    # FUNC-P2-2 (#0907 audit, was #818): PRIORITY policy now does a
    # priority-ordered insertion into self.waiting instead of FIFO append,
    # so Request.priority (lower int = higher priority) actually orders
    # admission. FIFO within the same priority is preserved by appending
    # after the last equal-or-higher-priority request. The deque's many
    # appendleft re-enqueue sites (sched_schedule) put a request back at the
    # head for immediate re-check, which is compatible with priority order.
    # Note: anti-starvation rotation (sched_schedule) may briefly demote a
    # head request to the tail; this is acceptable for a local single-node
    # scheduler and keeps the queue from permanently starving low-priority
    # work under continuous high-priority load.
    if self.config.policy == SchedulingPolicy.PRIORITY:
        inserted = False
        for i, existing in enumerate(self.waiting):
            if request < existing:
                self.waiting.insert(i, request)
                inserted = True
                break
        if not inserted:
            self.waiting.append(request)
    else:
        self.waiting.append(request)

    logger.debug(
        f"Added request {request.request_id} with {request.num_prompt_tokens} prompt tokens"
    )

    # P1-5 (catch-up G6): queue depth changed — throttled batch.status.
    from .sched_response import _emit_batch_status

    _emit_batch_status(self)


def set_specprefill_draft_model(
    self, draft_model: Any, draft_model_name: str | None = None
) -> None:
    """Set the draft model for SpecPrefill scoring.

    Creates a separate BlockAwarePrefixCache for the draft model
    using the existing paged SSD cache infrastructure. The model_name
    in compute_block_hash() naturally isolates draft blocks from target.
    """
    self._specprefill_draft_model = draft_model
    self._draft_prefix_cache: Any | None = None

    if (
        self.paged_cache_manager is not None
        and self.paged_ssd_cache_manager is not None
    ):
        try:
            from ..cache.paged_cache import PagedCacheManager
            from ..cache.prefix_cache import BlockAwarePrefixCache

            name = draft_model_name or "specprefill-draft"
            draft_paged = PagedCacheManager(
                block_size=self.config.paged_cache_block_size,
                max_blocks=self.paged_cache_manager.max_blocks,
                model_name=name,
            )
            self._draft_prefix_cache = BlockAwarePrefixCache(
                model=draft_model,
                paged_cache_manager=draft_paged,
                paged_ssd_cache_manager=self.paged_ssd_cache_manager,
            )
            logger.info(
                f"SpecPrefill: draft model set with SSD cache (model_name={name})"
            )
        except Exception as e:
            logger.warning(f"SpecPrefill: draft SSD cache setup failed: {e}")
            logger.info("SpecPrefill: draft model set (no SSD cache)")
    else:
        logger.info("SpecPrefill: draft model set (no SSD cache)")


def set_vlm_mtp_drafter(
    self,
    drafter: VLMMTPDrafter | None,
    draft_block_size: int | None = None,
) -> None:
    """Attach a gemma4_assistant drafter for VLM MTP speculative decode.

    Called by ``VLMBatchedEngine.set_vlm_mtp_drafter`` once the assistant
    artifact is loaded. ``None`` clears the toggle.
    """
    self._vlm_mtp_drafter = drafter
    self._vlm_mtp_draft_block_size = draft_block_size
    if drafter is not None:
        logger.info(
            "VLM MTP drafter attached to scheduler (block_size=%s)",
            draft_block_size,
        )


# ── Admission control constants ──────────────────────────────────────────

_MEMORY_ADMISSION_STALL_TIMEOUT_S: float = 60.0
_STORE_CACHE_ADMISSION_STALL_TIMEOUT_S: float = 60.0
_CACHE_FRESHNESS_WAIT_MIN_PROMPT_TOKENS = 8192
_CACHE_FRESHNESS_WAIT_MIN_COMMON_TOKENS = 8192
_CACHE_FRESHNESS_WAIT_MIN_PROMPT_RATIO = 0.30
_CACHE_FRESHNESS_WAIT_TIMEOUT_S = 4.0
# Max cached prefix tokens to reconstruct from the SSD tier; <= 0 disables
# the gate (reconstruct always allowed). The cap dates from the per-block
# SSD read path (~0.2s/block, 2026-10-20), where a large reconstruct could
# exceed a full re-prefill. The #1286 batch-eval tiered store reconstructs
# an order of magnitude faster (measured E2E: 19 blocks / 38912 tokens in
# ~1.5s, 34 blocks in ~3s) while chunked prefill of the same 69k prompt
# takes ~236s — so the default is now unlimited and the knob exists only
# for deployments that measured a slower reconstruct path (#1271).
# 2026-10-21: a stale 65536 cap rejected a warm 69632-token agent prefix
# and forced a 3m56s re-prefill on every turn of a Claude Code session.
_SSD_RECONSTRUCT_MAX_TOKENS = 0
_raw_reconstruct_cap = os.environ.get("FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS")
if _raw_reconstruct_cap:
    try:
        _SSD_RECONSTRUCT_MAX_TOKENS = int(_raw_reconstruct_cap)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Bad %s=%r — using default %d",
            "FUSION_MLX_SSD_RECONSTRUCT_MAX_TOKENS",
            _raw_reconstruct_cap,
            _SSD_RECONSTRUCT_MAX_TOKENS,
        )

# Issue #1957: hard cap on the modeled reconstructed-KV working set for a
# prefix restore. Token caps do not bound bytes: cold-tier blocks are
# compressed on disk and restore materializes fp16 KV arrays plus a concat
# temporary, so on-disk size understates the footprint. When the modeled
# estimate (estimate_restore_bytes: SSD file_size x expansion factor)
# exceeds this budget the request is refused prefix reuse BEFORE any block
# payload is read (neither preload nor reconstruct runs) and falls back to
# a full re-prefill. <= 0 disables the gate. Default off: deployments opt
# in with a value matched to their host reserve (issue #1946 memory limits
# API can inform the value; wiring that automatically is future work).
_PREFIX_RESTORE_MAX_BYTES = 0
_raw_restore_budget = os.environ.get("FUSION_MLX_PREFIX_RESTORE_MAX_BYTES")
if _raw_restore_budget:
    try:
        _PREFIX_RESTORE_MAX_BYTES = int(_raw_restore_budget)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Bad %s=%r — using default %d",
            "FUSION_MLX_PREFIX_RESTORE_MAX_BYTES",
            _raw_restore_budget,
            _PREFIX_RESTORE_MAX_BYTES,
        )


# ── Admission blocker helpers ────────────────────────────────────────────


# #1354 audit M3: SSD→hot-cache preload runs on the preload executor while
# admission waits on it from the single MLX worker. A stale/pressured SSD can
# stall that wait for the full timeout and freeze every other request. On
# timeout the request now skips prefix reuse (full prefill; the background
# preload keeps running so a retry can hit a warm hot cache) instead of
# blocking the worker.
_SSD_PRELOAD_TIMEOUT_S = 10.0
_raw_preload_timeout = os.environ.get("FUSION_MLX_SSD_PRELOAD_TIMEOUT_S")
if _raw_preload_timeout:
    try:
        _SSD_PRELOAD_TIMEOUT_S = float(_raw_preload_timeout)
    except ValueError:
        logging.getLogger(__name__).warning(
            "Bad %s=%r — using default %.0fs",
            "FUSION_MLX_SSD_PRELOAD_TIMEOUT_S",
            _raw_preload_timeout,
            _SSD_PRELOAD_TIMEOUT_S,
        )


def _ssd_reconstruct_cap_exceeded(num_tokens: int, cap: int) -> bool:
    if cap <= 0:
        return False
    return num_tokens > cap


# ── Prefix-cache metastability guard (#1606) ─────────────────────────────


def _admission_guard_note_hit_rate(self) -> None:
    # #1606: fold the current prefix-cache hit ratio into the guard EMA.
    # Called once per admission decision while the waiting queue drains.
    # ``hit_rate`` is a cumulative ratio over the cache lifetime, so the
    # EMA (alpha = admission_guard_ema_alpha) tracks its recent drift: a
    # sustained cold burst drags it below the floor within ~1/alpha
    # admissions and recovery takes the same order. No cache, no stats
    # dict, or a missing/non-numeric hit_rate leaves the EMA untouched
    # (the guard stays inactive until a real sample arrives).
    fn = getattr(self.block_aware_cache, "get_stats_dict", None)
    if not callable(fn):
        return
    try:
        stats = fn()
    except Exception as exc:
        logger.debug("Admission guard hit-rate sample failed: %s", exc)
        return
    if not isinstance(stats, dict):
        return
    raw = stats.get("hit_rate")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return
    alpha = getattr(self.config, "admission_guard_ema_alpha", 0.1)
    value = float(raw)
    if self._admission_guard_ema is None:
        self._admission_guard_ema = value
    else:
        self._admission_guard_ema += alpha * (value - self._admission_guard_ema)


def _admission_guard_set_active(self, active: bool) -> None:
    # Log every state transition (activation and recovery) so the guard is
    # never a silent throughput change.
    if active == self._admission_guard_active:
        return
    self._admission_guard_active = active
    self._admission_guard_episode_sheds = 0
    ema = self._admission_guard_ema
    floor = getattr(self.config, "admission_guard_hit_rate_floor", 0.3)
    if active:
        logger.warning(
            "Admission guard ACTIVATED: prefix hit-rate EMA %.3f < floor "
            "%.3f — cold-prefix admissions will be shed while the queue is "
            "deep (#1606)",
            ema if ema is not None else -1.0,
            floor,
        )
    else:
        logger.info(
            "Admission guard recovered: prefix hit-rate EMA %.3f >= floor "
            "%.3f — normal admission resumed (#1606)",
            ema if ema is not None else -1.0,
            floor,
        )


def _admission_guard_should_shed(self, request: Request) -> bool:
    # #1606 metastability guard: a burst of cold-prefix admissions evicts
    # the hot working set (more misses = more evictions = more misses) and
    # throughput stays collapsed long after the burst ends. While the
    # hit-rate EMA is below the floor and the queue is deep, shed NEW
    # cold-prefix admissions (rotate to the back, bounded retry) instead of
    # letting them drive further evictions.
    #
    # Warm definition: a request whose cached prefix was already probed by
    # add_request (prompt_cache seeded via fetch_cache/CoW/kv_resume, or
    # cached_tokens > 0) always admits. Requests whose prefix prep was
    # deferred (in-flight store_cache) carry no warm signal and are treated
    # as cold — conservative, since shedding only ever delays admission
    # (bounded retry, fail-open caps), never drops work.
    cfg = self.config
    if not getattr(cfg, "admission_guard_enabled", False):
        return False
    self._admission_guard_note_hit_rate()
    if getattr(request, "bypass_admission_guard", False):
        return False
    ema = self._admission_guard_ema
    floor = getattr(cfg, "admission_guard_hit_rate_floor", 0.3)
    if ema is None or ema >= floor:
        self._admission_guard_set_active(False)
        return False
    self._admission_guard_set_active(True)
    if len(self.waiting) < getattr(cfg, "admission_guard_queue_depth", 8):
        return False
    if request.prompt_cache is not None or request.cached_tokens > 0:
        return False
    max_defers = getattr(cfg, "admission_guard_max_defers", 8)
    defers = getattr(request, "_admission_guard_defers", 0)
    if defers >= max_defers:
        logger.warning(
            "Admission guard fail-open for %s: deferred %d times (cap %d) "
            "— admitting cold prefix to avoid starvation",
            request.request_id,
            defers,
            max_defers,
        )
        return False
    max_shed = getattr(cfg, "admission_guard_max_shed", 64)
    if self._admission_guard_episode_sheds >= max_shed:
        logger.warning(
            "Admission guard fail-open for %s: episode shed cap %d reached "
            "— admitting cold prefix so the shed cannot wedge the queue",
            request.request_id,
            max_shed,
        )
        return False
    request._admission_guard_defers = defers + 1
    self._admission_guard_shed_total += 1
    self._admission_guard_episode_sheds += 1
    logger.info(
        "Admission guard shed %s (cold prefix, EMA %.3f < floor %.3f, "
        "queue depth %d, defer %d/%d, episode sheds %d/%d)",
        request.request_id,
        ema,
        floor,
        len(self.waiting),
        defers + 1,
        max_defers,
        self._admission_guard_episode_sheds,
        max_shed,
    )
    return True


def _admission_guard_stats(self) -> dict[str, Any]:
    return {
        "enabled": bool(getattr(self.config, "admission_guard_enabled", False)),
        "active": self._admission_guard_active,
        "hit_rate_ema": self._admission_guard_ema,
        "shed_total": self._admission_guard_shed_total,
        "episode_sheds": self._admission_guard_episode_sheds,
    }


def _has_unfinished_store_futures(self) -> bool:
    # The dict can retain completed futures until the next drain pass; only
    # an unfinished one can hold the tiered-cache lock against a reconstruct.
    futures = getattr(self, "_inflight_store_futures", None) or {}
    return any(not getattr(f, "done", lambda: True)() for f in futures.values())


def _clear_memory_admission_blocker(self, request_id: str | None = None) -> None:
    if (
        request_id is not None
        and request_id != self._memory_admission_blocked_request_id
    ):
        return
    self._memory_admission_blocked_request_id = None
    self._memory_admission_blocked_since = 0.0


def _clear_store_cache_admission_blocker(self, request_id: str | None = None) -> None:
    if (
        request_id is not None
        and request_id != self._store_cache_admission_blocked_request_id
    ):
        return
    self._store_cache_admission_blocked_request_id = None
    self._store_cache_admission_blocked_since = 0.0


def _clear_request_admission_bookkeeping(self, request_id: str) -> None:
    self._cache_freshness_waits.pop(request_id, None)
    self._prefix_cache_prepared.discard(request_id)
    self._clear_memory_admission_blocker(request_id)
    self._clear_store_cache_admission_blocker(request_id)


def _memory_admission_stall_output(self, reason: str) -> RequestOutput | None:
    if not self.waiting:
        self._clear_memory_admission_blocker()
        return None

    request = self.waiting[0]
    request_id = request.request_id
    now = time.monotonic()
    if request_id != self._memory_admission_blocked_request_id:
        self._memory_admission_blocked_request_id = request_id
        self._memory_admission_blocked_since = now
        return None

    timeout = getattr(
        self,
        "_MEMORY_ADMISSION_STALL_TIMEOUT_S",
        _MEMORY_ADMISSION_STALL_TIMEOUT_S,
    )
    if now - self._memory_admission_blocked_since < timeout:
        return None

    stalled_for = now - self._memory_admission_blocked_since
    self.waiting.popleft()
    self._release_paged_cache_for_request(request_id)
    self.requests.pop(request_id, None)
    self._clear_request_admission_bookkeeping(request_id)
    get_prefill_tracker().remove(request_id)
    self._clear_memory_admission_blocker(request_id)

    message = (
        "Request could not be admitted because memory pressure persisted "
        f"for {stalled_for:.1f}s ({reason}). Reduce context length, free "
        "memory, lower hot_cache_max_size, or loosen memory_guard_tier."
    )
    logger.warning("Memory admission stalled for %s: %s", request_id, message)
    return RequestOutput(
        request_id=request_id,
        finished=True,
        finish_reason="error",
        error=message,
        error_code="memory_admission_stalled",
        error_metadata={
            "request_id": request_id,
            "reason": reason,
            "stalled_seconds": int(stalled_for),
        },
    )


def _store_cache_admission_stall_output(
    self,
    reason: str,
    *,
    gate_in_flight: int,
    gate_cap: int,
    pending_cleanups: int,
) -> RequestOutput | None:
    if not self.waiting:
        self._clear_store_cache_admission_blocker()
        return None

    request = self.waiting[0]
    request_id = request.request_id
    now = time.monotonic()
    if request_id != self._store_cache_admission_blocked_request_id:
        self._store_cache_admission_blocked_request_id = request_id
        self._store_cache_admission_blocked_since = now
        return None

    timeout = getattr(
        self,
        "_STORE_CACHE_ADMISSION_STALL_TIMEOUT_S",
        _STORE_CACHE_ADMISSION_STALL_TIMEOUT_S,
    )
    if now - self._store_cache_admission_blocked_since < timeout:
        return None

    stalled_for = now - self._store_cache_admission_blocked_since
    self.waiting.popleft()
    self._release_paged_cache_for_request(request_id)
    self.requests.pop(request_id, None)
    self._clear_request_admission_bookkeeping(request_id)
    get_prefill_tracker().remove(request_id)

    message = (
        "Request could not be admitted because store-cache cleanup stayed "
        f"full for {stalled_for:.1f}s ({reason}). The previous response "
        "cache is still being persisted; retry after the cache writer drains "
        "or reduce cache/write pressure."
    )
    logger.warning(
        "Store-cache admission stalled for %s: %s "
        "(in_flight=%d pending_cleanups=%d cap=%d)",
        request_id,
        message,
        gate_in_flight,
        pending_cleanups,
        gate_cap,
    )
    return RequestOutput(
        request_id=request_id,
        finished=True,
        finish_reason="error",
        error=message,
        error_code="store_cache_admission_stalled",
        error_metadata={
            "request_id": request_id,
            "reason": reason,
            "stalled_seconds": int(stalled_for),
            "store_cache_in_flight": gate_in_flight,
            "pending_store_cleanups": pending_cleanups,
            "store_cache_cap": gate_cap,
        },
    )


# ── Cache freshness helpers ──────────────────────────────────────────────


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _store_extra_keys_match(
    info: _InflightStoreInfo,
    request: Request,
) -> bool:
    return (
        info.extra_keys == request.vlm_extra_keys_for_cache
        and info.extra_key_token_start == request.vlm_extra_key_token_start_for_cache
        and info.extra_key_ranges == request.vlm_extra_key_ranges_for_cache
    )


def _find_relevant_inflight_store(
    self,
    request: Request,
) -> tuple[str, concurrent.futures.Future, int] | None:
    if not self._inflight_store_futures:
        return None

    prompt = request.prompt_token_ids or []
    if len(prompt) < _CACHE_FRESHNESS_WAIT_MIN_PROMPT_TOKENS:
        return None

    best_rid: str | None = None
    best_future: concurrent.futures.Future | None = None
    best_common = 0
    for rid, future in list(self._inflight_store_futures.items()):
        if future.done():
            continue
        info = self._inflight_store_info.get(rid)
        if info is None or not _store_extra_keys_match(info, request):
            continue

        common = _common_prefix_len(prompt, info.tokens)
        if common > best_common:
            best_rid = rid
            best_future = future
            best_common = common

    if best_future is None or best_rid is None:
        return None
    if not (
        best_common >= _CACHE_FRESHNESS_WAIT_MIN_COMMON_TOKENS
        or best_common / len(prompt) >= _CACHE_FRESHNESS_WAIT_MIN_PROMPT_RATIO
    ):
        return None

    return best_rid, best_future, best_common


def _should_defer_for_cache_freshness(self, request: Request) -> bool:
    if self.block_aware_cache is None:
        return False

    now = time.monotonic()
    wait = self._cache_freshness_waits.get(request.request_id)
    if wait is not None:
        if wait.future.done():
            self._cache_freshness_waits.pop(request.request_id, None)
            try:
                exc = wait.future.exception()
            except concurrent.futures.CancelledError:
                logger.debug(
                    "Cache freshness deferral saw cancelled store_cache %s "
                    "before prefix lookup for %s",
                    wait.store_request_id,
                    request.request_id,
                )
            else:
                if exc is None:
                    logger.debug(
                        "Completed cache freshness deferral for store_cache %s "
                        "before prefix lookup for %s",
                        wait.store_request_id,
                        request.request_id,
                    )
                else:
                    logger.debug(
                        "Cache freshness deferral saw failed store_cache %s "
                        "before prefix lookup for %s: %s",
                        wait.store_request_id,
                        request.request_id,
                        exc,
                    )
            return False
        if now >= wait.deadline_s:
            self._cache_freshness_waits.pop(request.request_id, None)
            logger.debug(
                "Timed out cache freshness deferral for store_cache %s before "
                "prefix lookup for %s (common_prefix=%d/%d)",
                wait.store_request_id,
                request.request_id,
                wait.common_prefix,
                wait.prompt_len,
            )
            return False
        return True

    match = self._find_relevant_inflight_store(request)
    if match is None:
        return False

    store_request_id, future, common_prefix = match
    prompt_len = len(request.prompt_token_ids or [])
    timeout = _CACHE_FRESHNESS_WAIT_TIMEOUT_S
    self._cache_freshness_waits[request.request_id] = _CacheFreshnessWait(
        store_request_id=store_request_id,
        future=future,
        common_prefix=common_prefix,
        prompt_len=prompt_len,
        deadline_s=now + timeout,
    )

    logger.debug(
        "Deferring admission up to %.1fs for in-flight store_cache %s before "
        "prefix lookup for %s (common_prefix=%d/%d running=%d prefilling=%d)",
        timeout,
        store_request_id,
        request.request_id,
        common_prefix,
        prompt_len,
        len(self.running),
        len(self.prefilling),
    )
    return True


def _prepare_prefix_cache_for_request(self, request: Request) -> None:
    if request.request_id in self._prefix_cache_prepared:
        return
    # Issue #1957: an explicit request to disable prefix reuse wins over a
    # configured SSD directory. block_aware_cache is created whenever
    # EITHER enable_prefix_cache OR paged_ssd_cache_dir is set (the SSD
    # tier doubles as KV persistence), so without this guard a
    # --no-prefix-cache serve with an SSD dir configured would still run
    # fetch_cache + reconstruct + preload on every request.
    _sched_cfg = getattr(self, "config", None)
    if _sched_cfg is not None and not getattr(_sched_cfg, "enable_prefix_cache", True):
        logger.debug(
            "PREFIX-PREP skipped for %s: prefix reuse disabled by config",
            request.request_id[:8],
        )
        _settle_tagged_prefix(self, request)
        self._prefix_cache_prepared.add(request.request_id)
        return
    # Candidate only: every early fallback below leaves tagged accounting at zero.
    tagged_candidate = 0
    logger.debug(
        "PREFIX-PREP enter %s tokens=%d",
        request.request_id[:8],
        len(request.prompt_token_ids or []),
    )

    # Candidate only: fallback settles one tagged miss.
    prefix_id = getattr(request, "prefix_id", None)
    prefix_tokens = getattr(request, "prefix_tokens", None)
    # prefix_tokens is optional: absent means whole-table pin semantics
    # (main #1983 tagged-trio path); present it must name a sane boundary.
    if prefix_tokens is not None and (
        prefix_tokens <= 0 or prefix_tokens > len(request.prompt_token_ids or [])
    ):
        raise ValueError(
            "prefix_tokens must be positive and no greater than the tokenized prompt"
        )
    tagged_candidate = 0
    # CoW concurrent-donation fast path (mirror of add_request): if a live
    # donor shares this prefix, adopt GPU slabs and skip SSD fetch+reconstruct.
    # #1299: skip CoW donation for hook-seeded requests — donation adopts
    # unconditionally and a donor covering fewer tokens than the kv_resume
    # checkpoint would downgrade the seed.
    if not (getattr(request, "kv_resume_seeded", False) and request.cached_tokens > 0):
        logger.debug("PREFIX-PREP cow-donate try %s", request.request_id[:8])
        if self._try_cow_donate(request):
            logger.debug("PREFIX-PREP cow-donate HIT %s", request.request_id[:8])
            self._prefix_cache_prepared.add(request.request_id)
            return

    logger.debug("PREFIX-PREP fetch begin %s", request.request_id[:8])
    if self.block_aware_cache is not None:
        block_table, remaining = self.block_aware_cache.fetch_cache(
            request.request_id,
            request.prompt_token_ids,
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            cache_namespace=getattr(request, "cache_namespace", "default"),
            **_tenant_cache_kwargs_for(
                self.block_aware_cache, getattr(request, "tenant_id", None)
            ),
        )
        if block_table and block_table.num_tokens > 0:
            # #1532: keep stateful exact hits from regressing (see helper).
            block_table = _drop_terminal_partial_for_stateful(
                self, block_table, request.prompt_token_ids
            )
            prefix_id = getattr(request, "prefix_id", None)
            tagged_candidate = 0
            if prefix_id and block_table.num_tokens > 0:
                matcher = getattr(self.block_aware_cache, "match_named_prefix", None)
                tagged_candidate = (
                    matcher(
                        prefix_id,
                        request.prompt_token_ids,
                        extra_keys=request.vlm_extra_keys_for_cache,
                        extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
                        extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
                    )
                    if callable(matcher)
                    else 0
                )
                logger.info(
                    "prefix cache tagged candidate: request=%s prefix_id=%s "
                    "matched_tokens=%d",
                    request.request_id,
                    prefix_id,
                    tagged_candidate,
                )
            # #1299: scope the reconstruct skip to relevant (same-conversation)
            # in-flight stores. The old global guard let ANY session's store
            # block reconstruct every turn — full re-prefill (37-110s) despite
            # a warm SSD block table. Unrelated stores don't corrupt SSD reads
            # (reconstruct reads only blocks matching this prompt), and post-
            # #1286 store/reconstruct share the tiered lock in short batch ops
            # (5.6ms/block) — bounded contention (~2s) vs 37-110s re-prefill.
            relevant = self._find_relevant_inflight_store(request)
            # Same-conversation store still writing → SSD prefix would read a
            # stale tail. The 4s freshness deferral covers the common case
            # (store settles within the deadline); reaching here means the
            # store is genuinely slow — full prefill is the safe fallback.
            if relevant is not None:
                logger.info(
                    "PREFIX-PREP skip reconstruct %s: same-conversation store_cache in flight",
                    request.request_id[:8],
                )
                _discard_fetched_prefix(self, request, block_table)
                if not (
                    getattr(request, "kv_resume_seeded", False)
                    and request.prompt_cache is not None
                    and request.cached_tokens > 0
                ):
                    request.remaining_tokens = request.prompt_token_ids
                _settle_tagged_prefix(self, request)
                self._prefix_cache_prepared.add(request.request_id)
                return
            if self._has_unfinished_store_futures():
                logger.debug(
                    "PREFIX-PREP reconstruct under unrelated store_cache in "
                    "flight (%d unfinished) for %s — bounded lock contention",
                    len(self._inflight_store_futures),
                    request.request_id[:8],
                )
            if _ssd_reconstruct_cap_exceeded(
                block_table.num_tokens, _SSD_RECONSTRUCT_MAX_TOKENS
            ):
                logger.info(
                    "Skipping SSD prefix reuse for %s: %d tokens > cap %d "
                    "(SSD reconstruct slower than full prefill)",
                    request.request_id,
                    block_table.num_tokens,
                    _SSD_RECONSTRUCT_MAX_TOKENS,
                )
                _discard_fetched_prefix(self, request, block_table)
                if not (
                    getattr(request, "kv_resume_seeded", False)
                    and request.prompt_cache is not None
                    and request.cached_tokens > 0
                ):
                    request.remaining_tokens = request.prompt_token_ids
                _settle_tagged_prefix(self, request)
                self._prefix_cache_prepared.add(request.request_id)
                return
            # Issue #1957: modeled-bytes budget — refuse reuse BEFORE any
            # block payload is read (preload + reconstruct both skipped).
            # estimate_restore_bytes is a modeled upper bound (SSD
            # file_size x expansion); measured bytes are logged after a
            # permitted reconstruct completes, keeping the two apart.
            if _PREFIX_RESTORE_MAX_BYTES > 0:
                modeled = self.block_aware_cache.estimate_restore_bytes(block_table)
                if modeled > _PREFIX_RESTORE_MAX_BYTES:
                    logger.info(
                        "Skipping SSD prefix reuse for %s: modeled restore "
                        "bytes %d > budget %d (num_tokens=%d)",
                        request.request_id,
                        modeled,
                        _PREFIX_RESTORE_MAX_BYTES,
                        block_table.num_tokens,
                    )
                    _discard_fetched_prefix(self, request, block_table)
                    if not (
                        getattr(request, "kv_resume_seeded", False)
                        and request.prompt_cache is not None
                        and request.cached_tokens > 0
                    ):
                        request.remaining_tokens = request.prompt_token_ids
                    _settle_tagged_prefix(self, request)
                    self._prefix_cache_prepared.add(request.request_id)
                    return
            bypass_hot_cache = self._bypass_hot_cache_under_pressure()
            if bypass_hot_cache:
                logger.info(
                    "Skipping hot-cache preload for %s under memory pressure",
                    request.request_id,
                )
                _preload_fut = None
            else:
                _preload_fut = self.block_aware_cache.preload_blocks_async(block_table)
            _preload_timed_out = False
            if _preload_fut is not None:
                try:
                    _preload_fut.result(timeout=_SSD_PRELOAD_TIMEOUT_S)
                except TimeoutError:
                    _preload_timed_out = True
                    logger.warning(
                        "SSD preload timed out after %.0fs for %s — skipping "
                        "prefix reuse for this request (background preload "
                        "continues; a retry can hit)",
                        _SSD_PRELOAD_TIMEOUT_S,
                        request.request_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "async SSD preload failed for %s: %s",
                        request.request_id,
                        exc,
                    )
            if _preload_timed_out:
                _discard_fetched_prefix(self, request, block_table)
                if not (
                    getattr(request, "kv_resume_seeded", False)
                    and request.prompt_cache is not None
                    and request.cached_tokens > 0
                ):
                    request.remaining_tokens = request.prompt_token_ids
                _settle_tagged_prefix(self, request)
                self._prefix_cache_prepared.add(request.request_id)
                return
            original_tokens = block_table.num_tokens
            _reconstruct_t0 = time.monotonic()
            logger.debug(
                "PREFIX-PREP reconstruct begin %s blocks=%d",
                request.request_id[:8],
                block_table.num_tokens,
            )
            if bypass_hot_cache:
                reconstructed = self.block_aware_cache.reconstruct_cache(
                    block_table,
                    promote_to_hot_cache=False,
                )
            else:
                reconstructed = self.block_aware_cache.reconstruct_cache(block_table)
            _reconstruct_s = time.monotonic() - _reconstruct_t0
            # Issue #1957: measured bytes of the reconstructed caches
            # (metadata-only nbytes reads, no device sync) so diagnostics
            # can compare modeled estimate vs actual working set.
            _measured_bytes = 0
            try:
                for _c in reconstructed or []:
                    _k = getattr(_c, "keys", None)
                    _v = getattr(_c, "values", None)
                    if _k is not None and hasattr(_k, "nbytes"):
                        _measured_bytes += int(_k.nbytes)
                    if _v is not None and hasattr(_v, "nbytes"):
                        _measured_bytes += int(_v.nbytes)
            except Exception:
                _measured_bytes = 0
            if original_tokens >= 8192:
                logger.info(
                    "PREFIX-PREP reconstruct done %s tokens=%d blocks=%d "
                    "elapsed=%.2fs tok_per_s=%d measured_bytes=%d",
                    request.request_id[:8],
                    original_tokens,
                    block_table.num_tokens,
                    _reconstruct_s,
                    int(original_tokens / _reconstruct_s) if _reconstruct_s > 0 else 0,
                    _measured_bytes,
                )
                try:
                    _shape_probe = []
                    for _i, _c in enumerate(reconstructed or []):
                        if (
                            hasattr(_c, "keys")
                            and getattr(_c, "keys", None) is not None
                        ):
                            _shape_probe.append(
                                (_i, type(_c).__name__, tuple(_c.keys.shape))
                            )
                        elif hasattr(_c, "cache") and getattr(_c, "cache", None):
                            _shape_probe.append(
                                (
                                    _i,
                                    type(_c).__name__,
                                    [tuple(a.shape) for a in _c.cache[:2]],
                                )
                            )
                    logger.debug(
                        "PREFIX-PREP restored shapes %s: %s",
                        request.request_id[:8],
                        _shape_probe[:4],
                    )
                except Exception as _e:
                    logger.debug("restored shape probe failed: %s", _e)
            # #1299: a kv_resume hook seed (disconnect checkpoint) competes
            # with the paged block table — keep whichever covers more
            # tokens. A losing reconstruct must release its block refs.
            if (
                reconstructed
                and getattr(request, "kv_resume_seeded", False)
                and request.cached_tokens > 0
                and block_table.num_tokens <= request.cached_tokens
            ):
                logger.info(
                    "PREFIX-PREP keep kv_resume seed for %s: checkpoint %d "
                    "tokens >= block table %d tokens",
                    request.request_id[:8],
                    request.cached_tokens,
                    block_table.num_tokens,
                )
                _discard_fetched_prefix(self, request, block_table)
                _settle_tagged_prefix(self, request)
                self._prefix_cache_prepared.add(request.request_id)
                return
            if reconstructed:
                request.prompt_cache = reconstructed
                request.block_table = block_table
                request.cached_tokens = block_table.num_tokens
                request.cache_source = "paged_prefix"
                request.shared_prefix_blocks = len(block_table.block_ids)
                request.remaining_tokens = request.prompt_token_ids[
                    block_table.num_tokens :
                ]
                if len(request.remaining_tokens) == 0 and request.cached_tokens > 0:
                    if self._cache_list_needs_boundary_snapshot(request.prompt_cache):
                        if self.block_aware_cache is not None:
                            self.block_aware_cache.clear_request_entry(
                                request.request_id
                            )
                        request.prompt_cache = None
                        request.block_table = None
                        request.cached_tokens = 0
                        request.shared_prefix_blocks = 0
                        request.remaining_tokens = request.prompt_token_ids
                        logger.debug(
                            f"Request {request.request_id}: exact cache hit with "
                            f"stateful cache type, falling back to full prefill "
                            f"for deterministic kickoff"
                        )
                    elif self._trim_prompt_cache_for_generation(request.prompt_cache):
                        request.cached_tokens = max(0, request.cached_tokens - 1)
                        request.remaining_tokens = request.prompt_token_ids[-1:]
                        logger.debug(
                            f"Request {request.request_id}: exact cache hit adjusted "
                            f"to N-1 state for generation kickoff "
                            f"(cached_tokens={request.cached_tokens}, "
                            f"remaining={len(request.remaining_tokens)})"
                        )
                    else:
                        if self.block_aware_cache is not None:
                            self.block_aware_cache.clear_request_entry(
                                request.request_id
                            )
                        request.prompt_cache = None
                        request.block_table = None
                        request.cached_tokens = 0
                        request.shared_prefix_blocks = 0
                        request.remaining_tokens = request.prompt_token_ids
                        logger.debug(
                            f"Request {request.request_id}: exact cache hit could "
                            f"not be trimmed safely, falling back to full prefill"
                        )
                if block_table.num_tokens < original_tokens:
                    logger.debug(
                        f"Request {request.request_id}: partial cache hit, "
                        f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks "
                        f"(originally {original_tokens} tokens), "
                        f"{len(request.remaining_tokens)} tokens remaining"
                    )
                else:
                    logger.debug(
                        f"Request {request.request_id}: paged cache hit, "
                        f"{request.cached_tokens} tokens in {request.shared_prefix_blocks} blocks, "
                        f"{len(request.remaining_tokens)} tokens remaining, cache reconstructed"
                    )
            else:
                if self.block_aware_cache is not None:
                    self.block_aware_cache.clear_request_entry(request.request_id)
                # #1299: a hook-seeded request keeps its kv_resume checkpoint
                # when the paged reconstruct fails — resetting remaining to
                # the full prompt would re-prefill already-seeded tokens.
                if not (
                    getattr(request, "kv_resume_seeded", False)
                    and request.prompt_cache is not None
                    and request.cached_tokens > 0
                ):
                    request.remaining_tokens = request.prompt_token_ids
                logger.debug(
                    f"Request {request.request_id}: paged cache reconstruction failed, "
                    "released shared blocks"
                )
        else:
            # Cross-restart prefix persistence (#257): try to warm-start from
            # a persisted prefix snapshot before falling back to a full prefill.
            # #1532: the exact-repeat tail snapshot is tried first — it
            # recovers up to block_size-1 extra tokens the chain cannot.
            # #1299: a hook seed survives a fetch miss too.
            if (
                not self._try_tail_snapshot_warm_start(request)
                and not self._try_prefix_snapshot_warm_start(request)
                and not (
                    getattr(request, "kv_resume_seeded", False)
                    and request.prompt_cache is not None
                    and request.cached_tokens > 0
                )
            ):
                request.remaining_tokens = request.prompt_token_ids
    else:
        if not (
            getattr(request, "kv_resume_seeded", False)
            and request.prompt_cache is not None
            and request.cached_tokens > 0
        ):
            request.remaining_tokens = request.prompt_token_ids

    # Commit tagged hit accounting only after reconstruction/adoption
    # settles (branch #1983/#1989 machinery). The probe below then reports
    # the longest token-aligned match (main tagged-trio semantics) — the
    # reported value is the probe's, the hit/miss counters are the settle's.
    _settle_tagged_prefix(self, request, tagged_candidate)
    prefix_id = getattr(request, "prefix_id", None)
    if prefix_id and self.block_aware_cache is not None:
        # Other warm-start mechanisms may have populated the paged cache;
        # report the longest token-aligned prefix match independently.
        probe_id = f"prefix-probe-{request.request_id}"
        table, _remaining = self.block_aware_cache.fetch_cache(
            probe_id,
            request.prompt_token_ids,
            extra_keys=request.vlm_extra_keys_for_cache,
            extra_key_token_start=request.vlm_extra_key_token_start_for_cache,
            extra_key_ranges=request.vlm_extra_key_ranges_for_cache,
            cache_namespace=getattr(request, "cache_namespace", "default"),
            **_tenant_cache_kwargs_for(
                self.block_aware_cache, getattr(request, "tenant_id", None)
            ),
        )
        request.cached_prefix_tokens = table.num_tokens if table else 0
        _probe_clear = getattr(self.block_aware_cache, "clear_request_entry", None)
        if not callable(_probe_clear):
            _probe_clear = getattr(
                self.block_aware_cache, "clear_request_entry_no_free", None
            )
        if callable(_probe_clear):
            _probe_clear(probe_id)
        logger.info(
            "prefix cache tagged lookup: request=%s prefix_id=%s "
            "cached_prefix_tokens=%d",
            request.request_id,
            prefix_id,
            request.cached_prefix_tokens,
        )
    # Branch settle machinery stays authoritative on the CoW-donation and
    # deferred paths only; the probe above owns cached_prefix_tokens here.
    tagged_settled = True
    self._try_specprefill_scoring(request)
    self._prefix_cache_prepared.add(request.request_id)


def _refresh_generation_overflow_recovery_ids(self) -> None:
    # PB-2 (#0907 audit): the old refresh rebuilt a 3-set active_ids from
    # running + waiting + prefilling (O(n) per schedule step whenever an
    # overflow recovery was active) just to drop stale ids. The overflow
    # set is tiny (0-2 ids, only set when a sequence overflows its KV cap),
    # so prune it incrementally: discard ids whose request has already left
    # self.requests (the single source of truth all queues draw from) instead
    # of constructing the full active set. O(len(overflow_set)), not O(n).
    if not self._generation_overflow_recovery_ids:
        return
    stale = [
        rid
        for rid in self._generation_overflow_recovery_ids
        if rid not in self.requests
    ]
    for rid in stale:
        self._generation_overflow_recovery_ids.discard(rid)
        logger.debug(
            "overflow recovery: pruned stale id %s (request finished/dropped)",
            rid,
        )


def _effective_max_num_seqs(self) -> int:
    self._refresh_generation_overflow_recovery_ids()
    if self._serialize_llama4_requests or self._generation_overflow_recovery_ids:
        return 1
    return max(1, self.config.max_num_seqs)


def _num_admitted_requests(self) -> int:
    return len(self.running) + len(self.prefilling)
