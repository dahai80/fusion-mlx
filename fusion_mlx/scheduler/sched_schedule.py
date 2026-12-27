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
import os
import time

import mlx.core as mx

from ..prefill_progress import get_prefill_tracker
from ..request import Request, RequestOutput, RequestStatus
from ..utils.proc_memory import get_phys_footprint
from .config import SchedulingPolicy
from .helpers import (
    _sync_and_clear_cache,
    make_model_prompt_cache,
)
from .monkeypatches import _register_uid_rows
from .sched_batch import _requeue_prefill_after_metal_kill
from .sched_cache import _turboquant_eligible

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .types import (
    _PrefillAbortedError,
)

# Max wall-clock seconds a head-of-line admission stall (store-cache
# pipeline full or memory guard over-limit) may persist before the
# blocked request is rejected. Bounds admission so a stuck SSD write
# or memory ceiling can never deadlock scheduling (#1684).
_ADMISSION_STALL_TIMEOUT_S = 60.0

# P3 (#811): reorder grace. Before the hard reject timeout, rotate a stalled
# head to the back of the waiting queue so the requests behind it get an
# admission attempt instead of head-of-line blocking the whole queue for
# the full 60s. A small prompt behind a huge stalled one, or a per-request
# store-cache stall, can then proceed. The stalled request keeps its turn
# in rotation; only a stall exceeding the full timeout is hard-rejected.
_ADMISSION_STALL_REORDER_GRACE_S = 10.0

# RT-10 (#0909 audit): anti-starvation aging threshold for PRIORITY policy.
# A low-priority request waiting longer than this is temporarily promoted to
# the head so it cannot be starved forever by continuous high-priority arrivals.
# Promoted request reverts to its original priority once admitted.
_PRIORITY_AGING_PROMOTE_S = 30.0

# R-21 (#811): prompts above this many tokens use chunked prefill even when
# chunked_prefill=False, so an inline full-prefill can't block every running
# decode request for tens of seconds. 4x the default prefill_step_size (2048)
# = ~8k tokens — the point where inline prefill wall-clock visibly stalls
# co-tenant decoding on Apple Silicon.
_INLINE_PREFILL_TOKEN_LIMIT = 4 * 2048


def _release_multimodal_tensors(request: "Request") -> None:
    """Release multimodal tensors after prefill to free unified memory."""
    if request.images is not None:
        request.images = None
    if request.videos is not None:
        request.videos = None
    if request.vlm_inputs_embeds is not None:
        request.vlm_inputs_embeds = None


def _schedule_waiting(
    self,
    mixed_forward=None,
) -> tuple[list["Request"], list[RequestOutput]]:
    """
    Move requests from waiting queue to running.

    Each request is prefilled externally before being inserted into
    BatchGenerator, so prefill_batch_size=1 is always used. Cache
    status homogeneity tracking is kept for safety since it affects
    how we handle the existing_cache argument.

    Returns:
        Tuple of (scheduled requests, rejected error outputs)
    """
    scheduled = []
    rejected_outputs: list[RequestOutput] = []

    # A live DSpark session owns no batch row, but it does not block
    # admission: concurrent arrivals take the normal batch path and the
    # step loop drives the session cycle alongside bg.next() (P2 mixed
    # mode). Idle-only deferral guarantees new requests never defer into
    # a second session while one is live.

    # Wedge diagnostics (#fusion-drama): rate-limited tick so a silent stall
    # in admission is visible in the log — without this a blocked admission
    # branch produces ZERO log lines and the engine looks idle.
    _now = time.monotonic()
    _last = getattr(self, "_sched_tick_last", 0.0)
    if self.waiting and _now - _last >= 10.0:
        self._sched_tick_last = _now
        logger.info(
            "SCHED-TICK: waiting=%d running=%d prefilling=%d head=%s",
            len(self.waiting),
            len(self.running),
            len(self.prefilling),
            self.waiting[0].request_id[:8] if self.waiting else "-",
        )

    # Track cache status of first scheduled request to ensure homogeneity
    # None = not determined yet, True = has cache, False = no cache
    batch_cache_status: bool | None = None
    # Track VLM status: VLM and text-only requests cannot be in the same prefill batch
    # None = not determined yet, True = VLM request, False = text-only request
    batch_vlm_status: bool | None = None
    # Track SpecPrefill: these requests must be alone (RoPE patching affects whole model)
    batch_specprefill_status: bool | None = None

    # E-44 (#811): use _effective_max_num_seqs() not the raw config so
    # that Llama 4 serialization and generation-overflow recovery requests
    # are admitted one at a time. The method returns 1 when either flag is
    # set, otherwise config.max_num_seqs — so the common path is unchanged
    # but overflow-recovery requests no longer flood the running set.
    _max_seqs = self._effective_max_num_seqs()
    # #817 (audit A-6): chunked-prefill requests live in self.prefilling
    # and bypass the running-set — the old gate `len(self.running) < _max_seqs`
    # ignored them, so an idle engine admitted an unlimited burst of long
    # prompts (each appended to prefilling, never counted) and OOM'd. Count
    # prefilling against the cap via the _num_admitted_requests() helper so a
    # long prompt in mid-prefill holds its slot just like a running request.
    while self.waiting and self._num_admitted_requests() < _max_seqs:
        # Token budget guard: max_num_batched_tokens bounds the total
        # tokens (decode + prefill) in a single forward pass.
        # R-4 (#811 audit 0906): in-flight chunked-prefill requests live in
        # self.prefilling and consume tokens in the SAME forward pass as the
        # newly scheduled ones. The old budget counted only running + newly
        # scheduled, so 3 mid-prefill chunks (~8k tokens each) + a fresh admit
        # silently exceeded max_num_batched_tokens -> Metal OOM.
        # #1204: a chunked-prefill request only contributes ONE chunk
        # (prefill_step_size, not its whole remaining prompt) to each
        # forward pass — _advance_chunked_prefills advances every
        # prefilling request by exactly one chunk per step. The old
        # full-remaining accounting made one 83K-token prompt occupy the
        # whole budget for its entire ~55min prefill, starving every
        # waiting request (running=0, waiting=3, prefilling=1) — the
        # head-of-line block. Count the next chunk only; the per-chunk
        # hard-limit check in _step_prefill_chunk and the KV-headroom
        # admission guard still bound memory.
        batched_tokens = (
            len(self.running)
            + sum(
                len(
                    r.remaining_tokens
                    if r.remaining_tokens is not None
                    else r.prompt_token_ids
                )
                for r in scheduled
            )
            + sum(self._next_chunk_token_load(r) for r in self.prefilling)
        )
        if batched_tokens >= self.config.max_num_batched_tokens:
            break

        # Admission pause: set by ProcessMemoryEnforcer when phys
        # crosses soft_threshold. New prefills wait; in-flight requests
        # continue. E-45 (#811): the old `and self.running` guard made
        # the pause a no-op when the engine was idle — an idle server
        # under memory pressure admitted an UNLIMITED first burst (the
        # while loop kept iterating with running=0), the exact OOM path
        # the pause is meant to prevent. Keep the recovery seed: allow
        # exactly ONE request through when nothing is running (so the
        # system can recover by completing it), but respect the pause
        # for every subsequent admission. `scheduled` tracks how many
        # we have admitted in THIS _schedule_waiting call, so the seed
        # is the first admit only.
        if self._admission_paused and (self.running or scheduled or self.prefilling):
            # R-4 (#811 audit 0906): the old gate ignored self.prefilling, so
            # an engine whose ONLY in-flight work was chunked-prefill chunks
            # (running empty, scheduled empty) bypassed the pause and admitted
            # a fresh burst under memory pressure -> OOM. Count prefilling so
            # the pause holds while ANY request is in flight; the E-45 idle
            # recovery seed still fires when running/scheduled/prefilling are
            # ALL empty (genuinely idle -> one admit through).
            logger.debug(
                "Admission paused by memory pressure, %d running, "
                "%d prefilling, %d already scheduled this pass",
                len(self.running),
                len(self.prefilling),
                len(scheduled),
            )
            break

        # #2111: before consuming admission slots on fresh arrivals, try to
        # re-admit a paused victim — it is already further along than
        # anything in the waiting queue (its prefix blocks are the ones the
        # pause freed), and resuming keeps the pause-vs-fail tradeoff
        # bounded (a paused request holds its client stream open).
        if self._paused_requests:
            self._resume_paused_requests()

        # Store-cache backpressure: when the post-completion pipeline is
        # at its in-flight cap, defer admitting new prefills instead of
        # blocking the generation step on the store-cache write (#1496).
        # The cap bounds concurrent extracted-KV copies (the #1383 OOM
        # guard) and shrinks under memory pressure via
        # adjust_store_cache_cap. In-flight requests keep generating.
        # A stall persisting past _ADMISSION_STALL_TIMEOUT_S rejects the
        # head-of-line request so admission can never deadlock on a
        # stuck SSD write (#1684).
        gate = self._store_cache_gate
        if gate is not None and not gate.has_capacity:
            now = time.monotonic()
            blocked_id = self._store_cache_admission_blocked_request_id
            blocked_since = self._store_cache_admission_blocked_since
            if (
                blocked_id is not None
                and now - blocked_since >= _ADMISSION_STALL_TIMEOUT_S
            ):
                stalled_req = self.waiting.popleft()
                self.requests.pop(stalled_req.request_id, None)
                self._store_cache_admission_blocked_request_id = None
                self._store_cache_admission_blocked_since = 0.0
                logger.warning(
                    "Rejecting %s: store-cache admission stalled %.1fs "
                    "(in_flight=%d cap=%d)",
                    stalled_req.request_id,
                    now - blocked_since,
                    gate.in_flight,
                    gate.cap,
                )
                rejected_outputs.append(
                    RequestOutput(
                        request_id=stalled_req.request_id,
                        finished=True,
                        finish_reason="error",
                        error="store_cache_admission_stalled",
                        error_code="store_cache_admission_stalled",
                        error_metadata={"store_cache_in_flight": gate.in_flight},
                    )
                )
                continue
            if blocked_id is None:
                self._store_cache_admission_blocked_request_id = self.waiting[
                    0
                ].request_id
                self._store_cache_admission_blocked_since = now
            logger.debug(
                "Admission deferred: store-cache pipeline full "
                "(in_flight=%d cap=%d), %d running",
                gate.in_flight,
                gate.cap,
                len(self.running),
            )
            break
        elif (
            gate is not None
            and self._store_cache_admission_blocked_request_id is not None
        ):
            # Gate recovered capacity - clear stale stall tracking.
            self._store_cache_admission_blocked_request_id = None
            self._store_cache_admission_blocked_since = 0.0

        # Deferred removals still own cache refs even when the gate has
        # room; defer admission until the drain reclaims a slot (#1684).
        if gate is not None and len(self._pending_async_removes) >= gate.cap:
            logger.debug(
                "Admission deferred: %d pending cleanups >= cap %d",
                len(self._pending_async_removes),
                gate.cap,
            )
            break

        # Generation memory guard: defer scheduling if current memory +
        # estimated prefill peak exceeds the soft limit. This prevents
        # admitting new requests when there isn't enough headroom for their
        # KV cache + SDPA temp allocations, avoiding Metal OOM during
        # batch_generator.next(). A stall persisting past
        # _ADMISSION_STALL_TIMEOUT_S rejects the head-of-line request (#1684).
        # R-8 (#811): the guard MUST run when running==0 too — an idle server's
        # first burst of long-context requests was admitted with zero memory
        # check, OOMing before any single-engine guard could trigger. The
        # _ADMISSION_STALL_TIMEOUT_S reject path bounds the worst case so a
        # single oversized request cannot hang the queue forever.
        if self._prefill_memory_guard and self._memory_limit_bytes > 0:
            now = time.monotonic()
            mem_blocked_id = self._memory_admission_blocked_request_id
            mem_blocked_since = self._memory_admission_blocked_since
            if (
                mem_blocked_id is not None
                and now - mem_blocked_since >= _ADMISSION_STALL_TIMEOUT_S
            ):
                # Find the actual stalled request by ID — it may have been
                # rotated to the back of the queue, so popleft() would
                # reject an innocent request instead (P1-13).
                stalled_req = None
                for i, req in enumerate(self.waiting):
                    if req.request_id == mem_blocked_id:
                        stalled_req = self.waiting[i]
                        del self.waiting[i]
                        break
                if stalled_req is None:
                    # Stalled request was already removed (aborted/expired).
                    self._memory_admission_blocked_request_id = None
                    self._memory_admission_blocked_since = 0.0
                    continue
                self.requests.pop(stalled_req.request_id, None)
                self._memory_admission_blocked_request_id = None
                self._memory_admission_blocked_since = 0.0
                logger.warning(
                    "Rejecting %s: memory admission stalled %.1fs (limit=%s bytes)",
                    stalled_req.request_id,
                    now - mem_blocked_since,
                    self._memory_limit_bytes,
                )
                rejected_outputs.append(
                    RequestOutput(
                        request_id=stalled_req.request_id,
                        finished=True,
                        finish_reason="error",
                        error="memory_admission_stalled",
                        error_code="memory_admission_stalled",
                        error_metadata={
                            "memory_limit_bytes": self._memory_limit_bytes,
                        },
                    )
                )
                continue
            # Clear MLX buffer cache before measuring so stale
            # cached-but-freed Metal buffers don't inflate current.
            _sync_and_clear_cache(self._stream)
            current = max(mx.get_active_memory(), get_phys_footprint())
            _next = self.waiting[0]
            new_tokens = max(_next.num_prompt_tokens - (_next.cached_tokens or 0), 0)
            estimated_prefill = self._estimate_prefill_peak(new_tokens)
            if current + estimated_prefill > self._memory_limit_bytes:
                if mem_blocked_id is None:
                    self._memory_admission_blocked_request_id = _next.request_id
                    self._memory_admission_blocked_since = now
                # P3 (#811): reorder before hard-blocking. Memory headroom
                # is per-request: a huge prompt may not fit while a smaller
                # one behind it will. Once the head has stalled past the
                # reorder grace (but under the hard reject timeout), rotate
                # it to the back and try admitting the next request instead
                # of head-of-line blocking the whole queue for 60s. The
                # blocker stays on the rotated request's id so the stall
                # timer keeps accruing toward the reject threshold.
                stalled_for = now - (mem_blocked_since or now)
                if (
                    len(self.waiting) > 1
                    and stalled_for >= _ADMISSION_STALL_REORDER_GRACE_S
                ):
                    rotated = self.waiting.popleft()
                    self.waiting.append(rotated)
                    logger.debug(
                        "Memory stall reorder: rotated %s to back after "
                        "%.1fs (prefill=%s > headroom=%s), %d still waiting",
                        rotated.request_id,
                        stalled_for,
                        estimated_prefill,
                        self._memory_limit_bytes - current,
                        len(self.waiting),
                    )
                    # break (not continue): advance the head by one position
                    # this pass, retry on the next step(). Avoids a tight
                    # rotate-everything spin that would re-run the memory
                    # probe + cache clear for the whole queue each step.
                    break
                logger.debug(
                    "Generation memory guard: deferring scheduling "
                    "(current=%s + prefill=%s > limit=%s), %d running",
                    current,
                    estimated_prefill,
                    self._memory_limit_bytes,
                    len(self.running),
                )
                break
            elif mem_blocked_id is not None:
                # Memory recovered headroom - clear stale stall tracking.
                self._memory_admission_blocked_request_id = None
                self._memory_admission_blocked_since = 0.0

        # KV demand-aware admission (#2096): defer NEW admissions while the
        # projected worst-case KV demand of open sessions sits at the high
        # watermark of the paged pool. This trips earlier than the
        # phys-memory pause (a lagging signal) and prevents the
        # eviction-recompute feedback loop: pool exhausts -> prefix blocks
        # evicted -> forced re-prefills add transient KV and residency.
        # Idle seed: when nothing is in flight, one request is admitted so
        # the system can always make progress (same recovery semantics as
        # the memory-pressure pause above). In-flight requests keep
        # generating; the gate only delays admissions.
        if getattr(self, "_kv_demand_gate", None) is not None and (
            self.running or self.prefilling or scheduled
        ):
            head_prompt_tokens = (
                max(getattr(req, "num_prompt_tokens", 0) or 0 for req in self.waiting)
                if self.waiting
                else 0
            )
            if self._kv_demand_gate.should_defer(
                list(self.running.values()) + list(self.prefilling),
                head_prompt_tokens,
            ):
                logger.debug(
                    "Admission deferred: kv demand gate latched, "
                    "%d running, %d prefilling, %d waiting",
                    len(self.running),
                    len(self.prefilling),
                    len(self.waiting),
                )
                break

        # RT-10 (#0909 audit): anti-starvation aging for PRIORITY policy.
        # If the head request has been waiting longer than the aging threshold,
        # scan for the oldest waiting request and promote it to the head so
        # low-priority work cannot starve forever under continuous
        # high-priority load. The promoted request keeps its original
        # priority field — only queue position is temporarily adjusted.
        if self.config.policy == SchedulingPolicy.PRIORITY and len(self.waiting) > 1:
            now_mono = time.monotonic()
            head = self.waiting[0]
            head_wait = now_mono - getattr(head, "_admit_time", now_mono)
            if head_wait < _PRIORITY_AGING_PROMOTE_S:
                # Head hasn't aged enough — check if any lower-priority
                # request behind it has aged past the threshold.
                oldest_idx = 0
                oldest_wait = head_wait
                for i in range(1, len(self.waiting)):
                    req = self.waiting[i]
                    req_wait = now_mono - getattr(req, "_admit_time", now_mono)
                    if req_wait > oldest_wait:
                        oldest_wait = req_wait
                        oldest_idx = i
                if oldest_idx > 0 and oldest_wait >= _PRIORITY_AGING_PROMOTE_S:
                    aged = self.waiting[oldest_idx]
                    del self.waiting[oldest_idx]
                    self.waiting.appendleft(aged)
                    logger.debug(
                        "PRIORITY aging: promoted %s to head after %.1fs wait",
                        aged.request_id,
                        oldest_wait,
                    )

        request = self.waiting.popleft()

        # TTFT baseline (#1265 intent): generation starts when the request
        # leaves the waiting queue, so ttft covers admission-to-insert time
        # plus prefill — not just the post-insert decode window. The
        # insert-time assignments below keep first-touch semantics: they
        # only fill the timestamp in when admission never set it.
        if request.generation_started_at is None:
            request.generation_started_at = time.monotonic()

        # DSpark owns both prefill and decode when admitted as a singleton.
        # Decide before scheduler prefill at all prompt lengths; once a
        # request takes the batch path it must stay there, even as peers finish.
        if (
            getattr(request, "_spec_prefill_deferred", None) is None
            and request.prompt_token_ids
            and request.vlm_inputs_embeds is None
        ):
            from ..speculative.auto_router import METHOD_DSPARK

            method = self._decide_spec_method(request)
            request._active_spec_method = method or None
            request._spec_prefill_deferred = False
            if method == METHOD_DSPARK:
                if not (self.running or self.prefilling or scheduled or self.waiting):
                    request._spec_prefill_deferred = True
                    logger.info(
                        "admission: dspark prefill deferred for %s (prompt=%d)",
                        request.request_id[:8],
                        request.num_prompt_tokens,
                    )
                else:
                    request._active_spec_method = "spec-disabled"
        if getattr(request, "_spec_prefill_deferred", False):
            self._ensure_batch_generator(request.sampling_params)
            now = time.monotonic()
            request.status = RequestStatus.RUNNING
            if request.generation_started_at is None:
                request.generation_started_at = now
            request.last_activity_at = now
            self.total_prompt_tokens += request.num_prompt_tokens
            self.running[request.request_id] = request
            scheduled.append(request)
            continue

        # #1606: prefix-cache metastability guard. While the hit-rate EMA is
        # below floor and the queue is deep, shed cold-prefix admissions by
        # rotating them to the back (bounded per-pass scan budget) so warm
        # requests behind a cold head still admit in this pass. Fail-open
        # caps (per-request retry, per-episode shed depth) keep the shed
        # itself from wedging the queue.
        shed_scan_budget = len(self.waiting)
        while self._admission_guard_should_shed(request):
            self.waiting.append(request)
            if shed_scan_budget <= 0:
                # Every queued request was shed — nothing admissible this
                # pass; retry on the next step() as the EMA recovers.
                request = None
                break
            shed_scan_budget -= 1
            request = self.waiting.popleft()
        if request is None:
            break

        # Cache freshness deferral: add_request registered a wait when a
        # relevant store_cache was in flight. If it is still unresolved,
        # put the request back and stop admitting so we don't read stale
        # KV state. The wait times out automatically
        # (_CACHE_FRESHNESS_WAIT_TIMEOUT_S), so admission is never blocked
        # indefinitely.
        if self._should_defer_for_cache_freshness(request):
            self.waiting.appendleft(request)
            logger.debug(
                "Deferring admission of %s: in-flight store_cache not settled",
                request.request_id,
            )
            break

        # Deferred requests (add_request skipped fetch_cache while a
        # relevant store_cache was in flight) must be prefix-prepped here,
        # now that the freshness wait has settled — otherwise fetch_cache
        # never runs and cross-request prefix reuse is silently skipped.
        # Skip resume requests (seeded prompt_cache) so externally-loaded
        # KV isn't overwritten; _prepare's own guard handles already-prepped.
        # #1299: hook-seeded requests (kv_resume re-seed in add_request)
        # still get prefix prep — the seed is often a tiny disconnect
        # checkpoint (2048 tokens) while the paged-SSD block table covers
        # the full context; _prepare upgrades the seed only when the block
        # table covers strictly more tokens.
        if (
            request.prompt_cache is None
            or request.cached_tokens == 0
            or getattr(request, "kv_resume_seeded", False)
        ):
            self._prepare_prefix_cache_for_request(request)

        # SpecPrefill: score remaining tokens on the executor thread
        # (not in add_request, which runs on the FastAPI event loop)
        self._try_specprefill_scoring(request)

        # Ensure we have a batch generator
        self._ensure_batch_generator(request.sampling_params)

        if self.batch_generator is None:
            # Put back and try again later
            self.waiting.appendleft(request)
            break

        # P2-17 (#0909 audit): guard against empty prompt (seq_len=0).
        # An empty tokens_to_process flows into BatchGenerator with
        # undefined behavior (MLX array shape mismatch / crash).
        # Reject the request with an error instead.
        if not request.prompt_token_ids:
            logger.warning(
                "Rejecting %s: empty prompt_token_ids (seq_len=0)",
                request.request_id,
            )
            self.requests.pop(request.request_id, None)
            rejected_outputs.append(
                RequestOutput(
                    request_id=request.request_id,
                    finished=True,
                    finish_reason="error",
                    error="empty_prompt",
                    error_code="empty_prompt",
                )
            )
            continue

        # Determine tokens to process and cache to use
        # Note: Don't use `remaining_tokens or prompt_token_ids` because empty list
        # is falsy in Python. For exact cache match, remaining_tokens=[] but we should
        # pass just the last token so BatchGenerator can start generation.
        if request.remaining_tokens is not None and len(request.remaining_tokens) == 0:
            # Exact cache match - pass only last token for generation kickoff
            tokens_to_process = request.prompt_token_ids[-1:]
        elif request.remaining_tokens:
            tokens_to_process = request.remaining_tokens
        else:
            tokens_to_process = request.prompt_token_ids
        cache_to_use = request.prompt_cache  # May be None

        # Validate cache before using it
        if cache_to_use is not None and not self._validate_cache(cache_to_use):
            logger.debug(
                f"Request {request.request_id}: invalid cache detected, "
                f"proceeding without cache"
            )
            cache_to_use = None
            request.prompt_cache = None
            request.cached_tokens = 0
            request.cached_prefix_tokens = 0
            request.remaining_tokens = request.prompt_token_ids
            self._prefix_cache_prepared.discard(request.request_id)
            tokens_to_process = request.prompt_token_ids
        elif cache_to_use is not None:
            restore_cache = getattr(self.model, "restore_cache", None)
            if callable(restore_cache):
                cache_to_use = restore_cache(cache_to_use)
                request.prompt_cache = cache_to_use

        # SpecPrefill requests must be alone in the batch (RoPE patching
        # affects the entire model). Also block scheduling if another
        # specprefill request is already running (offset RoPE active).
        request_is_specprefill = request.specprefill_indices is not None
        if (
            self._specprefill_active_request_id is not None
            and not request_is_specprefill
        ):
            # A specprefill request is running — defer all others until it finishes
            self.waiting.appendleft(request)
            break
        if batch_specprefill_status is None:
            batch_specprefill_status = request_is_specprefill
        elif batch_specprefill_status != request_is_specprefill:
            self.waiting.appendleft(request)
            break
        if request_is_specprefill and len(scheduled) > 0:
            # SpecPrefill request must be alone
            self.waiting.appendleft(request)
            break

        # Check VLM status homogeneity: VLM and text-only requests use
        # different prefill paths (embeddings vs token IDs)
        request_is_vlm = request.vlm_inputs_embeds is not None
        if batch_vlm_status is None:
            batch_vlm_status = request_is_vlm
        elif batch_vlm_status != request_is_vlm:
            # VLM status mismatch - defer this request to next batch
            self.waiting.appendleft(request)
            logger.debug(
                f"Deferring request {request.request_id} to next batch "
                f"(VLM status mismatch: batch={batch_vlm_status}, request={request_is_vlm})"
            )
            break

        # Check cache status homogeneity (kept for consistent prefill behavior)
        request_has_cache = cache_to_use is not None
        if batch_cache_status is None:
            batch_cache_status = request_has_cache
        elif batch_cache_status != request_has_cache:
            # Cache status mismatch - defer this request to next batch
            self.waiting.appendleft(request)
            logger.debug(
                f"Deferring request {request.request_id} to next batch "
                f"(cache status mismatch: batch={batch_cache_status}, request={request_has_cache})"
            )
            break

        # Mark as Harmony model if applicable (before think detection)
        if self._is_harmony_model:
            request.is_harmony_model = True

        # Check if prompt ends with <think> token for reasoning models.
        # Must happen before _build_sampler_and_processors so the thinking
        # budget processor can check needs_think_prefix.
        if self._detect_needs_think_prefix(request):
            request.needs_think_prefix = True

        # Per-request sampler/logits processors to avoid BatchGenerator recreation.
        sampler, logits_processors = self._build_sampler_and_processors(
            request.sampling_params, request
        )

        # Pre-flight memory guard: estimate peak memory for this request
        # and reject if it would exceed the hard limit.
        preflight_rejection = self._preflight_memory_check(request)
        if preflight_rejection is not None:
            logger.warning(
                f"Request {request.request_id} rejected by prefill "
                f"memory guard: {preflight_rejection.message}"
            )
            self._release_paged_cache_for_request(request.request_id)
            self.requests.pop(request.request_id, None)
            rejected_outputs.append(
                RequestOutput(
                    request_id=request.request_id,
                    finished=True,
                    finish_reason="error",
                    error=preflight_rejection.message,
                    error_code="prefill_memory_exceeded",
                    error_metadata={
                        "estimated_bytes": preflight_rejection.estimated_bytes,
                        "limit_bytes": preflight_rejection.limit_bytes,
                    },
                )
            )
            continue

        # L2: clamp max_tokens to the per-model KV token ceiling so a
        # request with a large max_tokens (default 65536) cannot grow KV
        # past the hard memory limit mid-decode. No-op when the plan is
        # unavailable or the request already fits. Borrowed from splash's
        # maximumContextTokens clamping.
        self.clamp_max_tokens_to_kv_ceiling(request)

        # SpecPrefill: replace tokens with selected subset and pre-fill
        # cache via sparse_prefill before inserting into BatchGenerator.
        #
        # Key design: sparse_prefill processes selected tokens (excluding
        # the last prompt token). BatchGenerator then processes the last
        # prompt token to produce generation logits. This avoids:
        #   - Double-processing the last token (Bug #2)
        #   - Off-by-one RoPE positions (Bug #1)
        #
        # Position math:
        #   sparse_prefill: N' tokens, adjustment = M - N'
        #   We subtract 1: adjustment = M - N' - 1
        #   BatchGenerator last token: pos = N' + (M - N' - 1) = M - 1
        #   First gen token: pos = (N'+1) + (M - N' - 1) = M
        if request.specprefill_indices is not None:
            tracker = get_prefill_tracker()
            model_id = os.path.basename(self.config.model_name.rstrip("/"))
            total_pp = 0
            try:
                from ..patches.specprefill import (
                    _find_attention_layers,
                    _get_attn_module,
                    _OffsetAdjustedRoPE,
                    cleanup_rope,
                    sparse_prefill,
                )

                t0 = time.monotonic()

                sp_cache = make_model_prompt_cache(self.model)
                all_tokens = tokens_to_process
                sys_count = getattr(request, "_specprefill_system_tokens", 0)

                # Register tracker entry so the dashboard shows the PP
                # indicator throughout sys + sparse prefill. Denominator
                # mirrors the last-token removal applied below so the bar
                # ends cleanly at 100%.
                sel_list_pre = request.specprefill_indices.tolist()
                m_pre = len(all_tokens) - sys_count
                n_eff = len(sel_list_pre) - (1 if (m_pre - 1) in sel_list_pre else 0)
                total_pp = sys_count + n_eff
                tracker.update(request.request_id, 0, total_pp, model_id)

                def _check_specprefill_abort(processed: int) -> None:
                    if request.request_id in self._pending_abort_ids:
                        logger.info(
                            f"SpecPrefill interrupted at {processed}/{total_pp} "
                            f"tokens: request aborted"
                        )
                        tracker.remove(request.request_id)
                        self.waiting.appendleft(request)
                        raise _PrefillAbortedError([], processed)

                # Phase 1: system prompt full prefill (if not cached)
                if sys_count > 0:
                    sys_arr = mx.array(all_tokens[:sys_count])
                    step = self.config.prefill_step_size
                    sys_processed = 0
                    spec_sparse_extra = {
                        "prompt_tokens": request.num_prompt_tokens,
                        "system_tokens": request.specprefill_system_end,
                        "conversation_tokens": request.num_prompt_tokens
                        - request.specprefill_system_end,
                        "cached_tokens": request.cached_tokens,
                        "scored_tokens": m_pre,
                        "selected_tokens": n_eff,
                        "keep_percent": round(n_eff / m_pre * 100) if m_pre > 0 else 0,
                    }
                    while sys_arr.size > step:
                        _check_specprefill_abort(sys_processed)
                        tracker.update(
                            request.request_id,
                            sys_processed,
                            total_pp,
                            model_id,
                            phase="specprefill_system",
                            detail="system prompt prefill",
                            extra=spec_sparse_extra,
                        )
                        self.model(sys_arr[:step][None], cache=sp_cache)
                        mx.eval([c.state for c in sp_cache])
                        sys_processed += step
                        _check_specprefill_abort(sys_processed)
                        tracker.update(
                            request.request_id,
                            min(sys_processed, total_pp - 1),
                            total_pp,
                            model_id,
                            phase="specprefill_system",
                            detail="system prompt prefill",
                            extra=spec_sparse_extra,
                        )
                        sys_arr = sys_arr[step:]
                        # Use _sync_and_clear_cache() instead of bare
                        # mx.clear_cache() to flush the engine stream
                        # before releasing Metal buffers.  A bare call here
                        # can race with in-flight command buffers submitted
                        # by the preceding mx.eval(), triggering the same
                        # 'completeMemory() prepare count underflow' kernel
                        # panic that #435 fixed elsewhere (#557).
                        _sync_and_clear_cache(self._stream)
                    if sys_arr.size > 0:
                        _check_specprefill_abort(sys_processed)
                        final_sys = int(sys_arr.size)
                        tracker.update(
                            request.request_id,
                            sys_processed,
                            total_pp,
                            model_id,
                            phase="specprefill_system",
                            detail="system prompt prefill",
                            extra=spec_sparse_extra,
                        )
                        self.model(sys_arr[None], cache=sp_cache)
                        mx.eval([c.state for c in sp_cache])
                        sys_processed += final_sys
                        _check_specprefill_abort(sys_processed)
                        tracker.update(
                            request.request_id,
                            min(sys_processed, total_pp - 1),
                            total_pp,
                            model_id,
                            phase="specprefill_system",
                            detail="system prompt prefill",
                            extra=spec_sparse_extra,
                        )
                    logger.info(
                        f"SpecPrefill: system prompt {sys_count} tokens full prefill"
                    )

                # Phase 2: conversation sparse prefill
                conv_tokens = all_tokens[sys_count:]
                selected = request.specprefill_indices
                M = len(conv_tokens)
                pos_offset = request.specprefill_position_offset
                last_idx = M - 1

                # Remove last token from selected set — BatchGenerator
                # will process it separately for generation kickoff.
                selected_list = selected.tolist()
                if last_idx in selected_list:
                    selected_list.remove(last_idx)
                    selected = mx.array(sorted(selected_list))

                def _sparse_progress(processed: int, total: int) -> None:
                    _check_specprefill_abort(sys_count + processed)
                    tracker.update(
                        request.request_id,
                        min(sys_count + processed, total_pp - 1),
                        total_pp,
                        model_id,
                        phase="specprefill_sparse",
                        detail="sparse target prefill",
                        extra={
                            "scored_tokens": M,
                            "selected_tokens": int(selected.shape[0]),
                            "keep_percent": (
                                round(int(selected.shape[0]) / M * 100) if M > 0 else 0
                            ),
                            "prompt_tokens": request.num_prompt_tokens,
                            "system_tokens": request.specprefill_system_end,
                            "conversation_tokens": request.num_prompt_tokens
                            - request.specprefill_system_end,
                            "cached_tokens": request.cached_tokens,
                        },
                    )

                sparse_prefill(
                    self.model,
                    conv_tokens,
                    selected,
                    sp_cache,
                    step_size=self.config.prefill_step_size,
                    position_offset=pos_offset,
                    progress_callback=_sparse_progress,
                )
                # sparse_prefill installs _OffsetAdjustedRoPE with
                # adjustment = M - N'. Subtract 1 to account for the
                # extra token BatchGenerator will process.
                for _, layer in _find_attention_layers(self.model):
                    attn = _get_attn_module(layer)
                    if (
                        attn
                        and hasattr(attn, "rope")
                        and isinstance(attn.rope, _OffsetAdjustedRoPE)
                    ):
                        attn.rope._adjustment -= 1

                N = int(selected.shape[0])
                t_prefill = time.monotonic() - t0
                total_prompt = request.num_prompt_tokens
                cached = request.cached_tokens
                logger.info(
                    f"SpecPrefill: sparse prefill {N}/{M} conv tokens in {t_prefill:.1f}s "
                    f"(total {total_prompt}, cached {cached}, "
                    f"system {sys_count} full, conv {M} sparse)"
                )

                # Set up request as if we had a prefix cache hit
                cache_to_use = sp_cache
                # Last token for generation kickoff
                tokens_to_process = all_tokens[-1:]
                self._specprefill_active_request_id = request.request_id

                # Mark spec-prefill complete (auto-removes tracker entry).
                tracker.update(request.request_id, total_pp, total_pp, model_id)

            except _PrefillAbortedError:
                cleanup_rope(self.model)
                request.specprefill_indices = None
                tracker.remove(request.request_id)
                # R-2 (#811 audit 0906): clear the specprefill admission gate
                # on failure. If this request set _specprefill_active_request_id
                # (line above) before the abort, leaving it set would block ALL
                # non-specprefill admission forever — _cleanup_specprefill only
                # runs on the normal-finish path, so the queue deadlocks.
                if self._specprefill_active_request_id == request.request_id:
                    self._specprefill_active_request_id = None
                raise
            except Exception as e:
                logger.error(f"SpecPrefill sparse prefill failed: {e}")
                cleanup_rope(self.model)
                request.specprefill_indices = None
                tracker.remove(request.request_id)
                # R-2 (#811 audit 0906): same gate-clear as the abort branch.
                if self._specprefill_active_request_id == request.request_id:
                    self._specprefill_active_request_id = None
                # Fall through to normal prefill

        # External prefill: process tokens[0:N-1] outside BatchGenerator.
        # Only the last token goes to insert() for the first decode step.
        # SpecPrefill already handled its own prefill above, so skip for those.
        if request.specprefill_indices is None and len(tokens_to_process) > 1:
            vlm_embeds = None
            if request.vlm_inputs_embeds is not None:
                vlm_embeds = (
                    request.vlm_inputs_embeds,
                    request.vlm_extra_kwargs or {},
                    request.cached_tokens,
                )

            # Chunked prefill: non-VLM prompts longer than one step are
            # spread across multiple step() calls. The first chunk is run
            # here; subsequent chunks run in _advance_chunked_prefills().
            #
            # R-21 (#811): auto-fallback to chunked even when the operator
            # left chunked_prefill=False (the default). The inline path runs
            # the whole prompt in one _do_external_prefill call, blocking
            # every running decode request for the full prompt length — tens
            # of seconds on a large prompt. Above _INLINE_PREFILL_TOKEN_LIMIT
            # tokens, force chunked so decode is interleaved. Set
            # FUSION_FORCE_INLINE_PREFILL=1 to restore the old blocking
            # behavior for benchmarking.
            _force_inline = os.environ.get("FUSION_FORCE_INLINE_PREFILL", "") == "1"
            _use_chunked = self.config.chunked_prefill or (
                not _force_inline
                and len(tokens_to_process) > _INLINE_PREFILL_TOKEN_LIMIT
            )
            # P0-paged-concurrency: when the paged-KV pool is active, force the
            # non-chunked external-prefill path. The chunked path advances
            # self.prefilling inside the SAME step() that decodes running
            # requests, so both land in the BatchGenerator's next() and
            # MergedPagedCacheView receives mixed-phase constituents (e.g.
            # offset 7 mid-prefill next to offset 46 decode) — corrupting KV.
            # Routing every prompt through _do_external_prefill (a separate
            # forward outside BatchGenerator) means BatchGenerator only ever
            # sees fully-prefilled decode-phase caches. Cost: long prompts
            # block running decode for the full prompt length (native mlx_lm
            # semantics, no interleaving). The per-row variable-step fix in
            # MergedPagedCacheView is tracked as a follow-up to restore
            # interleaving safely.
            _paged_chunked_block = (
                os.environ.get("FUSION_PAGED_CHUNKED_BLOCK", "") == "1"
            )
            if (
                _use_chunked
                and getattr(self.model, "_fusion_paged_pool", None) is not None
                and _paged_chunked_block
            ):
                _use_chunked = False
                logger.info(
                    "paged-pool active: forcing external prefill (no chunked+decode "
                    "mixed forward) for %s tokens=%d",
                    request.request_id,
                    len(tokens_to_process),
                )
            if (
                _use_chunked
                and vlm_embeds is None
                and len(tokens_to_process) > self.config.prefill_step_size + 1
            ):
                sm = self._build_state_machine(request)
                per_row_lps = list(logits_processors) if logits_processors else []
                state = self._begin_prefill(request, tokens_to_process, cache_to_use)
                state.sampler = sampler
                state.sm = sm
                state.per_row_lps = per_row_lps

                try:
                    if mixed_forward is None:
                        done = self._step_prefill_chunk(state)
                    else:
                        done = self._step_prefill_chunk(
                            state, mixed_forward=mixed_forward
                        )
                except _PrefillAbortedError:
                    raise
                except RuntimeError as e:
                    if _requeue_prefill_after_metal_kill(self, request, e):
                        continue
                    # Hard memory limit hit on the first chunk.
                    # _step_prefill_chunk updates the PrefillProgressTracker
                    # before the limit check, so without this catch the
                    # tracker entry leaks and stays in the dashboard
                    # forever (#1405). Mirrors the cleanup in
                    # _advance_chunked_prefills (d736bfd).
                    logger.error(
                        "Chunked prefill (first chunk) failed for %s: %s",
                        request.request_id,
                        e,
                    )
                    self._release_paged_cache_for_request(request.request_id)
                    self.requests.pop(request.request_id, None)
                    get_prefill_tracker().remove(request.request_id)
                    # Drop Metal cache pool buffers held by the aborted
                    # first chunk's forward / mx.eval transients.
                    _sync_and_clear_cache()
                    rejected_outputs.append(
                        RequestOutput(
                            request_id=request.request_id,
                            finished=True,
                            finish_reason="error",
                            error=str(e),
                        )
                    )
                    continue

                if done and mixed_forward is not None:
                    mixed_state = getattr(self, "_fusion_mixed_state", None)
                    if mixed_state is not None:
                        mixed_state["completed"].append((request, state))
                        mixed_state["scheduled"] = scheduled
                        continue
                if done:
                    self._emit_final_boundary_if_needed(state)
                    _sync_and_clear_cache(self._stream)
                    get_prefill_tracker().remove(request.request_id)
                    self._insert_prefilled_request(request, state, scheduled)
                else:
                    self.prefilling.append(request)
                    self._prefill_states[request.request_id] = state
                continue  # Skip normal prefill + insert path

            # Normal (non-chunked) full prefill path.
            # Assign a temporary UID so progress callbacks can map
            # uid→request_id during external prefill. Replaced by the
            # real UID returned from insert().
            temp_uid = id(request)  # unique, won't collide with BatchGenerator UIDs
            self.request_id_to_uid[request.request_id] = temp_uid
            self.uid_to_request_id[temp_uid] = request.request_id

            try:
                prefilled_cache, last_token = self._do_external_prefill(
                    request,
                    tokens_to_process,
                    cache_to_use,
                    vlm_embeds=vlm_embeds,
                )
            except RuntimeError as e:
                if _requeue_prefill_after_metal_kill(self, request, e):
                    self.uid_to_request_id.pop(temp_uid, None)
                    self.request_id_to_uid.pop(request.request_id, None)
                    continue
                # Hard memory limit hit during external prefill. Without
                # this catch, the exception bubbles up to step() and then
                # engine_core's fail_all_requests(), which pops
                # self.requests but cannot reach the PrefillProgressTracker
                # singleton, so the dashboard entry leaks across model
                # reload (#1405). Mirrors the cleanup in
                # _advance_chunked_prefills (d736bfd).
                logger.error("Prefill failed for %s: %s", request.request_id, e)
                self.uid_to_request_id.pop(temp_uid, None)
                self.request_id_to_uid.pop(request.request_id, None)
                self._release_paged_cache_for_request(request.request_id)
                self.requests.pop(request.request_id, None)
                get_prefill_tracker().remove(request.request_id)
                # Drop Metal cache pool buffers held by the aborted
                # chunk's forward / mx.eval transients.
                _sync_and_clear_cache()
                rejected_outputs.append(
                    RequestOutput(
                        request_id=request.request_id,
                        finished=True,
                        finish_reason="error",
                        error=str(e),
                    )
                )
                continue

            # Clean up temp UID mapping (use .pop() because
            # fail_all_requests may have already cleared the maps
            # if a timeout fired while _do_external_prefill was running)
            self.uid_to_request_id.pop(temp_uid, None)
            self.request_id_to_uid.pop(request.request_id, None)
            # Prefill complete: remove from progress tracker so dashboard
            # shows "generating" instead of "PP" during decode.
            get_prefill_tracker().remove(request.request_id)

            cache_to_use = prefilled_cache
            tokens_to_process = last_token

        # Capture per-request mRoPE rope_deltas for decode.
        # Prefer _captured_rope_deltas from per-request extra_kwargs
        # (set during get_input_embeddings), since the global
        # _rope_deltas may be stale when explicit position_ids are used.
        if request.vlm_inputs_embeds is not None:
            extra = request.vlm_extra_kwargs or {}
            captured = extra.get("_captured_rope_deltas")
            if captured is not None:
                if hasattr(captured, "item"):
                    request.rope_deltas = float(captured.item())
                else:
                    request.rope_deltas = float(captured)
            elif hasattr(self.model, "get_last_rope_deltas"):
                request.rope_deltas = self.model.get_last_rope_deltas()

        # Build per-request state machine for stop tokens
        sm = self._build_state_machine(request)

        # TurboQuant KV conversion applied at insert() time below,
        # after prefill completes and before BatchGenerator takes over.

        # VLM MTP routing: if a gemma4_assistant drafter is attached, run
        # an extra last-token forward to capture hidden + shared_kv_states,
        # sample the first bonus, and hand the request to a vlm_mtp
        # generator instead of BatchGenerator. Falls through on any
        # eligibility issue so other speculative paths stay intact.
        if self._vlm_mtp_drafter is not None and cache_to_use is not None:
            vlm_mtp_uid = self._route_to_vlm_mtp(
                request, cache_to_use, tokens_to_process, sampler, sm
            )
            if vlm_mtp_uid is not None:
                self.request_id_to_uid[request.request_id] = vlm_mtp_uid
                self.uid_to_request_id[vlm_mtp_uid] = request.request_id
                now = time.monotonic()
                request.batch_uid = vlm_mtp_uid
                request.status = RequestStatus.RUNNING
                _release_multimodal_tensors(request)
                if request.generation_started_at is None:
                    request.generation_started_at = now
                request.last_activity_at = now
                self.running[request.request_id] = request
                scheduled.append(request)
                self.total_prompt_tokens += request.num_prompt_tokens
                logger.debug(
                    f"Scheduled request {request.request_id} via vlm_mtp "
                    f"(uid={vlm_mtp_uid}, {request.num_prompt_tokens} prompt tokens)"
                )
                continue

        # If _route_to_vlm_mtp returned None but the request is in the
        # pending queue (batch not full yet), skip the BatchGenerator
        # fallthrough. The request will be flushed by _vlm_mtp_drain_pending
        # at the end of this _schedule_waiting loop.
        pending_queue = getattr(self, "_vlm_mtp_pending_queue", None)
        if pending_queue and any(
            p["request"].request_id == request.request_id for p in pending_queue
        ):
            continue

        # R-1 (#811 audit 0906): if the batch was full and _route_to_vlm_mtp
        # flushed immediately but that flush failed, the request was already
        # failed visibly (terminal error output pushed via
        # _vlm_mtp_failed_outputs) and removed from self.requests. Do NOT
        # fall through to BatchGenerator insert with an aborted request.
        if RequestStatus.is_finished(request.status):
            continue

        # Insert into BatchGenerator with pre-filled cache + last token.
        # BatchGenerator only handles decode from here.
        #
        # IMPORTANT: ``logits_processors`` MUST be passed as a per-row
        # list (possibly empty), never None.  mlx-lm's
        # GenerationBatch._step does ``for p in self.logits_processors[e]``
        # in any branch where ``any(self.logits_processors)`` is True
        # (e.g., heterogeneous merge with another row that has a
        # processor).  A None slot crashes that loop with
        # ``TypeError: 'NoneType' object is not iterable``, which then
        # bubbles into the engine retry loop and presents as a hang.
        # See vllm-mlx-patched commit 8d4052b for the same root cause
        # in a sibling project, and #934 for the user-visible symptom.
        # Apply TurboQuant KV cache conversion after prefill, before insert.
        # merge() blocker resolved via monkeypatches.py (BatchTurboQuantKVCache.merge).
        if (
            cache_to_use is not None
            and getattr(self, "_turboquant_kv_bits", None) is not None
            and _turboquant_eligible(self, cache_to_use)
        ):
            _tq_n = self._apply_turboquant_kv_convert(cache_to_use)
            if _tq_n > 0:
                # #1890: this request's KV is now 4-bit — flag it so the
                # response can tell the client (precision-sensitive consumers
                # like evals must be able to exclude these generations).
                bits_now = float(self._turboquant_kv_bits)
                request.kv_cache_quantized_bits = bits_now
                getattr(self, "_tq_quantized_requests", {})[
                    request.request_id
                ] = bits_now
                logger.warning(
                    "TurboQuant: request %s KV converted to %s-bit after "
                    "prefill (%d layers) — generation precision affected "
                    "(#1890)",
                    request.request_id,
                    bits_now,
                    _tq_n,
                )

        per_row_lps = list(logits_processors) if logits_processors else []
        # Seed BatchGenerator's per-row token history with the already-prefilled
        # prompt prefix (everything except the suffix handed to ``prompts``).
        # mlx-lm's BatchGenerator.insert accepts ``all_tokens`` for this; omitting
        # it leaves the sequence's token log empty, which breaks downstream
        # detokenization/stop-state that rely on the full prompt history.
        prompt_ids = request.prompt_token_ids
        seed_prefix = prompt_ids[: len(prompt_ids) - len(tokens_to_process)]
        if cache_to_use:
            logger.info(
                "sched insert request=%s cache_type=%s off=%s ncache=%d",
                request.request_id,
                type(cache_to_use[0]).__name__,
                getattr(cache_to_use[0], "offset", "?"),
                len(cache_to_use),
            )
        from .sched_batch import (
            _dflash_bind_uid,
            _dflash_prepare_request,
        )

        if request.cached_tokens > 0:
            _dflash_prepare_request(self, request, int(request.cached_tokens))
        uids = self.batch_generator.insert(
            [tokens_to_process],
            max_tokens=[request.sampling_params.max_tokens],
            caches=[cache_to_use] if cache_to_use else None,
            all_tokens=[seed_prefix],
            samplers=[sampler],
            logits_processors=[per_row_lps],
            stop_sequences=[sm],
        )

        if uids:
            _register_uid_rows(self.model, uids, [sampler], [per_row_lps])
            uid = uids[0]
            _dflash_bind_uid(self, request.request_id, uid)
            self.request_id_to_uid[request.request_id] = uid
            self.uid_to_request_id[uid] = request.request_id
            now = time.monotonic()
            request.batch_uid = uid
            request.status = RequestStatus.RUNNING
            if request.generation_started_at is None:
                request.generation_started_at = now
            request.last_activity_at = now
            self.running[request.request_id] = request
            scheduled.append(request)

            # Namespace fix (#955): store the pool-side request id (pool_N)
            # on the scheduler Request so _sync_paged_pool_active can build
            # the correct active_ids set. The pool tags blocks with pool_N
            # (from _fusion_make_cache_pool), NOT the scheduler UUID.
            # Passing UUIDs to set_active_ids left every pool request
            # evictable -> LRU reclaimed active concurrent requests.
            if cache_to_use:
                _pc_rid = getattr(cache_to_use[0], "request_id", None)
                if _pc_rid is not None:
                    request._fusion_pool_id = _pc_rid
                    request._fusion_pool_generation = getattr(
                        cache_to_use[0], "_registry_generation", None
                    )

            # CoW donor registration (mirror of _insert_prefilled_request):
            # record prefix chain-hash -> per-layer GPU phys blocks for
            # concurrent same-prefix donation. No-op when CoW is OFF.
            if cache_to_use is not None:
                try:
                    from ..custom_kernels.fusion_paged_kv import register_donor_prefix

                    pool = getattr(self.model, "_fusion_paged_pool", None)
                    bs = pool.block_size if pool is not None else 0
                    bac_name = getattr(self.block_aware_cache, "model_name", None)
                    register_donor_prefix(
                        self.model,
                        cache_to_use,
                        request.prompt_token_ids,
                        bs,
                        model_name=bac_name,
                        extra_keys=request.vlm_extra_keys_for_cache,
                    )
                except Exception as exc:
                    logger.debug(
                        "CoW register_donor_prefix skipped for %s: %s",
                        request.request_id,
                        exc,
                    )

            # Register per-UID rope_delta for mRoPE decode.
            if hasattr(self.model, "register_rope_delta"):
                self.model.register_rope_delta(uid, request.rope_deltas)

            self.total_prompt_tokens += request.num_prompt_tokens
            cache_info = (
                f", {request.cached_tokens} cached" if request.cached_tokens > 0 else ""
            )
            cache_used = "with cache" if cache_to_use else "no cache"
            logger.debug(
                f"Scheduled request {request.request_id} (uid={uid}) "
                f"with {len(tokens_to_process)} tokens to process "
                f"({request.num_prompt_tokens} total){cache_info}, {cache_used}"
            )

    # Drain any pending vlm_mtp requests (batch not full but should flush)
    if self._vlm_mtp_drafter is not None:
        from .sched_vlm_mtp_batched import _vlm_mtp_drain_pending

        lm = getattr(self.model, "_language_model", None)
        if lm is not None:
            for row in _vlm_mtp_drain_pending(self, lm, self._vlm_mtp_drafter):
                rid = row.request.request_id
                self.request_id_to_uid[rid] = row.uid
                self.uid_to_request_id[row.uid] = rid
                now = time.monotonic()
                row.request.batch_uid = row.uid
                row.request.status = RequestStatus.RUNNING
                if row.request.generation_started_at is None:
                    row.request.generation_started_at = now
                row.request.last_activity_at = now
                self.running[rid] = row.request
                scheduled.append(row.request)
                self.total_prompt_tokens += row.request.num_prompt_tokens

    return scheduled, rejected_outputs
