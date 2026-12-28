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
import gc
import logging
import math
import os
import time

import mlx.core as mx

logger = logging.getLogger(__name__)

# P2-1 stage profile (env-gated; off by default, zero cost otherwise).
_STAGE_PROF_ON = os.environ.get("FUSION_SCHED_STAGE_PROFILE") == "1"
from typing import Any

from ..patches.qwen35_lsa.repair import reset_repair_pages, set_repair_pages
from ..request import Request, RequestOutput, RequestStatus

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from ._contention import mark_decode, others_decoding, pool_shared
from .config import SchedulerOutput
from .helpers import (
    _current_fragmentation_ratio,
    _should_clear_on_fragmentation,
    _sync_and_clear_cache,
)
from .monkeypatches import (
    _bump_uid_row_epoch,
    _unregister_uid_row,
    _unregister_uid_rows_for_model,
)
from .types import (
    _PrefillAbortedError,
)

# #1429: bounded final join for store_cache workers during shutdown. The
# unbounded ThreadPoolExecutor.shutdown(wait=True) it replaces could hang
# forever on a worker blocked on a full SSD writer queue, which hung
# EngineCore.close() and killed the whole process via fatal_exit.
_STORE_CACHE_SHUTDOWN_JOIN_S: float = 20.0


def _stale_reschedule_zero_output(self, rid: str, req: Any, output: Any) -> None:
    # #1905 breaker: a request that keeps coming back to the empty-step
    # path with zero output tokens (broken checkpoint / spec path) would
    # loop forever (~200k empty steps observed on Inkling-2-Mini-oQ4e-mtp);
    # fail it visibly after the configured attempt budget instead of
    # rescheduling again. 0 = unlimited (old behavior).
    attempts = self._stale_reschedule_counts.get(rid, 0) + 1
    max_attempts = getattr(self.config, "stale_reschedule_max_attempts", 0)
    if 0 < max_attempts <= attempts:
        logger.error(
            "step(%d): request %s failed after %d stale reschedules with "
            "zero output tokens (empty batch responses); failing visibly "
            "instead of rescheduling again (#1905)",
            self._step_counter,
            rid,
            attempts,
        )
        req.status = RequestStatus.FINISHED_ABORTED
        req.batch_uid = None
        self.finished_req_ids.add(rid)
        self.requests.pop(rid, None)
        self._stale_reschedule_counts.pop(rid, None)
        output.outputs.append(
            RequestOutput(
                request_id=rid,
                finished=True,
                finish_reason="abort",
                output_token_ids=[],
                output_text="",
            )
        )
        return
    self._stale_reschedule_counts[rid] = attempts
    req.output_token_ids = []
    req.output_text = ""
    req.num_computed_tokens = 0
    req.prompt_cache = None
    req.cached_tokens = 0
    req.cached_prefix_tokens = 0
    req.remaining_tokens = req.prompt_token_ids
    self._prefix_cache_prepared.discard(rid)
    req.think_prefix_sent = False
    req.status = RequestStatus.WAITING
    req.batch_uid = None
    self.waiting.appendleft(req)
    output.outputs.append(
        RequestOutput(
            request_id=rid,
            finished=False,
            finish_reason=None,
        )
    )


def _sync_paged_pool_active(self) -> None:
    """#781: publish the batch-wide active set to the paged KV pool each step.

    ``FusionPagedKVPool.alloc_block`` evicts the LRU idle request on
    exhaustion, but only if it knows which request ids are actively
    decoding. The cache call sites (``update_and_fetch`` / ``state``
    setter) run deep inside mlx-lm's forward pass and can only see their
    own ``request_id``, so without a batch-wide active set the pool
    defaults ``active_ids={request_id}`` and could evict an actively
    decoding peer. Set the pool's active set to the current ``running``
    keys + refresh last-access so a decode step that allocates no new
    blocks does not let LRU go stale. Also installs the evict callback
    once so a reclaimed peer's dangling ``block_table`` is cleared
    fail-visible (see ``invalidate_request``).
    """
    pool = getattr(self.model, "_fusion_paged_pool", None)
    if pool is None:
        return
    try:
        if getattr(pool, "_evict_cb", None) is None:
            from ..custom_kernels.fusion_paged_kv import invalidate_request

            pool.set_evict_callback(
                lambda request_id, generation, p=pool: invalidate_request(
                    request_id, pool=p, generation=generation
                )
            )
        # Namespace fix (#955): the pool tags blocks with the per-request
        # pool id (pool_N from _fusion_make_cache_pool), NOT the scheduler
        # request_id (UUID). Passing UUIDs to set_active_ids left every
        # pool request evictable (evictable = owners - active_ids never
        # matched), so LRU eviction reclaimed ACTIVE concurrent requests
        # during the split deepcopy -> invalidate_request cleared their
        # block_table mid-deepcopy -> decode garbage. The pool_N id is
        # stored on each running request as _fusion_pool_id at insert
        # time (sched_schedule._schedule_waiting / sched_batch._insert).
        active_pool_ids: set[str] = set()
        lifecycle_requests = list(self.running.values())
        for attr in ("waiting", "prefilling"):
            pending = getattr(self, attr, None)
            if pending is None:
                continue
            lifecycle_requests.extend(
                pending.values() if isinstance(pending, dict) else pending
            )
        for req in lifecycle_requests:
            _pid = getattr(req, "_fusion_pool_id", None)
            if _pid:
                active_pool_ids.add(_pid)
        pool.set_active_ids(active_pool_ids)
        pool.touch_active()
        # D2 (audit): reclaim registry entries for requests no longer in
        # the running set (aborted/crashed/forgotten). Without this the
        # _GLOBAL_CACHE_REGISTRY leaks cache handles + pool blocks forever
        # on any request that exits without an explicit evict. Pass the
        # full active set (running keys) so sweep drops stale entries.
        from ..custom_kernels.fusion_paged_kv import sweep_active_pool

        sweep_active_pool(active_pool_ids, pool)
    except Exception as e:
        logger.debug("paged_kv pool active-sync failed: %s", e)


def step(self) -> SchedulerOutput:
    # LSA decode-time repair quota (#1707 / fusion-lsa #12): the per-request
    # `lsa_repair_pages` value travels to the attention layer through a
    # ContextVar because the attention path only sees tensors. The scheduler
    # step owns the request set, so publish the max quota of the running
    # requests here (single-stream LSA decode has exactly one). Batched
    # decode falls back to the dense path and ignores the value.
    repair = 0
    for req in self.running.values():
        value = getattr(req, "_lsa_repair_pages", 0)
        if value:
            repair = max(repair, int(value))
    token = set_repair_pages(repair)
    try:
        return self._step_impl()
    finally:
        reset_repair_pages(token)


def _step_impl(self) -> SchedulerOutput:
    output = SchedulerOutput()
    self._step_counter += 1

    self._sync_paged_pool_active()

    # --- Pure-decode fast path ---
    # When there are no waiting/prefilling requests and only 1 running request,
    # skip all scheduling, memory checks, admin snapshots, and contention
    # detection. The only work is: bg._next() + process responses.
    if (
        not self.waiting
        and not self.prefilling
        and len(self.running) == 1
        and self.batch_generator is not None
        and not self._vlm_mtp_active
        and not self._pending_abort_ids
        and not self._pending_async_removes
        and not self._pending_kv_drops
    ):
        self._pure_decode_count = getattr(self, "_pure_decode_count", 0) + 1
        if self._pure_decode_count <= 3 or self._pure_decode_count % 50 == 0:
            logger.info(
                "step(%d): pure_decode path (#%d)",
                self._step_counter,
                self._pure_decode_count,
            )
        import time as _time

        _sc_t0 = _time.perf_counter()
        _sc_out = self._step_pure_decode(output)
        _sp = getattr(self, "_selfcont_prof", None)
        if _sp is not None and _sp["n"] > 0:
            _sp["step"] += _time.perf_counter() - _sc_t0
            if _sp["n"] >= 64 and not _sp.get("dumped", False):
                _sp["dumped"] = True
                logger.info(
                    "selfcont profile: n=%d pure_decode_step=%.2fms "
                    "dspark_fn=%.2fms overhead=%.2fms/step",
                    _sp["n"],
                    _sp["step"] / _sp["n"] * 1000,
                    _sp["spec"] / _sp["n"] * 1000,
                    (_sp["step"] - _sp["spec"]) / _sp["n"] * 1000,
                )
        return _sc_out

    # --- Full step path ---
    logger.debug(
        "step(%d): waiting=%d, running=%d, prefilling=%d",
        self._step_counter,
        len(self.waiting),
        len(self.running),
        len(self.prefilling),
    )

    self._process_pending_aborts()
    self._process_pending_kv_drops()
    self._drain_pending_async_removes()
    # #2111: re-admit paused rows each step; admission (KV demand gate)
    # defers again if pressure is still high, so probing is safe.
    self._resume_paused_requests()

    if (
        self.memory_monitor is not None
        and self._step_counter % self.config.memory_check_interval == 0
    ):
        self._check_memory_pressure()

    # D2.1: proactive hot->cold demotion sweep. maybe_demote is internally
    # guarded (2s cooldown + in-progress flag + >85% utilization gate), so
    # calling every memory_check_interval is cheap when idle. Composes
    # save_block + evict_lru_blocks (both tested) — no new hot-path risk.
    if (
        self._tiered_cache_manager is not None
        and self._step_counter % self.config.memory_check_interval == 0
    ):
        try:
            self._tiered_cache_manager.maybe_demote()
        except Exception as e:
            logger.debug("tiered maybe_demote skipped: %s", e)

    try:
        # Advance in-flight chunked prefills (one chunk per request).
        # Must run before _schedule_waiting() so that completing prefills
        # are inserted into BatchGenerator before the decode step.
        self._fusion_mixed_step_count = 0
        self._fusion_mixed_decode_tokens = 0
        self._fusion_mixed_prefill_tokens = 0
        self._fusion_mixed_wall_s = 0.0
        mixed_forward = self._run_mixed_prefill_step
        # #2037: reset before the advance so stale counts from a prior step
        # never classify this step as mixed when no chunks ran.
        self._last_step_prefill_chunks = 0
        chunked_scheduled: list[Request] = []
        chunked_rejected: list[RequestOutput] = []
        scheduled_rejected: list[list[Request] | list[RequestOutput]] = []

        def schedule_prefills():
            if self.prefilling:
                self._advance_chunked_prefills(
                    chunked_scheduled,
                    chunked_rejected,
                    mixed_forward=mixed_forward,
                )
            scheduled_rejected.extend(
                self._schedule_waiting(mixed_forward=mixed_forward)
            )

        mixed_scheduling_start = time.perf_counter()
        mixed_executed = mixed_forward(schedule_prefills)
        mixed_wall_s = time.perf_counter() - mixed_scheduling_start
        self._fusion_mixed_wall_s = mixed_wall_s
        if mixed_executed is False:
            if self.prefilling:
                self._advance_chunked_prefills(chunked_scheduled, chunked_rejected)
            scheduled_rejected.extend(self._schedule_waiting())
        scheduled, rejected = scheduled_rejected
        if self._fusion_mixed_step_count:
            _prof = getattr(self, "_step_profile", None)
            if _prof is not None:
                _prof["mixed_merges"] += self._fusion_mixed_step_count
                _prof["mixed_wall_s"] += mixed_wall_s
                _prof["mixed_prefill_tokens"] += self._fusion_mixed_prefill_tokens
        # Merge chunked-prefill completions into the scheduled list.
        if chunked_scheduled:
            scheduled = chunked_scheduled + scheduled
        output.scheduled_request_ids = [r.request_id for r in scheduled]
        output.num_scheduled_tokens = sum(r.num_prompt_tokens for r in scheduled)
        if chunked_rejected:
            output.outputs.extend(chunked_rejected)
            output.has_work = True
        if rejected:
            output.outputs.extend(rejected)
            output.has_work = True
        # R-1 (#811 audit 0906): merge vlm_mtp flush-failure terminal error
        # outputs produced during _schedule_waiting (batched prefill crash).
        vlm_failed = getattr(self, "_vlm_mtp_failed_outputs", None)
        if vlm_failed:
            output.outputs.extend(vlm_failed)
            output.has_work = True
            vlm_failed.clear()

        # A deferred singleton has no BatchGenerator row. Drive it even
        # on the full path (e.g. while an old row awaits async removal).
        _session_req = None
        if self.running:
            _session_req = next(
                (
                    r
                    for r in self.running.values()
                    if getattr(r, "_spec_prefill_deferred", False)
                ),
                None,
            )
        if _session_req is not None and len(self.running) == 1:
            self._step_pure_decode(output)
        elif (
            self.batch_generator is not None or self._vlm_mtp_active
        ) and self.running:
            # next_generated() returns only generation responses (external
            # prefill is handled before insertion).
            _decode_t0 = time.perf_counter()
            # P2 mixed mode: a live self-contained session coexists with
            # batch rows. The session owns no batch row, so without an
            # explicit cycle here it starves and trips the stale
            # rescheduler (#1905 inverse). One session cycle per step,
            # then the batch generator advances below.
            if _session_req is not None:
                spec_outputs = self._selfcontained_spec_step(output, _session_req)
                if not spec_outputs:
                    self._fail_dead_spec_session(output, _session_req)
            # #173: track whether this step mixed in prefill work. Prefill-
            # contaminated step times spike the contention CV to ~100% on an
            # idle GPU (false positive). Such steps are excluded from the
            # decode-timing window below.
            _step_had_prefill = True
            if self.batch_generator is not None:
                # Fast path for pure decode: when no prompts are pending,
                # _next() returns (prompt_resp=[], gen_resp=[...]) in one
                # call — the while-True loop in next_generated() is wasted
                # overhead. Skip the generator entirely and call _next()
                # directly.
                bg = self.batch_generator
                has_pending = getattr(bg, "_prompt_batch", None) or getattr(
                    bg, "_unprocessed_sequences", None
                )
                if not has_pending:
                    # Issue #1976: honor #1528 per-request draft width on the
                    # plain singleton decode path too — the hot loop reads
                    # model._fusion_mlx_mtp_chain_k and previously only the
                    # spec-session branch ever set it, so client width
                    # overrides silently fell back to the launch default.
                    self._apply_plain_path_spec_width()
                    _, responses = bg._next()
                    self.model._fusion_mlx_mtp_chain_k = None
                    _step_had_prefill = False
                else:
                    responses = list(bg.next_generated())
                if self._fusion_mixed_step_count:
                    _step_had_prefill = True
            else:
                responses = []
            _decode_dt = time.perf_counter() - _decode_t0
            _prof = getattr(self, "_step_profile", None)
            if not _step_had_prefill:
                if _prof is not None:
                    _prof["decode_steps"] += 1
                    _prof["decode_wall_s"] += _decode_dt
            elif getattr(self, "_last_step_prefill_chunks", 0) > 0:
                # #2037: this step's decode advance shared the step with at
                # least one executed prefill chunk — count it as mixed and
                # keep its decode wall time separate from pure decode.
                if _prof is not None:
                    _prof["mixed_steps"] += 1
                    _prof["decode_delayed_wall_s"] += _decode_dt
            # #contention-pool: register this engine as decoding so sibling
            # pool engines' detectors treat our interleave as in-process,
            # not external GPU contention.
            mark_decode(id(self))
            # GPU contention detection: track decode step time in rolling
            # window and compute CV. Bimodal latency (fast ~80ms vs slow
            # ~400ms) indicates competing GPU processes.
            #
            # #173: only sample pure-decode steps. When prefill is in flight
            # _decode_dt mixes prefill+decode and CV spikes to ~100% on an
            # idle GPU - a false positive blaming the server's own long
            # prefill work on external contention.
            if not _step_had_prefill:
                self._step_time_window.append(_decode_dt)
            if len(self._step_time_window) > self._step_time_window_size:
                self._step_time_window.pop(0)
            if len(self._step_time_window) >= 8:
                _times = self._step_time_window
                _mean = sum(_times) / len(_times)
                if _mean > 0:
                    _var = sum((t - _mean) ** 2 for t in _times) / len(_times)
                    _cv = math.sqrt(_var) / _mean
                    # #contention-pool: a sibling engine decoding during the
                    # sampled span explains the CV spike (pool interleave), so
                    # this is not external contention — keep flag/gauge/warning
                    # silent to avoid blaming a non-existent GPU hog. The span
                    # covers the whole window (sum of sample times) plus a
                    # cooldown: after co-decode the GPU stays slow for seconds
                    # (power/thermal tail), so sibling-free samples right after
                    # a sibling stops are still its doing.
                    _span = sum(_times)
                    _siblings = others_decoding(id(self), window_s=_span + 15.0)
                    # CV alone trips on ordinary sub-30ms jitter (23ms mean,
                    # 5ms std = 25% CV at full speed). Real contention shows
                    # up as a multiple of the best mean this engine has hit.
                    if _mean > 0 and (
                        self._decode_baseline_dt == 0.0
                        or _mean < self._decode_baseline_dt
                    ):
                        self._decode_baseline_dt = _mean
                    _slowdown = _mean >= 3.0 * self._decode_baseline_dt
                    # Pool mode shares this process's GPU across engines for
                    # its whole lifetime, so decode jitter can never be pinned
                    # on an external process — pool marks the flag once a
                    # second engine is resident.
                    _signal = (
                        _cv > self._contention_cv_threshold
                        and _siblings == 0
                        and _slowdown
                    )
                    if _signal and pool_shared():
                        logger.debug(
                            "step(%d): contention signal suppressed (pool "
                            "shares GPU) — CV=%.1f%% mean=%.1fms",
                            self._step_counter,
                            _cv * 100,
                            _mean * 1000,
                        )
                    self._contention_detected = _signal and not pool_shared()
                    if self._contention_detected:
                        _log_step_delta = (
                            self._step_counter - self._last_contention_log_step
                        )
                        if _log_step_delta >= self._contention_log_interval:
                            self._last_contention_log_step = self._step_counter
                            logger.warning(
                                "step(%d): GPU contention detected — "
                                "decode CV=%.1f%% (mean=%.1fms, std=%.1fms, "
                                "n=%d). Competing GPU processes may cause "
                                "3-4x slowdown. Consider stopping other "
                                "MLX/GPU workloads.",
                                self._step_counter,
                                _cv * 100,
                                _mean * 1000,
                                math.sqrt(_var) * 1000,
                                len(_times),
                            )
            # Drive vlm_mtp generators alongside BatchGenerator. Order
            # matters only for log determinism; _process_batch_responses
            # is per-uid.
            if self._vlm_mtp_active:
                responses.extend(self._step_vlm_mtp())
            output.has_work = True

            if responses:
                outputs, finished_ids = self._process_batch_responses(responses)
                output.outputs.extend(outputs)
                output.finished_request_ids = finished_ids
                self._cleanup_finished(finished_ids)
                if finished_ids:
                    logger.info(
                        "step(%d): finished=%s", self._step_counter, finished_ids
                    )
            elif self.running and not scheduled:
                # Empty responses with running requests = stale.
                # Model batch cleared them silently (finished length/EOS
                # without returning a final response token). Reschedule
                # so they don't rot in running forever.
                #
                # Skip when we just scheduled requests: the first decode
                # step after insert() may return empty gen_responses
                # because prefill just completed and the batch generator
                # hasn't produced a generation token yet. This is normal,
                # not stale — the next step will produce responses.
                logger.warning(
                    "step(%d): empty responses with %d running requests — "
                    "rescheduling as stale",
                    self._step_counter,
                    len(self.running),
                )
                for rid in list(self.running.keys()):
                    req = self.running.get(rid)
                    if req is not None and getattr(
                        req, "_spec_prefill_deferred", False
                    ):
                        # P2 mixed mode: a deferred session request is
                        # driven by its own session cycle, not by the
                        # batch generator. An empty bg response says
                        # nothing about it — leave it in running.
                        continue
                    req = self.running.pop(rid)
                    # Clean up UID mapping so re-insert gets fresh state
                    old_uid = self.request_id_to_uid.pop(rid, None)
                    if old_uid is not None:
                        self.uid_to_request_id.pop(old_uid, None)
                    # P2-13 (#0909 audit): if the request already generated
                    # output tokens, do NOT wipe them and re-prefill from
                    # scratch — that would send duplicate content to the
                    # client. Instead, finalize the request with whatever
                    # output it has. Only reset+reschedule requests that
                    # have produced zero output tokens (genuinely stale).
                    if req.output_token_ids:
                        # Already has output — finalize instead of reschedule
                        self._stale_reschedule_counts.pop(rid, None)
                        max_tok = 0
                        try:
                            max_tok = int(req.max_tokens) if req.max_tokens else 0
                        except (TypeError, ValueError):
                            max_tok = 0
                        finish_reason = (
                            "length"
                            if max_tok and len(req.output_token_ids) >= max_tok
                            else "stop"
                        )
                        req.status = (
                            RequestStatus.FINISHED_LENGTH_CAPPED
                            if finish_reason == "length"
                            else RequestStatus.FINISHED_STOPPED
                        )
                        req.batch_uid = None
                        self.finished_req_ids.add(rid)
                        self.requests.pop(rid, None)
                        logger.info(
                            "step(%d): finalizing %s with %d output tokens "
                            "(empty batch response, avoiding duplicate reschedule)",
                            self._step_counter,
                            rid,
                            len(req.output_token_ids),
                        )
                        output.outputs.append(
                            RequestOutput(
                                request_id=rid,
                                finished=True,
                                finish_reason=finish_reason,
                                output_token_ids=req.output_token_ids,
                                output_text=req.output_text,
                            )
                        )
                        continue
                    # No output yet — safe to reschedule from scratch.
                    # #1905: a dspark-deferred request carries no scheduler
                    # KV; re-admitting it with the deferral flag intact
                    # sends it straight back to running with no prefill, so
                    # the batch generator returns nothing and this stale
                    # loop spins forever. Clear the deferral so the next
                    # admission runs the normal prefill path, then the
                    # #1905 breaker (#1907) bounds any remaining loop.
                    req._spec_prefill_deferred = False
                    _stale_reschedule_zero_output(self, rid, req, output)

                # Periodic Metal allocator cleanup during long decodes.
                # mx.random.categorical inside the sampler allocates a
                # tiny scalar via gumbel → uniform on every call.
                # fusion-mlx ships its own non-compiled sampler
                # (fusion_mlx/utils/sampling.py) so that RNG state actually
                # advances in the server, but the trade-off is that
                # those scalars accumulate in the IOGPU residency set
                # — macOS aborts at ~4096 entries. Long contexts
                # (50k+) decoding thousands of tokens hit that limit
                # mid-stream. Synchronise the generation stream first
                # so any in-flight Metal command buffer that still
                # references buffers we're about to drop has
                # completed; the allocator only releases pool entries
                # whose ref count is zero, but the sync guarantees
                # there is no race window. Decode-only path —
                # next_generated() returns nothing during prefill, so
                # we never disrupt prefill activation buffers.
                self._tokens_since_clear_cache += len(responses)
                if self._tokens_since_clear_cache >= self.config.decode_clear_interval:
                    frag = _current_fragmentation_ratio()
                    cache_mem = mx.get_cache_memory()
                    cache_threshold = self._periodic_clear_threshold_bytes()
                    if cache_mem > cache_threshold * 2 or (
                        _should_clear_on_fragmentation(frag)
                        and cache_mem > cache_threshold
                    ):
                        _sync_and_clear_cache(self._stream)
                    else:
                        logger.debug(
                            "step(%d): skipping clear_cache — frag=%.2f cache_mem=%dMB threshold=%dMB",
                            self._step_counter,
                            frag,
                            cache_mem // (1024 * 1024),
                            cache_threshold // (1024 * 1024),
                        )
                    self._tokens_since_clear_cache = 0

    except _PrefillAbortedError as e:
        # Prefill was interrupted by a pending abort.
        # BatchGenerator is in an inconsistent state (partial
        # prefill), so reset it entirely. Pending aborts will
        # be processed at the start of the next step().
        # Only unregister the aborted UIDs — clearing ALL model
        # rows would leave other running requests with no UID
        # mapping, causing permanent hangs (P0-03).
        if e.aborted_uids:
            for uid in e.aborted_uids:
                _unregister_uid_row(self.model, uid)
        else:
            _unregister_uid_rows_for_model(self.model)
        # The generator is discarded and surviving requests will be
        # re-inserted under a new generator whose uid counter restarts
        # at 0. Invalidate registry entries from this epoch so a
        # recycled uid can never realign from a dead request's state.
        _bump_uid_row_epoch()
        self.batch_generator = None
        self._current_sampler_params = None
        self._boundary_cache_snapshots.clear()
        if self._boundary_snapshot_store is not None:
            self._boundary_snapshot_store.cleanup_all()
        self._boundary_snapshot_required = None
        # Only reschedule the aborted requests, not the entire
        # batch — innocent requests should keep decoding.
        if e.aborted_uids:
            rescheduled_any = False
            for uid in e.aborted_uids:
                rid = self.uid_to_request_id.get(uid)
                if rid and rid in self.running:
                    req = self.running.pop(rid)
                    req.status = RequestStatus.WAITING
                    req.batch_uid = None
                    self.waiting.append(req)
                    logger.debug("Rescheduled aborted uid=%d rid=%s", uid, rid)
                    rescheduled_any = True
            if not rescheduled_any:
                self._reschedule_running_requests()
        else:
            self._reschedule_running_requests()

    except (TypeError, AttributeError) as e:
        if self._is_cache_corruption_error(e):
            import traceback

            logger.warning(
                f"Cache corruption detected: {e}, clearing cache and re-prefilling..."
            )
            logger.debug(f"Cache corruption traceback:\n{traceback.format_exc()}")
            # Full reset: clear batch generator, all caches, VLM state
            self._recover_from_cache_error()
            # Reschedule requests for re-prefill from scratch.
            # Requests exceeding max corruption retries are failed.
            failed_ids = self._reschedule_running_requests(is_corruption=True)
            for rid in failed_ids:
                output.outputs.append(
                    RequestOutput(
                        request_id=rid,
                        finished=True,
                        finish_reason="error",
                        error=(f"Cache corruption not recoverable after retries: {e}"),
                    )
                )
                output.finished_request_ids.add(rid)
        else:
            raise

    except OverflowError as e:
        if self._is_generation_overflow_error(e):
            self._handle_generation_overflow(output)
            return output
        raise

    except Exception as e:
        import traceback

        logger.error(f"Error in batch generation step: {e}\n{traceback.format_exc()}")
        raise

    # Clear finished tracking for next step
    self.finished_req_ids = set()

    # Periodic Metal cache cleanup
    should_clear = self._should_periodic_clear_cache()
    # Deferred post-completion cleanup: fire once the step counter reaches
    # the target set by _cleanup_finished() (#435, #557).
    if (
        self._deferred_clear_at is not None
        and self._step_counter >= self._deferred_clear_at
    ):
        should_clear = True
        self._deferred_clear_at = None
    if should_clear:
        frag = _current_fragmentation_ratio()
        cache_mem = mx.get_cache_memory()
        cache_threshold = self._periodic_clear_threshold_bytes()
        if _should_clear_on_fragmentation(frag) and cache_mem > cache_threshold:
            _sync_and_clear_cache(self._stream)
            # #76: gc.collect() is stop-the-world and stalls the Metal command
            # queue when tied to the step counter. Tie it to actual memory
            # pressure (the cache-clear path) instead of firing every
            # gc_cleanup_interval steps regardless of demand.
            if self.config.gc_cleanup_interval > 0:
                gc.collect()
        else:
            logger.debug(
                "step(%d): skipping periodic clear_cache — frag=%.2f cache_mem=%dMB threshold=%dMB",
                self._step_counter,
                frag,
                cache_mem // (1024 * 1024),
                cache_threshold // (1024 * 1024),
            )
    if self._step_counter % self.config.admin_snapshot_interval == 0:
        self._publish_admin_snapshot()

    return output


def _apply_plain_path_spec_width(self) -> bool:
    # Issue #1976: honor #1528 per-request draft width on the plain
    # singleton decode path too — the MTP hot loop reads
    # model._fusion_mlx_mtp_chain_k and previously only the spec-session
    # branch ever set it, so client width overrides silently fell back to
    # the launch default. Singleton-only: a batched mix of widths falls
    # back to the server default (attr cleared to avoid staleness).
    _width_req = next(iter(self.running.values())) if len(self.running) == 1 else None
    _override_k = getattr(
        getattr(_width_req, "sampling_params", None),
        "spec_draft_tokens",
        None,
    )
    self.model._fusion_mlx_mtp_chain_k = (
        max(1, min(4, int(_override_k))) if _override_k is not None else None
    )
    if _override_k:
        logger.info(
            "step(%d): per-request spec override draft_tokens=%s for %s",
            self._step_counter,
            _override_k,
            getattr(_width_req, "request_id", "?")[:8],
        )
    return bool(_override_k)


def _publish_admin_snapshot(self) -> None:
    """Atomically publish a fresh admin-visible snapshot.

    Called from step() on the engine thread, where running/waiting are
    not concurrently mutated. The admin endpoint reads the reference via
    snapshot_for_admin() and never iterates the live structures.
    """
    self._admin_snapshot = {
        "running_by_id": dict(self.running),
        "waiting": list(self.waiting),
    }


def snapshot_for_admin(self) -> dict[str, Any]:
    """Return the most recently published admin snapshot.

    Reference read is GIL-atomic; the dict itself is no longer mutated
    after publication. May be one step stale, which is fine for dashboard
    polling.
    """
    return self._admin_snapshot


def get_request(self, request_id: str) -> Request | None:
    """Get a request by ID."""
    return self.requests.get(request_id)


def remove_finished_request(self, request_id: str) -> Request | None:
    """Remove a finished request from tracking."""
    return self.requests.pop(request_id, None)


def get_stats(self) -> dict[str, Any]:
    """Get scheduler statistics."""
    stats = {
        "num_waiting": len(self.waiting),
        "num_prefilling": len(self.prefilling),
        "num_running": len(self.running),
        "num_requests_processed": self.num_requests_processed,
        "total_prompt_tokens": self.total_prompt_tokens,
        "total_completion_tokens": self.total_completion_tokens,
        "gpu_contention_detected": self._contention_detected,
    }
    if self._step_time_window:
        _times = self._step_time_window
        _mean = sum(_times) / len(_times)
        if _mean > 0 and len(_times) >= 2:
            _var = sum((t - _mean) ** 2 for t in _times) / len(_times)
            _cv = math.sqrt(_var) / _mean
            stats["decode_step_time_ms"] = round(_mean * 1000, 1)
            stats["decode_step_cv_pct"] = round(_cv * 100, 1)
        else:
            stats["decode_step_time_ms"] = round(_mean * 1000, 1)
            stats["decode_step_cv_pct"] = 0.0
    # Include cache stats
    if self.block_aware_cache is not None:
        stats["ssd_cache"] = self.block_aware_cache.get_stats()
    # #1606: metastability guard state + lifetime shed counter.
    stats["admission_guard"] = self._admission_guard_stats()
    stats["admission_guard_shed_total"] = self._admission_guard_shed_total
    return stats


def get_cache_stats(self) -> dict[str, Any] | None:
    """Get cache statistics."""
    if self.block_aware_cache is not None:
        return self.block_aware_cache.get_stats()
    return None


def _fail_dead_spec_session(self, output: SchedulerOutput, request) -> None:
    # A deferred request has no scheduler KV to fall back on, so a dead
    # self-contained session cannot resume on the batch path. Fail visibly
    # and release the slot so the next waiting request can be admitted.
    logger.error(
        "step(%d): selfcontained spec session dead for %s with "
        "deferred prefill - failing the request (no scheduler KV)",
        self._step_counter,
        request.request_id[:8],
    )
    output.outputs.append(
        RequestOutput(
            request_id=request.request_id,
            finished=True,
            finish_reason="error",
            error="dspark session failed (prefill was deferred)",
        )
    )
    output.has_work = True
    finished_ids = {request.request_id}
    output.finished_request_ids.update(finished_ids)
    _close_spec_session(self, request.request_id)
    self._cleanup_finished(finished_ids)


def _step_pure_decode(self, output: SchedulerOutput) -> SchedulerOutput:
    """Fast path for single-request pure decode.

    Skips all scheduling, memory checks, admin snapshots, contention
    detection, and periodic cleanup. Only runs the model forward pass
    and processes the response. This path is ~2ms faster than the full
    step() for a typical 90ms decode step.
    """
    bg = self.batch_generator
    # P2-1 stage profile: env-gated per-stage wall accumulation. Off by
    # default (FUSION_SCHED_STAGE_PROFILE=1); zero cost otherwise.
    if _STAGE_PROF_ON and getattr(self, "_stage_prof", None) is None:
        self._stage_prof = {
            "n": 0,
            "pre": 0.0,
            "fwd": 0.0,
            "proc": 0.0,
            "spec": 0.0,
            "cache": 0.0,
            "total": 0.0,
        }
    _stage_prof_on = getattr(self, "_stage_prof", None) is not None
    _t_stage = time.perf_counter() if _stage_prof_on else 0.0
    _t_total0 = _t_stage
    # Router-driven per-request spec decision (#431 Step 2). Decided once at
    # the first pure-decode step; fixed for the request lifetime. mtp runs
    # inside bg._next() on its own eligibility, so a non-mtp choice must
    # suppress mtp this step or the forward pass steals the step and the
    # post-forward heuristic bails via last_step_was_mtp.
    request = next(iter(self.running.values()))
    if request._active_spec_method is None:
        request._active_spec_method = self._decide_spec_method(request)
    from ..speculative.auto_router import METHOD_MTP

    if _stage_prof_on:
        _prof_sp = self._stage_prof
        _prof_sp["pre"] += time.perf_counter() - _t_stage
        _t_stage = time.perf_counter()

    if getattr(request, "_spec_prefill_deferred", False):
        # Only admission can grant DSpark ownership of the full token stream.
        # A request with scheduler KV must never switch to DSpark mid-stream.
        import time as _time

        _sc0 = _time.perf_counter()
        self._selfcont_prof = getattr(self, "_selfcont_prof", None) or {
            "n": 0,
            "step": 0.0,
            "spec": 0.0,
        }
        spec_outputs = self._selfcontained_spec_step(output, request)
        _sc1 = _time.perf_counter()
        _sp = self._selfcont_prof
        _sp["n"] += 1
        _sp["spec"] += _sc1 - _sc0
        if spec_outputs:
            return output
        # No scheduler KV exists to fall back on. Fail and release the
        # singleton slot so the next waiting request can be admitted.
        self._fail_dead_spec_session(output, request)
        return output

    suppress_mtp = request._active_spec_method not in (METHOD_MTP, "")
    self.model._fusion_mlx_mtp_suppressed = suppress_mtp
    # #1528: per-request speculative draft width. Applied on the
    # single-request pure-decode path only — the chain-K verify round is
    # singleton-owned, so a batched mix of widths falls back to the server
    # default. Cleared in the finally below (same lifetime as suppression).
    override_k = getattr(request.sampling_params, "spec_draft_tokens", None)
    self.model._fusion_mlx_mtp_chain_k = (
        max(1, min(4, int(override_k))) if override_k else None
    )
    if override_k:
        logger.info(
            "step(%d): per-request spec override draft_tokens=%s for %s",
            self._step_counter,
            override_k,
            request.request_id[:8],
        )
    # Time the regular decode forward. bg._next() syncs internally (tolist
    # in the patched step), so this is real GPU time, not dispatch time.
    # Consumed by ngram_spec dynamic break-even (T_verify / T_decode).
    _decode_t0 = time.perf_counter()
    try:
        with mx.stream(self._stream):
            _, responses = bg._next()
    except _PrefillAbortedError as e:
        # Abort during a pending-prefill step: tear down the inconsistent
        # BatchGenerator and reschedule running requests for re-prefill.
        # Mirrors the full step() _PrefillAbortedError handler.
        # Only unregister aborted UIDs (P0-03).
        if e.aborted_uids:
            for uid in e.aborted_uids:
                _unregister_uid_row(self.model, uid)
        else:
            _unregister_uid_rows_for_model(self.model)
        # Same epoch invalidation as the step() abort handler above:
        # the discarded generator's registry entries must not serve a
        # recycled uid in the replacement generator.
        _bump_uid_row_epoch()
        self.batch_generator = None
        self._current_sampler_params = None
        self._boundary_cache_snapshots.clear()
        if self._boundary_snapshot_store is not None:
            self._boundary_snapshot_store.cleanup_all()
        self._boundary_snapshot_required = None
        if e.aborted_uids:
            rescheduled_any = False
            for uid in e.aborted_uids:
                rid = self.uid_to_request_id.get(uid)
                if rid and rid in self.running:
                    req = self.running.pop(rid)
                    req.status = RequestStatus.WAITING
                    req.batch_uid = None
                    self.waiting.append(req)
                    logger.debug("Rescheduled aborted uid=%d rid=%s", uid, rid)
                    rescheduled_any = True
            if not rescheduled_any:
                self._reschedule_running_requests()
        else:
            self._reschedule_running_requests()
        return output
    except OverflowError as e:
        if self._is_generation_overflow_error(e):
            self._handle_generation_overflow(output)
            return output
        raise
    finally:
        self.model._fusion_mlx_mtp_suppressed = False
        self.model._fusion_mlx_mtp_chain_k = None
    self._last_decode_dt = time.perf_counter() - _decode_t0
    if _stage_prof_on:
        _prof_sp = self._stage_prof
        _prof_sp["fwd"] += time.perf_counter() - _t_stage
        _t_stage = time.perf_counter()
    _prof = getattr(self, "_step_profile", None)
    if _prof is not None:
        _prof["decode_steps"] += 1
        _prof["decode_wall_s"] += self._last_decode_dt
    # #contention-pool: steady-state decode also runs through this fast path,
    # so mark it too — otherwise a sibling engine decoding here is invisible
    # to the registry and the contention gate fires on pool interleave.
    mark_decode(id(self))

    if not responses:
        return output

    output.has_work = True
    outputs, finished_ids = self._process_batch_responses(responses)
    if _stage_prof_on:
        _prof_sp = self._stage_prof
        _prof_sp["proc"] += time.perf_counter() - _t_stage
        _t_stage = time.perf_counter()
    output.outputs.extend(outputs)
    output.finished_request_ids = finished_ids

    if finished_ids:
        self._cleanup_finished(finished_ids)
        logger.info("step(%d): finished=%s", self._step_counter, finished_ids)
    else:
        # Speculative decode: after regular step produces one token,
        # try to draft and verify additional tokens via n-gram matching
        spec_outputs = self._try_spec_decode(responses, output)
        if spec_outputs:
            output.outputs.extend(spec_outputs)
            # Check if spec decode finished the request
            for so in spec_outputs:
                if so.finished and so.request_id not in finished_ids:
                    finished_ids.add(so.request_id)
            if finished_ids:
                self._cleanup_finished(finished_ids)
                logger.info(
                    "step(%d): spec_finished=%s", self._step_counter, finished_ids
                )
    if _stage_prof_on:
        _prof_sp = self._stage_prof
        _prof_sp["spec"] += time.perf_counter() - _t_stage
        _t_stage = time.perf_counter()

    # Decode-phase cache clear. The MLX buffer pool accumulates freed
    # intermediates (attention scores, MLP activations) that are not
    # released to the OS until mx.clear_cache() runs. For large models
    # (27B+), the pool grows >70GB before the old 16384-token interval
    # fired, causing jetsam OOM kills. Two triggers:
    #  1. Token-count interval (decode_clear_interval, default 256)
    #  2. Memory-pressure early clear: if cache_memory exceeds the
    #     periodic threshold, clear immediately regardless of count.
    if self._tokens_since_clear_cache is not None:
        self._tokens_since_clear_cache += len(responses)
        _cache_mem = mx.get_cache_memory()
        _cache_threshold = self._periodic_clear_threshold_bytes()
        if (
            self._tokens_since_clear_cache >= self.config.decode_clear_interval
            or _cache_mem > _cache_threshold
        ):
            _sync_and_clear_cache(self._stream)
            self._tokens_since_clear_cache = 0
            self._last_mlx_active_memory_bytes = int(mx.get_active_memory())

    if _stage_prof_on:
        _prof_sp = self._stage_prof
        _prof_sp["cache"] += time.perf_counter() - _t_stage
        _prof_sp["total"] += time.perf_counter() - _t_total0
        _prof_sp["n"] += 1
        if _prof_sp["n"] % 128 == 0:
            n = _prof_sp["n"]
            _m = {k: round(v / n * 1000.0, 3) for k, v in _prof_sp.items() if k != "n"}
            # GPU health probe: fixed 1024x1024 matmul, syncs, reports raw
            # dispatch+exec wall in the server process (clock/pressure check).
            _pa = mx.zeros((1024, 1024)) + 1
            _pb = mx.zeros((1024, 1024)) + 1
            _t_probe = time.perf_counter()
            _pc = _pa @ _pb
            mx.eval(_pc)
            _m["gpu_probe_ms"] = round((time.perf_counter() - _t_probe) * 1000.0, 3)
            logger.info("sched_stage_profile: n=%d ms/step %s", n, _m)

    return output


def _close_spec_session(scheduler, request_id: str):
    """Close dspark spec session for a finished request.

    DSpark's self-contained generator holds Metal buffers (draft/target
    caches, hidden states, attention intermediates) that are NOT freed
    until the generator's finally block runs. Without explicit close,
    stale sessions accumulate in _sessions and their buffers persist
    across requests, causing progressive throughput degradation.
    DFlash2 is now in-target (no sessions) — its drafter state is
    per-scheduler, reset on new request, no cleanup needed here.
    """
    dspark_state = getattr(scheduler, "_dspark_spec_state", None)
    if dspark_state is not None:
        dspark_state.remove_session(request_id)
    inkling2_state = getattr(scheduler, "_inkling2_dspark_state", None)
    if inkling2_state is not None:
        # The oMLX-backend inkling2 generator is self-contained: the
        # scheduler never runs its verify cycles, so per-session stats
        # would log cycles=0/accepted=0 while the request actually ran
        # ~100 cycles. Harvest the per-cycle accept/depth history the
        # generator accumulated (reset at each stream start) before the
        # session is removed.
        runtime = getattr(scheduler, "_inkling2_dspark_runtime", None)
        gen = getattr(runtime, "generator", None) if runtime is not None else None
        accepts = getattr(gen, "cycle_accepts", None)
        depths = getattr(gen, "cycle_depths", None)
        if accepts and depths:
            for accepted, proposed in zip(accepts, depths):
                inkling2_state.record_result(request_id, accepted, proposed)
        inkling2_state.remove_session(request_id)


def _selfcontained_spec_step(self, output: SchedulerOutput, request) -> list:
    """Pure-decode step driven entirely by a self-contained spec generator
    (dspark only). The generator owns propose+verify against its own
    target copy; this pulls accepted tokens and emits them WITHOUT running
    the scheduler forward (which would double-emit + double-compute).
    Returns [] when the session yielded nothing - caller falls back to the
    normal decode path for the rest of the request."""
    from .spec_decode import dspark_spec_step

    request_id = request.request_id
    if (
        self._dspark_runtime is None
        and getattr(self, "_inkling2_dspark_runtime", None) is not None
    ):
        from .spec_decode import inkling2_spec_step

        try:
            result = inkling2_spec_step(self, output, None, request_id)
        except Exception as e:
            logger.warning(
                "selfcontained inkling2 spec step failed for %s: %s; falling "
                "back to normal decode for the rest of this request",
                request_id[:8],
                e,
            )
            return []
        if not result:
            return []
        output.has_work = True
        output.outputs.extend(result)
        finished_ids = {so.request_id for so in result if so.finished}
        if finished_ids:
            output.finished_request_ids = finished_ids
            for fid in finished_ids:
                _close_spec_session(self, fid)
            self._cleanup_finished(finished_ids)
            logger.info(
                "step(%d): inkling2_spec_finished=%s", self._step_counter, finished_ids
            )
        return result
    try:
        result = dspark_spec_step(self, output, None, request_id)
    except Exception as e:
        logger.warning(
            "selfcontained spec step failed for %s: %s; falling back to "
            "normal decode for the rest of this request",
            request_id[:8],
            e,
        )
        return []
    if not result:
        return []
    output.has_work = True
    output.outputs.extend(result)
    finished_ids = {so.request_id for so in result if so.finished}
    if finished_ids:
        output.finished_request_ids = finished_ids
        for fid in finished_ids:
            _close_spec_session(self, fid)
        self._cleanup_finished(finished_ids)
        logger.info("step(%d): spec_finished=%s", self._step_counter, finished_ids)
    return result


def _loaded_spec_methods(self) -> dict[str, bool]:
    from ..patches.mlx_lm_mtp.batch_generator import _model_mtp_decode_enabled
    from ..speculative.per_request_route import loaded_methods

    # #1730: the MTP decode marker can live on the inner language_model
    # rather than the wrapper — probe both via the shared helper so the
    # decide path sees the same truth the live eligibility gate sees.
    def _loaded_mtp_flag(model: Any) -> bool:
        try:
            return bool(_model_mtp_decode_enabled(model))
        except Exception as exc:
            logger.warning("MTP decode flag probe failed: %s", exc)
            return False

    eagle3_loaded = (
        self._spec_decode_state is not None
        and self._spec_decode_state.draft_model is not None
        and type(self._spec_decode_state.draft_model).__name__ == "Eagle3Speculator"
    )
    medusa_loaded = (
        self._spec_decode_state is not None
        and self._spec_decode_state.draft_model is not None
        and type(self._spec_decode_state.draft_model).__name__ == "MedusaSpeculator"
    )
    return loaded_methods(
        suffix=self._ngram_spec_state is not None,
        eagle3=eagle3_loaded,
        dflash=self._dflash_runtime is not None,
        dflash2=getattr(self, "_dflash2_runtime", None) is not None,
        dspark=self._dspark_runtime is not None
        or getattr(self, "_inkling2_dspark_runtime", None) is not None,
        dspine=getattr(self, "_dspine_runtime", None) is not None,
        mtp=_loaded_mtp_flag(self.model),
        medusa=medusa_loaded,
    )


def _grammar_constrained(request) -> bool:
    params = getattr(request, "sampling_params", None)
    return getattr(params, "compiled_grammar", None) is not None


def _decide_spec_method(self, request) -> str:
    from ..model_auto_config import _detect_family_from_path
    from ..speculative.auto_router import METHOD_MTP as _METHOD_MTP
    from ..speculative.mtp.generator import mtp_grammar_compose_enabled
    from ..speculative.per_request_route import (
        prompt_repeat_ratio,
        select_active_method,
    )

    # #1441: grammar-constrained requests get no heuristic spec method. The
    # sentinel is truthy (sticky: no re-decide) but matches no dispatch
    # branch, which also keeps the self-contained dspark branch in
    # _step_pure_decode away from this request.
    #
    # #1730 (GaaD): exception — when the MTP vendored path is loaded, force
    # METHOD_MTP so grammar-constrained requests speculate with matcher-
    # driven masking (generator refuses non-llguidance matchers by raising,
    # and FUSION_MLX_MTP_GRAMMAR=0 restores the blanket disable).
    if _grammar_constrained(request):
        if mtp_grammar_compose_enabled() and self._loaded_spec_methods().get("mtp"):
            logger.info(
                "Spec method MTP forced for %s: grammar-constrained "
                "request with GaaD compose (#1730)",
                request.request_id,
            )
            return _METHOD_MTP
        logger.info(
            "Spec decode disabled for %s: grammar-constrained request (#1441)",
            request.request_id,
        )
        return "spec-disabled"

    if getattr(self.model, "_omlx_drafter", None) is not None:
        return _METHOD_MTP

    loaded = self._loaded_spec_methods()
    model_name = getattr(self.config, "model_name", "") or ""
    model_family = _detect_family_from_path(model_name)
    if model_family is None:
        # Path-pattern detection misses local/renamed checkpoint dirs
        # (#1792 rig: ".../models/model-src"). The loaded model's own
        # model_type is authoritative - the family gates router rules
        # (e.g. the inkling2 dspark repetition-signal policy), so a
        # silent None disables them for exactly the models that need them.
        model_type = getattr(self.model, "model_type", None) or getattr(
            getattr(self.model, "config", None), "model_type", None
        )
        if model_type in ("inkling2_loop", "inkling2"):
            model_family = "inkling2_loop"
    is_recurrent = False
    if (
        self._spec_decode_state is not None
        and self._spec_decode_state.draft_model is not None
    ):
        pass
    feedback = getattr(self, "_last_spec_feedback", None)
    fb_method, fb_rate = feedback if feedback else (None, None)
    # #1610: bucketed acceptance for the previous method in this request's
    # expected output bucket (max_tokens known) or the last realized bucket.
    # Empty cell -> (None, None) -> router falls back to scalar hysteresis.
    bucket_rate = None
    bucket_idx = None
    try:
        from ..speculative.accept_buckets import get_accept_buckets

        bucket_rate, bucket_idx = get_accept_buckets().route_rate(
            fb_method, getattr(request, "max_tokens", None)
        )
    except Exception:
        logger.debug("spec-route bucket rate lookup failed (non-fatal)", exc_info=True)
    method = select_active_method(
        request.num_prompt_tokens,
        loaded,
        max_tokens=getattr(request, "max_tokens", None),
        recent_accept_rate=fb_rate,
        current_method=fb_method,
        has_mtp=loaded["mtp"],
        model_family=model_family,
        is_recurrent=is_recurrent,
        bucket_accept_rate=bucket_rate,
        output_bucket=bucket_idx,
        prompt_repeat_ratio=prompt_repeat_ratio(
            getattr(request, "prompt_token_ids", None)
        ),
    )
    return method or ""


def _try_spec_decode(
    self, responses: list, output: SchedulerOutput
) -> list[RequestOutput]:
    """Try speculative decode after a regular decode step.

    Tries n-gram spec decode first (CPU-side, zero GPU overhead),
    then falls back to draft-model spec decode if available.
    """
    if len(self.running) != 1:
        return []
    if len(responses) != 1:
        return []

    if output.finished_request_ids:
        return []

    resp = responses[0]
    if resp.finish_reason is not None:
        return []

    current_token = resp.token
    request_id = self.uid_to_request_id.get(resp.uid)
    if request_id is None:
        return []

    request = self.running.get(request_id)
    if request is None or request.is_finished():
        return []

    # #1441: grammar-constrained requests must never take the heuristic spec
    # paths below. Every one of them (n-gram/_verify_drafts, eagle3, medusa,
    # dflash, dflash2, dspark, draft-model) verifies drafts with a raw argmax
    # over the target's UNMASKED logits and emits the accepted tokens without
    # running logits_processors or GrammarConstraintProcessor.accept_token(),
    # so the bitmap never sees those tokens and the matcher desyncs from the
    # emitted stream: invented schema fields, fused keys, degenerate loops.
    # MTP is exempt - it runs inside bg._next() and bails on grammar
    # processors there (_has_grammar_processors), so it never gets here.
    if _grammar_constrained(request):
        # #1730 (GaaD): with the MTP vendored path loaded and compose
        # enabled, grammar requests route to METHOD_MTP so the generator
        # drives the matcher directly (mask -> argmax -> consume,
        # forced-token splice). Decided once, same stickiness as the
        # heuristic router; the heuristic branches below match no
        # METHOD_MTP case so they fall through harmlessly. Without the
        # compose, keep the #1441 blanket disable.
        from ..speculative.auto_router import METHOD_MTP as _METHOD_MTP

        if request._active_spec_method is None:
            from ..speculative.mtp.generator import mtp_grammar_compose_enabled

            if mtp_grammar_compose_enabled() and self._loaded_spec_methods().get("mtp"):
                request._active_spec_method = _METHOD_MTP
                logger.info(
                    "Spec method MTP forced for %s: grammar-constrained "
                    "request with GaaD compose (#1730)",
                    request.request_id,
                )
            else:
                request._active_spec_method = "spec-disabled"
        if request._active_spec_method != _METHOD_MTP:
            return []

    if self._vlm_mtp_active:
        return []
    # Standard mtp owns this decode step (verify+accept ran inside
    # bg._next()). Running suffix/dflash/dspark/draft on top would
    # double-spec and corrupt cache state. Bail so the per-step mtp flag
    # drives mtp<->suffix per-request routing when both are loaded.
    from ..patches.mlx_lm_mtp import last_step_was_mtp

    if last_step_was_mtp(self.batch_generator):
        return []

    # Per-request spec method routing (#431 Step 2). Decide method on first
    # pure-decode step if not yet decided.
    from ..speculative.auto_router import (
        METHOD_DFLASH,
        METHOD_DFLASH2,
        METHOD_DSPINE,
        METHOD_EAGLE3,
        METHOD_MEDUSA,
        METHOD_NGRAM,
    )

    # #spec-route-flood: sentinel check must be `is None`, not truthiness.
    # When no method is loaded _decide_spec_method returns "" (falsy), so a
    # truthiness guard re-decided — and re-logged "no spec method loaded" —
    # on EVERY decode step instead of once per request.
    if request._active_spec_method is None:
        request._active_spec_method = self._decide_spec_method(request)

    # Output-parser sessions conflict with n-gram spec decode (token-level
    # n-gram matching can't handle parser-managed token streams) but are
    # compatible with eagle3/dflash/dspark which use draft models.
    method = request._active_spec_method or ""
    if method == METHOD_NGRAM and request_id in self._output_parser_sessions:
        return []

    if self._pending_abort_ids:
        return []

    # Router-driven dispatch (#431 Step 2): run only the method the router
    # chose for this request (decided once at first pure-decode step). No
    # fall-through among heuristic methods - the router picked one, running a
    # second would double-spec. Draft-model (not router-controlled) stays as
    # a fallback when the chosen heuristic produced no output this step.
    if method == METHOD_NGRAM and self._ngram_spec_state is not None:
        from .ngram_spec import ngram_spec_step

        result = ngram_spec_step(self, output, current_token, request_id)
        if result:
            return result
    elif (
        method in (METHOD_EAGLE3, METHOD_MEDUSA) and self._spec_decode_state is not None
    ):
        from .spec_decode import spec_decode_step

        result = spec_decode_step(self, output, current_token, request_id)
        if result:
            return result
    elif method == METHOD_DFLASH and self._dflash_runtime is not None:
        from .spec_decode import dflash_spec_step

        result = dflash_spec_step(self, output, current_token, request_id)
        if result:
            return result
    elif (
        method == METHOD_DFLASH2 and getattr(self, "_dflash2_runtime", None) is not None
    ):
        from .spec_decode import dflash2_spec_step

        result = dflash2_spec_step(self, output, current_token, request_id)
        if result:
            return result
    elif method == METHOD_DSPINE and getattr(self, "_dspine_runtime", None) is not None:
        from .spec_decode import dspine_spec_step

        result = dspine_spec_step(self, output, current_token, request_id)
        if result:
            return result
    # METHOD_MTP (handled inside bg._next) and "" (no method) fall through.

    # Draft-model spec decode (GPU-side, requires loaded draft model) - not
    # router-controlled; kept as fallback after the chosen heuristic. Skip
    # when the router already picked a draft-model method (eagle3/medusa):
    # that branch above already called spec_decode_step, and re-calling it
    # here double-counts steps and re-reads a stale capture.
    if (
        method not in (METHOD_EAGLE3, METHOD_MEDUSA)
        and self._spec_decode_state is not None
        and self._spec_decode_state.draft_model is not None
    ):
        from .spec_decode import spec_decode_step

        return spec_decode_step(self, output, current_token, request_id)

    return []


def reset(self) -> None:
    """Reset the scheduler state."""
    # Drain any pending deferred aborts
    self._pending_abort_ids.clear()

    # Abort all requests directly (reset is synchronous)
    for request_id in list(self.requests.keys()):
        self._do_abort_request(request_id)

    self.waiting.clear()
    self.prefilling.clear()
    self._prefill_states.clear()
    self.running.clear()
    self.requests.clear()
    self.finished_req_ids.clear()
    _unregister_uid_rows_for_model(self.model)
    self.request_id_to_uid.clear()
    self.uid_to_request_id.clear()
    # Async store_cache bookkeeping. shutdown() drains these before us,
    # but clear here too so reset() is safe to call standalone (e.g. tests
    # or recovery paths) without leaking Request refs through stale futures.
    self._pending_async_removes.clear()
    self._inflight_store_futures.clear()
    self.batch_generator = None
    self._current_sampler_params = None
    self._boundary_cache_snapshots.clear()
    if self._boundary_snapshot_store is not None:
        self._boundary_snapshot_store.cleanup_all()
    self._boundary_snapshot_required = None

    # Reset GPU contention detection state
    self._step_time_window.clear()
    self._decode_baseline_dt = 0.0
    self._contention_detected = False
    self._last_contention_log_step = 0

    # Clear caches
    if self.block_aware_cache is not None:
        self.block_aware_cache.clear()
    self._cache_rate_tracker.clear()

    # Clear detokenizers
    self._request_detokenizers.clear()

    # Clear protocol-specific output parser sessions
    self._output_parser_sessions.clear()

    # Cancel any pending deferred Metal cache clear
    self._deferred_clear_at = None


def deep_reset(self) -> None:
    """
    Deep reset that clears ALL cache state including model-level caches.

    This is more aggressive than reset() and should be used when
    switching engines or recovering from errors.
    """
    # Standard reset first
    self.reset()

    # Clear any model-level cache state
    # MLX models may have internal cache references
    if hasattr(self.model, "cache"):
        self.model.cache = None

    # Some MLX models store cache in layers
    if hasattr(self.model, "layers"):
        for layer in self.model.layers:
            if hasattr(layer, "cache"):
                layer.cache = None
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "cache"):
                layer.self_attn.cache = None

    # Release model and tokenizer references for GC
    self.model = None
    self.tokenizer = None

    # Release all cache-related references for GC
    self.paged_cache_manager = None
    self.block_aware_cache = None
    self.memory_monitor = None
    # #2143: join the boundary-snapshot writer threads before dropping the
    # store — deep_reset previously leaked one idle daemon thread per
    # scheduler instance (engine reloads accumulated them in CI dumps).
    store = getattr(self, "_boundary_snapshot_store", None)
    if store is not None:
        store.shutdown()
    self._boundary_snapshot_store = None

    # Release speculative-decode drafter state so drafter weights are not
    # retained across engine switches (#1052).
    # #1051: uninstall HiddenStateCapture BEFORE dropping _spec_decode_state.
    # The capture middleware replaces target-model layers with wrappers that
    # hold back-references to the original layers + captured mx.array tensors.
    # Without uninstall(), setting _spec_decode_state=None orphaned the
    # HiddenStateCapture (still holding _original_layers + _captured +
    # _prefill_captured Metal tensors) with no reachable uninstall path —
    # the wrappers stayed in model.model.layers until the model was GC'd,
    # and captured hidden tensors (hidden_size x seq_len) leaked on Metal.
    spec_state = getattr(self, "_spec_decode_state", None)
    if spec_state is not None:
        hc = getattr(spec_state, "hidden_capture", None)
        if hc is not None and getattr(hc, "installed", False):
            try:
                hc.uninstall()
            except Exception:
                logger.debug(
                    "deep_reset: hidden_capture uninstall failed",
                    exc_info=True,
                )
    inkling2_state = getattr(self, "_inkling2_dspark_state", None)
    if inkling2_state is not None:
        inkling2_state.close_sessions()
        self._inkling2_dspark_state = None
        del inkling2_state
    for attr in (
        "_inkling2_dspark_runtime",
        "_spec_decode_state",
        "_specprefill_draft_model",
        "_vlm_mtp_drafter",
        "_dflash_runtime",
        "_draft_prefix_cache",
    ):
        if hasattr(self, attr):
            setattr(self, attr, None)

    # Force garbage collection + Metal cache clear of any lingering weights.
    import gc

    gc.collect()
    mx.clear_cache()

    logger.info("Deep reset completed - all caches cleared")


def mark_closing(self) -> None:
    # #1429: called by EngineCore.close() before teardown so the step thread
    # stops writing disconnect KV checkpoints it is about to have waited on.
    self._closing = True


def shutdown(self) -> None:
    """
    Graceful shutdown.

    Flushes hot cache to SSD and closes the background writer.
    paged SSD cache files are NOT cleared to allow reuse on reload.
    """
    self._closing = True
    logger.info("Scheduler shutdown initiated...")
    # Stop the TP step watchdog before any join/drain (it os._exit()s on
    # a stale heartbeat — shutdown housekeeping must not trip it).
    if (
        getattr(self, "tp_driver", None) is not None
        and self.tp_driver.watchdog is not None
    ):
        self.tp_driver.watchdog.stop()
    # The store-cache gate is a non-blocking counter (#1496), so there is
    # no step-thread caller to wake here. Inflight futures are drained
    # below before the executor is joined.
    # Wait for any inflight async store_cache futures + drain pending
    # batch_generator removes so the writer thread / underlying paged SSD
    # cache see all blocks before close().
    writer_still_active = False
    if self._store_cache_executor is not None:
        try:
            inflight = list(self._inflight_store_futures.values())
            not_done: set = set()
            if inflight:
                logger.info(
                    "Waiting for %d inflight async store_cache future(s)...",
                    len(inflight),
                )
                # E-15 (#811): capture not_done. A bare wait() followed by
                # shutdown(wait=False) + paged_ssd_cache_manager.close() can
                # close the SSD file descriptors while a still-running writer
                # worker writes to them -> silent corruption (swallowed by the
                # broad except below). We must know whether the writer is still
                # active so we can join it before close.
                _done, not_done = concurrent.futures.wait(inflight, timeout=30.0)
            self._drain_pending_async_removes()
            if not_done:
                # Futures still running after the 30s budget. Give the writer
                # a short final join window so it finishes its current block
                # before we close the SSD layer; a stuck worker is bounded by
                # this second cap rather than hanging shutdown indefinitely.
                logger.warning(
                    "store_cache: %d future(s) still running after 30s wait; "
                    "joining executor (bounded to %.0fs) before SSD close",
                    len(not_done),
                    _STORE_CACHE_SHUTDOWN_JOIN_S,
                )
                # #1429: shutdown(wait=True) has NO timeout. A worker blocked
                # on a full SSD writer queue (paged_ssd_cache._try_queue_write)
                # hung it forever, which in turn hung EngineCore.close() and
                # triggered the process-wide fatal_exit. Bounded wait instead.
                self._store_cache_executor.shutdown(wait=False, cancel_futures=True)
                _done2, still_running = concurrent.futures.wait(
                    not_done, timeout=_STORE_CACHE_SHUTDOWN_JOIN_S
                )
                if still_running:
                    writer_still_active = True
                    logger.critical(
                        "store_cache: %d worker(s) STILL running %.0fs after the "
                        "queue drained; skipping paged SSD close so a live writer "
                        "cannot corrupt block files (fds left open)",
                        len(still_running),
                        _STORE_CACHE_SHUTDOWN_JOIN_S,
                    )
            else:
                # All futures completed — no live writer, safe to skip the
                # blocking join. cancel_futures clears any queued-but-unstarted
                # tasks so they cannot start writing after SSD close.
                self._store_cache_executor.shutdown(wait=False, cancel_futures=True)
            # Final drain after executor join. All workers are now done,
            # so any entries still in _pending_async_removes (skipped by
            # the first drain because their future hadn't completed yet)
            # are guaranteed drainable here. Without this, slow worker
            # finishes between the 30s wait timeout and shutdown(wait=True)
            # would leave KV cache references pinned on Request objects.
            self._drain_pending_async_removes()
        except Exception as e:
            logger.warning(f"Async store_cache shutdown error: {e}")
        self._store_cache_executor = None
        self._store_cache_gate = None
    if self.paged_ssd_cache_manager is not None:
        if writer_still_active:
            logger.warning(
                "paged SSD cache manager left open: store_cache writer still active"
            )
        else:
            self.paged_ssd_cache_manager.close()
        self.paged_ssd_cache_manager = None
    logger.info("Scheduler shutdown completed")


def _is_generation_overflow_error(self, error: BaseException) -> bool:
    """Classify an error as the MLX __next_prime generation overflow.

    The ngram-spec / sampler prime sieve raises OverflowError("__next_prime
    overflow") when token-id magnitudes overflow prime selection (observed
    with degenerate token ids). Only that exact shape is a recoverable
    generation overflow; other OverflowErrors (e.g. integer conversion)
    and other exception types are not.
    """
    return isinstance(error, OverflowError) and "__next_prime" in str(error)


def _handle_generation_overflow(self, output: SchedulerOutput) -> None:
    logger.warning(
        "step(%d): generation overflow (__next_prime) - recovering, running=%d",
        self._step_counter,
        len(self.running),
    )
    self.batch_generator = None
    self._current_sampler_params = None
    self._boundary_cache_snapshots.clear()
    if self._boundary_snapshot_store is not None:
        self._boundary_snapshot_store.cleanup_all()
    self._boundary_snapshot_required = None
    _unregister_uid_rows_for_model(self.model)

    max_overflow_retries = 1
    for rid in list(self.running.keys()):
        req = self.running.pop(rid)
        old_uid = self.request_id_to_uid.pop(rid, None)
        if old_uid is not None:
            self.uid_to_request_id.pop(old_uid, None)

        if req.generation_overflow_retries < max_overflow_retries:
            req.generation_overflow_retries += 1
            req.output_token_ids = []
            req.output_text = ""
            req.num_computed_tokens = 0
            req.prompt_cache = None
            req.cached_tokens = 0
            req.cached_prefix_tokens = 0
            req.remaining_tokens = req.prompt_token_ids
            self._prefix_cache_prepared.discard(rid)
            req.think_prefix_sent = False
            req.status = RequestStatus.WAITING
            req.batch_uid = None
            self.waiting.append(req)
            self._generation_overflow_recovery_ids.add(rid)
            logger.info(
                "step(%d): rescheduled %s for serial overflow retry (attempt %d)",
                self._step_counter,
                rid,
                req.generation_overflow_retries,
            )
        else:
            output.outputs.append(
                RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="error",
                    error="Generation overflow not recoverable after retries",
                )
            )
            output.finished_request_ids.add(rid)
            self.requests.pop(rid, None)
            self._generation_overflow_recovery_ids.discard(rid)
            logger.warning(
                "step(%d): failed %s - generation overflow not recoverable after %d retry/retries",
                self._step_counter,
                rid,
                req.generation_overflow_retries,
            )
    output.has_work = True
