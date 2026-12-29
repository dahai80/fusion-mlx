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
import os
import time
from typing import Any

logger = logging.getLogger(__name__)


def _host_copy_logprobs(value):
    # #1756: copy logprob vectors to host numpy on the producing thread.
    # See the RequestOutput construction below for the cross-thread
    # stream-event rationale.
    if value is None:
        return None
    if isinstance(value, list):
        return [_host_copy_logprobs(v) for v in value]
    try:
        import mlx.core as mx
    except Exception:
        return value
    if isinstance(value, mx.array):
        import numpy as np

        # bfloat16 has no numpy equivalent (PEP 3118 "not a valid buffer
        # format") — promote to float32 before the host copy.
        if value.dtype != mx.float32:
            value = value.astype(mx.float32)
        return np.array(value, copy=True)
    return value


def _is_near_tie_greedy_stop(request, finish_reason) -> bool:
    # #1690: greedy (temperature=0) requests whose stop fires after 0-1
    # output tokens match the near-tie first-token-EOS signature.
    if finish_reason != "stop":
        return False
    if request.num_output_tokens > 1:
        return False
    sp = request.sampling_params
    return getattr(sp, "temperature", None) == 0.0


def _model_label(path: str) -> str:
    # The scheduler only knows the resolved load path, which for an HF cache
    # entry is ``.../models--org--name/snapshots/<sha>``. The basename is a
    # commit hash, which makes the completion summary useless for per-model
    # triage, so walk back to the repo directory and rebuild ``org/name``.
    if not path:
        return ""
    cleaned = path.rstrip("/")
    for part in reversed(cleaned.split(os.sep)):
        if part.startswith("models--"):
            owner, sep, name = part[len("models--") :].partition("--")
            return f"{owner}/{name}" if sep else owner
    return os.path.basename(cleaned)


def _log_completion_summary(request, output, model_name=""):
    """Log Ollama-style request completion summary."""
    prompt_tokens = output.prompt_tokens
    completion_tokens = output.completion_tokens
    cached_tokens = output.cached_tokens
    finish_reason = output.finish_reason or "unknown"

    # Calculate timing (#1265): ttft = time TO the first token (queue wait
    # + prefill), not time SINCE it — the old now-minus-first_token_at
    # formula reported the decode window as ttft and collapsed prompt_eval
    # toward 0.0 ms/token on long prefills. Prefill rates divide by the
    # tokens actually prefill'd (prompt minus KV-resume cache hits).
    now = time.monotonic()
    total_time = (now - request.arrival_time) if request.arrival_time else 0
    gen_start = request.generation_started_at or request.arrival_time
    gen_time = now - gen_start
    ttft = max(0.0, request.first_token_at - gen_start) if request.first_token_at else 0

    # Token-per-second (Ollama style: ms/token)
    prefill_tokens = max(prompt_tokens - cached_tokens, 1)
    prompt_ms_per_token = (ttft * 1000 / prefill_tokens) if ttft > 0 else 0
    completion_ms_per_token = (
        ((gen_time - ttft) * 1000 / max(completion_tokens - 1, 1))
        if gen_time > ttft
        else 0
    )
    prompt_tps = (prefill_tokens / ttft) if ttft > 0 else 0
    completion_tps = (
        (completion_tokens / max(gen_time - ttft, 0.001)) if gen_time > ttft else 0
    )
    # #1717: arrival->scheduler-insert wait, surfaced separately from ttft
    # (ttft only covers gen_start->first token and hides executor queue time).
    _qw = queue_wait_seconds(request)
    queue_wait = _qw if _qw is not None else 0.0

    logger.info(
        "| completed | model=%s | prompt_tokens=%d | completion_tokens=%d | "
        "cached_tokens=%d | ttft=%.2fs | prompt_eval=%.1fms/token | "
        "completion_eval=%.1fms/token | prompt_tps=%.1f | completion_tps=%.1f | "
        "total=%.1fs | queue_wait=%.2fs | finish=%s",
        model_name,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        ttft,
        prompt_ms_per_token,
        completion_ms_per_token,
        prompt_tps,
        completion_tps,
        total_time,
        queue_wait,
        finish_reason,
    )


import mlx.core as mx

from ..exceptions import is_cache_corruption_error
from ..prefill_progress import get_prefill_tracker
from ..request import RequestOutput, RequestStatus, queue_wait_seconds

# #1717: log the arrival->insert queue wait when it exceeds this many
# seconds. Diagnostic only.
_QUEUE_WAIT_LOG_S = 1.0

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .helpers import (
    _safe_sync_stream,
)
from .monkeypatches import _unregister_uid_row, _unregister_uid_rows_for_model


def _process_batch_responses(
    self, responses: list[Any]
) -> tuple[list[RequestOutput], set[str]]:
    """
    Process responses from BatchGenerator.

    Args:
        responses: List of BatchGenerator.Response objects

    Returns:
        Tuple of (outputs, finished_request_ids)
    """
    outputs = []
    finished_ids = set()

    step_now = time.monotonic()
    for response in responses:
        request_id = self.uid_to_request_id.get(response.uid)
        if request_id is None:
            continue

        # P3 (#811): a deferred abort may be pending for this request while
        # the in-flight step's _next() already produced a token for it. The
        # engine's abort_request() has already pushed a finished "abort"
        # marker into the output collector; emitting this stray token after
        # it appends a post-abort token (overwriting finish_reason in
        # aggregate mode, or leaking a dangling chunk in stream mode).
        # Drop the response here — _do_abort_request runs at the next step
        # start and reaps the running entry.
        if request_id in self._pending_abort_ids:
            continue

        request = self.running.get(request_id)
        if request is None:
            continue

        request.last_activity_at = step_now

        # Release VLM embeddings after first decode token (prefill is done)
        if request.vlm_inputs_embeds is not None:
            request.vlm_inputs_embeds = None
            request.vlm_extra_kwargs = None

        # Check finish reason first - don't include EOS token in output
        # (following mlx-lm's batch_generate behavior)
        is_stop = response.finish_reason == "stop"
        is_length = response.finish_reason == "length"
        is_finished = response.finish_reason is not None

        # Only append token if not stopping due to EOS token
        new_text = ""

        # Check if this request uses a protocol-specific output parser
        parser_session = self._get_output_parser_session(request_id)

        if parser_session is not None and not is_stop:
            parser_result = parser_session.process_token(response.token)
            new_text = parser_result.stream_text
            if parser_result.visible_text:
                request.output_text += parser_result.visible_text

            # Parser-defined stop token can override finish reason
            if parser_result.is_stop and not is_finished:
                is_finished = True
                is_stop = True
                response.finish_reason = "stop"

            should_record_token = (
                parser_result.record_token
                if parser_result.record_token is not None
                else not is_stop
            )
            if should_record_token:
                request.append_output_token(response.token)

        elif not is_stop:
            # Standard processing without a protocol parser
            request.append_output_token(response.token)

            # Decode the new token using streaming detokenizer for proper UTF-8 handling
            detokenizer = self._get_detokenizer(request_id)
            if detokenizer is not None:
                detokenizer.add_token(response.token)
                new_text = detokenizer.last_segment
            else:
                # Fallback to single-token decode
                new_text = self.tokenizer.decode([response.token])

            # Text-level stop-string fallback. Catches BPE edge cases
            # where the tokenized stop sequence does not match the
            # model's actual output tokens (e.g. " delta" vs "delta").
            # Only scans the tail to keep cost O(stop_len) per step.
            stop_strs = request.sampling_params.stop or []
            if stop_strs and not is_finished and detokenizer is not None:
                full_text = detokenizer.text
                prev_len = len(full_text) - len(new_text)
                for ss in stop_strs:
                    if not ss:
                        continue
                    scan_start = max(0, prev_len - len(ss) + 1)
                    idx_in_tail = full_text.find(ss, scan_start)
                    if idx_in_tail < 0:
                        continue
                    is_finished = True
                    is_stop = True
                    response.finish_reason = "stop"
                    if idx_in_tail >= prev_len:
                        new_text = new_text[: idx_in_tail - prev_len]
                    else:
                        new_text = ""
                    break

        # Prepend <think> tag for first chunk if this is a reasoning model
        # (skip when a protocol parser already manages reasoning formatting)
        if parser_session is None and getattr(request, "needs_think_prefix", False):
            if not getattr(request, "think_prefix_sent", False):
                think_tag = getattr(self.tokenizer, "think_start", "<think>")
                new_text = think_tag + "\n" + new_text
                request.think_prefix_sent = True

        # Immediately discard logprobs if not requested to free memory (~800KB per response)
        # This prevents accumulation of large MLX arrays during streaming
        if (
            hasattr(response, "logprobs")
            and response.logprobs is not None
            and not request.sampling_params.logprobs
        ):
            response.logprobs = None

        # Track first token arrival time
        if request.first_token_at is None and request.num_output_tokens >= 1:
            request.first_token_at = time.monotonic()
            # #1717: surface the arrival->insert queue wait separately from
            # TTFT. TTFT starts at generation start, so time spent waiting for
            # the single-worker executor to become free (in-flight step under
            # GPU contention) was invisible. One-time log per request.
            _queue_wait = queue_wait_seconds(request)
            if _queue_wait is not None and _queue_wait > _QUEUE_WAIT_LOG_S:
                logger.info(
                    "Request %s queue wait %.1fs (arrival->scheduler insert, "
                    "#1717); ttft-from-gen-start excludes it",
                    request_id,
                    _queue_wait,
                )

        # Create output — skip O(N) output_token_ids copy for streaming;
        # only materialize the full list when the request finishes.
        # G-6 (#0912 audit): propagate TTFT so the API usage layer can
        # report it instead of returning null. ttft = time from generation
        # start to first token; requires both timestamps present.
        _ttft_val = None
        _gen_duration = None
        if request.first_token_at is not None:
            _gen_start = request.generation_started_at or request.arrival_time
            if _gen_start is not None and request.first_token_at >= _gen_start:
                _ttft_val = request.first_token_at - _gen_start
        # RFC-012 stage 1a (#1915): decode wall-clock (generation start ->
        # finish) surfaced per request; None = unknown, never a guess.
        if is_finished and request.generation_started_at is not None:
            _gen_end = request.last_activity_at or time.monotonic()
            if _gen_end >= request.generation_started_at:
                _gen_duration = _gen_end - request.generation_started_at
        output = RequestOutput(
            request_id=request_id,
            new_token_ids=[response.token] if not is_stop else [],
            new_text=new_text,
            output_token_ids=list(request.output_token_ids) if is_finished else None,
            prompt_tokens=request.num_prompt_tokens,
            completion_tokens=request.num_output_tokens,
            cached_tokens=request.cached_tokens,
            cached_prefix_tokens=getattr(request, "cached_prefix_tokens", 0),
            prefix_id=getattr(request, "prefix_id", None),
            cache_namespace=getattr(request, "cache_namespace", "default"),
            # RFC-012 stage 1a (#1915): per-request cache provenance label.
            cache_source=getattr(request, "cache_source", "") or "",
            generation_duration_s=_gen_duration,
            # #1756: copy the per-token logprob vectors to host numpy HERE,
            # on the scheduler thread that produced them. The vectors are
            # lazy mx.arrays tied to this thread's stream; consuming one
            # from the API thread later raises "There is no Stream(gpu, N)
            # in current thread" (cross-thread consumption has no fix on
            # the consumer side — set_default_device does not satisfy the
            # producer's stream events).
            logprobs=_host_copy_logprobs(getattr(response, "logprobs", None)),
            time_to_first_token=_ttft_val,
        )

        if not is_finished:
            self._maybe_capture_boundary_snapshot(request, response.uid)

        # Handle finished requests
        if is_finished:
            if is_stop:
                request.set_finished(RequestStatus.FINISHED_STOPPED)
            elif is_length:
                request.set_finished(RequestStatus.FINISHED_LENGTH_CAPPED)

            output.finished = True
            output.finish_reason = response.finish_reason
            finished_ids.add(request_id)

            # Ollama-style completion summary. The model id makes a mixed
            # pool log readable: without it, per-model throughput triage
            # means cross-referencing the request id against the entry log.
            _model_name = _model_label(
                getattr(getattr(self, "config", None), "model_name", "")
            )
            _log_completion_summary(request, output, _model_name)

            # #1898: server-side per-request usage audit (third-party token
            # accounting; client self-reports are unreliable). Best-effort.
            try:
                from ..usage_audit import audit_from_completion_summary

                audit_from_completion_summary(request, output, _model_name)
            except Exception:
                logger.debug("usage audit hook failed", exc_info=True)

            if parser_session is not None:
                final_result = parser_session.finalize()
                if final_result.stream_text:
                    output.new_text += final_result.stream_text
                if final_result.visible_text:
                    request.output_text += final_result.visible_text
                if final_result.output_text_prefix:
                    request.output_text = (
                        final_result.output_text_prefix + request.output_text
                    )
                if final_result.tool_calls:
                    output.tool_calls = final_result.tool_calls
                if final_result.finish_reason:
                    output.finish_reason = final_result.finish_reason
                output.output_text = request.output_text
            else:
                # Standard finalization without a protocol parser
                # Finalize detokenizer to flush any remaining bytes
                detokenizer = self._get_detokenizer(request_id)
                if detokenizer is not None:
                    detokenizer.finalize()
                    final_segment = detokenizer.last_segment
                    if final_segment:
                        output.new_text += final_segment

                # Decode full output
                output.output_text = self.tokenizer.decode(request.output_token_ids)
                request.output_text = output.output_text

                # Trim accumulated output text at the first stop string
                # match so non-streaming responses do not include the
                # stop sequence itself (matches OpenAI semantics).
                if is_stop:
                    stop_strs = request.sampling_params.stop or []
                    for ss in stop_strs:
                        if not ss:
                            continue
                        cut = output.output_text.find(ss)
                        if cut >= 0:
                            output.output_text = output.output_text[:cut]
                            request.output_text = output.output_text
                            break

            # Extract cache for future reuse.
            # In the new API, prompt_cache is a direct value (not callable).
            raw_cache = getattr(response, "prompt_cache", None)
            if raw_cache is not None:
                try:
                    # SpecPrefill: sparse KV data can't be stored in
                    # paged cache (hash mismatch with full token IDs).
                    if request.specprefill_indices is not None:
                        raw_cache = None

                    # For paged cache, extract actual tensor states
                    # This allows cache to survive BatchGenerator recreation
                    elif self.block_aware_cache is not None:
                        extracted_cache, model_cache_config = (
                            self._extract_cache_states(raw_cache)
                        )
                        if extracted_cache:
                            request._extracted_cache = extracted_cache
                            request._model_cache_config = model_cache_config
                            logger.info(
                                f"Extracted {len(extracted_cache)} layer states "
                                f"from {len(raw_cache)} live caches "
                                f"for request {request_id}"
                            )
                    else:
                        # Standard cache stores object references
                        request._extracted_cache = raw_cache
                        request._model_cache_config = None
                except Exception as e:
                    logger.debug(f"Failed to extract cache for {request_id}: {e}")

            self.total_completion_tokens += request.num_output_tokens
            self.num_requests_processed += 1

            logger.info(
                "Request %s finished: %s, %d tokens",
                request_id,
                response.finish_reason,
                request.num_output_tokens,
            )
            if _is_near_tie_greedy_stop(request, response.finish_reason):
                # #1690: near-tie greedy first-token EOS produces an empty
                # 1-token response. Loud diagnostic so operators can tell
                # model behavior apart from a serving-path bug; setting
                # min_tokens (per request or --default-min-tokens)
                # suppresses it.
                sp = request.sampling_params
                logger.warning(
                    "Request %s stopped after %d output token(s) "
                    "(temperature=0, min_tokens=%s) — likely near-tie "
                    "greedy EOS at step 0 (#1690); set min_tokens to "
                    "suppress",
                    request_id,
                    request.num_output_tokens,
                    getattr(sp, "min_tokens", None),
                )
            logger.debug(
                f"Request {request_id} finished: {response.finish_reason}, "
                f"{request.num_output_tokens} tokens"
            )
            logger.log(
                5, "Request %s generated text:\n%s", request_id, output.output_text
            )

        outputs.append(output)

    return outputs, finished_ids


def _release_paged_cache_for_request(self, request_id: str) -> None:
    """Drop a request's paged-cache footprint on rejection paths.

    ``add_request`` routes through ``block_aware_cache.fetch_cache``
    which records the request in ``_request_tables`` and increments
    ref counts on every prefix-matched paged-cache block. The normal
    completion path releases that state in ``_cleanup_finished``;
    the prefill-rejection paths in ``_advance_chunked_prefills`` /
    ``_schedule_waiting`` must do the same or rejected requests
    leak block refs (pinning the paged cache and compounding the
    very memory pressure that triggered the rejection) and orphan
    ``_request_tables`` entries.
    """
    if self.block_aware_cache is not None:
        self.block_aware_cache.release_cache(request_id)
    elif self.paged_cache_manager is not None:
        self.paged_cache_manager.delete_block_table(request_id)

    request = self.requests.get(request_id)
    if request is not None:
        self._free_paged_pool_cache(request)


def _free_paged_pool_cache(self, request) -> int:
    prompt_cache = getattr(request, "prompt_cache", None)
    from fusion_mlx.custom_kernels.paged_kv_pool import (
        FusionPagedRequestCache,
    )

    extracted_cache = getattr(request, "_extracted_cache", None)
    extracted_pool_handles = [
        c for c in extracted_cache or [] if isinstance(c, FusionPagedRequestCache)
    ]
    if extracted_pool_handles:
        prompt_cache = extracted_cache

    freed = 0
    if self is None:
        # Standalone test/legacy cleanup has no scheduler-scoped pool id;
        # these handles have no same-id registry ownership to fence.
        for c in prompt_cache or []:
            if isinstance(c, FusionPagedRequestCache):
                try:
                    freed += c.free_all()
                except Exception as e:
                    logger.warning("paged_kv standalone pool free failed: %s", e)
        return freed
    pool = getattr(self.model, "_fusion_paged_pool", None)
    pool_id = getattr(request, "_fusion_pool_id", None)
    generation = getattr(request, "_fusion_pool_generation", None)
    if generation is None and prompt_cache:
        handles = [c for c in prompt_cache if isinstance(c, FusionPagedRequestCache)]
        generations = {
            getattr(c, "_registry_generation", None)
            for c in handles
            if c.pool is pool and c.request_id == pool_id
        }
        if len(generations) == 1:
            generation = generations.pop()
    # The admission generation is authoritative. A stale prompt_cache may
    # reference a later same-id registration, so completion must never use
    # raw per-handle free_all() or adopt the registry's current generation.
    if pool is not None and pool_id:
        try:
            from fusion_mlx.custom_kernels.fusion_paged_kv import (
                release_pool_request,
            )

            freed = release_pool_request(
                pool,
                pool_id,
                expected_generation=generation,
                stale_handles=prompt_cache,
            )
        except Exception as e:
            logger.warning("paged_kv pool free_request failed: %s", e)
    if freed:
        logger.info(
            "paged_kv pool released %d blocks for request %s",
            freed,
            getattr(request, "request_id", "?"),
        )
    return freed


def _cleanup_finished(self, finished_ids: set[str]) -> None:
    """Clean up finished requests and store caches for reuse."""
    # Synchronize pending engine stream operations before cache storage.
    # store_cache -> mx.save_safetensors triggers implicit mx.eval() which
    # can conflict with async Metal operations on the generation stream.
    # Skip the sync entirely when no finished request has extracted cache —
    # the sync is only needed to protect async store_cache workers.
    if finished_ids:
        needs_sync = any(
            getattr(self.running.get(rid), "_extracted_cache", None) is not None
            for rid in finished_ids
        )
        if needs_sync:
            with self._phase_timer("cleanup_finished_sync"):
                # Direct mx.synchronize on module mx: this runs on the
                # inference thread that owns self._stream, and resolving mx
                # via the module (not helpers.mx inside _safe_sync_stream)
                # keeps the call observable to sched_response.mx test patches.
                mx.synchronize(self._stream)

    # SpecPrefill: restore original RoPE if active request finished
    for rid in finished_ids:
        self._cleanup_specprefill(rid)

    # Remove finished requests from prefill progress tracker.
    tracker = get_prefill_tracker()
    for rid in finished_ids:
        tracker.remove(rid)

    # #1905 breaker bookkeeping: a normally finished request must not carry
    # a stale-reschedule count into a future request with the same id.
    for rid in finished_ids:
        self._stale_reschedule_counts.pop(rid, None)

    for request_id in finished_ids:
        request = self.running.get(request_id)

        # Guard: skip if request was already removed from running by another path
        # (e.g. concurrent abort, preemption, or recovery). This prevents
        # double-cleanup and inconsistent state (dict iteration safety fix).
        if request is None:
            logger.warning(
                f"_cleanup_finished: request {request_id} not in running, "
                f"skipping cleanup (likely removed by abort/preemption)"
            )
            continue

        # Even a completion without a usable KV store fences older workers.
        hint = getattr(request, "kv_branch", None)
        branch_options = {}
        if hint is not None and self.paged_ssd_cache_manager is not None:
            try:
                key = (
                    request.tenant_id,
                    request.cache_namespace,
                    request.adapter_cache_identity,
                    hint.id,
                )
                if hint.end:
                    self.paged_ssd_cache_manager.update_branch(key, hint.version, [])
                else:
                    branch_options["writer"] = (
                        self.paged_ssd_cache_manager.branch_writer(
                            self.paged_cache_manager, key, hint.version
                        )
                    )
            except Exception:
                logger.warning("KV branch reservation failed", exc_info=True)

        # P1-5 (catch-up G6): request.completed event for webhooks/SSE.
        # Best-effort — notification failures must never break cleanup.
        try:
            from ..notifications import get_notifier

            _start = getattr(request, "start_time", None)
            get_notifier().emit(
                "request.completed",
                {
                    "request_id": request_id,
                    "model": getattr(request, "model", None),
                    "prompt_tokens": getattr(request, "num_prompt_tokens", None),
                    "output_tokens": len(
                        getattr(request, "output_token_ids", None) or []
                    ),
                    "wall_s": (time.time() - _start) if _start else None,
                    "status": getattr(request, "status", None),
                },
            )
        except Exception:
            logger.debug("request.completed event emit failed", exc_info=True)

        self._free_paged_pool_cache(request)

        # Store cache for future reuse (G2-async): submit to background
        # executor so the post-finish 28GB+ memcpy doesn't block response
        # streaming. The inference thread does mx.synchronize +
        # boundary merge + a single batched mx.eval here; the worker
        # handles _extract_tensor_bytes (CPU memcpy) + index/queue
        # registration. batch_generator.remove(uid) is deferred and
        # picked up at the next step's _drain_pending_async_removes.
        store_future = None
        if request is not None and request.prompt_token_ids:
            if getattr(request, "tail_snapshot_warm_started", False):
                # Issue #1543 follow-up: this request was warm-started from a
                # tail snapshot and never prefilled, so its per-block states
                # contain placeholder ArraysCache state. Storing them would
                # poison the block index (later reconstructs reject the whole
                # hit). The tail snapshot itself is already persisted.
                logger.debug(
                    f"Skipping block store for warm-started request {request_id} "
                    "(placeholder ArraysCache state, tail snapshot already persisted)"
                )
            elif self.block_aware_cache is not None:
                if (
                    hasattr(request, "_extracted_cache")
                    and request._extracted_cache is not None
                ):
                    try:
                        full_token_sequence = list(request.prompt_token_ids) + list(
                            request.output_token_ids
                        )
                        # For reasoning models, only cache prompt tokens.
                        # Output contains <think> tokens that the API layer
                        # strips before the next turn, so they never match.
                        if getattr(request, "needs_think_prefix", False):
                            cacheable_sequence = list(request.prompt_token_ids)
                        else:
                            cacheable_sequence = full_token_sequence
                        token_sequence_to_store = cacheable_sequence
                        cache_to_store = request._extracted_cache
                        model_cache_config = getattr(
                            request, "_model_cache_config", None
                        )
                        intermediate_snapshots = None

                        # Inference-thread store_cache prep, timed as
                        # three sub-phases (boundary / collect / dispatch)
                        # mirroring boundary_capture_* granularity.
                        # async_eval dispatches KV array materialization
                        # without blocking; the worker calls
                        # mx.synchronize() to wait before extracting
                        # bytes.
                        with mx.stream(self._stream):
                            with self._phase_timer("store_cache_main_boundary"):
                                boundary_override = self._get_boundary_store_override(
                                    request_id,
                                    cacheable_sequence,
                                )
                                if boundary_override is not None:
                                    (
                                        token_sequence_to_store,
                                        boundary_cache,
                                        boundary_model_config,
                                        intermediate_snapshots,
                                    ) = boundary_override
                                    cache_to_store = (
                                        self._merge_boundary_with_full_cache(
                                            boundary_cache, request._extracted_cache
                                        )
                                    )
                                    if boundary_model_config is not None:
                                        model_cache_config = boundary_model_config
                                    logger.info(
                                        f"Using boundary cache snapshot for {request_id}: "
                                        f"storing {len(token_sequence_to_store)}/"
                                        f"{len(full_token_sequence)} tokens "
                                        f"(skipping trailing partial block, "
                                        f"{len(intermediate_snapshots) if intermediate_snapshots else 0} "
                                        f"intermediate snapshots)"
                                    )
                            with self._phase_timer("store_cache_main_collect"):
                                pre_eval_arrays = (
                                    self._collect_arrays_from_extracted_cache(
                                        cache_to_store
                                    )
                                )
                                # Also collect arrays from eagerly pre-extracted
                                # in-memory intermediate boundary snapshots so a
                                # single batched mx.eval materializes them before
                                # the async store_cache worker reads their bytes.
                                if intermediate_snapshots is not None:
                                    for (
                                        ic
                                    ) in intermediate_snapshots.iter_in_memory_values():
                                        pre_eval_arrays.extend(
                                            self._collect_arrays_from_extracted_cache(
                                                ic
                                            )
                                        )
                            with self._phase_timer("store_cache_main_dispatch"):
                                if pre_eval_arrays:
                                    mx.eval(*pre_eval_arrays)

                        if self._store_cache_executor is not None:
                            # Hand the store-cache write to the background
                            # executor without ever blocking the generation
                            # step. The gate only counts in-flight writes;
                            # backpressure is applied at admission in
                            # _schedule_waiting (in_flight >= cap defers new
                            # prefills) so cache persistence never stalls
                            # token generation (#1496). note_submitted is
                            # called before submit so a fast worker whose
                            # done callback fires immediately still
                            # decrements a counted slot.
                            gate = self._store_cache_gate
                            if gate is not None:
                                gate.note_submitted()
                            try:
                                store_future = self._store_cache_executor.submit(
                                    self._async_store_cache_worker,
                                    request_id,
                                    token_sequence_to_store,
                                    cache_to_store,
                                    model_cache_config,
                                    intermediate_snapshots,
                                    request.vlm_extra_keys_for_cache,
                                    request.vlm_extra_key_token_start_for_cache,
                                    request.vlm_extra_key_ranges_for_cache,
                                    getattr(request, "prefix_id", None),
                                    cache_namespace=getattr(
                                        request, "cache_namespace", "default"
                                    ),
                                    tenant_id=getattr(request, "tenant_id", None),
                                    prefix_tokens=getattr(
                                        request, "prefix_tokens", None
                                    ),
                                    **branch_options,
                                )
                            except BaseException:
                                if gate is not None:
                                    gate.note_done()
                                raise
                            if gate is not None:
                                store_future.add_done_callback(
                                    lambda _f, g=gate: g.note_done()
                                )
                            self._inflight_store_futures[request_id] = store_future
                        else:
                            # Executor unavailable — synchronous fallback.
                            self._async_store_cache_worker(
                                request_id,
                                token_sequence_to_store,
                                cache_to_store,
                                model_cache_config,
                                intermediate_snapshots,
                                request.vlm_extra_keys_for_cache,
                                request.vlm_extra_key_token_start_for_cache,
                                request.vlm_extra_key_ranges_for_cache,
                                getattr(request, "prefix_id", None),
                                cache_namespace=getattr(
                                    request, "cache_namespace", "default"
                                ),
                                tenant_id=getattr(request, "tenant_id", None),
                                prefix_tokens=getattr(request, "prefix_tokens", None),
                                **branch_options,
                            )
                        logger.debug(
                            f"Submitted async store_cache for {request_id} "
                            f"({len(token_sequence_to_store)} tokens, "
                            f"{len(full_token_sequence)} total: "
                            f"{len(request.prompt_token_ids)} prompt + "
                            f"{len(request.output_token_ids)} output)"
                        )
                    except Exception as e:
                        logger.debug(
                            f"Failed to submit async store for {request_id}: {e}"
                        )
                else:
                    # No extracted_cache to store, but ensure block leak guard.
                    block_table = None
                    if self.paged_cache_manager:
                        block_table = self.paged_cache_manager.get_block_table(
                            request_id
                        )
                        if block_table is None and hasattr(request, "block_table"):
                            block_table = request.block_table
                    if block_table and self.paged_cache_manager:
                        release_table = getattr(
                            self.paged_cache_manager, "release_table_for_eviction", None
                        )
                        if callable(release_table):
                            release_table(block_table)
                        else:
                            self.paged_cache_manager.release_for_eviction(
                                block_table.block_ids
                            )
                    # #1007: release_for_eviction already decremented refs;
                    # clear_request_entry would double-free (delete_block_table
                    # -> free_block). Shared blocks could be recycled while a
                    # live request still reads them. Use the no-free detach.
                    self.block_aware_cache.clear_request_entry_no_free(request_id)

        # Remove from running
        if request_id in self.running:
            del self.running[request_id]
        from .sched_batch import _dflash_release_request

        _req_tokens = None
        if request is not None and getattr(request, "prompt_token_ids", None):
            _req_tokens = list(request.prompt_token_ids) + list(
                getattr(request, "output_token_ids", None) or []
            )
        _dflash_release_request(self, request_id, tokens=_req_tokens)

        # batch_generator.remove(uid): defer until the async store_cache
        # worker finishes so the BatchKVCache slot isn't reused while the
        # worker is still reading buffer references via cache_to_store.
        # _drain_pending_async_removes (next step) handles the actual
        # mx.synchronize + remove + uid_maps cleanup. If we have no async
        # store (no extracted_cache, executor missing, fallback fail),
        # fall back to immediate remove for back-compat behavior.
        if request_id in self.request_id_to_uid:
            uid = self.request_id_to_uid[request_id]
            if store_future is not None:
                self._pending_async_removes.append((uid, request_id, store_future))
            else:
                # Synchronize in-flight GPU work before modifying batch state.
                # batch_generator.remove() triggers lazy KV cache array slicing
                # (BatchKVCache.filter) that replaces references to arrays still
                # used by in-flight Metal command buffers from the previous
                # batch_generator.next() call.  Without this barrier the Metal
                # driver can hit 'completeMemory() prepare count underflow'.
                _safe_sync_stream(self._stream)
                self._remove_uid_from_active_batch(uid)
                if hasattr(self.model, "unregister_rope_delta"):
                    self.model.unregister_rope_delta(uid)
                _unregister_uid_row(self.model, uid)
                if uid in self.uid_to_request_id:
                    del self.uid_to_request_id[uid]
                del self.request_id_to_uid[request_id]

        # Clean up streaming detokenizer
        self._cleanup_detokenizer(request_id)

        # Clean up speculative decode state for this request
        if self._spec_decode_state is not None:
            if (
                hasattr(self._spec_decode_state, "_last_request_id")
                and self._spec_decode_state._last_request_id == request_id
            ):
                self._spec_decode_state.reset()

        # Clean up protocol-specific output parser session
        self._cleanup_output_parser_session(request_id)

        # Clean up VLM adapter state (position_ids, rope_deltas, pending embeddings)
        if hasattr(self.model, "clear_vlm_position_state"):
            self.model.clear_vlm_position_state()
        if hasattr(self.model, "clear_pending_embeddings"):
            self.model.clear_pending_embeddings()

        # Drop any boundary snapshot for this request. The in-memory
        # dict pop is safe — the async store worker holds its own
        # reference to the snapshot dict via _BoundarySnapshotProvider.
        self._boundary_cache_snapshots.pop(request_id, None)
        self._boundary_prompt_end_tcs.pop(request_id, None)
        # Defensive getattr: tests build bare Schedulers whose __init__
        # never ran the boundary setup (#2021 pattern).
        getattr(self, "_boundary_tail_tcs", {}).pop(request_id, None)
        # cleanup_request rmtree's the on-disk snapshot directory and
        # races the worker's boundary_snapshot_store.load() calls. If
        # an async store_future is in flight, defer cleanup until the
        # worker finishes (handled in _drain_pending_async_removes).
        if self._boundary_snapshot_store is not None and store_future is None:
            self._boundary_snapshot_store.cleanup_request(request_id)

        # Shape telemetry (#1549 follow-up): realized request shape per
        # finished request — output length vs the max_tokens the spec
        # router saw at route time, plus per-request spec accept stats.
        # Appends to the same spec-route jsonl; all failures non-fatal.
        # Lever-3: warm replay requests skip telemetry AND the warm-list
        # record — a warm request must never re-enter the warm list
        # (self-reinforcing hits) or pollute spec-route feedback.
        if getattr(request, "_warm_request", False):
            return
        try:
            from ..speculative.auto_router import (
                append_spec_request_end,
                prompt_shape_hashes,
            )

            record = {
                "request_id": request_id,
                "method": getattr(request, "_active_spec_method", None),
                "prompt_tokens": getattr(request, "num_prompt_tokens", None),
                "max_tokens": getattr(request, "max_tokens", None),
                "output_tokens": len(getattr(request, "output_token_ids", None) or []),
                "status": getattr(request, "status", None),
                # #1638 (TraceSpec V1): tool-call vs plain decision type.
                "spec_has_tools": bool(getattr(request, "has_tools", False)),
                # N57/GaaD premise probe: grammar-constrained requests are
                # spec-disabled (#1441); log the flag so traffic share of
                # json_schema/grammar workloads is measurable in telemetry.
                "spec_grammar_constrained": (
                    getattr(
                        getattr(request, "sampling_params", None),
                        "compiled_grammar",
                        None,
                    )
                    is not None
                ),
            }
            # PIC sizing telemetry: prompt-reuse shape digests (full + head).
            _prompt = getattr(request, "prompt", None)
            record.update(prompt_shape_hashes(_prompt))
            # Lever-3 warm list: remember the hot prompt head (same slice
            # prompt_head_hash covers) for idle-time prefix pre-warming.
            # Content stays local; kill switch FUSION_WARMLIST_DISABLE=1.
            if record.get("prompt_head_hash"):
                try:
                    from ..cache.warm_list import get_warm_list

                    get_warm_list().record(
                        record["prompt_head_hash"],
                        _prompt,
                        getattr(request, "num_prompt_tokens", None),
                    )
                except Exception:
                    logger.debug("warm-list record failed", exc_info=True)
            dspine_state = getattr(self, "_dspine_spec_state", None)
            if dspine_state is not None:
                record.update(dspine_state.pop_request_stats(request_id))
            if not record.get("spec_draft_proposed"):
                # eagle3/ddtree and suffix paths carry their own per-request
                # counters; the first state that has stats for this request
                # wins (methods are mutually exclusive per request).
                for alt in (
                    getattr(self, "_spec_decode_state", None),
                    getattr(self, "_ngram_spec_state", None),
                    getattr(self, "_inkling2_dspark_state", None),
                    getattr(self, "_dspark_spec_state", None),
                ):
                    if alt is None:
                        continue
                    stats = alt.pop_request_stats(request_id)
                    if stats:
                        record.update(stats)
                        break
            if record.get("method") == "mtp" and not record.get("spec_draft_proposed"):
                # MTP counts accepts inside the vendored batch generator
                # (global thread-safe counter, round-level). Per-request
                # stats come from a cumulative-counter delta; correct for
                # the single-stream case the router targets. Concurrent MTP
                # requests would pool their deltas — acceptable noise for
                # routing feedback.
                from ..speculative.mtp.accept_counter import get_global_counter

                snap = get_global_counter().snapshot()
                prev = getattr(self, "_last_mtp_counter_snap", None)
                self._last_mtp_counter_snap = snap
                if prev is not None:
                    attempts = snap.attempts - prev.attempts
                    accepts = snap.accepts - prev.accepts
                    if attempts > 0:
                        record["spec_draft_proposed"] = attempts
                        record["spec_draft_accepted"] = accepts
            append_spec_request_end(record)
            # Acceptance feedback loop: feed the finished request's spec
            # accept rate back into the next route decision (abandon <0.20,
            # keep >=0.40 hysteresis in SpecAutoRouter). Only when the
            # request actually speculated (stats present in record).
            proposed = record.get("spec_draft_proposed") or 0
            accepted = record.get("spec_draft_accepted") or 0
            method = record.get("method")
            if proposed > 0 and method:
                self._last_spec_feedback = (
                    method,
                    accepted / proposed,
                )
                # #1610: also key the outcome into the per-(method, bucket)
                # rolling windows so the auto-router can route on the
                # bucket-local rate instead of the bimodal-blurred scalar.
                try:
                    from ..speculative.accept_buckets import get_accept_buckets

                    get_accept_buckets().record(
                        method,
                        record.get("output_tokens"),
                        proposed,
                        accepted,
                        dtype="tool" if record.get("spec_has_tools") else "plain",
                    )
                except Exception:
                    logger.debug(
                        "spec accept bucket record failed (non-fatal)", exc_info=True
                    )
            elif method:
                # Request ran under a spec method but never speculated
                # (warmup/short-output gate) — no fresh rate; drop stale
                # feedback so the next decision starts clean.
                self._last_spec_feedback = None
        except Exception as e:
            logger.debug("spec-route request_end log failed (non-fatal): %s", e)
        # Track as finished
        self.finished_req_ids.add(request_id)

        # Remove from requests dict to prevent memory leak.
        # When async store_cache is in flight, keep _extracted_cache alive
        # until the worker finishes — the worker holds a reference via
        # cache_to_store argument, but request._extracted_cache pointing
        # to the same data is the canonical owner. We pop here only when
        # no future is pending; the future's done callback (or
        # _drain_pending_async_removes) clears the request later.
        if store_future is None:
            req_to_remove = self.requests.pop(request_id, None)
            if req_to_remove is not None:
                req_to_remove._extracted_cache = None
                req_to_remove.prompt_cache = None
        else:
            # Drop request from running but keep in self.requests so the
            # async worker keeps the cache buffers alive via reachability.
            # Cleanup happens in _drain_pending_async_removes.
            pass

    # Emit phase timing diagnostics when accumulated counts are meaningful.
    # Helps diagnose cache-on overhead (boundary capture / store_cache /
    # hot cache eviction). Logged at info level so operators can see it
    # without enabling debug.
    if finished_ids and self._phase_total_ms:
        stats_parts = []
        for phase, total_ms in sorted(self._phase_total_ms.items()):
            count = self._phase_count.get(phase, 0)
            if count == 0:
                continue
            stats_parts.append(f"{phase}={total_ms:.1f}ms/{count}")
        if stats_parts:
            logger.info("Cache phase timings: %s", ", ".join(stats_parts))

    # Schedule deferred Metal cache cleanup after request completion.
    if finished_ids:
        # Schedule deferred Metal cache cleanup instead of clearing immediately.
        # Immediate mx.clear_cache() after request completion races with IOKit's
        # asynchronous completeMemory() callbacks — the kernel-level GPU memory
        # reference counting can still be in-flight even after mx.synchronize()
        # returns, causing 'prepare count underflow' kernel panics (#435).
        # Deferring by _DEFERRED_CLEAR_DELAY generation steps (~10-40 ms) gives
        # IOKit time to process callbacks while still reclaiming buffers fast
        # enough to prevent TTFT spikes from pool bloat (#411).
        #
        # Use max() so that concurrent completions (max_num_seqs > 1) each get
        # a full _DEFERRED_CLEAR_DELAY window counted from *their own* finish
        # step.  The old "only set if None" guard meant the second request's
        # window was anchored to the first request's finish step, allowing the
        # second request's KV cache blocks to be re-allocated before IOKit
        # finished their completeMemory() callbacks (#557).
        target = self._step_counter + self._DEFERRED_CLEAR_DELAY
        if self._deferred_clear_at is None or target > self._deferred_clear_at:
            self._deferred_clear_at = target

        # P1-5 (catch-up G6): batch composition changed — emit throttled
        # batch.status so webhook/SSE consumers track queue depth without
        # polling. Best-effort, 1/s max.
        _emit_batch_status(self)


def _emit_batch_status(self) -> None:
    now = time.monotonic()
    last = getattr(self, "_last_batch_status_emit", 0.0)
    if now - last < 1.0:
        return
    try:
        from ..notifications import get_notifier

        self._last_batch_status_emit = now
        get_notifier().emit(
            "batch.status",
            {
                "running": len(self.running),
                "queued": len(self.waiting),
            },
        )
    except Exception:
        logger.debug("batch.status event emit failed", exc_info=True)


def _is_cache_corruption_error(self, error: Exception) -> bool:
    """Check if an error indicates cache corruption."""
    return is_cache_corruption_error(error)


def _recover_from_cache_error(self) -> None:
    """Recover from cache corruption error."""
    # Clear batch generator (this is the source of the corruption)
    self.batch_generator = None
    self._current_sampler_params = None
    self._boundary_cache_snapshots.clear()
    self._boundary_prompt_end_tcs.clear()
    getattr(self, "_boundary_tail_tcs", {}).clear()
    if self._boundary_snapshot_store is not None:
        self._boundary_snapshot_store.cleanup_all()
    self._boundary_snapshot_required = None

    # Clear stale VLM position state to prevent re-corruption on retry
    if hasattr(self.model, "clear_vlm_position_state"):
        self.model.clear_vlm_position_state()

    # Clear pending VLM embeddings
    if hasattr(self.model, "clear_pending_embeddings"):
        self.model.clear_pending_embeddings()

    # Clear caches
    if self.block_aware_cache is not None:
        self.block_aware_cache.clear()
    self._cache_rate_tracker.clear()

    # Clear UID mappings
    _unregister_uid_rows_for_model(self.model)
    self.request_id_to_uid.clear()
    self.uid_to_request_id.clear()

    # Cancel any pending deferred Metal cache clear
    self._deferred_clear_at = None

    # Clear detokenizer state to prevent contamination after recovery
    self._request_detokenizers.clear()

    # Clear protocol-specific output parser sessions
    self._output_parser_sessions.clear()

    logger.info("Cache recovery completed")


def _reschedule_running_requests(
    self, is_corruption: bool = False, max_corruption_retries: int = 3
) -> list[str]:
    """Move running requests back to waiting queue for retry.

    Args:
        is_corruption: If True, increment corruption retry counter and
            fail requests that exceed max_corruption_retries.
        max_corruption_retries: Max corruption retries before failing a request.

    Returns:
        List of request IDs that exceeded max retries (corruption only).
    """
    failed_ids: list[str] = []
    count = 0
    for request_id, request in list(self.running.items()):
        if is_corruption:
            request.cache_corruption_retries += 1
            if request.cache_corruption_retries > max_corruption_retries:
                failed_ids.append(request_id)
                del self.running[request_id]
                # Clean up from requests dict (prevent memory leak)
                req = self.requests.pop(request_id, None)
                if req is not None:
                    try:
                        self._free_paged_pool_cache(req)
                    except Exception:
                        logger.warning(
                            "reschedule: paged pool release failed for %s",
                            request_id,
                            exc_info=True,
                        )
                    req._extracted_cache = None
                    req.prompt_cache = None
                continue

        # Reset scheduling state
        request.status = RequestStatus.WAITING
        request.batch_uid = None

        # Reset cache state
        try:
            self._free_paged_pool_cache(request)
        except Exception:
            logger.warning(
                "reschedule: paged pool release failed for %s",
                request_id,
                exc_info=True,
            )
        request.prompt_cache = None
        request.cached_tokens = 0
        request.cached_prefix_tokens = 0
        request.remaining_tokens = request.prompt_token_ids
        request.block_table = None
        request.shared_prefix_blocks = 0
        self._prefix_cache_prepared.discard(request_id)

        # Reset generation output (prevent duplicate tokens on re-prefill)
        request.output_token_ids = []
        request.output_text = ""
        request.num_computed_tokens = 0

        # Reset extracted cache (prevent GPU memory leak)
        request._extracted_cache = None
        request._model_cache_config = None

        # Reset reasoning model state
        request.think_prefix_sent = False

        # Move to waiting queue (at front for priority)
        self.waiting.appendleft(request)
        del self.running[request_id]
        count += 1

    if count > 0:
        logger.info(f"Rescheduled {count} requests for re-prefill")
    return failed_ids


def _finalize_spec_outputs(self, request, outputs) -> list:
    # Spec-decode emission (dspark / inkling2 / mtp / dflash / eagle3 /
    # ngram) never flows through _process_batch_responses, so every
    # spec-routed request previously lost the #1717 first-token and
    # queue-wait tracking, TTFT propagation, the ollama-style "completed"
    # summary line and the #1898 usage audit. Run the same telemetry here,
    # once per emitted batch of accepted tokens.
    now = time.monotonic()
    if request.first_token_at is None and request.num_output_tokens >= 1:
        request.first_token_at = now
        _qw = queue_wait_seconds(request)
        if _qw is not None and _qw > _QUEUE_WAIT_LOG_S:
            logger.info(
                "Request %s queue wait %.1fs (arrival->scheduler insert, "
                "#1717); ttft-from-gen-start excludes it",
                request.request_id,
                _qw,
            )
    _gen_start = request.generation_started_at or request.arrival_time
    _ttft_val = None
    if request.first_token_at is not None:
        if _gen_start is not None and request.first_token_at >= _gen_start:
            _ttft_val = request.first_token_at - _gen_start
    for out in outputs:
        if out.time_to_first_token is None:
            out.time_to_first_token = _ttft_val
        out.cached_prefix_tokens = getattr(request, "cached_prefix_tokens", 0)
        out.prefix_id = getattr(request, "prefix_id", None)
    for out in outputs:
        if out.finished:
            _model_name = _model_label(
                getattr(getattr(self, "config", None), "model_name", "")
            )
            _log_completion_summary(request, out, _model_name)
            try:
                from ..usage_audit import audit_from_completion_summary

                audit_from_completion_summary(request, out, _model_name)
            except Exception:
                logger.debug("usage audit hook failed", exc_info=True)
    return outputs
