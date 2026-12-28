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
from collections import deque
from typing import Any

import mlx.core as mx

# Env-gated per-chunk prefill timing (diagnostics only): logs model+eval
# wall time per prefill chunk so compute vs scheduler glue is separable.
_PREFILL_PROF = os.environ.get("FUSION_MLX_PREFILL_PROF", "") == "1"

from ..exceptions import PrefillMemoryExceededError
from ..prefill_progress import get_prefill_tracker
from ..request import Request, RequestOutput, RequestStatus
from ..utils.proc_memory import get_phys_footprint
from .helpers import (
    _advance_vlm_extra,
    _cache_base_sizes,
    _prompt_cache_needs_snapshots,
    _slice_vlm_extra,
    _sync_and_clear_cache,
    make_model_prompt_cache,
)
from .monkeypatches import _register_uid_rows
from .sched_boundary import (
    _TAIL_WALK_KEEP_BLOCKS,
    _discard_prefill_boundary_state,
    _tail_chain_emit,
    _tail_walk_active,
)

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .types import (
    _PrefillAbortedError,
    _PrefillState,
)

# macOS kills a Metal command buffer with kIOGPUCommandBufferCallbackError
# ImpactingInteractivity when WindowServer needs the GPU (active desktop
# session). MLX marks arrays evaluated as soon as they are encoded and only
# raises the buffer error at the synchronize, so the failed chunk's cache
# writes are lost and a second mx.eval on the same arrays is a silent no-op.
# Re-running the forward is not safe either: the cache offsets already
# advanced. The only correct retry is a cold re-prefill with a fresh cache.
_METAL_INTERACTIVITY_ERR = "ImpactingInteractivity"
_PREFILL_INTERACTIVITY_RETRIES = 2
_PREFILL_INTERACTIVITY_BACKOFF_S = 1.0


def _requeue_prefill_after_metal_kill(self, request: Request, exc: Exception) -> bool:
    if _METAL_INTERACTIVITY_ERR not in str(exc):
        return False
    rid = request.request_id
    if request.specprefill_indices is not None or request.vlm_inputs_embeds is not None:
        return False
    if request.prefill_interactivity_retries >= _PREFILL_INTERACTIVITY_RETRIES:
        logger.error(
            "prefill for %s killed by Metal ImpactingInteractivity; "
            "retries exhausted (%d)",
            rid,
            request.prefill_interactivity_retries,
        )
        return False
    request.prefill_interactivity_retries += 1
    wait = _PREFILL_INTERACTIVITY_BACKOFF_S * request.prefill_interactivity_retries
    logger.warning(
        "prefill for %s killed by Metal ImpactingInteractivity (GPU contended "
        "by WindowServer); cold re-prefill %d/%d in %.1fs",
        rid,
        request.prefill_interactivity_retries,
        _PREFILL_INTERACTIVITY_RETRIES,
        wait,
    )
    self._release_paged_cache_for_request(rid)
    get_prefill_tracker().remove(rid)
    _sync_and_clear_cache()
    request.prompt_cache = None
    request.block_table = None
    request.cached_tokens = 0
    request.cached_prefix_tokens = 0
    request.remaining_tokens = request.prompt_token_ids
    self._prefix_cache_prepared.discard(rid)
    request.status = RequestStatus.WAITING
    time.sleep(wait)
    self.waiting.appendleft(request)
    return True


def _block_drafter_for(model: Any) -> Any | None:
    if model is None:
        return None
    for candidate in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        if candidate is None:
            continue
        drafter = getattr(candidate, "_omlx_drafter", None)
        if drafter is None:
            continue
        from ..speculative.inkling2.block_drafter import Inkling2BlockDrafter

        # Only a real attached drafter counts: duck-typed models (MagicMock
        # stand-ins, wrappers forwarding __getattr__) would otherwise hand
        # back a truthy non-drafter and break cache-hit inserts.
        if isinstance(drafter, Inkling2BlockDrafter):
            return drafter
    return None


def _dflash_prepare_request(self, request: "Request", cached: int) -> None:
    drafter = _block_drafter_for(getattr(self, "model", None))
    if drafter is None or getattr(request, "vlm_inputs_embeds", None) is not None:
        return
    if cached > max(len(request.prompt_token_ids) - drafter.window, 0):
        drafter.prepare_request(request.request_id, request.prompt_token_ids, cached)


def _dflash_seed_prefill(
    self, request: "Request", output: Any, keep_from: int, position: int
) -> None:
    drafter = _block_drafter_for(getattr(self, "model", None))
    hidden = getattr(output, "hidden_states", None)
    if drafter is None or not hidden:
        return
    drafter.seed_request(
        request.request_id, [layer[:, keep_from:] for layer in hidden], position
    )


def _dflash_bind_uid(self, request_id: str, uid: int) -> None:
    drafter = _block_drafter_for(getattr(self, "model", None))
    if drafter is not None:
        drafter.bind_uid(request_id, uid)


def _dflash_release_request(
    self, request_id: str, tokens: list[int] | None = None
) -> None:
    drafter = _block_drafter_for(getattr(self, "model", None))
    if drafter is not None:
        drafter.release_request(request_id, tokens)


def _do_external_prefill(
    self,
    request: "Request",
    tokens: list[int],
    existing_cache: list[Any] | None,
    vlm_embeds: tuple[mx.array, dict[str, Any], int] | None = None,
) -> tuple[list[Any], list[int]]:
    """Run prefill externally (outside BatchGenerator) for a single request.

    Processes tokens[0:N-1] through the model. The last token tokens[N-1]
    is NOT processed here — it will be passed to BatchGenerator.insert()
    so that the first decode step produces the correct logit.

    Args:
        request: The request being prefilled.
        tokens: Full token list to prefill.
        existing_cache: Restored cache from paged SSD (or None).
        vlm_embeds: Optional (inputs_embeds, extra_kwargs, start_offset)
            tuple for VLM requests.

    Returns:
        (prefilled_cache, last_token_list) where last_token_list contains
        the single last token to pass to insert().

    Raises:
        _PrefillAbortedError: If prefill is interrupted by a pending abort.
        RuntimeError: If memory limit exceeded during prefill.
    """
    n_tokens = len(tokens)
    if n_tokens <= 1:
        # Nothing to prefill, return cache + tokens as-is
        cache = existing_cache or make_model_prompt_cache(self.model)
        if existing_cache is None and hasattr(self.model, "prealloc_caches"):
            self.model.prealloc_caches(cache)
        # NOTE: Do NOT apply TurboQuant here. TurboQuant conversion must
        # happen at insert() time in sched_schedule.py, after prefill
        # completes but before BatchGenerator takes ownership of the cache.
        # merge() blocker resolved via monkeypatches.py.
        return cache, tokens

    # Create or reuse cache
    if existing_cache is not None:
        prompt_cache = existing_cache
    else:
        prompt_cache = make_model_prompt_cache(self.model)
        if hasattr(self.model, "prealloc_caches"):
            self.model.prealloc_caches(prompt_cache)

    # NOTE: TurboQuant conversion is NOT applied during external prefill.
    # Prefill runs with standard KVCache; TurboQuant quantization happens
    # at insert() time (sched_schedule.py) after prefill completes.
    # merge() blocker resolved via monkeypatches.py.

    # Clear stale mRoPE position state for text-only requests.
    if vlm_embeds is None and hasattr(self.model, "clear_vlm_position_state"):
        # Cached text-only suffix: the prefill forward only runs on the
        # post-cache tokens, so the language model never recomputes the
        # full-sequence mRoPE delta. Capture the existing delta shape before
        # clear() resets it to None, then seed zeros in that shape so decode
        # resumes at the restored offset (text-only => no image offset).
        _seed_delta = None
        if getattr(request, "cached_tokens", 0) > 0:
            _lm = getattr(self.model, "_language_model", None)
            if _lm is not None and hasattr(_lm, "_rope_deltas"):
                _seed_delta = getattr(_lm, "_rope_deltas", None)
        self.model.clear_vlm_position_state()
        if _seed_delta is not None:
            _lm = getattr(self.model, "_language_model", None)
            if _lm is not None and hasattr(_lm, "_rope_deltas"):
                _lm._rope_deltas = mx.zeros_like(_seed_delta)
                logger.debug(
                    "Seeded zero mRoPE delta for cached text-only request %s",
                    request.request_id,
                )

    # Boundary snapshot setup
    block_size = self.config.paged_cache_block_size
    boundary_enabled = (
        block_size > 0
        and self.block_aware_cache is not None
        and _prompt_cache_needs_snapshots(prompt_cache)
    )
    all_boundaries = boundary_enabled  # always stop at every boundary for hybrid models
    base_size = _cache_base_sizes(prompt_cache) if boundary_enabled else 0
    # Sanity check: base_size from cache offsets should match the number
    # of tokens actually cached. A mismatch indicates stale meta_state
    # in a restored RotatingKVCache (e.g. shared layer_meta_states from
    # an earlier store_cache bug). Use cached_tokens which is always
    # derived from block_table.num_tokens and therefore trustworthy.
    if (
        boundary_enabled
        and hasattr(request, "cached_tokens")
        and request.cached_tokens > 0
    ):
        if base_size != request.cached_tokens:
            logger.debug(
                "Cache base_size mismatch: computed %d, expected %d "
                "(cached_tokens). Using cached_tokens for boundary "
                "alignment.",
                base_size,
                request.cached_tokens,
            )
            base_size = request.cached_tokens

    # Prepare VLM embeddings for prefill
    embeds_array: mx.array | None = None
    extra_kwargs: dict[str, Any] | None = None
    if vlm_embeds is not None:
        embeds_array, extra_kwargs, start_offset = vlm_embeds
        embeds_array = embeds_array[:, start_offset:]  # skip cached portion
        if start_offset > 0 and extra_kwargs:
            extra_kwargs = _advance_vlm_extra(extra_kwargs, start_offset)
        # Force _position_ids path in language model for cached VLM
        # prefill. Without this, the delta approach gives sequential
        # positions to image tokens that need 3D mRoPE positions.
        # Setting _rope_deltas=None makes the language model use
        # _position_ids (set by get_input_embeddings) instead.
        # Saved and restored after prefill for decode rope_deltas capture.
        # Only applies to mRoPE VLMs (Qwen2-VL, Qwen2.5-VL, GLM-4V, etc.);
        # non-mRoPE VLMs like Gemma 4 have no _rope_deltas attribute.
        _saved_rope_deltas = None
        if start_offset > 0:
            lm = getattr(self.model, "_language_model", None)
            if lm is not None and hasattr(lm, "_rope_deltas"):
                _saved_rope_deltas = lm._rope_deltas
                lm._rope_deltas = None

    # Prefill tokens[0:N-1] (leave last token for insert())
    prefill_tokens = tokens[:-1]
    last_token = tokens[-1:]
    total_length = len(tokens)

    input_arr = mx.array(prefill_tokens)[None]  # (1, seq_len)
    processed_tokens = 0
    prefill_step_size = self.config.prefill_step_size
    uid = self.request_id_to_uid.get(request.request_id)

    emitted_boundaries: dict[int, int] = {}
    drafter = _block_drafter_for(self.model) if embeds_array is None else None
    prefill_base = int(getattr(request, "cached_tokens", 0) or 0)
    if drafter is not None:
        _dflash_prepare_request(self, request, prefill_base)
    drafter_keep_from = (
        len(request.prompt_token_ids) - drafter.window if drafter is not None else 0
    )

    while input_arr.shape[1] > 0:
        remaining = input_arr.shape[1]
        n_to_process = min(prefill_step_size, remaining)

        # #1259: boundary-ALIGN the step (round up to a block_size
        # multiple) instead of truncating to the next boundary — the old
        # clamp reduced every chunk to block_size tokens (64), defeating
        # the #1204 throttle floor and stretching long prefills ~8x.
        # Chunk starts stay boundary-aligned (base_size and prior chunks
        # are block multiples), so snapshots still fire exactly at the
        # chunk end, just far less often.
        if boundary_enabled and block_size > 0:
            step_hint = min(prefill_step_size, remaining)
            n_to_process = ((n_to_process + block_size - 1) // block_size) * block_size
            n_to_process = min(n_to_process, remaining)
            n_to_process = max(1, n_to_process)
            # #2135: walk the tail of the final chunk block-by-block so
            # the last block boundaries capture real recurrent state —
            # interior boundaries skipped by large chunks leave blocks
            # the store cannot fill, and extended prompts re-prefill the
            # whole tail after the last chunk-end snapshot. The walk is
            # limited to the keep window: an extended request only ever
            # claims the boundary closest below the previous prompt end,
            # and walking the entire chunk emitted one snapshot per
            # block (~40 per request), saturating the async boundary
            # write queue under concurrent prefills so no writes
            # survived and every warm hit regressed to a miss.
            if (
                remaining > block_size
                and step_hint >= remaining
                and _tail_walk_active(total_length)
            ):
                keep_span = (_TAIL_WALK_KEEP_BLOCKS + 1) * block_size
                if remaining > keep_span:
                    big = ((remaining - keep_span) // block_size) * block_size
                    n_to_process = big if big > 0 else min(n_to_process, block_size)
                else:
                    n_to_process = min(n_to_process, block_size)

        # Adaptive throttle: shrink chunk when entering the caution zone
        # so the hard cap is honored before the chunk-end check. Raises
        # RuntimeError if the min chunk would exceed the cap — the
        # #1405 cleanup path catches it and emits an error to the client.
        n_to_process = self._adaptive_chunk_size(
            n_to_process,
            request_id=request.request_id,
            loop_label="external",
        )

        model_kwargs: dict[str, Any] = {}
        if embeds_array is not None and embeds_array.shape[1] > 0:
            model_kwargs["inputs_embeds"] = embeds_array[:, :n_to_process]
            if extra_kwargs:
                model_kwargs["vlm_extra_kwargs"] = _slice_vlm_extra(
                    extra_kwargs, n_to_process
                )
        chunk_start = prefill_base + processed_tokens
        capture_slice = None
        if drafter is not None and (chunk_start + n_to_process) > drafter_keep_from:
            model_kwargs["capture_layer_ids"] = list(drafter.target_layer_ids)
            capture_slice = max(0, drafter_keep_from - chunk_start)

        _throttle_pre = get_phys_footprint()
        # External prefill runs self.model(...) outside mlx-lm BatchGenerator,
        # so it does NOT pick up generation_stream. On MLX 0.31 the executor
        # thread has no default gpu stream -> "There is no Stream(gpu, 0) in
        # current thread" 500 on every request (#KV-Cache-0 Llama-1B prefill).
        # Pin forward+eval to this engine's thread-local stream explicitly.
        with mx.stream(self._stream):
            out = self.model(
                input_arr[:, :n_to_process], cache=prompt_cache, **model_kwargs
            )
            eval_targets = [c.state for c in prompt_cache]
            if capture_slice is not None and getattr(out, "hidden_states", None):
                eval_targets.extend(out.hidden_states)
            mx.eval(eval_targets)
        if capture_slice is not None:
            _dflash_seed_prefill(
                self, request, out, capture_slice, chunk_start + capture_slice
            )
        _throttle_post = get_phys_footprint()
        self._record_chunk_transient(
            n_to_process,
            _throttle_pre,
            _throttle_post,
            request_id=request.request_id,
            loop_label="external",
        )

        input_arr = input_arr[:, n_to_process:]
        if embeds_array is not None:
            embeds_array = embeds_array[:, n_to_process:]
            if extra_kwargs:
                extra_kwargs = _advance_vlm_extra(extra_kwargs, n_to_process)
        processed_tokens += n_to_process

        # Progress callback
        if uid is not None:
            self._on_prompt_progress([(uid, processed_tokens, total_length)])

        # Boundary snapshot emission
        if boundary_enabled:
            total_tokens = base_size + processed_tokens
            if (
                total_tokens > 0
                and total_tokens % block_size == 0
                and emitted_boundaries.get(request.request_id, -1) < total_tokens
            ):
                # #2135: snapshots inside the tail walk are eviction-
                # protected — the stored chain must stay contiguous.
                # Only the last few block boundaries are emitted (the
                # extended-request divergence point) — see
                # _TAIL_WALK_KEEP_BLOCKS for the queue-flood rationale.
                tail_chain = (
                    _tail_chain_emit(total_length, total_tokens, block_size)
                    and total_length - total_tokens <= prefill_step_size
                )
                self._emit_prefill_boundary_snapshot(
                    request,
                    prompt_cache,
                    total_tokens,
                    tail_chain=tail_chain,
                )
                emitted_boundaries[request.request_id] = total_tokens

        # Memory monitoring — use max(active, phys_footprint) so MLX
        # cache pool and IOAccelerator-backed allocations that don't
        # show in mx.get_active_memory() still trigger the guard.
        # See utils/proc_memory.py for why phys_footprint matters.
        if self._memory_limit_bytes > 0:
            current = max(mx.get_active_memory(), get_phys_footprint())
            _hard = self._memory_hard_limit_bytes
            _soft = self._memory_limit_bytes
            # If over the soft watermark, clear MLX buffer cache and
            # re-measure to deflate stale cached-but-freed Metal
            # buffers (same fix as chunked prefill path).
            if current > _soft:
                _sync_and_clear_cache(self._stream)
                current = max(mx.get_active_memory(), get_phys_footprint())
                logger.debug(
                    "[memcheck:external] rid=%s n=%d processed=%d "
                    "current=%.3fGB soft=%.3fGB hard=%.3fGB %s "
                    "(post-clear)",
                    request.request_id,
                    n_to_process,
                    processed_tokens,
                    current / 1024**3,
                    _soft / 1024**3,
                    _hard / 1024**3,
                    "OVER_HARD" if _hard > 0 and current > _hard else "OVER_SOFT",
                )
            if (
                self._memory_hard_limit_bytes > 0
                and current > self._memory_hard_limit_bytes
            ):
                logger.warning(
                    f"Prefill force-stopped at {processed_tokens} "
                    f"tokens: memory {current / 1024**3:.1f}GB "
                    f"exceeds ceiling "
                    f"{self._memory_hard_limit_bytes / 1024**3:.1f}GB"
                )
                raise RuntimeError("Memory limit exceeded during prefill")
            elif current > self._memory_limit_bytes:
                logger.warning(
                    f"Prefill above max_bytes at "
                    f"{processed_tokens} tokens: "
                    f"{current / 1024**3:.1f}GB > "
                    f"{self._memory_limit_bytes / 1024**3:.1f}GB "
                    f"(ceiling: "
                    f"{self._memory_hard_limit_bytes / 1024**3:.1f}GB)"
                )

        # Check for pending aborts between prefill chunks.
        abort_uids = self._check_pending_aborts_for_uids(
            [uid] if uid is not None else []
        )
        if abort_uids:
            logger.info(
                f"Prefill interrupted at {processed_tokens}/"
                f"{total_length} tokens: "
                f"{len(abort_uids)} request(s) aborted"
            )
            # Reclaim Metal intermediates before unwinding: the raise skips
            # both the chunk-end clear below and the post-loop clear, so
            # sync+clear twice here to mirror the normal-exit invariant.
            _sync_and_clear_cache(self._stream)
            _sync_and_clear_cache(self._stream)
            # Clear saved rope-delta state so a retry never restores stale
            # mRoPE deltas captured before the abort.
            request._prefill_saved_rope_deltas = None
            raise _PrefillAbortedError(abort_uids, processed_tokens)

        # Reclaim Metal intermediates between prefill chunks.
        _sync_and_clear_cache(self._stream)

    # Emit final boundary snapshot if prompt lands exactly on boundary.
    if boundary_enabled:
        total_tokens = base_size + processed_tokens
        if (
            total_tokens > 0
            and total_tokens % block_size == 0
            and emitted_boundaries.get(request.request_id, -1) < total_tokens
        ):
            self._emit_prefill_boundary_snapshot(request, prompt_cache, total_tokens)
        elif (
            # #1532: prompt-end snapshot at N-1 (see _emit_final_boundary_if_needed
            # for rationale). The cache here holds exactly the prompt-prefix state
            # a repeated identical prompt reuses for its trailing partial block.
            total_tokens % block_size != 0
            and total_tokens > 0
            and processed_tokens > 0
            and emitted_boundaries.get(request.request_id, -1) < total_tokens
        ):
            self._emit_prefill_boundary_snapshot(
                request,
                prompt_cache,
                total_tokens,
                require_aligned=False,
                prompt_end=True,
            )

    # #1532: the loop processed tokens[:-1], so prompt_cache now holds the
    # canonical kickoff state at prompt_len - 1 — persist it as a tail
    # snapshot for repeat requests (hybrid models discard up to 2047 tail
    # tokens in the block store).
    self._maybe_capture_tail_snapshot(
        request, prompt_cache, base_size + processed_tokens
    )

    _sync_and_clear_cache(self._stream)

    # Restore _rope_deltas after cached VLM prefill (for decode capture)
    if vlm_embeds is not None and _saved_rope_deltas is not None:
        self.model._language_model._rope_deltas = _saved_rope_deltas

    return prompt_cache, last_token


# ------------------------------------------------------------------
# Adaptive prefill throttle
# ------------------------------------------------------------------

# Discrete step sizes used by the watermark-based throttle. Each tier
# halves SDPA-fallback transient (∝ query_len × kv_len), so crossing
# one tier under memory pressure roughly doubles the available
# headroom for the next chunk's intermediates.
_PREFILL_STEP_TIERS: tuple[int, ...] = (1024, 512, 256, 128)

# #1204: never throttle below this floor. Per-step fixed overhead (the
# transient measurement pair + boundary snapshot + eval/sync) dominates
# small chunks: 64-token chunks ran an 83K-token prompt at ~25 tok/s
# for 55 minutes. Memory safety stays guaranteed by the chunk-end
# hard-limit check in _step_prefill_chunk (RuntimeError → #1405 reject)
# and the preflight safety guard, both of which use this floor via
# _prefill_min_chunk_tokens alignment in the enforcer.
_PREFILL_THROTTLE_FLOOR_TOKENS: int = 512


def _adaptive_chunk_size(
    self,
    requested: int,
    *,
    request_id: str,
    loop_label: str,
) -> int:
    """Shrink the next prefill chunk by bucketing how far current
    memory has crossed the soft watermark.

    The approach is intentionally measurement-free and model-agnostic.
    Once current memory passes the soft watermark
    (``max_bytes * prefill_safe_zone_ratio``, default 0.80) the chunk
    size drops in discrete tiers as we approach the hard cap. This is
    the auto equivalent of PR #1397's manual ``prefill_step_size``
    override — users do not pick a value, the scheduler picks one
    only when memory pressure shows up.

    Tiers (relative to soft → hard band):
    - current < soft watermark        → full chunk (no throttle)
    - first 25% of band               → 1024
    - 25%–50%                          → 512
    - 50%–75%                          → 256
    - 75%+                             → 128
    All tiers clamp to max(_prefill_min_chunk_tokens,
    _PREFILL_THROTTLE_FLOOR_TOKENS=512) — #1204: below ~512 tokens the
    per-step fixed overhead dominates and throughput collapses (~25
    tok/s on an 83K prompt), defeating the throttle's own purpose.

    The chunk-end memory check (``self._memory_hard_limit_bytes``
    comparison in the prefill loops) remains as the safety net: if
    memory still exceeds hard cap after this shrink, RuntimeError is
    raised and the #1405 cleanup path emits ``finish_reason="error"``
    to the client.

    Args:
        requested: The chunk size the caller would have used without
            throttle (already clamped by boundary alignment).
        request_id: For debug log correlation.
        loop_label: "external" or "chunked_step", used only for debug
            log identification.

    Returns:
        The chunk size to actually process (>= 1, <= requested).
    """
    soft_base = self._memory_limit_bytes
    hard_cap = self._memory_hard_limit_bytes
    if soft_base <= 0 or hard_cap <= 0 or requested <= 0:
        return requested

    current = max(mx.get_active_memory(), get_phys_footprint())
    soft_watermark = int(soft_base * self._prefill_safe_zone_ratio)

    if current < soft_watermark:
        return requested

    # Bucket by how far into the soft → hard band we are.
    band = max(hard_cap - soft_watermark, 1)
    over_ratio = max(0.0, min(1.0, (current - soft_watermark) / band))

    if over_ratio < 0.25:
        target = _PREFILL_STEP_TIERS[0]  # 1024
    elif over_ratio < 0.50:
        target = _PREFILL_STEP_TIERS[1]  # 512
    elif over_ratio < 0.75:
        target = _PREFILL_STEP_TIERS[2]  # 256
    else:
        target = _PREFILL_STEP_TIERS[3]  # 128

    target = max(target, self._prefill_min_chunk_tokens, _PREFILL_THROTTLE_FLOOR_TOKENS)
    if requested <= target:
        return requested

    logger.debug(
        "[throttle:%s] shrink rid=%s chunk %d -> %d "
        "(current=%.2fGB shrink_at=%.2fGB ceiling=%.2fGB band_ratio=%.2f)",
        loop_label,
        request_id,
        requested,
        target,
        current / 1024**3,
        soft_watermark / 1024**3,
        hard_cap / 1024**3,
        over_ratio,
    )
    return target


def _next_chunk_token_load(self, request: "Request") -> int:
    # #1204: tokens this in-flight chunked-prefill request contributes to
    # the NEXT forward pass — one prefill_step_size chunk, not its whole
    # remaining prompt. _advance_chunked_prefills advances every prefilling
    # request by exactly one chunk per step, so admission budgeting against
    # the full remaining length starved every waiting request behind one
    # oversized prompt (83K tokens, ~55min, waiting=3 running=0). Memory
    # stays bounded by the per-chunk hard-limit check in _step_prefill_chunk
    # and the KV-headroom admission guard.
    state = self._prefill_states.get(request.request_id)
    if state is not None and state.tokens_remaining.shape[1] > 0:
        return min(self.config.prefill_step_size, state.tokens_remaining.shape[1])
    return len(
        request.remaining_tokens
        if request.remaining_tokens is not None
        else request.prompt_token_ids
    )


def _record_chunk_transient(
    self,
    n_tokens: int,
    pre_bytes: int,
    post_bytes: int,
    *,
    request_id: str,
    loop_label: str,
) -> None:
    """Feed one chunk's measured transient into the EWMA tracker."""
    delta = post_bytes - pre_bytes
    if delta <= 0:
        logger.debug(
            "[throttle:%s] measure rid=%s n=%d delta=%dB (skipped: <=0)",
            loop_label,
            request_id,
            n_tokens,
            delta,
        )
        return
    self._prefill_transient_tracker.update(n_tokens, delta)
    logger.debug(
        "[throttle:%s] measure rid=%s n=%d transient=%.2fMB "
        "per_token=%.1fKB ewma=%.1fKB samples=%d",
        loop_label,
        request_id,
        n_tokens,
        delta / 1024**2,
        (delta / max(n_tokens, 1)) / 1024,
        self._prefill_transient_tracker.bytes_per_token / 1024,
        self._prefill_transient_tracker.samples,
    )


# ------------------------------------------------------------------
# Chunked prefill helpers (used when config.chunked_prefill=True)
# ------------------------------------------------------------------


def _begin_prefill(
    self,
    request: "Request",
    tokens: list[int],
    existing_cache: "list[Any] | None",
) -> _PrefillState:
    """Initialise a _PrefillState for a non-VLM request.

    Performs all once-per-request setup (cache creation, boundary config,
    token splitting) without running any model forward passes.
    """
    if hasattr(self.model, "clear_vlm_position_state"):
        self.model.clear_vlm_position_state()

    prompt_cache = (
        existing_cache
        if existing_cache is not None
        else make_model_prompt_cache(self.model)
    )
    if existing_cache is None and hasattr(self.model, "prealloc_caches"):
        self.model.prealloc_caches(prompt_cache)

    block_size = self.config.paged_cache_block_size
    boundary_enabled = (
        block_size > 0
        and self.block_aware_cache is not None
        and _prompt_cache_needs_snapshots(prompt_cache)
    )
    base_size = _cache_base_sizes(prompt_cache) if boundary_enabled else 0
    if (
        boundary_enabled
        and hasattr(request, "cached_tokens")
        and request.cached_tokens > 0
        and base_size != request.cached_tokens
    ):
        logger.debug(
            "Cache base_size mismatch: computed %d, expected %d "
            "(cached_tokens). Using cached_tokens for boundary alignment.",
            base_size,
            request.cached_tokens,
        )
        base_size = request.cached_tokens
    # #1259: boundary-aligned chunking assumes the chunk stream starts on a
    # block boundary. Warn when it does not — snapshots would silently stop
    # firing and KV resume would lose checkpoints.
    if boundary_enabled and block_size > 0 and base_size % block_size != 0:
        logger.warning(
            "boundary snapshots degraded: base_size %d not block-aligned "
            "(block=%d) for %s — resume checkpoints will be sparse (#1259)",
            base_size,
            block_size,
            request.request_id,
        )

    prefill_tokens = tokens[:-1]
    last_token = tokens[-1:]
    input_arr = mx.array(prefill_tokens)[None]  # (1, N-1)

    self._prefill_chunk_count = getattr(self, "_prefill_chunk_count", 0)
    return _PrefillState(
        request=request,
        cache=prompt_cache,
        tokens_remaining=input_arr,
        last_token=last_token,
        tokens_processed=0,
        base_size=base_size,
        emitted_boundaries={},
        boundary_enabled=boundary_enabled,
        block_size=block_size,
        total_length=len(tokens),
    )


def _mixed_prefill_plan(scheduler, decode_rows: int, remaining: list[int]) -> list[int]:
    budget = scheduler.config.max_num_batched_tokens - decode_rows
    plan = []
    for count in remaining:
        chunk = min(scheduler.config.prefill_step_size, count, max(0, budget))
        plan.append(chunk)
        budget -= chunk
    return plan


def _mixed_prefill_decode_forward(
    model,
    decode_inputs,
    decode_cache,
    prefill_rows,
    *,
    return_decode_cache=False,
):
    from mlx_lm.models.cache import KVCache

    if not prefill_rows:
        raise ValueError("mixed forward requires non-empty prefill rows")
    decode_rows = (
        decode_cache
        if decode_cache and isinstance(decode_cache[0], list)
        else [decode_cache]
    )
    if len(decode_rows) != int(decode_inputs.shape[0]):
        raise ValueError("mixed forward requires one cache row per decode input")
    row_caches = decode_rows + [cache for cache, _ in prefill_rows]
    if not row_caches or not all(
        cache and all(isinstance(c, KVCache) for c in cache) for cache in row_caches
    ):
        raise TypeError("mixed prefill/decode requires independent KVCache rows")
    if len({len(cache) for cache in row_caches}) != 1:
        raise TypeError("mixed prefill/decode requires homogeneous cache layers")
    prefill_lengths = [int(tokens.shape[1]) for _, tokens in prefill_rows]
    if any(length < 1 for length in prefill_lengths):
        raise ValueError("mixed forward requires non-empty prefill rows")
    # BatchKVCache.offset retains each row's absolute position. MLX RoPE
    # accepts that vector directly, so unequal histories need no position
    # reset and left-padded rows attend only to their own valid history.
    merged = [
        row_caches[0][i].merge([cache[i] for cache in row_caches])
        for i in range(len(row_caches[0]))
    ]
    inputs = [decode_inputs[i : i + 1].tolist() for i in range(decode_inputs.shape[0])]
    inputs.extend(tokens[0].tolist() for _, tokens in prefill_rows)
    max_length = max(map(len, inputs))
    right_padding = [max_length - len(tokens) for tokens in inputs]
    padded = mx.array(
        [tokens + [0] * pad for tokens, pad in zip(inputs, right_padding)]
    )
    for cache in merged:
        cache.prepare(right_padding=right_padding)
    from mlx_lm.models.base import create_causal_mask

    mask = create_causal_mask(
        max_length,
        offset=merged[0]._idx,
        right_padding=mx.array(right_padding),
        left_padding=merged[0].left_padding,
    )
    original_make_masks = []
    try:
        for cache in merged:
            original_make_masks.append(cache.make_mask)
            cache.make_mask = _mixed_make_mask_factory(mask, max_length)
        logits = model(padded, cache=merged)
    finally:
        for cache, make_mask in zip(merged, original_make_masks):
            cache.make_mask = make_mask
    valid_indices = mx.array([max_length - pad - 1 for pad in right_padding])
    logits = mx.take_along_axis(logits, valid_indices[None, :, None], axis=1)[:, 0, :]
    mx.eval(logits, [c.state for c in merged])
    for cache in merged:
        cache.finalize()
    mx.eval([c.state for c in merged])
    for row, cache in enumerate(row_caches):
        for target, source in zip(cache, merged):
            extracted = source.extract(row)
            target.keys = extracted.keys
            target.values = extracted.values
            target.offset = extracted.offset
    logger.debug(
        "mixed prefill/decode forward decode=%d prefill=%d tokens=%d",
        decode_inputs.shape[0],
        sum(prefill_lengths),
        int(padded.size),
    )
    if return_decode_cache:
        return logits[: decode_inputs.shape[0]], decode_cache
    return logits[: decode_inputs.shape[0]]


_MIXED_MERGE_MAX_WASTE_POSITIONS = 256


def _mixed_make_mask_factory(mask, max_length):
    # The merged forward precomputes one causal mask for all layers. Any
    # layer requesting a per-layer windowed mask over a plain KVCache would
    # silently get wrong attention — fail visibly instead.
    def _mixed_make_mask(N, **kwargs):
        if max_length != N:
            raise RuntimeError(
                f"mixed forward mask shape mismatch: requested N={N}, "
                f"expected {max_length}"
            )
        if kwargs.get("window_size") is not None:
            raise RuntimeError("mixed forward cannot honor per-layer window_size masks")
        return mask

    return _mixed_make_mask


def _mixed_padding_waste_positions(scheduler, decode_rows: int) -> int | None:
    step_size = getattr(getattr(scheduler, "config", None), "prefill_step_size", None)
    if not isinstance(step_size, int) or not isinstance(decode_rows, int):
        logger.warning(
            "mixed merge cost gate unavailable: prefill_step_size=%r "
            "decode_rows=%r — declining merge (fail-visible)",
            step_size,
            decode_rows,
        )
        return None
    chunk_lengths = []
    for request in getattr(scheduler, "prefilling", ()) or ():
        state = scheduler._prefill_states.get(request.request_id)
        if state is None or state.tokens_remaining is None:
            continue
        chunk_lengths.append(min(step_size, int(state.tokens_remaining.shape[1])))
    for request in getattr(scheduler, "waiting", ()) or ():
        chunk_lengths.append(min(step_size, int(request.num_prompt_tokens) or 0))
    if not chunk_lengths:
        return decode_rows * max(0, step_size - 1)
    max_chunk = max(chunk_lengths)
    prefill_padding = sum(max_chunk - length for length in chunk_lengths)
    return decode_rows * max(0, max_chunk - 1) + prefill_padding


def _mixed_decline_reason(self) -> str | None:
    model = getattr(
        getattr(self.batch_generator, "_generation_batch", None), "model", None
    )
    if getattr(model, "_uses_mrope", False):
        return "mrope"
    if getattr(model, "_fusion_paged_pool", None) is not None:
        return "paged_pool"
    if getattr(model, "_fusion_mlx_mtp_decode_enabled", False):
        return "mtp_decode"
    if getattr(model, "_drafter", None) is not None:
        return "drafter"
    if getattr(model, "_drafter_model", None) is not None:
        return "drafter_model"
    if getattr(model, "_fusion_mlx_mtp_chain_k", None) is not None:
        return "mtp_chain_k"
    if getattr(self, "_vlm_mtp_active", False):
        return "vlm_mtp"
    if self.config.spec_decode != "none":
        return f"spec_decode={self.config.spec_decode}"
    if isinstance(getattr(self, "_turboquant_kv_bits", None), (int, float)) or (
        self.config.kv_cache_turboquant
    ):
        # Live attr first: auto-enabled TurboQuant (#2139) never sets the
        # CLI flag, so a config-only check made this decline reason
        # unfireable for auto-enabled runs. Numeric isinstance guard keeps
        # MagicMock auto-attributes (test fakes) from reading as enabled.
        return "turboquant"
    return None


def _log_mixed_decline(self, reason: str, *, merge_possible: bool = True) -> None:
    from .sched_schedule import _INLINE_PREFILL_TOKEN_LIMIT

    if not merge_possible:
        # No decode rows or no eligible prefill: there was no merge decision
        # to make. Counting these would make the counter measure scheduler
        # steps instead of gate decisions.
        logger.debug("mixed prefill not applicable: %s", reason)
        return
    counts = getattr(self, "_fusion_mixed_decline_counts", None)
    if counts is None:
        counts = {}
        self._fusion_mixed_decline_counts = counts
    counts[reason] = counts.get(reason, 0) + 1
    n = counts[reason]
    profile = getattr(self, "_step_profile", None)
    if isinstance(profile, dict) and "mixed_declines" in profile:
        profile["mixed_declines"] += 1
    in_window = bool(self.prefilling) or any(
        r.num_prompt_tokens > self.config.prefill_step_size + 1
        and r.num_prompt_tokens > _INLINE_PREFILL_TOKEN_LIMIT
        for r in self.waiting
    )
    if in_window or n == 1 or (n & (n - 1)) == 0:
        logger.info("mixed prefill declined: %s (decline #%d)", reason, n)


def _mixed_decode_rows(self):
    from mlx_lm.models.cache import BatchKVCache, KVCache

    from .monkeypatches import _realign_generation_batch_rows

    kill_switch = os.environ.get("FUSION_MLX_MIXED_PREFILL_DECODE", "")
    if kill_switch.strip().lower() in {"0", "false", "off", "no"}:
        self._log_mixed_decline("disabled by FUSION_MLX_MIXED_PREFILL_DECODE")
        return None
    if getattr(self, "_fusion_mixed_fallback", False):
        self._log_mixed_decline("fallback latch set")
        return None
    bg = self.batch_generator
    generation = getattr(bg, "_generation_batch", None)
    if generation is None or not generation.uids:
        uids = 0 if generation is None else len(generation.uids)
        self._log_mixed_decline(
            f"no generation batch (uids={uids})", merge_possible=False
        )
        return None
    model = generation.model
    reason = _mixed_decline_reason(self)
    if reason is not None:
        self._log_mixed_decline(reason)
        return None
    waste = _mixed_padding_waste_positions(self, len(generation.uids))
    if waste is None:
        self._log_mixed_decline("merge cost gate unavailable: invalid scheduler config")
        return None
    if waste > _MIXED_MERGE_MAX_WASTE_POSITIONS:
        self._log_mixed_decline(
            f"merge cost gate: padding waste {waste} positions exceeds "
            f"{_MIXED_MERGE_MAX_WASTE_POSITIONS}"
        )
        return None
    _realign_generation_batch_rows(generation)
    caches = generation.prompt_cache
    if not caches or not all(type(cache) is BatchKVCache for cache in caches):
        self._log_mixed_decline(
            "generation cache types=%s"
            % (sorted({type(c).__name__ for c in caches}) if caches else [])
        )
        return None
    independent = []
    for row in range(len(generation.uids)):
        extracted = [cache.extract(row) for cache in caches]
        if not extracted or not all(type(cache) is KVCache for cache in extracted):
            self._log_mixed_decline(
                "extracted cache types=%s"
                % (sorted({type(c).__name__ for c in extracted}) if extracted else [])
            )
            return None
        independent.append(extracted)
    self._fusion_mixed_generation = generation
    self._fusion_mixed_batch_cache = independent
    logger.info("mixed prefill selected %d decode rows", len(independent))
    return generation._next_tokens, independent


def _log_mixed_plan(self) -> None:
    mixed_state = getattr(self, "_fusion_mixed_state", None)
    if mixed_state is None:
        return
    rows = [
        (
            work["state"].request.request_id[-6:],
            work["n"],
            work["state"].tokens_processed,
        )
        for work in mixed_state.get("prefill_work", [])
    ]
    logger.info(
        "mixed step plan rows=%s decode_rows=%s forward_wall=%.3f",
        rows,
        mixed_state.get("decode_rows"),
        getattr(self, "_fusion_mixed_forward_wall_s", 0.0) or 0.0,
    )


def _commit_mixed_decode_rows(self) -> None:
    from mlx_lm.models.cache import BatchKVCache

    generation = getattr(self, "_fusion_mixed_generation", None)
    caches = getattr(self, "_fusion_mixed_batch_cache", None)
    if generation is not None and caches is not None:
        generation.prompt_cache = [
            BatchKVCache.merge([row[layer] for row in caches])
            for layer in range(len(caches[0]))
        ]
        mx.eval([cache.state for cache in generation.prompt_cache])
    self._fusion_mixed_generation = None
    self._fusion_mixed_batch_cache = None


def _run_mixed_prefill_step(self, execute) -> bool | None:
    from .sched_schedule import _INLINE_PREFILL_TOKEN_LIMIT

    if not self.prefilling and not any(
        r.num_prompt_tokens > self.config.prefill_step_size + 1
        and r.num_prompt_tokens > _INLINE_PREFILL_TOKEN_LIMIT
        for r in self.waiting
    ):
        self._log_mixed_decline(
            f"no eligible prefill (prefilling={len(self.prefilling)} "
            f"waiting={len(self.waiting)})",
            merge_possible=False,
        )
        return False
    from mlx_lm.models.cache import KVCache

    generation = getattr(
        getattr(self.batch_generator, "_generation_batch", None), "uids", None
    )
    logger.info(
        "mixed step entry: prefilling=%d running=%d gen_uids=%s",
        len(self.prefilling),
        len(self.running),
        len(generation) if generation is not None else None,
    )
    for request in self.prefilling:
        state = self._prefill_states.get(request.request_id)
        if state is not None and not all(
            type(cache) is KVCache for cache in state.cache
        ):
            cache_types = sorted({type(c).__name__ for c in state.cache})
            self._log_mixed_decline(
                f"unsupported prefill cache req={request.request_id} "
                f"types={cache_types}"
            )
            return False
    selected = _mixed_decode_rows(self)
    if selected is None:
        return False
    selected_generation = self._fusion_mixed_generation
    decode_inputs, decode_caches = selected
    decode_rows = len(decode_caches)
    plan = _mixed_prefill_plan(
        self,
        decode_rows,
        [
            self._prefill_states[request.request_id].tokens_remaining.shape[1]
            for request in self.prefilling
            if request.request_id in self._prefill_states
        ],
    )
    self._fusion_mixed_state = {
        "decode_inputs": decode_inputs,
        "decode_caches": decode_caches,
        "decode_rows": decode_rows,
        "prefill_rows": [],
        "prefill_tokens": 0,
        "prefill_work": [],
        "completed": [],
        "scheduled": [],
        "planned_prefills": plan,
    }
    try:
        execute()
        state = self._fusion_mixed_state
        if not state["prefill_rows"]:
            self._log_mixed_decline(
                f"callback produced no prefill rows (decode_rows={decode_rows})"
            )
            return None
        mixed_forward_start = time.perf_counter()
        logits = _mixed_prefill_decode_forward(
            self.model,
            decode_inputs,
            decode_caches,
            state["prefill_rows"],
        )
        mixed_forward_wall = time.perf_counter() - mixed_forward_start
        profile = getattr(self, "_step_profile", None)
        if profile is not None:
            profile["mixed_prefill_wall_s"] += mixed_forward_wall
            profile["mixed_decode_delay_s"] += mixed_forward_wall
        self._fusion_mixed_forward_wall_s = mixed_forward_wall
        self._log_mixed_plan()
        generation = getattr(self.batch_generator, "_generation_batch", None)
        if generation is not selected_generation:
            raise RuntimeError(
                "mixed decode generation batch changed before logits handoff"
            )
        generation._fusion_mixed_precomputed_logits = logits
        self._fusion_mixed_step_count = getattr(self, "_fusion_mixed_step_count", 0) + 1
        self._fusion_mixed_decode_tokens = decode_rows
        self._fusion_mixed_prefill_tokens = state["prefill_tokens"]
        # #2037 phase-1 totals: merged chunks are executed chunked-prefill
        # chunks too. Wall is tracked per-path (merged wall lives in
        # mixed_prefill_wall_s), so only chunk/token counts roll up here.
        _mprof = getattr(self, "_step_profile", None)
        if _mprof is not None:
            _mprof["prefill_chunks"] += len(state["prefill_rows"])
            _mprof["prefill_tokens"] += int(state["prefill_tokens"])
        self._commit_mixed_decode_rows()
        for work in state["prefill_work"]:
            self._record_chunk_transient(
                work["n"],
                work["pre_bytes"],
                get_phys_footprint(),
                request_id=work["state"].request.request_id,
                loop_label="mixed_step",
            )
            _finish_prefill_chunk(self, work["state"], work["n"])
        for request, prefill_state in state["completed"]:
            self._prefill_states.pop(request.request_id, None)
            self._emit_final_boundary_if_needed(prefill_state)
            _sync_and_clear_cache(self._stream)
            self._ensure_batch_generator(request.sampling_params)
            if self.batch_generator is None:
                raise RuntimeError(
                    "BatchGenerator unavailable after successful mixed prefill"
                )
            get_prefill_tracker().remove(request.request_id)
            self._insert_prefilled_request(request, prefill_state, state["scheduled"])
        return True
    except _PrefillAbortedError:
        # An abort race is not a mixed-forward failure: the step-level
        # handler owns abort cleanup. Latching fallback here would
        # permanently disable mixed scheduling after one routine cancel.
        generation = getattr(self, "_fusion_mixed_generation", None)
        if generation is not None:
            generation._fusion_mixed_precomputed_logits = None
        logger.info("mixed prefill step aborted; no fallback latch")
        raise
    except Exception:
        generation = getattr(self, "_fusion_mixed_generation", None)
        if generation is not None:
            generation._fusion_mixed_precomputed_logits = None
        self._fusion_mixed_fallback = True
        logger.exception(
            "mixed prefill/decode failed; propagating to fail-visible engine cleanup"
        )
        raise
    finally:
        self._fusion_mixed_generation = None
        self._fusion_mixed_batch_cache = None
        self._fusion_mixed_state = None


def _step_prefill_chunk(
    self, state: _PrefillState, *, n: int | None = None, mixed_forward=None
) -> bool:
    # A supplied callback shares this chunk with the selected decode forward.
    if state.tokens_remaining.shape[1] == 0:
        return True

    if mixed_forward is not None:
        mixed_state = getattr(self, "_fusion_mixed_state", None)
        if mixed_state is None:
            mixed_forward = None
        else:
            n = min(
                self.config.prefill_step_size if n is None else n,
                self.config.max_num_batched_tokens
                - mixed_state["decode_rows"]
                - mixed_state["prefill_tokens"],
                state.tokens_remaining.shape[1],
            )
            if n < 1:
                return False
    n = min(
        self.config.prefill_step_size if n is None else n,
        state.tokens_remaining.shape[1],
    )

    # #1259: ALIGN chunks to block boundaries (round up to a multiple of
    # block_size) instead of TRUNCATING each chunk to the next boundary.
    # The old min(n, delta) clamp made every chunk exactly block_size
    # tokens (64) whenever boundary snapshots were enabled — the #1204
    # throttle floor (>=512) could never apply and a 56k-token prompt ran
    # ~875 steps at ~0.6s each (~9min TTFT). Chunk starts are boundary-
    # aligned (base_size and all prior chunks are block multiples), so a
    # block-multiple chunk still ENDS exactly on a boundary and snapshots
    # fire at chunk end — just 8x less often, which also calms the
    # per-step boundary-snapshot disk-eviction storm from the same issue.
    if state.boundary_enabled and state.block_size > 0:
        n = ((n + state.block_size - 1) // state.block_size) * state.block_size
        n = min(n, state.tokens_remaining.shape[1])
        n = max(1, n)
        # #2135: walk only the keep window at the end of the final chunk
        # block-by-block (same rationale as the external path — walking
        # the whole chunk floods the boundary write queue).
        if (
            state.tokens_remaining.shape[1] > state.block_size
            and n >= state.tokens_remaining.shape[1]
            and _tail_walk_active(state.total_length)
        ):
            keep_span = (_TAIL_WALK_KEEP_BLOCKS + 1) * state.block_size
            remaining = state.tokens_remaining.shape[1]
            if remaining > keep_span:
                big = ((remaining - keep_span) // state.block_size) * state.block_size
                n = big if big > 0 else min(n, state.block_size)
            else:
                n = min(n, state.block_size)

    # Adaptive throttle — see _adaptive_chunk_size docstring. Raises
    # if even prefill_min_chunk_tokens would exceed the cap; #1405
    # cleanup paths in _schedule_waiting / _advance_chunked_prefills
    # convert that into a finish_reason="error" output for the client.
    n = self._adaptive_chunk_size(
        n,
        request_id=state.request.request_id,
        loop_label="chunked_step",
    )
    if mixed_forward is not None:
        mixed_state = getattr(self, "_fusion_mixed_state", None)
        if mixed_state is not None:
            remaining_budget = (
                self.config.max_num_batched_tokens
                - mixed_state["decode_rows"]
                - mixed_state["prefill_tokens"]
            )
            n = min(n, remaining_budget, state.tokens_remaining.shape[1])
            # The mixed budget clamp can truncate a block-rounded chunk to a
            # non-multiple; round DOWN so tokens_processed stays boundary-
            # aligned and _finish_prefill_chunk's boundary snapshots keep
            # firing for this request.
            if state.boundary_enabled and state.block_size > 0:
                aligned = (n // state.block_size) * state.block_size
                if aligned >= 1:
                    n = aligned
                else:
                    logger.warning(
                        "mixed budget clamp below one block (n=%d block=%d) "
                        "— boundary alignment deferred",
                        n,
                        state.block_size,
                    )
            if n < 1:
                return False

    chunk = state.tokens_remaining[:, :n]
    if mixed_forward is not None:
        from mlx_lm.models.cache import KVCache

        mixed_state = getattr(self, "_fusion_mixed_state", None)
        if mixed_state is not None and not all(
            type(cache) is KVCache for cache in state.cache
        ):
            # A request admitted from the waiting queue during this execute()
            # bypassed the gate-time cache-type check in
            # _run_mixed_prefill_step; route it through the sequential path
            # instead of letting an unsupported cache reach the merged
            # forward (which would TypeError and latch fallback).
            self._log_mixed_decline(
                f"unsupported admitted prefill cache req={state.request.request_id} "
                f"types={sorted({type(c).__name__ for c in state.cache})}"
            )
            mixed_state = None
        if mixed_state is not None:
            request_id = state.request.request_id
            uid = state.request.batch_uid
            if uid is None:
                uid = self.request_id_to_uid.get(request_id)
            pending_abort_ids = getattr(self, "_pending_abort_ids", None)
            if (
                isinstance(pending_abort_ids, set)
                and pending_abort_ids
                and (
                    request_id in pending_abort_ids
                    or (uid is not None and self._check_pending_aborts_for_uids([uid]))
                )
            ):
                logger.info(
                    "mixed prefill interrupted before forward req=%s processed=%d",
                    request_id,
                    state.tokens_processed,
                )
                raise _PrefillAbortedError(
                    [uid] if uid is not None else [],
                    state.tokens_processed,
                )
            _throttle_pre = get_phys_footprint()
            mixed_state["prefill_rows"].append((state.cache, chunk))
            mixed_state["prefill_work"].append(
                {"state": state, "n": n, "pre_bytes": _throttle_pre}
            )
            mixed_state["prefill_tokens"] += n
            state.tokens_remaining = state.tokens_remaining[:, n:]
            state.tokens_processed += n
        else:
            mixed_forward = None
            logger.debug(
                "mixed prefill/decode fallback before forward req=%s chunk=%d",
                state.request.request_id,
                n,
            )
    if mixed_forward is None:
        state.tokens_remaining = state.tokens_remaining[:, n:]
        drafter = _block_drafter_for(self.model)
        prefill_start = int(
            getattr(state.request, "cached_tokens", 0) or state.base_size
        )
        chunk_start = prefill_start + state.tokens_processed
        chunk_kwargs: dict[str, Any] = {}
        capture_slice = None
        if drafter is not None:
            if state.tokens_processed == 0:
                _dflash_prepare_request(self, state.request, prefill_start)
            keep_from = len(state.request.prompt_token_ids) - drafter.window
            if (chunk_start + n) > keep_from:
                chunk_kwargs["capture_layer_ids"] = list(drafter.target_layer_ids)
                capture_slice = max(0, keep_from - chunk_start)
        _throttle_pre = get_phys_footprint()
        # Retry a sequential OOM once. A mixed forward cannot be retried
        # after consuming cache state without risking duplicate tokens.
        try:
            if _PREFILL_PROF:
                _prof_t0 = time.perf_counter()
            _metrics_t0 = time.perf_counter()
            out = self.model(chunk, cache=state.cache, **chunk_kwargs)
            eval_targets = [c.state for c in state.cache]
            if capture_slice is not None and getattr(out, "hidden_states", None):
                eval_targets.extend(out.hidden_states)
            mx.eval(eval_targets)
            # #2037: executed-chunk counters (wall covers model forward + eval).
            _prof = getattr(self, "_step_profile", None)
            if _prof is not None:
                _prof["prefill_chunks"] += 1
                _prof["prefill_tokens"] += int(n)
                _prof["prefill_wall_s"] += time.perf_counter() - _metrics_t0
            if _PREFILL_PROF:
                logger.info(
                    "prefill-prof chunk=%d model+eval=%.1fms req=%s",
                    n,
                    (time.perf_counter() - _prof_t0) * 1000,
                    state.request.request_id[:8],
                )
        except (MemoryError, RuntimeError) as _oom_exc:
            _oom_msg = str(_oom_exc).lower()
            _is_oom = isinstance(_oom_exc, MemoryError) or any(
                p in _oom_msg
                for p in (
                    "out of memory",
                    "metal out of memory",
                    "allocation failed",
                    "device out of memory",
                )
            )
            if not _is_oom:
                raise
            if state.request.prefill_oom_retries >= 1:
                logger.error(
                    "prefill OOM retry exhausted for %s (chunk=%d): %s",
                    state.request.request_id,
                    n,
                    _oom_exc,
                )
                # #2111: before letting the request die, try pausing a
                # running row to free its KV, then retry this chunk once.
                paused_rid = None
                try:
                    paused_rid = self._pause_victim_for_pressure()
                except Exception:
                    logger.debug("pause-victim attempt failed", exc_info=True)
                if paused_rid is not None:
                    from ..server_metrics import get_server_metrics

                    get_server_metrics().record_pause_event(saved_request=1)
                    logger.info(
                        "prefill OOM: paused %s to free KV, retrying chunk for %s",
                        paused_rid,
                        state.request.request_id,
                    )
                    try:
                        mx.clear_cache()
                    except Exception:
                        logger.debug(
                            "mx.clear_cache failed in pause-retry path",
                            exc_info=True,
                        )
                    out = self.model(chunk, cache=state.cache, **chunk_kwargs)
                    eval_targets = [c.state for c in state.cache]
                    if capture_slice is not None and getattr(
                        out, "hidden_states", None
                    ):
                        eval_targets.extend(out.hidden_states)
                    mx.eval(eval_targets)
                else:
                    from ..server_metrics import get_server_metrics

                    get_server_metrics().record_request_pressure_kill("prefill_oom")
                    raise
            state.request.prefill_oom_retries += 1
            logger.warning(
                "prefill OOM for %s (chunk=%d) — clearing MLX cache and retrying once: %s",
                state.request.request_id,
                n,
                _oom_exc,
            )
            try:
                mx.clear_cache()
            except Exception:
                logger.debug("mx.clear_cache failed in OOM retry path", exc_info=True)
            out = self.model(chunk, cache=state.cache, **chunk_kwargs)
            eval_targets = [c.state for c in state.cache]
            if capture_slice is not None and getattr(out, "hidden_states", None):
                eval_targets.extend(out.hidden_states)
            mx.eval(eval_targets)
        if capture_slice is not None:
            _dflash_seed_prefill(
                self, state.request, out, capture_slice, chunk_start + capture_slice
            )
        _throttle_post = get_phys_footprint()
        self._record_chunk_transient(
            n,
            _throttle_pre,
            _throttle_post,
            request_id=state.request.request_id,
            loop_label="chunked_step",
        )
        state.tokens_processed += n

    if mixed_forward is not None:
        return state.tokens_remaining.shape[1] == 0
    return _finish_prefill_chunk(self, state, n)


def _finish_prefill_chunk(self, state: _PrefillState, n: int) -> bool:
    # Early TurboQuant conversion: quantize after the FIRST chunk instead
    # of the post-prefill epilogue. During prefill the KV cache is plain
    # fp16 (64 kB/token on Qwen3.8-27B), so a 1M-token prefill held 64 GB
    # of fp16 KV and aborted at the hard memory tier at ~424k tokens; the
    # packed 24.8 kB/token TQ state only applied to decode. Converting
    # the first-chunk history (2048 tokens, ~8 MB/layer) and letting every
    # later chunk quantize on append caps prefill KV at the packed size.
    # Runs BEFORE the boundary snapshot so all blocks of one request are
    # stored with the same (post-conversion) layer signature - mixed fp16
    # and packed blocks of one layer are refused at restore.
    _maybe_early_tq_convert(self, state)

    # Boundary snapshot
    if state.boundary_enabled:
        total_tokens = state.base_size + state.tokens_processed
        rid = state.request.request_id
        if (
            total_tokens > 0
            and total_tokens % state.block_size == 0
            and state.emitted_boundaries.get(rid, -1) < total_tokens
        ):
            # #2135: snapshots inside the tail walk are eviction-
            # protected — the stored chain must stay contiguous.
            # Only the last few block boundaries are emitted — see
            # _TAIL_WALK_KEEP_BLOCKS.
            tail_chain = (
                _tail_chain_emit(state.total_length, total_tokens, state.block_size)
                and state.total_length - total_tokens <= self.config.prefill_step_size
            )
            self._emit_prefill_boundary_snapshot(
                state.request,
                state.cache,
                total_tokens,
                tail_chain=tail_chain,
            )
            state.emitted_boundaries[rid] = total_tokens

    # Progress callback so the admin UI prefilling list advances during
    # chunked prefill. _do_external_prefill calls _on_prompt_progress
    # via the temp_uid mapping; the chunked path has no temp uid so we
    # talk to the tracker directly with the request_id.
    get_prefill_tracker().update(
        state.request.request_id,
        state.tokens_processed,
        state.total_length - 1,
        (
            os.path.basename(self.config.model_name.rstrip("/"))
            if self.config.model_name
            else ""
        ),
    )

    # Memory monitoring — use max(active, phys_footprint) so MLX cache
    # pool and IOAccelerator-backed allocations that don't show up in
    # mx.get_active_memory() still trigger the guard. Matches the
    # _do_external_prefill check; on macOS jetsam watches
    # phys_footprint, so the active-only check could miss the page
    # before the kernel kills us.
    #
    # Unlike the inline (external) prefill path which clears the MLX
    # buffer cache on every chunk, the chunked path defers clears to
    # boundary snapshots to avoid GPU stalls.  This means MLX's buffer
    # cache accumulates freed intermediates between clears, inflating
    # both mx.get_active_memory() and phys_footprint.  When we detect
    # the soft watermark has been crossed, we clear the cache and
    # re-measure so the hard/soft checks compare against actual
    # in-use memory, not stale cached buffers.
    if self._memory_limit_bytes > 0:
        current = max(mx.get_active_memory(), get_phys_footprint())
        _hard = self._memory_hard_limit_bytes
        _soft = self._memory_limit_bytes
        # If over the soft watermark, clear MLX buffer cache and
        # re-measure.  The inflated measurement from cached-but-freed
        # Metal buffers causes false-positive OOM warnings and
        # aborts (observed 103-118GB reported for a 27B model that
        # fits in ~40GB after cache reclaim).
        if current > _soft:
            _sync_and_clear_cache(self._stream)
            current = max(mx.get_active_memory(), get_phys_footprint())
            logger.debug(
                "[memcheck:chunked_step] rid=%s n=%d processed=%d/%d "
                "current=%.3fGB soft=%.3fGB hard=%.3fGB %s "
                "(post-clear)",
                state.request.request_id,
                n,
                state.tokens_processed,
                state.total_length - 1,
                current / 1024**3,
                _soft / 1024**3,
                _hard / 1024**3,
                "OVER_HARD" if _hard > 0 and current > _hard else "OVER_SOFT",
            )
        if (
            self._memory_hard_limit_bytes > 0
            and current > self._memory_hard_limit_bytes
        ):
            raise RuntimeError(
                f"Memory limit exceeded during chunked prefill at "
                f"{state.tokens_processed}/{state.total_length - 1} tokens: "
                f"{current / 1024**3:.1f}GB exceeds ceiling "
                f"{self._memory_hard_limit_bytes / 1024**3:.1f}GB"
            )
        elif current > self._memory_limit_bytes:
            logger.warning(
                f"Chunked prefill above max_bytes at "
                f"{state.tokens_processed} tokens: "
                f"{current / 1024**3:.1f}GB > "
                f"{self._memory_limit_bytes / 1024**3:.1f}GB "
                f"(ceiling: "
                f"{self._memory_hard_limit_bytes / 1024**3:.1f}GB)"
            )

    # MEMFIX: clear MLX buffer cache after EVERY chunk, not just at
    # boundary/final.  The prior "defer to boundaries" design let
    # intermediate Metal buffers (attention matrices, activation
    # intermediates) accumulate across chunks, inflating phys_footprint
    # to 113GB+ for a 40K-token prefill on a 27B hybrid-attention VLM —
    # far above the ~25GB the model+KV actually need.  The GPU stall
    # from mx.synchronize()+clear_cache() is ~1-5ms per chunk, negligible
    # vs multi-second chunk processing time.  The memory-monitoring block
    # above may have already cleared under pressure; this is the
    # unconditional non-pressure-path clear.
    is_final = state.tokens_remaining.shape[1] == 0
    # Long-prefill memory curve: the 1M-token run aborted at the hard
    # tier (424k tokens, 114.1 GB) with ~45 GB unaccounted for. This
    # per-chunk curve separates MLX active (live arrays), MLX cache
    # (freed-but-cached buffers) and kernel phys_footprint so the
    # dominant superlinear term can be identified instead of guessed.
    if (state.base_size + state.total_length - 1) > 65536:
        logger.info(
            "[memcheck:chunk] rid=%s processed=%d/%d ctx=%d active=%.2fGB "
            "peak=%.2fGB cache=%.2fGB phys=%.2fGB",
            state.request.request_id,
            state.base_size + state.tokens_processed,
            state.base_size + state.total_length - 1,
            state.base_size + state.total_length - 1,
            mx.get_active_memory() / 1024**3,
            mx.get_peak_memory() / 1024**3,
            mx.get_cache_memory() / 1024**3,
            get_phys_footprint() / 1024**3,
        )
        mx.reset_peak_memory()
    _sync_and_clear_cache(self._stream)
    self._last_mlx_active_memory_bytes = int(mx.get_active_memory())
    return is_final


def _maybe_early_tq_convert(self, state: _PrefillState) -> None:
    """Quantize the KV cache after the FIRST chunked-prefill chunk.

    See the call site in _step_prefill_chunk for the memory rationale.
    Once per request: the flag on the state guards repeats, and a
    negative decision (outlier gate, no TQ bits) is final so the rest
    of the prefill keeps fp16 without re-probing every chunk.
    """
    if getattr(state, "_tq_early_converted", False):
        return
    if getattr(self, "_turboquant_kv_bits", None) is None:
        return
    if not state.cache or not self._turboquant_eligible(state.cache):
        return
    from mlx_lm.models.cache import KVCache

    convertible = any(
        isinstance(c, KVCache)
        or (hasattr(c, "caches") and any(isinstance(x, KVCache) for x in c.caches))
        for c in state.cache
    )
    if not convertible:
        # Nothing fp16 left to convert (restored TQ layers, already
        # quantized, or a pure ArraysCache model) - final decision.
        state._tq_early_converted = True
        return
    # #2152: the conversion materializes the full first-chunk fp16 KV and
    # quantizes it with a 10-20x transient peak, all inside one scheduler
    # step with no memory probe between the last chunk-end check and the
    # spike. At/above the soft limit that peak crosses the hard ceiling and
    # macOS jetsam SIGKILLs the process with no log trace. Skip instead —
    # decode continues fp16 under the existing reject + throttle regime.
    if getattr(self, "_memory_limit_bytes", 0) > 0:
        current = max(mx.get_active_memory(), get_phys_footprint())
        if current >= self._memory_limit_bytes:
            state._tq_early_converted = True
            logger.warning(
                "TurboQuant: early conversion skipped for %s - memory "
                "%.1fGB at/above soft limit %.1fGB; prefill stays fp16 "
                "(#2152)",
                state.request.request_id,
                current / 1024**3,
                self._memory_limit_bytes / 1024**3,
            )
            return
    state._tq_early_converted = True
    try:
        from . import sched_cache as _sched_cache_mod
        from .sched_token import _turboquant_kv_outlier_layers

        _sched_cache_mod._materialize_cache_storage(state.cache)
        _sync_and_clear_cache(self._stream)
        # Outlier gate on the first-chunk sample instead of the full
        # history: extreme KV key outliers are a per-layer property of
        # the model, and 2048 tokens are statistically representative.
        # Cancelling here leaves the whole prefill fp16 (old behavior).
        if _turboquant_kv_outlier_layers(self, state.cache):
            logger.warning(
                "TurboQuant: early conversion skipped for %s - outlier key "
                "states detected on the first chunk; prefill stays fp16",
                state.request.request_id,
            )
            return
        _tq_n = self._apply_turboquant_kv_convert(state.cache)
        if _tq_n > 0:
            # #1890: flag the request so the response can carry the
            # quantization signal (early conversion = the whole generation
            # runs on 4-bit KV).
            _tq_bits = float(getattr(self, "_turboquant_kv_bits", 0) or 0)
            state.request.kv_cache_quantized_bits = _tq_bits
            getattr(self, "_tq_quantized_requests", {})[
                state.request.request_id
            ] = _tq_bits
            logger.warning(
                "TurboQuant: request %s KV early-converted to %s-bit after "
                "first chunk (%d layers) — precision affected (#1890)",
                state.request.request_id,
                _tq_bits,
                _tq_n,
            )
    except Exception as e:
        logger.warning(
            "TurboQuant: early conversion failed for %s (%s) - prefill "
            "continues fp16, epilogue will retry",
            state.request.request_id,
            e,
        )


def _emit_final_boundary_if_needed(self, state: _PrefillState) -> None:
    """Emit a final boundary snapshot if the prefill landed on a boundary."""
    # #1532: chunked prefill leaves the last token for insert(), so
    # state.cache holds the kickoff state at prompt_len - 1 regardless of
    # boundary alignment — persist the tail snapshot before returning.
    self._maybe_capture_tail_snapshot(
        state.request, state.cache, state.base_size + state.tokens_processed
    )
    if not state.boundary_enabled:
        return
    total_tokens = state.base_size + state.tokens_processed
    rid = state.request.request_id
    if (
        total_tokens > 0
        and total_tokens % state.block_size == 0
        and state.emitted_boundaries.get(rid, -1) < total_tokens
    ):
        self._emit_prefill_boundary_snapshot(state.request, state.cache, total_tokens)
    elif (
        # #1532: prompt-end snapshot at N-1. Chunked prefill stops one token
        # short of the prompt end (the last token is fed at generation
        # kickoff), so the cache here holds exactly the prompt-prefix state a
        # repeated identical prompt needs: block-chain match to the last full
        # block + this tail, leaving the final token to prefill. Without it
        # the trailing partial block (up to block_size-1 tokens, 2047 for
        # hybrid models) is re-prefilled on every repeat. Skip when nothing
        # was prefilled in this state (exact/prefix hit reused the tail).
        total_tokens % state.block_size != 0
        and total_tokens > 0
        and state.tokens_processed > 0
        and state.emitted_boundaries.get(rid, -1) < total_tokens
    ):
        self._emit_prefill_boundary_snapshot(
            state.request,
            state.cache,
            total_tokens,
            require_aligned=False,
            prompt_end=True,
        )


def _insert_prefilled_request(
    self,
    request: "Request",
    state: _PrefillState,
    scheduled: "list[Request]",
) -> None:
    """Insert a fully-prefilled request into BatchGenerator.

    Handles the batch_generator.insert() call, uid bookkeeping, and moving
    the request to self.running. Called from both the inline chunked path
    (first chunk completed immediately) and _advance_chunked_prefills()
    (last chunk completed across steps).

    Precondition: state.sampler, state.sm, state.per_row_lps are set.
    """
    if request.sampling_params.seed is not None:
        mx.random.seed(request.sampling_params.seed)

    # TurboQuant KV epilogue: mirror the external-prefill / cache-hit path
    # (sched_schedule._schedule_waiting) so chunked prefill also lands a
    # quantized cache. Materialize lazy KV arrays first, flush the Metal
    # cache pool, then convert eligible KVCache layers in place. Without
    # this, chunked-prefill requests keep fp16 KV and silently skip the
    # memory savings the user configured via _turboquant_kv_bits.
    if (
        state.cache is not None
        and getattr(self, "_turboquant_kv_bits", None) is not None
        and self._turboquant_eligible(state.cache)
    ):
        from . import sched_cache as _sched_cache_mod

        _sched_cache_mod._materialize_cache_storage(state.cache)
        _sync_and_clear_cache(self._stream)
        _tq_n = self._apply_turboquant_kv_convert(state.cache)
        if _tq_n > 0 and request.kv_cache_quantized_bits is None:
            # #1890: flag the request so the response can carry the
            # quantization signal.
            _tq_bits = float(getattr(self, "_turboquant_kv_bits", 0) or 0)
            request.kv_cache_quantized_bits = _tq_bits
            getattr(self, "_tq_quantized_requests", {})[request.request_id] = _tq_bits
            logger.warning(
                "TurboQuant: request %s KV converted to %s-bit at prefill "
                "epilogue (%d layers) — precision affected (#1890)",
                request.request_id,
                _tq_bits,
                _tq_n,
            )

    per_row_lps = state.per_row_lps if state.per_row_lps is not None else []
    # Seed the per-row token history with the prefilled prompt prefix
    # (everything except state.last_token, which BatchGenerator processes
    # via ``prompts``). Mirrors the all_tokens seed in _schedule_waiting.
    prompt_ids = request.prompt_token_ids
    seed_prefix = prompt_ids[: len(prompt_ids) - len(state.last_token)]
    if state.cache:
        logger.info(
            "batch insert request=%s cache_type=%s off=%s ncache=%d",
            request.request_id,
            type(state.cache[0]).__name__,
            getattr(state.cache[0], "offset", "?"),
            len(state.cache),
        )
    uids = self.batch_generator.insert(
        [state.last_token],
        max_tokens=[request.sampling_params.max_tokens],
        caches=[state.cache] if state.cache else None,
        all_tokens=[seed_prefix],
        samplers=[state.sampler],
        logits_processors=[per_row_lps],
        stop_sequences=[state.sm],
    )

    if uids:
        _register_uid_rows(self.model, uids, [state.sampler], [per_row_lps])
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

        # Namespace fix (#955): store pool-side request id (pool_N) on the
        # scheduler Request so _sync_paged_pool_active builds the correct
        # active_ids set. pool tags blocks with pool_N, NOT scheduler UUID.
        if state.cache:
            _pc_rid = getattr(state.cache[0], "request_id", None)
            if _pc_rid is not None:
                request._fusion_pool_id = _pc_rid
                request._fusion_pool_generation = getattr(
                    state.cache[0], "_registry_generation", None
                )

        # CoW donor registration: record this request's prefilled prefix
        # chain-hash -> per-layer GPU phys block ids so a later same-prefix
        # concurrent request can donate (refcount-share) instead of
        # recomputing prefill. No-op when CoW two-level KV is OFF (no binder).
        if state.cache is not None:
            try:
                from ..custom_kernels.fusion_paged_kv import register_donor_prefix

                pool = getattr(self.model, "_fusion_paged_pool", None)
                block_size = pool.block_size if pool is not None else 0
                bac_name = getattr(self.block_aware_cache, "model_name", None)
                register_donor_prefix(
                    self.model,
                    state.cache,
                    request.prompt_token_ids,
                    block_size,
                    model_name=bac_name,
                    extra_keys=request.vlm_extra_keys_for_cache,
                )
            except Exception as exc:
                logger.debug(
                    "CoW register_donor_prefix skipped for %s: %s",
                    request.request_id,
                    exc,
                )

        if hasattr(self.model, "register_rope_delta"):
            self.model.register_rope_delta(uid, request.rope_deltas)

        self.total_prompt_tokens += request.num_prompt_tokens
        cache_info = (
            f", {request.cached_tokens} cached" if request.cached_tokens > 0 else ""
        )
        logger.debug(
            "Scheduled chunked-prefill request %s (uid=%d) with %d tokens (%d total)%s",
            request.request_id,
            uid,
            len(state.last_token),
            request.num_prompt_tokens,
            cache_info,
        )


def _advance_chunked_prefills(
    self,
    scheduled: "list[Request]",
    rejected: "list[RequestOutput]",
    mixed_forward=None,
) -> None:
    """Process one prefill chunk per in-flight chunked-prefill request.

    Called at the start of each step() before _schedule_waiting(). Each
    call advances every request in self.prefilling by one prefill_step_size
    chunk. When a request's prefill completes it is inserted into
    BatchGenerator and moved to self.running.

    Args:
        scheduled: The step's running list of newly-scheduled requests;
            completed chunked-prefill requests are appended here.
        rejected: Per-step rejected outputs. A chunked prefill that hits
            the memory hard limit emits a finish_reason="error" entry
            here so the engine can surface the failure to the client.
    """
    if not self.prefilling:
        self._last_step_prefill_chunks = 0
        return

    # #2037: per-step executed-chunk count. The decode branch reads this
    # after the decode advance to classify mixed steps (see _step_profile).
    self._last_step_prefill_chunks = 0

    # #1706 (Gate W3): a real request landing mid-round must not wait for
    # the whole warm replay burst. Chunked prefill advances states in
    # admission order, so warm heads admitted first prefill completely
    # before the real request's first chunk runs (measured +4.9-8.4s probe
    # delay). Generalized (biz pipeline, 2026-11): chunk yielding is
    # priority-based instead of a warm/real special case. A request's
    # chunk is held for this step whenever any OTHER request with a
    # strictly higher priority (lower int) exists anywhere in the
    # scheduler. Warm requests carry priority=10 (#1705), so real
    # traffic (default 0) holds them back exactly as before. Priority
    # state is resumable (tokens_remaining), so yielding at a chunk
    # boundary is free and held chunks resume once higher-priority
    # traffic drains.
    queues = [self.waiting, self.prefilling]
    if isinstance(self.running, dict):
        queues.append(self.running.values())
    else:
        queues.append(self.running)
    # Strictest (lowest int) priority among all other known requests.
    external_min_priority: int | None = None
    for q in queues:
        for r in q:
            p = int(getattr(r, "priority", 0) or 0)
            if external_min_priority is None or p < external_min_priority:
                external_min_priority = p

    still_prefilling: deque[Request] = deque()

    for request in self.prefilling:
        rid = request.request_id
        state = self._prefill_states.get(rid)

        # State missing means the request was aborted and cleaned up by
        # _do_abort_request() between steps — just skip it.
        if state is None:
            continue

        if external_min_priority is not None and external_min_priority < int(
            getattr(request, "priority", 0) or 0
        ):
            # Higher-priority traffic present: hold this chunk back (see
            # the priority comment above) and keep its place in the queue.
            still_prefilling.append(request)
            continue

        try:
            if mixed_forward is None:
                done = self._step_prefill_chunk(state)
            else:
                done = self._step_prefill_chunk(state, mixed_forward=mixed_forward)
            self._last_step_prefill_chunks += 1
        except _PrefillAbortedError:
            # Request aborted mid-chunk. Discard state; the abort will
            # be fully processed by _process_pending_aborts() next step.
            self._prefill_states.pop(rid, None)
            continue
        except RuntimeError as e:
            self._prefill_states.pop(rid, None)
            # Issue #2021: a long-prefill request's fallback deepcopy
            # snapshots can hold tens of GB — drop them here or the next
            # request in this process starts from the inflated baseline.
            _discard_prefill_boundary_state(self, rid)
            if _requeue_prefill_after_metal_kill(self, request, e):
                continue
            logger.error("Chunked prefill failed for %s: %s", rid, e)
            self._release_paged_cache_for_request(rid)
            self.requests.pop(rid, None)
            get_prefill_tracker().remove(rid)
            # Drop Metal cache pool buffers held by the aborted chunk's
            # forward / mx.eval transients. Without this, enforcer keeps
            # seeing the burst footprint until the next mx.clear_cache().
            _sync_and_clear_cache()
            # Surface the failure to the engine. Without this, the
            # request is silently dropped and the client hangs.
            rejected.append(
                RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="error",
                    error=str(e),
                )
            )
            continue
        except PrefillMemoryExceededError as e:
            # Deterministic capacity rejection (the preflight guard's typed
            # error class): never retried as transient OOM — surface with
            # error_code so the route layer maps it to a 4xx-class response
            # (matches the _schedule_waiting preflight rejection contract).
            # PrefillMemoryExceededError is not a RuntimeError subclass, so
            # without this branch it would propagate uncaught out of the
            # scheduling loop.
            logger.error("Chunked prefill capacity-exceeded for %s: %s", rid, e)
            self._prefill_states.pop(rid, None)
            # Issue #2021: drop fallback deepcopy snapshots with the state.
            _discard_prefill_boundary_state(self, rid)
            self._release_paged_cache_for_request(rid)
            self.requests.pop(rid, None)
            get_prefill_tracker().remove(rid)
            _sync_and_clear_cache()
            rejected.append(
                RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="error",
                    error=str(e),
                    error_code="prefill_memory_exceeded",
                    error_metadata={
                        "request_id": e.request_id,
                        "estimated_bytes": e.estimated_bytes,
                        "limit_bytes": e.limit_bytes,
                    },
                )
            )
            continue

        if not done:
            still_prefilling.append(request)
            continue

        if mixed_forward is not None:
            mixed_state = getattr(self, "_fusion_mixed_state", None)
            if mixed_state is not None:
                mixed_state["completed"].append((request, state))
                mixed_state["scheduled"] = scheduled
                continue

        # Prefill complete — emit final boundary snapshot and insert.
        self._prefill_states.pop(rid, None)
        self._emit_final_boundary_if_needed(state)
        _sync_and_clear_cache(self._stream)

        # Ensure a BatchGenerator exists (may not if all requests were
        # previously in chunked prefill with no running decode).
        self._ensure_batch_generator(request.sampling_params)
        if self.batch_generator is None:
            # Unlikely, but if BG creation fails put request back.
            logger.error(
                "BatchGenerator unavailable at chunked-prefill completion "
                "for %s; requeueing.",
                rid,
            )
            still_prefilling.append(request)
            self._prefill_states[rid] = state
            continue

        # Clean up the prefill-progress tracker entry.
        get_prefill_tracker().remove(rid)

        self._insert_prefilled_request(request, state, scheduled)

    self.prefilling = still_prefilling
