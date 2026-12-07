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
from typing import TYPE_CHECKING, Any, Optional

import mlx.core as mx
from mlx_lm.generate import (
    BatchGenerator,
)

# NaiveStreamingDetokenizer moved from mlx_lm.generate to
# mlx_lm.tokenizer_utils in newer mlx-lm releases. Import with
# fallback so _get_detokenizer guard still works.
try:
    from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer
except ImportError:
    try:
        from mlx_lm.generate import NaiveStreamingDetokenizer
    except ImportError:
        NaiveStreamingDetokenizer = None  # type: ignore
from mlx_lm.sample_utils import make_logits_processors

from ..prefill_progress import get_prefill_tracker
from ..request import SamplingParams
from ..utils.sampling import make_sampler as _make_sampler

if TYPE_CHECKING:
    from ..parsers.output_parser import OutputParserSession

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.


def _load_generation_config_eos(self) -> set[int] | None:
    """Load EOS token IDs from generation_config.json if available."""
    try:
        model_path = getattr(self.tokenizer, "name_or_path", None)
        if not model_path:
            return None
        import json
        import os

        gc_path = os.path.join(model_path, "generation_config.json")
        if not os.path.exists(gc_path):
            # name_or_path may be a HuggingFace repo ID (e.g. for VLM
            # tokenizers loaded via AutoProcessor).  Try the HF cache.
            try:
                from huggingface_hub import try_to_load_from_cache

                cached = try_to_load_from_cache(model_path, "generation_config.json")
                if cached and isinstance(cached, str):
                    gc_path = cached
                else:
                    return None
            except (ImportError, Exception):
                return None
        with open(gc_path) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id")
        if eos is None:
            return None
        if isinstance(eos, list):
            result = set(eos)
        else:
            result = {eos}
        # Only return if there are tokens beyond what tokenizer already provides
        tokenizer_eos = getattr(self.tokenizer, "eos_token_id", None)
        if tokenizer_eos is not None:
            existing = (
                {tokenizer_eos}
                if isinstance(tokenizer_eos, int)
                else set(tokenizer_eos)
            )
            extra = result - existing
            if extra:
                logger.info(
                    f"Loaded {len(extra)} additional EOS token(s) from "
                    f"generation_config.json: {extra}"
                )
                return result
        return result
    except Exception as e:
        logger.debug(f"Could not load generation_config.json: {e}")
        return None


def _load_generation_config_suppress_tokens(self) -> set[int]:
    """Load suppress_tokens from generation_config.json if available.

    Standard HF field: tokens forbidden during generation (e.g. tokens
    that trigger runaway/recursive output). Mirrors _load_generation_config_eos
    path resolution (local dir then HF cache). Returns empty set on any
    miss so callers can treat it as always-present.
    """
    try:
        model_path = getattr(self.tokenizer, "name_or_path", None)
        if not isinstance(model_path, str) or not model_path:
            return set()
        import json
        import os

        gc_path = os.path.join(model_path, "generation_config.json")
        if not os.path.exists(gc_path):
            try:
                from huggingface_hub import try_to_load_from_cache

                cached = try_to_load_from_cache(model_path, "generation_config.json")
                if cached and isinstance(cached, str):
                    gc_path = cached
                else:
                    return set()
            except (ImportError, Exception):
                return set()
        with open(gc_path) as f:
            gc = json.load(f)
        raw = gc.get("suppress_tokens")
        if raw is None:
            return set()
        if isinstance(raw, list):
            ids = {int(t) for t in raw}
        else:
            ids = {int(raw)}
        if ids:
            logger.info(
                f"Loaded {len(ids)} suppress token(s) from generation_config.json: {ids}"
            )
        return ids
    except Exception as e:
        logger.debug(f"Could not load suppress_tokens: {e}")
        return set()


def _get_stop_tokens(self) -> set[int]:
    """Get stop token IDs from tokenizer and generation_config."""
    stop_tokens = set()
    if (
        hasattr(self.tokenizer, "eos_token_id")
        and self.tokenizer.eos_token_id is not None
    ):
        if isinstance(self.tokenizer.eos_token_id, list):
            stop_tokens.update(self.tokenizer.eos_token_id)
        else:
            stop_tokens.add(self.tokenizer.eos_token_id)
    if (
        hasattr(self.tokenizer, "eos_token_ids")
        and self.tokenizer.eos_token_ids is not None
    ):
        eos_ids = self.tokenizer.eos_token_ids
        if isinstance(eos_ids, int):
            stop_tokens.add(eos_ids)
        else:
            stop_tokens.update(eos_ids)
    # Union the private wrapper stop set grown by
    # ``augment_eos_token_ids_from_generation_config`` (e.g. Gemma 3's
    # ``<end_of_turn>`` id 106, declared only in generation_config.json's
    # ``eos_token_id`` array). Without this union the augmented ids are
    # grown on the wrapper but never reach the scheduler stop set, so the
    # model emits the chat-template terminator as a literal token until
    # ``max_tokens``. Guarded so tokenizers without the attribute (or a
    # Scheduler built without full ``__init__``) are unaffected.
    wrapper_eos_set = getattr(self.tokenizer, "_eos_token_ids", None)
    if isinstance(wrapper_eos_set, set):
        before = len(stop_tokens)
        stop_tokens.update(wrapper_eos_set)
        if len(stop_tokens) > before:
            logger.debug(
                "unioned %d eos id(s) from tokenizer._eos_token_ids",
                len(stop_tokens) - before,
            )

    # End-of-turn token (e.g. Harmony <turn|> = 106). Some tokenizers
    # expose eot_token_id directly; others expose only the eot_token
    # string, which we encode to resolve its id. Mirrors eos_token_ids
    # handling; guarded so models without eot are unaffected.
    if (
        hasattr(self.tokenizer, "eot_token_id")
        and self.tokenizer.eot_token_id is not None
    ):
        eot_id = self.tokenizer.eot_token_id
        if isinstance(eot_id, list):
            stop_tokens.update(eot_id)
        else:
            stop_tokens.add(eot_id)
    elif hasattr(self.tokenizer, "eot_token") and self.tokenizer.eot_token:
        try:
            eot_seq = self.tokenizer.encode(
                self.tokenizer.eot_token, add_special_tokens=False
            )
        except TypeError:
            eot_seq = self.tokenizer.encode(self.tokenizer.eot_token)
        if eot_seq:
            stop_tokens.update(eot_seq)

    # Read additional EOS tokens from generation_config.json.
    # Some models (e.g. GLM-4.6V) define multiple EOS tokens there
    # that are not reflected in tokenizer.eos_token_id. Guarded with
    # getattr so a Scheduler constructed without ``__init__`` (e.g. a
    # unit-test stub via ``__new__``) does not AttributeError here.
    _gen_cfg_eos = getattr(self, "_generation_config_eos", None)
    if _gen_cfg_eos is not None:
        stop_tokens.update(_gen_cfg_eos)

    # Add protocol-specific stop tokens (e.g. Harmony action stops).
    # Guarded with getattr for the same ``__new__``-stub reason as above.
    _parser_factory = getattr(self, "_output_parser_factory", None)
    if _parser_factory is not None:
        stop_tokens.update(_parser_factory.stop_token_ids)

    return stop_tokens


# _update_stop_tokens deleted — per-request stop tokens are now
# handled via SequenceStateMachine passed to insert().


def _get_detokenizer(self, request_id: str):
    """Get or create a streaming detokenizer for a request.

    This enables proper UTF-8 handling for multi-byte characters
    (Korean, Chinese, Japanese, etc.) during streaming.

    NOTE: Each request gets a fresh detokenizer instance. Pooling was removed
    because internal state (byte buffers) can leak between requests even after
    finalize()/reset(), causing text corruption (e.g., spaces inserted in paths,
    character swaps like 'features' -> 'featurse').
    """
    if request_id not in self._request_detokenizers:
        # Always create a fresh detokenizer - no pooling to prevent state contamination
        if hasattr(self.tokenizer, "detokenizer"):
            detok = self.tokenizer.detokenizer
        elif NaiveStreamingDetokenizer is not None:
            detok = NaiveStreamingDetokenizer(self.tokenizer)
        else:
            # Fallback: return None, we'll use decode([token])
            return None
        detok.reset()
        self._request_detokenizers[request_id] = detok
    return self._request_detokenizers[request_id]


def _cleanup_detokenizer(self, request_id: str):
    """Clean up detokenizer for a finished request.

    NOTE: Detokenizers are NOT pooled - each request gets a fresh instance
    to prevent state contamination that causes text corruption.
    """
    detok = self._request_detokenizers.pop(request_id, None)
    # Let GC collect - no pooling to prevent state contamination


def _get_output_parser_session(
    self, request_id: str
) -> Optional["OutputParserSession"]:
    """Get or create a protocol-specific output parser session."""
    if self._output_parser_factory is None:
        return None

    if request_id not in self._output_parser_sessions:
        self._output_parser_sessions[request_id] = (
            self._output_parser_factory.create_session(self.tokenizer)
        )
    return self._output_parser_sessions[request_id]


def _cleanup_output_parser_session(self, request_id: str):
    """Remove any per-request protocol parser session."""
    self._output_parser_sessions.pop(request_id, None)


def _get_xtc_special_tokens(self) -> list[int]:
    """Get special tokens to exclude from XTC sampling (newline + EOS).

    Reuses _get_stop_tokens() for EOS coverage (includes generation_config.json
    tokens) so XTC exclusions stay consistent with stop-token logic.
    """
    tokens = self.tokenizer.encode("\n")
    tokens.extend(self._get_stop_tokens())
    return tokens


def _create_batch_generator(self, sampling_params: SamplingParams) -> BatchGenerator:
    """Create a BatchGenerator with the given sampling parameters."""
    sampler = _make_sampler(
        temp=sampling_params.temperature,
        top_p=sampling_params.top_p,
        min_p=sampling_params.min_p,
        top_k=sampling_params.top_k,
        xtc_probability=sampling_params.xtc_probability,
        xtc_threshold=sampling_params.xtc_threshold,
        xtc_special_tokens=self._xtc_special_tokens,
    )

    # Create logits processors for repetition/presence/frequency penalties
    logits_processors = make_logits_processors(
        repetition_penalty=(
            sampling_params.repetition_penalty
            if sampling_params.repetition_penalty != 1.0
            else None
        ),
        presence_penalty=(
            sampling_params.presence_penalty
            if sampling_params.presence_penalty != 0.0
            else None
        ),
        frequency_penalty=(
            sampling_params.frequency_penalty
            if sampling_params.frequency_penalty != 0.0
            else None
        ),
    )

    # DRY + Mirostat v2 stateful processors (v2 doc §3.5 SamplerChain).
    # CPU-state samplers appended after the penalty processors so they run
    # on already-penalty-adjusted logits. GPU transforms (top_k/p/min_p/temp)
    # stay in the sampler closure — the §3.5 CPU/GPU split.
    from ..utils.sampling import make_dry_processor, make_mirostat_v2_processor

    extra_processors = []
    if sampling_params.dry_multiplier > 0.0:
        dry_proc = make_dry_processor(
            multiplier=sampling_params.dry_multiplier,
            base=sampling_params.dry_base,
            allowed_length=sampling_params.dry_allowed_length,
            penalty_last_n=sampling_params.dry_penalty_last_n,
        )
        extra_processors.append(dry_proc)
        logger.info(
            "DRY sampler attached: multiplier=%.2f base=%.2f len=%d",
            sampling_params.dry_multiplier,
            sampling_params.dry_base,
            sampling_params.dry_allowed_length,
        )
    if sampling_params.mirostat_mode == 2 and sampling_params.mirostat_tau > 0.0:
        vocab_size = int(getattr(self.model, "vocab_size", 0) or 0)
        if vocab_size <= 0:
            # Fall back to the lm_head output dim if vocab_size is unset.
            try:
                lm_head = getattr(self.model, "lm_head", None)
                if lm_head is not None and hasattr(lm_head, "weight"):
                    vocab_size = int(lm_head.weight.shape[0])
            except Exception:
                vocab_size = 0
        if vocab_size <= 0:
            logger.warning("Mirostat: vocab_size unresolved; sampler disabled")
        else:
            miro_proc = make_mirostat_v2_processor(
                tau=sampling_params.mirostat_tau,
                eta=sampling_params.mirostat_eta,
                vocab_size=vocab_size,
            )
            extra_processors.append(miro_proc)
            logger.info(
                "Mirostat v2 attached: tau=%.2f eta=%.3f vocab=%d",
                sampling_params.mirostat_tau,
                sampling_params.mirostat_eta,
                vocab_size,
            )

    if extra_processors:
        # make_logits_processors returns [] when no penalties are set.
        base = logits_processors if logits_processors else []
        logits_processors = list(base) + extra_processors

    # Convert stop tokens from Set[int] to Sequence[Sequence[int]]
    # for the new BatchGenerator API (each stop token is a sequence).
    stop_tokens_set = self._get_stop_tokens()
    if sampling_params.stop_token_ids:
        stop_tokens_set.update(sampling_params.stop_token_ids)
    stop_tokens_seq = [[t] for t in stop_tokens_set] if stop_tokens_set else None
    logger.info(
        "BatchGenerator: max_tokens=%d, stop_tokens=%s",
        sampling_params.max_tokens,
        stop_tokens_seq,
    )

    import time as _time

    _bg_t0 = _time.perf_counter()
    bg = BatchGenerator(
        model=self.model,
        max_tokens=sampling_params.max_tokens,
        stop_tokens=stop_tokens_seq,
        sampler=sampler,
        logits_processors=logits_processors if logits_processors else None,
        prefill_batch_size=self.config.prefill_batch_size,
        completion_batch_size=self.config.completion_batch_size,
        prefill_step_size=self.config.prefill_step_size,
        stream=self._stream,
    )

    # Attach fused sampler to the model object so GenerationBatch._step
    # can pick it up. The model is shared across all batches, so this
    # works even when new GenerationBatch instances are created via
    # PromptProcessingBatch.generate().
    from .sampler_fast_path import get_or_create_fused_sampler

    # Mirostat v2 dynamically narrows the candidate set per step via a
    # stateful logits processor; the compiled fused fast path (which bakes
    # top_k/top_p/min_p into one graph) would run on already-masked logits
    # but its cached key ignores the Mirostat state. Disable the fused path
    # when Mirostat is active so the non-fused make_sampler chain drives
    # sampling on the Mirostat-filtered distribution. DRY does not need
    # this (it is a static additive penalty applied before the sampler).
    if sampling_params.mirostat_mode == 2 and sampling_params.mirostat_tau > 0.0:
        fused = None
    else:
        fused = get_or_create_fused_sampler(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
            min_p=sampling_params.min_p,
        )
    logger.info(
        "sched_token: BatchGenerator built in %.1fms (fused=%s)",
        (_time.perf_counter() - _bg_t0) * 1000,
        fused is not None,
    )
    if fused is not None:
        self.model._fused_sampler = fused
        logger.debug(
            "Fused sampler attached for temp=%.2f top_p=%.2f top_k=%d",
            sampling_params.temperature,
            sampling_params.top_p,
            sampling_params.top_k,
        )
    else:
        self.model._fused_sampler = None

    return bg


def _on_prompt_progress(self, updates: list[tuple[int, int, int]]) -> None:
    """Callback from BatchGenerator's prefill loop.

    Called once per prefill chunk (default 2048 tokens) with a list of
    (uid, processed_tokens, total_tokens) tuples.  Updates the global
    PrefillProgressTracker so the admin dashboard can display per-request
    prefill progress.  Only touches CPU counters — zero GPU overhead.
    """
    tracker = get_prefill_tracker()
    # model_name is a full path; use basename to match engine_pool model_id.
    model_id = os.path.basename(self.config.model_name.rstrip("/"))
    for uid, processed, total in updates:
        request_id = self.uid_to_request_id.get(uid)
        if request_id is None:
            continue
        tracker.update(
            request_id=request_id,
            processed=processed,
            total=total,
            model_id=model_id,
        )
        logger.info(
            "Prompt processing progress: model=%s, processed=%d, total=%d",
            model_id,
            processed,
            total,
        )


# ------------------------------------------------------------------
# External prefill (composition pattern — replaces _process_prompts)
# ------------------------------------------------------------------


def _apply_turboquant_kv_empty(self, prompt_cache: list[Any]) -> None:
    """Replace KVCache with empty TurboQuantKVCache before prefill.

    merge() blocker resolved via monkeypatches.py (BatchTurboQuantKVCache.merge).

    Tokens are quantized on the fly during update_and_fetch, avoiding
    the peak memory spike from storing full-precision KV then converting.
    Skips the last KVCache layer if turboquant_skip_last is set.
    """
    from mlx_lm.models.cache import CacheList, KVCache

    # Ensure TurboQuantKVCache.merge monkey-patch is applied before creating
    # instances — the patch is normally applied on import of
    # fusion_mlx.turboquant_kv, but this function imports TurboQuantKVCache
    # directly from mlx_vlm, so the patch may not have fired yet. Without it,
    # _merge_caches() raises "does not yet support batching with history".
    from ..turboquant_kv import (  # noqa: F401
        _apply_turboquant_merge_patch,
        make_turboquant_kv_cache,
    )

    _apply_turboquant_merge_patch()

    kv_indices = [i for i, c in enumerate(prompt_cache) if isinstance(c, KVCache)]
    # Skip the last KVCache layer whenever the cache is multi-entry — this
    # includes partial restores (existing TQ/rotating layers + one plain
    # KVCache), where the remaining layer IS the final layer and must stay
    # fp16. A single-entry cache (1-layer model) still converts fully.
    skip_last = self._turboquant_skip_last and len(prompt_cache) > 1
    last_kv_idx = kv_indices[-1] if skip_last else -1

    converted = 0
    bits = float(self._turboquant_kv_bits)
    mode = getattr(self, "_turboquant_kv_mode", "v4")
    for i, cache_obj in enumerate(prompt_cache):
        if isinstance(cache_obj, KVCache):
            if i == last_kv_idx:
                continue
            prompt_cache[i] = make_turboquant_kv_cache(bits, mode)
            converted += 1
        elif isinstance(cache_obj, CacheList):
            new_caches = []
            for c in cache_obj.caches:
                if isinstance(c, KVCache):
                    new_caches.append(make_turboquant_kv_cache(bits, mode))
                    converted += 1
                else:
                    new_caches.append(c)
            cache_obj.caches = tuple(new_caches)
    if converted > 0:
        skip_msg = ", skipped last KVCache layer" if skip_last else ""
        mode_msg = f" (mode={mode})" if mode != "v4" else ""
        logger.info(
            f"TurboQuant: {converted}/{len(prompt_cache)} "
            f"cache layers set to {bits}-bit{skip_msg}{mode_msg}"
        )


# #1423: TurboQuant 4-bit group quantization collapses on models whose KV
# key states carry extreme outliers (VibeThinker-3B L0 key max ~107,
# Qwen3-0.6B ~500 vs healthy Qwen3.5-4B ~19). Degenerate generation
# follows. Any layer exceeding this fp16 key max-abs makes the whole
# cache ineligible for TQ conversion — skip loudly, stay fp16.
_TQ_KV_OUTLIER_KEY_MAX = 64.0


def _turboquant_kv_outlier_layers(self, prompt_cache: list[Any]) -> list[int]:
    """Return indices of KVCache layers whose fp16 key max-abs exceeds the
    TQ outlier threshold. Empty cache layers (no tokens yet) are skipped."""
    from mlx_lm.models.cache import CacheList, KVCache

    try:
        import mlx.core as mx
    except ImportError:
        return []

    outliers: list[int] = []

    def _check(idx: int, cache_obj: Any) -> None:
        if not isinstance(cache_obj, KVCache):
            return
        state = getattr(cache_obj, "state", None)
        if not isinstance(state, tuple) or len(state) < 1:
            return
        keys = state[0]
        if keys is None or keys.size == 0:
            return
        try:
            k_max = mx.abs(keys).max().item()
        except Exception:
            logger.debug("TQ outlier probe failed on layer %s", idx, exc_info=True)
            return
        if k_max > _TQ_KV_OUTLIER_KEY_MAX:
            outliers.append(idx)
            logger.warning(
                "TurboQuant outlier gate: layer %d key max-abs %.1f exceeds "
                "threshold %.1f",
                idx,
                k_max,
                _TQ_KV_OUTLIER_KEY_MAX,
            )

    for i, cache_obj in enumerate(prompt_cache):
        if isinstance(cache_obj, CacheList):
            for c in cache_obj.caches:
                _check(i, c)
        else:
            _check(i, cache_obj)
    return outliers


def _apply_turboquant_kv_convert(self, prompt_cache: list[Any]) -> int:
    # #1770: the conversion (outlier probe + make_turboquant_kv_cache) runs
    # MLX ops on the executor thread OUTSIDE any mx.stream context. On a
    # thread whose default-stream table entry was disturbed by eviction
    # churn (model unload/reload on other engines sharing the process),
    # those ops raise "There is no Stream(gpu, 0) in current thread", the
    # #1712 default-stream retry included — killing the scheduler step and
    # leaving the engine half-dead while /health stays green. Pin the whole
    # conversion to the engine's own stream: the same stream every decode
    # step on this thread already uses successfully via mx.stream contexts.
    # Returns the number of layers converted (0 = nothing changed; the
    # #1890 per-request quantization signal only fires on a real convert).
    stream = getattr(self, "_stream", None)
    if stream is not None:
        with mx.stream(stream):
            return _apply_turboquant_kv_convert_impl(self, prompt_cache)
    return _apply_turboquant_kv_convert_impl(self, prompt_cache)


def _apply_turboquant_kv_convert_impl(self, prompt_cache: list[Any]) -> int:
    """Convert existing KVCache data to TurboQuantKVCache via from_cache().

    merge() blocker resolved via monkeypatches.py (BatchTurboQuantKVCache.merge).

    Used when an existing cache is provided (e.g. from SSD prefix cache).
    Uses from_cache() to quantize the existing KV data.
    """
    from mlx_lm.models.cache import CacheList, KVCache

    from ..turboquant_kv import (  # noqa: F401
        _apply_turboquant_merge_patch,
        make_turboquant_kv_cache,
    )

    _apply_turboquant_merge_patch()

    # #1423 outlier gate: 4-bit group quantization is lossy beyond repair on
    # models with extreme KV key outliers — quantizing them produces
    # degenerate output. Probe the fp16 states first; any outlier layer
    # cancels the whole conversion and the cache stays fp16.
    if _turboquant_kv_outlier_layers(self, prompt_cache):
        logger.warning(
            "TurboQuant: skipping KV conversion — outlier key states "
            "detected (threshold %.1f, #1423); cache stays fp16",
            _TQ_KV_OUTLIER_KEY_MAX,
        )
        return 0

    kv_indices = [i for i, c in enumerate(prompt_cache) if isinstance(c, KVCache)]
    # See _apply_turboquant_kv_empty: partial restores must keep the final
    # layer fp16 even when it is the only remaining plain KVCache.
    skip_last = self._turboquant_skip_last and len(prompt_cache) > 1
    # #1782: Inkling-2 wraps every layer KV in CacheList(KVCache(), ...) —
    # no plain KVCache entries, nothing to convert.
    last_kv_idx = kv_indices[-1] if skip_last and kv_indices else -1

    converted = 0
    bits = float(self._turboquant_kv_bits)
    mode = getattr(self, "_turboquant_kv_mode", "v4")
    for i, cache_obj in enumerate(prompt_cache):
        if isinstance(cache_obj, KVCache):
            if i == last_kv_idx:
                continue
            prompt_cache[i] = make_turboquant_kv_cache(bits, mode, source=cache_obj)
            converted += 1
        elif isinstance(cache_obj, CacheList):
            new_caches = []
            for c in cache_obj.caches:
                if isinstance(c, KVCache):
                    new_caches.append(make_turboquant_kv_cache(bits, mode, source=c))
                    converted += 1
                else:
                    new_caches.append(c)
            cache_obj.caches = tuple(new_caches)
    if converted > 0:
        skip_msg = ", skipped last KVCache layer" if skip_last else ""
        mode_msg = f" (mode={mode})" if mode != "v4" else ""
        logger.info(
            f"TurboQuant: converted {converted}/{len(prompt_cache)} "
            f"cache layers to {bits}-bit{skip_msg}{mode_msg} "
            f"(#1890: affected in-flight requests flagged)"
        )
        # Module-level call, not self.<name>: the function was never attached
        # to Scheduler (core.py only wraps public underscore fns explicitly,
        # star-imports skip underscore names), so self.<name> raised
        # AttributeError on every real conversion and silently killed the
        # #1236 SSD signature sync.
        _sync_expected_layer_signature(self, prompt_cache)
    return converted


def _sync_expected_layer_signature(self, prompt_cache: list[Any]) -> None:
    # #1236: blocks are stored with the POST-conversion layer types
    # (TurboQuantKVCache carries packed 4-bit states), while the SSD
    # manager's expected signature was captured from the pre-conversion
    # live config (KVCache). Without this sync every stored block
    # mismatched the expected signature on the next lookup and every
    # prefix-cache hit was invalidated — reuse never happened.
    from mlx_lm.models.cache import CacheList

    manager = getattr(self, "paged_ssd_cache_manager", None)
    if manager is None:
        return
    try:
        type_names = []
        for cache_obj in prompt_cache:
            if isinstance(cache_obj, CacheList):
                type_names.append("CacheList")
            else:
                type_names.append(type(cache_obj).__name__)
        changed = manager.set_expected_layer_signature(type_names)
        if changed:
            logger.info(
                "TurboQuant: SSD expected layer signature updated to "
                "post-conversion types (%d layers)",
                len(type_names),
            )
    except Exception as e:
        logger.warning("TurboQuant: failed to sync expected layer signature: %s", e)
