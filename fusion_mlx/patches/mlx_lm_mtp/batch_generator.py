# SPDX-License-Identifier: Apache-2.0
"""Conditional MTP dispatch inside ``mlx_lm.generate.GenerationBatch``.

This is the integration point that lets the existing FusionMLX scheduler /
paged cache / prefix cache / SSD cache stack drive MTP without touching any
of those layers. ``GenerationBatch`` is mlx-lm's per-step decoder for the
active set of sequences in continuous batching. We patch:

- ``GenerationBatch.__init__`` — leave the standard mlx-lm initialization
  untouched. Fresh singleton donor batches may still be merged into a larger
  continuous batch, so MTP must not mutate cache state in ``__init__``.

- ``GenerationBatch.next`` — when the batch holds exactly one MTP-capable
  sequence, lazily initialize MTP from the standard post-prefill state. We
  emit from the per-batch queue first; once empty, we run a 2-token verify
  forward over ``[next_main, draft]`` with ``n_confirmed=1`` and a single
  MTP-head forward at the bonus position (accept) or confirmed position
  (reject), refilling the queue from the verify outputs.

- ``GenerationBatch.extend`` / ``filter`` — drop MTP state whenever continuous
  batching reshapes ownership. MTP state belongs to one uid in one singleton
  timeline; it must not survive standard batched decoding.

The throughput math (greedy, accept rate p):
  - Cost per *cycle*: 1× backbone (2-token verify) + 1× MTP head ≈ 1.15
  - Tokens per cycle: 1 + p (accept emits draft+bonus; reject emits verify_pred only)
  - At p≈1: 0.575 cost/token → ~1.74× throughput
  - At p≈0.5: ~0.77 cost/token → ~1.30× throughput

Known limitation (compute-bound single-stream Apple Silicon):
  The cost model above assumes the 2-token verify forward is nearly free
  relative to a 1-token forward, which is the bandwidth-bound decode regime
  speculative decoding targets. On lower-end single-stream Apple Silicon
  (e.g. M1/M2 base/Pro) decode is compute-bound, so the verify forward costs
  ~2× a 1-token forward and MTP can be net-negative regardless of accept
  rate. Wins are expected on M3/M4 or higher-end parts, on MoE models with a
  smaller per-step backbone, or under continuous batching where spare
  compute exists. See #1097 / #1311 for measurements.

Greedy identity (sampler is None): the patched dispatch produces the same
tokens as the standard step. PR 990's ``test_mtp_generate_identity``
encodes this contract; the FusionMLX-side equivalent lives in
``tests/test_mlx_lm_mtp_patch.py``.

Stochastic acceptance (sampler is not None): we use ``min(1, p_target / p_draft)``
(Leviathan & Chen 2023). On rejection we sample from the residual
``max(p_target - p_draft, 0) / Z`` so the marginal output distribution
equals the target distribution exactly.

PagedCacheManager interaction
-----------------------------
``cache.trim(1)`` on a ``BatchKVCache`` only updates ``self._idx``; the
underlying paged blocks are untouched. ``ArraysCache.rollback_state``
holds ``(conv_snap, ssm_snap)`` snapshots produced by the patched
``GatedDeltaNet.__call__`` and is restored on reject. Because both code
paths only mutate cache *length* (not block ownership), FusionMLX's
``PagedCacheManager`` is oblivious to the trim — its block_table is
unaffected and prefix-cache lookups continue to work normally.

TokenBuffer interaction
-----------------------
``GenerationBatch._token_context[0]`` is a ``TokenBuffer`` accumulating
the prompt + every forward-input token. We update it in lock-step with
each forward-input position so that ``logits_processors`` see the same
token sequence the standard step would see. On reject we shrink the
buffer's ``_size`` by 1 to discard the rejected draft (mirroring PR 990's
``prev_tokens = prev_tokens[:-1]``).
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from . import cache_rollback as _rollback_mod

logger = logging.getLogger(__name__)


def _set_verify_qmm_armed(flag: bool, *, row_exact: bool = False) -> None:
    try:
        from ..inkling2.omlx_impl.qwen35_verify_qmm import (
            set_verify_qmm_armed as _arm,
        )

        _arm(flag, row_exact=row_exact)
    except Exception:
        pass


def _row_exact_verify(model: Any) -> bool:
    for candidate in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        if candidate is not None and bool(
            getattr(candidate, "_omlx_mtp_row_exact_verify", False)
        ):
            return True
    return False


def _drafter_for(model: Any) -> Any | None:
    if model is None:
        return None
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    for candidate in candidates:
        try:
            drafter = inspect.getattr_static(candidate, "_omlx_drafter", None)
        except Exception:
            drafter = None
        if drafter is not None:
            return drafter
    return None


def _drafter_capture_ids(model: Any) -> list[int] | None:
    drafter = _drafter_for(model)
    if drafter is None:
        return None
    return list(drafter.target_layer_ids)


def _release_drafter_uids(model: Any, uids) -> None:
    drafter = _drafter_for(model)
    if drafter is not None and uids:
        drafter.release(uids)


@contextlib.contextmanager
def _drafter_scope(model: Any, uids):
    drafter = _drafter_for(model) if model is not None else None
    if drafter is None or uids is None:
        yield
        return
    with drafter.decode_scope(uids):
        yield


def _model_mtp_max_batch_size(model: Any) -> int | None:
    if model is None:
        return None
    for candidate in (
        model,
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
    ):
        if candidate is None:
            continue
        limit = getattr(candidate, "_fusion_mlx_mtp_max_batch_size", None)
        if limit is not None:
            return int(limit)
    return None


def _resolve_chain_k() -> int:
    """AWSD Phase A: read the chain-of-K depth from the environment.

    ``FUSION_MLX_MTP_CHAIN_K`` (default 2). K=2 = production-default
    autoregressive chain (+52% single-stream throughput, lossless,
    proven on Qwen3.8-27B-4bit, PR#969). K=1 = stock MTP (operator
    opt-out via --mtp-chain-k 1). K>=2: head applied K times serially,
    single backbone forward verifies K+1 positions. Clamped to [1, 4]
    — K>4 is Phase B territory (accept-rate collapse, falsified).
    """
    try:
        k = int(os.environ.get("FUSION_MLX_MTP_CHAIN_K", "2") or "2")
    except ValueError:
        k = 2
    return max(1, min(4, k))


_CHAIN_K = _resolve_chain_k()
if _CHAIN_K >= 2:
    logger.info("[mtp.chain] AWSD Phase A chain-of-K enabled, K=%d", _CHAIN_K)

# #1528: process-global native-MTP acceptance counters, incremented per
# verify cycle (singleton path — the path a bench tuner exercises). Surfaced
# via snapshot_native_mtp_stats() on /stats and /metrics as strategy
# "mtp_native": acceptance_length = accepted/verifies + 1.
_NATIVE_MTP_STATS = {
    "verifies": 0,
    "drafted": 0,
    "accepted": 0,
    "full_accepts": 0,
}


def _record_mtp_cycle(n_drafted: int, n_accepted: int) -> None:
    _NATIVE_MTP_STATS["verifies"] += 1
    _NATIVE_MTP_STATS["drafted"] += n_drafted
    _NATIVE_MTP_STATS["accepted"] += n_accepted
    if n_accepted >= n_drafted:
        _NATIVE_MTP_STATS["full_accepts"] += 1


def snapshot_native_mtp_stats() -> dict:
    return dict(_NATIVE_MTP_STATS)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def apply() -> bool:
    """Wrap ``GenerationBatch`` and ``BatchGenerator`` MTP hooks.

    One-shot by design: the wraps capture ``original_*`` in closures so
    re-applying would chain wraps and double-init. ``GenerationBatch`` is
    not touched by dflash so the leftover-class-patch risk that motivates
    self-healing elsewhere doesn't apply here.
    """
    try:
        from mlx_lm.generate import BatchGenerator, GenerationBatch
    except ImportError:
        logger.debug("mlx_lm.generate GenerationBatch/BatchGenerator not importable")
        return False

    if not hasattr(GenerationBatch, "_fusion_mlx_mtp_patched"):
        original_init = GenerationBatch.__init__
        original_next = GenerationBatch.next
        original_filter = GenerationBatch.filter
        original_extend = GenerationBatch.extend

        def patched_init(self, *args, **kwargs):
            model_arg = args[0] if len(args) > 0 else kwargs.get("model")
            uids_arg = args[1] if len(args) > 1 else kwargs.get("uids")
            with _drafter_scope(model_arg, uids_arg):
                original_init(self, *args, **kwargs)
            # Do not activate MTP here. Fresh singleton batches created by
            # PromptProcessingBatch.generate() may still be merged into a larger
            # continuous batch; mutating their cache in __init__ can corrupt the
            # later standard batched path. Activation is lazy in patched_next().
            uids = getattr(self, "uids", None)
            if uids:
                reason = _ineligibility_reason(self)
                if reason:
                    logger.debug("MTP path not active: %s", reason)

        def patched_next(self, *args, **kwargs):
            # Per-step flag read by the scheduler's _try_spec_decode guard
            # (last_step_was_mtp). True only when this step ran the mtp
            # verify+accept path; suffix/dflash/dspark/draft must not run on
            # top (double-spec -> cache corruption). Reset every call and
            # set on the success path only, so a _MtpStepFallback leaves it
            # False and suffix may run on the fallback standard step.
            self._fusion_mlx_mtp_stepped = False

            realign_rows = getattr(self, "_fusion_mlx_realign_rows", None)
            if callable(realign_rows):
                realign_rows()
            _maybe_clear_multirow_marker(self)

            model = getattr(self, "model", None)
            uids = getattr(self, "uids", ())
            with _drafter_scope(model, uids):
                if _is_mtp_batch_eligible(self):
                    try:
                        batch_state = _prepare_mtp_batch_state_for_next(self)
                        if batch_state is not None:
                            result = _mtp_batch_next(self, batch_state)
                            self._fusion_mlx_mtp_stepped = True
                            return result
                    except _MtpStepFallback as exc:
                        logger.debug(
                            "MTP batch next() fallback to standard step: %s", exc
                        )
                        _reconcile_mtp_batch_to_standard(self)
                        _drop_mtp_batch_state(self, "batch-step-fallback")
                elif getattr(self, "_fusion_mlx_mtp_batch_state", None) is not None:
                    _reconcile_mtp_batch_to_standard(self)
                    _drop_mtp_batch_state(self, "batch-ineligible")

                sent_uid = self.__dict__.pop("_fusion_mlx_first_token_sent", None)
                first_sent = tuple(self.uids) == (sent_uid,)
                if _is_mtp_eligible(self):
                    handed_off = False
                    if _singleton_mtp_handoff_ready(self):
                        handed_off = _handoff_mtp_for_late_join(
                            self, self._fusion_mlx_mtp_state
                        )
                    if (
                        not handed_off
                        and not first_sent
                        and _drafter_for(model) is not None
                    ):
                        first = _emit_first_token(self)
                        if first is not None:
                            self._fusion_mlx_mtp_stepped = True
                            return first
                    if not handed_off:
                        try:
                            state = _prepare_mtp_state_for_next(self)
                            if state is not None:
                                if first_sent and state.queue:
                                    state.queue.popleft()
                                    _bump_emit_stat(state, "init")
                                    first_sent = False
                                result = _mtp_next(self, state)
                                self._fusion_mlx_mtp_stepped = True
                                return result
                        except _MtpStepFallback as exc:
                            logger.debug(
                                "MTP next() fallback to standard step: %s", exc
                            )
                            active = getattr(self, "_fusion_mlx_mtp_state", None)
                            if active is not None:
                                _reconcile_mtp_to_standard(self, active)
                            _drop_mtp_state(self, "step-fallback")
                else:
                    _drop_mtp_state(self, "non-singleton-or-ineligible")

                if first_sent:
                    emitted = len(self.tokens[0])
                    self._step()
                    del self.tokens[0][emitted:]
                _mark_standard_multirow_decode(self)
                return original_next(self, *args, **kwargs)

        def patched_extend(self, batch, *args, **kwargs):
            # The host (self) may have active MTP about to gain a co-runner.
            # The MTP path never maintains mlx-lm's _next_tokens, so a plain
            # drop here would leave standard batched decode resuming from a
            # stale _next_tokens against an MTP-advanced cache. Reconcile
            # before merge while ownership is still well defined.
            _reconcile_mtp_batch_to_standard(self)
            _drop_mtp_batch_state(self, "extend-reconciled")
            _drop_mtp_batch_state(batch, "donor-extended")

            host_state = getattr(self, "_fusion_mlx_mtp_state", None)
            if host_state is not None and _mtp_state_valid_for_batch(self, host_state):
                if not _handoff_mtp_for_late_join(self, host_state):
                    _reconcile_mtp_to_standard(self, host_state)
                    _drop_mtp_state(self, "extend-reconciled")
            result = original_extend(self, batch, *args, **kwargs)
            _drop_mtp_state(batch, "donor-extended")
            _drop_invalid_mtp_state(self, "extend")
            _drop_invalid_mtp_batch_state(self, "extend")
            return result

        def patched_filter(self, keep, *args, **kwargs):
            old_uids = list(getattr(self, "uids", []) or [])
            result = original_filter(self, keep, *args, **kwargs)
            _release_drafter_uids(
                getattr(self, "model", None), set(old_uids) - set(self.uids)
            )
            _drop_invalid_mtp_state(self, "filter", log_empty=True)
            _drop_invalid_mtp_batch_state(
                self,
                "filter",
                old_uids=old_uids,
                log_empty=True,
            )
            return result

        GenerationBatch.__init__ = patched_init
        GenerationBatch.next = patched_next
        GenerationBatch.filter = patched_filter
        GenerationBatch.extend = patched_extend
        GenerationBatch._fusion_mlx_mtp_patched = True

    if not hasattr(BatchGenerator, "_fusion_mlx_mtp_patched"):
        original_bg_next = BatchGenerator._next
        original_bg_remove = BatchGenerator.remove
        original_bg_close = BatchGenerator.close

        def patched_bg_remove(self, uids, *args, **kwargs):
            uid_tuple = tuple(uids)
            result = original_bg_remove(self, uid_tuple, *args, **kwargs)
            _release_drafter_uids(getattr(self, "model", None), uid_tuple)
            return result

        def patched_bg_close(self):
            uids = []
            for name in ("_prompt_batch", "_generation_batch"):
                uids.extend(getattr(getattr(self, name, None), "uids", ()))
            uids.extend(seq[0] for seq in getattr(self, "_unprocessed_sequences", ()))
            try:
                return original_bg_close(self)
            finally:
                _release_drafter_uids(getattr(self, "model", None), uids)

        def patched_bg_next(self, *args, **kwargs):
            gen_batch = getattr(self, "_generation_batch", None)
            if gen_batch is not None:
                gen_batch._fusion_mlx_mtp_activation_safe = (
                    _batch_generator_allows_mtp_activation(self)
                )
            if (
                _generation_batch_has_active_mtp(gen_batch)
                and not _singleton_mtp_handoff_ready(gen_batch)
                and getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None) is None
            ):
                old_completion_batch_size = getattr(
                    self,
                    "completion_batch_size",
                    None,
                )
                had_completion_batch_size = hasattr(self, "completion_batch_size")
                # Drain singleton speculation before admitting a late join.
                self.completion_batch_size = 0
                try:
                    return original_bg_next(self, *args, **kwargs)
                finally:
                    if had_completion_batch_size:
                        self.completion_batch_size = old_completion_batch_size
                    elif hasattr(self, "completion_batch_size"):
                        delattr(self, "completion_batch_size")
            return original_bg_next(self, *args, **kwargs)

        BatchGenerator._next = patched_bg_next
        BatchGenerator.remove = patched_bg_remove
        BatchGenerator.close = patched_bg_close
        BatchGenerator._fusion_mlx_mtp_patched = True
    return True


def _model_has_mtp_module(model: Any) -> bool:
    """Check whether the model actually has an MTP head attached.

    The ``mtp_forward`` method is added to the class unconditionally by
    the patch, but the per-instance ``mtp`` module is only attached when
    ``mtp_enabled`` was True at load time (see qwen35_model._patch_model
    and deepseek_v4_model._patch_model). Without the inner module the
    ``mtp_forward`` call would AttributeError, so we gate eligibility on
    the actual module's presence.
    """
    inner = getattr(model, "language_model", model)
    return hasattr(inner, "mtp") and getattr(inner, "mtp", None) is not None


def _model_mtp_decode_enabled(model: Any) -> bool:
    """Return the MTP decode decision captured on the loaded model instance.

    ``mlx_lm_mtp._MTP_ACTIVE`` is a construction-time switch. It is reset
    before each model load so patched ``__init__`` methods know whether to
    attach MTP heads, but decode-time eligibility must not read that global:
    a later non-MTP load would otherwise disable already-loaded MTP models.
    """
    candidates = [model]
    for attr in ("language_model", "_language_model"):
        inner = getattr(model, attr, None)
        if inner is not None and inner is not model:
            candidates.append(inner)
    return any(
        bool(getattr(candidate, "_fusion_mlx_mtp_decode_enabled", False))
        for candidate in candidates
    )


def _batch_generator_allows_mtp_activation(batch_gen: Any) -> bool:
    """True when lazy MTP activation cannot race with a pending batch merge."""
    try:
        return (
            len(getattr(batch_gen, "_unprocessed_sequences", [])) == 0
            and len(getattr(batch_gen, "_prompt_batch", [])) == 0
            and len(getattr(batch_gen, "_currently_processing", [])) == 0
        )
    except Exception:
        return False


def _generation_batch_has_active_mtp(gen_batch: Any) -> bool:
    """True while a generation batch owns Native MTP cache state.

    mlx-lm's ``BatchGenerator._next`` generates first and then may promote
    pending prompt work into the same ``GenerationBatch`` via ``extend()``. That
    merge path forces MTP reconciliation, which can re-prefill a long streamed
    context outside the scheduler's guarded prefill path. Treat active MTP as
    a temporary full generation batch so late-join requests wait instead.
    """
    if gen_batch is None:
        return False
    try:
        if len(gen_batch) == 0:
            return False
    except Exception:
        pass
    return (
        getattr(gen_batch, "_fusion_mlx_mtp_state", None) is not None
        or getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None) is not None
    )


def _singleton_mtp_handoff_ready(gen_batch: Any) -> bool:
    if gen_batch is None:
        return False
    if getattr(gen_batch, "_fusion_mlx_mtp_activation_safe", True):
        return False
    if getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None) is not None:
        return False
    state = getattr(gen_batch, "_fusion_mlx_mtp_state", None)
    if not _mtp_state_valid_for_batch(gen_batch, state):
        return False
    return len(state.queue) <= 1


def _maybe_clear_multirow_marker(gen_batch: Any) -> None:
    if not getattr(gen_batch, "_fusion_mlx_mtp_saw_standard_multirow_decode", False):
        return
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) != 1:
        return
    pending = list(getattr(gen_batch, "prompt_cache", None) or [])
    while pending:
        cache = pending.pop()
        sub_caches = getattr(cache, "caches", None)
        if sub_caches is not None:
            pending.extend(sub_caches)
            continue
        left_padding = getattr(cache, "left_padding", None)
        if left_padding is None:
            continue
        try:
            if not isinstance(left_padding, list):
                left_padding = left_padding.tolist()
            if max(int(v) for v in left_padding) > 0:
                return
        except Exception:
            return
    gen_batch._fusion_mlx_mtp_saw_standard_multirow_decode = False
    logger.info("MTP singleton recovery: multirow marker cleared (compact cache)")


def _mtp_common_eligible(gen_batch: Any) -> bool:
    if not hasattr(gen_batch, "model"):
        return False
    drafter = _drafter_for(gen_batch.model)
    if drafter is None:
        if not hasattr(gen_batch.model, "mtp_forward"):
            return False
        if not _model_has_mtp_module(gen_batch.model):
            return False
    if not _model_mtp_decode_enabled(gen_batch.model):
        return False
    # Per-request router suppress (#431 Step 2): the scheduler sets this flag
    # before bg._next() when the router chose a post-forward heuristic
    # (ngram/dflash/dspark) for this request. Without it mtp would own the
    # forward pass every eligible step and the chosen heuristic bails via
    # last_step_was_mtp - the router decision would be silently overridden.
    if getattr(gen_batch.model, "_fusion_mlx_mtp_suppressed", False):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) == 0:
        return False
    if _has_grammar_processors(gen_batch):
        if drafter is not None:
            return False
        # #1730 (GaaD): compose allowed on the greedy singleton cycle when
        # an llguidance matcher can drive draft masking. Everything else
        # keeps the #1441 blanket disable — heuristic verify paths use raw
        # argmax over unmasked logits and desync the matcher.
        if _grammar_compose_proc(gen_batch) is None:
            return False
        if not _is_greedy(gen_batch):
            return False
    return True


def _allows_new_mtp_activation(gen_batch: Any, state_attr: str) -> bool:
    if getattr(gen_batch, state_attr, None) is not None:
        return True
    if getattr(gen_batch, "_fusion_mlx_mtp_saw_standard_multirow_decode", False):
        return False
    return bool(getattr(gen_batch, "_fusion_mlx_mtp_activation_safe", True))


def _mark_standard_multirow_decode(gen_batch: Any) -> None:
    """Remember that this batch has decoded with shared standard cache state.

    A row that survives a standard multi-row decode and later becomes singleton
    no longer satisfies the narrow invariant that singleton MTP initialization
    relies on. Existing row-wise MTP state may continue, but starting a fresh
    singleton MTP state after late-join/late-finish reshaping is unsafe.
    """
    try:
        if len(getattr(gen_batch, "uids", []) or []) > 1:
            gen_batch._fusion_mlx_mtp_saw_standard_multirow_decode = True
    except Exception:
        pass


def _batch_rows_aligned_for_mtp(gen_batch: Any) -> bool:
    """True when all batch rows share the same target-cache decode position."""
    prompt_cache = getattr(gen_batch, "prompt_cache", None) or []
    for cache in prompt_cache:
        offset = getattr(cache, "offset", None)
        if offset is None:
            continue
        try:
            if hasattr(offset, "tolist"):
                values = [int(v) for v in offset.tolist()]
                return len(set(values)) <= 1
            return True
        except Exception:
            return False
    return True


def _is_mtp_eligible(gen_batch: Any) -> bool:
    """``__init__`` and ``next`` only engage MTP for single-sequence batches
    when the model exposes ``mtp_forward``, has an attached MTP head, and
    was loaded with MTP decode enabled.

    The MTP head may be attached unconditionally (e.g. by the mlx-vlm
    runtime patches, which need it for weight-load matching even when
    inference-time MTP is off) — so head presence alone is not enough
    to decide whether to run the draft/verify cycle. The per-instance
    ``_fusion_mlx_mtp_decode_enabled`` marker reflects the per-load
    ``model_settings.mtp_enabled`` choice without being affected by later
    model loads in the same process.
    """
    if not _mtp_common_eligible(gen_batch):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) != 1:
        return False
    if not _allows_new_mtp_activation(gen_batch, "_fusion_mlx_mtp_state"):
        return False
    return True


def _is_mtp_batch_eligible(gen_batch: Any) -> bool:
    # #1730: grammar compose covers the singleton K=1 cycle only — batched
    # grammar rows keep the #1441 no-MTP contract.
    if _has_grammar_processors(gen_batch):
        return False
    if not _mtp_common_eligible(gen_batch):
        return False
    uids = getattr(gen_batch, "uids", None)
    if uids is None or len(uids) <= 1:
        return False
    max_batch = _model_mtp_max_batch_size(gen_batch.model)
    if max_batch is not None and len(uids) > max_batch:
        return False
    if _drafter_for(gen_batch.model) is not None:
        return False
    if not _allows_new_mtp_activation(gen_batch, "_fusion_mlx_mtp_batch_state"):
        return False
    if getattr(
        gen_batch, "_fusion_mlx_mtp_batch_state", None
    ) is None and not _batch_rows_aligned_for_mtp(gen_batch):
        return False
    return True


def _ineligibility_reason(gen_batch: Any) -> str:
    """Return a short human-readable reason for why the MTP path isn't active.

    Only used for debug logging — the patched_init / patched_next paths
    don't act on this string.
    """
    if not hasattr(gen_batch, "model"):
        return "GenerationBatch has no .model attribute"
    if _drafter_for(gen_batch.model) is None:
        if not hasattr(gen_batch.model, "mtp_forward"):
            return (
                f"model {type(gen_batch.model).__module__}.{type(gen_batch.model).__name__} "
                "has no mtp_forward (qwen35 patch may not have applied to this class)"
            )
        if not _model_has_mtp_module(gen_batch.model):
            return "model has no attached mtp head"
    if not _model_mtp_decode_enabled(gen_batch.model):
        return (
            "model instance MTP decode flag is off "
            "(model_settings.mtp_enabled was False when this model was loaded)"
        )
    uids = getattr(gen_batch, "uids", None)
    if uids is None:
        return "GenerationBatch has no uids"
    if len(uids) != 1:
        if not _batch_rows_aligned_for_mtp(gen_batch):
            return "row-wise MTP requires aligned target-cache positions"
        return ""
    if not _allows_new_mtp_activation(gen_batch, "_fusion_mlx_mtp_state"):
        return "pending prompt work may still merge into this singleton batch"
    if _has_grammar_processors(gen_batch):
        return "grammar-constrained decoding uses GenerationBatch._step hooks"
    return ""


class _MtpStepFallback(RuntimeError):
    """Raised inside the MTP path to signal a clean fallback to the standard step."""


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


@dataclass
class _MtpStats:
    """Acceptance / throughput counters for one MTP-active sequence.

    Logged at INFO when the sequence finishes (length / stop / filter)
    so the operator can see whether the draft+verify cycle is actually
    productive on this model + sampler combo.
    """

    cycles: int = 0  # number of verify cycles run
    accepts: int = 0  # cycles where the draft was accepted
    rejects: int = 0  # cycles where the draft was rejected
    init_emits: int = 0  # tokens emitted from the post-init queue (always 2)
    draft_emits: int = 0  # tokens emitted as accepted drafts
    bonus_emits: int = 0  # tokens emitted as bonus (accepted + emit_bonus)
    verify_emits: int = 0  # tokens emitted as verify-position correction (reject path)
    # Component-level timings. Help diagnose where MTP overhead comes from
    # when accept rate is healthy but wall-clock throughput isn't.
    backbone_ms: float = 0.0  # cumulative time inside the 2-token verify forward
    mtp_head_ms: float = 0.0  # cumulative time inside MTP-head forwards
    sample_ms: float = 0.0  # cumulative time in sampling + acceptance check
    cache_ops_ms: float = 0.0  # cumulative time in trim / rollback restore
    # AWSD Phase A: chain-of-K accept-depth histogram. index j = number of
    # draft tokens accepted in a cycle (0..K). K=1 path only uses j in {0,1}.
    chain_k: int = 1  # K observed this sequence (1 = stock MTP, no chain)
    accept_depth: list[int] = field(default_factory=list)


@dataclass
class _MtpState:
    """Per-batch MTP state stashed on the GenerationBatch instance."""

    # MTP state is valid only for this exact singleton uid. It must be dropped
    # across any standard batched step or batch reshape that breaks ownership.
    uid: Any = None

    # Pending tokens to emit in upcoming next() calls. Each entry is
    # (token_id_int, logprobs_1d, source_label). source_label is one of
    # "init", "draft", "bonus", "verify" — used to bucket stats correctly
    # when the queue is drained.
    queue: deque[tuple[int, Any, str]] = field(default_factory=deque)

    # Cache for the MTP head (separate from gen_batch.prompt_cache).
    mtp_cache: list[Any] | None = None

    # First input token of the next verify forward. Tracked as a 1-element
    # mx.array (uint32) so it can be concatenated with `draft_tok` cheaply.
    next_main: Any | None = None

    # Draft logprobs (vocab,) needed by stochastic acceptance / residual sampling.
    draft_tok: Any | None = None  # (1,) uint32
    draft_lp: Any | None = None  # (vocab,) float
    # Filtered (sampler-applied) draft logprobs reused by the next cycle's
    # acceptance ratio + residual sampling. Mirrors PR 990's accept_lp,
    # adapted to FusionMLX's callable-sampler contract via metadata-introspection.
    # None when the sampler exposes no metadata (raw-lp fallback path).
    draft_accept_lp: Any | None = None  # (vocab,) float
    # Host-side int copy of draft_tok. Cached at draft creation time so the
    # verify cycle can compare draft vs verify ids without a separate
    # GPU→CPU sync (`int(draft_tok.tolist()[0])` would force a stall).
    draft_id: int = -1

    # Issue #2105 Stage 1a: sibling candidates at the draft position,
    # host ints, ``sibling_ids[0] == draft_id``. None when the sibling
    # gate is off (single-candidate cycle).
    sibling_ids: list[int] | None = None

    # AWSD Phase A: head-hidden that produced draft_tok. Stashed so a K>=2
    # chain cycle can draft token 1..K-1 off it without re-running the head
    # for draft 0. None on the K=1 path (no chain consumer).
    draft_head_hidden: Any = None

    # Accept-rate / throughput counters. Surfaced via logger.info on finish.
    stats: _MtpStats = field(default_factory=_MtpStats)

    # AWSD Phase A: chain-of-K depth. K=1 = stock MTP (one draft / verify
    # cycle, zero regression). K>=2 = autoregressive chain: head applied K
    # times serially, single backbone forward verifies K+1 positions.
    chain_k: int = 1

    # Block drafter (e.g., Inkling2 DSpark) state fields.
    is_block_drafter: bool = False
    drafts: Any | None = None
    draft_accept_lps: list[Any] = field(default_factory=list)
    depth_controller: Any | None = None
    context_copy: Any | None = None
    copy_drafts: bool = False


@dataclass
class _MtpBatchState:
    """Experimental row-wise MTP state for a multi-sequence GenerationBatch."""

    states: dict[Any, _MtpState] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_sampler(gen_batch: Any):
    """Match ``GenerationBatch._step``'s per-sequence sampler resolution (batch=1)."""
    if gen_batch.samplers and gen_batch.samplers[0] is not None:
        return gen_batch.samplers[0]
    return gen_batch.fallback_sampler


def _sibling_count() -> int:
    """Issue #2105 Stage 1a gate: b i.i.d. sibling candidates at the draft
    position, verified with the quota acceptance rule. 0 (default) keeps
    the single-candidate cycle byte-identical. Stochastic (T>0) traffic
    only; greedy and grammar cycles always run single-candidate.
    """
    try:
        return max(0, int(os.environ.get("FUSION_MLX_MTP_SIBLINGS", "0")))
    except ValueError:
        return 0


# One-shot diagnostics: log the first quota cycle's fitted thresholds so
# operators can confirm the path is live (and with what pricing).
_quota_logged = [False]


def _is_greedy(gen_batch):
    sampler = _resolve_sampler(gen_batch)
    if sampler is not None:
        return getattr(sampler, "temp", 0.0) == 0.0
    return True


def _proc_list(gen_batch: Any) -> list[Any] | None:
    if gen_batch.logits_processors and gen_batch.logits_processors[0]:
        return gen_batch.logits_processors[0]
    return None


def _has_grammar_processors(gen_batch: Any) -> bool:
    """True when MTP would bypass grammar state advanced by scheduler._step."""
    processors_by_seq = getattr(gen_batch, "logits_processors", None)
    if not processors_by_seq:
        return False
    try:
        from fusion_mlx.api.grammar import GrammarConstraintProcessor
        from fusion_mlx.shim.grammar_ring import GrammarMaskRing
    except Exception:
        return False
    return any(
        isinstance(proc, (GrammarConstraintProcessor, GrammarMaskRing))
        for processors in processors_by_seq
        for proc in (processors or [])
    )


def _grammar_compose_proc(gen_batch: Any) -> Any | None:
    """#1730 (GaaD): the grammar processor that may drive the MTP draft
    path, or None when compose is unavailable.

    Compose requires an llguidance matcher (deep_copy / consume_token /
    compute_bitmask are what make speculative draft masking sound) and a
    greedy singleton cycle. Ring-wrapped processors qualify: the ring's
    matcher property delegates to the wrapped processor's matcher.
    """
    from fusion_mlx.speculative.mtp.generator import (
        _grammar_processor_of,
        mtp_grammar_compose_enabled,
    )

    if not mtp_grammar_compose_enabled():
        return None
    # Probe without assuming the attribute exists — eligibility checks run
    # against real GenerationBatch objects and test fakes alike.
    procs = getattr(gen_batch, "logits_processors", None)
    try:
        proc = _grammar_processor_of(_proc_list(gen_batch) or [])
    except AttributeError:
        proc = _grammar_processor_of(procs or [])
    if proc is None:
        return None
    matcher = getattr(proc, "matcher", None)
    if (
        matcher is None
        or not hasattr(matcher, "compute_bitmask")
        or not hasattr(matcher, "deep_copy")
    ):
        return None
    return proc


def _grammar_drain(proc: Any) -> None:
    """Block until any in-flight GrammarMaskRing worker finishes reading
    the matcher. Compose calls matcher methods directly from the batch
    thread; without the drain the ring's background prefetch holds a
    RefCell borrow and llguidance raises ``Already borrowed`` (#1730).
    """
    drain = getattr(proc, "_drain_job", None)
    if callable(drain):
        drain()


def _grammar_mask_logits(proc: Any, logits: Any, matcher: Any | None = None) -> Any:
    """Apply the matcher's current-state allow bitmask to logits (1-D or
    (1, vocab)). Disallowed tokens get -inf."""
    from fusion_mlx.shim.grammar_ring import apply_bitmask

    _grammar_drain(proc)
    m = matcher if matcher is not None else proc.matcher
    mask = m.compute_bitmask()
    return apply_bitmask(mask, logits, int(logits.shape[-1]))


def _mtp_state_valid_for_batch(gen_batch: Any, state: _MtpState | None) -> bool:
    """MTP state may only represent one uid in one current singleton slot."""
    if state is None:
        return False
    uids = getattr(gen_batch, "uids", None)
    return bool(uids is not None and len(uids) == 1 and uids[0] == state.uid)


def _drop_mtp_state(
    gen_batch: Any,
    reason: str,
    *,
    log_stats: bool = False,
) -> _MtpState | None:
    """Delete attached MTP state, optionally surfacing stats for external finish."""
    state = getattr(gen_batch, "_fusion_mlx_mtp_state", None)
    if state is None:
        return None
    if log_stats:
        try:
            _log_mtp_stats(
                getattr(state, "uid", "?"),
                state.stats,
                getattr(state, "_finish_reason", reason),
            )
        except Exception:
            pass
    try:
        delattr(gen_batch, "_fusion_mlx_mtp_state")
    except AttributeError:
        pass
    logger.debug("MTP state dropped: %s", reason)
    return state


def _drop_invalid_mtp_state(
    gen_batch: Any,
    reason: str,
    *,
    log_empty: bool = False,
) -> _MtpState | None:
    """Drop state after a batch reshape unless ownership still matches."""
    state = getattr(gen_batch, "_fusion_mlx_mtp_state", None)
    if state is None:
        return None
    if _mtp_state_valid_for_batch(gen_batch, state):
        return state
    uids = getattr(gen_batch, "uids", None)
    return _drop_mtp_state(
        gen_batch,
        reason,
        log_stats=bool(log_empty and not uids),
    )


def _mtp_batch_state_valid_for_batch(
    gen_batch: Any, batch_state: _MtpBatchState | None
) -> bool:
    if batch_state is None:
        return False
    uids = getattr(gen_batch, "uids", None)
    if not uids:
        return False
    return all(uid in batch_state.states for uid in uids)


def _drop_mtp_batch_state(
    gen_batch: Any,
    reason: str,
    *,
    log_stats: bool = False,
) -> _MtpBatchState | None:
    batch_state = getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None)
    if batch_state is None:
        return None
    if log_stats:
        for state in list(batch_state.states.values()):
            try:
                _log_mtp_stats(
                    getattr(state, "uid", "?"),
                    state.stats,
                    getattr(state, "_finish_reason", reason),
                )
            except Exception:
                pass
    try:
        delattr(gen_batch, "_fusion_mlx_mtp_batch_state")
    except AttributeError:
        pass
    logger.debug("MTP batch state dropped: %s", reason)
    return batch_state


def _drop_invalid_mtp_batch_state(
    gen_batch: Any,
    reason: str,
    *,
    old_uids: list[Any] | None = None,
    log_empty: bool = False,
) -> _MtpBatchState | None:
    batch_state = getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None)
    if batch_state is None:
        return None
    uids = list(getattr(gen_batch, "uids", []) or [])
    if not uids:
        return _drop_mtp_batch_state(
            gen_batch,
            reason,
            log_stats=bool(log_empty),
        )

    keep = set(uids)
    removed = set(old_uids or []) - keep
    for uid in removed:
        state = batch_state.states.pop(uid, None)
        if state is not None and log_empty:
            try:
                _log_mtp_stats(uid, state.stats, reason)
            except Exception:
                pass
    batch_state.states = {
        uid: state for uid, state in batch_state.states.items() if uid in keep
    }
    if _mtp_batch_state_valid_for_batch(gen_batch, batch_state):
        if len(uids) == 1:
            gen_batch._fusion_mlx_mtp_state = batch_state.states[uids[0]]
            _drop_mtp_batch_state(gen_batch, "filter-to-singleton")
            return None
        return batch_state
    return _drop_mtp_batch_state(gen_batch, reason)


def _row_value(values: list[Any] | None, idx: int, default: Any = None) -> Any:
    if values is None:
        return default
    try:
        if len(values) == 0:
            return default
        return values[idx]
    except Exception:
        return default


def _make_row_batch(
    gen_batch: Any,
    idx: int,
    *,
    prompt_cache: list[Any] | None = None,
    state: _MtpState | None = None,
) -> Any:
    if prompt_cache is None:
        prompt_cache = gen_batch.extract_cache(idx)

    next_tokens = getattr(gen_batch, "_next_tokens", None)
    next_logprobs = getattr(gen_batch, "_next_logprobs", None)
    row = SimpleNamespace(
        model=gen_batch.model,
        uids=[gen_batch.uids[idx]],
        prompt_cache=prompt_cache,
        tokens=[gen_batch.tokens[idx]],
        samplers=[_row_value(getattr(gen_batch, "samplers", None), idx)],
        fallback_sampler=gen_batch.fallback_sampler,
        logits_processors=[
            _row_value(getattr(gen_batch, "logits_processors", None), idx, [])
        ],
        stop_sequences=[_row_value(getattr(gen_batch, "stop_sequences", None), idx)],
        max_tokens=[_row_value(getattr(gen_batch, "max_tokens", None), idx)],
        _next_tokens=next_tokens[idx : idx + 1] if next_tokens is not None else None,
        _next_logprobs=(
            [next_logprobs[idx]]
            if next_logprobs is not None and len(next_logprobs) > idx
            else []
        ),
        _token_context=[gen_batch._token_context[idx]],
        _num_tokens=[gen_batch._num_tokens[idx]],
        _matchers=[_row_value(getattr(gen_batch, "_matchers", None), idx)],
    )
    if state is not None:
        row._fusion_mlx_mtp_state = state
    return row


def _merge_row_caches(row_caches: list[list[Any]]) -> list[Any]:
    if not row_caches:
        return []
    merged = []
    for layer_idx in range(len(row_caches[0])):
        per_row = [cache[layer_idx] for cache in row_caches]
        merge = getattr(per_row[0], "merge", None)
        if not callable(merge):
            raise _MtpStepFallback(
                f"cache {type(per_row[0]).__name__} cannot merge row caches"
            )
        merged.append(merge(per_row))
    return merged


def _replace_cache_rows(
    gen_batch: Any,
    replacements: dict[int, list[Any]],
) -> None:
    if not replacements:
        return
    row_caches = [
        replacements.get(idx) or gen_batch.extract_cache(idx)
        for idx in range(len(gen_batch.uids))
    ]
    gen_batch.prompt_cache = _merge_row_caches(row_caches)


def _prepare_mtp_batch_state_for_next(gen_batch: Any) -> _MtpBatchState | None:
    """Return a valid row-wise MTP state, lazily initializing every row."""
    batch_state = getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None)
    if _mtp_batch_state_valid_for_batch(gen_batch, batch_state):
        return batch_state
    if batch_state is not None:
        _drop_mtp_batch_state(gen_batch, "stale-batch-owner")

    replacements: dict[int, list[Any]] = {}
    token_context_updates: dict[int, Any] = {}
    states: dict[Any, _MtpState] = {}

    for idx, uid in enumerate(gen_batch.uids):
        row = _make_row_batch(gen_batch, idx)
        _set_singleton_mrope_delta(row)
        _post_init_mtp(row)
        state = getattr(row, "_fusion_mlx_mtp_state", None)
        if not _mtp_state_valid_for_batch(row, state):
            _drop_mtp_batch_state(gen_batch, "batch-post-init-invalid")
            return None
        states[uid] = state
        replacements[idx] = row.prompt_cache
        token_context_updates[idx] = row._token_context[0]

    _replace_cache_rows(gen_batch, replacements)
    for idx, token_context in token_context_updates.items():
        gen_batch._token_context[idx] = token_context

    batch_state = _MtpBatchState(states=states)
    gen_batch._fusion_mlx_mtp_batch_state = batch_state
    logger.info(
        "MTP row-wise batch path activated for %d sequences",
        len(gen_batch.uids),
    )
    return batch_state


def _reconcile_mtp_batch_to_standard(gen_batch: Any) -> bool:
    batch_state = getattr(gen_batch, "_fusion_mlx_mtp_batch_state", None)
    if batch_state is None:
        return True
    if not getattr(gen_batch, "uids", None):
        return True

    import mlx.core as mx

    row_caches: dict[int, list[Any]] = {}
    next_tokens = []
    next_logprobs = []
    token_context_updates: dict[int, Any] = {}

    try:
        for idx, uid in enumerate(gen_batch.uids):
            state = batch_state.states.get(uid)
            if state is None:
                row_caches[idx] = gen_batch.extract_cache(idx)
                if getattr(gen_batch, "_next_tokens", None) is not None:
                    next_tokens.append(gen_batch._next_tokens[idx : idx + 1])
                if len(getattr(gen_batch, "_next_logprobs", [])) > idx:
                    next_logprobs.append(gen_batch._next_logprobs[idx])
                continue

            row = _make_row_batch(gen_batch, idx, state=state)
            if not _reconcile_mtp_to_standard(row, state):
                return False
            row_caches[idx] = row.prompt_cache
            next_tokens.append(row._next_tokens)
            next_logprobs.extend(row._next_logprobs)
            token_context_updates[idx] = row._token_context[0]

        if row_caches:
            _replace_cache_rows(gen_batch, row_caches)
        if next_tokens:
            gen_batch._next_tokens = mx.concatenate(next_tokens)
            gen_batch._next_logprobs = next_logprobs
        for idx, token_context in token_context_updates.items():
            gen_batch._token_context[idx] = token_context
        return True
    except Exception as exc:
        logger.warning("MTP batch reconcile failed: %s", exc)
        return False


def _prepare_mtp_state_for_next(gen_batch: Any) -> _MtpState | None:
    """Return a valid singleton MTP state, lazily initializing if needed."""
    state = getattr(gen_batch, "_fusion_mlx_mtp_state", None)
    if _mtp_state_valid_for_batch(gen_batch, state):
        return state
    if state is not None:
        _drop_mtp_state(gen_batch, "stale-owner")

    _set_singleton_mrope_delta(gen_batch)
    _post_init_mtp(gen_batch)
    state = getattr(gen_batch, "_fusion_mlx_mtp_state", None)
    if not _mtp_state_valid_for_batch(gen_batch, state):
        _drop_mtp_state(gen_batch, "post-init-invalid")
        return None

    logger.info(
        "MTP path activated for uid=%s (model has mtp_forward, batch=1)",
        state.uid,
    )
    return state


def _set_singleton_mrope_delta(gen_batch: Any) -> None:
    """Mirror scheduler._step's per-uid mRoPE setup for direct MTP forwards."""
    model = getattr(gen_batch, "model", None)
    uids = getattr(gen_batch, "uids", None)
    if (
        model is not None
        and getattr(model, "_uses_mrope", False)
        and getattr(model, "_uid_rope_deltas", None)
        and uids
        and len(uids) == 1
        and hasattr(model, "set_batch_rope_deltas")
    ):
        import mlx.core as mx

        delta = model._uid_rope_deltas.get(uids[0], 0.0)
        model.set_batch_rope_deltas(mx.array([delta]))


def _rebuild_singleton_cache(model: Any) -> list[Any] | None:
    """Build a fresh single-sequence batch-aware cache (left_padding=[0]).

    Reuses mlx-lm's own ``_make_cache`` so the per-layer types match exactly
    what ``extend()`` / ``_extend_cache`` expects, keeping the subsequent merge
    type-compatible. Returns None if the converter is unavailable.
    """
    import sys

    try:
        make_cache = sys.modules["mlx_lm.generate"]._make_cache
        return make_cache(model, [0], None)
    except Exception as exc:
        logger.warning("MTP reconcile: cache rebuild unavailable: %s", exc)
        return None


def _reconcile_mtp_to_standard(gen_batch: Any, state: _MtpState) -> bool:
    """Rewind a to-be-dropped MTP singleton into a standard-resumable state.

    The MTP path never maintains mlx-lm's ``_next_tokens`` — it streams tokens
    from ``state.queue`` and advances the shared cache speculatively, and the
    GatedDeltaNet rollback snapshot is cleared on accept, so a partial rollback
    at an arbitrary drop point is not reliable. Instead, rebuild the cache by
    re-prefilling exactly the already-streamed tokens (``gen_batch.tokens[0]``)
    into a fresh cache (which deterministically reconstructs every layer state,
    KV and SSM), then set ``_next_tokens`` to the correct next-to-emit token:

    - if ``state.queue`` is non-empty, ``queue[0]`` is the correct, not-yet-
      streamed next token — reuse it (and its logprobs). The rest of the queue
      is discarded; standard decode re-derives those positions.
    - otherwise (cycle boundary) sample from the re-prefill's last-position
      logits, exactly as a standard ``_step`` would after feeding ``tokens[-1]``.

    Leaves ``tokens[0]`` / ``_num_tokens[0]`` untouched (they already reflect
    streamed tokens), so there is no duplicated or skipped token. Returns False
    (caller falls back to a plain drop) when reconcile cannot be done safely.
    """
    import mlx.core as mx

    tokens = gen_batch.tokens[0] if getattr(gen_batch, "tokens", None) else None
    if not tokens:
        return False
    try:
        new_cache = _rebuild_singleton_cache(gen_batch.model)
        if new_cache is None:
            return False
        procs = _proc_list(gen_batch)
        _set_singleton_mrope_delta(gen_batch)
        tok_arr = _ensure_uint32(mx.array(list(tokens)))
        # Inherits the per-engine stream from the enclosing BatchGenerator context.
        logits, _, _ = _call_backbone(gen_batch.model, tok_arr[None, :], new_cache)
        last_logits = logits[:, -1, :]  # (1, vocab) — dist after tokens[-1]

        if state.queue:
            next_id, next_lp_1d, _src = state.queue[0]
            next_tok = mx.array([int(next_id)], dtype=mx.uint32)
            next_lp = next_lp_1d
        else:
            prev_buf = gen_batch._token_context[0].tokens if procs is not None else None
            ll = _apply_processors(procs, prev_buf, last_logits)
            next_lp_2d = _logprobs(ll)
            next_tok = _ensure_uint32(_resolve_sampler(gen_batch)(next_lp_2d))
            next_lp = next_lp_2d.squeeze(0)

        mx.eval(next_tok)
        gen_batch.prompt_cache = new_cache
        gen_batch._next_tokens = next_tok
        gen_batch._next_logprobs = [next_lp]
        if procs is not None:
            from mlx_lm.models.cache import TokenBuffer

            gen_batch._token_context[0] = TokenBuffer(list(tokens))
        logger.debug(
            "MTP reconciled to standard on reshape (uid=%s tokens=%d queue=%d)",
            getattr(state, "uid", "?"),
            len(tokens),
            len(state.queue),
        )
        return True
    except Exception as exc:
        logger.warning("MTP reconcile failed, falling back to plain drop: %s", exc)
        return False


def _apply_processors(processors, prev_tokens, logits_2d):
    if not processors:
        return logits_2d
    for proc in processors:
        logits_2d = proc(prev_tokens, logits_2d)
    return logits_2d


def _logprobs(logits_2d):
    import mlx.core as mx

    return logits_2d - mx.logsumexp(logits_2d, axis=-1, keepdims=True)


def _accept_lp_for(sampler, lp):
    """Reproduce the sampler's filter+temperature pipeline on `lp` so the
    acceptance ratio (and residual distribution) match the distribution the
    sampler actually drew from.

    Reads sampling params off the callable as function attributes (set by
    ``fusion_mlx.utils.sampling.make_sampler``). For samplers without metadata —
    e.g. mlx-lm stock callables, fallback samplers — returns `lp` unchanged
    so behavior matches the pre-PR-990 raw-lp acceptance.
    """
    import mlx.core as mx

    from fusion_mlx.utils.sampling import apply_min_p, apply_top_k, apply_top_p

    temp = float(getattr(sampler, "temp", 0.0) or 0.0)
    if temp == 0.0:
        # Greedy / unknown sampler — raw lp is the acceptance distribution.
        return lp

    out = lp
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    if 0.0 < top_p < 1.0:
        out = apply_top_p(out, top_p)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    if min_p != 0.0:
        min_keep = int(getattr(sampler, "min_tokens_to_keep", 1) or 1)
        out = apply_min_p(out, min_p, min_keep)
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if top_k > 0:
        out = apply_top_k(out, top_k)

    # Temperature scale + renormalize so the output is a proper logprob
    # distribution that can be indexed by token id for the acceptance check.
    scaled = out * (1.0 / temp)
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def _trim_token_buffer(gen_batch: Any, n: int) -> None:
    """Shrink ``_token_context[0]`` by ``n`` (mirrors PR 990 ``prev[:-n]``)."""
    if n <= 0:
        return
    procs = _proc_list(gen_batch)
    if procs is None:
        return
    buf = gen_batch._token_context[0]
    buf._size = max(0, buf._size - n)


def _rollback_snapshot_for(c: Any, accepted: int) -> tuple[Any, Any] | None:
    """Return the (conv, ssm) snapshot to restore for ``accepted`` drafts.

    accepted == 0 → pre-draft snapshot (``rollback_state``, confirmed only).
    accepted >= 1 → ``rollback_state_list[accepted - 1]`` (state after
    ``accepted`` drafts). Returns None if no snapshot is available.
    """
    if accepted >= 1:
        snap_list = getattr(c, "rollback_state_list", None)
        if snap_list is not None and accepted - 1 < len(snap_list):
            return snap_list[accepted - 1]
    return getattr(c, "rollback_state", None)


def _has_rollback_for(c: Any, accepted: int) -> bool:
    return _rollback_snapshot_for(c, accepted) is not None


def _ple_snapshot_for(c: Any, accepted: int) -> list | None:
    """PLE slot snapshots (qwen4): [(slot_idx, array), ...] or None.

    Same accepted semantics as the GDN snapshots: the confirmed-chunk
    snapshot is ``rollback_ple_state``, per-draft-position snapshots live
    in ``rollback_ple_state_list[accepted - 1]``.
    """
    if accepted >= 1:
        snap_list = getattr(c, "rollback_ple_state_list", None)
        if snap_list is not None and accepted - 1 < len(snap_list):
            return snap_list[accepted - 1]
    return getattr(c, "rollback_ple_state", None)


def _restore_or_trim_caches(
    prompt_cache: list[Any],
    accepted: int = 0,
    block_size: int = 2,
) -> bool:
    """Roll back per-layer cache state after a draft rejection.

    SSM / linear-attention layers expose ``rollback_state`` (K=1, pre-draft)
    or ``rollback_state_list`` (chain-of-K, per-position) populated by the
    patched ``GatedDeltaNet.__call__``; we restore the snapshot matching
    ``accepted`` drafts kept. Standard KV cache layers (full-attention)
    expose ``trim`` / ``is_trimmable``; we trim by ``block_size -
    (accepted + 1)`` = positions to drop. Layers that support neither cause
    the entire MTP step to fall back to the standard path.

    All layers are checked before anything is mutated: a partial rollback
    (early layers trimmed, a later layer refusing) leaves per-layer KV
    lengths desynchronised and corrupts every subsequent forward (the shared
    attention mask is built from the first layer's cache, so the mismatch
    surfaces as a broadcast error on DeepSeek-V4 compressed-attention layers).
    """
    n_to_trim = block_size - (accepted + 1)
    if n_to_trim < 0:
        logger.warning(
            "[mtp.rollback] invalid accepted=%d block_size=%d (n_to_trim<0)",
            accepted,
            block_size,
        )
        return False
    for c in prompt_cache:
        if _has_rollback_for(c, accepted):
            continue
        if _ple_snapshot_for(c, accepted) is not None:
            continue
        if hasattr(c, "is_trimmable") and c.is_trimmable():
            continue
        return False
    for c in prompt_cache:
        snap = _rollback_snapshot_for(c, accepted)
        ple_snap = _ple_snapshot_for(c, accepted)
        if snap is None and ple_snap is None:
            c.trim(n_to_trim)
            continue
        if snap is not None:
            conv_snap, ssm_snap = snap
            c[0] = conv_snap
            c[1] = ssm_snap
            c.rollback_state = None
            c.rollback_state_list = None
        if ple_snap is not None:
            for idx, arr in ple_snap:
                c[idx] = arr
            c.rollback_ple_state = None
            c.rollback_ple_state_list = None
    return True


def _rollback_after_reject(
    model: Any,
    prompt_cache: list[Any],
    gdn_states: list | None,
    accepted: int = 0,
    block_size: int = 2,
) -> bool:
    """Roll back per-layer cache state after a rejected MTP draft token.

    Two mechanisms are supported, dispatched on the model's capability:

    1. **mlx-vlm path** — when the model exposes ``rollback_speculative_cache``
       (Qwen3.5 LanguageModel ships with it upstream) AND ``gdn_states`` is
       populated, we delegate to that method. It batches the per-layer SSM
       replay into a single ``gated_delta_update`` call and trims KV
       caches by ``block_size - (accepted + 1)``. The backbone forward was
       run with both confirmed and draft tokens; the rollback replays only
       the accepted prefix through the original pre-update state.

    2. **mlx-lm path** (PR 990) — per-layer ``cache.rollback_state`` snapshot
       written by the patched ``GatedDeltaNet.__call__`` during the
       confirmed/draft split. We restore the snapshot for SSM layers and
       trim KV layers by 1. ``gdn_states`` is None in this path.

    Returns True on success. False means a cache layer in the list supports
    neither mechanism, in which case the caller falls back to the standard
    non-MTP step.
    """
    if gdn_states is not None and hasattr(model, "rollback_speculative_cache"):
        model.rollback_speculative_cache(prompt_cache, gdn_states, accepted, block_size)
        return True
    return _restore_or_trim_caches(
        prompt_cache, accepted=accepted, block_size=block_size
    )


def _call_backbone(
    model: Any,
    inputs: Any,
    cache: list[Any],
    n_confirmed: int = 0,
) -> tuple[Any, Any, list | None]:
    """Run the backbone with ``return_hidden=True`` and normalise the result.

    Returns ``(logits, hidden_pre_norm, gdn_states_or_None)``:

    - mlx-lm path returns the 2-tuple ``(logits, hidden)``; ``gdn_states``
      is ``None`` and rollback uses ``cache.rollback_state``.
    - mlx-vlm path returns a ``LanguageModelOutput`` or 3-tuple
      ``(logits, hidden, gdn_states)`` so a rejected draft can be rolled
      back via ``rollback_speculative_cache``.

    ``n_confirmed`` is forwarded so the mlx-lm path can split its
    GatedDeltaNet forward into confirmed and draft chunks. mlx-vlm
    discards it (irrelevant — rollback is post-hoc, not splitwise).

    The rotating-cache undo stash (cache_rollback) is armed for the
    duration of the forward so a rejected draft can be rolled back even on
    a rotated RotatingKVCache; non-MTP forwards keep stock trim semantics.
    """
    kwargs = {"cache": cache, "return_hidden": True}
    if n_confirmed:
        kwargs["n_confirmed"] = n_confirmed
    _rollback_mod.set_undo_armed(True)
    try:
        result = model(inputs, **kwargs)
    finally:
        _rollback_mod.set_undo_armed(False)

    # LanguageModelOutput (mlx-vlm dataclass)
    if hasattr(result, "logits") and hasattr(result, "hidden_states"):
        hidden = result.hidden_states
        if isinstance(hidden, list):
            hidden = hidden[-1] if hidden else None
        return result.logits, hidden, getattr(result, "gdn_states", None)
    if isinstance(result, tuple):
        if len(result) == 3:
            return result
        if len(result) == 2:
            return result[0], result[1], None
    raise TypeError(f"backbone returned unexpected shape: {type(result).__name__}")


def _clear_rollback(prompt_cache: list[Any]) -> None:
    """Drop rollback snapshots after a draft is accepted."""
    for c in prompt_cache:
        if hasattr(c, "rollback_state") and c.rollback_state is not None:
            c.rollback_state = None
        if getattr(c, "rollback_state_list", None) is not None:
            c.rollback_state_list = None
        if getattr(c, "_mtp_undo", None) is not None:
            c._mtp_undo = None
        for sub in getattr(c, "caches", ()):
            if getattr(sub, "_mtp_undo", None) is not None:
                sub._mtp_undo = None


def _ensure_uint32(arr):
    """Ensure a 1-element mx.array is uint32 (cache update_and_fetch expects it)."""
    import mlx.core as mx

    if arr.dtype == mx.uint32:
        return arr
    return arr.astype(mx.uint32)


# ---------------------------------------------------------------------------
# Post-init: run one extra backbone forward + MTP forward; queue the two
# emitted tokens; stash a draft for the first verify cycle.
# ---------------------------------------------------------------------------


def _emit_first_token(gen_batch: Any) -> list[Any] | None:
    if (
        getattr(gen_batch, "_fusion_mlx_mtp_state", None) is not None
        or gen_batch._next_tokens is None
        or not getattr(gen_batch, "uids", None)
        or gen_batch._num_tokens[0] != 0
        or gen_batch.max_tokens[0] <= 1
    ):
        return None
    result = _emit_response(
        gen_batch,
        int(gen_batch._next_tokens.item()),
        gen_batch._next_logprobs[0],
    )
    if result and result[0].finish_reason is None:
        gen_batch._fusion_mlx_first_token_sent = gen_batch.uids[0]
    return result


def _feed_next_main_to_standard(gen_batch: Any, state: _MtpState) -> bool:
    import mlx.core as mx

    if state.next_main is None:
        return False
    procs = _proc_list(gen_batch)
    try:
        _set_singleton_mrope_delta(gen_batch)
        prev_buf = None
        if procs is not None:
            prev_buf = gen_batch._token_context[0].update_and_fetch(state.next_main)
        drafter = _drafter_for(gen_batch.model)
        logits, _, _, captured = _call_backbone_captured(
            gen_batch.model,
            state.next_main[:, None],
            gen_batch.prompt_cache,
            capture_layer_ids=_drafter_capture_ids(gen_batch.model),
        )
        if drafter is not None and captured:
            drafter.observe(gen_batch.uids, captured)
        last = _apply_processors(procs, prev_buf, logits[:, -1, :])
        lp_2d = _logprobs(last)
        next_tok = _ensure_uint32(_resolve_sampler(gen_batch)(lp_2d))
        mx.eval(next_tok)
        gen_batch._next_tokens = next_tok
        gen_batch._next_logprobs = [lp_2d.squeeze(0)]
        _clear_rollback(gen_batch.prompt_cache)
        return True
    except Exception as exc:
        logger.warning("MTP handoff 1-token feed failed: %s", exc)
        return False


def _handoff_mtp_for_late_join(gen_batch: Any, state: _MtpState) -> bool:
    import mlx.core as mx

    if len(state.queue) > 1:
        return False
    drafter = _drafter_for(gen_batch.model)
    if drafter is not None:
        drafter.discard_predraft()
    if len(state.queue) == 1:
        token_id, logprobs_1d, _src = state.queue[0]
        gen_batch._next_tokens = mx.array([int(token_id)], dtype=mx.uint32)
        gen_batch._next_logprobs = [logprobs_1d]
        _clear_rollback(gen_batch.prompt_cache)
    elif not _feed_next_main_to_standard(gen_batch, state):
        return False
    _drop_mtp_state(gen_batch, "late-join-handoff", log_stats=True)
    return True


def _sample_draft_with_logprobs(sampler, lp_2d):
    tok = _ensure_uint32(sampler(lp_2d))
    accept_lp = _accept_lp_for(sampler, lp_2d)
    return tok, accept_lp


def _call_backbone_captured(
    model: Any,
    inputs: Any,
    cache: list[Any],
    n_confirmed: int = 0,
    capture_layer_ids: list[int] | None = None,
    *,
    verify_mode: bool = False,
) -> tuple[Any, Any, list | None, list | None]:
    kwargs: dict[str, Any] = {"cache": cache, "return_hidden": True}
    if n_confirmed:
        kwargs["n_confirmed"] = n_confirmed
    if capture_layer_ids is not None:
        kwargs["capture_layer_ids"] = capture_layer_ids
    _rollback_mod.set_undo_armed(True)
    if verify_mode:
        _set_verify_qmm_armed(True, row_exact=_row_exact_verify(model))
    try:
        result = model(inputs, **kwargs)
    finally:
        if verify_mode:
            _set_verify_qmm_armed(False)
        _rollback_mod.set_undo_armed(False)

    if hasattr(result, "logits") and hasattr(result, "hidden_states"):
        hs = result.hidden_states
        if isinstance(hs, list):
            if capture_layer_ids is not None and len(hs) >= len(capture_layer_ids):
                captured = hs[: len(capture_layer_ids)]
                hidden = hs[-1] if hs else None
                return (
                    result.logits,
                    hidden,
                    getattr(result, "gdn_states", None),
                    captured,
                )
            hidden = hs[-1] if hs else None
            return result.logits, hidden, getattr(result, "gdn_states", None), None
        return result.logits, hs, getattr(result, "gdn_states", None), None
    if isinstance(result, tuple):
        if len(result) == 3:
            return result[0], result[1], result[2], None
        if len(result) == 2:
            return result[0], result[1], None, None
    raise TypeError(f"backbone returned unexpected shape: {type(result).__name__}")


def _post_init_block_drafter(gen_batch: Any, drafter: Any) -> None:
    import mlx.core as mx

    if gen_batch._next_tokens is None or not gen_batch.uids:
        return

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)

    main_tok = _ensure_uint32(gen_batch._next_tokens)
    main_lp = gen_batch._next_logprobs[0]
    uid = gen_batch.uids[0]

    if procs is not None:
        prev_buf = gen_batch._token_context[0].update_and_fetch(main_tok)
    else:
        prev_buf = None

    logits, _, _, captured = _call_backbone_captured(
        gen_batch.model,
        main_tok[:, None],
        gen_batch.prompt_cache,
        capture_layer_ids=list(drafter.target_layer_ids),
    )

    next_main_logits = logits[:, -1, :]
    next_main_logits = _apply_processors(procs, prev_buf, next_main_logits)
    next_main_lp = _logprobs(next_main_logits)
    next_main_tok = _ensure_uint32(sampler(next_main_lp))

    controller = drafter.make_depth_controller()
    draft_sampler = None if is_greedy else sampler
    drafts, draft_accept_lps, draft_ms = drafter.draft_one(
        uid,
        captured,
        next_main_tok,
        sampler=draft_sampler,
        sample_fn=_sample_draft_with_logprobs,
        depth=controller.cur,
    )

    mx.eval(main_tok, next_main_tok)

    state = _MtpState(uid=uid)
    state.is_block_drafter = True
    state.chain_k = controller.cur
    state.next_main = next_main_tok
    state.drafts = drafts
    state.draft_accept_lps = draft_accept_lps
    state.depth_controller = controller
    if is_greedy and getattr(drafter, "context_copy", False):
        try:
            from ...speculative.inkling2.context_copy import ContextCopy

            max_verify = int(
                getattr(gen_batch.model, "_omlx_mtp_max_verify_rows", 8) or 8
            )
            cc = ContextCopy(wide_window=max_verify >= 16)
            cc.extend(
                gen_batch.tokens[0],
                [int(main_tok.tolist()[0]), int(next_main_tok.tolist()[0])],
            )
            state.context_copy = cc
        except Exception:
            state.context_copy = None
    state.stats.chain_k = controller.cur
    state.stats.mtp_head_ms += draft_ms
    state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
    state.queue.append(
        (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
    )
    gen_batch._fusion_mlx_mtp_state = state


def _run_verify_cycle_block_drafter(gen_batch: Any, state: _MtpState) -> None:
    import time
    from copy import copy

    import mlx.core as mx

    drafter = _drafter_for(gen_batch.model)
    if drafter is None or state.next_main is None or state.drafts is None:
        raise _MtpStepFallback("block drafter cycle entered without inputs")

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)
    uid = state.uid
    controller = state.depth_controller

    # Clip drafts to current adaptive depth if needed (skip clipping wide copy drafts).
    target_depth = controller.cur if controller is not None else drafter.depth
    copy_cycle = bool(state.copy_drafts)
    if copy_cycle:
        k = int(state.drafts.shape[0])
    else:
        k = min(int(state.drafts.shape[0]), max(1, int(target_depth)))
    drafts = state.drafts[:k]
    draft_accept_lps = state.draft_accept_lps[:k] if state.draft_accept_lps else []

    cycle_t0 = time.perf_counter()
    inputs = mx.concatenate([state.next_main, drafts])  # (k + 1,)

    prev_rows: list[Any | None] = [None] * (k + 1)
    if procs is not None:
        buf = gen_batch._token_context[0]
        prev_rows[0] = buf.update_and_fetch(state.next_main)
        for j in range(k):
            prev_rows[j + 1] = buf.update_and_fetch(drafts[j : j + 1])

    t0 = time.perf_counter()
    logits, _, gdn_states, captured = _call_backbone_captured(
        gen_batch.model,
        inputs[None, :],
        gen_batch.prompt_cache,
        n_confirmed=1,
        capture_layer_ids=list(drafter.target_layer_ids),
        verify_mode=True,
    )
    if not captured:
        raise _MtpStepFallback("block drafter verify returned no layer captures")

    rows = logits[0]  # (k + 1, vocab)
    if procs is not None:
        applied = [
            _apply_processors(procs, prev_rows[j], rows[j : j + 1]).squeeze(0)
            for j in range(k + 1)
        ]
        rows = mx.stack(applied)
    combined_lp = rows - mx.logsumexp(rows, axis=-1, keepdims=True)

    can_predraft = procs is None and is_greedy and not copy_cycle
    predrafted = False
    next_depth = controller.cur if controller is not None else drafter.depth

    if is_greedy:
        targets = mx.argmax(combined_lp, axis=-1).astype(mx.int32)
        draft_i32 = drafts.astype(mx.int32)
        matches = (targets[:k] == draft_i32).astype(mx.int32)
        m_arr = mx.cumprod(matches).sum().reshape(1)
        host_arr = mx.concatenate([m_arr, targets, draft_i32])
        if can_predraft:
            try:
                predrafted = drafter.predraft_one(
                    uid,
                    captured,
                    m_arr + 1,
                    mx.take(targets, m_arr),
                    depth=next_depth,
                )
            except Exception as exc:
                logger.debug("block drafter predraft skipped: %s", exc)
                drafter.discard_predraft()
                predrafted = False
        host = host_arr.tolist()
        m = int(host[0])
        target_ids = host[1 : k + 2]
        draft_ids = host[k + 2 :]
        emit_last_id = int(target_ids[m])
        emit_last_lp = combined_lp[m]
        state.stats.backbone_ms += (time.perf_counter() - t0) * 1000.0
    else:
        verify_tok = [sampler(combined_lp[j : j + 1]) for j in range(k + 1)]
        mx.eval(*verify_tok, drafts)
        verify_ids = [int(t.tolist()[0]) for t in verify_tok]
        draft_ids = [int(x) for x in drafts.tolist()]
        state.stats.backbone_ms += (time.perf_counter() - t0) * 1000.0

        t_samp = time.perf_counter()
        verify_accept_lps = [
            _accept_lp_for(sampler, combined_lp[j : j + 1]) for j in range(k)
        ]
        m = 0
        for j in range(k):
            q_lp = draft_accept_lps[j] if j < len(draft_accept_lps) else None
            if q_lp is None:
                ok = verify_ids[j] == draft_ids[j]
            else:
                log_accept = float(
                    verify_accept_lps[j][0, draft_ids[j]].item()
                ) - float(q_lp[draft_ids[j]].item())
                ok = log_accept >= 0.0 or (
                    float(mx.random.uniform(shape=()).item()) < math.exp(log_accept)
                )
            if ok:
                m += 1
            else:
                break
        if m < k:
            q_lp = draft_accept_lps[m] if m < len(draft_accept_lps) else None
            if q_lp is not None:
                emit_last_id, _ = _residual_sample(verify_accept_lps[m], q_lp)
            else:
                emit_last_id = verify_ids[m]
            emit_last_lp = combined_lp[m]
        else:
            emit_last_id = verify_ids[k]
            emit_last_lp = combined_lp[k]
        state.stats.sample_ms += (time.perf_counter() - t_samp) * 1000.0

    m_gpu = m
    remaining = gen_batch.max_tokens[0] - gen_batch._num_tokens[0]
    limit = max(0, remaining - 1)
    matcher_list = getattr(gen_batch, "_matchers", None)
    if matcher_list:
        matcher = copy(matcher_list[0])
        for j, tok_id in enumerate(draft_ids[:m] + [emit_last_id]):
            if matcher.advance(tok_id):
                limit = min(limit, j)
                break
    if limit < m:
        m = limit
        emit_last_id = int(draft_ids[m])
        emit_last_lp = combined_lp[m]

    if predrafted and m != m_gpu:
        drafter.discard_predraft()
        predrafted = False

    t_cache = time.perf_counter()
    if m < k:
        rollback_ok = False
        if hasattr(gen_batch.model, "mtp_partial_rollback"):
            rollback_ok = bool(
                gen_batch.model.mtp_partial_rollback(gen_batch.prompt_cache, m, k)
            )
        else:
            rollback_ok = _rollback_after_reject(
                gen_batch.model,
                gen_batch.prompt_cache,
                gdn_states,
                accepted=m,
                block_size=k + 1,
            )
        if not rollback_ok:
            if predrafted:
                drafter.discard_predraft()
            if procs is not None:
                _trim_token_buffer(gen_batch, k)
            raise _MtpStepFallback("block drafter cache rollback failed")
        if procs is not None:
            _trim_token_buffer(gen_batch, k - m)
    else:
        _clear_rollback(gen_batch.prompt_cache)
    state.stats.cache_ops_ms += (time.perf_counter() - t_cache) * 1000.0

    state.stats.cycles += 1
    _record_mtp_cycle(k, m)
    state.stats.accept_depth.append(m)
    if m == k:
        state.stats.accepts += 1
    else:
        state.stats.rejects += 1

    for j in range(m):
        state.queue.append((int(draft_ids[j]), combined_lp[j], "draft"))
    state.queue.append(
        (int(emit_last_id), emit_last_lp, "bonus" if m == k else "verify")
    )

    cycle_ms = (time.perf_counter() - cycle_t0) * 1000.0
    if controller is not None and not copy_cycle:
        controller.observe(k, m, cycle_ms)
        state.chain_k = controller.cur

    next_main_tok = mx.array([int(emit_last_id)], dtype=mx.uint32)
    state.next_main = next_main_tok

    # Skip drafting if this cycle already reached max_tokens or stop.
    done_after_queue = (
        gen_batch._num_tokens[0] + len(state.queue)
    ) >= gen_batch.max_tokens[0]
    if done_after_queue:
        if predrafted:
            drafter.discard_predraft()
        state.drafts = None
        state.draft_accept_lps = []
        state.copy_drafts = False
        return

    emitted_seq = [int(draft_ids[j]) for j in range(m)] + [int(emit_last_id)]
    cc = state.context_copy
    copy_tokens: list[int] | None = None
    if cc is not None and is_greedy and procs is None:
        if copy_cycle:
            cc.observe(m, k)
        cc.extend(gen_batch.tokens[0], emitted_seq)
        copy_tokens = cc.propose(drafter.depth, wide_limit=15)

    if copy_tokens:
        if predrafted:
            drafter.discard_predraft()
        drafter.seed(uid, [layer[:, : m + 1] for layer in captured])
        state.drafts = mx.array(copy_tokens, dtype=mx.uint32)
        state.draft_accept_lps = []
        state.copy_drafts = True
        return

    state.copy_drafts = False
    next_depth = controller.cur if controller is not None else drafter.depth
    if predrafted:
        new_drafts, new_accept_lps = drafter.adopt_predraft_one(
            uid, m + 1, depth=next_depth
        )
        state.drafts = new_drafts
        state.draft_accept_lps = new_accept_lps
    else:
        committed_cap = [layer[:, : m + 1] for layer in captured]
        draft_sampler = None if is_greedy else sampler
        new_drafts, new_accept_lps, draft_ms = drafter.draft_one(
            uid,
            committed_cap,
            next_main_tok,
            sampler=draft_sampler,
            sample_fn=_sample_draft_with_logprobs,
            depth=next_depth,
        )
        state.drafts = new_drafts
        state.draft_accept_lps = new_accept_lps
        state.stats.mtp_head_ms += draft_ms


def _post_init_mtp(gen_batch: Any) -> None:
    """Bridge from standard ``__init__``'s ``_step()`` into PR 990's cycle 1.

    State on entry (after standard ``__init__``):
      - cache contains the prompt up to ``prompt[-1]`` inclusive
      - ``_next_tokens`` = ``main_tok`` (token sampled from ``prompt[-1]``'s logits)
      - ``_next_logprobs[0]`` = main_tok's distribution
      - ``tokens[0]`` = original prompt list

    We perform one more 1-token backbone forward (so the cache also includes
    ``main_tok`` and we obtain the hidden state at that position), run the
    MTP head to produce a draft for the next verify cycle, and seed
    ``state.queue`` with two confirmed tokens — ``main_tok`` and the
    standard-sample at the next position. After this, the queue handles
    the first two emit calls and the third call enters the verify cycle.

    If the batch was empty when ``__init__`` ran, ``_next_tokens`` is
    ``None`` — we leave MTP inactive and the standard path runs unchanged.
    """
    import mlx.core as mx

    if gen_batch._next_tokens is None or not gen_batch.uids:
        # Nothing was sampled in the standard _step (empty batch). The
        # next() call will be a no-op anyway; leave the patch inert.
        return

    drafter = _drafter_for(gen_batch.model)
    if drafter is not None:
        _post_init_block_drafter(gen_batch, drafter)
        return

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    compose = _grammar_compose_proc(gen_batch)

    main_tok = _ensure_uint32(gen_batch._next_tokens)  # (1,)
    main_lp = gen_batch._next_logprobs[0]  # (vocab,)

    if procs is not None:
        prev_buf = gen_batch._token_context[0].update_and_fetch(main_tok)
    else:
        prev_buf = None

    # 1-token backbone forward at main_tok with hidden state. No draft yet,
    # so no rollback is possible — discard gdn_states.
    # Inherits the per-engine stream from the enclosing BatchGenerator context.
    logits, hidden, _ = _call_backbone(
        gen_batch.model, main_tok[:, None], gen_batch.prompt_cache
    )

    next_main_logits = logits[:, -1, :]  # (1, vocab) — distribution after main_tok
    if compose is not None:
        # #1730: mask with the authoritative matcher state — the standard
        # __init__._step already accepted main_tok via the scheduler's
        # grammar accept hook.
        next_main_logits = _grammar_mask_logits(compose, next_main_logits)
    else:
        next_main_logits = _apply_processors(procs, prev_buf, next_main_logits)
    next_main_lp = _logprobs(next_main_logits)
    next_main_tok = sampler(next_main_lp)  # (1,)
    if compose is not None:
        # Advance the authoritative matcher past the token this cycle
        # queues for emit; the draft below masks with a fork of this state.
        compose.accept_token(int(next_main_tok.tolist()[0]))

    # MTP head sees (hidden_at_main, next_main_tok) and proposes the draft
    # that the *next* verify cycle will check against forward([next_main, draft]).
    mtp_cache = gen_batch.model.make_mtp_cache()
    hidden_at_main = hidden[:, -1:, :]  # (1, 1, H)
    next_ids = next_main_tok.reshape(1, 1)
    # #1528: per-request draft width. The scheduler sets
    # model._fusion_mlx_mtp_chain_k on the pure-decode path (single request
    # only); absent/unset falls back to the launch-time default.
    _req_k = getattr(gen_batch.model, "_fusion_mlx_mtp_chain_k", None)
    if _req_k:
        chain_k = max(1, min(4, int(_req_k)))
    else:
        chain_k = _CHAIN_K
    if compose is not None:
        # #1730: GaaD compose covers the K=1 verify cycle only — the
        # chain-of-K path has no grammar fork handling.
        chain_k = 1
    if _sibling_count() > 1:
        # #2105 Stage 1a: sibling mode is a depth-1 tree — breadth instead
        # of depth. The chain verifier has no quota handling, so force the
        # K=1 cycle where the quota branch lives.
        chain_k = 1
    mtp_result = gen_batch.model.mtp_forward(
        hidden_at_main,
        next_ids,
        mtp_cache,
        return_hidden=chain_k >= 2,
    )
    if chain_k >= 2:
        mtp_logits, mtp_head_hidden = mtp_result
    else:
        mtp_logits, mtp_head_hidden = mtp_result, None
    mtp_logits_2d = mtp_logits[:, -1, :]
    if compose is not None:
        # #1730: draft masks with a FORK of the authoritative matcher
        # (state already past next_main_tok) — the draft is speculative
        # and must not advance the real state. Greedy argmax over the
        # masked logits equals the GaaD forced token when the automaton
        # is out-degree-1.
        fork = compose.matcher.deep_copy()
        mtp_logits_2d = _grammar_mask_logits(compose, mtp_logits_2d, matcher=fork)
    elif procs is not None:
        prev_with_main_and_next = mx.concatenate(
            [prev_buf, _ensure_uint32(next_main_tok)]
        )
        mtp_logits_2d = _apply_processors(procs, prev_with_main_and_next, mtp_logits_2d)
    draft_lp_2d = _logprobs(mtp_logits_2d)
    draft_tok = sampler(draft_lp_2d)
    # Filtered draft lp — what the sampler actually drew from. The next
    # cycle's acceptance ratio uses this so the math matches the
    # sampling distribution rather than the raw softmax.
    draft_accept_lp_2d = _accept_lp_for(sampler, draft_lp_2d)

    mx.eval(main_tok, next_main_tok, draft_tok)

    # Queue the two confirmed tokens (main_tok + next_main_tok); their
    # logprobs come from the standard / patched samplers. Cache draft_id
    # while the array is already evaluated to avoid re-syncing in cycle 1.
    state = _MtpState(uid=gen_batch.uids[0])
    state.mtp_cache = mtp_cache
    state.chain_k = chain_k
    state.next_main = _ensure_uint32(next_main_tok)
    state.draft_tok = _ensure_uint32(draft_tok)
    state.draft_lp = draft_lp_2d.squeeze(0)
    state.draft_accept_lp = draft_accept_lp_2d.squeeze(0)
    state.draft_id = int(draft_tok.tolist()[0])
    if chain_k >= 2:
        mx.eval(mtp_head_hidden)
        state.draft_head_hidden = mtp_head_hidden[:, -1:, :]
        state.stats.chain_k = chain_k
    state.queue.append((int(main_tok.tolist()[0]), main_lp, "init"))
    state.queue.append(
        (int(next_main_tok.tolist()[0]), next_main_lp.squeeze(0), "init")
    )

    gen_batch._fusion_mlx_mtp_state = state


# ---------------------------------------------------------------------------
# next() dispatch
# ---------------------------------------------------------------------------


def _mtp_batch_next(gen_batch: Any, batch_state: _MtpBatchState) -> Any:
    """Emit one token per row using independent MTP state per active uid.

    This is intentionally conservative: rows whose queues are empty are
    advanced through the proven singleton MTP cycle against extracted row
    caches, then the modified rows are merged back into the batched cache.
    That keeps continuous-batching ownership correct while enabling MTP in
    multi-request decode without sharing singleton state across rows.
    """
    if not getattr(gen_batch, "uids", None):
        return []

    replacements: dict[int, list[Any]] = {}
    token_context_updates: dict[int, Any] = {}

    for idx, uid in enumerate(list(gen_batch.uids)):
        state = batch_state.states.get(uid)
        if state is None:
            raise _MtpStepFallback(f"missing row state for uid={uid}")
        if state.queue:
            continue

        row = _make_row_batch(
            gen_batch,
            idx,
            prompt_cache=gen_batch.extract_cache(idx),
            state=state,
        )
        _set_singleton_mrope_delta(row)
        _run_verify_cycle(row, state)
        if not state.queue:
            raise _MtpStepFallback(f"row uid={uid} verify produced no tokens")
        replacements[idx] = row.prompt_cache
        token_context_updates[idx] = row._token_context[0]

    _replace_cache_rows(gen_batch, replacements)
    for idx, token_context in token_context_updates.items():
        gen_batch._token_context[idx] = token_context

    return _emit_batch_responses(gen_batch, batch_state)


def _emit_batch_responses(gen_batch: Any, batch_state: _MtpBatchState) -> list[Any]:
    Response = type(gen_batch).Response

    keep = []
    responses = []
    finished_uids = []

    for idx, uid in enumerate(list(gen_batch.uids)):
        state = batch_state.states.get(uid)
        if state is None or not state.queue:
            raise _MtpStepFallback(f"row uid={uid} has no queued token")

        token_id, logprobs_1d, source = state.queue.popleft()
        _bump_emit_stat(state, source)

        finish_reason: str | None = None

        gen_batch.tokens[idx].append(token_id)
        gen_batch._num_tokens[idx] += 1
        if gen_batch._num_tokens[idx] >= gen_batch.max_tokens[idx]:
            finish_reason = "length"

        matcher = _row_value(getattr(gen_batch, "_matchers", None), idx)
        if matcher is not None and matcher.advance(token_id):
            finish_reason = "stop"

        if finish_reason is not None:
            responses.append(
                Response(
                    uid=uid,
                    token=token_id,
                    logprobs=logprobs_1d,
                    finish_reason=finish_reason,
                    prompt_cache=gen_batch.extract_cache(idx),
                    all_tokens=gen_batch.tokens[idx],
                )
            )
            _log_mtp_stats(uid, state.stats, finish_reason)
            finished_uids.append(uid)
        else:
            keep.append(idx)
            responses.append(
                Response(
                    uid=uid,
                    token=token_id,
                    logprobs=logprobs_1d,
                    finish_reason=None,
                    prompt_cache=None,
                    all_tokens=None,
                )
            )

    for uid in finished_uids:
        batch_state.states.pop(uid, None)

    if len(keep) < len(gen_batch.uids):
        gen_batch.filter(keep)

    return responses


def _mtp_next(gen_batch: Any, state: _MtpState) -> Any:
    """Emit one token; run a verify cycle if the queue is empty."""
    if state.queue:
        token_id, logprobs_1d, source = state.queue.popleft()
        _bump_emit_stat(state, source)
        return _emit_response(gen_batch, token_id, logprobs_1d, state.stats)

    _run_verify_cycle(gen_batch, state)
    if not state.queue:
        # Verify cycle should always populate the queue with at least the
        # rejected-verify token; if it didn't, fall back to the standard
        # step rather than yield an undefined response.
        raise _MtpStepFallback("verify cycle produced no emit tokens")

    token_id, logprobs_1d, source = state.queue.popleft()
    _bump_emit_stat(state, source)
    return _emit_response(gen_batch, token_id, logprobs_1d, state.stats)


def _log_mtp_stats(uid: Any, stats: _MtpStats, finish_reason: str) -> None:
    """Emit a one-line summary of MTP draft/verify activity for a finished sequence.

    Format chosen to match PR 990's headline metrics, plus component timings
    that make wall-clock vs. accept-rate gaps debuggable:
      MTP[<uid>] finish=<reason> tokens=<N> cycles=<C> accept=<A>/<C> (<rate>%)
        emits[init=<i>,draft=<d>,bonus=<b>,verify=<v>]
        timing[backbone=<X>ms mtp=<Y>ms sample=<S>ms cache=<C>ms]
    """
    total_emits = (
        stats.init_emits + stats.draft_emits + stats.bonus_emits + stats.verify_emits
    )
    if stats.cycles > 0:
        rate_str = f"{stats.accepts / stats.cycles * 100:.1f}%"
    else:
        rate_str = "n/a"
    logger.info(
        "MTP[%s] finish=%s tokens=%d cycles=%d accept=%d/%d (%s) "
        "emits[init=%d,draft=%d,bonus=%d,verify=%d] "
        "timing[backbone=%.1fms mtp=%.1fms sample=%.1fms cache=%.1fms]",
        uid,
        finish_reason,
        total_emits,
        stats.cycles,
        stats.accepts,
        stats.cycles,
        rate_str,
        stats.init_emits,
        stats.draft_emits,
        stats.bonus_emits,
        stats.verify_emits,
        stats.backbone_ms,
        stats.mtp_head_ms,
        stats.sample_ms,
        stats.cache_ops_ms,
    )


def _bump_emit_stat(state: _MtpState, source: str) -> None:
    if source == "init":
        state.stats.init_emits += 1
    elif source == "draft":
        state.stats.draft_emits += 1
    elif source == "bonus":
        state.stats.bonus_emits += 1
    elif source == "verify":
        state.stats.verify_emits += 1


# ---------------------------------------------------------------------------
# Verify cycle: 2-token forward + accept/reject + MTP forward for next draft.
# ---------------------------------------------------------------------------


def _run_verify_cycle_k1(gen_batch: Any, state: _MtpState) -> None:
    """K=1 verify cycle (stock MTP, zero regression).

    Populates ``state.queue`` with 1 (reject) or 2 (accept) tokens for
    upcoming emit calls. Updates ``state.next_main`` and
    ``state.draft_tok`` / ``state.draft_lp`` for the cycle after that.
    """
    import time

    import mlx.core as mx

    if state.next_main is None or state.draft_tok is None:
        raise _MtpStepFallback("verify cycle entered without next_main / draft")

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)
    compose = _grammar_compose_proc(gen_batch)

    inputs = mx.concatenate([state.next_main, state.draft_tok])  # (2,)

    # Update the token buffer per-position (mirrors PR 990 _step_backbone).
    prev_main = None
    prev_draft = None
    if procs is not None:
        prev_main = gen_batch._token_context[0].update_and_fetch(state.next_main)
        prev_draft = gen_batch._token_context[0].update_and_fetch(state.draft_tok)

    # --- backbone forward (materialized before sampling) ---
    # Dispatch the backbone on the generation stream, then force ``mx.eval``
    # on the logits before the sampler runs. MLX is lazy, so without this the
    # later ``mx.eval(verify_tok, bonus_tok)`` barrier would resolve the whole
    # graph in one stall and the heavy verify forward would leak into
    # sample_ms (this is what made the sampler look like the bottleneck in
    # #1097 / #1311 / #1330). The extra eval costs one CPU<->GPU round-trip
    # per cycle (negligible vs the forward compute) and keeps the
    # backbone_ms / sample_ms split accurate.
    t0 = time.perf_counter()
    logits, hidden, gdn_states = _call_backbone(
        gen_batch.model,
        inputs[None, :],
        gen_batch.prompt_cache,
        n_confirmed=1,
    )
    verify_logits = logits[:, 0, :]
    bonus_logits = logits[:, 1, :]
    mx.eval(logits)
    state.stats.backbone_ms += (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    if compose is not None:
        # #1730 (GaaD): grammar-driven K=1 cycle. Position 0 masks with
        # the authoritative matcher state; the bonus position masks only
        # AFTER the verify decision consumed its token, so every position
        # sees the grammar state left by the tokens before it (masking
        # both positions up front with one shared state can emit
        # grammar-illegal sequences). Greedy is guaranteed by the
        # eligibility gate, so the masked argmax equals the GaaD forced
        # token whenever the automaton is out-degree-1.
        verify_logits = _grammar_mask_logits(compose, verify_logits)
        verify_lp_2d = _logprobs(verify_logits)
        verify_tok = sampler(verify_lp_2d)
        verify_id = int(verify_tok.tolist()[0])
        draft_id = state.draft_id
        accept = verify_id == draft_id
        if accept:
            compose.accept_token(draft_id)
        else:
            compose.accept_token(verify_id)
        bonus_logits = _grammar_mask_logits(compose, bonus_logits)
        bonus_lp_2d = _logprobs(bonus_logits)
        bonus_tok = sampler(bonus_lp_2d)
        mx.eval(bonus_tok)
        bonus_id = int(bonus_tok.tolist()[0])
        verify_accept_lp = _accept_lp_for(sampler, verify_lp_2d)
        draft_accept_lp = (
            state.draft_accept_lp
            if state.draft_accept_lp is not None
            else _accept_lp_for(sampler, state.draft_lp)
        )
        # NOTE: shared continuation below re-derives lps/samples from the
        # already-masked logits (identical greedy results) and accrues
        # sample_ms once — do not double-count here.
    elif procs is not None:
        verify_logits = _apply_processors(procs, prev_main, verify_logits)
        bonus_logits = _apply_processors(procs, prev_draft, bonus_logits)
    # Batched logprobs: one logsumexp over (2, vocab) instead of two over
    # (1, vocab). Shaves one reduction per cycle on the vocab dimension.
    combined_logits = mx.concatenate(
        [verify_logits, bonus_logits], axis=0
    )  # (2, vocab)
    combined_lp = combined_logits - mx.logsumexp(
        combined_logits, axis=-1, keepdims=True
    )
    verify_lp_2d = combined_lp[0:1]
    bonus_lp_2d = combined_lp[1:2]
    verify_tok = sampler(verify_lp_2d)
    bonus_tok = sampler(bonus_lp_2d)
    mx.eval(verify_tok, bonus_tok)

    # ``draft_id`` was cached when the draft was sampled (post_init or the
    # prior _step_mtp); skip the GPU→CPU sync that ``state.draft_tok.tolist()``
    # would impose on every cycle.
    draft_id = state.draft_id
    verify_id = int(verify_tok.tolist()[0])
    bonus_id = int(bonus_tok.tolist()[0])

    # Filtered logprobs — distribution the sampler actually drew from.
    # Used for acceptance ratio + residual sampling so they match the
    # sampling distribution rather than raw softmax (PR 990 alignment).
    verify_accept_lp = _accept_lp_for(sampler, verify_lp_2d)
    draft_accept_lp = (
        state.draft_accept_lp
        if state.draft_accept_lp is not None
        else _accept_lp_for(sampler, state.draft_lp)
    )

    # Issue #2105 Stage 1a: quota acceptance over b sibling candidates.
    # Active only on stochastic, grammar-free cycles; greedy and grammar
    # keep the single-candidate path byte-identical.
    quota_active = (
        _sibling_count() > 1
        and not is_greedy
        and compose is None
        and bool(state.sibling_ids)
        and draft_accept_lp is not None
    )
    accept = False
    quota_done = False
    if quota_active:
        import numpy as np

        from fusion_mlx.speculative.mtp.quota_accept import (
            fit_thresholds_sorted,
            quota_accept_probs_from_r,
        )

        cands = state.sibling_ids
        # verify_accept_lp / draft_accept_lp are log-probabilities — the
        # quota math module prices in the probability domain. All heavy
        # law math (exp, sort, gather) stays on the GPU; one fused sync
        # pulls only the sorted r/q arrays the host bisection needs plus
        # r at the candidate ids. Feeding raw lps as probabilities made
        # r = p/q meaningless (accept ~0) — the exp/scale below is what
        # prices the checks correctly.
        v_lp = verify_accept_lp[0]
        d_lp = draft_accept_lp
        p_gpu = mx.exp(v_lp)
        q_gpu = mx.exp(d_lp)
        z_p = p_gpu.sum()
        z_q = q_gpu.sum()
        # r = p/q = exp(lp_p - lp_q) * (z_q / z_p); sorting by the log
        # ratio sorts by r, and phi only needs (r, q) in that order.
        # Tokens filtered out of either law are degenerate: q = 0 gives
        # +inf (clamped) and q = p = 0 gives NaN (-inf minus -inf) — both
        # contribute exactly zero through their q = 0, so clamp/replace
        # them with finite values to keep exp and the cumulative sums
        # free of inf/NaN.
        lp_diff = v_lp - d_lp
        lp_diff = mx.where(mx.isnan(lp_diff), 0.0, mx.minimum(lp_diff, 80.0))
        order = mx.argsort(lp_diff)
        scale = z_q / z_p
        n_v = int(v_lp.shape[0])
        packed = mx.concatenate(
            [
                mx.exp(lp_diff[order]) * scale,
                (q_gpu / z_q)[order],
                mx.exp(mx.take(lp_diff, mx.array(cands, dtype=mx.int32))) * scale,
            ]
        )
        # Direct numpy view of a float32 MLX array — the tolist() detour
        # costs ~10ms per cycle on a 3-vocab packed array.
        host = np.asarray(packed.astype(mx.float32), dtype=np.float64)
        r_sorted = host[:n_v]
        q_sorted = host[n_v : 2 * n_v]
        r_cands = host[2 * n_v :]
        try:
            thresholds = fit_thresholds_sorted(r_sorted, q_sorted, len(cands))
            probs = quota_accept_probs_from_r(r_cands, thresholds)
            if not _quota_logged[0]:
                _quota_logged[0] = True
                logger.info(
                    "[MTP-siblings] quota acceptance active: b=%d "
                    "D=[%s] r(p/q)med=%.3f",
                    len(cands),
                    ",".join(f"{t:.3f}" for t in thresholds[:3]),
                    float(np.median(r_sorted)),
                )
        except ValueError as fit_exc:
            logger.warning(
                "[MTP-siblings] quota threshold fit failed (%s) — "
                "falling back to the single-candidate rule this cycle",
                fit_exc,
            )
            probs = None
        if probs is not None:
            # Acceptance rolls follow mx.random seeding (#1330 discipline).
            rolls = mx.random.uniform(shape=(len(cands),)).tolist()
            j_acc = next((j for j in range(len(cands)) if rolls[j] < probs[j]), None)
            hidden_at_confirmed = hidden[:, 0:1, :]
            if j_acc is None:
                # All checks rejected: emit from the quota fallback law
                # (p - D_1 q)_+, same cache rollback as the standard reject.
                state.stats.cycles += 1
                state.stats.sample_ms += (time.perf_counter() - t0) * 1000
                state.stats.rejects += 1
                _record_mtp_cycle(1, 0)
                if not _rollback_after_reject(
                    gen_batch.model,
                    gen_batch.prompt_cache,
                    gdn_states,
                    accepted=0,
                    block_size=2,
                ):
                    if procs is not None:
                        _trim_token_buffer(gen_batch, 1)
                    raise _MtpStepFallback("cache layer rejects rollback")
                if procs is not None:
                    _trim_token_buffer(gen_batch, 1)
                # Fallback law (p - D_1 q)_+ normalized, computed on the
                # GPU from the already-materialized laws — no host round
                # trip for the full vocabulary.
                g = mx.maximum(p_gpu / z_p - float(thresholds[0]) * (q_gpu / z_q), 0.0)
                g_total = g.sum()
                g = mx.where(g_total > 0.0, g / g_total, p_gpu / z_p)
                g_logits = mx.log(mx.maximum(g, 1e-12)).reshape(1, -1)
                emit_arr = mx.random.categorical(g_logits)
                emit_id = int(emit_arr.item())
                emit_tok = _ensure_uint32(emit_arr.reshape(1))
                new_draft, new_draft_lp, new_head_hidden = _step_mtp(
                    gen_batch,
                    hidden_at_confirmed,
                    emit_tok,
                    prev_buf=prev_main if procs is not None else None,
                    stats=state.stats,
                    want_hidden=state.chain_k >= 2,
                    compose=compose,
                )
                state.queue.append((emit_id, verify_lp_2d.squeeze(0), "verify"))
                state.next_main = emit_tok
                state.draft_tok = new_draft
                state.draft_lp = new_draft_lp
                state.draft_head_hidden = new_head_hidden
                return
            if j_acc > 0:
                # A later sibling won: the forward's bonus logits are
                # conditioned on c_1, so roll back the verify position and
                # re-forward 1 confirmed token with the accepted candidate.
                state.stats.cycles += 1
                state.stats.sample_ms += (time.perf_counter() - t0) * 1000
                state.stats.accepts += 1
                _record_mtp_cycle(1, 1)
                if not _rollback_after_reject(
                    gen_batch.model,
                    gen_batch.prompt_cache,
                    gdn_states,
                    accepted=0,
                    block_size=2,
                ):
                    if procs is not None:
                        _trim_token_buffer(gen_batch, 1)
                    raise _MtpStepFallback("cache layer rejects rollback")
                if procs is not None:
                    _trim_token_buffer(gen_batch, 1)
                acc_id = cands[j_acc]
                acc_tok = _ensure_uint32(mx.array([acc_id], dtype=mx.int32))
                t_bk = time.perf_counter()
                logits_k, hidden_k, _ = _call_backbone(
                    gen_batch.model,
                    acc_tok[None, :],
                    gen_batch.prompt_cache,
                    n_confirmed=1,
                )
                bonus_logits_k = logits_k[:, 0, :]
                prev_k = None
                if procs is not None:
                    prev_k = gen_batch._token_context[0].update_and_fetch(acc_tok)
                    bonus_logits_k = _apply_processors(procs, prev_k, bonus_logits_k)
                mx.eval(logits_k)
                state.stats.backbone_ms += (time.perf_counter() - t_bk) * 1000
                bonus_lp_2d_k = _logprobs(bonus_logits_k)
                bonus_tok_k = sampler(bonus_lp_2d_k)
                mx.eval(bonus_tok_k)
                bonus_id_k = int(bonus_tok_k.tolist()[0])
                state.queue.append((acc_id, state.draft_lp, "draft"))
                state.queue.append((bonus_id_k, bonus_lp_2d_k.squeeze(0), "bonus"))
                state.next_main = _ensure_uint32(bonus_tok_k)
                new_draft, new_draft_lp, new_head_hidden = _step_mtp(
                    gen_batch,
                    hidden_k[:, 0:1, :],
                    state.next_main,
                    prev_buf=prev_k if procs is not None else None,
                    stats=state.stats,
                    want_hidden=state.chain_k >= 2,
                    compose=compose,
                )
                state.draft_tok = new_draft
                state.draft_lp = new_draft_lp
                state.draft_head_hidden = new_head_hidden
                return
            # j_acc == 0: c_1 won and the bonus logits are already
            # conditioned on it — drop into the standard accept path.
            accept = True
            quota_done = True

    if not quota_done:
        if is_greedy:
            accept = verify_id == draft_id
        else:
            log_accept = (
                verify_accept_lp[0, draft_id].item() - draft_accept_lp[draft_id].item()
            )
            # Draw the acceptance roll from mx.random so it follows the same
            # mx.random.seed the rest of the sampler uses (line ~962 residual
            # sampling). stdlib ``random`` was never seeded by FusionMLX, which made
            # stochastic acceptance irreproducible even with a fixed seed (#1330).
            accept = log_accept >= 0 or float(
                mx.random.uniform(shape=()).item()
            ) < math.exp(log_accept)
    state.stats.sample_ms += (time.perf_counter() - t0) * 1000

    hidden_at_confirmed = hidden[:, 0:1, :]
    hidden_at_draft = hidden[:, 1:2, :]

    state.stats.cycles += 1
    _record_mtp_cycle(1, 1 if accept else 0)
    if accept:
        state.stats.accepts += 1
        # --- cache cleanup (timed) ---
        t0 = time.perf_counter()
        _clear_rollback(gen_batch.prompt_cache)
        state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000
        if compose is not None:
            # #1730: advance the authoritative matcher past the bonus
            # token before forking the matcher for the next draft.
            compose.accept_token(bonus_id)

        # --- MTP head forward for next draft (timed inside _step_mtp) ---
        new_draft, new_draft_lp, new_head_hidden = _step_mtp(
            gen_batch,
            hidden_at_draft,
            _ensure_uint32(bonus_tok),
            prev_buf=prev_draft if procs is not None else None,
            stats=state.stats,
            want_hidden=state.chain_k >= 2,
            compose=compose,
        )
        # Queue the two emitted tokens. Per PR 990: the accepted draft uses
        # the *MTP head's* original draft distribution as its logprobs; the
        # bonus uses the verify forward's bonus distribution.
        state.queue.append((draft_id, state.draft_lp, "draft"))
        state.queue.append((bonus_id, bonus_lp_2d.squeeze(0), "bonus"))
        state.next_main = _ensure_uint32(bonus_tok)
        state.draft_tok = new_draft
        state.draft_lp = new_draft_lp
        state.draft_head_hidden = new_head_hidden
        return

    # Reject path.
    state.stats.rejects += 1
    t0 = time.perf_counter()
    # accepted=0 means only the confirmed token (verify position) is kept;
    # block_size=2 covers both the confirmed and the rejected draft.
    if not _rollback_after_reject(
        gen_batch.model,
        gen_batch.prompt_cache,
        gdn_states,
        accepted=0,
        block_size=2,
    ):
        if procs is not None:
            _trim_token_buffer(gen_batch, 1)
        raise _MtpStepFallback("cache layer rejects rollback")
    if procs is not None:
        _trim_token_buffer(gen_batch, 1)
    state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000

    # Pick the verify-position emit token: residual sample for stochastic.
    # Residual is computed on the *filtered* distributions so the sample
    # comes from `max(p_target_filt - p_draft_filt, 0)` — matching what the
    # sampler would have produced if it had drawn directly from the verify
    # position. emit_lp returned to the caller stays as the raw verify lp
    # so downstream logprobs reporting is consistent with non-MTP paths.
    if is_greedy:
        emit_id = verify_id
        emit_lp = verify_lp_2d.squeeze(0)
    else:
        emit_id, _ = _residual_sample(verify_accept_lp, draft_accept_lp)
        emit_lp = verify_lp_2d.squeeze(0)

    emit_tok = mx.array([emit_id], dtype=mx.uint32)
    new_draft, new_draft_lp, new_head_hidden = _step_mtp(
        gen_batch,
        hidden_at_confirmed,
        emit_tok,
        prev_buf=prev_main if procs is not None else None,
        stats=state.stats,
        want_hidden=state.chain_k >= 2,
        compose=compose,
    )

    state.queue.append((emit_id, emit_lp, "verify"))
    state.next_main = emit_tok
    state.draft_tok = new_draft
    state.draft_lp = new_draft_lp
    state.draft_head_hidden = new_head_hidden


def _run_verify_cycle(gen_batch: Any, state: _MtpState) -> None:
    """Run one verify cycle. Dispatches on ``state.chain_k``.

    K=1 (default): draft 1 token, verify 2 in one backbone forward. Zero
    regression vs pre-AWSD code path.
    K>=2 (AWSD Phase A): autoregressive chain — head applied K times
    serially, single backbone forward verifies K+1 positions, accept-prefix
    rollback on the hybrid GDN model uses per-position SSM snapshots.
    """
    # #2106: expert-footprint telemetry gates accumulation to verify-cycle
    # forwards; plain decode/prefill forwards are not accumulated.
    fp = getattr(gen_batch.model, "_expert_footprint_flag", None)
    if fp is None:
        try:
            from ...expert_footprint import get_expert_footprint

            fp = get_expert_footprint()
            gen_batch.model._expert_footprint_flag = fp
        except Exception:
            fp = False
    if fp:
        fp.set_verify_active(True)
        # Issue #2117: per-window depth note (host int, no GPU sync) so the
        # policy hint can fit the saturation curve against actual depths.
        fp.note_verify_window(max(int(getattr(state, "chain_k", 1) or 1), 1))
    try:
        if state.is_block_drafter:
            _run_verify_cycle_block_drafter(gen_batch, state)
            return
        if state.chain_k >= 2:
            _run_verify_cycle_chain(gen_batch, state)
            return
        _run_verify_cycle_k1(gen_batch, state)
    finally:
        if fp:
            fp.set_verify_active(False)


def _run_verify_cycle_chain(gen_batch: Any, state: _MtpState) -> None:
    """K>=2 autoregressive chain verify cycle (AWSD Phase A).

    Drafts K tokens by applying the MTP head K times serially (no d1sync —
    same GPU stream, head cache grows autoregressively), then verifies all
    K+1 positions in a single backbone forward. Accept-prefix: emits
    accepted drafts + (bonus if all accepted, else residual at the reject
    point). Rolls back the rejected suffix via per-position GDN snapshots
    (rollback_state_list) + KV trim.

    inputs = [next_main, d0, d1, ..., d{K-1}]  (K+1 tokens)
    logits[i] (i<K) verifies draft d{i}; logits[K] is the bonus.
    """
    import time

    import mlx.core as mx

    K = state.chain_k
    if state.next_main is None or state.draft_tok is None:
        raise _MtpStepFallback("chain verify cycle entered without next_main / draft")
    if state.draft_head_hidden is None:
        raise _MtpStepFallback("chain cycle entered without draft_head_hidden seed")

    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)
    is_greedy = _is_greedy(gen_batch)

    # draft[0] = state.draft_tok (produced at end of the prior cycle with
    # want_hidden so state.draft_head_hidden holds its head-hidden).
    draft_tokens = [state.draft_tok]
    draft_lps = [state.draft_lp]
    draft_accept_lps = []
    if not is_greedy:
        draft_accept_lps.append(
            state.draft_accept_lp
            if state.draft_accept_lp is not None
            else _accept_lp_for(sampler, state.draft_lp)
        )
    draft_ids = [state.draft_id]
    head_hiddens = [state.draft_head_hidden]

    # Token-buffer fetches for processors: position i's verify logits use
    # the buffer up to inputs[i]. Fetch next_main first, then each draft as
    # it is produced (mirrors K=1 fetching prev_main + prev_draft pre-backbone).
    prev_bufs: list[Any] = []
    if procs is not None:
        prev_bufs.append(gen_batch._token_context[0].update_and_fetch(state.next_main))
        prev_bufs.append(gen_batch._token_context[0].update_and_fetch(state.draft_tok))

    # Chain drafts 1..K-1 off each prior draft's head-hidden (serial, same
    # GPU stream — no d1sync, unlike EAGLE/Medusa parallel heads).
    for i in range(1, K):
        prev_buf = prev_bufs[-1] if procs is not None else None
        d_tok, d_lp, d_hidden = _step_mtp(
            gen_batch,
            head_hiddens[-1],
            draft_tokens[-1],
            prev_buf=prev_buf,
            stats=state.stats,
            want_hidden=True,
        )
        draft_tokens.append(d_tok)
        draft_lps.append(d_lp)
        if not is_greedy:
            draft_accept_lps.append(state.draft_accept_lp)
        draft_ids.append(state.draft_id)
        head_hiddens.append(d_hidden)
        if procs is not None:
            prev_bufs.append(gen_batch._token_context[0].update_and_fetch(d_tok))

    # inputs = [next_main, d0, ..., d{K-1}]  (K+1 tokens)
    inputs = mx.concatenate([state.next_main] + draft_tokens)

    # --- backbone forward (K+1 positions, n_confirmed=1) ---
    t0 = time.perf_counter()
    logits, hidden, gdn_states = _call_backbone(
        gen_batch.model,
        inputs[None, :],
        gen_batch.prompt_cache,
        n_confirmed=1,
    )
    mx.eval(logits)
    state.stats.backbone_ms += (time.perf_counter() - t0) * 1000

    # Per-position verify logits (0..K-1) + bonus (K).
    t0 = time.perf_counter()
    pos_logits = [logits[:, i, :] for i in range(K + 1)]
    if procs is not None:
        pos_logits = [
            _apply_processors(procs, prev_bufs[i], pos_logits[i]) for i in range(K + 1)
        ]
    combined_logits = mx.concatenate(pos_logits, axis=0)  # (K+1, vocab)
    if is_greedy:
        verify_tok = [sampler(combined_logits[i : i + 1]) for i in range(K)]
        bonus_tok = sampler(combined_logits[K : K + 1])
        verify_lp = [None] * K
        bonus_lp_2d = None
    else:
        combined_lp = combined_logits - mx.logsumexp(
            combined_logits, axis=-1, keepdims=True
        )
        verify_lp = [combined_lp[i : i + 1] for i in range(K)]
        bonus_lp_2d = combined_lp[K : K + 1]
        verify_tok = [sampler(verify_lp[i]) for i in range(K)]
        bonus_tok = sampler(bonus_lp_2d)
    mx.eval(*verify_tok, bonus_tok)

    verify_ids = [int(t.tolist()[0]) for t in verify_tok]
    bonus_id = int(bonus_tok.tolist()[0])
    verify_accept_lps = (
        [_accept_lp_for(sampler, verify_lp[i]) for i in range(K)]
        if not is_greedy
        else []
    )

    # Accept-prefix: find first reject index r (0..K). r==K = all accepted.
    accepts = []
    for i in range(K):
        if is_greedy:
            accepts.append(verify_ids[i] == draft_ids[i])
        else:
            log_accept = (
                verify_accept_lps[i][0, draft_ids[i]].item()
                - draft_accept_lps[i][draft_ids[i]].item()
            )
            accepts.append(
                log_accept >= 0
                or float(mx.random.uniform(shape=()).item()) < math.exp(log_accept)
            )
    r = 0
    while r < K and accepts[r]:
        r += 1
    state.stats.sample_ms += (time.perf_counter() - t0) * 1000

    state.stats.cycles += 1
    _record_mtp_cycle(K, r)
    state.stats.accept_depth.append(r)

    if r == K:
        # All drafts accepted — emit d0..d{K-1} + bonus, clear rollback.
        state.stats.accepts += 1
        t0 = time.perf_counter()
        _clear_rollback(gen_batch.prompt_cache)
        state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000

        for i in range(K):
            state.queue.append((draft_ids[i], draft_lps[i], "draft"))
        state.queue.append(
            (
                bonus_id,
                bonus_lp_2d.squeeze(0) if bonus_lp_2d is not None else None,
                "bonus",
            )
        )

        # Seed next cycle: draft off the bonus-position hidden (hidden[K]).
        next_main_tok = _ensure_uint32(bonus_tok)
        prev_buf = prev_bufs[K] if procs is not None else None
        new_draft, new_draft_lp, new_head_hidden = _step_mtp(
            gen_batch,
            hidden[:, K : K + 1, :],
            next_main_tok,
            prev_buf=prev_buf,
            stats=state.stats,
            want_hidden=True,
        )
        state.next_main = next_main_tok
        state.draft_tok = new_draft
        state.draft_lp = new_draft_lp
        state.draft_head_hidden = new_head_hidden
        return

    # Partial / full reject (r < K): emit d0..d{r-1} + residual at r.
    state.stats.rejects += 1
    t0 = time.perf_counter()
    # accepted=r drafts kept; block_size=K+1 positions written. Trim the
    # rejected suffix (K-r positions) from KV; restore GDN snapshot for the
    # accepted prefix (rollback_state_list[r-1] if r>=1, else rollback_state).
    if not _rollback_after_reject(
        gen_batch.model,
        gen_batch.prompt_cache,
        gdn_states,
        accepted=r,
        block_size=K + 1,
    ):
        if procs is not None:
            _trim_token_buffer(gen_batch, K)
        raise _MtpStepFallback("cache layer rejects chain rollback")
    if procs is not None:
        _trim_token_buffer(gen_batch, K - r)
    state.stats.cache_ops_ms += (time.perf_counter() - t0) * 1000

    for i in range(r):
        state.queue.append((draft_ids[i], draft_lps[i], "draft"))

    # Residual / verify token at the reject point.
    if is_greedy:
        emit_id = verify_ids[r]
        emit_lp = None
    else:
        emit_id, _ = _residual_sample(verify_accept_lps[r], draft_accept_lps[r])
        emit_lp = verify_lp[r].squeeze(0)
    state.queue.append((emit_id, emit_lp, "verify"))

    # Seed next cycle: draft off the reject-position hidden (hidden[r] =
    # backbone hidden after next_main + d0..d{r-1}, the new confirmed prefix).
    emit_tok = mx.array([emit_id], dtype=mx.uint32)
    next_main_tok = emit_tok
    prev_buf = prev_bufs[r] if procs is not None else None
    new_draft, new_draft_lp, new_head_hidden = _step_mtp(
        gen_batch,
        hidden[:, r : r + 1, :],
        next_main_tok,
        prev_buf=prev_buf,
        stats=state.stats,
        want_hidden=True,
    )
    state.next_main = next_main_tok
    state.draft_tok = new_draft
    state.draft_lp = new_draft_lp
    state.draft_head_hidden = new_head_hidden


# ---------------------------------------------------------------------------
# Helpers used by the verify cycle.
# ---------------------------------------------------------------------------


def _step_mtp(
    gen_batch: Any,
    hidden_at_position: Any,
    next_main_tok: Any,
    prev_buf: Any | None,
    stats: _MtpStats | None = None,
    want_hidden: bool = False,
    compose: Any | None = None,
) -> tuple[Any, Any, Any | None]:
    """Run one MTP-head forward + sample.

    Returns ``(draft_tok, draft_lp, draft_hidden)``. ``draft_hidden`` is the
    head's pre-lm_head hidden state (needed to chain a second draft off the
    first in AWSD chain-of-K), or None when ``want_hidden`` is False.

    Side effect: caches the host-side int copy of the new draft on
    ``gen_batch._fusion_mlx_mtp_state.draft_id`` so the next verify cycle's
    accept check is sync-free. When ``want_hidden`` is True the head's
    hidden is evaluated alongside the draft id on the same host sync.
    """
    import time

    import mlx.core as mx

    state = gen_batch._fusion_mlx_mtp_state
    sampler = _resolve_sampler(gen_batch)
    procs = _proc_list(gen_batch)

    t0 = time.perf_counter()
    next_ids = next_main_tok.reshape(1, 1)
    mtp_result = gen_batch.model.mtp_forward(
        hidden_at_position,
        next_ids,
        state.mtp_cache,
        return_hidden=want_hidden,
    )
    if want_hidden:
        mtp_logits, mtp_hidden = mtp_result
    else:
        mtp_logits, mtp_hidden = mtp_result, None
    mtp_logits_2d = mtp_logits[:, -1, :]
    if compose is not None:
        # #1730 GaaD: draft masking uses a FORK of the authoritative
        # matcher — the draft is speculative and must never advance the
        # real grammar state. The fork starts from the state after the
        # bonus token (authoritative accept_token already consumed it),
        # so the forced draft here is exactly the token the target's
        # masked argmax at the next verify position will reproduce.
        _grammar_drain(compose)
        fork = compose.matcher.deep_copy()
        mtp_logits_2d = _grammar_mask_logits(compose, mtp_logits_2d, matcher=fork)
    elif procs is not None and prev_buf is not None:
        prev_with_next = mx.concatenate([prev_buf, _ensure_uint32(next_main_tok)])
        mtp_logits_2d = _apply_processors(procs, prev_with_next, mtp_logits_2d)
    new_lp = _logprobs(mtp_logits_2d)
    new_tok = sampler(new_lp)
    new_accept_lp = _accept_lp_for(sampler, new_lp)

    # Issue #2105 Stage 1a: sample b i.i.d. sibling candidates from the
    # filtered draft law. The quota acceptance rule in the verify cycle
    # needs candidates drawn from exactly the law it prices against, so
    # the sampler callable is bypassed here (gated experimental path).
    n_sib = _sibling_count()
    if n_sib > 1 and compose is None:
        # sib_lp is log-probabilities — already valid logits for
        # categorical. Do NOT log again (log-of-log destroyed the law:
        # negative lps clip to the 1e-12 floor and siblings draw ~uniform).
        sib_lp = new_accept_lp if new_accept_lp is not None else new_lp
        row = sib_lp.squeeze(0)
        sib_toks = mx.random.categorical(mx.broadcast_to(row, (n_sib, row.shape[-1])))
        sib_ids = [int(t) for t in sib_toks.tolist()]
        state.sibling_ids = sib_ids
        new_tok = _ensure_uint32(mx.array(sib_ids[:1], dtype=mx.int32))
    else:
        state.sibling_ids = None
    # ``.tolist()`` forces evaluation; replaces the explicit ``mx.eval`` and
    # piggybacks the host-side int caching on the same sync. When chaining,
    # also eval the hidden so the next head forward sees a materialised
    # input (lazy graphs spanning K head forwards would fuse into one stall).
    draft_id_int = int(new_tok.tolist()[0])
    state.draft_id = draft_id_int
    state.draft_accept_lp = new_accept_lp.squeeze(0)
    if mtp_hidden is not None:
        mx.eval(mtp_hidden)
        draft_hidden_out = mtp_hidden[:, -1:, :]
    else:
        draft_hidden_out = None
    if stats is not None:
        stats.mtp_head_ms += (time.perf_counter() - t0) * 1000
    return _ensure_uint32(new_tok), new_lp.squeeze(0), draft_hidden_out


def _residual_sample(verify_lp_2d: Any, draft_lp_1d: Any) -> tuple[int, Any]:
    """Sample from ``max(p_target - p_draft, 0)`` (Leviathan et al. 2022).

    On degenerate input (residual all zero) falls back to the target
    distribution rather than the verify-position argmax — keeps the sample
    drawn from a proper distribution and stays in-graph (no host sync).
    Mirrors mlx-lm PR 990 commit 6594348.

    Returns ``(token_id_int, verify_lp_1d)``.
    """
    import mlx.core as mx

    p_target = mx.exp(verify_lp_2d.squeeze(0))
    p_draft = mx.exp(draft_lp_1d)
    residual = mx.maximum(p_target - p_draft, 0.0)
    # Keep z in graph; mx.where switches to the target distribution when
    # the residual mass is zero. ``categorical`` treats log(0) = -inf as
    # p=0 so no safety epsilon is needed.
    z = residual.sum(keepdims=True)
    dist = mx.where(z > 0, residual, p_target)
    sample = mx.random.categorical(mx.log(dist).reshape(1, -1))
    return int(sample.item()), verify_lp_2d.squeeze(0)


# ---------------------------------------------------------------------------
# Response builder — mirrors GenerationBatch.next()'s per-sequence epilogue.
# ---------------------------------------------------------------------------


def _emit_response(
    gen_batch: Any,
    token_id: int,
    logprobs_1d: Any,
    stats: _MtpStats | None = None,
) -> list[Any]:
    """Produce a single-element response list, applying the standard
    epilogue (token append + max_tokens / matcher checks) so external
    callers (BatchGenerator, scheduler, response stream) see the same
    contract as the unmodified next().
    """
    Response = type(gen_batch).Response

    finish_reason: str | None = None

    gen_batch.tokens[0].append(token_id)
    gen_batch._num_tokens[0] += 1
    if gen_batch._num_tokens[0] >= gen_batch.max_tokens[0]:
        finish_reason = "length"

    matcher = getattr(gen_batch, "_matchers", None)
    matcher = matcher[0] if matcher else None
    if matcher is not None and matcher.advance(token_id):
        finish_reason = "stop"

    if finish_reason is not None:
        prompt_cache = gen_batch.extract_cache(0)
        all_tokens = gen_batch.tokens[0]
        response = Response(
            uid=gen_batch.uids[0],
            token=token_id,
            logprobs=logprobs_1d,
            finish_reason=finish_reason,
            prompt_cache=prompt_cache,
            all_tokens=all_tokens,
        )
        if stats is not None:
            _log_mtp_stats(gen_batch.uids[0], stats, finish_reason)
        # Drop state *before* filter([]) so the patched_filter epilogue
        # doesn't double-log when the standard finish path already logged.
        if hasattr(gen_batch, "_fusion_mlx_mtp_state"):
            try:
                delattr(gen_batch, "_fusion_mlx_mtp_state")
            except AttributeError:
                pass
        gen_batch.filter([])
        return [response]

    return [
        Response(
            uid=gen_batch.uids[0],
            token=token_id,
            logprobs=logprobs_1d,
            finish_reason=None,
            prompt_cache=None,
            all_tokens=None,
        )
    ]
