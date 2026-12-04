# SPDX-License-Identifier: Apache-2.0
"""Local-first sampling pre-processing (review v4 #3).

Penalties and temperature are applied per rank on the LOCAL logit shard
BEFORE the two-step softmax reductions: history token counts are plain
CPU state (identical on every rank, derived from the same StepPlan), so
filtering counts into [vocab_start, vocab_end) is zero-communication.

Per-request PRNG keys derive from (rng_seed, step_id, slot_id) — never
batch indices (insertion/reordering cannot cross-wire streams).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MASK64 = (1 << 64) - 1


def slot_rng_key(rng_seed: int, step_id: int, slot_id: int) -> int:
    # SplitMix64-style finalizer over mixed inputs: deterministic on every
    # rank (pure integer math, no library RNG), well-distributed key.
    h = (
        (rng_seed & _MASK64)
        ^ ((step_id * 0x9E3779B97F4A7C15) & _MASK64)
        ^ ((slot_id * 0xC2B2AE3D27D4EB4F) & _MASK64)
    )
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & _MASK64
    h ^= h >> 31
    return h


def apply_local_penalties(logits_shard, token_counts, sampling, temperature):
    # logits_shard: [batch, vocab_local]; token_counts: {token_id: count}
    # (global token ids); sampling: StepPlan SamplingParams; temperature
    # already validated > 0 (T=0 requests take the greedy path instead).
    import mlx.core as mx

    from .step_plan import SamplingParams

    if temperature <= 0:
        raise ValueError(f"temperature must be > 0 on sampled path, got {temperature}")
    out = logits_shard
    if sampling is None:
        return out / mx.maximum(temperature, 1e-6)
    s: SamplingParams = sampling
    vocab_local = out.shape[-1]
    # Nothing to do for the no-op defaults — skip array construction.
    if (
        s.repetition_penalty == 1.0
        and s.frequency_penalty == 0.0
        and s.presence_penalty == 0.0
    ) or not token_counts:
        return out / mx.maximum(temperature, 1e-6)
    idx = []
    rep_counts = []
    freq_off = []
    for tok, cnt in token_counts.items():
        # Local shard range check happens HERE on CPU: a history token
        # owned by another rank contributes nothing on this shard (zero
        # comm), but repetition penalty applies to any in-range token.
        if 0 <= tok < vocab_local:
            idx.append(tok)
            rep_counts.append(cnt)
            freq_off.append(-s.frequency_penalty * cnt - s.presence_penalty)
    if not idx:
        return out
    pos = mx.array(idx, mx.int32)
    counts_a = mx.array(rep_counts, mx.float32)
    off_a = (
        mx.array(freq_off, mx.float32)
        if s.frequency_penalty or s.presence_penalty
        else None
    )
    gathered = out[..., pos]
    if s.repetition_penalty != 1.0:
        rp = s.repetition_penalty
        gathered = mx.where(gathered > 0, gathered / rp, gathered * rp)
    if off_a is not None:
        gathered = gathered + off_a
    out[..., pos] = gathered
    # Temperature LAST: penalties act on raw logits (HF semantics); a
    # presence offset scaled by 1/T would silently change its weight.
    return out / mx.maximum(temperature, 1e-6)
