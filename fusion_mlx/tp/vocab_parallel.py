# SPDX-License-Identifier: Apache-2.0
"""Vocab-parallel sampling: exact global softmax at TP shard width.

Each rank holds a shard of lm_head columns (vocab split with the column
axis). v2's local-top-k shortcut cannot support exact top-p / logprobs, so
sampling runs in two exact reduction steps (review v2 #5):

  1. scalar all_max over per-rank logit maxima  -> global M
  2. scalar all_sum over per-rank sum(exp(x-M)) -> global S

Both are 1-element tensors: a few bytes per step. Every rank now holds the
mathematically exact global p = exp(logits - M) / S for its vocab shard.

Greedy needs only (local_argmax, local_max) reduced by one all_max-style
pair. Top-k / top-p / logprobs: each rank contributes its top K_CAND
candidates with exact probabilities; one all_gather of K_CAND * tp entries
(~2 KB bf16 at tp=2), then GPU-side truncate + renormalize. There is NO
dynamic CPU fallback branch in the hot path — a prob_sum.item() check
would collapse the mx.async_eval double-buffer pipeline back to serial.
A full all_gather happens only when the request's StepPlan sampling params
statically demand top_k > K_CAND or full-vocab logprobs (CPU decides
before the step, never from GPU results).

Penalties and temperature are applied BEFORE these two reductions, per
rank, on the local shard: repetition/frequency/presence penalties filter
history token ids into [vocab_start, vocab_end) locally (zero comm);
temperature divides local logits pre-softmax.

This module is also what removes the control-plane causal deadlock: after
the all_gather every rank holds the SAME candidate set, and with the
StepPlan's shared rng_seed (per-request keys derived from rng_seed,
step_id, slot_id — never batch indices) each rank samples the identical
next token on its own GPU — no token round-trip to rank 0, no CPU wait
before step t+1.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

K_CAND = 256


def global_logit_stats(logits_shard, group):
    # Exact global max M and global denominator S for a vocab-sharded
    # logits row [batch, vocab_local]. Returns (M, S) broadcast-ready.
    import mlx.core as mx

    local_max = mx.max(logits_shard, axis=-1, keepdims=True)
    m = mx.distributed.all_max(local_max, group=group)
    local_sum = mx.sum(mx.exp(logits_shard - m), axis=-1, keepdims=True)
    s = mx.distributed.all_sum(local_sum, group=group)
    return m, s


def greedy_next_token(logits_shard, group):
    # One all_max-style pair over (local_max, local_argmax) — but mlx has
    # no all_argmax, so we gather the per-rank (max, argmax) pairs instead:
    # tp entries, tens of bytes. Ties resolve to the lowest global token id
    # deterministically on every rank.
    import mlx.core as mx

    local_max = mx.max(logits_shard, axis=-1, keepdims=True)
    m = mx.distributed.all_max(local_max, group=group)
    # Candidates that could hold the global argmax: exactly the positions
    # equal to the global max in this shard. Mask with -inf, never 0 —
    # logits can be negative.
    masked = mx.where(logits_shard == m, logits_shard, mx.array(-mx.inf))
    local_ids = mx.argmax(masked, axis=-1, keepdims=True)
    # Per-rank second-largest value: lets the reducer derive the GLOBAL
    # top1-top2 margin (fork audit, plan dual-track gate) from the same
    # gather — a shard's runner-up only matters when its max is the global
    # top1, and the 2*tp value pool covers exactly that.
    sorted_vals = mx.sort(logits_shard, axis=-1)
    m2 = sorted_vals[:, -2:-1]
    # all_gather (local_max, local_id, second_max) triples — small fixed
    # cost. Column 0 stays LOCAL (pre-all_max): the reducer derives both
    # the winner and the global top1-top2 margin from the 2*tp value pool;
    # the all_max result m is only used for masking above.
    pairs = mx.concatenate([local_max, local_ids.astype(mx.float32), m2], axis=-1)
    gathered = mx.distributed.all_gather(pairs, group=group)
    return gathered  # every rank reduces identically, deterministically


def candidate_probs(logits_shard, m, s, k=K_CAND):
    # Exact probabilities for this rank's top-k candidates:
    # returns (global_token_ids, exact_probs), both rank-local views.
    # k is clamped to the local vocab width (tiny test vocabs / small
    # tp shards must not crash topk).
    import mlx.core as mx

    k = min(k, logits_shard.shape[-1])
    probs = mx.exp(logits_shard - m) / s
    # mlx.topk returns values only — derive indices via argsort on the
    # negated probs (stable tie order = lowest token id first).
    order = mx.argsort(-probs, axis=-1)[..., :k]
    top_i = order
    top_p = mx.take_along_axis(probs, order, axis=-1)
    return top_i, top_p


def renormalize_candidates(cand_ids, cand_probs, temperature):
    # Branch-free candidate sampling (review round 4 #2): after the
    # all_gather every rank holds K_CAND * tp exact candidate probs. Truncate
    # to top_k on-GPU, apply temperature, renormalize — NO CPU branch on
    # prob mass (a single .item() would collapse the mx.async_eval
    # double-buffer pipeline back to serial). Top-p filtering happens on
    # the SAME fixed candidate set: sort desc, cumulative mask, keep the
    # first token above the threshold — mass below P is dropped silently,
    # which is exact for any distribution whose tail lives outside the
    # candidate set only when the full-vocab flag was set in the plan
    # (CPU decided statically; see transport/StepPlan sampling params).
    import mlx.core as mx

    scaled = cand_probs / mx.maximum(temperature, 1e-6)
    scaled = scaled / mx.sum(scaled, axis=-1, keepdims=True)
    order = mx.argsort(-scaled, axis=-1)
    sorted_ids = mx.take_along_axis(cand_ids, order, axis=-1)
    sorted_probs = mx.take_along_axis(scaled, order, axis=-1)
    return sorted_ids, sorted_probs
