# SPDX-License-Identifier: Apache-2.0
"""Per-step TP execution glue: plan -> forward -> sample -> record -> release.

M2 §六 wiring between the scheduler batch and the TP primitives:

- forward callable returns the LOCAL vocab-parallel logit shard for the
  full batch ([batch, vocab_local]); sampling rows are selected by
  plan.sample_indices (empty => skip lm_head path entirely).
- tp == 1 short-circuit (group is None): penalties + plain local
  argmax/softmax sampling, zero collective calls.
- tp > 1: greedy resolves via all_gather of per-rank (max, argmax)
  pairs; T>0 resolves via exact top-K candidate all_gather +
  renormalize + seeded categorical (per-request PRNG key).
- Everything stays on GPU: sampled tokens go straight into the
  SlotTokenTable; no .item()/mx.eval() on the hot path.
- EOS 1-step-lag releases and watchdog heartbeat handled per step.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class StepResult:
    # Aligned with plan.sample_indices (slot_id order via plan.batch);
    # tokens is a GPU array (or list on the CPU-sync fallback path).
    step_id: int
    slots: tuple[int, ...]
    tokens: object
    released: tuple[int, ...]


def _sample_row(driver, plan, position, row_logits, group):
    # One batch position's full sampling path on its local logit shard
    # row ([1, vocab_local]). Returns the sampled token id (GPU scalar
    # array, or int on the tp1 greedy path).
    import mlx.core as mx

    s = driver.sampling_params_for(plan, position)
    greedy = s.temperature <= 0
    row = driver.penalties_for(plan, position, row_logits, use_sampling=not greedy)
    if greedy:
        if group is None:
            return int(mx.argmax(row, axis=-1).item())
        pairs = _greedy_next_token_rows(row, group)
        token, margin = _reduce_greedy_pairs(pairs, driver)
        # Fork-audit readout: smoke/diagnostics read these after the step
        # (GPU scalars; syncing them is the caller's choice, never the
        # hot path's).
        if not hasattr(driver, "last_greedy_margins"):
            driver.last_greedy_margins = []
        driver.last_greedy_margins.append(margin)
        return token
    from .vocab_parallel import (
        candidate_probs,
        global_logit_stats,
        renormalize_candidates,
    )

    m, ss = global_logit_stats(row, group)
    cand_ids, cand_probs = candidate_probs(row, m, ss)
    if group is not None:
        ids_g = mx.distributed.all_gather(cand_ids, group=group)
        probs_g = mx.distributed.all_gather(cand_probs, group=group)
        cand_ids = mx.concatenate([ids_g[i] for i in range(driver.tp_size)], axis=-1)
        cand_probs = mx.concatenate(
            [probs_g[i] for i in range(driver.tp_size)], axis=-1
        )
    sorted_ids, sorted_probs = renormalize_candidates(
        cand_ids, cand_probs, s.temperature
    )
    # categorical over the renormalized candidate set with the seeded
    # per-request key: same probs + same key on every rank => same token.
    key = mx.random.key(driver.prng_key(plan, position))
    idx = mx.random.categorical(mx.log(mx.maximum(sorted_probs, 1e-12)), key=key)
    return sorted_ids[0, idx]


def _greedy_next_token_rows(row_logits, group):
    # wrapper around vocab_parallel.greedy_next_token for one row
    from .vocab_parallel import greedy_next_token

    return greedy_next_token(row_logits, group)


def _reduce_greedy_pairs(pairs, driver):
    # pairs: [tp, 2 or 3] gathered (max, local_argmax[, second_max]) per
    # rank. Deterministic global argmax, GPU-only (no .item() — async
    # pipeline rule): first rank whose max equals the global max wins
    # (ties within a rank resolve to lowest token id via argmax over the
    # masked shard; cross-rank ties resolve to the lowest rank == lowest
    # global token id because vocab ranges are disjoint ascending). The
    # gathered argmax is a LOCAL vocab index — add the winning rank's
    # vocab_start to get the global token id. With the third column
    # present, also derives the global top1-top2 margin (fork audit).
    # Returns (token, margin) — margin is a GPU scalar or None.
    import mlx.core as mx

    row = pairs[0] if pairs.ndim == 3 and pairs.shape[-1] == 2 else pairs
    best_rank = mx.argmax(row[:, 0])
    starts = getattr(driver, "vocab_starts", None)
    if starts is None:
        raise RuntimeError("TPDriver.vocab_starts required for tp>1 greedy sampling")
    starts_arr = mx.array(list(starts), mx.int32)
    local_id = row[best_rank, 1].astype(mx.int32)
    token = starts_arr[best_rank] + local_id
    margin = None
    if row.shape[1] > 2:
        pool = mx.concatenate([row[:, 0], row[:, 2]], axis=0)
        top = mx.sort(pool)[::-1]
        margin = top[0] - top[1]
    return token, margin


def run_tp_step(driver, plan, forward):
    # One full TP step. forward(plan) -> local logit shard [batch, vocab_local].
    group = driver.group
    if not plan.batch:
        # Empty step: release bookkeeping + heartbeat only, no forward.
        released = driver.optimistic_releases(plan)
        driver.heartbeat()
        return StepResult(step_id=plan.step_id, slots=(), tokens=[], released=released)
    logits = forward(plan)
    if logits.shape[0] != len(plan.batch):
        raise ValueError(
            f"forward returned {logits.shape[0]} rows for batch {len(plan.batch)}"
        )
    driver.last_greedy_margins = []
    released = driver.optimistic_releases(plan)
    if plan.sample_indices:
        tokens = []
        for i in plan.sample_indices:
            tokens.append(_sample_row(driver, plan, i, logits[i : i + 1], group))
        if group is None:
            # tp1 short-circuit: CPU ints are fine (no cross-rank sync to
            # stall; the distributed async pipeline does not exist here).
            tokens = [
                int(t) if not hasattr(t, "item") else int(t.item()) for t in tokens
            ]
        else:
            import mlx.core as mx

            tokens = [
                t if isinstance(t, mx.array) else mx.array(int(t)) for t in tokens
            ]
            tokens = mx.stack([mx.reshape(t, ()) for t in tokens], axis=0)
        driver.record_sampled(plan, tokens)
        slots = tuple(plan.batch[i].slot_id for i in plan.sample_indices)
    else:
        tokens = []
        slots = ()
    driver.heartbeat()
    result = StepResult(
        step_id=plan.step_id,
        slots=slots,
        tokens=tokens,
        released=released,
    )
    logger.debug(
        "tp step %d: sampled %d rows, released %s",
        plan.step_id,
        len(slots),
        released,
    )
    return result
