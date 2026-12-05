# SPDX-License-Identifier: Apache-2.0
"""Per-rank TP step driver: the M2 orchestration state machine.

Owns the cross-step state contracts from plan v4 §六 and wires the M1
primitives into a per-step sequence that never touches the CPU with a
GPU-produced value on the hot path:

- StepPlan execution order: alloc/swap-in -> batch forward (caller's
  model callable) -> optional vocab_parallel sampling (only for
  sample_indices; empty skips lm_head entirely for chunked-prefill
  middle chunks) -> SlotTokenTable write by slot_id.
- EOS 1-step-lag optimistic scheduling: a slot put in finished_slots at
  step t is released (slot table cleared, penalty history dropped, KV
  committed) at step t+2 — step t+1's optimistic garbage token is
  discarded, never indexed into prefix cache nor flushed to SSD.
- Per-request sampling params live on from the admission record; PRNG
  keys derive from (rng_seed, step_id, slot_id).
- Watchdog heartbeat after every completed step submission.

The model callable boundary keeps this testable without real weights:
the caller supplies forward(x, plan) -> logits_shard / hidden states.
"""

from __future__ import annotations

import logging
from collections import Counter

from .async_control import SlotTokenTable
from .penalties import apply_local_penalties, slot_rng_key
from .step_plan import SamplingParams, StepPlan

logger = logging.getLogger(__name__)

_EOS_RELEASE_LAG = 2


class TPDriver:
    def __init__(
        self,
        tp_rank: int,
        tp_size: int,
        group,
        max_slots: int,
        vocab_start: int,
        vocab_end: int,
        eos_token_id: int,
        watchdog=None,
        vocab_starts: tuple[int, ...] | None = None,
    ):
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.group = group
        # Per-rank vocab_start table for greedy local->global argmax
        # resolution (step_loop._reduce_greedy_pairs). Required for tp>1.
        self.vocab_starts = vocab_starts
        self.table = SlotTokenTable(max_slots)
        self.vocab_start = vocab_start
        self.vocab_end = vocab_end
        self.eos_token_id = eos_token_id
        self.watchdog = watchdog
        # slot -> SamplingParams (set once at admission)
        self._sampling: dict[int, SamplingParams] = {}
        # slot -> {token_id: count} for local penalties
        self._token_counts: dict[int, Counter] = {}
        # slot -> step_id at which it appeared in finished_slots
        self._pending_release: dict[int, int] = {}
        self._last_step_id = -1

    def admit(self, plan: StepPlan):
        # Admission records ride the plan exactly once; sampling params
        # and prompt token counts register here.
        for adm in plan.admitted:
            if adm.slot_id in self._sampling:
                raise ValueError(f"slot {adm.slot_id} admitted twice")
            self._sampling[adm.slot_id] = adm.sampling
            self._token_counts[adm.slot_id] = Counter(adm.tokens)

    def optimistic_releases(self, plan: StepPlan) -> tuple[int, ...]:
        # EOS 1-step lag: finished at t -> released at t+2. Returns slots
        # being released NOW (caller: clear KV slot, drop t+1 garbage
        # token — never commit it to prefix cache or SSD flush).
        for slot in plan.finished_slots:
            if slot in self._pending_release:
                raise ValueError(f"slot {slot} finished twice")
            self._pending_release[slot] = plan.step_id
        due = [
            s
            for s, t in self._pending_release.items()
            if plan.step_id >= t + _EOS_RELEASE_LAG
        ]
        for s in due:
            del self._pending_release[s]
            self._sampling.pop(s, None)
            self._token_counts.pop(s, None)
            self.table.clear_slots([s])
        if due:
            logger.info(
                "tp rank %d: released slots %s at step %d (1-step-lag)",
                self.tp_rank,
                due,
                plan.step_id,
            )
        return tuple(due)

    def token_counts_in_local_range(self, slot_id: int) -> dict[int, int]:
        # Returns LOCAL shard indices (apply_local_penalties indexes the
        # local logits row directly). History keys are GLOBAL token ids;
        # the shrink to this rank's range and the shift to local coords
        # MUST happen together — returning global keys would make rank0
        # penalize the right positions only by luck (start == 0) and
        # every other rank apply zero penalties.
        counts = self._token_counts.get(slot_id)
        if not counts:
            return {}
        return {
            t - self.vocab_start: c
            for t, c in counts.items()
            if self.vocab_start <= t < self.vocab_end
        }

    def record_sampled(self, plan: StepPlan, sampled_tokens) -> None:
        # sampled_tokens: sequence aligned with plan.sample_indices (CPU
        # ints from the async read-back, or GPU arrays — table write
        # accepts both). Updates table + penalty histories.
        positions = plan.sample_indices
        if len(sampled_tokens) != len(positions):
            raise ValueError(
                f"sampled {len(sampled_tokens)} != sample_indices {len(positions)}"
            )
        slots = [plan.batch[i].slot_id for i in positions]
        self.table.write(slots, sampled_tokens)
        toks = (
            sampled_tokens.tolist()
            if hasattr(sampled_tokens, "tolist")
            else list(sampled_tokens)
        )
        for slot, tok in zip(slots, toks):
            counts = self._token_counts.get(slot)
            if counts is not None:
                counts[tok] += 1

    def sampling_params_for(self, plan: StepPlan, position: int) -> SamplingParams:
        slot = plan.batch[position].slot_id
        s = self._sampling.get(slot)
        if s is None:
            raise ValueError(f"slot {slot} has no admission record")
        return s

    def prng_key(self, plan: StepPlan, position: int) -> int:
        slot = plan.batch[position].slot_id
        return slot_rng_key(plan.rng_seed, plan.step_id, slot)

    def penalties_for(
        self, plan: StepPlan, position: int, logits_shard, use_sampling: bool
    ):
        # Apply local penalties + temperature for one batch position's
        # logits row. T=0 requests never reach this (greedy path); the
        # guard raises if misrouted.
        s = self.sampling_params_for(plan, position)
        if not use_sampling or s.temperature <= 0:
            # Greedy path: raw logits, no temperature scaling needed
            # (argmax is scale-invariant), but penalties still apply
            # (rep/freq/presence shift argmax even at T=0).
            slot = plan.batch[position].slot_id
            return apply_local_penalties(
                logits_shard, self.token_counts_in_local_range(slot), s, temperature=1.0
            )
        slot = plan.batch[position].slot_id
        return apply_local_penalties(
            logits_shard,
            self.token_counts_in_local_range(slot),
            s,
            temperature=s.temperature,
        )

    def heartbeat(self):
        if self.watchdog is not None:
            self.watchdog.heartbeat()
