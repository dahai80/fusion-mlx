# SPDX-License-Identifier: Apache-2.0
"""M3 serve worker: SPMD lockstep TP generation loop (step-level engine).

rank0 (primary) owns the control plane: builds the StepPlan per step and
owns finish decisions. Every rank (rank0 included) executes the SAME plan
through run_tp_step — the vocab-parallel sampling collectives require
lockstep participation, so there is no rank0-only sampling pass.

Step-t decode inputs come from the GPU slot token table written by the
previous step's record_sampled (plan §六: no step-t tokens in the t+1
plan — causal deadlock). Prefill chunk tokens come from the admission
record riding the plan (prompt tokens exist at admission time).

This is the step-level engine; wiring it behind the continuous-batching
scheduler is the next increment. scripts/tp_serve_smoke.py drives it
standalone under mlx.launch.
"""

from __future__ import annotations

import logging

import mlx.core as mx

from .driver import TPDriver
from .loader import shard_qwen3
from .qwen3_forward import Qwen3TPShard, TPKeyValueCache
from .step_loop import run_tp_step
from .step_plan import BatchEntry, StepPlan

logger = logging.getLogger(__name__)


def _reduce_for(group):
    if group is None:
        return lambda o: o
    return lambda o: mx.distributed.all_sum(o, group=group)


class TPServeWorker:
    # One rank's serving state: local shard, per-slot KV caches, driver
    # (slot token table + penalties + releases).
    def __init__(
        self,
        model_dir,
        tp_rank,
        tp_size,
        group,
        max_slots=64,
        eos_token_id=-1,
    ):
        cfg, params = shard_qwen3(model_dir, tp_rank, tp_size)
        self.cfg = cfg
        self.shard = Qwen3TPShard(cfg, params, tp_rank, tp_size)
        self.group = group
        per = cfg.vocab // tp_size
        self.driver = TPDriver(
            tp_rank=tp_rank,
            tp_size=tp_size,
            group=group,
            max_slots=max_slots,
            vocab_start=tp_rank * per,
            vocab_end=((tp_rank + 1) * per if tp_rank < tp_size - 1 else cfg.vocab),
            eos_token_id=eos_token_id,
            vocab_starts=tuple(r * per for r in range(tp_size)),
        )
        self.caches = {}  # slot_id -> TPKeyValueCache
        self.prompts = {}  # slot_id -> list[int] prompt tokens
        self.fed = {}  # slot_id -> tokens fed so far (== cache.offset)

    def apply_admissions(self, plan):
        # Called on EVERY rank with the (broadcast) plan carrying the
        # admission records exactly once.
        self.driver.admit(plan)
        for adm in plan.admitted:
            if adm.slot_id in self.caches:
                raise ValueError(f"slot {adm.slot_id} admitted twice")
            self.caches[adm.slot_id] = TPKeyValueCache(self.cfg.layers)
            self.prompts[adm.slot_id] = list(adm.tokens)
            self.fed[adm.slot_id] = 0
        logger.info(
            "tp worker admitted slots %s (rank %d/%d)",
            [a.slot_id for a in plan.admitted],
            self.driver.tp_rank,
            self.driver.tp_size,
        )

    def build_step_plan(
        self, step_id, rng_seed, prefill_chunks, decode_slots, finished_slots=()
    ):
        # Control-plane helper (rank0). prefill_chunks: [(slot, chunk_len)];
        # decode_slots: [slot]. token_id stays 0 — decode inputs resolve
        # GPU-side from the slot token table.
        batch = []
        for slot, chunk_len in prefill_chunks:
            batch.append(
                BatchEntry(
                    slot_id=slot,
                    token_id=0,
                    seq_offset=self.fed[slot],
                    chunk_len=chunk_len,
                )
            )
        for slot in decode_slots:
            batch.append(
                BatchEntry(
                    slot_id=slot,
                    token_id=0,
                    seq_offset=self.fed[slot],
                    chunk_len=1,
                )
            )
        return StepPlan(
            step_id=step_id,
            rng_seed=rng_seed,
            is_prefill=bool(prefill_chunks) and not decode_slots,
            admitted=(),
            batch=tuple(batch),
            finished_slots=tuple(finished_slots),
            batch_slots=tuple(e.slot_id for e in batch),
            sample_indices=tuple(range(len(batch))),
        )

    def forward(self, plan):
        # run_tp_step contract: local logit shard [batch, vocab_local].
        # One row per BatchEntry; rows stacked in batch order.
        reduce = _reduce_for(self.group)
        rows = []
        for e in plan.batch:
            cache = self.caches[e.slot_id]
            if int(cache.offset) != e.seq_offset:
                raise ValueError(
                    f"slot {e.slot_id} cache offset {cache.offset} != "
                    f"plan seq_offset {e.seq_offset}"
                )
            if e.chunk_len > 1:
                toks = self.prompts[e.slot_id][
                    e.seq_offset : e.seq_offset + e.chunk_len
                ]
                if len(toks) != e.chunk_len:
                    raise ValueError(
                        f"slot {e.slot_id} prompt exhausted at {e.seq_offset}"
                    )
                ids = mx.array([toks], mx.int32)
            else:
                # Decode: last sampled token from the GPU slot table.
                ids = self.driver.table.gather([e.slot_id]).reshape(1, 1)
            hidden = self.shard.forward_hidden(
                ids, reduce, start_pos=e.seq_offset, cache=cache
            )
            rows.append(self.shard.logits(hidden)[0, -1, :])
        return mx.stack(rows, axis=0)

    def run_step(self, plan):
        result = run_tp_step(self.driver, plan, self.forward)
        for e in plan.batch:
            self.fed[e.slot_id] += e.chunk_len
        return result

    def release(self, slots):
        for s in slots:
            self.caches.pop(s, None)
            self.prompts.pop(s, None)
            self.fed.pop(s, None)
            self.driver.table.clear_slots([s])
