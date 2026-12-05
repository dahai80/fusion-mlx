# SPDX-License-Identifier: Apache-2.0
"""TP serve smoke: SPMD lockstep greedy generation through TPServeWorker.

Single-host 2-rank:
  mlx.launch -n 2 --backend ring -- python scripts/tp_serve_smoke.py \
      --model ~/.fusion-mlx/models/Qwen3-0.6B-4bit-fused --steps 16
tp1 reference (same process count = 1):
  python scripts/tp_serve_smoke.py --model <dir> --steps 16

rank0 prints one JSON line per step and a final summary; the tp1 vs tp2
greedy comparison is done by running both and diffing the summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logger = logging.getLogger("tp_serve_smoke")

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Machine learning is a field of",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--max-prompt", type=int, default=16)
    ap.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="prompt text (repeatable; defaults built in)",
    )
    args = ap.parse_args()

    import mlx.core as mx
    from transformers import AutoTokenizer

    from fusion_mlx.tp.serve_worker import TPServeWorker

    world = mx.distributed.init()
    rank, size = world.rank(), world.size()
    logger.info("rank %d/%d", rank, size)

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = args.prompt or DEFAULT_PROMPTS
    prompt_ids = [tok.encode(p)[: args.max_prompt] for p in prompts]
    eos = tok.eos_token_id if tok.eos_token_id is not None else -1

    worker = TPServeWorker(
        args.model,
        rank,
        size,
        world,
        max_slots=max(8, 2 * len(prompts)),
        eos_token_id=eos,
    )

    rng_seed = 20261206
    step_id = 0
    # Admission plan rides step 0's prefill plan.
    from fusion_mlx.tp.step_plan import Admission, SamplingParams, StepPlan
    from fusion_mlx.tp.topology import TPContext
    from fusion_mlx.tp.transport import broadcast_step_plan

    ctx = TPContext(rank, size, world)
    adm_plan = StepPlan(
        step_id=step_id,
        rng_seed=rng_seed,
        is_prefill=True,
        admitted=tuple(
            Admission(
                slot_id=i, tokens=tuple(t), sampling=SamplingParams(temperature=0.0)
            )
            for i, t in enumerate(prompt_ids)
        ),
    )
    adm_plan = broadcast_step_plan(adm_plan, ctx)
    worker.apply_admissions(adm_plan)

    prefill_remaining = {i: len(t) for i, t in enumerate(prompt_ids)}
    live = sorted(prefill_remaining)
    finished = []
    outputs = {i: [] for i in live}
    chunk = 8  # prefill chunk length

    while step_id < args.steps + 2 * len(prompt_ids) * (chunk // 2):
        prefill_chunks = []
        decode_slots = []
        for s in live:
            if s in finished:
                continue
            rem = prefill_remaining.get(s, 0)
            if rem > 0:
                c = min(chunk, rem)
                prefill_chunks.append((s, c))
                prefill_remaining[s] = rem - c
            else:
                decode_slots.append(s)
        if not prefill_chunks and not decode_slots:
            break
        plan = worker.build_step_plan(
            step_id + 1,
            rng_seed,
            prefill_chunks,
            decode_slots,
            finished_slots=tuple(finished),
        )
        plan = broadcast_step_plan(plan, ctx)
        result = worker.run_step(plan)
        if rank == 0 and result.slots:
            toks = [
                int(t.item()) if hasattr(t, "item") else int(t) for t in result.tokens
            ]
            margins = [
                float(m.item()) if m is not None and hasattr(m, "item") else m
                for m in getattr(worker.driver, "last_greedy_margins", [])
            ]
            for slot, t in zip(result.slots, toks):
                outputs[slot].append(t)
                if eos >= 0 and t == eos:
                    finished.append(slot)
            logger.info(
                "step %d: %s",
                step_id,
                json.dumps(
                    {"slots": list(result.slots), "tokens": toks, "margins": margins}
                ),
            )
        step_id += 1

    worker.release([s for s in live])

    if rank == 0:
        summary = {
            s: tok.decode(outputs[s], skip_special_tokens=True) for s in sorted(outputs)
        }
        print("TP_SERVE_SMOKE_RESULT " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
