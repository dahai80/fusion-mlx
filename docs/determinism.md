---
doc_id: fusion-mlx/determinism
product: fusion-mlx
class: core
entry: service
doc_type: reference
title: { zh: "生成确定性与可复现性保证", en: "Generation determinism and reproducibility guarantees" }
audience: engineer
status: draft
version: 1.0
updated: 2026-11-29
owner: @dahai
source_of_truth:
  - docs/determinism.md
---

# Generation determinism and reproducibility guarantees

What `temperature 0` + `seed` does and does not guarantee on this engine.
Motivated by #1777: a 32-task benchmark suite run twice back-to-back at
`temperature: 0, seed: 42` flipped 12/32 outcomes under co-tenant traffic.

## The guarantee

| Scenario | Reproducible? |
|---|---|
| Single concurrent request, same engine build, same loaded model, no co-tenant traffic, spec-decode off | Yes, token-for-token |
| Multiple concurrent requests, even with identical parameters | No |
| Same request set replayed later against a differently-batched engine | No |

This matches every dynamic-batching inference server (vLLM, TensorRT-LLM, SGLang):
bitwise determinism and continuous batching are mutually exclusive.

## Nondeterminism sources

1. **Batch-composition numerics.** Logits for a row depend on the GEMM shapes
   and reduction order of the step it runs in. Which rows share a step depends
   on arrival timing, prefill/decode interleave, and chunked-prefill chunk
   boundaries. Different shapes → different floating-point summation order →
   last-ulp logit differences. At `temperature 0` (greedy argmax) these
   differences only matter at near-ties, but a 32-task suite hits near-ties
   often enough to flip outcomes.
2. **Global RNG seeding is batch-global.** `seed` is honored
   (`sched_batch.py` seeds `mx.random` at prefill insert), but MLX RNG state
   is process-global. A co-tenant's seeded request resets the stream for every
   row sampling in the same step, and the number of draws a row consumes per
   step depends on batch composition. Seeds are therefore only reproducible in
   the single-tenant case above.
3. **KV quantization timing.** TurboQuant KV conversion (and any cache
   roundtrip through quantized storage) changes KV numerics slightly depending
   on when in the request's life it fires (chunked-prefill epilogue vs
   schedule-time conversion).
4. **Speculative decode.** Draft/verify paths accept or reject based on
   batch-context logits; a request that speculated differently in run A vs run
   B can land on a different (both locally-valid) continuation.

## What `seed` still buys you

- Without co-tenant traffic and with a fixed batch of one, `seed` makes
  stochastic sampling (`temperature > 0`) reproducible.
- It stabilizes *which* random stream a run uses, shrinking variance even when
  it cannot eliminate batching-induced logit noise.

## Reproducible benchmark protocol

For paired A/B measurement (bench `ab_gate`, skill-lift, regression gates):

1. Run against a dedicated engine instance (no co-tenant traffic), or use
   `n` repeated runs with per-task flip bands (the fusion-bench #75 protocol).
2. Keep spec-decode flags fixed across arms (`--enable-mtp`,
   `--enable-dflash2`, etc. change the token distribution even at temp 0).
3. Keep TurboQuant KV settings fixed across arms.
4. Treat single-run pass counts at temp 0 as samples from a flip band, not
   ground truth. A 12/32 flip between two runs is within the observed band
   for a 4B model under co-tenant load (#1777).

## Design stance

We do not plan a strict-determinism execution mode (batch-size-1 serialization
of all seeded requests): it would sacrifice the throughput that is the engine's
reason to exist, to fix a problem the benchmark protocol already handles. If a
concrete workload needs per-request reproducible streams under load, file an
issue with the traffic shape — a per-request RNG context (CPU Philox-style
counter-based streams) is the known design, and is sized as a major scheduler
project, not a knob.
