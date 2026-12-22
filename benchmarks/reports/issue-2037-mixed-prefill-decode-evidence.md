# Issue #2037 — Mixed prefill/decode batching: measured evidence

Date: 2026-12-21. Model: `mlx-community/Qwen3-8B-4bit` (snapshot `545dc425`). Hardware: Apple Silicon (M-series, unified memory). Harness: `benchmarks/mixed_prefill_decode_bench.py`, isolated server pair on ports 12434/12435, `FUSION_MLX_KV_TQ_DISABLE=1`, alternating arm order, 3 iterations per arm. Full raw artifacts kept locally (uncommitted): `issue-2037-20261221-185045/` (unmitigated) and `issue-2037-20261221-193347-gated/` (final).

## Config

`max_num_batched_tokens=65536`, `prefill_step_size=2048`, decode request 22-token prompt / max_tokens=128, long request ~11.7k-token prompt / 8 output tokens, run concurrently.

## Result 1 — unmitigated merged forward (regression)

| Metric (median) | Mixed | Sequential |
|---|---|---|
| p99 ITL | 4.30 s | 1.96 s |
| max decode stall | 5.61 s | 2.37 s |
| long-prefill TTFT | 12.73 s | 5.87 s |
| aggregate tok/s | 852 | 1525 |

Root cause (structural, not tunable): the merged dense forward computes `(rows × max_len)` positions. Decode rows (1 token each) are right-padded to the chunk length, so merging decode rows into a 2048-token chunk multiplies chunk FLOPs by ~2. Merged − separate = `N_decode × (max_len − 1) × t_tok > 0` for any nontrivial chunk on dense per-row KVCache models. Measured per-chunk `forward_wall` 1.35–2.51 s mixed vs ~0.83 s pure chunk (~2.2×).

## Result 2 — default-on cost gate (final)

Gate (`_MIXED_MERGE_MAX_WASTE_POSITIONS = 256`, `sched_batch.py::_mixed_padding_waste_positions`): decline the merge when `decode_rows × (max_planned_chunk − 1) > 256`; scheduler falls back to the sequential path. With 2048-token chunks the gate declines every merge, restoring parity:

| Metric (median) | Mixed | Sequential |
|---|---|---|
| decode TTFT | 0.844 s | 0.987 s |
| long-prefill TTFT | 5.26 s | 5.63 s |
| p99 ITL | 1.436 s | 1.680 s |
| max decode stall | 2.142 s | 2.222 s |
| aggregate tok/s | 1676 | 1613 |

Zero mixed forwards executed in either arm (mixed arm declines logged; merged-forward counter now `fusion_mlx_sched_mixed_merges_total` after the phase-1 metric-collision ruling — `mixed_steps` is owned by phase-1 interference metrics) — differences above are run-to-run noise on an identical code path.

## Greedy determinism

Cross-arm token-sequence equality is recorded evidence, not a hard gate (`greedy_divergences` in `raw.json`), per `docs/determinism.md`: batch-composition numerics flip greedy argmax at near-ties. Hard failures retained for structural mismatches (finish_reason, errors, incomplete pairs, mixed-step leakage into the sequential control, text mismatch with identical tokens). Observed divergences: 2–3 per 3-iteration run, at a single boundary index.

## Known separate bug

Decode requests can emit tokens beyond `max_tokens` (129/130/133 observed on a 128 cap) with `finish_reason="length"`. Reproduces on base commit `0282c7b` without any #2037 scheduler code executing — tracked in #2058.

## Acceptance criteria status

- `decode_tokens + prefill_tokens <= max_num_batched_tokens` enforced by the existing batched admission path plus mixed-selection guards (unit-tested).
- Decode rows selected for a step cannot be displaced by newly admitted prefills (unit-tested).
- Identical greedy sequences across chunk boundaries / prefix-cache hits / completion / abort / errors / preemption: unit-tested on tiny real models; cross-arm equality on the real model recorded as evidence.
- Metrics: prefill chunk/token/wall-time and decode-delayed-step metrics kept separate from pure-decode metrics; new `fusion_mlx_sched_mixed_declines_total`.
- Benchmark reports TTFT, per-token timestamps, median/p95/p99 ITL, max stall, prompt+output tok/s, effective runtime config (`mixed-effective-config.json`).

## Post-review hardening (same day)

Whole-branch review produced 8 fixes, all RED→GREEN: declines metric renders alongside mixed steps (was `elif`, hidden after first mixed step); an abort race no longer permanently latches fallback; waiting-admitted prefills with unsupported cache types route to the sequential path instead of reaching the merged forward; the padding-waste gate now includes uneven prefill-row padding and fails visibly on invalid config; decline counter counts gate decisions only (not decode-only steps); mixed budget clamp keeps block-boundary alignment so boundary KV-resume checkpoints keep firing; the merged-forward mask override fails visibly on per-layer `window_size`/shape mismatches; and `FUSION_MLX_MIXED_PREFILL_DECODE=0` provides an operator kill switch (documented in `docs/config-reference.md`).

## Merge note: metric collision with phase-1 (#2037 phase 1, c04a0605)

Main landed phase-1 interference metrics while this branch was in review. Both
sides incremented `_prof["mixed_steps"]` with different meanings:

- phase-1: steps whose decode advance shared the step with at least one
  executed prefill chunk (classification, includes sequential interleave).
- this branch: cost-gate-approved merged-forward count.

Ruling: phase-1 owns `mixed_steps` /
`fusion_mlx_sched_mixed_steps_total` (shipped on main). This branch's counter
renamed to `mixed_merges` / `fusion_mlx_sched_mixed_merges_total`. Merged
forwards also roll their chunk/token counts into phase-1's
`prefill_chunks`/`prefill_tokens` totals (wall stays per-path: merged wall in
`mixed_prefill_wall_s`). Bench validation (`_validate_runs`) now keys on
`fusion_mlx_sched_mixed_merges_total`; phase-1's `mixed_steps` intentionally
rises in the sequential control arm too, so it cannot detect merges.

## Post-merge verification (branch merged with origin/main, 2026-12-22)

Dir: `benchmarks/reports/issue-2037-20261222-004137-postmerge/`.
Model/config identical to the gated run above.

- Full suite after merge: 19123 passed / 0 failed.
- Gated bench: validation passed, greedy cross-arm divergences 0.
- Parity (medians over 3 iterations): long TTFT p99 6.30 vs 6.71 s,
  decode ITL p99 1.52 vs 1.68 s, max stall 2.21 vs 2.39 s,
  prompt+output tok/s 1787 vs 1597 (mixed vs sequential).
- Cost gate declined every merge evaluation under this workload shape
  (padding waste 2047 > 256 for full 2048-token chunks), same behavior as
  the gated run above; `fusion_mlx_sched_mixed_merges_total` stays 0 and
  its >0 rendering is covered by unit tests
  (test_mixed_merges_profile_renders_separately).
- Phase-1 counters (`fusion_mlx_sched_prefill_chunks_total`,
  `_prefill_tokens_total`, `_prefill_wall_seconds`,
  `_decode_delayed_wall_seconds`, `_mixed_steps_total`) render live from
  the merged scheduler, including mixed-rolled-up chunk/token counts.
