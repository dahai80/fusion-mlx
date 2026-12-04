#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TP roofline: is tensor parallelism a win at all for a given shape+link?

Deterministic arithmetic, no model needed. Decides where TP helps (prefill,
compute-bound) vs hurts (decode, latency-bound) before any code is written.

Model:
  per layer, TP adds ONE all_sum over the residual stream:
      bytes = 2 * hidden * batch * seq * dtype_bytes   (bf16 = 2)
  link time = bytes / effective_bw + n_layers * latency_overhead
  single-mac step time is supplied (measured tok/s) or estimated from
  --m5-tok-s (decode) / FLOPs model for prefill.

v3 (post expert review): Sequence Parallel mode corrected. sum_scatter
after a RowParallel layer moves only (N-1)/N * Size bytes, but the paired
all_gather before the next ColumnParallel layer moves the same amount
again — total per layer is conserved at 1.0x Size, identical to a single
all_sum, plus one extra sync point (RTT). SP therefore saves NO bandwidth;
its only real value is halving Norm/Residual activation memory at long
seq. The --sp flag exists to model that extra sync point, not bandwidth.

The real prefill lever is measured link bandwidth: at 40-60 Gbps dual-cable
TB5 JACCL, plain all_sum reaches 1.5-1.7x TTFT on its own.
"""

from __future__ import annotations

import argparse


def main() -> int:
    p = argparse.ArgumentParser(description="TP roofline / break-even calc")
    p.add_argument("--layers", type=int, default=36)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument(
        "--link-gbps",
        type=float,
        default=10.0,
        help="measured effective bidirectional bw (jaccl microbench), not paper TB5",
    )
    p.add_argument(
        "--rtt-us",
        type=float,
        default=120.0,
        help="per-message latency overhead (us) from all_sum microbench",
    )
    p.add_argument("--seq", type=int, default=1, help="tokens in flight (1=decode)")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument(
        "--sp",
        action="store_true",
        help="sequence parallel: same total bytes as all_sum, +1 RTT/layer",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="prefill chunk size; prints chunked-prefill breakdown (M3 chunk_size pick)",
    )
    p.add_argument(
        "--m5-decode-tok-s",
        type=float,
        default=18.0,
        help="single-Mac decode tok/s for this model (measured)",
    )
    p.add_argument(
        "--prefill-tok-s",
        type=float,
        default=900.0,
        help="single-Mac prefill tok/s for this model (measured)",
    )
    args = p.parse_args()

    dtype_bytes = 2
    bytes_per_layer = 2 * args.hidden * args.batch * args.seq * dtype_bytes
    bw = args.link_gbps * 1e9 / 8  # bytes/s
    # SP conserves bytes (scatter 0.5x + gather 0.5x at tp=2); only the
    # extra synchronization point is added.
    sync_per_layer = args.rtt_us * 1e-6 * (2 if args.sp else 1)
    comm_s = args.layers * (bytes_per_layer / bw + sync_per_layer)
    comm_ms = comm_s * 1e3

    mode = "all_sum+SP" if args.sp else "all_sum"
    if args.seq == 1:
        step_s = 1.0 / max(args.m5_decode_tok_s, 1e-9)
        # TP also splits weights: decode compute scales ~1/tp (memory-bound
        # weight streaming), so best case step time halves.
        tp_best_s = step_s / args.tp
        print(f"[decode m={args.batch}] {mode} {bytes_per_layer/1e3:.1f} KB/layer")
        print(f"  comm/step: {comm_ms:.2f} ms")
        print(
            f"  single step: {step_s*1e3:.2f} ms  best TP step: {tp_best_s*1e3:.2f} ms"
        )
        verdict = "WIN" if tp_best_s + comm_s < step_s else "LOSS"
        net = (1 / (tp_best_s + comm_s)) / args.m5_decode_tok_s
        print(f"  verdict: {verdict}  net speedup vs single: {net:.2f}x")
    else:
        prefill_s = args.seq / max(args.prefill_tok_s, 1e-9)
        tp_best_s = prefill_s / args.tp
        print(
            f"[prefill seq={args.seq} b={args.batch}] {mode} {bytes_per_layer/1e6:.1f} MB/layer"
        )
        print(f"  comm/step: {comm_ms:.1f} ms")
        print(f"  single: {prefill_s*1e3:.0f} ms  best TP: {tp_best_s*1e3:.0f} ms")
        verdict = "WIN" if tp_best_s + comm_s < prefill_s else "LOSS"
        net = prefill_s / (tp_best_s + comm_s)
        print(f"  verdict: {verdict}  net speedup vs single: {net:.2f}x")
        # break-even seq where TP stops winning
        lo, hi = 1, args.seq
        while lo < hi:
            mid = (lo + hi) // 2
            bl = 2 * args.hidden * args.batch * mid * dtype_bytes
            sync = args.rtt_us * 1e-6 * (2 if args.sp else 1)
            c = args.layers * (bl / bw + sync)
            if args.seq / args.prefill_tok_s / args.tp + c < mid / args.prefill_tok_s:
                hi = mid
            else:
                lo = mid + 1
        print(f"  break-even seq (TP wins above): ~{lo}")

    if args.chunk_size and args.seq > 1:
        # Chunked prefill: total comm BYTES are conserved (sum of chunk
        # activations = monolithic), but every chunk step pays one all_sum
        # sync per layer -> n_chunks*layers extra RTTs. Peak activation and
        # per-step wall time shrink by ~n_chunks (OVER_SOFT reserve sizing).
        import math

        s = args.seq
        print(f"[chunked prefill seq={s} b={args.batch}]")
        for c in {1024, 2048, 4096, args.chunk_size}:
            if c <= 0:
                continue
            n_chunks = math.ceil(s / c)
            chunk_bytes = 2 * args.hidden * args.batch * c * dtype_bytes
            comm_total = args.layers * (
                chunk_bytes * n_chunks / bw
                + n_chunks * args.rtt_us * 1e-6 * (2 if args.sp else 1)
            )
            compute_total = s / max(args.prefill_tok_s, 1e-9) / args.tp
            step_wall = compute_total / n_chunks + args.layers * (
                chunk_bytes / bw + args.rtt_us * 1e-6 * (2 if args.sp else 1)
            )
            peak_act = chunk_bytes * args.layers / 1e6
            print(
                f"  chunk={c:5d}: steps={n_chunks:3d} "
                f"comm_total={comm_total*1e3:7.1f} ms "
                f"total={ (compute_total+comm_total)*1e3:7.1f} ms "
                f"step_wall={step_wall*1e3:6.1f} ms "
                f"peak_act/step~{peak_act:6.1f} MB"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
