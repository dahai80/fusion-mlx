# SPDX-License-Identifier: Apache-2.0
"""#1879: profile BatchedEngine single-stream decode overhead.

In-proc, same methodology as the issue: 3 warmup rounds, then timed
decode-span rounds, then a cProfile round. Prints per-round tok/s and the
top cumulative/pert call hotspots so the ~6 ms/token scheduler-layer cost
can be attributed (async hop, sampler, collector, bookkeeping).

Usage:
    python scripts/profile_decode_1879.py --model ~/.fusion-mlx/models/Qwen3-0.6B-4bit-fused
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import pstats
import time

PROMPT = "Write a detailed essay about the ocean, its ecosystems, and why they matter."


def ms_per_tok(out, elapsed: float) -> float:
    ttft = getattr(out, "time_to_first_token", None) or 0.0
    span = elapsed - ttft if 0 < ttft < elapsed else elapsed
    n = max(out.completion_tokens - 1, 1)
    return span / n * 1000.0


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", default="/Users/dahai/.fusion-mlx/models/Qwen3-0.6B-4bit-fused"
    )
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    from fusion_mlx.engines.batched import BatchedEngine

    eng = BatchedEngine(args.model, stream_interval=1)
    await eng.start()
    print(f"model loaded: {args.model}")

    for _ in range(args.warmup):
        await eng.generate(
            prompt=PROMPT, max_tokens=args.max_tokens, temperature=0.0
        )

    rates = []
    for r in range(args.rounds):
        t0 = time.perf_counter()
        out = await eng.generate(
            prompt=PROMPT, max_tokens=args.max_tokens, temperature=0.0
        )
        elapsed = time.perf_counter() - t0
        mpt = ms_per_tok(out, elapsed)
        rates.append(mpt)
        print(
            f"round {r + 1}: {out.completion_tokens} tok, "
            f"{mpt:.2f} ms/token, ttft={out.time_to_first_token:.4f}s"
        )
    print(f"MEDIAN ms/token: {sorted(rates)[len(rates) // 2]:.2f}")

    pr = cProfile.Profile()
    pr.enable()
    await eng.generate(prompt=PROMPT, max_tokens=args.max_tokens, temperature=0.0)
    pr.disable()

    for sort in ("cumulative", "tottime"):
        buf = io.StringIO()
        st = pstats.Stats(pr, stream=buf)
        st.sort_stats(sort).print_stats(28)
        print(f"\n===== cProfile top ({sort}) =====")
        print(buf.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
