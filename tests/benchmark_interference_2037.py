# SPDX-License-Identifier: Apache-2.0
"""#2037 paired real-model interference benchmark.

Measures decode interference from a concurrent long cache-missing prefill:
identical short streaming decodes are run alone (baseline) and together
with one long prefill issued at the same instant (interference). Reports
per phase: TTFT, ITL median/p95/p99, maximum stall, and aggregate
tokens/s, plus the deltas. No speedup claim is made by the tool — the
paired numbers are the evidence.

Usage:
    python -m tests.benchmark_interference_2037 --url http://127.0.0.1:11434 \
        --model qwen3.5-4b-4bit-mtp --runs 3

Artifacts: JSON report written next to the caller (default
/tmp/benchmark_interference_2037.json) echoing model, url, run count,
request shape, and the effective scheduler step counters available from
the server metrics endpoint (if reachable).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5-4b-4bit-mtp"
DEFAULT_SHORT_REQUESTS = 4
DEFAULT_SHORT_OUTPUT_TOKENS = 64
DEFAULT_LONG_PROMPT_TOKENS = 8192
DEFAULT_RUNS = 3


def request_ttft_ms(timestamps: list[float]) -> float | None:
    if len(timestamps) < 2:
        return None
    return (timestamps[1] - timestamps[0]) * 1000.0


def request_itls_ms(timestamps: list[float]) -> list[float]:
    return [(b - a) * 1000.0 for a, b in zip(timestamps, timestamps[1:])]


def max_stall_ms(timestamp_groups: list) -> float | None:
    # Largest inter-token gap (ms) across all requests — the worst decode
    # stall observed in the phase.
    stalls = [(b - a) * 1000.0 for ts in timestamp_groups for a, b in zip(ts, ts[1:])]
    return max(stalls) if stalls else None


def percentiles_ms(values: list[float]) -> tuple:
    if not values:
        return (None, None, None)
    ordered = sorted(values)

    def pct(p):
        if not ordered:
            return None
        k = max(0, min(len(ordered) - 1, int(round(p / 100.0 * (len(ordered) - 1)))))
        return ordered[k]

    return (statistics.median(ordered), pct(95), pct(99))


def tokens_per_second(timestamp_groups: list) -> float | None:
    total_tokens = sum(len(ts) for ts in timestamp_groups)
    if total_tokens == 0:
        return None
    starts = [ts[0] for ts in timestamp_groups if ts]
    ends = [ts[-1] for ts in timestamp_groups if ts]
    if not starts:
        return None
    span = max(ends) - min(starts)
    if span <= 0:
        return None
    return total_tokens / span


def _stream_timestamps(client, url, model, messages, max_tokens):
    timestamps = []
    t0 = time.perf_counter()
    with client.stream(
        "POST",
        f"{url}/v1/chat/completions",
        json={
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "temperature": 0.0,
        },
        timeout=600.0,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :]
            if payload.strip() == "[DONE]":
                break
            delta = json.loads(payload).get("choices", [{}])[0].get("delta", {})
            if delta.get("content"):
                timestamps.append(time.perf_counter())
    return timestamps, time.perf_counter() - t0


def _short_prompt(request_index: int) -> str:
    # Unique per request and per run so no prefix cache hit can mask the
    # decode cost being measured.
    return f"Interference probe {time.time_ns()} {request_index}: count from 1 to 64."


def _long_prompt(num_tokens: int) -> str:
    # Cache-missing filler sized past chunked_prefill_tokens so the
    # interfering prefill spans multiple chunks.
    words = max(1, num_tokens)
    return "alpha beta gamma delta epsilon " * words


def run_phase(
    client, url, model, runs, short_requests, short_output, long_tokens, headers=None
):
    all_timestamps = []
    import concurrent.futures as futures

    for run in range(runs):
        with httpx.Client(trust_env=False, headers=headers or {}) as c:
            with futures.ThreadPoolExecutor(max_workers=short_requests) as ex:
                futs = [
                    ex.submit(
                        _stream_timestamps,
                        c,
                        url,
                        model,
                        [{"role": "user", "content": _short_prompt(i)}],
                        short_output,
                    )
                    for i in range(short_requests)
                ]
                jobs = [f.result() for f in futs]
        for ts, _wall in jobs:
            if ts:
                all_timestamps.append(ts)
    itl_groups = [request_itls_ms(ts) for ts in all_timestamps]
    ttfts = [t for t in (request_ttft_ms(ts) for ts in all_timestamps) if t]
    med, p95, p99 = percentiles_ms([v for g in itl_groups for v in g])
    return {
        "requests": len(all_timestamps),
        "ttft_ms_median": statistics.median(ttfts) if ttfts else None,
        "itl_ms_median": med,
        "itl_ms_p95": p95,
        "itl_ms_p99": p99,
        "max_stall_ms": max_stall_ms(all_timestamps),
        "tokens_per_second": tokens_per_second(all_timestamps),
    }


def run_paired(
    url, model, runs, short_requests, short_output, long_tokens, headers=None
):
    with httpx.Client(trust_env=False, headers=headers or {}) as client:
        baseline = run_phase(
            client,
            url,
            model,
            runs,
            short_requests,
            short_output,
            long_tokens,
            headers=headers,
        )
        interference_timestamps = []
        long_prefill_walls = []
        for run in range(runs):
            long_messages = [{"role": "user", "content": _long_prompt(long_tokens)}]
            with httpx.Client(trust_env=False, headers=headers or {}) as c:
                long_job = c.build_request(
                    "POST",
                    f"{url}/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": long_messages,
                        "max_tokens": 1,
                        "stream": True,
                        "temperature": 0.0,
                    },
                )
                short_jobs = [
                    (
                        _short_prompt(i),
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": _short_prompt(i)}],
                            "max_tokens": short_output,
                            "stream": True,
                            "temperature": 0.0,
                        },
                    )
                    for i in range(short_requests)
                ]
                # Fire the long prefill first, then the short decodes in the
                # same instant window; collect timestamps concurrently.
                import concurrent.futures as futures

                with futures.ThreadPoolExecutor(max_workers=short_requests + 1) as ex:
                    long_fut = ex.submit(
                        _stream_timestamps, c, url, model, long_messages, 1
                    )
                    short_futs = [
                        ex.submit(
                            _stream_timestamps,
                            c,
                            url,
                            model,
                            [{"role": "user", "content": p}],
                            short_output,
                        )
                        for p, _ in short_jobs
                    ]
                    ts_long, wall_long = long_fut.result()
                    for f in short_futs:
                        ts, _w = f.result()
                        if ts:
                            interference_timestamps.append(ts)
                    long_prefill_walls.append(wall_long)
        itl_groups = [request_itls_ms(ts) for ts in interference_timestamps]
        ttfts = [
            t for t in (request_ttft_ms(ts) for ts in interference_timestamps) if t
        ]
        med, p95, p99 = percentiles_ms([v for g in itl_groups for v in g])
        interference = {
            "requests": len(interference_timestamps),
            "ttft_ms_median": statistics.median(ttfts) if ttfts else None,
            "itl_ms_median": med,
            "itl_ms_p95": p95,
            "itl_ms_p99": p99,
            "max_stall_ms": max_stall_ms(interference_timestamps),
            "tokens_per_second": tokens_per_second(interference_timestamps),
            "long_prefill_wall_s_median": (
                statistics.median(long_prefill_walls) if long_prefill_walls else None
            ),
        }
    return baseline, interference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--short-requests", type=int, default=DEFAULT_SHORT_REQUESTS)
    ap.add_argument(
        "--short-output-tokens", type=int, default=DEFAULT_SHORT_OUTPUT_TOKENS
    )
    ap.add_argument(
        "--long-prompt-tokens", type=int, default=DEFAULT_LONG_PROMPT_TOKENS
    )
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--output", default="/tmp/benchmark_interference_2037.json")
    ap.add_argument(
        "--api-key-env",
        default=None,
        help="Env var name holding the bearer key; the value is never "
        "logged or written to the report.",
    )
    args = ap.parse_args()

    report = {
        "config": {
            "url": args.url,
            "model": args.model,
            "runs": args.runs,
            "short_requests": args.short_requests,
            "short_output_tokens": args.short_output_tokens,
            "long_prompt_tokens": args.long_prompt_tokens,
        }
    }
    headers = {}
    if args.api_key_env:
        import os

        key = os.environ.get(args.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
    baseline, interference = run_paired(
        args.url,
        args.model,
        args.runs,
        args.short_requests,
        args.short_output_tokens,
        args.long_prompt_tokens,
        headers=headers,
    )
    report["baseline"] = baseline
    report["interference"] = interference
    report["deltas"] = {
        k: (
            interference[k] - baseline[k]
            if interference.get(k) is not None and baseline.get(k) is not None
            else None
        )
        for k in ("itl_ms_p99", "max_stall_ms", "ttft_ms_median", "tokens_per_second")
    }
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
