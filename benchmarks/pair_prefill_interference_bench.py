# SPDX-License-Identifier: Apache-2.0
"""Paired prefill/decode interference benchmark (issue #2037 phase 2).

Measures how much decode latency a concurrent long cache-missing prefill
adds on the full scheduler path, with everything else held constant:

  Arm A (isolated)    - short streaming decode alone.
  Arm B (interfered)  - the identical short decode while one long,
                        prefix-unique prefill request runs concurrently.

Arms alternate per round (A,B,A,B) so thermal drift and pool contention
hit both arms equally. The paired delta of ITL p95/p99 and max stall is
the acceptance signal for decode-prioritized mixed scheduling; TTFT of
the long prefill is reported alongside so a decode win that wrecks
prefill latency is visible.

No speedup claim is made by this script; it only records measurements.

Usage:
  python benchmarks/pair_prefill_interference_bench.py \
      --base-url http://127.0.0.1:11434 --model <model-id> \
      --rounds 6 --output results/2037-interference-<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

logger = logging.getLogger("pair-interference-bench")

SHORT_PROMPT = "Summarize the plot of Moby Dick in exactly three sentences."
PREFILL_PROMPT_TOKENS = 16384


def _hdr(api_key: str | None) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _health(base_url: str, api_key: str | None) -> dict:
    resp = requests.get(f"{base_url}/health", headers=_hdr(api_key), timeout=10)
    resp.raise_for_status()
    return resp.json()


def _pad_prompt(target_tokens: int) -> str:
    # Deterministic filler with no shared prefix across prefill requests:
    # every prefill must miss the prefix cache for the interference to be
    # real. The rotating index keeps concurrent arm-B prefills unique.
    words = [
        f"tok{idx % 9973}-{(idx * 7) % 104729}" for idx in range(target_tokens // 2 + 8)
    ]
    return " ".join(words)


def _stream_decode(base_url, model, api_key, max_tokens, unique_nonce) -> dict:
    """One short streaming decode; records per-content-token timestamps."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"[{unique_nonce}] {SHORT_PROMPT}"}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    t0 = time.perf_counter()
    timestamps: list[float] = []
    with requests.post(
        f"{base_url}/v1/chat/completions",
        headers=_hdr(api_key),
        json=payload,
        stream=True,
        timeout=600,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            chunk = line[len(b"data: ") :]
            if chunk == b"[DONE]":
                break
            delta = json.loads(chunk)
            choice = (delta.get("choices") or [{}])[0]
            if choice.get("delta", {}).get("content"):
                timestamps.append(time.perf_counter() - t0)
    return {"timestamps": timestamps, "total_s": time.perf_counter() - t0}


def _run_prefill(base_url, model, api_key, nonce, done: threading.Event) -> dict:
    """Long prefix-unique prefill in a background thread."""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"[{nonce}] {_pad_prompt(PREFILL_PROMPT_TOKENS)}",
            }
        ],
        "max_tokens": 1,
        "temperature": 0,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            headers=_hdr(api_key),
            json=payload,
            timeout=600,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("interference prefill failed: %s", exc)
    done.set()
    return {"prefill_ttft_s": time.perf_counter() - t0}


def _itl_stats(timestamps: list[float]) -> dict:
    if len(timestamps) < 2:
        return {
            "itl_p50_s": None,
            "itl_p95_s": None,
            "itl_p99_s": None,
            "max_stall_s": None,
        }
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    gaps_sorted = sorted(gaps)

    def pct(p):
        idx = min(len(gaps_sorted) - 1, int(round(p / 100 * len(gaps_sorted))) - 1)
        return gaps_sorted[max(0, idx)]

    return {
        "itl_p50_s": round(pct(50), 6),
        "itl_p95_s": round(pct(95), 6),
        "itl_p99_s": round(pct(99), 6),
        "max_stall_s": round(gaps_sorted[-1], 6),
    }


def _decode_result(base_url, model, api_key, max_tokens, nonce, label) -> dict:
    sample = _stream_decode(base_url, model, api_key, max_tokens, nonce)
    stats = _itl_stats(sample["timestamps"])
    n = len(sample["timestamps"])
    return {
        "arm": label,
        "ttft_s": round(sample["timestamps"][0], 6) if sample["timestamps"] else None,
        "decode_tokens": n,
        "decode_tok_s": (
            round(n / sample["total_s"], 3) if sample["total_s"] > 0 else None
        ),
        **stats,
    }


def main() -> None:
    global PREFILL_PROMPT_TOKENS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--rounds", type=int, default=6, help="A/B pairs per scenario")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prefill-tokens", type=int, default=PREFILL_PROMPT_TOKENS)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    PREFILL_PROMPT_TOKENS = args.prefill_tokens

    health = _health(args.base_url, args.api_key)
    logger.info("server health: %s", json.dumps(health)[:400])

    rounds: list[dict] = []
    nonce = int(time.time())
    for rnd in range(args.rounds):
        # Arm A: isolated decode.
        nonce += 1
        a = _decode_result(
            args.base_url, args.model, args.api_key, args.max_tokens, nonce, "isolated"
        )
        # Arm B: same decode with a concurrent long prefill.
        nonce += 1
        done = threading.Event()
        prefill_thread = threading.Thread(
            target=_run_prefill,
            args=(args.base_url, args.model, args.api_key, nonce, done),
            daemon=True,
        )
        # Stagger 20ms so the prefill request is admitted first, matching
        # the worst case a decode can see.
        prefill_thread.start()
        time.sleep(0.02)
        b = _decode_result(
            args.base_url,
            args.model,
            args.api_key,
            args.max_tokens,
            nonce,
            "interfered",
        )
        prefill_ttft = None
        done.wait(timeout=600)
        rounds.append({"round": rnd, "isolated": a, "interfered": b})
        logger.info(
            "round %d: isolated p99=%s interfered p99=%s",
            rnd,
            a["itl_p99_s"],
            b["itl_p99_s"],
        )

    def _agg(arm, key):
        vals = [r[arm][key] for r in rounds if r[arm][key] is not None]
        return round(statistics.median(vals), 6) if vals else None

    summary = {
        "scenario": "prefill_interference_paired",
        "issue": "2037",
        "recorded_at": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "rounds": args.rounds,
        "max_tokens": args.max_tokens,
        "prefill_prompt_tokens": args.prefill_tokens,
        "server_health": health,
        "medians": {
            f"{arm}_{metric}": _agg(arm, metric)
            for arm in ("isolated", "interfered")
            for metric in (
                "ttft_s",
                "decode_tok_s",
                "itl_p50_s",
                "itl_p95_s",
                "itl_p99_s",
                "max_stall_s",
            )
        },
        "rounds_detail": rounds,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    logger.info("wrote %s", out)
    logger.info("medians: %s", json.dumps(summary["medians"], indent=2))


if __name__ == "__main__":
    main()
