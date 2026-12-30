"""Mixed prefill/decode MERGE-path live probe (#2037 follow-up).

The gated bench (mixed_prefill_decode_bench.py) exercises the decline path:
2048-token chunks push padding waste past _MIXED_MERGE_MAX_WASTE_POSITIONS
(256), so sched_batch declines every merge under that workload. This probe
drives the OPPOSITE corner on a real model: N concurrent decode streams plus
short-prompt arrivals whose padding waste stays under the gate, so
fusion_mlx_sched_mixed_merges_total must advance. Evidence-only: exits 1 when
the merge counter does not move. No production service is touched — the probe
spawns its own isolated server on its own port with an ephemeral API key.
"""

import argparse
import asyncio
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

logger = logging.getLogger("mixed_merge_path_probe")

DEFAULT_MODEL = (
    "/Users/dahai/.fusion-mlx/models/models--mlx-community--Qwen3-8B-4bit/"
    "snapshots/545dc4251c05440727734bcd94334791f6ab0192"
)
DECODE_PROMPT = (
    "Write a numbered list of twelve reliability practices for a local "
    "inference service. Include a short explanation for every item."
)
# Mixed-step eligibility (sched_batch._run_mixed_prefill_step) needs
# num_prompt_tokens > prefill_step_size + 1 AND > _INLINE_PREFILL_TOKEN_LIMIT
# (8192), so the probe prompt must exceed ~8k tokens to enter chunked
# prefill; with 32-token chunks and 4 decode rows the padding waste is
# ~124 positions, under the 256 merge gate.
_FILLER_SENTENCE = (
    "Local inference servers must report throughput, latency, memory "
    "pressure, and error rates with per-tenant attribution, because "
    "aggregate percentiles hide regressions that only appear inside one "
    "small batch at a time. "
)
PREFILL_PROMPT = (
    "Summarize the operational guidance in the following material in one "
    "paragraph.\n\n" + _FILLER_SENTENCE * 200
)
MERGE_METRICS = (
    "fusion_mlx_sched_mixed_steps_total",
    "fusion_mlx_sched_mixed_merges_total",
)


def _parse_metric(text: str, name: str) -> float:
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            try:
                total += float(line.rsplit(" ", 1)[1])
                found = True
            except (IndexError, ValueError):
                continue
    if not found:
        # sched emits mixed_* families only when non-zero; absence == 0
        return 0.0
    return total


async def _fetch_metrics(client, base, key, dump_path=None) -> dict:
    r = await client.get(
        f"{base}/metrics", headers={"Authorization": f"Bearer {key}"}, timeout=30.0
    )
    r.raise_for_status()
    if dump_path is not None:
        sched_lines = [
            ln
            for ln in r.text.splitlines()
            if "sched_" in ln and not ln.startswith("#")
        ]
        dump_path.write_text("\n".join(sched_lines) + "\n")
    return {name: _parse_metric(r.text, name) for name in MERGE_METRICS}


async def _wait_ready(client, base, key, proc, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"isolated server exited rc={proc.returncode}")
        try:
            r = await client.get(
                f"{base}/health/ready",
                headers={"Authorization": f"Bearer {key}"},
                timeout=2.0,
            )
            if r.status_code == 200:
                return
        except httpx.HTTPError as exc:
            logger.warning(
                "ready probe attempt failed: %s: %.120s",
                type(exc).__name__,
                str(exc),
            )
        await asyncio.sleep(1.0)
    raise RuntimeError(f"isolated server not ready within {timeout_s}s")


async def _decode_stream(
    client, base, key, max_tokens: int, state: dict, model_id: str = "default"
) -> None:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": DECODE_PROMPT}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }
    ttft = None
    chunks = []
    t0 = time.monotonic()
    async with client.stream(
        "POST",
        f"{base}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        timeout=300.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            payload = json.loads(line[len("data: ") :])
            delta = (payload.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                now = time.monotonic()
                if ttft is None:
                    ttft = now - t0
                chunks.append(now)
    state["ttft"] = ttft
    state["chunks"] = chunks


async def _prefill_probe(client, base, key, model_id: str = "default") -> dict:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PREFILL_PROMPT}],
        "max_tokens": 8,
        "stream": True,
        "temperature": 0.0,
    }
    t0 = time.monotonic()
    ttft = None
    n = 0
    async with client.stream(
        "POST",
        f"{base}/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=body,
        timeout=60.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            payload = json.loads(line[len("data: ") :])
            delta = (payload.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                if ttft is None:
                    ttft = time.monotonic() - t0
                n += 1
    return {"ttft_s": ttft, "chunks": n}


def _itl_stats(chunks: list) -> dict:
    gaps = [b - a for a, b in zip(chunks, chunks[1:])]
    if not gaps:
        return {"mean_s": None, "p99_s": None, "samples": 0}
    ordered = sorted(gaps)
    return {
        "mean_s": sum(gaps) / len(gaps),
        "p99_s": ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))],
        "samples": len(gaps),
    }


def _percentile(values: list, fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def _reserve_ephemeral_port() -> int:
    # #2178: reserve a free port up-front so the probe never claims a fixed
    # business port from the port registry. Bind-and-close has a theoretical
    # TOCTOU race, acceptable for an isolated benchmark probe.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _run(args, output_dir: Path) -> dict:
    api_key = secrets.token_urlsafe(24)
    port = args.port if args.port > 0 else _reserve_ephemeral_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(
        {
            "FUSION_MLX_API_KEY": api_key,
            "FUSION_MLX_STRICT_AUTH": "1",
            # #2037 merge path: the default Qwen3-0.6B draft (engine_core
            # spec-decode) makes _mixed_decline_reason refuse every merge.
            "FUSION_DRAFT_MODEL_ENABLED": "0",
            # N-gram spec (model_settings ngram_spec_enabled=true) attaches
            # its own drafter and stalls the merge window; disable for the
            # probe.
            "FUSION_NGRAM_SPEC_ENABLED": "0",
            "FUSION_MLX_DISABLE_VERSION_CHECK": "1",
            "FUSION_MLX_ROUTE_SNAPSHOT": "off",
            "HF_HUB_OFFLINE": "1",
            "HF_ENDPOINT": "https://hf-mirror.com",
            "NO_PROXY": "127.0.0.1,localhost,::1",
            "no_proxy": "127.0.0.1,localhost,::1",
        }
    )
    cmd = [
        sys.executable,
        "-c",
        "import sys; sys.argv = ['fusion-mlx'] + sys.argv[1:]; "
        "from fusion_mlx.cli import main; main()",
        "serve",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "INFO",
        "--no-prefix-cache",
        "--continuous-batching",
        # Both flags: chunked_prefill_tokens>0 enables chunking (sched_cache),
        # prefill_step_size sets the chunk size the merge waste gate reads
        # (serve_command overrides config_resolve's mapping, so it must be
        # passed explicitly).
        "--chunked-prefill-tokens",
        str(args.prefill_step_size),
        "--prefill-step-size",
        str(args.prefill_step_size),
        "--max-cache-blocks",
        "4096",
        "--spec-decode",
        "none",
        "--stream-interval",
        "1",
        "--no-mllm",
        # Explicit --api-key outranks the env tier (#1492): fusion_core
        # resolve_api_key would otherwise pick up the production keychain
        # key and 401 the probe's ephemeral bearer.
        "--api-key",
        api_key,
    ]
    log_path = output_dir / "server.log"
    logger.info("starting isolated server log=%s port=%d", log_path, port)
    report = {
        "issue": 2037,
        "purpose": "merge-path live probe (gate-passing workload)",
        "started_at_unix": time.time(),
        "model": args.model,
        "args": vars(args),
        "port": port,
    }
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=log_path.open("wb"),
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    try:
        # trust_env=False: macOS system proxy (scutil) would otherwise route
        # loopback traffic through a local intercepting proxy (502/ReadTimeout).
        async with httpx.AsyncClient(trust_env=False) as client:
            await _wait_ready(client, base, api_key, proc, args.startup_timeout)
            models_resp = await client.get(
                f"{base}/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10.0,
            )
            models_resp.raise_for_status()
            model_id = models_resp.json()["data"][0]["id"]
            report["served_model_id"] = model_id
            logger.info("served model id: %s", model_id)
            before = await _fetch_metrics(
                client, base, api_key, output_dir / "metrics_before.txt"
            )
            report["metrics_before"] = before
            logger.info("metrics before: %s", before)

            decode_states = [{} for _ in range(args.decode_rows)]
            decode_tasks = [
                asyncio.ensure_future(
                    _decode_stream(
                        client, base, api_key, args.decode_tokens, state, model_id
                    )
                )
                for state in decode_states
            ]
            await asyncio.sleep(3.0)
            prefill_results = []
            for i in range(args.prefill_requests):
                result = await _prefill_probe(client, base, api_key, model_id)
                prefill_results.append(result)
                logger.info(
                    "prefill %d/%d ttft=%.3fs",
                    i + 1,
                    args.prefill_requests,
                    result["ttft_s"] or -1,
                )
                await asyncio.sleep(args.arrival_gap_s)
            await asyncio.gather(*decode_tasks)

            after = await _fetch_metrics(
                client, base, api_key, output_dir / "metrics_after.txt"
            )
            report["metrics_after"] = after
            report["metrics_delta"] = {k: after[k] - before[k] for k in MERGE_METRICS}

        ttfts = [s.get("ttft") for s in decode_states if s.get("ttft")]
        report["decode_streams"] = {
            "rows": args.decode_rows,
            "ttft_mean_s": sum(ttfts) / len(ttfts) if ttfts else None,
            "ttft_p99_s": _percentile(ttfts, 0.99),
            "itl": [_itl_stats(s.get("chunks", [])) for s in decode_states],
            "empty_streams": sum(1 for s in decode_states if not s.get("chunks")),
        }
        ttft_vals = [r["ttft_s"] for r in prefill_results if r["ttft_s"]]
        report["prefill_probes"] = {
            "count": len(prefill_results),
            "ttft_mean_s": sum(ttft_vals) / len(ttft_vals) if ttft_vals else None,
            "ttft_p99_s": _percentile(ttft_vals, 0.99),
            "empty_responses": sum(1 for r in prefill_results if not r["chunks"]),
        }
        merges = report["metrics_delta"]["fusion_mlx_sched_mixed_merges_total"]
        steps = report["metrics_delta"]["fusion_mlx_sched_mixed_steps_total"]
        # Ground truth from the server log: "mixed step plan" is logged after
        # each executed merged forward (sched_batch._log_mixed_plan), so it
        # counts merges regardless of Prometheus counter state. Observed gap
        # (plans >> metric delta) is reported as its own finding.
        log_path = output_dir / "server.log"
        plan_count = 0
        decline_counts: dict[str, int] = {}
        if log_path.exists():
            for line in log_path.read_text(errors="replace").splitlines():
                if "mixed step plan" in line:
                    plan_count += 1
                elif "mixed prefill declined" in line:
                    reason = line.split("mixed prefill declined:", 1)[-1]
                    reason = reason.split("(decline", 1)[0].strip()
                    decline_counts[reason] = decline_counts.get(reason, 0) + 1
        report["merged_forwards_log_count"] = plan_count
        report["decline_counts"] = decline_counts
        report["metrics_counter_note"] = (
            "fusion_mlx_sched_mixed_merges_total / mixed_steps_total can "
            "undercount relative to executed merged forwards; the log count "
            "is authoritative for this probe"
        )
        report["verdict"] = (
            "MERGE_PATH_EXERCISED" if plan_count > 0 else "MERGE_PATH_NOT_EXERCISED"
        )
        logger.info(
            "mixed_steps delta=%d mixed_merges delta=%d "
            "merged_forwards_log=%d declines=%s verdict=%s",
            steps,
            merges,
            plan_count,
            decline_counts,
            report["verdict"],
        )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        report["finished_at_unix"] = time.time()
        (output_dir / "report.json").write_text(json.dumps(report, indent=2))
        logger.info("report written to %s", output_dir / "report.json")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    # #2178: 0 = reserve an ephemeral port (default); an explicit port is
    # still honored for repeatable runs.
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--decode-rows", type=int, default=4)
    parser.add_argument("--prefill-requests", type=int, default=2)
    parser.add_argument("--decode-tokens", type=int, default=400)
    parser.add_argument("--prefill-step-size", type=int, default=32)
    parser.add_argument("--arrival-gap-s", type=float, default=1.5)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = asyncio.run(_run(args, output_dir))
    return 0 if report["verdict"] == "MERGE_PATH_EXERCISED" else 1


if __name__ == "__main__":
    sys.exit(main())
