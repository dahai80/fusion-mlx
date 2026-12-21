# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx

logger = logging.getLogger("mixed_prefill_decode_bench")

DEFAULT_MODEL = (
    Path.home() / ".fusion-mlx/models/models--mlx-community--Qwen3-8B-4bit/snapshots/"
    "545dc4251c05440727734bcd94334791f6ab0192"
)
FILLER = (
    "A control plane must reconcile desired state with observed state, preserve "
    "request ownership across retries, and publish measurements that describe "
    "the work actually performed. Operators need explicit failure evidence, "
    "bounded queues, deterministic cleanup, and comparable latency records. "
)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "median": statistics.median(values) if values else None,
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def _build_prompts(
    tokenizer: Any, prefill_tokens: int, decode_tokens: int
) -> dict[str, Any]:
    ids = tokenizer.encode(FILLER, add_special_tokens=False)
    if len(ids) < 32:
        raise RuntimeError(f"unexpected short filler encoding: {len(ids)}")
    common = "Summarize the following technical material in precise English.\n\n"
    suffix = (
        "\n\nReturn one detailed paragraph covering reconciliation, ownership, "
        "failure handling, and measurement."
    )
    common_ids = tokenizer.encode(common, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    filler_count = prefill_tokens - len(common_ids) - len(suffix_ids)
    if filler_count <= 0:
        raise ValueError("prefill token target is too small")
    long_ids = (
        common_ids
        + (ids * ((filler_count // len(ids)) + 1))[:filler_count]
        + suffix_ids
    )
    decode_prompt = (
        "Write a numbered list of twelve reliability practices for a local inference "
        "service. Include a short explanation for every item."
    )
    return {
        "decode": decode_prompt,
        "long": tokenizer.decode(long_ids),
        "actual_prefill_tokens": len(tokenizer.encode(tokenizer.decode(long_ids))),
        "decode_prompt_tokens": len(tokenizer.encode(decode_prompt)),
        "decode_tokens": decode_tokens,
    }


def _scheduler_snapshot(server: Any) -> dict[str, Any]:
    cores = list(server.engine_cores.values())
    if len(cores) != 1:
        raise RuntimeError(f"benchmark requires one engine core, got {len(cores)}")
    core = cores[0]
    async_core = getattr(core, "_engine", None)
    inner = getattr(async_core, "engine", None)
    if inner is None or getattr(inner, "scheduler", None) is None:
        raise RuntimeError(f"unsupported benchmark engine core: {type(core).__name__}")
    scheduler = inner.scheduler
    sched_config = scheduler.config
    profile = dict(getattr(scheduler, "_step_profile", {}))
    fields = (
        "max_num_seqs",
        "max_num_batched_tokens",
        "prefill_step_size",
        "chunked_prefill",
        "chunked_prefill_tokens",
        "enable_prefix_cache",
        "spec_decode",
        "kv_cache_turboquant",
        "paged_cache_block_size",
        "paged_ssd_cache_dir",
        "stream_interval",
    )
    return {
        "scheduler": scheduler,
        "config": {field: getattr(sched_config, field, None) for field in fields},
        "inner_config": {
            field: getattr(inner.config, field, None)
            for field in ("stream_interval", "model_name")
        },
        "profile": profile,
        "runtime": {
            "engine_core": type(core).__name__,
            "model": type(getattr(scheduler, "model", None)).__name__,
            "turboquant_kv_bits": getattr(scheduler, "_turboquant_kv_bits", None),
            "ngram_spec_enabled": getattr(scheduler, "_ngram_spec_state", None)
            is not None,
            "mixed_fallback": getattr(scheduler, "_fusion_mixed_fallback", False),
            "turboquant_auto_disable_env": os.environ.get("FUSION_MLX_KV_TQ_DISABLE"),
        },
    }


def _install_sequential_control(state: dict[str, Any], enabled: bool) -> None:
    scheduler = state["scheduler"]
    scheduler._fusion_mixed_fallback = enabled
    logger.info("isolated sequential control: fusion_mixed_fallback=%s", enabled)


def _install_token_trace(server: Any) -> None:
    trace_path = Path(os.environ["FUSION_MLX_BENCH_TRACE"])
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    for core in server.engine_cores.values():
        engine = getattr(core, "_engine", None)
        original = getattr(engine, "stream_outputs", None)
        if original is None:
            raise RuntimeError("benchmark cannot trace engine token emissions")

        def make_traced(stream: Any) -> Any:
            async def traced(request_id: str, timeout: float | None = None) -> Any:
                sequence = 0
                async for output in stream(request_id, timeout):
                    emitted_at = time.perf_counter()
                    with trace_path.open("a", encoding="utf-8") as trace_file:
                        for token_id in output.new_token_ids:
                            trace_file.write(
                                json.dumps(
                                    {
                                        "request_id": request_id,
                                        "sequence": sequence,
                                        "token_id": token_id,
                                        "emitted_at": emitted_at,
                                        "completion_tokens": output.completion_tokens,
                                        "dropped_outputs": getattr(
                                            output, "dropped_outputs", 0
                                        ),
                                    }
                                )
                                + "\n"
                            )
                            sequence += 1
                    yield output

            return traced

        engine.stream_outputs = make_traced(original)


async def _fetch_metrics(client: httpx.AsyncClient, base_url: str) -> str:
    response = await client.get(f"{base_url}/metrics", timeout=60.0)
    response.raise_for_status()
    return response.text


def _metric_values(text: str) -> dict[str, float]:
    result: dict[str, float] = {}
    prefixes = (
        "fusion_mlx_sched_mixed_",
        "fusion_mlx_sched_decode_",
        "fusion_mlx_sched_prefill_",
    )
    for line in text.splitlines():
        if not line.startswith(prefixes):
            continue
        name, value = line.split(None, 1)
        result[name] = float(value)
    return result


def _metric_delta(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, float]:
    keys = set(before) | set(after)
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in sorted(keys)}


def _metric_family_delta(delta: dict[str, float], name: str) -> float:
    values = [
        float(value) for key, value in delta.items() if key.split("{", 1)[0] == name
    ]
    if not values:
        return 0.0
    # One engine can be exported under several label variants (model id and
    # resolved snapshot path); identical values are the same counter seen
    # twice, not two engines. Distinct values are summed as separate engines.
    unique = sorted(set(values))
    if len(unique) == 1:
        return unique[0]
    return sum(values)


def _restore_shared_file(path: Path, content: bytes | None, existed: bool) -> None:
    if existed:
        path.write_bytes(content or b"")
    elif path.exists():
        path.unlink()
        logger.info("removed benchmark-created shared discovery file %s", path)


async def _skip_shared_cache_io(*args: Any, **kwargs: Any) -> None:
    logger.info("isolated benchmark server skips shared prefix-cache disk I/O")


async def _stream_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    name: str,
    prompt: str,
    max_tokens: int,
    started: float,
    request_started: asyncio.Event,
    tokenizer: Any,
) -> dict[str, Any]:
    trace_before = _read_trace(
        Path(os.environ["FUSION_MLX_BENCH_TRACE_DIR"])
        / f"{name.split('-')[0]}-tokens.jsonl"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request_started.set()
    response_id: str | None = None
    content_events: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    error: str | None = None
    async with client.stream(
        "POST",
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=httpx.Timeout(600.0, connect=30.0),
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            event = json.loads(raw)
            response_id = event.get("id") or response_id
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    content_events.append(
                        {
                            "relative_s": time.perf_counter() - started,
                            "content": content,
                        }
                    )
            if event.get("error"):
                error = str(event["error"])
    intervals = [
        later["relative_s"] - earlier["relative_s"]
        for earlier, later in zip(content_events, content_events[1:])
    ]
    trace_after = _read_trace(
        Path(os.environ["FUSION_MLX_BENCH_TRACE_DIR"])
        / f"{name.split('-')[0]}-tokens.jsonl"
    )
    token_events = [
        event
        for event in trace_after[len(trace_before) :]
        if event["request_id"] == response_id
    ]
    for event in token_events:
        event["relative_s"] = event["emitted_at"] - started
        event["token_text"] = tokenizer.decode([event["token_id"]])
    token_intervals = [
        later["relative_s"] - earlier["relative_s"]
        for earlier, later in zip(token_events, token_events[1:])
    ]
    expected_tokens = usage.get("completion_tokens")
    if response_id is None or not token_events:
        raise RuntimeError(f"{name}: no per-token engine trace for {response_id}")
    if expected_tokens is not None and len(token_events) != expected_tokens:
        raise RuntimeError(
            f"{name}: trace token count {len(token_events)} != usage {expected_tokens}"
        )
    if any(event["dropped_outputs"] for event in token_events):
        raise RuntimeError(f"{name}: engine dropped streamed outputs")
    if [event["sequence"] for event in token_events] != list(range(len(token_events))):
        raise RuntimeError(f"{name}: non-contiguous token trace")
    result = {
        "name": name,
        "request_id": response_id,
        "token_events": token_events,
        "token_itl_s": _summary(token_intervals),
        "ttft_s": content_events[0]["relative_s"] if content_events else None,
        "wall_s": time.perf_counter() - started,
        "content_events": content_events,
        "content_chunk_intervals_s": _summary(intervals),
        "usage": usage,
        "finish_reason": finish_reason,
        "error": error,
        "output": "".join(event["content"] for event in content_events),
    }
    logger.info(
        "request=%s ttft=%.4fs chunks=%d output_chars=%d usage=%s",
        name,
        result["ttft_s"] if result["ttft_s"] is not None else -1,
        len(content_events),
        len(result["output"]),
        usage,
    )
    return result


async def _wait_ready(
    base_url: str,
    process: subprocess.Popen[bytes],
    timeout_s: float,
    api_key: str,
) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(
        trust_env=False,
        headers={"Authorization": f"Bearer {api_key}"},
    ) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"isolated server exited with code {process.returncode}"
                )
            try:
                response = await client.get(f"{base_url}/health/ready", timeout=2.0)
                if response.status_code == 200:
                    logger.info("isolated benchmark server ready at %s", base_url)
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(f"isolated server not ready within {timeout_s}s")


def _effective_report(
    model: str, state: dict[str, Any], sequential: bool
) -> dict[str, Any]:
    config = dict(state["config"])
    config.update(
        {
            "mixed_scheduling": not sequential,
            "sequential_control": "_fusion_mixed_fallback" if sequential else None,
            "model": model,
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        }
    )
    config.update(
        {f"engine_{key}": value for key, value in state["inner_config"].items()}
    )
    config["runtime"] = state["runtime"]
    return config


def _read_trace(path: str | Path) -> list[dict[str, Any]]:
    trace_path = Path(path)
    if not trace_path.exists():
        return []
    return [json.loads(line) for line in trace_path.read_text().splitlines() if line]


def _port_owner(port: int) -> int | None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        if sock.connect_ex(("127.0.0.1", port)) != 0:
            return None
    result = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip().splitlines()[0])


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    from mlx_lm.utils import load_tokenizer

    model_path = str(Path(args.model).expanduser().resolve())
    if not Path(model_path, "config.json").is_file():
        raise FileNotFoundError(f"real model config not found: {model_path}")
    ports = [args.mixed_port, args.sequential_port]
    owners = {port: _port_owner(port) for port in ports}
    occupied = {port: pid for port, pid in owners.items() if pid is not None}
    if occupied:
        raise RuntimeError(f"benchmark ports already occupied: {occupied}")
    logger.info("loading real tokenizer from %s", model_path)
    tokenizer = load_tokenizer(model_path)
    prompts = _build_prompts(tokenizer, args.prefill_tokens, args.decode_tokens)
    logger.info(
        "benchmark prompts: prefill=%d decode_prompt=%d",
        prompts["actual_prefill_tokens"],
        prompts["decode_prompt_tokens"],
    )
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = output_dir / "traces"
    trace_dir.mkdir()
    os.environ["FUSION_MLX_BENCH_TRACE_DIR"] = str(trace_dir)
    shared_discovery = Path.home() / ".fusion-mlx/server.json"
    discovery_existed = shared_discovery.exists()
    discovery_content = shared_discovery.read_bytes() if discovery_existed else None
    discovery_restored = False
    settings_path = Path.home() / ".fusion-mlx/settings.json"
    settings = json.loads(settings_path.read_text())
    benchmark_api_key = settings.get("auth", {}).get("api_key")
    if not benchmark_api_key:
        raise RuntimeError(
            "benchmark requires an existing local API key; no key was generated"
        )
    records: dict[str, Any] = {
        "issue": 2037,
        "started_at_unix": time.time(),
        "model": model_path,
        "prompts": {
            key: value
            for key, value in prompts.items()
            if key not in {"long", "decode"}
        },
        "iterations": args.iterations,
        "order": args.order,
        "ports": ports,
        "processes": {},
        "runs": [],
    }
    for arm, port in (("mixed", args.mixed_port), ("sequential", args.sequential_port)):
        (output_dir / f"{arm}-server.log").touch()
    children: list[subprocess.Popen[bytes]] = []
    try:
        for arm, port in (
            ("mixed", args.mixed_port),
            ("sequential", args.sequential_port),
        ):
            env = os.environ.copy()
            env.update(
                {
                    "FUSION_MLX_BENCH_ARM": arm,
                    "FUSION_MLX_BENCH_PORT": str(port),
                    "FUSION_MLX_BENCH_MODEL": model_path,
                    "FUSION_MLX_BENCH_TRACE": str(trace_dir / f"{arm}-tokens.jsonl"),
                    "FUSION_MLX_BENCH_CONFIG": str(
                        output_dir / f"{arm}-effective-config.json"
                    ),
                    "FUSION_MLX_DISABLE_VERSION_CHECK": "1",
                    "FUSION_MLX_ROUTE_SNAPSHOT": "off",
                    "FUSION_MLX_PORT": str(port),
                    "FUSION_MLX_API_KEY": benchmark_api_key,
                    "FUSION_MLX_STRICT_AUTH": "1",
                    "FUSION_ALLOW_ANONYMOUS": "false",
                    "FUSION_MLX_KV_TQ_DISABLE": "1",
                    "HF_HUB_OFFLINE": "1",
                    "HF_ENDPOINT": "https://hf-mirror.com",
                    "NO_PROXY": "127.0.0.1,localhost,::1",
                    "no_proxy": "127.0.0.1,localhost,::1",
                }
            )
            log_path = output_dir / f"{arm}-server.log"
            with log_path.open("ab") as log_file:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import runpy, sys; path = sys.argv.pop(1); "
                        "runpy.run_path(path, run_name='__main__')",
                        str(Path(__file__).resolve()),
                        "--serve-child",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            children.append(process)
            records["processes"][arm] = process.pid
            logger.info(
                "started isolated %s server pid=%d port=%d", arm, process.pid, port
            )
        await asyncio.gather(
            *[
                _wait_ready(
                    f"http://127.0.0.1:{port}",
                    process,
                    args.startup_timeout,
                    benchmark_api_key,
                )
                for (arm, port), process in zip(
                    (("mixed", args.mixed_port), ("sequential", args.sequential_port)),
                    children,
                )
            ]
        )
        records["effective_config"] = {
            arm: json.loads((output_dir / f"{arm}-effective-config.json").read_text())
            for arm in ("mixed", "sequential")
        }
        base_urls = {
            "mixed": f"http://127.0.0.1:{args.mixed_port}",
            "sequential": f"http://127.0.0.1:{args.sequential_port}",
        }
        async with httpx.AsyncClient(
            trust_env=False,
            headers={"Authorization": f"Bearer {benchmark_api_key}"},
        ) as client:
            for arm in ("mixed", "sequential"):
                started = time.perf_counter()
                warmup = asyncio.Event()
                result = await _stream_request(
                    client,
                    base_urls[arm],
                    model_path,
                    f"{arm}-warmup",
                    "Reply with exactly: ready",
                    8,
                    started,
                    warmup,
                    tokenizer,
                )
                if not result["output"]:
                    raise RuntimeError(f"{arm} warmup produced no content: {result}")
            for iteration in range(args.iterations):
                iteration_prompts = dict(prompts)
                iteration_prompts["long"] = f"Iteration {iteration}: {prompts['long']}"
                order = ("mixed", "sequential")
                if args.order == "alternating" and iteration % 2:
                    order = tuple(reversed(order))
                for arm in order:
                    metrics_before = _metric_values(
                        await _fetch_metrics(client, base_urls[arm])
                    )
                    started = time.perf_counter()
                    long_started = asyncio.Event()
                    decode_started = asyncio.Event()
                    long_task = asyncio.create_task(
                        _stream_request(
                            client,
                            base_urls[arm],
                            model_path,
                            f"{arm}-{iteration}-long",
                            iteration_prompts["long"],
                            args.long_output_tokens,
                            started,
                            long_started,
                            tokenizer,
                        )
                    )
                    await long_started.wait()
                    await asyncio.sleep(args.decode_delay_s)
                    decode_task = asyncio.create_task(
                        _stream_request(
                            client,
                            base_urls[arm],
                            model_path,
                            f"{arm}-{iteration}-decode",
                            prompts["decode"],
                            args.decode_tokens,
                            started,
                            decode_started,
                            tokenizer,
                        )
                    )
                    long_result, decode_result = await asyncio.gather(
                        long_task, decode_task
                    )
                    metrics_after = _metric_values(
                        await _fetch_metrics(client, base_urls[arm])
                    )
                    run_record = {
                        "iteration": iteration,
                        "arm": arm,
                        "decode_delay_s": args.decode_delay_s,
                        "scheduler_metrics_before": metrics_before,
                        "scheduler_metrics_after": metrics_after,
                        "scheduler_metric_delta": _metric_delta(
                            metrics_before, metrics_after
                        ),
                        "long": long_result,
                        "decode": decode_result,
                    }
                    records["runs"].append(run_record)
                    (output_dir / "raw.json").write_text(json.dumps(records, indent=2))
                    logger.info(
                        "completed iteration=%d arm=%s; completed=%d/%d",
                        iteration,
                        arm,
                        len(records["runs"]),
                        args.iterations * 2,
                    )
        records["summary"] = _summarize(records["runs"])
        _validate_runs(records)
        logger.info(
            "validation passed; greedy cross-arm divergences recorded=%d",
            len(records.get("greedy_divergences", [])),
        )
    finally:
        for arm, process in zip(("mixed", "sequential"), children):
            if process.poll() is None:
                logger.info(
                    "stopping isolated %s benchmark server pid=%d", arm, process.pid
                )
                process.terminate()
        for process in children:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                logger.error(
                    "isolated benchmark server pid=%d did not stop; killing",
                    process.pid,
                )
                process.kill()
                process.wait(timeout=10)
        _restore_shared_file(shared_discovery, discovery_content, discovery_existed)
        discovery_restored = True
        logger.info("restored shared discovery file %s", shared_discovery)
    records["shared_discovery_restored"] = discovery_restored
    records["finished_at_unix"] = time.time()
    (output_dir / "raw.json").write_text(json.dumps(records, indent=2))
    (output_dir / "summary.json").write_text(
        json.dumps(records.get("summary", {}), indent=2)
    )
    return records


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}}
    for arm in ("mixed", "sequential"):
        selected = [run for run in runs if run["arm"] == arm]
        decode = [run["decode"] for run in selected]
        long = [run["long"] for run in selected]
        aggregate = [
            (
                (
                    run["long"]["usage"].get("prompt_tokens", 0)
                    + run["decode"]["usage"].get("prompt_tokens", 0)
                    + run["long"]["usage"].get("completion_tokens", 0)
                    + run["decode"]["usage"].get("completion_tokens", 0)
                )
                / max(run["long"]["wall_s"], run["decode"]["wall_s"])
            )
            for run in selected
        ]
        result["arms"][arm] = {
            "decode_ttft_s": _summary(
                [item["ttft_s"] for item in decode if item["ttft_s"] is not None]
            ),
            "long_ttft_s": _summary(
                [item["ttft_s"] for item in long if item["ttft_s"] is not None]
            ),
            "decode_token_itl_s": _summary(
                [
                    later["relative_s"] - earlier["relative_s"]
                    for item in decode
                    for earlier, later in zip(
                        item["token_events"], item["token_events"][1:]
                    )
                ]
            ),
            "decode_token_stall_s": _summary(
                [
                    later["relative_s"] - earlier["relative_s"]
                    for item in decode
                    for earlier, later in zip(
                        item["token_events"], item["token_events"][1:]
                    )
                ]
            ),
            "decode_token_wall_s": _summary(
                [
                    item["token_events"][-1]["relative_s"]
                    for item in decode
                    if item["token_events"]
                ]
            ),
            "aggregate_prompt_completion_tokens_per_s": _summary(aggregate),
            "runs": len(selected),
            "decode_finish_reasons": [item["finish_reason"] for item in decode],
            "long_finish_reasons": [item["finish_reason"] for item in long],
            "usage": [
                {"long": run["long"]["usage"], "decode": run["decode"]["usage"]}
                for run in selected
            ],
        }
    mixed = result["arms"]["mixed"]
    sequential = result["arms"]["sequential"]
    result["comparisons"] = {}
    for metric in (
        "decode_ttft_s",
        "long_ttft_s",
        "decode_token_itl_s",
        "decode_token_stall_s",
        "decode_token_wall_s",
        "aggregate_prompt_completion_tokens_per_s",
    ):
        result["comparisons"][metric] = {}
        for statistic in ("median", "p95", "p99", "max", "mean"):
            before = sequential[metric][statistic]
            after = mixed[metric][statistic]
            change = (
                None
                if before in (None, 0) or after is None
                else (after / before - 1.0) * 100.0
            )
            result["comparisons"][metric][statistic] = {
                "mixed": after,
                "sequential": before,
                "percent_change": change,
            }
    return result


def _validate_runs(records: dict[str, Any]) -> None:
    for arm in ("mixed", "sequential"):
        runs = [run for run in records["runs"] if run["arm"] == arm]
        if len(runs) != records["iterations"]:
            raise RuntimeError(f"{arm}: incomplete paired runs")
        for run in runs:
            for kind in ("decode", "long"):
                result = run[kind]
                if result["finish_reason"] != "length":
                    raise RuntimeError(
                        f"{arm} {kind}: unexpected finish {result['finish_reason']}"
                    )
                if result["error"]:
                    raise RuntimeError(f"{arm} {kind}: {result['error']}")
            mixed_merges = _metric_family_delta(
                run["scheduler_metric_delta"], "fusion_mlx_sched_mixed_merges_total"
            )
            mixed_declines = _metric_family_delta(
                run["scheduler_metric_delta"],
                "fusion_mlx_sched_mixed_declines_total",
            )
            if arm == "mixed" and mixed_merges <= 0 and mixed_declines <= 0:
                raise RuntimeError(
                    "mixed arm performed no mixed merged forwards and the "
                    "cost gate never evaluated"
                )
            if arm == "sequential" and mixed_merges != 0:
                # Declines are expected here: the control arm latches
                # _fusion_mixed_fallback=True, so every mixed evaluation
                # declines with "fallback latch set" and the declines counter
                # records it. A nonzero mixed-merges delta is the real leak.
                # (Phase-1's mixed_steps series intentionally rises here too:
                # it classifies any step whose decode advance shared the step
                # with executed prefill chunks, merged or sequential.)
                raise RuntimeError(
                    f"sequential control leaked mixed activity: merges={mixed_merges}"
                )
    divergences = []
    for iteration in range(records["iterations"]):
        arms = {
            run["arm"]: run for run in records["runs"] if run["iteration"] == iteration
        }
        if set(arms) != {"mixed", "sequential"}:
            raise RuntimeError(f"iteration {iteration}: incomplete pair")
        for kind in ("decode", "long"):
            left = arms["mixed"][kind]
            right = arms["sequential"][kind]
            left_tokens = [event["token_id"] for event in left["token_events"]]
            right_tokens = [event["token_id"] for event in right["token_events"]]
            first_diff = None
            for index, (a, b) in enumerate(zip(left_tokens, right_tokens)):
                if a != b:
                    first_diff = index
                    break
            if first_diff is None and len(left_tokens) != len(right_tokens):
                first_diff = min(len(left_tokens), len(right_tokens))
            if first_diff is not None:
                logger.warning(
                    "iteration %d %s: greedy cross-arm divergence at index %d "
                    "(batch-composition near-tie per docs/determinism.md); "
                    "recorded, not fatal",
                    iteration,
                    kind,
                    first_diff,
                )
                divergences.append(
                    {
                        "iteration": iteration,
                        "kind": kind,
                        "first_divergence_index": first_diff,
                        "mixed_tokens": left_tokens,
                        "sequential_tokens": right_tokens,
                        "mixed_output": left["output"],
                        "sequential_output": right["output"],
                    }
                )
                continue
            if left["output"] != right["output"]:
                raise RuntimeError(
                    f"iteration {iteration} {kind}: greedy cross-arm text mismatch "
                    "with identical tokens"
                )
    records["greedy_divergences"] = divergences


def _serve_child() -> None:
    from fusion_mlx._cli_base import _run_uvicorn

    original = _run_uvicorn

    def run_with_control(app: Any, cli_args: Any, log_level: str) -> None:
        from fusion_mlx import server as server_module

        server_module.load_prefix_cache_from_disk = _skip_shared_cache_io
        server_module._shutdown_save_prefix_cache = _skip_shared_cache_io
        original_lifespan = app.router.lifespan_context

        def make_lifespan(lifespan: Any) -> Any:
            def controlled(inner_app: Any) -> Any:
                context = lifespan(inner_app)

                class BenchmarkLifespan:
                    async def __aenter__(self) -> Any:
                        value = await context.__aenter__()
                        if os.environ.get("FUSION_MLX_BENCH_SCHED_DEBUG") == "1":
                            logging.getLogger(
                                "fusion_mlx.scheduler.sched_batch"
                            ).setLevel(logging.DEBUG)
                        state = _scheduler_snapshot(server_module.get_server())
                        sequential = os.environ["FUSION_MLX_BENCH_ARM"] == "sequential"
                        _install_sequential_control(state, sequential)
                        _install_token_trace(server_module.get_server())
                        report = _effective_report(
                            os.environ["FUSION_MLX_BENCH_MODEL"], state, sequential
                        )
                        Path(os.environ["FUSION_MLX_BENCH_CONFIG"]).write_text(
                            json.dumps(report, indent=2, default=str)
                        )
                        print(
                            "BENCH_EFFECTIVE_CONFIG=" + json.dumps(report, default=str),
                            flush=True,
                        )
                        return value

                    async def __aexit__(self, *exc_info: Any) -> Any:
                        return await context.__aexit__(*exc_info)

                return BenchmarkLifespan()

            return controlled

        app.router.lifespan_context = make_lifespan(original_lifespan)
        original(app, cli_args, log_level)

    import importlib

    serve_command_module = importlib.import_module("fusion_mlx.cli_serve.serve_command")
    logger.info("installing isolated benchmark uvicorn control")
    serve_command_module._run_uvicorn = run_with_control
    port = int(os.environ["FUSION_MLX_BENCH_PORT"])
    model = os.environ["FUSION_MLX_BENCH_MODEL"]
    sys.argv = [
        "fusion-mlx",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "INFO",
        "--prefix-cache",
        "--continuous-batching",
        "--chunked-prefill-tokens",
        "2048",
        "--max-cache-blocks",
        "4096",
        "--spec-decode",
        "none",
        "--stream-interval",
        "1",
        "--no-mllm",
    ]
    from fusion_mlx.cli import main as cli_main

    cli_main()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--mixed-port", type=int, default=12434)
    parser.add_argument("--sequential-port", type=int, default=12435)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--prefill-tokens", type=int, default=12000)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--long-output-tokens", type=int, default=8)
    parser.add_argument("--decode-delay-s", type=float, default=0.0)
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    parser.add_argument(
        "--order", choices=("alternating", "fixed"), default="alternating"
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            Path("benchmarks/reports") / f"issue-2037-{time.strftime('%Y%m%d-%H%M%S')}"
        ),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.serve_child:
        _serve_child()
        return
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    records = asyncio.run(_run(args))
    print(json.dumps(records.get("summary", {}), indent=2))


if __name__ == "__main__":
    main()
