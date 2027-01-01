# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse

from .._version import __version__
from ..api import response_format_metrics
from ..middleware.auth import verify_management_access
from ..server_metrics import get_server_metrics

logger = logging.getLogger(__name__)

# OPS-P5-9 (#0907 product audit): metric label cardinality is bounded by
# design. Every label key used below (engine/model/dtype/reason/strategy/
# type/version/cache) takes values from a closed, small set: `engine`/`model`
# are pool model-ids (typ. <10, bounded by EnginePool LRU + loaded count),
# `dtype`/`strategy`/`reason`/`type` are enum-like constants. No high-
# cardinality identity (request_id/session_id/user_id) is ever attached, so a
# Prometheus scrape cannot blow up the series count. For a future multi-tenant
# deployment that loads many model aliases long-term, consider hashing or
# bucketing `model` — not needed for the single-machine Beta target.

router = APIRouter()

_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
# #1179: hard cap for /metrics render in the worker thread.
_METRICS_RENDER_TIMEOUT_S = 10.0
# #1314: the fragmentation warning fires from the renderer, which a scraper
# polls every couple of seconds; an unthrottled warning flooded the log and
# buried real errors. Warn at most once per interval, keep the gauge current.
_FRAG_WARN_INTERVAL_S = 300.0
# Below this much MLX-active memory the ratio is dominated by process startup
# allocations (a fresh server reported 100% with active=84 bytes).
_FRAG_MIN_ACTIVE_BYTES = 256 * 1024 * 1024
_last_frag_warning_at = 0.0
_frag_warn_lock = threading.Lock()


class _StickyCounterAccumulator:
    def __init__(self):
        self._state: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def advance(self, key: str, raw: int) -> int:
        raw = max(0, int(raw))
        with self._lock:
            last_raw, baseline = self._state.get(key, (0, 0))
            if raw < last_raw:
                baseline = baseline + last_raw
            self._state[key] = (raw, baseline)
            return baseline + raw


_cache_counter_accumulator = _StickyCounterAccumulator()


def _reset_accumulator_for_tests() -> None:
    # Test-only hook: reset the sticky counter accumulator to a fresh
    # (last_raw=0, baseline=0) state so each test sees clean counters.
    # The live server never calls this; reassigning the module global is
    # safe because render_prometheus_metrics reads it at call time.
    global _cache_counter_accumulator
    _cache_counter_accumulator = _StickyCounterAccumulator()
    logger.debug("reset sticky counter accumulator for tests")


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_metric(
    name: str,
    metric_type: str,
    help_text: str,
    value: float | int,
    labels: dict[str, str] | None = None,
) -> list[str]:
    out = [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} {metric_type}",
    ]
    if labels:
        label_str = ",".join(
            f'{k}="{_escape_label_value(str(v))}"' for k, v in labels.items()
        )
        out.append(f"{name}{{{label_str}}} {value}")
    else:
        out.append(f"{name} {value}")
    return out


def _coerce_number(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _render_build_info() -> list[str]:
    return _fmt_metric(
        "fusion_mlx_build_info",
        "gauge",
        "Build metadata (version, engine_type). Always 1.",
        1,
        {"version": __version__},
    )


def _render_engine_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..server_metrics import get_server_metrics

        m = get_server_metrics().to_dict()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_requests_total",
                "counter",
                "Total inference requests processed.",
                int(m.get("total_requests", 0)),
            )
        )
        # OPS-P2-1 (#0907 audit): expose the failed-request counter so error
        # rate is alertable from /metrics. record_request_failure bumps this
        # from route error paths; previously failed_requests was collected
        # but never incremented and never rendered.
        lines.extend(
            _fmt_metric(
                "fusion_mlx_requests_failed_total",
                "counter",
                "Inference requests that failed (error path).",
                int(m.get("failed_requests", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_prompt_tokens_total",
                "counter",
                "Total prompt tokens across all requests.",
                int(m.get("total_prompt_tokens", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_completion_tokens_total",
                "counter",
                "Total completion tokens across all requests.",
                int(m.get("total_tokens_generated", 0)),
            )
        )
    except Exception as e:
        logger.debug("metrics render error: %s", e)
    return lines


def _render_pool_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        if pool is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_models_discovered",
                    "gauge",
                    "Number of models discovered in model_dir.",
                    pool.model_count,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_models_loaded",
                    "gauge",
                    "Number of models currently loaded.",
                    pool.loaded_model_count,
                )
            )
            mem = pool.current_model_memory
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_model_memory_bytes",
                    "gauge",
                    "GPU memory used by loaded models.",
                    mem,
                )
            )
            # #1261: per-engine step lag + dead flag so "engine X is not
            # stepping" is visible from dashboards — a wedged engine shows
            # a growing lag while /health still reports ready. The watchdog
            # inputs live on the inner EngineCore: pool engines may be
            # BatchedEngine wrappers (._engine.engine) — walk to the core.
            import time as _time

            now = _time.monotonic()
            entries = (
                pool.get_entries_snapshot()
                if callable(getattr(pool, "get_entries_snapshot", None))
                else getattr(pool, "_entries", {}).items()
            )
            for mid, ent in entries:
                engine = getattr(ent, "engine", None)
                if engine is None:
                    continue
                core = engine
                if getattr(core, "_hb", None) is None:
                    inner = getattr(core, "_engine", None)
                    nested = (
                        getattr(inner, "engine", None) if inner is not None else None
                    )
                    if nested is not None and getattr(nested, "_hb", None) is not None:
                        core = nested
                eid = getattr(core, "_engine_id", None) or mid
                dead = getattr(engine, "is_dead", None)
                if callable(dead):
                    try:
                        is_dead = 1 if dead() else 0
                    except Exception:
                        is_dead = 0
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_engine_dead",
                            "gauge",
                            "1 when the engine's loop is marked dead (EF-1 reload pending).",
                            is_dead,
                            {"model": str(mid), "engine": str(eid[:8])},
                        )
                    )
                hb = getattr(core, "_hb", None)
                if hb is None or hb <= 0.0:
                    continue
                lag = max(0.0, now - hb)
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_engine_step_lag_seconds",
                        "gauge",
                        "Seconds since the engine's worker last stepped; sustained growth = wedged worker (#1261).",
                        round(lag, 3),
                        {"model": str(mid), "engine": str(eid[:8])},
                    )
                )
    except Exception as e:
        logger.debug("pool metrics render error: %s", e)
    return lines


def _render_kv_cache_dtype_gauge() -> list[str]:
    # OPS-P3-3 (#0907 audit): previously hardcoded dtype="bf16", so the gauge
    # always reported bf16=1 even when KV quantization (int8/int4) was active,
    # misleading the operator about quantization status. Resolve from the same
    # ServerConfig stash the rest of the server uses.
    try:
        from ..server_metrics import _resolve_kv_cache_dtype

        dtype = _resolve_kv_cache_dtype()
    except Exception:
        logger.debug("kv cache dtype resolution failed; defaulting bf16", exc_info=True)
        dtype = "bf16"
    lines: list[str] = [
        "# HELP fusion_mlx_kv_cache_dtype Effective KV cache dtype. One series per dtype label; the value is 1 for the active dtype and 0 for the others.",
        "# TYPE fusion_mlx_kv_cache_dtype gauge",
    ]
    for candidate in ("bf16", "int8", "int4"):
        active = 1 if dtype == candidate else 0
        lines.append(f'fusion_mlx_kv_cache_dtype{{dtype="{candidate}"}} {active}')
    return lines


def _render_response_format_metrics() -> list[str]:
    snap = response_format_metrics.snapshot()
    lines: list[str] = []
    lines.extend(
        _fmt_metric(
            "fusion_mlx_response_format_strict_total",
            "counter",
            "Total strict json_schema response_format requests seen.",
            snap.get("strict_requests_total", 0),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_response_format_strict_violations_total",
            "counter",
            "Strict json_schema outputs that violated the schema.",
            snap.get("strict_violations_total", 0),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_response_format_strict_repairs_attempted_total",
            "counter",
            "Strict json_schema repair retries attempted.",
            snap.get("strict_repairs_attempted_total", 0),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_response_format_strict_repairs_succeeded_total",
            "counter",
            "Strict json_schema repair retries that produced valid output.",
            snap.get("strict_repairs_succeeded_total", 0),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_response_format_strict_repairs_skipped_context_overflow_total",
            "counter",
            "Strict repair retries skipped due to context overflow.",
            snap.get("strict_repairs_skipped_context_overflow_total", 0),
        )
    )
    return lines


def _render_response_cache_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..cache.response_cache import get_response_cache

        stats = get_response_cache().stats.to_dict()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_hits_total",
                "counter",
                "Response cache hit count.",
                int(stats.get("hits", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_misses_total",
                "counter",
                "Response cache miss count.",
                int(stats.get("misses", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_evictions_total",
                "counter",
                "Response cache eviction count.",
                int(stats.get("evictions", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_hit_rate",
                "gauge",
                "Response cache hit rate (0-1).",
                float(stats.get("hit_rate", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_entries",
                "gauge",
                "Current number of cached responses.",
                int(stats.get("entry_count", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_response_cache_size_bytes",
                "gauge",
                "Total size of cached responses in bytes.",
                int(stats.get("size_bytes", 0)),
            )
        )
    except Exception as e:
        logger.debug("response cache metrics render error: %s", e)
    return lines


def _render_disconnect_metrics() -> list[str]:
    sm = get_server_metrics().to_dict()
    return _fmt_metric(
        "fusion_mlx_requests_cancelled_total",
        "counter",
        "Client-disconnected requests (streaming + non-stream)",
        sm["cancelled_requests"],
        None,
    )


def _iter_pool_schedulers():
    """Yield (engine, scheduler) pairs for every pool entry.

    Mirrors _render_queue_metrics' walk but yields the scheduler object so
    the routing-signal gauges can read queue contents (prompt tokens,
    arrival times) the aggregate counters do not carry. Read-only access
    to the scheduler's deque/dict attributes; never takes scheduler locks.
    """
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None:
        return
    entries = (
        pool.get_entries_snapshot()
        if callable(getattr(pool, "get_entries_snapshot", None))
        else getattr(pool, "_entries", {}).items()
    )
    for _mid, entry in entries:
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        sched = getattr(engine, "scheduler", None)
        if sched is None:
            sched = getattr(getattr(engine, "_engine", None), "scheduler", None)
            if sched is not None:
                sched = getattr(getattr(sched, "engine", None), "scheduler", None)
        if sched is not None:
            yield engine, sched


def _render_routing_signals() -> list[str]:
    """Issue #1958: decision-critical routing signals for the gateway.

    All gauges render with an explicit 0 / absent-series pattern when the
    underlying subsystem is not wired (standalone builds, cache disabled),
    so consumers never need presence checks.
    """
    lines: list[str] = []
    # 1. Memory pressure level (#1383): internal ok/soft/hard mapped to
    # normal/elevated/critical. One series per level, 1 on the active one.
    level = "normal"
    try:
        from ..server import _server_state

        enforcer = _server_state.get("process_memory_enforcer")
        if enforcer is not None:
            raw = (enforcer.get_status() or {}).get("pressure_level", "ok")
            level = {"ok": "normal", "soft": "elevated", "hard": "critical"}.get(
                raw, "normal"
            )
    except Exception:
        logger.debug("pressure level metric render error", exc_info=True)
    for lv in ("normal", "elevated", "critical"):
        lines.extend(
            _fmt_metric(
                "fusion_mlx_memory_pressure_level",
                "gauge",
                "Memory pressure level (#1383): 1 on the active level.",
                1.0 if lv == level else 0.0,
                {"level": lv},
            )
        )
    # 2. Queued prompt tokens: queue depth alone under-weights one 32K
    # request vs eight 256-token ones. Summed over waiting + prefilling.
    # 4. Head-of-line wait: current wait of each queued request (now -
    # arrival_time, monotonic), p50/p95 over the queue snapshot.
    queued_tokens = 0
    waits_ms: list[float] = []
    try:
        now = time.monotonic()
        for _engine, sched in _iter_pool_schedulers():
            for req in list(getattr(sched, "waiting", ()) or ()):
                queued_tokens += len(getattr(req, "prompt_token_ids", None) or [])
                arrival = getattr(req, "arrival_time", None)
                if arrival is not None:
                    waits_ms.append(max(0.0, (now - arrival) * 1000.0))
            for req in list(getattr(sched, "prefilling", ()) or ()):
                queued_tokens += len(getattr(req, "prompt_token_ids", None) or [])
    except Exception:
        logger.debug("queued prompt tokens render error", exc_info=True)
    lines.extend(
        _fmt_metric(
            "fusion_mlx_queued_prompt_tokens",
            "gauge",
            "Total prompt tokens waiting in scheduler queues (waiting + prefilling).",
            float(queued_tokens),
        )
    )
    waits_ms.sort()
    if waits_ms:
        # Nearest-rank: p95 of 4 samples must surface the oldest wait,
        # not the 3rd element (int-interpolation under-weights small n).
        p50 = waits_ms[max(0, math.ceil(0.50 * len(waits_ms)) - 1)]
        p95 = waits_ms[max(0, math.ceil(0.95 * len(waits_ms)) - 1)]
    else:
        p50 = 0.0
        p95 = 0.0
    lines.extend(
        _fmt_metric(
            "fusion_mlx_head_of_line_wait_ms",
            "gauge",
            "Current wait of queued requests (now - arrival), in milliseconds.",
            round(p50, 1),
            {"quantile": "0.5"},
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_head_of_line_wait_ms",
            "gauge",
            "Current wait of queued requests (now - arrival), in milliseconds.",
            round(p95, 1),
            {"quantile": "0.95"},
        )
    )
    # 3. Paged KV signals: hot-tier free blocks + cold-tier (SSD) usage.
    hot_free = 0
    cold_bytes = 0
    try:
        for _engine, sched in _iter_pool_schedulers():
            pcm = getattr(sched, "paged_cache_manager", None)
            if pcm is not None:
                stats = pcm.get_stats_snapshot()
                hot_free += int(
                    getattr(pcm.free_block_queue, "num_free_blocks", stats.free_blocks)
                )
            ssd = getattr(sched, "paged_ssd_cache_manager", None)
            if ssd is None:
                ssd = getattr(
                    getattr(sched, "block_aware_cache", None),
                    "paged_ssd_cache",
                    None,
                )
            if ssd is not None:
                tracked = getattr(ssd, "_tracked_ssd_size", None)
                if callable(tracked):
                    cold_bytes += int(tracked() or 0)
    except Exception:
        logger.debug("paged KV routing signals render error", exc_info=True)
    lines.extend(
        _fmt_metric(
            "fusion_mlx_kv_hot_blocks_free",
            "gauge",
            "Free blocks in the hot paged KV cache.",
            float(hot_free),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_kv_cold_tier_usage",
            "gauge",
            "Bytes stored in the cold (SSD) KV tier.",
            float(cold_bytes),
        )
    )
    # 5. Wired-limit ceiling: the limit metal_active/peak should be compared
    # against. Only set when FUSION_MLX_WIRED_LIMIT_MB was configured.
    wired_bytes = 0
    try:
        wired_mb = os.environ.get("FUSION_MLX_WIRED_LIMIT_MB", "")
        if wired_mb:
            wired_bytes = int(wired_mb) * 1024 * 1024
    except Exception:
        wired_bytes = 0
    lines.extend(
        _fmt_metric(
            "fusion_mlx_metal_wired_limit_bytes",
            "gauge",
            "Wired-memory ceiling configured for this process (0 = unset).",
            float(wired_bytes),
        )
    )
    return lines


# #1973: renderer-side sliding-window prefill throughput. The scheduler
# owns the monotonic total_prompt_tokens counter; the renderer samples it
# per scrape and differences across samples (same pattern as the swap
# rate). No scheduler hot-path edits. The window resets when the counter
# shrinks (engine reload) and the rate is omitted until two samples at
# least 1s apart exist, so the gateway never divides by a fake zero.
_PREFILL_RATE_LOCK = threading.Lock()
_PREFILL_RATE_SAMPLES: deque = deque()
_PREFILL_RATE_WINDOW_S = 60.0


def _update_prefill_rate(total_tokens: int) -> float | None:
    now = time.monotonic()
    with _PREFILL_RATE_LOCK:
        samples = _PREFILL_RATE_SAMPLES
        if samples and total_tokens < samples[-1][1]:
            samples.clear()
        samples.append((now, total_tokens))
        cutoff = now - _PREFILL_RATE_WINDOW_S
        while len(samples) > 1 and samples[1][0] < cutoff:
            samples.popleft()
        base_ts, base_tokens = samples[0]
        if now - base_ts < 1.0:
            return None
        return max(0.0, (total_tokens - base_tokens) / (now - base_ts))


def _reset_prefill_rate_for_tests() -> None:
    with _PREFILL_RATE_LOCK:
        _PREFILL_RATE_SAMPLES.clear()


def _render_queue_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        running = 0
        waiting = 0
        prefilling = 0  # OP-20 (#0907 audit): prefill queue depth
        max_batch = 0  # #1973: admission batch cap (0 = unset)
        prompt_total = 0  # #1973: prefill-rate numerator source
        if pool is not None:
            max_batch = int(getattr(pool, "max_concurrency", 0) or 0)
            entries = (
                pool.get_entries_snapshot()
                if callable(getattr(pool, "get_entries_snapshot", None))
                else getattr(pool, "_entries", {}).items()
            )
            for _mid, entry in entries:
                engine = getattr(entry, "engine", None)
                if engine is None:
                    continue
                # Prefer the lock-free snapshot: get_stats() walks into
                # scheduler.get_stats() → paged-cache block/free-queue
                # locks, which the executor thread holds for the whole of
                # a long prefill/decode step — rendering then blocked >10s
                # and /metrics 503'd whenever a big generation was active.
                get_snapshot = getattr(engine, "get_stats_snapshot", None)
                if callable(get_snapshot):
                    stats = get_snapshot() or {}
                    running += int(stats.get("num_running", 0))
                    waiting += int(stats.get("num_waiting", 0))
                    prefilling += int(stats.get("num_prefilling", 0))
                    prompt_total += int(stats.get("total_prompt_tokens", 0) or 0)
                    continue
                get_stats = getattr(engine, "get_stats", None)
                if callable(get_stats):
                    stats = get_stats() or {}
                    running += int(stats.get("num_running", 0))
                    waiting += int(stats.get("num_waiting", 0))
                    prefilling += int(stats.get("num_prefilling", 0))
                    prompt_total += int(stats.get("total_prompt_tokens", 0) or 0)
                else:
                    sched = getattr(engine, "scheduler", None)
                    if sched is None:
                        sched = getattr(
                            getattr(engine, "_engine", None), "scheduler", None
                        )
                        if sched is not None:
                            sched = getattr(
                                getattr(sched, "engine", None),
                                "scheduler",
                                None,
                            )
                    if sched is None:
                        continue
                    gs = getattr(sched, "get_stats", None)
                    if callable(gs):
                        stats = gs() or {}
                        running += int(stats.get("num_running", 0))
                        waiting += int(stats.get("num_waiting", 0))
                        prefilling += int(stats.get("num_prefilling", 0))
                        prompt_total += int(stats.get("total_prompt_tokens", 0) or 0)
                    else:
                        running += len(getattr(sched, "running", []) or [])
                        waiting += len(getattr(sched, "waiting", []) or [])
                        # OP-20: scheduler.prefilling is a deque of requests
                        # mid-prefill (lazily initialized; absent pre-first-step)
                        prefilling += len(getattr(sched, "prefilling", ()) or ())
                        prompt_total += int(
                            getattr(sched, "total_prompt_tokens", 0) or 0
                        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_requests_running",
                "gauge",
                "Currently running inference requests.",
                running,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_requests_waiting",
                "gauge",
                "Requests waiting in scheduler queues.",
                waiting,
            )
        )
        # OP-20 (#0907 audit): prefill queue depth — the admission cap
        # counts waiting+prefilling+running, so waiting alone hides
        # prefill pressure that is already admitted and consuming KV.
        lines.extend(
            _fmt_metric(
                "fusion_mlx_requests_prefilling",
                "gauge",
                "Requests mid-prefill in scheduler queues.",
                prefilling,
            )
        )
        # #1973: concurrency-side gauges for gateway admission scoring.
        # running_batch_size / waiting_queue_len are explicit aliases of
        # the request-count gauges above under the names the gateway
        # collector parses; max_batch_size is the pool admission cap.
        lines.extend(
            _fmt_metric(
                "fusion_mlx_running_batch_size",
                "gauge",
                "Batch slots occupied by running requests across engines.",
                running,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_max_batch_size",
                "gauge",
                "Configured admission batch cap (0 = unset).",
                max_batch,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_waiting_queue_len",
                "gauge",
                "Requests waiting in scheduler queues (gateway alias).",
                waiting,
            )
        )
        prefill_rate = _update_prefill_rate(prompt_total)
        if prefill_rate is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_estimated_prefill_tokens_per_sec",
                    "gauge",
                    "Sliding-window prefill throughput: prompt tokens "
                    "admitted per second over the last 60s of scrapes.",
                    round(prefill_rate, 1),
                )
            )
    except Exception:
        logger.debug("queue metrics render error", exc_info=True)
    # #1943: in-process training jobs holding a memory lease (the #1911
    # lease plane counts them via acquire/heartbeat/release). Rendered as
    # an explicit 0 when the lease plane is not wired (standalone builds,
    # tests) so dashboards never gap on the series.
    training_active = 0
    try:
        from ..admin.memory_lease import MANAGER as _lease_manager

        training_active = int(_lease_manager.active_count())
    except Exception:
        logger.debug("lease-plane training gauge unavailable", exc_info=True)
    lines.extend(
        _fmt_metric(
            "fusion_mlx_training_active",
            "gauge",
            "In-process training jobs holding a memory lease.",
            training_active,
        )
    )
    # #1999 slice 1: per-session agent trajectory accounting. Long-horizon
    # tool-using sessions keep the majority of resident context as
    # trajectory + observation tokens; these gauges make them visible to
    # pressure accounting the way #1943 made training jobs visible. An
    # explicit 0 when the registry is empty so the series never gaps.
    try:
        from ..service.trajectory_pressure import REGISTRY as _traj_registry

        _traj = _traj_registry.snapshot()
    except Exception:
        logger.debug("trajectory pressure registry unavailable", exc_info=True)
        _traj = {}
    lines.extend(
        _fmt_metric(
            "fusion_mlx_agent_trajectory_sessions",
            "gauge",
            "Active agent sessions tracked by the #1999 trajectory registry.",
            int(_traj.get("sessions", 0)),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_agent_trajectory_output_tokens_total",
            "gauge",
            "Sum of completion tokens across tracked agent sessions (#1999).",
            int(_traj.get("output_tokens_total", 0)),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_agent_trajectory_tool_tokens_total",
            "gauge",
            "Completion tokens emitted on tool-call turns (#1999): the "
            "serving-side observation-driven share.",
            int(_traj.get("tool_turn_tokens_total", 0)),
        )
    )
    lines.extend(
        _fmt_metric(
            "fusion_mlx_agent_trajectory_tool_share",
            "gauge",
            "tool_turn_tokens_total / output_tokens_total across tracked "
            "sessions (#1999); 0 when no output.",
            round(float(_traj.get("tool_share", 0.0)), 6),
        )
    )
    # #1975: fencing-token rejections on lease-guarded mutations (adapter
    # hot-load/unload). A nonzero value means a holder whose lease died
    # kept mutating state and was refused — fail-closed worked.
    fencing_rejected = 0
    try:
        from ..admin.memory_lease import MANAGER as _lease_manager

        fencing_rejected = int(getattr(_lease_manager, "fencing_rejections_total", 0))
    except Exception:
        logger.debug("lease-plane fencing counter unavailable", exc_info=True)
    lines.extend(
        _fmt_metric(
            "fusion_mlx_lease_fencing_rejections_total",
            "counter",
            "Adapter hot-load/unload requests rejected by lease fencing checks.",
            fencing_rejected,
        )
    )
    return lines


def _render_swap_metrics() -> list[str]:
    # #1296: swap pressure for the monitor capacity gauge. psutil is the
    # source; when it is unavailable every field is None and the family is
    # omitted rather than rendered as a fake zero. The rate is null on the
    # first scrape of a process (needs two samples).
    lines: list[str] = []
    try:
        from ..utils.swap_stats import sample_swap

        snap = sample_swap()
        rows = (
            (
                "fusion_mlx_swap_total_bytes",
                "Total swap space in bytes.",
                snap.get("swap_total_bytes"),
            ),
            (
                "fusion_mlx_swap_used_bytes",
                "Swap space currently in use in bytes.",
                snap.get("swap_used_bytes"),
            ),
            (
                "fusion_mlx_swap_free_bytes",
                "Swap space currently free in bytes.",
                snap.get("swap_free_bytes"),
            ),
            (
                "fusion_mlx_swap_percent",
                "Swap used as a percentage of total swap.",
                snap.get("swap_percent"),
            ),
        )
        for name, help_text, value in rows:
            if value is None:
                continue
            lines.extend(_fmt_metric(name, "gauge", help_text, float(value)))
        rate = snap.get("swap_rate_bytes_per_second")
        if rate is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_swap_rate_bytes_per_second",
                    "gauge",
                    "Swap page-in + page-out rate in bytes/second between scrapes.",
                    round(float(rate), 3),
                )
            )
        else:
            logger.debug("swap rate unavailable (no prior sample); omitted")
    except Exception:
        logger.debug("swap metrics render error", exc_info=True)
    return lines


def _render_model_residency_metrics() -> list[str]:
    # #1296: per-model residency duration for the monitor table. Only
    # loaded entries with a known loaded_at render; unknown load times are
    # omitted instead of guessed.
    lines: list[str] = []
    try:
        import time

        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        if pool is None:
            return lines
        now = time.time()
        # Use the bounded public snapshot, never pool loading/discovery locks.
        if callable(getattr(pool, "get_entries_snapshot", None)):
            entries = sorted(pool.get_entries_snapshot())
        else:
            entries = sorted((getattr(pool, "_entries", {}) or {}).items())
        for mid, ent in entries:
            if getattr(ent, "engine", None) is None:
                continue
            loaded_at = float(getattr(ent, "loaded_at", 0.0) or 0.0)
            if loaded_at <= 0:
                continue
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_model_resident_seconds",
                    "gauge",
                    "Seconds since the model engine was loaded into the pool.",
                    round(max(0.0, now - loaded_at), 1),
                    {"model": str(mid)},
                )
            )
    except Exception:
        logger.debug("model residency metrics render error", exc_info=True)
    return lines


def _render_uptime_metal() -> list[str]:
    lines: list[str] = []
    try:
        m = get_server_metrics().to_dict()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_uptime_seconds",
                "gauge",
                "Process uptime in seconds.",
                float(m.get("uptime_seconds", 0)),
            )
        )
    except Exception:
        logger.debug("uptime metric render error", exc_info=True)
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_metal_active_bytes",
                    "gauge",
                    "MLX Metal active memory in bytes.",
                    int(mx.get_active_memory() or 0),
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_metal_cache_bytes",
                    "gauge",
                    "MLX Metal cache memory in bytes.",
                    int(mx.get_cache_memory() or 0),
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_metal_peak_bytes",
                    "gauge",
                    "MLX Metal peak memory in bytes.",
                    int(mx.get_peak_memory() or 0),
                )
            )
    except Exception:
        logger.debug("mlx memory metrics unavailable", exc_info=True)
    # O3.3 (optimization-0914 item 15): phys_footprint + fragmentation ratio.
    # Fragmentation = (phys_footprint - mlx_active - mlx_cache) / phys_footprint.
    # High ratio (>30%) signals Python/unmapped overhead or allocator
    # fragmentation — triggers a protected clear_cache when observed.
    try:
        from ..utils.proc_memory import get_phys_footprint

        phys = get_phys_footprint()
        if phys > 0:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_phys_footprint_bytes",
                    "gauge",
                    "Process physical footprint (mach phys_footprint) in bytes.",
                    int(phys),
                )
            )
            mlx_active = 0
            mlx_cache = 0
            try:
                import mlx.core as mx

                if mx.metal.is_available():
                    mlx_active = int(mx.get_active_memory() or 0)
                    mlx_cache = int(mx.get_cache_memory() or 0)
            except Exception:
                pass
            overhead = max(0, phys - mlx_active - mlx_cache)
            frag_ratio = overhead / phys if phys > 0 else 0.0
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_memory_fragmentation_ratio",
                    "gauge",
                    "Memory fragmentation ratio: (phys_footprint - mlx_active - mlx_cache) / phys_footprint.",
                    round(frag_ratio, 4),
                )
            )
            # Require MLX to actually hold memory before calling the rest
            # "fragmentation": a freshly started process reports a ~1 GB
            # footprint with ~0 active bytes, which is 100% by the formula and
            # says nothing about fragmentation.
            if frag_ratio > 0.30 and mlx_active >= _FRAG_MIN_ACTIVE_BYTES:
                global _last_frag_warning_at
                now = time.monotonic()
                with _frag_warn_lock:
                    due = now - _last_frag_warning_at >= _FRAG_WARN_INTERVAL_S
                    if due:
                        _last_frag_warning_at = now
                if due:
                    logger.warning(
                        "High memory fragmentation: %.1f%% (phys=%d active=%d cache=%d overhead=%d)",
                        frag_ratio * 100,
                        phys,
                        mlx_active,
                        mlx_cache,
                        overhead,
                    )
    except Exception:
        logger.debug("phys_footprint/fragmentation metrics unavailable", exc_info=True)
    return lines


def _render_kv_checkpoint_metrics() -> list[str]:
    lines: list[str] = []
    try:
        import fusion_mlx.runtime.disk_kv_checkpoint as dkc

        stats = dkc.get_stats()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_kv_checkpoint_writes_total",
                "counter",
                "Disk KV-cache checkpoints written.",
                int(stats.get("writes", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_kv_checkpoint_loads_total",
                "counter",
                "Disk KV-cache checkpoints loaded.",
                int(stats.get("loads", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_kv_checkpoint_bytes_total",
                "counter",
                "Total bytes of disk KV-cache checkpoints.",
                int(stats.get("bytes", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_kv_checkpoint_evictions_total",
                "counter",
                "Disk KV-cache checkpoints evicted by cap enforcement.",
                int(stats.get("evictions", 0)),
            )
        )
    except Exception:
        logger.debug("kv checkpoint metrics render error", exc_info=True)
    return lines


def _render_ubc_metrics() -> list[str]:
    lines: list[str] = []
    try:
        import fusion_mlx.runtime.ubc_evict as ubc_mod

        lines.extend(ubc_mod.render_prometheus_lines())
        snap = ubc_mod.snapshot()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_ubc_evict_calls_total",
                "counter",
                "UBC eviction pass invocations.",
                int(snap.get("ubc_evict_calls_total", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_ubc_evict_failed_total",
                "counter",
                "UBC eviction pass failures (msync/msync-invalidate errors).",
                int(snap.get("ubc_evict_failed_total", 0)),
            )
        )
    except Exception:
        logger.debug("ubc metrics render error", exc_info=True)
    return lines


def _render_radix_cache_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..cache.radix_diffusion_cache import all_cache_stats

        for entry in all_cache_stats():
            name = entry.get("name") or "unknown"
            labels = {"cache": name}
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_hits_total",
                    "counter",
                    "Diffusion radix-cache hits.",
                    int(entry.get("hits", 0)),
                    labels,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_misses_total",
                    "counter",
                    "Diffusion radix-cache misses.",
                    int(entry.get("misses", 0)),
                    labels,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_evictions_total",
                    "counter",
                    "Diffusion radix-cache evictions.",
                    int(entry.get("evictions", 0)),
                    labels,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_insertions_total",
                    "counter",
                    "Diffusion radix-cache insertions.",
                    int(entry.get("insertions", 0)),
                    labels,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_leaf_count",
                    "gauge",
                    "Diffusion radix-cache live leaf nodes.",
                    int(entry.get("leaf_count", 0)),
                    labels,
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_radix_cache_bytes",
                    "gauge",
                    "Diffusion radix-cache estimated bytes.",
                    int(entry.get("total_bytes", 0)),
                    labels,
                )
            )
    except Exception:
        logger.debug("radix cache metrics render error", exc_info=True)
    return lines


class SchedulerCounterCarry:
    # #2138: scheduler step-profile counters are cumulative per scheduler
    # instance. Engine unload/reload (memory-pressure eviction, admin
    # unload) replaces the instance and its counters restart at zero, so
    # rendered "counter" series would silently drop everything the dead
    # instance accumulated unless a scrape happened to observe it. This
    # carry keeps per-(engine, metric) monotonic totals across such resets:
    # whenever a rendered value decreases, the previous value is folded
    # into a carry added to all later readings.
    def __init__(self) -> None:
        self._carry: dict[str, dict[str, float]] = {}
        self._last: dict[str, dict[str, float]] = {}

    def report(self, engine: str, metric: str, current: float) -> float:
        if current is None or not math.isfinite(current) or current < 0.0:
            current = 0.0
        carry_for_engine = self._carry.setdefault(engine, {})
        last_for_engine = self._last.setdefault(engine, {})
        last = last_for_engine.get(metric)
        if last is not None and current < last:
            carry_for_engine[metric] = carry_for_engine.get(metric, 0.0) + last
        last_for_engine[metric] = current
        return carry_for_engine.get(metric, 0.0) + current


_SCHED_COUNTER_CARRY = SchedulerCounterCarry()


def _render_prefix_cache_metrics() -> list[str]:
    # OP-19 (#0907 audit): prefix/radix/response cache hit rates were not
    # exposed for the block-aware prefix cache (the hottest layer for LLM
    # inference). Response + diffusion-radix already render; this covers
    # the per-engine block-aware prefix cache via scheduler.get_ssd_cache_stats.
    lines: list[str] = []
    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        if pool is not None:
            seen = 0
            entries = (
                pool.get_entries_snapshot()
                if callable(getattr(pool, "get_entries_snapshot", None))
                else getattr(pool, "_entries", {}).items()
            )
            for _mid, entry in entries:
                engine = getattr(entry, "engine", None)
                if engine is None:
                    continue
                # Resolve through the pool's own helper: batched engines
                # nest the scheduler at engine._engine.engine.scheduler.
                try:
                    from ..pool.engine_pool import EnginePool

                    sched = EnginePool._resolve_scheduler_from_engine(engine)
                except Exception:
                    sched = getattr(engine, "scheduler", None)
                if sched is None:
                    continue
                get_cache_stats = getattr(sched, "get_ssd_cache_stats_snapshot", None)
                if not callable(get_cache_stats):
                    get_cache_stats = getattr(sched, "get_ssd_cache_stats", None)
                if not callable(get_cache_stats):
                    continue
                cstats = get_cache_stats() or {}
                labels = {"engine": str(_mid)}
                # P1-3 profiling baseline: aggregated pure-decode step wall
                # time (see scheduler _step_profile). Rendered independently
                # of prefix_cache presence — every engine with a scheduler
                # reports decode steps even without a block-aware cache.
                prof = cstats.get("step_profile")
                if isinstance(prof, dict) and prof.get("decode_steps"):
                    # #2138: route every counter through the carry so engine
                    # reload resets never drop accumulated totals.
                    steps = int(
                        _SCHED_COUNTER_CARRY.report(
                            str(_mid), "decode_steps", float(prof["decode_steps"])
                        )
                    )
                    wall = _SCHED_COUNTER_CARRY.report(
                        str(_mid),
                        "decode_wall_s",
                        float(prof.get("decode_wall_s", 0.0)),
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_sched_decode_steps_total",
                            "counter",
                            "Pure-decode scheduler steps.",
                            steps,
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_sched_decode_wall_seconds",
                            "counter",
                            "Total pure-decode step wall time.",
                            wall,
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_sched_decode_wall_ms_avg",
                            "gauge",
                            "Mean pure-decode step wall time in ms.",
                            wall / steps * 1000.0,
                            labels,
                        )
                    )
                # #2037: prefill/decode interference series. Rendered off
                # the same profile dict; emitted independently of the
                # pure-decode block so prefill-only engines still report.
                if isinstance(prof, dict):
                    chunks = int(
                        _SCHED_COUNTER_CARRY.report(
                            str(_mid),
                            "prefill_chunks",
                            float(prof.get("prefill_chunks", 0)),
                        )
                    )
                    if chunks:
                        prefill_wall = _SCHED_COUNTER_CARRY.report(
                            str(_mid),
                            "prefill_wall_s",
                            float(prof.get("prefill_wall_s", 0.0)),
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_sched_prefill_chunks_total",
                                "counter",
                                "Executed chunked-prefill chunks.",
                                chunks,
                                labels,
                            )
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_sched_prefill_tokens_total",
                                "counter",
                                "Prefill tokens processed in chunks.",
                                int(
                                    _SCHED_COUNTER_CARRY.report(
                                        str(_mid),
                                        "prefill_tokens",
                                        float(prof.get("prefill_tokens", 0)),
                                    )
                                ),
                                labels,
                            )
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_sched_prefill_wall_seconds",
                                "counter",
                                "Total chunked-prefill wall time.",
                                prefill_wall,
                                labels,
                            )
                        )
                    mixed_steps = int(
                        _SCHED_COUNTER_CARRY.report(
                            str(_mid),
                            "mixed_steps",
                            float(prof.get("mixed_steps", 0)),
                        )
                    )
                    if mixed_steps:
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_sched_mixed_steps_total",
                                "counter",
                                "Steps whose decode advance shared the step with executed prefill chunks.",
                                mixed_steps,
                                labels,
                            )
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_sched_decode_delayed_wall_seconds",
                                "counter",
                                "Decode wall time on mixed (prefill-contaminated) steps.",
                                _SCHED_COUNTER_CARRY.report(
                                    str(_mid),
                                    "decode_delayed_wall_s",
                                    float(prof.get("decode_delayed_wall_s", 0.0)),
                                ),
                                labels,
                            )
                        )
                if isinstance(prof, dict) and prof.get("mixed_merges"):
                    steps = int(
                        _SCHED_COUNTER_CARRY.report(
                            str(_mid),
                            "mixed_merges",
                            float(prof["mixed_merges"]),
                        )
                    )
                    mixed_metrics = (
                        (
                            "fusion_mlx_sched_mixed_merges_total",
                            "counter",
                            "Mixed prefill/decode merged forwards.",
                            steps,
                        ),
                        (
                            "fusion_mlx_sched_mixed_wall_seconds",
                            "counter",
                            "Total mixed prefill/decode step wall time.",
                            _SCHED_COUNTER_CARRY.report(
                                str(_mid),
                                "mixed_wall_s",
                                float(prof.get("mixed_wall_s", 0.0)),
                            ),
                        ),
                        (
                            "fusion_mlx_sched_mixed_prefill_tokens_total",
                            "counter",
                            "Prefill tokens executed in mixed forwards.",
                            int(
                                _SCHED_COUNTER_CARRY.report(
                                    str(_mid),
                                    "mixed_prefill_tokens",
                                    float(prof.get("mixed_prefill_tokens", 0)),
                                )
                            ),
                        ),
                        (
                            "fusion_mlx_sched_mixed_prefill_wall_seconds",
                            "counter",
                            "Wall time of mixed prefill forwards.",
                            _SCHED_COUNTER_CARRY.report(
                                str(_mid),
                                "mixed_prefill_wall_s",
                                float(prof.get("mixed_prefill_wall_s", 0.0)),
                            ),
                        ),
                        (
                            "fusion_mlx_sched_mixed_decode_delay_seconds",
                            "counter",
                            "Decode delay attributable to mixed prefill forwards.",
                            _SCHED_COUNTER_CARRY.report(
                                str(_mid),
                                "mixed_decode_delay_s",
                                float(prof.get("mixed_decode_delay_s", 0.0)),
                            ),
                        ),
                    )
                    for name, kind, help_text, value in mixed_metrics:
                        lines.extend(_fmt_metric(name, kind, help_text, value, labels))
                if isinstance(prof, dict) and prof.get("mixed_declines"):
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_sched_mixed_declines_total",
                            "counter",
                            "Mixed prefill merges declined by the cost gate or guards.",
                            int(
                                _SCHED_COUNTER_CARRY.report(
                                    str(_mid),
                                    "mixed_declines",
                                    float(prof["mixed_declines"]),
                                )
                            ),
                            labels,
                        )
                    )
                # P0 loss ledger (#2185): pressure-evicted prefix refetch
                # accounting, rendered independently of prefix_cache presence.
                counters = cstats.get("cache_counters")
                if isinstance(counters, dict):
                    refetch_count = _SCHED_COUNTER_CARRY.report(
                        str(_mid),
                        "evicted_refetch_count",
                        float(counters.get("evicted_refetch_count", 0) or 0),
                    )
                    refetch_tokens = _SCHED_COUNTER_CARRY.report(
                        str(_mid),
                        "evicted_refetch_tokens",
                        float(counters.get("evicted_refetch_tokens", 0) or 0),
                    )
                    refetch_ms = _SCHED_COUNTER_CARRY.report(
                        str(_mid),
                        "evicted_refetch_latency_ms_sum",
                        float(counters.get("evicted_refetch_latency_ms_sum", 0) or 0),
                    )
                    if refetch_count or refetch_tokens:
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_paged_cache_evicted_refetch_count_total",
                                "counter",
                                "Prefix blocks refetched after pressure eviction.",
                                int(refetch_count),
                                labels,
                            )
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_paged_cache_evicted_refetch_tokens_total",
                                "counter",
                                "Tokens reprefilled for prefixes refetched after eviction.",
                                int(refetch_tokens),
                                labels,
                            )
                        )
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_paged_cache_evicted_refetch_latency_ms_sum",
                                "counter",
                                "Cumulative eviction-to-refetch latency in ms.",
                                refetch_ms,
                                labels,
                            )
                        )
                pc = cstats.get("prefix_cache")
                if not isinstance(pc, dict):
                    continue
                seen += 1
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_prefix_cache_hits_total",
                        "counter",
                        "Block-aware prefix cache hits.",
                        int(pc.get("hits", 0)),
                        labels,
                    )
                )
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_prefix_cache_misses_total",
                        "counter",
                        "Block-aware prefix cache misses.",
                        int(pc.get("misses", 0)),
                        labels,
                    )
                )
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_prefix_cache_hit_rate",
                        "gauge",
                        "Block-aware prefix cache hit rate (0-1).",
                        float(pc.get("hit_rate", 0.0)),
                        labels,
                    )
                )
                # R10-D/R12-T1 persistence integrity counters — rendered
                # only when the stats payload carries them so unrelated
                # cache backends don't emit zero rows.
                if "save_drift_drops" in pc:
                    lines.extend(
                        _fmt_metric(
                            "rapid_mlx_prefix_cache_save_drift_drops_total",
                            "counter",
                            "Entries dropped by the save-side post-write "
                            "self-verify pass.",
                            int(pc.get("save_drift_drops", 0)),
                            labels,
                        )
                    )
                if "load_skipped" in pc:
                    lines.extend(
                        _fmt_metric(
                            "rapid_mlx_prefix_cache_load_skipped_total",
                            "counter",
                            "Disk-cache entries skipped as corrupt on load.",
                            int(pc.get("load_skipped", 0)),
                            labels,
                        )
                    )
                pinned = pc.get("pinned")
                if isinstance(pinned, dict):
                    for field, label in (
                        ("count", "prefixes"),
                        ("blocks", "blocks"),
                        ("tokens", "tokens"),
                    ):
                        lines.extend(
                            _fmt_metric(
                                f"fusion_mlx_prefix_pinned_{field}",
                                "gauge",
                                f"Explicitly retained {label} (no prefix_id labels).",
                                int(pinned.get(field, 0)),
                                labels,
                            )
                        )
                # D2.1: tiered cache coordinator stats (hot/cold/demote/promote).
                tc = cstats.get("tiered")
                if isinstance(tc, dict):
                    t = (
                        tc.get("tiered", {})
                        if isinstance(tc.get("tiered"), dict)
                        else {}
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_tiered_hot_hits_total",
                            "counter",
                            "Tiered cache hot-layer hits.",
                            int(t.get("hot_hits", 0)),
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_tiered_cold_hits_total",
                            "counter",
                            "Tiered cache cold-layer hits.",
                            int(t.get("cold_hits", 0)),
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_tiered_demotions_total",
                            "counter",
                            "Blocks demoted hot->cold.",
                            int(t.get("demotions", 0)),
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_tiered_promotions_total",
                            "counter",
                            "Blocks promoted cold->hot.",
                            int(t.get("promotions", 0)),
                            labels,
                        )
                    )
                # D2.2: radix prefix-cache lookup p50/p99 latency (seconds).
                p50 = pc.get("lookup_p50_seconds")
                p99 = pc.get("lookup_p99_seconds")
                if p50 is not None:
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_prefix_lookup_p50_seconds",
                            "gauge",
                            "Prefix cache lookup p50 latency (seconds).",
                            float(p50),
                            labels,
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_prefix_lookup_p99_seconds",
                            "gauge",
                            "Prefix cache lookup p99 latency (seconds).",
                            float(p99),
                            labels,
                        )
                    )
                # O2.1: pinned block count.
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_prefix_pinned_blocks",
                        "gauge",
                        "Pinned KV blocks immune to LRU eviction.",
                        int(pc.get("pinned_blocks", 0)),
                        labels,
                    )
                )
                # O2.2: bucketed hit rates by prefix length.
                buckets = pc.get("hit_buckets")
                if isinstance(buckets, dict):
                    for bname, bstats in buckets.items():
                        if not isinstance(bstats, dict):
                            continue
                        blabels = {**labels, "bucket": bname}
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_prefix_bucket_hit_rate",
                                "gauge",
                                "Prefix cache hit rate by prefix-length bucket.",
                                float(bstats.get("hit_rate", 0.0)),
                                blabels,
                            )
                        )
            if seen:
                logger.debug("prefix cache metrics rendered for %d engine(s)", seen)
    except Exception:
        # Fail visibly: a dead prefix-cache renderer must not be silent at
        # the default INFO level (this hid a structurally dead renderer).
        logger.warning("prefix cache metrics render error", exc_info=True)
    return lines


def _render_multimodal_metrics() -> list[str]:
    lines: list[str] = []
    try:
        m = get_server_metrics().to_dict()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_video_requests_total",
                "counter",
                "Video generation inference requests.",
                int(m.get("video_requests", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_image_generation_requests_total",
                "counter",
                "Image generation inference requests.",
                int(m.get("image_generation_requests", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_vision_requests_total",
                "counter",
                "Vision (image-input) inference requests.",
                int(m.get("vision_requests", 0)),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_audio_requests_total",
                "counter",
                "Audio (STT/TTS) inference requests.",
                int(m.get("audio_requests", 0)),
            )
        )
    except Exception:
        logger.debug("multimodal metrics render error", exc_info=True)
    return lines


def _render_paged_kv_metrics() -> list[str]:
    lines: list[str] = []
    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        total_blocks = 0
        allocated_blocks = 0
        free_blocks = 0
        shared_blocks = 0
        total_tokens_cached = 0
        cow_copies = 0
        if pool is not None:
            entries = (
                pool.get_entries_snapshot()
                if callable(getattr(pool, "get_entries_snapshot", None))
                else getattr(pool, "_entries", {}).items()
            )
            for _mid, entry in entries:
                engine = getattr(entry, "engine", None)
                if engine is None:
                    continue
                sched = getattr(engine, "scheduler", None)
                if sched is None:
                    core = getattr(engine, "_engine", None)
                    core = getattr(core, "engine", None)
                    sched = getattr(core, "scheduler", None)
                if sched is None:
                    continue
                bac = getattr(sched, "block_aware_cache", None)
                if bac is None:
                    continue
                pc = getattr(bac, "paged_cache", None)
                if pc is None:
                    continue
                get_stats = getattr(pc, "get_stats_snapshot", None)
                if not callable(get_stats):
                    get_stats = getattr(pc, "get_stats", None)
                if not callable(get_stats):
                    continue
                ps = get_stats()
                total_blocks += int(getattr(ps, "total_blocks", 0))
                allocated_blocks += int(getattr(ps, "allocated_blocks", 0))
                free_blocks += int(getattr(ps, "free_blocks", 0))
                shared_blocks += int(getattr(ps, "shared_blocks", 0))
                total_tokens_cached += int(getattr(ps, "total_tokens_cached", 0))
                cow_copies += int(getattr(ps, "cow_copies", 0))
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_total_blocks",
                "gauge",
                "Paged KV-cache total block capacity.",
                total_blocks,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_allocated_blocks",
                "gauge",
                "Paged KV-cache allocated blocks.",
                allocated_blocks,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_free_blocks",
                "gauge",
                "Paged KV-cache free blocks.",
                free_blocks,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_shared_blocks",
                "gauge",
                "Paged KV-cache blocks shared (ref_count > 1).",
                shared_blocks,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_tokens_cached_total",
                "counter",
                "Paged KV-cache total tokens cached (cumulative).",
                total_tokens_cached,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_cow_copies_total",
                "counter",
                "Paged KV-cache copy-on-write copies (cumulative).",
                cow_copies,
            )
        )
        utilization = allocated_blocks / total_blocks if total_blocks > 0 else 0.0
        lines.extend(
            _fmt_metric(
                "fusion_mlx_paged_kv_utilization",
                "gauge",
                "Paged KV-cache utilization (allocated/total, 0-1).",
                round(float(utilization), 4),
            )
        )
    except Exception:
        logger.debug("paged kv metrics render error", exc_info=True)
    return lines


def _render_spec_decode_metrics() -> list[str]:
    # #802: expose speculative-decoding draft accept rate per strategy so an
    # operator can tell whether --enable-dspark / --enable-dflash2 is actually
    # helping (a low accept rate means the draft model wastes compute).
    # DFlash + DFly each keep a module-global accept counter with a
    # snapshot() that yields accepted/drafted; MTP keeps a per-model
    # DepthController but does not export a direct accept count, so it is
    # surfaced via round_count + park_count (scale) only. Each strategy is
    # guarded by a try/except so a strategy whose package is absent (extra
    # not installed) degrades to absence rather than breaking /metrics.
    lines: list[str] = []
    _HELP = "Speculative-decoding draft tokens accepted (cumulative)."
    _RATE_HELP = "Speculative-decoding draft accept rate (0-1, accepted/drafted)."
    try:
        try:
            from ..speculative.dflash import get_global_counter as _dflash_ctr

            snap = _dflash_ctr().snapshot()
            # DFlash block-diffusion: attempts = draft blocks proposed,
            # accepts = blocks whose draft was accepted, accept_ratio =
            # accepts/attempts. tokens_saved is the wall-clock win.
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_accepted_total",
                    "counter",
                    _HELP,
                    int(snap.accepts),
                    {"strategy": "dflash2"},
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_drafted_total",
                    "counter",
                    "Speculative-decoding draft tokens proposed (cumulative).",
                    int(snap.attempts),
                    {"strategy": "dflash2"},
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_accept_rate",
                    "gauge",
                    _RATE_HELP,
                    round(float(snap.accept_ratio), 6),
                    {"strategy": "dflash2"},
                )
            )
        except Exception:
            logger.debug("dflash2 spec-decode metrics render error", exc_info=True)
        try:
            from ..speculative.dfly.accept_counter import (
                get_global_counter as _dfly_ctr,
            )

            snap = _dfly_ctr().snapshot()
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_accepted_total",
                    "counter",
                    _HELP,
                    int(snap.accepted),
                    {"strategy": "dspark"},
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_drafted_total",
                    "counter",
                    "Speculative-decoding draft tokens proposed (cumulative).",
                    int(snap.drafted),
                    {"strategy": "dspark"},
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_accept_rate",
                    "gauge",
                    _RATE_HELP,
                    round(float(snap.accept_rate), 6),
                    {"strategy": "dspark"},
                )
            )
        except Exception:
            logger.debug("dspark spec-decode metrics render error", exc_info=True)
        try:
            from ..speculative.mtp.draft_k_controller_v2 import sum_across_controllers

            round_total, park_total, _k_hist = sum_across_controllers()
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_rounds_total",
                    "counter",
                    "MTP speculative-decoding rounds (cumulative, all models).",
                    int(round_total),
                    {"strategy": "mtp"},
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_spec_decode_park_rounds_total",
                    "counter",
                    "MTP speculative-decoding rounds that parked (k=0, no draft).",
                    int(park_total),
                    {"strategy": "mtp"},
                )
            )
        except Exception:
            logger.debug("mtp spec-decode metrics render error", exc_info=True)
        try:
            # #1528: native MTP (vendored mlx_lm_mtp patch) singleton-path
            # counters. acceptance_length = accepted/verifies + 1 is the
            # secondary metric fusion-bench sweeps on.
            from ..patches.mlx_lm_mtp.batch_generator import (
                snapshot_native_mtp_stats as _mtp_native_snap,
            )

            snap = _mtp_native_snap()
            verifies = int(snap.get("verifies", 0))
            accepted = int(snap.get("accepted", 0))
            drafted = int(snap.get("drafted", 0))
            if verifies > 0:
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_spec_decode_accepted_total",
                        "counter",
                        _HELP,
                        accepted,
                        {"strategy": "mtp_native"},
                    )
                )
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_spec_decode_drafted_total",
                        "counter",
                        "Speculative-decoding draft tokens proposed (cumulative).",
                        drafted,
                        {"strategy": "mtp_native"},
                    )
                )
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_spec_decode_accept_rate",
                        "gauge",
                        _RATE_HELP,
                        round(accepted / drafted, 6) if drafted else 0.0,
                        {"strategy": "mtp_native"},
                    )
                )
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_spec_decode_acceptance_length",
                        "gauge",
                        "Average tokens committed per verify cycle "
                        "(accepted/verifies + 1).",
                        round(accepted / verifies + 1, 4),
                        {"strategy": "mtp_native"},
                    )
                )
        except Exception:
            logger.debug("mtp_native spec-decode metrics render error", exc_info=True)
        try:
            # #1610: bucketed acceptance per (method, output-length bucket).
            # Empty windows yield no series, matching the sparse-counter
            # convention (absent series, not a misleading 0 gauge).
            from ..speculative.accept_buckets import get_accept_buckets

            export = get_accept_buckets().export()
            for method, buckets in export["buckets"].items():
                for label, cells in buckets.items():
                    for dtype, cell in cells.items():
                        if cell.get("rate") is None:
                            continue
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_spec_decode_bucket_accept_rate",
                                "gauge",
                                "Speculative-decoding accept rate within an "
                                "output-length bucket (0-1, rolling window).",
                                round(float(cell["rate"]), 6),
                                {
                                    "method": method,
                                    "bucket": label,
                                    "dtype": dtype,
                                },
                            )
                        )
        except Exception:
            logger.debug(
                "accept-bucket spec-decode metrics render error", exc_info=True
            )
        try:
            # Gate-3 telemetry (#1782): serve-path self-contained DSpark
            # cycles (external dspark + Inkling-2 bundled drafter). Per-step
            # accept histogram separates spec cycles from plain scheduler
            # steps; spec_tokens vs the response completion_tokens gives the
            # plain-token share per request.
            from ..server import _server_state

            pool = _server_state.get("engine_pool")
            entries = (
                pool.get_entries_snapshot()
                if callable(getattr(pool, "get_entries_snapshot", None))
                else getattr(pool, "_entries", {}).items()
            )
            for _mid, entry in entries:
                core = getattr(getattr(entry, "engine", None), "engine", None)
                scheduler = getattr(core, "scheduler", None)
                for attr, strategy in (
                    ("_dspark_spec_state", "dspark_serve"),
                    ("_inkling2_dspark_state", "inkling2_serve"),
                ):
                    state = getattr(scheduler, attr, None) if scheduler else None
                    if state is None:
                        continue
                    stats = state.get_stats()
                    if int(stats.get("spec_steps", 0)) == 0:
                        continue
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_spec_decode_cycles_total",
                            "counter",
                            "Self-contained spec-decode scheduler steps (cumulative).",
                            int(stats["spec_steps"]),
                            {"strategy": strategy},
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_spec_decode_accepted_total",
                            "counter",
                            _HELP,
                            int(stats["draft_accepted"]),
                            {"strategy": strategy},
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_spec_decode_drafted_total",
                            "counter",
                            "Speculative-decoding draft tokens proposed "
                            "(cumulative, block_size-estimated).",
                            int(stats["draft_proposed"]),
                            {"strategy": strategy},
                        )
                    )
                    lines.extend(
                        _fmt_metric(
                            "fusion_mlx_spec_decode_accept_rate",
                            "gauge",
                            _RATE_HELP,
                            round(float(stats["acceptance_rate"]), 6),
                            {"strategy": strategy},
                        )
                    )
                    for n_accepted, cycles in sorted(
                        stats.get("accept_histogram", {}).items()
                    ):
                        lines.extend(
                            _fmt_metric(
                                "fusion_mlx_spec_decode_step_histogram",
                                "counter",
                                "Scheduler spec steps by accepted-token count "
                                "(accepted label = tokens emitted by the step).",
                                int(cycles),
                                {"strategy": strategy, "accepted": str(n_accepted)},
                            )
                        )
        except Exception:
            logger.debug(
                "dspark serve-path spec-decode metrics render error", exc_info=True
            )
    except Exception:
        logger.debug("spec-decode metrics render error", exc_info=True)
    return lines


def _render_moe_shared_cache_metrics() -> list[str]:
    # #803: expose DSA shared-expert activation cache hit rate so an operator
    # can see the real dedup benefit (opt-in via FUSION_MOE_SHARED_CACHE=1).
    # Zero stats when disabled or no MoE model loaded — absent series, not a
    # misleading 0 gauge, matching the sparse-counter convention.
    lines: list[str] = []
    try:
        from ..patches._moe_shared_cache import get_stats_flat

        snap = get_stats_flat()
        if int(snap.get("moe_shared_cache_requests", 0)) == 0:
            return lines
        lines.extend(
            _fmt_metric(
                "fusion_mlx_moe_shared_cache_requests_total",
                "counter",
                "DSA shared-expert activation cache lookups (cumulative).",
                int(snap["moe_shared_cache_requests"]),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_moe_shared_cache_hits_total",
                "counter",
                "DSA shared-expert activation cache hits (cumulative).",
                int(snap["moe_shared_cache_hits"]),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_moe_shared_cache_misses_total",
                "counter",
                "DSA shared-expert activation cache misses (cumulative).",
                int(snap["moe_shared_cache_misses"]),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_moe_shared_cache_hit_rate",
                "gauge",
                "DSA shared-expert activation cache hit rate (0-1).",
                float(snap["moe_shared_cache_hit_rate"]),
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_moe_shared_cache_layers_tracked",
                "gauge",
                "MoE layers with a shared-expert activation cache.",
                int(snap["moe_shared_cache_layers_tracked"]),
            )
        )
    except Exception:
        logger.debug("moe shared-cache metrics render error", exc_info=True)
    return lines


def _render_memory_lease_metrics() -> list[str]:
    # #1911: active training memory leases — observability parity with the
    # other admin planes (admission, tier budget, watchdog).
    try:
        from ..admin.memory_lease import MANAGER

        active = MANAGER.active_count()
    except Exception:
        logger.debug("memory lease metrics render error", exc_info=True)
        return []
    return _fmt_metric(
        "fusion_mlx_memory_leases_active",
        "gauge",
        "Active training memory leases (#1911).",
        active,
    )


def _render_lifespan_metrics() -> list[str]:
    lines: list[str] = []
    try:
        m = get_server_metrics().to_dict()
        startup = m.get("startup_epoch")
        if startup is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_process_start_epoch",
                    "gauge",
                    "Process startup time (unix epoch seconds).",
                    float(startup),
                )
            )
        shutdown = m.get("shutdown_epoch")
        if shutdown is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_process_shutdown_epoch",
                    "gauge",
                    "Process shutdown time (unix epoch seconds), set on graceful drain.",
                    float(shutdown),
                )
            )
    except Exception:
        logger.debug("lifespan metrics render error", exc_info=True)
    return lines


def _render_engine_eviction_metrics() -> list[str]:
    # OP-14 (#0907 audit): expose engine-pool eviction frequency + reason so an
    # operator sees memory-pressure churn on a dashboard instead of digging
    # INFO logs. The loaded-models gauge is already emitted by
    # _render_pool_metrics (fusion_mlx_models_loaded from pool.loaded_model_count),
    # so this render only adds the eviction counter + by-reason breakdown.
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        total = sm.engine_evictions_total
        by_reason = sm.engine_evictions_by_reason
        lines.extend(
            _fmt_metric(
                "fusion_mlx_engine_evictions_total",
                "counter",
                "Engine-pool unloads driven by memory pressure / admission / TTL.",
                int(total),
            )
        )
        # Emit one series per observed reason so the by-reason breakdown is
        # queryable (rate by reason). Reasons not yet seen are absent, which is
        # correct Prometheus behavior for a sparse counter.
        for reason, count in sorted(by_reason.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_engine_evictions_total",
                    "counter",
                    "Engine-pool unloads driven by memory pressure / admission / TTL.",
                    int(count),
                    {"reason": str(reason)},
                )
            )
    except Exception:
        logger.debug("engine eviction metrics render error", exc_info=True)
    return lines


def _render_admission_metrics() -> list[str]:
    # #1187: admission decisions per kind (training/image/video). Sparse
    # per-kind series like the eviction render — kinds not yet seen are
    # absent, which is correct Prometheus behavior for a sparse counter.
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        rows = (
            (
                "admitted",
                sm.admission_admitted_total,
                sm.admission_admitted_by_kind,
                "Heavy-workload admission decisions that passed the gate.",
            ),
            (
                "rejected",
                sm.admission_rejected_total,
                sm.admission_rejected_by_kind,
                "Heavy-workload admission decisions rejected by the safety line.",
            ),
            (
                "deferred",
                sm.admission_deferred_total,
                sm.admission_deferred_by_kind,
                "Heavy training jobs held (deferred) while the serving window paused training.",
            ),
        )
        for name, total, by_kind, help_text in rows:
            if total <= 0:
                continue
            lines.extend(
                _fmt_metric(
                    f"fusion_mlx_admission_{name}_total",
                    "counter",
                    help_text,
                    int(total),
                )
            )
            for kind, count in sorted(by_kind.items()):
                lines.extend(
                    _fmt_metric(
                        f"fusion_mlx_admission_{name}_total",
                        "counter",
                        help_text,
                        int(count),
                        {"kind": str(kind)},
                    )
                )
    except Exception:
        logger.debug("admission metrics render error", exc_info=True)

    # #2106: drain the expert-footprint accumulator lazily on metrics
    # reads (pull-based; no background thread, no decode-loop sync).
    try:
        from ..expert_footprint import get_expert_footprint

        snap = get_expert_footprint().drain(metrics=sm)
        if snap["samples"] > 0:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_expert_footprint_distinct_total",
                    "counter",
                    "Distinct experts routed during verify cycles since the last drain.",
                    int(snap["distinct_total"]),
                )
            )
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_expert_footprint_samples",
                    "counter",
                    "Accumulated verify-cycle router samples since the last drain.",
                    int(snap["samples"]),
                )
            )
    except Exception:
        logger.debug("expert footprint metrics render error", exc_info=True)
    return lines


def _render_tier_budget_metrics() -> list[str]:
    # #1194: tier-budget rejections per tier (P0/P1). Sparse per-tier series:
    # tiers not yet seen are absent, which is correct Prometheus behavior for
    # a sparse counter; the whole render is skipped until the first
    # rejection so idle servers emit nothing.
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        total = sm.tier_budget_rejections_total
        if total <= 0:
            return lines
        lines.extend(
            _fmt_metric(
                "fusion_mlx_tier_budget_rejections_total",
                "counter",
                "Model-load paths rejected by the VramAllocator tier budget.",
                int(total),
            )
        )
        for tier, count in sorted(sm.tier_budget_rejections_by_tier.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_tier_budget_rejections_by_tier",
                    "counter",
                    "Tier-budget rejections broken down by tier.",
                    int(count),
                    {"tier": str(tier)},
                )
            )
    except Exception:
        logger.debug("tier budget metrics render error", exc_info=True)
    return lines


def _render_image_quality_tier_metrics() -> list[str]:
    # #1202: image quality-tier counters (quality=fast|high). Sparse until
    # the first image generation request, matching the tier-budget render.
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        total = sm.image_quality_tier_total
        if total <= 0:
            return lines
        lines.extend(
            _fmt_metric(
                "fusion_mlx_image_quality_tier_total",
                "counter",
                "Image generation requests counted by quality tier.",
                int(total),
            )
        )
        for tier, count in sorted(sm.image_quality_tier_by_tier.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_image_quality_tier_by_tier",
                    "counter",
                    "Image quality-tier requests broken down by tier.",
                    int(count),
                    {"tier": str(tier)},
                )
            )
    except Exception:
        logger.debug("image quality tier metrics render error", exc_info=True)
    return lines


def _render_preload_failure_metrics() -> list[str]:
    # OP-18 (#0907 audit): expose pinned-model preload failures so an operator
    # sees a missing critical model on the dashboard rather than a buried
    # ERROR line. Total + per-model labeled series (sparse counter semantics).
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        total = sm.preload_failures_total
        by_model = sm.preload_failures_by_model
        lines.extend(
            _fmt_metric(
                "fusion_mlx_preload_failures_total",
                "counter",
                "Pinned models that failed to load at startup.",
                int(total),
            )
        )
        for model_id, count in sorted(by_model.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_preload_failures_total",
                    "counter",
                    "Pinned models that failed to load at startup.",
                    int(count),
                    {"model": str(model_id)},
                )
            )
    except Exception:
        logger.debug("preload failure metrics render error", exc_info=True)
    return lines


def _render_watchdog_metrics() -> list[str]:
    # #1189: executor-watchdog observability. Heartbeat-age gauges only for
    # watchdogs with an inflight or recent job (skip never-used); poison
    # counter as a bare total plus a sparse per-executor series (same
    # semantics as the eviction/preload counters).
    lines: list[str] = []
    try:
        from ..executor_watchdog import executor_watchdog_snapshots

        for snap in executor_watchdog_snapshots():
            age = snap.get("heartbeat_age_s")
            # "Recent job" recency bound for the non-inflight case.
            if age is not None and age <= 600.0:
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_watchdog_heartbeat_age_seconds",
                        "gauge",
                        "Seconds since the last watchdog heartbeat of the "
                        "executor's current or most recent job (#1189).",
                        float(age),
                        {"executor": str(snap["executor"])},
                    )
                )
        sm = get_server_metrics()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_watchdog_poison_total",
                "counter",
                "Executor-watchdog hang detections that poisoned an executor (#1189).",
                int(sm.watchdog_poisons_total),
            )
        )
        for executor, count in sorted(sm.watchdog_poisons_by_executor.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_watchdog_poison_total",
                    "counter",
                    "Executor-watchdog hang detections that poisoned an "
                    "executor (#1189).",
                    int(count),
                    {"executor": str(executor)},
                )
            )
        # #1264: KV block out-of-capacity counters (paged/prefix layers).
        for _scope, _count in sorted(sm.kv_block_oob_by_scope.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_kv_block_oob_total",
                    "counter",
                    "KV block allocation failures from cache-cap exhaustion (#1264).",
                    int(_count),
                    {"scope": str(_scope)},
                )
            )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_kv_block_oob_total",
                "counter",
                "KV block allocation failures from cache-cap exhaustion (#1264).",
                int(sm.kv_block_oob_total),
            )
        )
        # #2111: requests killed by memory pressure (no pause alternative).
        for _scope, _count in sorted(sm.request_pressure_kill_by_scope.items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_request_pressure_kill_total",
                    "counter",
                    "Requests that died on allocation failure with no pause "
                    "alternative (#2111 slice 1).",
                    int(_count),
                    {"scope": str(_scope)},
                )
            )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_request_pressure_kill_total",
                "counter",
                "Requests that died on allocation failure with no pause "
                "alternative (#2111 slice 1).",
                int(sm.request_pressure_kill_total),
            )
        )
    except Exception:
        logger.debug("watchdog metrics render error", exc_info=True)
    return lines


def _render_pause_recompute_metrics() -> list[str]:
    # #2111 slice 2: pause-and-recompute lifecycle counters. Sparse until the
    # first paused request so servers running with the knob off emit nothing.
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        paused = int(sm.pause_paused_total)
        resumed = int(sm.pause_resumed_total)
        recomputed = int(sm.pause_tokens_recomputed_total)
        saved = int(sm.pause_requests_saved_total)
        if paused <= 0 and resumed <= 0 and recomputed <= 0 and saved <= 0:
            return lines
        lines.extend(
            _fmt_metric(
                "fusion_mlx_pause_paused_total",
                "counter",
                "Running requests paused to relieve memory pressure (#2111).",
                paused,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_pause_resumed_total",
                "counter",
                "Paused requests re-admitted from boundary snapshots (#2111).",
                resumed,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_pause_tokens_recomputed_total",
                "counter",
                "Tokens replayed through prefill on pause resume (#2111).",
                recomputed,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_pause_requests_saved_total",
                "counter",
                "Requests that would have died on allocation failure but "
                "survived via pause-and-recompute (#2111).",
                saved,
            )
        )
    except Exception:
        logger.debug("pause recompute metrics render error", exc_info=True)
    return lines


def _render_degradation_metrics() -> list[str]:
    # OP-2 (#0907 audit): expose degradation events (SSRF rejection, enforcer
    # lock timeout, cloud fallback, rate-limit 429) as Prometheus counters so
    # an operator can alert on a non-zero rate instead of grepping logs. Each
    # type gets a bare total plus a by-reason labeled series where reasons are
    # tracked (SSRF + cloud fallback). The snapshot is point-in-time
    # consistent under the module lock.
    lines: list[str] = []
    try:
        from ..middleware.degradation_metrics import snapshot

        snap = snapshot()
        _HELP = "fusion-mlx degradation event counter (alert on non-zero rate)."
        ssrf_total = int(snap.get("ssrf_rejected_total", 0))
        lines.extend(
            _fmt_metric(
                "fusion_mlx_degradation_total",
                "counter",
                _HELP,
                ssrf_total,
                {"type": "ssrf_rejected"},
            )
        )
        for reason, count in sorted(snap.get("ssrf_rejected_by_reason", {}).items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_degradation_total",
                    "counter",
                    _HELP,
                    int(count),
                    {"type": "ssrf_rejected", "reason": str(reason)},
                )
            )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_degradation_total",
                "counter",
                _HELP,
                int(snap.get("enforcer_timeout_total", 0)),
                {"type": "enforcer_timeout"},
            )
        )
        cloud_total = int(snap.get("cloud_fallback_total", 0))
        lines.extend(
            _fmt_metric(
                "fusion_mlx_degradation_total",
                "counter",
                _HELP,
                cloud_total,
                {"type": "cloud_fallback"},
            )
        )
        for reason, count in sorted(snap.get("cloud_fallback_by_reason", {}).items()):
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_degradation_total",
                    "counter",
                    _HELP,
                    int(count),
                    {"type": "cloud_fallback", "reason": str(reason)},
                )
            )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_degradation_total",
                "counter",
                _HELP,
                int(snap.get("rate_limit_rejected_total", 0)),
                {"type": "rate_limit_rejected"},
            )
        )
    except Exception:
        logger.debug("degradation metrics render error", exc_info=True)
    return lines


def _histogram_quantile(hist: Any, quantile: float) -> float | None:
    # Nearest-rank quantile over a cumulative Prometheus histogram. Returns
    # the upper bound of the bucket holding the rank; the +Inf bucket falls
    # back to the observed max so the result stays finite.
    if hist is None or int(getattr(hist, "count", 0) or 0) <= 0:
        return None
    rank = quantile * hist.count
    for i, count in enumerate(hist.counts):
        if count >= rank:
            bound = hist.buckets[i]
            if bound == float("inf"):
                return float(hist.max)
            return float(bound)
    return float(hist.max)


def _merged_histogram_quantile(hists: dict[str, Any], quantile: float) -> float | None:
    # Aggregate quantile across per-model histograms: merge cumulative
    # bucket counts, then run the nearest-rank search once. All histograms
    # come from the same _TTFT_BUCKETS layout; a mismatch returns None
    # rather than blending incompatible buckets.
    active = [h for h in hists.values() if int(getattr(h, "count", 0) or 0) > 0]
    total = sum(h.count for h in active)
    if total <= 0:
        return None
    buckets = list(active[0].buckets)
    counts = [0] * len(buckets)
    max_value = 0.0
    for h in active:
        if list(h.buckets) != buckets:
            logger.debug("merged quantile skipped: histogram bucket mismatch")
            return None
        for i, count in enumerate(h.counts):
            counts[i] += count
        max_value = max(max_value, float(h.max))
    rank = quantile * total
    for i, count in enumerate(counts):
        if count >= rank:
            bound = buckets[i]
            if bound == float("inf"):
                return max_value
            return float(bound)
    return max_value


def _render_latency_histograms() -> list[str]:
    # OPS-P2-2 (#0907 audit): TTFT/TPS histograms were collected in
    # ServerMetrics.record_request_complete (fills _ttft_hist/_tps_hist) and
    # get_ttft_histograms()/get_tps_histograms() existed, but no render path
    # called them — /metrics emitted zero latency/throughput distribution,
    # so an operator could not alert on a latency regression. Render per-model
    # Histogram series (bucket/count/sum/max) via Histogram.render().
    lines: list[str] = []
    try:
        sm = get_server_metrics()
        ttft = sm.get_ttft_histograms()
        for model_id, hist in sorted(ttft.items()):
            labels = {"model": str(model_id)}
            lines.extend(hist.render("fusion_mlx_ttft_seconds", labels))
            # #1296: p95 gauge for the monitor usage-retrospection view.
            p95 = _histogram_quantile(hist, 0.95)
            if p95 is not None:
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_ttft_p95_seconds",
                        "gauge",
                        "Time-to-first-token p95 from the ttft histogram buckets (seconds).",
                        round(p95, 4),
                        labels,
                    )
                )
        # #1296: one unlabeled series across all models so the UI can plot
        # a single p95 latency line without summing per-model gauges. Named
        # explicitly as a TTFT aggregate: the histograms are cumulative
        # since process start, so this is not a windowed request latency.
        merged_p95 = _merged_histogram_quantile(ttft, 0.95)
        if merged_p95 is not None:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_ttft_p95_seconds_all_models",
                    "gauge",
                    "Time-to-first-token p95 across all models since server start (seconds), merged from fusion_mlx_ttft_seconds buckets.",
                    round(merged_p95, 4),
                )
            )
        tps = sm.get_tps_histograms()
        for model_id, hist in sorted(tps.items()):
            labels = {"model": str(model_id)}
            lines.extend(hist.render("fusion_mlx_tps", labels))
    except Exception:
        logger.debug("latency histogram render error", exc_info=True)
    return lines


def _render_ane_metrics() -> list[str]:
    # P0 ANE旁路内存感知: expose ANE resident / Metal wired / IOSurface shared
    # so an operator sees ANE权重常驻占用纳入enforcer (不再隐形). enforcer
    # accessed via pool.process_memory_enforcer; all absent → 0, never breaks
    # /metrics.
    lines: list[str] = []
    try:
        from ..server import _server_state

        pool = _server_state.get("engine_pool")
        enforcer = getattr(pool, "process_memory_enforcer", None) if pool else None
        ane_bytes = 0
        wired = 0
        iosurface = 0
        if enforcer is not None:
            ane_bytes = int(getattr(enforcer, "get_ane_resident_bytes", lambda: 0)())
            wired = int(getattr(enforcer, "get_metal_wired_bytes", lambda: 0)())
            iosurface = int(
                getattr(enforcer, "get_iosurface_shared_bytes", lambda: 0)()
            )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_ane_resident_bytes_total",
                "gauge",
                "ANE (CoreML) resident weight memory registered with the enforcer.",
                ane_bytes,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_metal_wired_bytes",
                "gauge",
                "Metal wired (active) memory via mx.get_active_memory.",
                wired,
            )
        )
        lines.extend(
            _fmt_metric(
                "fusion_mlx_iosurface_shared_bytes",
                "gauge",
                "IOSurface bridge bytes shared between GPU and ANE (de-duplicated).",
                iosurface,
            )
        )
    except Exception:
        logger.debug("ane metrics render error", exc_info=True)
    return lines


def _render_pacing_metrics() -> list[str]:
    # #1197: submission pacing gate — per-class rate budget, current
    # dynamic rate, submissions and throttle drops. Fully guarded: the
    # metrics render can never break on a gate error.
    lines: list[str] = []
    try:
        from ..pacing import record_pacing_metrics

        snap = record_pacing_metrics()
        if not snap.get("enabled"):
            return lines
        for cls, info in sorted(snap.get("classes", {}).items()):
            labels = f'class="{cls}"'
            lines.append(
                f"pacing_rate_budget_per_second{{{labels}}} {info['initial_rate']}"
            )
            lines.append(
                f"pacing_rate_current_per_second{{{labels}}} {info['rate_per_s']}"
            )
            lines.append(f"pacing_submissions_total{{{labels}}} {info['submissions']}")
            lines.append(f"pacing_throttled_total{{{labels}}} {info['throttled']}")
            lines.append(f"pacing_bucket_tokens{{{labels}}} {info['tokens']}")
    except Exception:
        logger.exception("pacing metrics render failed")
    return lines


def _render_fd_metrics() -> list[str]:
    # #1192: FD watchdog observability. Gauges render live from the
    # fd_watchdog snapshot (used/limit/per-type); counters come from
    # server_metrics gate actions. Leak-attribution deltas render only
    # when the history window is >= 5s and at least one type moved.
    lines: list[str] = []
    try:
        from ..fd_watchdog import get_fd_watchdog

        snap = get_fd_watchdog().snapshot()
        lines.extend(
            _fmt_metric(
                "fusion_mlx_fd_used",
                "gauge",
                "Currently open file descriptors in the server process.",
                int(snap["total"]),
            )
        )
        lim = int(snap["limit"])
        lines.extend(
            _fmt_metric(
                "fusion_mlx_fd_limit",
                "gauge",
                "RLIMIT_NOFILE soft limit; 0 means unlimited.",
                lim,
            )
        )
        for kind, count in sorted(snap["by_type"].items()):
            if count <= 0:
                continue
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_fd_by_type",
                    "gauge",
                    "Open file descriptors by type (socket/file/pipe/other).",
                    int(count),
                    {"type": str(kind)},
                )
            )
        sm = get_server_metrics()
        if sm.fd_pressure_rejections_total > 0:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_fd_pressure_rejections_total",
                    "counter",
                    "NEW streams rejected by the FD pressure gate (#1192).",
                    int(sm.fd_pressure_rejections_total),
                )
            )
        if sm.fd_warn_total > 0:
            lines.extend(
                _fmt_metric(
                    "fusion_mlx_fd_warn_total",
                    "counter",
                    "FD pressure warnings emitted by the watchdog (#1192).",
                    int(sm.fd_warn_total),
                )
            )
        attribution = snap["attribution"]
        window = float(attribution["window_seconds"])
        delta_by_type = attribution["delta_by_type"]
        if window >= 5.0 and any(delta_by_type.values()):
            for kind, delta in sorted(delta_by_type.items()):
                if delta == 0:
                    continue
                lines.extend(
                    _fmt_metric(
                        "fusion_mlx_fd_leak_delta",
                        "gauge",
                        "Per-type FD count change across the watchdog history window; sustained positive values indicate a leak.",
                        int(delta),
                        {"type": str(kind)},
                    )
                )
    except Exception:
        logger.debug("fd metrics render error", exc_info=True)
    return lines


def _render_immortal_registry_metrics() -> list[str]:
    # Audit M6: the append-only immortal executor/stream registries leak one
    # live worker thread + Metal stream per engine reload when the MLX
    # compile-cache clear symbol is unavailable. Export the counts so the
    # growth is visible in Prometheus instead of only at process exit.
    try:
        from ..engine_core import immortal_registry_stats

        stats = immortal_registry_stats()
    except Exception:
        return []
    return [
        "# HELP fusion_mlx_immortal_executors Pinned MLX executors kept alive "
        "for process lifetime (append-only; grows per reload).",
        "# TYPE fusion_mlx_immortal_executors gauge",
        f"fusion_mlx_immortal_executors {stats['immortal_executors']}",
        "# HELP fusion_mlx_immortal_streams Pinned MLX streams kept alive "
        "for process lifetime (append-only; grows per reload).",
        "# TYPE fusion_mlx_immortal_streams gauge",
        f"fusion_mlx_immortal_streams {stats['immortal_streams']}",
    ]


def _render_output_collector_metrics() -> list[str]:
    # Audit M22: the bounded streaming deque drops the oldest buffered output
    # under backpressure. Those drops used to be invisible; export them so a
    # truncated client stream is traceable instead of a silent data loss.
    try:
        from ..output_collector import RequestOutputCollector

        stats = RequestOutputCollector.dropped_stats()
    except Exception:
        logger.debug("output collector metrics render error", exc_info=True)
        return []
    return _fmt_metric(
        "fusion_mlx_stream_deque_dropped_outputs_total",
        "counter",
        "Streaming outputs dropped from a full per-request deque (oldest first)",
        stats["dropped_outputs_total"],
        None,
    ) + _fmt_metric(
        "fusion_mlx_stream_deque_dropped_tokens_total",
        "counter",
        "Tokens lost to streaming deque overflow",
        stats["dropped_tokens_total"],
        None,
    )


def render_prometheus_metrics() -> str:
    lines: list[str] = []
    lines.extend(_render_build_info())
    lines.extend(_render_engine_metrics())
    lines.extend(_render_disconnect_metrics())
    lines.extend(_render_pool_metrics())
    lines.extend(_render_ane_metrics())
    lines.extend(_render_engine_eviction_metrics())
    lines.extend(_render_admission_metrics())
    lines.extend(_render_fd_metrics())
    lines.extend(_render_tier_budget_metrics())
    lines.extend(_render_image_quality_tier_metrics())
    lines.extend(_render_preload_failure_metrics())
    lines.extend(_render_pause_recompute_metrics())
    lines.extend(_render_watchdog_metrics())
    lines.extend(_render_degradation_metrics())
    lines.extend(_render_queue_metrics())
    lines.extend(_render_routing_signals())
    lines.extend(_render_output_collector_metrics())
    lines.extend(_render_immortal_registry_metrics())
    lines.extend(_render_swap_metrics())
    lines.extend(_render_model_residency_metrics())
    lines.extend(_render_uptime_metal())
    lines.extend(_render_kv_cache_dtype_gauge())
    lines.extend(_render_response_format_metrics())
    lines.extend(_render_response_cache_metrics())
    lines.extend(_render_kv_checkpoint_metrics())
    lines.extend(_render_ubc_metrics())
    lines.extend(_render_radix_cache_metrics())
    lines.extend(_render_prefix_cache_metrics())
    lines.extend(_render_multimodal_metrics())
    lines.extend(_render_paged_kv_metrics())
    lines.extend(_render_spec_decode_metrics())
    lines.extend(_render_pacing_metrics())
    lines.extend(_render_moe_shared_cache_metrics())
    lines.extend(_render_lifespan_metrics())
    lines.extend(_render_memory_lease_metrics())
    lines.extend(_render_latency_histograms())
    return "\n".join(lines) + "\n"


_metrics_render_lock = threading.Lock()
_metrics_render_active = False


def _render_metrics_single_flight() -> str:
    global _metrics_render_active
    try:
        return render_prometheus_metrics()
    finally:
        _metrics_render_active = False


@router.get("/metrics")
async def prometheus_metrics(_auth: bool = Depends(verify_management_access)):
    global _metrics_render_active
    with _metrics_render_lock:
        if _metrics_render_active:
            raise HTTPException(
                status_code=503, detail="metrics render already in progress"
            )
        _metrics_render_active = True
    loop = asyncio.get_running_loop()
    try:
        body = await asyncio.wait_for(
            loop.run_in_executor(None, _render_metrics_single_flight),
            timeout=_METRICS_RENDER_TIMEOUT_S,
        )
    except TimeoutError:
        logger.warning(
            "/metrics render timed out after %.0fs — returning 503",
            _METRICS_RENDER_TIMEOUT_S,
        )
        raise HTTPException(
            status_code=503,
            detail=f"metrics render timed out after {_METRICS_RENDER_TIMEOUT_S:.0f}s",
        )
    return PlainTextResponse(content=body, media_type=_CONTENT_TYPE)


@router.get("/metrics.json")
async def metrics_json(_auth: bool = Depends(verify_management_access)):
    # mlx-serve parity: JSON sibling of /metrics. Returns the server-metrics
    # aggregate (alltime dict) so scrapers that prefer JSON over Prometheus
    # text get the same numbers without parsing label lines.
    sm = get_server_metrics()
    payload = sm.to_alltime_dict()
    payload["version"] = __version__
    logger.debug("metrics.json served keys=%d", len(payload))
    return JSONResponse(payload)
