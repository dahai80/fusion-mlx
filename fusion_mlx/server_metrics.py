"""Server metrics tracking for fusion-mlx."""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# EH-7 (#811 audit 0906): tracks which metrics recorder has already logged a
# WARNING on first failure, so a persistent recorder bug surfaces once in the
# log instead of being perma-silent at DEBUG (invisible by default).
# A-P2-4: moved onto ServerMetrics instance (under self._lock) — see below.
# Fallback: if get_server_metrics() itself raises, we can't access the
# instance-level set, so use this module-level set to still dedup.
_metrics_warned_fallback: set[str] = set()

_KV_CACHE_DTYPE_KNOWN = ("bf16", "int8", "int4")
_STATS_JSON = Path.home() / ".fusion-mlx" / "stats.json"
_ALLTIME_SAVE_INTERVAL = 10.0

_TTFT_BUCKETS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, float("inf")]
_TPS_BUCKETS = [1.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, float("inf")]


class Histogram:
    def __init__(self, buckets: list[float]):
        self.buckets = sorted(buckets)
        self.counts = [0] * len(self.buckets)
        self.sum = 0.0
        self.count = 0
        self.max = 0.0

    def observe(self, value: float) -> None:
        self.count += 1
        self.sum += float(value)
        if value > self.max:
            self.max = float(value)
        for i, b in enumerate(self.buckets):
            if value <= b:
                self.counts[i] += 1

    def render(self, name: str, labels: dict | None = None) -> list[str]:
        label_pairs = [f'{k}="{v}"' for k, v in (labels or {}).items()]
        base_labels = ",".join(label_pairs)
        lines: list[str] = []
        for i, b in enumerate(self.buckets):
            le = "+Inf" if b == float("inf") else str(b)
            pairs = [f'le="{le}"'] + label_pairs
            lines.append(f'{name}_bucket{{{",".join(pairs)}}} {self.counts[i]}')
        suffix = f"{{{base_labels}}}" if base_labels else ""
        lines.append(f"{name}_count{suffix} {self.count}")
        lines.append(f"{name}_sum{suffix} {self.sum}")
        lines.append(f"{name}_max{suffix} {self.max}")
        return lines

    def snapshot(self) -> dict:
        return {
            "buckets": list(self.buckets),
            "counts": list(self.counts),
            "sum": self.sum,
            "count": self.count,
            "max": self.max,
        }


def _load_alltime_from_disk() -> dict:
    try:
        if _STATS_JSON.exists():
            data = json.loads(_STATS_JSON.read_text())
            if isinstance(data, dict):
                return data
    except Exception as exc:
        logger.debug("Failed to load alltime stats: %s", exc)
    return {}


def _save_alltime_to_disk(data: dict) -> None:
    try:
        _STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
        _STATS_JSON.write_text(json.dumps(data, indent=2))
    except Exception as exc:
        logger.debug("Failed to save alltime stats: %s", exc)


def _resolve_kv_cache_dtype() -> str:
    # Effective KV cache dtype for /metrics observability. Priority:
    #   1. SchedulerConfig.kv_cache_dtype — set by cli_serve after the
    #      safelist resolves --kv-cache-dtype. Single source of truth
    #      (#1354 D6; the duplicated ServerConfig field is gone, and D7
    #      removed the legacy --kv-cache-quantization fallback).
    #   2. Default "bf16" — the only no-op value, so observability never
    #      lies about quantization status.
    dtype: str | None = None
    try:
        from .config import get_config

        cfg = get_config()
        scheduler = getattr(cfg, "scheduler", None)
        dtype = getattr(scheduler, "kv_cache_dtype", None)
    except Exception as exc:
        logger.warning("kv_cache_dtype resolution failed: %s", exc)
        dtype = None
    if dtype not in _KV_CACHE_DTYPE_KNOWN:
        return "bf16"
    return dtype


@dataclass
class ServerMetrics:
    """Collects server-level metrics."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    total_tokens_generated: int = 0
    total_tokens_prompt: int = 0
    total_cached_tokens: int = 0
    active_requests: int = 0
    cancelled_requests: int = 0
    # Per-model stats: model_name -> dict
    model_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    vision_requests: int = 0
    audio_requests: int = 0
    video_requests: int = 0
    image_generation_requests: int = 0
    # OP-14 (#0907 audit): engine-pool eviction observability. Without these a
    # production operator has no metric for how often LRU evictions fire or
    # what reason, so memory-pressure churn is invisible until a 507 surfaces.
    # engine_evictions_total counts every unload driven by memory pressure;
    # engine_evictions_by_reason breaks it down (lru/admission/enforcer/ttl).
    engine_evictions_total: int = 0
    engine_evictions_by_reason: dict[str, int] = field(default_factory=dict)
    # OP-18 (#0907 audit): preload failure observability. A pinned model
    # failing to load at startup leaves the server running but missing a
    # critical model with no metric surface — only an ERROR log line.
    preload_failures_total: int = 0
    preload_failures_by_model: dict[str, int] = field(default_factory=dict)
    # #1187: heavy-workload admission observability. admitted/rejected/deferred
    # per kind (training/image/video) so gate behavior is visible in /metrics
    # instead of only in logs; deferred = training held while paused.
    admission_admitted_total: int = 0
    admission_rejected_total: int = 0
    admission_deferred_total: int = 0
    admission_admitted_by_kind: dict[str, int] = field(default_factory=dict)
    admission_rejected_by_kind: dict[str, int] = field(default_factory=dict)
    admission_deferred_by_kind: dict[str, int] = field(default_factory=dict)
    # #2106: MoE expert-activation footprint telemetry. distinct experts
    # routed per drained window and the number of accumulated verify
    # samples, for expert-count-based verify cost modeling.
    expert_footprint_distinct_total: int = 0
    expert_footprint_samples: int = 0
    # #1189: executor-watchdog poison observability. Each fire abandons a
    # stuck Metal thread; a non-zero rate means the operator should look at
    # GPU contention / raise the watchdog windows rather than discovering
    # the wedge via 503s.
    watchdog_poisons_total: int = 0
    watchdog_poisons_by_executor: dict[str, int] = field(default_factory=dict)
    # #1264: KV block out-of-capacity observability. Fires when the paged
    # cache or prefix cache cannot allocate a block because the configured
    # block cap is below what the model's context demands — operators
    # should raise max_cache_blocks (or rely on the context-derived floor
    # from the same fix) rather than discovering 64k+ prompt degradation
    # through silent fallback paths.
    kv_block_oob_total: int = 0
    kv_block_oob_by_scope: dict[str, int] = field(default_factory=dict)
    # #2111: requests killed by memory pressure (allocation failure with no
    # pause alternative). Slice 1 telemetry — makes the fail-instead-of-pause
    # surface visible before the pause path lands.
    request_pressure_kill_total: int = 0
    request_pressure_kill_by_scope: dict[str, int] = field(default_factory=dict)
    # #1192: FD pressure observability. Gauges (used/limit/by-type) come
    # from the fd_watchdog snapshot at render time; counters here track
    # gate actions (warns + NEW-stream rejections).
    fd_pressure_rejections_total: int = 0
    fd_warn_total: int = 0
    # #1194: tier-budget rejection observability. A non-zero rate means a
    # model-load path tried to exceed its VramAllocator tier ceiling —
    # visible per tier (P0/P1) instead of only in the reject WARNING log.
    tier_budget_rejections_total: int = 0
    # Note: the loaded-models gauge is served directly from
    tier_budget_rejections_by_tier: dict[str, int] = field(default_factory=dict)
    # #1202: image quality-tier counters (quality=fast|high on image gen)
    image_quality_tier_total: int = 0
    image_quality_tier_by_tier: dict[str, int] = field(default_factory=dict)
    # #2111: pause-and-partial-recompute observability. pause-vs-fail
    # tradeoff: requests paused on allocation failure, auto-resumes, and
    # tokens recomputed on resume (the price paid for not failing).
    requests_paused_total: int = 0
    requests_resumed_total: int = 0
    tokens_recomputed_on_resume_total: int = 0
    # pool.loaded_model_count by _render_pool_metrics
    # (fusion_mlx_models_loaded), so no separate gauge field is kept here.

    def __post_init__(self):
        self._lock = threading.Lock()
        # A-P2-4: _metrics_warned moved onto instance so both read and write
        # happen under self._lock (was module-global, mutated under lock but
        # read unlocked — torn-set read could double-warn).
        self._metrics_warned: set[str] = set()
        self._start_time = time.monotonic()
        self._alltime = _load_alltime_from_disk()
        self._alltime_dirty = False
        self._alltime_last_save = time.monotonic()
        self._ttft_hist: dict[str, Histogram] = {}
        self._tps_hist: dict[str, Histogram] = {}
        self._startup_epoch: float | None = None
        self._shutdown_epoch: float | None = None

    def inc_tokens(self, generated: int = 0, prompt: int = 0, cached: int = 0) -> None:
        with self._lock:
            self.total_tokens_generated += generated
            self.total_tokens_prompt += prompt
            self.total_cached_tokens += cached

    def update_active_requests(self, delta: int) -> None:
        with self._lock:
            self.active_requests += delta

    def record_disconnect_cancel(self) -> None:
        with self._lock:
            self.cancelled_requests += 1
            at = self._alltime
            at["total_cancelled_requests"] = at.get("total_cancelled_requests", 0) + 1
            self._alltime_dirty = True
            now = time.monotonic()
            if now - self._alltime_last_save >= _ALLTIME_SAVE_INTERVAL:
                _save_alltime_to_disk(self._alltime)
                self._alltime_dirty = False
                self._alltime_last_save = now

    def record_request_complete(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        prefill_duration: float = 0.0,
        generation_duration: float = 0.0,
        model_id: str | None = None,
        ttft_ms: float = 0.0,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            self.successful_requests += 1
            self.total_tokens_prompt += prompt_tokens
            self.total_tokens_generated += completion_tokens
            self.total_cached_tokens += cached_tokens
            if model_id:
                stats = self.model_stats.get(model_id)
                if stats is None:
                    stats = {
                        "requests": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "avg_prefill_tps": 0.0,
                        "avg_generation_tps": 0.0,
                    }
                    self.model_stats[model_id] = stats
                stats["requests"] += 1
                stats["prompt_tokens"] += prompt_tokens
                stats["completion_tokens"] += completion_tokens
                if prefill_duration > 0 and prompt_tokens > 0:
                    tps = prompt_tokens / prefill_duration
                    old_avg = stats["avg_prefill_tps"]
                    stats["avg_prefill_tps"] = (
                        old_avg * (stats["requests"] - 1) + tps
                    ) / stats["requests"]
                if generation_duration > 0 and completion_tokens > 0:
                    tps = completion_tokens / generation_duration
                    old_avg = stats["avg_generation_tps"]
                    stats["avg_generation_tps"] = (
                        old_avg * (stats["requests"] - 1) + tps
                    ) / stats["requests"]
                if ttft_ms and ttft_ms > 0:
                    h = self._ttft_hist.get(model_id)
                    if h is None:
                        h = Histogram(_TTFT_BUCKETS)
                        self._ttft_hist[model_id] = h
                    h.observe(ttft_ms / 1000.0)
                if generation_duration > 0 and completion_tokens > 0:
                    tps = completion_tokens / generation_duration
                    th = self._tps_hist.get(model_id)
                    if th is None:
                        th = Histogram(_TPS_BUCKETS)
                        self._tps_hist[model_id] = th
                    th.observe(tps)

            # Update alltime accumulators
            at = self._alltime
            at["total_requests"] = at.get("total_requests", 0) + 1
            at["total_prompt_tokens"] = at.get("total_prompt_tokens", 0) + prompt_tokens
            at["total_completion_tokens"] = (
                at.get("total_completion_tokens", 0) + completion_tokens
            )
            at["total_cached_tokens"] = at.get("total_cached_tokens", 0) + cached_tokens
            if model_id:
                models = at.setdefault("model_stats", {})
                ms = models.get(
                    model_id,
                    {
                        "requests": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    },
                )
                ms["requests"] = ms.get("requests", 0) + 1
                ms["prompt_tokens"] = ms.get("prompt_tokens", 0) + prompt_tokens
                ms["completion_tokens"] = (
                    ms.get("completion_tokens", 0) + completion_tokens
                )
                models[model_id] = ms
            self._alltime_dirty = True
            now = time.monotonic()
            if now - self._alltime_last_save >= _ALLTIME_SAVE_INTERVAL:
                _save_alltime_to_disk(self._alltime)
                self._alltime_dirty = False
                self._alltime_last_save = now

    def uptime_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def clear_metrics(self) -> None:
        with self._lock:
            self.total_requests = 0
            self.successful_requests = 0
            self.failed_requests = 0
            self.total_tokens_generated = 0
            self.total_tokens_prompt = 0
            self.total_cached_tokens = 0
            self.active_requests = 0
            self.cancelled_requests = 0
            self.model_stats.clear()
            self.vision_requests = 0
            self.audio_requests = 0
            self.video_requests = 0
            self.image_generation_requests = 0
            self._ttft_hist.clear()
            self._tps_hist.clear()
            self._startup_epoch = None
            self._shutdown_epoch = None

    def record_request_failure(self, model_id: str | None = None) -> None:
        # OPS-P2-1 (#0907 audit): failed_requests was declared (line 132) +
        # reset (clear_metrics) + serialized (to_dict) but never incremented
        # anywhere — total_requests and successful_requests both bumped in
        # record_request_complete, so failed_requests stayed identically 0
        # and /metrics could never alert on error rate. Wire the increment
        # from route error paths (record_llm_failure wrapper) and expose it
        # as fusion_mlx_requests_failed_total in the Prometheus render.
        with self._lock:
            self.total_requests += 1
            self.failed_requests += 1

    def record_modality_request(self, modality: str) -> None:
        with self._lock:
            if modality == "vision":
                self.vision_requests += 1
            elif modality == "audio":
                self.audio_requests += 1
            elif modality == "video":
                self.video_requests += 1
            elif modality == "image_generation":
                self.image_generation_requests += 1
            else:
                logger.debug("unknown modality for metrics: %s", modality)

    def record_startup(self) -> None:
        with self._lock:
            self._startup_epoch = time.time()

    def record_shutdown(self) -> None:
        with self._lock:
            self._shutdown_epoch = time.time()

    def record_engine_eviction(self, reason: str = "lru") -> None:
        # OP-14 (#0907 audit): pool eviction counter. Called by EnginePool on
        # every memory-driven unload so /metrics surfaces eviction frequency +
        # reason — a high rate signals the operator to raise MemoryConfig
        # limits or reduce model churn rather than discovering it via 507s.
        with self._lock:
            self.engine_evictions_total += 1
            self.engine_evictions_by_reason[reason] = (
                self.engine_evictions_by_reason.get(reason, 0) + 1
            )

    def record_admission(
        self, kind: str, admitted: bool, deferred: bool = False
    ) -> None:
        # #1187: admission decision counter. Called by HeavyAdmissionGate on
        # every admit attempt so /metrics surfaces gate behavior per kind.
        with self._lock:
            if deferred:
                self.admission_deferred_total += 1
                self.admission_deferred_by_kind[kind] = (
                    self.admission_deferred_by_kind.get(kind, 0) + 1
                )
            elif admitted:
                self.admission_admitted_total += 1
                self.admission_admitted_by_kind[kind] = (
                    self.admission_admitted_by_kind.get(kind, 0) + 1
                )
            else:
                self.admission_rejected_total += 1
                self.admission_rejected_by_kind[kind] = (
                    self.admission_rejected_by_kind.get(kind, 0) + 1
                )

    def record_expert_footprint(self, distinct_total: int, samples: int) -> None:
        # #2106: called by the expert footprint drain (lazy, from metrics
        # reads). distinct_total is the windowed distinct-expert count.
        with self._lock:
            self.expert_footprint_distinct_total += int(distinct_total)
            self.expert_footprint_samples += int(samples)

    def record_fd_pressure_rejection(self) -> None:
        # #1192: FD pressure gate action counter. Called by FDWatchdog
        # when a NEW stream is rejected at >=90% fd usage.
        with self._lock:
            self.fd_pressure_rejections_total += 1

    def record_fd_warn(self) -> None:
        # #1192: FD pressure warn counter. Called by FDWatchdog when the
        # warn threshold is crossed (throttled inside the watchdog).
        with self._lock:
            self.fd_warn_total += 1

    def record_tier_budget_rejection(self, tier: str, model_id: str) -> None:
        # #1194: tier-budget rejection counter. Called by the pool load path
        # and the single-model boot path when a tier ceiling rejects a load,
        # so /metrics surfaces enforcement instead of only the WARNING log.
        with self._lock:
            self.tier_budget_rejections_total += 1
            self.tier_budget_rejections_by_tier[tier] = (
                self.tier_budget_rejections_by_tier.get(tier, 0) + 1
            )

    def record_image_quality_tier(self, tier: str) -> None:
        # #1202: image quality-tier counter. Called by the image routes on
        # every generation request so /metrics surfaces fast/high routing.
        with self._lock:
            self.image_quality_tier_total += 1
            self.image_quality_tier_by_tier[tier] = (
                self.image_quality_tier_by_tier.get(tier, 0) + 1
            )

    def record_preload_failure(self, model_id: str) -> None:
        # OP-18 (#0907 audit): preload failure counter. Called by
        # EnginePool.preload_pinned_models when a pinned model fails to load
        # at startup, so /metrics surfaces missing critical models rather
        # than leaving them discoverable only via a buried ERROR log line.
        with self._lock:
            self.preload_failures_total += 1
            self.preload_failures_by_model[model_id] = (
                self.preload_failures_by_model.get(model_id, 0) + 1
            )

    def record_request_paused(self) -> None:
        # #2111: pause-resume counter. Called by the scheduler when an
        # allocation-failure pause tears down a running victim instead of
        # letting the failing request die.
        with self._lock:
            self.requests_paused_total += 1

    def record_request_resumed(self, count: int, tokens_recomputed: int) -> None:
        # #2111: pause-resume counter. Called when paused victims are
        # re-admitted; tokens_recomputed is the tail length the resumed
        # prefill must recompute beyond the surviving prefix.
        with self._lock:
            self.requests_resumed_total += max(0, int(count))
            self.tokens_recomputed_on_resume_total += max(0, int(tokens_recomputed))

    def record_watchdog_poison(self, name: str) -> None:
        # #1189: executor-watchdog poison counter. Called by
        # ExecutorWatchdog.check() when a hung executor job fires on_hang,
        # so /metrics surfaces poison events (per-executor breakdown) rather
        # than leaving them discoverable only via ERROR log lines.
        with self._lock:
            self.watchdog_poisons_total += 1
            self.watchdog_poisons_by_executor[name] = (
                self.watchdog_poisons_by_executor.get(name, 0) + 1
            )

    def record_kv_block_oob(self, scope: str) -> None:
        # #1264: KV block out-of-capacity counter. Called by the paged cache
        # ("paged") and prefix cache ("prefix") allocation-failure sites so
        # /metrics surfaces block-cap exhaustion per layer.
        with self._lock:
            self.kv_block_oob_total += 1
            self.kv_block_oob_by_scope[scope] = (
                self.kv_block_oob_by_scope.get(scope, 0) + 1
            )

    def record_request_pressure_kill(self, scope: str) -> None:
        # #2111: a request died because memory pressure left no alternative
        # (COW allocation failure, prefill OOM after retry). Slice 1 counter;
        # the pause-and-recompute path will replace these kills.
        with self._lock:
            self.request_pressure_kill_total += 1
            self.request_pressure_kill_by_scope[scope] = (
                self.request_pressure_kill_by_scope.get(scope, 0) + 1
            )

    def get_ttft_histograms(self) -> dict[str, Histogram]:
        with self._lock:
            return dict(self._ttft_hist)

    def get_tps_histograms(self) -> dict[str, Histogram]:
        with self._lock:
            return dict(self._tps_hist)

    def clear_alltime_metrics(self) -> None:
        with self._lock:
            self._alltime = {}
            self._alltime_dirty = False
            _save_alltime_to_disk({})
        self.clear_metrics()

    def flush_alltime(self) -> None:
        with self._lock:
            if self._alltime_dirty:
                _save_alltime_to_disk(self._alltime)
                self._alltime_dirty = False
                self._alltime_last_save = time.monotonic()

    def to_alltime_dict(self) -> dict:
        with self._lock:
            at = dict(self._alltime)
        total_prompt = at.get("total_prompt_tokens", 0)
        total_cached = at.get("total_cached_tokens", 0)
        total_gen = at.get("total_completion_tokens", 0)
        model_stats = at.get("model_stats", {})
        avg_prefill = 0.0
        avg_gen = 0.0
        with self._lock:
            n_session = len(self.model_stats)
            if n_session:
                avg_prefill = (
                    sum(
                        s.get("avg_prefill_tps", 0.0) for s in self.model_stats.values()
                    )
                    / n_session
                )
                avg_gen = (
                    sum(
                        s.get("avg_generation_tps", 0.0)
                        for s in self.model_stats.values()
                    )
                    / n_session
                )
        return {
            "total_requests": at.get("total_requests", 0),
            "total_cancelled_requests": at.get("total_cancelled_requests", 0),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_gen,
            "total_tokens_served": total_gen,
            "total_cached_tokens": total_cached,
            "cache_efficiency": total_cached / max(1, total_prompt),
            "model_stats": model_stats,
            "avg_prefill_tps": avg_prefill,
            "avg_generation_tps": avg_gen,
        }

    def to_dict(self) -> dict:
        """Return a JSON-safe dict, excluding internal lock."""
        total_prompt = self.total_tokens_prompt
        total_cached = self.total_cached_tokens
        total_gen = self.total_tokens_generated
        n_models = len(self.model_stats)
        avg_prefill = (
            sum(s.get("avg_prefill_tps", 0.0) for s in self.model_stats.values())
            / n_models
            if n_models
            else 0.0
        )
        avg_gen = (
            sum(s.get("avg_generation_tps", 0.0) for s in self.model_stats.values())
            / n_models
            if n_models
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "total_tokens_generated": total_gen,
            "total_prompt_tokens": total_prompt,
            "total_tokens_served": total_gen,
            "total_completion_tokens": total_gen,
            "total_cached_tokens": total_cached,
            "cache_efficiency": total_cached / max(1, total_prompt),
            "active_requests": self.active_requests,
            "cancelled_requests": self.cancelled_requests,
            "model_stats": self.model_stats,
            "avg_prefill_tps": avg_prefill,
            "avg_generation_tps": avg_gen,
            "uptime_seconds": self.uptime_seconds(),
            "kv_cache_dtype": _resolve_kv_cache_dtype(),
            "vision_requests": self.vision_requests,
            "audio_requests": self.audio_requests,
            "video_requests": self.video_requests,
            "image_generation_requests": self.image_generation_requests,
            "startup_epoch": self._startup_epoch,
            "shutdown_epoch": self._shutdown_epoch,
        }


# Global singleton
_metrics = ServerMetrics()


def get_server_metrics() -> ServerMetrics:
    return _metrics


def record_llm_metrics(
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    prefill_duration: float = 0.0,
    generation_duration: float = 0.0,
    model_id: str | None = None,
    ttft_ms: float = 0.0,
) -> None:
    try:
        get_server_metrics().record_request_complete(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            prefill_duration=prefill_duration,
            generation_duration=generation_duration,
            model_id=model_id,
            ttft_ms=ttft_ms,
        )
    except Exception as exc:
        # EH-7 (#811 audit 0906): warn once so a persistent recorder bug is
        # visible by default, then debug to avoid per-request flooding.
        # A-P2-4: dedup via instance-level set under lock. Fallback to
        # module-level set if get_server_metrics() itself is broken.
        try:
            metrics = get_server_metrics()
            with metrics._lock:
                already = "record_request_complete" in metrics._metrics_warned
                if not already:
                    metrics._metrics_warned.add("record_request_complete")
        except Exception:
            already = "record_request_complete" in _metrics_warned_fallback
            if not already:
                _metrics_warned_fallback.add("record_request_complete")
        if not already:
            logger.warning(
                "Failed to record LLM metrics for %s (further failures at "
                "DEBUG): %s",
                model_id,
                exc,
            )
        else:
            logger.debug("Failed to record LLM metrics for %s: %s", model_id, exc)


def record_llm_disconnect_cancel() -> None:
    try:
        get_server_metrics().record_disconnect_cancel()
    except Exception as exc:
        try:
            metrics = get_server_metrics()
            with metrics._lock:
                already = "record_disconnect_cancel" in metrics._metrics_warned
                if not already:
                    metrics._metrics_warned.add("record_disconnect_cancel")
        except Exception:
            already = "record_disconnect_cancel" in _metrics_warned_fallback
            if not already:
                _metrics_warned_fallback.add("record_disconnect_cancel")
        if not already:
            logger.warning(
                "Failed to record disconnect cancel (further failures at " "DEBUG): %s",
                exc,
            )
        else:
            logger.debug("Failed to record disconnect cancel: %s", exc)


def record_llm_failure(model_id: str | None = None) -> None:
    # OPS-P2-1 (#0907 audit): public wrapper used by route error handlers to
    # increment failed_requests so error rate is observable from /metrics.
    try:
        get_server_metrics().record_request_failure(model_id=model_id)
    except Exception as exc:
        try:
            metrics = get_server_metrics()
            with metrics._lock:
                already = "record_request_failure" in metrics._metrics_warned
                if not already:
                    metrics._metrics_warned.add("record_request_failure")
        except Exception:
            already = "record_request_failure" in _metrics_warned_fallback
            if not already:
                _metrics_warned_fallback.add("record_request_failure")
        if not already:
            logger.warning(
                "Failed to record request failure for %s (further failures at "
                "DEBUG): %s",
                model_id,
                exc,
            )
        else:
            logger.debug("Failed to record request failure for %s: %s", model_id, exc)
