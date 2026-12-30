# SPDX-License-Identifier: Apache-2.0
"""Engine Core for fusion-mlx continuous batching."""

import asyncio
import atexit
import concurrent.futures
import logging
import os
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from .exceptions import PrefillMemoryExceededError
from .model_registry import get_registry
from .output_collector import RequestOutputCollector, RequestStreamState
from .request import Request, RequestOutput, SamplingParams, queue_wait_seconds
from .runtime.perf_workgroup import step_workgroup
from .utils.compile_cache import (
    clear_thread_compile_cache,
    compile_cache_clear_available,
)
from .utils.fatal import FATAL_TEARDOWN_TIMEOUT_S

logger = logging.getLogger(__name__)

# Heartbeat interval for stream_outputs. During long prefills (e.g. 144K-token
# Claude Code prompts on head_dim=256 VLMs) the collector produces no output for
# minutes. Without heartbeats the SSE keepalive in the route layer never fires
# (it sits inside the ``async for gen`` loop body, which is blocked awaiting the
# first output), so the client times out before the first token. We yield an
# empty-text RequestOutput on this interval so the route emits an SSE ping.
_STREAM_HEARTBEAT_INTERVAL_S = 5.0


def _make_heartbeat(request_id: str) -> RequestOutput:
    return RequestOutput(request_id=request_id, new_text="", finished=False)


def _raise_request_output_error(output: RequestOutput) -> None:
    if output.error_code == "prefill_memory_exceeded":
        metadata = output.error_metadata or {}
        request_id = metadata.get("request_id")
        estimated_bytes = metadata.get("estimated_bytes")
        limit_bytes = metadata.get("limit_bytes")
        raise PrefillMemoryExceededError(
            message=output.error or "Prefill memory exceeded",
            request_id=str(request_id) if request_id is not None else output.request_id,
            estimated_bytes=(
                int(estimated_bytes) if estimated_bytes is not None else None
            ),
            limit_bytes=int(limit_bytes) if limit_bytes is not None else None,
        )
    raise RuntimeError(output.error)


# Fallback only: used when the MLX compile-cache clear symbol is unavailable
# (see utils/compile_cache.py). In that case a per-engine MLX worker thread
# cannot exit safely (its thread_local ~CompilerCache would free @mx.compile
# graphs' Python objects without the GIL -> crash), so close() keeps the
# executor + stream alive here for the process lifetime instead.
_immortal_mlx_executors: list = []
_immortal_mlx_streams: list = []

# Audit M6: these registries are append-only by design (the worker threads
# cannot be torn down safely), so a reload loop leaks one live thread +
# Metal stream per reload with nothing visible to the operator. Warn once
# per growth step past this many entries.
_IMMORTAL_REGISTRY_WARN_AT = 4


def _pin_immortal(executor: Any | None, stream: Any | None) -> None:
    if executor is not None and executor not in _immortal_mlx_executors:
        _immortal_mlx_executors.append(executor)
        if len(_immortal_mlx_executors) > _IMMORTAL_REGISTRY_WARN_AT:
            logger.warning(
                "immortal MLX executor registry grew to %d entries — each "
                "engine reload without compile-cache support leaks one live "
                "worker thread + Metal stream",
                len(_immortal_mlx_executors),
            )
    if stream is not None and stream not in _immortal_mlx_streams:
        _immortal_mlx_streams.append(stream)


def immortal_registry_stats() -> dict[str, int]:
    # Audit M6: surface the append-only registries so a leak is observable
    # instead of silent.
    return {
        "immortal_executors": len(_immortal_mlx_executors),
        "immortal_streams": len(_immortal_mlx_streams),
    }


def _resolve_video_max_workers() -> int:
    # E-2 (#811): video max_workers=1 was the ONLY thing preventing
    # concurrent diffusion OOM. It was implicit — a future "performance"
    # PR bumping it to 2 would OOM with no warning. Make it an explicit,
    # documented knob (env override for power users) so the serial-invariant
    # is visible, not accidental. Default stays 1.
    raw = os.environ.get("FUSION_MLX_MAX_CONCURRENT_VIDEO", "").strip()
    if not raw:
        return 1
    try:
        n = int(raw)
        if n >= 1:
            logger.warning(
                "FUSION_MLX_MAX_CONCURRENT_VIDEO=%d: concurrent video "
                "generation risks Metal OOM (stage-1 latent + 22B "
                "transformer + VAE per concurrent job)",
                n,
            )
            return n
    except ValueError:
        pass
    return 1


_executor_config: dict[str, dict[str, Any]] = {
    "llm": {"max_workers": 1, "prefix": "mlx-llm"},
    "image": {"max_workers": 1, "prefix": "mlx-image"},
    "video": {"max_workers": _resolve_video_max_workers(), "prefix": "mlx-video"},
    # audio must be max_workers=1: mlx-audio's Metal Stream is thread-local,
    # so load_model() and generate() must run on the same thread (else
    # "no Stream(gpu, N) in current thread").
    "audio": {"max_workers": 1, "prefix": "mlx-audio"},
    "io": {"max_workers": 2, "prefix": "mlx-io"},
    # laya (#1161): dedicated executor so typed-decision predict does NOT
    # queue behind LLM token generation on the shared "llm" (max_workers=1)
    # pool. Without this, /v1/laya/decide latency regresses to 4-6s when 35+
    # models are loaded and an LLM is mid-generation. max_workers=1 is fine
    # because laya predict is ~7ms of Metal work — it interleaves at the
    # Metal command-queue boundary, not the Python thread boundary.
    "laya": {"max_workers": 1, "prefix": "mlx-laya"},
    # embed (#1468): embedding/reranker load + compute on a dedicated
    # executor so a wedged llm-side eval (e.g. stuck QuantizedMatmul on the
    # single-worker llm pool) cannot starve every embedding until restart.
    # Same reasoning as laya above — small Metal work interleaves at the
    # command-queue boundary. max_workers=1 keeps weights bound to one
    # thread/stream (same as the llm pool guarantee).
    "embed": {"max_workers": 1, "prefix": "mlx-embed"},
}
_global_executors: dict[str, concurrent.futures.ThreadPoolExecutor] = {}


def _shutdown_global_executors() -> None:
    # M-P3-2 (#0908 audit): global ThreadPoolExecutors were never shutdown at
    # process exit — worker threads (mlx-llm, mlx-video, mlx-io, mlx-audio)
    # lingered as non-daemon threads blocking clean interpreter exit. Registered
    # as atexit backstop; cancel_futures=True abandons pending work (process
    # is dying anyway), wait=False avoids blocking the exit path.
    for pool_type, exec_ in list(_global_executors.items()):
        try:
            exec_.shutdown(wait=False, cancel_futures=True)
            logger.debug("executor shutdown: %s", pool_type)
        except Exception:
            logger.debug("executor shutdown failed: %s", pool_type, exc_info=True)


atexit.register(_shutdown_global_executors)


def _init_mlx_step_thread() -> None:
    # model load + scheduler creation + step all run on this thread (the
    # executor is reused as EngineCore._mlx_executor via AsyncEngineCore(
    # executor=...)). Must set generation_stream here too (same as
    # _init_mlx_thread) so mlx-lm BatchGenerator prefill uses the same
    # default stream model weights are bound to (#KV-0). Prior empty pass
    # left generation_stream unset -> cross-stream "no Stream(gpu, 0)".
    _init_mlx_thread()


def _init_mlx_thread() -> None:
    # Use the thread's DEFAULT stream (same stream model load binds weights to)
    # rather than a separate new_thread_local_stream. MLX 0.31.3+ binds model
    # weights to the stream that first touches them at load (the worker's
    # default stream 0). mlx-lm BatchGenerator runs prefill on generation_stream;
    # if that is a different stream (new_thread_local_stream, non-zero index),
    # cross-stream weight access raises "There is no Stream(gpu, 0) in current
    # thread" on every request (#KV-0).
    stream = mx.default_stream(mx.default_device())
    import sys

    gen_mod = sys.modules.get("mlx_lm.generate")
    if gen_mod is not None:
        gen_mod.generation_stream = stream
    sched_mod = sys.modules.get("fusion_mlx.scheduler")
    if sched_mod is not None:
        sched_mod.generation_stream = stream
    # VLM: mlx_vlm 前向也跑在 executor 线程, 需绑定同一线程局部 Metal Stream
    # (遗漏致 "There is no Stream(gpu, 1) in current thread" prefill 报错)
    vlm_gen_mod = sys.modules.get("mlx_vlm.generate")
    if vlm_gen_mod is not None:
        vlm_gen_mod.generation_stream = stream
    logger.debug("MLX executor thread initialized: generation_stream = %s", stream)


# #1468 queue-wait visibility. A wedged/stuck eval on a single-worker
# executor used to be invisible: tasks queued behind it sat silently until
# their own timeout fired (or forever), with nothing in the log naming the
# holder. Two event-driven signals on every global-pool submission:
#   1. a task that STARTS after >= FUSION_MLX_QUEUE_WAIT_WARN_S queue wait
#      logs a WARNING (worker was busy/starved — the starvation the #1468
#      embeddings saw);
#   2. a NEW submit arriving while all workers are busy and the oldest
#      running task is >= FUSION_MLX_EXEC_WEDGE_WARN_S old logs an ERROR
#      naming the possible wedged task. Fires once per stuck task, only
#      when harm starts (something queues behind it) — no timers, no
#      watchdog thread. Per-engine scheduler executors keep their own G2
#      watchdog; this covers the shared pools (loads, gc, sync, embed...).
def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number, using default %.0fs", name, raw, default)
        return default
    if val <= 0:
        logger.warning("%s=%r <= 0, using default %.0fs", name, raw, default)
        return default
    return val


_QUEUE_WAIT_WARN_S = _env_float("FUSION_MLX_QUEUE_WAIT_WARN_S", 5.0)
_EXEC_WEDGE_WARN_S = _env_float("FUSION_MLX_EXEC_WEDGE_WARN_S", 300.0)


class _TrackedExecutor:
    # Duck-typed submit() proxy over a ThreadPoolExecutor. _global_executors
    # keeps the RAW executor (atexit shutdown + poison replacement operate on
    # it); get_executor() hands out this proxy so every run_in_executor /
    # .submit call site gets queue-wait + wedge logging with zero changes.
    def __init__(self, inner, pool_type: str, max_workers: int):
        self._inner = inner
        self._pool_type = pool_type
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        # task_id -> [name, started_at, wedge_fired]
        self._running: dict[int, list] = {}
        self._queued = 0
        self._next_id = 0

    def submit(self, fn, /, *args, **kwargs):
        with self._lock:
            self._next_id += 1
            task_id = self._next_id
            name = getattr(fn, "__name__", None) or fn.__class__.__name__
            self._queued += 1
            if len(self._running) >= self._max_workers and self._running:
                oldest_id = min(self._running, key=lambda k: self._running[k][1])
                entry = self._running[oldest_id]
                age = time.monotonic() - entry[1]
                if age >= _EXEC_WEDGE_WARN_S and not entry[2]:
                    entry[2] = True
                    logger.error(
                        "executor '%s' task '%s' has been running %.0fs with "
                        "%d task(s) now queued behind it — possible wedged "
                        "eval (#1468). Recovery: executor poison or restart.",
                        self._pool_type,
                        entry[0],
                        age,
                        self._queued,
                    )
        submitted_at = time.monotonic()

        def _tracked():
            waited = time.monotonic() - submitted_at
            with self._lock:
                self._queued -= 1
                self._running[task_id] = [name, time.monotonic(), False]
            try:
                if waited >= _QUEUE_WAIT_WARN_S:
                    logger.warning(
                        "executor '%s' task '%s' started after %.1fs queue "
                        "wait — worker was busy or starved (#1468)",
                        self._pool_type,
                        name,
                        waited,
                    )
                return fn(*args, **kwargs)
            finally:
                with self._lock:
                    self._running.pop(task_id, None)

        return self._inner.submit(_tracked)

    def __getattr__(self, item):
        return getattr(self._inner, item)


# pool_type -> (raw executor the proxy wraps, proxy). Identity-checked so a
# poison replacement writing a fresh raw executor into _global_executors
# gets a fresh proxy on the next get_executor call.
_global_executor_proxies: dict[str, tuple[Any, _TrackedExecutor]] = {}


def get_executor(pool_type: str = "llm") -> concurrent.futures.ThreadPoolExecutor:
    raw = _global_executors.get(pool_type)
    if raw is None:
        cfg = _executor_config.get(
            pool_type, {"max_workers": 1, "prefix": f"mlx-{pool_type}"}
        )
        raw = concurrent.futures.ThreadPoolExecutor(
            max_workers=cfg["max_workers"],
            thread_name_prefix=cfg["prefix"],
            initializer=_init_mlx_thread,
        )
        _global_executors[pool_type] = raw
    cached = _global_executor_proxies.get(pool_type)
    if cached is not None and cached[0] is raw:
        return cached[1]
    cfg = _executor_config.get(
        pool_type, {"max_workers": 1, "prefix": f"mlx-{pool_type}"}
    )
    proxy = _TrackedExecutor(raw, pool_type, cfg["max_workers"])
    _global_executor_proxies[pool_type] = (raw, proxy)
    return proxy


def get_mlx_executor() -> concurrent.futures.ThreadPoolExecutor:
    return get_executor("llm")


# Video diffusion is long-running: SkyReels-V3 R2V 14B 720p 30-step is ~1hr
# (~115s/step x 30 + VAE decode). The prior hardcoded 600s (10min) ceiling
# killed in-progress jobs via TimeoutError before they could finish (#148).
# Default 7200s (2hr) covers 720p 30-step + VAE with headroom; override via
# FUSION_VIDEO_GEN_TIMEOUT (seconds). Invalid/non-positive values fall back
# to the default with a warning.
_VIDEO_GEN_TIMEOUT_DEFAULT_S = 7200.0


def get_video_gen_timeout() -> float:
    raw = os.environ.get("FUSION_VIDEO_GEN_TIMEOUT")
    if not raw:
        return _VIDEO_GEN_TIMEOUT_DEFAULT_S
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "FUSION_VIDEO_GEN_TIMEOUT=%r is not a number, using default %.0fs",
            raw,
            _VIDEO_GEN_TIMEOUT_DEFAULT_S,
        )
        return _VIDEO_GEN_TIMEOUT_DEFAULT_S
    if val <= 0:
        logger.warning(
            "FUSION_VIDEO_GEN_TIMEOUT=%r <= 0, using default %.0fs",
            raw,
            _VIDEO_GEN_TIMEOUT_DEFAULT_S,
        )
        return _VIDEO_GEN_TIMEOUT_DEFAULT_S
    return val


# Poisoned-executor registry (#811 R-3). A hung video job on the single
# max_workers=1 video executor cannot be cancelled from Python (the worker
# thread keeps running the MLX pipeline), so every subsequent video request
# would queue and time out, making the video subsystem dead until process
# restart. Rather than silently queueing forever, we mark the executor
# poisoned the first time a generation times out (or runs past a watchdog
# deadline) and fast-fail later requests with a loud "restart required"
# error. A new executor replaces the old one in _global_executors so a fresh
# request starts a fresh worker thread (it will reload model weights on its
# own thread-local stream). The poisoned flag keeps anything still enqueued
# on the old executor from being mistaken for live work.
_video_executor_poisoned = False
_video_executor_poison_lock = threading.Lock()
# S5 (audit 0910 §6.3-5): image executor poison — same pattern as video.
# A hung image generation (mflux 30-step DiT) cannot be cancelled from
# Python; without poison, every subsequent image request queues behind
# the dead worker and times out after FUSION_IMAGE_TIMEOUT (600s).
_image_executor_poisoned = False
_image_executor_poison_lock = threading.Lock()
# #1189: audio executor poison — same pattern as video/image. A hung audio
# job (TTS/STT/STS/music on the single max_workers=1 audio worker) cannot be
# cancelled from Python; without poison every later audio request queues
# behind the dead worker and times out (FUSION_TTS/STT/STS_TIMEOUT) forever.
_audio_executor_poisoned = False
_audio_executor_poison_lock = threading.Lock()
# #1189: laya executor poison — the laya pool is max_workers=1 (dedicated
# typed-decision pool, #1161). A hung predict cannot be cancelled; poison
# fast-fails later /v1/laya/decide requests with a loud 503.
_laya_executor_poisoned = False
_laya_executor_poison_lock = threading.Lock()

# G2/R-2 (audit 0910): llm executor poison + watchdog. A Metal assertion
# or OOM on the single llm worker thread kills the continuous-batching
# loop — all requests hang indefinitely with no log, no error, no recovery
# short of process restart. The poison flag fast-fails new requests with
# a loud 503; the watchdog detects a hung worker via heartbeat staleness
# and triggers poison automatically.
_llm_executor_poisoned = False
_llm_executor_poison_lock = threading.Lock()
# Heartbeat updated by the llm worker thread inside _step_burst; the
# watchdog checks staleness against this timestamp.
_llm_heartbeat: float = 0.0
_llm_heartbeat_lock = threading.Lock()
# Deadline of the current in-flight step_burst (set before run_in_executor,
# cleared after it returns). The watchdog uses this to know a step is
# pending and how long it has been pending.
_llm_step_deadline: float = 0.0
# #1179: effective staleness window for the current burst. Equals
# _LLM_WATCHDOG_TIMEOUT_S unless the pending prefill chunk is large enough
# that one contended step can legitimately exceed it; the engine loop arms
# a scaled window in that case so the watchdog only fires on true hangs.
_llm_step_window: float = 0.0
# Watchdog thread handle (single, daemon).
_llm_watchdog_thread: threading.Thread | None = None
_llm_watchdog_stop = threading.Event()
# #1179: last-seen EngineCore._steps_executed and a one-shot log flag for
# the progress deferral below. Watchdog thread is the only writer, so no
# lock is needed.
_llm_watchdog_last_steps: int = -1
_llm_progress_defer_logged = False
# #1176 Bug 2: raised from 120s to 300s. A 19k-token prefill on a 4-bit
# model under memory pressure can take >120s for a single chunk without
# the worker being hung (heartbeat advances between chunks, but a single
# large chunk in swap can exceed 120s). 300s still catches genuine Metal
# assertion/OOM hangs within 5 min while giving slow-but-progressing
# prefills enough headroom. Override via FUSION_LLM_WATCHDOG_TIMEOUT.
_LLM_WATCHDOG_TIMEOUT_S = float(os.environ.get("FUSION_LLM_WATCHDOG_TIMEOUT", "300"))
# #1179: upper bound for the scaled watchdog window. Bounds hang detection
# even when max_num_batched_tokens is huge. Override via
# FUSION_LLM_WATCHDOG_MAX_TIMEOUT.
_LLM_WATCHDOG_MAX_TIMEOUT_S = float(
    os.environ.get("FUSION_LLM_WATCHDOG_MAX_TIMEOUT", "1800")
)
# #1179: conservative prefill throughput floor (tok/s) used to scale the
# watchdog window for a pending prefill chunk under multi-process GPU
# contention (in-process fine-tune trainer + media subprocesses). A 16k
# chunk at this floor exceeds the 300s base window while the worker is
# still healthy.
_LLM_WATCHDOG_PREFILL_TOK_PER_S = 50.0
# #1179: how long add_request may wait for the single-worker MLX executor
# before failing the request. Prevents the infinite client hang when the
# worker is wedged or grinding a multi-minute contended prefill (the
# add_request-tail freeze signature: last log line, no error, no recovery).
# Override via FUSION_LLM_ADD_REQUEST_TIMEOUT.
_ADD_REQUEST_SUBMIT_TIMEOUT_S = float(
    os.environ.get("FUSION_LLM_ADD_REQUEST_TIMEOUT", "120")
)
# #1717: warn when a request waited longer than this between engine-level
# arrival and the actual scheduler insert (executor was busy with an
# in-flight step). Purely diagnostic — no behavior change.
_INSERT_QUEUE_WAIT_WARN_S = 1.0

# #1354 audit M4: how long aclose() waits for the engine loop task to unwind
# after cancel before nulling scheduler/model under it anyway.
_ENGINE_TASK_EXIT_TIMEOUT_S = 10.0


def _llm_watchdog_window_for_pending(scheduler: Any) -> float:
    # #1179: one scheduler.step() processes up to max_num_batched_tokens of
    # prefill in a single forward pass. Under heavy GPU contention that one
    # step can take far longer than the static watchdog window while the
    # worker is alive (production freezes #1-#3 fired exactly this way on
    # 16-17k-token tool-call prompts). Scale the window with the chunk size
    # so the watchdog distinguishes "slow contended prefill" from "hung".
    base = _LLM_WATCHDOG_TIMEOUT_S
    try:
        chunk = int(getattr(scheduler.config, "max_num_batched_tokens", 0) or 0)
    except Exception:
        return base
    if chunk <= 0:
        return base
    scaled = chunk / _LLM_WATCHDOG_PREFILL_TOK_PER_S + base
    return min(scaled, _LLM_WATCHDOG_MAX_TIMEOUT_S)


# G2 auto-rebuild (#862): weakref to the live EngineCore so the watchdog can
# mark it dead on hung-worker detection. Weakref survives reload churn — when
# the pool evicts + rebuilds the engine, the old ref dies and the new engine
# re-registers in EngineCore.start(). The pool's EF-1 lazy-reload path
# (get_engine → is_dead() → _detach_engine + _load_engine) then recovers
# without a process restart. The stuck Metal worker thread is abandoned
# (same accepted hazard as the video/image poison path).
_llm_watchdog_engine_ref: weakref.ref | None = None
_llm_engine_ref_lock = threading.Lock()
# #1261: per-engine watchdog registry. The singular ref above tracked only
# the LAST registered engine and _llm_heartbeat is process-global, so a
# wedged engine was invisible while any sibling kept advancing the shared
# heartbeat (27B hung forever, 15 leases piled up, restart required). The
# dict keys on engine id (weakref values) so each live engine's own
# heartbeat is evaluated independently. Engines WITHOUT per-engine inputs
# (test fakes predating #1261) fall back to the legacy global evaluation.
_llm_watchdog_engine_refs: dict[str, weakref.ref] = {}
# #1261: last-seen step counter per engine id for the progress-deferral
# check (watchdog thread is the only writer — no lock needed).
_llm_watchdog_last_steps_by_id: dict[str, int] = {}
# #1176 Bug 3: consecutive poison counter. Each poison event abandons a
# stuck Metal thread that holds GPU memory never freed. If the process
# accumulates too many poison events without a clean reload, memory is
# exhausted and the process can't serve any request. Trigger fatal_exit
# so the supervisor restarts with a clean state. Reset to 0 on successful
# engine reload (reset_llm_executor_poison).
_llm_poison_count = 0
_LLM_POISON_FATAL_THRESHOLD = int(
    os.environ.get("FUSION_LLM_POISON_FATAL_THRESHOLD", "3")
)
# G2-SR: media job active flag. When a media job (super-resolution, in-process
# image gen) is running on the shared Metal command queue, it starves the LLM
# worker thread — the heartbeat goes stale not because the worker hung (Metal
# assertion/OOM) but because GPU time is monopolized by the media job. Without
# this signal the G2 watchdog false-poisons the LLM executor at 120s, killing
# a perfectly healthy engine (#901-class production incident: 2048x1152 SR
# took 286s, LLM poisoned at 123s, 500 on the co-resident LLM request). The
# flag is set/cleared by the media route (images_sr / image_gen in-process)
# in a try/finally so it always clears on exit. The watchdog defers poison
# while the flag is set, bounded by _LLM_WATCHDOG_MEDIA_DEFER_S so a truly
# stuck media job (not just a slow one) eventually triggers recovery.
_media_job_active: bool = False
_media_job_active_lock = threading.Lock()
_media_defer_start: float = 0.0
_media_defer_logged: bool = False
# Max time the watchdog defers poison while a media job is active. Generous
# default: SR on large images can run 300-600s; a true Metal assertion crashes
# the process regardless. Env-overridable for operators who want a tighter
# bound. After this, the watchdog stops deferring and poisons normally.
_LLM_WATCHDOG_MEDIA_DEFER_S = float(
    os.environ.get("FUSION_LLM_WATCHDOG_MEDIA_DEFER_S", "3600")
)


def set_media_job_active(active: bool) -> None:
    global _media_job_active, _media_defer_start, _media_defer_logged
    with _media_job_active_lock:
        _media_job_active = active
        if not active:
            _media_defer_start = 0.0
            _media_defer_logged = False


def is_media_job_active() -> bool:
    with _media_job_active_lock:
        return _media_job_active


def _media_defer_elapsed_locked(now: float) -> float:
    # Audit L22: the watchdog thread used to read and initialise
    # _media_defer_start without _media_job_active_lock, racing the job
    # completion reset (set_media_job_active(False)). Arm/read atomically.
    global _media_defer_start
    with _media_job_active_lock:
        if _media_defer_start == 0.0:
            _media_defer_start = now
        return now - _media_defer_start


def _media_defer_claim_log_slot() -> bool:
    # Audit L22: same lock discipline for the once-per-defer log flag.
    global _media_defer_logged
    with _media_job_active_lock:
        if _media_defer_logged:
            return False
        _media_defer_logged = True
        return True


def llm_engines_busy() -> bool:
    """True while any registered LLM engine has active requests (#1333).

    Reads each engine's lock-free get_stats_snapshot() so this never blocks
    behind a long prefill/decode step. Engines that vanished (weakref dead)
    or fail to report are skipped, never treated as busy.
    """
    for ref in list(_llm_watchdog_engine_refs.values()):
        eng = ref()
        if eng is None:
            continue
        try:
            snap = eng.get_stats_snapshot()
        except Exception:  # noqa: BLE001
            continue
        if snap.get("active_requests", 0) > 0:
            return True
    return False


def register_llm_engine_for_watchdog(engine: Any) -> None:
    # Called from EngineCore.start() after the watchdog starts. Holds a
    # weakref so engine teardown (pool evict) is not blocked by the watchdog.
    global _llm_watchdog_engine_ref
    with _llm_engine_ref_lock:
        key = getattr(engine, "_engine_id", None) or str(id(engine))
        _llm_watchdog_engine_refs[key] = weakref.ref(engine)
        _llm_watchdog_engine_ref = weakref.ref(engine)


def unregister_llm_engine_from_watchdog(engine: Any = None) -> None:
    # Called from EngineCore.stop() so a stopping engine is not marked dead
    # by a racing watchdog tick. With an explicit engine only that engine's
    # entry is dropped (#1261: other resident engines stay watched); the
    # no-arg form clears everything (pre-#1261 single-ref world + tests).
    global _llm_watchdog_engine_ref
    with _llm_engine_ref_lock:
        if engine is None:
            _llm_watchdog_engine_refs.clear()
            _llm_watchdog_engine_ref = None
            return
        key = getattr(engine, "_engine_id", None) or str(id(engine))
        _llm_watchdog_engine_refs.pop(key, None)
        if (
            _llm_watchdog_engine_ref is not None
            and _llm_watchdog_engine_ref() is engine
        ):
            _llm_watchdog_engine_ref = None


def llm_watchdog_has_engines() -> bool:
    # #1261: true while at least one live engine is registered — EngineCore.
    # stop() uses it to keep the shared watchdog thread alive for the
    # remaining engines instead of killing it on the first engine stop.
    with _llm_engine_ref_lock:
        return any(ref() is not None for ref in _llm_watchdog_engine_refs.values())


def is_video_executor_poisoned() -> bool:
    return _video_executor_poisoned


def is_image_executor_poisoned() -> bool:
    return _image_executor_poisoned


def is_audio_executor_poisoned() -> bool:
    # #1189: audio executor poison state (mirror image/video/llm accessors).
    return _audio_executor_poisoned


def is_laya_executor_poisoned() -> bool:
    # #1189: laya executor poison state (mirror image/video/llm accessors).
    return _laya_executor_poisoned


def is_llm_executor_poisoned() -> bool:
    return _llm_executor_poisoned


def reset_image_executor_poison() -> None:
    global _image_executor_poisoned
    with _image_executor_poison_lock:
        _image_executor_poisoned = False


def reset_audio_executor_poison() -> None:
    # #1189: clear the audio poison flag once the subsystem has recovered
    # (fresh worker serving jobs again — tests / operator tooling).
    global _audio_executor_poisoned
    with _audio_executor_poison_lock:
        _audio_executor_poisoned = False


def reset_laya_executor_poison() -> None:
    # #1189: clear the laya poison flag once the subsystem has recovered
    # (fresh worker serving jobs again — tests / operator tooling).
    global _laya_executor_poisoned
    with _laya_executor_poison_lock:
        _laya_executor_poisoned = False


def reset_video_executor_poison() -> None:
    # Called after a confirmed clean stop/restart of the video engine.
    global _video_executor_poisoned
    with _video_executor_poison_lock:
        _video_executor_poisoned = False


def reset_llm_executor_poison() -> None:
    global _llm_executor_poisoned, _llm_poison_count
    global _llm_watchdog_last_steps, _llm_progress_defer_logged
    with _llm_executor_poison_lock:
        _llm_executor_poisoned = False
        _llm_poison_count = 0
    # #1179: also clear the progress-defer state so a freshly reloaded
    # engine starts with a clean watchdog baseline.
    _llm_watchdog_last_steps = -1
    _llm_progress_defer_logged = False
    # #1261: per-engine progress-defer baselines reset with the same
    # lifecycle as the legacy one.
    _llm_watchdog_last_steps_by_id.clear()


def update_llm_heartbeat() -> None:
    global _llm_heartbeat
    with _llm_heartbeat_lock:
        _llm_heartbeat = time.monotonic()


def _recover_wedged_engine(engine: Any, stale_s: float) -> None:
    # #1261: targeted recovery for one wedged engine — cancel the wedged
    # loop task (unblocks the run_in_executor await the loop is parked on),
    # fail every unfinished context (unblocks the HTTP requests awaiting
    # finished_event; their release paths drop the pool leases as they
    # unwind), then trigger the pool's dead-engine unload (EF-1) so a fresh
    # engine replaces the wedged one. The actual work is scheduled on the
    # engine's event loop via call_soon_threadsafe — the loop itself is
    # alive (only its loop TASK is parked on the wedged executor future),
    # so the callbacks run. Runs on the watchdog thread.
    loop = getattr(engine, "_loop", None)
    if loop is None or not loop.is_running():
        logger.error(
            "#1261 wedged-engine recovery: engine loop not running — "
            "marking dead only; pool EF-1 reload on next get_engine"
        )
        try:
            engine.mark_dead(
                f"G2 hung LLM worker thread (heartbeat stale {stale_s:.0f}s, #1261)"
            )
        except Exception:
            logger.exception("mark_dead on wedged engine failed")
        return
    reason = (
        f"G2 hung LLM worker thread (heartbeat stale {stale_s:.0f}s, "
        "#1261 per-engine watchdog)"
    )

    def _recover() -> None:
        try:
            task = getattr(engine, "_task", None)
            if task is not None and not task.done():
                task.cancel()
                logger.warning("#1261: cancelled wedged engine loop task")
            try:
                leaked = engine._fail_unfinished_contexts(reason)
            except Exception:
                logger.exception("_fail_unfinished_contexts on wedged engine failed")
                leaked = 0
            if leaked:
                logger.warning(
                    "#1261 recovery: force-finished %d context(s) awaiting "
                    "the wedged engine",
                    leaked,
                )
        except Exception:
            loop_thread = threading.current_thread().name
            logger.exception(
                "#1261 wedged-engine recovery callback failed (thread=%s)",
                loop_thread,
            )

    try:
        loop.call_soon_threadsafe(_recover)
    except RuntimeError:
        # Loop closed between the is_running() check and the call.
        try:
            engine.mark_dead(reason)
        except Exception:
            logger.exception("mark_dead on wedged engine failed")

    # Trigger the pool's dead-engine unload (EF-1) on the loop thread — it
    # re-reads the pool, finds is_dead() engines and unloads them. While
    # the failed requests drain, the R-6 lease guard defers the teardown
    # via the pending-unload marker, which drains on the last release.
    try:
        from .api._guards import _trigger_poisoned_engine_reload

        loop.call_soon_threadsafe(_trigger_poisoned_engine_reload)
    except RuntimeError:
        pass


def _llm_watchdog_check() -> None:
    # One watchdog evaluation. Split out of the tick loop so tests can drive
    # it synchronously — thread-scheduling races on loaded CI runners made
    # sleep-based tests flaky (6 spurious failures).
    # #1261: engines registered WITH per-engine watchdog inputs (_hb et al.)
    # are each evaluated against their own heartbeat — a wedged engine can
    # no longer hide behind a sibling's fresh heartbeat. Recovery is
    # targeted (mark-dead + loop-task cancel + context fail + pool reload);
    # the process-global poison flag is deliberately NOT set, because every
    # healthy engine's loop checks it and would fast-fail all requests.
    # Engines without per-engine inputs (test fakes) and an empty registry
    # fall through to the legacy process-global evaluation below, which
    # keeps the pre-#1261 single-engine contract (poison_executor etc.).
    global _llm_executor_poisoned, _llm_poison_count
    global _llm_watchdog_last_steps, _llm_progress_defer_logged
    now = time.monotonic()
    per_engine: list = []
    with _llm_engine_ref_lock:
        registry_snapshot = list(_llm_watchdog_engine_refs.items())
    for key, ref in registry_snapshot:
        engine = ref()
        if engine is None:
            # Weakref died with the engine — prune on sight.
            with _llm_engine_ref_lock:
                if _llm_watchdog_engine_refs.get(key) is ref:
                    _llm_watchdog_engine_refs.pop(key, None)
            continue
        if getattr(engine, "_hb", None) is None:
            # No per-engine inputs (pre-#1261 test fake) — the legacy
            # global evaluation below covers it.
            continue
        per_engine.append(engine)
    if per_engine:
        for engine in per_engine:
            dead = getattr(engine, "is_dead", None)
            if callable(dead) and dead():
                continue
            running = getattr(engine, "is_running", None)
            if callable(running) and not running():
                continue
            hb = engine._hb
            deadline = getattr(engine, "_step_deadline", 0.0)
            window = getattr(engine, "_step_window", 0.0)
            if deadline == 0.0 or hb == 0.0:
                continue
            if window <= 0.0:
                window = _LLM_WATCHDOG_TIMEOUT_S
            if now - hb <= window:
                continue
            # G2-SR: a media job starves every LLM worker on the shared
            # Metal command queue (not a hang) — defer, bounded.
            if is_media_job_active():
                defer_elapsed = _media_defer_elapsed_locked(now)
                if defer_elapsed < _LLM_WATCHDOG_MEDIA_DEFER_S:
                    if _media_defer_claim_log_slot():
                        logger.warning(
                            "G2 per-engine watchdog: engine %s heartbeat "
                            "stale %.0fs but media job active — deferring "
                            "recovery (GPU starvation suspected, not hang).",
                            getattr(engine, "_engine_id", "?"),
                            now - hb,
                        )
                    continue
                logger.error(
                    "G2 per-engine watchdog: media job active for %.0fs "
                    "with engine %s heartbeat stale %.0fs — exceeded "
                    "media defer budget (%ds). Recovering; the media job "
                    "may be stuck.",
                    defer_elapsed,
                    getattr(engine, "_engine_id", "?"),
                    now - hb,
                    int(_LLM_WATCHDOG_MEDIA_DEFER_S),
                )
            with _llm_executor_poison_lock:
                if _llm_executor_poisoned:
                    return
            # #1179: progress check — heartbeat only advances BETWEEN
            # steps, so one legitimately-slow step looks identical to a
            # hang. Read this engine's step counter; if it advanced since
            # the last tick the worker is slow, not hung.
            key = getattr(engine, "_engine_id", None) or str(id(engine))
            engine_steps = -1
            try:
                engine_steps = int(getattr(engine, "_steps_executed", -1))
            except Exception:
                engine_steps = -1
            if engine_steps >= 0:
                last_steps = _llm_watchdog_last_steps_by_id.get(key, -1)
                if engine_steps != last_steps:
                    _llm_watchdog_last_steps_by_id[key] = engine_steps
                    if _llm_progress_defer_logged:
                        _llm_progress_defer_logged = False
                    continue
            _llm_watchdog_last_steps_by_id[key] = engine_steps
            logger.error(
                "G2 per-engine watchdog: engine %s worker hung for %.0fs "
                "(own heartbeat stale, steps frozen at %d) — targeted "
                "recovery: mark dead + cancel loop task + fail requests + "
                "pool reload (#1261). Sibling engines unaffected.",
                key,
                now - hb,
                engine_steps,
            )
            if not engine.is_dead():
                engine.mark_dead(
                    "G2 hung LLM worker thread (heartbeat stale %.0fs, "
                    "#1261 per-engine watchdog)" % (now - hb)
                )
            _recover_wedged_engine(engine, now - hb)
            # #1176 Bug 3: each wedged engine abandons an executor thread
            # holding GPU memory — count toward the fatal threshold, same
            # hazard as the legacy path.
            _llm_poison_count += 1
            if _llm_poison_count >= _LLM_POISON_FATAL_THRESHOLD:
                from .utils.fatal import fatal_exit

                fatal_exit(
                    f"G2 per-engine watchdog: {_llm_poison_count} "
                    f"consecutive wedge events (threshold="
                    f"{_LLM_POISON_FATAL_THRESHOLD}) — abandoned engine "
                    f"threads hold GPU memory that cannot be reclaimed. "
                    f"Restart to recover."
                )
        return
    # ---- legacy process-global evaluation (no per-engine inputs) ----
    with _llm_heartbeat_lock:
        hb = _llm_heartbeat
        deadline = _llm_step_deadline
        window = _llm_step_window
    if deadline == 0.0 or hb == 0.0:
        return
    if window <= 0.0:
        window = _LLM_WATCHDOG_TIMEOUT_S
    now = time.monotonic()
    # A step is pending (deadline != 0) and the heartbeat has not
    # advanced within the watchdog window — the worker is hung.
    # #1179: the window is per-burst (may be scaled up for a large
    # pending prefill chunk — see _llm_watchdog_window_for_pending).
    if now - hb > window:
        # G2-SR: if a media job is active, the LLM worker is likely
        # starved on the shared Metal command queue (not hung). Defer
        # poison so the engine survives; the heartbeat advances once
        # the media job releases the GPU. Bounded by the media defer
        # budget so a truly stuck media job still triggers recovery.
        if is_media_job_active():
            defer_elapsed = _media_defer_elapsed_locked(now)
            if defer_elapsed < _LLM_WATCHDOG_MEDIA_DEFER_S:
                if _media_defer_claim_log_slot():
                    logger.warning(
                        "G2 llm watchdog: heartbeat stale %.0fs but "
                        "media job active — deferring poison (GPU "
                        "starvation suspected, not hang). LLM will "
                        "recover when the media job releases the GPU.",
                        now - hb,
                    )
                return
            else:
                logger.error(
                    "G2 llm watchdog: media job active for %.0fs, "
                    "heartbeat stale %.0fs — exceeded media defer budget "
                    "(%ds). Poisoning; the media job may be stuck.",
                    defer_elapsed,
                    now - hb,
                    _LLM_WATCHDOG_MEDIA_DEFER_S,
                )
                # fall through to poison
        with _llm_executor_poison_lock:
            if _llm_executor_poisoned:
                return
        # #1179: progress check — heartbeat only advances BETWEEN steps,
        # so one legitimately-slow step (a 16k-token prefill chunk under
        # multi-process GPU contention can exceed the watchdog window
        # while still making progress) looks identical to a hang. Read
        # the engine's step counter: if it advanced since the last tick
        # the worker completed a step and is slow, not hung. Defer poison
        # so a healthy engine is not killed mid-burst (the poison ->
        # fail_all -> mark-dead cascade is what wedged recovery in
        # production). When the counter is unavailable (-1) or frozen,
        # fall through to the hang path as before.
        with _llm_engine_ref_lock:
            ref = _llm_watchdog_engine_ref
        engine_for_progress = ref() if ref is not None else None
        engine_steps = -1
        if engine_for_progress is not None:
            try:
                engine_steps = int(engine_for_progress._steps_executed)
            except Exception:
                engine_steps = -1
        if engine_steps >= 0:
            if engine_steps != _llm_watchdog_last_steps:
                _llm_watchdog_last_steps = engine_steps
                if _llm_progress_defer_logged:
                    _llm_progress_defer_logged = False
                return
            if not _llm_progress_defer_logged:
                _llm_progress_defer_logged = True
                logger.warning(
                    "G2 llm watchdog: heartbeat stale %.0fs and step "
                    "counter frozen at %d — confirming hang before poison",
                    now - hb,
                    engine_steps,
                )
        _llm_watchdog_last_steps = engine_steps
        logger.error(
            "G2 llm watchdog: worker thread hung for %.0fs (heartbeat "
            "stale). Poisoning llm executor + marking engine dead for "
            "pool auto-rebuild (#862). The stuck thread is abandoned; "
            "the pool will evict + reload on the next request.",
            now - hb,
        )
        poison_executor("llm")
        # #1176 Bug 3: increment consecutive poison counter. Each poison
        # abandons a stuck Metal thread holding GPU memory. If the count
        # crosses the threshold, the process can't recover — fatal_exit
        # so the supervisor restarts clean. reset_llm_executor_poison
        # zeroes the counter on successful engine reload.
        _llm_poison_count += 1
        if _llm_poison_count >= _LLM_POISON_FATAL_THRESHOLD:
            from .utils.fatal import fatal_exit

            fatal_exit(
                f"G2 llm watchdog: {_llm_poison_count} consecutive "
                f"poison events (threshold="
                f"{_LLM_POISON_FATAL_THRESHOLD}) — stuck Metal "
                f"threads hold GPU memory that cannot be reclaimed. "
                f"Restart to recover."
            )
        # G2 auto-rebuild (#862): mark the live engine dead so
        # EnginePool.get_engine triggers EF-1 lazy reload (evict +
        # _load_engine) on the next request, instead of leaving the
        # engine reported as "loaded" while every request hangs. The
        # stuck loop task is cancelled by EngineCore.stop() during
        # _detach_engine. mark_dead is a sync flag set + log — safe
        # to call from this watchdog thread.
        with _llm_engine_ref_lock:
            ref = _llm_watchdog_engine_ref
        if ref is not None:
            engine = ref()
            if engine is not None and not engine.is_dead():
                engine.mark_dead(
                    "G2 hung LLM worker thread (heartbeat stale %.0fs)" % (now - hb)
                )
                # #1179: don't wait for new HTTP traffic to trigger the
                # pool reload — the request-path guard may never fire
                # while every request hangs on the wedged executor.
                # Schedule the dead-engine unload from this watchdog
                # thread via the engine's loop. If the loop itself is
                # wedged the callback queues harmlessly; the scaled
                # watchdog window + bounded add_request prevent that
                # wedge in the first place.
                loop_ref = getattr(engine, "_loop", None)
                if loop_ref is not None and loop_ref.is_running():
                    try:
                        from .api._guards import _trigger_poisoned_engine_reload

                        loop_ref.call_soon_threadsafe(_trigger_poisoned_engine_reload)
                        logger.info(
                            "G2 watchdog: scheduled dead-engine unload "
                            "on the event loop (#1179 recovery)"
                        )
                    except Exception:
                        logger.debug(
                            "watchdog reload scheduling failed",
                            exc_info=True,
                        )


def _llm_watchdog_tick() -> None:
    while not _llm_watchdog_stop.is_set():
        _llm_watchdog_stop.wait(10.0)
        if _llm_watchdog_stop.is_set():
            break
        _llm_watchdog_check()


def start_llm_watchdog() -> None:
    global _llm_watchdog_thread
    if _llm_watchdog_thread is not None and _llm_watchdog_thread.is_alive():
        return
    _llm_watchdog_stop.clear()
    _llm_watchdog_thread = threading.Thread(
        target=_llm_watchdog_tick, name="mlx-llm-watchdog", daemon=True
    )
    _llm_watchdog_thread.start()
    logger.info("G2 llm watchdog started (timeout=%.0fs)", _LLM_WATCHDOG_TIMEOUT_S)


def stop_llm_watchdog() -> None:
    global _llm_watchdog_thread
    _llm_watchdog_stop.set()
    # Join so an immediate start_llm_watchdog() doesn't see the dying thread
    # as alive and silently skip the restart (watchdog never ticks again).
    t = _llm_watchdog_thread
    if t is not None and t is not threading.current_thread():
        t.join(timeout=2.0)
    if t is not None and not t.is_alive():
        _llm_watchdog_thread = None


def poison_executor(pool_type: str = "video") -> None:
    # Mark a pool's executor poisoned and swap in a replacement so new work
    # is not queued behind a stuck worker (#811 R-3). The old executor is
    # NOT shut down (shutting it down would block on the hung thread); it is
    # abandoned to the process lifetime. MLX weights are thread-local, so
    # the replacement worker reloads on first use.
    global _video_executor_poisoned
    global _image_executor_poisoned
    global _llm_executor_poisoned
    global _audio_executor_poisoned
    global _laya_executor_poisoned
    # Set poisoned flag BEFORE the exec_ None check — the flag marks the
    # subsystem poisoned regardless of whether the executor was ever
    # initialized (a backend TimeoutError can fire before get_executor
    # is called, leaving _global_executors without the pool entry).
    # Audit L1: check and set under the SAME per-pool lock. The legacy
    # video/image split let two racing callers both pass the check, then
    # each swapped in a fresh executor — the first replacement was
    # abandoned (leaked thread) and the poison was logged twice.
    if pool_type == "video":
        with _video_executor_poison_lock:
            if _video_executor_poisoned:
                return
            _video_executor_poisoned = True
    elif pool_type == "image":
        with _image_executor_poison_lock:
            if _image_executor_poisoned:
                return
            _image_executor_poisoned = True
    elif pool_type == "audio":
        with _audio_executor_poison_lock:
            if _audio_executor_poisoned:
                return
            _audio_executor_poisoned = True
    elif pool_type == "laya":
        with _laya_executor_poison_lock:
            if _laya_executor_poisoned:
                return
            _laya_executor_poisoned = True
    with _llm_executor_poison_lock:
        if pool_type == "llm":
            if _llm_executor_poisoned:
                return
            _llm_executor_poisoned = True
        exec_ = _global_executors.get(pool_type)
        if exec_ is None:
            if pool_type == "video":
                logger.error(
                    "video executor POISONED (#811 R-3): a generation hung and "
                    "could not be cancelled. No executor was registered yet. "
                    "RESTART fusion-mlx to recover. Subsequent video requests "
                    "will be rejected."
                )
            elif pool_type == "image":
                logger.error(
                    "image executor POISONED (S5): a generation hung and could "
                    "not be cancelled. No executor was registered yet. "
                    "RESTART fusion-mlx to recover. Subsequent image requests "
                    "will be rejected."
                )
            elif pool_type == "llm":
                logger.error(
                    "llm executor POISONED (G2): worker thread hung and could "
                    "not be cancelled. No executor was registered yet. "
                    "RESTART fusion-mlx to recover. Subsequent LLM requests "
                    "will be rejected with 503."
                )
            elif pool_type == "audio":
                logger.error(
                    "audio executor POISONED (#1189): a TTS/STT/STS/music job "
                    "hung and could not be cancelled. No executor was "
                    "registered yet. RESTART fusion-mlx to recover. "
                    "Subsequent audio requests will be rejected with 503."
                )
            elif pool_type == "laya":
                logger.error(
                    "laya executor POISONED (#1189): a typed-decision predict "
                    "hung and could not be cancelled. No executor was "
                    "registered yet. RESTART fusion-mlx to recover. "
                    "Subsequent laya requests will be rejected with 503."
                )
            else:
                logger.error(
                    "%s executor poisoned but not registered (#811 R-3).",
                    pool_type,
                )
            return
        cfg = _executor_config.get(
            pool_type, {"max_workers": 1, "prefix": f"mlx-{pool_type}"}
        )
        new_exec = concurrent.futures.ThreadPoolExecutor(
            max_workers=cfg["max_workers"],
            thread_name_prefix=cfg["prefix"],
            initializer=_init_mlx_thread,
        )
        _global_executors[pool_type] = new_exec
        if pool_type == "video":
            logger.error(
                "video executor POISONED (#811 R-3): a generation hung and could "
                "not be cancelled. New worker spawned; the stuck thread is "
                "abandoned. RESTART fusion-mlx to reclaim its memory. "
                "Subsequent video requests will reload on the fresh worker."
            )
        elif pool_type == "image":
            logger.error(
                "image executor POISONED (S5): a generation hung and could "
                "not be cancelled. New worker spawned; the stuck thread is "
                "abandoned. RESTART fusion-mlx to reclaim its memory. "
                "Subsequent image requests will reload on the fresh worker."
            )
        elif pool_type == "llm":
            logger.error(
                "llm executor POISONED (G2): worker thread hung (Metal "
                "assertion/OOM). New worker spawned; the stuck thread is "
                "abandoned. RESTART fusion-mlx to reclaim its memory. "
                "Subsequent LLM requests will reload on the fresh worker."
            )
        elif pool_type == "audio":
            logger.error(
                "audio executor POISONED (#1189): a TTS/STT/STS/music job "
                "hung and could not be cancelled. New worker spawned; the "
                "stuck thread is abandoned. RESTART fusion-mlx to reclaim "
                "its memory. Subsequent audio requests will be rejected "
                "with 503 until the poison flag is reset."
            )
        elif pool_type == "laya":
            logger.error(
                "laya executor POISONED (#1189): a typed-decision predict "
                "hung and could not be cancelled. New worker spawned; the "
                "stuck thread is abandoned. RESTART fusion-mlx to reclaim "
                "its memory. Subsequent laya requests will be rejected "
                "with 503 until the poison flag is reset."
            )
        else:
            logger.error("%s executor replaced after a hung job (#811 R-3).", pool_type)


@dataclass
class RequestContext:
    collector: RequestOutputCollector
    stream_state: RequestStreamState
    finished_event: asyncio.Event


@dataclass
class EngineConfig:
    model_name: str = ""
    adapter_path: str = ""
    scheduler_config: Any | None = None
    step_interval: float = 0.05
    stream_interval: int = 1
    prefill_eviction_callback: Callable[[Any], Awaitable[bool]] | None = None
    # Decode burst: run several scheduler.step() calls per run_in_executor
    # hand-off instead of one. Each decode token otherwise bounces back to the
    # event loop, ping-ponging the GIL with asyncio + uvicorn on the main
    # thread; bursting keeps the MLX thread holding the GIL continuously.
    # scheduler.step() services aborts/admission/finish every step, so
    # correctness is unchanged. Budget is a TIME ceiling so event-loop pause
    # is bounded consistently across hardware.
    decode_burst_max_steps: int = field(
        default_factory=lambda: int(
            os.environ.get("FUSION_DECODE_BURST_MAX_STEPS", "16")
        )
    )
    decode_burst_budget_single_s: float = field(
        default_factory=lambda: float(
            os.environ.get("FUSION_DECODE_BURST_BUDGET_SINGLE_S", "0.5")
        )
    )
    decode_burst_budget_s: float = field(
        default_factory=lambda: float(
            os.environ.get("FUSION_DECODE_BURST_BUDGET_S", "0.1")
        )
    )


class EngineCore:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: EngineConfig | None = None,
        engine_id: str | None = None,
        force_model_ownership: bool = True,
        executor: Any = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or EngineConfig()
        self._engine_id = engine_id or str(uuid.uuid4())
        self._owns_model = False
        self._closed = False
        # Audit M4: set before cancelling _task in close() so a loop coroutine
        # that resumes after teardown exits instead of touching a nulled
        # scheduler.
        self._closing = False

        registry = get_registry()
        registry.acquire(
            model=model,
            engine=self,
            engine_id=self._engine_id,
            force=force_model_ownership,
        )
        self._owns_model = True

        # Per-engine executor with dedicated mx.Stream (#1248).
        # Each EngineCore gets its own thread + GPU stream so different
        # models can run scheduler.step() concurrently.
        # E-12 (#811): do NOT create the stream here on the main thread —
        # _make_scheduler() reassigns self._mlx_stream to the executor
        # thread's default stream (the one weights bind to). A stream
        # created here on the main thread would be leaked (never closed),
        # accumulating across reload churn. Defer; the scheduler create on
        # the executor thread sets the canonical stream.
        self._mlx_stream = None
        if executor is not None:
            # Reuse caller-provided executor (BatchedEngine._start_llm's
            # _model_load_executor) so scheduler creation + model load + step
            # run on the SAME thread. MLX 0.31.3+ binds model weights to the
            # stream of the thread that first touches them; creating the
            # scheduler on a different thread than load -> cross-thread weight
            # access -> "There is no Stream(gpu, N) in current thread" (#KV-0).
            self._mlx_executor = executor
        else:
            self._mlx_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"mlx-engine-{self._engine_id[:8]}",
                initializer=_init_mlx_thread,
            )

        # Scheduler must be created on the executor thread so it uses the
        # thread-local MLX stream (not the main thread's stream).
        from .scheduler import Scheduler, SchedulerConfig

        scheduler_config = self.config.scheduler_config or SchedulerConfig()
        if self.config.adapter_path:
            from .cache.model_fingerprint import adapter_model_cache_identity

            scheduler_config.adapter_cache_identity = adapter_model_cache_identity(
                self.config.model_name, self.config.adapter_path
            )
        self.scheduler: Scheduler | None = None
        _sched_result: list = []

        def _make_scheduler():
            # Resolve the stream ON the executor thread so it is the SAME
            # default stream model load used there. MLX 0.31.3+ binds weights
            # to the load thread's default stream; using a different stream
            # (new_thread_local_stream created in __init__ on the main thread)
            # -> cross-stream "There is no Stream(gpu, N) in current thread"
            # on every forward (#KV-0).
            self._mlx_stream = mx.default_stream(mx.default_device())
            sched = Scheduler(
                model=model,
                tokenizer=tokenizer,
                config=scheduler_config,
                stream=self._mlx_stream,
            )
            # CS-3 (#811 audit 0906): stamp the SSD hot-cache layer signature
            # now that the loaded model's real cache types are known. The SSD
            # manager is built in sched_misc init with only expected_num_layers
            # (from config), NOT the live per-layer cache-class signature, so
            # without this refresh the hot cache either adopts whatever the
            # first block happens to carry (wrong on a quant swap) or never
            # invalidates stale blocks from a prior model under the same name.
            # refresh_ssd_layer_signature is a no-op when there is no SSD
            # manager (pure-memory/SSD disabled).
            try:
                sig = sched.refresh_ssd_layer_signature()
                if sig:
                    logger.debug(
                        "SSD layer signature stamped on scheduler build: %d layers",
                        len(sig),
                    )
            except Exception:
                logger.debug(
                    "refresh_ssd_layer_signature on build failed", exc_info=True
                )
            _sched_result.append(sched)

        _fut = self._mlx_executor.submit(_make_scheduler)
        try:
            _fut.result()
        except BaseException:
            # E-13 (#811): _make_scheduler raised (OOM, bad weights, config
            # error). The registry acquired the model above, but without a
            # scheduler the engine is unusable and start() would never be
            # reached to clean up. Release the model now so it is not
            # orphaned in the registry, then re-raise the original error.
            self._owns_model = False
            try:
                get_registry().release(self.model, self._engine_id)
            except Exception:
                logger.debug("registry release on failed init", exc_info=True)
            raise
        self.scheduler = _sched_result[0]
        from .terminal_usage import TerminalUsageRegistry

        self._terminal_usage = TerminalUsageRegistry(scheduler=self.scheduler)

        # Draft-model speculative decode safety gate. The draft-model verify
        # path (``model([D1..DK], cache)``) has not been audited for hybrid
        # recurrent architectures (GatedDeltaNet / Mamba / ArraysCache layers),
        # so it stays disabled for recurrent models until its rejection path is
        # audited the same way n-gram spec's was (see the n-gram block below).
        # N-gram spec is NOT gated here — its rejection path is GDN-safe after
        # the trim + resample fixes. Uses the shared
        # ``model_has_recurrent_cache`` helper (same probe
        # ``enrich_model_config`` runs) so the boot gate and config gate can't
        # drift apart.
        from .model_auto_config import model_has_recurrent_cache

        spec_eligible = not model_has_recurrent_cache(model)
        if not spec_eligible:
            logger.info(
                "Draft-model speculative decode disabled: model has recurrent "
                "(ArraysCache) layers. N-gram spec remains enabled (GDN-safe)."
            )

        # Initialize speculative decode draft model on the executor thread
        from .scheduler.spec_decode import SPEC_DRAFT_MODEL_ENABLED, SpecDecodeState

        if spec_eligible and SPEC_DRAFT_MODEL_ENABLED:

            def _init_draft():
                spec_method = os.environ.get(
                    "FUSION_SPEC_METHOD", "draft_model"
                ).lower()
                draft = None
                if spec_method == "eagle3":
                    from .speculative.eagle3 import Eagle3Speculator

                    draft = Eagle3Speculator()
                    logger.info("Speculative decode: using EAGLE3 method")
                elif spec_method == "medusa":
                    from .speculative.medusa import MedusaSpeculator

                    draft = MedusaSpeculator()
                    logger.info("Speculative decode: using MEDUSA method")
                else:
                    from .speculative.draft_model import DraftModelDecoder

                    draft = DraftModelDecoder()

                loaded = draft.load()
                if loaded:
                    # model_name is an EngineConfig dataclass field, not an
                    # EngineCore attribute — use self.config.model_name.
                    target_name = getattr(self.config, "model_name", "") or ""
                    # Safety guard: refuse to spec-decode if the Eagle3
                    # draft family does not match the loaded target model
                    # (e.g. EAGLE3-LLaMA3 against a Qwen target). Produces
                    # garbage drafts silently otherwise.
                    if (
                        spec_method == "eagle3"
                        and hasattr(draft, "is_compatible")
                        and not draft.is_compatible(target_name)
                    ):
                        logger.warning(
                            "Speculative decode: eagle3 draft incompatible with "
                            "target model %r, disabling spec decode",
                            target_name,
                        )
                        return
                    # #1879: the default draft_model method loads a small
                    # Qwen3 draft (FUSION_DRAFT_MODEL_PATH or the built-in
                    # default path). Speculating with it against a different
                    # model family (e.g. Kimi-Linear-48B) yields ~0%
                    # acceptance, and a draft in the target's own size class
                    # can only lose — both are pure wasted draft + verify
                    # forwards on every decode step (~6 ms/token on the
                    # #1879 bench, exceeding the model time itself). Family
                    # + size-asymmetry gates, same intent as the eagle3
                    # guard above.
                    if spec_method == "draft_model":
                        from .scheduler.spec_decode import (
                            draft_spec_incompatibility_reason,
                        )

                        _why = draft_spec_incompatibility_reason(draft.model, model)
                        if _why:
                            logger.warning(
                                "Speculative decode: draft_model incompatible "
                                "(%s), disabling spec decode (#1879)",
                                _why,
                            )
                            return
                    hidden_capture = None
                    from .speculative.hidden_capture import resolve_text_inner

                    _text_inner = resolve_text_inner(model)
                    if spec_method == "eagle3" and _text_inner is not None:
                        target_embed = getattr(_text_inner, "embed_tokens", None)
                        if target_embed is not None:
                            draft.bind_target_embed_from_model(target_embed)
                        _target_layers = getattr(_text_inner, "layers", None)
                        _num_layers = (
                            len(_target_layers) if _target_layers is not None else 0
                        )
                        if _num_layers > 0 and hasattr(draft, "set_target_num_layers"):
                            draft.set_target_num_layers(_num_layers)
                        capture_layers = getattr(draft, "capture_layers", [8, 16, 31])
                        from .speculative.hidden_capture import HiddenStateCapture

                        hidden_capture = HiddenStateCapture(
                            model, layer_ids=capture_layers
                        )
                        hidden_capture.install()
                        draft.set_hidden_capture(hidden_capture)
                        logger.info(
                            "Speculative decode: eagle3 hidden_capture installed layers=%s",
                            capture_layers,
                        )
                    elif spec_method == "medusa" and _text_inner is not None:
                        draft.bind_target(model)
                        _target_layers = getattr(_text_inner, "layers", None)
                        _num_layers = (
                            len(_target_layers) if _target_layers is not None else 0
                        )
                        if _num_layers > 0 and hasattr(draft, "set_target_num_layers"):
                            draft.set_target_num_layers(_num_layers)
                        capture_layers = getattr(draft, "capture_layers", [])
                        if capture_layers:
                            from .speculative.hidden_capture import (
                                HiddenStateCapture,
                            )

                            hidden_capture = HiddenStateCapture(
                                model, layer_ids=capture_layers
                            )
                            hidden_capture.install()
                            draft.set_hidden_capture(hidden_capture)
                            logger.info(
                                "Speculative decode: medusa hidden_capture installed layers=%s",
                                capture_layers,
                            )
                    elif spec_method in ("eagle3", "medusa"):
                        logger.warning(
                            "Speculative decode: cannot resolve decoder layers on "
                            "%s (wrapper shape unknown) — hidden-state capture "
                            "not installed",
                            type(model).__name__,
                        )
                    self.scheduler._spec_decode_state = SpecDecodeState(
                        draft_model_decoder=draft,
                        hidden_capture=hidden_capture,
                    )
                    logger.info(
                        "Speculative decode: draft model enabled (%s, method=%s, temp=%s)",
                        draft.model_path if hasattr(draft, "model_path") else "?",
                        spec_method,
                        getattr(draft.config, "temperature", "?"),
                    )
                else:
                    logger.info(
                        "Speculative decode: draft model failed to load, disabled"
                    )

            _fut = self._mlx_executor.submit(_init_draft)
            _fut.result()

        # Initialize n-gram speculative decode (CPU-side, zero GPU overhead).
        # GDN-safe: the batched verify ``model([D1..DK], cache)`` and the GDN
        # layer/kernel are correct for multi-token forwards (proven by layer
        # isolation tests — batched S=K equals sequential K×S=1 for conv_state,
        # ssm_state and output). The earlier corruption ("1,2,...,11,21,24,93"
        # repetition on count tasks) was traced to TWO rejection-path bugs in
        # ``_verify_drafts`` / ``ngram_spec_step``, both now fixed:
        #   (1) KVCache was not trimmed on rejection —
        #       ``mlx_cache.trim_prompt_cache`` is a no-op when ANY cache is
        #       non-trimmable (hybrid GDN models have ArraysCache layers), and
        #       it trimmed ``n_rejected`` instead of ``K`` (the replay writes
        #       ``n_accepted`` duplicate entries that must also be dropped). The
        #       rejection path now trims each trimmable cache directly by ``K``.
        #   (2) The bonus token used ``resample_idx = min(n_accepted, K-1)``,
        #       which on rejection selects the prediction AFTER the first
        #       rejected draft; the correct index is ``n_accepted - 1`` (pred
        #       after the last ACCEPTED draft).
        # With both fixed, n-gram spec is token-for-token coherent with pure
        # decode on the GDN model (verified standalone, K=3, count-1-to-50).
        # Losslessness is covered by tests/integration/test_ngram_spec_gdn_coherence.py.
        from .scheduler.ngram_spec import NGRAM_SPEC_ENABLED, NGramSpecState

        if NGRAM_SPEC_ENABLED:
            self.scheduler._ngram_spec_state = NGramSpecState()
            logger.info(
                "N-gram speculative decode: enabled (order=%d, num_draft=%d)",
                self.scheduler._ngram_spec_state.predictor.order,
                self.scheduler._ngram_spec_state.predictor.num_draft,
            )

        self._active_contexts: dict[str, RequestContext] = {}

        # Finish timestamps for orphan-collector reaping (#1154).
        self._finished_at: dict[str, float] = {}
        self._last_reap = 0.0

        self._running = False
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        # Lever-3 idle warm path: while the engine has no requests, replay
        # prefill-only on the hottest prompt heads from the warm list so the
        # prefix cache is hot before real traffic arrives. State: idle-since
        # timestamp (None = engine busy), pending head texts queued for this
        # idle period, and a monotonically increasing warm request seq.
        self._warm_idle_since: float | None = None
        self._warm_pending: list[str] = []
        self._warm_seq = 0
        # One warm round per idle episode: set when the pending queue drains,
        # cleared only by real (non-warm) traffic. Without this latch the
        # replay loop never ends while the server is idle: each warm replay
        # made the engine busy, the busy branch reset the idle clock, and 8s
        # later the full head list was queued again — an 8k-token prefill
        # burst every idle-threshold seconds for as long as no traffic came.
        self._warm_round_done = False
        self._start_time: float | None = None
        self._steps_executed = 0
        # #1261: per-engine watchdog inputs. The module-level _llm_heartbeat
        # trio is shared by every engine in the process; a wedged engine's
        # stale heartbeat was masked by any sibling still generating. These
        # are written by this engine's own loop/_step_burst (single writer)
        # and read by the watchdog thread — GIL-atomic attribute access.
        self._hb = 0.0
        self._step_window = 0.0
        self._step_deadline = 0.0
        # Lock-free stats snapshot for the /metrics render path: the render
        # thread must never call scheduler.get_stats() directly — that takes
        # the paged-cache block/free-queue locks, which the executor thread
        # holds for the whole of a long prefill/decode step, so /metrics
        # rendered 503-timeout (>10s) whenever a big generation was active.
        # The engine loop refreshes this dict after each step burst; readers
        # get the last completed step's numbers instead of blocking.
        self._stats_snapshot: dict[str, Any] = {}
        # #1197 stage 2: LLM throughput quality signal for the pacing
        # controller. Windowed steps/s vs the engine's own learned solo
        # baseline (running max) — a drop below 0.85 sustained shrinks
        # AGGRESSOR class budgets (never the llm's own).
        self._tps_window_start = time.monotonic()
        self._tps_window_steps = 0
        self._tps_baseline = 0.0
        # P2-7: consecutive-error counter for the engine-loop circuit breaker.
        self._consecutive_loop_errors = 0
        # AS-13 (#0907 audit): signature of the last loop error. The counter
        # only accumulates for the SAME repeating fault; a changed signature
        # resets it to 1, so 20 independent one-shot transients (different
        # prompts each OOMing once) cannot trip the breaker while a genuine
        # persistent fault (same KV/model error each step) still crosses fast.
        self._last_loop_error_sig: str | None = None
        # EF-1 (#0907 audit): dead-engine flag. Set when the engine loop
        # stops on repeated failures (circuit-breaker trip) or on an
        # unrecoverable BaseException, so EnginePool can reject new
        # requests and evict/reload instead of leaving the engine reported
        # as "loaded" while every new request hangs on a dead loop.
        self._engine_dead: bool = False
        self._engine_dead_reason: str | None = None
        # #1770: degraded flag — set while the last loop iteration failed
        # (step error escaped the scheduler). A degraded engine keeps
        # running (the next successful step clears it) but /health reports
        # status "degraded" so orchestrators can tell healthy from
        # broken-but-alive instead of trusting garbage output.
        self._degraded_reason: str | None = None
        logger.debug("Engine %s initialized", self._engine_id)

    async def start(self) -> None:
        if self._running:
            return
        self._loop = asyncio.get_running_loop()
        self._wake_event = asyncio.Event()
        self._running = True
        # EF-1: a fresh start clears any prior dead flag so a reloaded
        # engine is treated as healthy until it faults again.
        self._engine_dead = False
        self._engine_dead_reason = None
        self._degraded_reason = None
        # AS-13: clear the per-signature breaker state for a fresh loop.
        self._consecutive_loop_errors = 0
        self._last_loop_error_sig = None
        self._start_time = time.time()
        self._task = asyncio.create_task(self._engine_loop())
        # #1261: a loop task that ends while the engine still believes it is
        # running means the loop exited without the EF-1 dead-flag paths —
        # mark dead so the pool reloads instead of serving a dead loop.
        self._task.add_done_callback(self._on_loop_task_done)
        # G2: start llm worker watchdog (detects hung Metal thread).
        start_llm_watchdog()
        # G2 auto-rebuild (#862): a fresh start clears any inherited poison
        # flag so a rebuilt engine (after pool evict + reload) does not
        # fast-fail its first step. The flag is module-level and survives
        # an engine swap; without this reset the new loop would 503 every
        # request and never recover.
        reset_llm_executor_poison()
        # G2 auto-rebuild (#862): register this engine so the watchdog can
        # mark it dead on hung-worker detection, triggering EF-1 pool reload.
        register_llm_engine_for_watchdog(self)
        logger.info("Engine started")

    async def stop(self) -> None:
        self._running = False
        # G2: unregister this engine before stopping the watchdog so a
        # racing tick does not mark a stopping engine dead. #1261: drop only
        # THIS engine's registry entry — other resident engines stay watched.
        unregister_llm_engine_from_watchdog(self)
        # G2: stop the shared watchdog thread only when the LAST engine in
        # the process stops — stopping one engine used to kill the watchdog
        # for every remaining engine (#1261).
        if not llm_watchdog_has_engines():
            stop_llm_watchdog()
        if self._wake_event is not None:
            self._wake_event.set()
        if self._task:
            self._task.cancel()
            # P2-08 (#0909 audit): don't lose the task reference on
            # timeout. If the engine loop doesn't finish in 5s, keeping
            # _task=None makes it fire-and-forget — the coroutine keeps
            # running with no reference, touching freed state. Retain
            # the ref so close() or a subsequent stop() can re-cancel.
            timed_out = False
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.CancelledError:
                pass
            except TimeoutError:
                timed_out = True
                logger.warning(
                    "stop(): engine loop did not finish in 5s, "
                    "keeping task ref for cleanup"
                )
            if not timed_out:
                self._task = None
        # P1-02 (#0910 audit): fail all in-flight requests BEFORE nulling
        # the loop. generate()/stream_outputs() await ctx.finished_event;
        # without a terminal error the event is never set and consumers
        # hang forever, exhausting HTTP connection pools.
        try:
            self._fail_unfinished_contexts("engine stopped")
        except Exception:
            logger.debug("fail_unfinished_contexts on stop failed", exc_info=True)
        self._wake_event = None
        self._loop = None
        logger.info("Engine stopped")

    def is_running(self) -> bool:
        return self._running

    def is_dead(self) -> bool:
        # EF-1 (#0907 audit): true once the engine loop has stopped on a
        # circuit-breaker trip or unrecoverable BaseException. EnginePool
        # consults this to reject new requests and trigger evict/reload.
        return self._engine_dead

    def is_degraded(self) -> bool:
        # #1770: true while the most recent engine-loop iteration failed.
        # A degraded engine still runs (the next successful step clears
        # the flag) but /health reports status "degraded" — the #1770
        # incident showed a broken engine reporting healthy while every
        # generation produced garbage.
        return self._degraded_reason is not None

    @property
    def degraded_reason(self) -> str | None:
        return self._degraded_reason

    @property
    def dead_reason(self) -> str | None:
        return self._engine_dead_reason

    def mark_dead(self, reason: str) -> None:
        # RT-07 (#0910 audit): external callers (LoRA swap failure) can
        # mark the engine dead so the pool evicts + reloads rather than
        # serving with corrupt weights.
        self._engine_dead = True
        self._engine_dead_reason = reason
        logger.error("Engine marked dead: %s", reason)

    def _on_loop_task_done(self, task: "asyncio.Task") -> None:
        # #1261: a loop task that ends while the engine still thinks it is
        # running means the loop exited without the EF-1 dead-flag paths
        # (poison exit / circuit breaker / BaseException handler) having
        # run — e.g. an exception escaping the loop's own handlers. Mark
        # dead so the pool reloads instead of serving a dead loop forever.
        if self._engine_dead or not self._running:
            return
        if task.cancelled():
            return
        self.mark_dead(
            "engine loop task ended unexpectedly "
            f"({task.exception()!r}) (#1261 loop-death callback)"
        )

    def _touch_heartbeat(self) -> None:
        # #1261: per-engine heartbeat alongside the legacy global one — the
        # watchdog evaluates each engine's own staleness independently so a
        # wedged engine cannot hide behind a sibling's fresh heartbeat.
        # One time.monotonic() read shared by both clocks (the global write
        # mirrors update_llm_heartbeat but reuses the same timestamp).
        global _llm_heartbeat
        now = time.monotonic()
        self._hb = now
        with _llm_heartbeat_lock:
            _llm_heartbeat = now

    def _wake_engine_loop(self) -> None:
        """Wake the idle engine loop after scheduler-visible state changes."""
        event = getattr(self, "_wake_event", None)
        loop = getattr(self, "_loop", None)
        if event is None or loop is None:
            return
        if loop.is_closed():
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            event.set()
        else:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                # P3-03: TOCTOU — loop may have closed between the is_closed()
                # check above and this call. Swallow to avoid spurious errors
                # during shutdown races.
                pass

    def _step_burst(self) -> list:
        """Run scheduler.step() several times in one executor hand-off.

        Each decode token otherwise bounces back to the event loop, which
        ping-pongs the GIL with asyncio + uvicorn on the main thread.
        Chaining a few steps lets the MLX thread hold the GIL continuously.

        scheduler.step() services aborts/admission/finish every step, so
        correctness is unchanged; the only cost is event-loop responsiveness,
        bounded by decode_burst_budget_s. Stops early when no work remains, a
        prefill eviction needs the (async) callback, or the budget elapses.

        Runs on the MLX executor thread. Returns the SchedulerOutputs in order.
        """
        # G2: heartbeat so the watchdog knows the worker is alive.
        self._touch_heartbeat()
        max_steps = self.config.decode_burst_max_steps
        # macOS P-core scheduling hint (W5 4-conc load-sensitivity axis):
        # rapid-mlx measured this as the main defense of per-step latency
        # against machine load; scheduling-only, outputs unaffected.
        # #2174: the burst budget starts BEFORE the first step. A slow first
        # step (e.g. a late prefill chunk) has already consumed the budget;
        # _burst_extend's deadline never preempts an individual step, it only
        # stops the burst from extending an already over-budget burst.
        burst_start = time.monotonic()
        with step_workgroup.interval():
            outputs = [self.scheduler.step()]
        if max_steps <= 1:
            return outputs
        if not self._burst_ttft_flush_enabled():
            return self._burst_extend(outputs, max_steps, burst_start)
        # TTFT flush (#1879 first-burst finding): a burst holds its outputs
        # on the executor thread until all max_steps run or the budget
        # elapses, so a request's first token waits (burst-1) extra decode
        # steps (~8.5ms each at 16 steps on M5 Max). When any step just
        # produced the first token of a request, return immediately so the
        # engine loop flushes it; later bursts run full length for
        # throughput.
        if self._burst_has_first_token(outputs[-1]):
            return outputs
        return self._burst_extend(outputs, max_steps, burst_start)

    def _burst_ttft_flush_enabled(self) -> bool:
        return os.environ.get("FUSION_DECODE_BURST_TTFT_FLUSH", "1") not in (
            "0",
            "false",
            "no",
            "off",
        )

    @staticmethod
    def _burst_has_first_token(last_output) -> bool:
        for req_output in getattr(last_output, "outputs", None) or []:
            new_tokens = len(getattr(req_output, "new_token_ids", None) or [])
            if new_tokens and req_output.completion_tokens == new_tokens:
                return True
        return False

    def _burst_extend(self, outputs: list, max_steps: int, burst_start: float) -> list:
        running = getattr(self.scheduler, "running", None)
        single = running is None or len(running) <= 1
        budget = (
            self.config.decode_burst_budget_single_s
            if single
            else self.config.decode_burst_budget_s
        )
        if budget <= 0:
            return outputs
        # #2174: counted from before the first step, not from here.
        deadline = burst_start + budget
        while len(outputs) < max_steps:
            last = outputs[-1]
            if (
                not last.has_work
                or not self.scheduler.has_requests()
                or last.prefill_eviction_request is not None
                or time.monotonic() >= deadline
            ):
                break
            if self._burst_ttft_flush_enabled() and self._burst_has_first_token(last):
                break
            # P2-03 (#0909 audit): if the Nth step raises, deliver the
            # N-1 already-generated outputs instead of losing them.
            # The engine_loop will process the partial results, and the
            # next _step_burst call will re-trigger the error so the
            # circuit breaker can handle it normally.
            try:
                with step_workgroup.interval():
                    outputs.append(self.scheduler.step())
            except Exception:
                logger.warning(
                    "_step_burst: step %d failed, returning %d partial outputs",
                    len(outputs),
                    len(outputs),
                    exc_info=True,
                )
                break
            self._touch_heartbeat()
        return outputs

    def _warm_tick(self, now: float, busy: bool) -> None:
        # Lever-3 idle warm path: while idle, queue prefill-only replay
        # requests for the hottest warm-list heads (max_tokens=1 so the
        # normal prefill + store-cache machinery runs untouched). Real
        # traffic always wins: warm requests are only queued when the
        # scheduler is empty, and they cost one prefill chunk if traffic
        # lands mid-warm. All failures are non-fatal.
        try:
            from .cache.warm_list import get_warm_list

            get_warm_list().flush_if_stale(now)
        except Exception as e:
            logger.debug("warm-list: stale flush failed (non-fatal): %s", e)
        if busy:
            # Warm replays make the engine busy too, so only real traffic
            # resets the idle clock and re-arms the round latch. Resetting on
            # any busy tick turned the replay into an endless cycle: replay
            # -> busy reset -> idle threshold -> requeue -> replay ...
            if self._warm_has_real_traffic():
                self._warm_idle_since = None
                self._warm_round_done = False
                # Keep _warm_pending: real traffic landing mid-round must not
                # discard the remaining heads; they wait for the next idle
                # period (the pending path re-fires once queues empty).
            return
        try:
            from .cache.warm_list import (
                get_warm_list,
                warm_idle_threshold_s,
                warm_topk,
            )

            wl = get_warm_list()
            if wl.stats().get("disabled"):
                return
            if self._warm_idle_since is None:
                self._warm_idle_since = now
                return
            if self._warm_pending:
                if self.scheduler.has_requests():
                    return
                head = self._warm_pending.pop(0)
                self._warm_seq += 1
                req = Request(
                    request_id=f"warm-{self._warm_seq}",
                    prompt=head,
                    sampling_params=SamplingParams(temperature=0.0, max_tokens=1),
                    # Below every real request (default priority 0): when
                    # traffic lands mid-round, the probe must jump ahead of
                    # the remaining warm heads instead of queueing behind
                    # up to topk x head_ids tokens of prefill (measured
                    # +4.9s median at defaults — Gate W3).
                    priority=10,
                )
                req._warm_request = True
                self.scheduler.add_request(req)
                logger.info(
                    "warm-list: warm request %s queued (%d head(s) left)",
                    req.request_id,
                    len(self._warm_pending),
                )
                if not self._warm_pending:
                    # Queue drained: latch the round so idle time alone never
                    # requeues — only real traffic re-arms it (busy branch).
                    self._warm_round_done = True
                return
            if self._warm_round_done:
                return
            if now - self._warm_idle_since < warm_idle_threshold_s():
                return
            self._warm_pending = [head for _, head in wl.top_heads(warm_topk())]
            if self._warm_pending:
                logger.info(
                    "warm-list: idle %.0fs, queueing %d head(s) for prefix warm",
                    now - self._warm_idle_since,
                    len(self._warm_pending),
                )
        except Exception as e:
            logger.debug("warm-list: warm tick failed (non-fatal): %s", e)

    def _warm_has_real_traffic(self) -> bool:
        # True when any scheduler queue holds a non-warm request. Warm replay
        # requests must not count as traffic: treating them as busy reset the
        # idle clock and produced an endless idle replay loop.
        s = self.scheduler
        for q in (
            getattr(s, "waiting", ()),
            getattr(s, "prefilling", ()),
            getattr(s, "running", ()),
        ):
            for r in q:
                if not getattr(r, "_warm_request", False):
                    return True
        return False

    async def _engine_loop(self) -> None:
        """Main engine loop — runs scheduler steps on the MLX executor.

        All scheduler steps run on _mlx_executor (single-worker thread) to
        guarantee that MLX GPU operations are never concurrent.
        """
        loop = asyncio.get_running_loop()
        step_interval = self.config.step_interval
        stream_interval = self.config.stream_interval
        use_simple_streaming = stream_interval == 1

        while self._running:
            # Audit M4: close() cancels this task without awaiting it, then
            # nulls scheduler/model. Stop here before the body touches them.
            if self._closing:
                logger.debug("Engine loop exiting: engine is closing")
                break
            try:
                # G2: if llm executor is poisoned, fast-fail all active
                # requests and stop the loop so the pool can evict + reload
                # (#862). Previously this slept + continued forever, leaving
                # the engine reported as "loaded" while every request 503'd
                # — recovery needed a process restart. Now mark_dead + exit
                # mirrors the EF-1 circuit-breaker path: the pool's
                # get_engine sees is_dead() and rebuilds on the next request.
                if is_llm_executor_poisoned():
                    logger.error(
                        "Engine loop exiting after llm executor poison "
                        "(G2) — marking engine dead for pool auto-rebuild"
                    )
                    self._engine_dead = True
                    self._engine_dead_reason = (
                        "llm executor poisoned (G2): worker thread hung"
                    )
                    failed_ids = await loop.run_in_executor(
                        self._mlx_executor, self.scheduler.fail_all_requests
                    )
                    for rid in failed_ids or []:
                        ctx = self._active_contexts.get(rid)
                        if ctx is not None:
                            try:
                                ctx.collector.put(
                                    RequestOutput(
                                        request_id=rid,
                                        finished=True,
                                        finish_reason="error",
                                        error="engine stopped: llm executor poisoned (G2)",
                                    )
                                )
                            except Exception:
                                pass
                        self._mark_request_finished(rid)
                    leaked = self._fail_unfinished_contexts(
                        "llm executor poisoned (G2): worker thread hung"
                    )
                    if leaked:
                        logger.critical(
                            "G2: %d active context(s) force-finished on "
                            "poison exit to avoid hang",
                            leaked,
                        )
                    self._running = False
                    return
                # Sweep collectors orphaned by client disconnects (throttled).
                # M4: reduced throttle from 1s to 0.2s; hard cap for burst.
                now = time.monotonic()
                force_reap = len(self._finished_at) > 100
                if force_reap or now - self._last_reap >= 0.2:
                    self._last_reap = now
                    self._reap_orphaned_collectors(now)

                if self.scheduler.has_requests():
                    # Lever-3: real traffic cancels the idle-warm window.
                    self._warm_tick(now, True)
                    # #1197: submission pacing gate — the llm step burst
                    # passes the per-class token bucket BEFORE the deadline
                    # is armed (a deferred submission must never leave a
                    # stale armed deadline — the watchdog would false-poison
                    # a paced-but-alive loop). Throttled = defer to the next
                    # loop tick; requests are never errored by the gate.
                    # Never called from inside the executor worker.
                    try:
                        from .pacing import pace_acquire_async

                        if not await pace_acquire_async("llm", 0.05):
                            await asyncio.sleep(0.01)
                            continue
                    except Exception:
                        logger.debug("pacing gate unavailable", exc_info=True)
                    # G2: set step deadline so the watchdog knows a step is
                    # pending. Cleared after run_in_executor returns.
                    # #1179: arm the scaled staleness window too — a large
                    # pending prefill chunk legitimately needs longer than
                    # the base window under GPU contention.
                    global _llm_step_deadline, _llm_step_window
                    step_window = _llm_watchdog_window_for_pending(self.scheduler)
                    with _llm_heartbeat_lock:
                        _llm_step_deadline = time.monotonic() + step_window
                        _llm_step_window = step_window
                    # #1261: mirror the arm on this engine's own watchdog
                    # inputs (the global trio above is process-shared).
                    self._step_window = step_window
                    self._step_deadline = time.monotonic() + step_window
                    try:
                        step_outputs = await loop.run_in_executor(
                            self._mlx_executor, self._step_burst
                        )
                    finally:
                        # A raising or cancelled step must not leave the
                        # deadline/window armed — a leaked window permanently
                        # disarms the watchdog (its staleness comparison
                        # reads _llm_step_window, #1205 CI rest-shard flake).
                        with _llm_heartbeat_lock:
                            _llm_step_deadline = 0.0
                            _llm_step_window = 0.0
                        # #1261: disarm this engine's own watchdog window too.
                        self._step_deadline = 0.0
                        self._step_window = 0.0
                    self._steps_executed += len(step_outputs)
                    self._tps_window_steps += len(step_outputs)
                    self._pacing_tps_signal()
                    # Refresh the lock-free stats snapshot for /metrics:
                    # executor locks are released between step bursts, so
                    # this read is cheap and contention-free here.
                    try:
                        if self.scheduler is not None:
                            self._stats_snapshot = self.scheduler.get_stats()
                    except Exception:
                        # Audit L21: a permanently failing snapshot made
                        # /metrics serve stale numbers with no trace. Warn
                        # once per engine, then keep debug-level noise.
                        if not getattr(self, "_stats_snapshot_warned", False):
                            self._stats_snapshot_warned = True
                            logger.warning(
                                "stats snapshot refresh failed for engine %s; "
                                "/metrics will report the last good snapshot",
                                getattr(self, "_engine_id", "?"),
                                exc_info=True,
                            )
                        else:
                            logger.debug("stats snapshot refresh failed", exc_info=True)
                    # P2-7: a successful step resets the circuit breaker.
                    if self._consecutive_loop_errors:
                        self._consecutive_loop_errors = 0
                        self._last_loop_error_sig = None
                    # #1770: a successful step also clears the degraded
                    # flag — /health returns to "healthy" only after the
                    # engine actually produced a good step again.
                    if self._degraded_reason is not None:
                        logger.info(
                            "Engine %s recovered from loop error: %s",
                            self._engine_id,
                            self._degraded_reason,
                        )
                        self._degraded_reason = None

                    contexts = self._active_contexts
                    eviction_request = None

                    for output in step_outputs:
                        if (
                            eviction_request is None
                            and output.prefill_eviction_request is not None
                        ):
                            eviction_request = output.prefill_eviction_request

                        outputs = output.outputs
                        if not outputs:
                            continue

                        for req_output in outputs:
                            rid = req_output.request_id
                            # #1890: surface the TurboQuant KV conversion on
                            # the output so API responses can flag
                            # precision-affected generations to the client.
                            _tq_map = getattr(
                                self.scheduler, "_tq_quantized_requests", None
                            )
                            if _tq_map:
                                _bits = _tq_map.get(rid)
                                if _bits is not None:
                                    req_output.kv_cache_quantized_bits = _bits
                                if req_output.finished:
                                    _tq_map.pop(rid, None)
                            ctx = contexts.get(rid)
                            if ctx is not None:
                                is_streaming = not ctx.collector.aggregate
                                if use_simple_streaming or is_streaming:
                                    ctx.collector.put(req_output)
                                else:
                                    if ctx.stream_state.should_send(
                                        req_output.completion_tokens,
                                        req_output.finished,
                                    ):
                                        ctx.collector.put(req_output)
                                        ctx.stream_state.mark_sent(
                                            req_output.completion_tokens
                                        )
                            if req_output.finished:
                                self._settle_terminal_usage(rid, req_output)
                                self._mark_request_finished(rid)

                    # Yield to event loop so SSE handlers can flush queued
                    # outputs. For streaming (deque-based collector), this must
                    # happen after every burst to avoid buffering all tokens.
                    # Yield unconditionally: add_request ingestion submits its
                    # executor job from an event-loop handler, so without a
                    # yield here the loop resubmits the next burst first and
                    # the pending add_request loses the executor FIFO race
                    # every round (#1727: warm-replay prefill starved
                    # ingestion ~6s; scheduler-level priority never saw the
                    # request).
                    await asyncio.sleep(0)

                    if eviction_request is not None:
                        callback = self.config.prefill_eviction_callback
                        if callback is not None:
                            logger.info(
                                "Running prefill LRU eviction for request %s",
                                eviction_request.request_id,
                            )
                            # P2-09 (#0909 audit): a non-critical callback
                            # failure must not kill all in-flight requests.
                            # Without this catch, the exception propagates
                            # to the outer except Exception handler which
                            # calls fail_all_requests, destroying every
                            # active request for one eviction miss.
                            try:
                                evicted = await callback(eviction_request)
                            except Exception as cb_exc:
                                logger.warning(
                                    "Prefill eviction callback failed for "
                                    "%s: %s — scheduler will fall back to "
                                    "throttling",
                                    eviction_request.request_id,
                                    cb_exc,
                                )
                                evicted = False
                            if evicted:
                                logger.info(
                                    "Prefill LRU eviction completed for request %s",
                                    eviction_request.request_id,
                                )
                            else:
                                logger.info(
                                    "No idle model evicted for request %s; "
                                    "scheduler will fall back to throttling",
                                    eviction_request.request_id,
                                )
                        else:
                            logger.debug(
                                "Prefill eviction requested for %s but no callback "
                                "is configured",
                                eviction_request.request_id,
                            )
                        continue
                    if not step_outputs[-1].has_work:
                        event = self._wake_event
                        if event is None:
                            await asyncio.sleep(step_interval)
                        else:
                            event.clear()
                            with suppress(TimeoutError):
                                await asyncio.wait_for(
                                    event.wait(), timeout=step_interval
                                )
                else:
                    # Lever-3: idle tick — maybe queue a warm replay.
                    self._warm_tick(now, False)
                    event = self._wake_event
                    if event is None:
                        await asyncio.sleep(step_interval)
                    else:
                        event.clear()
                        if self.scheduler.has_requests():
                            continue
                        with suppress(TimeoutError):
                            await asyncio.wait_for(event.wait(), timeout=step_interval)

            except asyncio.CancelledError:
                # #1879: re-raise — swallowing the cancel here made the task
                # complete "successfully" while _running was still True, so
                # the #1261 done-callback saw exception()=None and marked a
                # live engine dead ("ended unexpectedly (None)") during
                # start/stop churn. Re-raising restores task.cancelled()
                # semantics so the callback's cancelled() guard fires.
                self._running = False
                raise
            except Exception as e:
                import traceback

                logger.error("Engine loop error: %s\n%s", e, traceback.format_exc())

                # #1770: mark degraded immediately and fail every in-flight
                # request loudly. A step that raised leaves the scheduler
                # state untrustworthy — requests processed around the fault
                # would otherwise complete with garbage tokens while /health
                # stayed green (the #1770 incident mode). The P2-7 breaker
                # below still governs when the loop itself stops.
                self._degraded_reason = f"{type(e).__name__}: {e}"
                try:
                    failed_ids = await loop.run_in_executor(
                        self._mlx_executor, self.scheduler.fail_all_requests
                    )
                except Exception:
                    failed_ids = []
                for rid in failed_ids:
                    ctx = self._active_contexts.get(rid)
                    if ctx is not None:
                        try:
                            ctx.collector.put(
                                RequestOutput(
                                    request_id=rid,
                                    finished=True,
                                    finish_reason="error",
                                    error=f"engine step failed: {e}",
                                )
                            )
                        except Exception:
                            pass

                # P2-7: circuit breaker. A persistent scheduler failure (e.g.
                # corrupted KV, broken model forward) would otherwise spin the
                # loop forever — fail_all_requests empties waiting/running so
                # has_requests() returns False, but a re-submitted or stuck
                # request re-triggers the same fault each iteration, burning
                # CPU and flooding logs. After N consecutive errors, stop the
                # loop loudly so the pool can evict and reload the engine.
                # AS-13 (#0907 audit): the counter is now per-fault-signature
                # (type+message), not global. A changed signature resets it to
                # 1, so 20 independent one-shot transients (different prompts
                # each OOMing once) cannot trip the breaker, while a genuine
                # persistent fault (same error each step) still crosses fast.
                # The counter also resets on every successful step.
                sig = f"{type(e).__name__}:{e}"
                if sig == self._last_loop_error_sig:
                    self._consecutive_loop_errors += 1
                else:
                    self._last_loop_error_sig = sig
                    self._consecutive_loop_errors = 1
                if self._consecutive_loop_errors >= 20:
                    logger.critical(
                        "Engine loop hit %d consecutive errors — stopping "
                        "engine to break persistent-failure spin",
                        self._consecutive_loop_errors,
                    )
                    self._running = False
                    # EF-1 (#0907 audit): mark the engine dead so the pool
                    # rejects new requests and evicts/reloads rather than
                    # leaving a stopped loop reported as "loaded".
                    self._engine_dead = True
                    self._engine_dead_reason = (
                        "engine loop stopped after 20 consecutive errors"
                    )
                    try:
                        failed_ids = await loop.run_in_executor(
                            self._mlx_executor, self.scheduler.fail_all_requests
                        )
                    except Exception:
                        failed_ids = []
                    for rid in failed_ids:
                        ctx = self._active_contexts.get(rid)
                        if ctx is not None:
                            try:
                                ctx.collector.put(
                                    RequestOutput(
                                        request_id=rid,
                                        finished=True,
                                        finish_reason="error",
                                        error="engine loop stopped: repeated failures",
                                    )
                                )
                            except Exception:
                                pass
                        self._mark_request_finished(rid)
                    # R-23 (#811): sweep any context fail_all_requests missed
                    # so no consumer hangs on an un-set finished_event.
                    leaked = self._fail_unfinished_contexts(
                        "engine loop stopped: repeated failures"
                    )
                    if leaked:
                        logger.critical(
                            "R-23: %d active context(s) missed by "
                            "fail_all_requests — force-finished to avoid hang",
                            leaked,
                        )
                    return

                # Fail all requests and remove from scheduler to prevent
                # infinite loop (has_requests() must return False).
                def _safe_fail():
                    try:
                        return self.scheduler.fail_all_requests()
                    except Exception:
                        return []

                failed_ids = await loop.run_in_executor(self._mlx_executor, _safe_fail)
                for rid in failed_ids:
                    ctx = self._active_contexts.get(rid)
                    if ctx is not None:
                        ctx.collector.put(
                            RequestOutput(
                                request_id=rid,
                                finished=True,
                                finish_reason="error",
                                error=str(e),
                            )
                        )
                    self._mark_request_finished(rid)
                # R-23 (#811): sweep any context fail_all_requests missed.
                leaked = self._fail_unfinished_contexts(str(e))
                if leaked:
                    logger.critical(
                        "R-23: %d active context(s) missed by "
                        "fail_all_requests — force-finished to avoid hang",
                        leaked,
                    )
                await asyncio.sleep(0.1)
            except BaseException as e:
                # P0-2: KeyboardInterrupt/SystemExit from inside scheduler.step
                # (run on the MLX executor) bypass the Exception branch above.
                # Without this, in-flight requests hang forever: their
                # _active_contexts entries are never cleaned and finished_event
                # is never set. Fail everything loudly, then re-raise so the
                # process interrupt propagates normally.
                # P3-02: do NOT await executor here — Ctrl+C must propagate
                # immediately. _fail_unfinished_contexts handles cleanup
                # synchronously; fail_all_requests on the executor can hang.
                logger.error("Engine loop terminating on %r", e)
                self._running = False
                self._engine_dead = True
                self._engine_dead_reason = f"engine loop terminated on {e!r}"
                leaked = self._fail_unfinished_contexts(
                    f"engine loop terminated: {e!r}"
                )
                if leaked:
                    logger.critical(
                        "R-23: %d active context(s) force-finished on "
                        "BaseException — fail_all_requests skipped for fast "
                        "Ctrl+C propagation",
                        leaked,
                    )
                raise

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        vlm_inputs_embeds: Any | None = None,
        vlm_extra_kwargs: dict[str, Any] | None = None,
        vlm_image_hash: str | None = None,
        vlm_cache_key_start: int = 0,
        vlm_cache_key_ranges: list | None = None,
        specprefill: bool | None = None,
        specprefill_keep_pct: float | None = None,
        specprefill_threshold: int | None = None,
        specprefill_system_end: int | None = None,
        lsa_repair_pages: int = 0,
        streaming: bool = False,
        has_tools: bool = False,
        resume_prompt_cache: list | None = None,
        resume_cached_tokens: int = 0,
        priority: int = 0,
        prefix_id: str | None = None,
        cache_namespace: str = "default",
        adapter_cache_identity: str = "",
        tenant_id: str | None = None,
        prefix_tokens: int | None = None,
        session_id: str | None = None,
        epoch_id: int | None = None,
        kv_branch: Any | None = None,
    ) -> str:
        # P1-7: reject new requests once stop() has torn the engine down.
        # Without this guard add_request enqueues into the scheduler after the
        # engine loop is cancelled, so no one processes the request and the
        # caller hangs forever waiting for output.
        if not self._running:
            logger.error(
                "add_request rejected: engine not running (request_id=%s)",
                request_id,
            )
            raise RuntimeError("engine is not running; request rejected")
        if request_id is None:
            request_id = str(uuid.uuid4())
        if sampling_params is None:
            sampling_params = SamplingParams()

        request = Request(
            request_id=request_id,
            prompt=prompt,
            sampling_params=sampling_params,
            has_tools=bool(has_tools),
            images=images,
            videos=videos,
            vlm_inputs_embeds=vlm_inputs_embeds,
            vlm_extra_kwargs=vlm_extra_kwargs,
            vlm_image_hash=vlm_image_hash,
            vlm_cache_key_start=vlm_cache_key_start,
            vlm_cache_key_ranges=vlm_cache_key_ranges,
            priority=int(priority),
            prefix_id=prefix_id,
            cache_namespace=cache_namespace,
            adapter_cache_identity=adapter_cache_identity,
            tenant_id=tenant_id,
            prefix_tokens=prefix_tokens,
            # #2101 Gap 2: steer-in-place epoch cancellation keys.
            session_id=session_id,
            epoch_id=epoch_id,
            kv_branch=kv_branch,
        )
        # Disconnect KV resume: seed externally-loaded KV (from a disk
        # checkpoint written on a prior disconnect) so add_request's
        # prefix-cache-prep is skipped and the cached tail survives.
        if resume_prompt_cache is not None and resume_cached_tokens > 0:
            request.prompt_cache = list(resume_prompt_cache)
            request.cached_tokens = int(resume_cached_tokens)
        if specprefill is not None:
            request._specprefill_enabled = specprefill
        elif (
            self.scheduler
            and getattr(self.scheduler, "_specprefill_draft_model", None) is not None
        ):
            request._specprefill_enabled = True
        if specprefill_keep_pct is not None:
            request._specprefill_keep_pct = specprefill_keep_pct
        if specprefill_threshold is not None:
            request._specprefill_threshold = specprefill_threshold
        if specprefill_system_end is not None and specprefill_system_end > 0:
            request.specprefill_system_end = specprefill_system_end
        # LSA decode-time repair quota (#1707 / fusion-lsa #12): per-request
        # extra page count the scheduler publishes each step. 0 (default) =
        # pure static tier, no behavior change.
        if lsa_repair_pages:
            request._lsa_repair_pages = int(lsa_repair_pages)

        logger.info(
            "add_request: id=%s, prompt=%r, max_tokens=%d",
            request_id,
            str(prompt)[:100] if isinstance(prompt, str) else f"tokens({len(prompt)})",
            sampling_params.max_tokens,
        )
        self._active_contexts[request_id] = RequestContext(
            collector=RequestOutputCollector(aggregate=not streaming),
            stream_state=RequestStreamState(
                stream_interval=self.config.stream_interval
            ),
            finished_event=asyncio.Event(),
        )
        registry = getattr(self, "_terminal_usage", None)
        if registry is None:
            from .terminal_usage import TerminalUsageRegistry

            registry = TerminalUsageRegistry(scheduler=self.scheduler)
            self._terminal_usage = registry
        registry.start(request_id)

        if self.scheduler:
            # Route through the MLX executor so prefix cache reconstruction
            # (mx.load, mx.concatenate) never races with scheduler.step()
            # on the Metal stream.
            loop = asyncio.get_running_loop()
            try:
                # #1179: bound the wait. The MLX executor is single-worker;
                # when the worker is wedged (or grinding a multi-minute
                # contended prefill) every new request queued here hung
                # forever with no log — the add_request-tail freeze
                # signature. Fail fast instead; the deferred abort below
                # cleans up the late insert.
                await asyncio.wait_for(
                    loop.run_in_executor(
                        self._mlx_executor, self.scheduler.add_request, request
                    ),
                    timeout=_ADD_REQUEST_SUBMIT_TIMEOUT_S,
                )
                # #1717: the insert itself just appended to a queue, but it
                # executed on the single-worker executor BEHIND whatever step
                # was already in flight. Under GPU contention one step can run
                # for minutes (observed: 25-token request waited 113s between
                # this log line and the scheduler insert; completion_tps 0.3
                # with a training child on the GPU). Surface that gap — it is
                # invisible in TTFT, which only measures from generation start.
                _queue_wait = queue_wait_seconds(request)
                if _queue_wait is not None and _queue_wait > _INSERT_QUEUE_WAIT_WARN_S:
                    logger.warning(
                        "add_request: id=%s queue wait %.1fs before scheduler "
                        "insert (single-worker executor busy with in-flight "
                        "step; #1717)",
                        request_id,
                        _queue_wait,
                    )
            except TimeoutError:
                logger.error(
                    "add_request: id=%s admission timed out after %.0fs "
                    "(executor busy or wedged) — failing request, "
                    "scheduler abort enqueued for late insert cleanup",
                    request_id,
                    _ADD_REQUEST_SUBMIT_TIMEOUT_S,
                )
                # No consumer holds this ctx yet (add_request never
                # returned), so plain cleanup is enough.
                self._cleanup_request(request_id)
                try:
                    fut = self._mlx_executor.submit(
                        self.scheduler.abort_request, request_id
                    )
                    # #1354 audit M2: fut.result() blocked the event loop for
                    # up to 5s on a wedged executor (the #1174 silent-hang
                    # signature — every HTTP connection stalls). Wait for the
                    # abort without blocking the loop.
                    await asyncio.wait_for(asyncio.wrap_future(fut), timeout=5.0)
                except Exception as abort_exc:
                    logger.warning(
                        "post-timeout abort for %s failed: %s", request_id, abort_exc
                    )
                raise RuntimeError(
                    f"Request {request_id} admission timed out after "
                    f"{_ADD_REQUEST_SUBMIT_TIMEOUT_S:.0f}s (engine executor "
                    "busy or wedged; retry)"
                )
            except BaseException:
                # If the caller is cancelled or the insert fails, the request
                # never reaches stream_outputs()/generate()'s try/finally, so
                # nothing would mark it finished or clean it up. Drop tracking
                # and abort any partial scheduler insert before re-raising.
                # P0-3: route the abort through the SAME executor step() runs
                # on, so abort_request cannot mutate scheduler.waiting/running
                # concurrently with a step() mid-iteration on the executor
                # thread (deque popleft/append are not atomic).
                # #1354 audit M2: await instead of fut.result() — a caller
                # cancellation on a wedged executor froze the whole event
                # loop for 5s here.
                try:
                    fut = self._mlx_executor.submit(
                        self.scheduler.abort_request, request_id
                    )
                    await asyncio.wait_for(asyncio.wrap_future(fut), timeout=5.0)
                except Exception as abort_exc:
                    logger.debug(
                        "Abort of partial insert for %s failed: %s",
                        request_id,
                        abort_exc,
                    )
                self._cleanup_request(request_id)
                raise
        self._wake_engine_loop()
        return request_id

    async def abort_request(self, request_id: str) -> bool:
        scheduler = getattr(self, "scheduler", None)
        ctx = self._active_contexts.get(request_id)
        # #1056: idempotency — if already finished (normal completion or a
        # prior abort), skip the terminal put to avoid the P2-02
        # double-terminal window (re-abort of a finished request pushed a
        # duplicate "abort" terminal).
        already_finished = ctx is not None and ctx.finished_event.is_set()
        if ctx is not None and not already_finished:
            terminal = RequestOutput(
                request_id=request_id,
                finished=True,
                finish_reason="abort",
                error="Request aborted",
            )
            self._settle_terminal_usage(request_id, terminal, "cancelled")
            ctx.collector.put(terminal)
            self._mark_request_finished(request_id)
            self._wake_engine_loop()
        # #1056: _closed path previously returned False without putting a
        # terminal or marking finished -> a disconnect guard hitting abort
        # during the close race window left the ctx lingering in
        # _active_contexts until close(). Now the terminal is pushed above
        # regardless of _closed state.
        if getattr(self, "_closed", False) or scheduler is None:
            logger.debug(
                "abort for %s: engine closed/scheduler gone — terminal %s",
                request_id,
                "skipped (already finished)" if already_finished else "pushed",
            )
            return False
        result = scheduler.abort_request(request_id)
        registry = getattr(self, "_terminal_usage", None)
        if registry is not None:
            registry.mark_disconnected(request_id)
        return result

    async def drop_cache_segments(
        self, request_id: str, segments: list[tuple[int, int]]
    ) -> int:
        """Queue agent-driven KV segment drops (M9, arXiv 2610.28577).

        Deferred delivery: segments are queued on the scheduler and
        applied inside the next step() on the engine thread; the return
        value is the number of segments QUEUED, not yet applied
        (applied counts land in the scheduler log). Best-effort — a
        queue failure never raises to the caller.
        """
        scheduler = getattr(self, "scheduler", None)
        if scheduler is None or getattr(self, "_closed", False):
            return 0
        if not hasattr(scheduler, "queue_kv_drop"):
            return 0
        queued = 0
        try:
            for start_token, end_token in segments:
                scheduler.queue_kv_drop(request_id, start_token, end_token)
                queued += 1
            self._wake_engine_loop()
        except Exception as exc:
            logger.warning(
                "drop_cache_segments queue failed for %s: %s", request_id, exc
            )
        return queued

    async def abort_all_requests(self) -> int:
        from .utils.proc_memory import get_phys_footprint

        request_ids = list(self._active_contexts.keys())
        ceiling = 0
        sched = self.scheduler
        if sched is not None:
            ceiling = int(getattr(sched, "_memory_hard_limit_bytes", 0) or 0)
        usage = get_phys_footprint()
        usage_gb = usage / (1024**3)
        ceiling_gb = ceiling / (1024**3) if ceiling > 0 else 0.0
        # H4 (#1354 audit): scheduler.abort_request mutates the waiting/running
        # deques that step() pops/appends on the MLX executor thread — deque
        # operations are not atomic across threads. Submit the whole batch to
        # the same single-worker executor that runs step() (the P0-3
        # discipline used by add_request's partial-insert rollback) so only
        # that thread touches the queues. Terminals are still pushed here on
        # the event loop.
        executor = getattr(self, "_mlx_executor", None)
        if request_ids and sched is not None:
            if executor is not None:

                def _abort_queued() -> int:
                    aborted = 0
                    for rid in request_ids:
                        if self.scheduler is not None and self.scheduler.abort_request(
                            rid
                        ):
                            aborted += 1
                    return aborted

                loop = asyncio.get_running_loop()
                aborted_count = await loop.run_in_executor(executor, _abort_queued)
                logger.debug(
                    "abort_all_requests: scheduler aborted %d/%d queued requests",
                    aborted_count,
                    len(request_ids),
                )
            else:
                # Engine close() nulls the executor and the scheduler together;
                # a live scheduler with no executor has no step() thread to
                # race, so the inline path is safe.
                logger.debug("abort_all_requests: no MLX executor; aborting inline")
                for rid in request_ids:
                    if self.scheduler is not None:
                        self.scheduler.abort_request(rid)
        for rid in request_ids:
            ctx = self._active_contexts.get(rid)
            if ctx is not None:
                error_msg = (
                    f"Request aborted: process memory limit exceeded "
                    f"(usage {usage_gb:.1f} GB, ceiling {ceiling_gb:.1f} GB). "
                    "Reduce context size or lower memory_guard_tier."
                    if ceiling > 0
                    else (
                        f"Request aborted: process memory limit exceeded "
                        f"(usage {usage_gb:.1f} GB). "
                        "Reduce context size or lower memory_guard_tier."
                    )
                )
                terminal = RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="error",
                    new_text=f"\n\n[Error: {error_msg}]",
                    error=error_msg,
                )
                self._settle_terminal_usage(
                    rid, terminal, "failed", "memory_pressure_abort"
                )
                ctx.collector.put(terminal)
            self._mark_request_finished(rid)
        if request_ids:
            logger.warning(
                "Aborted %d requests due to memory pressure", len(request_ids)
            )
            self._wake_engine_loop()
            # MLX buffer cache leak fix: after aborting requests the Metal
            # buffer pool still holds temporary tensors from the aborted
            # prefill/decode (attention matrices, intermediate activations).
            # These are NOT freed by the scheduler's deferred abort (which
            # only runs on the next step() — blocked if the current step is
            # stuck in a long MLX op). mx.clear_cache() releases unused
            # buffers immediately, breaking the deadlock where memory stays
            # at 100+ GB after abort and the engine can't process new
            # requests. gc.collect() helps release stranded Python refs to
            # large arrays before the next retry (#1002).
            #
            # #1174: run sync+clear+gc on the MLX executor, NOT the event
            # loop thread. mx.synchronize() is a blocking C call that waits
            # for ALL pending GPU work (across engines sharing the default
            # stream). Running it on the event loop blocks other engines'
            # HTTP responses from being dispatched — the primary cause of
            # the "silent hang" where in-flight requests on non-evicted
            # models vanish without error during eviction.
            try:
                import gc

                import mlx.core as _mx

                def _sync_clear_gc():
                    _mx.synchronize()
                    _mx.clear_cache()
                    gc.collect()

                loop = asyncio.get_running_loop()
                await loop.run_in_executor(self._mlx_executor, _sync_clear_gc)
                logger.info(
                    "Cleared MLX buffer cache after memory-pressure abort "
                    "(freed unused Metal buffers)"
                )
            except Exception as exc:
                logger.debug("mx.clear_cache() after abort failed: %s", exc)
        return len(request_ids)

    def _cleanup_request(self, request_id: str) -> None:
        ctx = self._active_contexts.pop(request_id, None)
        if ctx:
            ctx.collector.clear()
        self._finished_at.pop(request_id, None)

    def _fail_unfinished_contexts(self, error_msg: str) -> int:
        # R-23 (#811): fail_all_requests only reports rids it found in the
        # scheduler queues. A rid can exist in _active_contexts but be missed
        # — narrow races during add_request's executor insert, scheduler queue
        # inconsistency mid-step, or a request that finished in the scheduler
        # but whose collector never received a terminal output. Without this
        # sweep those ctx's finished_event stays unset and generate() hangs
        # forever. Push a terminal error output to every context that has not
        # yet been marked finished, so no waiting consumer is left dangling.
        # Pop-only-reap-safe: a live consumer holds its own collector ref, so
        # a put() here is harmless even if the dict entry was already reaped.
        n = 0
        failures = 0
        for rid, ctx in list(self._active_contexts.items()):
            if ctx.finished_event.is_set():
                continue
            try:
                terminal = RequestOutput(
                    request_id=rid,
                    finished=True,
                    finish_reason="error",
                    error=error_msg,
                )
                self._settle_terminal_usage(rid, terminal, "failed", error_msg)
                ctx.collector.put(terminal)
            except Exception as exc:
                # Audit L21: swallowing this left the consumer waiting on
                # finished_event with no terminal output and no trace.
                logger.error(
                    "fail_unfinished: could not push terminal output to %s: %s",
                    rid,
                    exc,
                    exc_info=True,
                )
                failures += 1
            self._mark_request_finished(rid)
            n += 1
        if failures:
            logger.error(
                "fail_unfinished: %d/%d request(s) got no terminal output "
                "(consumers were signalled anyway)",
                failures,
                n,
            )
        return n

    def _settle_terminal_usage(
        self,
        request_id: str,
        output: RequestOutput,
        state: str | None = None,
        incomplete_reason: str | None = None,
    ) -> None:
        if state is None:
            reason = output.finish_reason or "stop"
            state = "length_stopped" if reason == "length" else "completed"
        registry = getattr(self, "_terminal_usage", None)
        if registry is None:
            return
        record = registry.finalize(
            request_id,
            state=state,
            output=output,
            incomplete_reason=incomplete_reason,
        )
        output.prompt_tokens = record["prompt_tokens"] or 0
        output.completion_tokens = record["completion_tokens"] or 0
        output.cached_tokens = record["cached_prompt_tokens"] or 0

    def _mark_request_finished(self, request_id: str) -> None:
        """Stamp finish time and signal the consumer.

        The timestamp lets _reap_orphaned_collectors() drop collectors whose
        consumer never cleaned up (e.g. client disconnected mid-stream).
        """
        self._finished_at.setdefault(request_id, time.monotonic())
        ctx = self._active_contexts.get(request_id)
        if ctx is not None:
            ctx.finished_event.set()

    def _pacing_tps_signal(self) -> None:
        # #1197 stage 2: report windowed LLM step throughput as a quality
        # ratio to the pacing controller (self-calibrating solo baseline
        # = running max steps/s; no config). Every 5s, cheap. Swallowed
        # exceptions — a signal glitch must never break the decode loop.
        try:
            now = time.monotonic()
            elapsed = now - self._tps_window_start
            if elapsed < 5.0:
                return
            rate = self._tps_window_steps / elapsed
            self._tps_window_start = now
            self._tps_window_steps = 0
            if rate > self._tps_baseline:
                self._tps_baseline = rate
            if self._tps_baseline < 1.0:
                return  # cold start floor: below 1 step/s never signals
            from .pacing import get_pacing_gate

            get_pacing_gate().update_signal("llm", rate / self._tps_baseline)
        except Exception:
            logger.debug("pacing tps signal failed", exc_info=True)

    def _reap_orphaned_collectors(self, now: float, grace: float | None = None) -> int:
        """Drop tracking for finished requests whose consumer never cleaned up.

        Pop-only: never clear() the collector object. A live consumer holds its
        own reference, so dropping the dict entry cannot truncate output.
        grace defaults to _orphan_reap_grace (overridable per engine type, e.g.
        video/long-streaming) so slow consumers are not starved.
        """
        if grace is None:
            grace = getattr(self, "_orphan_reap_grace", 5.0)
        if not self._finished_at:
            return 0
        stale = [rid for rid, ts in self._finished_at.items() if now - ts >= grace]
        for rid in stale:
            ctx = self._active_contexts.pop(rid, None)
            if ctx:
                ctx.collector.clear()
            self._finished_at.pop(rid, None)
        if stale:
            logger.debug(
                "Reaped %d orphaned output collector(s) after disconnect: %s",
                len(stale),
                stale,
            )
        return len(stale)

    async def stream_outputs(
        self, request_id: str, timeout: float | None = None
    ) -> AsyncIterator[RequestOutput]:
        ctx = self._active_contexts.get(request_id)
        if ctx is None:
            # Audit L4: returning here handed the caller an empty async
            # generator — the route emitted a 200 with zero frames and no
            # error. Fail visibly instead.
            logger.error(
                "stream_outputs: no context for request %s (aborted, reaped "
                "or engine restarted) — failing the stream",
                request_id,
            )
            raise RuntimeError(
                f"No context for request {request_id} "
                "(request aborted, reaped or engine restarted)"
            )
        collector = ctx.collector
        try:
            logger.info("stream_outputs start: %s", request_id)
            while True:
                output = collector.get_nowait()
                if output is None:
                    # Heartbeat wait: cap the blocking get() at the heartbeat
                    # interval so the route layer can emit SSE keepalive pings
                    # during long prefills. Without this, a 144K-token prefill
                    # blocks here for minutes, the route's keepalive (inside the
                    # ``async for gen`` body) never fires, and the client
                    # (Claude Code) disconnects before the first token.
                    hb_timeout = (
                        min(timeout, _STREAM_HEARTBEAT_INTERVAL_S)
                        if timeout
                        else _STREAM_HEARTBEAT_INTERVAL_S
                    )
                    try:
                        output = await asyncio.wait_for(
                            collector.get(), timeout=hb_timeout
                        )
                    except TimeoutError:
                        if timeout and hb_timeout >= timeout:
                            logger.warning("Timeout waiting for request %s", request_id)
                            break
                        yield _make_heartbeat(request_id)
                        continue
                    # E-5 (#811): a reaped/closed collector returns None from
                    # get() — stop the stream instead of yielding None.
                    if output is None:
                        logger.info(
                            "stream_outputs collector closed for %s, stopping",
                            request_id,
                        )
                        break
                yield output
                if output.error:
                    _raise_request_output_error(output)
                if output.finished:
                    logger.info(
                        "stream_outputs done: %s, finish=%s, tokens=%d",
                        request_id,
                        output.finish_reason,
                        output.completion_tokens,
                    )
                    break
        finally:
            # P2-4: if the consumer disconnected before the request finished
            # (generator closed/cancelled mid-stream), abort the scheduler
            # request so decode stops burning tokens for a dead client. Only
            # abort when still active — a finished request is already cleaned.
            ctx_after = self._active_contexts.get(request_id)
            if ctx_after is not None and not ctx_after.finished_event.is_set():
                logger.info(
                    "stream_outputs client disconnect before finish, aborting %s",
                    request_id,
                )
                try:
                    await self.abort_request(request_id)
                except Exception as e:
                    logger.warning(
                        "abort_request on stream disconnect %s failed: %s",
                        request_id,
                        e,
                    )
                # P2-02 (#0909 audit): abort_request just put a terminal
                # error output + set finished_event. Don't clear the
                # collector — a concurrent consumer (generate() awaiting
                # finished_event) may not have drained the abort signal
                # yet. Pop the dict entry only; the reaper will clear
                # the collector after the grace period.
                self._active_contexts.pop(request_id, None)
                self._finished_at.pop(request_id, None)
            else:
                self._cleanup_request(request_id)

    async def generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> RequestOutput:
        request_id = await self.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )
        ctx = self._active_contexts.get(request_id)
        if ctx is None:
            raise RuntimeError(f"No context for request {request_id}")
        # Capture the collector reference BEFORE awaiting — the orphan reaper
        # is pop-only and may drop the dict entry once the request is finished,
        # but a held reference still drains.
        collector = ctx.collector
        # #1174: watchdog timeout on finished_event. If the engine is
        # evicted/stopped and _fail_unfinished_contexts loses the race
        # (e.g. event loop blocked by a blocking C call on another path),
        # the event is never set and generate() hangs forever. The timeout
        # is generous (default 600s) and turns a silent hang into a 503.
        # Override via FUSION_MLX_GENERATE_TIMEOUT_S; 0 = unbounded.
        _gen_timeout = self._request_timeout(sampling_params)
        try:
            if _gen_timeout > 0:
                await asyncio.wait_for(ctx.finished_event.wait(), timeout=_gen_timeout)
            else:
                await ctx.finished_event.wait()
        except asyncio.CancelledError:
            logger.info("Request %s cancelled, aborting", request_id)
            await self.abort_request(request_id)
            self._cleanup_request(request_id)
            raise
        except TimeoutError:
            logger.error(
                "Request %s timed out after %.0fs (finished_event never set "
                "— engine may have been evicted). Aborting.",
                request_id,
                _gen_timeout,
            )
            await self.abort_request(request_id)
            self._cleanup_request(request_id)
            from .exceptions import GenerationTimeoutError

            raise GenerationTimeoutError(request_id, _gen_timeout) from None

        final_output = None
        while True:
            output = collector.get_nowait()
            if output is None:
                break
            final_output = output
        self._cleanup_request(request_id)
        if final_output is None:
            raise RuntimeError(f"No output for request {request_id}")
        if final_output.error:
            _raise_request_output_error(final_output)
        return final_output

    # Audit 1019 L3: generate_batch_sync lived here with zero callers (not in
    # public_api, not in bench). It drove scheduler.step() directly, bypassing
    # the executor, streaming, abort-on-disconnect and the error handlers, so
    # the only safe outcome was deletion. Batches go through
    # generate_batch_async below, which uses the normal request path.
    async def generate_batch_async(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | None = None,
    ) -> list[RequestOutput]:
        """Non-blocking batch generation via asyncio.gather."""
        tasks = [self.generate(prompt, sampling_params) for prompt in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        outputs = []
        for i, r in enumerate(results):
            if isinstance(r, RequestOutput):
                outputs.append(r)
            else:
                # P2-04 (#0909 audit): log each failure with prompt index
                # and error, and return a placeholder RequestOutput so the
                # caller gets a same-length list and can identify which
                # prompt failed instead of silently dropping it.
                logger.error("generate_batch_async: prompt %d failed: %s", i, r)
                outputs.append(
                    RequestOutput(
                        request_id="",
                        finished=True,
                        finish_reason="error",
                        error=str(r),
                    )
                )
        return outputs

    def _request_timeout(self, sampling_params) -> float:
        # GW-003 (audit 2026-12-20): the per-request deadline policy shared by
        # generate(), prefill(), and decode_with_handoff() — previously only
        # generate() had it, so a stalled prefill executor call or a missing
        # decode terminal event retained request/KV resources indefinitely.
        # Override via FUSION_MLX_GENERATE_TIMEOUT_S; 0 = unbounded.
        # #1680: scale with the request's own output budget — 600s cannot
        # cover an 8192-token non-stream completion on a 27B-class model
        # (~12 tok/s), so the floor is max_tokens / 5 tok/s (a
        # deliberately conservative decode rate). An explicit
        # FUSION_MLX_GENERATE_TIMEOUT_S still acts as the base for short
        # requests, and 0 stays unbounded.
        _gen_timeout = float(os.getenv("FUSION_MLX_GENERATE_TIMEOUT_S", "600"))
        if _gen_timeout > 0 and sampling_params is not None:
            _mt = getattr(sampling_params, "max_tokens", None)
            if _mt and int(_mt) > 0:
                _gen_timeout = max(_gen_timeout, float(int(_mt)) / 5.0)
        return _gen_timeout

    async def prefill(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
    ) -> dict[str, Any]:
        """Run prefill only: process prompt tokens, export KV state, skip decode."""
        request_id = await self.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=str(uuid.uuid4()),
        )
        sched = self.scheduler
        if not sched:
            raise RuntimeError("No scheduler for prefill")

        def _prefill_loop():
            import sys as _sys

            _vlm_gen = _sys.modules.get("mlx_vlm.generate")
            if _vlm_gen is not None:
                _vlm_gen.generation_stream = self._mlx_stream
            for _ in range(1000):
                sched.step()
                req = sched.requests.get(request_id)
                if req is None:
                    break
                remaining = (
                    req.remaining_tokens if req.remaining_tokens is not None else []
                )
                if len(remaining) == 0:
                    break

        async def _prefill_executor_phase():
            # GW-003: both executor awaits share one per-request deadline —
            # a stalled executor worker used to retain the request and its
            # KV blocks indefinitely.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._mlx_executor, _prefill_loop)
            # P2-01 (#0909 audit): export_kv_state mutates scheduler
            # internals (removes request from running set). Running it
            # on the event loop thread races with scheduler.step() on
            # the MLX executor. Route through the same executor.
            return await loop.run_in_executor(
                self._mlx_executor, sched.export_kv_state, request_id
            )

        _timeout = self._request_timeout(sampling_params)
        try:
            if _timeout > 0:
                kv_state = await asyncio.wait_for(
                    _prefill_executor_phase(), timeout=_timeout
                )
            else:
                kv_state = await _prefill_executor_phase()
            if kv_state is None:
                # P2-05 (#0909 audit): a None return means the request
                # was not found or prefill is incomplete (e.g. super long
                # prompt exceeding the 1000-step loop budget). Returning
                # an empty dict silently would cause unpredictable decode
                # behavior. Fail loudly instead.
                logger.error(
                    "prefill %s: export_kv_state returned None — prefill "
                    "incomplete (prompt may exceed step budget)",
                    request_id,
                )
                raise RuntimeError(
                    f"prefill {request_id}: export_kv_state returned None "
                    "— prefill incomplete, kv_state unavailable"
                )
            ctx = self._active_contexts.get(request_id)
            collector = ctx.collector if ctx else None
            final_output = None
            if collector:
                while True:
                    output = collector.get_nowait()
                    if output is None:
                        break
                    final_output = output
            self._cleanup_request(request_id)
            return {
                "output": final_output,
                "kv_state": kv_state or {},
            }
        except asyncio.CancelledError:
            # GW-003: CancelledError is a BaseException — the generic handler
            # below never saw it, so a cancelled prefill leaked the queued
            # request and its KV references.
            logger.info("prefill %s cancelled, aborting", request_id)
            try:
                sched.abort_request(request_id)
            except Exception:
                logger.debug("prefill abort failed for %s", request_id, exc_info=True)
            self._cleanup_request(request_id)
            raise
        except TimeoutError:
            # GW-003: the executor phase exceeded the per-request deadline.
            # wait_for already cancelled the inner await; release scheduler
            # state and surface the same error generate() raises.
            logger.error(
                "prefill %s timed out after %.0fs (executor phase never "
                "completed). Aborting and releasing KV blocks.",
                request_id,
                _timeout,
            )
            try:
                sched.abort_request(request_id)
            except Exception:
                logger.debug("prefill abort failed for %s", request_id, exc_info=True)
            self._cleanup_request(request_id)
            from .exceptions import GenerationTimeoutError

            raise GenerationTimeoutError(request_id, _timeout) from None
        except Exception:
            # P1-03 (#0910 audit): on prefill exception, abort the request
            # and clean up scheduler state. Without this the request stays
            # in the scheduler queue and _active_contexts leaks.
            logger.warning("prefill %s failed, aborting", request_id, exc_info=True)
            try:
                sched.abort_request(request_id)
            except Exception:
                logger.debug("prefill abort failed for %s", request_id, exc_info=True)
            self._cleanup_request(request_id)
            raise

    async def decode_with_handoff(
        self,
        prompt_token_ids: list[int],
        sampling_params: SamplingParams | None,
        kv_state: dict[str, Any],
    ) -> RequestOutput:
        """Start decode from prefill KV state, skip prefill entirely."""
        request_id = str(uuid.uuid4())
        await self.add_request(
            prompt=prompt_token_ids,
            sampling_params=sampling_params or SamplingParams(),
            request_id=request_id,
        )
        sched = self.scheduler
        if sched and kv_state:
            sched.import_kv_state(request_id, kv_state)
        ctx = self._active_contexts.get(request_id)
        if ctx is None:
            # P1-04 (#0910 audit): import_kv_state already incremented ref
            # counts. Without a ctx we can't wait — abort to release them.
            try:
                sched.abort_request(request_id)
            except Exception:
                pass
            self._cleanup_request(request_id)
            raise RuntimeError(f"No event for request {request_id}")
        collector = ctx.collector
        # GW-003: the handoff decode used to await finished_event with only a
        # CancelledError handler — a missing terminal event retained the
        # request and the imported KV references indefinitely. Same per-request
        # deadline as generate().
        _timeout = self._request_timeout(sampling_params)
        try:
            if _timeout > 0:
                await asyncio.wait_for(ctx.finished_event.wait(), timeout=_timeout)
            else:
                await ctx.finished_event.wait()
        except asyncio.CancelledError:
            logger.info("Request %s cancelled, aborting", request_id)
            await self.abort_request(request_id)
            self._cleanup_request(request_id)
            raise
        except TimeoutError:
            logger.error(
                "Handoff decode request %s timed out after %.0fs (finished_event "
                "never set). Aborting and releasing imported KV references.",
                request_id,
                _timeout,
            )
            await self.abort_request(request_id)
            self._cleanup_request(request_id)
            from .exceptions import GenerationTimeoutError

            raise GenerationTimeoutError(request_id, _timeout) from None
        final_output = None
        while True:
            output = collector.get_nowait()
            if output is None:
                break
            final_output = output
        if final_output is None:
            # P1-04: abort to release KV ref counts incremented by import_kv_state
            try:
                sched.abort_request(request_id)
            except Exception:
                pass
            self._cleanup_request(request_id)
            raise RuntimeError(f"No decode output for request {request_id}")
        if final_output.error:
            try:
                sched.abort_request(request_id)
            except Exception:
                pass
            self._cleanup_request(request_id)
            _raise_request_output_error(final_output)
        self._cleanup_request(request_id)
        return final_output

    def get_stats(self) -> dict[str, Any]:
        scheduler_stats = self.scheduler.get_stats() if self.scheduler else {}
        uptime = time.time() - self._start_time if self._start_time else 0
        return {
            "running": self._running,
            "uptime_seconds": uptime,
            "steps_executed": self._steps_executed,
            "active_requests": len(self._active_contexts),
            "stream_interval": self.config.stream_interval,
            **immortal_registry_stats(),
            **scheduler_stats,
        }

    def get_stats_snapshot(self) -> dict[str, Any]:
        """Lock-free stats for non-critical readers (metrics render).

        Returns the snapshot the engine loop refreshed after its last step
        burst. Takes no locks, so it never blocks behind a long prefill/
        decode step the way get_stats() (→ scheduler.get_stats() →
        paged-cache locks) can. Falls back to a lock-free partial view when
        no step has run yet.
        """
        snapshot = dict(self._stats_snapshot)
        snapshot.setdefault("num_running", 0)
        snapshot.setdefault("num_waiting", 0)
        snapshot.setdefault("num_prefilling", 0)
        snapshot["running"] = self._running
        snapshot["steps_executed"] = self._steps_executed
        snapshot["active_requests"] = len(self._active_contexts)
        snapshot.update(immortal_registry_stats())
        return snapshot

    def get_cache_stats(self) -> dict[str, Any] | None:
        if self.scheduler:
            return self.scheduler.get_cache_stats()
        return None

    async def aclose(self) -> None:
        # P2-06 (#0909 audit): close() is synchronous and blocks the event
        # loop (executor .result(timeout=) calls). Async callers (e.g.
        # BatchedEngine.stop, VLMBatchedEngine.stop) should use aclose()
        # to offload the blocking teardown to a thread, keeping the event
        # loop responsive for in-flight HTTP connections during shutdown.
        if self._closed:
            return
        # #1354 audit M4: close() only cancels the engine loop task and
        # drops _task — cancellation is delivered at the coroutine's next
        # await, but close() then nulls scheduler/model under it, so a
        # still-live loop iteration touches freed state. Await the task's
        # exit here (we are on the event loop) before tearing down.
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            # asyncio.wait (not wait_for/shield) so the task's own
            # CancelledError is not confused with a cancellation of aclose.
            done, pending = await asyncio.wait(
                {task}, timeout=_ENGINE_TASK_EXIT_TIMEOUT_S
            )
            if pending:
                logger.warning(
                    "engine loop task for %s did not exit within %.0fs of "
                    "cancel; tearing down anyway",
                    self._engine_id[:8],
                    _ENGINE_TASK_EXIT_TIMEOUT_S,
                )
            elif not task.cancelled() and task.exception() is not None:
                logger.debug(
                    "engine loop task exited with error during aclose: %s",
                    task.exception(),
                )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.close)

    @staticmethod
    def _settle_engine_task(task: asyncio.Task, timeout: float) -> bool:
        # Audit M4: cancel() is fire-and-forget. Wait for the loop coroutine
        # to unwind so it cannot resume against a nulled scheduler. Only
        # possible from another thread — a caller running ON the engine's own
        # loop cannot block it, and there the _closing flag covers the gap.
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        loop = task.get_loop()
        if current is loop or not loop.is_running():
            return task.done()

        async def _join() -> None:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

        try:
            fut = asyncio.run_coroutine_threadsafe(_join(), loop)
            fut.result(timeout)
        except Exception as exc:
            logger.warning(
                "engine loop task did not settle within %.1fs: %s", timeout, exc
            )
        return task.done()

    def close(self) -> None:
        if self._closed:
            return
        # P1-01/RT-01 (#0910 audit): stop the engine loop BEFORE teardown.
        # Without this the engine loop keeps running and touches scheduler/
        # executor state that close() is about to null, causing ghost
        # coroutine leaks and crashes. close() is sync (called from
        # EnginePool eviction, __del__, sync contexts) so we can't await
        # stop() — but setting _running=False + cancelling _task breaks the
        # loop on its next scheduler step.
        self._closing = True
        self._running = False
        if self._wake_event is not None:
            try:
                self._wake_event.set()
            except Exception:
                pass
        if self._task is not None:
            task = self._task
            self._task = None
            task.cancel()
            self._settle_engine_task(task, _ENGINE_TASK_EXIT_TIMEOUT_S)
        if self._owns_model:
            get_registry().release(self.model, self._engine_id)
            self._owns_model = False
        self._closed = True
        # MLX-001: the scheduler is the sole SSD close owner. Its
        # shutdown() drains inflight store_cache futures and pending async
        # removes BEFORE closing paged_ssd_cache_manager, so every late
        # save_block lands in a live writer. Closing the manager here (the
        # old eager block) flipped _shutting_down first and silently
        # discarded that drain via the save-after-close guard. On abandoned
        # teardown the manager is deliberately left open: a wedged worker
        # may still hold the fds (same live-writer doctrine as #1429).
        # #1429: an eviction must never be able to kill the process. Before
        # this, a teardown that outran its 60s budget called fatal_exit and
        # took every healthy co-tenant engine with it (observed: a 71k-token
        # KV checkpoint write inside _do_abort_request wedged the evicted
        # engine's MLX worker; the 27B CC request on another engine died with
        # the process). Teardown timeouts are now loud but non-fatal: the
        # wedged executor is pinned immortal (same doctrine as E-10) and the
        # rest of the process keeps serving.
        mark_closing = getattr(self.scheduler, "mark_closing", None)
        if callable(mark_closing):
            try:
                mark_closing()
            except Exception:
                logger.debug("scheduler mark_closing failed", exc_info=True)
        teardown_abandoned = False
        for fn in (
            (self.scheduler.shutdown, self.scheduler.deep_reset)
            if self.scheduler
            else ()
        ):
            fn_name = getattr(fn, "__name__", repr(fn))
            # #1179: the single-worker MLX executor may still be grinding
            # the step that triggered the poison (the worker is abandoned,
            # not dead — its current task runs to completion). Submitting
            # teardown to it queues behind that task, so .result(60s) times
            # out and fatal_exit kills the WHOLE server for one engine's
            # teardown — the "recovery never happens" failure. For a dead
            # engine (the only path that reaches teardown after poison),
            # run teardown on a throwaway thread instead; stream-bound
            # calls raise RuntimeError there, which we tolerate exactly like
            # the existing caller-thread fallback below.
            if self._engine_dead or self._mlx_executor is None:
                th = threading.Thread(
                    target=fn,
                    name=f"mlx-teardown-{self._engine_id[:8]}",
                    daemon=True,
                )
                th.start()
                th.join(FATAL_TEARDOWN_TIMEOUT_S)
                if th.is_alive():
                    teardown_abandoned = True
                    logger.critical(
                        "scheduler teardown %s (fresh thread) still running after "
                        "%.0fs on engine %s; abandoning teardown and KEEPING THE "
                        "PROCESS ALIVE so healthy co-tenant engines keep serving",
                        fn_name,
                        FATAL_TEARDOWN_TIMEOUT_S,
                        self._engine_id,
                    )
                    break
                continue
            try:
                self._mlx_executor.submit(fn).result(timeout=FATAL_TEARDOWN_TIMEOUT_S)
            except concurrent.futures.TimeoutError:
                teardown_abandoned = True
                logger.critical(
                    "scheduler teardown %s still queued/running after %.0fs on "
                    "engine %s MLX worker; abandoning teardown and KEEPING THE "
                    "PROCESS ALIVE so healthy co-tenant engines keep serving",
                    fn_name,
                    FATAL_TEARDOWN_TIMEOUT_S,
                    self._engine_id,
                )
                break
            except RuntimeError:
                try:
                    fn()
                except RuntimeError:
                    pass
        if teardown_abandoned and self.scheduler is not None:
            mgr_left = getattr(self.scheduler, "paged_ssd_cache_manager", None)
            if mgr_left is not None:
                logger.warning(
                    "teardown abandoned on engine %s; paged SSD cache manager "
                    "left open (fds held) — live-writer corruption guard",
                    self._engine_id,
                )
        # RC-1 (#811 audit 0906): fail every in-flight request BEFORE clearing
        # collectors. generate() awaits ctx.finished_event; without a terminal
        # error output + _mark_request_finished the event is never set and the
        # consumer coroutine hangs forever on engine close. A live consumer
        # holds its own collector ref, so the dict clear below cannot truncate
        # the error it just received.
        try:
            self._fail_unfinished_contexts("engine closed")
        except Exception:
            logger.debug("fail_unfinished_contexts on close failed", exc_info=True)
        for ctx in list(self._active_contexts.values()):
            with suppress(Exception):
                ctx.collector.clear()
        self._active_contexts.clear()
        self._finished_at.clear()
        if self._mlx_executor is not None:
            if teardown_abandoned:
                # The worker is still grinding teardown (or a KV checkpoint
                # write queued in front of it). Do not queue anything else
                # behind it and do not shut it down — a blocked
                # ThreadPoolExecutor.shutdown(wait=True) would hang close()
                # forever. Pin it immortal like E-10 and drop our refs.
                _pin_immortal(self._mlx_executor, self._mlx_stream)
                self._mlx_executor = None
                self._mlx_stream = None
                self.model = None
                self.tokenizer = None
                self.scheduler = None
                return
            if compile_cache_clear_available():
                try:
                    self._mlx_executor.submit(clear_thread_compile_cache).result(
                        timeout=FATAL_TEARDOWN_TIMEOUT_S
                    )
                except concurrent.futures.TimeoutError:
                    logger.critical(
                        "compile cache clear still pending after %.0fs on engine "
                        "%s; pinning the MLX executor immortal and KEEPING THE "
                        "PROCESS ALIVE",
                        FATAL_TEARDOWN_TIMEOUT_S,
                        self._engine_id,
                    )
                    _pin_immortal(self._mlx_executor, self._mlx_stream)
                    self._mlx_executor = None
                    self._mlx_stream = None
                    self.model = None
                    self.tokenizer = None
                    self.scheduler = None
                    return
                except RuntimeError:
                    pass
            else:
                # E-10 (#811): the executor must stay alive (its worker thread
                # holds a thread-local MLX Stream + CompilerCache that cannot
                # be torn down without a GIL-free crash). ThreadPoolExecutor
                # has no API to cancel queued futures WITHOUT marking the
                # executor shut down — shutdown(cancel_futures=True) sets
                # _shutdown=True, which would reject future submits and
                # contradict the "immortal, reusable" intent. So leave the
                # executor fully alive. Queued-but-not-started futures carry
                # no MLX state yet and are harmless to let drain on the
                # worker thread; the executor is pinned in
                # _immortal_mlx_executors and never re-submitted to after
                # close (self._mlx_executor is nulled below).
                _pin_immortal(self._mlx_executor, self._mlx_stream)
                self._mlx_executor = None
                self._mlx_stream = None
                self.model = None
                self.tokenizer = None
                self.scheduler = None
                return
            self._mlx_executor.shutdown(wait=True)
            self._mlx_executor = None
            # P2-07 (#0909 audit): the compile_cache_clear path shuts
            # down the executor but never releases _mlx_stream, leaking
            # a Metal Stream per reload. Pin it in the immortal list so
            # it stays alive (can't be torn down without a GIL-free crash)
            # but is tracked instead of orphaned.
            if self._mlx_stream is not None:
                _pin_immortal(None, self._mlx_stream)
                self._mlx_stream = None
        self.model = None
        self.tokenizer = None
        self.scheduler = None

    def __del__(self):
        try:
            if self._owns_model and not self._closed:
                get_registry().release(self.model, self._engine_id)
        except Exception as e:
            # P3 (#811): bare pass swallowed the release error silently.
            # __del__ runs at GC time so a raised exception is uncatchable
            # and would just print to stderr; log the real cause at debug
            # (release failures during interpreter shutdown are common and
            # benign, but a real bug should still be traceable).
            logger.debug("EngineCore.__del__ model release failed: %s", e)

    @property
    def engine_id(self) -> str:
        return self._engine_id


class AsyncEngineCore:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: EngineConfig | None = None,
        *,
        executor: Any | None = None,
    ):
        # AtomCode fix #113: 补 executor kwarg 对齐 test_batching_deterministic.py:113 (2026-07-19)
        # 原签名缺 executor 致 TypeError: unexpected keyword argument 'executor'
        # executor 透到 EngineCore._mlx_executor (Metal 流调度), None 时 EngineCore 内默自建
        self.engine = EngineCore(model, tokenizer, config, executor=executor)
        self._start_task: asyncio.Task | None = None

    @property
    def _mlx_executor(self):
        return self.engine._mlx_executor

    async def __aenter__(self) -> "AsyncEngineCore":
        await self.engine.start()
        return self

    async def __aexit__(self, *args) -> None:
        await self.stop()

    def start(self) -> asyncio.Task:
        if self._start_task is not None and not self._start_task.done():
            return self._start_task
        self._start_task = asyncio.create_task(self.engine.start())
        return self._start_task

    async def stop(self) -> None:
        engine = getattr(self, "engine", None)
        if engine is None:
            return
        await engine.stop()

    async def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        request_id: str | None = None,
        **kwargs,
    ) -> str:
        return await self.engine.add_request(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            **kwargs,
        )

    async def abort_request(self, request_id: str) -> bool:
        engine = getattr(self, "engine", None)
        if engine is None:
            return False
        return await engine.abort_request(request_id)

    async def drop_cache_segments(
        self, request_id: str, segments: list[tuple[int, int]]
    ) -> int:
        engine = getattr(self, "engine", None)
        if engine is None:
            return 0
        return await engine.drop_cache_segments(request_id, segments)

    async def abort_all_requests(self) -> int:
        engine = getattr(self, "engine", None)
        if engine is None:
            return 0
        return await engine.abort_all_requests()

    async def stream_outputs(
        self, request_id: str, timeout: float | None = None
    ) -> AsyncIterator[RequestOutput]:
        async for output in self.engine.stream_outputs(request_id, timeout):
            yield output

    async def generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        **kwargs,
    ) -> RequestOutput:
        return await self.engine.generate(
            prompt=prompt, sampling_params=sampling_params, **kwargs
        )

    def get_stats(self) -> dict[str, Any]:
        return self.engine.get_stats()

    def get_cache_stats(self) -> dict[str, Any] | None:
        return self.engine.get_cache_stats()
