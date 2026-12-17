# SPDX-License-Identifier: Apache-2.0
# A-P2-2/A-P3-3: Function-local imports of _server_state, _version,
# get_config, get_instance_id, and get_server_metrics are INTENTIONAL.
# The server ↔ routes ↔ config ↔ pool import graph is circular at the
# top level; deferring imports to call time breaks the cycle so import
# errors surface at first request, not at module import. Do NOT hoist
# these to module level without first extracting _server_state into a
# separate server_state.py module (see audit A-P2-2 fix recommendation).
import logging
import threading
import weakref

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from ..middleware.auth import verify_api_key_or_x_api_key, verify_management_access

logger = logging.getLogger(__name__)

probe_router = APIRouter()
router = APIRouter()
# admin_router carries the destructive control-plane routes (cancel,
# cache-clear, DELETE aliases). Lost in the routes/->routes_internal/ rename
# (commit 5fd79e0) along with the DELETE aliases; restored here to match the
# rapid-mlx contract. Auth is the dual Bearer/x-api-key shape (Anthropic
# clients use x-api-key) -- NOT the reverted X-Fusion-Internal header gate.
admin_router = APIRouter(dependencies=[Depends(verify_api_key_or_x_api_key)])


@probe_router.api_route("/", methods=["GET", "HEAD"])
async def root():
    # #1220: web/ monitor SPA when built (union-web shell module); legacy
    # JSON probe otherwise. {"status": "ok"} stays at /health /healthz /livez.
    from ..web_static import web_root_or_json

    return await web_root_or_json()


def _pool_entries_snapshot(pool):
    snapshot = getattr(pool, "get_entries_snapshot", None)
    if callable(snapshot):
        return snapshot()
    return list(getattr(pool, "_entries", {}).items())


class _LegacyProbe:
    def __init__(self, engine):
        key = id(engine)

        def release(_ref):
            with _LEGACY_PROBES_LOCK:
                if _LEGACY_PROBES.get(key) is self:
                    _LEGACY_PROBES.pop(key, None)

        self.engine_ref = weakref.ref(engine, release)
        self.result: tuple[bool, bool] | None = None
        self.failed = False
        self.started = False
        self.lock = threading.Lock()


_LEGACY_PROBES: dict[int, _LegacyProbe] = {}
_LEGACY_PROBES_LOCK = threading.Lock()


def _probe_legacy_flags(engine) -> tuple[bool, bool] | None:
    key = id(engine)
    with _LEGACY_PROBES_LOCK:
        probe = _LEGACY_PROBES.get(key)
        if probe is None or probe.engine_ref() is not engine:
            probe = _LegacyProbe(engine)
            _LEGACY_PROBES[key] = probe
        # Retain small probe state across requests and worker publication;
        # only the engine itself is weakly owned.
        active_probe = probe
    with active_probe.lock:
        result = None if active_probe.failed else active_probe.result
        if active_probe.started:
            return result
        active_probe.started = True
        active_probe.failed = False

    def run():
        try:
            result = _read_engine_flags(engine)
            failed = False
        except Exception as exc:
            result = None
            failed = True
            logger.warning("legacy engine health probe failed: %s", str(exc))
        with active_probe.lock:
            active_probe.result = result
            active_probe.failed = failed
            active_probe.started = False

    threading.Thread(target=run, name="fusion-health-probe", daemon=True).start()
    return result


def _read_engine_flags(engine):
    return (
        bool(getattr(engine, "is_dead", lambda: False)()),
        bool(getattr(engine, "is_degraded", lambda: False)()),
    )


def _pool_health_snapshot(pool) -> tuple[list[str], list[str], list[str]]:
    entries = _pool_entries_snapshot(pool)
    dead_models: list[str] = []
    degraded_models: list[str] = []
    loaded_models: list[str] = []
    for mid, entry in entries:
        engine = getattr(entry, "engine", None)
        if engine is None or getattr(entry, "alias_of", ""):
            continue
        loaded_models.append(mid)
        if not type(engine).__module__.startswith("fusion_mlx."):
            state = _probe_legacy_flags(engine)
            if state is None:
                raise RuntimeError(f"legacy engine probe unavailable for {mid}")
        else:
            state = _read_engine_flags(engine)
        if state[0]:
            dead_models.append(mid)
        elif state[1]:
            degraded_models.append(mid)
    return loaded_models, dead_models, degraded_models


def _healthz_payload() -> tuple[int, dict]:
    from .._version import __version__
    from ..config import get_config
    from ..instance import get_instance_id
    from ..server import _server_state

    cfg = get_config()
    pool = _server_state.get("engine_pool")
    preloading = bool(_server_state.get("preloading", False))
    draining = bool(getattr(cfg, "draining", False))
    status = "healthy"
    ready = pool is not None and not preloading and not draining
    loaded_models: list[str] = []
    if pool is not None:
        try:
            loaded_models, dead_models, _ = _pool_health_snapshot(pool)
        except Exception as exc:
            logger.warning("healthz pool probe failed: %s", str(exc))
            dead_models = []
            ready = False
        else:
            if dead_models:
                ready = False
    if not ready:
        if draining:
            status = "draining"
        elif preloading or pool is None:
            status = "preloading"
        else:
            status = "unavailable"
    return (200 if ready else 503), {
        "status": status,
        "ready": ready,
        "model_loaded": bool(loaded_models),
        "model_name": getattr(cfg, "model_name", ""),
        "instance_id": get_instance_id(),
        "version": __version__,
    }


@probe_router.get("/health")
async def health():
    from .._version import __version__
    from ..config import get_config
    from ..instance import get_instance_id
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    cfg = get_config()
    preloading = _server_state.get("preloading", False)
    draining = getattr(cfg, "draining", False)
    model_loaded = False
    loaded_models = []
    ready = pool is not None and not preloading and not draining
    status = "draining" if draining else ("preloading" if preloading else "healthy")
    degraded_models: list[str] = []
    dead_models: list[str] = []
    probe_failed = False
    if pool:
        try:
            loaded_models, dead_models, degraded_models = _pool_health_snapshot(pool)
            model_loaded = bool(loaded_models)
        except Exception as exc:
            logger.warning("health pool probe failed: %s", str(exc))
            probe_failed = True
    if probe_failed or dead_models:
        ready = False
        status = "unavailable"
    elif degraded_models and status == "healthy":
        status = "degraded"
    # #1505: process start time lets eval harnesses tell an engine restart
    # (pid/started_at changed) from a transient network blip without
    # scraping logs.
    started_at = _server_state.get("started_at")
    return {
        "status": status,
        "ready": ready,
        "model_loaded": model_loaded,
        "loaded_models": loaded_models,
        "version": __version__,
        "instance_id": get_instance_id(),
        "draining": draining,
        "started_at": started_at,
        "degraded_models": degraded_models,
    }


@probe_router.get("/health/ready")
async def health_ready():
    from ..config import get_config
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    preloading = _server_state.get("preloading", False)
    draining = bool(getattr(get_config(), "draining", False))
    # Multi-model (``--model-dir``) mode lazy-loads engines on first request:
    # zero loaded models is a NORMAL steady state there, not "loading".
    # Requiring loaded_model_count > 0 made /health/ready 503 forever on a
    # fresh multi-model boot, so start.sh wait_healthy timed out and R-16
    # killed the healthy main program. Single-model serve is still gated by
    # the preloading flag (set until its model finishes loading).
    if pool is None:
        raise HTTPException(status_code=503, detail="model loading")
    if draining:
        raise HTTPException(status_code=503, detail="draining")
    if preloading:
        raise HTTPException(status_code=503, detail="preloading models")
    # OP-7 (#0907 audit): a loaded-but-dead engine (EF-1 circuit-breaker
    # trip) must make /readyz not-ready so a k8s readiness probe stops
    # routing traffic to an instance whose engine loop has stopped.
    try:
        _, dead_models, _ = _pool_health_snapshot(pool)
    except Exception as exc:
        logger.warning("readiness pool probe failed: %s", str(exc))
        raise HTTPException(status_code=503, detail="engine health probe failed")
    if dead_models:
        logger.warning("OP-7 /readyz: dead engine(s): %s", ", ".join(dead_models))
        raise HTTPException(
            status_code=503,
            detail=f"engine dead: {', '.join(dead_models)}",
        )
    return {"ready": True}


@probe_router.get("/healthz")
async def healthz():
    status_code, payload = _healthz_payload()
    return JSONResponse(status_code=status_code, content=payload)


@probe_router.get("/readyz")
async def readyz():
    return await health_ready()


@probe_router.get("/livez")
async def livez():
    return {"status": "alive"}


@router.get("/v1/status")
async def status(_auth: bool = Depends(verify_management_access)):
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None or pool.loaded_model_count == 0:
        return {"status": "not_loaded", "model": None, "requests": []}
    from ..server_metrics import get_server_metrics

    metrics = get_server_metrics().to_dict()
    return {
        "status": "ok",
        "loaded_models": pool.get_loaded_model_ids(),
        "total_requests": metrics.get("total_requests", 0),
        "total_prompt_tokens": metrics.get("total_prompt_tokens", 0),
        "total_completion_tokens": metrics.get("total_tokens_generated", 0),
    }


def _mlx_memory_stats() -> dict[str, int | None]:
    # Reuse the gc._get_mlx_stats pattern: Apple Silicon unified memory
    # exposes active/cache/peak via mlx.metal. None when MLX/Metal absent
    # (CPU-only CI runners). Kept read-only — no clear_cache (vs POST /gc).
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            return {
                "active": mx.get_active_memory(),
                "cache": mx.get_cache_memory(),
                "peak": mx.get_peak_memory(),
            }
    except Exception:
        logger.debug("v1/health: mlx memory stats unavailable", exc_info=True)
    return {"active": None, "cache": None, "peak": None}


def _oom_risk(available_ratio: float, mlx_peak_ratio: float | None) -> str:
    # Deterministic (Rule 5): two-signal classifier. available_ratio =
    # system free / total; mlx_peak_ratio = MLX peak / total (when known).
    # Both signals must agree before escalating — a single low-free
    # reading under a low peak is reclaimable cache, not imminent OOM.
    if available_ratio < 0.05:
        return "imminent"
    if mlx_peak_ratio is not None and mlx_peak_ratio > 0.90:
        return "imminent"
    if available_ratio < 0.15 or (mlx_peak_ratio is not None and mlx_peak_ratio > 0.75):
        return "high"
    if available_ratio < 0.30 or (mlx_peak_ratio is not None and mlx_peak_ratio > 0.50):
        return "low"
    return "none"


@router.get("/v1/health")
async def v1_health(_auth: bool = Depends(verify_management_access)):
    # #564: read-only memory/OOM status for fusion-code /doctor (P4.2 S4)
    # proactive OOM detection + MLX OOM auto-recovery (enhance-0819 item 15).
    # Read-only — distinct from the mutating POST /api/v1/gc. Aligns with
    # the fusion-code MLXHealthResponse type, adding memory + oom_risk.
    from .._version import __version__
    from ..server import _server_state
    from ..server_metrics import get_server_metrics

    pool = _server_state.get("engine_pool")
    metrics = get_server_metrics().to_dict()

    mem_total = mem_avail = mem_used = rss_bytes = 0
    available_ratio = 1.0
    try:
        import psutil

        vm = psutil.virtual_memory()
        mem_total = vm.total
        mem_avail = vm.available
        mem_used = vm.used
        available_ratio = vm.available / vm.total if vm.total else 1.0
        rss_bytes = psutil.Process().memory_info().rss
    except Exception:
        logger.debug("v1/health: psutil unavailable", exc_info=True)

    # #1296: swap pressure for the monitor capacity gauge. sample_swap()
    # returns nulls when psutil is unavailable and a null rate until a second
    # sample exists — never a fabricated zero.
    from ..utils.swap_stats import sample_swap

    swap = sample_swap()

    mlx = _mlx_memory_stats()
    mlx_peak = mlx["peak"]
    mlx_peak_ratio = (mlx_peak / mem_total) if (mlx_peak and mem_total) else None

    per_model: list[dict[str, int | float | str | None]] = []
    active_models: list[str] = []
    if pool is not None:
        try:
            for m in pool.get_status().get("models", []):
                if not m.get("loaded"):
                    continue
                mid = m.get("id") or m.get("name") or ""
                active_models.append(mid)
                per_model.append(
                    {
                        "name": mid,
                        "bytes": int(m.get("estimated_size", 0) or 0),
                        "loaded_at": m.get("loaded_at"),
                        "resident_seconds": m.get("resident_seconds"),
                    }
                )
        except Exception:
            logger.debug("v1/health: pool status failed", exc_info=True)

    risk = _oom_risk(available_ratio, mlx_peak_ratio)
    status = "oom" if risk == "imminent" else "degraded" if risk == "high" else "ok"

    logger.info(
        "v1/health: status=%s oom_risk=%s avail=%.1f%% mlx_peak_ratio=%s models=%d",
        status,
        risk,
        available_ratio * 100,
        f"{mlx_peak_ratio:.2f}" if mlx_peak_ratio is not None else "n/a",
        len(active_models),
    )
    return {
        "status": status,
        "version": __version__,
        "uptime_seconds": int(metrics.get("uptime_seconds", 0.0)),
        "active_models": active_models,
        "memory": {
            "rss_bytes": rss_bytes,
            "used_bytes": mem_used,
            "free_bytes": mem_avail,
            "total_bytes": mem_total,
            "mlx_active_bytes": mlx["active"],
            "mlx_cache_bytes": mlx["cache"],
            "mlx_peak_bytes": mlx["peak"],
            "swap_total_bytes": swap["swap_total_bytes"],
            "swap_used_bytes": swap["swap_used_bytes"],
            "swap_free_bytes": swap["swap_free_bytes"],
            "swap_percent": swap["swap_percent"],
            "swap_rate_bytes_per_second": swap["swap_rate_bytes_per_second"],
            "per_model": per_model,
        },
        "oom_risk": risk,
    }


@router.get("/v1/metrics/json")
async def metrics_json(_auth: bool = Depends(verify_management_access)):
    # Full JSON inference metrics for downstream consumers (e.g. fusion-model-hub
    # deployment metrics). /v1/status returns a 4-key subset; /metrics is
    # Prometheus text. This returns ServerMetrics.to_dict() verbatim so callers
    # can derive requestsPerSecond/errorRate/activeConnections/tokensPerSecond.
    # Management-gated like /v1/status (token counts are sensitive).
    from ..server import _server_state
    from ..server_metrics import get_server_metrics

    pool = _server_state.get("engine_pool")
    data = get_server_metrics().to_dict()
    data["loaded_models"] = pool.get_loaded_model_ids() if pool else []
    logger.info(
        "metrics_json served: total_requests=%s active=%s",
        data.get("total_requests"),
        data.get("active_requests"),
    )
    return data


@admin_router.post("/v1/requests/{request_id}/cancel")
async def cancel_request(request_id: str):
    # F-151: cancel MUST actually abort the in-flight request (was a no-op
    # stub that always returned 200/cancelled=True after the routes rename).
    # 404 on unknown id (don't confirm a real engine to ID-pokers), 500
    # generic on engine error (don't echo HF path / repo id from exceptions),
    # success envelope omits model_name (no weight fingerprinting).
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")

    # Find the engine owning this request. Iterate loaded engines; check
    # scheduler.requests for synchronous existence (abort_request itself
    # is deferred and always returns True, so the 404 signal must come
    # from the existence check, not the abort return value).
    owning_engine = None
    for _model_id, entry in getattr(pool, "_entries", {}).items():
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        scheduler = getattr(engine, "scheduler", None)
        if scheduler is not None and request_id in getattr(scheduler, "requests", {}):
            owning_engine = engine
            break

    if owning_engine is None:
        logger.info("cancel_request: unknown request_id=%s -> 404", request_id)
        raise HTTPException(
            status_code=404,
            detail="Request not found or already finished",
        )

    try:
        await owning_engine.abort_request(request_id)
    except Exception:
        # F-151: don't echo the exception (engine messages may carry the
        # HF repo path / snapshot location). Full traceback to server log.
        logger.exception("Failed to cancel request %s", request_id)
        raise HTTPException(
            status_code=500,
            detail="Failed to cancel request (see server logs)",
        ) from None

    logger.info("cancel_request: accepted request_id=%s", request_id)
    return {
        "object": "request.cancel",
        "id": request_id,
        "cancelled": True,
    }


@admin_router.delete("/v1/requests/{request_id}")
async def delete_request(request_id: str):
    # OpenAI-style alias for cancelling an active or queued request.
    return await cancel_request(request_id)


@admin_router.post("/v1/cache/clear")
async def clear_cache():
    # Clear the prompt KV cache across loaded engines.
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine not loaded")
    cleared = 0
    for _model_id, entry in getattr(pool, "_entries", {}).items():
        engine = getattr(entry, "engine", None)
        if engine is None:
            continue
        model = getattr(engine, "_model", None)
        prompt_cache = getattr(model, "_prompt_cache", None)
        if prompt_cache is not None and hasattr(prompt_cache, "clear"):
            try:
                prompt_cache.clear()
                cleared += 1
            except Exception as e:
                logger.warning("cache clear failed for %s: %s", _model_id, e)
    logger.info("cache/clear: cleared %d engine prompt cache(s)", cleared)
    return {"status": "ok", "cleared": cleared}


@admin_router.delete("/v1/cache")
async def delete_cache():
    # Alias for POST /v1/cache/clear (OpenAI-style DELETE).
    return await clear_cache()


@admin_router.post("/v1/drain")
async def drain_start():
    # #754: mark this instance as draining. /healthz returns 503 draining so
    # a gateway/CLI doing health-driven failover routes new requests away
    # while in-flight requests finish. Idempotent: re-entering drain is a
    # no-op. Does NOT unload models (let in-flight work complete).
    # A-P0-2 (#0908 audit): cfg.draining is a bool on the shared get_config()
    # singleton, read by probe_fastpath.py middleware from a thread and by
    # /healthz handlers. Serialize the RMW through _server_state_lock so a
    # concurrent drain_start/drain_stop pair can't tear the bool.
    from ..config import get_config
    from ..instance import get_instance_id
    from ..server import _server_state_lock

    cfg = get_config()
    async with _server_state_lock:
        if not cfg.draining:
            cfg.draining = True
            logger.info("drain started on instance %s", get_instance_id())
    return {"status": "draining", "instance_id": get_instance_id()}


@admin_router.delete("/v1/drain")
async def drain_stop():
    # #754: clear the drain flag, returning the instance to serving. Use
    # after maintenance/failover completes. Idempotent.
    # A-P0-2: serialized via _server_state_lock (see drain_start).
    from ..config import get_config
    from ..instance import get_instance_id
    from ..server import _server_state_lock

    cfg = get_config()
    async with _server_state_lock:
        if cfg.draining:
            cfg.draining = False
            logger.info("drain cleared on instance %s", get_instance_id())
    return {"status": "healthy", "instance_id": get_instance_id()}
