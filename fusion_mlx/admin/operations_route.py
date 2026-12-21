# SPDX-License-Identifier: Apache-2.0
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query

from ..api.cache_usage import request_evidence_snapshot
from . import fine_tune_route as _fine_tune_routes
from .auth import require_admin
from .memory_lease import MANAGER as _lease_manager
from .prefix_cache_route import _loaded_pool_entries, _scheduler
from .stats import _build_cache_observability

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["admin-operations"])


def _training_snapshot() -> dict[str, Any] | None:
    service = _fine_tune_routes._fine_tune_service
    if service is None:
        return None
    jobs = service.list_jobs()
    return {"active": sum(job.status in {"queued", "running"} for job in jobs)}


def _safe_public_records(records: Any, allowed: set[str], limit: int) -> list[dict]:
    if not isinstance(records, (list, tuple)):
        return []
    result = []
    for record in records[:limit]:
        if not isinstance(record, dict):
            continue
        result.append({key: record[key] for key in allowed if key in record})
    return result


def _prefix_snapshot(pool, limit: int) -> list[dict]:
    allowed = {"prefix_id", "cache_namespace", "role", "blocks", "tokens"}
    records = []
    for _model, engine in _loaded_pool_entries(pool):
        cache = getattr(_scheduler(engine), "block_aware_cache", None)
        pins = getattr(cache, "_prefix_pins", None)
        snapshot = getattr(pins, "snapshot", None)
        if not callable(snapshot):
            snapshot = getattr(cache, "snapshot", None)
        if callable(snapshot):
            try:
                records.extend(snapshot(limit=limit))
            except Exception:
                logger.warning("operations prefix snapshot failed", exc_info=True)
    return _safe_public_records(records, allowed, limit)


def _zone_snapshot(pool, limit: int) -> list[dict]:
    allowed = {"zone_id", "quota_bytes", "used_bytes", "utilization"}
    records = []
    for model, engine in _loaded_pool_entries(pool):
        cache = getattr(_scheduler(engine), "block_aware_cache", None)
        forest = getattr(cache, "radix_forest", None)
        if forest is None:
            forest = getattr(getattr(cache, "_kv_cache", None), "radix_forest", None)
        stats = getattr(forest, "stats", None)
        if not callable(stats):
            continue
        try:
            for zone in stats().get("zones", []):
                record = _safe_public_records([zone], allowed, 1)
                if record:
                    records.append({"model": str(model)[:256], **record[0]})
        except Exception:
            logger.warning("operations zone snapshot failed", exc_info=True)
    return records[:limit]


def _model_runtime_snapshot(pool, limit: int) -> list[dict]:
    from ..prefill_progress import get_prefill_tracker

    tracker = get_prefill_tracker()
    records = []
    for model, engine in _loaded_pool_entries(pool):
        scheduler = _scheduler(engine)
        snapshot = (
            scheduler.snapshot_for_admin()
            if callable(getattr(scheduler, "snapshot_for_admin", None))
            else {"running_by_id": {}, "waiting": []}
        )
        running = snapshot.get("running_by_id", {})
        waiting = snapshot.get("waiting", [])
        methods = {
            method
            for request in running.values()
            if (method := getattr(request, "_active_spec_method", None))
        }
        progress = tracker.get_model_progress(model)
        speeds = [
            float(item["speed"])
            for item in progress
            if isinstance(item, dict) and item.get("speed") is not None
        ]
        config = getattr(scheduler, "config", None)
        concurrency = getattr(config, "max_concurrent_requests", None)
        records.append(
            {
                "model": str(model)[:256],
                "concurrency_limit": (
                    int(concurrency) if concurrency is not None else None
                ),
                "active_requests": len(running),
                "waiting_requests": len(waiting),
                "prefill_tokens_per_second": sum(speeds) if speeds else None,
                "speculative_method": sorted(methods)[0] if len(methods) == 1 else None,
            }
        )
    return records[:limit]


@router.get("/operations")
def operations_snapshot(
    limit: int = Query(default=100, ge=1, le=256),
    is_admin: bool = Depends(require_admin),
):
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    prefixes = _prefix_snapshot(pool, limit) if pool is not None else []
    zones = _zone_snapshot(pool, limit) if pool is not None else []
    leases = _safe_public_records(
        _lease_manager.snapshot(),
        {
            # Mirrors MemoryLeaseManager.snapshot() — keys the manager
            # actually emits. fencing_token is deliberately excluded.
            "lease_id",
            "job_id",
            "pid",
            "requested_gb",
            "min_gb",
            "granted_gb",
            "step",
            "directive",
            "heartbeat_age_s",
            "age_s",
            "throttle_ms",
        },
        limit,
    )
    try:
        metrics = _build_cache_observability()
        metrics_available = (
            isinstance(metrics, dict) and metrics.get("prefix_cache") is not None
        )
    except Exception:
        logger.warning("operations metrics unavailable", exc_info=True)
        metrics = {"prefix_cache": None}
        metrics_available = False
    try:
        training = _training_snapshot()
        training_active = training.get("active") if isinstance(training, dict) else None
    except Exception:
        logger.warning("operations training snapshot unavailable", exc_info=True)
        training_active = None
    try:
        from ..routes_internal.route_snapshot import collect_snapshot

        routing = collect_snapshot()
    except Exception:
        logger.warning("operations routing snapshot unavailable", exc_info=True)
        routing = None
    models = _model_runtime_snapshot(pool, limit) if pool is not None else []
    return {
        "leases": leases,
        "prefixes": prefixes,
        "zones": zones,
        "metrics": metrics,
        "training_active": training_active,
        "routing": routing,
        "models": models,
        "requests": request_evidence_snapshot(limit=limit),
        "availability": {
            "prefixes": (
                "unavailable" if pool is None else "available" if prefixes else "empty"
            ),
            "leases": "available" if leases else "empty",
            "metrics": "available" if metrics_available else "unavailable",
            "training": "available" if training_active is not None else "unavailable",
            "routing": "available" if routing is not None else "unavailable",
            "requests": "available" if request_evidence_snapshot(limit=1) else "empty",
        },
    }
