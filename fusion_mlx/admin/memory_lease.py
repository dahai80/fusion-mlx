# SPDX-License-Identifier: Apache-2.0
"""#1911: training memory lease endpoints + in-process step gate.

Fine-tune jobs coordinate engine memory with the server through short
leases: acquire before a memory-heavy phase, heartbeat every step (or
every N steps), release when done. The engine answers with a directive
(RUN / THROTTLE / SOFT_PAUSE / PREEMPT) derived from free wired-limit
headroom; the trainer-side poll loop and the in-process step gate apply
it (fusion_trainer/lease.py speaks this protocol).

Deny semantics mirror the issue contract: acquire returns 503 when free
headroom is below min_gb — the enforcer's hard watermark would abort the
request anyway, so failing the lease fast is the honest answer.
"""

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .auth import require_admin

logger = logging.getLogger(__name__)

# Lease TTL: a heartbeat must arrive at least this often or the lease is
# auto-released (dead trainer, partitioned job). Env-overridable for slow
# checkpointing phases.
_LEASE_TTL_S = float(os.environ.get("FUSION_MLX_LEASE_TTL_S", "30") or "30")
# THROTTLE inter-step sleep, applied by the in-process step gate.
_LEASE_THROTTLE_MS = int(os.environ.get("FUSION_MLX_LEASE_THROTTLE_MS", "100") or "100")
# SOFT_PAUSE recheck cadence: the gate polls headroom recovery at this
# interval (reclaimable MLX cache can be cleared between checks).
_PAUSE_POLL_S = 1.0

_GB = 1024**3


def _engine_free_headroom_bytes() -> int:
    """Free wired-limit headroom: kernel cap minus current wired usage.

    Falls back to host-free when Metal is unavailable (CI, non-Mac dev).
    Injected/patched in tests.
    """
    try:
        import mlx.core as mx

        wired = int(mx.metal.get_wire_memory())
        from ..pool.memory_enforcer import get_iogpu_wired_limit_bytes

        limit = int(get_iogpu_wired_limit_bytes() or 0)
        if limit > 0:
            return max(0, limit - wired)
    except Exception:
        pass
    try:
        from ..memory_monitor import _get_vm_stat_fast

        stat = _get_vm_stat_fast()
        free_pages = int(stat.get("free", 0)) + int(stat.get("inactive", 0))
        page_size = int(stat.get("page_size", 16384)) or 16384
        return max(0, free_pages * page_size)
    except Exception:
        return 0


def _reclaimable_cache_bytes() -> int:
    """MLX compile/buffer cache — the engine can mx.clear_cache() this."""
    try:
        import mlx.core as mx

        return int(mx.get_cache_memory())
    except Exception:
        return 0


class LeaseDenied(HTTPException):
    pass


@dataclass
class LeaseRecord:
    lease_id: str
    job_id: str
    pid: int
    requested_gb: float
    min_gb: float
    granted_gb: float
    step: int = 0
    expires_at: float = 0.0
    created_at: float = field(default_factory=time.monotonic)
    # #1975: monotonic fencing token, minted at acquire time. Holders echo
    # it back on state-mutating calls (adapter hot-load/unload); a token
    # that no longer matches the live lease record means the holder lost
    # the lease (released, expired, dead-pid swept) and the mutation must
    # fail closed.
    fencing_token: int = 0


class MemoryLeaseManager:
    def __init__(self, free_headroom_fn=None, ttl_s: float | None = None):
        self._leases: dict[str, LeaseRecord] = {}
        self._lock = threading.Lock()
        self._free_headroom_bytes = free_headroom_fn or _engine_free_headroom_bytes
        self._ttl_s = float(ttl_s if ttl_s is not None else _LEASE_TTL_S)
        # #1975: fencing-token mint. Strictly increasing within this
        # process; a released lease's token is never reused, so a stale
        # holder can never re-validate against a newer lease.
        self._next_fencing_token = 1
        self.fencing_rejections_total = 0

    # -- bookkeeping ------------------------------------------------------

    def _sweep_locked(self, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        released = 0
        for lease_id in list(self._leases):
            rec = self._leases[lease_id]
            expired = now >= rec.expires_at
            dead_pid = False
            if not expired and rec.pid > 0:
                try:
                    os.kill(rec.pid, 0)
                except ProcessLookupError:
                    dead_pid = True
                except PermissionError:
                    dead_pid = False
                except Exception:
                    dead_pid = False
            if expired or dead_pid:
                del self._leases[lease_id]
                released += 1
                logger.info(
                    "memory lease %s auto-released (%s) job=%s",
                    lease_id,
                    "expired" if expired else "dead-pid",
                    rec.job_id,
                )
        return released

    def active_count(self) -> int:
        with self._lock:
            self._sweep_locked()
            return len(self._leases)

    def leases_for_job(self, job_id: str) -> list[LeaseRecord]:
        with self._lock:
            self._sweep_locked()
            return [r for r in self._leases.values() if r.job_id == job_id]

    def snapshot(self, job_id: str | None = None) -> list[dict]:
        now = time.monotonic()
        with self._lock:
            self._sweep_locked(now)
            snapshots = []
            for rec in self._leases.values():
                if job_id is not None and rec.job_id != job_id:
                    continue
                directive, throttle_ms = self._directive_locked(rec)
                item = {
                    "lease_id": rec.lease_id,
                    "job_id": rec.job_id,
                    "pid": rec.pid,
                    "requested_gb": rec.requested_gb,
                    "min_gb": rec.min_gb,
                    "granted_gb": rec.granted_gb,
                    "step": rec.step,
                    "directive": directive,
                    "heartbeat_age_s": max(0.0, now - (rec.expires_at - self._ttl_s)),
                    "age_s": max(0.0, now - rec.created_at),
                }
                if throttle_ms is not None:
                    item["throttle_ms"] = throttle_ms
                snapshots.append(item)
            return snapshots

    # -- protocol ---------------------------------------------------------

    def acquire(
        self, job_id: str, requested_gb: float, min_gb: float, pid: int
    ) -> LeaseRecord:
        requested_gb = float(requested_gb)
        min_gb = float(min_gb)
        if requested_gb <= 0 or min_gb < 0:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "invalid_memory_request",
                    "message": "requested_gb must be positive and min_gb must be nonnegative",
                },
            )
        requested_bytes = requested_gb * _GB
        min_bytes = min_gb * _GB
        with self._lock:
            self._sweep_locked()
            free = self._free_headroom_bytes()
            if free < min_bytes:
                logger.warning(
                    "memory lease DENIED job=%s min_gb=%.1f free_gb=%.1f",
                    job_id,
                    min_gb,
                    free / _GB,
                )
                raise LeaseDenied(
                    status_code=503,
                    detail={
                        "error": "insufficient_memory",
                        "min_gb": min_gb,
                        "free_gb": round(free / _GB, 2),
                        "directive": "PREEMPT",
                    },
                )
            granted_bytes = min(requested_bytes, free)
            rec = LeaseRecord(
                lease_id=uuid.uuid4().hex,
                job_id=job_id,
                pid=int(pid or 0),
                requested_gb=float(requested_gb),
                min_gb=float(min_gb),
                granted_gb=granted_bytes / _GB,
                expires_at=time.monotonic() + self._ttl_s,
                fencing_token=self._next_fencing_token,
            )
            self._next_fencing_token += 1
            self._leases[rec.lease_id] = rec
            logger.info(
                "memory lease ACQUIRED job=%s lease=%s granted_gb=%.1f",
                job_id,
                rec.lease_id,
                rec.granted_gb,
            )
            return rec

    def heartbeat(self, lease_id: str, step: int = 0) -> dict:
        with self._lock:
            self._sweep_locked()
            rec = self._leases.get(lease_id)
            if rec is None:
                raise HTTPException(
                    status_code=410,
                    detail={"error": "lease_gone", "directive": "PREEMPT"},
                )
            rec.step = int(step or 0)
            rec.expires_at = time.monotonic() + self._ttl_s
            directive, throttle_ms = self._directive_locked(rec)
            logger.debug(
                "memory lease heartbeat lease=%s step=%d directive=%s",
                lease_id,
                rec.step,
                directive,
            )
            out = {"directive": directive, "granted_gb": rec.granted_gb}
            if throttle_ms is not None:
                out["throttle_ms"] = throttle_ms
            return out

    def release(self, lease_id: str) -> bool:
        with self._lock:
            rec = self._leases.pop(lease_id, None)
        if rec is None:
            return False
        logger.info("memory lease RELEASED job=%s lease=%s", rec.job_id, lease_id)
        return True

    # -- fencing (#1975) ---------------------------------------------------

    def check_fencing(self, lease_id: str, fencing_token: int) -> LeaseRecord:
        # Fail-closed validation for state-mutating calls made on behalf
        # of a lease (adapter hot-load/unload). Unknown/expired/swept
        # lease -> 410 (gone); a live lease whose minted token differs
        # from the caller's -> 409 (stale holder). Both rejections bump
        # fencing_rejections_total for the /metrics surface.
        with self._lock:
            self._sweep_locked()
            rec = self._leases.get(lease_id)
            if rec is None:
                self.fencing_rejections_total += 1
                logger.warning(
                    "fencing check FAILED (lease gone) lease=%s token=%s",
                    lease_id,
                    fencing_token,
                )
                raise HTTPException(
                    status_code=410,
                    detail={"error": "lease_gone", "directive": "PREEMPT"},
                )
            if rec.fencing_token != int(fencing_token):
                self.fencing_rejections_total += 1
                logger.warning(
                    "fencing check FAILED (stale token) lease=%s "
                    "job=%s presented=%s current=%s",
                    lease_id,
                    rec.job_id,
                    fencing_token,
                    rec.fencing_token,
                )
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "stale_fencing_token",
                        "job_id": rec.job_id,
                        "directive": "PREEMPT",
                    },
                )
            return rec

    def _directive_locked(self, rec: LeaseRecord) -> tuple[str, int | None]:
        free = self._free_headroom_bytes()
        granted = rec.granted_gb * _GB
        minimum = rec.min_gb * _GB
        if free >= granted:
            return "RUN", None
        if free >= minimum:
            return "THROTTLE", _LEASE_THROTTLE_MS
        # Below the leased minimum: if the reclaimable MLX cache alone can
        # cover the gap, pause between steps (the engine clears cache under
        # memory pressure) instead of killing the job.
        if _reclaimable_cache_bytes() >= (minimum - free):
            return "SOFT_PAUSE", None
        return "PREEMPT", None


MANAGER = MemoryLeaseManager()


def gate_for_job(job_id: str, step: int | None = None) -> None:
    """In-process step gate: apply the lease directive for a training job.

    Called from the fine-tune progress callback between steps. No lease =
    no-op (zero behavior change when the trainer does not use leases).
    THROTTLE sleeps throttle_ms; SOFT_PAUSE polls until headroom recovers
    or the lease disappears; PREEMPT raises so the job fails visibly.
    """
    try:
        leases = MANAGER.leases_for_job(job_id)
        if not leases:
            return
        rec = leases[0]
        while True:
            response = MANAGER.heartbeat(
                rec.lease_id, rec.step if step is None else step
            )
            directive = response["directive"]
            throttle_ms = response.get("throttle_ms")
            if directive == "RUN":
                return
            if directive == "THROTTLE":
                time.sleep((throttle_ms or _LEASE_THROTTLE_MS) / 1000.0)
                return
            if directive == "SOFT_PAUSE":
                logger.info(
                    "memory lease SOFT_PAUSE job=%s lease=%s (waiting for headroom)",
                    job_id,
                    rec.lease_id,
                )
                time.sleep(_PAUSE_POLL_S)
                with MANAGER._lock:
                    MANAGER._sweep_locked()
                    if rec.lease_id not in MANAGER._leases:
                        # Lease expired/dead while paused: stop gating; the
                        # next acquire decides from fresh headroom.
                        return
                continue
            # PREEMPT: the job cannot proceed within its lease.
            logger.warning("memory lease PREEMPT job=%s lease=%s", job_id, rec.lease_id)
            raise MemoryLeasePreempted(rec.lease_id)
    except MemoryLeasePreempted:
        raise
    except Exception:
        logger.debug("memory lease gate error (non-fatal)", exc_info=True)


class MemoryLeasePreempted(RuntimeError):
    pass


# -- HTTP surface ---------------------------------------------------------


class LeaseAcquireRequest(BaseModel):
    job_id: str
    requested_gb: float
    min_gb: float
    pid: int = 0


class LeaseHeartbeatRequest(BaseModel):
    step: int = 0


_router = APIRouter(prefix="/api/memory/lease", tags=["admin-memory-lease"])


@_router.post("/acquire")
async def acquire_lease(
    req: LeaseAcquireRequest,
    is_admin: bool = Depends(require_admin),
):
    try:
        rec = MANAGER.acquire(req.job_id, req.requested_gb, req.min_gb, req.pid)
    except LeaseDenied:
        raise
    return {
        "lease_id": rec.lease_id,
        "granted_gb": rec.granted_gb,
        "fencing_token": rec.fencing_token,
        "directive": "RUN",
    }


@_router.post("/{lease_id}/heartbeat")
async def heartbeat_lease(
    lease_id: str,
    req: LeaseHeartbeatRequest,
    is_admin: bool = Depends(require_admin),
):
    return MANAGER.heartbeat(lease_id, req.step)


@_router.delete("/{lease_id}")
async def release_lease(
    lease_id: str,
    is_admin: bool = Depends(require_admin),
):
    if not MANAGER.release(lease_id):
        raise HTTPException(status_code=404, detail="Unknown lease")
    return {"status": "released"}


router = _router
