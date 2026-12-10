# SPDX-License-Identifier: Apache-2.0
"""
Process-level memory enforcer for fusion-mlx.

The enforcer derives a hard ceiling from the configured memory_guard_tier
(safe / balanced / aggressive / custom) and the current system state,
then drives soft / hard watermarks from that ceiling. When usage crosses
a watermark it unloads LRU models from EnginePool and pauses admission
for new prefills.

Ceiling = min(static_ceiling, dynamic_ceiling, metal_cap):
  static_ceiling  = total_ram - tier.static_reserve
  dynamic_ceiling depends on tier:
    safe / balanced / aggressive
      = fusion_phys + free + inactive + active * tier.reclaim_ratio
        (free / inactive / active from host_statistics64; active reclaim
        ratio is 0.2 / 0.5 / 0.8 — the fraction of active memory the OS
        can compress / swap out under pressure)
    custom
      = user-specified custom_ceiling_bytes (set via the admin dashboard)

static_ceiling caps absolute Metal pressure. dynamic_ceiling moves with
system state every poll so the cap shrinks or grows as other apps come
and go. metal_cap guards against panics from Apple's per-process Metal
limit being below the chosen ceiling.
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import logging
import os
import subprocess
import time
import uuid
from contextlib import suppress
from enum import Enum
from typing import TYPE_CHECKING, Any

import mlx.core as mx

from ..utils import psutil_compat
from ..utils.proc_memory import get_phys_footprint
from .lock_order import TrackedThreadLock

if TYPE_CHECKING:
    from .engine_pool import EnginePool
    from .model_settings import ModelSettingsManager
    from .settings import PoolTtlSettings

logger = logging.getLogger(__name__)


# Reserve sub-24 GB systems regardless of tier. Small Macs cannot afford a
# tier-scaled cut and still load any useful model.
_SMALL_SYSTEM_RESERVE = 4 * 1024**3
_SMALL_SYSTEM_THRESHOLD = 24 * 1024**3

# Tier map: static reserve for systems at or above the small-system threshold.
# `custom` shares the `balanced` reserve so the static cap stays sane
# regardless of what the user types into the custom ceiling field.
_STATIC_RESERVE_LARGE: dict[str, int] = {
    "safe": 8 * 1024**3,
    "balanced": 6 * 1024**3,
    "aggressive": 4 * 1024**3,
    "custom": 2 * 1024**3,
}

# Ceiling fraction cap for large-memory systems (>= _LARGE_SYSTEM_THRESHOLD).
# Without this, a 128GB machine on "balanced" gets static_ceiling = 122GB
# (128 - 6 reserve), and the enforcer only acts at 0.90*122 = 110GB — far
# too close to jetsam. Capping at 0.5625 gives a 72GB ceiling (G1
# commercial condition), leaving 56GB for OS, prefill activation spikes,
# and MLX compile cache.
_LARGE_SYSTEM_THRESHOLD = 64 * 1024**3
_LARGE_SYSTEM_CEILING_FRACTION: dict[str, float] = {
    "safe": 0.50,
    "balanced": 0.5625,
    "aggressive": 0.75,
    "custom": 0.80,
}

# Buffer between the enforcer ceiling and the Metal wired limit. The wired
# limit is the hard Metal allocation cap — if a spike jumps past the
# enforcer's hard watermark between polls (1s), Metal won't panic until
# ceiling + this buffer, giving the enforcer time to react. Capped at 80%
# of physical RAM so the OS always has headroom.
_WIRED_LIMIT_BUFFER_BYTES = 25 * 1024**3
_PHYSICAL_RAM_WIRED_CAP_FRACTION = 0.80
# Fail-fast margin kept BELOW the kernel iogpu.wired_limit_mb sysctl cap.
# Sitting exactly on the cap turns an over-limit Metal allocation into an
# indefinite stall (no exception, frozen worker thread); this margin makes
# the allocation raise instead so the scheduler/enforcer can react.
# Env FUSION_MLX_WIRED_HEADROOM_GB (default 12) lowers the margin for
# memory-pinned single-request long-context serving on dedicated machines
# (#1930): with iogpu.wired_limit_mb=131072 the wall was always 116 GB
# regardless of memory_guard_custom_ceiling_gb, so the decode-start phys
# spike (~116 GB on 128 GB Macs) aborted before Metal itself would.
# Operators trade fail-fast margin for reachability explicitly; the
# default stays conservative.
_WIRED_LIMIT_KERNEL_HEADROOM_BYTES = int(
    float(os.environ.get("FUSION_MLX_WIRED_HEADROOM_GB", "12") or "12") * 1024**3
)

# MLX compile cache / buffer pool hard top. Without this, mx.get_cache_memory()
# grows monotonically — only released by explicit mx.clear_cache(). O3.1
# (optimization-0914 item 5): raised from a hardcoded 1GB to a fraction of
# the recommended working set so larger Macs get more compile-cache headroom
# (fewer kernel recompiles) without the unbounded growth that caused OOM.
# Env FUSION_MLX_CACHE_LIMIT_FRACTION (default 0.5) tunes the fraction; 1GB
# is the floor so tiny working sets still get a usable cache.
_MLX_CACHE_LIMIT_FRACTION = float(
    os.environ.get("FUSION_MLX_CACHE_LIMIT_FRACTION", "0.5") or "0.5"
)
# Cap as a fraction of physical RAM, evaluated lazily at first apply (module
# load order means settings.get_system_memory may not be ready here). The old
# hardcoded 8GB starved 27B-class models (working set ~16GB): idle periods let
# the OS reclaim wired pages, then the next request re-allocated the model's
# whole working set per step, inflating backbone forward time 7.5x (38ms ->
# 288ms/cycle). Scaling with RAM keeps the reuse pool large enough to hold the
# active working set on big Macs while staying bounded on small ones. Env
# FUSION_MLX_CACHE_LIMIT_MAX_GB overrides for explicit tuning.
_MLX_CACHE_LIMIT_MAX_FRACTION = float(
    os.environ.get("FUSION_MLX_CACHE_LIMIT_MAX_FRACTION", "0.5") or "0.5"
)
_MLX_CACHE_LIMIT_FLOOR_BYTES = 1 * 1024**3

# Backward-compat alias: the old static 1 GB limit. Kept for tests / callers
# that reference the constant directly. The actual runtime limit is now
# dynamic (see _apply_mlx_cache_limit).
_MLX_CACHE_LIMIT_BYTES = _MLX_CACHE_LIMIT_FLOOR_BYTES

# Fraction of "active" pages we count as reclaimable via macOS
# compression / swap. macOS's compressor averages 2-3x so ~60-67% of
# active is realistically reclaimable; 0.8 pushes into swap territory.
_ACTIVE_RECLAIM_RATIO: dict[str, float] = {
    "safe": 0.2,
    "balanced": 0.5,
    "aggressive": 0.8,
}

# Fraction of the effective physical cap used by the pre-chunk prediction
# guard. Aggressive/custom are user-directed and can run closer to the
# configured ceiling.
_PREFILL_ABORT_MARGIN: dict[str, float] = {
    "safe": 0.90,
    "balanced": 0.90,
    "aggressive": 0.95,
    "custom": 0.95,
}

# Last-resort active-request brake. Normal hard pressure starts at the
# hard watermark (usually 95% of ceiling); pinned workloads are only aborted
# after the process crosses the actual ceiling by a small margin, or stays
# over the ceiling for consecutive polls.
_EMERGENCY_OVER_CEILING_MARGIN_BYTES = 2 * 1024**3
_EMERGENCY_OVER_CEILING_POLLS = 2
_HOT_CACHE_RESERVATION_SLACK_BYTES = 512 * 1024**2

# R-10 (#811): eviction hysteresis. Without a cooldown the `while current >
# target` loop evicted a different victim every 1s poll under sustained
# pressure — A evicted, A reloaded, B evicted, B reloaded — throughput
# collapsed to zero (only WARNING logs). After evicting a model, refuse to
# evict the same model again for this many seconds so the reload cost is
# amortized and the loop can't thrash between two LRU candidates.
_EVICT_COOLDOWN_SECONDS = 30.0

# R-9 (#811): unrecoverable-pressure guard. When every resident model is
# pinned (or none evictable) AND usage is over the real ceiling, the enforcer
# previously logged a WARNING and kept polling until macOS jetsam killed the
# process — corrupting in-flight responses with no drain, no failover signal.
# After this many consecutive unrecoverable polls, flip cfg.draining so
# /health/ready returns 503, downstream load balancers stop sending new
# requests, and the operator sees a CRITICAL line instead of a silent kill.
_UNRECOVERABLE_POLL_THRESHOLD = 3
# AS-3 (#0907 audit): after draining flips, give the system this many
# additional unrecoverable polls to recover before forcing a fatal exit.
# Draining-then-waiting-for-jetsam is silent rot: in-flight requests keep
# running, physical footprint can cross the kernel jetsam limit, and macOS
# SIGKILLs the process with no drain, no client responses (TCP RST), no
# failover signal. A supervisor-managed deployment wants a clean restart
# instead. Env-tunable so single-machine dev can disable (0 = never fatal).
_UNRECOVERABLE_FATAL_THRESHOLD = int(
    os.environ.get("FUSION_UNRECOVERABLE_FATAL_POLLS", "6")
)
# #1205: when a fine-tune job is in flight at the fatal-exit point, defer
# the exit by this many extra poll cycles (1s poll interval) so the
# trainer's periodic checkpoint (steps_per_save cadence) can land. The
# trainer cannot flush on demand — saves happen inside mlx_lm train() at
# step boundaries — so the grace is expressed in polls, not a thread
# signal. Bounded so a wedged trainer still exits.
_TRAINING_GRACE_POLLS = int(os.environ.get("FUSION_TRAINING_FATAL_GRACE_POLLS", "30"))
# #1473 item (2): hard-eviction tier under sustained SOFT pressure. Soft
# pressure with no idle victim used to loop on the waiting-warning while
# the process kept growing into a host swap storm (72.8GB RSS, 5 kernel
# watchdog panics in 12h). After this many consecutive soft-pressure
# polls with no idle evictable model, escalate to the same busy-victim
# eviction the hard watermark uses (abort in-flight requests + pending
# unload; clients re-route/retry). 0 = disabled (legacy warn-and-wait).
_SOFT_BUSY_EVICT_POLLS = int(os.environ.get("FUSION_MLX_SOFT_BUSY_EVICT_POLLS", "10"))

# #1711: host-level memory reserve. The soft/hard watermarks only watch the
# process footprint against its own ceiling, so when CO-TENANTS grow, macOS
# runs out of memory while this process is flat and under the ceiling — the
# enforcer stays silent until macOS jetsam SIGKILLs it (3 deaths on
# 2026-11-25 with /v1/health reporting avail=6.6% and zero enforcer lines in
# all three log rotations). When host available memory drops below this
# reserve, the enforcer sheds load (soft tier actions) even though the
# process itself is under its ceiling; below half the reserve it escalates
# to the hard tier. 0 disables. Set via FUSION_MLX_HOST_MIN_FREE_GB.
_HOST_MIN_FREE_DEFAULT_GB = 8.0


def _fine_tune_service_if_running():
    # #1205: the FineTuneService instance is bound to the admin route module
    # at server startup; import lazily so the enforcer never imports training
    # deps (optional extras) when no server wiring happened (tests).
    try:
        from ..admin import fine_tune_route

        return getattr(fine_tune_route, "_fine_tune_service", None)
    except Exception:
        return None


def _active_training_job_ids() -> list[str]:
    # #1949: job ids registered in the cooperative-abort registry (GRPO/RFT
    # and any future in-process trainer). Service-agnostic complement to
    # _fine_tune_service_if_running for the #1205 fatal-grace decision.
    try:
        from ..training.abort import active_jobs

        return [jid for jid, _svc in active_jobs()]
    except Exception:
        return []


def _interrupt_grpo_jobs() -> None:
    # #1949: pre-exit mark — persist RUNNING GRPO jobs as cancelled so a
    # restart does not see phantom RUNNING jobs (mirrors the #1205 fine-tune
    # interrupt hook). Best-effort by fatal-hook contract.
    try:
        from ..admin import fine_tune_route

        svc = getattr(fine_tune_route, "_grpo_service", None)
        if svc is None:
            return
        marked = svc.interrupt_active_jobs()
        if marked:
            logger.warning(
                "Fatal pre-exit: marked %d RUNNING GRPO job(s) cancelled (#1949)",
                marked,
            )
    except Exception:
        logger.debug("grpo interrupt fatal hook failed", exc_info=True)


def _format_gb(b: int) -> str:
    """Format bytes as GB string."""
    return f"{b / 1024**3:.1f}GB"


def get_macos_vm_stats() -> dict[str, int] | None:
    """Snapshot of mach `vm_statistics64` in bytes.

    Returns None on non-macOS or when the host call fails. ~0.8 us per
    call so this is safe inside the enforcer poll loop and inside
    per-chunk memcheck.

    The dict exposes only the first four page counters we use for the
    dynamic ceiling math. Those counters are stable at the front of
    `vm_statistics64`; using a max-sized `host_info64_t` buffer avoids
    pinning fusion-mlx to an SDK-specific tail layout.
    """
    return psutil_compat.get_macos_vm_stats()


def get_iogpu_wired_limit_bytes() -> int:
    """Read the kernel's `iogpu.wired_limit_mb` sysctl in bytes.

    Returns 0 when the value is unset (`0` in sysctl means "use the system
    default", typically ~75% of RAM) or when the read fails. Callers
    should treat 0 as "limit unknown / not enforced" and fall back to a
    different source (e.g. mx.device_info()'s working set size).
    """
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        value_mb = int(out.stdout.strip())
        if value_mb <= 0:
            return 0
        return value_mb * 1024**2
    except (subprocess.SubprocessError, ValueError, OSError):
        return 0


def _get_max_metal_working_set_bytes() -> int:
    """Apple's default Metal cap as reported by MLX (~75% of RAM).

    `mx.set_wired_limit` refuses any value above this when the kernel
    iogpu.wired_limit_mb is unset (= 0).
    """
    try:
        info = mx.device_info()
        size = int(info.get("max_recommended_working_set_size", 0) or 0)
        return max(0, size)
    except Exception:  # noqa: BLE001
        return 0


def get_effective_metal_cap_bytes() -> int:
    """Effective per-process Metal allocation cap.

    Uses the kernel iogpu.wired_limit_mb when explicitly set (> 0).
    Otherwise falls back to Apple's max_recommended_working_set_size.
    This is the value above which `mx.set_wired_limit` will reject the
    request, so callers should clamp against it before calling MLX.
    """
    sysctl_cap = get_iogpu_wired_limit_bytes()
    if sysctl_cap > 0:
        return sysctl_cap
    return _get_max_metal_working_set_bytes()


def _apply_metal_wired_limit(desired_bytes: int) -> tuple[int, int | None]:
    """Try to raise Metal wired limit for this process to `desired_bytes`.

    Returns (applied_bytes, previous_bytes). `applied_bytes` is what we
    actually told MLX (clamped to the kernel iogpu.wired_limit_mb if it
    is lower); `previous_bytes` is what MLX reports the prior limit was,
    or None on failure / older macOS where the call is unavailable.

    Emits a WARNING when the kernel sysctl caps us below `desired_bytes`
    so the user sees the hint in logs in addition to the admin UI red
    banner.

    When iogpu.wired_limit_mb is unset (0), leave Apple's default Metal
    cap active instead of calling mx.set_wired_limit with the same default
    cap. The scheduler still clamps against get_effective_metal_cap_bytes();
    this only avoids changing MLX allocator state unless the user explicitly
    raised the kernel cap.
    """
    if desired_bytes <= 0:
        return 0, None

    sysctl_cap = get_iogpu_wired_limit_bytes()
    if sysctl_cap <= 0:
        effective_cap = get_effective_metal_cap_bytes()
        if effective_cap > 0 and effective_cap < desired_bytes:
            logger.warning(
                "Metal cap (%s, Apple max_recommended_working_set_size) is "
                "below the fusion-mlx static ceiling (%s); leaving Apple's default "
                "Metal cap active because iogpu.wired_limit_mb is unset. "
                "Raise it with: sudo sysctl iogpu.wired_limit_mb=%d",
                _format_gb(effective_cap),
                _format_gb(desired_bytes),
                desired_bytes // (1024**2),
            )
        else:
            logger.info(
                "iogpu.wired_limit_mb is unset; Metal wired limit keeps "
                "Apple's default cap (%s). The static ceiling (%s) is within "
                "the Apple cap, so no clamping occurs - but the configured "
                "memory_guard_tier ceiling cannot be reached above the Apple "
                "default. To raise it, set: sudo sysctl "
                "iogpu.wired_limit_mb=%d",
                _format_gb(effective_cap),
                _format_gb(desired_bytes),
                desired_bytes // (1024**2),
            )
        return 0, None

    effective_cap = sysctl_cap
    capped = effective_cap > 0 and effective_cap < desired_bytes
    applied = effective_cap if capped else desired_bytes
    try:
        previous = mx.set_wired_limit(applied)
        if capped:
            logger.warning(
                "Metal cap (%s, %s) is below the fusion-mlx static ceiling (%s); "
                "Metal will clamp allocations to the cap and panic if a "
                "request exceeds it. Raise it with: sudo sysctl "
                "iogpu.wired_limit_mb=%d",
                _format_gb(effective_cap),
                "kernel iogpu.wired_limit_mb",
                _format_gb(desired_bytes),
                desired_bytes // (1024**2),
            )
        return applied, int(previous)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "mx.set_wired_limit(%s) failed; Metal will use its default cap (%s)",
            _format_gb(applied),
            exc,
        )
        return 0, None


class MemoryProfile(Enum):
    SAFE = "safe"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    CUSTOM = "custom"


class ProcessMemoryEnforcer:
    """
    Background task that enforces process-level memory limits.

    Polls usage every poll_interval seconds. On every tick it recomputes
    the dynamic ceiling from system_available, so other-app pressure is
    reflected immediately without restarting the enforcer.
    """

    def __init__(
        self,
        engine_pool: EnginePool,
        memory_guard_tier: str = "balanced",
        memory_guard_custom_ceiling_gb: float = 0.0,
        poll_interval: float = 1.0,
        settings_manager: ModelSettingsManager | None = None,
        prefill_memory_guard: bool = True,
        global_settings: PoolTtlSettings | None = None,
        soft_threshold: float = 0.90,
        hard_threshold: float = 0.95,
        prefill_safe_zone_ratio: float = 0.89,
        prefill_min_chunk_tokens: int = 512,
    ):
        """
        Initialize the process memory enforcer.

        Args:
            engine_pool: The engine pool to evict models from.
            memory_guard_tier: One of "safe", "balanced", "aggressive", "custom".
                Picks the active-memory reclaim ratio (0.2 / 0.5 / 0.8) and
                the static reserve. "custom" uses
                memory_guard_custom_ceiling_gb directly for the dynamic
                ceiling instead of computing from vm_stat.
            memory_guard_custom_ceiling_gb: Custom ceiling in GB. Only
                used when tier == "custom". Clamped by static_ceiling and
                metal_cap so a too-large value is panic-safe.
            poll_interval: Seconds between memory checks.
            settings_manager: Optional settings manager for TTL checks.
            prefill_memory_guard: When False, returns a ceiling of 0 so
                callers treat the limit as disabled.
            global_settings: Optional global settings for idle timeout.
            soft_threshold: Fraction of ceiling that triggers soft action
                (LRU non-pinned eviction + admission pause; in-flight allowed).
            hard_threshold: Fraction of ceiling that triggers hard action
                (LRU/non-pinned aborts, loading aborts, and idle reclaim).
            prefill_safe_zone_ratio: Fraction of hard cap below which prefill
                runs at full chunk size; above triggers adaptive shrink.
            prefill_min_chunk_tokens: Floor for adaptive shrink.
        """
        self._engine_pool = engine_pool
        self._memory_guard_tier = self._normalize_tier(memory_guard_tier)
        self._memory_guard_custom_ceiling_bytes = max(
            0, int(memory_guard_custom_ceiling_gb * 1024**3)
        )
        self._active_poll_interval = poll_interval
        self._loaded_idle_poll_interval = 10.0
        self._unloaded_idle_poll_interval = 30.0
        self._current_poll_interval = poll_interval
        self._settings_manager = settings_manager
        self._prefill_memory_guard = prefill_memory_guard
        self._global_settings = global_settings
        # OPS-P4-6 (#0907 audit): hot-reload target for idle_timeout_seconds.
        # Flat-mode Settings (the released path) has no .idle_timeout attr, so
        # the rich-settings getter below returns None and idle unload never
        # fires. SIGHUP / /v1/config/reload sets this directly so the next
        # _check_ttl tick honors the reloaded value without restart.
        self._reloaded_idle_timeout_seconds: int | None = None
        self._soft_threshold = soft_threshold
        self._hard_threshold = hard_threshold
        self._prefill_safe_zone_ratio = prefill_safe_zone_ratio
        self._prefill_min_chunk_tokens = prefill_min_chunk_tokens
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake_event: asyncio.Event | None = None
        self._running = False
        self._activity_hint_until = 0.0
        self._pressure_level: str = "ok"
        self._over_ceiling_polls: int = 0
        self._metal_wired_limit_request: int = 0
        self._effective_metal_cap_bytes: int | None = None
        self._scheduler_resolve_warned: set[str] = set()
        self._eviction_marked: set[str] = set()
        # Audit M14: set when a poll could not take the pool lock and had to
        # defer LRU victim selection; the next lock-holding poll retries.
        self._deferred_victim_pick: bool = False
        self._loaded_model_bytes: int = 0
        # #1190: debug-gated lock-order tracking (FUSION_MLX_LOCK_DEBUG).
        self._state_lock = TrackedThreadLock("enforcer.state")
        self._last_evicted_at: dict[str, float] = {}
        self._unrecoverable_polls: int = 0
        self._drain_flipped: bool = False
        # Hard-pressure busy-victim abort bookkeeping: consecutive cycles
        # stuck on the same busy victim. Used to throttle the per-second
        # warning spam and escalate once it is clearly not resolving.
        self._hard_busy_victim: str | None = None
        # #1722: soft-tier single-model hold tracking (throttled logging).
        self._soft_busy_victim: str | None = None
        self._soft_busy_single_cycles: int = 0
        self._hard_busy_cycles: int = 0
        # #1473 item (2): consecutive soft-pressure polls that found no
        # idle evictable model. At _SOFT_BUSY_EVICT_POLLS the enforcer
        # escalates to busy-victim eviction instead of warn-and-wait.
        self._soft_busy_cycles: int = 0
        # #1480 item 2b: one training-abort request per pressure episode —
        # request_abort_all is idempotent but the CRITICAL log is not; the
        # flag re-arms when pressure clears (new_level == "ok").
        self._train_abort_fired: bool = False
        # No-models-loaded bookkeeping: hard pressure with nothing evictable.
        # Throttle warning spam, run periodic self-rescue, escalate to
        # unrecoverable after sustained pressure (#1084).
        self._no_models_loaded_cycles: int = 0
        # ANE旁路内存感知 (P0底座): CoreML权重常驻IOSurface池不在
        # phys_footprint内, enforcer原本盲视. 注册/注销由ANE engine
        # load/unload调用, get_ane_resident_bytes纳入_current_usage_bytes.
        self._ane_resident: dict[str, int] = {}
        # IOSurface共享桥双计数规避: 同一物理页GPU侧MTLBuffer已被
        # mx.get_active_memory计入, ANE侧只补差额; shared部分在此去重.
        self._iosurface_shared_bytes: int = 0
        self._ane_memory_budget_bytes: int = 0
        # OP-901 (defect 1): media job admission reservation. When an image/
        # video job passes admit_media_job, its projected peak was already
        # checked <= ceiling. But the hard watermark (ceiling * 0.95) sits
        # BELOW ceiling, so once the job's activations push real usage past
        # 95% the enforcer hard-aborts the very job it just admitted — a
        # self-conflict that wedged four-view FLUX generation (#901). While a
        # reservation is active the hard watermark is raised to the full
        # ceiling so admitted usage is tolerated up to the limit the gate
        # already approved. Set/cleared by ImageGenEngine.generate prologue/
        # finally.
        # #1452: keyed registry, not a scalar — concurrent media jobs each
        # register their own reservation; a last-writer-wins scalar let job 2
        # clobber job 1's reservation (and job 1's unregister zeroed it while
        # job 2 still ran), and admit_media_job saw nothing of either.
        self._media_reservations: dict = {}
        # C++ dispatch_source MEMORYPRESSURE sentinel (PR-B). Additive to the
        # 1s polling loop: on a kernel pressure event the sentinel callback
        # fires immediately and wakes this loop before the next poll tick,
        # cutting reactive latency from up-to-30s (idle interval) to ~0.
        # The polling path stays authoritative — the sentinel only triggers
        # an early re-check; _pressure_level is always recomputed from real
        # usage in _check_and_enforce. Off when FUSION_SHIM_ENABLED != 1 or
        # the native _ext is absent (headless CI).
        self._sentinel_started: bool = False

    def update_loaded_model_bytes(self, delta: int) -> None:
        """Adjust tracked loaded model byte count."""
        with self._state_lock:
            self._loaded_model_bytes = max(0, self._loaded_model_bytes + delta)

    def prune_model_state(self, model_id: str) -> None:
        # #1027: drop eviction cooldown metadata for a fully-removed model so
        # _last_evicted_at doesn't grow one entry per ever-loaded model.
        with self._state_lock:
            self._last_evicted_at.pop(model_id, None)
            self._eviction_marked.discard(model_id)

    def get_loaded_model_bytes(self) -> int:
        """Return current loaded model byte count (thread-safe)."""
        with self._state_lock:
            return self._loaded_model_bytes

    def register_ane_resident(self, engine_id: str, bytes_: int) -> None:
        """Register ANE engine resident memory (CoreML weights + IOSurface pool).

        Called by ANE engine on successful load. Overwrites prior value for the
        same engine_id (reload re-registers, not accumulates). Thread-safe.
        """
        b = max(0, int(bytes_))
        with self._state_lock:
            self._ane_resident[engine_id] = b
        logger.info(
            "ANE resident registered: engine='%s' bytes=%s (total=%s)",
            engine_id,
            _format_gb(b),
            _format_gb(self.get_ane_resident_bytes()),
        )

    def unregister_ane_resident(self, engine_id: str) -> None:
        """Unregister ANE engine resident memory on unload."""
        with self._state_lock:
            removed = self._ane_resident.pop(engine_id, None)
        if removed is not None:
            logger.info(
                "ANE resident unregistered: engine='%s' bytes=%s (total=%s)",
                engine_id,
                _format_gb(removed),
                _format_gb(self.get_ane_resident_bytes()),
            )

    def get_ane_resident_bytes(self) -> int:
        """Total ANE resident memory across all registered ANE engines."""
        with self._state_lock:
            return sum(self._ane_resident.values())

    def get_metal_wired_bytes(self) -> int:
        """Current Metal wired (active) memory via mx.get_active_memory.

        Returns 0 if MLX/Metal unavailable or the API raises (older MLX).
        Not cached — callers (metrics tick) invoke at most once per second.
        """
        try:
            return int(mx.get_active_memory() or 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_metal_wired_bytes: mx.get_active_memory failed: %s", exc)
            return 0

    def get_iosurface_shared_bytes(self) -> int:
        """IOSurface shared bridge bytes currently double-counted between GPU
        and ANE pools. Used by _current_usage_bytes to subtract the overlap so
        the same physical page is not counted twice."""
        with self._state_lock:
            return self._iosurface_shared_bytes

    def register_iosurface_shared(self, bytes_: int) -> None:
        with self._state_lock:
            self._iosurface_shared_bytes = max(0, int(bytes_))

    def get_ane_memory_budget(self) -> int:
        """ANE memory budget ceiling. Defaults to 15% of static ceiling.

        settings.json ane_memory_budget_gb overrides. Returns 0 when the
        enforcer guard is disabled (no ANE budget enforced).
        """
        if not self._prefill_memory_guard:
            return 0
        if self._ane_memory_budget_bytes > 0:
            return self._ane_memory_budget_bytes
        try:
            static = self._get_static_ceiling()
        except Exception:  # noqa: BLE001
            static = 0
        return int(static * 0.15)

    def set_ane_memory_budget_gb(self, gb: float) -> None:
        with self._state_lock:
            self._ane_memory_budget_bytes = max(0, int(gb * 1024**3))

    def register_media_reservation(self, bytes_: int, key: str | None = None) -> str:
        # OP-901 (defect 1): raise the hard watermark to the full ceiling for
        # the duration of an admitted media job so the enforcer does not
        # hard-abort the job it just admitted (usage between 95% and 100% of
        # ceiling is expected for a job whose projected peak was approved).
        # #1452: returns the registry key — callers that run concurrent jobs
        # must pass that key to unregister_media_reservation so one job's
        # release does not drop the others'.
        b = max(0, int(bytes_))
        if key is None:
            key = uuid.uuid4().hex
        with self._state_lock:
            self._media_reservations[key] = b
        if b > 0:
            logger.info(
                "media reservation registered: key=%s bytes=%s total=%s "
                "(hard watermark raised to ceiling for admitted job)",
                key,
                _format_gb(b),
                _format_gb(self.get_media_reservation_bytes()),
            )
        return key

    def unregister_media_reservation(self, key: str | None = None) -> None:
        # key=None clears the whole registry (legacy single-job semantics).
        with self._state_lock:
            if key is None:
                released = sum(self._media_reservations.values())
                self._media_reservations.clear()
            else:
                released = self._media_reservations.pop(key, 0)
        if released > 0:
            logger.info(
                "media reservation released: key=%s bytes=%s remaining=%s",
                key,
                _format_gb(released),
                _format_gb(self.get_media_reservation_bytes()),
            )

    def get_media_reservation_bytes(self) -> int:
        with self._state_lock:
            return sum(self._media_reservations.values())

    @staticmethod
    def _normalize_tier(tier: str) -> str:
        t = (tier or "").strip().lower()
        if t not in _STATIC_RESERVE_LARGE:
            return "balanced"
        return t

    @property
    def memory_guard_tier(self) -> str:
        return self._memory_guard_tier

    @memory_guard_tier.setter
    def memory_guard_tier(self, value: str) -> None:
        new_tier = self._normalize_tier(value)
        if new_tier == self._memory_guard_tier:
            return
        old = self._memory_guard_tier
        self._memory_guard_tier = new_tier
        if self._running:
            if self._prefill_memory_guard:
                self._refresh_effective_metal_cap_bytes()
            self._propagate_memory_limit()
        logger.info(f"Memory guard tier changed: {old} -> {new_tier}")

    @property
    def memory_guard_custom_ceiling_bytes(self) -> int:
        return self._memory_guard_custom_ceiling_bytes

    @memory_guard_custom_ceiling_bytes.setter
    def memory_guard_custom_ceiling_bytes(self, value: int) -> None:
        new_value = max(0, int(value))
        if new_value == self._memory_guard_custom_ceiling_bytes:
            return
        old = self._memory_guard_custom_ceiling_bytes
        self._memory_guard_custom_ceiling_bytes = new_value
        if self._running:
            if self._prefill_memory_guard:
                self._refresh_effective_metal_cap_bytes()
            self._propagate_memory_limit()
        logger.info(
            "Memory guard custom ceiling changed: %s -> %s",
            _format_gb(old),
            _format_gb(new_value),
        )

    @property
    def soft_threshold(self) -> float:
        return self._soft_threshold

    @property
    def hard_threshold(self) -> float:
        return self._hard_threshold

    @property
    def prefill_safe_zone_ratio(self) -> float:
        return self._prefill_safe_zone_ratio

    @property
    def prefill_min_chunk_tokens(self) -> int:
        return self._prefill_min_chunk_tokens

    @property
    def is_running(self) -> bool:
        """Whether the enforcement loop is active."""
        return self._running

    def _get_wired_limit_target(self, static_ceiling: int) -> int:
        """Metal wired limit target = enforcer ceiling + buffer, capped at 80% RAM.

        The wired limit is the hard Metal allocation cap. Setting it above
        the enforcer ceiling creates a buffer zone: if a spike jumps past
        the enforcer's hard watermark between polls (1s), Metal won't panic
        until ceiling + buffer, giving the enforcer time to react. Capped at
        80% of physical RAM so the OS always has headroom and jetsam is not
        triggered.
        """
        from .settings import get_system_memory

        system_bytes = get_system_memory()
        physical_cap = int(system_bytes * _PHYSICAL_RAM_WIRED_CAP_FRACTION)
        # OP-901 follow-up: for the custom tier the operator's explicit ceiling
        # drives the wired cap (not the static heuristic), + buffer headroom,
        # capped at physical RAM. The 0.80 default cap (102.4GB on 128GB) must
        # not silently override a higher custom setting (a 112GB ceiling was
        # clamped to 102.4GB). Using ceiling+buffer (rather than
        # static+buffer) keeps a tight backstop for LOW ceilings too.
        # _apply_metal_wired_limit further clamps against the kernel
        # iogpu.wired_limit_mb sysctl cap, which is the real safety backstop.
        # getattr with safe defaults: this method is also called on __new__-only
        # instances (unit tests), where __init__ never ran and the attrs unset.
        _tier = getattr(self, "_memory_guard_tier", None)
        _ceiling = getattr(self, "_memory_guard_custom_ceiling_bytes", 0)
        if _tier == "custom" and _ceiling > 0:
            target = min(_ceiling + _WIRED_LIMIT_BUFFER_BYTES, system_bytes)
        else:
            target = min(static_ceiling + _WIRED_LIMIT_BUFFER_BYTES, physical_cap)
        # Never sit exactly on the kernel iogpu.wired_limit_mb cap: at the cap
        # a Metal allocation that spikes past it no longer fails fast — the
        # allocator stalls the calling thread indefinitely (observed as a
        # frozen LLM worker with a stale heartbeat, not an exception). Leave
        # a fail-fast margin below the kernel cap so an over-limit spike
        # raises an MLX allocation error the scheduler can catch and the
        # enforcer (1s poll) can react to.
        kernel_cap = get_iogpu_wired_limit_bytes()
        if kernel_cap > _WIRED_LIMIT_KERNEL_HEADROOM_BYTES:
            target = min(target, kernel_cap - _WIRED_LIMIT_KERNEL_HEADROOM_BYTES)
        return target

    def _apply_mlx_cache_limit(self) -> None:
        """Set MLX compile cache / buffer pool hard top.

        O3.1: dynamic limit = clamp(working_set × fraction, floor, cap).
        Without this, mx.get_cache_memory() grows monotonically — only
        released by explicit mx.clear_cache().

        The cap scales with physical RAM so large Macs get a reuse pool big
        enough to hold a 27B-class working set across idle gaps (a hardcoded
        8GB forced re-allocation stalls after the OS reclaimed wired pages).
        Env FUSION_MLX_CACHE_LIMIT_MAX_GB overrides the computed cap.
        """
        working_set = _get_max_metal_working_set_bytes()
        if working_set > 0:
            raw = int(working_set * _MLX_CACHE_LIMIT_FRACTION)
            env_max_gb = os.environ.get("FUSION_MLX_CACHE_LIMIT_MAX_GB", "")
            if env_max_gb:
                cap = int(float(env_max_gb) * 1024**3)
            else:
                from .settings import get_system_memory

                cap = int(get_system_memory() * _MLX_CACHE_LIMIT_MAX_FRACTION)
            limit = max(
                _MLX_CACHE_LIMIT_FLOOR_BYTES,
                min(raw, cap),
            )
        else:
            limit = _MLX_CACHE_LIMIT_FLOOR_BYTES
        try:
            mx.metal.set_cache_limit(limit)
            logger.info(
                "MLX metal cache limit set to %s (working_set=%s fraction=%s)",
                _format_gb(limit),
                _format_gb(working_set) if working_set else "n/a",
                _MLX_CACHE_LIMIT_FRACTION,
            )
        except Exception as exc:
            logger.warning("mx.metal.set_cache_limit failed: %s", exc)

    def start(self) -> None:
        """Start the background enforcement loop.

        Also mirrors the static ceiling into MLX's wired-memory limit when
        the user explicitly raised iogpu.wired_limit_mb. When the kernel
        sysctl is unset, the scheduler still clamps against Apple's default
        Metal cap, but fusion-mlx leaves MLX allocator state untouched.
        """
        if self._running:
            return
        if self._prefill_memory_guard:
            self._refresh_effective_metal_cap_bytes()
        self._running = True
        self._propagate_memory_limit()
        ceiling = self._get_hard_limit_bytes()

        if self._prefill_memory_guard:
            static_ceiling = self._get_static_ceiling()
            wired_target = self._get_wired_limit_target(static_ceiling)
            applied, previous = _apply_metal_wired_limit(wired_target)
            self._metal_wired_limit_request = wired_target
            if applied > 0:
                logger.info(
                    "Metal wired limit raised: %s -> %s "
                    "(target=%s, enforcer_ceiling=%s, iogpu sysctl cap=%s)",
                    _format_gb(previous or 0),
                    _format_gb(applied),
                    _format_gb(wired_target),
                    _format_gb(static_ceiling),
                    _format_gb(get_iogpu_wired_limit_bytes()),
                )

        self._task = asyncio.create_task(self._enforcement_loop())

        self._start_memory_sentinel()

        self._apply_mlx_cache_limit()

        logger.info(
            f"Process memory enforcer started "
            f"(tier={self._memory_guard_tier}, "
            f"ceiling={_format_gb(ceiling)}, "
            f"interval={self._active_poll_interval}s)"
        )
        # #1722 ask 3: when the operator configured a custom ceiling, say
        # loudly how the effective hard limit was composed — the raw number
        # can legitimately differ (min with static/metal cap, floor lift
        # from loaded model + 10GB) and guessing it from scattered lines
        # wasted an operator debugging session.
        if self._memory_guard_tier == "custom":
            _b = self._get_ceiling_breakdown()
            logger.info(
                "Custom ceiling composition: configured=%s, static=%s, "
                "dynamic(custom)=%s, metal_cap=%s, floor(loaded+10GB)=%s, "
                "hard_limit=%s",
                _format_gb(self._memory_guard_custom_ceiling_bytes),
                _format_gb(_b["static"]),
                _format_gb(_b["dynamic"]),
                _format_gb(_b["metal_cap"]),
                _format_gb(
                    min(
                        _b["metal_cap"] or _b["static"],
                        self.get_loaded_model_bytes() + 10 * 1024**3,
                    )
                ),
                _format_gb(_b["hard_limit"]),
            )

    def _start_memory_sentinel(self) -> None:
        """Start the C++ dispatch_source pressure sentinel (PR-B).

        Additive: the sentinel callback wakes this loop on a kernel pressure
        event so the next poll runs immediately instead of waiting up to the
        idle interval. The polling path stays authoritative for the actual
        soft/hard level decision. No-op when FUSION_SHIM_ENABLED != 1 or the
        native _ext is absent.
        """
        if self._sentinel_started:
            return
        if os.environ.get("FUSION_SHIM_ENABLED", "0") != "1":
            return
        try:
            from ..shim import fast as shim_fast

            if not shim_fast.is_native_available():
                return
            ok = shim_fast.start_memory_sentinel(self._on_sentinel_pressure)
            if ok:
                self._sentinel_started = True
                logger.info(
                    "memory_sentinel: C++ dispatch_source started (reactive "
                    "wake-on-pressure; polling stays authoritative)"
                )
            else:
                logger.debug(
                    "memory_sentinel: native start returned False; polling stays authoritative"
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "memory_sentinel: start failed: %s; polling stays authoritative", exc
            )

    def _stop_memory_sentinel(self) -> None:
        """Stop the C++ pressure sentinel if it was started."""
        if not self._sentinel_started:
            return
        try:
            from ..shim import fast as shim_fast

            shim_fast.stop_memory_sentinel()
        except Exception as exc:  # noqa: BLE001
            logger.debug("memory_sentinel: stop failed: %s", exc)
        self._sentinel_started = False

    def _on_sentinel_pressure(self, level: int, name: str) -> None:
        """Sentinel callback — fires on the dispatch queue thread.

        ``level``: 0=normal, 1=warning, 2=critical. We only wake the polling
        loop; the actual pressure level is recomputed from real usage in
        _check_and_enforce. ``wake(active=True)`` is thread-safe (uses
        loop.call_soon_threadsafe).
        """
        logger.info(
            "memory_sentinel: kernel pressure event level=%s name=%s; waking enforcer",
            level,
            name,
        )
        self.wake(active=True)

    def wake(self, *, active: bool = False) -> None:
        """Wake the polling loop before its current sleep timeout expires.

        ``active=True`` keeps the loop on the fast interval briefly.
        """
        if active:
            self._activity_hint_until = max(
                self._activity_hint_until,
                time.monotonic() + max(2.0, self._active_poll_interval * 2),
            )

        event = self._wake_event
        loop = self._loop
        if event is None or loop is None or loop.is_closed():
            return

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            event.set()
        else:
            loop.call_soon_threadsafe(event.set)

    def _get_static_ceiling(self) -> int:
        """Total RAM minus tier-scaled static reserve, capped by ceiling fraction.

        On large systems (>= 64GB) the simple total_ram - reserve formula
        yields a ceiling too close to physical RAM (e.g. 122GB on 128GB
        balanced), leaving no room for OS, prefill spikes, or MLX cache. The
        fraction cap (_LARGE_SYSTEM_CEILING_FRACTION) brings it down to a
        safe level (e.g. 76.8GB on 128GB balanced).
        """
        from .settings import get_system_memory

        system_bytes = get_system_memory()
        if self._memory_guard_tier == "custom":
            base = max(0, system_bytes - _STATIC_RESERVE_LARGE["custom"])
        elif system_bytes < _SMALL_SYSTEM_THRESHOLD:
            reserve = _SMALL_SYSTEM_RESERVE
            base = max(0, system_bytes - reserve)
        else:
            reserve = _STATIC_RESERVE_LARGE[self._memory_guard_tier]
            base = max(0, system_bytes - reserve)

        if system_bytes >= _LARGE_SYSTEM_THRESHOLD:
            fraction = _LARGE_SYSTEM_CEILING_FRACTION.get(self._memory_guard_tier, 0.60)
            fraction_cap = int(system_bytes * fraction)
            # OP-901 follow-up: an explicit custom ceiling is the operator's
            # deliberate choice — do NOT clamp it below the tier fraction cap
            # (128GB Mac × 0.80 = 102.4GB silently overrode a 112GB setting).
            # Static is only a heuristic fallback for tiers without an
            # explicit value; custom tier keeps max(base, fraction_cap).
            if self._memory_guard_tier == "custom":
                return max(base, fraction_cap)
            return min(base, fraction_cap)
        return base

    def _get_dynamic_ceiling(self) -> int:
        """Tier-aware reclaimable-memory ceiling.

        custom:
            Returns the user-supplied ceiling verbatim (clamped >= 0).
            min() with static / metal_cap still applies in
            `_get_hard_limit_bytes` so out-of-range input is panic safe.

        safe / balanced / aggressive:
            fusion_phys + free + inactive + active * ratio

        VM stats failure: falls back to psutil_compat.virtual_memory().available.
        If all telemetry is unavailable, fall back to the static ceiling.
        """
        if self._memory_guard_tier == "custom":
            return max(0, self._memory_guard_custom_ceiling_bytes)

        fusion_usage = get_phys_footprint()
        stats = get_macos_vm_stats()
        if stats is None:
            try:
                available = int(psutil_compat.virtual_memory().available)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Memory guard could not read available memory; "
                    "using static ceiling fallback: %s",
                    exc,
                )
                return self._get_static_ceiling()
            return max(0, fusion_usage + available)
        ratio = _ACTIVE_RECLAIM_RATIO[self._memory_guard_tier]
        reclaimable = stats["free"] + stats["inactive"] + int(stats["active"] * ratio)
        raw = max(0, fusion_usage + reclaimable)
        return min(raw, self._get_static_ceiling())

    def _get_hard_limit_bytes(self) -> int:
        """Final hard ceiling = min(static, dynamic, metal_cap)."""
        return self._get_ceiling_breakdown()["hard_limit"]

    def _get_ceiling_breakdown(self) -> dict[str, int]:
        """Compute the hard limit AND the three component ceilings.

        Returns a dict with keys ``static``, ``dynamic``, ``metal_cap``,
        ``hard_limit``.
        """
        if not self._prefill_memory_guard:
            return {"static": 0, "dynamic": 0, "metal_cap": 0, "hard_limit": 0}
        static_ceiling = self._get_static_ceiling()
        if self._memory_guard_tier == "custom":
            dynamic_ceiling = max(0, self._memory_guard_custom_ceiling_bytes)
        else:
            dynamic_ceiling = self._get_dynamic_ceiling()
        metal_cap = self._get_effective_metal_cap_bytes()
        candidates = [static_ceiling, dynamic_ceiling]
        if metal_cap > 0:
            candidates.append(metal_cap)
        hard = min(candidates)
        # Safety floor: never drop below loaded model size + 10 GB.
        floor = self.get_loaded_model_bytes() + 10 * 1024**3
        # E-8 (#811): the floor can lift the hard ceiling PAST the Metal cap
        # (30GB loaded + 10GB floor = 40GB > 36GB Metal cap), so the
        # soft/hard watermarks never trigger while MLX is already at its
        # limit → enforcer does nothing and the process OOMs. Cap the floor
        # at the Metal cap so it never exceeds the physical ceiling.
        # P1-12 (#0909 audit): when metal_cap == 0 (unknown), constrain the
        # floor to static_ceiling instead of leaving it unconstrained —
        # otherwise a large loaded model lifts the hard limit past the
        # actual safe ceiling, the enforcer sees phantom headroom and never
        # reclaims, and macOS jetsam SIGKILLs the process.
        if metal_cap > 0:
            floor = min(floor, metal_cap)
        else:
            floor = min(floor, static_ceiling)
        hard = max(hard, floor)
        return {
            "static": static_ceiling,
            "dynamic": dynamic_ceiling,
            "metal_cap": metal_cap,
            "hard_limit": hard,
        }

    def get_final_ceiling(self) -> int:
        """Public accessor used by engine_pool pre-load admission."""
        return self._get_hard_limit_bytes()

    def _get_abort_limit_bytes(self) -> int:
        """Stable physical cap used to ABORT an in-flight prefill.

        Deliberately excludes the tier-derived dynamic ceiling (heuristics
        must not tighten the abort line). The custom tier is the exception:
        its ceiling is the operator's explicit number, and the wired limit
        is already armed from it (OP-901 follow-up) — the abort path must
        honor it too, or a configured custom ceiling silently fails to
        constrain prefill aborts (#1722 ask 3).

        Returns 0 when the guard is disabled.
        """
        if not self._prefill_memory_guard:
            return 0
        static_ceiling = self._get_static_ceiling()
        metal_cap = self._get_effective_metal_cap_bytes()
        candidates = [static_ceiling]
        if (
            self._memory_guard_tier == "custom"
            and self._memory_guard_custom_ceiling_bytes > 0
        ):
            candidates.append(self._memory_guard_custom_ceiling_bytes)
        if metal_cap > 0:
            candidates.append(metal_cap)
        return min(candidates)

    def _get_prefill_abort_margin(self) -> float:
        """Tier-specific prediction margin for pre-chunk safety checks."""
        return _PREFILL_ABORT_MARGIN[self._memory_guard_tier]

    def _soft_bytes(self) -> int:
        """Soft watermark: ceiling * soft_threshold."""
        ceiling = self._get_hard_limit_bytes()
        if ceiling <= 0:
            return 0
        return int(ceiling * self._soft_threshold)

    def _hard_bytes(self) -> int:
        """Hard watermark: ceiling * hard_threshold."""
        ceiling = self._get_hard_limit_bytes()
        if ceiling <= 0:
            return 0
        return int(ceiling * self._hard_threshold)

    def _current_usage_bytes(self) -> int:
        """Process memory usage as seen by macOS jetsam.

        Defined as ``max(mlx_active, phys_footprint) + ane_resident -
        iosurface_shared`` (audit M15):

        - ``phys_footprint`` is the kernel's jetsam accounting for this task;
          it already covers the MLX/Metal allocations that are resident, so
          the MLX sample can only ADD to it (a live Metal buffer the kernel
          has not faulted in yet), never replace it — hence ``max``, not sum.
        - ``ane_resident`` is per-engine ANE bookkeeping that jetsam does not
          attribute to this process, so it is additive.
        - ``iosurface_shared`` is the GPU/ANE shared bridge that both sides
          report; subtracting it is what keeps one physical page from being
          charged twice.

        The result is clamped at 0 so a mismatched IOSurface registration can
        never produce a negative reading (which would silently disable every
        threshold comparison).

        During active requests this must not call MLX/Metal APIs from the
        background enforcer thread. The scheduler records the last
        mx.get_active_memory() sample on the MLX executor thread; the
        enforcer combines that cached value with the kernel phys_footprint.
        """
        phys = get_phys_footprint()
        if self._has_active_requests():
            mlx_active = self._cached_executor_active_memory_bytes()
        else:
            mlx_active = mx.get_active_memory()
        base = max(mlx_active, phys)
        ane = self.get_ane_resident_bytes()
        shared = self.get_iosurface_shared_bytes()
        total = base + ane - shared
        if total < 0:
            logger.warning(
                "Memory usage formula went negative (phys=%d mlx=%d ane=%d "
                "iosurface_shared=%d) — clamping to 0; check the IOSurface "
                "registration path",
                phys,
                mlx_active,
                ane,
                shared,
            )
            total = 0
        elif shared > base // 10:
            logger.debug(
                "Memory usage: base=%d ane=%d shared=%d total=%d "
                "(IOSurface correction >10%% of base)",
                base,
                ane,
                shared,
                total,
            )
        return total

    def _is_emergency_pressure(self, current: int, ceiling: int) -> bool:
        """Return True only for pressure beyond the configured ceiling.

        Updates the sustained over-ceiling poll counter as a side effect, so
        call exactly once per _check_and_enforce cycle (the initial check).
        Re-checks within the same cycle must use _evaluate_emergency_pressure,
        which reads the counter as-is - calling this twice double-increments
        the counter and trips the sustained-pressure threshold too early.
        (code-review #73)
        """
        if ceiling <= 0 or current < ceiling:
            self._over_ceiling_polls = 0
            return False

        self._over_ceiling_polls += 1
        return self._evaluate_emergency_pressure(current, ceiling)

    def _evaluate_emergency_pressure(self, current: int, ceiling: int) -> bool:
        """Side-effect-free emergency check. Reads _over_ceiling_polls as-is.

        Use for re-checks within the same _check_and_enforce cycle (e.g. after
        a hot-cache shrink) so the sustained-pressure counter is not inflated.
        """
        if ceiling <= 0 or current < ceiling:
            return False
        if current >= ceiling + _EMERGENCY_OVER_CEILING_MARGIN_BYTES:
            return True
        return self._over_ceiling_polls >= _EMERGENCY_OVER_CEILING_POLLS

    def _refresh_effective_metal_cap_bytes(self) -> int:
        """Refresh the cached Metal cap outside the poll hot path."""
        self._effective_metal_cap_bytes = get_effective_metal_cap_bytes()
        return self._effective_metal_cap_bytes

    def _get_effective_metal_cap_bytes(self) -> int:
        """Return the cached Metal cap, populating it on first use."""
        if self._effective_metal_cap_bytes is None:
            return self._refresh_effective_metal_cap_bytes()
        return self._effective_metal_cap_bytes

    def _has_active_requests(self) -> bool:
        """Best-effort active-request detection without touching MLX."""
        for entry in self._engine_pool._entries.values():
            engine = getattr(entry, "engine", None)
            if engine is None:
                continue
            has_active_requests = getattr(engine, "has_active_requests", None)
            if not callable(has_active_requests):
                continue
            try:
                if has_active_requests() is True:
                    return True
            except Exception:
                return True
        return False

    def _cached_executor_active_memory_bytes(self) -> int:
        """Max MLX active-memory sample recorded by scheduler executor threads."""
        cached = 0
        for entry in self._engine_pool._entries.values():
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                continue
            getter = getattr(scheduler, "get_cached_mlx_active_memory_bytes", None)
            try:
                value = (
                    getter()
                    if callable(getter)
                    else getattr(scheduler, "_last_mlx_active_memory_bytes", 0)
                )
            except Exception:
                continue
            if isinstance(value, (int, float)):
                cached = max(cached, int(value))
        return cached

    @staticmethod
    def _nonnegative_bytes(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return max(0, int(value))

    @classmethod
    def _nonnegative_byte_attr(cls, obj: Any, name: str) -> int | None:
        try:
            value = getattr(obj, name)
        except Exception:
            return None
        return cls._nonnegative_bytes(value)

    def _hot_cache_budget(self) -> Any | None:
        config = getattr(self._engine_pool, "_scheduler_config", None)
        if config is None:
            return None
        budget = getattr(config, "hot_cache_budget", None)
        if budget is None:
            return None
        max_bytes = self._nonnegative_byte_attr(budget, "max_bytes")
        total_bytes = self._nonnegative_byte_attr(budget, "total_bytes")
        if max_bytes is None or max_bytes <= 0 or total_bytes is None:
            return None
        return budget

    def _hot_cache_max_bytes(self) -> int:
        budget = self._hot_cache_budget()
        if budget is not None:
            return self._nonnegative_byte_attr(budget, "max_bytes") or 0
        config = getattr(self._engine_pool, "_scheduler_config", None)
        if config is None:
            return 0
        return self._nonnegative_byte_attr(config, "hot_cache_max_size") or 0

    @staticmethod
    def _manager_hot_cache_bytes(manager: Any) -> int:
        try:
            stats = manager.get_stats()
            size = ProcessMemoryEnforcer._nonnegative_byte_attr(
                stats, "hot_cache_size_bytes"
            )
            if size is not None:
                return size
        except Exception:
            pass
        return (
            ProcessMemoryEnforcer._nonnegative_byte_attr(
                manager, "_hot_cache_total_bytes"
            )
            or 0
        )

    def _hot_cache_used_bytes(self) -> int:
        budget = self._hot_cache_budget()
        if budget is not None:
            return self._nonnegative_byte_attr(budget, "total_bytes") or 0

        total = 0
        seen_managers: set[int] = set()
        for entry in self._engine_pool._entries.values():
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                continue
            manager = getattr(scheduler, "paged_ssd_cache_manager", None)
            if manager is None or id(manager) in seen_managers:
                continue
            seen_managers.add(id(manager))
            total += self._manager_hot_cache_bytes(manager)
        return total

    def _hot_cache_reserved_bytes(self) -> int:
        max_bytes = self._hot_cache_max_bytes()
        if max_bytes <= 0:
            return 0
        used = self._hot_cache_used_bytes()
        return min(max_bytes, used + _HOT_CACHE_RESERVATION_SLACK_BYTES)

    def _scheduler_limit_bytes(
        self, process_limit: int, *, reserved: int | None = None
    ) -> int:
        if process_limit <= 0:
            return 0
        if reserved is None:
            reserved = self._hot_cache_reserved_bytes()
        if reserved <= 0:
            return process_limit
        return max(1, process_limit - reserved)

    def _active_hot_cache_block_hashes(self) -> set[bytes]:
        hashes: set[bytes] = set()
        for entry in self._engine_pool._entries.values():
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                continue
            getter = getattr(scheduler, "get_active_hot_cache_block_hashes", None)
            if not callable(getter):
                continue
            try:
                hashes.update(bytes(h) for h in getter())
            except Exception:
                logger.debug("Failed to read active hot-cache block hashes")
        return hashes

    def _shrink_hot_cache_for_pressure(self, current: int, target: int) -> int:
        """Try to shrink hot cache enough to move process usage toward target."""
        hot_used = self._hot_cache_used_bytes()
        if hot_used <= 0 or current <= target:
            return 0

        target_hot_bytes = max(0, hot_used - (current - target))
        protected_hashes = self._active_hot_cache_block_hashes()
        budget = self._hot_cache_budget()
        if budget is not None:
            shrink = getattr(budget, "shrink_to", None)
            if callable(shrink):
                freed = int(
                    shrink(target_hot_bytes, protected_hashes=protected_hashes) or 0
                )
                if freed > 0:
                    logger.warning(
                        "Shrank shared hot cache under memory pressure: "
                        "freed=%s target_hot=%s protected=%d",
                        _format_gb(freed),
                        _format_gb(target_hot_bytes),
                        len(protected_hashes),
                    )
                return freed

        freed_total = 0
        remaining_to_free = current - target
        seen_managers: set[int] = set()
        for entry in self._engine_pool._entries.values():
            if remaining_to_free <= 0:
                break
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                continue
            manager = getattr(scheduler, "paged_ssd_cache_manager", None)
            if manager is None or id(manager) in seen_managers:
                continue
            seen_managers.add(id(manager))
            manager_used = self._manager_hot_cache_bytes(manager)
            if manager_used <= 0:
                continue
            target_manager_bytes = max(0, manager_used - remaining_to_free)
            shrink = getattr(manager, "shrink_hot_cache_to", None)
            if not callable(shrink):
                continue
            freed = int(
                shrink(target_manager_bytes, protected_hashes=protected_hashes) or 0
            )
            freed_total += freed
            remaining_to_free = max(0, remaining_to_free - freed)

        if freed_total > 0:
            logger.warning(
                "Shrank hot cache under memory pressure: freed=%s protected=%d",
                _format_gb(freed_total),
                len(protected_hashes),
            )
        return freed_total

    def get_pressure_level(self) -> str:
        """Return cached pressure level: 'ok', 'soft', or 'hard'."""
        with self._state_lock:
            return self._pressure_level if self._running else "ok"

    @property
    def prefill_memory_guard(self) -> bool:
        """Whether prefill memory guard is enabled."""
        return self._prefill_memory_guard

    @prefill_memory_guard.setter
    def prefill_memory_guard(self, value: bool) -> None:
        self._prefill_memory_guard = value
        if self._running:
            self._propagate_memory_limit()
        logger.info(f"Prefill memory guard: {'enabled' if value else 'disabled'}")

    @staticmethod
    def _resolve_scheduler(entry: Any) -> Any | None:
        """Resolve the watermark target from an EnginePool entry.

        Standard engines wrap scheduler as entry.engine._engine.engine.scheduler.
        DFlash's primary speculative path exposes _prefill_guard instead.
        """
        if entry is None:
            return None
        eng = getattr(entry, "engine", None)
        if eng is None:
            return None
        sched = getattr(eng, "scheduler", None)
        if sched is not None:
            return sched
        inner = getattr(eng, "_engine", None)
        if inner is not None:
            inner_engine = getattr(inner, "engine", None)
            if inner_engine is not None:
                sched = getattr(inner_engine, "scheduler", None)
                if sched is not None:
                    return sched
        return getattr(eng, "_prefill_guard", None)

    def _propagate_memory_limit(self) -> None:
        """Propagate ceiling-derived watermarks to all schedulers.

        P3 (#811): this runs on the asyncio event-loop thread and writes
        scheduler watermark attributes that ``step()`` reads on the MLX
        executor thread — a cross-thread write with no lock. The fields are
        independent scalar thresholds (soft/hard/abort/margin), each a
        single GIL-atomic int/float/bool assignment, and the scheduler
        treats them as separate sample-then-act guards (it snapshots each
        into a local before comparing). A transient partial update — e.g.
        a new soft limit visible before the matching hard limit — is
        harmless: the next propagation and the next step() both converge,
        and memory guards are approximate by design (current footprint is
        itself a noisy sample). No lock is added: serializing every
        step() memory check against the enforcer would cost throughput for
        no correctness gain. If these ever become a co-dependent snapshot
        (must be read atomically together), switch to swapping a single
        immutable dataclass reference instead of per-field writes.
        """
        breakdown = self._get_ceiling_breakdown()
        ceiling = breakdown["hard_limit"]
        abort_limit = self._get_abort_limit_bytes()
        hot_cache_reserved = (
            self._hot_cache_reserved_bytes() if ceiling > 0 or abort_limit > 0 else 0
        )
        scheduler_ceiling = self._scheduler_limit_bytes(
            ceiling, reserved=hot_cache_reserved
        )
        soft_limit = (
            int(scheduler_ceiling * self._soft_threshold)
            if scheduler_ceiling > 0
            else 0
        )
        scheduler_abort_limit = self._scheduler_limit_bytes(
            abort_limit, reserved=hot_cache_reserved
        )
        admission_paused = self._pressure_level != "ok"
        for entry in self._engine_pool._entries.values():
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                engine = getattr(entry, "engine", None)
                if engine is None:
                    continue
                if getattr(engine, "_loaded", True) is False:
                    continue
                if (
                    type(engine).__name__ == "DFlashEngine"
                    and getattr(engine, "_fallback_engine", None) is None
                ):
                    continue
                if getattr(engine, "is_diffusion_model", False):
                    continue
                if getattr(engine, "_non_streaming_engine", False):
                    continue
                engine_type = type(engine).__name__
                if engine_type not in self._scheduler_resolve_warned:
                    self._scheduler_resolve_warned.add(engine_type)
                    logger.warning(
                        "ProcessMemoryEnforcer: could not resolve "
                        "scheduler for engine type %s — prefill memory "
                        "guard will not propagate to this engine.",
                        engine_type,
                    )
                continue
            scheduler._memory_limit_bytes = soft_limit
            scheduler._memory_hard_limit_bytes = scheduler_ceiling
            scheduler._memory_abort_limit_bytes = scheduler_abort_limit
            scheduler._prefill_abort_margin = self._get_prefill_abort_margin()
            scheduler._memory_static_ceiling_bytes = breakdown["static"]
            scheduler._memory_dynamic_ceiling_bytes = breakdown["dynamic"]
            scheduler._memory_metal_cap_bytes = breakdown["metal_cap"]
            scheduler._memory_hot_cache_reserved_bytes = hot_cache_reserved
            scheduler._memory_guard_tier = self._memory_guard_tier
            scheduler._prefill_memory_guard = self._prefill_memory_guard
            scheduler._admission_paused = admission_paused
            scheduler._prefill_safe_zone_ratio = self._prefill_safe_zone_ratio
            scheduler._prefill_min_chunk_tokens = self._prefill_min_chunk_tokens
            bg = getattr(scheduler, "batch_generator", None)
            if bg is not None and hasattr(bg, "_memory_limit_bytes"):
                bg._memory_limit_bytes = soft_limit
                bg._memory_hard_limit_bytes = scheduler_ceiling

    def _walk_store_cache_caps(self) -> None:
        """Walk each scheduler's store-cache gate one step per poll (#1383)."""
        for entry in self._engine_pool._entries.values():
            scheduler = self._resolve_scheduler(entry)
            if scheduler is None:
                continue
            adjust = getattr(scheduler, "adjust_store_cache_cap", None)
            if adjust is not None:
                adjust(self._pressure_level)

    async def _abort_loaded_requests_for_memory_emergency(self) -> int:
        """Abort active requests on loaded models without unloading them.

        R-11 (#811): never abort pinned-model requests. Pin is the operator's
        hard promise that a model's in-flight work survives memory pressure.
        The prior loop iterated every entry with no ``is_pinned`` guard, so an
        all-pinned resident set under emergency pressure had its pinned
        requests killed — the pin guarantee was violated exactly when it
        mattered most.
        """
        aborted_total = 0
        for entry in self._engine_pool._entries.values():
            engine = getattr(entry, "engine", None)
            if engine is None:
                continue
            if getattr(entry, "is_pinned", False):
                continue

            abort_all = getattr(engine, "abort_all_requests", None)
            if not callable(abort_all):
                continue

            try:
                result = abort_all()
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Emergency memory abort failed for '%s': %s",
                    getattr(entry, "model_id", "<unknown>"),
                    exc,
                )
                continue

            if isinstance(result, (int, float)):
                aborted_total += max(0, int(result))
        return aborted_total

    def _find_lru_busy_non_pinned_victim_locked(self) -> str | None:
        """Find a non-pinned loaded model that is busy but abortable."""
        candidates: list[tuple[float, str]] = []
        for mid, entry in self._engine_pool._entries.items():
            if (
                getattr(entry, "engine", None) is None
                or getattr(entry, "is_pinned", False)
                or getattr(entry, "is_loading", False)
            ):
                continue

            busy = getattr(entry, "in_use", 0) > 0
            if not busy:
                engine = getattr(entry, "engine", None)
                has_active = getattr(engine, "has_active_requests", None)
                if callable(has_active):
                    try:
                        busy = has_active() is True
                    except Exception:  # noqa: BLE001
                        busy = True
            if busy:
                candidates.append((getattr(entry, "last_access", 0.0), mid))

        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def _request_training_abort(self) -> bool:
        """#1480 item 2b: request a cooperative abort of every active
        in-process training job. Returns True when at least one job was
        signalled (so the caller logs CRITICAL + arms the once-per-episode
        flag). Silent no-op when none are registered or the knob is off."""
        try:
            from ..training.abort import abort_all_active, abort_enabled, active_jobs
        except Exception:  # noqa: BLE001
            logger.debug("training abort module unavailable", exc_info=True)
            return False
        if not abort_enabled():
            return False
        jobs = active_jobs()
        if not jobs:
            return False
        requested = abort_all_active(
            "memory enforcer (#1480): sustained memory pressure with no "
            "evictable inference model — training job aborted between "
            "iterations to protect the host"
        )
        if requested > 0:
            logger.critical(
                "Memory enforcer (#1480 item 2b): sustained soft pressure "
                "with no idle AND no busy non-pinned victim — requested "
                "cooperative abort of %d active training job(s) %s. Job(s) "
                "fail at the next iteration boundary; host protection takes "
                "priority over the run.",
                requested,
                [jid for jid, _svc in jobs],
            )
        return requested > 0

    async def stop(self) -> None:
        """Stop the background enforcement loop."""
        self._running = False
        self._stop_memory_sentinel()
        if self._wake_event is not None:
            self._wake_event.set()
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._wake_event = None
        self._loop = None
        logger.info("Process memory enforcer stopped")

    async def _enforcement_loop(self) -> None:
        """Main polling loop."""
        self._loop = asyncio.get_running_loop()
        self._wake_event = asyncio.Event()
        while self._running:
            if self._wake_event is not None:
                self._wake_event.clear()
            try:
                await self._check_and_enforce()
                await self._check_ttl()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Process memory enforcer error: {e}")
            interval = self._select_poll_interval()
            self._current_poll_interval = interval
            if self._wake_event is None:
                await asyncio.sleep(interval)
                continue
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake_event.wait(), timeout=interval)

    def _select_poll_interval(self) -> float:
        """Choose the next polling interval from current engine activity."""
        if self._pressure_level != "ok":
            return self._active_poll_interval

        if time.monotonic() < self._activity_hint_until:
            return self._active_poll_interval

        has_loaded = False
        for entry in self._engine_pool._entries.values():
            if getattr(entry, "is_loading", False):
                return self._active_poll_interval

            engine = getattr(entry, "engine", None)
            if engine is None:
                continue

            has_loaded = True
            has_active_requests = getattr(engine, "has_active_requests", None)
            if not callable(has_active_requests):
                return self._active_poll_interval
            try:
                if has_active_requests():
                    return self._active_poll_interval
            except Exception:
                return self._active_poll_interval

        if has_loaded:
            return self._loaded_idle_poll_interval
        return self._unloaded_idle_poll_interval

    def get_global_idle_timeout_seconds(self) -> int | None:
        # OPS-P4-6 (#0907 audit): hot-reloaded value takes precedence so flat
        # mode (no rich .idle_timeout) can still honor a reloaded timeout.
        if self._reloaded_idle_timeout_seconds is not None:
            return self._reloaded_idle_timeout_seconds
        if self._global_settings is None:
            return None
        return getattr(self._global_settings.idle_timeout, "idle_timeout_seconds", None)

    def set_reloaded_idle_timeout(self, seconds: int | None) -> None:
        # OPS-P4-6 (#0907 audit): hot-reload entry point.
        self._reloaded_idle_timeout_seconds = seconds
        logger.info(
            "idle_timeout_seconds reloaded to %s", seconds if seconds else "(disabled)"
        )

    async def _check_ttl(self) -> None:
        """Check and unload models that exceeded their TTL."""
        if self._settings_manager is None:
            return
        await self._engine_pool.check_ttl_expirations(
            self._settings_manager,
            global_idle_timeout_seconds=self.get_global_idle_timeout_seconds(),
        )
        try:
            swapped = await self._engine_pool.swap_idle_tdm_models()
            if swapped > 0:
                logger.info("TDM TTL swap: %d P1 model(s) moved to cold", swapped)
        except Exception:
            logger.debug("TDM swap sweep failed", exc_info=True)

    def _host_min_free_bytes(self) -> int:
        # #1711: resolve the host memory reserve in bytes. 0 disables the
        # host-pressure floor.
        env = os.environ.get("FUSION_MLX_HOST_MIN_FREE_GB")
        if env is None:
            gb = _HOST_MIN_FREE_DEFAULT_GB
        else:
            try:
                gb = float(env)
            except ValueError:
                if not getattr(self, "_host_min_free_env_warned", False):
                    self._host_min_free_env_warned = True
                    logger.warning(
                        "invalid FUSION_MLX_HOST_MIN_FREE_GB=%r, " "using default %.1f",
                        env,
                        _HOST_MIN_FREE_DEFAULT_GB,
                    )
                gb = _HOST_MIN_FREE_DEFAULT_GB
        if gb <= 0:
            return 0
        return int(gb * 1024**3)

    @staticmethod
    def _host_available_bytes() -> int:
        # Host available memory in bytes (free + inactive + purgeable, the
        # same gauge /v1/health reports as avail). 0 = telemetry unavailable.
        try:
            return int(psutil_compat.virtual_memory().available)
        except Exception:  # noqa: BLE001
            return 0

    def _host_pressure_floor_level(self) -> str | None:
        # #1711: "soft" when host available memory is under the reserve,
        # "hard" under half of it, None when the reserve is disabled,
        # telemetry is unavailable, or the host still has room.
        min_free = self._host_min_free_bytes()
        if min_free <= 0:
            return None
        available = self._host_available_bytes()
        if available <= 0:
            return None
        if available < min_free // 2:
            return "hard"
        if available < min_free:
            return "soft"
        return None

    def _classify_pressure_level(self, current: int, soft: int, hard: int) -> str:
        # Footprint classification + #1711 host-pressure floor. The floor
        # must be applied in every classification site (initial, lock-timeout
        # post, post-eviction post) or the tail recompute silently downgrades
        # the escalated level back to "ok" between polls.
        rank = {"ok": 0, "soft": 1, "hard": 2}
        if current < soft:
            level = "ok"
        elif current < hard:
            level = "soft"
        else:
            level = "hard"
        host_floor = self._host_pressure_floor_level()
        if host_floor is not None and rank[host_floor] > rank[level]:
            if getattr(self, "_host_floor_active", None) != host_floor:
                logger.warning(
                    "Host memory pressure floor: available below reserve, "
                    "raising pressure level %s -> %s (#1711)",
                    level,
                    host_floor,
                )
            self._host_floor_active = host_floor
            level = host_floor
        elif getattr(self, "_host_floor_active", None) is not None:
            self._host_floor_active = None
        return level

    async def _purge_allocator_cache_and_remeasure(self) -> int:
        # #1781: gc + MLX buffer-cache purge on the MLX executor, then
        # re-measure phys footprint. The dynamic cache limit (up to
        # working_set x 0.5) is reclaimable ONLY via mx.clear_cache(), so
        # this is the one lever that can pull a training-sampling spill
        # back under the ceiling without killing the engine. Returns the
        # post-purge usage; callers compare against the ceiling and reset
        # their unrecoverable counters on recovery.
        gc.collect()
        loop = asyncio.get_running_loop()
        from ..engine_core import get_mlx_executor

        await loop.run_in_executor(
            get_mlx_executor(),
            lambda: (mx.synchronize(), mx.clear_cache()),
        )
        return self._current_usage_bytes()

    def _maybe_escalate_unrecoverable(self, current: int, ceiling: int) -> None:
        # R-9 (#811): unrecoverable pressure — over the real ceiling with
        # nothing to evict/abort. After N consecutive such polls, flip draining
        # so /health/ready goes 503 and downstream stops sending new traffic,
        # rather than polling until macOS jetsam kills the process with no
        # drain.
        self._unrecoverable_polls += 1
        if (
            self._unrecoverable_polls >= _UNRECOVERABLE_POLL_THRESHOLD
            and not self._drain_flipped
        ):
            self._drain_flipped = True
            try:
                from ..config import get_config

                get_config().draining = True
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Could not set draining flag during unrecoverable memory "
                    "pressure: %s",
                    exc,
                )
            logger.critical(
                "UNRECOVERABLE memory pressure: current=%s over ceiling=%s "
                "for %d consecutive polls with no evictable/abortable "
                "models. Marked instance DRAINING so /health/ready returns "
                "503. Operator must free memory (unpin/kill co-tenants) or "
                "restart; macOS jetsam will otherwise kill this process.",
                _format_gb(current),
                _format_gb(ceiling),
                self._unrecoverable_polls,
            )
        # AS-3 (#0907 audit): draining is a signal, not a recovery mechanism.
        # If pressure stays unrecoverable well past the drain flip, force a
        # fatal exit so an external supervisor restarts cleanly — instead of
        # waiting for macOS jetsam to SIGKILL mid-request with no drain, no
        # client response, no failover. FUSION_UNRECOVERABLE_FATAL_POLLS=0
        # disables (single-machine dev).
        if (
            self._drain_flipped
            and _UNRECOVERABLE_FATAL_THRESHOLD > 0
            and self._unrecoverable_polls
            >= _UNRECOVERABLE_POLL_THRESHOLD + _UNRECOVERABLE_FATAL_THRESHOLD
        ):
            # #1205: never hard-exit while a training job is in flight until
            # the training-grace window has elapsed — the job is hours of GPU
            # work whose periodic checkpoint (steps_per_save cadence, written
            # by mlx_lm train()) is the only recoverable state; os._exit
            # destroys it. Defer fatal_exit for _TRAINING_GRACE_S (bounded —
            # a truly wedged trainer still exits), and register a pre-exit
            # hook that marks the job interrupted in the persisted store so
            # #1182's init_adapter_path resume can find it after restart.
            # #1949: the grace must also cover jobs registered in the
            # cooperative-abort registry (GRPO/RFT/...) — the fine-tune
            # service lookup alone left a GRPO rollout with no grace window,
            # so fatal-exit raced the cooperative abort flag and killed the
            # engine before the job could fail cleanly at a probe point.
            svc = _fine_tune_service_if_running()
            registry_jobs = _active_training_job_ids()
            if (svc is not None and svc.has_active_job()) or registry_jobs:
                if not getattr(self, "_training_grace_logged", False):
                    self._training_grace_logged = True
                    from ..utils.fatal import register_fatal_hook

                    if svc is not None and svc.has_active_job():
                        register_fatal_hook(svc.interrupt_active_job)
                    if registry_jobs:
                        register_fatal_hook(_interrupt_grpo_jobs)
                    logger.critical(
                        "UNRECOVERABLE memory pressure WITH training job "
                        "in flight: deferring fatal exit up to %ds so the "
                        "cooperative abort can land at the next in-step "
                        "probe / checkpoint (job will be marked interrupted "
                        "pre-exit; #1205/#1949)",
                        _TRAINING_GRACE_POLLS,
                    )
                if self._unrecoverable_polls < (
                    _UNRECOVERABLE_POLL_THRESHOLD
                    + _UNRECOVERABLE_FATAL_THRESHOLD
                    + _TRAINING_GRACE_POLLS
                ):
                    return
            from ..utils.fatal import fatal_exit

            fatal_exit(
                f"unrecoverable memory pressure: current={_format_gb(current)} "
                f"over ceiling={_format_gb(ceiling)} for "
                f"{self._unrecoverable_polls} consecutive polls after drain "
                f"flip; restarting so the supervisor recovers a clean state"
            )

    async def _check_and_enforce(self) -> None:
        """Check current memory and enforce 2-watermark policy.

        Pressure levels:
        - ok (current < soft): no action, ensure admission unpaused.
        - soft (soft <= current < hard): LRU non-pinned eviction + signal
          schedulers to pause new admissions.
        - hard (current >= hard): LRU evict, abort a sole non-pinned
          victim's in-flight requests, abort in-progress model loads, and
          request idle reclaim when no victim exists. Pinned active requests
          are only aborted under emergency pressure beyond the real ceiling.
        """
        self._propagate_memory_limit()

        ceiling = self._get_hard_limit_bytes()
        if ceiling <= 0:
            self._pressure_level = "ok"
            self._over_ceiling_polls = 0
            return

        current = self._current_usage_bytes()
        soft = int(ceiling * self._soft_threshold)
        hard = int(ceiling * self._hard_threshold)
        # OP-901 (defect 1): while a media job's admission reservation is
        # active, the hard watermark is raised to the full ceiling. The job's
        # projected peak was already approved <= ceiling by admit_media_job;
        # without this raise, usage in [95%, 100%] of ceiling trips hard
        # pressure and aborts the admitted job — the self-conflict that
        # wedged four-view FLUX (#901). Emergency (over-ceiling) still fires.
        if self.get_media_reservation_bytes() > 0:
            hard = ceiling
        prev_level = self._pressure_level
        emergency = self._is_emergency_pressure(current, ceiling)

        # #1711: host-pressure floor applied inside the classifier — raise
        # the pressure level when HOST available memory is under the reserve,
        # even though the process footprint is under its own ceiling; macOS
        # kills the largest process on global pressure, so shedding is
        # required here too.
        new_level = self._classify_pressure_level(current, soft, hard)

        if new_level != prev_level:
            self._pressure_level = new_level
            self._propagate_memory_limit()
            logger.info(
                f"Memory pressure level: {prev_level} -> {new_level} "
                f"(current={_format_gb(current)}, "
                f"soft={_format_gb(soft)}, hard={_format_gb(hard)}, "
                f"ceiling={_format_gb(ceiling)})"
            )
            if new_level != "hard":
                self._hard_busy_victim = None
                self._hard_busy_cycles = 0
                self._no_models_loaded_cycles = 0

        if new_level == "hard":
            freed_hot = await asyncio.to_thread(
                self._shrink_hot_cache_for_pressure,
                current,
                soft,
            )
            if freed_hot > 0:
                current = self._current_usage_bytes()
                emergency = self._evaluate_emergency_pressure(current, ceiling)
                if current < soft:
                    recovered_level = "ok"
                elif current < hard:
                    recovered_level = "soft"
                else:
                    recovered_level = "hard"
                if recovered_level != new_level:
                    logger.info(
                        "Memory pressure after hot-cache shrink: %s -> %s "
                        "(current=%s, freed_hot=%s)",
                        new_level,
                        recovered_level,
                        _format_gb(current),
                        _format_gb(freed_hot),
                    )
                    new_level = recovered_level
                    self._pressure_level = new_level
                    self._propagate_memory_limit()

        if new_level == "ok":
            self._unrecoverable_polls = 0
            self._no_models_loaded_cycles = 0
            self._soft_busy_cycles = 0
            self._train_abort_fired = False
            self._walk_store_cache_caps()
            return

        target = soft

        _lock_acquired = False
        try:
            _lock_acquired = await asyncio.wait_for(
                self._engine_pool._lock.acquire(), timeout=2.0
            )
        except TimeoutError:
            # E-46 (#811): the pool lock could not be acquired in 2s, so we
            # cannot hold it to mutate _entries. This path is safe under
            # single-thread asyncio (no await below, so no cooperative
            # yield lets another coroutine mutate _entries mid-iteration),
            # but a cross-thread caller holding _lock could resize the dict
            # while we iterate. Snapshot the entries first so dict-resize-
            # during-iteration cannot raise RuntimeError here; the
            # abort_loading flag is a cooperative signal the loading path
            # reads under the lock, so an unlocked write is benign as long
            # as it is to a real entry object (the .get() guards None).
            # AS-2 (#0907 audit): fail visibly. The enforcer is the memory
            # relief valve; being blocked by lock contention for 2s under
            # hard pressure means eviction is skipped this poll and OOM
            # pressure is NOT relieved until the next poll. Surface this as
            # ERROR so an operator sees the enforcer was effectively
            # disabled by lock contention, not a silent continue.
            logger.error(
                "Memory enforcer: pool lock acquire timed out after 2s "
                "(pressure=%s) — running unsynchronized fallback; eviction "
                "may be skipped this poll, OOM pressure not relieved until "
                "next poll. Sustained lock contention disables the enforcer.",
                new_level,
            )
            # OP-2 (#0907 audit): surface lock-contention relief-valve
            # failures as a Prometheus counter so an operator can alert when
            # the enforcer is effectively disabled by contention.
            try:
                from ..middleware.degradation_metrics import record_enforcer_timeout

                record_enforcer_timeout()
            except Exception:
                logger.debug("record_enforcer_timeout() failed", exc_info=True)
            # Audit M14: do NOT touch eviction bookkeeping here. The old
            # fallback called _find_lru_victim() and mutated _eviction_marked
            # without the lock, racing a cross-thread pool mutation (set
            # iteration during add raises RuntimeError). Victim selection is
            # deferred to the next poll that DOES take the lock.
            #
            # The one thing still done unlocked is flipping abort_loading on
            # a snapshot of live entries: it is a plain bool store on the
            # entry object the loader itself polls, so it is atomic under the
            # GIL and is the only OOM relief valve left when the lock is
            # wedged.
            _entries_snapshot = list(self._engine_pool._entries.values())
            aborted = 0
            for entry in _entries_snapshot:
                if entry.is_loading and not entry.abort_loading:
                    entry.abort_loading = True
                    aborted += 1
                    logger.warning(
                        "Aborting load '%s' (pressure=%s, lock timeout)",
                        entry.model_id,
                        new_level,
                    )
            self._deferred_victim_pick = True
            logger.error(
                "Memory enforcer: LRU victim selection deferred "
                "(pressure=%s, aborted_loads=%d) — will retry under the "
                "pool lock on the next poll",
                new_level,
                aborted,
            )
            post_current = self._current_usage_bytes()
            post_ceiling = self._get_hard_limit_bytes()
            post_soft = (
                int(post_ceiling * self._soft_threshold) if post_ceiling > 0 else 0
            )
            post_hard = (
                int(post_ceiling * self._hard_threshold) if post_ceiling > 0 else 0
            )
            post_level = self._classify_pressure_level(
                post_current, post_soft, post_hard
            )
            if post_level != self._pressure_level:
                self._pressure_level = post_level
                self._propagate_memory_limit()
            self._walk_store_cache_caps()
            return

        if _lock_acquired:
            _lock_held = True
            try:
                if self._deferred_victim_pick:
                    # Audit M14: a previous poll timed out on the lock and
                    # deferred victim selection to us. The loop below now
                    # runs it under the lock.
                    self._deferred_victim_pick = False
                    logger.info(
                        "Memory enforcer: running deferred LRU victim "
                        "selection under the pool lock (pressure=%s)",
                        new_level,
                    )
                while self._current_usage_bytes() > target:
                    for mid in list(self._eviction_marked):
                        entry = self._engine_pool._entries.get(mid)
                        if entry and entry.is_loading:
                            entry.abort_loading = True
                    self._eviction_marked.clear()

                    pending = self._engine_pool._find_pending_unload_ready_locked()
                    if pending is not None:
                        await self._engine_pool._unload_pending_if_idle_locked(pending)
                        continue

                    victim = self._engine_pool._find_lru_victim()
                    if victim is None and new_level != "hard":
                        # #1174 Bug 2: no idle non-pinned victim available
                        # under soft pressure. All loaded models are either
                        # pinned or have active requests. Do NOT evict an
                        # active model — that aborts in-flight requests on an
                        # innocent bystander while the model causing pressure
                        # stays resident. Wait for a model to go idle instead.
                        # Hard pressure falls through to the busy-victim path
                        # below where abort is intentional and logged.
                        #
                        # #1473 item (2): but warn-and-wait alone let the
                        # process grow into a host swap storm while every
                        # non-pinned model stayed busy. After
                        # _SOFT_BUSY_EVICT_POLLS consecutive polls, escalate
                        # to the same busy-victim eviction the hard
                        # watermark uses — in-flight requests re-route/retry,
                        # which is better than the whole box dying.
                        self._soft_busy_cycles += 1
                        escalated = False
                        if (
                            _SOFT_BUSY_EVICT_POLLS > 0
                            and self._soft_busy_cycles >= _SOFT_BUSY_EVICT_POLLS
                        ):
                            busy_victim = self._find_lru_busy_non_pinned_victim_locked()
                            # #1722: never soft-tier abort+unload the ONLY
                            # loaded non-pinned model. Aborting its in-flight
                            # requests frees the transient but the client
                            # retry re-creates the identical pressure (10+
                            # consecutive aborts on one 131K prefill), and
                            # unloading the sole engine turns the abort loop
                            # into a 503 admission loop until reload. Hard
                            # pressure still reaches the busy-victim path
                            # below, so a genuinely over-ceiling process is
                            # still shed.
                            _single_model_holds = False
                            if busy_victim is not None:
                                _loaded_np = [
                                    m
                                    for m, e in self._engine_pool._entries.items()
                                    if e.engine is not None and not e.is_pinned
                                ]
                                _single_model_holds = _loaded_np == [busy_victim]
                            if _single_model_holds:
                                # getattr: __new__-built test enforcers predate
                                # the #1722 state attrs.
                                _prev_victim = getattr(self, "_soft_busy_victim", None)
                                _prev_cycles = getattr(
                                    self, "_soft_busy_single_cycles", 0
                                )
                                if busy_victim != _prev_victim:
                                    self._soft_busy_victim = busy_victim
                                    self._soft_busy_single_cycles = 0
                                else:
                                    self._soft_busy_single_cycles = _prev_cycles + 1
                                if self._soft_busy_single_cycles == 1 or (
                                    self._soft_busy_single_cycles > 0
                                    and self._soft_busy_single_cycles % 60 == 0
                                ):
                                    logger.warning(
                                        "Soft memory pressure sustained for %d "
                                        "poll(s) but the busy model '%s' is the "
                                        "only loaded non-pinned engine — "
                                        "skipping soft-tier abort/unload "
                                        "(usage %.1f GB, target %.1f GB, "
                                        "ceiling %.1f GB; %d in-flight). "
                                        "Aborting would recreate the same "
                                        "pressure on client retry (#1722). "
                                        "Hard tier still applies if usage "
                                        "crosses the ceiling.",
                                        self._soft_busy_cycles,
                                        busy_victim,
                                        self._current_usage_bytes() / (1024**3),
                                        target / (1024**3),
                                        self._get_hard_limit_bytes() / (1024**3),
                                        (
                                            self._engine_pool._entry_has_active_requests(
                                                self._engine_pool._entries.get(
                                                    busy_victim
                                                )
                                            )
                                            if self._engine_pool._entries.get(
                                                busy_victim
                                            )
                                            is not None
                                            else False
                                        ),
                                    )
                                busy_victim = None
                            if busy_victim is not None:
                                entry = self._engine_pool._entries.get(busy_victim)
                                aborted = 0
                                if (
                                    entry
                                    and entry.engine is not None
                                    and hasattr(entry.engine, "abort_all_requests")
                                ):
                                    result = await entry.engine.abort_all_requests()
                                    aborted = max(0, int(result or 0))
                                if entry is not None:
                                    self._engine_pool._mark_pending_unload_locked(
                                        busy_victim,
                                        "sustained soft memory pressure "
                                        "(#1473 hard tier)",
                                        abort_requested=True,
                                    )
                                    await self._engine_pool._unload_pending_if_idle_locked(
                                        busy_victim
                                    )
                                logger.critical(
                                    "Memory enforcer hard tier (#1473): "
                                    "sustained soft pressure for %d polls with "
                                    "no idle evictable model — evicting busy "
                                    "model '%s' (%d in-flight request(s) "
                                    "aborted; clients re-route/retry) instead "
                                    "of waiting for idle.",
                                    self._soft_busy_cycles,
                                    busy_victim,
                                    aborted,
                                )
                                self._soft_busy_cycles = 0
                                escalated = True
                        if not escalated:
                            # #1480 item 2b: pressure persisted past the
                            # hard-tier threshold and there is NO busy
                            # non-pinned victim either — an in-process
                            # training job (policy + reference + optimizer)
                            # is the likely dominant consumer and evicting
                            # inference models cannot relieve it. Request a
                            # cooperative abort of the active training job(s)
                            # before the host dies (the #1473 panic class).
                            # Fails the job at the next iteration boundary;
                            # FUSION_MLX_ENFORCER_ABORT_TRAINING=0 opts out.
                            if (
                                not self._train_abort_fired
                                and _SOFT_BUSY_EVICT_POLLS > 0
                                and self._soft_busy_cycles >= _SOFT_BUSY_EVICT_POLLS
                                and self._request_training_abort()
                            ):
                                self._train_abort_fired = True
                            active_models = [
                                mid
                                for mid, e in self._engine_pool._entries.items()
                                if e.engine is not None
                                and not e.is_pinned
                                and self._engine_pool._entry_has_active_requests(e)
                            ]
                            logger.warning(
                                "Soft memory pressure %s but no idle evictable "
                                "model (all non-pinned loaded models have active "
                                "requests: %s). Waiting for a model to go idle; "
                                "memory will stay high until then. Hard-tier "
                                "eviction in %d poll(s) (#1473). Consider "
                                "unloading a model manually via POST "
                                "/v1/models/{id}/unload.",
                                new_level,
                                active_models,
                                (
                                    max(
                                        0,
                                        _SOFT_BUSY_EVICT_POLLS - self._soft_busy_cycles,
                                    )
                                    if _SOFT_BUSY_EVICT_POLLS > 0
                                    else -1
                                ),
                            )
                        break
                    if victim is not None:
                        loaded_non_pinned = [
                            mid
                            for mid, e in self._engine_pool._entries.items()
                            if e.engine is not None and not e.is_pinned
                        ]
                        if new_level == "hard" or len(loaded_non_pinned) > 1:
                            # R-10 (#811): hysteresis — skip a victim evicted
                            # within the cooldown window. Without this the loop
                            # re-evicted the same freshly-reloaded model every
                            # poll, thrashing A<->B under sustained pressure.
                            last_evict = self._last_evicted_at.get(victim, 0.0)
                            if (
                                time.monotonic() - last_evict < _EVICT_COOLDOWN_SECONDS
                                and not emergency
                            ):
                                logger.warning(
                                    "Eviction thrash guard: victim '%s' evicted "
                                    "%.1fs ago (cooldown %.0fs); requesting idle "
                                    "reclaim instead of re-evicting.",
                                    victim,
                                    time.monotonic() - last_evict,
                                    _EVICT_COOLDOWN_SECONDS,
                                )
                                break
                            entry = self._engine_pool._entries.get(victim)
                            if (
                                entry
                                and entry.engine is not None
                                and hasattr(entry.engine, "abort_all_requests")
                            ):
                                result = await entry.engine.abort_all_requests()
                                aborted = max(0, int(result or 0))
                                if aborted > 0:
                                    logger.warning(
                                        f"Aborted {aborted} requests on "
                                        f"'{victim}' before eviction"
                                    )
                            logger.warning(
                                f"Evicting model '{victim}' (pressure={new_level})"
                            )
                            # #1190 TOCTOU: prune_model_state pops this key
                            # under _state_lock; the cooldown write must be
                            # under the same lock. Nested pool.main ->
                            # enforcer.state is the declared order.
                            with self._state_lock:
                                self._last_evicted_at[victim] = time.monotonic()
                            # #1473: idle eviction worked — the soft-busy
                            # escalation counter starts fresh next time.
                            self._soft_busy_cycles = 0
                            self._engine_pool._lock.release()
                            _lock_held = False
                            await self._engine_pool.unload_engine_async(victim)
                            try:
                                await asyncio.wait_for(
                                    self._engine_pool._lock.acquire(), timeout=2.0
                                )
                                _lock_held = True
                            except TimeoutError:
                                break
                            continue

                        break

                    if new_level == "hard":
                        busy_victim = self._find_lru_busy_non_pinned_victim_locked()
                        if busy_victim is not None:
                            entry = self._engine_pool._entries.get(busy_victim)
                            aborted = 0
                            if (
                                entry
                                and entry.engine is not None
                                and hasattr(entry.engine, "abort_all_requests")
                            ):
                                aborted = await entry.engine.abort_all_requests()
                            if entry is not None:
                                self._engine_pool._mark_pending_unload_locked(
                                    busy_victim,
                                    "hard memory pressure",
                                    abort_requested=True,
                                )
                                await self._engine_pool._unload_pending_if_idle_locked(
                                    busy_victim
                                )
                            # Throttle: a busy image/video job that cannot be
                            # interrupted leaves the loop here every poll
                            # (observed 1467x1s). Log the first cycle, then
                            # every 60th; escalate to ERROR at 5 minutes so
                            # the operator gets an actionable signal instead
                            # of an identical warning wall.
                            if busy_victim != self._hard_busy_victim:
                                self._hard_busy_victim = busy_victim
                                self._hard_busy_cycles = 0
                            self._hard_busy_cycles += 1
                            if self._hard_busy_cycles == 300:
                                logger.error(
                                    "Hard memory pressure stuck on busy victim "
                                    "'%s' for %d polls; abort cannot free memory "
                                    "mid-job. For killable image workers set "
                                    "FUSION_IMAGE_SUBPROCESS=1.",
                                    busy_victim,
                                    self._hard_busy_cycles,
                                )
                            elif (
                                self._hard_busy_cycles == 1
                                or self._hard_busy_cycles % 60 == 0
                            ):
                                logger.warning(
                                    "Hard memory pressure: requested abort/unload "
                                    "for '%s' (aborted=%d, stuck_cycles=%d)",
                                    busy_victim,
                                    aborted,
                                    self._hard_busy_cycles,
                                )
                            break

                        aborted_any = False
                        for entry in self._engine_pool._entries.values():
                            if entry.is_loading and not entry.abort_loading:
                                logger.warning(
                                    f"Aborting in-progress load of "
                                    f"'{entry.model_id}' (hard memory pressure)"
                                )
                                entry.abort_loading = True
                                aborted_any = True
                        if not aborted_any:
                            has_loaded = any(
                                e.engine is not None
                                for e in self._engine_pool._entries.values()
                            )
                            if has_loaded:
                                if emergency:
                                    emergency_current = self._current_usage_bytes()
                                else:
                                    emergency_current = 0
                                if emergency and emergency_current >= ceiling:
                                    # #951-downstream: a video generation runs
                                    # in a separate executor thread and is NOT
                                    # in the LLM scheduler's request list, so
                                    # _abort_loaded_requests_for_memory_emergency
                                    # cannot reach it. The per-step
                                    # check_step_pressure probe (~8s granularity)
                                    # is too coarse — a 49-frame 1344x768 run
                                    # spikes DURING a step eval and jetsams
                                    # before the next boundary. Signal the video
                                    # abort event here (1s poll granularity) so
                                    # the backend's next step boundary raises
                                    # VideoMemoryPressureError -> 507 instead of
                                    # the unrecoverable fatal_exit / jetsam kill.
                                    try:
                                        from ..scheduler.video_unified_scheduler import (
                                            signal_video_abort,
                                        )

                                        signal_video_abort(
                                            f"enforcer emergency pressure "
                                            f"current={_format_gb(emergency_current)} "
                                            f">= ceiling={_format_gb(ceiling)}"
                                        )
                                    except Exception as exc:
                                        logger.debug(
                                            "video abort signal failed: %s", exc
                                        )
                                    aborted = (
                                        await self._abort_loaded_requests_for_memory_emergency()
                                    )
                                    if aborted > 0:
                                        logger.warning(
                                            "Emergency memory pressure: aborted "
                                            "%d in-flight request(s) "
                                            "(current=%s, ceiling=%s); models "
                                            "kept loaded.",
                                            aborted,
                                            _format_gb(emergency_current),
                                            _format_gb(ceiling),
                                        )
                                        break

                                requested = 0
                                for entry in self._engine_pool._entries.values():
                                    sched = self._resolve_scheduler(entry)
                                    if sched is not None and hasattr(
                                        sched, "request_idle_reclaim"
                                    ):
                                        sched.request_idle_reclaim()
                                        requested += 1
                                logger.warning(
                                    "Hard memory pressure, no evictable models "
                                    "and no loads in progress: requested "
                                    "idle reclaim on %d scheduler(s).",
                                    requested,
                                )
                                # #1781: a GRPO/training job keeps its engine
                                # loaded, so this is the escalation path its
                                # sampling spillover hits — and it never
                                # purged the MLX buffer cache before counting
                                # the poll as unrecoverable. The dynamic
                                # cache limit (up to working_set x 0.5) is
                                # reclaimable ONLY via mx.clear_cache(), so
                                # escalating without a purge kills the engine
                                # (and the job) with tens of GB of pure
                                # allocator cache still held. Purge first,
                                # re-measure, and only escalate when still
                                # over the ceiling.
                                if emergency:
                                    post_purge = (
                                        await self._purge_allocator_cache_and_remeasure()
                                    )
                                    if post_purge < ceiling:
                                        if self._unrecoverable_polls:
                                            logger.warning(
                                                "Memory pressure recovered after "
                                                "allocator cache purge: %s -> %s "
                                                "(ceiling=%s); resetting "
                                                "unrecoverable poll counter.",
                                                _format_gb(emergency_current),
                                                _format_gb(post_purge),
                                                _format_gb(ceiling),
                                            )
                                        self._unrecoverable_polls = 0
                                        self._no_models_loaded_cycles = 0
                                    else:
                                        # R-9 (#811): unrecoverable pressure —
                                        # over the real ceiling with nothing to
                                        # evict/abort. Escalate to drain/fatal
                                        # when sustained.
                                        self._maybe_escalate_unrecoverable(
                                            post_purge, ceiling
                                        )
                            else:
                                # No models loaded but still over hard limit.
                                # Backoff warning spam, run periodic self-rescue,
                                # and escalate to unrecoverable after sustained
                                # pressure (#1084).
                                self._no_models_loaded_cycles += 1
                                if (
                                    self._no_models_loaded_cycles == 1
                                    or self._no_models_loaded_cycles % 10 == 0
                                ):
                                    logger.warning(
                                        "Hard memory pressure but no models loaded "
                                        "(cycles=%d).",
                                        self._no_models_loaded_cycles,
                                    )
                                # Self-rescue every 5s: gc + clear Metal cache.
                                purged = False
                                if self._no_models_loaded_cycles % 5 == 0:
                                    await self._purge_allocator_cache_and_remeasure()
                                    purged = True
                                # Escalate after 5 consecutive polls — but
                                # #1781: only when STILL over the ceiling
                                # after the purge; a successful purge resets
                                # both counters instead of escalating.
                                if self._no_models_loaded_cycles >= 5:
                                    current_now = self._current_usage_bytes()
                                    if purged and current_now < ceiling:
                                        logger.warning(
                                            "No-models memory pressure recovered "
                                            "after allocator cache purge: "
                                            "post_purge=%s (ceiling=%s); "
                                            "resetting counters.",
                                            _format_gb(current_now),
                                            _format_gb(ceiling),
                                        )
                                        self._no_models_loaded_cycles = 0
                                        self._unrecoverable_polls = 0
                                    else:
                                        self._maybe_escalate_unrecoverable(
                                            current_now, ceiling
                                        )
                    break

            finally:
                if _lock_held:
                    self._engine_pool._lock.release()

        post_current = self._current_usage_bytes()
        post_ceiling = self._get_hard_limit_bytes()
        post_soft = int(post_ceiling * self._soft_threshold) if post_ceiling > 0 else 0
        post_hard = int(post_ceiling * self._hard_threshold) if post_ceiling > 0 else 0
        post_level = self._classify_pressure_level(post_current, post_soft, post_hard)
        if post_ceiling <= 0 or post_current < post_ceiling:
            self._over_ceiling_polls = 0
        if post_level == "ok":
            self._unrecoverable_polls = 0
            self._no_models_loaded_cycles = 0
        if post_level != self._pressure_level:
            self._pressure_level = post_level
            self._propagate_memory_limit()
            logger.info(
                f"Memory pressure post-eviction: {new_level} -> {post_level} "
                f"(current={_format_gb(post_current)})"
            )

        self._walk_store_cache_caps()

    def get_status(self) -> dict:
        """Get enforcer status for monitoring endpoints."""
        ceiling = self._get_hard_limit_bytes() if self._running else 0
        static_ceiling = self._get_static_ceiling() if self._running else 0
        dynamic_ceiling = self._get_dynamic_ceiling() if self._running else 0
        current = self._current_usage_bytes() if self._running else 0
        hot_reserved = self._hot_cache_reserved_bytes() if self._running else 0
        scheduler_ceiling = (
            self._scheduler_limit_bytes(ceiling, reserved=hot_reserved)
            if self._running
            else 0
        )
        scheduler_abort = (
            self._scheduler_limit_bytes(
                self._get_abort_limit_bytes(), reserved=hot_reserved
            )
            if self._running
            else 0
        )
        soft = int(ceiling * self._soft_threshold) if ceiling > 0 else 0
        hard = int(ceiling * self._hard_threshold) if ceiling > 0 else 0
        return {
            "enabled": self._running,
            "memory_guard_tier": self._memory_guard_tier,
            "memory_guard_custom_ceiling_bytes": self._memory_guard_custom_ceiling_bytes,
            "ceiling_bytes": ceiling,
            "ceiling_formatted": _format_gb(ceiling),
            "static_ceiling_bytes": static_ceiling,
            "static_ceiling_formatted": _format_gb(static_ceiling),
            "dynamic_ceiling_bytes": dynamic_ceiling,
            "dynamic_ceiling_formatted": _format_gb(dynamic_ceiling),
            "hot_cache_reserved_bytes": hot_reserved,
            "hot_cache_reserved_formatted": _format_gb(hot_reserved),
            "scheduler_ceiling_bytes": scheduler_ceiling,
            "scheduler_ceiling_formatted": _format_gb(scheduler_ceiling),
            "scheduler_abort_limit_bytes": scheduler_abort,
            "scheduler_abort_limit_formatted": _format_gb(scheduler_abort),
            "soft_threshold": self._soft_threshold,
            "hard_threshold": self._hard_threshold,
            "soft_bytes": soft,
            "soft_formatted": _format_gb(soft),
            "hard_bytes": hard,
            "hard_formatted": _format_gb(hard),
            "current_bytes": current,
            "current_formatted": _format_gb(current),
            "pressure_level": self.get_pressure_level(),
            "utilization": (current / ceiling if ceiling > 0 else 0.0),
            "poll_interval_seconds": (
                self._current_poll_interval if self._running else 0.0
            ),
        }
