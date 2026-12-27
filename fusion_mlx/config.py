"""Global configuration for fusion-mlx.

Merged from fusion-mlx model_settings + Rapid-MLX SchedulerConfig.
"""

import ipaddress
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class LoopbackBindError(RuntimeError):
    # #1492 iron law: raised when a non-loopback bind is requested.
    pass


_LOOPBACK_LITERAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _is_loopback_bind(host: str | None) -> bool:
    # #1492 iron law: fusion-mlx binds loopback forever. UDS mode
    # ("unix:/path") never opens a TCP port and is always allowed; an
    # empty host (wildcard-bind alias) and any non-loopback address or
    # unresolvable hostname fail closed. Only literal names are accepted
    # — no DNS resolution at config time (deterministic + no network).
    h = (host or "").strip()
    if host is None:
        # None = "no host override" (listen-fd / caller-defaults paths);
        # those bind via the default loopback config or a checked fd.
        return True
    if not h:
        return False
    if h.lower().startswith("unix:"):
        return True
    if h.lower() in _LOOPBACK_LITERAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def enforce_loopback_bind(host: str | None) -> None:
    # Fail-closed invariant check for every bind site (ServerConfig,
    # _run_uvicorn, serve preflight). External/LAN access must go through
    # fusion-gateway (:11432) — docs/gateway-sole-entry.md.
    if _is_loopback_bind(host):
        return
    raise LoopbackBindError(
        f"Refusing to bind non-loopback host {host!r}: fusion-mlx is "
        "loopback-only by design (iron law, #1492) and has no standalone "
        "auth boundary. Share inference via fusion-gateway (:11432) — see "
        "docs/gateway-sole-entry.md."
    )


class MemoryTier(Enum):
    """Memory enforcement tiers."""

    SAFE = "safe"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    CUSTOM = "custom"


def auto_detect_memory_tier() -> MemoryTier:
    """Derive MemoryTier from unified memory size.

    <16 GB → SAFE, 16-32 GB → BALANCED, 32+ GB → AGGRESSIVE.
    Falls back to BALANCED on detection failure.
    """
    try:
        ram_bytes = _detect_ram_bytes()
        ram_gb = ram_bytes / (1024**3)
        if ram_gb < 16:
            logger.info("auto MemoryTier=SAFE (ram=%.1f GB)", ram_gb)
            return MemoryTier.SAFE
        if ram_gb < 32:
            logger.info("auto MemoryTier=BALANCED (ram=%.1f GB)", ram_gb)
            return MemoryTier.BALANCED
        logger.info("auto MemoryTier=AGGRESSIVE (ram=%.1f GB)", ram_gb)
        return MemoryTier.AGGRESSIVE
    except Exception as exc:
        logger.warning("auto MemoryTier detection failed: %s → BALANCED", exc)
        return MemoryTier.BALANCED


def _detect_ram_bytes() -> int:
    try:
        import psutil

        return psutil.virtual_memory().total
    except ImportError:
        pass
    try:
        import subprocess

        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        return int(result.stdout.strip())
    except Exception:
        return 16 * 1024**3


class SchedulingPolicy(Enum):
    """Scheduling policy for request ordering."""

    FCFS = "fcfs"
    PRIORITY = "priority"


@dataclass
class SchedulerConfig:
    """Scheduler configuration (merged from fusion-mlx + Rapid-MLX)."""

    # Concurrency limits
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 65536
    policy: SchedulingPolicy = SchedulingPolicy.FCFS

    # BatchGenerator settings
    prefill_batch_size: int = 8
    completion_batch_size: int = 32
    prefill_step_size: int = 2048

    # Chunked prefill
    chunked_prefill_tokens: int = 2048  # >0 = enabled, value = chunk size
    # Runtime bool mirror. The rapid-MLX Scheduler reads ``config.chunked_prefill``
    # (bool) while the released CLI sets ``chunked_prefill_tokens`` (int). Kept as
    # a real field so ``server._convert_scheduler_config`` can still pass
    # ``chunked_prefill=<bool>`` explicitly; ``__post_init__`` syncs it from the
    # int knob when the CLI omits it.
    chunked_prefill: bool = False

    # Prefix cache
    enable_prefix_cache: bool = True
    prefix_cache_size: int = 100

    # Memory-aware cache
    use_memory_aware_cache: bool = True
    cache_memory_mb: int | None = None  # None = auto (20% available RAM)
    cache_memory_percent: float = 0.20

    # TurboQuant V-only compression
    kv_cache_turboquant: bool = False
    kv_cache_turboquant_bits: int | None = None
    kv_cache_turboquant_group_size: int = 32

    # Paged cache
    paged_cache_block_size: int = 64
    # Explicit user block-size tier (env FUSION_MLX_PAGED_BLOCK_SIZE or
    # settings.json cache.paged_cache_block_size). 0 = unset; when set it
    # pins the block size and disables the ArraysCache-hybrid auto-enlarge
    # (#1545 P2-3 downshift: sub-2048 prompts reuse zero 2048-blocks).
    paged_cache_block_size_override: int = 0
    max_cache_blocks: int = 1000

    # MTP (Multi-Token Prediction)
    enable_mtp: bool = False
    mtp_num_draft_tokens: int = 1
    mtp_optimistic: bool = False
    # MTP sidecar path (CLI --mtp-sidecar) and vetted target model_type driving
    # the BatchedEngine dispatch gate. None = unconfigured (no dispatch attempt).
    mtp_sidecar: str | None = None
    mtp_model_type: str | None = None

    # LSA (latent sparse attention) decode for qwen3_5 full-attention
    # layers. CLI --enable-lsa / --lsa-map; the BatchedEngine overlays
    # these onto ModelSettings before the pre-load patch dispatch.
    lsa_enabled: bool = False
    lsa_map_path: str | None = None
    # Three-tier prefill weights (HSA M3): when set alongside lsa_enabled,
    # full-attention layer prefill beyond the tier threshold runs the
    # three-tier kernel (window + landmarks + learned block-mean latent).
    tier_weights_path: str | None = None
    tier_latent_clamp: float | None = None

    # SuffixDecoding
    enable_suffix_decoding: bool = False
    suffix_max_draft: int = 8
    suffix_max_suffix_len: int = 4
    suffix_min_confidence: float = 0.3
    suffix_min_draft_len: int = 2

    # Admission control
    max_concurrent_requests: int = 256
    # D2.3/G7: waiting-queue depth cap. Requests beyond this are rejected
    # with 503 + Retry-After instead of queuing unbounded (oMLX blueprint
    # scheduler.py:5853). Complements max_concurrent_requests (which caps
    # in-flight); this caps the backlog. Default: 4x max_num_seqs, min 32.
    max_waiting: int = 0

    # #2111: execution-plane pause-and-partial-recompute. When an
    # allocation failure (prefill OOM beyond its retry, decode extension,
    # COW) would kill a request, pause a running victim instead (KV
    # checkpoint persist + batch teardown), then auto-resume it by
    # re-admission with the prompt extended by its already-delivered
    # output tokens. Env override: FUSION_MLX_PAUSE_RESUME=1. Default off
    # until pause-vs-fail telemetry justifies enabling.
    enable_pause_resume: bool = False

    # #1606: prefix-cache hit-ratio metastability guard. When the EMA of the
    # prefix-cache hit rate drops below admission_guard_hit_rate_floor while
    # the waiting queue is deeper than admission_guard_queue_depth, new
    # cold-prefix admissions are shed (rotated to the back, bounded retry)
    # so a cold burst cannot evict the hot working set. Warm requests
    # (cached prefix already probed) always admit; the per-request
    # bypass_admission_guard flag and the FUSION_MLX_ADMISSION_GUARD env
    # kill switch disable the shed entirely.
    admission_guard_enabled: bool = True
    admission_guard_hit_rate_floor: float = 0.3
    admission_guard_queue_depth: int = 8
    admission_guard_ema_alpha: float = 0.1
    # Per-request shed retry bound: a cold request deferred this many times
    # is admitted anyway (fail open, no starvation).
    admission_guard_max_defers: int = 8
    # Per-activation shed depth cap: after this many sheds in one guard
    # episode the guard admits cold requests until the EMA recovers, so the
    # shed itself can never wedge the queue.
    admission_guard_max_shed: int = 64

    # Explicit radix opt-in; hash preserves the historical BlockAware default.
    prefix_cache_index: str = "hash"
    spec_decode: str = "none"
    # Tensor-parallel size (plan v4 §六). 1 = plain tp1 path (zero
    # overhead, no TPDriver). >1 = per-rank TP step driver + watchdog;
    # the process must run under mlx.launch with a distributed ring
    # initialized (M3 launch wiring).
    tp_size: int = 1
    dflash_drafter_path: str = ""
    dflash2_drafter_path: str = ""
    dflash2_block_size: int = 5
    dflash2_draft_bits: int = 4
    dspark_drafter_path: str = ""
    dspark_draft_quant_bits: int = 8
    dspine_drafter_path: str = ""
    dspine_block_size: int = 16
    kv_cache_dtype: str = "bf16"
    kv_disk_checkpoint_interval: int = 256
    kv_cache_turboquant_mode: str = "v4"
    pflash_config: Any = None
    gpu_memory_utilization: float = 0.90

    # --- Rapid-MLX runtime fields (read directly by the Scheduler runtime in
    # fusion_mlx/scheduler/core.py + sched_*.py and by the engine layer). Folded
    # in from the minimal scheduler/config.py SchedulerConfig so the single
    # merged class serves BOTH the released CLI knobs above AND the runtime
    # field reads. The rapid-MLX migration had split these into a separate
    # minimal dataclass; ``from .scheduler import SchedulerConfig`` resolved to
    # that minimal one, so the single-model ``serve --model`` / ``bench`` CLI
    # paths (which build the rich config) raised TypeError. One class now.
    # Model identification (cache isolation between different models).
    model_name: str = ""
    adapter_cache_identity: str = ""
    # Per-forward embedding input chunk size.
    embedding_batch_size: int = 32
    # Paged cache runtime sizing.
    initial_cache_blocks: int = 256
    # Paged SSD cache (FusionMLX prefix-reuse layer); None = disabled.
    paged_ssd_cache_dir: str | None = None
    # P1-4 (catch-up G8): compress SSD cold-tier blocks to TurboQuant packed
    # states before save_block (~3x smaller on disk, E1: restore is faster
    # than fp16). Restore path is the existing __turboquant_v2__ branch.
    paged_ssd_turboquant: bool = False
    hot_cache_only: bool = False
    paged_ssd_cache_max_size: int = 100 * 1024 * 1024 * 1024  # 100 GiB
    hot_cache_max_size: int = 0  # bytes; 0 = disabled
    # Cross-restart prefix snapshot persistence (issue #257). Opt-in; when
    # True the BoundarySnapshotSSDStore also persists prefix-keyed snapshots
    # keyed by a model-scoped token chain hash, recovered on restart.
    boundary_prefix_persist: bool = False
    boundary_prefix_max_bytes: int = 0  # bytes; 0 = store default (20 GiB)
    # Low-rank factorized storage for GDN/ArraysCache recurrent states in
    # boundary + prefix snapshots (issue #1702). Each (1, H, D, D) state
    # slot is SVD-truncated per head to max(energy_rank, 8), capped at 32;
    # real generation with r=8 truncated states is bit-exact
    # (fusion-research probe9). Set FUSION_MLX_BOUNDARY_SNAPSHOT_LOWRANK=0
    # to opt out.
    boundary_snapshot_lowrank: bool = True
    # Per-head SVD tail energy for low-rank snapshot factors (N48 probe).
    # Default 1e-3 = probe9 bit-exact regime; lower values (e.g. 1e-2)
    # shrink snapshots further at the cost of bit-exactness and need a
    # quality gate before production use.
    boundary_snapshot_lowrank_tail_energy: float = 1e-3
    # Skip request-scoped boundary snapshots when the prompt is short enough
    # that post-preemption re-prefill is cheaper than the snapshot pipeline
    # (inference-thread extract + ~50MB writer item that cleanup_request
    # usually cancels before the writer lands it on short requests — #1879
    # follow-up measurement). 0 = policy disabled (current behavior).
    # Cross-request value is unaffected: prefix persist (save_prefix) and
    # tail snapshots (#1532) ignore this threshold.
    boundary_snapshot_min_prompt_tokens: int = 0
    # Circuit breaker for the empty-step stale-reschedule path (#1905): a
    # request that produced zero output tokens gets reset+rescheduled when a
    # step returns empty responses; a broken checkpoint/spec path can keep
    # that loop alive indefinitely (~200k empty steps observed). After this
    # many attempts the request fails visibly with finish_reason "abort"
    # instead of being rescheduled again. 0 = unlimited (old behavior).
    stale_reschedule_max_attempts: int = 5
    # GC / cache-clear cadence (steps between calls).
    gc_cleanup_interval: int = 0  # 0 = disabled
    mlx_cache_cleanup_interval: int = 256
    memory_check_interval: int = 64
    admin_snapshot_interval: int = 32
    decode_clear_interval: int = 256

    def __post_init__(self):
        # Chunked prefill coexists with prefix cache (default ON) and
        # boundary_prefix_persist (#257).
        # Validate ranges
        if self.max_num_seqs < 1:
            logger.warning("max_num_seqs=%s below 1 — clamped to 1", self.max_num_seqs)
            self.max_num_seqs = 1
        # A-P3-1 (#0908 audit): clamp gpu_memory_utilization — an out-of-range
        # value (0 / 1.5) silently distorted the memory projection. The field
        # has no env override; --gpu-memory-utilization is the only knob.
        # Clamp to (0, 0.98].
        if self.gpu_memory_utilization <= 0 or self.gpu_memory_utilization > 0.98:
            logger.warning(
                "gpu_memory_utilization=%s out of (0, 0.98] — clamped to 0.90",
                self.gpu_memory_utilization,
            )
            self.gpu_memory_utilization = 0.90
        if self.max_num_batched_tokens < self.max_num_seqs:
            self.max_num_batched_tokens = self.max_num_seqs
        # D2.3/G7: default max_waiting = 4x max_num_seqs (min 32) when unset.
        if self.max_waiting <= 0:
            self.max_waiting = max(self.max_num_seqs * 4, 32)
            logger.info(
                "max_waiting defaulted to %d (4x max_num_seqs, min 32)",
                self.max_waiting,
            )
        if self.cache_memory_percent < 0 or self.cache_memory_percent > 1:
            self.cache_memory_percent = 0.20
        if self.suffix_min_confidence < 0 or self.suffix_min_confidence > 1:
            self.suffix_min_confidence = 0.3
        # Sync the runtime bool from the released int knob. The Scheduler
        # runtime reads ``config.chunked_prefill`` (bool); the released CLI
        # sets ``chunked_prefill_tokens`` (int). Respect an explicit True
        # (the multi-model converter passes one).
        self.chunked_prefill = self.chunked_prefill or (self.chunked_prefill_tokens > 0)
        # Cross-restart prefix persistence env fallback (issue #257). An
        # explicit True / positive value set by the constructor wins; the
        # FUSION_MLX_* env vars only apply when the field stayed at its
        # default, so programmatic callers and tests are not overridden.
        if not self.boundary_prefix_persist:
            _env = os.environ.get("FUSION_MLX_BOUNDARY_PREFIX_PERSIST", "")
            if _env.strip().lower() in ("1", "true", "yes", "on"):
                self.boundary_prefix_persist = True
        # Snapshot low-rank state compression opt-out (issue #1702).
        if self.boundary_snapshot_lowrank:
            _env = os.environ.get("FUSION_MLX_BOUNDARY_SNAPSHOT_LOWRANK", "")
            if _env.strip().lower() in ("0", "false", "no", "off"):
                self.boundary_snapshot_lowrank = False
        if self.boundary_snapshot_lowrank_tail_energy == 1e-3:
            _env_te = os.environ.get(
                "FUSION_MLX_BOUNDARY_SNAPSHOT_LOWRANK_TAIL_ENERGY", ""
            )
            if _env_te.strip():
                try:
                    _v = float(_env_te)
                    if 0.0 < _v <= 0.1:
                        self.boundary_snapshot_lowrank_tail_energy = _v
                    else:
                        logger.warning(
                            "FUSION_MLX_BOUNDARY_SNAPSHOT_LOWRANK_TAIL_ENERGY=%s"
                            " out of (0, 0.1] — ignored",
                            _env_te,
                        )
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_BOUNDARY_SNAPSHOT_LOWRANK_TAIL_ENERGY=%s"
                        " not a float — ignored",
                        _env_te,
                    )
        if self.boundary_prefix_max_bytes <= 0:
            _env_mb = os.environ.get("FUSION_MLX_BOUNDARY_PREFIX_MAX_BYTES", "")
            if _env_mb.strip():
                try:
                    self.boundary_prefix_max_bytes = max(0, int(_env_mb.strip()))
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_BOUNDARY_PREFIX_MAX_BYTES=%r is not an integer; "
                        "using the store default",
                        _env_mb,
                    )
        # Request-scoped snapshot skip threshold (#1879 follow-up). Env
        # applies only when the field stayed at its default (0 = disabled),
        # so programmatic callers are not overridden.
        if self.boundary_snapshot_min_prompt_tokens == 0:
            _env_spt = os.environ.get(
                "FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS", ""
            )
            if _env_spt.strip():
                try:
                    self.boundary_snapshot_min_prompt_tokens = max(
                        0, int(_env_spt.strip())
                    )
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_BOUNDARY_SNAPSHOT_MIN_PROMPT_TOKENS=%r is not "
                        "an integer; policy stays disabled",
                        _env_spt,
                    )
        # Stale-reschedule circuit breaker (#1905). Env applies only when
        # the field stayed at its default, so programmatic callers and
        # tests are not overridden.
        if self.stale_reschedule_max_attempts == 5:
            _env_sra = os.environ.get("FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS", "")
            if _env_sra.strip():
                try:
                    self.stale_reschedule_max_attempts = max(0, int(_env_sra.strip()))
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_STALE_RESCHEDULE_MAX_ATTEMPTS=%r is not "
                        "an integer; breaker keeps the default (5)",
                        _env_sra,
                    )
        # #1606 admission guard knobs: an explicit constructor value wins;
        # FUSION_MLX_* env vars apply only when the field stayed at its
        # default (same contract as boundary_prefix_persist above).
        if self.admission_guard_enabled:
            _env_guard = os.environ.get("FUSION_MLX_ADMISSION_GUARD", "")
            if _env_guard.strip().lower() in ("0", "false", "no", "off"):
                self.admission_guard_enabled = False
                logger.info("Admission guard disabled via FUSION_MLX_ADMISSION_GUARD")
        if self.admission_guard_hit_rate_floor == 0.3:
            _env_floor = os.environ.get("FUSION_MLX_ADMISSION_GUARD_FLOOR", "")
            if _env_floor.strip():
                try:
                    self.admission_guard_hit_rate_floor = float(_env_floor)
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_ADMISSION_GUARD_FLOOR=%r is not a float; using 0.3",
                        _env_floor,
                    )
        if self.admission_guard_queue_depth == 8:
            _env_depth = os.environ.get("FUSION_MLX_ADMISSION_GUARD_QUEUE_DEPTH", "")
            if _env_depth.strip():
                try:
                    self.admission_guard_queue_depth = int(_env_depth)
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_ADMISSION_GUARD_QUEUE_DEPTH=%r is not an "
                        "integer; using 8",
                        _env_depth,
                    )
        if self.admission_guard_ema_alpha == 0.1:
            _env_alpha = os.environ.get("FUSION_MLX_ADMISSION_GUARD_EMA_ALPHA", "")
            if _env_alpha.strip():
                try:
                    self.admission_guard_ema_alpha = float(_env_alpha)
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_ADMISSION_GUARD_EMA_ALPHA=%r is not a float; "
                        "using 0.1",
                        _env_alpha,
                    )
        if self.admission_guard_max_defers == 8:
            _env_defers = os.environ.get("FUSION_MLX_ADMISSION_GUARD_MAX_DEFERS", "")
            if _env_defers.strip():
                try:
                    self.admission_guard_max_defers = int(_env_defers)
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_ADMISSION_GUARD_MAX_DEFERS=%r is not an "
                        "integer; using 8",
                        _env_defers,
                    )
        if self.admission_guard_max_shed == 64:
            _env_shed = os.environ.get("FUSION_MLX_ADMISSION_GUARD_MAX_SHED", "")
            if _env_shed.strip():
                try:
                    self.admission_guard_max_shed = int(_env_shed)
                except ValueError:
                    logger.warning(
                        "FUSION_MLX_ADMISSION_GUARD_MAX_SHED=%r is not an "
                        "integer; using 64",
                        _env_shed,
                    )
        if not 0.0 < self.admission_guard_hit_rate_floor < 1.0:
            logger.warning(
                "admission_guard_hit_rate_floor=%s out of (0, 1) — clamped to 0.3",
                self.admission_guard_hit_rate_floor,
            )
            self.admission_guard_hit_rate_floor = 0.3
        if not 0.0 < self.admission_guard_ema_alpha <= 1.0:
            logger.warning(
                "admission_guard_ema_alpha=%s out of (0, 1] — clamped to 0.1",
                self.admission_guard_ema_alpha,
            )
            self.admission_guard_ema_alpha = 0.1
        if self.admission_guard_queue_depth < 1:
            self.admission_guard_queue_depth = 1
        if self.admission_guard_max_defers < 1:
            self.admission_guard_max_defers = 1
        if self.admission_guard_max_shed < 1:
            self.admission_guard_max_shed = 1


@dataclass
class MemoryConfig:
    """Process memory enforcement configuration."""

    tier: MemoryTier = MemoryTier.BALANCED
    # Custom memory limit in MB (used when tier=CUSTOM)
    custom_limit_mb: int | None = None
    # Per-engine memory percentage of total budget
    per_engine_pct: float = 0.7
    # Enable SSD cold layer for evicted KV blocks
    ssd_cache_enabled: bool = False
    # #1901: ssd_cache_dir / ssd_cache_max_bytes removed — they were dead
    # knobs with no functional consumer. The live SSD cache path/size come
    # from settings.json cache.ssd_cache_dir / cache.ssd_cache_max_bytes
    # (wired via admin/helpers.py into scheduler_config.paged_ssd_cache_*).
    # Memory enforcer watermark thresholds (fraction of hard ceiling)
    soft_threshold: float = 0.85
    hard_threshold: float = 0.95
    # #1187: heavy-workload admission safety line (fraction of physical RAM).
    # A heavy job may start only while resident usage + task budget stays
    # under physical * line. Calibrated on 128GB: observed fine-tune peak
    # 64.9GB (#1186) under a resident serving set must clear the line.
    heavy_admission_safety_line: float = 0.85
    # #1194: VramAllocator tier budgets in GB (0 = unbounded, back-compat).
    # P0 covers P0_NEVER_EVICT/P0_DYNAMIC (LLM/serving), P1 covers P1_TDM
    # (diffusion). Enforced at every pool model-load entry point.
    tier_budget_p0_gb: float = 0.0
    tier_budget_p1_gb: float = 0.0

    def __post_init__(self):
        if self.per_engine_pct < 0 or self.per_engine_pct > 1:
            self.per_engine_pct = 0.7
        # OP-3 (#0907 audit): validate custom tier. A CUSTOM tier with no
        # explicit limit silently falls back to balanced heuristics, which
        # surprises operators who expect their custom value to apply. Fail
        # visibly instead of running with an unintended memory policy.
        if self.tier == MemoryTier.CUSTOM and self.custom_limit_mb is None:
            logger.warning(
                "MemoryConfig tier=CUSTOM but custom_limit_mb is unset; "
                "falling back to balanced heuristics. Set custom_limit_mb "
                "explicitly for a true custom budget (OP-3)."
            )
        if self.custom_limit_mb is not None and self.custom_limit_mb < 100:
            # Min 100 MB for custom limit
            self.custom_limit_mb = 100
        # Clamp thresholds to valid range
        if self.soft_threshold < 0.1 or self.soft_threshold > 0.99:
            self.soft_threshold = 0.85
        if self.hard_threshold < 0.1 or self.hard_threshold > 0.99:
            self.hard_threshold = 0.95
        # #1187: clamp the heavy-admission safety line (0.5..0.99).
        if self.heavy_admission_safety_line < 0.5 or (
            self.heavy_admission_safety_line > 0.99
        ):
            self.heavy_admission_safety_line = 0.85
        # #1194: negative budgets are config errors — clamp to unbounded.
        if self.tier_budget_p0_gb < 0:
            self.tier_budget_p0_gb = 0.0
        if self.tier_budget_p1_gb < 0:
            self.tier_budget_p1_gb = 0.0
        # Ensure soft < hard
        if self.soft_threshold >= self.hard_threshold:
            self.hard_threshold = min(0.99, self.soft_threshold + 0.1)


def _model_dirs_from_settings(settings_dir: str) -> list[str]:
    # #1758: read model.model_dirs from settings.json so boot discovery and
    # /v1/models/rescan honor secondary model directories. Missing file or
    # malformed content yields [] (caller falls back to model_dir).
    try:
        with open(Path(settings_dir) / "settings.json", encoding="utf-8") as f:
            sj = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("settings.json unavailable for model_dirs lookup: %s", exc)
        return []
    model_sj = sj.get("model")
    if not isinstance(model_sj, dict):
        return []
    raw = model_sj.get("model_dirs")
    if not isinstance(raw, list):
        return []
    return [str(d).strip() for d in raw if str(d).strip()]


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 11434
    model_dir: str | None = None
    # #1758: additional scan roots for pool discovery. Resolved from
    # settings.json model.model_dirs when not passed explicitly.
    model_dirs: list[str] | None = None
    settings_dir: str | None = None
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    model_aliases: dict[str, str] = field(default_factory=dict)
    # Pool-wide trust_remote_code default (--trust-remote-code). Lets
    # model-dir multi-model serving load repos with custom modeling code
    # (e.g. Kimi-Linear) without touching per-model admin settings.
    trust_remote_code: bool = False
    cloud_router_enabled: bool = False
    cloud_router_model: str | None = None
    cloud_router_api_key: str | None = None
    cloud_router_api_base: str | None = None
    cloud_router_threshold: int = 32768
    # RT-12 (#0909 audit): consent gate for cloud fallback. Default OFF
    # — prompts must NOT silently leave the local process for a
    # third-party cloud without explicit operator consent.
    cloud_fallback_consent: bool = False

    # P1-5 (catch-up G6): event webhooks. POST targets receive JSON event
    # bodies signed with HMAC-SHA256 in X-Fusion-Signature. Failures only
    # log; delivery is best-effort.
    webhook_urls: list[str] = field(default_factory=list)
    webhook_secret: str = ""
    webhook_timeout_s: float = 3.0

    # --- Rapid-MLX runtime state fields ---
    engine: Any = None
    model_name: str | None = None
    model_alias: str | None = None
    model_path: str | None = None
    ready: bool = False
    draining: bool = False
    bind_host: str | None = None
    bind_port: int | None = None
    bind_listen_fd: int | None = None
    # #351: Unix Domain Socket listen mode. Set when --host unix:/path
    # is used; only a process with filesystem access to the socket can
    # reach MLX (physical isolation on top of the auth chain).
    bind_uds: str | None = None

    # Defaults
    default_max_tokens: int = 4096
    default_max_tokens_is_explicit: bool = False
    thinking_token_budget: int = 2048
    default_temperature: float | None = None
    default_top_p: float | None = None
    default_top_k: int | None = None
    default_min_p: float | None = None
    default_repetition_penalty: float | None = None
    default_presence_penalty: float | None = None
    default_frequency_penalty: float | None = None
    # Server-wide default for min_tokens (#1690): suppresses EOS until N
    # tokens were generated so near-tie greedy first-token distributions
    # cannot return an empty 1-token response. 0 = disabled (default).
    default_min_tokens: int = 0

    # Sampling overlay
    alias_recommended_sampling: dict[str, float | int] | None = None
    generation_config_sampling: dict[str, float | int] | None = None

    # Tool calling
    enable_auto_tool_choice: bool = False
    tool_call_parser: str | None = None
    tool_parser_instance: Any = None

    # Reasoning
    reasoning_parser: Any = None
    reasoning_parser_name: str | None = None

    # MCP
    mcp_manager: Any = None

    # Embeddings
    embedding_engine: Any = None
    embedding_model_locked: str | None = None
    embedding_model: str | None = None

    # Auth
    api_key: str | None = None

    # Request-body size cap
    max_request_bytes: int = 8 * 1024 * 1024

    # SSE keepalive
    sse_keepalive_seconds: float = 20.0

    # Body-receive idle timeout
    body_receive_timeout_seconds: float = 15.0

    # Cloud router instance
    cloud_router: Any = None

    # mDNS/Bonjour cluster advertising
    cluster_advertise: bool = False

    # Multi-instance load balancing (#811). OPT-IN: when enabled, the server
    # bootstraps ``cluster_peers`` into the NodeRegistry and starts a health
    # monitor, activating the dormant cluster self-heal layer for single-host
    # multi-port deployments. Off by default — single-instance behavior unchanged.
    cluster_lb_enabled: bool = False
    cluster_peers: list[str] = field(default_factory=list)  # e.g. ["127.0.0.1:11435"]
    cluster_lb_health_interval: float = 5.0
    cluster_lb_health_max_missed: int = 3
    # PR-D11.1 (L14): weighted round-robin routing. Maps node_id
    # ("host:port") to a positive integer weight. When non-empty AND
    # cluster_lb_enabled is True, a ClusterRouter (nginx SWRR) is
    # activated alongside the least-loaded LB — operators route
    # proportionally to declared capacity. Empty → weighted routing
    # inactive, least-loaded path unchanged.
    cluster_weights: dict[str, int] = field(default_factory=dict)

    # Node platform tag for gateway routing (#365). Auto-detected when None
    # (darwin->mac, win32+CUDA->windows-cuda); override with FUSION_PLATFORM
    # or this field. Surfaced via mDNS TXT "platform".
    platform: str | None = None

    # Behavior flags
    gc_control: bool = True
    no_thinking: bool = False
    pin_system_prompt: bool = False
    core_behavioral_prompt: bool = True
    pinned_system_prompt_hash: str | None = None

    # Multi-model
    model_registry: Any = None

    # R-7 profile gate: lite / standard / full
    profile: str | None = None
    disabled_modules: list[str] = field(default_factory=list)
    # --text-only/--no-mllm escape hatch (#393): pool mode maps it to
    # force_lm (VLM models load as BatchedEngine; vision requests fail
    # loudly instead of silently loading a broken vision tower).
    force_text: bool = False

    def __post_init__(self) -> None:
        # #1492 iron law: refuse a non-loopback bind at construction time so
        # every programmatic path fails before any model load or bind.
        enforce_loopback_bind(self.host)
        explicit_model_dir = self.model_dir is not None
        if self.model_dir is None:
            self.model_dir = str(Path.home() / ".fusion-mlx" / "models")
        if self.settings_dir is None:
            self.settings_dir = str(Path.home() / ".fusion-mlx")
        if self.model_dirs is None:
            # #1758: an explicit --model-dir is per-run intent and wins over
            # the persistent settings list; otherwise adopt settings.json
            # model.model_dirs so secondary directories are discovered.
            if not explicit_model_dir:
                self.model_dirs = _model_dirs_from_settings(self.settings_dir)
            if not self.model_dirs:
                self.model_dirs = [self.model_dir]
            else:
                # mirror admin/settings.py: the first configured root is the
                # primary (download target); keep model_dir in sync.
                self.model_dir = self.model_dirs[0]
        else:
            self.model_dirs = [d for d in self.model_dirs if str(d).strip()] or [
                self.model_dir
            ]


# Model config loader
def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_model_config() -> dict[str, Any]:
    config = {}
    pkg_config = Path(__file__).parent / "model-config.json"
    if pkg_config.exists():
        try:
            with open(pkg_config, encoding="utf-8") as f:
                config.update(json.load(f))
        except json.JSONDecodeError as e:
            logger.warning(
                f"pkg model-config.json invalid JSON: {e}. Skipping pkg defaults."
            )
        except Exception as e:
            logger.warning(f"Failed to read pkg model-config.json: {e}")

    user_config = Path.home() / ".fusion-mlx" / "model-config.json"
    if user_config.exists():
        try:
            with open(user_config, encoding="utf-8") as f:
                user_data = json.load(f)
            config = _deep_merge(config, user_data)
        except json.JSONDecodeError as e:
            logger.warning(
                f"User model-config.json invalid JSON: {e}. Using pkg defaults only."
            )
        except Exception as e:
            logger.warning(f"Failed to read user model-config.json: {e}")

    if not config:
        return {"aliases": {}, "models": {}}
    return config


_model_config = _load_model_config()
DEFAULT_ALIASES: dict[str, str] = _model_config.get("aliases", {})

# #1663: per-model engine-type overrides from model-config.json
# (``models.<name>.type``). Detection in pool/model_discovery consults
# this before inferring from weights/config, so ImageGen/VideoGen (and
# every other engine kind) can be pinned explicitly.
_MODEL_TYPE_VALUES = frozenset(
    {
        "llm",
        "vlm",
        "embedding",
        "reranker",
        "ner",
        "audio_stt",
        "audio_tts",
        "audio_sts",
        "audio_music",
        "image",
        "image_matting",
        "video",
        "draft",
    }
)


def get_model_type_overrides() -> dict[str, str]:
    overrides: dict[str, str] = {}
    models = _model_config.get("models") or {}
    if not isinstance(models, dict):
        return overrides
    for name, spec in models.items():
        if not isinstance(spec, dict):
            continue
        t = spec.get("type")
        if isinstance(t, str) and t in _MODEL_TYPE_VALUES:
            overrides[name] = t
        elif t is not None:
            logger.warning(
                "model-config.json models.%s.type=%r is not one of %s; "
                "ignoring override",
                name,
                t,
                sorted(_MODEL_TYPE_VALUES),
            )
    return overrides


# Global config singleton
_config: ServerConfig | None = None
# A-P0-3 (#0908 audit): get_config() did check-then-set _config with no lock.
# Two threads (uvicorn worker + probe_fastpath middleware thread) hitting it
# during early startup could both construct a ServerConfig and hand the loser
# to a route while _sync_config() wrote api_key onto the winner. Mirror the
# _app_init_lock pattern (server.py:218) — threading.Lock + double-check.
_config_lock = threading.Lock()


def get_config() -> ServerConfig:
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                _config = ServerConfig()
    return _config


def reset_config() -> ServerConfig:
    global _config
    with _config_lock:
        _config = ServerConfig()
    return _config
