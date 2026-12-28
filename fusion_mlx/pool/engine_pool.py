# SPDX-License-Identifier: Apache-2.0
"""
Engine pool for FusionMLX multi-model serving.

This module manages multiple model engines with LRU-based eviction
when memory limits are exceeded. It supports:

- Pre-load memory checking to ensure models fit before loading
- LRU eviction of least recently used models
- Model pinning to keep specific models always loaded
- BatchedEngine for all LLM models (continuous batching)
"""

from __future__ import annotations

import asyncio
import gc
import inspect
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..engines.base import BaseEngine
    from ..engines.batched import BatchedEngine  # noqa: F401
    from ..engines.embedding import EmbeddingEngine  # noqa: F401
    from ..engines.image_gen import ImageGenEngine  # noqa: F401
    from ..engines.matting import MattingEngine  # noqa: F401
    from ..engines.music import MusicGenEngine  # noqa: F401
    from ..engines.ner import NEREngine  # noqa: F401
    from ..engines.reranker import RerankerEngine  # noqa: F401
    from ..engines.sts import STSEngine  # noqa: F401
    from ..engines.stt import STTEngine  # noqa: F401
    from ..engines.tts import TTSEngine  # noqa: F401
    from ..engines.video import VideoGenEngine  # noqa: F401
    from ..engines.vlm import VLMBatchedEngine  # noqa: F401
    from ..runtime.diffusion_lane import DiffusionEngine  # noqa: F401
    from .model_settings import ModelSettingsManager  # noqa: F401

import mlx.core as mx

from ..engine_core import get_mlx_executor
from ..exceptions import (
    AdapterPathError,
    EngineDisabledError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
)
from ..scheduler import SchedulerConfig
from ..scheduler._contention import pool_shared, set_pool_shared
from ..utils.proc_memory import get_phys_footprint
from .execution_identity import (
    ExecutionIdentity,
    ExecutionIdentityMismatch,
    ExpectedExecutionIdentity,
    adapter_sha256,
    canonical_model_identity,
    new_engine_generation,
)
from .lock_order import TrackedAsyncLock, TrackedThreadLock
from .model_discovery import DiscoveredModel, discover_models, format_size

logger = logging.getLogger(__name__)

# #1354 H12: a model evicted within this window is only picked again when no
# other idle candidate exists. Preference, not a hard gate — admission must
# still be able to reclaim the only evictable model rather than fail with 507.
_EVICTION_COOLDOWN_S = 5.0

# Audit M16: per-model KV admission headroom scales with the incoming
# checkpoint footprint (see _kv_admission_headroom).
_KV_HEADROOM_MODEL_FRACTION = 0.25
_KV_HEADROOM_FLOOR_BYTES = 512 * 1024**2


_LAZY_ENGINE_CLASSES: dict[str, tuple[str, str]] = {
    "BatchedEngine": ("fusion_mlx.engines.batched", "BatchedEngine"),
    "VLMBatchedEngine": ("fusion_mlx.engines.vlm", "VLMBatchedEngine"),
    "EmbeddingEngine": ("fusion_mlx.engines.embedding", "EmbeddingEngine"),
    "RerankerEngine": ("fusion_mlx.engines.reranker", "RerankerEngine"),
    "NEREngine": ("fusion_mlx.engines.ner", "NEREngine"),
    "STTEngine": ("fusion_mlx.engines.stt", "STTEngine"),
    "TTSEngine": ("fusion_mlx.engines.tts", "TTSEngine"),
    "STSEngine": ("fusion_mlx.engines.sts", "STSEngine"),
    "MusicGenEngine": ("fusion_mlx.engines.music", "MusicGenEngine"),
    "ImageGenEngine": ("fusion_mlx.engines.image_gen", "ImageGenEngine"),
    "MattingEngine": ("fusion_mlx.engines.matting", "MattingEngine"),
    "VideoGenEngine": ("fusion_mlx.engines.video", "VideoGenEngine"),
}


def __getattr__(name: str):
    entry = _LAZY_ENGINE_CLASSES.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    submod, attr = entry
    mod = importlib.import_module(submod)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


@dataclass
class EngineEntry:
    """Per-model state in the engine pool."""

    model_id: str  # Directory name (e.g., "llama-3b")
    model_path: str  # Full path to model directory
    model_type: Literal[
        "llm",
        "vlm",
        "embedding",
        "reranker",
        "ner",
        "audio_stt",
        "audio_tts",
        "audio_sts",
        "image",
        "video",
    ]  # Model type
    engine_type: Literal[
        "batched",
        "simple",
        "embedding",
        "reranker",
        "ner",
        "vlm",
        "audio_stt",
        "audio_tts",
        "audio_sts",
        "image_gen",
        "video_gen",
    ]  # Engine type to use
    estimated_size: int  # Pre-calculated from safetensors (bytes)
    actual_size: int | None = None  # Observed process-memory delta after load settles
    # #355: last measured load footprint, persists across unload (unlike
    # actual_size, which is reset to None on async unload for display
    # accuracy). Fed back into the admission projection so a model whose
    # real load footprint exceeds its weights-only estimate is admitted
    # against its observed size on reload, not the underestimate.
    last_observed_size: int | None = None
    config_model_type: str = (
        ""  # Raw model_type from config.json (e.g., "deepseekocr_2")
    )
    thinking_default: bool | None = (
        None  # True if model thinks by default, False if not, None if unknown
    )
    preserve_thinking_default: bool | None = (
        None  # True when template supports preserve_thinking (Qwen 3.6+)
    )
    model_context_length: int | None = (
        None  # Declared context length from config.json (None if unknown)
    )
    source_type: str = "local"
    source_repo_id: str | None = None
    # #1592: set on alias entries created by the single-model boot path
    # (server._load_single_model registers the operator-visible name under
    # the SAME engine object as the canonical registry key). Alias entries
    # exist for request routing only — they must not surface as separate
    # loaded models in /health, /v1/models stats, or memory-tier rows, or
    # every per-model metric series doubles.
    alias_of: str = ""
    engine: (
        BaseEngine
        | EmbeddingEngine
        | RerankerEngine
        | NEREngine
        | STTEngine
        | STSEngine
        | TTSEngine
        | MusicGenEngine
        | VideoGenEngine
        | None
    ) = None  # Loaded engine instance
    last_access: float = 0.0  # Timestamp for LRU (0 if never loaded)
    # #1296: wall-clock time the engine was attached, for the monitor
    # residency column. 0 = unknown (loaded before this field existed).
    loaded_at: float = 0.0
    is_loading: bool = False  # Prevent concurrent loads
    is_unloading: bool = (
        False  # P1-4: lockless unload in progress; block fast-path service
    )
    # #1354 H12: number of teardowns that have claimed this entry (mutated
    # only under EnginePool._lock). Unlike is_unloading, this cannot be left
    # stranded by a cancelled teardown, so a stranded flag stays recoverable.
    unloading_count: int = 0
    # #1354 H12: monotonic timestamp of the last eviction. Used only as an
    # LRU tiebreak so an evicted-then-reloaded model is not immediately
    # picked again while another idle candidate exists.
    last_evicted_at: float = 0.0
    loading_started_at: float | None = None  # Timestamp when current load started
    loading_event: asyncio.Event | None = None  # Signaled when loading completes
    is_pinned: bool = False  # Never evict if True
    priority_tier: str = "P0_DYNAMIC"  # P0_NEVER_EVICT | P0_DYNAMIC | P1_TDM
    abort_loading: bool = False  # Set by memory enforcer to abort in-progress load
    last_load_failed: bool = (
        False  # E-19 (#811): last load raised; waiters fast-fail, don't retry
    )
    in_use: int = 0  # in-flight acquire/use lease count; never evict while > 0
    abort_requested: bool = False  # Set under hard pressure for leased requests
    pending_unload_reason: str | None = None  # Unload as soon as leases/activity drain
    ane_pinned: bool = False  # P0 ANE旁路: ANE权重常驻engine不被普通LRU逐出
    runtime_settings_signature: tuple[tuple[str, str], ...] | None = None
    adapter_path: str | None = None  # LoRA adapter path for derived adapter entries
    base_model_id: str | None = None  # Base model_id for derived adapter entries
    # #2018 (review I2): digest of the adapter bytes the derived engine's
    # weights were actually built from, snapshotted in the load block
    # before construction reads the path. Proves what the engine executes
    # even after the file is rewritten (A->B->A same-path attack).
    adapter_sha256_loaded: str = ""
    # #2018: opaque per-attach engine generation token. Assigned on every
    # successful engine attach, cleared on every detach. Identity capture
    # uses it to detect a replaced/unloaded engine between acquisition and
    # capture.
    generation: str = ""


@dataclass
class UnloadResult:
    # #1351: unload_engine_async used to return None on every path, so a
    # deferred (leased engine) or missing-entry unload was indistinguishable
    # from a real teardown and every caller reported success. status is one of
    # "unloaded" (engine detached), "deferred" (leased, pending unload armed),
    # "not_loaded" (no entry or no engine attached).
    status: str
    model_id: str
    reason: str | None = None
    freed_bytes: int | None = None

    @property
    def unloaded(self) -> bool:
        return self.status == "unloaded"


def _mark_pool_shared_if_multi(entries) -> None:
    # #contention-pool: once two engines are resident this process shares the
    # GPU among them for the rest of its life, so decode jitter can no longer
    # be attributed to an external process — silence the per-scheduler
    # contention warning for good.
    if pool_shared():
        return
    resident = sum(1 for e in entries.values() if e.engine is not None)
    if resident >= 2:
        set_pool_shared(True)
        logger.info(
            "pool: %d resident engines share this GPU — external GPU "
            "contention warnings disabled",
            resident,
        )


class EnginePool:
    """
    Manages multiple model engines with LRU-based memory management.

    Features:
    - Pre-load memory checking (evict before load, not after)
    - LRU eviction when memory limit is exceeded
    - Model pinning to prevent eviction
    - Automatic engine type selection based on model type
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig | None = None,
        profile: object | None = None,
        force_text: bool = False,
        default_trust_remote_code: bool = False,
    ):
        """
        Initialize the engine pool.

        Args:
            scheduler_config: Configuration for BatchedEngine schedulers
            profile: ServerProfile (R-7) gating modalities at load time
            force_text: --text-only/--no-mllm (#393) — load VLM-family
                models as text-only BatchedEngine; vision requests fail
            default_trust_remote_code: pool-wide fallback for repos with
                custom modeling code when a model has no per-model admin
                setting (serve --trust-remote-code)

        Note:
            Pre-load admission consults `enforcer.get_final_ceiling()` via
            the `_get_final_ceiling` callback set by `server.init_server()`.
            Until the callback is wired up the pool admits unconditionally.
        """
        self._entries: dict[str, EngineEntry] = {}
        # #1190: debug-gated lock-order tracking (FUSION_MLX_LOCK_DEBUG);
        # TrackedAsyncLock subclasses asyncio.Lock so callers are unchanged.
        self._lock = TrackedAsyncLock("pool.main")
        # P3 (#811): guards is_pinned writes from a sync/threadpool caller
        # against in-flight unload reads on the event-loop thread.
        self._pinned_lock = TrackedThreadLock("pool.pinned")
        # AS-12 (#0907 audit): guards _merge_discovered on the SYNC discover
        # path (discover_models) so a threadpool/admin caller mutating
        # _entries cannot race the event-loop's async
        # discover_models_async/get_engine/enforcer iteration of _entries.
        # The async path is already serialized by self._lock (asyncio.Lock);
        # this threading.Lock covers the remaining sync entry point.
        self._discover_sync_lock = TrackedThreadLock("pool.discover_sync")
        self._current_model_memory = 0
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._process_memory_enforcer: object | None = None  # Set by server
        self._get_final_ceiling: object | None = None  # Set by server
        self._settings_manager: object | None = None  # Set by server
        # RC-3 (#811 audit 0906): invoked from _detach_engine on EVERY unload
        # path (LRU eviction, admin unload, manual unload_model, TTL). The
        # Server registers a callback that drops its engine_cores reference so
        # a stale AsyncEngineCore (holding MLX weights) is not leaked when the
        # pool evicts a model without going through Server.unload_model.
        self._on_engine_detached: object | None = None  # Set by server
        self._suppress_ttl: bool = False  # Suppress TTL during benchmarks
        # P-7: runtime per-model TTL overrides (e.g. ollama keep_alive
        # duration). Consulted before settings/global/default in both
        # _resolve_effective_ttl and check_ttl_expirations.
        self._ttl_overrides: dict[str, float] = {}
        self._max_adapter_engines: int = int(
            os.getenv("FUSION_MAX_ADAPTER_ENGINES", "4")
        )
        self._allowed_adapter_dirs: list[str] = self._resolve_allowed_adapter_dirs()
        # Issue #389: in-place LoRA swap. When enabled, a request carrying an
        # adapter reuses the resident base engine and swaps the LoRA in place
        # (mlx_lm load_adapters/remove_lora_layers) instead of materializing a
        # derived engine that reloads the full base. One adapter active per
        # base at a time -> per-base lock serializes the apply->infer->restore
        # window. Default OFF (existing per-adapter-engine behavior preserved).
        self._inplace_swap: bool = (
            os.getenv("FUSION_LORA_INPLACE_SWAP", "0").strip() == "1"
        )
        # #1982: opt-in delta cache never owns a base model. The first
        # prefetch enables it only for the same base, preserving legacy
        # acquire behavior until a caller explicitly requests prefetching.
        self._adapter_delta_pool = None
        self._adapter_swap_locks: dict[str, asyncio.Lock] = {}
        self._active_swap: dict[str, object] = {}
        self._load_seconds_per_gb_ema: float | None = None
        self._load_time_observations: int = 0
        # #819 (audit A-8): per-model is_loading only serializes loads of the
        # SAME model; different models load concurrently and a burst of N
        # distinct load_model calls fans out N simultaneous MLX weight
        # loads → load-storm OOM. A global asyncio.Semaphore caps the total
        # concurrent loads process-wide. Default 1 (fully serial) is the
        # conservative choice on Apple Silicon where a single load saturates
        # memory bandwidth; raise via FUSION_MAX_CONCURRENT_LOADS to allow
        # parallel loads on machines with headroom.
        self._max_concurrent_loads = max(
            1, int(os.getenv("FUSION_MAX_CONCURRENT_LOADS", "1"))
        )
        self._load_semaphore = asyncio.Semaphore(self._max_concurrent_loads)
        # R-7: profile gate — disabled modalities raise EngineDisabledError
        # at load time (loud 503, not silent skip).
        self._profile = profile
        # --text-only (#393): pool-wide force_lm flip for VLM-family models.
        self._force_text = force_text
        self._default_trust_remote_code = bool(default_trust_remote_code)
        self.configure_hot_cache_budget()

    @property
    def current_model_memory(self) -> int:
        """Current memory used by loaded models in bytes."""
        return self._current_model_memory

    def configure_hot_cache_budget(self) -> None:
        """Ensure loaded schedulers share one process-wide hot cache budget."""
        hot_max = int(getattr(self._scheduler_config, "hot_cache_max_size", 0) or 0)
        if hot_max <= 0:
            self._scheduler_config.hot_cache_budget = None
            return

        current = getattr(self._scheduler_config, "hot_cache_budget", None)
        if current is not None and getattr(current, "max_bytes", None) == hot_max:
            return

        from ..cache.paged_ssd_cache import SharedHotCacheBudget

        self._scheduler_config.hot_cache_budget = SharedHotCacheBudget(hot_max)

    def _current_ceiling(self) -> int:
        """Resolve the current memory ceiling via the enforcer callback.

        Returns 0 when no callback is wired up (treated by callers as
        "no limit").
        """
        cb = self._get_final_ceiling
        if cb is None:
            return 0
        try:
            return int(cb())
        except Exception:  # noqa: BLE001
            # FT-P3-1 (#0907 audit): a 0 return is treated by callers as
            # "no limit", so an exception here lets one model load slip past
            # the memory guard. Surface it loudly + tick the degradation
            # metric so an operator can alert on the bypass rate.
            logger.warning(
                "admission ceiling callback raised %s; preload admission "
                "treats ceiling as 0 (no limit) for this check — memory "
                "guard bypassed for one load",
                type(cb).__name__,
                exc_info=True,
            )
            try:
                from ..middleware.degradation_metrics import (
                    record_admission_ceiling_error,
                )

                record_admission_ceiling_error()
            except Exception:  # noqa: BLE001
                logger.debug("degradation metric record failed", exc_info=True)
            return 0

    def _kv_admission_headroom(self, model_bytes: int | None = None) -> int:
        # #355: soft KV-cache headroom reserved for the incoming model at
        # admission. estimated_size/last_observed_size capture weights + load
        # overhead but NOT runtime KV-cache + activation growth, which caused
        # admission under-projection. FUSION_MLX_ADMISSION_KV_HEADROOM_GB
        # overrides (float GiB; 0 disables = pre-#355 behavior).
        #
        # Audit M16: the default used to be a model-independent
        # min(max_kv_cache_memory, 2 GiB) — it reserved the same 2 GiB for a
        # 2 GiB 4-bit 4B model as for a 15 GiB 27B model, rejecting loads
        # that fit (small models) while under-reserving large ones. Scale the
        # reservation to the incoming footprint instead: KV + activation
        # growth tracks depth/width, hence weights, roughly linearly.
        env = os.environ.get("FUSION_MLX_ADMISSION_KV_HEADROOM_GB")
        if env is not None:
            try:
                gb = float(env)
            except ValueError:
                logger.warning(
                    "invalid FUSION_MLX_ADMISSION_KV_HEADROOM_GB=%r, using default",
                    env,
                )
            else:
                if gb <= 0:
                    return 0
                return int(gb * 1024**3)
        max_kv = getattr(self._scheduler_config, "max_kv_cache_memory", None) or (
            4 * 1024**3
        )
        cap = min(int(max_kv), 2 * 1024**3)
        if model_bytes is None or model_bytes <= 0:
            return cap
        # Measured ~0.75 GiB short-context KV overhead on a ~3 GiB 4-bit
        # checkpoint => ~25% of weights. Floor keeps a small model's
        # reservation from collapsing to noise; cap keeps a large model from
        # reserving more than the scheduler KV budget.
        scaled = int(model_bytes * _KV_HEADROOM_MODEL_FRACTION)
        return max(min(_KV_HEADROOM_FLOOR_BYTES, cap), min(scaled, cap))

    def _admission_current_usage(self, *, exclude_entry_key: str | None = None) -> int:
        # #779: reconcile the tracked _current_model_memory accumulator with
        # the live Metal/process gauges before admission.
        #
        # The accumulator (incremented on load, decremented on unload) can
        # drift high when a decrement is skipped — e.g. an aborted unload or a
        # cancelled settle barrier exits after _detach_engine set
        # entry.engine = None but before the counter update. A drifted-high
        # accumulator then dominates `max(active, phys, accumulator)` and
        # rejects loads that genuinely fit, surfacing as the false "hard
        # memory pressure but no models loaded" + model_unavailable error in
        # #779.
        #
        # When at least one engine is loaded, live gauges can under-report a
        # resident model (#1623), so the accumulator is trusted. When NO engine
        # is loaded, the accumulator should read ~0; if it reads above the live
        # gauges it is stale drift, and the live gauges (phys_footprint
        # includes IOAccelerator/Metal pages) are the authoritative physical
        # usage. Clamp the accumulator down to the live max in that case and
        # log the correction so drift is observable.
        active_mem = mx.get_active_memory()
        phys = get_phys_footprint()
        live = max(active_mem, phys)
        tracked = self._current_model_memory
        has_loaded = any(e.engine is not None for e in self._entries.values())
        # P1-8: account for in-flight loads whose memory is not yet reflected
        # in _current_model_memory (it is incremented only after the load
        # completes). Without this, two concurrent get_engine for different
        # models both read the same baseline, both pass admission, and both
        # load — overshooting the ceiling and OOMing during prefill. Kept
        # separate from `tracked` so the drift-reconciliation branch below
        # (which clamps a stale accumulator) does not also clamp away a
        # legitimate pending load.
        pending_load_bytes = 0
        for key, e in self._entries.items():
            if key == exclude_entry_key:
                continue
            if e.is_loading and e.engine is None:
                pending_load_bytes += e.last_observed_size or e.estimated_size
        if has_loaded or tracked <= live:
            return max(active_mem, phys, tracked) + pending_load_bytes
        # No engine loaded and the accumulator is above the live gauges: drift.
        logger.warning(
            "admission: stale _current_model_memory=%s above live gauges "
            "(active=%s phys=%s) with no engine loaded; reconciling to live",
            format_size(tracked),
            format_size(active_mem),
            format_size(phys),
        )
        self._current_model_memory = live
        enforcer = self._process_memory_enforcer
        if enforcer is not None:
            enforcer.update_loaded_model_bytes(-int(tracked - live))
        return max(active_mem, phys, live) + pending_load_bytes

    def _purge_pure_caches(self) -> int:
        # #1250: drop pure caches before giving up on admission. Prefix KV
        # blocks, latent caches and boundary snapshots outlive model unloads
        # and can hold tens of GB of wired memory that no LRU victim accounts
        # for. All three degrade to a cache miss when dropped.
        purged = 0
        for model_id, entry in list(self._entries.items()):
            engine = entry.engine
            if engine is None:
                continue
            if self._entry_has_active_requests(entry):
                # block_aware_cache.clear() drops every request table and the
                # paged manager frees those blocks — doing that under a live
                # generation would pull the KV out from under it. Skip busy
                # engines; their caches are not orphaned anyway.
                logger.info(
                    "admission purge: skipping '%s' (active requests)",
                    model_id,
                )
                continue
            core = getattr(getattr(engine, "_engine", None), "engine", None)
            scheduler = getattr(core, "scheduler", None)
            if scheduler is None:
                continue
            cache = getattr(scheduler, "block_aware_cache", None)
            if cache is not None:
                try:
                    n = cache.clear()
                    purged += int(n or 0)
                    logger.info(
                        "admission purge: prefix cache of '%s' cleared (%s entries)",
                        model_id,
                        n,
                    )
                except Exception as exc:
                    logger.warning(
                        "admission purge: prefix cache clear failed for '%s': %s",
                        model_id,
                        exc,
                    )
            store = getattr(scheduler, "_boundary_snapshot_store", None)
            cleanup = getattr(store, "cleanup_all", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception as exc:
                    logger.warning(
                        "admission purge: boundary snapshot cleanup failed for "
                        "'%s': %s",
                        model_id,
                        exc,
                    )
        try:
            from ..cache.latent_cache import clear_all_latent_caches

            latent = clear_all_latent_caches()
            purged += int(latent or 0)
            if latent:
                logger.info("admission purge: %d latent cache entries cleared", latent)
        except Exception as exc:
            logger.debug("admission purge: latent cache clear skipped: %s", exc)
        return purged

    def _admission_breakdown(self) -> str:
        # #1250: attributable per-model footprint + residual process bytes so
        # an admission failure names where the phantom residency comes from.
        parts: list[str] = []
        accounted = 0
        for model_id, entry in list(self._entries.items()):
            if entry.engine is None:
                continue
            size = entry.last_observed_size or entry.estimated_size
            accounted += int(size)
            parts.append(f"{model_id}={format_size(size)}")
        residual = max(0, int(get_phys_footprint()) - accounted)
        parts.append(f"process_residual={format_size(residual)}")
        return ", ".join(parts)

    def _wake_process_memory_enforcer(self, *, active: bool = False) -> None:
        enforcer = self._process_memory_enforcer
        wake = getattr(enforcer, "wake", None) if enforcer is not None else None
        if callable(wake):
            wake(active=active)

    @staticmethod
    def _canonical_signature_value(value: object) -> str:
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, sort_keys=True, separators=(",", ":"))
        return repr(value)

    def _engine_runtime_signature(
        self,
        model_id: str,
        runtime_settings: object | None = None,
        *,
        loaded_engine: object | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        entry = self._entries.get(model_id)
        settings_id = entry.base_model_id if entry and entry.base_model_id else model_id
        settings = runtime_settings
        if settings is None and self._settings_manager is not None:
            get_settings = getattr(self._settings_manager, "get_settings", None)
            if callable(get_settings):
                settings = get_settings(settings_id)
        if settings is None:
            return None

        to_dict = getattr(settings, "to_dict", None)
        data = to_dict() if callable(to_dict) else {}
        is_diffusion = bool(entry and self._entry_is_diffusion_model(entry))
        loaded_engine_name = (
            type(loaded_engine).__name__ if loaded_engine is not None else None
        )

        def has_value(key: str) -> bool:
            value = data.get(key)
            return value is not None and value != ""

        def normalized_index_cache_freq() -> int | None:
            value = data.get("index_cache_freq")
            try:
                freq = int(value) if value is not None else None
            except (TypeError, ValueError):
                return None
            return freq if freq is not None and freq >= 2 else None

        signature: list[tuple[str, str]] = []

        def add(key: str, value: object) -> None:
            signature.append((key, self._canonical_signature_value(value)))

        add("trust_remote_code", bool(data.get("trust_remote_code", False)))
        add("index_cache_freq", normalized_index_cache_freq())

        mtp_active = bool(data.get("mtp_enabled", False))
        add("mtp_enabled", mtp_active)

        turboquant_active = bool(data.get("turboquant_kv_enabled", False))
        add("turboquant_kv_enabled", turboquant_active)
        if turboquant_active:
            add("turboquant_kv_bits", data.get("turboquant_kv_bits", 4))
            add("turboquant_skip_last", data.get("turboquant_skip_last", True))

        specprefill_active = bool(data.get("specprefill_enabled", False)) and has_value(
            "specprefill_draft_model"
        )
        add("specprefill_enabled", specprefill_active)
        if specprefill_active:
            add("specprefill_draft_model", data.get("specprefill_draft_model"))
            add("specprefill_keep_pct", data.get("specprefill_keep_pct", 0.2))
            add("specprefill_threshold", data.get("specprefill_threshold"))

        dflash_active = (
            bool(data.get("dflash_enabled", False))
            and has_value("dflash_draft_model")
            and not is_diffusion
        )
        if loaded_engine_name is not None:
            dflash_active = loaded_engine_name == "DFlashEngine"
        add("dflash_enabled", dflash_active)
        if dflash_active:
            add("dflash_draft_model", data.get("dflash_draft_model"))
            add(
                "dflash_draft_quant_enabled",
                bool(data.get("dflash_draft_quant_enabled", False)),
            )
            if data.get("dflash_draft_quant_enabled", False):
                add(
                    "dflash_draft_quant_weight_bits",
                    data.get("dflash_draft_quant_weight_bits", 4),
                )
                add(
                    "dflash_draft_quant_activation_bits",
                    data.get("dflash_draft_quant_activation_bits", 16),
                )
                add(
                    "dflash_draft_quant_group_size",
                    data.get("dflash_draft_quant_group_size", 64),
                )
            add("dflash_max_ctx", data.get("dflash_max_ctx"))
            add("dflash_in_memory_cache", data.get("dflash_in_memory_cache", True))
            add(
                "dflash_in_memory_cache_max_entries",
                data.get("dflash_in_memory_cache_max_entries", 4),
            )
            add(
                "dflash_in_memory_cache_max_bytes",
                data.get("dflash_in_memory_cache_max_bytes"),
            )
            add("dflash_ssd_cache", bool(data.get("dflash_ssd_cache", False)))
            if data.get("dflash_ssd_cache", False):
                add(
                    "dflash_ssd_cache_max_bytes", data.get("dflash_ssd_cache_max_bytes")
                )
            add("dflash_draft_window_size", data.get("dflash_draft_window_size"))
            add("dflash_draft_sink_size", data.get("dflash_draft_sink_size"))
            add("dflash_verify_mode", data.get("dflash_verify_mode"))

        vlm_mtp_active = bool(data.get("vlm_mtp_enabled", False)) and has_value(
            "vlm_mtp_draft_model"
        )
        if loaded_engine is not None and vlm_mtp_active:
            drafter = getattr(loaded_engine, "vlm_mtp_drafter", None)
            if callable(drafter):
                drafter = drafter()
            vlm_mtp_active = drafter is not None
        add("vlm_mtp_enabled", vlm_mtp_active)
        if vlm_mtp_active:
            add("vlm_mtp_draft_model", data.get("vlm_mtp_draft_model"))
            add("vlm_mtp_draft_block_size", data.get("vlm_mtp_draft_block_size"))

        return tuple(signature)

    def list_models(self) -> list[str]:
        """Return list of all discovered model IDs (loaded or not)."""
        return list(self._entries.keys())

    @property
    def model_count(self) -> int:
        """Total number of discovered models."""
        return len(self._entries)

    @property
    def loaded_model_count(self) -> int:
        """Number of currently loaded models."""
        return sum(1 for e in self._entries.values() if e.engine is not None)

    def _record_eviction(self, reason: str = "lru") -> None:
        # OP-14 (#0907 audit): surface engine-pool unloads as a Prometheus
        # counter so an operator sees eviction frequency + reason on a
        # dashboard (fusion_mlx_engine_evictions_total{reason=...}) instead of
        # digging INFO logs. Best-effort: a metrics recorder failure must never
        # block the eviction path.
        try:
            from ..server_metrics import get_server_metrics

            get_server_metrics().record_engine_eviction(reason)
        except Exception:
            logger.debug("record_engine_eviction('%s') failed", reason, exc_info=True)

    async def apply_embedding_batch_size(self, batch_size: int) -> None:
        """Apply embedding batch size to future and currently loaded embedding engines."""
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("embedding batch size must be > 0")

        async with self._lock:
            self._scheduler_config.embedding_batch_size = batch_size
            # #1190: EmbeddingEngine is a lazy module attr (TYPE_CHECKING +
            # module __getattr__); a bare reference NameErrors when no engine
            # has been loaded yet. Resolve via the same pattern as the load
            # path so test patches on the module attr still take effect.
            _g = globals()
            _EmbeddingEngine = _g.get("EmbeddingEngine") or __getattr__(
                "EmbeddingEngine"
            )
            for entry in list(self._entries.values()):
                engine = entry.engine if entry is not None else None
                if isinstance(engine, _EmbeddingEngine):
                    engine._batch_size = batch_size

    def _scan_models(self, model_dirs: str | list[str]) -> dict[str, DiscoveredModel]:
        # Executor-safe filesystem scan: walks model_dirs and reads each
        # model's config. Pure (no self mutation) so it can run off the
        # event loop via run_in_executor (#59).
        from pathlib import Path

        from .model_discovery import discover_models_from_dirs

        if isinstance(model_dirs, str):
            dirs = [Path(model_dirs)]
        else:
            dirs = [Path(d) for d in model_dirs]

        if len(dirs) == 1:
            return discover_models(dirs[0])
        return discover_models_from_dirs(dirs)

    def _merge_discovered(
        self,
        discovered: dict[str, DiscoveredModel],
        pinned_models: list[str] | None = None,
        *,
        remove_stale: bool = True,
    ) -> None:
        # Mutates self._entries from a scan result. AS-12 (#0907 audit):
        # hold the sync discover lock so a threadpool/admin sync discover
        # cannot race the event-loop's async discover/get_engine/enforcer
        # iterating _entries. The async path also enters here (under
        # self._lock asyncio.Lock) and briefly takes this threading.Lock —
        # ordering is lock-order-stable (asyncio then threading on the loop
        # thread; threading-only on sync callers) so no deadlock.
        with self._discover_sync_lock:
            pinned_set = set(pinned_models or [])

            for model_id, info in discovered.items():
                existing = self._entries.get(model_id)
                if existing is not None and existing.engine is not None:
                    # Loaded model: preserve runtime state, only update pinned flag
                    existing.is_pinned = model_id in pinned_set
                else:
                    # New or unloaded model: create fresh entry
                    self._entries[model_id] = EngineEntry(
                        model_id=model_id,
                        model_path=info.model_path,
                        model_type=info.model_type,
                        engine_type=info.engine_type,
                        estimated_size=info.estimated_size,
                        config_model_type=getattr(info, "config_model_type", ""),
                        thinking_default=getattr(info, "thinking_default", None),
                        preserve_thinking_default=getattr(
                            info, "preserve_thinking_default", None
                        ),
                        model_context_length=getattr(
                            info, "model_context_length", None
                        ),
                        source_type=getattr(info, "source_type", "local"),
                        source_repo_id=getattr(info, "source_repo_id", None),
                        is_pinned=model_id in pinned_set,
                    )

                if model_id in pinned_set:
                    logger.info(f"Pinned model: {model_id}")

            # Remove entries no longer discovered and not loaded.
            # P1-10/RT-04 (#0910 audit): snapshot _entries with list()
            # before iterating — the async path can insert new entries
            # under a different lock, causing "dict changed size during
            # iteration" RuntimeError.
            # #1316: a one-root registration scan passes remove_stale=False —
            # its discovered set covers a single root, so the sweep would drop
            # every unloaded model that lives anywhere else.
            discovered_ids = set(discovered.keys())
            stale = (
                [
                    mid
                    for mid in list(self._entries)
                    if mid not in discovered_ids and self._entries[mid].engine is None
                ]
                if remove_stale
                else []
            )
            for mid in stale:
                del self._entries[mid]
                # #1027: clean per-base swap-lock + enforcer eviction state.
                self._cleanup_adapter_swap_state(mid)

            # Warn about pinned models not found
            found_models = set(self._entries.keys())
            for model_id in pinned_set:
                if model_id not in found_models:
                    logger.warning(f"Pinned model not found: {model_id}")

            logger.info(f"Discovered {len(self._entries)} models")

    def discover_models(
        self, model_dirs: str | list[str], pinned_models: list[str] | None = None
    ) -> None:
        # Synchronous discover: scan + merge in one call (back-compat for
        # sync callers and tests). Async callers should use
        # discover_models_async to avoid blocking the event loop (#59).
        # AS-12 (#0907 audit): _merge_discovered now takes
        # _discover_sync_lock so this sync path is race-safe vs the
        # event-loop's async mutations of _entries.
        discovered = self._scan_models(model_dirs)
        self._merge_discovered(discovered, pinned_models)

    async def discover_models_async(
        self, model_dirs: str | list[str], pinned_models: list[str] | None = None
    ) -> None:
        # Non-blocking discover: run the filesystem scan in an executor so
        # the event loop stays responsive, then merge on the loop thread.
        # Lock the merge to prevent concurrent discover_models_async calls
        # from racing on self._entries mutation (#59).
        loop = asyncio.get_running_loop()
        discovered = await loop.run_in_executor(None, self._scan_models, model_dirs)
        async with self._lock:
            self._merge_discovered(discovered, pinned_models)

    _MODEL_TYPE_TO_ENGINE: dict[str, str] = {
        "llm": "batched",
        "vlm": "vlm",
        "embedding": "embedding",
        "reranker": "reranker",
        "ner": "ner",
        "audio_stt": "audio_stt",
        "audio_tts": "audio_tts",
        "audio_sts": "audio_sts",
        "audio_music": "audio_music",
        "image": "image_gen",
        "image_matting": "image_matting",
        "video": "video_gen",
        # #1260: draft checkpoints are discovered/annotated but refused at
        # get_engine — no standalone serving.
        "draft": "draft",
        "ti2v": "video_gen",
        # SkyReels-V3 分支类型 (fix #127)
        "r2v_14b": "video_gen",
        "a2v_19b": "video_gen",
        "v2v_14b": "video_gen",
        # DiffusionGemma block-canvas text model (issue #256)
        "diffusion_gemma": "diffusion",
    }

    def apply_settings_overrides(self, settings_manager: ModelSettingsManager) -> None:
        """Apply model_type_override from persisted settings to discovered entries."""
        for model_id, entry in self._entries.items():
            settings = settings_manager.get_settings(model_id)
            if settings.model_type_override:
                entry.model_type = settings.model_type_override
                entry.engine_type = self._MODEL_TYPE_TO_ENGINE.get(
                    settings.model_type_override, "batched"
                )
                logger.info(
                    f"Applied model_type override for {model_id}: "
                    f"type={entry.model_type}, engine={entry.engine_type}"
                )

    def get_model_ids(self) -> list[str]:
        """Get list of all discovered model IDs."""
        return list(self._entries.keys())

    def get_loaded_model_ids(self) -> list[str]:
        """Get list of currently loaded model IDs.

        #1592: alias entries (alias_of set) share the canonical entry's
        engine object — reporting both would list one loaded model twice
        and double its metric series.
        """
        return [
            mid
            for mid, e in self._entries.items()
            if e.engine is not None and not e.alias_of
        ]

    def get_entry(self, model_id: str) -> EngineEntry | None:
        """Get entry for a specific model, or None if not found."""
        return self._entries.get(model_id)

    async def remove_entry(self, model_id: str) -> EngineEntry | None:
        # AS-6 (#0907 audit): admin modules (hf_download, fine_tune) reached
        # into `engine_pool._entries.pop()` without the asyncio.Lock, racing
        # concurrent get_engine/release_engine/enforcer iteration. Route
        # destructive entry removal through this locked accessor so the
        # dict mutation is serialized with the rest of the pool.
        async with self._lock:
            entry = self._entries.pop(model_id, None)
        if entry is not None:
            logger.info("remove_entry: removed '%s' from pool (AS-6)", model_id)
        else:
            logger.debug("remove_entry: '%s' not present", model_id)
        return entry

    def get_entries_snapshot(self) -> list[tuple[str, EngineEntry]]:
        # Sync discovery can mutate entries from a worker thread. Retry a
        # failed copy, then fail closed rather than expose a partial view.
        for _ in range(3):
            try:
                return list(self._entries.items())
            except RuntimeError:
                continue
        raise RuntimeError("engine pool entry snapshot remained unstable")

    async def iter_entries(self) -> list[tuple[str, EngineEntry]]:
        # AS-6 (#0907 audit): admin modules iterated `pool._entries.items()`
        # without the lock, racing mutation. Return a point-in-time snapshot
        # copy under the lock so callers cannot hit
        # `dictionary changed size during iteration`.
        async with self._lock:
            return list(self._entries.items())

    # ENG-03 (#0909 audit): public accessors for private attributes that
    # server.py previously reached into directly. Exposing typed setters
    # keeps the wiring contract explicit and lets the pool validate inputs.
    @property
    def process_memory_enforcer(self):
        return self._process_memory_enforcer

    def set_process_memory_enforcer(self, enforcer) -> None:
        self._process_memory_enforcer = enforcer

    def set_final_ceiling_callback(self, cb) -> None:
        self._get_final_ceiling = cb

    def set_engine_detached_callback(self, cb) -> None:
        self._on_engine_detached = cb

    @property
    def settings_manager(self):
        return self._settings_manager

    def set_settings_manager(self, manager) -> None:
        self._settings_manager = manager

    def media_admission_slot(self):
        # #1452: serializes admit_media_job + the caller's reservation
        # register as one atomic unit on the event loop. Two concurrent
        # admissions otherwise both pass the projection check before either
        # registers its reservation, re-oversubscribing the ceiling. Lazy
        # init so minimal stand-in pools (tests) work unchanged.
        lock = getattr(self, "_media_admit_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._media_admit_lock = lock
        return lock

    async def admit_media_job(
        self,
        required_bytes: int,
        exclude_model_id: str | None = None,
        kind: str = "image",
    ) -> bool:
        # OP-901 (C): memory admission gate for media (image/video) jobs.
        # Media generation competes with loaded LLMs for the same Metal wired
        # budget; without this gate a four-view image job drives the process
        # into EXC_BAD_ACCESS (wired exhaustion) and takes the LLM down with
        # it. This evicts LRU non-pinned LLM models until
        # current_usage + required_bytes <= ceiling, mirroring the LLM
        # pre-load admission loop (line ~1442) but with the "incoming" being
        # a transient media job rather than a model load.
        #
        # P0 ANE旁路扩展: kind="ane" 把ANE权重常驻纳入current, ceiling
        # 取min(process_ceiling, ane_memory_budget); kind="kernel" 走image
        # 路径(required含自定义内核threadgroup mem). 默认kind="image"行为
        # 完全不变, 现有image_gen调用无需改.
        #
        # Returns True if the headroom fits (possibly after eviction), False
        # if no evictable model can close the gap (caller raises 507).
        ceiling = self._current_ceiling()
        if ceiling <= 0 or required_bytes <= 0:
            # No ceiling wired (enforcer disabled) or nothing to reserve.
            return True
        if kind == "ane":
            enforcer = self._process_memory_enforcer
            if enforcer is not None:
                ane_budget = enforcer.get_ane_memory_budget()
                if ane_budget > 0:
                    ceiling = min(ceiling, ane_budget)
        evicted = 0
        caches_purged = False
        for _ in range(20):
            current = self._admission_current_usage(exclude_entry_key=exclude_model_id)
            # #1452: stack outstanding media reservations onto the projection.
            # Each admitted media job registers its budget with the enforcer;
            # without this, N concurrent jobs each saw the same `current` and
            # each passed `current + required <= ceiling` — 3x57GB admitted
            # against a 120GB ceiling, all dying in Metal GPU-timeout. ANE
            # admissions are excluded: media jobs draw from the GPU process
            # ceiling, not the separate ANE budget.
            if kind != "ane":
                enforcer = self._process_memory_enforcer
                if enforcer is not None:
                    current += enforcer.get_media_reservation_bytes()
            if kind == "ane":
                enforcer = self._process_memory_enforcer
                if enforcer is not None:
                    current += enforcer.get_ane_resident_bytes()
            projected = current + required_bytes
            if projected <= ceiling:
                logger.info(
                    "%s admission ok: projected=%s ceiling=%s "
                    "(current=%s required=%s evicted=%d)",
                    kind,
                    format_size(projected),
                    format_size(ceiling),
                    format_size(current),
                    format_size(required_bytes),
                    evicted,
                )
                return True
            # #1354 H12: claim under the lock so a concurrent admission loop
            # cannot select the same victim for a second teardown.
            victim = await self._claim_lru_victim()
            if victim is None:
                # #1250: KV/prefix-cache bytes outlive the model that owned
                # them, so the projection can stay above the ceiling with no
                # evictable LLM left ("phantom residency"). Those caches are
                # pure — dropping them degrades to a later cache miss — so
                # purge once and re-project before failing the job with 507.
                if not caches_purged:
                    caches_purged = True
                    purged = self._purge_pure_caches()
                    if purged:
                        logger.info(
                            "%s admission: projected=%s still above ceiling=%s "
                            "with no evictable model; purged %d cache entries "
                            "and re-projecting",
                            kind,
                            format_size(projected),
                            format_size(ceiling),
                            purged,
                        )
                        continue
                logger.warning(
                    "%s admission FAILED: projected=%s ceiling=%s, "
                    "no evictable LLM model (%d evicted, gap=%s, "
                    "breakdown=%s)",
                    kind,
                    format_size(projected),
                    format_size(ceiling),
                    evicted,
                    format_size(projected - ceiling),
                    self._admission_breakdown(),
                )
                return False
            logger.info(
                "%s admission: evicting '%s' to fit job "
                "(projected=%s > ceiling=%s, required=%s)",
                kind,
                victim,
                format_size(projected),
                format_size(ceiling),
                format_size(required_bytes),
            )
            self._record_eviction("media_admission")
            await self.unload_engine_async(victim, _marker_already_set=True)
            evicted += 1
        return False

    @property
    def loading_count(self) -> int:
        # ENG-03: replaces server.py's direct iteration over _entries to
        # count is_loading entries. Snapshot under the discover lock to
        # avoid racing discover_models.
        with self._discover_sync_lock:
            return sum(
                1 for e in self._entries.values() if getattr(e, "is_loading", False)
            )

    def set_pinned(self, model_id: str, pinned: bool) -> bool:
        """
        Set the pinned status for a model.

        Args:
            model_id: The model ID to update
            pinned: Whether to pin (True) or unpin (False) the model

        Returns:
            True if successful, False if model not found.

        P3 (#811): this mutates ``entry.is_pinned`` without the pool's
        ``asyncio.Lock`` that the unload/eviction paths hold when they
        READ ``is_pinned`` (release_engine, unload_if_idle_unpinned). All
        current callers run on the event-loop thread (async routes +
        startup), so the bool write is GIL-atomic and cannot interleave
        inside a locked unload block (no await between the is_pinned
        check and the detach decision). The ``_pinned_lock`` guards the
        write for a future threadpool/sync caller so a pin toggle from a
        worker thread cannot tear against an in-flight unload on the
        loop thread. The async readers do NOT take this lock (they hold
        ``self._lock`` and run on the same thread); if a real second
        thread is ever added, also take ``_pinned_lock`` around their
        is_pinned reads.
        """
        with self._pinned_lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return False
            entry.is_pinned = pinned
            return True

    _VALID_TIERS = frozenset({"P0_NEVER_EVICT", "P0_DYNAMIC", "P1_TDM"})

    def pin_model(self, model_id: str, tier: str = "P0_NEVER_EVICT") -> bool:
        if tier not in self._VALID_TIERS:
            logger.warning(
                "pin_model: invalid tier %r (valid: %s)", tier, self._VALID_TIERS
            )
            return False
        with self._pinned_lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return False
            entry.priority_tier = tier
            entry.is_pinned = tier == "P0_NEVER_EVICT"
            logger.info(
                "pin_model: %s tier=%s pinned=%s", model_id, tier, entry.is_pinned
            )
            return True

    def get_memory_tiers(self) -> dict[str, list[dict]]:
        rows: dict[str, list[dict]] = {"P0": [], "P1": []}
        now = time.time()
        # Audit L34: snapshot under the discover lock — discover_models
        # inserts entries from another thread and a concurrent resize can
        # raise RuntimeError mid-iteration.
        with self._discover_sync_lock:
            entries = list(self._entries.items())
        for mid, ent in entries:
            # #1592: alias entries share the canonical entry's engine —
            # listing them would show a phantom second resident row.
            if ent.alias_of:
                continue
            tier = ent.priority_tier or "P0_DYNAMIC"
            bucket = "P0" if tier.startswith("P0") else "P1"
            est_mb = max((ent.actual_size or ent.estimated_size or 0), 0) // (
                1024 * 1024
            )
            if ent.engine is None:
                rows[bucket].append(
                    {
                        "model": mid,
                        "tier": tier,
                        "mb": 0,
                        "estimated_mb": est_mb,
                        "pinned": ent.is_pinned,
                        "in_use": ent.in_use,
                        "loaded": False,
                        "status": "swapped_to_ssd" if tier == "P1_TDM" else "unloaded",
                    }
                )
                continue
            idle_secs = now - ent.last_access if ent.last_access > 0 else 0
            status = "active"
            if tier == "P1_TDM" and idle_secs > self._tdm_ttl_secs:
                status = "idle_over_ttl"
            rows[bucket].append(
                {
                    "model": mid,
                    "tier": tier,
                    "mb": est_mb,
                    "estimated_mb": est_mb,
                    "pinned": ent.is_pinned,
                    "in_use": ent.in_use,
                    "loaded": True,
                    "idle_secs": round(idle_secs, 1),
                    "status": status,
                }
            )
        return rows

    _tdm_ttl_secs: float = 300.0

    def set_tdm_ttl(self, secs: float) -> None:
        self._tdm_ttl_secs = max(0.0, float(secs))
        logger.info("TDM TTL set to %.1fs", self._tdm_ttl_secs)

    async def swap_idle_tdm_models(self) -> int:
        now = time.time()
        swapped = 0
        # Audit L34: snapshot under the lock, then release before the awaits
        # below (unload_engine_async takes the async pool lock).
        with self._discover_sync_lock:
            snapshot = list(self._entries.items())
        for mid, ent in snapshot:
            if ent.engine is None or ent.is_pinned:
                continue
            tier = getattr(ent, "priority_tier", "P0_DYNAMIC") or "P0_DYNAMIC"
            if tier != "P1_TDM":
                continue
            if ent.in_use > 0:
                continue
            idle_secs = now - ent.last_access if ent.last_access > 0 else 0
            if idle_secs > self._tdm_ttl_secs:
                logger.info(
                    "TDM swap: '%s' idle %.1fs > TTL %.1fs, unloading to cold",
                    mid,
                    idle_secs,
                    self._tdm_ttl_secs,
                )
                try:
                    await self.unload_engine_async(mid, with_settle=False)
                    swapped += 1
                except Exception:
                    logger.exception("TDM swap unload failed for '%s'", mid)
        return swapped

    # #1170: tier-level memory budgets. PRD laya-mlx-2-fusion-mlx-1010 §A6
    # requires laya ~1GB reserved (P0_NEVER_EVICT), fusion-mlx LLM 60-80GB
    # dynamic paging window (P0_DYNAMIC), Diffusion 20-30GB cap (P1_TDM).
    # estimated_size is tracked per entry; these budgets enforce a ceiling
    # per tier so a P1 diffusion load cannot crowd out P0 LLM residency.
    # Budgets are 0 = unbounded (back-compat default).
    _tier_budgets_bytes: dict[str, int] = {
        "P0": 0,
        "P1": 0,
    }

    def set_tier_budget(self, tier: str, bytes_: int) -> bool:
        key = "P0" if tier.startswith("P0") else "P1" if tier.startswith("P1") else None
        if key is None:
            logger.warning("set_tier_budget: invalid tier %r", tier)
            return False
        self._tier_budgets_bytes[key] = max(0, int(bytes_))
        logger.info(
            "Tier budget set: %s = %.2fGB", key, self._tier_budgets_bytes[key] / 1024**3
        )
        return True

    def tier_resident_bytes(self) -> dict[str, int]:
        # Sum actual/estimated size of loaded engines per tier bucket.
        out = {"P0": 0, "P1": 0}
        for ent in self._entries.values():
            if ent.engine is None:
                continue
            tier = ent.priority_tier or "P0_DYNAMIC"
            key = "P0" if tier.startswith("P0") else "P1"
            size = ent.actual_size or ent.estimated_size or 0
            out[key] += size
        return out

    def check_tier_budget(self, tier: str, incoming_bytes: int) -> tuple[bool, str]:
        # #1170 gap 2: before loading a model, check its tier budget. Returns
        # (ok, reason). If the tier budget is 0 (unbounded, the default),
        # always ok. P0_NEVER_EVICT models bypass the check (pinned, reserved).
        if tier == "P0_NEVER_EVICT":
            return True, "pinned-bypass"
        key = "P0" if tier.startswith("P0") else "P1"
        budget = self._tier_budgets_bytes.get(key, 0)
        if budget <= 0:
            return True, "unbounded"
        resident = self.tier_resident_bytes().get(key, 0)
        if resident + incoming_bytes > budget:
            return False, (
                f"{key} tier budget exceeded: resident={resident / 1024**3:.2f}GB "
                f"+ incoming={incoming_bytes / 1024**3:.2f}GB > "
                f"budget={budget / 1024**3:.2f}GB"
            )
        return True, "ok"

    def _case_insensitive_entry_match(self, name: str) -> str | None:
        """Find a model entry matching *name* case-insensitively.

        Returns the actual model_id if found, None otherwise.
        """
        lower = name.lower()
        for mid in self._entries:
            if mid.lower() == lower:
                return mid
        return None

    def resolve_model_id(self, model_id_or_alias: str, settings_manager) -> str:
        """Resolve a model alias to its actual model_id (directory name).

        Tries exact match in _entries first, then case-insensitive match,
        then scans model settings for alias match. If those fail and input
        contains a provider prefix (e.g. "fusion-mlx/my-model"), strips the prefix
        and retries. Returns the original string if no match found.
        """
        if model_id_or_alias in self._entries:
            return model_id_or_alias

        # Case-insensitive fallback
        ci_match = self._case_insensitive_entry_match(model_id_or_alias)
        if ci_match is not None:
            return ci_match

        all_settings = None
        if settings_manager is not None:
            all_settings = settings_manager.get_all_settings()
            for mid, ms in all_settings.items():
                if ms.model_alias and ms.model_alias == model_id_or_alias:
                    return mid

            # Exposed profile resolution (e.g. "model-b:thinking" -> "model-b")
            source = settings_manager.get_exposed_profile_source_model_id(
                model_id_or_alias
            )
            if source is not None:
                return source

        # Strip provider prefix (e.g. "fusion-mlx/qwen3.5-35b" -> "qwen3.5-35b")
        if "/" in model_id_or_alias:
            stripped = model_id_or_alias.split("/", 1)[1]
            if stripped in self._entries:
                return stripped
            ci_match = self._case_insensitive_entry_match(stripped)
            if ci_match is not None:
                return ci_match
            if all_settings is not None:
                for mid, ms in all_settings.items():
                    if ms.model_alias and ms.model_alias == stripped:
                        return mid

        return model_id_or_alias

    @staticmethod
    def _entry_is_diffusion_model(entry: EngineEntry) -> bool:
        model_type = (entry.config_model_type or "").lower().replace("-", "_")
        return model_type == "diffusion_gemma"

    @staticmethod
    def _entry_has_active_requests(entry: EngineEntry) -> bool:
        engine = entry.engine
        if engine is None:
            return False
        has_active_requests = getattr(engine, "has_active_requests", None)
        if not callable(has_active_requests):
            return False
        try:
            return has_active_requests() is True
        except Exception:
            return True

    def _entry_is_busy(self, entry: EngineEntry) -> bool:
        return entry.in_use > 0 or self._entry_has_active_requests(entry)

    def any_active_requests(self) -> bool:
        # #1456 guard-mode busy probe: True when any loaded engine has
        # in-flight work. Sync-safe — _lock is an asyncio.Lock, so snapshot
        # the entry dict directly (retry: concurrent add/evict can race a
        # plain list()); a snapshot that keeps failing is treated as busy.
        entries = None
        for _ in range(3):
            try:
                entries = list(self._entries.values())
                break
            except RuntimeError:
                continue
        if entries is None:
            return True
        return any(self._entry_is_busy(e) for e in entries)

    def _raise_if_reload_busy(self, entry: EngineEntry, operation: str) -> None:
        if self._entry_is_busy(entry):
            raise ModelBusyError(entry.model_id, operation)

    def _mark_pending_unload_locked(
        self,
        model_id: str,
        reason: str,
        *,
        abort_requested: bool = False,
    ) -> bool:
        """Mark a loaded non-pinned model for unload once it is no longer busy.

        Caller must hold ``self._lock``. Returns True when a pending marker was
        installed. The method deliberately does not unload by itself; call
        ``_unload_pending_if_idle_locked`` after abort/release state changes.
        """
        entry = self._entries.get(model_id)
        if entry is None or entry.engine is None or entry.is_loading or entry.is_pinned:
            return False
        entry.pending_unload_reason = reason
        if abort_requested:
            entry.abort_requested = True
        return True

    def _find_pending_unload_ready_locked(self) -> str | None:
        candidates: list[tuple[float, str]] = []
        for mid, entry in self._entries.items():
            if not entry.pending_unload_reason:
                continue
            if (
                entry.engine is None
                or entry.is_loading
                or entry.is_pinned
                or self._entry_is_busy(entry)
            ):
                continue
            candidates.append((entry.last_access, mid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    async def _unload_pending_if_idle_locked(self, model_id: str) -> bool:
        """Unload a pending model if all leases and active requests have drained.

        Caller must hold ``self._lock``.
        """
        entry = self._entries.get(model_id)
        if (
            entry is None
            or entry.engine is None
            or not entry.pending_unload_reason
            or entry.is_loading
            or entry.is_pinned
            or self._entry_is_busy(entry)
        ):
            return False

        reason = entry.pending_unload_reason
        entry.pending_unload_reason = None
        entry.abort_requested = False
        logger.warning(
            "Unloading pending model '%s' after activity drained (%s)",
            model_id,
            reason,
        )
        # OP-14: classify the unload reason. Memory-enforcer / admission
        # pressure reasons map to a coarse bucket so the dashboard sees
        # pressure-driven vs adapter-cap vs LRU churn distinctly.
        evict_bucket = "enforcer" if "enforcer" in reason else "pending"
        self._record_eviction(evict_bucket)
        await self.unload_engine_async(
            model_id, with_settle=False, caller_holds_lock=True
        )
        return True

    def is_abort_requested(self, model_id: str | None) -> bool:
        if model_id is None:
            return False
        entry = self._entries.get(model_id)
        return bool(entry and entry.abort_requested)

    @staticmethod
    def _adapter_key(model_id: str, adapter_path: str | None) -> str:
        if not adapter_path:
            return model_id
        return f"{model_id}::lora::{adapter_path}"

    def resolve_registry_key(self, model_id: str) -> str:
        # #1351: the unload path must land on the same registry key the load
        # path used (get_engine resolves through _resolve_hf_repo_id). The
        # ad-hoc slash->hyphen substitution in the routes missed bare repo
        # names ("Qwen3.5-9B-4bit" -> "mlx-community--Qwen3.5-9B-4bit") and
        # the case/path spellings, so unload reported on an entry that never
        # held the engine.
        return self._resolve_hf_repo_id(model_id, log_level=logging.DEBUG)

    def _resolve_hf_repo_id(self, model_id: str, log_level: int = logging.INFO) -> str:
        # Issue #372: accept HuggingFace repo ids (e.g.
        # "mlx-community/Qwen3-0.6B-4bit") in addition to registry short
        # names. HF-cache-backed entries carry the canonical repo id in
        # source_repo_id; resolve a repo-id request to that entry's short
        # model_id so downstream lookup hits. No-op when already a short
        # name or an exact entry key (fast path: no scan when exact match).
        # #1312: registry keys use the flattened cache-dir form
        # ("mlx-community--Qwen3.5-9B-4bit"), so a client sending the bare
        # repo name ("Qwen3.5-9B-4bit") used to 404 even with the weights on
        # disk. Repo-key matching covers both spellings.
        if not model_id:
            return model_id
        if model_id in self._entries:
            # One model_path must own exactly one live engine: when this
            # spelling's entry lost its engine (unloaded/stopped) while a
            # sibling spelling of the same weights still runs, redirect so a
            # second engine is never built for the same snapshot.
            sibling = self._live_sibling_entry(model_id)
            if sibling is not None:
                return sibling
            return model_id
        resolved = self._case_insensitive_entry_match(model_id)
        if resolved is not None:
            return resolved
        target = model_id.strip()
        for mid, entry in self._entries.items():
            repo = getattr(entry, "source_repo_id", None)
            if not repo:
                continue
            if repo == target or repo.lower() == target.lower():
                logger.log(
                    log_level,
                    "resolve_hf_repo_id: %s -> %s (source_repo_id match)",
                    model_id,
                    mid,
                )
                return mid
        keyed = self._match_entry_by_repo_key_form(target)
        if keyed is not None:
            logger.log(
                log_level,
                "resolve_hf_repo_id: %s -> %s (repo-key form match)",
                model_id,
                keyed,
            )
            return keyed
        # #1316: a directory path is the same model as its registry entry.
        # Clients that merge an adapter and then chat the output path send an
        # absolute path; without this the request 404s until a restart.
        if os.sep in target:
            by_path = self._match_entry_by_model_path(target)
            if by_path is not None:
                logger.log(
                    log_level,
                    "resolve_hf_repo_id: %s -> %s (model_path match)",
                    model_id,
                    by_path,
                )
                return by_path
        return model_id

    def _live_sibling_entry(self, model_id: str) -> str | None:
        if "::lora::" in model_id:
            return None
        entry = self._entries.get(model_id)
        if entry is None:
            return None
        # Redirect only when this entry is not live itself (never-loaded or
        # stopped) while a sibling spelling of the same weights runs. Note
        # _engine_is_running(None) is True by design (no liveness surface),
        # so engine presence must be checked explicitly on both sides.
        if entry.engine is not None and self._engine_is_running(entry.engine):
            return None
        target = getattr(entry, "model_path", "") or ""
        if not target:
            return None
        try:
            want = os.path.realpath(os.path.expanduser(target))
        except OSError:
            return None
        for mid, other in self._entries.items():
            if mid == model_id or other.engine is None:
                continue
            # Never treat derived LoRA adapter entries as siblings: they
            # share the base model_path on purpose, and redirecting base
            # requests at them would serve un-adapted weights and misroute
            # lease accounting.
            if "::lora::" in mid or getattr(other, "adapter_path", None):
                continue
            if not self._engine_is_running(other.engine):
                continue
            other_path = getattr(other, "model_path", "") or ""
            if not other_path:
                continue
            try:
                if os.path.realpath(os.path.expanduser(other_path)) != want:
                    continue
            except OSError:
                continue
            logger.info(
                "resolve_hf_repo_id: %s -> %s (live sibling engine on same model_path)",
                model_id,
                mid,
            )
            return mid
        return None

    def _match_entry_by_model_path(self, path: str) -> str | None:
        target = os.path.realpath(os.path.expanduser(path))
        for mid, entry in self._entries.items():
            entry_path = getattr(entry, "model_path", None)
            if entry_path and os.path.realpath(entry_path) == target:
                return mid
        return None

    async def _ensure_local_path_registered(self, model_id: str) -> str:
        # #1316: a model written after startup (a merged adapter under the
        # models root, for example) is absent from the registry until the next
        # full rediscovery, so a request naming it 404s. Scan its parent once
        # and merge WITHOUT the stale-entry sweep, since that scan covers one
        # root only and would drop unloaded models discovered from other roots.
        if not model_id or os.sep not in model_id:
            return model_id
        target = os.path.realpath(os.path.expanduser(model_id))
        existing = self._match_entry_by_model_path(target)
        if existing is not None:
            return self._resolve_hf_repo_id(target)
        if not os.path.isdir(target):
            return model_id
        parent = os.path.dirname(target)
        try:
            loop = asyncio.get_running_loop()
            discovered = await loop.run_in_executor(None, self._scan_models, parent)
        except Exception:
            logger.warning(
                "ensure_local_path_registered: scan of %s failed", parent, exc_info=True
            )
            return model_id
        if not discovered:
            return model_id
        pinned = [
            mid
            for mid, entry in self._entries.items()
            if getattr(entry, "is_pinned", False)
        ]
        async with self._lock:
            self._merge_discovered(discovered, pinned, remove_stale=False)
        resolved = self._match_entry_by_model_path(target)
        if resolved is None:
            logger.warning(
                "ensure_local_path_registered: %s is not a servable model dir",
                target,
            )
            return model_id
        logger.info(
            "ensure_local_path_registered: registered %s -> %s", target, resolved
        )
        return self._resolve_hf_repo_id(target)

    def _match_entry_by_repo_key_form(self, target: str) -> str | None:
        # Slashed repo ids and flattened cache-dir keys are the same model
        # under a different spelling. A bare repo name is matched against the
        # key suffix only when exactly one entry matches - with several orgs
        # carrying the same repo name, guessing would load the wrong weights.
        want = target.strip().lower().replace("/", "--")
        matches: list[str] = []
        for mid in self._entries:
            key = mid.strip().lower().replace("/", "--")
            if key.startswith("models--"):
                key = key[len("models--") :]
            if key == want or ("--" not in want and key.endswith("--" + want)):
                matches.append(mid)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            logger.warning(
                "resolve_hf_repo_id: ambiguous repo name %r matches %s; "
                "pass the full repo id",
                target,
                sorted(matches),
            )
        return None

    def _swap_lock(self, base_model_id: str) -> asyncio.Lock:
        lock = self._adapter_swap_locks.get(base_model_id)
        if lock is None:
            lock = TrackedAsyncLock("pool.adapter_swap")
            self._adapter_swap_locks[base_model_id] = lock
        return lock

    def _cleanup_adapter_swap_state(self, base_model_id: str) -> None:
        # #1027: drop the per-base swap lock + any stale active-swap entry
        # when the base model is fully removed from _entries. Without this
        # the dicts grew one entry per model and never shrank (low-risk
        # metadata leak). Only drop the lock if it isn't currently held —
        # an in-flight adapter request on a concurrently-removed base is
        # pathological, but releasing a held lock from underneath it would
        # corrupt the swap serialization contract.
        swap = self._active_swap.pop(base_model_id, None)
        if swap is not None:
            logger.warning(
                "Discarding stale active LoRA swap for removed base '%s'",
                base_model_id,
            )
            try:
                swap.restore()
            except Exception:
                logger.debug(
                    "stale swap restore failed for %s", base_model_id, exc_info=True
                )
        lock = self._adapter_swap_locks.pop(base_model_id, None)
        if lock is not None and lock.locked():
            # Re-add — an in-flight request still holds it; it will be
            # released by _release_inplace_adapter and orphaned (harmless:
            # the base is gone, no future acquire can look it up).
            self._adapter_swap_locks[base_model_id] = lock
            logger.debug("Retained held swap lock for removed base '%s'", base_model_id)
        if self._process_memory_enforcer is not None:
            try:
                self._process_memory_enforcer.prune_model_state(base_model_id)
            except Exception:
                logger.debug(
                    "enforcer prune_model_state failed for %s",
                    base_model_id,
                    exc_info=True,
                )

    async def _acquire_inplace_adapter(
        self,
        base_model_id: str,
        adapter_path: str,
        expected_adapter_sha256: str | None = None,
    ) -> BaseEngine:
        # Issue #389: resolve to the resident base engine, serialize against
        # other adapter swaps on the same base, apply the LoRA in place.
        # Returns the base engine with the adapter active; pair with
        # _release_inplace_adapter. The base engine must already be loaded.
        from ..adapter.weight_swap import InPlaceLoRASwap

        base_entry = self._entries.get(base_model_id)
        if base_entry is None or base_entry.engine is None:
            raise ModelNotFoundError(base_model_id, list(self._entries.keys()))
        lock = self._swap_lock(base_model_id)
        await lock.acquire()
        try:
            # Wait out any in-flight swap from a prior request, then apply ours.
            prior = self._active_swap.get(base_model_id)
            if prior is not None:
                prior.restore()
                self._active_swap.pop(base_model_id, None)
            engine = base_entry.engine
            model = getattr(engine, "_model", None)
            if model is None:
                # VLM-classified engines (engine_type=vlm) keep the mlx
                # module on _vlm_model, not _model. The swap only needs the
                # nn.Module, so fall back before failing (found by the
                # #2018 real-model smoke: Qwen3.5-0.8B loads as VLM).
                model = getattr(engine, "_vlm_model", None)
            if model is None:
                raise RuntimeError(
                    f"in-place swap: base engine {base_model_id} has no _model"
                )
            swap = InPlaceLoRASwap(model, adapter_path)
            staged = getattr(self, "_adapter_delta_pool", None)
            if staged is not None:
                adapter = await staged.get_adapter(
                    base_model_id,
                    adapter_path,
                    expected_adapter_sha256=expected_adapter_sha256,
                )
                swap._staged_weights = adapter.weights
            elif expected_adapter_sha256:
                actual_digest = adapter_sha256(adapter_path)
                if actual_digest != expected_adapter_sha256:
                    raise ExecutionIdentityMismatch(
                        field="adapter_sha256",
                        reason=(
                            f"adapter at {adapter_path} hashes to "
                            f"{actual_digest}, expected "
                            f"{expected_adapter_sha256}"
                        ),
                    )
            try:
                swap.apply()
            except Exception as apply_err:
                # RT-07 (#0910 audit): apply() failed mid-swap — base engine
                # may be in a half-replaced state. Attempt rollback, then
                # mark the engine as dead so it gets evicted and reloaded
                # rather than serving corrupt weights.
                logger.error(
                    "inplace_swap: apply failed for %s on %s: %s — attempting rollback",
                    adapter_path,
                    base_model_id,
                    apply_err,
                )
                restore_err = None
                try:
                    swap.restore()
                except Exception as restore_err:
                    logger.error(
                        "inplace_swap: rollback also failed for %s on %s: %s "
                        "— base engine may be corrupt",
                        adapter_path,
                        base_model_id,
                        restore_err,
                    )
                engine.mark_dead(
                    f"LoRA apply failed: {apply_err}; "
                    f"rollback: {'ok' if not restore_err else 'failed'}"
                )
                lock.release()
                raise RuntimeError(
                    f"LoRA apply failed for {adapter_path} on "
                    f"{base_model_id}: {apply_err}"
                ) from apply_err
            self._active_swap[base_model_id] = swap
            base_entry.in_use += 1
            logger.info(
                "inplace_swap: acquired %s on base %s (in_use=%d)",
                adapter_path,
                base_model_id,
                base_entry.in_use,
            )
            return engine
        except Exception:
            lock.release()
            raise

    async def prefetch_adapter(self, base_model_id: str, adapter_path: str) -> None:
        # Non-blocking: returns a task whose completion makes subsequent
        # in-place apply skip adapter tensor I/O. Base loading is explicit.
        if not self._inplace_swap:
            raise RuntimeError("adapter prefetch requires FUSION_LORA_INPLACE_SWAP=1")
        if self._adapter_delta_pool is None:
            from ..adapter.pool import AdapterPool

            self._adapter_delta_pool = AdapterPool(
                max_resident_adapters=self._max_adapter_engines,
                memory_budget_mb=int(os.getenv("FUSION_LORA_DELTA_BUDGET_MB", "8192")),
            )
        adapter_path = self._validate_adapter_path(adapter_path)
        base_entry = self._entries.get(base_model_id)
        if base_entry is None or base_entry.engine is None:
            raise ModelNotFoundError(base_model_id, list(self._entries.keys()))
        self._adapter_delta_pool.prefetch(base_model_id, adapter_path)
        logger.info(
            "adapter prefetch scheduled: base=%s path=%s", base_model_id, adapter_path
        )

    async def _release_inplace_adapter(
        self, base_model_id: str, adapter_path: str
    ) -> None:
        from ..adapter.weight_swap import InPlaceLoRASwap  # noqa: F401

        base_entry = self._entries.get(base_model_id)
        swap = self._active_swap.pop(base_model_id, None)
        try:
            if swap is not None:
                swap.restore()
        except Exception as e:
            # RT-07 (#0910 audit): restore failed — base engine is now
            # serving with adapter weights instead of base weights. Mark
            # it dead so it gets evicted and reloaded, rather than silently
            # serving wrong weights to subsequent non-adapter requests.
            logger.error(
                "inplace_swap: restore failed for %s on %s: %s — "
                "marking engine as corrupt for eviction",
                adapter_path,
                base_model_id,
                e,
            )
            engine = getattr(base_entry, "engine", None)
            if engine is not None and hasattr(engine, "mark_dead"):
                engine.mark_dead(f"LoRA restore failed: {e}")
        finally:
            if base_entry is not None and base_entry.in_use > 0:
                base_entry.in_use -= 1
            lock = self._adapter_swap_locks.get(base_model_id)
            if lock is not None and lock.locked():
                lock.release()
            logger.info(
                "inplace_swap: released %s on base %s (in_use=%d)",
                adapter_path,
                base_model_id,
                base_entry.in_use if base_entry else -1,
            )

    @staticmethod
    def _resolve_allowed_adapter_dirs() -> list[str]:
        raw = os.getenv("FUSION_LORA_ALLOWED_DIRS", "").strip()
        if not raw:
            return []
        dirs: list[str] = []
        # #394: accept both "," and ":" as separators — server.py auto-add
        # joins with ":" while the historical contract documented ",".
        for part in raw.replace(":", ",").split(","):
            part = part.strip()
            if not part:
                continue
            dirs.append(os.path.realpath(os.path.expanduser(part)))
        return dirs

    @staticmethod
    def _is_within(child: str, base: str) -> bool:
        try:
            return os.path.commonpath([child, base]) == base
        except ValueError:
            return False

    def _validate_adapter_path(self, path: str) -> str:
        if not path or not path.strip():
            raise AdapterPathError(path or "")
        real = os.path.realpath(os.path.expanduser(path))
        # #394: re-resolve from env each call so server.py's startup auto-add
        # of ~/.fusion-mlx/adapters takes effect even when EnginePool cached
        # an empty list at init time (pool created before the auto-add block).
        allowed = self._resolve_allowed_adapter_dirs() or self._allowed_adapter_dirs
        if not allowed:
            raise AdapterPathError(
                path,
                "Per-request LoRA adapters are disabled. Set "
                "FUSION_LORA_ALLOWED_DIRS (comma- or colon-separated list of "
                "adapter directories) to enable them.",
            )
        if not any(self._is_within(real, base) for base in allowed):
            raise AdapterPathError(path)
        return real

    def _make_adapter_entry(
        self,
        base: EngineEntry,
        adapter_path: str,
        entry_key: str,
    ) -> EngineEntry:
        logger.info(
            "Creating derived LoRA entry '%s' from base '%s' (adapter=%s)",
            entry_key,
            base.model_id,
            adapter_path,
        )
        return EngineEntry(
            model_id=entry_key,
            model_path=base.model_path,
            model_type=base.model_type,
            engine_type=base.engine_type,
            estimated_size=base.estimated_size,
            config_model_type=base.config_model_type,
            thinking_default=base.thinking_default,
            preserve_thinking_default=base.preserve_thinking_default,
            model_context_length=base.model_context_length,
            source_type="lora_adapter",
            source_repo_id=base.source_repo_id,
            adapter_path=adapter_path,
            base_model_id=base.model_id,
        )

    def _select_adapter_cap_victims(self, exclude_key: str) -> list[str]:
        cap = self._max_adapter_engines
        if cap <= 0:
            return []
        idle_adapters = [
            (k, e)
            for k, e in self._entries.items()
            if e.source_type == "lora_adapter"
            and e.engine is not None
            and e.in_use == 0
            and k != exclude_key
        ]
        victims: list[str] = []
        while len(idle_adapters) + 1 > cap:
            idle_adapters.sort(key=lambda kv: kv[1].last_access)
            vk, ve = idle_adapters.pop(0)
            ve.pending_unload_reason = "adapter_cap"
            victims.append(vk)
        if victims:
            logger.info(
                "Adapter cap %d exceeded; evicting %d derived adapter engine(s): %s",
                cap,
                len(victims),
                victims,
            )
        return victims

    async def get_engine(
        self,
        model_id: str,
        force_lm: bool = False,
        _lease: bool = False,
        runtime_settings: object | None = None,
        adapter_path: str | None = None,
        expected_adapter_sha256: str | None = None,
    ) -> (
        BaseEngine
        | EmbeddingEngine
        | RerankerEngine
        | NEREngine
        | STTEngine
        | STSEngine
        | TTSEngine
        | MusicGenEngine
        | DiffusionEngine
    ):
        """
        Get or load engine for the specified model.

        This method implements pre-load memory checking:
        1. Check if model is already loaded → return immediately
        2. Check if model is too large for memory limit → raise error
        3. Evict LRU models until there's enough space
        4. Load the model
        5. Return the engine

        Args:
            model_id: The model ID to get engine for
            force_lm: Force loading as LM (BatchedEngine) even for VLM models.
                Useful for text-only tasks like accuracy benchmarks.
            adapter_path: Optional LoRA adapter path. When set, a derived
                engine entry is lazily created (keyed by model_id::adapter)
                so each adapter gets its own loaded model instance.

        Returns:
            The loaded engine (BaseEngine for LLM, EmbeddingEngine for embeddings)

        Raises:
            ModelNotFoundError: If model is not discovered
            ModelTooLargeError: If model exceeds memory limit
            InsufficientMemoryError: If can't free enough memory (all pinned)
            ModelLoadingError: If model load is aborted by memory enforcer
        """
        # Validate untrusted request-supplied adapter path before any work.
        # Canonicalizes to realpath and enforces the allow-list (default-deny).
        if adapter_path:
            adapter_path = self._validate_adapter_path(adapter_path)
        # Issue #372: normalize HF repo ids (e.g. "mlx-community/X") to the
        # registry short name before lookup so all routes accept either form.
        # #1316: a local directory that appeared after startup (e.g. a merged
        # adapter) is registered here so its id and path both resolve.
        model_id = await self._ensure_local_path_registered(model_id)
        model_id = self._resolve_hf_repo_id(model_id)
        # Issue #389: in-place LoRA swap path. Reuse the resident base engine
        # and swap the adapter in place instead of building a derived engine
        # that reloads the full base. Only when the flag is on AND a base
        # engine is already loaded; fall through to the derived path if the
        # base is not yet loaded (first request still cold-loads the base).
        if self._inplace_swap and adapter_path:
            base_entry = self._entries.get(model_id)
            if base_entry is not None and base_entry.engine is not None:
                if expected_adapter_sha256:
                    return await self._acquire_inplace_adapter(
                        model_id, adapter_path, expected_adapter_sha256
                    )
                return await self._acquire_inplace_adapter(model_id, adapter_path)
        # Issue #389: a non-adapter request on a base with an active in-place
        # swap would read LoRA-applied weights. Wait for any in-flight swap to
        # restore before serving the bare-base request. The lock is released
        # here (no swap applied); the request proceeds on the restored base.
        if self._inplace_swap and not adapter_path and model_id in self._active_swap:
            async with self._swap_lock(model_id):
                pass
        # Phase 1: Quick check under lock for already-loaded models
        entry_key = self._adapter_key(model_id, adapter_path)
        adapter_victims: list[str] = []
        wait_event: asyncio.Event | None = None
        async with self._lock:
            entry = self._entries.get(entry_key)
            if entry is None:
                if adapter_path:
                    base = self._entries.get(model_id)
                    if base is None:
                        raise ModelNotFoundError(model_id, list(self._entries.keys()))
                    adapter_victims = self._select_adapter_cap_victims(entry_key)
                    entry = self._make_adapter_entry(base, adapter_path, entry_key)
                    self._entries[entry_key] = entry
                else:
                    raise ModelNotFoundError(model_id, list(self._entries.keys()))
            expected_signature = self._engine_runtime_signature(
                entry_key,
                runtime_settings,
            )

            # Already loaded - just update access time (fast path)
            if entry.engine is not None:
                # EF-1 (#0907 audit): if the engine loop died (circuit-breaker
                # trip or unrecoverable BaseException), do NOT hand it out —
                # treat it as needing reload so the dead instance is torn down
                # and a fresh engine is built. Without this a stopped loop is
                # still reported as "loaded" and every new request hangs.
                needs_reload = False
                dead = getattr(entry.engine, "is_dead", None)
                if callable(dead) and dead():
                    logger.warning(
                        "get_engine: engine for '%s' is dead (%s) — reloading (EF-1)",
                        entry_key,
                        getattr(entry.engine, "dead_reason", None),
                    )
                    needs_reload = True
                # P1-4: an in-progress unload (unload_engine_async, called
                # lockless from get_engine's eviction path) sets is_unloading
                # before stopping the engine. Without this gate a concurrent
                # get_engine for the victim hits the fast path and hands out
                # an engine that _detach_engine is mid-stop() on.
                elif entry.is_unloading:
                    wait_event = entry.loading_event or asyncio.Event()
                    entry.loading_event = wait_event
                # #1409: an engine that was torn down but never detached from
                # its entry (a teardown cancelled/aborted after stop(), an
                # EngineCore.close() from any path) is not "dead" — is_dead
                # stays False for a clean stop — so the old fast path handed
                # the stopped engine out and every request 500'd with
                # "engine is not running; request rejected" forever, while
                # /health kept reporting the model loaded. Consult the
                # liveness surface too and reload instead.
                elif not self._engine_is_running(entry.engine):
                    logger.warning(
                        "get_engine: engine for '%s' is attached but not "
                        "running (%s) — detaching and reloading (#1409)",
                        entry_key,
                        type(entry.engine).__name__,
                    )
                    needs_reload = True
                else:
                    needs_reload = False
                    if (
                        expected_signature is not None
                        and entry.runtime_settings_signature is not None
                        and entry.runtime_settings_signature != expected_signature
                    ) or (
                        runtime_settings is not None
                        and entry.runtime_settings_signature is None
                    ):
                        self._raise_if_reload_busy(
                            entry,
                            "reload runtime settings variant",
                        )
                        needs_reload = True
                    if (
                        entry.engine is not None
                        and force_lm
                        and type(entry.engine).__name__ == "VLMBatchedEngine"
                    ):
                        self._raise_if_reload_busy(entry, "reload as LM")
                        needs_reload = True

                if not needs_reload:
                    if entry.runtime_settings_signature is None:
                        entry.runtime_settings_signature = expected_signature
                    entry.last_access = time.time()
                    if _lease:
                        entry.in_use += 1
                    return entry.engine

                # Needs reload — mark loading and release lock for slow unload
                if entry.is_loading:
                    wait_event = entry.loading_event or asyncio.Event()
                    entry.loading_event = wait_event
                else:
                    entry.is_loading = True
                    entry.loading_started_at = time.monotonic()
                    entry.abort_loading = False
                    entry.loading_event = asyncio.Event()

            else:
                # Not loaded yet — mark loading
                if entry.is_loading:
                    wait_event = entry.loading_event or asyncio.Event()
                    entry.loading_event = wait_event
                elif entry.is_unloading:
                    # RC-2 (#811 audit 0906): a concurrent unload (LRU
                    # eviction) set is_unloading and is mid-detach. Starting
                    # a load now races the teardown — the engine object can
                    # be half-constructed then torn down, or the old reference
                    # leaked. Wait for the unload to finish (it signals
                    # loading_event) before we begin loading.
                    wait_event = entry.loading_event or asyncio.Event()
                    entry.loading_event = wait_event
                else:
                    entry.is_loading = True
                    entry.loading_started_at = time.monotonic()
                    entry.abort_loading = False
                    entry.loading_event = asyncio.Event()

        # If another coroutine is already loading this model, wait for it
        # OUTSIDE the lock (the loader needs the lock to finish).
        if wait_event is not None:
            logger.info(
                "Model '%s' is already loading — waiting for existing load",
                entry_key,
            )
            await wait_event.wait()
            # E-19 (#811): the loader may have FAILED. Without this guard
            # every waiting coroutine recurses into get_engine, and since
            # is_loading is now False + engine is None, each one starts a
            # fresh full load — N waiters run N serial full load attempts
            # after one failure (re-downloading, re-compiling, amplifying
            # the error). Fast-fail instead; the next explicit request can
            # retry.
            if entry.last_load_failed:
                raise RuntimeError(
                    f"concurrent load of '{entry_key}' failed; refusing to "
                    f"re-trigger a load for the waiter (E-19)"
                )
            # Load succeeded — retry from the top to acquire the now-loaded engine.
            return await self.get_engine(
                model_id,
                force_lm=force_lm,
                _lease=_lease,
                runtime_settings=runtime_settings,
                adapter_path=adapter_path,
            )

        # Phase 2: Slow operations OUTSIDE the lock
        # so concurrent requests are not blocked for 5-20 seconds.
        try:
            if entry.engine is not None:
                logger.info(
                    "Unloading %s before reload (outside lock)",
                    entry_key,
                )
                await self.unload_engine_async(entry_key)

            # Evict derived adapter engines over the soft cap (victims selected
            # under the lock in Phase 1). unload_engine_async is slow, so do it here.
            for vk in adapter_victims:
                self._record_eviction("adapter_cap")
                await self.unload_engine_async(vk)
        except Exception:
            logger.exception("Reload unload failed for %s", entry_key)
            async with self._lock:
                entry.is_loading = False
                entry.last_load_failed = True
                loading_event = entry.loading_event
                entry.loading_event = None
            if loading_event is not None:
                loading_event.set()
            raise

        # Pre-load admission check (outside lock — memory state is approximate)
        ceiling = self._current_ceiling()
        if ceiling > 0:
            # #355: prefer the last observed load footprint (persists across
            # unload) over the weights-only estimate, and reserve KV-cache
            # headroom the estimate doesn't capture.
            effective_size = entry.last_observed_size or entry.estimated_size
            kv_headroom = self._kv_admission_headroom(effective_size)
            for _ in range(20):
                current = self._admission_current_usage(exclude_entry_key=entry_key)
                projected = current + effective_size + kv_headroom
                if projected <= ceiling:
                    logger.debug(
                        "admission ok %s: projected=%s ceiling=%s "
                        "(current=%s effective=%s kv_headroom=%s)",
                        entry_key,
                        format_size(projected),
                        format_size(ceiling),
                        format_size(current),
                        format_size(effective_size),
                        format_size(kv_headroom),
                    )
                    break
                # #1354 H12: claim under the lock — two concurrent get_engine
                # admission loops must not evict the same victim twice.
                victim = await self._claim_lru_victim()
                if victim is not None:
                    logger.info(
                        f"Evicting '{victim}' to fit '{entry_key}' "
                        f"under memory ceiling "
                        f"({format_size(projected)} > "
                        f"{format_size(ceiling)})"
                    )
                    self._record_eviction("lru")
                    await self.unload_engine_async(victim, _marker_already_set=True)
                    continue
                # Nothing to evict — clean up loading flag and raise
                async with self._lock:
                    entry.is_loading = False
                    loading_event = entry.loading_event
                    entry.loading_event = None
                if loading_event is not None:
                    loading_event.set()
                if effective_size + kv_headroom > ceiling:
                    raise ModelTooLargeError(
                        model_id, effective_size + kv_headroom, ceiling
                    )
                loaded_models = []
                for mid, ent in self._entries.items():
                    if ent.engine is not None:
                        ent_size = ent.last_observed_size or ent.estimated_size
                        loaded_models.append(
                            {
                                "model_id": mid,
                                "memory_mb": ent_size // (1024 * 1024),
                                "active_requests": ent.in_use,
                                "pinned": ent.is_pinned,
                            }
                        )
                raise InsufficientMemoryError(
                    required=effective_size + kv_headroom,
                    current=current,
                    ceiling=ceiling,
                    message=(
                        f"Cannot load {model_id}: projected memory "
                        f"{format_size(projected)} would exceed the memory "
                        f"ceiling {format_size(ceiling)} "
                        f"(current: {format_size(current)}, "
                        f"model: {format_size(effective_size)}, "
                        f"kv_headroom: {format_size(kv_headroom)}). "
                        "Free system memory or lower memory_guard_tier."
                    ),
                    model_id=model_id,
                    loaded_models=loaded_models,
                )

        # Now load the model (slow, outside lock). #819: hold the global
        # load semaphore so concurrent distinct-model loads are capped
        # (is_loading above only serializes same-model). Released even if
        # _load_engine raises — the try/finally keeps the slot available.
        async with self._load_semaphore:
            await self._load_engine(
                entry_key,
                force_lm=force_lm,
                runtime_settings=runtime_settings,
            )

        async with self._lock:
            loaded = self._entries[entry_key]
            if _lease:
                loaded.in_use += 1
            return loaded.engine

    async def release_engine(
        self, model_id: str, adapter_path: str | None = None
    ) -> None:
        """Release one in-use lease previously taken via get_engine(_lease=True)."""
        # #1351: get_engine resolves the request id to a registry key (repo-id
        # / bare-name / path forms) BEFORE taking the lease, but release used
        # the raw request id. A "/chat" for "Qwen3.5-9B-4bit" leased
        # "mlx-community--Qwen3.5-9B-4bit" and released "Qwen3.5-9B-4bit",
        # leaking one in_use per request — unload_engine_async then deferred
        # forever and the model could never be evicted or unloaded.
        resolved_model_id = self._resolve_hf_repo_id(model_id, log_level=logging.DEBUG)
        if resolved_model_id != model_id:
            logger.debug(
                "release_engine: resolved %s -> %s for lease release",
                model_id,
                resolved_model_id,
            )
        model_id = resolved_model_id
        if adapter_path:
            # Same bug class as #1351 for the adapter half: get_engine keys
            # the derived entry by the realpath'd adapter path, so release
            # must normalize too or a symlinked spelling releases a key
            # that does not exist and leaks the lease. Best-effort (no
            # allowed-dirs validation — release must never raise).
            adapter_path = os.path.realpath(os.path.expanduser(adapter_path))
        # Issue #389: in-place swap lease path. When the flag is on and this
        # was an adapter request served from the resident base engine, restore
        # the base weights and release the per-base swap lock.
        if self._inplace_swap and adapter_path:
            # #1009: always release the inplace adapter lease — even if the
            # base engine was concurrently unloaded (engine is None) during
            # the swap window. _release_inplace_adapter pops _active_swap,
            # decrements base in_use, and releases the swap lock regardless
            # of engine state. The old `engine is not None` guard skipped
            # all three when the base was torn down mid-lease, leaving
            # in_use permanently +1 (LRU/TTL skip) and the swap lock held
            # forever — every subsequent adapter request hung on
            # lock.acquire().
            await self._release_inplace_adapter(model_id, adapter_path)
            return
        entry_key = self._adapter_key(model_id, adapter_path)
        # Detach + settle both OUTSIDE the lock. _detach_engine awaits
        # entry.engine.safe_evict() (30s timeout) / stop() — a slow op that
        # must NOT run under self._lock, and the ~settle barrier (gc +
        # synchronize + clear_cache x10) blocks every concurrent get_engine
        # for seconds too. Set the is_unloading marker under the lock so
        # get_engine's fast-path bails off and waits, release the lock, then
        # detach + settle unlocked — mirrors unload_engine_async's lockless
        # detach + get_engine's "slow work outside lock" pattern.
        # (code-review #74, #0907 AS-4)
        settle_pre: int | None = None
        unload_needed = False
        async with self._lock:
            e = self._entries.get(entry_key)
            if e is not None and e.in_use > 0:
                e.in_use -= 1
            # Inline the pending-unload drain gate (same conditions as
            # _unload_pending_if_idle_locked) so we can split detach/settle
            # across the lock boundary instead of calling the locked helper,
            # which would run the full settle under the lock.
            if (
                e is not None
                and e.engine is not None
                and e.pending_unload_reason
                and not e.is_loading
                and not e.is_pinned
                and not self._entry_is_busy(e)
            ):
                reason = e.pending_unload_reason
                e.pending_unload_reason = None
                e.abort_requested = False
                logger.warning(
                    "Unloading pending model '%s' after activity drained (%s)",
                    entry_key,
                    reason,
                )
                # AS-4 (#0907 audit): marker under the lock, slow stop() +
                # settle outside it (see header comment above).
                self._claim_entry_locked(e)
                unload_needed = True
        if unload_needed:
            detach_failed = True
            settle_pre = None
            try:
                settle_pre = await self._detach_engine(entry_key)
                detach_failed = False
            finally:
                # #1409: this drain runs inside a request task (the lease
                # release), so a client disconnect cancels it mid-teardown.
                # Without this, the claim set above stranded is_unloading=True
                # forever and every later get_engine for the model waited on a
                # loading_event nobody would ever set (silent hang). Clearing
                # is best-effort and lock-free: _release_claim_locked only
                # touches two fields, and the lock cannot be acquired from a
                # cancelled task.
                _cancelled_entry = (
                    self._entries.get(entry_key) if detach_failed else None
                )
                if _cancelled_entry is not None and _cancelled_entry.is_unloading:
                    self._release_claim_locked(_cancelled_entry)
                    logger.warning(
                        "release_engine: cleared a stranded unload claim for "
                        "'%s' (teardown was cancelled or raised)",
                        entry_key,
                    )
                    if _cancelled_entry.loading_event is not None:
                        _cancelled_entry.loading_event.set()
            wake_event = None
            async with self._lock:
                e2 = self._entries.get(entry_key)
                if e2 is not None:
                    self._release_claim_locked(e2)
                    # Re-read the (possibly get_engine-created) wait event
                    # AFTER detach, then wake it — same as unload_engine_async.
                    wake_event = e2.loading_event
                    e2.loading_event = None
                    # P3 (#811): adapter cleanup under the lock we hold.
                    self._remove_stale_adapters_locked(entry_key)
            if wake_event is not None:
                wake_event.set()
            if settle_pre is not None:
                await self._settle_unloaded_engine(entry_key, settle_pre)

    def capture_execution_identity(
        self,
        requested_model_id: str,
        adapter_path: str | None = None,
        engine: object | None = None,
        expected: ExpectedExecutionIdentity | None = None,
    ) -> ExecutionIdentity:
        """Capture the execution identity of a live resident entry (#2018).

        Fails closed with ExecutionIdentityMismatch (HTTP 409 semantics)
        when the entry is not a live, non-alias resident engine, or when
        any supplied expected value does not match.
        """
        if expected is not None:
            expected.validate_syntax()
        entry = self.get_entry(self._adapter_key(requested_model_id, adapter_path))
        if entry is None:
            entry = self.get_entry(requested_model_id)
        if entry is None:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=f"model {requested_model_id!r} is not registered in the pool",
            )
        if entry.engine is None:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=(
                    f"model {requested_model_id!r} is registered but has no "
                    "loaded engine; loaded-engine identity cannot be proven"
                ),
            )
        if entry.generation == "":
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=f"model {requested_model_id!r} has no engine generation",
            )
        if entry.alias_of:
            # Legacy adapter-bearing requests may arrive under an alias
            # spelling that shares the canonical resident engine. Follow
            # alias_of to the canonical entry so an unpinned legacy
            # request keeps working (review I1; spec Goal 9) — the
            # identity reports the canonical registry key.
            canonical_entry = self.get_entry(entry.alias_of)
            if canonical_entry is None or canonical_entry.engine is None:
                raise ExecutionIdentityMismatch(
                    field="engine_generation",
                    reason=(
                        f"model {requested_model_id!r} is an alias of "
                        f"{entry.alias_of!r}, whose canonical entry is not "
                        "a live resident engine"
                    ),
                )
            entry = canonical_entry
            requested_model_id = entry.model_id
        if engine is not None and entry.engine is not engine:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=(
                    f"model {requested_model_id!r} engine was replaced between "
                    "acquisition and identity capture"
                ),
            )
        if expected is not None and expected.expected_engine_generation:
            if entry.generation != expected.expected_engine_generation:
                raise ExecutionIdentityMismatch(
                    field="engine_generation",
                    reason=(
                        "resident engine generation does not match the "
                        "expected generation (engine reloaded?)"
                    ),
                )
        canonical_path, snapshot_revision = canonical_model_identity(entry.model_path)
        if expected is not None and expected.expected_model_path:
            if canonical_path != str(
                Path(expected.expected_model_path).expanduser().resolve()
            ):
                raise ExecutionIdentityMismatch(
                    field="model_path",
                    reason=(
                        f"resident model path {canonical_path} does not match "
                        f"expected {expected.expected_model_path}"
                    ),
                )
        if expected is not None and expected.expected_snapshot_revision is not None:
            if snapshot_revision != expected.expected_snapshot_revision:
                raise ExecutionIdentityMismatch(
                    field="snapshot_revision",
                    reason=(
                        f"resident snapshot revision {snapshot_revision!r} does "
                        f"not match expected {expected.expected_snapshot_revision!r}"
                    ),
                )
        base_generation: str | None = None
        resolved_adapter_path: str | None = None
        adapter_digest: str | None = None
        if entry.base_model_id:
            base_entry = self.get_entry(entry.base_model_id)
            if base_entry is not None and base_entry.generation:
                base_generation = base_entry.generation
        if adapter_path:
            resolved_adapter_path = str(Path(adapter_path).expanduser().resolve())
            if entry.adapter_sha256_loaded:
                # Derived engine: report the digest snapshotted at load time
                # (review I2) — proves what the resident weights were built
                # from even if the file was rewritten after load.
                adapter_digest = entry.adapter_sha256_loaded
            else:
                adapter_digest = adapter_sha256(resolved_adapter_path)
            if (
                expected is not None
                and expected.expected_adapter_sha256
                and entry.adapter_sha256_loaded
                and adapter_digest != expected.expected_adapter_sha256
            ):
                raise ExecutionIdentityMismatch(
                    field="adapter_sha256",
                    reason=(
                        f"resident adapter weights were loaded from bytes "
                        f"hashing to {adapter_digest}, expected "
                        f"{expected.expected_adapter_sha256}"
                    ),
                )
        identity = ExecutionIdentity(
            model_id=requested_model_id,
            model_path=canonical_path,
            snapshot_revision=snapshot_revision,
            engine_generation=entry.generation,
            base_engine_generation=base_generation,
            adapter_path=resolved_adapter_path,
            adapter_sha256=adapter_digest,
        )
        logger.info(
            "execution-identity: captured model=%s generation=%s adapter=%s",
            requested_model_id,
            identity.engine_generation,
            resolved_adapter_path or "-",
        )
        return identity

    async def get_engine_with_identity(
        self,
        model_id: str,
        force_lm: bool = False,
        runtime_settings: object | None = None,
        adapter_path: str | None = None,
        expected: ExpectedExecutionIdentity | None = None,
    ) -> tuple[BaseEngine, ExecutionIdentity]:
        """Acquire a leased engine and its execution identity (#2018).

        Delegates to get_engine(_lease=True), captures identity while the
        lease is held, and releases exactly once if capture fails.
        """
        if self.get_entry(model_id) is None:
            # get_engine resolves HF repo ids / local paths to the canonical
            # registry key internally; identity capture must address the
            # entry by the same resolved id or the lookup misses (found by
            # the #2018 real-model smoke on a cold HF-id request).
            model_id = await self._ensure_local_path_registered(model_id)
            model_id = self._resolve_hf_repo_id(model_id)
        if adapter_path:
            # Normalize before any entry keying: get_engine resolves the
            # adapter path (realpath) when creating the derived entry, so
            # lookups and releases here must use the same spelling or a
            # symlinked path (macOS /tmp -> /private/tmp) keys a different
            # entry, capture falls back to the base engine, and every
            # adapter-bearing pinned request 409s (found in the trainer
            # smoke on the non-inplace path).
            adapter_path = self._validate_adapter_path(adapter_path)
        if expected is not None:
            expected.validate_syntax()
            if (
                expected.expected_model_path
                or expected.expected_snapshot_revision is not None
            ) and not expected.expected_engine_generation:
                # A path/revision pin on a registered-but-unloaded entry can
                # be REFUTED from registered metadata alone — fail closed
                # before get_engine lazily loads a wrong model (review I4).
                pinned_entry = self.get_entry(model_id)
                if pinned_entry is not None:
                    if pinned_entry.alias_of:
                        pinned_entry = (
                            self.get_entry(pinned_entry.alias_of) or pinned_entry
                        )
                    if pinned_entry.engine is None and pinned_entry.model_path:
                        canon_path, canon_rev = canonical_model_identity(
                            pinned_entry.model_path
                        )
                        if expected.expected_model_path and canon_path != str(
                            Path(expected.expected_model_path).expanduser().resolve()
                        ):
                            raise ExecutionIdentityMismatch(
                                field="model_path",
                                reason=(
                                    f"registered model path {canon_path} "
                                    f"does not match expected "
                                    f"{expected.expected_model_path}"
                                ),
                            )
                        if (
                            expected.expected_snapshot_revision is not None
                            and canon_rev != expected.expected_snapshot_revision
                        ):
                            raise ExecutionIdentityMismatch(
                                field="snapshot_revision",
                                reason=(
                                    f"registered snapshot revision "
                                    f"{canon_rev!r} does not match expected "
                                    f"{expected.expected_snapshot_revision!r}"
                                ),
                            )
            if expected.expected_adapter_sha256 and adapter_path:
                current_digest = adapter_sha256(
                    str(Path(adapter_path).expanduser().resolve())
                )
                if current_digest != expected.expected_adapter_sha256:
                    raise ExecutionIdentityMismatch(
                        field="adapter_sha256",
                        reason=(
                            f"adapter at {adapter_path} hashes to "
                            f"{current_digest}, expected "
                            f"{expected.expected_adapter_sha256}"
                        ),
                    )
            # A generation pin names a specific live resident engine.
            # Registered metadata alone can never satisfy it — fail closed
            # BEFORE get_engine would lazily load a fresh engine (a fresh
            # attach would mint a different generation anyway).
            if expected.expected_engine_generation:
                pinned_entry = None
                if self._inplace_swap and adapter_path:
                    # Mirror get_engine's in-place routing: with the flag on
                    # and a live base, a digest-pinned adapter request is
                    # served from the BASE resident engine (no derived
                    # entry exists). Found by the #2018 real-model smoke.
                    base_entry = self.get_entry(model_id)
                    if base_entry is not None and base_entry.engine is not None:
                        pinned_entry = base_entry
                if pinned_entry is None:
                    pinned_entry = self.get_entry(
                        self._adapter_key(model_id, adapter_path)
                    )
                if (
                    pinned_entry is None
                    or pinned_entry.engine is None
                    or (not pinned_entry.generation)
                ):
                    raise ExecutionIdentityMismatch(
                        field="engine_generation",
                        reason=(
                            "identity-pinned execution requires a live "
                            "resident engine; no engine is currently loaded "
                            f"for {model_id}"
                        ),
                    )
        engine = await self.get_engine(
            model_id,
            force_lm=force_lm,
            _lease=True,
            runtime_settings=runtime_settings,
            adapter_path=adapter_path,
            expected_adapter_sha256=(
                expected.expected_adapter_sha256 if expected else None
            ),
        )
        try:
            entry = self.get_entry(self._adapter_key(model_id, adapter_path))
            if entry is None or entry.engine is not engine:
                entry = self.get_entry(model_id)
            identity = self.capture_execution_identity(
                requested_model_id=model_id,
                adapter_path=adapter_path,
                engine=engine,
                expected=expected,
            )
            if entry is not None and entry.engine is engine:
                if entry.generation != identity.engine_generation:
                    raise ExecutionIdentityMismatch(
                        field="engine_generation",
                        reason=(
                            "engine generation changed between acquisition "
                            "and identity capture"
                        ),
                    )
        except Exception:
            await self.release_engine(model_id, adapter_path=adapter_path)
            raise
        return engine, identity

    async def load_adapter_with_identity(
        self,
        base_model_id: str,
        adapter_path: str,
        expected_adapter_sha256: str,
        reload: bool = True,
        provenance_confirmed: bool = False,
    ) -> ExecutionIdentity:
        """Verified adapter load/reload keyed by expected content (#2018).

        Hashes and authorizes the adapter bytes BEFORE touching the
        resident engine. Refuses active leases; with reload=True and an
        idle base, atomically evicts the stale staged delta/derived entry
        and loads the verified bytes. Never silently replaces on
        reload=False.
        """
        if not re.fullmatch(r"[0-9a-f]{64}", expected_adapter_sha256):
            raise ExecutionIdentityMismatch(
                field="adapter_sha256",
                reason=(
                    "expected_adapter_sha256 must be 64 lowercase hex " "characters"
                ),
            )
        if self.get_entry(base_model_id) is None:
            # Same resolution contract as get_engine_with_identity: HF ids
            # and local paths must land on the canonical registry key before
            # the live-base check (found by the #2018 real-model smoke).
            base_model_id = await self._ensure_local_path_registered(base_model_id)
            base_model_id = self._resolve_hf_repo_id(base_model_id)
        base_entry = self.get_entry(base_model_id)
        if base_entry is None or base_entry.engine is None:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=(
                    f"model {base_model_id!r} is not a live resident engine; "
                    "verified adapter load requires a loaded base"
                ),
            )
        adapter_path = self._validate_adapter_path(adapter_path)
        # M2 (#2018 review): hashing a full adapter file is blocking I/O +
        # CPU; keep it off the event loop so concurrent requests are not
        # stalled by a large verified reload.
        actual_digest = await asyncio.to_thread(adapter_sha256, adapter_path)
        if actual_digest != expected_adapter_sha256:
            logger.info(
                "verified adapter load rejected: base=%s path=%s expected=%s actual=%s",
                base_model_id,
                adapter_path,
                expected_adapter_sha256,
                actual_digest,
            )
            raise ExecutionIdentityMismatch(
                field="adapter_sha256",
                reason=(
                    f"adapter at {adapter_path} hashes to {actual_digest}, "
                    f"expected {expected_adapter_sha256}"
                ),
            )
        # P49: training-manifest provenance. A present manifest must be
        # tamper-free and match the verified weights bytes; live-traffic-
        # derived sources require explicit operator confirmation. Missing
        # manifest = legacy adapter, allowed (T2 policy is future opt-in).
        from .adapter_provenance import check_adapter_provenance

        provenance = await asyncio.to_thread(
            check_adapter_provenance, adapter_path, confirmed=provenance_confirmed
        )
        logger.info(
            "verified adapter load provenance: base=%s path=%s tier=%s",
            base_model_id,
            adapter_path,
            provenance["tier"],
        )
        derived_key = self._adapter_key(base_model_id, adapter_path)
        derived_entry = self.get_entry(derived_key)
        leased = base_entry.in_use > 0 or (
            derived_entry is not None and derived_entry.in_use > 0
        )
        # Lease refusal must precede the resident cache hit: a matching
        # resident delta means nothing would be replaced, but the contract
        # is fail-closed — ANY verified reload during an active lease is
        # refused (found by the #2018 real-model smoke step 7).
        if leased:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=(
                    f"base {base_model_id!r} or its derived adapter entry has "
                    "an active lease; verified reload requires an idle base"
                ),
            )
        lock = self._swap_lock(base_model_id)
        async with lock:
            # M3 (#2018 review): the resident-cache hit previously captured
            # identity OUTSIDE the swap lock, so a concurrent verified
            # reload for the same base could interleave between the
            # resident check and the capture. Hold the lock across both.
            staged = self._adapter_delta_pool
            resident = staged.get(base_model_id, adapter_path) if staged else None
            if resident is not None and resident.adapter_sha256 == actual_digest:
                identity = self.capture_execution_identity(
                    requested_model_id=base_model_id, adapter_path=adapter_path
                )
                return identity
            if not reload:
                raise ExecutionIdentityMismatch(
                    field="adapter_sha256",
                    reason=(
                        "stale or absent resident adapter and reload=false; no "
                        "silent replacement is performed"
                    ),
                )
            recheck = self.get_entry(base_model_id)
            if recheck is None or recheck.engine is None:
                raise ExecutionIdentityMismatch(
                    field="engine_generation",
                    reason=(
                        f"base {base_model_id!r} was unloaded during verified " "reload"
                    ),
                )
            if recheck.in_use > 0:
                raise ExecutionIdentityMismatch(
                    field="engine_generation",
                    reason=(
                        f"base {base_model_id!r} acquired a lease during "
                        "verified reload"
                    ),
                )
            # Re-resolve the derived entry INSIDE the lock: a lease taken
            # (or an entry created) between the outer check and this lock
            # must be seen, mirroring the base re-check above (review I3).
            current_derived = self.get_entry(derived_key)
            if current_derived is not None:
                if current_derived.in_use > 0:
                    raise ExecutionIdentityMismatch(
                        field="engine_generation",
                        reason=(
                            f"derived adapter entry {derived_key!r} acquired "
                            "a lease during verified reload"
                        ),
                    )
                async with self._lock:
                    await self._detach_engine(derived_key)
                    self._entries.pop(derived_key, None)
            if staged is None:
                # Fresh boot: no prefetch has created the staged-adapter
                # pool yet. Verified load must lazily init it (same pattern
                # as prefetch_adapter) instead of 500ing on None.
                from ..adapter.pool import AdapterPool

                staged = self._adapter_delta_pool = AdapterPool(
                    max_resident_adapters=self._max_adapter_engines,
                    memory_budget_mb=int(
                        os.getenv("FUSION_LORA_DELTA_BUDGET_MB", "8192")
                    ),
                )
            await staged.evict(base_model_id, adapter_path)
            verified = await staged.get_adapter(
                base_model_id,
                adapter_path,
                expected_adapter_sha256=expected_adapter_sha256,
            )
            logger.info(
                "verified adapter load complete: base=%s path=%s sha256=%s bytes=%d",
                base_model_id,
                adapter_path,
                verified.adapter_sha256,
                verified.memory_bytes,
            )
        identity = self.capture_execution_identity(
            requested_model_id=base_model_id, adapter_path=adapter_path
        )
        return identity

    async def unload_if_idle_unpinned(self, model_id: str) -> bool:
        """Unload a loaded engine only when it is idle and not pinned."""
        # Detach + settle both OUTSIDE the lock. _detach_engine awaits
        # entry.engine.safe_evict() (30s timeout) / stop() — a slow op that
        # must NOT run under self._lock, and the ~settle barrier blocks every
        # concurrent get_engine. Set the is_unloading marker under the lock
        # (get_engine's fast-path bails off and waits), release it, then
        # detach + settle unlocked. Mirrors release_engine + unload_engine_async.
        # (code-review #74, #0907 AS-4)
        async with self._lock:
            entry = self._entries.get(model_id)
            if (
                entry is None
                or entry.engine is None
                or entry.is_loading
                or entry.is_pinned
                or entry.in_use > 0
                or entry.unloading_count > 0
            ):
                return False

            if self._entry_has_active_requests(entry):
                entry.last_access = time.time()
                return False

            self._claim_entry_locked(entry)
        settle_pre = await self._detach_engine(model_id)
        wake_event = None
        async with self._lock:
            entry = self._entries.get(model_id)
            if entry is not None:
                self._release_claim_locked(entry)
                wake_event = entry.loading_event
                entry.loading_event = None
                # P3 (#811): adapter cleanup under the lock we hold.
                self._remove_stale_adapters_locked(model_id)
        if wake_event is not None:
            wake_event.set()
        if settle_pre is not None:
            await self._settle_unloaded_engine(model_id, settle_pre)
        return True

    @asynccontextmanager
    async def acquire(self, model_id: str, force_lm: bool = False):
        """Acquire an engine with an atomic in-use lease.

        The lease is taken under the pool lock at acquire time and always
        released in finally, so the engine cannot be evicted mid-request even
        on exception.
        """
        engine = await self.get_engine(model_id, force_lm=force_lm, _lease=True)
        try:
            yield engine
        finally:
            await self.release_engine(model_id)

    def has_entry(self, model_id: str) -> bool:
        """Return True if model_id has a discovered/registered pool entry."""
        return model_id in self._entries

    def register_engine(
        self,
        model_id: str,
        engine,
        model_path: str = "",
        estimated_size: int = 0,
        alias_of: str = "",
    ) -> None:
        """Register an externally-created engine in the pool."""
        # #1205: model_path must survive registration — the fine-tune
        # service resolves the trainer's model dir via entry.model_path;
        # an empty string made _execute_training call mlx_lm load("") and
        # die on a relative 'config.json' for every serve-booted model.
        self._register_entry(
            model_id,
            model_path,
            "llm",
            "batched",
            engine=engine,
            estimated_size=estimated_size,
            alias_of=alias_of,
        )

    def register_audio_engine_entry(
        self,
        model_id: str,
        model_path: str,
        engine_type: str,
        model_type: str = "llm",
    ) -> None:
        """Register a lazy (engine=None) discovered entry for an audio model
        that discovery could not classify from its non-standard config layout
        (e.g. ACE-Step1.5 ships acestep-v15-turbo/config.json, not a snapshot
        root config). The pool lazy-loads via _load_engine on first request,
        dispatching by engine_type (audio_music -> MusicGenEngine)."""
        self._register_entry(model_id, model_path, model_type, engine_type, engine=None)

    def _register_entry(
        self,
        model_id: str,
        model_path: str,
        model_type: str,
        engine_type: str,
        engine=None,
        estimated_size: int = 0,
        alias_of: str = "",
    ) -> None:
        entry = self._entries.get(model_id)
        created = False
        if entry is None:
            entry = EngineEntry(
                model_id=model_id,
                model_path=model_path,
                model_type=model_type,
                engine_type=engine_type,
                estimated_size=estimated_size,
            )
            self._entries[model_id] = entry
            created = True
        # #1592: only freshly created entries can be alias markers. If an
        # entry already exists (discovery beat the alias registration), it is
        # a real model in its own right — attaching the engine is fine, but
        # tagging it alias_of would hide a legit model from reporting.
        if created and alias_of:
            entry.alias_of = alias_of
        if engine is not None:
            entry.engine = engine
            entry.generation = new_engine_generation()
            logger.info(
                "execution-identity: attached engine for %s generation=%s",
                model_id,
                entry.generation,
            )
            entry.last_access = time.time()
            entry.loaded_at = entry.last_access
            self._current_model_memory += entry.estimated_size
            _mark_pool_shared_if_multi(self._entries)
        logger.info(
            f"Registered entry '{model_id}' in pool (engine_type={engine_type})"
        )

    def _stop_engine_now(self, entry, model_id: str) -> None:
        # #1390: every engine's stop() is a coroutine. The sync unload paths
        # called it without awaiting, which dropped the coroutine (leaking a
        # "never awaited" warning) and skipped the teardown entirely.
        engine = entry.engine
        if engine is None:
            return
        try:
            result = engine.stop()
        except Exception:
            logger.warning("engine.stop() failed for %s", model_id, exc_info=True)
            return
        if not inspect.isawaitable(result):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(result)
            return
        loop.create_task(result)
        logger.info("engine.stop() for %s scheduled on the running loop", model_id)

    def unload_engine(self, model_id: str) -> None:
        """Synchronously remove an engine from pool entries (non-blocking)."""
        entry = self._entries.get(model_id)
        if entry and entry.engine is not None:
            # #209: free latent cache for this model so GPU arrays are reclaimed
            try:
                from ..cache.latent_cache import remove_image_latent_cache

                remove_image_latent_cache(model_id)
            except Exception:
                logger.warning(
                    "latent cache cleanup failed for %s during unload",
                    model_id,
                    exc_info=True,
                )
            # #209: stop engine + reclaim Metal memory (sync path previously
            # relied solely on Python GC which is nondeterministic)
            self._stop_engine_now(entry, model_id)
            entry.engine = None
            entry.generation = ""
            entry.last_access = 0.0
            entry.loaded_at = 0.0
            # Mirror register_engine (+) / unload_engine_async (-): keep the pool's
            # _current_model_memory tracker in sync. Without this the sync
            # unload path (server shutdown / external unregister) leaves the
            # tracker inflated, so pre-load admission over-counts loaded
            # memory and may spuriously evict or reject loads. (code-review #69)
            self._current_model_memory -= entry.estimated_size
            if self._process_memory_enforcer is not None:
                self._process_memory_enforcer.update_loaded_model_bytes(
                    -int(entry.estimated_size)
                )
            # #209: force reclaim Metal memory (sync path previously skipped this)
            # O3.2 (optimization-0914 item 6): route synchronize + clear_cache
            # through get_mlx_executor so the single-threaded LLM executor
            # serializes with async clear_cache calls — prevents interleaved
            # Metal allocator mutations between sync unload and async evict.
            try:
                import gc

                import mlx.core as mx

                gc.collect()
                _f = get_mlx_executor().submit(
                    lambda: (mx.synchronize(), mx.clear_cache())
                )
                _f.result()
            except Exception:
                logger.error(
                    "Metal memory reclaim failed during unregister of %s",
                    model_id,
                    exc_info=True,
                )
            logger.info(f"Unregistered engine '{model_id}' from pool")

    def unregister_engine(self, model_id: str) -> bool:
        """Remove an externally-registered engine entry from the pool entirely.

        Unlike unload_engine which keeps the EngineEntry shell, this deletes
        the entry from _entries so it cannot accumulate stale metadata.
        Returns True if an entry was removed, False if not found.
        """
        entry = self._entries.get(model_id)
        if entry is None:
            return False
        # Stop + cleanup if still loaded
        if entry.engine is not None:
            self._stop_engine_now(entry, model_id)
            # M2: fallback cleanup for _vision_cache if stop() failed
            vc = getattr(entry.engine, "_vision_cache", None)
            if vc is not None:
                try:
                    vc.close()
                except Exception:
                    logger.debug("_vision_cache fallback close failed", exc_info=True)
            try:
                from ..cache.latent_cache import remove_image_latent_cache

                remove_image_latent_cache(model_id)
            except Exception:
                logger.error(
                    "latent cache cleanup failed for %s during unregister",
                    model_id,
                    exc_info=True,
                )
            self._current_model_memory -= entry.estimated_size
            if self._process_memory_enforcer is not None:
                self._process_memory_enforcer.update_loaded_model_bytes(
                    -int(entry.estimated_size)
                )
        del self._entries[model_id]
        # #1027: drop per-base swap-lock + enforcer eviction state so the
        # metadata dicts don't grow unbounded across model churn.
        self._cleanup_adapter_swap_state(model_id)
        logger.info(f"Unregistered entry '{model_id}' from pool (full removal)")
        return True

    def _find_lru_victim(self) -> str | None:
        """
        Find the least recently used non-pinned loaded model.

        Skips models with active inference requests to avoid interrupting
        in-flight generation.

        Returns:
            Model ID of the LRU victim, or None if no evictable model found
        """
        # AS-1 (#0907 audit): _entries is mutated by concurrent load/unload.
        # The admission loop calls this outside self._lock, so iterating the
        # live dict can race with a dict-size change (RuntimeError on Py 3.12+).
        # Take a shallow atomic snapshot (dict.copy() is atomic in CPython) and
        # iterate that. Selection is advisory — the next admission iteration
        # re-checks current usage — so a slightly stale snapshot is safe.
        # #1158: P1_TDM models yield memory first (time-division multiplexing),
        # then P0_DYNAMIC. P0_NEVER_EVICT is never selected (is_pinned=True).
        snapshot = list(self._entries.items())
        p1_candidates = []
        p0_candidates = []
        now = time.monotonic()
        for mid, e in snapshot:
            if e.engine is None or e.is_pinned:
                continue
            if e.in_use > 0:
                continue
            # #1354 H12: a concurrent eviction already claimed this entry.
            # Selecting it again would hand the same engine to a second
            # teardown (two stop() calls on one engine).
            if e.is_unloading:
                logger.debug(f"Skipping victim '{mid}': unload already in progress")
                continue
            if e.ane_pinned:
                logger.debug(f"Skipping victim '{mid}': ANE-pinned (权重常驻)")
                continue
            if self._entry_has_active_requests(e):
                logger.debug(f"Skipping victim '{mid}': has active requests")
                continue
            # H12: recently evicted models sort after everything else, so a
            # reload that immediately loses the race is not thrashed again.
            cooling = 0 < now - (e.last_evicted_at or 0.0) < _EVICTION_COOLDOWN_S
            key = (1 if cooling else 0, e.last_access, mid)
            tier = getattr(e, "priority_tier", "P0_DYNAMIC") or "P0_DYNAMIC"
            if tier == "P1_TDM":
                p1_candidates.append(key)
            else:
                p0_candidates.append(key)
        if p1_candidates:
            p1_candidates.sort()
            victim = p1_candidates[0][2]
            logger.info("TDM eviction: P1 model '%s' yields memory to P0", victim)
            return victim
        if p0_candidates:
            p0_candidates.sort()
            return p0_candidates[0][2]
        return None

    @staticmethod
    def _engine_is_running(engine) -> bool:
        # #1409: liveness probe for the get_engine fast path. Engines that
        # expose is_running() (BatchedEngine / VLMBatchedEngine delegate to
        # the inner EngineCore) report False once stopped, even though the
        # object is still attached to its pool entry. Engines with no
        # liveness surface (media engines) keep the old behaviour of being
        # served as-is, so this gate cannot break them.
        probe = getattr(engine, "is_running", None)
        if not callable(probe):
            return True
        try:
            return bool(probe())
        except Exception:
            logger.warning(
                "engine.is_running() raised for %s — treating as running",
                type(engine).__name__,
                exc_info=True,
            )
            return True

    def _claim_entry_locked(self, entry: EngineEntry) -> None:
        # #1354 H12: mark an entry as claimed by a teardown. Caller holds
        # self._lock. unloading_count is the authoritative "a teardown is
        # running" signal; is_unloading is the service gate get_engine reads.
        entry.is_unloading = True
        entry.unloading_count += 1
        if entry.loading_event is None:
            entry.loading_event = asyncio.Event()

    def _release_claim_locked(self, entry: EngineEntry) -> None:
        # #1354 H12: drop one teardown claim. The service gate clears only
        # when the last claim is gone; a stranded flag with count 0 is
        # force-cleared so the #1001 recovery path keeps working.
        entry.unloading_count = max(0, entry.unloading_count - 1)
        if entry.unloading_count == 0:
            entry.is_unloading = False

    async def _claim_lru_victim(self) -> str | None:
        # #1354 H12: selection and claim under one lock acquisition. The old
        # admission loop picked a victim locklessly and only then called
        # unload_engine_async, so two concurrent admission loops could select
        # the same idle model and run two teardowns against one engine (two
        # stop() calls), and a victim that gained a lease in the gap merely
        # deferred the unload and sent the loop back around.
        # Claiming = setting is_unloading while holding the lock: get_engine's
        # fast path gates on it and waits for loading_event, so no new lease
        # can be taken. unload_engine_async(_marker_already_set=True) clears
        # the marker in its finally block.
        async with self._lock:
            victim = self._find_lru_victim()
            if victim is None:
                return None
            entry = self._entries.get(victim)
            if entry is None or entry.engine is None:
                return None
            if entry.in_use > 0 or entry.is_loading or entry.unloading_count > 0:
                logger.debug(
                    "LRU claim skipped for '%s': in_use=%d loading=%s unloading=%d",
                    victim,
                    entry.in_use,
                    entry.is_loading,
                    entry.unloading_count,
                )
                return None
            self._claim_entry_locked(entry)
            return victim

    async def _detach_engine(self, model_id: str) -> int | None:
        # Stop and detach an engine (set entry.engine = None). Fast teardown:
        # stop + reset activity + drain ready queue + clear entry fields.
        # Returns pre_unload_active for the caller to pass to
        # _settle_unloaded_engine, or None if there was nothing to unload.
        # Caller must hold self._lock (or have set entry.is_loading, as the
        # get_engine reload path does) so a concurrent get_engine fast-path
        # cannot return the engine being stopped. (code-review #74)
        entry = self._entries.get(model_id)
        if not entry or entry.engine is None:
            return None

        logger.info(f"Unloading model: {model_id} (immediate abort)")
        pre_unload_active = mx.get_active_memory()

        try:
            if hasattr(entry.engine, "safe_evict"):
                await entry.engine.safe_evict()
            else:
                await entry.engine.stop()
        except Exception as e:
            logger.warning(f"Error stopping engine for {model_id}: {e}")
            # M2: fallback cleanup for _vision_cache if stop() failed mid-way.
            # VLMBatchedEngine.stop() closes _vision_cache, but if stop() raised,
            # the cache leaks ~1-2GB mx.arrays + background writer thread.
            vc = getattr(entry.engine, "_vision_cache", None)
            if vc is not None:
                try:
                    vc.close()
                except Exception:
                    logger.debug("_vision_cache fallback close failed", exc_info=True)

        # #1595: the immediate-abort stop() above tears the engine down without the normal
        # per-request completion callbacks, so a non-streaming engine's active_requests
        # counter can leak a phantom count (a stale engine then looks permanently busy).
        # Reset it on teardown so has_active_requests() and the status API stay consistent.
        # P2-10: stop() already aborted in-flight work, so any non-zero counter is a
        # phantom (leaked decrement), not a live consumer. Reset unconditionally, but
        # log loudly when the pre-reset counter was non-zero so the leak stays
        # observable instead of being silently zeroed.
        reset = getattr(entry.engine, "_reset_activity_tracking", None)
        if callable(reset):
            pre_count = None
            try:
                pre_count = getattr(entry.engine, "_active_count", None)
            except Exception:
                pass
            if pre_count:
                logger.warning(
                    "Resetting phantom activity counter for %s (pre-reset count=%s) "
                    "— a request likely leaked its decrement; investigate",
                    model_id,
                    pre_count,
                )
            try:
                reset()
            except Exception as e:
                logger.warning(f"Error resetting activity counter for {model_id}: {e}")

        # Yield to the event loop before dropping the engine reference.
        #
        # When abort_all_requests() fires before unload_engine_async(), it sets
        # asyncio Events for each active request.  Server-side streaming
        # generators are then scheduled in the asyncio ready queue, but they
        # cannot run until the event loop gets control.  EngineCore.close()
        # (called inside stop()) blocks the event loop with synchronous
        # .result() calls on the MLX executor -- scheduler.shutdown() and
        # scheduler.deep_reset() -- so those generators are still suspended
        # when stop() returns.
        #
        # If we set entry.engine = None and call gc.collect() immediately,
        # the generators are still alive with a local 'engine' variable
        # referencing the BatchedEngine, keeping its refcount above zero.
        # The model's ~20 GB of MLX weight tensors therefore remain "active"
        # in Metal memory, the settle barrier times out, and subsequent load
        # attempts fail with 507 because the ceiling is still exceeded.
        #
        # A few asyncio.sleep(0) calls drain the ready queue -- generator
        # tear-down is at most a few frames deep -- so that by the time we
        # clear entry.engine and run gc.collect(), no coroutine frame holds
        # a stale engine reference.
        for _ in range(5):
            await asyncio.sleep(0)

        # Clear engine reference before settle barrier
        # #209: free latent cache for this model so GPU arrays are reclaimed
        try:
            from ..cache.latent_cache import remove_image_latent_cache

            remove_image_latent_cache(model_id)
        except Exception:
            logger.warning(
                "latent cache cleanup failed for %s during async unload",
                model_id,
                exc_info=True,
            )
        # M6: purge stale weak-ref owners from model registry
        try:
            from ..model_registry import get_registry

            cleaned = get_registry().cleanup()
            if cleaned:
                logger.debug("model_registry cleanup: %d stale entries", cleaned)
        except Exception:
            logger.debug("model_registry cleanup failed", exc_info=True)
        # #1009: drop any lingering in-place LoRA swap for this base. The
        # swap object holds a reference to the (now-stopping) model; without
        # popping it, the weights stay pinned and gc/clear_cache in the
        # settle barrier cannot reclaim them. Also release the per-base swap
        # lock if it is still held (a mid-swap unload can leave it locked).
        stale_swap = self._active_swap.pop(model_id, None)
        if stale_swap is not None:
            logger.info("inplace_swap: dropping stale swap for %s on unload", model_id)
        stale_lock = self._adapter_swap_locks.pop(model_id, None)
        if stale_lock is not None and stale_lock.locked():
            stale_lock.release()
            logger.warning(
                "inplace_swap: released held swap lock for %s on unload", model_id
            )
        engine_being_detached = entry.engine
        entry.engine = None
        entry.generation = ""
        # Alias entries (registered under an alternate spelling of the same
        # model, e.g. repo-id vs flattened cache-key) share this engine
        # object. Leaving the stopped engine attached to them made get_engine
        # see "attached but not running" (#1409) and reload under the alias
        # key — permanently splitting one model into two live engines.
        cleared_alias_refs: list[str] = []
        for mid, other in self._entries.items():
            if mid == model_id or other.engine is None:
                continue
            if other.engine is engine_being_detached:
                other.engine = None
                other.generation = ""
                other.last_access = 0.0
                other.loaded_at = 0.0
                cleared_alias_refs.append(mid)
        if cleared_alias_refs:
            logger.info(
                "unload: cleared alias engine ref(s) sharing stopped engine of %s: %s",
                model_id,
                cleared_alias_refs,
            )
        # #1409: a teardown cancelled between stop() and this line leaves a
        # stopped engine attached to the entry; get_engine's liveness gate
        # detects that and detaches + reloads instead of serving it.
        # RC-3 (#811 audit 0906): notify the Server so it drops its
        # engine_cores reference for this model. Without this, an unload
        # via LRU eviction / admin route / TTL (not Server.unload_model)
        # leaves a stale AsyncEngineCore in Server.engine_cores, pinning
        # the model's MLX weights in memory long after the pool freed them.
        cb = self._on_engine_detached
        if cb is not None:
            try:
                cb(model_id)
            except Exception:
                logger.debug(
                    "on_engine_detached callback failed for %s",
                    model_id,
                    exc_info=True,
                )
        entry.last_access = 0.0
        entry.loaded_at = 0.0
        entry.last_evicted_at = time.monotonic()
        entry.actual_size = None
        entry.abort_requested = False
        entry.pending_unload_reason = None
        entry.runtime_settings_signature = None
        # P3 (#811): the LoRA adapter-entry cleanup (#209-M1) used to live
        # here, but _detach_engine is called OUTSIDE self._lock by all
        # callers (the lock block ends before the await _detach_engine call;
        # AS-4 (#0907 audit) moved release_engine / unload_if_idle_unpinned
        # to the same lockless-detach pattern as unload_engine_async).
        # Deleting from self._entries lockless raced a concurrent get_engine
        # (which holds self._lock and iterates _entries). Moved to
        # _remove_stale_adapters_locked, invoked by each caller inside its
        # own lock context (re-acquired after detach).
        return pre_unload_active

    def _remove_stale_adapters_locked(self, model_id: str) -> None:
        # #209-M1 + P3 (#811): remove LoRA adapter entries whose base model
        # was just unloaded. MUST be called with self._lock held — every
        # other _entries mutation takes it, and a concurrent get_engine
        # iterating _entries would observe a half-deleted dict otherwise.
        adapter_prefix = f"{model_id}::lora::"
        stale_adapters = [k for k in self._entries if k.startswith(adapter_prefix)]
        for ak in stale_adapters:
            del self._entries[ak]
            logger.info("removed stale adapter entry: %s", ak)

    async def unload_engine_async(
        self,
        model_id: str,
        with_settle: bool = True,
        caller_holds_lock: bool = False,
        _marker_already_set: bool = False,
    ) -> UnloadResult:
        # #1351: returns a structured UnloadResult instead of None so callers
        # can tell a real teardown ("unloaded") from a deferred leased engine
        # ("deferred") and from an unknown/unloaded entry ("not_loaded").
        # Every path logs, including the no-op ones.
        #
        # Full unload (detach + settle). Used by get_engine's reload/evict
        # path (called outside the lock, guarded by entry.is_loading) and by
        # _unload_pending_if_idle_locked (memory_enforcer path). Callers that
        # hold the pool lock (release_engine / unload_if_idle_unpinned) must
        # instead call _detach_engine under the lock and _settle_unloaded_engine
        # outside it, so the ~settle barrier does not block all get_engine.
        # (code-review #74)
        #
        # with_settle=False is the fast teardown path: detach + decrement the
        # memory counter from the estimate + wake the enforcer, WITHOUT the
        # gc/synchronize/clear_cache + 10-round poll barrier. Use it when the
        # caller does not need a precise post-unload memory baseline; this is
        # the same recovery contract as the settle-indeterminate branch (the
        # #1623 max() in get_engine re-reads the live gauge, so estimate drift
        # self-corrects on the next admission).
        # P1-4: acquire an is_unloading marker under the lock so a concurrent
        # get_engine for this victim bails off the fast path (the engine is
        # about to be stopped lockless). Reload-path callers already hold
        # is_loading=True on the same entry and serve no engine during reload,
        # so skip the marker there to avoid clearing their load flag.
        # P3-3: _evict_idle_lru_for_prefill sets the marker under the lock then
        # releases it before calling here with _marker_already_set=True, so the
        # slow settle does not block all get_engine. We clear the marker in the
        # finally under the lock in that case.
        #
        # #1351: resolve the request id to the registry key that actually holds
        # the engine (same resolution get_engine applies). Routes already pass
        # an entry key, but admin/programmatic callers may send an alias or a
        # slash-form repo id; without this the unload matched no entry and
        # reported nothing. Reads _entries only — safe under caller_holds_lock.
        resolved_id = self._resolve_hf_repo_id(model_id, log_level=logging.DEBUG)
        if resolved_id != model_id:
            logger.info(
                "unload_engine_async: resolved %s -> %s (registry key)",
                model_id,
                resolved_id,
            )
        model_id = resolved_id
        marker_set = False
        if _marker_already_set:
            marker_set = True
        elif caller_holds_lock:
            entry = self._entries.get(model_id)
            # #1354 H12: another teardown already claimed this entry. Running
            # _detach_engine again would call stop() on the engine a second
            # time (use-after-stop / garbled teardown). The in-flight unload
            # finishes the job and clears the marker. A stranded is_unloading
            # flag (unloading_count == 0, #1001) still proceeds as recovery.
            if entry is not None and entry.unloading_count > 0:
                logger.info(
                    "unload_engine_async('%s') skipped: unload already in "
                    "progress (#1354 H12)",
                    model_id,
                )
                return
            if entry is not None and entry.engine is not None and not entry.is_loading:
                # R-6 (#811): never stop() an engine a concurrent get_engine
                # leased (in_use > 0) — doing so causes use-after-stop (garbage
                # output / hang) once the lease holder runs. Defer via the
                # pending-unload marker so _unload_pending_if_idle_locked drains
                # it after leases release instead of racing the stop.
                # NOTE: only a *real* lease (in_use > 0) defers. A phantom
                # active count (in_use == 0, has_active_requests() True from a
                # leaked decrement — the #1595 case) has no live consumer, so
                # teardown proceeds and the reset at the detach path zeroes the
                # stale counter. Deferring on a phantom would leave the leak
                # uncleaned and the engine permanently "busy".
                if entry.in_use > 0:
                    # #1261: a DEAD engine's leases belong to requests the
                    # recovery path has just force-failed (their release
                    # paths drop the lease count as they unwind) — they can
                    # never complete on their own, so deferring would
                    # deadlock the EF-1 reload (a restart was the only
                    # recovery). A live engine keeps the R-6 use-after-stop
                    # guard untouched.
                    _dead = getattr(entry.engine, "is_dead", None)
                    if callable(_dead) and _dead():
                        logger.warning(
                            "unload_engine_async('%s'): engine is dead with "
                            "%d stale lease(s) — proceeding with teardown "
                            "(#1261 dead-engine override)",
                            model_id,
                            entry.in_use,
                        )
                    else:
                        self._mark_pending_unload_locked(
                            model_id,
                            "unload_engine_async: deferred (busy)",
                        )
                        reason = (
                            f"in_use={entry.in_use} "
                            f"busy={self._entry_has_active_requests(entry)}"
                        )
                        logger.info(
                            "unload_engine_async('%s') deferred: %s "
                            "(#811 R-6 use-after-stop guard, #1351)",
                            model_id,
                            reason,
                        )
                        return UnloadResult(
                            status="deferred",
                            model_id=model_id,
                            reason=reason,
                        )
                self._claim_entry_locked(entry)
                marker_set = True
        else:
            async with self._lock:
                entry = self._entries.get(model_id)
                if entry is not None and entry.unloading_count > 0:
                    logger.info(
                        "unload_engine_async('%s') skipped: unload already in "
                        "progress (#1354 H12)",
                        model_id,
                    )
                    return
                if (
                    entry is not None
                    and entry.engine is not None
                    and not entry.is_loading
                ):
                    if entry.in_use > 0:
                        # R-6 (#811): real lease — defer to avoid
                        # use-after-stop. See the caller_holds_lock branch
                        # for the phantom-vs-real-lease rationale.
                        # #1261: except a DEAD engine — its leases are the
                        # wedge victims being failed by recovery, and the
                        # EF-1 reload must not deadlock behind them.
                        _dead = getattr(entry.engine, "is_dead", None)
                        if callable(_dead) and _dead():
                            logger.warning(
                                "unload_engine_async('%s'): engine is dead "
                                "with %d stale lease(s) — proceeding with "
                                "teardown (#1261 dead-engine override)",
                                model_id,
                                entry.in_use,
                            )
                        else:
                            self._mark_pending_unload_locked(
                                model_id,
                                "unload_engine_async: deferred (busy)",
                            )
                            reason = (
                                f"in_use={entry.in_use} "
                                f"busy={self._entry_has_active_requests(entry)}"
                            )
                            logger.info(
                                "unload_engine_async('%s') deferred: %s "
                                "(#811 R-6 use-after-stop guard, #1351)",
                                model_id,
                                reason,
                            )
                            return UnloadResult(
                                status="deferred",
                                model_id=model_id,
                                reason=reason,
                            )
                    self._claim_entry_locked(entry)
                    marker_set = True
        try:
            pre_unload_active = await self._detach_engine(model_id)
            if pre_unload_active is None:
                # #1351: no entry, or an entry with no engine attached. This
                # used to return silently (indistinguishable from a teardown).
                logger.info(
                    "unload_engine_async('%s'): not loaded — nothing to unload (#1351)",
                    model_id,
                )
                return UnloadResult(
                    status="not_loaded",
                    model_id=model_id,
                    reason="no loaded engine for this model",
                )
            # CS-1 (#811 audit 0906): invalidate cached completions for this
            # model on unload. The response-cache fingerprint keys on the
            # alias string, not weight revision/quant, so a re-pull or quant
            # swap under the same alias would otherwise return stale
            # completions for up to TTL (silent wrong-model output).
            try:
                from ..cache.response_cache import get_response_cache

                get_response_cache().invalidate_model(model_id)
            except Exception:
                logger.debug(
                    "response_cache invalidate_model('%s') failed",
                    model_id,
                    exc_info=True,
                )
            # CS-2 (#811 audit 0906): invalidate session-tail latent caches
            # for this model on unload. A re-pull/quant swap under the same
            # alias would otherwise hand a stale tail-frame latent to the
            # next multi-shot continuation (silent frame corruption).
            try:
                from ..cache.latent_cache import remove_session_tail_model

                remove_session_tail_model(model_id)
            except Exception:
                logger.debug(
                    "session_tail invalidate('%s') failed",
                    model_id,
                    exc_info=True,
                )
            # CS-1b (#811 audit 0906): drop the per-model image latent cache
            # too (VAE-encoded first-frame reuse). Same re-pull/quant hazard.
            try:
                from ..cache.latent_cache import remove_image_latent_cache

                remove_image_latent_cache(model_id)
            except Exception:
                logger.debug(
                    "image_latent invalidate('%s') failed",
                    model_id,
                    exc_info=True,
                )
            # P3 (#811): _detach_engine no longer deletes stale LoRA adapter
            # entries (it ran lockless here — the lock block ended before
            # the await above). Remove them now under the lock so a
            # concurrent get_engine iterating _entries cannot observe a
            # half-deleted dict. asyncio.Lock is not reentrant: a
            # caller_holds_lock=True caller still holds self._lock through
            # this whole call, so call the helper directly; the lockless
            # callers acquire the lock here.
            if caller_holds_lock:
                self._remove_stale_adapters_locked(model_id)
            else:
                async with self._lock:
                    self._remove_stale_adapters_locked(model_id)
            if with_settle:
                await self._settle_unloaded_engine(model_id, pre_unload_active)
            else:
                entry = self._entries.get(model_id)
                if entry is not None:
                    # E-21 (#811): the unload decrement races the load
                    # increment at the end of _load_engine (phase 2, lockless).
                    # We do NOT take self._lock here: with_settle=False callers
                    # include _unload_pending_if_idle_locked (holds the lock)
                    # and shutdown (holds the lock), and asyncio.Lock is not
                    # reentrant. The is_unloading / is_loading markers already
                    # serialize load-vs-unload for the same model.
                    self._current_model_memory -= entry.estimated_size
                logger.debug(
                    f"Fast unload (no settle) for '{model_id}': "
                    f"estimate={format_size(entry.estimated_size if entry else 0)}, "
                    f"active_memory={format_size(pre_unload_active)}"
                )
                self._wake_process_memory_enforcer()
            # #1351: freed_bytes is best-effort — mx.get_active_memory() is a
            # process-global gauge, so concurrent loads can mask (or invert)
            # the delta. Never report a negative figure as freed.
            freed_bytes = None
            try:
                freed_bytes = max(0, int(pre_unload_active - mx.get_active_memory()))
            except Exception:
                logger.debug(
                    "unload_engine_async('%s'): freed_bytes unavailable",
                    model_id,
                    exc_info=True,
                )
            logger.info(
                "unload_engine_async('%s'): unloaded (freed=%s, #1351)",
                model_id,
                format_size(freed_bytes) if freed_bytes is not None else "n/a",
            )
            return UnloadResult(
                status="unloaded",
                model_id=model_id,
                freed_bytes=freed_bytes,
            )
        finally:
            if marker_set:
                if caller_holds_lock:
                    entry = self._entries.get(model_id)
                    if entry is not None:
                        self._release_claim_locked(entry)
                        event = entry.loading_event
                        entry.loading_event = None
                    else:
                        event = None
                else:
                    # _marker_already_set and the lockless reload/evict path
                    # both arrive here without the lock held; re-acquire it to
                    # clear the marker + wake waiters consistently with the
                    # fast-path read (which happens under the lock).
                    async with self._lock:
                        entry = self._entries.get(model_id)
                        if entry is not None:
                            self._release_claim_locked(entry)
                            event = entry.loading_event
                            entry.loading_event = None
                        else:
                            event = None
                if event is not None:
                    event.set()

    async def _bounded_mlx_sync_clear(
        self, loop, label: str = "settle", timeout: float | None = None
    ) -> None:
        # #1001: mx.synchronize() drains all in-flight Metal command buffers
        # on the shared single-thread mlx executor. Under GPU contention
        # (concurrent 27B LLM prefill on the same Metal device) or a stuck
        # command buffer, synchronize() blocks that executor thread
        # indefinitely. _settle_unloaded_engine ran these calls unbounded,
        # so a blocked synchronize stranded entry.is_unloading=True forever
        # — every subsequent get_engine for the evicted model waited on
        # loading_event indefinitely (silent client hang after eviction,
        # only a "already loading — waiting" pool log). Bound it: on
        # timeout, log loudly and proceed. The orphaned executor thread
        # keeps running to completion; the memory accounting self-corrects
        # via the live-gauge re-read in admission (the #1623 max() in
        # get_engine), so proceeding without a settled baseline is safe.
        if timeout is None:
            try:
                timeout = float(os.environ.get("FUSION_MLX_SYNC_TIMEOUT", "30"))
            except ValueError:
                logger.warning(
                    "Invalid FUSION_MLX_SYNC_TIMEOUT=%r, falling back to 30s",
                    os.environ.get("FUSION_MLX_SYNC_TIMEOUT"),
                )
                timeout = 30.0
        try:
            await asyncio.wait_for(
                loop.run_in_executor(
                    get_mlx_executor(), lambda: (mx.synchronize(), mx.clear_cache())
                ),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning(
                "mx.synchronize()+clear_cache timed out after %.1fs (%s) — "
                "Metal device likely stuck/contended; proceeding without a "
                "settled memory baseline (admission re-reads the live gauge).",
                timeout,
                label,
            )

    async def _settle_unloaded_engine(
        self, model_id: str, pre_unload_active: int
    ) -> None:
        # Memory settle barrier after _detach_engine detached the engine
        # (entry.engine is already None). Polls mx.get_active_memory() to
        # verify Metal buffers are actually reclaimed before updating the
        # memory tracking counter. Safe to run WITHOUT the pool lock: the
        # engine is detached, so get_engine's fast-path sees entry.engine is
        # None and goes to the load path rather than returning a half-stopped
        # engine. (code-review #74)
        entry = self._entries.get(model_id)
        if entry is None:
            return
        # Force garbage collection to release memory.
        # Run mx.clear_cache on the global MLX executor to avoid concurrent
        # Metal operations with running engines. See issue #85.
        # Synchronize before clearing to prevent releasing Metal buffers
        # still referenced by in-flight command buffers. See issue #300.
        gc.collect()
        loop = asyncio.get_running_loop()
        # #1001: bounded — a blocked mx.synchronize() must not strand
        # is_unloading forever (silent post-eviction TTS hang).
        await self._bounded_mlx_sync_clear(loop, label=f"settle-init:{model_id}")
        gc.collect()
        # clear_cache releases C++ Metal buffer wrappers — second GC pass
        # collects the Python-side objects freed by the C++ destructors

        # Memory settle barrier: poll actual freed memory instead of
        # trusting the cumulative _current_model_memory estimate.
        # Scale tolerance with model size: estimated_size includes a 5%
        # overhead factor (model_discovery.py) that may not be reflected in
        # actual freed memory. Use 2 GB floor for small models. See #768.
        settle_tolerance = max(2 * 1024**3, int(entry.estimated_size * 0.05))
        min_expected_freed = max(0, entry.estimated_size - settle_tolerance)
        settled = False
        settle_indeterminate = False
        for _settle_round in range(5):
            active_now = mx.get_active_memory()
            actual_freed = pre_unload_active - active_now
            if actual_freed >= min_expected_freed:
                settled = True
                logger.debug(
                    f"Settle round {_settle_round + 1} for '{model_id}': "
                    f"freed={format_size(actual_freed)} "
                    f"(need>={format_size(min_expected_freed)}) - settled"
                )
                break
            if self._other_entries_serving(model_id):
                # actual_freed is a delta of the process-global MLX gauge,
                # so while another engine allocates (prefill/KV growth) the
                # amount freed by THIS unload is unmeasurable — the delta can
                # even read negative. Burning settle rounds here serializes
                # gc/synchronize/clear_cache against live decode for seconds,
                # under memory pressure, with the enforcer holding the pool
                # lock. Bail out instead: pre-load admission re-reads the
                # live gauge, so nothing downstream trusts this sample.
                settle_indeterminate = True
                logger.info(
                    f"Settle for '{model_id}' indeterminate under concurrent "
                    f"activity (freed={format_size(actual_freed)}, "
                    f"need>={format_size(min_expected_freed)}); skipping "
                    f"settle wait"
                )
                break
            logger.debug(
                f"Settle round {_settle_round + 1} for '{model_id}': "
                f"freed={format_size(actual_freed)} "
                f"(need>={format_size(min_expected_freed)}) - retry"
            )
            await asyncio.sleep(0.5)
            gc.collect()
            # #1001: bounded sync+clear per settle retry round.
            await self._bounded_mlx_sync_clear(loop, label=f"settle-retry:{model_id}")

        # Release memory tracking AFTER barrier
        # E-21 (#811): the unload decrement races the load increment at the
        # end of _load_engine (phase 2, lockless). We do NOT take self._lock
        # here because (a) the is_unloading / is_loading markers already
        # serialize load-vs-unload for the same model (a settling model had
        # entry.engine=None set by _detach_engine, so a concurrent get_engine
        # starts a fresh load whose increment lands after this decrement —
        # correct order), and (b) shutdown() calls this under self._lock, and
        # asyncio.Lock is not reentrant — acquiring it here would deadlock.
        self._current_model_memory -= entry.estimated_size

        if settle_indeterminate:
            # #1335: re-read the live gauge once and log the residual so a
            # skipped settle is not reported as a clean release. The counter
            # is decremented above regardless, and admission re-reads this
            # same gauge (#1623 max()) — so only genuinely unreleased memory
            # can keep resident inflated, never a cached counter figure.
            try:
                live_after_skip = max(
                    int(mx.get_active_memory()), int(get_phys_footprint())
                )
            except Exception:  # noqa: BLE001
                live_after_skip = 0
            if live_after_skip > 0:
                logger.warning(
                    "Settle skipped for '%s': live memory %s still resident "
                    "(tracked model memory now %s) — admission re-reads the "
                    "live gauge (#1335)",
                    model_id,
                    format_size(live_after_skip),
                    format_size(self._current_model_memory),
                )

        if settled:
            logger.info(
                f"Unloaded model: {model_id}, "
                f"freed={format_size(actual_freed)} "
                f"(expected>={format_size(min_expected_freed)}), "
                f"active_memory: {format_size(active_now)} (settled)"
            )
        elif settle_indeterminate:
            # Settle wait skipped (logged above). Emergency reclaim is
            # deliberately skipped too: its gc + synchronize + clear_cache
            # rounds would stall the live engines that made the measurement
            # indeterminate in the first place. Recovery is not lost:
            # _wake_process_memory_enforcer() below triggers an immediate
            # enforcer re-poll, and pre-load admission re-reads the live gauge
            # alongside the tracked accumulator (the #1623 max() in
            # get_engine), so any unreleased memory stays visible to both.
            pass
        else:
            # Barrier timed out - this is expected for Metal/MLX: the
            # memory is cached internally and WILL be reused on next load.
            logger.info(
                f"Settle barrier: '{model_id}' freed={format_size(actual_freed)} "
                f"(expected>={format_size(min_expected_freed)}), "
                f"Metal cache will reuse on next load"
            )
            for _ in range(3):
                gc.collect()
                # #1001: bounded sync+clear per emergency reclaim round.
                await self._bounded_mlx_sync_clear(
                    loop, label=f"settle-emergency:{model_id}"
                )
                await asyncio.sleep(1.0)
            active_after = mx.get_active_memory()
            # #951-downstream: the residual margin was a flat +8GB, which
            # under-warns for video latents (a 49-frame 1344x768 run leaves
            # ~16GB residual after reclaim). Scale the tolerance with the
            # model's own footprint so video-class workloads do not log a
            # spurious "high residual" warning on every reclaim. The floor
            # stays 8GB for small LLMs.
            _residual_tol = max(8 * 1024**3, int(self._current_model_memory * 0.20))
            if active_after > self._current_model_memory + _residual_tol:
                logger.warning(
                    f"Emergency reclaim high residual for '{model_id}': "
                    f"active_memory={format_size(active_after)} "
                    f"(expected ≤{format_size(self._current_model_memory + _residual_tol)})"
                )
            else:
                logger.info(
                    f"Emergency reclaim succeeded: "
                    f"active_memory={format_size(active_after)}"
                )

        self._wake_process_memory_enforcer()

    async def _unload_other_dflash_engines(self, model_id: str) -> None:
        """Unload other idle DFlash engines before starting a new one.

        dflash-mlx installs target hooks on shared Python classes and owns a
        process-global runtime cache manager, so multiple loaded DFlash engines
        can leak state across model switches.
        """
        victims: list[str] = []
        blocked: list[str] = []
        for mid, e in self._entries.items():
            if mid == model_id or e.engine is None:
                continue
            if type(e.engine).__name__ != "DFlashEngine":
                continue
            if e.is_loading or e.in_use > 0:
                blocked.append(mid)
                continue
            try:
                if e.engine.has_active_requests():
                    blocked.append(mid)
                    continue
            except AttributeError:
                pass
            if e.is_pinned:
                blocked.append(f"{mid} (pinned)")
                continue
            victims.append(mid)

        if blocked:
            raise RuntimeError(
                "Cannot load DFlash model "
                f"'{model_id}' while another DFlash engine is active: "
                f"{', '.join(blocked)}"
            )

        for victim in victims:
            logger.info(
                "Unloading DFlash model '%s' before loading '%s' because "
                "dflash runtime hooks/cache are process-global",
                victim,
                model_id,
            )
            await self.unload_engine_async(victim)

    @staticmethod
    def _resolve_scheduler_from_engine(engine: object) -> object | None:
        scheduler = getattr(engine, "scheduler", None)
        if scheduler is not None:
            return scheduler
        try:
            return engine._engine.engine.scheduler  # type: ignore[attr-defined]
        except AttributeError:
            return None

    @staticmethod
    def _model_memory_plan(entry: EngineEntry) -> object | None:
        if entry.engine is None:
            return None
        scheduler = EnginePool._resolve_scheduler_from_engine(entry.engine)
        if scheduler is None:
            return None
        getter = getattr(scheduler, "get_memory_plan", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:
            return None

    @staticmethod
    def _model_memory_plan_dict(entry: EngineEntry) -> dict | None:
        plan = EnginePool._model_memory_plan(entry)
        if plan is None:
            return None
        to_dict = getattr(plan, "to_dict", None)
        if callable(to_dict):
            try:
                return to_dict()
            except Exception:
                return None
        return None

    def _is_idle_for_prefill_eviction(self, entry: EngineEntry) -> bool:
        engine = entry.engine
        if engine is None or entry.is_pinned or entry.is_loading or entry.in_use > 0:
            return False
        if self._entry_has_active_requests(entry):
            return False

        scheduler = self._resolve_scheduler_from_engine(engine)
        if scheduler is None:
            return True
        for attr in ("running", "waiting", "prefilling", "requests"):
            value = getattr(scheduler, attr, None)
            if value:
                return False
        return True

    def _find_lru_prefill_eviction_victim(self, *, exclude_model_id: str) -> str | None:
        candidates = []
        for mid, entry in self._entries.items():
            if mid == exclude_model_id:
                continue
            if self._is_idle_for_prefill_eviction(entry):
                candidates.append((entry.last_access, mid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    async def _evict_idle_lru_for_prefill(
        self,
        exclude_model_id: str,
        eviction_request: object,
    ) -> bool:
        """Evict idle LRU models until the requested prefill step should fit."""
        target = int(getattr(eviction_request, "target_cap_bytes", 0) or 0)
        predicted = int(getattr(eviction_request, "predicted_transient_bytes", 0) or 0)
        request_id = str(getattr(eviction_request, "request_id", ""))
        if target <= 0 or predicted <= 0:
            return False

        evicted_any = False
        while True:
            victim: str | None
            async with self._lock:
                current = self._admission_current_usage()
                if current + predicted <= target:
                    return evicted_any

                victim = self._find_lru_prefill_eviction_victim(
                    exclude_model_id=exclude_model_id
                )
                if victim is None:
                    if evicted_any:
                        logger.info(
                            "Prefill eviction for request %s stopped with no "
                            "more idle victims (current=%s, predicted=%s, "
                            "target=%s)",
                            request_id,
                            format_size(current),
                            format_size(predicted),
                            format_size(target),
                        )
                    return evicted_any

                # P3-3: set the is_unloading marker under the lock so a
                # concurrent get_engine fast-path waits instead of serving
                # the victim, then RELEASE the lock for the (potentially
                # slow) settle. Holding the lock across unload_engine_async
                # blocked every concurrent get_engine for the whole teardown.
                victim_entry = self._entries.get(victim)
                if victim_entry is not None:
                    self._claim_entry_locked(victim_entry)

                logger.info(
                    "Evicting idle model '%s' for prefill headroom on '%s' "
                    "(request=%s, projected=%s > target=%s)",
                    victim,
                    exclude_model_id,
                    request_id,
                    format_size(current + predicted),
                    format_size(target),
                )

            # Settle the unload outside the lock. unload_engine_async's own
            # marker path is skipped (we set is_unloading above); pass
            # caller_holds_lock=False since we are not holding it here, and
            # signal the waiters when done.
            self._record_eviction("prefill")
            await self.unload_engine_async(victim, _marker_already_set=True)
            evicted_any = True

    def _other_entries_serving(self, model_id: str) -> bool:
        """True when any loaded entry other than ``model_id`` is serving.

        Used by the settle barrier in ``unload_engine_async``: the barrier's
        freed-memory check is a delta of the process-global
        ``mx.get_active_memory()`` gauge, which only measures THIS unload
        while no other engine is allocating concurrently.
        """
        # Snapshot the items: admin unload routes call unload_engine_async without
        # the pool lock, so discover_models() can mutate _entries mid-iteration.
        for mid, e in list(self._entries.items()):
            if mid == model_id or e.engine is None:
                continue
            if e.in_use > 0:
                return True
            if self._entry_has_active_requests(e):
                return True
        return False

    async def _load_engine(
        self,
        model_id: str,
        force_lm: bool = False,
        runtime_settings: object | None = None,
    ) -> None:
        """
        Load an engine for the specified model.

        Args:
            model_id: The model ID to load
            force_lm: Force loading as BatchedEngine even for VLM models.

        Raises:
            ModelLoadingError: If model load is aborted by memory enforcer
        """
        entry = self._entries[model_id]
        # #1170 gap 2: enforce tier memory budget before the expensive load.
        # P0_NEVER_EVICT (laya) bypasses — pinned, reserved. P0_DYNAMIC (LLM)
        # and P1_TDM (diffusion) check against their configured ceiling. A
        # rejection here raises before allocating weights, so the caller gets
        # a 503/413 instead of an OOM mid-load. Budget 0 = unbounded default.
        tier = entry.priority_tier or "P0_DYNAMIC"
        incoming = entry.actual_size or entry.estimated_size or 0
        if incoming > 0:
            ok, reason = self.check_tier_budget(tier, incoming)
            if not ok:
                logger.warning("Tier budget reject for '%s': %s", model_id, reason)
                try:
                    from ..server_metrics import get_server_metrics

                    get_server_metrics().record_tier_budget_rejection(
                        "P0" if tier.startswith("P0") else "P1", model_id
                    )
                except Exception:
                    logger.debug("record_tier_budget_rejection failed", exc_info=True)
                entry.is_loading = False
                from ..exceptions import ModelTooLargeError

                raise ModelTooLargeError(
                    model_id,
                    incoming,
                    self._tier_budgets_bytes.get(
                        "P0" if tier.startswith("P0") else "P1", 0
                    ),
                    message=reason,
                )
        # get_engine phase 1 reserves the loading slot under the lock before
        # calling us; the admin reload path (models_route) arrives here without
        # a reservation after unload_engine_async. Only reserve when no one has;
        # re-raising here would reject our own phase-1 reservation and every
        # first load would fail with "already being loaded".
        if not entry.is_loading:
            entry.is_loading = True
            entry.loading_started_at = time.monotonic()
            entry.abort_loading = False
        # E-19 (#811): clear prior failure marker for this fresh load attempt.
        entry.last_load_failed = False
        self._wake_process_memory_enforcer(active=True)
        load_started_at = entry.loading_started_at
        load_completed = False
        pre_load_memory = max(mx.get_active_memory(), get_phys_footprint())
        try:
            # #1478: stale-discovery guard. The model dir can vanish after
            # boot (external cleanup / manual rm). mlx_lm.load() only
            # treats an argument as a local path when os.path.isdir() is
            # true, so a nonexistent absolute snapshot path falls into
            # snapshot_download and dies with a confusing HFValidationError
            # on every retry. Fail closed with a clear 404 instead.
            _stale_path = entry.model_path
            if _stale_path and os.path.isabs(_stale_path):
                if not os.path.isdir(_stale_path):
                    logger.error(
                        "Model '%s' path removed after discovery: %s — "
                        "failing load with 404 (rescan or restart to "
                        "refresh the registry)",
                        model_id,
                        _stale_path,
                    )
                    raise ModelNotFoundError(
                        model_id,
                        message=(
                            f"Model '{model_id}' no longer exists on disk: "
                            f"{_stale_path} was removed after the server "
                            f"discovered it. Re-run the model scan or "
                            f"restart the server to refresh the registry."
                        ),
                    )
            # Resolve engine classes via module globals so test patches
            # (patch("fusion_mlx.pool.engine_pool.BatchedEngine", ...)) take
            # effect. __getattr__ lazily imports + caches on first access.
            # A local `from ..engines.batched import BatchedEngine` would
            # bypass the patch by re-binding the real class locally.
            _g = globals()
            BatchedEngine = _g.get("BatchedEngine") or __getattr__("BatchedEngine")
            VLMBatchedEngine = _g.get("VLMBatchedEngine") or __getattr__(
                "VLMBatchedEngine"
            )
            EmbeddingEngine = _g.get("EmbeddingEngine") or __getattr__(
                "EmbeddingEngine"
            )
            RerankerEngine = _g.get("RerankerEngine") or __getattr__("RerankerEngine")
            NEREngine = _g.get("NEREngine") or __getattr__("NEREngine")
            STTEngine = _g.get("STTEngine") or __getattr__("STTEngine")
            TTSEngine = _g.get("TTSEngine") or __getattr__("TTSEngine")
            MusicGenEngine = _g.get("MusicGenEngine") or __getattr__("MusicGenEngine")
            STSEngine = _g.get("STSEngine") or __getattr__("STSEngine")
            ImageGenEngine = _g.get("ImageGenEngine") or __getattr__("ImageGenEngine")
            VideoGenEngine = _g.get("VideoGenEngine") or __getattr__("VideoGenEngine")

            effective_type = entry.engine_type
            if (force_lm or self._force_text) and effective_type == "vlm":
                effective_type = "batched"
                if force_lm:
                    logger.info(f"Loading model as LM (force_lm=True): {model_id}")
                else:
                    logger.info(
                        f"Loading model as LM (pool force_text=True): {model_id}"
                    )
            else:
                logger.info(f"Loading model: {model_id}")

            # R-7 profile gate: reject disabled modalities loudly (503),
            # not silent skip. engine_type maps to a profile modality.
            if self._profile is not None:
                _modality_map = {
                    "batched": "llm",
                    "vlm": "vlm",
                    "embedding": "embedding",
                    "reranker": "reranker",
                    "ner": "ner",
                    "audio_stt": "audio",
                    "audio_tts": "audio",
                    "audio_sts": "audio",
                    "audio_music": "audio",
                    "image_gen": "image",
                    "video_gen": "video",
                    "diffusion": "video",
                }
                _mod = _modality_map.get(
                    effective_type, _modality_map.get(entry.engine_type)
                )
                if _mod and not self._profile.engine_allowed(_mod):
                    raise EngineDisabledError(_mod, self._profile.name)

            # Retrieve per-model settings for post-load transforms.
            # Derived adapter entries reuse the base model's settings so that
            # per-profile defaults (quant, context, etc.) still apply; the
            # adapter path is injected separately via entry.adapter_path.
            settings_id = entry.base_model_id or model_id
            model_settings = runtime_settings
            if model_settings is None and self._settings_manager is not None:
                model_settings = self._settings_manager.get_settings(settings_id)

            # Native MTP forces LM-only dispatch even for VLM models. Vision
            # encoder weights are ignored because the patched mtp_forward only
            # exists on the language model path. mtp_enabled was already
            # validated as mutually exclusive with dflash / turboquant in
            # metal-knowledge: with the mlx-vlm runtime MTP patch (see
            # fusion_mlx/patches/mlx_vlm_mtp/qwen35_moe_vlm_runtime.py) VLM models
            # can run MTP natively while keeping vision intact. The old
            # force-LM-dispatch shortcut here is obsolete for patched
            # model families; let VLMBatchedEngine handle MTP-enabled VLMs.
            pass

            # #2018 (review I2): snapshot the digest of the adapter bytes the
            # derived engine will be built from, before construction reads
            # the path. Capture reports this instead of re-hashing, so an
            # A->B->A same-path rewrite after load cannot bless a pin.
            if entry.source_type == "lora_adapter" and entry.adapter_path:
                try:
                    entry.adapter_sha256_loaded = adapter_sha256(entry.adapter_path)
                except (OSError, ExecutionIdentityMismatch) as exc:
                    # Missing/unreadable weights file: leave the snapshot
                    # empty; capture falls back to hashing the path, and
                    # engine construction will surface the real error.
                    logger.warning(
                        "execution-identity: could not snapshot adapter "
                        "digest for %s: %s",
                        entry.adapter_path,
                        exc,
                    )

            # Check if DFlash is enabled -- takes priority over engine type
            # since DFlash has its own model loading pipeline
            engine = None
            if model_settings is not None:
                dflash_enabled = getattr(model_settings, "dflash_enabled", False)
                dflash_draft = getattr(model_settings, "dflash_draft_model", None)
                if (
                    dflash_enabled
                    and dflash_draft
                    and self._entry_is_diffusion_model(entry)
                ):
                    logger.warning(
                        "DFlash is not supported for diffusion models; "
                        "loading %s with its native DiffusionEngine",
                        model_id,
                    )
                elif dflash_enabled and dflash_draft:
                    try:
                        from .engine.dflash import DFlashEngine

                        engine = DFlashEngine(
                            model_name=entry.model_path,
                            draft_model_path=dflash_draft,
                            draft_quant_enabled=getattr(
                                model_settings, "dflash_draft_quant_enabled", False
                            ),
                            draft_quant_weight_bits=getattr(
                                model_settings, "dflash_draft_quant_weight_bits", 4
                            ),
                            draft_quant_activation_bits=getattr(
                                model_settings, "dflash_draft_quant_activation_bits", 16
                            ),
                            draft_quant_group_size=getattr(
                                model_settings, "dflash_draft_quant_group_size", 64
                            ),
                            model_settings=model_settings,
                            fallback_engine_type=effective_type,
                            scheduler_config=self._scheduler_config,
                            fusion_ssd_cache_dir=getattr(
                                self._scheduler_config, "paged_ssd_cache_dir", None
                            ),
                        )
                        logger.info(
                            f"DFlash enabled for {model_id}, draft={dflash_draft}"
                        )
                    except ImportError:
                        logger.warning(
                            f"DFlash enabled for {model_id} but dflash-mlx is not installed. "
                            f"Falling back to default engine."
                        )
                    except Exception as e:
                        logger.warning(
                            f"DFlash init failed for {model_id}: {e}. "
                            f"Falling back to default engine."
                        )

            # Per-model trust_remote_code (security opt-in, issue #926).
            # When unset, defaults to the pool-wide CLI opt-in
            # (--trust-remote-code), then False -- repos with custom
            # modeling_*.py fail to load until explicitly trusted.
            trc = (
                bool(getattr(model_settings, "trust_remote_code", False))
                if model_settings
                else False
            ) or self._default_trust_remote_code

            async def prefill_eviction_callback(
                eviction_request: object,
                *,
                _model_id: str = model_id,
            ) -> bool:
                return await self._evict_idle_lru_for_prefill(
                    exclude_model_id=_model_id,
                    eviction_request=eviction_request,
                )

            # #1260: draft checkpoints (DFlash2DraftModel etc.) have no
            # standalone engine — refuse with an explicit 4xx
            # (ModelNotFoundError → 404) instead of a 500 from a mlx_lm load
            # that can never succeed. Raised OUTSIDE the engine-build try so
            # it is not wrapped in constructor-failure logging.
            if engine is None and effective_type == "draft":
                raise ModelNotFoundError(
                    model_id,
                    list(self._entries.keys()),
                    message=(
                        f"{model_id} is a speculative-decoding draft model — "
                        "attach it as a spec-decode draft to its teacher, "
                        "not standalone chat (#1260)"
                    ),
                )

            # Create engine based on engine type (if DFlash not active)
            try:
                if engine is None:
                    if effective_type == "embedding":
                        engine = EmbeddingEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                            scheduler_config=self._scheduler_config,
                        )
                    elif effective_type == "reranker":
                        engine = RerankerEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                        )
                    elif effective_type == "ner":
                        engine = NEREngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                        )
                    elif effective_type == "vlm":
                        engine = VLMBatchedEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                            scheduler_config=self._scheduler_config,
                            model_settings=model_settings,
                            enable_thinking=entry.thinking_default,
                            preserve_thinking=entry.preserve_thinking_default,
                            prefill_eviction_callback=prefill_eviction_callback,
                        )
                    elif entry.engine_type == "audio_stt":
                        engine = STTEngine(model_name=entry.model_path)
                    elif entry.engine_type == "audio_tts":
                        engine = TTSEngine(model_name=entry.model_path)
                    elif entry.engine_type == "audio_sts":
                        engine = STSEngine(
                            model_name=entry.model_path,
                            config_model_type=entry.config_model_type,
                        )
                    elif entry.engine_type == "audio_music":
                        engine = MusicGenEngine(model_name=entry.model_path)
                    elif entry.engine_type == "image_gen":
                        engine = ImageGenEngine(model_name=entry.model_path)
                    elif entry.engine_type == "image_matting":
                        engine = MattingEngine(model_name=entry.model_path)
                    elif entry.engine_type == "video_gen":
                        engine = VideoGenEngine(model_name=entry.model_path)
                    elif entry.engine_type == "diffusion":
                        from ..runtime.diffusion_lane import DiffusionEngine

                        engine = DiffusionEngine(
                            model_name=entry.model_path,
                            scheduler_config=self._scheduler_config,
                        )
                    else:
                        engine = BatchedEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                            scheduler_config=self._scheduler_config,
                            model_settings=model_settings,
                            enable_thinking=entry.thinking_default,
                            preserve_thinking=entry.preserve_thinking_default,
                            prefill_eviction_callback=prefill_eviction_callback,
                            lora_path=entry.adapter_path
                            or getattr(model_settings, "lora_path", None),
                        )
            except Exception:
                logger.exception("Engine constructor failed for %s", model_id)
                if engine is not None:
                    try:
                        await engine.stop()
                    except Exception:
                        logger.warning(
                            "engine.stop() failed after constructor failure for %s",
                            model_id,
                            exc_info=True,
                        )
                gc.collect()
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    get_mlx_executor(),
                    lambda: (mx.synchronize(), mx.clear_cache()),
                )
                raise

            _is_dflash_engine = (
                engine is not None and type(engine).__name__ == "DFlashEngine"
            )
            if _is_dflash_engine:
                await self._unload_other_dflash_engines(model_id)

            try:
                await engine.start()
            except Exception as start_error:
                if _is_dflash_engine:
                    # DFlash engine failed to start — fall back to the
                    # model's natural engine type (VLM or Batched)
                    logger.warning(
                        f"DFlash start failed for {model_id}: {start_error}. "
                        f"Falling back to {effective_type} engine."
                    )
                    try:
                        await engine.stop()
                    except Exception:
                        logger.warning(
                            "engine.stop() failed during DFlash fallback for %s",
                            model_id,
                            exc_info=True,
                        )
                    gc.collect()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        get_mlx_executor(),
                        lambda: (mx.synchronize(), mx.clear_cache()),
                    )

                    if effective_type == "vlm":
                        engine = VLMBatchedEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                            scheduler_config=self._scheduler_config,
                            model_settings=model_settings,
                            enable_thinking=entry.thinking_default,
                            preserve_thinking=entry.preserve_thinking_default,
                            prefill_eviction_callback=prefill_eviction_callback,
                        )
                    else:
                        engine = BatchedEngine(
                            model_name=entry.model_path,
                            trust_remote_code=trc,
                            scheduler_config=self._scheduler_config,
                            model_settings=model_settings,
                            enable_thinking=entry.thinking_default,
                            preserve_thinking=entry.preserve_thinking_default,
                            prefill_eviction_callback=prefill_eviction_callback,
                            lora_path=entry.adapter_path
                            or getattr(model_settings, "lora_path", None),
                        )
                    try:
                        await engine.start()
                    except Exception as fallback_error:
                        raise RuntimeError(
                            f"DFlash load failed: {start_error}; "
                            f"{effective_type} fallback also failed: {fallback_error}"
                        ) from start_error
                    logger.info(
                        f"Successfully loaded {model_id} as {effective_type} "
                        f"(fallback from DFlash)"
                    )

                elif force_lm and entry.engine_type == "vlm":
                    # force_lm created a BatchedEngine but mlx-lm can't
                    # load this VLM model — fall back to VLMBatchedEngine.
                    logger.warning(
                        f"LM loading failed for VLM model {model_id} "
                        f"(force_lm=True), falling back to VLM engine: "
                        f"{start_error}"
                    )
                    try:
                        await engine.stop()
                    except Exception:
                        logger.warning(
                            "engine.stop() failed during force_lm fallback for %s",
                            model_id,
                            exc_info=True,
                        )
                    gc.collect()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        get_mlx_executor(),
                        lambda: (mx.synchronize(), mx.clear_cache()),
                    )

                    engine = VLMBatchedEngine(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        scheduler_config=self._scheduler_config,
                        model_settings=model_settings,
                        enable_thinking=entry.thinking_default,
                        preserve_thinking=entry.preserve_thinking_default,
                        prefill_eviction_callback=prefill_eviction_callback,
                    )
                    try:
                        await engine.start()
                    except Exception as fallback_error:
                        raise RuntimeError(
                            f"LM load failed (force_lm=True): {start_error}; "
                            f"VLM fallback also failed: {fallback_error}"
                        ) from start_error

                    logger.info(
                        f"Successfully loaded {model_id} as VLM "
                        f"(fallback from force_lm)"
                    )
                elif entry.engine_type == "vlm":
                    # VLM loading failed — fall back to LLM (BatchedEngine)
                    logger.warning(
                        f"VLM loading failed for {model_id}, "
                        f"falling back to LLM: {start_error}"
                    )
                    try:
                        await engine.stop()
                    except Exception:
                        logger.warning(
                            "engine.stop() failed during VLM→LLM fallback for %s",
                            model_id,
                            exc_info=True,
                        )
                    gc.collect()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        get_mlx_executor(),
                        lambda: (mx.synchronize(), mx.clear_cache()),
                    )

                    engine = BatchedEngine(
                        model_name=entry.model_path,
                        trust_remote_code=trc,
                        scheduler_config=self._scheduler_config,
                        model_settings=model_settings,
                        enable_thinking=entry.thinking_default,
                        preserve_thinking=entry.preserve_thinking_default,
                        prefill_eviction_callback=prefill_eviction_callback,
                        lora_path=entry.adapter_path
                        or getattr(model_settings, "lora_path", None),
                    )
                    try:
                        await engine.start()
                    except Exception as fallback_error:
                        raise RuntimeError(
                            f"VLM load failed: {start_error}; "
                            f"LLM fallback also failed: {fallback_error}"
                        ) from start_error

                    entry.model_type = "llm"
                    entry.engine_type = "batched"
                    logger.info(
                        f"Successfully loaded {model_id} as LLM (fallback from VLM)"
                    )
                else:
                    # P1-11/RT-06 (#0910 audit): engine.start() failed and
                    # no fallback applies. Stop the engine and clear MLX
                    # memory before re-raising — without this, loaded MLX
                    # weights linger in Metal memory until GC (minutes).
                    try:
                        await engine.stop()
                    except Exception:
                        logger.warning(
                            "engine.stop() failed after start failure for %s",
                            model_id,
                            exc_info=True,
                        )
                    gc.collect()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        get_mlx_executor(),
                        lambda: (mx.synchronize(), mx.clear_cache()),
                    )
                    raise

            # Check if memory enforcer requested abort during loading
            if entry.abort_loading:
                logger.warning(f"Model load aborted by memory enforcer: {model_id}")
                try:
                    await engine.stop()
                except Exception as e:
                    logger.warning(f"Error stopping aborted engine for {model_id}: {e}")
                gc.collect()
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    get_mlx_executor(),
                    lambda: (mx.synchronize(), mx.clear_cache()),
                )
                raise ModelLoadingError(
                    model_id,
                    f"Model {model_id} load aborted: process memory limit exceeded",
                )

            entry.engine = engine
            entry.generation = new_engine_generation()
            logger.info(
                "execution-identity: attached engine for %s generation=%s",
                model_id,
                entry.generation,
            )
            entry.last_access = time.time()
            entry.loaded_at = entry.last_access
            _mark_pool_shared_if_multi(self._entries)
            # P2-5: defer the memory-counter increment + enforcer update until
            # AFTER the post-load clear_cache below. The counter drives the
            # enforcer's eviction decisions; incrementing before clear_cache
            # makes it read ~estimated_size while real resident memory is still
            # ~2x (load temporaries), triggering false-positive evictions of
            # other models mid-load. P1-8's pending_load_bytes already reserves
            # headroom for concurrent admission, so deferring here is safe.
            load_completed = True

            # VLM MTP: load gemma4_assistant drafter and attach to engine.
            # Fail-soft — drafter load issues never block the target engine.
            if (
                model_settings is not None
                and getattr(model_settings, "vlm_mtp_enabled", False)
                and getattr(model_settings, "vlm_mtp_draft_model", None)
                and hasattr(engine, "set_vlm_mtp_drafter")
            ):
                drafter_id = model_settings.vlm_mtp_draft_model
                drafter_entry = self._entries.get(drafter_id)
                drafter_path = drafter_entry.model_path if drafter_entry else drafter_id

                def _load_drafter_sync(path: str = drafter_path):
                    from .speculative.vlm_mtp import load_vlm_mtp_drafter

                    return load_vlm_mtp_drafter(path)

                loop = asyncio.get_running_loop()
                try:
                    drafter = await loop.run_in_executor(
                        get_mlx_executor(), _load_drafter_sync
                    )
                except Exception as e:
                    logger.warning(
                        f"VLM MTP drafter load raised for {model_id} "
                        f"(drafter={drafter_id}): {e} — toggle ignored"
                    )
                    drafter = None
                if drafter is not None:
                    engine.set_vlm_mtp_drafter(drafter)
                    logger.info(f"VLM MTP enabled for {model_id}, drafter={drafter_id}")
                else:
                    logger.warning(
                        f"VLM MTP toggle on for {model_id} but drafter "
                        f"load failed; toggle ignored"
                    )

            entry.runtime_settings_signature = self._engine_runtime_signature(
                model_id,
                model_settings,
                loaded_engine=engine,
            )

            # Propagate memory limit to new engine's scheduler
            if self._process_memory_enforcer is not None:
                self._process_memory_enforcer._propagate_memory_limit()

            # Release intermediate Metal buffers from model loading.
            # mlx_lm.load() creates large temporaries (weight transforms,
            # quantization intermediates) that stay in the Metal buffer pool
            # because mx.set_cache_limit(total_mem) prevents automatic release.
            # Without this, memory stays at ~2x model size until the first
            # inference request triggers a clear. (#429)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                get_mlx_executor(),
                lambda: (mx.synchronize(), mx.clear_cache()),
            )

            post_load_memory = max(mx.get_active_memory(), get_phys_footprint())
            observed_delta = max(0, post_load_memory - pre_load_memory)
            entry.actual_size = observed_delta or entry.estimated_size
            # P2-5: now that intermediate buffers are cleared, record the
            # resident footprint so the enforcer sees the true post-load
            # baseline rather than the ~2x peak.
            # E-21 (#811): this += runs in _load_engine phase 2 (OUTSIDE the
            # pool lock) while concurrent unload paths also -= this same
            # field under the lock — a lost update skews the memory budget.
            # Take the lock briefly so the read-modify-write is atomic vs
            # unload. The enforcer callback below is a plain setter, not
            # await-coupled, so it stays inside the critical section.
            async with self._lock:
                self._current_model_memory += entry.estimated_size
            if self._process_memory_enforcer is not None:
                self._process_memory_enforcer.update_loaded_model_bytes(
                    int(entry.estimated_size)
                )
            # #355: persist across unload for the next admission projection
            entry.last_observed_size = entry.actual_size

            logger.info(
                f"Loaded model: {model_id} "
                f"(actual: {format_size(entry.actual_size)}, "
                f"estimated: {format_size(entry.estimated_size)}, "
                f"total: {format_size(self._current_model_memory)})"
            )
        finally:
            if (
                load_completed
                and load_started_at is not None
                and entry.estimated_size > 0
            ):
                elapsed = max(0.0, time.monotonic() - load_started_at)
                size_gb = entry.estimated_size / (1024**3)
                if size_gb > 0 and elapsed > 0:
                    sample = elapsed / size_gb
                    if self._load_seconds_per_gb_ema is None:
                        self._load_seconds_per_gb_ema = sample
                    else:
                        self._load_seconds_per_gb_ema = (
                            self._load_seconds_per_gb_ema * 0.9 + sample * 0.1
                        )
                    self._load_time_observations += 1
                    logger.debug(
                        f"Observed model load speed: {sample:.2f}s/GB "
                        f"for {model_id} ({elapsed:.1f}s, {format_size(entry.estimated_size)}); "
                        f"EMA={self._load_seconds_per_gb_ema:.2f}s/GB"
                    )
            entry.is_loading = False
            entry.loading_started_at = None
            entry.abort_loading = False
            # E-19 (#811): record whether this load succeeded. Waiting
            # coroutines (get_engine phase 1) wake on loading_event and
            # recurse into get_engine; without a failure marker each one
            # re-triggers a fresh full load, so N waiters run N full load
            # attempts in series after a single failure. The marker lets a
            # waiter fast-fail instead of re-loading.
            entry.last_load_failed = not load_completed
            loading_event = entry.loading_event
            entry.loading_event = None
            if loading_event is not None:
                loading_event.set()
            self._wake_process_memory_enforcer()

            # Telemetry: emit model_load_failure when the load did not
            # complete (raised before setting load_completed=True). The
            # broad except keeps a telemetry bug from masking the real
            # load error that is propagating to the caller.
            if not load_completed:
                try:
                    from ..telemetry import emit

                    emit.error(
                        category="model_load_failure",
                        exc=ModelLoadingError(
                            model_id,
                            f"load did not complete for {model_id}",
                        ),
                        phase="warmup",
                    )
                except Exception:
                    logger.debug(
                        "telemetry model_load_failure emit failed",
                        exc_info=True,
                    )

            # #1028: if an adapter entry's load failed and it was never
            # successfully loaded (engine is None, last_observed_size is
            # None), remove the empty shell from _entries so it doesn't
            # linger until the next discover / base-unload sweep. Only
            # adapter entries — base model entries stay for retry.
            if (
                not load_completed
                and entry.adapter_path is not None
                and entry.engine is None
                and entry.last_observed_size is None
            ):
                async with self._lock:
                    cur = self._entries.get(model_id)
                    if cur is entry and not cur.is_loading and cur.engine is None:
                        del self._entries[model_id]
                        logger.info(
                            "Removed failed adapter entry '%s' "
                            "(load failed, never loaded)",
                            model_id,
                        )

    async def preload_pinned_models(self) -> None:
        """
        Preload all pinned models at startup.

        This ensures pinned models are always available.
        """
        # AS-6 (#0907 audit): snapshot under the lock so a concurrent
        # discover/unload cannot mutate _entries mid-iteration.
        pinned_models = [
            model_id for model_id, e in (await self.iter_entries()) if e.is_pinned
        ]

        preload_failures: list[str] = []
        for model_id in pinned_models:
            try:
                logger.info(f"Preloading pinned model: {model_id}")
                await self.get_engine(model_id)
            except Exception as e:
                logger.error(f"Failed to preload pinned model {model_id}: {e}")
                preload_failures.append(model_id)

        # OP-18 (#0907 audit): surface preload failures as a startup
        # WARNING + ServerMetrics counter so an operator is not left with
        # a server that booted missing its critical pinned models and no
        # signal beyond a single ERROR line buried in the log.
        if preload_failures:
            logger.warning(
                "preload: %d pinned model(s) failed to load: %s (OP-18). "
                "Check /metrics fusion_mlx_preload_failures_total and logs.",
                len(preload_failures),
                ", ".join(preload_failures),
            )
            try:
                from .server_metrics import get_server_metrics

                sm = get_server_metrics()
                for mid in preload_failures:
                    sm.record_preload_failure(mid)
            except Exception:
                logger.debug("preload_failure metric record skipped", exc_info=True)

    async def shutdown(self, drain_timeout: float = 10.0) -> None:
        """Shutdown all engines gracefully.

        Aborts in-flight requests, waits up to *drain_timeout* seconds
        for SSE generators to finish, then unloads all engines.
        Without this, active streaming generators are truncated when
        the engine is stopped mid-response.
        """
        # Phase 1: abort in-flight requests so SSE generators can finish.
        # ARCH-P2-1 (#0907 audit): the still-running ProcessMemoryEnforcer
        # loop can del self._entries[mid] (via TTL unload) while we iterate
        # and await — RuntimeError: dictionary changed size during iteration.
        # Stop the enforcer first, then snapshot entries (mirrors the
        # _find_lru_victim / preload_pinned_models pattern).
        if self._process_memory_enforcer is not None:
            try:
                await self._process_memory_enforcer.stop()
            except Exception as e:
                logger.warning("memory enforcer stop failed during shutdown: %s", e)
        aborted = 0
        for model_id, entry in list(self._entries.items()):
            engine = getattr(entry, "engine", None)
            if engine is None:
                continue
            abort_fn = getattr(engine, "abort_all_requests", None)
            if callable(abort_fn):
                try:
                    n = await abort_fn()
                    aborted += n
                except Exception as e:
                    logger.warning(
                        "abort_all_requests failed for %s during shutdown: %s",
                        model_id,
                        e,
                    )
        if aborted:
            logger.info(
                "Shutdown: aborted %d in-flight request(s), draining SSE generators...",
                aborted,
            )
            # Give asyncio event loop time to finish streaming generators
            # that were waiting on the aborted requests' Events.
            drain_deadline = time.monotonic() + drain_timeout
            while time.monotonic() < drain_deadline:
                any_active = False
                for entry in list(self._entries.values()):
                    if self._entry_has_active_requests(entry):
                        any_active = True
                        break
                if not any_active:
                    break
                await asyncio.sleep(0.1)
            else:
                still_active = [
                    mid
                    for mid, e in list(self._entries.items())
                    if self._entry_has_active_requests(e)
                ]
                if still_active:
                    logger.warning(
                        "Shutdown: %d model(s) still have active requests after "
                        "%.1fs drain: %s",
                        len(still_active),
                        drain_timeout,
                        still_active,
                    )

        # Phase 2: unload all engines under the pool lock.
        async with self._lock:
            for model_id in list(self._entries.keys()):
                entry = self._entries.get(model_id)
                if entry and entry.engine is not None:
                    try:
                        await self.unload_engine_async(model_id, caller_holds_lock=True)
                    except Exception as e:
                        logger.error(f"Error unloading {model_id} during shutdown: {e}")

        logger.info("Engine pool shutdown complete")

    def _global_idle_timeout_seconds(self) -> int | None:
        enforcer = getattr(self, "_process_memory_enforcer", None)
        getter = getattr(enforcer, "get_global_idle_timeout_seconds", None)
        if callable(getter):
            try:
                return getter()
            except Exception as e:
                logger.warning("get_global_idle_timeout_seconds failed: %s", e)
        return None

    # #1172: default TTL for non-pinned models when neither per-model
    # ttl_seconds nor global idle_timeout is set. Without this, large image
    # models (e.g. FLUX.1-dev ~34GB) stay resident forever after generation,
    # crowding out subsequent text/agent workloads → Metal command buffer
    # crash on concurrent load. 600s matches the value most configured
    # models use; override via FUSION_MLX_DEFAULT_TTL_SECONDS.
    _DEFAULT_TTL_SECONDS = int(os.getenv("FUSION_MLX_DEFAULT_TTL_SECONDS", "600"))

    def override_model_ttl(self, model_id: str, seconds: float | None) -> None:
        """Set a runtime per-model TTL override (seconds).

        Used by the ollama shim to honor positive keep_alive durations.
        Pass None to clear the override. Overrides take precedence over
        per-model settings / global idle timeout / default TTL and are
        consulted by both the status path and check_ttl_expirations.
        """
        if seconds is None:
            self._ttl_overrides.pop(model_id, None)
            logger.debug("TTL override cleared for '%s'", model_id)
            return
        if seconds <= 0:
            raise ValueError(f"TTL override must be positive, got {seconds}")
        self._ttl_overrides[model_id] = float(seconds)
        logger.info("TTL override set for '%s': %.0fs", model_id, seconds)

    def _resolve_effective_ttl(self, model_id: str) -> int | None:
        overrides = getattr(self, "_ttl_overrides", None)
        override = overrides.get(model_id) if overrides else None
        if override is not None:
            return int(override)
        if self._settings_manager is None:
            return self._DEFAULT_TTL_SECONDS
        get_settings = getattr(self._settings_manager, "get_settings", None)
        if not callable(get_settings):
            return self._DEFAULT_TTL_SECONDS
        try:
            settings = get_settings(model_id)
        except Exception as e:
            logger.warning("get_settings(%s) failed: %s", model_id, e)
            return self._DEFAULT_TTL_SECONDS
        per_model = getattr(settings, "ttl_seconds", None)
        if per_model is not None:
            return per_model
        global_ttl = self._global_idle_timeout_seconds()
        if global_ttl is not None:
            return global_ttl
        # #1172: last-resort default so non-pinned models always auto-evict.
        # Pinned models are protected by is_pinned in check_ttl_expirations,
        # so a default TTL on a pinned model is harmless (never fires).
        return self._DEFAULT_TTL_SECONDS

    def get_status(self) -> dict:
        """
        Get pool status for monitoring endpoints.

        Returns:
            Dictionary with pool status information
        """
        # Alias entries (repo-id vs flattened cache-key spelling) share one
        # engine object. Report one row per engine, not one per alias, or
        # monitoring shows a phantom duplicate model.
        seen_engine_ids: set[int] = set()
        models_status = []
        loaded_count = 0
        for mid, e in sorted(self._entries.items()):
            if e.engine is not None:
                if id(e.engine) in seen_engine_ids:
                    continue
                seen_engine_ids.add(id(e.engine))
                loaded_count += 1
            models_status.append(
                {
                    "id": mid,
                    "model_path": e.model_path,
                    "loaded": e.engine is not None,
                    "is_loading": e.is_loading,
                    "loading_started_at": e.loading_started_at,
                    "estimated_size": e.estimated_size,
                    "actual_size": e.actual_size,
                    "pinned": e.is_pinned,
                    "in_use": e.in_use,
                    "ttl_seconds": self._resolve_effective_ttl(mid),
                    "engine_type": e.engine_type,
                    "model_type": e.model_type,
                    "config_model_type": e.config_model_type,
                    "thinking_default": e.thinking_default,
                    "preserve_thinking_default": e.preserve_thinking_default,
                    "last_access": e.last_access if e.last_access > 0 else None,
                    # #1296: monitor residency column. Both null when the
                    # load time is unknown (engine loaded before this field).
                    "loaded_at": e.loaded_at if e.loaded_at > 0 else None,
                    "resident_seconds": (
                        round(max(0.0, time.time() - e.loaded_at), 3)
                        if e.engine is not None and e.loaded_at > 0
                        else None
                    ),
                    "memory_plan": self._model_memory_plan_dict(e),
                }
            )
        return {
            "final_ceiling": self._current_ceiling(),
            "current_model_memory": self._current_model_memory,
            "model_count": len(self._entries),
            "loaded_count": loaded_count,
            "load_seconds_per_gb_estimate": self._load_seconds_per_gb_ema,
            "load_time_observations": self._load_time_observations,
            "ttl": {
                "global_idle_timeout_seconds": self._global_idle_timeout_seconds(),
                "suppress_ttl": self._suppress_ttl,
            },
            "models": models_status,
        }

    async def check_ttl_expirations(
        self,
        settings_manager: ModelSettingsManager,
        global_idle_timeout_seconds: int | None = None,
    ) -> list[str]:
        """Check and unload models that have exceeded their TTL.

        Pinned models are skipped (TTL is ignored for pinned models).
        Models with active requests are skipped and their last_access is refreshed.
        Suppressed during benchmark runs via _suppress_ttl flag.

        Args:
            settings_manager: The settings manager to read TTL values from.
            global_idle_timeout_seconds: Global idle timeout fallback (None = no global TTL).

        Returns:
            List of model IDs that were unloaded.
        """
        if self._suppress_ttl:
            return []

        now = time.time()
        expired: list[str] = []

        # E-22 (#811): settings_manager.get_settings() does disk I/O. Calling
        # it inside the pool lock blocks ALL pool operations (get_engine,
        # unload, serve) for the duration of every model's settings read on
        # every TTL sweep. Two-pass instead: snapshot candidate model_ids and
        # their last_access under the lock, read settings (I/O) OUTSIDE the
        # lock, then re-acquire the lock for the decision pass (re-checking
        # the entry is still loaded and not busy — it may have been unloaded
        # or acquired while the lock was released).
        candidates: list[tuple[str, float]] = []
        async with self._lock:
            for model_id, entry in self._entries.items():
                if entry.engine is None or entry.is_loading or entry.is_pinned:
                    continue
                candidates.append((model_id, entry.last_access))

        # Settings I/O outside the lock.
        ttl_by_model: dict[str, int | None] = {}
        for model_id, _last_access in candidates:
            # P-7: runtime override wins and skips the settings disk read.
            overrides = getattr(self, "_ttl_overrides", None)
            override = overrides.get(model_id) if overrides else None
            if override is not None:
                ttl_by_model[model_id] = int(override)
                continue
            settings = settings_manager.get_settings(model_id)
            effective_ttl = settings.ttl_seconds
            if effective_ttl is None:
                effective_ttl = global_idle_timeout_seconds
            if effective_ttl is None:
                # #1815: mirror _resolve_effective_ttl — the #1172 default
                # TTL must gate the actual sweep, not just the status path.
                # Without this, an idle engine stays resident forever (guard
                # deadlock) while get_status reports a 600s TTL.
                effective_ttl = self._DEFAULT_TTL_SECONDS
            ttl_by_model[model_id] = effective_ttl

        # Decision pass under the lock — cheap, no I/O.
        async with self._lock:
            # Audit M17: re-read the clock and each entry's last_access here
            # instead of trusting the pre-settings-I/O snapshot. A request
            # served during the disk read bumped last_access, and expiring on
            # the stale value unloaded a model that had just been used.
            now = time.time()
            for model_id, _stale_last_access in candidates:
                effective_ttl = ttl_by_model.get(model_id)
                if effective_ttl is None:
                    continue
                entry = self._entries.get(model_id)
                if (
                    entry is None
                    or entry.engine is None
                    or entry.is_loading
                    or entry.is_pinned
                ):
                    continue

                last_access = entry.last_access
                idle_time = now - last_access
                if idle_time < effective_ttl:
                    continue

                # Check if model has active requests
                has_active = entry.engine.has_active_requests() or entry.in_use > 0

                if has_active:
                    entry.last_access = now
                    continue

                logger.info(
                    f"TTL expired for model '{model_id}' "
                    f"(idle {idle_time:.0f}s > ttl {effective_ttl}s)"
                )
                expired.append(model_id)

        # Unload expired models outside the lock to avoid blocking
        for model_id in expired:
            try:
                await self.unload_engine_async(model_id)
            except Exception as e:
                logger.error(f"Failed to unload expired model {model_id}: {e}")

        return expired


class VramAllocator:
    """#1170: unified VRAM lifecycle facade over EnginePool.

    PRD ``architecture/laya-mlx-2-fusion-mlx-1010.md`` planned a named
    ``vram_allocator`` component (originally ``fusion-gateway/core/
    vram_allocator.py``). The functionality — priority tiers, pinning,
    LRU eviction, TDM time-sliced swap, tier budgets, in-use lease
    protection — is implemented and tested in ``EnginePool`` +
    ``ProcessMemoryEnforcer``. This facade formalizes that distribution as
    a single named surface so external consumers and docs can reference
    "the VRAM allocator" without coupling to EnginePool internals.

    Design decision (Rule 7 — surface conflicts, don't average): rather
    than duplicate state into a parallel component (two sources of truth
    for residency → drift), this facade delegates to the live EnginePool.
    EnginePool IS the allocator; VramAllocator is its documented name.
    """

    def __init__(self, pool: EnginePool):
        self._pool = pool

    @property
    def tiers(self) -> dict[str, list[dict]]:
        return self._pool.get_memory_tiers()

    def resident_bytes(self) -> dict[str, int]:
        return self._pool.tier_resident_bytes()

    def set_budget(self, tier: str, bytes_: int) -> bool:
        return self._pool.set_tier_budget(tier, bytes_)

    def check_load(self, tier: str, incoming_bytes: int) -> tuple[bool, str]:
        return self._pool.check_tier_budget(tier, incoming_bytes)

    async def swap_idle_p1(self) -> int:
        return await self._pool.swap_idle_tdm_models()

    def pin(self, model_id: str, tier: str = "P0_NEVER_EVICT") -> bool:
        return self._pool.pin_model(model_id, tier)
