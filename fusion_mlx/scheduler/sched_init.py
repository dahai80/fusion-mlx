# SPDX-License-Identifier: Apache-2.0
"""
Scheduler for FusionMLX continuous batching.

This module provides a Scheduler class that manages request scheduling
using mlx-lm's BatchGenerator for efficient continuous batching.

The scheduler follows vLLM's design with:
- Waiting queue for pending requests
- Running set for active requests
- Continuous batching via BatchGenerator
"""

import concurrent.futures
import copy
import logging

logger = logging.getLogger(__name__)

# Import protocol-specific output parser support
try:
    from ..parsers.output_parser import (
        OutputParserFactory,
        OutputParserSession,
        detect_output_parser,
    )

    HAS_OUTPUT_PARSER = True
except ImportError:
    OutputParserFactory = None
    OutputParserSession = None
    detect_output_parser = None
    HAS_OUTPUT_PARSER = False

import os
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Any

import mlx.core as mx
from mlx_lm.generate import (
    BatchGenerator,
)

from ..cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from ..cache.observability import CacheRateTracker
from ..cache.paged_cache import PagedCacheManager
from ..cache.paged_ssd_cache import PagedSSDCacheManager
from ..cache.prefix_cache import BlockAwarePrefixCache
from ..cache.selection import resolve_prefix_cache_index
from ..memory_monitor import MemoryMonitor
from ..prefill_transient_tracker import PrefillTransientTracker
from ..request import Request
from ..speculative.vlm_mtp import VLMMTPDrafter

# Module-level alias so Scheduler.__init__ can fall back to mlx-lm's default
# stream when no per-engine stream is provided.
from .config import SchedulerConfig, SchedulingPolicy
from .helpers import (
    _default_generation_stream,
)
from .types import (
    _PrefillState,
    _StoreCacheGate,
    _VLMMTPDecodeState,
)


def __init__(
    self,
    model: Any,
    tokenizer: Any,
    config: SchedulerConfig | None = None,
    stream: Any | None = None,
):
    """
    Initialize the scheduler.

    Args:
        model: The MLX model
        tokenizer: The tokenizer
        config: Scheduler configuration
        stream: Optional mx.Stream for this engine. Falls back to the
            module-level _default_generation_stream when not provided.
    """
    self.model = model
    # Deep-copy the tokenizer so the scheduler owns an independent Rust
    # tokenizer backend.  Without this, concurrent access from the asyncio
    # event loop (encode/apply_chat_template in engine handlers) and the
    # MLX executor thread (scheduler.step) causes
    # "RuntimeError: Already borrowed" from the HuggingFace tokenizers
    # Rust RefCell.  See: https://github.com/huggingface/tokenizers/issues/537
    self.tokenizer = copy.deepcopy(tokenizer)
    self.config = copy.copy(config) if config else SchedulerConfig()
    self._stream = stream if stream is not None else _default_generation_stream

    # FUNC-P2-2 (#0907 audit, was #818): SchedulingPolicy.PRIORITY now does
    # priority-ordered insertion into self.waiting in _add_request
    # (sched_admission) so Request.priority (lower int = higher priority)
    # orders admission. FIFO is preserved within the same priority. The
    # Request.priority field + __lt__ drive the ordering. Anti-starvation
    # rotation in _schedule_waiting may briefly demote a head request, so
    # this is a soft priority, not a strict head-of-line guarantee —
    # acceptable for local single-node scheduling.
    if self.config.policy == SchedulingPolicy.PRIORITY:
        logger.info(
            "Scheduler policy=PRIORITY: requests admitted in priority order "
            "(lower Request.priority int = higher priority); FIFO within the "
            "same priority. Anti-starvation rotation may briefly demote a "
            "head request under continuous high-priority load."
        )

    # Load additional EOS tokens from generation_config.json.
    # Some models (e.g. GLM-4.6V) define multiple EOS tokens there
    # that are not in tokenizer.eos_token_id.
    self._generation_config_eos: set[int] | None = self._load_generation_config_eos()

    # Load suppress_tokens from generation_config.json. Standard HF field
    # forbidding certain tokens during generation (e.g. runaway-output
    # triggers). Empty set when absent; honored as a logits processor.
    self._model_suppress_tokens: set[int] = (
        self._load_generation_config_suppress_tokens()
    )

    # For strict RotatingKVCache reuse, align paged cache block size to
    # the model's rotating window size when paged cache is enabled.
    self._align_block_size_with_rotating_window()
    # For ArraysCache-only models (no RotatingKVCache), use a larger block
    # size to reduce boundary snapshot overhead during prefill.
    self._enlarge_block_size_for_arrays_cache()

    # TurboQuant KV cache (set by engine if model_settings has it enabled)
    self._turboquant_kv_bits: float | None = None
    self._turboquant_skip_last: bool = True
    self._turboquant_kv_mode: str = "v4"
    # #1890: request_id -> bits for requests whose KV cache was converted to
    # TurboQuant (mid-generation precision loss must be client-visible). The
    # engine output funnel copies this onto each RequestOutput and pops the
    # entry when the request finishes.
    self._tq_quantized_requests: dict[str, float] = {}

    # Request management - following vLLM's design
    self.waiting: deque[Request] = deque()  # Waiting queue (FCFS)
    self.running: dict[str, Request] = {}  # Running requests by ID
    # Chunked prefill queue: requests whose prefill spans multiple steps.
    # Populated when chunked_prefill=True and prompt exceeds prefill_step_size.
    self.prefilling: deque[Request] = deque()
    self._prefill_states: dict[str, _PrefillState] = {}
    self.requests: dict[str, Request] = {}  # All requests by ID
    self.finished_req_ids: set[str] = set()  # Recently finished

    # Thread-safe set for deferred aborts (main thread → executor thread)
    # CPython GIL guarantees set.add() and `x in set` are atomic.
    self._pending_abort_ids: set[str] = set()

    # M9 (#1645 follow-up): deferred agent-driven KV segment drops
    # (request_id -> [(start_token, end_token), ...]). Same GIL-atomic
    # deferred pattern as aborts; consumed at the top of step().
    self._pending_kv_drops: dict[str, list[tuple[int, int]]] = {}

    # Lock-free admin snapshot. Published at the end of each step() while
    # the engine thread is the sole writer of running/waiting; the admin
    # endpoint reads the dict reference atomically (GIL) and never iterates
    # the live mutable structures.
    self._admin_snapshot: dict[str, Any] = {
        "running_by_id": {},
        "waiting": [],
    }

    # Memory limits for inline prefill checking.
    # Set by ProcessMemoryEnforcer; propagated to BatchGenerator.
    self._memory_limit_bytes: int = 0  # soft limit (dynamic, jittery)
    self._memory_hard_limit_bytes: int = 0  # hard limit (dynamic ceiling)
    # Stable physical cap = min(static_ceiling, metal_cap).  Used ONLY to
    # abort an in-flight prefill, so a transient dynamic-ceiling dip can't
    # kill a near-complete request that actually fits.  0 => fall back to
    # _memory_hard_limit_bytes (pre-propagation / old enforcer).
    self._memory_abort_limit_bytes: int = 0
    # Prefill abort margin — fraction of the abort cap we allow a chunk's
    # predicted peak to reach.  Set by enforcer per tier.
    self._prefill_abort_margin: float = 0.90
    # Last mx.get_active_memory() sample taken on this scheduler's MLX
    # executor thread.  The background memory enforcer reads this cached
    # value during active decode instead of touching MLX/Metal directly.
    self._last_mlx_active_memory_bytes: int = 0
    # Component ceilings — propagated alongside the hard limit so the
    # rejection-path error message can identify which constraint is
    # binding and suggest the right remedy (close apps / raise tier /
    # raise iogpu.wired_limit_mb / reduce context).  0 = not set yet.
    self._memory_static_ceiling_bytes: int = 0
    self._memory_dynamic_ceiling_bytes: int = 0
    self._memory_metal_cap_bytes: int = 0
    self._memory_hot_cache_reserved_bytes: int = 0
    self._memory_guard_tier: str = ""
    self._prefill_memory_guard: bool = False  # set by ProcessMemoryEnforcer
    # Set to True by ProcessMemoryEnforcer when phys_footprint crosses
    # soft_threshold. Schedulers stop admitting new prefills while this is
    # set; in-flight requests proceed.
    self._admission_paused: bool = False
    # #2096: KV demand-aware admission gate. Projects open sessions'
    # worst-case KV demand against the paged pool and defers new
    # admissions at a high watermark (hysteresis latch at a lower one).
    # Fail-open: without a paged pool the gate defers nothing. Created
    # after the pool is wired below; see _wire_kv_demand_gate.
    self._kv_demand_gate = None
    # Adaptive prefill throttle params, propagated from enforcer.
    # Until set, _adaptive_chunk_size is a no-op (returns requested as-is).
    self._prefill_safe_zone_ratio: float = 0.80
    self._prefill_min_chunk_tokens: int = 32
    # EWMA estimator of per-token chunk transient bytes, used by
    # _adaptive_chunk_size in the caution zone. Owned per-scheduler.
    _tracker_model_id = ""
    if config is not None and config.model_name:
        _tracker_model_id = os.path.basename(config.model_name.rstrip("/"))
    self._prefill_transient_tracker = PrefillTransientTracker(
        model_id=_tracker_model_id
    )

    # SpecPrefill: draft model for attention-based sparse prefill
    self._specprefill_draft_model: Any | None = None
    # Track active specprefill request for RoPE cleanup
    self._specprefill_active_request_id: str | None = None

    # VLM MTP: gemma4_assistant drafter attached by VLMBatchedEngine.
    # When set, eligible requests bypass mlx-lm BatchGenerator for decode
    # and run through mlx-vlm's _mtp_rounds round loop instead.
    self._vlm_mtp_drafter: VLMMTPDrafter | None = None
    # Active vlm_mtp decode generators keyed by synthesized negative uid
    # (negative to make collision with BatchGenerator uids impossible).
    self._vlm_mtp_active: dict[int, _VLMMTPDecodeState] = {}
    self._vlm_mtp_next_uid: int = -1
    # Per-request settings snapshot for vlm_mtp routing (block size etc.).
    # Injected by VLMBatchedEngine.set_vlm_mtp_drafter alongside the drafter.
    self._vlm_mtp_draft_block_size: int | None = None

    # Llama 4 serialization: ChunkedKVCache does not support multi-row batching
    from .helpers import _model_declares_llama4

    self._serialize_llama4_requests = _model_declares_llama4(model)
    if self._serialize_llama4_requests and self.config.max_num_seqs > 1:
        logger.info(
            "Llama 4 detected; serializing requests because ChunkedKVCache "
            "does not support multi-row batching yet"
        )
        self.config.max_num_seqs = 1

    # MiniMax M3 detection: requires special cache alignment handling
    from .helpers import _model_declares_minimax_m3

    self._uses_minimax_m3 = _model_declares_minimax_m3(model)

    # Overflow recovery: request IDs that triggered generation overflow
    self._generation_overflow_recovery_ids: set[str] = set()

    # GLM DSA adaptive prefill (Sparse MLA kernels)
    self._glm_dsa_adaptive_prefill = None
    try:
        from ..patches.glm_moe_dsa.generate_patch import (
            _glm_dsa_adaptive_prefill_config,
        )

        self._glm_dsa_adaptive_prefill = _glm_dsa_adaptive_prefill_config(
            model, self.config.prefill_step_size
        )
    except Exception:
        logger.debug("GLM DSA adaptive prefill config unavailable", exc_info=True)
    if self._glm_dsa_adaptive_prefill is not None:
        logger.info(
            "GLM DSA adaptive scheduler prefill enabled: step=%d after=%d "
            "min_remaining=%d",
            self._glm_dsa_adaptive_prefill.step_size,
            self._glm_dsa_adaptive_prefill.after,
            self._glm_dsa_adaptive_prefill.min_remaining,
        )

    # Phase timing instrumentation for cache-on overhead diagnostics.
    self._phase_total_ms: dict[str, float] = defaultdict(float)
    self._phase_count: dict[str, int] = defaultdict(int)

    # Async store_cache executor (G2-async). Offloads the post-finish
    # bulk memcpy (28GB+ per 32k request) off the inference thread so
    # response streaming isn't blocked by it.
    self._store_cache_executor: concurrent.futures.ThreadPoolExecutor | None = None
    # Gate that caps in-flight store-cache submissions. Set only when
    # tiered cache is enabled (alongside _store_cache_executor).
    self._store_cache_gate: _StoreCacheGate | None = None
    # Pending (uid, request_id, future) entries waiting for async store
    # to finish before batch_generator.remove() can safely run. Drained
    # at the start of every step.
    self._pending_async_removes: deque = deque()
    # uid -> monotonic time the entry was first seen pending. A store_cache
    # future that never completes otherwise pins its admission-gate slot
    # forever and silently wedges all subsequent admission (no timeout
    # existed on the pending-removes deferral path).
    self._pending_async_removes_since: dict[str, float] = {}
    # Track in-flight store futures per request_id for lookup wait /
    # shutdown wait.
    self._inflight_store_futures: dict[str, concurrent.futures.Future] = {}
    self._inflight_store_info: dict[str, Any] = {}

    # #1429: set while this scheduler is being torn down. Abort-time KV
    # checkpoint writes are skipped once this is true — during teardown the
    # step thread is exactly what the caller is waiting on, and a multi-second
    # save_prompt_cache there is what turned an engine eviction into a
    # process-wide fatal_exit.
    self._closing: bool = False

    # Admission control: memory and store-cache stall tracking
    self._memory_admission_blocked_request_id: str | None = None
    self._memory_admission_blocked_since: float = 0.0
    self._store_cache_admission_blocked_request_id: str | None = None
    self._store_cache_admission_blocked_since: float = 0.0
    # Cache freshness waits: per-request deferral for in-flight store_cache
    self._cache_freshness_waits: dict[str, Any] = {}
    self._prefix_cache_prepared: set[str] = set()

    # #1606: prefix-cache metastability guard state. The EMA is None until
    # the first cache stats sample arrives; the guard never sheds on a None
    # EMA, so a scheduler without cache stats behaves exactly as before.
    self._admission_guard_ema: float | None = None
    self._admission_guard_active: bool = False
    self._admission_guard_shed_total: int = 0
    self._admission_guard_episode_sheds: int = 0

    # Mapping between our request IDs and BatchGenerator UIDs
    self.request_id_to_uid: dict[str, int] = {}
    self.uid_to_request_id: dict[int, str] = {}

    # BatchGenerator - the actual batching engine
    self.batch_generator: BatchGenerator | None = None
    self._current_sampler_params: tuple | None = None
    # Boundary cache snapshots for stateful non-sliceable caches (e.g., ArraysCache).
    # request_id -> {token_count -> snapshot_cache_or_None}
    # Multiple snapshots per request to support per-block ArraysCache state storage.
    # Values are None when offloaded to SSD via _boundary_snapshot_store.
    self._boundary_cache_snapshots: dict[str, dict[int, Any]] = {}
    # #1532: token counts of prompt-end (N-1) snapshots per request. Decode
    # captures hold prompt+generation state and must never be chosen over
    # the prompt-end tail state when storing the prefix cache.
    self._boundary_prompt_end_tcs: dict[str, set[int]] = {}
    # #2135: tail-chain snapshot positions protected from in-memory
    # eviction (the stored block chain must stay contiguous).
    self._boundary_tail_tcs: dict[str, set[int]] = {}
    # Lazy detection flag: True/False once determined, None before first check.
    self._boundary_snapshot_required: bool | None = None
    # SSD store for offloading boundary snapshots (initialized in _init_tiered_cache).
    self._boundary_snapshot_store: BoundarySnapshotSSDStore | None = None
    # CS-4 (#811 audit 0906): content signature of the loaded model's weight
    # dir, folded into boundary/prefix chain hashes so a re-pull at the same
    # path invalidates persisted KV snapshots instead of restoring stale ones.
    # Computed once at init; "" when no model path is set (no regression).
    self._model_cache_sig = ""

    # paged SSD cache for KV state persistence (FusionMLX only supports paged SSD-based caching)
    self.paged_cache_manager: PagedCacheManager | None = None
    self.block_aware_cache: BlockAwarePrefixCache | None = None
    self.paged_ssd_cache_manager: PagedSSDCacheManager | None = None
    self._cache_rate_tracker = CacheRateTracker()
    self.memory_monitor: MemoryMonitor | None = None

    # Initialize prefix cache: pure-memory when enable_prefix_cache (default
    # True), SSD-backed when paged_ssd_cache_dir is also set. Previously gated
    # solely on paged_ssd_cache_dir, which left the default (no SSD dir) with
    # block_aware_cache=None and cached_tokens always 0 (#KV-Cache-0).
    # D2.1: TieredCache coordinator (hot paged_cache -> cold paged_ssd).
    # Activated in _init_tiered_cache when both layers exist and
    # FUSION_MLX_TIERED_CACHE != "0" (default ON). None until then.
    # Initialized unconditionally (#1844): the full-step path reads
    # _tiered_cache_manager even when prefix caching is disabled.
    self._tiered_cache_manager = None
    # D2.8/G13: multi-cache rollback manager — activated alongside
    # tiered cache, registers every leaf cache (paged/paged_ssd/
    # prefix) for atomic rollback on composite-generation failure.
    self._rollback_manager = None

    if self.config.enable_prefix_cache or self.config.paged_ssd_cache_dir:
        # Calculate max_blocks automatically if not specified
        if self.config.max_cache_blocks is not None:
            max_blocks = _effective_max_blocks(
                self.config.max_cache_blocks,
                model,
                self.config.paged_cache_block_size,
            )
        else:
            max_blocks = self._calculate_max_blocks()

        budget = getattr(self.config, "resident_kv_budget_bytes", 0)
        if budget > 0:
            bytes_per_token = _kv_bytes_per_token(model)
            if bytes_per_token > 0:
                budget_blocks = max(
                    1, budget // (bytes_per_token * self.config.paged_cache_block_size)
                )
                if max_blocks > budget_blocks:
                    logger.info(
                        "resident_kv_budget: clamping max_cache_blocks %d -> %d "
                        "(budget=%d bytes, bytes_per_token=%d)",
                        max_blocks,
                        budget_blocks,
                        budget,
                        bytes_per_token,
                    )
                    max_blocks = budget_blocks

        # Initialize paged cache manager for block metadata
        adapter_cache_identity = getattr(self.config, "adapter_cache_identity", "")
        if adapter_cache_identity:
            model_cache_name = adapter_cache_identity
        else:
            model_cache_name = self.config.model_name
        self.paged_cache_manager = PagedCacheManager(
            block_size=self.config.paged_cache_block_size,
            max_blocks=max_blocks,
            model_name=model_cache_name,
            initial_blocks=self.config.initial_cache_blocks,
        )
        layout = getattr(model, "_fusion_kv_layout", None)
        if isinstance(layout, str) and layout:
            # Keep the weight fingerprint and isolate incompatible prefix snapshots.
            self.paged_cache_manager.model_name += f":{layout}"
            logger.info("Versioned prefix cache layout: %s", layout)
        # #2096: wire the KV demand admission gate to the live pool. The
        # gate reads env knobs at construction; without a pool it fails
        # open (defers nothing).
        from .kv_demand_gate import KVDemandGate

        self._kv_demand_gate = KVDemandGate(pool=self.paged_cache_manager)
        # CS-4 (#811 audit 0906): compute the weight content signature once
        # for the boundary/prefix chain hashes (paged_cache_manager folds its
        # own copy at init). Falls back to "" when no path is set.
        self._model_cache_sig = self.paged_cache_manager.model_name
        _prefix_impl = resolve_prefix_cache_index(self.config)
        _ssd_tq = bool(getattr(self.config, "paged_ssd_turboquant", False))
        if _prefix_impl == "radix":
            from ..cache.radix_prefix_cache import RadixPrefixCache

            logger.info("scheduler prefix cache: radix tree")
            self.block_aware_cache = RadixPrefixCache(
                model=model,
                paged_cache_manager=self.paged_cache_manager,
                paged_ssd_turboquant=_ssd_tq,
                prefix_quota_bytes=self.config.hot_cache_max_size or 1024**3,
            )
        else:
            self.block_aware_cache = BlockAwarePrefixCache(
                model=model,
                paged_cache_manager=self.paged_cache_manager,
                paged_ssd_turboquant=_ssd_tq,
                prefix_quota_bytes=self.config.hot_cache_max_size or 1024**3,
            )
        if _ssd_tq:
            logger.info("paged SSD cold tier: TurboQuant compression enabled")

        # Auto-init MemoryMonitor BEFORE _init_tiered_cache so the
        # SSD manager can use model-derived KV bytes-per-token instead
        # of its 200 KB default.  Regression guard: PR #1627.
        try:
            max_kv = getattr(self.config, "max_kv_cache_memory", None) or (4 * 1024**3)
            self.memory_monitor = MemoryMonitor(
                max_kv_cache_memory=max_kv,
            )
            if self.paged_cache_manager is not None:
                self.memory_monitor.set_paged_cache_manager(self.paged_cache_manager)
            self._set_model_info_for_monitor()
        except Exception as e:
            logger.debug("Auto-init MemoryMonitor failed: %s", e)
            self.memory_monitor = None

        # Initialize paged SSD cache
        self._init_tiered_cache()

        if self.paged_ssd_cache_manager is not None:
            logger.info(
                f"paged SSD cache enabled: {self.config.paged_ssd_cache_dir}, "
                f"block_size={self.config.paged_cache_block_size}, "
                f"max_blocks={max_blocks}"
            )

        # Async store_cache executor: single worker so submissions are
        # serialized (matches the original synchronous order) and we
        # never have two stores racing on the same paged_ssd index.
        self._store_cache_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fusion-mlx-store-cache",
        )
        # Gate caps the post-completion store-cache pipeline so a burst
        # of finishes cannot pile up unbounded KV caches in memory while
        # the single writer drains. Cap starts at max_concurrent_requests
        # and is shrunk by ProcessMemoryEnforcer under pressure (#1383).
        self._store_cache_gate = _StoreCacheGate(cap=self.config.max_num_seqs)
    else:
        logger.info(
            "FusionMLX cache disabled (mlx-lm BatchGenerator manages KV internally)"
        )

    # Streaming detokenizers for proper UTF-8 handling (one per active request)
    # NOTE: No pooling - each request gets a fresh instance to prevent state contamination
    self._request_detokenizers: dict[str, Any] = {}  # request_id → active detokenizer

    # Tensor-parallel step driver (plan v4 §六). tp_size == 1 keeps the
    # plain path untouched (zero overhead). >1 requires the process to
    # run under mlx.launch; the driver owns the slot table, EOS lag
    # releases, and the step watchdog. Fail visibly — a silent tp1
    # fallback under a sharded checkpoint would serve garbage logits.
    self.tp_driver = None
    if self.config.tp_size > 1:
        import mlx.core as mx

        if not mx.distributed.is_available():
            raise RuntimeError(
                "tp_size>1 requires a distributed ring (run under mlx.launch)"
            )
        group = mx.distributed.init()
        if group.size() != self.config.tp_size:
            raise RuntimeError(
                f"tp_size={self.config.tp_size} != ring size {group.size()}"
            )
        from ..tp.async_control import StepWatchdog, dynamic_step_timeout
        from ..tp.driver import TPDriver

        vocab = (
            int(model.config.vocab_size)
            if hasattr(model, "config") and hasattr(model.config, "vocab_size")
            else 0
        )
        if vocab <= 0:
            raise RuntimeError("tp_size>1 could not resolve model vocab_size")
        per = vocab // self.config.tp_size
        eos_id = (
            getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
        )
        watchdog = StepWatchdog(
            timeout_fn=lambda: dynamic_step_timeout(
                float(getattr(self.config, "tp_step_timeout_s", 30.0)), (), 0
            )
        )
        # NOTE: not started here. The watchdog os._exit()s on a stale
        # heartbeat; it only becomes safe once the per-step loop drives
        # run_tp_step() (M3 serve wiring) which heartbeats every step.
        self.tp_driver = TPDriver(
            tp_rank=group.rank(),
            tp_size=group.size(),
            group=group,
            max_slots=max(2 * self.config.max_num_seqs, 64),
            vocab_start=group.rank() * per,
            vocab_end=(
                (group.rank() + 1) * per
                if group.rank() < self.config.tp_size - 1
                else vocab
            ),
            eos_token_id=int(eos_id) if eos_id is not None else -1,
            watchdog=watchdog,
            vocab_starts=tuple(r * per for r in range(self.config.tp_size)),
        )
        logger.info(
            "tp driver online: rank %d/%d vocab [%d, %d)",
            group.rank(),
            group.size(),
            self.tp_driver.vocab_start,
            self.tp_driver.vocab_end,
        )

    # Protocol-specific output parser support (e.g. Harmony, Gemma 4)
    self._output_parser_factory: OutputParserFactory | None = None
    self._output_parser_kind: str | None = None
    self._output_parser_sessions: dict[str, OutputParserSession] = {}
    self._is_harmony_model: bool = False
    if HAS_OUTPUT_PARSER and detect_output_parser is not None:
        try:
            model_config = None
            if hasattr(model, "config"):
                # model.config may be a Pydantic model or dict
                try:
                    if hasattr(model.config, "model_dump"):
                        model_config = model.config.model_dump()
                    elif hasattr(model.config, "dict"):
                        model_config = model.config.dict()
                    elif isinstance(model.config, dict):
                        model_config = model.config
                    else:
                        # Try to convert to dict via __dict__
                        model_config = getattr(model.config, "__dict__", None)
                except Exception as e:
                    logger.debug(f"Failed to extract model.config: {e}")
            elif hasattr(model, "args"):
                try:
                    if hasattr(model.args, "model_dump"):
                        model_config = model.args.model_dump()
                    elif hasattr(model.args, "__dict__"):
                        model_config = model.args.__dict__
                except Exception as e:
                    logger.debug(f"Failed to extract model.args: {e}")

            self._output_parser_factory = detect_output_parser(
                self.config.model_name,
                self.tokenizer,
                model_config,
            )
            if self._output_parser_factory is not None:
                self._output_parser_kind = self._output_parser_factory.kind
                self._is_harmony_model = self._output_parser_kind == "harmony"
                logger.info(
                    "Output parser detected: %s for %s, stop_tokens=%s",
                    self._output_parser_kind,
                    self.config.model_name,
                    sorted(self._output_parser_factory.stop_token_ids),
                )
        except Exception as e:
            logger.warning(f"Error detecting output parser: {e}, assuming none")
            self._output_parser_factory = None
            self._output_parser_kind = None
            self._is_harmony_model = False

    # Statistics
    self.num_requests_processed = 0
    self.total_prompt_tokens = 0
    self.total_completion_tokens = 0

    # Step counter for periodic cleanup
    self._step_counter = 0
    # Deferred Metal cache cleanup after request completion.
    # Immediate mx.clear_cache() after request completion races with
    # IOKit's asynchronous completeMemory() callbacks, causing
    # 'prepare count underflow' kernel panics. Deferring the clear
    # by a few generation steps gives IOKit time to process callbacks.
    #
    # Stored as the absolute step number at which the clear should fire,
    # rather than a countdown integer.  This avoids the burst-completion
    # bug (#557): with max_num_seqs > 1 two requests can finish in the
    # same batch.  The old "only set if None" guard meant the second
    # completion never extended the window, so the first request's KV
    # cache blocks could be re-allocated before IOKit finished its
    # completeMemory() callbacks.  Using max() ensures the window always
    # covers the *latest* completion.
    # None = no deferred clear pending; int = step at which to fire.
    self._deferred_clear_at: int | None = None
    self._DEFERRED_CLEAR_DELAY = 4
    self._tokens_since_clear_cache = 0

    # GPU contention detection: rolling window of decode step times.
    # When CV (std/mean) exceeds threshold, competing GPU processes
    # are likely causing bimodal latency (3-4x slowdown observed).
    self._step_time_window: list[float] = []
    self._step_time_window_size: int = 20
    # Most recent pure-decode forward time (seconds, GPU-synced). Feeds the
    # n-gram spec dynamic break-even (T_verify / T_decode). Set in
    # _step_pure_decode; None until the first decode step.
    self._last_decode_dt: float | None = None
    # P1-3 profiling baseline (catch-up plan): aggregated pure-decode step
    # wall time. Exposed via get_ssd_cache_stats()["step_profile"] and
    # rendered as fusion_mlx_sched_decode_* on /metrics. The engine-floor
    # comparison script lives at benchmarks/scheduler_overhead_profile.py.
    self._step_profile: dict[str, float] = {
        "decode_steps": 0,
        "decode_wall_s": 0.0,
        # #2037: prefill/decode interference accounting. prefill_* cover
        # every executed chunked-prefill chunk; mixed_steps counts steps
        # where a decode advance shared the step with at least one executed
        # prefill chunk, and decode_delayed_wall_s accumulates the decode
        # wall time of those steps (never reclassified as pure decode).
        "prefill_chunks": 0,
        "prefill_tokens": 0,
        "prefill_wall_s": 0.0,
        "mixed_steps": 0,
        "decode_delayed_wall_s": 0.0,
        # merged-forward counter (distinct semantic from mixed_steps:
        # counts cost-gate-approved merged forwards, not shared steps).
        "mixed_merges": 0,
        "mixed_wall_s": 0.0,
        "mixed_prefill_tokens": 0,
        "mixed_prefill_wall_s": 0.0,
        "mixed_decode_delay_s": 0.0,
        "mixed_declines": 0,
    }
    # Number of prefill chunks executed during the current step() call
    # (0 when none ran or the advance was priority-held). Reset at the top
    # of each step; read after the decode advance to classify mixed steps.
    self._last_step_prefill_chunks: int = 0
    self._contention_cv_threshold: float = 0.15
    # Best (lowest) rolling window mean seen so far. Contention is only
    # credible as a multiple of this baseline — CV alone trips on ordinary
    # sub-30ms jitter and on pool-sibling interleave. 0.0 = unset.
    self._decode_baseline_dt: float = 0.0
    self._contention_detected: bool = False
    self._contention_log_interval: int = 50  # log every N steps when contended
    self._last_contention_log_step: int = 0
    # #1905 breaker: per-request count of stale reschedules (empty batch
    # response with zero output tokens). Failed visibly when the count
    # reaches config.stale_reschedule_max_attempts.
    self._stale_reschedule_counts: dict[str, int] = {}

    # Cache XTC special tokens (newline + EOS) — stable per tokenizer.
    # Must be after _is_harmony_model / _generation_config_eos init
    # since _get_xtc_special_tokens() delegates to _get_stop_tokens().
    self._xtc_special_tokens: list[int] = self._get_xtc_special_tokens()

    # Speculative decode state (lazy-initialized in _step_pure_decode)
    self._spec_decode_state = None

    # N-gram speculative decode state (lazy-initialized in _step_pure_decode)
    self._ngram_spec_state = None

    # DFlash block-diffusion speculative decode runtime
    self._dflash_runtime = None

    # DSpark (DeepSeek DeepSpec) speculative decode runtime
    self._dspark_runtime = None


@contextmanager
def _phase_timer(self, phase: str):
    """Lightweight wall-time accumulator for cache-on overhead diagnostics.

    Tracks total ms and invocation count per named phase. Intended for
    boundary capture / store_cache / hot cache eviction hot paths.
    """
    t0 = time.perf_counter()
    try:
        yield
    finally:
        self._phase_total_ms[phase] += (time.perf_counter() - t0) * 1000.0
        self._phase_count[phase] += 1


def get_phase_stats(self) -> dict[str, dict[str, float]]:
    """Return accumulated phase timings for diagnostics.

    Returns dict of phase -> {total_ms, count, avg_ms}.
    """
    result = {}
    for phase, total in self._phase_total_ms.items():
        count = self._phase_count.get(phase, 0)
        result[phase] = {
            "total_ms": total,
            "count": count,
            "avg_ms": total / count if count else 0.0,
        }
    return result


def _periodic_clear_threshold_bytes(self) -> int:
    """Cache-bytes threshold above which the periodic clear runs.

    Defaults to memory_limit/3 when a process memory limit is set,
    otherwise an absolute 2 GiB floor. Each periodic clear releases
    the entire MLX buffer pool in one batch; gating it on accumulated
    bytes avoids producing IOGPUFamily refcount bursts when the pool
    is already small.
    """
    if self._memory_limit_bytes > 0:
        return max(self._memory_limit_bytes // 3, 2 * 1024**3)
    return 2 * 1024**3


def _should_periodic_clear_cache(self) -> bool:
    """Decide whether the per-step periodic clear should fire.

    Returns False unless ``mlx_cache_cleanup_interval`` is configured,
    the step counter just landed on the interval boundary, AND the
    MLX buffer pool exceeds the threshold. An emergency override
    triggers when cache memory exceeds 2x the threshold regardless
    of the interval boundary — prevents OOM on large models (27B+)
    where the buffer pool grows faster than the interval can catch.
    See #978 / #1040 for the kernel panic class this gating is meant
    to mitigate.
    """
    cache_mem = mx.get_cache_memory()
    threshold = self._periodic_clear_threshold_bytes()
    if cache_mem > threshold * 2:
        return True
    interval = self.config.mlx_cache_cleanup_interval
    if interval <= 0 or self._step_counter % interval != 0:
        return False
    return cache_mem > threshold


def _model_context_length(model: Any) -> int | None:
    # #1264: read the model's real context length. Covers the observed
    # shapes: args/config as object or dict, top-level max_position_embeddings,
    # text_config as nested object or plain dict (qwen3_5 ModelArgs keeps
    # text_config: dict), and language_model.args (wrapper models).
    # Returns None when nothing readable — the configured cap then stands.
    def _read_int(src: Any, key: str) -> int:
        if src is None:
            return 0
        val = src.get(key, None) if isinstance(src, dict) else getattr(src, key, None)
        try:
            return int(val)
        except (TypeError, ValueError):
            return 0

    for holder in (getattr(model, "args", None), getattr(model, "config", None)):
        ctx = _read_int(holder, "max_position_embeddings")
        if ctx > 0:
            return ctx
    for holder in (getattr(model, "args", None), getattr(model, "config", None)):
        if holder is None:
            continue
        text_cfg = (
            holder.get("text_config")
            if isinstance(holder, dict)
            else getattr(holder, "text_config", None)
        )
        ctx = _read_int(text_cfg, "max_position_embeddings")
        if ctx > 0:
            return ctx
    lm = getattr(model, "language_model", None)
    if lm is not None:
        ctx = _read_int(getattr(lm, "args", None), "max_position_embeddings")
        if ctx > 0:
            return ctx
    return None


def _kv_bytes_per_token(model: Any) -> int:
    # #2169: per-token KV bytes for the primary text stack, used to clamp
    # resident prefix-cache capacity to a byte budget. Returns 0 when the
    # shape cannot be derived (caller falls back to legacy behavior).
    try:
        import mlx.core as mx

        holder = getattr(model, "model", model)
        cfg = getattr(holder, "config", None) or getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
        n_kv = int(
            getattr(text_cfg, "num_key_value_heads", 0)
            or getattr(text_cfg, "num_attention_heads", 0)
            or 0
        )
        head_dim = int(
            getattr(text_cfg, "head_dim", 0)
            or (getattr(text_cfg, "hidden_size", 0) or 0) // max(1, n_kv)
        )
        if not (n_layers and n_kv and head_dim):
            return 0
        dtype_size = int(getattr(mx.bfloat16, "size", 2))
        return 2 * n_kv * head_dim * n_layers * dtype_size
    except Exception:
        logger.debug("kv_bytes_per_token derivation failed", exc_info=True)
        return 0


def _effective_max_blocks(configured: int, model: Any, block_size: int) -> int:
    # #1264: a configured cap below ceil(context/block_size) is structurally
    # undersized for this model — every prompt beyond cap*block_size tokens
    # hits "Out of cache blocks" and loses KV resume. Raise the floor to
    # cover the model's real context; the configured value still wins ABOVE
    # the floor (operator intent to raise beyond context coverage honored).
    _ctx = _model_context_length(model)
    if not _ctx or _ctx <= 0 or block_size <= 0:
        return configured
    _needed = -(-_ctx // block_size)  # ceil div
    if _needed > configured:
        logger.info(
            "max_cache_blocks raised %d -> %d to cover context_length=%d "
            "(block_size=%d)",
            configured,
            _needed,
            _ctx,
            block_size,
        )
        return _needed
    return configured
