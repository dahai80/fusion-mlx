# SPDX-License-Identifier: Apache-2.0
"""
Block-Aware Prefix Cache for FusionMLX.

Provides prefix caching using PagedCacheManager for block-based storage
with SSD persistence. FusionMLX only supports paged SSD-based caching.
"""

import collections
import logging
import math
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from ._rotating_subclass import PrefillReadyRotatingKVCache
from .hybrid_cache import ModelCacheConfig
from .interface import CacheManager
from .paged_cache import (
    BlockTable,
    PagedCacheManager,
    compute_block_hash,
    resolve_block_extra_keys,
)
from .paged_ssd_cache import PagedSSDCacheManager
from .stats import PrefixCacheStats
from .type_registry import CacheTypeRegistry

logger = logging.getLogger(__name__)

# Issue #1957: conservative expansion from on-disk compressed block bytes
# to the reconstructed in-memory working set (packed -> fp16 KV arrays +
# concat temporary + simultaneous hot-cache copy). Applied in
# estimate_restore_bytes; the budget gate lives in the scheduler.
PREFIX_RESTORE_BYTES_EXPANSION = 4

# Audit M13: how often the lookup path re-checks pin TTLs when no new
# pin_prefix() call arrives to trigger the sweep.
_PIN_EXPIRY_CHECK_INTERVAL_S = 5.0


@dataclass
class BlockCacheEntry:
    """Entry mapping a token sequence to cache blocks."""

    block_table: BlockTable
    last_access: float


def _percentile(values: collections.deque, pct: float) -> float:
    # #1080: nearest-rank percentile over the latency ring buffer. Copies
    # to a sorted list — the deque is capped (<=512) so this is cheap and
    # runs only when /admin/api/stats is polled, never on the hot path.
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    idx = max(0, min(n - 1, int(math.ceil((pct / 100.0) * n)) - 1))
    return round(s[idx], 4)


def _collect_store_arrays(data: Any, arrays: list) -> None:
    # #1272: collect mx arrays from extracted block slices (list of
    # per-layer tuples) for one batched mx.eval — one device sync per
    # block instead of one sync per tensor inside _extract_tensor_bytes.
    # Duck-typed on nbytes+dtype: isinstance(mx.array) breaks under the CI
    # mlx.core mock (arg 2 not a type).
    if isinstance(data, (list, tuple)):
        for item in data:
            _collect_store_arrays(item, arrays)
        return
    if (
        not isinstance(data, (str, bytes, bytearray, int, float, bool))
        and hasattr(data, "nbytes")
        and hasattr(data, "dtype")
    ):
        arrays.append(data)


class BlockAwarePrefixCache(CacheManager):
    def _pin_named_prefix(
        self,
        pins,
        prefix_id: str,
        block_table: BlockTable,
        *,
        prefix_tokens: int | None = None,
        tokens: list[int] | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        if (
            prefix_tokens is None
            or tokens is None
            or prefix_tokens <= 0
            or prefix_tokens % self.block_size != 0
            or prefix_tokens > len(tokens)
            or prefix_tokens > block_table.num_tokens
        ):
            logger.warning(
                "prefix pin rejected invalid shared boundary: prefix_id=%s tokens=%s",
                prefix_id,
                prefix_tokens,
            )
            return False
        pinned = pins.pin(
            prefix_id,
            list(block_table.block_ids[: prefix_tokens // self.block_size]),
            generation=getattr(block_table, "generation", None),
            prefix_tokens=prefix_tokens,
            tokens=tokens,
            cache_namespace=cache_namespace,
            prefix_role=prefix_role,
        )
        if pinned is None:
            return False
        retained_blocks = prefix_tokens // self.block_size
        self.paged_cache.truncate_table_for_eviction(
            block_table, retained_blocks, prefix_tokens
        )
        logger.info(
            "named prefix retained: prefix_id=%s shared_tokens=%d stored_tokens=%d",
            prefix_id,
            prefix_tokens,
            len(tokens),
        )
        return True

    def pin_named_prefix(
        self, prefix_id: str, block_table: BlockTable, **kwargs
    ) -> bool:
        # #1983: retain only the explicitly shared complete-block prefix.
        with self._prefix_pins_lock:
            if self._prefix_pins is None:
                from .pinned_prefix import PinnedPrefixRegistry

                self._prefix_pins = PinnedPrefixRegistry(self.paged_cache)
            return self._pin_named_prefix(
                self._prefix_pins, prefix_id, block_table, **kwargs
            )

    def _match_named_prefix(
        self,
        prefix_id: str,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
    ) -> int:
        pins = getattr(self, "_prefix_pins", None)
        if pins is None:
            return 0
        lifecycle_lock = getattr(self.paged_cache, "_block_table_lock", None)
        with lifecycle_lock if lifecycle_lock is not None else nullcontext():
            pins = getattr(self, "_prefix_pins", None)
            if pins is None:
                return 0
            pin = pins.get(prefix_id)
            if (
                pin is None
                or pin.content_digest is None
                or pin.tokens > len(tokens)
                or pin.generation != getattr(self.paged_cache, "_generation", None)
            ):
                return 0
            parent_hash = b""
            for index, block_id in enumerate(pin.block_ids):
                start = index * self.block_size
                end = min(start + self.block_size, pin.tokens)
                block = self.paged_cache.allocated_blocks.get(block_id)
                if block is None or not block.block_hash:
                    return 0
                block_keys = resolve_block_extra_keys(
                    end,
                    extra_keys,
                    extra_key_token_start,
                    extra_key_ranges,
                )
                parent_hash = compute_block_hash(
                    parent_hash,
                    tokens[start:end],
                    extra_keys=block_keys,
                    model_name=self.paged_cache.model_name,
                )
                if parent_hash != block.block_hash:
                    logger.warning("named prefix content mismatch: %s", prefix_id)
                    return 0
            return pin.tokens

    def match_named_prefix(self, prefix_id: str, tokens: list[int], **kwargs) -> int:
        with self._prefix_pins_lock:
            return self._match_named_prefix(prefix_id, tokens, **kwargs)

    def release_prefix(self, prefix_id: str) -> bool:
        # Hold the lifecycle lock through the paged-cache release so clear()
        # cannot rebuild the pool between registry removal and refcount updates.
        with self._prefix_pins_lock:
            pins = self._prefix_pins
            return pins.release(prefix_id) if pins is not None else False

    def get_pinned_prefix_stats(self) -> dict:
        pins = getattr(self, "_prefix_pins", None)
        return (
            pins.stats() if pins is not None else {"count": 0, "blocks": 0, "tokens": 0}
        )

    """Prefix cache that uses PagedCacheManager for block-based storage.

    Features:
    - Block-level prefix sharing (256 tokens per block)
    - paged SSD-only storage via PagedSSDCacheManager
    - Hash-based deduplication across requests
    - Reference counting for memory efficiency

    Implements the CacheManager ABC interface for consistency with other
    cache implementations in FusionMLX.

    In paged SSD-only mode:
    - All KV cache data is stored on paged SSD via PagedSSDCacheManager
    - PagedCacheManager only stores metadata (no cache_data in blocks)
    - Cache data is loaded from paged SSD when needed for inference

    Example:
        cold_manager = PagedSSDCacheManager(cache_dir=Path("/tmp/cache"), ...)
        paged_manager = PagedCacheManager(block_size=256, max_blocks=1000)
        cache = BlockAwarePrefixCache(model, paged_manager, cold_manager)

        # Check for cached prefix
        block_table, remaining_tokens = cache.fetch_cache(request_id, tokens)

        # After generation, store cache
        cache.store_cache(request_id, tokens, kv_cache_data)

        # Clean up when request completes
        cache.release_cache(request_id)
    """

    def __init__(
        self,
        model: Any,
        paged_cache_manager: PagedCacheManager,
        paged_ssd_cache_manager: PagedSSDCacheManager | None = None,
        paged_ssd_turboquant: bool = False,
        prefix_quota_bytes: int | None = None,
    ):
        """
        Initialize block-aware prefix cache.

        Args:
            model: The MLX model (used for identification)
            paged_cache_manager: The PagedCacheManager instance for block management
            paged_ssd_cache_manager: The PagedSSDCacheManager for SSD storage (required for paged SSD-only mode)
            paged_ssd_turboquant: Compress SSD cold-tier blocks to TurboQuant
                packed states before save_block (P1-4). Restore uses the
                existing __turboquant_v2__ branch.
        """
        self.model = model
        self.model_key = id(model)
        self.paged_cache = paged_cache_manager
        self.paged_ssd_cache = paged_ssd_cache_manager
        self.paged_ssd_turboquant = paged_ssd_turboquant
        self.block_size = paged_cache_manager.block_size
        from .radix_forest import NamespacedRadixForest

        self.radix_forest = (
            NamespacedRadixForest(total_quota_bytes=int(prefix_quota_bytes))
            if prefix_quota_bytes is not None and int(prefix_quota_bytes) > 0
            else None
        )

        # #1862 serve wiring: content-addressed block index (opt-in by
        # model-config probe; disabled models are a no-op).
        try:
            from .content_block_index import ContentCacheAdapter

            self.content_cache = ContentCacheAdapter(model, self.block_size)
        except Exception as e:
            logger.debug("content cache adapter unavailable: %s", e)
            self.content_cache = None

        # Expected number of layers for cache validation
        self.expected_num_layers = self._get_model_num_layers(model)

        # Hash table for quick prefix lookup
        # Maps chain-hash(prefix) -> (prefix_len, block_ids, num_blocks)
        self._prefix_index: dict[bytes, tuple[int, tuple[int, ...], int]] = {}
        self._radix_prefix_hashes: dict[bytes, tuple[bytes, ...]] = {}

        # Reverse index: block_id -> set of block_hashes that reference it.
        # Lets the block-freed callback detach stale _prefix_index entries whose
        # block_id was reallocated, preventing wrong-KV hits (#808 P0).
        self._block_id_to_hashes: dict[int, set[bytes]] = {}

        # Request to block table mapping
        self._request_tables: dict[str, BlockCacheEntry] = {}

        # Statistics
        self.tagged_hits = 0
        self.tagged_misses = 0
        self.tagged_tokens_saved = 0
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self._partial_block_skips = 0
        self._partial_tokens_skipped = 0
        # #1532: trailing partial tokens now persisted instead of skipped
        self._partial_tokens_persisted = 0
        self._tokens_matched_total = 0
        self._tokens_requested_total = 0
        self._last_partial_tokens_skipped = 0
        self._last_tokens_to_next_block = 0
        # O2.2 (optimization-0914 item 13): prefix-length bucketed hit stats.
        # Buckets: <1k, 1k-8k, 8k-32k, 32k+. Each bucket tracks (hits, misses).
        self._hit_buckets: dict[str, tuple[int, int]] = {
            "<1k": (0, 0),
            "1k-8k": (0, 0),
            "8k-32k": (0, 0),
            "32k+": (0, 0),
        }
        # #1080: rolling window of per-lookup latency (ms) for p50/p99
        # observability in /admin/api/stats. Bounded deque — oldest samples
        # drop automatically so memory stays flat under sustained load.
        self._lookup_latencies_ms: collections.deque = collections.deque(maxlen=512)
        # O2.1 (optimization-0914 item 3): pinned block set.
        # block_id -> expiry epoch (0.0 = permanent). Pin increments
        # PagedCacheManager ref_count so LRU eviction skips the block.
        self._prefix_pins = None
        self._prefix_pins_lock = threading.Lock()
        self._pinned_blocks: dict[int, float] = {}
        self._last_pin_expiry_check = 0.0
        # O5.4 (optimization-0914 item 17/23): async SSD preload executor.
        # Single-thread pool — preload I/O is serialized to avoid contention
        # with the engine thread. The future is awaited before reconstruct.
        import concurrent.futures

        self._preload_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ssd-preload"
        )
        # threading.Lock (not asyncio.Lock) — fetch/store/insert run sync on the
        # engine thread, the block-freed callback fires from a different thread
        # (PagedCacheManager caller). The prior asyncio.Lock was never acquired
        # anywhere, leaving _prefix_index unprotected under concurrent access.
        self._cache_lock = threading.RLock()
        # Register self-invalidation so a freed block_id is stripped from the
        # prefix index before reallocation, regardless of construction site.
        try:
            paged_cache_manager.register_block_freed_callback(self._on_block_freed)
        except Exception as e:
            logger.warning(
                "BlockAwarePrefixCache failed to register block-freed callback: %s", e
            )

    def _get_model_num_layers(self, model: Any) -> int:
        """
        Get the expected number of *cache layers* for validation.

        For hybrid models, the number of cache entries (from ``make_cache()``)
        may be smaller than the architectural layer count (``model.layers``),
        because some layer types do not produce cache state.

        Args:
            model: The MLX model

        Returns:
            Number of cache layers, or 0 if cannot be determined
        """
        # Prefer cache-layer count when available (hybrid-model safe).
        make_cache = getattr(model, "make_cache", None)
        if callable(make_cache):
            try:
                cache_list = make_cache()
                if isinstance(cache_list, list) and len(cache_list) > 0:
                    return len(cache_list)
            except Exception as e:
                logger.debug(
                    f"Could not determine cache layer count via make_cache(): {e}"
                )

        # Fallback to architectural layer count for non-hybrid models.
        if hasattr(model, "layers"):
            return len(model.layers)
        if hasattr(model, "args") and hasattr(model.args, "num_hidden_layers"):
            return model.args.num_hidden_layers
        if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers"):
            return model.config.num_hidden_layers

        # Cannot determine, return 0 to skip validation
        logger.debug(
            "Cannot determine model/cache num_layers, cache layer validation disabled"
        )
        return 0

    def set_paged_ssd_cache_manager(
        self, paged_ssd_cache_manager: PagedSSDCacheManager | None
    ) -> None:
        """
        Set the PagedSSDCacheManager for SSD storage.

        This allows setting the SSD cache after initialization,
        which is useful when the scheduler creates it later.

        Args:
            paged_ssd_cache_manager: The PagedSSDCacheManager instance.
        """
        self.paged_ssd_cache = paged_ssd_cache_manager
        if paged_ssd_cache_manager is not None:
            logger.info("PagedSSDCacheManager connected to BlockAwarePrefixCache")
            try:
                sweep_fn = getattr(
                    paged_ssd_cache_manager,
                    "invalidate_stale_layer_signature",
                    None,
                )
                if callable(sweep_fn):
                    sweep_fn()
            except Exception as e:
                logger.warning("SSD stale-signature sweep failed during attach: %s", e)

    def _forget_incompatible_ssd_block(self, block_hash: bytes | None) -> None:
        """Clear local SSD indexes for a mismatched block without deleting
        the on-disk file. Used when a prefix-chain format mismatch is
        detected (e.g. TurboQuant-to-fp16 transition) so the block is
        not re-matched on future requests, but the data remains on disk
        for potential recovery by other model configs.
        """
        if self.paged_ssd_cache is None or block_hash is None:
            return
        try:
            forget_fn = getattr(self.paged_ssd_cache, "forget_block", None)
            if callable(forget_fn):
                forget_fn(block_hash)
            else:
                self.paged_ssd_cache.delete_block(block_hash)
        except Exception as e:
            logger.debug(f"Failed to forget incompatible SSD block: {e}")

    def _unlink_stale_ssd_block(self, block_hash: bytes | None) -> None:
        """Permanently remove a stale block from SSD so the mismatch
        warning does not fire on every subsequent request for the same
        prefix. Catches cases that bypass the startup scan (e.g., a model
        swap during a single server lifetime, or partially-written blocks
        from an interrupted upgrade). Safe no-op when SSD cache is
        disabled or the block has no hash.
        """
        if self.paged_ssd_cache is None or block_hash is None:
            return
        try:
            self.paged_ssd_cache.delete_block(block_hash)
        except Exception as e:
            logger.debug(f"Failed to delete stale SSD block: {e}")

    def _detect_window_padding_from_blocks(
        self,
        block_ids: list[int],
    ) -> ModelCacheConfig | None:
        """Detect if blocks contain RotatingKVCache data and build config for padding.

        Checks block metadata from SSD to determine if the cached model uses
        RotatingKVCache layers. If so, builds a ModelCacheConfig with window_size
        for use with _apply_window_padding().

        Args:
            block_ids: List of block IDs to check

        Returns:
            ModelCacheConfig if RotatingKVCache detected, None otherwise
        """
        if not block_ids or self.paged_ssd_cache is None:
            return None

        first_block = self.paged_cache.allocated_blocks.get(block_ids[0])
        if not first_block or not first_block.block_hash:
            return None

        _, metadata = self.paged_ssd_cache.load_block_with_metadata(
            first_block.block_hash
        )
        if not metadata:
            return None

        layer_cache_types = metadata.get("layer_cache_types")
        # Note: CacheList layers containing RotatingKVCache sub-caches do NOT need
        # window padding. CacheList uses last-block-only storage with reject-on-partial
        # strategy, so the sliding window state is either fully restored (exact match)
        # or the entire cache is rejected (partial match).
        if not layer_cache_types or "RotatingKVCache" not in layer_cache_types:
            return None

        model_cache_config = ModelCacheConfig.from_type_list(
            layer_cache_types, model_name=""
        )

        # Extract window_size from layer meta_states
        layer_meta_states = metadata.get("layer_meta_states", [])
        max_window_size = 0
        for idx, meta in enumerate(layer_meta_states):
            if not meta or len(meta) < 2:
                continue
            # Check if this layer is RotatingKVCache
            if (
                idx < len(layer_cache_types)
                and layer_cache_types[idx] == "RotatingKVCache"
            ):
                # RotatingKVCache meta_state: (keep, max_size, offset, _idx)
                window_size = int(meta[1])
                if window_size > max_window_size:
                    max_window_size = window_size

        if max_window_size > 0:
            model_cache_config._max_window_size = max_window_size

        return model_cache_config

    @staticmethod
    def _canonical_layer_cache_types(
        layer_cache_types: list[str] | tuple[str, ...] | None,
    ) -> list[str] | None:
        """Normalize wrapper class names to canonical cache type names.

        SizedArraysCache and PrefillReadyRotatingKVCache are restored
        wrappers that have the same tensor layout as their canonical
        counterparts, so they can be collapsed for signature comparison.
        TurboQuant cache types are ALSO collapsed to KVCache: both the
        cold-tier compression (P1-4) and the restore path dequantize
        packed states back to fp16 KVCache before any merge, so the
        restored block has exactly KVCache layout. Packing-width safety
        is enforced separately by the TQ restore branch (_tq_state_sig
        refuses mixed widths). #1236's original concern — silently
        mixing a stored TQ block into a live fp16 cache — no longer
        applies to the signature check because the TQ restore branch
        always dequantizes; collapsing here is what lets cold-TQ blocks
        match a live fp16 model signature at all.
        """
        if layer_cache_types is None:
            return None
        wrapper_to_canonical = {
            "SizedArraysCache": "ArraysCache",
            "PrefillReadyRotatingKVCache": "RotatingKVCache",
            "TurboQuantKVCache": "KVCache",
            "BatchTurboQuantKVCache": "KVCache",
            "K8V4TurboQuantKVCache": "KVCache",
        }
        # Issue #2075: bit-suffixed TQ subclasses collapse to KVCache too.
        canonical = []
        for ct in layer_cache_types:
            if ct in wrapper_to_canonical:
                canonical.append(wrapper_to_canonical[ct])
            elif ct.startswith(("TurboQuantKVCacheB", "BatchTurboQuantKVCacheB")):
                canonical.append("KVCache")
            else:
                canonical.append(ct)
        return canonical

    @staticmethod
    def _is_turboquant_type(cache_type: str) -> bool:
        # Issue #2075: make_turboquant_kv_cache mints per-bits subclasses
        # (TurboQuantKVCacheB4, BatchTurboQuantKVCacheB8, ...) whose class
        # name carries the bit width. Exact-name matching missed every
        # bit-suffixed variant, so live TQ layers fell into the plain
        # KVCache slicing branch and were dropped from stored blocks.
        if cache_type in (
            "TurboQuantKVCache",
            "BatchTurboQuantKVCache",
            "K8V4TurboQuantKVCache",
        ):
            return True
        return cache_type.startswith(("TurboQuantKVCacheB", "BatchTurboQuantKVCacheB"))

    def _radix_reservation_size(self, cache_data: list[Any]) -> int:
        from .content_block_index import ContentBlockIndex

        keys = []
        values = []
        for layer in cache_data:
            state = layer.get("state") if isinstance(layer, dict) else layer
            if isinstance(state, (tuple, list)) and len(state) >= 2:
                keys.append(state[0])
                values.append(state[1])
        return ContentBlockIndex._nbytes(keys, values)

    def _radix_reservation_key(
        self,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> bytes:
        return compute_block_hash(
            b"",
            tokens,
            extra_keys=extra_keys,
            model_name=self.paged_cache.model_name,
            cache_namespace=cache_namespace,
        )

    def _detach_prefix_hashes(self, hashes: list[bytes]) -> None:
        with self._cache_lock:
            for block_hash in hashes:
                entry = self._prefix_index.pop(block_hash, None)
                if entry is None:
                    continue
                for block_id in entry[1]:
                    references = self._block_id_to_hashes.get(block_id)
                    if references is None:
                        continue
                    references.discard(block_hash)
                    if not references:
                        self._block_id_to_hashes.pop(block_id, None)
            for block_hash in hashes:
                block = self.paged_cache.cached_block_hash_to_block.get_block(
                    block_hash
                )
                if block is not None and block.ref_count <= 0:
                    self.paged_cache.evict_block_permanently(block.block_id)

    def _admit_prefix_to_zone(
        self,
        tokens: list[int],
        size_bytes: int,
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> bool:
        forest = getattr(self, "radix_forest", None)
        if forest is None:
            return True
        prefix = self._radix_reservation_key(tokens, extra_keys, cache_namespace)
        if prefix in self._radix_prefix_hashes:
            return True
        evicted = forest.evict_for(prefix, size_bytes)
        if evicted:
            hashes = []
            for reservation in evicted:
                hashes.extend(self._radix_prefix_hashes.pop(reservation, ()))
            self._detach_prefix_hashes(hashes)
        admitted = forest.admit(prefix, size_bytes)
        if not admitted:
            logger.info(
                "prefix zone quota spill: tokens=%d bytes=%d namespace=%s",
                len(tokens),
                size_bytes,
                cache_namespace,
            )
        return admitted

    def content_warm_start(self, token_ids, cache_namespace: str = "default"):
        # #1862: admission-time warm start from the content-addressed block
        # index. Returns (cache_list, cached_tokens) or None.
        if self.content_cache is None or not self.content_cache.enabled:
            return None
        try:
            return self.content_cache.warm_start(
                list(token_ids), cache_namespace=cache_namespace
            )
        except Exception:
            logger.warning(
                "content warm start failed; using normal prefix path",
                exc_info=True,
            )
            return None

    def fetch_cache(
        self,
        request_id: str,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
    ) -> tuple[BlockTable | None, list[int]]:
        """
        Find cached prefix blocks for the given tokens.

        Args:
            request_id: Unique request identifier
            tokens: Input token sequence
            extra_keys: Additional keys for hash (e.g., VLM image hash)

        Returns:
            Tuple of (block_table, remaining_tokens)
            - block_table: BlockTable if prefix found, None otherwise
            - remaining_tokens: Tokens that need processing
        """
        if not tokens:
            return None, tokens

        self._maybe_expire_pinned_blocks()

        # #1080: record total lookup latency for p50/p99 percentile stats.
        _t0 = time.perf_counter()
        try:
            return self._fetch_cache_impl(
                request_id,
                tokens,
                extra_keys,
                extra_key_token_start,
                extra_key_ranges,
                cache_namespace,
            )
        finally:
            _elapsed_ms = (time.perf_counter() - _t0) * 1000.0
            self._lookup_latencies_ms.append(_elapsed_ms)

    def _fetch_cache_impl(
        self,
        request_id: str,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
    ) -> tuple[BlockTable | None, list[int]]:
        # #1080: split from fetch_cache so the try/finally latency wrapper
        # in fetch_cache captures every return path without duplicating the
        # timing instrumentation at each exit point.
        # #1354 audit H3: claim the hash-map prefix atomically — the find and
        # the ref_count increment happen under one paged-lock hold. The old
        # flow called find_shared_prefix (unclaimed) and then increment_ref'd
        # each id afterwards, so a block freed + reallocated in that gap was
        # pinned under a stale id with different content: a silent KV hole.
        # The index branch below already did this for its own path (P1-07);
        # this is the same fix for the first branch.
        shared_blocks, shared_prefix_tokens = self.paged_cache.get_computed_blocks(
            tokens,
            extra_keys=extra_keys,
            extra_key_token_start=extra_key_token_start,
            extra_key_ranges=extra_key_ranges,
            claim=True,
            cache_namespace=cache_namespace,
        )
        remaining = tokens[shared_prefix_tokens:]

        # The hash-map lookup above stops at the first block whose table entry
        # is missing (evicted, or registered under a chain that the live
        # table never reproduced). The prefix index can still hold a deeper
        # match, so compare both and keep the longer one — otherwise a store
        # that only partially de-duplicates silently truncates every later
        # hit (#1299 follow-up).
        with self._cache_lock:
            best_match = self._find_best_prefix_match(
                tokens, extra_keys=extra_keys, cache_namespace=cache_namespace
            )
        index_prefix_tokens = best_match[0] if best_match else 0

        if best_match and index_prefix_tokens > shared_prefix_tokens:
            logger.debug(
                "Prefix index extends shared-prefix hit for %s: %d > %d tokens",
                request_id,
                index_prefix_tokens,
                shared_prefix_tokens,
            )
        else:
            best_match = None

        # Try prefix index for longer matches.
        # P1-07/RT-05 (#0910 audit): hold _cache_lock through the entire
        # index-lookup + block-fetch sequence to prevent TOCTOU. Without
        # this, a block can be freed + reallocated to different content in
        # the window between _find_best_prefix_match (which releases the
        # lock) and the allocated_blocks.get() call below, causing silent
        # KV mismatch → garbage decode.
        if best_match:
            with self._cache_lock:
                prefix_len, matched_block_ids, num_blocks = best_match

                # Fork the matched blocks. P1-2: a cached block may have been
                # evicted since the index entry was written, leaving a dead id in
                # matched_block_ids. Stop at the first dead block and recompute the
                # matched prefix length from the surviving blocks — otherwise the
                # engine is told prefix_len tokens are cached but the block table
                # covers fewer, producing a silent KV gap (garbage decode).
                block_table = self.paged_cache.create_block_table(request_id)
                live_prefix_len = 0
                live_count = 0
                for block_id in matched_block_ids[:num_blocks]:
                    block = self.paged_cache.allocated_blocks.get(block_id)
                    if block is None:
                        break
                    # P1-07: verify block_hash is not None (freed blocks
                    # have hash cleared before reallocation).
                    if block.block_hash is None:
                        logger.warning(
                            "fetch_cache: block %d has null hash (freed), "
                            "stopping prefix match at %d tokens",
                            block_id,
                            live_prefix_len,
                        )
                        break
                    self.paged_cache.claim_block_for_table(block_table, block)
                    block_table.block_ids.append(block_id)
                    block_table.num_tokens += block.token_count
                    live_prefix_len += block.token_count
                    live_count += 1

                if live_count == 0:
                    # entire match evicted — fall through to the hash-map hit
                    logger.debug(
                        "Prefix index match for %s fully evicted, using hash-map prefix",
                        request_id,
                    )
                else:
                    # #1532 follow-up: the index only keys block-chunk-aligned
                    # chain hashes, so the terminal partial block persisted by
                    # store_cache (a prompt-end snapshot at N-1 vs a request at
                    # N) can never index-match. Extend the hit with the same
                    # hash-verified partial match get_computed_blocks applies
                    # on the hash-map path.
                    if block_table.block_ids:
                        last_block = self.paged_cache.allocated_blocks.get(
                            block_table.block_ids[-1]
                        )
                        parent_hash = last_block.block_hash if last_block else None
                        if parent_hash is not None:
                            ext_len, ext_block = (
                                self.paged_cache.try_claim_terminal_partial(
                                    tokens,
                                    live_prefix_len,
                                    parent_hash,
                                    extra_keys=extra_keys,
                                    extra_key_token_start=extra_key_token_start,
                                    extra_key_ranges=extra_key_ranges,
                                    cache_namespace=cache_namespace,
                                )
                            )
                            if ext_block is not None:
                                block_table.block_ids.append(ext_block.block_id)
                                self.paged_cache.record_block_claim(
                                    block_table, ext_block
                                )
                                block_table.num_tokens += ext_len
                                live_prefix_len += ext_len
                                logger.debug(
                                    "Prefix index hit extended with terminal "
                                    "partial for %s: +%d tokens (total %d)",
                                    request_id,
                                    ext_len,
                                    live_prefix_len,
                                )
                    remaining = tokens[live_prefix_len:]
                    # #1354 H3: the index match wins, so hand back the
                    # hash-map claims taken above — otherwise those blocks
                    # stay pinned for a request that never uses them.
                    for block in shared_blocks:
                        self.paged_cache.decrement_ref(block.block_id)
                    shared_blocks = []
                    self._hits += 1
                    self._tokens_saved += live_prefix_len
                    self._tokens_matched_total += live_prefix_len
                    self._tokens_requested_total += len(tokens)
                    self._record_bucket_hit(live_prefix_len)

                    logger.debug(
                        f"Prefix index hit for {request_id}: {live_prefix_len} tokens matched"
                        f" (index claimed {prefix_len}, {num_blocks - live_count} evicted)"
                    )

                    return block_table, remaining

        if shared_blocks:
            # #1354 H3: blocks are already ref-counted for this request — the
            # claim happened inside get_computed_blocks under the paged locks,
            # so their ids cannot have been freed/reused since the lookup.
            # (#1352's post-hoc liveness re-validation is therefore obsolete:
            # a claimed block cannot be evicted or reallocated.)
            block_table = self.paged_cache.create_block_table(request_id)

            live_prefix_len = 0
            for block in shared_blocks:
                block_table.block_ids.append(block.block_id)
                self.paged_cache.record_block_claim(block_table, block)
                block_table.num_tokens += block.token_count
                live_prefix_len += block.token_count

            remaining = tokens[live_prefix_len:]
            num_prefix_tokens = live_prefix_len
            self._hits += 1
            self._tokens_saved += num_prefix_tokens
            self._tokens_matched_total += num_prefix_tokens
            self._tokens_requested_total += len(tokens)
            self._record_bucket_hit(num_prefix_tokens)

            logger.debug(
                f"Cache hit for {request_id}: "
                f"{len(shared_blocks)} blocks, {num_prefix_tokens} tokens"
            )

            return block_table, remaining

        # No cache hit
        self._misses += 1
        self._tokens_requested_total += len(tokens)
        self._record_bucket_miss(len(tokens))
        logger.debug(f"Cache miss for {request_id}")
        return None, tokens

    def store_cache(
        self,
        request_id: str,
        tokens: list[int],
        cache_data: list[Any],
        model_cache_config: ModelCacheConfig | None = None,
        boundary_snapshots: dict[int, list[Any]] | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
        on_store_progress=None,
    ) -> BlockTable | None:
        """
        Store computed cache for future reuse.

        In paged SSD-only mode, this method:
        1. Allocates block metadata in PagedCacheManager
        2. Extracts tensor slices for each block
        3. Saves each block's data to paged SSD via PagedSSDCacheManager

        Args:
            request_id: Unique request identifier
            tokens: Token sequence that was processed
            cache_data: The computed KV cache to store. Can be:
                - List of KVCache objects (legacy)
                - List of dicts with 'state': (keys, values) tensors (preferred)
            model_cache_config: Optional cache configuration with per-layer type
                information. If None, assumes all layers use KVCache.
            boundary_snapshots: Optional mapping of token_count -> extracted cache
                states for intermediate block boundaries. Used to store per-block
                ArraysCache state instead of placeholders in hybrid models.

        Returns:
            BlockTable for the stored cache, or None on failure
        """
        if not tokens:
            return None

        # P2-19 (#0909 audit): hold _cache_lock for the entire store_cache
        # operation so block allocation, hash registration, prefix index
        # update, and request tracking are atomic. Without this, concurrent
        # store_cache calls (from different worker threads) can race on
        # find_cached_block + allocate_block, corrupt the prefix index, or
        # double-register the same block hash. RLock allows reentrant
        # acquisition from fetch_cache on the same thread.
        self._cache_lock.acquire()
        try:
            return self._store_cache_locked(
                request_id,
                tokens,
                cache_data,
                model_cache_config,
                boundary_snapshots,
                extra_keys,
                extra_key_token_start,
                extra_key_ranges,
                cache_namespace,
                on_store_progress,
            )
        finally:
            self._cache_lock.release()

    def _store_cache_locked(
        self,
        request_id: str,
        tokens: list[int],
        cache_data: list[Any],
        model_cache_config: ModelCacheConfig | None = None,
        boundary_snapshots: dict[int, list[Any]] | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
        on_store_progress=None,
    ) -> BlockTable | None:
        # Check if cache_data contains extracted tensor states
        is_tensor_data = (
            cache_data
            and isinstance(cache_data, list)
            and len(cache_data) > 0
            and isinstance(cache_data[0], dict)
            and "state" in cache_data[0]
        )

        # Extract cache type information for SSD storage
        layer_cache_types = None
        layer_meta_states = None
        if model_cache_config:
            layer_cache_types = model_cache_config.get_type_names()
            # Extract meta_states if available in cache_data
            layer_meta_states = [
                cache_data[i].get("meta_state", ()) if i < len(cache_data) else ()
                for i in range(model_cache_config.num_layers)
            ]
        elif is_tensor_data:
            # Try to extract type info from cache_data itself
            layer_cache_types = [
                # Prefer class_name for TurboQuant (cache_type maps to 'KVCache'),
                # fall back to cache_type for all standard mlx-lm types.
                (
                    layer_state.get(
                        "class_name", layer_state.get("cache_type", "KVCache")
                    )
                    if self._is_turboquant_type(layer_state.get("class_name", ""))
                    else layer_state.get("cache_type", "KVCache")
                )
                for layer_state in cache_data
            ]
            layer_meta_states = [
                layer_state.get("meta_state", ()) for layer_state in cache_data
            ]

        # Get or create block table
        block_table = self.paged_cache.get_block_table(request_id)
        if not block_table:
            block_table = self.paged_cache.create_block_table(request_id)

        # Determine tokens we need to cache (not already in block_table)
        existing_tokens = block_table.num_tokens
        new_tokens = tokens[existing_tokens:]

        if not new_tokens:
            # All tokens already cached
            self._last_partial_tokens_skipped = 0
            self._last_tokens_to_next_block = 0
            return block_table

        # Persist full blocks plus the trailing partial block (#1532).
        # get_computed_blocks() matches full blocks and, since #1532, the
        # terminal partial block (hash-verified tail match), so a repeated
        # prompt reuses its unaligned tail instead of re-prefilling up to
        # block_size-1 tokens. The partial block keeps is_last_block
        # semantics: its extracted data carries the full cache state at the
        # prompt boundary, which is exactly what non-sliceable caches
        # (ArraysCache/RotatingKVCache) store per block and what
        # reconstruct_cache picks for last-block-only layers.
        num_new_blocks = len(new_tokens) // self.block_size
        trailing_partial_tokens = len(new_tokens) % self.block_size
        total_new_blocks = num_new_blocks + (1 if trailing_partial_tokens > 0 else 0)
        self._last_partial_tokens_skipped = 0
        self._last_tokens_to_next_block = 0
        if trailing_partial_tokens > 0:
            self._partial_tokens_persisted += trailing_partial_tokens
            logger.debug(
                "Persisting trailing partial block for %s: %s token(s) (block_size=%s)",
                request_id,
                trailing_partial_tokens,
                self.block_size,
            )

        prefix_admitted = self._admit_prefix_to_zone(
            tokens,
            self._radix_reservation_size(cache_data),
            extra_keys=extra_keys,
            cache_namespace=cache_namespace,
        )
        if not prefix_admitted:
            self._request_tables[request_id] = BlockCacheEntry(
                block_table=block_table,
                last_access=time.time(),
            )
            logger.info(
                "prefix cache store skipped after zone quota spill: request=%s",
                request_id,
            )
            return block_table

        blocks_saved_to_ssd = 0

        for i in range(total_new_blocks):
            if on_store_progress is not None and on_store_progress(block_table):
                on_store_progress = None
            start_idx = i * self.block_size
            end_idx = min(start_idx + self.block_size, len(new_tokens))
            block_tokens = new_tokens[start_idx:end_idx]

            # Token range in the original sequence (accounting for existing tokens)
            global_start = existing_tokens + start_idx
            global_end = existing_tokens + end_idx

            # Compute parent hash for chain-based lookup
            parent_hash = None
            if block_table.block_ids:
                prev_block_id = block_table.block_ids[-1]
                prev_block = self.paged_cache.allocated_blocks.get(prev_block_id)
                if prev_block and prev_block.block_hash:
                    parent_hash = prev_block.block_hash

            block_extra_keys = resolve_block_extra_keys(
                global_end,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )

            # Check if this block already exists (deduplication)
            if len(block_tokens) == self.block_size:
                existing_block = self.paged_cache.find_cached_block(
                    block_tokens,
                    parent_hash,
                    extra_keys=block_extra_keys,
                    cache_namespace=cache_namespace,
                )
                # #1236: a hot_cache_only manager can hold index/hash
                # entries whose hot data was LRU-evicted. Trusting the hash
                # registry alone made those blocks permanently unrecoverable
                # (dedup skipped the re-save) and every later prefix hit
                # truncated at the first evicted block.
                if existing_block and self.paged_ssd_cache is not None:
                    if not self.paged_ssd_cache.has_resident_data(
                        existing_block.block_hash
                    ):
                        logger.debug(
                            "Dedup skipped for block %s: hash registered but "
                            "block data not resident (hot_cache_only eviction)",
                            existing_block.block_id,
                        )
                        existing_block = None
                if existing_block:
                    # Reuse existing block
                    self.paged_cache.claim_block_for_table(block_table, existing_block)
                    block_table.block_ids.append(existing_block.block_id)
                    block_table.num_tokens += len(block_tokens)
                    continue

            # Allocate new block
            block = self.paged_cache.allocate_block()
            if not block:
                # Handle memory pressure
                if not self.paged_cache.handle_memory_pressure(1):
                    # #1264: prefix-cache store cannot get a block — count
                    # it so /metrics shows block-cap exhaustion per layer.
                    from ..server_metrics import get_server_metrics

                    get_server_metrics().record_kv_block_oob("prefix")
                    logger.warning(
                        f"Cannot allocate block for {request_id} "
                        f"(max_blocks={self.paged_cache.max_blocks})"
                    )
                    break
                block = self.paged_cache.allocate_block()
                if not block:
                    break

            # Set block metadata
            block.token_count = len(block_tokens)
            block_table.block_ids.append(block.block_id)
            block_table.num_tokens += len(block_tokens)
            self.paged_cache.stats.total_tokens_cached += len(block_tokens)

            # Compute chain hash for this block
            block.block_hash = compute_block_hash(
                parent_hash,
                block_tokens,
                extra_keys=block_extra_keys,
                model_name=self.paged_cache.model_name,
                cache_namespace=cache_namespace,
            )
            # #1532: record the chain parent on the block. Lazy-restore sets
            # this; the hot store path never did, which left hot blocks
            # invisible to parent-based walks (orphan cascade, partial-index
            # tail match).
            block.parent_hash = parent_hash

            # Register hash for deduplication and lookup — full blocks and,
            # since #1532, the terminal partial block (its hash chain entry
            # is what get_computed_blocks' tail match resolves against)
            self.paged_cache.register_block_hash(
                block,
                block_tokens,
                parent_hash,
                extra_keys=block_extra_keys,
                cache_namespace=cache_namespace,
            )
            self.paged_cache.record_block_claim(block_table, block)

            # Extract tensor slice and save to paged SSD
            if is_tensor_data and HAS_MLX and self.paged_ssd_cache is not None:
                cache_seq_len = self._get_cache_seq_len(cache_data)

                # Determine whether extracted cache_data uses:
                # - global indices (full sequence cache, includes reused prefix), or
                # - relative indices (only newly processed suffix).
                #
                # BatchGenerator.extract_cache() currently returns full-sequence cache.
                # When existing_tokens > 0, slicing with relative indices would save
                # wrong KV ranges for new blocks and corrupt future cache hits.
                cache_uses_global_indices = existing_tokens > 0 and cache_seq_len >= (
                    existing_tokens + 1
                )
                if cache_uses_global_indices:
                    cache_start = global_start
                    cache_end = global_end
                else:
                    cache_start = start_idx
                    cache_end = end_idx

                is_last_block = i == total_new_blocks - 1

                # Look up boundary snapshot BEFORE the continuity check.
                # Snapshots are self-contained — they carry the full cache
                # state at this boundary, so the live-cache seq_len gate
                # below does not apply when a snapshot covers this block.
                block_boundary_tc = existing_tokens + end_idx
                snapshot_cache_data = None
                if boundary_snapshots and block_boundary_tc in boundary_snapshots:
                    snapshot_cache_data = boundary_snapshots[block_boundary_tc]

                # Continuity check applies only when we will slice live
                # cache_data for this block. Skipped when:
                #   1. A boundary snapshot exists for this block — snapshots
                #      are self-contained, so the live-cache seq_len gate
                #      does not apply.
                #   2. is_last_block is True — _extract_block_tensor_slice's
                #      last-block branch uses cache_data's full state for
                #      non-sliceable types (RotatingKVCache last window,
                #      CacheList has_valid_state path) and needs no
                #      sliceable seq_len. For sliceable hybrid models the
                #      step-1 path already returns the full prefill length,
                #      so the gate would not fire here anyway.
                if (
                    snapshot_cache_data is None
                    and not is_last_block
                    and cache_seq_len > 0
                    and cache_start >= cache_seq_len
                ):
                    logger.debug(
                        f"Cache continuity broken: cache only has {cache_seq_len} tokens, "
                        f"cannot store block at cache indices [{cache_start}:{cache_end}] "
                        f"(global [{global_start}:{global_end}]). Stopping block allocation."
                    )
                    # Free the block we just allocated (it has no data)
                    self.paged_cache.free_block(block.block_id)
                    block_table.block_ids.pop()
                    block_table.block_hashes.pop()
                    block_table.block_epochs.pop()
                    block_table.num_tokens -= len(block_tokens)
                    break

                block_kv_data = self._extract_block_tensor_slice(
                    cache_data,
                    cache_start,
                    cache_end,
                    model_cache_config,
                    is_last_block=is_last_block,
                    snapshot_cache_data=snapshot_cache_data,
                )

                if block_kv_data and block.block_hash:
                    # Use per-block meta_states from boundary snapshot when
                    # available. The shared layer_meta_states comes from the
                    # final cache extraction and carries the end-of-request
                    # offset (e.g. 4479) which is wrong for earlier blocks
                    # whose tensor data was captured at an earlier boundary
                    # (e.g. offset=512). Boundary snapshots record the
                    # correct per-boundary meta_state synchronously during
                    # prefill, so we prefer those.
                    block_meta = layer_meta_states
                    if (
                        snapshot_cache_data is not None
                        and layer_meta_states is not None
                    ):
                        per_block = []
                        for lidx in range(len(layer_meta_states)):
                            if (
                                lidx < len(snapshot_cache_data)
                                and isinstance(snapshot_cache_data[lidx], dict)
                                and snapshot_cache_data[lidx].get("meta_state")
                                and snapshot_cache_data[lidx]["meta_state"] != ()
                            ):
                                per_block.append(
                                    snapshot_cache_data[lidx]["meta_state"]
                                )
                            else:
                                per_block.append(layer_meta_states[lidx])
                        block_meta = per_block

                    # #1272: batch-eval this block's lazy slices once — one
                    # device sync per block instead of one sync per tensor
                    # inside _extract_tensor_bytes (~64 tensors/block; a
                    # 187-block store was ~12k syncs, the wall cost).
                    arrays: list = []
                    _collect_store_arrays(block_kv_data, arrays)
                    if arrays:
                        mx.eval(*arrays)

                    # #1862 serve wiring: feed the content-addressed index
                    # with full blocks (position-independent reuse across
                    # mid-prompt edits). Gated inside store_block.
                    if (
                        self.content_cache is not None
                        and self.content_cache.enabled
                        and len(block_tokens) == self.block_size
                        and not extra_keys
                    ):
                        self.content_cache.store_block(
                            block_tokens,
                            block_kv_data,
                            global_start,
                            layer_cache_types,
                            cache_namespace=cache_namespace,
                        )

                    # P1-4 (catch-up G8): optionally compress this block's
                    # plain KV layers to TurboQuant packed states before the
                    # SSD write (~3x smaller on disk; restore dequantizes via
                    # the existing __turboquant_v2__ branch). Eval the new
                    # packed arrays in the same one-sync batch spirit.
                    if self.paged_ssd_turboquant:
                        from .cold_tq import maybe_quantize_block_kv

                        # Use throwaway names: rebinding layer_cache_types
                        # here would leak TQ entries into the NEXT block's
                        # gate (the list is loop-carried).
                        _tq_data, _tq_types, _tq_meta = (
                            block_kv_data,
                            layer_cache_types,
                            block_meta,
                        )
                        _tq = maybe_quantize_block_kv(
                            _tq_data,
                            _tq_types,
                            _tq_meta,
                            token_count=block.token_count,
                        )
                        if _tq is not None:
                            _tq_data, _tq_types, _tq_meta = _tq
                        _tq_arrays: list = []
                        _collect_store_arrays(_tq_data, _tq_arrays)
                        if _tq_arrays:
                            mx.eval(*_tq_arrays)
                        block_kv_data, block_meta = _tq_data, _tq_meta
                        _saved_types = _tq_types
                    else:
                        _saved_types = layer_cache_types

                    # Save to paged SSD via PagedSSDCacheManager with cache type info
                    saved = self.paged_ssd_cache.save_block(
                        block_hash=block.block_hash,
                        cache_data=block_kv_data,
                        token_count=block.token_count,
                        model_name=self.paged_cache.model_name,
                        cache_namespace=cache_namespace,
                        layer_cache_types=_saved_types,
                        layer_meta_states=block_meta,
                    )
                    if saved:
                        blocks_saved_to_ssd += 1
                        logger.debug(
                            f"Saved block {block.block_id} to tiered cache: "
                            f"tokens [{global_start}:{global_end}], {len(block_kv_data)} layers"
                        )
                    else:
                        logger.warning(
                            f"Failed to save block {block.block_id} to tiered cache"
                        )
                        # Persistence failed: roll back metadata so we don't
                        # retain a block that cannot be reconstructed later.
                        self.paged_cache.free_block(block.block_id)
                        block_table.block_ids.pop()
                        if hasattr(block_table, "block_hashes"):
                            block_table.block_hashes.pop()
                        if hasattr(block_table, "block_epochs"):
                            block_table.block_epochs.pop()
                        block_table.num_tokens -= len(block_tokens)
                        break
                else:
                    # Failed to extract tensor data - free block and stop
                    logger.debug(
                        f"Failed to extract tensor slice [{global_start}:{global_end}], "
                        f"freeing block {block.block_id} and stopping."
                    )
                    self.paged_cache.free_block(block.block_id)
                    block_table.block_ids.pop()
                    block_table.block_hashes.pop()
                    block_table.block_epochs.pop()
                    block_table.num_tokens -= len(block_tokens)
                    break

        # Update prefix index
        self._update_prefix_index(
            tokens,
            block_table.block_ids,
            extra_keys=extra_keys,
            cache_namespace=cache_namespace,
        )

        # Store entry for request tracking
        self._request_tables[request_id] = BlockCacheEntry(
            block_table=block_table,
            last_access=time.time(),
        )

        logger.debug(
            f"Stored cache for {request_id}: "
            f"{len(block_table.block_ids)} blocks ({blocks_saved_to_ssd} saved to tiered cache), "
            f"{block_table.num_tokens} tokens"
        )

        return block_table

    def _get_cache_seq_len(self, cache_data: list[dict[str, Any]]) -> int:
        """
        Get the sequence length from cache data.

        For hybrid models (e.g., gpt-oss, gemma3 with KVCache + RotatingKVCache layers),
        this finds a standard KVCache layer (full attention) to determine the actual
        seq_len. RotatingKVCache layers use sliding window and have limited seq_len.
        ArraysCache layers don't have a sequence dimension.

        Args:
            cache_data: List of layer states, each containing 'state': (keys, values)

        Returns:
            Sequence length from first sliceable KVCache layer, or max seq_len as fallback
        """
        if not cache_data:
            return 0

        # Non-sliceable cache types use sliding window or have no sequence dimension
        # RotatingKVCache: sliding window, seq_len limited to max_size
        # ArraysCache: no traditional sequence dimension
        non_sliceable_types = {"RotatingKVCache", "ArraysCache", "CacheList"}
        # Audit 1019 L19: both probe passes swallowed every exception, so a
        # cache layout the probes could not read silently fell through to the
        # shape guess below. Collect the failures and surface them at the one
        # place that matters — the fallback return.
        probe_errors: list[str] = []

        # Step 1: Search for a sliceable KVCache layer (full attention)
        for layer_idx, layer_state in enumerate(cache_data):
            try:
                if "state" not in layer_state:
                    continue

                # Skip non-sliceable cache types (e.g., RotatingKVCache)
                cache_type = layer_state.get("cache_type", "")
                class_name = layer_state.get("class_name", "")
                if (
                    cache_type in non_sliceable_types
                    or class_name in non_sliceable_types
                ):
                    continue

                state = layer_state["state"]
                keys = state[0] if isinstance(state, (list, tuple)) else state
                # TurboQuant v2: NamedTuple state with .norms attribute
                if hasattr(keys, "norms") and hasattr(keys.norms, "shape"):
                    seq_len = keys.norms.shape[2]
                    logger.debug(
                        f"Found TurboQuantKVCache at layer {layer_idx} with seq_len={seq_len}"
                    )
                    return seq_len
                # TurboQuant v2: SplitState with .low/.high sub-states
                if hasattr(keys, "low") and hasattr(keys.low, "norms"):
                    seq_len = keys.low.norms.shape[2]
                    logger.debug(
                        f"Found TurboQuantKVCache (split) at layer {layer_idx} with seq_len={seq_len}"
                    )
                    return seq_len
                if not hasattr(keys, "shape"):
                    continue

                # KVCache: shape (batch, n_kv_heads, seq_len, head_dim) - 4D
                if len(keys.shape) == 4:
                    seq_len = keys.shape[2]
                    logger.debug(
                        f"Found KVCache at layer {layer_idx} with seq_len={seq_len}"
                    )
                    return seq_len

            except Exception as exc:
                probe_errors.append(f"layer {layer_idx}: {exc!r}")
                continue

        # Step 2: Fallback - find max seq_len among all 4D tensors
        # This handles pure RotatingKVCache models or unknown cache types.
        # Only skip cache types that do not expose a sequence dimension here.
        # RotatingKVCache must be included because pure RotatingKVCache models
        # have no sliceable KVCache layers for Step 1 to find.
        step2_skip_types = {"ArraysCache", "CacheList"}
        max_seq_len = 0
        for layer_idx, layer_state in enumerate(cache_data):
            try:
                if "state" not in layer_state:
                    continue
                cache_type = layer_state.get("cache_type", "")
                class_name = layer_state.get("class_name", "")
                if cache_type in step2_skip_types or class_name in step2_skip_types:
                    continue
                state_tuple = layer_state["state"]
                if not isinstance(state_tuple, (list, tuple)) or not state_tuple:
                    continue
                # N-tuple safe: only the first element (the keys-shaped tensor
                # in legacy KVCache, or buf_kv-shaped in PoolingCache) is
                # consulted for seq length here. Caches whose first element is
                # not a 4D KVCache-style tensor naturally skip via the shape
                # check below.
                keys = state_tuple[0]
                if hasattr(keys, "shape") and len(keys.shape) == 4:
                    max_seq_len = max(max_seq_len, keys.shape[2])
            except Exception as exc:
                probe_errors.append(f"layer {layer_idx}: {exc!r}")
                continue

        if max_seq_len > 0:
            # Normal result for all-non-sliceable-KVCache models
            # (e.g. DeepSeek V4 with RotatingKVCache + PoolingCache).
            # Returns the sliding-window length, not a sequence length —
            # callers that depend on full prefill length (continuity
            # check, reconstruction concat) bypass this layer's
            # contribution via the snapshot / is_last_block paths.
            logger.debug(
                f"Cache seq_len resolved from non-sliceable layer "
                f"(window={max_seq_len})"
            )
            return max_seq_len

        # Step 3: CacheList fallback — check sub-states for seq_len
        # This handles all-CacheList models (e.g., deepseek_v32)
        for layer_state in cache_data:
            if (
                layer_state.get("cache_type") == "CacheList"
                or layer_state.get("class_name") == "CacheList"
            ):
                sub_states = layer_state.get("state", [])
                for sub_state in sub_states:
                    if isinstance(sub_state, (list, tuple)) and len(sub_state) >= 2:
                        sub_keys = sub_state[0]
                        if hasattr(sub_keys, "shape") and len(sub_keys.shape) == 4:
                            seq_len = sub_keys.shape[2]
                            logger.debug(f"Using CacheList sub-cache seq_len={seq_len}")
                            return seq_len

        if probe_errors:
            # Audit 1019 L19: this is the one path that returns a guessed
            # value (0) after the probes failed — surface it instead of
            # letting callers treat an unreadable cache as empty in silence.
            logger.warning(
                "prefix_cache: seq_len probe failed on %d layer(s) (%s) and no "
                "layer yielded a seq_len; returning 0",
                len(probe_errors),
                "; ".join(probe_errors[:3]),
            )
        return 0

    def _extract_block_tensor_slice(
        self,
        cache_data: list[dict[str, Any]],
        start_idx: int,
        end_idx: int,
        model_cache_config: ModelCacheConfig | None = None,
        is_last_block: bool = False,
        snapshot_cache_data: list[dict[str, Any]] | None = None,
    ) -> list[tuple[Any, Any]] | None:
        """
        Extract tensor slices for a single block from cache data.

        Supports different cache types (KVCache, RotatingKVCache, ArraysCache)
        with type-aware slicing. For non-sliceable types like ArraysCache,
        returns the full state.

        For RotatingKVCache layers specifically:
        - Last block: stores the full RotatingKVCache state (keys, values)
        - Non-last blocks: stores a placeholder (mx.zeros((1,)), mx.zeros((1,)))
        to preserve layer count while minimizing storage
        - Boundary snapshot: if a snapshot was captured at this block's boundary,
        the snapshot state is used instead of a placeholder

        During restore, a partial prefix match that ends on a placeholder block
        first attempts walk-back truncation to the latest block with valid
        non-sliceable state. If no such block exists, the cache hit is rejected.

        Args:
            cache_data: List of layer states, each containing 'state': (keys, values)
                or other cache-type-specific format
            start_idx: Start token index in the sequence
            end_idx: End token index in the sequence
            model_cache_config: Optional model cache configuration with per-layer
                type information
            is_last_block: If True, this is the last block being stored. For
                RotatingKVCache layers, only the last block stores full state.
            snapshot_cache_data: Optional boundary snapshot cache data for this
                block. When provided, non-sliceable layers use the snapshot state
                instead of a placeholder.

        Returns:
            List of (keys_slice, values_slice) for each layer, or None on failure
        """
        if not HAS_MLX or not cache_data:
            return None

        try:
            block_slices = []
            for layer_idx, layer_state in enumerate(cache_data):
                if "state" not in layer_state:
                    continue

                # Determine cache type for this layer
                cache_type_name = layer_state.get("cache_type", "KVCache")
                if model_cache_config and layer_idx < len(
                    model_cache_config.layer_configs
                ):
                    cache_type_name = model_cache_config.layer_configs[
                        layer_idx
                    ].class_name

                handler = CacheTypeRegistry.get_handler_by_class_name(cache_type_name)

                if self._is_turboquant_type(cache_type_name):
                    # TurboQuant v2: NamedTuple state from mlx-vlm
                    from ..turboquant_kv import _slice_state_range, _state_length

                    state = layer_state["state"]
                    if not isinstance(state, (list, tuple)) or len(state) < 2:
                        block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                        continue
                    k_state, v_state = state[0], state[1]
                    # Unwrap _QuantizedStateProxy if present
                    if hasattr(k_state, "_state"):
                        k_state = k_state._state
                    if hasattr(v_state, "_state"):
                        v_state = v_state._state
                    seq_len = _state_length(k_state)
                    actual_end = min(end_idx, seq_len)
                    if start_idx >= actual_end:
                        block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                        continue
                    ks = _slice_state_range(k_state, start_idx, actual_end)
                    vs = _slice_state_range(v_state, start_idx, actual_end)
                    block_slices.append(
                        (
                            "__turboquant_v2__",
                            (ks, vs),
                        )
                    )
                elif handler.supports_block_slicing:
                    # Standard 4D KV cache slicing
                    state = layer_state["state"]
                    if cache_type_name == "KVCache" and len(state) > 2:
                        # mlx-lm >= 0.32 KVCache.state = (keys, values,
                        # offset). The N-tuple branch below clones every
                        # element it cannot slice via handler.slice_state,
                        # so a raw 3-tuple made each 64-token block entry
                        # carry the FULL untrimmed KV buffer (#1670: 2.2GB
                        # per block on Qwen3-8B). Keep block entries in the
                        # legacy trimmed (keys, values) format.
                        state = (state[0], state[1])
                    if not isinstance(state, (list, tuple)) or len(state) < 2:
                        # Placeholder from boundary snapshot (skipped sliceable layer).
                        continue

                    # N-tuple sliceable cache (e.g. MiniMaxM3KVCache with
                    # (keys, values, index_keys)). Build extracted dict
                    # from raw state tuple using axis info names, then
                    # use handler.slice_state for proper multi-element slicing.
                    if len(state) > 2:
                        axis_info = handler.get_state_axis_info()
                        axis_names = [a.name for a in axis_info]
                        extracted = {"cache_type": cache_type_name}
                        for k, name in enumerate(axis_names):
                            if k < len(state):
                                extracted[name] = state[k]
                        extracted["states"] = tuple(state)
                        sliced = handler.slice_state(extracted, start_idx, end_idx)
                        if sliced is not None:
                            elements = sliced.get("states", state)
                            cloned = [
                                self._clone_tensor(e) if hasattr(e, "shape") else e
                                for e in elements
                            ]
                            block_slices.append(("__nstate__", cache_type_name, cloned))
                        continue

                    keys, values = state

                    # KV cache shape: (batch, n_kv_heads, seq_len, head_dim)
                    # Slice along seq_len dimension (axis 2)
                    if not hasattr(keys, "shape") or len(keys.shape) < 4:
                        # Handle 3D case (no batch dimension)
                        if hasattr(keys, "shape") and len(keys.shape) == 3:
                            seq_len = keys.shape[1]  # (n_kv_heads, seq_len, head_dim)
                            actual_end = min(end_idx, seq_len)
                            if start_idx >= actual_end:
                                continue
                            keys_slice = keys[:, start_idx:actual_end, :]
                            values_slice = values[:, start_idx:actual_end, :]
                        else:
                            logger.debug(
                                f"Layer {layer_idx}: unexpected tensor shape for {cache_type_name}"
                            )
                            continue
                    else:
                        seq_len = keys.shape[2]
                        if end_idx > seq_len:
                            logger.debug(
                                f"Block slice [{start_idx}:{end_idx}] exceeds seq_len {seq_len}"
                            )
                            actual_end = min(end_idx, seq_len)
                            if start_idx >= actual_end:
                                continue
                            keys_slice = keys[:, :, start_idx:actual_end, :]
                            values_slice = values[:, :, start_idx:actual_end, :]
                        else:
                            keys_slice = keys[:, :, start_idx:end_idx, :]
                            values_slice = values[:, :, start_idx:end_idx, :]

                    # Detach slices so block-level eviction can free memory
                    block_slices.append(
                        (
                            self._clone_tensor(keys_slice),
                            self._clone_tensor(values_slice),
                        )
                    )
                elif cache_type_name == "RotatingKVCache":
                    # RotatingKVCache: last-block-only or boundary-snapshot strategy
                    has_valid_state = is_last_block or (
                        snapshot_cache_data is not None
                        and layer_idx < len(snapshot_cache_data)
                    )
                    if has_valid_state:
                        # Use snapshot state if available, otherwise use main state
                        if (
                            snapshot_cache_data is not None
                            and layer_idx < len(snapshot_cache_data)
                            and "state" in snapshot_cache_data[layer_idx]
                        ):
                            state = snapshot_cache_data[layer_idx]["state"]
                        else:
                            state = layer_state["state"]
                        if isinstance(state, (list, tuple)) and len(state) >= 2:
                            keys = state[0]
                            values = state[1]
                            block_slices.append(
                                (self._clone_tensor(keys), self._clone_tensor(values))
                            )
                        else:
                            logger.debug(
                                f"Layer {layer_idx}: RotatingKVCache unexpected state format"
                            )
                            block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                    else:
                        # Non-last block without snapshot: store placeholder
                        block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                elif cache_type_name == "CacheList":
                    state = layer_state["state"]  # List[sub_state]
                    sub_class_names = layer_state.get("sub_class_names") or []
                    if not isinstance(state, list) or len(state) == 0:
                        block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                        continue

                    # Check if all sub-caches are sliceable 4D KVCache tensors.
                    # PoolingCache fails this check (its first element buf_kv
                    # is 3D), so a CacheList containing a PoolingCache falls
                    # to the non-sliceable last-block-only branch below.
                    all_sub_sliceable = all(
                        isinstance(ss, (list, tuple))
                        and len(ss) >= 2
                        and hasattr(ss[0], "shape")
                        and len(ss[0].shape) == 4
                        for ss in state
                    )

                    def _sub_class_for(sub_idx):
                        if sub_idx < len(sub_class_names):
                            return sub_class_names[sub_idx]
                        return None

                    def _wrap_sub_marker(sub_idx, elements):
                        # Length-2 element lists round-trip as legacy
                        # ``(keys, values)`` so existing callers (prefix
                        # cache reconstruct, tests) keep their shape. Real
                        # N-tuple sub-states (PoolingCache, BatchKVCache)
                        # surface as ``__nstate__`` markers.
                        if len(elements) == 2:
                            return (elements[0], elements[1])
                        return (
                            "__nstate__",
                            _sub_class_for(sub_idx),
                            list(elements),
                        )

                    if all_sub_sliceable:
                        # Per-block slicing along sequence axis. Generic over
                        # the full sub-state tuple length so 4D N-tuple caches
                        # (BatchKVCache: 4 elements with offset/padding meta
                        # at indices 2/3) round-trip without dropping
                        # elements past index 1.
                        sub_tensors = []
                        for sub_idx, sub_state in enumerate(state):
                            seq_len = sub_state[0].shape[2]
                            actual_end = min(end_idx, seq_len)
                            sliced_elements = []
                            for elem in sub_state:
                                if (
                                    hasattr(elem, "shape")
                                    and len(elem.shape) == 4
                                    and elem.shape[2] == seq_len
                                ):
                                    if start_idx >= actual_end:
                                        sliced_elements.append(
                                            self._clone_tensor(elem[:, :, 0:0, :])
                                        )
                                    else:
                                        sliced_elements.append(
                                            self._clone_tensor(
                                                elem[:, :, start_idx:actual_end, :]
                                            )
                                        )
                                else:
                                    # Non-sequence element (e.g. BatchKVCache
                                    # offset/left_padding metadata). Pass
                                    # through unsliced.
                                    sliced_elements.append(
                                        self._clone_tensor(elem)
                                        if hasattr(elem, "shape")
                                        else elem
                                    )
                            sub_tensors.append(
                                _wrap_sub_marker(sub_idx, sliced_elements)
                            )
                        block_slices.append(("__cache_list__", sub_tensors))
                    else:
                        # Non-sliceable sub-caches: last-block-only or snapshot.
                        # This is the path PoolingCache takes (3D buf_kv).
                        # Critical fix: clone *all* sub_state elements, not
                        # just the first two, so PoolingCache's third element
                        # `pooled` survives the round-trip. Dropping it was
                        # the V4 cross-session corruption root cause.
                        has_valid_state = is_last_block or (
                            snapshot_cache_data is not None
                            and layer_idx < len(snapshot_cache_data)
                        )
                        if has_valid_state:
                            # Use snapshot if available
                            if (
                                snapshot_cache_data is not None
                                and layer_idx < len(snapshot_cache_data)
                                and "state" in snapshot_cache_data[layer_idx]
                            ):
                                source_state = snapshot_cache_data[layer_idx]["state"]
                            else:
                                source_state = state
                            if isinstance(source_state, list):
                                sub_tensors = []
                                for sub_idx, sub_state in enumerate(source_state):
                                    if (
                                        isinstance(sub_state, (list, tuple))
                                        and len(sub_state) >= 1
                                    ):
                                        cloned = [
                                            (
                                                self._clone_tensor(elem)
                                                if hasattr(elem, "shape")
                                                else elem
                                            )
                                            for elem in sub_state
                                        ]
                                        sub_tensors.append(
                                            _wrap_sub_marker(sub_idx, cloned)
                                        )
                                block_slices.append(("__cache_list__", sub_tensors))
                            else:
                                block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                        else:
                            block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                else:
                    # Other non-sliceable cache (ArraysCache/MambaCache/MiniMaxM3KVCache)
                    # GDN recurrent state summarizes the ENTIRE sequence in a
                    # fixed-size matrix. Each block boundary snapshot captures
                    # the state at that point in the sequence. Without a snapshot,
                    # non-last blocks get a placeholder so partial matches are
                    # detected and rejected during reconstruction.
                    has_valid_state = is_last_block or (
                        snapshot_cache_data is not None
                        and layer_idx < len(snapshot_cache_data)
                    )
                    if has_valid_state:
                        # Use snapshot state if available, otherwise main state
                        if (
                            snapshot_cache_data is not None
                            and layer_idx < len(snapshot_cache_data)
                            and "state" in snapshot_cache_data[layer_idx]
                        ):
                            state = snapshot_cache_data[layer_idx]["state"]
                        else:
                            state = layer_state["state"]
                        if isinstance(state, (list, tuple)) and len(state) >= 3:
                            # N-tuple state (e.g. MiniMaxM3KVCache has
                            # (keys, values, index_keys)). Wrap in __nstate__
                            # marker so all elements survive round-trip.
                            cloned = [
                                (
                                    self._clone_tensor(elem)
                                    if hasattr(elem, "shape")
                                    else elem
                                )
                                for elem in state
                            ]
                            block_slices.append(("__nstate__", cache_type_name, cloned))
                        elif isinstance(state, (list, tuple)) and len(state) >= 2:
                            conv_state = (
                                state[0] if state[0] is not None else mx.array([])
                            )
                            ssm_state = (
                                state[1] if state[1] is not None else mx.array([])
                            )
                            block_slices.append(
                                (
                                    self._clone_tensor(conv_state),
                                    self._clone_tensor(ssm_state),
                                )
                            )
                        else:
                            logger.debug(
                                f"Layer {layer_idx}: {cache_type_name} unexpected state format"
                            )
                            block_slices.append((mx.zeros((1,)), mx.zeros((1,))))
                    else:
                        # Non-last block without snapshot: store placeholder
                        block_slices.append((mx.zeros((1,)), mx.zeros((1,))))

            return block_slices if block_slices else None

        except Exception as e:
            logger.warning(f"Failed to extract block tensor slice: {e}")
            return None

    @staticmethod
    def _is_placeholder_state(data) -> bool:
        """Check if block layer data is a last-block-only placeholder.

        Non-sliceable cache types (ArraysCache, CacheList with non-sliceable
        sub-caches) store real state only in the last block of each save
        operation. All other blocks get a placeholder: ``(mx.zeros((1,)),
        mx.zeros((1,)))``.

        Returns True if *data* is such a placeholder.
        """
        # CacheList real sub-cache data is stored as a list, never a placeholder
        if isinstance(data, list):
            return False
        if isinstance(data, tuple) and len(data) == 2:
            first = data[0]
            if hasattr(first, "shape") and first.shape == (1,):
                return True
        return False

    def _find_walk_back_truncation_point(
        self,
        all_block_data: list[list[Any]],
        layer_cache_types: list[str] | None,
    ) -> int | None:
        """Find the latest block where all non-sliceable layers have valid state.

        In multi-turn conversations, intermediate blocks can accumulate real
        non-sliceable state (ArraysCache/RotatingKVCache/CacheList) from prior
        save operations while later blocks only have placeholders. This method
        walks backwards from the last loaded block to locate the most recent
        block where **every** non-sliceable layer carries real state.

        Returns:
            0-based block index (inclusive) to truncate to, or ``None`` if
            no truncation is needed (last block already valid) or no valid
            fallback block exists.
        """
        if not all_block_data or not layer_cache_types:
            return None

        num_layers = len(all_block_data[0])
        last_idx = len(all_block_data) - 1

        # Identify "problematic" layers: non-sliceable layer type with
        # placeholder state in the last matched block.
        problematic_layers: list[int] = []
        for layer_idx in range(num_layers):
            cache_type = (
                layer_cache_types[layer_idx]
                if layer_idx < len(layer_cache_types)
                else "KVCache"
            )
            handler = CacheTypeRegistry.get_handler_by_class_name(cache_type)
            if handler.supports_block_slicing:
                continue
            if layer_idx < len(all_block_data[last_idx]):
                if self._is_placeholder_state(all_block_data[last_idx][layer_idx]):
                    problematic_layers.append(layer_idx)

        if not problematic_layers:
            return None  # Last block already has valid state for all layers

        # Walk backwards to find the latest block where ALL problematic
        # layers have real (non-placeholder) state.
        for block_idx in range(last_idx - 1, -1, -1):
            block_data = all_block_data[block_idx]
            all_valid = True
            for layer_idx in problematic_layers:
                if layer_idx < len(block_data) and self._is_placeholder_state(
                    block_data[layer_idx]
                ):
                    all_valid = False
                    break
            if all_valid:
                return block_idx

        return None  # No valid fallback -- fall through to existing rejection

    def _clone_tensor(self, tensor: Any) -> Any:
        """Clone a tensor slice to avoid holding the full backing buffer."""
        try:
            if hasattr(mx, "copy"):
                return mx.copy(tensor)
        except Exception:  # noqa: BLE001
            # PERF-P5-1 (#0907 product audit): the prior DEBUG-only log made a
            # real mx.copy failure invisible at the default INFO level even
            # though it forces the slower tensor.copy / mx.array fallback
            # (extra alloc + copy on a hot prefix-cache path). Surface it as
            # WARNING so a recurring clone failure is visible in ops logs.
            logger.warning(
                "prefix_cache mx.copy failed — falling back to tensor.copy / "
                "mx.array (extra alloc on hot path)",
                exc_info=True,
            )

        if hasattr(tensor, "copy"):
            try:
                return tensor.copy()
            except Exception:  # noqa: BLE001
                logger.warning(
                    "prefix_cache tensor.copy failed — falling back to mx.array",
                    exc_info=True,
                )

        return mx.array(tensor)

    def _apply_window_padding(
        self,
        matched_blocks: int,
        model_cache_config: ModelCacheConfig | None = None,
    ) -> int:
        """Calculate safe restore limit with window padding for hybrid models.

        For models with RotatingKVCache (sliding window attention), we need to
        ensure the sliding window is fully populated when generation starts.
        This means restoring fewer blocks and reprocessing the padding tokens.

        Example (Gemma3: window_size=1024, block_size=256):
            16 blocks matched -> restore 12 blocks (padding 4 blocks)
            The 4 padding blocks (1024 tokens) will be reprocessed to fill
            the RotatingKVCache sliding window.

        Args:
            matched_blocks: Number of matched cache blocks
            model_cache_config: Model cache configuration

        Returns:
            Number of blocks to actually restore (may be less than matched_blocks)
        """
        if model_cache_config is None or not model_cache_config.has_rotating_layers():
            return matched_blocks

        window_size = model_cache_config.get_max_window_size()
        if window_size <= 0:
            return matched_blocks

        padding_blocks = math.ceil(window_size / self.block_size)
        blocks_to_restore = max(0, matched_blocks - padding_blocks)

        if blocks_to_restore < matched_blocks:
            logger.debug(
                f"Window padding: {matched_blocks} blocks matched, "
                f"restoring {blocks_to_restore} blocks "
                f"(padding {padding_blocks} blocks for window_size={window_size})"
            )

        return blocks_to_restore

    def get_cache_for_generation(
        self,
        request_id: str,
    ) -> tuple[list[Any] | None, bool]:
        """
        Get cache data for generation, loading from paged SSD if needed.

        In paged SSD-only mode, cache data is always loaded from paged SSD via
        reconstruct_cache().

        Args:
            request_id: Request identifier

        Returns:
            Tuple of (cache_data, was_loaded_from_ssd)
        """
        entry = self._request_tables.get(request_id)
        if not entry:
            return None, False

        # Get blocks with COW
        _, was_copied = self.paged_cache.get_blocks_for_generation(entry.block_table)

        # In paged SSD-only mode, always reconstruct from paged SSD
        cache_data = self.reconstruct_cache(entry.block_table)
        if cache_data is None:
            return None, False

        entry.last_access = time.time()
        return cache_data, True

    def release_cache(self, request_id: str) -> None:
        """
        Release cache blocks for a completed request.

        Args:
            request_id: Request identifier
        """
        entry = self._request_tables.pop(request_id, None)
        if entry:
            self.paged_cache.delete_block_table(request_id)
            logger.debug(f"Released cache for {request_id}")

    def clear_request_entry(self, request_id: str) -> None:
        # Clear request entry from tracking without dropping the cached
        # blocks (they survive in the hash index for future prefix reuse).
        # P1-3: a fetch_cache hit increments refcounts on matched blocks via
        # the paged manager's request_tables. Without deleting that block
        # table here, those refs stay >= 1 forever and the blocks become
        # un-evictable. delete_block_table decrements the fetch refs; shared
        # blocks survive because the store path holds its own ref.
        entry = self._request_tables.pop(request_id, None)
        if entry:
            logger.debug(f"Cleared request entry for {request_id} (blocks retained)")
        try:
            self.paged_cache.delete_block_table(request_id)
        except Exception as e:
            logger.debug(
                f"clear_request_entry: delete_block_table({request_id}) failed: {e}"
            )

    def clear_request_entry_no_free(self, request_id: str) -> None:
        # Drop request-table tracking WITHOUT freeing cached blocks. Used by
        # the store_cache worker: release_for_eviction already decremented
        # refs to 0, so the blocks are evictable but must stay in the hash
        # index for future prefix reuse. The regular clear_request_entry
        # calls delete_block_table -> free_block which double-decrements
        # (release_for_eviction already ran) and removes blocks from the
        # hash index, breaking cross-request prefix caching.
        self._request_tables.pop(request_id, None)
        try:
            self.paged_cache.detach_request_table(request_id)
        except Exception as e:
            logger.debug(
                f"clear_request_entry_no_free: detach({request_id}) failed: {e}"
            )
        logger.debug(
            f"Detached request entry for {request_id} (cached blocks retained)"
        )

    def fork_cache(
        self,
        source_request_id: str,
        new_request_id: str,
    ) -> BlockTable | None:
        """
        Fork cache from one request to another (COW).

        In paged SSD-only mode, cache data is always on paged SSD, so we just
        increment reference counts for the blocks.

        Args:
            source_request_id: Source request ID
            new_request_id: New request ID

        Returns:
            Forked BlockTable, or None if source not found
        """
        source_entry = self._request_tables.get(source_request_id)
        if not source_entry:
            return None

        # Fork block table (increments ref counts)
        forked_table = self.paged_cache.fork_block_table(
            source_entry.block_table,
            new_request_id,
        )

        # Create new entry (cache data is on paged SSD)
        self._request_tables[new_request_id] = BlockCacheEntry(
            block_table=forked_table,
            last_access=time.time(),
        )

        logger.debug(f"Forked cache: {source_request_id} -> {new_request_id}")

        return forked_table

    def preload_blocks(self, block_table: BlockTable) -> int:
        """
        Pre-load matched blocks from SSD into hot cache in parallel.

        Call this between fetch_cache() and reconstruct_cache() to
        convert cold-SSD reads into hot-cache hits. Warm-start requests
        (blocks already in hot cache) return 0 with no I/O.

        Args:
            block_table: BlockTable from fetch_cache() containing matched block IDs.

        Returns:
            Number of blocks successfully preloaded into hot cache.
        """
        if self.paged_ssd_cache is None:
            return 0
        if not block_table or not block_table.block_ids:
            return 0

        block_hashes = []
        for block_id in block_table.block_ids:
            block = self.paged_cache.allocated_blocks.get(block_id)
            if block and block.block_hash is not None:
                block_hashes.append(block.block_hash)

        if not block_hashes:
            return 0

        return self.paged_ssd_cache.preload_matched_blocks(block_hashes)

    def estimate_restore_bytes(self, block_table: BlockTable) -> int:
        """Modeled bytes for reconstructing this block table into live KV.

        Issue #1957: admission by token count or on-disk size does not
        bound the reconstructed working set. Cold-tier blocks are stored
        compressed (TurboQuant k8v4: ~1.5 bytes/element across K+V) and
        restore materializes fp16 KV arrays plus a concat temporary, so
        on-disk file_size understates the in-memory footprint. Sum the
        per-block on-disk sizes from the SSD index and apply a
        conservative expansion factor covering (a) packed->fp16
        expansion, (b) the concat temporary, (c) the hot-cache copy the
        preload path may hold simultaneously. This is a modeled upper
        bound, not a measurement — diagnostics must keep the two apart.
        Returns 0 when the SSD tier is absent (nothing to admit).
        """
        if self.paged_ssd_cache is None or block_table is None:
            return 0
        total = 0
        index = getattr(self.paged_ssd_cache, "_index", None)
        if index is None:
            return 0
        for block_id in block_table.block_ids or []:
            block = self.paged_cache.allocated_blocks.get(block_id)
            if block is None or block.block_hash is None:
                continue
            meta = index.get(block.block_hash)
            if meta is not None and meta.file_size:
                total += int(meta.file_size)
        if total == 0:
            return 0
        return total * PREFIX_RESTORE_BYTES_EXPANSION

    def preload_blocks_async(self, block_table: BlockTable):
        """Fire SSD→hot-cache preload in a background thread.

        Returns a concurrent.futures.Future that resolves to the block
        count when I/O completes. Call ``.result()`` before
        ``reconstruct_cache`` to ensure blocks are hot. No-op (returns
        a completed future with 0) when SSD cache is absent.
        """
        import concurrent.futures

        if self.paged_ssd_cache is None or not block_table or not block_table.block_ids:
            fut = concurrent.futures.Future()
            fut.set_result(0)
            return fut
        return self._preload_executor.submit(self.preload_blocks, block_table)

    def reconstruct_cache(
        self,
        block_table: BlockTable,
        promote_to_hot_cache: bool = True,
    ) -> list[Any] | None:
        """
        Reconstruct cache objects from paged SSD-stored block data.

        This method supports multiple cache types (KVCache, RotatingKVCache,
        ArraysCache) and uses stored type information for proper reconstruction.

        In paged SSD-only mode, this method:
        1. Loads block tensor data from paged SSD via PagedSSDCacheManager
        2. Gets cache type info from paged SSD metadata
        3. Concatenates tensors for each layer (or uses full state for non-sliceable)
        4. Creates appropriate cache objects for inference

        If some blocks cannot be loaded, this method will use only the valid
        prefix blocks and update block_table in-place.

        Args:
            block_table: BlockTable containing block IDs to reconstruct from.
                        Will be modified in-place if partial reconstruction.

        Returns:
            List of reconstructed cache objects (one per layer),
            or None if reconstruction fails completely
        """
        if not block_table or not block_table.block_ids:
            return None

        if not promote_to_hot_cache:
            logger.debug(
                "Reconstructing cache for %s without hot-cache promotion "
                "(memory pressure bypass)",
                block_table.request_id,
            )

        if not HAS_MLX:
            logger.warning("Cannot reconstruct cache: MLX not available")
            return None

        if self.paged_ssd_cache is None:
            logger.warning(
                "Cannot reconstruct cache: PagedSSDCacheManager not configured"
            )
            return None

        try:
            identity_stale = not self.paged_cache.is_current_table(block_table)
            if identity_stale:
                logger.warning(
                    "Discarding stale prefix reconstruction: request=%s generation=%d",
                    block_table.request_id,
                    block_table.generation,
                )

            # Collect cache data from valid blocks (stop at first invalid)
            all_block_data = []
            valid_block_count = 0
            valid_token_count = 0

            # Cache type information from blocks
            layer_cache_types = None
            first_block_meta_states = None  # meta_states from first block
            last_block_meta_states = (
                None  # meta_states from last block (for non-sliceable caches)
            )
            all_block_meta_states = []  # per-block meta_states for walk-back truncation

            for idx, block_id in enumerate(block_table.block_ids):
                if identity_stale:
                    break
                block = self.paged_cache.allocated_blocks.get(block_id)
                if not block:
                    logger.debug(
                        f"Block {block_id} not found, using {valid_block_count} "
                        f"valid blocks ({valid_token_count} tokens)"
                    )
                    break  # Stop at first missing block, use valid prefix

                # Load block data from paged SSD
                if block.block_hash is None:
                    logger.debug(
                        f"Block {block_id} has no block_hash, "
                        f"using {valid_block_count} valid blocks"
                    )
                    break  # Stop here, use valid prefix

                # Load with metadata for type information
                block_data, block_metadata = (
                    self.paged_ssd_cache.load_block_with_metadata(block.block_hash)
                )
                if not self.paged_cache.is_current_table(block_table):
                    identity_stale = True
                    break
                # Legacy claim-tracked-absent table (pre-#1983 flows,
                # tables assembled without record_block_claim): content
                # hash comparison has nothing to compare against, so
                # identity validation is the contract (main #1983 trio
                # behavior). Claim-tracked tables get the full
                # content-then-claim validation below.
                _has_claims = bool(
                    getattr(block_table, "block_hashes", None)
                    or getattr(block_table, "block_epochs", None)
                )
                if not _has_claims:
                    if not self.paged_cache.validate_table_block_claim(
                        block_table, idx, block
                    ):
                        break
                elif not self.paged_cache.validate_table_block(block_table, idx, block):
                    if not self.paged_cache.validate_table_block_claim(
                        block_table, idx, block
                    ):
                        break
                    identity_stale = True
                    logger.warning(
                        "Discarding changed prefix block: request=%s block=%d",
                        block_table.request_id,
                        block_id,
                    )
                    break
                if block_data is None:
                    logger.debug(
                        f"Failed to load block {block_id} from tiered cache, "
                        f"using {valid_block_count} valid blocks"
                    )
                    # Remove failed block from hash cache to prevent future false hits
                    if block.block_hash is not None:
                        self.paged_cache.cached_block_hash_to_block.pop(
                            block.block_hash, block.block_id
                        )
                        logger.debug(
                            f"Removed missing block {block_id} from hash cache"
                        )
                    break  # Stop here, use valid prefix

                # Validate model_name to prevent cross-model cache contamination
                if block_metadata:
                    block_model_name = block_metadata.get("model_name", "")
                    current_model_name = self.paged_cache.model_name

                    # If current model has a name, validate against block's model
                    if current_model_name:
                        if not block_model_name:
                            # Block was saved without model_name (old cache), skip it
                            logger.warning(
                                f"Block has no model_name (legacy cache), "
                                f"current model is '{current_model_name}'. Invalidating cache hit."
                            )
                            self._unlink_stale_ssd_block(block.block_hash)
                            break  # Stop here, don't use this block
                        elif block_model_name != current_model_name:
                            # Block is from a different model
                            logger.warning(
                                f"Cache model mismatch: block is for '{block_model_name}', "
                                f"current model is '{current_model_name}'. Invalidating cache hit."
                            )
                            self._unlink_stale_ssd_block(block.block_hash)
                            break  # Stop here, don't use this block

                    # Validate num_layers to catch cross-model cache issues
                    block_num_layers = block_metadata.get("num_layers", 0)
                    if (
                        getattr(self, "expected_num_layers", 0) > 0
                        and block_num_layers > 0
                    ):
                        if block_num_layers != self.expected_num_layers:
                            logger.warning(
                                f"Cache layer count mismatch: block has {block_num_layers} layers, "
                                f"expected {self.expected_num_layers}. Invalidating cache hit."
                            )
                            self._unlink_stale_ssd_block(block.block_hash)
                            break  # Stop here, don't use this block

                    # Validate block_size to prevent mismatched block re-use
                    block_bs = block_metadata.get("block_size", 0)
                    if block_bs > 0 and block_bs != self.block_size:
                        logger.warning(
                            f"Cache block_size mismatch: block has {block_bs}, "
                            f"expected {self.block_size}. Invalidating cache hit."
                        )
                        self._forget_incompatible_ssd_block(block.block_hash)
                        break  # Stop here, don't use this block

                # Extract type info from block metadata
                if block_metadata:
                    block_layer_cache_types = block_metadata.get("layer_cache_types")

                    if layer_cache_types is None:
                        layer_cache_types = block_layer_cache_types

                        # Validate first block against manager's expected
                        # layer signature (if set). This catches stale
                        # blocks from a prior model configuration.
                        if layer_cache_types is not None:
                            expected_types = getattr(
                                self.paged_ssd_cache,
                                "_expected_layer_cache_types",
                                None,
                            )
                            if isinstance(expected_types, (list, tuple)):
                                canonical_block = self._canonical_layer_cache_types(
                                    layer_cache_types
                                )
                                canonical_expected = self._canonical_layer_cache_types(
                                    expected_types
                                )
                                if canonical_block != canonical_expected:
                                    logger.warning(
                                        f"Cache layer signature mismatch: "
                                        f"block has {layer_cache_types}, "
                                        f"expected {expected_types}. "
                                        f"Invalidating cache hit."
                                    )
                                    self._forget_incompatible_ssd_block(
                                        block.block_hash
                                    )
                                    self.paged_cache.cached_block_hash_to_block.pop(
                                        block.block_hash, block.block_id
                                    )
                                    break
                    elif block_layer_cache_types is not None:
                        # Subsequent blocks must have compatible types.
                        # Canonical comparison tolerates wrapper renames, but
                        # P1-4 TQ collapse means canonical equality alone
                        # would silently merge a TurboQuant block with a raw
                        # fp16 block; refuse when TQ-ness differs per layer
                        # (packed marker state cannot concat with raw arrays).
                        canonical_first = self._canonical_layer_cache_types(
                            layer_cache_types
                        )
                        canonical_current = self._canonical_layer_cache_types(
                            block_layer_cache_types
                        )
                        tq_mismatch = len(layer_cache_types) != len(
                            block_layer_cache_types
                        ) or any(
                            self._is_turboquant_type(a) != self._is_turboquant_type(b)
                            for a, b in zip(layer_cache_types, block_layer_cache_types)
                        )
                        if canonical_first != canonical_current or tq_mismatch:
                            logger.info(
                                f"Block {block_id} layer_cache_types "
                                f"mismatch: {block_layer_cache_types} "
                                f"vs first block {layer_cache_types}. "
                                f"Truncating at block {valid_block_count}."
                            )
                            self._forget_incompatible_ssd_block(block.block_hash)
                            self.paged_cache.cached_block_hash_to_block.pop(
                                block.block_hash, block.block_id
                            )
                            break

                    # Track meta_states from first and last blocks
                    # Non-sliceable caches (RotatingKVCache) need last block's meta_state
                    block_layer_meta_states = block_metadata.get("layer_meta_states")
                    if first_block_meta_states is None:
                        first_block_meta_states = block_layer_meta_states
                    # Always update last to track the most recent
                    last_block_meta_states = block_layer_meta_states
                    all_block_meta_states.append(block_layer_meta_states)

                # Validate loaded data (pass cache types for hybrid models)
                if not self._validate_block_cache_data(block_data, layer_cache_types):
                    logger.debug(
                        f"Block {block_id} has invalid layer data from tiered cache, "
                        f"using {valid_block_count} valid blocks"
                    )
                    break  # Stop here, use valid prefix

                all_block_data.append(block_data)
                valid_block_count += 1
                valid_token_count += block.token_count

            # If we have fewer valid blocks than requested, update block_table
            if identity_stale or not self.paged_cache.is_current_table(block_table):
                if not self.paged_cache.is_current_table(block_table):
                    logger.warning(
                        "Discarding stale prefix reconstruction after load: request=%s",
                        block_table.request_id,
                    )
                self.paged_cache.release_table_for_eviction(block_table)
                self.paged_cache.detach_request_table(block_table.request_id)
                block_table.block_ids.clear()
                if hasattr(block_table, "block_hashes"):
                    block_table.block_hashes.clear()
                if hasattr(block_table, "block_epochs"):
                    block_table.block_epochs.clear()
                block_table.num_tokens = 0
                return None
            if valid_block_count < len(block_table.block_ids):
                claimed_blocks = len(block_table.block_ids)
                claimed_tokens = block_table.num_tokens
                self.paged_cache.truncate_table_for_eviction(
                    block_table, valid_block_count, valid_token_count
                )
                if valid_block_count == 0:
                    # #2188: a prefix match with no resident block data means
                    # the hot cache cap is below the prompt working set —
                    # surface it instead of silently falling back to a full
                    # re-prefill.
                    logger.warning(
                        "Prefix match for %s has no resident block data "
                        "(0/%d blocks loaded, %d tokens recomputed); hot "
                        "cache cap likely below prompt working set",
                        block_table.request_id,
                        claimed_blocks,
                        claimed_tokens,
                    )
                    return None

                logger.info(
                    f"Partial cache reconstruction: {valid_block_count}/"
                    f"{len(all_block_data)} loaded blocks, "
                    f"{valid_token_count} tokens"
                )

            if not all_block_data:
                return None

            # Get number of layers from first block
            num_layers = len(all_block_data[0])
            if num_layers == 0:
                return None

            # --- Pre-scan: walk-back truncation for non-sliceable caches ---
            # If the last loaded block has a placeholder for any non-sliceable
            # layer (ArraysCache/RotatingKVCache/non-sliceable CacheList), walk
            # backwards to find the latest block where ALL such layers carry
            # real state. This recovers intermediate blocks from multi-turn
            # conversations instead of rejecting the entire cache.
            if all_block_data and layer_cache_types:
                trunc_idx = self._find_walk_back_truncation_point(
                    all_block_data, layer_cache_types
                )
                if trunc_idx is not None:
                    new_count = trunc_idx + 1
                    dropped_count = len(all_block_data) - new_count

                    # Release only verified claims from the dropped tail.
                    self.paged_cache.truncate_table_for_eviction(
                        block_table, new_count, block_table.num_tokens
                    )

                    # Truncate data structures
                    all_block_data = all_block_data[:new_count]
                    valid_token_count = sum(
                        self.paged_cache.allocated_blocks[bid].token_count
                        for bid in block_table.block_ids
                        if bid in self.paged_cache.allocated_blocks
                    )
                    block_table.num_tokens = valid_token_count

                    # Update meta_states to the truncation-point block
                    if trunc_idx < len(all_block_meta_states):
                        last_block_meta_states = all_block_meta_states[trunc_idx]

                    logger.info(
                        f"Walk-back truncation: dropped {dropped_count} trailing "
                        f"block(s) with placeholder non-sliceable state, keeping "
                        f"{new_count} block(s) ({valid_token_count} tokens)"
                    )

            # Build model cache config if we have type info
            model_cache_config = None
            if layer_cache_types and len(layer_cache_types) == num_layers:
                model_cache_config = ModelCacheConfig.from_type_list(
                    layer_cache_types, model_name=""
                )

            # Reconstruct caches for each layer
            reconstructed_caches = []

            for layer_idx in range(num_layers):
                # Determine cache type for this layer
                cache_type_name = "KVCache"
                if layer_cache_types and layer_idx < len(layer_cache_types):
                    cache_type_name = layer_cache_types[layer_idx]

                handler = CacheTypeRegistry.get_handler_by_class_name(cache_type_name)

                # === CacheList: dedicated branch (before standard 2-tuple unpack) ===
                if cache_type_name == "CacheList":
                    last_block_layer_data = all_block_data[-1][layer_idx]

                    # Placeholder detection (partial match → reject for
                    # non-sliceable CacheList, e.g. containing ArraysCache)
                    if (
                        isinstance(last_block_layer_data, tuple)
                        and len(last_block_layer_data) == 2
                        and hasattr(last_block_layer_data[0], "shape")
                        and last_block_layer_data[0].shape == (1,)
                    ):
                        logger.info(
                            f"CacheList layer {layer_idx}: partial prefix match "
                            f"detected (placeholder). Rejecting cache."
                        )
                        return None

                    # Each sub_state in block_data may be either:
                    # - a legacy 2-tuple ``(keys, values)``, or
                    # - an ``('__nstate__', class_name, [elements])`` marker
                    #   emitted by the N-tuple-aware extract path (preserves
                    #   PoolingCache's full 3-tuple state).
                    # _sub_state_elements normalizes both to a raw element
                    # list so downstream concat / unpack does not have to
                    # branch on marker shape.
                    def _sub_state_elements(sub_state):
                        if (
                            isinstance(sub_state, tuple)
                            and len(sub_state) >= 3
                            and isinstance(sub_state[0], str)
                            and sub_state[0] == "__nstate__"
                        ):
                            return list(sub_state[2])
                        if isinstance(sub_state, (list, tuple)) and len(sub_state) >= 1:
                            return list(sub_state)
                        return None

                    # Collect CacheList data from all blocks that have List[sub_state]
                    cl_block_data = []
                    for block_data in all_block_data:
                        bd = block_data[layer_idx]
                        if isinstance(bd, list) and all(
                            _sub_state_elements(t) is not None for t in bd
                        ):
                            cl_block_data.append(bd)

                    if not cl_block_data:
                        logger.error(
                            f"CacheList layer {layer_idx}: no valid block data found"
                        )
                        return None

                    # Determine sub-cache count from first valid block
                    num_sub_caches = len(cl_block_data[0])

                    # Per-sub-cache class dispatch: sliceable sub-caches
                    # (KVCache) concatenate per-block slices into the full
                    # sequence; non-sliceable sub-caches (RotatingKVCache,
                    # PoolingCache, ArraysCache, BatchPoolingCache) keep
                    # the last block's full state, since each saved block
                    # already snapshots the cache up to its boundary.
                    sub_class_names_for_layer: list[str] = []
                    if (
                        last_block_meta_states
                        and layer_idx < len(last_block_meta_states)
                        and isinstance(last_block_meta_states[layer_idx], (list, tuple))
                        and len(last_block_meta_states[layer_idx]) >= 1
                        and isinstance(
                            last_block_meta_states[layer_idx][0], (list, tuple)
                        )
                    ):
                        sub_class_names_for_layer = list(
                            last_block_meta_states[layer_idx][0]
                        )

                    NON_SLICEABLE_SUB_CLASSES = {
                        "RotatingKVCache",
                        "PoolingCache",
                        "ArraysCache",
                        "BatchPoolingCache",
                        "BatchRotatingKVCache",
                    }

                    if len(cl_block_data) > 1:
                        # Per-block storage: concatenate sliceable sub-caches
                        # element-wise; pick last block for non-sliceable.
                        concatenated_sub_states = []
                        for j in range(num_sub_caches):
                            sub_class = (
                                sub_class_names_for_layer[j]
                                if j < len(sub_class_names_for_layer)
                                else ""
                            )
                            if sub_class in NON_SLICEABLE_SUB_CLASSES:
                                # Each saved block already snapshots the
                                # full state at its boundary — pick the
                                # last block, which corresponds to the
                                # latest boundary of the matched prefix.
                                concatenated_sub_states.append(
                                    tuple(_sub_state_elements(cl_block_data[-1][j]))
                                )
                                continue
                            per_block_elements = [
                                _sub_state_elements(bd[j]) for bd in cl_block_data
                            ]
                            num_elems = len(per_block_elements[-1])
                            cat_elements = []
                            for k in range(num_elems):
                                # Concat sequence-axis tensors; non-sequence
                                # elements (axis-2 mismatch or scalars) take
                                # the last block's value.
                                column = [pb[k] for pb in per_block_elements]
                                first = column[0]
                                if (
                                    hasattr(first, "shape")
                                    and len(first.shape) >= 3
                                    and all(
                                        hasattr(c, "shape")
                                        and c.shape[:2] == first.shape[:2]
                                        for c in column
                                    )
                                ):
                                    if any(d == 0 for d in first.shape):
                                        shape = list(first.shape)
                                        shape[2] = sum(c.shape[2] for c in column)
                                        cat_elements.append(mx.zeros(tuple(shape)))
                                    else:
                                        cat_elements.append(
                                            mx.concatenate(column, axis=2)
                                        )
                                else:
                                    cat_elements.append(column[-1])
                            concatenated_sub_states.append(tuple(cat_elements))
                    else:
                        # Single block: unwrap markers to raw tuples so the
                        # downstream handler.reconstruct_cache → sub_handler.
                        # deserialize_state pipeline sees uniform N-tuples.
                        concatenated_sub_states = [
                            tuple(_sub_state_elements(s)) for s in cl_block_data[0]
                        ]

                    # Build meta_state with correct offsets for reconstructed
                    # sequence length (may differ from original if partial match)
                    meta_state = None
                    if last_block_meta_states and layer_idx < len(
                        last_block_meta_states
                    ):
                        meta_state = last_block_meta_states[layer_idx]

                    if (
                        meta_state
                        and isinstance(meta_state, (list, tuple))
                        and len(meta_state) >= 2
                    ):
                        # Adjust sub-cache offsets to actual concatenated seq_len.
                        # Sliceable sub-caches (KVCache) need offset replaced
                        # with the post-concat seq_len. Non-sliceable
                        # sub-caches (RotatingKVCache, PoolingCache, ...)
                        # keep their last-block meta intact — the sliding
                        # window offset / pool length already encode the
                        # boundary state from the original snapshot.
                        class_names = meta_state[0]
                        adjusted_sub_metas = []
                        for j in range(num_sub_caches):
                            orig_sub_meta = (
                                meta_state[1][j] if j < len(meta_state[1]) else ""
                            )
                            sub_class = (
                                sub_class_names_for_layer[j]
                                if j < len(sub_class_names_for_layer)
                                else ""
                            )
                            if sub_class in NON_SLICEABLE_SUB_CLASSES:
                                adjusted_sub_metas.append(
                                    orig_sub_meta if orig_sub_meta else ""
                                )
                                continue
                            sub_elements = concatenated_sub_states[j]
                            actual_seq_len = None
                            if (
                                sub_elements
                                and len(sub_elements) > 0
                                and hasattr(sub_elements[0], "shape")
                                and len(sub_elements[0].shape) >= 3
                            ):
                                actual_seq_len = sub_elements[0].shape[2]
                            if (
                                actual_seq_len is not None
                                and isinstance(orig_sub_meta, (list, tuple))
                                and len(orig_sub_meta) > 0
                            ):
                                adjusted_sub_metas.append(
                                    (actual_seq_len,) + tuple(orig_sub_meta[1:])
                                )
                            else:
                                adjusted_sub_metas.append(
                                    orig_sub_meta if orig_sub_meta else ""
                                )
                        meta_state = (class_names, adjusted_sub_metas)

                    cache = handler.reconstruct_cache(
                        {"sub_states": concatenated_sub_states}, meta_state
                    )
                    if cache is None:
                        logger.error(
                            f"CacheList layer {layer_idx}: reconstruction failed"
                        )
                        return None
                    reconstructed_caches.append(cache)
                    continue

                # === TurboQuantKVCache: concat NamedTuple states, reconstruct ===
                if self._is_turboquant_type(cache_type_name):
                    from ..turboquant_kv import _concat_state

                    key_states, value_states = [], []
                    for block_data in all_block_data:
                        if layer_idx >= len(block_data):
                            continue
                        bd = block_data[layer_idx]
                        if isinstance(bd, tuple) and len(bd) == 2:
                            if isinstance(bd[0], str) and bd[0] == "__turboquant_v2__":
                                ks, vs = bd[1]
                            else:
                                ks, vs = bd
                            key_states.append(ks)
                            value_states.append(vs)
                    if not key_states:
                        logger.debug(f"TQ layer {layer_idx}: no block data")
                        return None

                    # Blocks written under different TQ codecs (v4 4-bit
                    # keys vs k8v4 8-bit keys) carry different packed
                    # widths; concatenating them crashes with a shape
                    # mismatch. Refuse the restore instead - the request
                    # falls back to a full recompute.
                    def _tq_state_sig(s):
                        if hasattr(s, "_state"):
                            s = s._state
                        if hasattr(s, "indices"):
                            return ("tq", tuple(s.indices.shape))
                        if hasattr(s, "shape"):
                            return ("raw", tuple(s.shape))
                        return ("other",)

                    key_sigs = {_tq_state_sig(s) for s in key_states}
                    val_sigs = {_tq_state_sig(s) for s in value_states}
                    if len(key_sigs) > 1 or len(val_sigs) > 1:
                        logger.warning(
                            "TQ layer %d: mixed packed-state widths %s/%s "
                            "across blocks - refusing restore",
                            layer_idx,
                            sorted(key_sigs),
                            sorted(val_sigs),
                        )
                        return None
                    # Concatenate along token dimension
                    cat_ks = key_states[0]
                    for s in key_states[1:]:
                        cat_ks = _concat_state(cat_ks, s)
                    cat_vs = value_states[0]
                    for s in value_states[1:]:
                        cat_vs = _concat_state(cat_vs, s)
                    try:
                        from mlx_lm.models.cache import KVCache

                        from ..turboquant_kv import rebuild_dequantized_kv

                        tq_bits = 4.0
                        tq_seed = 0
                        ms = None
                        if first_block_meta_states and layer_idx < len(
                            first_block_meta_states
                        ):
                            ms = first_block_meta_states[layer_idx]
                        if isinstance(ms, (list, tuple)) and len(ms) >= 3:
                            tq_bits = float(ms[1])
                            tq_seed = int(ms[2])
                        # Dequantize back to fp16 KVCache for merge compatibility.
                        # TQ will be re-applied at decode start (lazy quantization).
                        # The class must match the stored packing: k8v4 keys
                        # are 8-bit, a plain TurboQuantKVCache would rebuild
                        # codecs at 4-bit and dequantize keys at 2x width.
                        keys, values = rebuild_dequantized_kv(
                            cache_type_name, cat_ks, cat_vs, tq_bits, tq_seed
                        )
                        cache = KVCache()
                        cache.keys = keys
                        cache.values = values
                        cache.offset = keys.shape[2]
                        reconstructed_caches.append(cache)
                    except Exception as e:
                        logger.error(
                            f"TQ layer {layer_idx}: reconstruction failed: {e}"
                        )
                        return None
                    continue

                # Detect N-tuple state (__nstate__ marker) from the latest
                # non-placeholder block (leading blocks for non-sliceable
                # caches like Inkling-2 ArraysCache carry 2-tuple placeholders).
                _is_nstate = False
                _nstate_axis_names = []
                for block_data in reversed(all_block_data):
                    if layer_idx < len(block_data):
                        layer_entry = block_data[layer_idx]
                        if (
                            isinstance(layer_entry, tuple)
                            and len(layer_entry) >= 3
                            and isinstance(layer_entry[0], str)
                            and layer_entry[0] == "__nstate__"
                        ):
                            _is_nstate = True
                            axis_info = handler.get_state_axis_info()
                            _nstate_axis_names = [a.name for a in axis_info]
                            break
                        if not self._is_placeholder_state(layer_entry):
                            break

                layer_states = []
                for block_data in all_block_data:
                    if layer_idx < len(block_data):
                        layer_entry = block_data[layer_idx]
                        if _is_nstate and (
                            isinstance(layer_entry, tuple)
                            and len(layer_entry) >= 3
                            and isinstance(layer_entry[0], str)
                            and layer_entry[0] == "__nstate__"
                        ):
                            elements = list(layer_entry[2])
                            state_dict = {"cache_type": cache_type_name}
                            for k, name in enumerate(_nstate_axis_names):
                                if k < len(elements):
                                    state_dict[name] = elements[k]
                            state_dict["states"] = tuple(elements)
                            if all(
                                elements[i] is not None
                                for i in range(min(2, len(elements)))
                            ):
                                layer_states.append(state_dict)
                        elif (
                            isinstance(layer_entry, (list, tuple))
                            and len(layer_entry) >= 2
                        ):
                            keys_slice, values_slice = layer_entry[0], layer_entry[1]
                            if keys_slice is not None and values_slice is not None:
                                layer_states.append(
                                    {
                                        "keys": keys_slice,
                                        "values": values_slice,
                                    }
                                )

                if not layer_states:
                    logger.debug(
                        f"Layer {layer_idx} has no data, cannot reconstruct cache"
                    )
                    return None

                # Get meta_state for this layer based on cache type
                meta_state = None
                if not handler.supports_block_slicing:
                    # Non-sliceable caches (RotatingKVCache, ArraysCache): use LAST block's meta_state
                    # because we use the last block's data (layer_states[-1])
                    if last_block_meta_states and layer_idx < len(
                        last_block_meta_states
                    ):
                        meta_state = last_block_meta_states[layer_idx]
                else:
                    # Sliceable caches (KVCache): first block's meta_state is fine
                    if first_block_meta_states and layer_idx < len(
                        first_block_meta_states
                    ):
                        meta_state = first_block_meta_states[layer_idx]

                # Reconstruct using appropriate handler
                if handler.supports_block_slicing:
                    # Standard concatenation for KVCache
                    concat_state = handler.concatenate_states(layer_states)
                    cache = handler.reconstruct_cache(concat_state, meta_state)
                else:
                    # Non-sliceable cache: use latest state
                    # States were stored as full state, use last one
                    latest = layer_states[-1]
                    latest_keys = latest.get("keys")
                    latest_values = latest.get("values")

                    if cache_type_name == "RotatingKVCache":
                        # RotatingKVCache: strict last-block restore.
                        # If the last matched block is a placeholder, we only
                        # had a partial prefix hit and must reject.
                        if hasattr(latest_keys, "shape") and latest_keys.shape == (1,):
                            logger.info(
                                f"RotatingKVCache layer {layer_idx}: partial prefix "
                                f"match detected (placeholder in last matched "
                                f"block). Rejecting cache to prevent stale "
                                f"sliding-window state."
                            )
                            return None

                        latest_state = {
                            "keys": latest_keys,
                            "values": latest_values,
                            "meta_state": meta_state,
                        }
                        cache = handler.reconstruct_cache(latest_state, meta_state)
                    elif _is_nstate:
                        # N-tuple non-sliceable cache (e.g. PoolingCache
                        # with 3 elements, MiniMaxM3BatchKVCache with 5).
                        # Pass all named elements to the handler.
                        nstate_elements = latest.get("states")
                        if nstate_elements is not None:
                            latest_state = dict(latest)
                            cache = handler.reconstruct_cache(latest_state, meta_state)
                        else:
                            logger.debug(
                                f"N-tuple layer {layer_idx}: no states in "
                                f"last block data"
                            )
                            return None
                    else:
                        # ArraysCache/MambaCache: detect placeholder from
                        # last-block-only storage. If the last matched block
                        # has placeholder shape (1,), this is a partial prefix
                        # match — the real state lives in a later block that
                        # was not matched. We must reject the entire cache
                        # because GDN recurrent state cannot be partially
                        # reconstructed.
                        if hasattr(latest_keys, "shape") and latest_keys.shape == (1,):
                            logger.info(
                                f"ArraysCache layer {layer_idx}: partial prefix "
                                f"match detected (placeholder in last matched "
                                f"block). Rejecting cache to prevent stale GDN "
                                f"state. Request will reprocess from scratch."
                            )
                            return None

                        # Exact match: last block has full state
                        latest_state = {
                            "states": [latest_keys, latest_values],
                        }
                        # Pass token_count for proper SizedArraysCache wrapping
                        cache = handler.reconstruct_cache(
                            latest_state,
                            meta_state,
                            token_count=valid_token_count,
                        )

                if cache is None:
                    # Fallback to simple KVCache reconstruction
                    cache = self._fallback_reconstruct_layer(
                        layer_states, cache_type_name
                    )

                if cache is None:
                    logger.debug(
                        f"Layer {layer_idx}: failed to reconstruct {cache_type_name}"
                    )
                    return None

                reconstructed_caches.append(cache)

            if not reconstructed_caches:
                return None

            # Verify all layers were reconstructed
            if len(reconstructed_caches) != num_layers:
                logger.warning(
                    f"Incomplete cache reconstruction: got {len(reconstructed_caches)} "
                    f"layers, expected {num_layers}"
                )
                return None

            # Verify KVCache offset consistency across KVCache-typed layers.
            # All KVCache layers must have the same offset (they process
            # the same tokens). A mismatch causes broadcast_shapes errors
            # when the model creates a single attention mask from one layer
            # and applies it to all attention layers.
            # NOTE: only check layers explicitly typed as 'KVCache'.
            # RotatingKVCache also has 'offset' but its meaning differs
            # (total tokens ever processed, not buffer size), so mixing
            # them would produce false positives.
            if layer_cache_types:
                kv_offsets = set()
                for idx, c in enumerate(reconstructed_caches):
                    if (
                        idx < len(layer_cache_types)
                        and layer_cache_types[idx] == "KVCache"
                        and hasattr(c, "offset")
                        and isinstance(getattr(c, "offset", None), int)
                    ):
                        kv_offsets.add(c.offset)
                if len(kv_offsets) > 1:
                    logger.warning(
                        f"KVCache offset inconsistency after reconstruction: "
                        f"{kv_offsets}. Rejecting cache to prevent "
                        f"broadcast_shapes errors."
                    )
                    return None

            logger.debug(
                f"Reconstructed cache from tiered cache: {len(reconstructed_caches)} layers, "
                f"{block_table.num_tokens} tokens from {len(block_table.block_ids)} blocks"
            )

            return reconstructed_caches

        except Exception as e:
            logger.warning(f"Failed to reconstruct cache: {e}")
            import traceback

            logger.debug(traceback.format_exc())
            return None

    def _fallback_reconstruct_layer(
        self,
        layer_states: list[dict[str, Any]],
        cache_type_name: str,
    ) -> Any | None:
        """
        Fallback layer reconstruction when handler fails.

        Args:
            layer_states: List of state dicts with 'keys' and 'values'
            cache_type_name: Name of the cache type

        Returns:
            Reconstructed cache object or None
        """
        try:
            # Collect keys and values
            layer_keys = [s["keys"] for s in layer_states if s.get("keys") is not None]
            layer_values = [
                s["values"] for s in layer_states if s.get("values") is not None
            ]

            if not layer_keys or not layer_values:
                return None

            # Try to concatenate (works for 4D KV caches)
            try:
                concat_keys = mx.concatenate(layer_keys, axis=2)
                concat_values = mx.concatenate(layer_values, axis=2)
            except Exception:
                # If concatenation fails, might be 3D tensors
                try:
                    concat_keys = mx.concatenate(layer_keys, axis=1)
                    concat_values = mx.concatenate(layer_values, axis=1)
                except Exception:
                    # Last resort: use the newest block state only.
                    # Audit 1019 L20: this silently discarded every earlier
                    # block, so a shape mismatch produced a truncated cache
                    # with no signal. Warn with the offending shapes.
                    shapes = [tuple(k.shape) for k in layer_keys]
                    logger.warning(
                        "prefix_cache: fallback reconstruct could not concat "
                        "%d block states for %s (shapes=%s, mismatched=%s); "
                        "using the last block only — cached prefix truncated",
                        len(layer_keys),
                        cache_type_name,
                        shapes[:4],
                        len(set(shapes)) > 1,
                    )
                    concat_keys = layer_keys[-1]
                    concat_values = layer_values[-1]

            # Create appropriate cache object
            try:
                from mlx_lm.models.cache import KVCache

                cache = KVCache()
                cache.keys = concat_keys
                cache.values = concat_values
                if len(concat_keys.shape) >= 3:
                    cache.offset = (
                        concat_keys.shape[2]
                        if len(concat_keys.shape) == 4
                        else concat_keys.shape[1]
                    )
                else:
                    cache.offset = 0
                return cache
            except ImportError:
                # Simple fallback
                class SimpleKVCache:
                    def __init__(self, keys, values):
                        self.keys = keys
                        self.values = values
                        self.offset = keys.shape[2] if len(keys.shape) >= 3 else 0

                    @property
                    def state(self):
                        return (self.keys, self.values)

                return SimpleKVCache(concat_keys, concat_values)

        except Exception as e:
            logger.debug(f"Fallback reconstruction failed: {e}")
            return None

    def _find_kv_shape_ref(
        self,
        all_block_data: list[list[tuple[Any, Any]]],
        layer_cache_types: list[str] | None = None,
    ) -> tuple[int, int] | None:
        """Find (kv_heads, head_dim) from a KVCache layer's stored data.

        Used to create zero-length RotatingKVCache tensors with the correct shape.

        Args:
            all_block_data: All loaded block data
            layer_cache_types: Per-layer cache type names

        Returns:
            (kv_heads, head_dim) tuple, or None if not found
        """
        if not all_block_data:
            return None

        for layer_idx, layer_data in enumerate(all_block_data[0]):
            # Skip non-KVCache layers
            if layer_cache_types and layer_idx < len(layer_cache_types):
                if layer_cache_types[layer_idx] != "KVCache":
                    continue
            # Guard against non-tuple formats (CacheList stores List[Tuple])
            if not isinstance(layer_data, tuple) or len(layer_data) != 2:
                continue
            keys, _ = layer_data
            if hasattr(keys, "shape") and len(keys.shape) == 4:
                return (keys.shape[1], keys.shape[3])

        return None

    def _create_empty_rotating_cache(
        self,
        meta_state: tuple | None = None,
        kvcache_offset: int = 0,
        kv_shape_ref: tuple[int, int] | None = None,
    ) -> Any | None:
        """
        Create an empty RotatingKVCache for partial prefix restore.

        Creates a RotatingKVCache with zero-length keys/values (not None) and
        offset matching the KVCache layers. This ensures:
        1. mlx-lm's empty() returns False → Continuation mode (not Fresh Start)
        2. Position IDs (RoPE) are correct for all layers
        3. The merge creates a zero-length buffer (not zero-filled) so that
            no phantom attention positions exist during window padding reprocessing

        Uses PrefillReadyRotatingKVCache (clamped size() by buffer length)
        so BatchRotatingKVCache.merge() never reads beyond the actual buffer
        and never sees zero-padded positions as valid attention keys.

        Args:
            meta_state: RotatingKVCache meta_state tuple (keep, max_size, offset, _idx).
            kvcache_offset: Offset to match KVCache layers (= restored token count).
            kv_shape_ref: (kv_heads, head_dim) from a KVCache layer for tensor shape.

        Returns:
            RotatingKVCache with zero-length keys/values, or None on failure.
        """
        if meta_state and len(meta_state) >= 2:
            keep = int(meta_state[0])
            max_size = int(meta_state[1])
        else:
            logger.warning(
                "Cannot create empty RotatingKVCache: meta_state missing or incomplete"
            )
            return None

        cache = PrefillReadyRotatingKVCache(max_size=max_size, keep=keep)
        cache.offset = kvcache_offset

        # Set zero-length keys/values so empty() returns False.
        # This prevents mlx-lm from entering Fresh Start mode which
        # would discard all cached KVCache data.
        if kv_shape_ref and HAS_MLX:
            kv_heads, head_dim = kv_shape_ref
            cache.keys = mx.zeros((1, kv_heads, 0, head_dim))
            cache.values = mx.zeros((1, kv_heads, 0, head_dim))
            cache._idx = 0
            logger.debug(
                f"Created empty RotatingKVCache: max_size={max_size}, keep={keep}, "
                f"offset={kvcache_offset}, kv_heads={kv_heads}, head_dim={head_dim}"
            )
        else:
            logger.debug(
                f"Created empty RotatingKVCache: max_size={max_size}, keep={keep} "
                f"(no shape ref, keys=None)"
            )

        return cache

    def _validate_block_cache_data(
        self,
        cache_data: list[tuple[Any, Any]],
        layer_cache_types: list[str] | None = None,
    ) -> bool:
        """
        Validate that block's cache_data has valid data for all layers.

        A block's cache_data is a list of (keys, values) tuples, one per layer.
        This validates that:
        1. cache_data is not empty
        2. Each layer has non-None keys and values
        3. Each layer has consistent shapes (for sliceable cache types)

        Args:
            cache_data: List of (keys, values) tuples from a block
            layer_cache_types: Optional list of cache type names per layer.
                ArraysCache layers are excluded from seq_len consistency check.

        Returns:
            True if valid, False otherwise
        """
        if not cache_data:
            return False

        # Cache types that don't support block slicing (have different shapes)
        # ArraysCache: generic array cache used by some hybrid models (e.g., Qwen3-Next)
        # RotatingKVCache: uses circular buffer with fixed max_size, cannot be sliced
        # CacheList: composite cache with List[Tuple] format, not (keys, values) tuple
        non_sliceable_types = {"ArraysCache", "RotatingKVCache", "CacheList"}

        expected_seq_len = None

        for layer_idx, layer_data in enumerate(cache_data):
            try:
                # Determine cache type first to handle CacheList before tuple unpack
                cache_type = None
                if layer_cache_types and layer_idx < len(layer_cache_types):
                    cache_type = layer_cache_types[layer_idx]

                # CacheList: sub-cache list format, skip standard (keys, values) unpacking
                if cache_type == "CacheList":
                    # CacheList data is either List[Tuple] (last block) or Tuple (placeholder)
                    if isinstance(layer_data, list):
                        continue  # Sub-cache list — valid
                    # Fall through to standard check for placeholder (zeros tuple)

                # N-tuple state marker: ("__nstate__", class_name, [elements])
                if (
                    isinstance(layer_data, (list, tuple))
                    and len(layer_data) >= 3
                    and isinstance(layer_data[0], str)
                    and layer_data[0] == "__nstate__"
                ):
                    # Validate all elements are non-None
                    elements = layer_data[2] if len(layer_data) > 2 else []
                    if any(e is None for e in elements[:2]):
                        logger.debug(
                            f"Block validation failed: layer {layer_idx} "
                            f"__nstate__ has None in first 2 elements"
                        )
                        return False
                    # Non-sliceable layers (e.g. Inkling2's sliding-window
                    # ArraysCache, whose first element is the full key window)
                    # carry whole-state tensors whose length is unrelated to
                    # the block's token span. Comparing them against the
                    # sliceable KV layers rejected every state-bearing block
                    # and left hybrid prefix caches write-only.
                    if cache_type in non_sliceable_types:
                        continue
                    # Check seq_len on first element (keys)
                    first_elem = elements[0] if elements else None
                    if hasattr(first_elem, "shape") and len(first_elem.shape) >= 3:
                        seq_len = first_elem.shape[2]
                        if expected_seq_len is None:
                            expected_seq_len = seq_len
                        elif seq_len != expected_seq_len:
                            logger.debug(
                                f"Block validation failed: layer {layer_idx} "
                                f"seq_len {seq_len}, expected {expected_seq_len}"
                            )
                            return False
                    continue

                # N-tuple raw state (e.g. MiniMaxM3KVCache with 3+ elements)
                if isinstance(layer_data, (list, tuple)) and len(layer_data) > 2:
                    # Not a __nstate__ marker — raw N-tuple from cache.state
                    # Validate first two elements (keys, values) are non-None
                    if layer_data[0] is None or layer_data[1] is None:
                        logger.debug(
                            f"Block validation failed: layer {layer_idx} "
                            f"N-tuple has None keys/values"
                        )
                        return False
                    if cache_type in non_sliceable_types:
                        continue
                    first_elem = layer_data[0]
                    if hasattr(first_elem, "shape") and len(first_elem.shape) >= 3:
                        seq_len = first_elem.shape[2]
                        if expected_seq_len is None:
                            expected_seq_len = seq_len
                        elif seq_len != expected_seq_len:
                            logger.debug(
                                f"Block validation failed: layer {layer_idx} "
                                f"seq_len {seq_len}, expected {expected_seq_len}"
                            )
                            return False
                    continue

                keys, values = layer_data

                # Check for None
                if keys is None or values is None:
                    logger.debug(
                        f"Block validation failed: layer {layer_idx} has None keys/values"
                    )
                    return False

                # Skip seq_len check for non-sliceable types (e.g., ArraysCache, RotatingKVCache)
                # This includes placeholder entries (1D tensors from non-last blocks)
                # used by the last-block-only RotatingKVCache storage strategy
                if cache_type in non_sliceable_types:
                    continue

                # Check shape consistency for sliceable types (KVCache, RotatingKVCache)
                if hasattr(keys, "shape") and len(keys.shape) >= 3:
                    seq_len = keys.shape[2]
                    if expected_seq_len is None:
                        expected_seq_len = seq_len
                    elif seq_len != expected_seq_len:
                        logger.debug(
                            f"Block validation failed: layer {layer_idx} has "
                            f"seq_len {seq_len}, expected {expected_seq_len}"
                        )
                        return False
            except (TypeError, ValueError) as e:
                logger.debug(f"Block validation failed: layer {layer_idx} error: {e}")
                return False

        return True

    def _find_best_prefix_match(
        self,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> tuple[int, tuple[int, ...], int] | None:
        """Find best matching prefix in the index."""
        best_match = None

        if self.block_size <= 0 or not tokens:
            return None

        parent_hash = b""
        prefix_len = 0
        num_blocks = 0

        with self._cache_lock:
            for start in range(0, len(tokens), self.block_size):
                end = min(start + self.block_size, len(tokens))
                block_tokens = tokens[start:end]
                if not block_tokens:
                    break

                parent_hash = compute_block_hash(
                    parent_hash,
                    block_tokens,
                    extra_keys=extra_keys,
                    model_name=self.paged_cache.model_name,
                    cache_namespace=cache_namespace,
                )
                prefix_len += len(block_tokens)
                num_blocks += 1

                # Audit L18: the old ``prefix_len > best_len`` was always
                # true (best_len was assigned prefix_len at the end of every
                # iteration). Walk order is strictly increasing, so the last
                # match is the longest prefix — just overwrite.
                entry = self._prefix_index.get(parent_hash)
                if entry and entry[0] == prefix_len:
                    best_match = entry

        return best_match

    def _on_block_freed(self, block_id: int) -> None:
        # PagedCacheManager invalidated a block's content (hash cleared, block
        # returned to free pool). Strip every _prefix_index entry that references
        # this block_id so fetch_cache does not treat the reallocated block_id
        # as a valid KV pointer -> wrong KV (#808 P0).
        with self._cache_lock:
            hashes = self._block_id_to_hashes.pop(block_id, None)
            if not hashes:
                return
            for bh in hashes:
                self._prefix_index.pop(bh, None)
            stale_reservations = []
            invalidated_hashes = []
            for reservation, owned_hashes in self._radix_prefix_hashes.items():
                if any(bh in hashes for bh in owned_hashes):
                    stale_reservations.append(reservation)
                    invalidated_hashes.extend(owned_hashes)
            forest = getattr(self, "radix_forest", None)
            for reservation in stale_reservations:
                self._radix_prefix_hashes.pop(reservation, None)
                if forest is not None:
                    forest.release(reservation)
            for bh in invalidated_hashes:
                self._prefix_index.pop(bh, None)
                for block_id in self._block_id_to_hashes:
                    self._block_id_to_hashes[block_id].discard(bh)
            logger.debug(
                "BlockAwarePrefixCache detached freed block %d from %d index entries",
                block_id,
                len(hashes),
            )

    def _update_prefix_index(
        self,
        tokens: list[int],
        block_ids: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> None:
        """Update prefix index with new token sequence."""
        # Index prefixes using chain hashes (avoid O(n^2) full-prefix hashing).
        parent_hash = b""
        prefix_len = 0
        reservation_key = self._radix_reservation_key(
            tokens, extra_keys, cache_namespace
        )
        inserted_hashes = []

        with self._cache_lock:
            for i, block_id in enumerate(block_ids):
                start = i * self.block_size
                end = min(start + self.block_size, len(tokens))
                block_tokens = tokens[start:end]
                if not block_tokens:
                    break

                block = self.paged_cache.allocated_blocks.get(block_id)
                block_hash = block.block_hash if block is not None else None
                if block_hash is None:
                    block_hash = compute_block_hash(
                        parent_hash,
                        block_tokens,
                        extra_keys=extra_keys,
                        model_name=self.paged_cache.model_name,
                        cache_namespace=cache_namespace,
                    )
                    if block is not None:
                        block.block_hash = block_hash

                parent_hash = block_hash
                prefix_len += len(block_tokens)
                self._prefix_index[block_hash] = (
                    prefix_len,
                    tuple(block_ids[: i + 1]),
                    i + 1,
                )
                self._block_id_to_hashes.setdefault(block_id, set()).add(block_hash)
                inserted_hashes.append(block_hash)
            if getattr(self, "radix_forest", None) is not None:
                self._radix_prefix_hashes[reservation_key] = tuple(inserted_hashes)

    def get_stats(self) -> PrefixCacheStats:
        """
        Get cache statistics.

        Returns:
            PrefixCacheStats with cache metrics.
        """
        return PrefixCacheStats(
            hits=self._hits,
            misses=self._misses,
            evictions=self.paged_cache.stats.evictions,
            tokens_saved=self._tokens_saved,
            partial_block_skips=self._partial_block_skips,
            partial_tokens_skipped=self._partial_tokens_skipped,
            block_size=self.block_size,
            last_partial_tokens_skipped=self._last_partial_tokens_skipped,
            last_tokens_to_next_block=self._last_tokens_to_next_block,
            tokens_matched_total=self._tokens_matched_total,
            tokens_requested_total=self._tokens_requested_total,
        )

    def get_stats_snapshot(self) -> dict[str, Any]:
        return self._get_stats_dict(snapshot=True)

    def get_stats_dict(self) -> dict[str, Any]:
        return self._get_stats_dict(snapshot=False)

    def _get_stats_dict(self, *, snapshot: bool) -> dict[str, Any]:
        if snapshot:
            get_memory = getattr(self.paged_cache, "get_memory_usage_snapshot", None)
            paged_stats = get_memory() if callable(get_memory) else {}
        else:
            # Administrative stats retain TTL maintenance and coherent locks.
            self._maybe_expire_pinned_blocks()
            paged_stats = self.paged_cache.get_memory_usage()
        bucket_stats = {}
        for name, (h, m) in self._hit_buckets.items():
            total = h + m
            bucket_stats[name] = {
                "hits": h,
                "misses": m,
                "hit_rate": (h / total) if total > 0 else 0.0,
            }
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (
                self._hits / (self._hits + self._misses)
                if (self._hits + self._misses) > 0
                else 0
            ),
            "tokens_saved": self._tokens_saved,
            "partial_block_skips": self._partial_block_skips,
            "partial_tokens_skipped": self._partial_tokens_skipped,
            "block_size": self.block_size,
            "last_partial_tokens_skipped": self._last_partial_tokens_skipped,
            "last_tokens_to_next_block": self._last_tokens_to_next_block,
            "tokens_matched_total": self._tokens_matched_total,
            "tokens_requested_total": self._tokens_requested_total,
            "active_requests": len(self._request_tables),
            "pinned_blocks": len(self._pinned_blocks),
            "pinned": self.get_pinned_prefix_stats(),
            "tagged_hits": getattr(self, "tagged_hits", 0),
            "tagged_misses": getattr(self, "tagged_misses", 0),
            "tagged_tokens_saved": getattr(self, "tagged_tokens_saved", 0),
            "hit_buckets": bucket_stats,
            "latency_p50_ms": _percentile(self._lookup_latencies_ms, 50),
            "latency_p99_ms": _percentile(self._lookup_latencies_ms, 99),
            "latency_avg_ms": (
                round(
                    sum(self._lookup_latencies_ms) / len(self._lookup_latencies_ms),
                    4,
                )
                if self._lookup_latencies_ms
                else 0.0
            ),
            "latency_samples": len(self._lookup_latencies_ms),
            **paged_stats,
        }

    # O2.2: bucket a hit/miss by matched prefix length.
    def _bucket_for_len(self, prefix_len: int) -> str:
        if prefix_len < 1024:
            return "<1k"
        if prefix_len < 8192:
            return "1k-8k"
        if prefix_len < 32768:
            return "8k-32k"
        return "32k+"

    def _record_bucket_hit(self, prefix_len: int) -> None:
        b = self._bucket_for_len(prefix_len)
        h, m = self._hit_buckets[b]
        self._hit_buckets[b] = (h + 1, m)

    def _record_bucket_miss(self, requested_len: int) -> None:
        b = self._bucket_for_len(requested_len)
        h, m = self._hit_buckets[b]
        self._hit_buckets[b] = (h, m + 1)

    # O2.1 (optimization-0914 item 3): KV block-level pin API.
    # Pin increments PagedCacheManager ref_count so LRU eviction skips the
    # block. Unpin decrements via free_block (ref→0 makes it evictable again).
    def pin_prefix(
        self,
        prefix: str | list[int],
        block_table: BlockTable | None = None,
        ttl: float | None = None,
        cache_namespace: str = "default",
        prefix_role: str = "system",
        generation: int | None = None,
    ) -> int | bool:
        if isinstance(prefix, str):
            from .pinned_prefix import PinnedPrefixRegistry

            if block_table is None:
                return False
            if getattr(self, "_prefix_pins", None) is None:
                self._prefix_pins = PinnedPrefixRegistry(self.paged_cache)
            if generation is None:
                generation = getattr(block_table, "generation", None)
            return (
                self._prefix_pins.pin(
                    prefix,
                    list(block_table.block_ids),
                    cache_namespace=cache_namespace,
                    prefix_role=prefix_role,
                    generation=generation,
                )
                is not None
            )
        tokens = prefix
        if isinstance(block_table, (int, float)) and ttl is None:
            ttl = float(block_table)
        if not tokens:
            return 0
        self._expire_pinned_blocks()
        best = self._find_best_prefix_match(tokens)
        if not best:
            logger.debug("pin_prefix: no cached prefix for %d tokens", len(tokens))
            return 0
        _prefix_len, block_ids, _num_blocks = best
        expiry = time.time() + ttl if ttl else 0.0
        count = 0
        with self._cache_lock:
            for bid in block_ids:
                if bid in self._pinned_blocks:
                    continue
                if self.paged_cache.increment_ref(bid):
                    self._pinned_blocks[bid] = expiry
                    count += 1
        logger.info(
            "pin_prefix: pinned %d/%d blocks (ttl=%s, tokens=%d)",
            count,
            len(block_ids),
            ttl,
            len(tokens),
        )
        return count

    def release_prefix(
        self,
        prefix_id: str,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        pins = getattr(self, "_prefix_pins", None)
        if pins is None:
            return False
        previous = pins.get(
            prefix_id, cache_namespace=cache_namespace, prefix_role=prefix_role
        )
        if previous is None:
            return False
        released = pins.release(
            prefix_id,
            cache_namespace=cache_namespace,
            prefix_role=prefix_role,
        )
        if released:
            block_ids = set(previous.block_ids)
            stale_reservations = []
            with self._cache_lock:
                prefix_index = getattr(self, "_prefix_index", {}) or {}
                radix_hashes = getattr(self, "_radix_prefix_hashes", {}) or {}
                owned_hashes = [
                    block_hash
                    for block_hash, entry in prefix_index.items()
                    if entry[1] and all(block_id in block_ids for block_id in entry[1])
                ]
                owned = set(owned_hashes)
                for reservation, hashes in radix_hashes.items():
                    if owned.intersection(hashes):
                        stale_reservations.append(reservation)
                        owned_hashes.extend(hashes)
                for reservation in stale_reservations:
                    self._radix_prefix_hashes.pop(reservation, None)
                forest = getattr(self, "radix_forest", None)
                if forest is not None:
                    for reservation in stale_reservations:
                        forest.release(reservation)
                self._detach_prefix_hashes(owned_hashes)
        return released

    def unpin_prefix(self, tokens: list[int]) -> int:
        if not tokens:
            return 0
        best = self._find_best_prefix_match(tokens)
        if not best:
            return 0
        _prefix_len, block_ids, _num_blocks = best
        count = 0
        with self._cache_lock:
            for bid in block_ids:
                if bid not in self._pinned_blocks:
                    continue
                del self._pinned_blocks[bid]
                self.paged_cache.free_block(bid)
                count += 1
        logger.info("unpin_prefix: unpinned %d blocks", count)
        return count

    def drop_request_segments(
        self, request_id: str, start_token: int, end_token: int
    ) -> int:
        """Detach a token-range of an active request's cached blocks from
        the prefix indexes without freeing them (M9, arXiv 2610.28577).

        Whole-block granularity: only blocks FULLY inside [start_token,
        end_token) are dropped. An interior drop breaks the chain-hash for
        every downstream block, so the whole tail from the first dropped
        block is detached too — their KV content and refs stay valid for
        this request's decode (no re-prefill), but no future fetch_cache
        can match them (no wrong-KV reuse across requests). Physical
        reclamation happens on the request's normal release path.

        Returns the number of blocks detached from the indexes.
        """
        if end_token <= start_token:
            return 0
        table = self.paged_cache.get_block_table(request_id)
        if table is None:
            logger.debug("drop_request_segments: no block table for %s", request_id)
            return 0
        bs = self.block_size
        first_idx = (start_token + bs - 1) // bs
        last_idx = min(end_token // bs, len(table.block_ids))
        if last_idx <= first_idx:
            logger.debug(
                "drop_request_segments: [%d,%d) covers no full block "
                "(block_size=%d, %d table blocks)",
                start_token,
                end_token,
                bs,
                len(table.block_ids),
            )
            return 0
        detached = 0
        for bid in table.block_ids[first_idx:]:
            if self.paged_cache.detach_block_from_index(bid):
                detached += 1
        logger.info(
            "drop_request_segments: request=%s tokens=[%d,%d) detached %d "
            "blocks from prefix indexes (content kept for decode)",
            request_id,
            start_token,
            end_token,
            detached,
        )
        return detached

    def _expire_pinned_blocks(self) -> int:
        # Audit M13: expiry used to run only inside pin_prefix(), so a pin
        # taken with a TTL held its ref_count (block unevictable) until the
        # next pin — possibly never. Also read the dict under the lock: the
        # old scan iterated it unlocked and could raise "dictionary changed
        # size during iteration" against a concurrent pin/unpin.
        now = time.time()
        with self._cache_lock:
            expired = [
                bid for bid, exp in self._pinned_blocks.items() if exp and now >= exp
            ]
            for bid in expired:
                self._pinned_blocks.pop(bid, None)
                self.paged_cache.free_block(bid)
        if expired:
            logger.info("pin TTL expired: released %d blocks", len(expired))
        return len(expired)

    def _maybe_expire_pinned_blocks(self) -> None:
        # Cheap periodic sweep for paths that never call pin_prefix again
        # (audit M13). Throttled so the hot lookup path pays one float
        # comparison per call, not a dict scan.
        if not self._pinned_blocks:
            return
        now = time.monotonic()
        if now - self._last_pin_expiry_check < _PIN_EXPIRY_CHECK_INTERVAL_S:
            return
        self._last_pin_expiry_check = now
        self._expire_pinned_blocks()

    def reset_stats(self) -> None:
        """Reset statistics."""
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self.tagged_hits = 0
        self.tagged_misses = 0
        self.tagged_tokens_saved = 0
        self._partial_block_skips = 0
        self._partial_tokens_skipped = 0
        self._tokens_matched_total = 0
        self._tokens_requested_total = 0
        self._last_partial_tokens_skipped = 0
        self._last_tokens_to_next_block = 0
        for k in self._hit_buckets:
            self._hit_buckets[k] = (0, 0)
        self._lookup_latencies_ms.clear()
        self.paged_cache.reset_stats()

    def clear(self) -> int:
        """
        Clear all cached data.

        Returns:
            Number of entries cleared.
        """
        cleared_count = len(self._request_tables) + len(self._prefix_index)
        # Hold both cache lifecycle locks through the paged rebuild. Stores
        # already hold _cache_lock; named pins hold _prefix_pins_lock.
        with self._prefix_pins_lock, self._cache_lock:
            self._request_tables.clear()
            self._prefix_index.clear()
            self._block_id_to_hashes.clear()
            if self._prefix_pins is not None:
                logger.info(
                    "prefix pins discarded with cache clear: count=%d",
                    len(self._prefix_pins._pins),
                )
                self._prefix_pins = None
            self.paged_cache.clear()
        self.reset_stats()
        return cleared_count

    def __len__(self) -> int:
        """Return number of active request entries."""
        return len(self._request_tables)

    # =========================================================================
    # CacheManager ABC Interface Implementation
    # =========================================================================

    def fetch(self, key: Any) -> tuple[Any | None, bool]:
        """
        Fetch cached prefix for a request.

        Args:
            key: Tuple of (request_id: str, tokens: List[int]).

        Returns:
            Tuple of ((block_table, remaining_tokens), True) if found,
            (None, False) otherwise.
        """
        if not isinstance(key, tuple) or len(key) != 2:
            return None, False

        request_id, tokens = key
        if not isinstance(request_id, str) or not isinstance(tokens, list):
            return None, False

        block_table, remaining = self.fetch_cache(request_id, tokens)
        if block_table is not None:
            return (block_table, remaining), True
        return None, False

    def store(self, key: Any, value: Any) -> bool:
        """
        Store cache for a request.

        Args:
            key: Tuple of (request_id: str, tokens: List[int]).
            value: Cache data (List[Any]).

        Returns:
            True if stored successfully.
        """
        if not isinstance(key, tuple) or len(key) != 2:
            return False

        request_id, tokens = key
        if not isinstance(request_id, str) or not isinstance(tokens, list):
            return False

        block_table = self.store_cache(request_id, tokens, value)
        return block_table is not None

    def evict(self, key: Any) -> bool:
        """
        Evict cache for a specific request.

        Args:
            key: Request ID (str) to evict.

        Returns:
            True if evicted, False if not found.
        """
        if not isinstance(key, str):
            return False

        if key in self._request_tables:
            self.release_cache(key)
            return True
        return False

    @property
    def size(self) -> int:
        """
        Get the current number of cached entries.

        Returns:
            Number of active request entries.
        """
        return len(self._request_tables)

    @property
    def max_size(self) -> int:
        """
        Get the maximum cache capacity.

        Returns:
            Maximum number of blocks from the underlying PagedCacheManager.
        """
        return self.paged_cache.max_blocks
