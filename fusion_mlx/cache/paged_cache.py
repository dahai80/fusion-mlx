# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
Paged KV Cache Manager for FusionMLX.

This module implements block-based paged KV cache management following vLLM's
architecture (vllm/v1/core/block_pool.py), adapted for MLX on Apple Silicon.

Key components:
- KVCacheBlock: Metadata for each cache block with doubly linked list pointers
- FreeKVCacheBlockQueue: O(1) doubly linked list for LRU block allocation
- BlockHashToBlockMap: Hash-to-block cache for prefix caching
- PagedCacheManager: Main manager with block allocation, prefix caching, and COW

Features:
- Block-based allocation (configurable tokens per block)
- Reference counting for shared blocks
- Copy-on-Write (COW) for efficient prefix sharing
- LRU eviction using doubly linked list (O(1) operations)
- Chain hashing for prefix caching (hash depends on parent block)

Reference: vLLM v1 - vllm/v1/core/block_pool.py, vllm/v1/core/kv_cache_utils.py
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, NewType

from ..exceptions import CacheEvictionError
from .interface import CacheManager
from .model_fingerprint import model_path_signature
from .stats import PagedCacheStats

logger = logging.getLogger(__name__)

# Type alias for block hash (content-based hash for prefix caching)
BlockHash = NewType("BlockHash", bytes)


def resolve_block_extra_keys(
    block_end: int,
    extra_keys: tuple[Any, ...] | None = None,
    extra_key_token_start: int | None = None,
    extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
) -> tuple[Any, ...] | None:
    """Resolve which cache key salt applies to a block ending at ``block_end``.

    ``extra_key_ranges`` takes precedence over ``extra_keys`` and is intended
    for segmented VLM cache keying.

    ``extra_key_ranges`` must be sorted ascending by start position. The
    function uses early break on the first non-matching entry, so unsorted
    input will produce incorrect results.
    """
    if extra_key_ranges:
        assert all(
            extra_key_ranges[i][0] <= extra_key_ranges[i + 1][0]
            for i in range(len(extra_key_ranges) - 1)
        ), "extra_key_ranges must be sorted ascending by start position"
        selected = None
        for start, keys in extra_key_ranges:
            if block_end > start:
                selected = keys
            else:
                break
        return selected
    if extra_keys is not None and (
        extra_key_token_start is None or block_end > extra_key_token_start
    ):
        return extra_keys
    return None


def compute_block_hash(
    parent_hash: BlockHash | None,
    token_ids: list[int],
    extra_keys: tuple[Any, ...] | None = None,
    model_name: str | None = None,
    cache_namespace: str = "default",
) -> BlockHash:
    """
    Compute hash for a block based on its content and parent block.

    This enables prefix caching by creating a chain of hashes where
    each block's hash depends on all previous blocks (similar to vLLM).

    Args:
        parent_hash: Hash of the previous block, or None for first block
        token_ids: Token IDs in this block
        extra_keys: Additional keys (e.g., LoRA, multimodal)
        model_name: Model name for cache isolation between different models

    Returns:
        Content-based hash for this block
    """
    hasher = hashlib.sha256()
    namespace = str(cache_namespace or "default")
    if namespace != "default":
        hasher.update(b"fusion-mlx-namespace-v1\0")
        hasher.update(namespace.encode("utf-8"))
        hasher.update(b"\0")

    # Include model name first to isolate caches between different models
    if model_name:
        hasher.update(model_name.encode("utf-8"))

    # Include parent hash for chain
    if parent_hash:
        hasher.update(parent_hash)
    else:
        # Use fixed seed for reproducibility
        hasher.update(b"fusion-mlx-root")

    # Include token content
    hasher.update(bytes(str(tuple(token_ids)), "utf-8"))

    # Include extra keys if present
    if extra_keys:
        hasher.update(bytes(str(extra_keys), "utf-8"))

    return BlockHash(hasher.digest())


# =============================================================================
# KVCacheBlock - Following vLLM's design
# =============================================================================


@dataclass
class CacheBlock:
    """
    KV cache block metadata following vLLM's design.

    Each block represents a fixed number of tokens (block_size) worth
    of KV cache data. Blocks can be shared across requests via
    reference counting for prefix caching.

    NOTE: In paged SSD-only mode, blocks do NOT store cache_data in GPU memory.
    All KV cache data is stored on paged SSD via PagedSSDCacheManager, and only
    loaded when needed for inference via BatchGenerator.

    Attributes:
        block_id: Physical block index (0 to num_blocks - 1)
        ref_count: Reference count for sharing (0 = can be evicted)
        block_hash: Content hash for prefix caching and paged SSD storage key
        prev_free_block: Previous block in free list (doubly linked)
        next_free_block: Next block in free list (doubly linked)
        is_null: True if this is the null/placeholder block
        token_count: Number of tokens stored in this block
    """

    block_id: int
    ref_count: int = 0
    block_hash: BlockHash | None = None
    # P3-1: parent block_hash in the chain-hash prefix. Tracked so eviction
    # can cascade to orphaned descendants instead of leaving unreachable
    # ref-0 blocks in the hash map until LRU notices them.
    parent_hash: BlockHash | None = None

    # Doubly linked list pointers for FreeKVCacheBlockQueue
    prev_free_block: CacheBlock | None = None
    next_free_block: CacheBlock | None = None

    # Special flags
    is_null: bool = False

    # Metadata
    token_count: int = 0
    last_access: float = field(default_factory=time.time)

    def is_full(self, block_size: int) -> bool:
        """Check if block is at capacity."""
        return self.token_count >= block_size

    def is_shared(self) -> bool:
        """Check if block is shared (ref_count > 1)."""
        return self.ref_count > 1

    def reset_hash(self) -> None:
        """Reset block hash when evicted from cache."""
        self.block_hash = None
        self.parent_hash = None

    def touch(self) -> None:
        """Update last access time."""
        self.last_access = time.time()

    def __repr__(self) -> str:
        prev_id = self.prev_free_block.block_id if self.prev_free_block else None
        next_id = self.next_free_block.block_id if self.next_free_block else None
        hash_str = f", hash={self.block_hash.hex()[:8]}..." if self.block_hash else ""
        return (
            f"CacheBlock(id={self.block_id}, ref={self.ref_count}, "
            f"tokens={self.token_count}, prev={prev_id}, next={next_id}{hash_str})"
        )


# =============================================================================
# FreeKVCacheBlockQueue - O(1) Doubly Linked List (vLLM style)
# =============================================================================


class FreeKVCacheBlockQueue:
    """
    Doubly linked list of free blocks following vLLM's design.

    Provides O(1) operations for:
    - popleft(): Allocate block from front (LRU order)
    - remove(): Remove block from middle (when touched by cache hit)
    - append(): Return block to end (when freed)

    The queue maintains LRU eviction order:
    - Front = least recently used (evict first)
    - Back = most recently used (evict last)

    Uses fake head/tail sentinels to simplify edge cases.
    """

    def __init__(self, blocks: list[CacheBlock]) -> None:
        """
        Initialize queue with all blocks as free.

        Args:
            blocks: List of all CacheBlock objects
        """
        self.num_free_blocks = len(blocks)

        # Initialize doubly linked list
        for i in range(len(blocks)):
            if i > 0:
                blocks[i].prev_free_block = blocks[i - 1]
            if i < len(blocks) - 1:
                blocks[i].next_free_block = blocks[i + 1]

        # Create sentinel nodes (never popped)
        self.fake_head = CacheBlock(block_id=-1)
        self.fake_tail = CacheBlock(block_id=-2)

        if blocks:
            self.fake_head.next_free_block = blocks[0]
            blocks[0].prev_free_block = self.fake_head
            self.fake_tail.prev_free_block = blocks[-1]
            blocks[-1].next_free_block = self.fake_tail
        else:
            self.fake_head.next_free_block = self.fake_tail
            self.fake_tail.prev_free_block = self.fake_head

    def popleft(self) -> CacheBlock:
        """
        Pop and return the first (LRU) free block.

        Raises:
            ValueError: If no free blocks available
        """
        if self.fake_head.next_free_block is self.fake_tail:
            raise ValueError("No free blocks available")

        block = self.fake_head.next_free_block
        assert block is not None

        # Remove from list
        self.fake_head.next_free_block = block.next_free_block
        if block.next_free_block:
            block.next_free_block.prev_free_block = self.fake_head

        block.prev_free_block = None
        block.next_free_block = None
        self.num_free_blocks -= 1

        return block

    def popleft_n(self, n: int) -> list[CacheBlock]:
        """
        Pop n blocks from the front.

        Args:
            n: Number of blocks to allocate

        Returns:
            List of n free blocks

        Raises:
            AssertionError: If not enough free blocks
        """
        if n == 0:
            return []

        assert (
            self.num_free_blocks >= n
        ), f"Need {n} blocks, have {self.num_free_blocks}"

        result = []
        curr = self.fake_head.next_free_block

        for _ in range(n):
            assert curr is not None and curr is not self.fake_tail
            result.append(curr)
            last = curr
            curr = curr.next_free_block
            # Clear pointers
            last.prev_free_block = None
            last.next_free_block = None

        # Reconnect list
        self.fake_head.next_free_block = curr
        if curr:
            curr.prev_free_block = self.fake_head

        self.num_free_blocks -= n
        return result

    def remove(self, block: CacheBlock) -> None:
        """
        Remove a block from the middle of the queue.

        Used when a free block is "touched" (reused by prefix cache hit).

        Args:
            block: Block to remove

        Raises:
            RuntimeError: If block not in queue
        """
        if block.prev_free_block is None or block.next_free_block is None:
            raise RuntimeError(f"Block {block.block_id} not in free queue")

        # Unlink
        block.prev_free_block.next_free_block = block.next_free_block
        block.next_free_block.prev_free_block = block.prev_free_block
        block.prev_free_block = None
        block.next_free_block = None

        self.num_free_blocks -= 1

    def append(self, block: CacheBlock) -> None:
        """
        Append a block to the end (MRU position).

        Args:
            block: Block to append
        """
        last = self.fake_tail.prev_free_block
        assert last is not None

        last.next_free_block = block
        block.prev_free_block = last
        block.next_free_block = self.fake_tail
        self.fake_tail.prev_free_block = block

        self.num_free_blocks += 1

    def append_n(self, blocks: list[CacheBlock]) -> None:
        """
        Append multiple blocks to the end.

        Args:
            blocks: Blocks to append (in order)
        """
        if not blocks:
            return

        last = self.fake_tail.prev_free_block
        assert last is not None

        for block in blocks:
            block.prev_free_block = last
            last.next_free_block = block
            last = block

        last.next_free_block = self.fake_tail
        self.fake_tail.prev_free_block = last

        self.num_free_blocks += len(blocks)

    def is_in_queue(self, block: CacheBlock) -> bool:
        """O(1) membership check via the linked-list pointers.

        A block in the free queue has both prev_free_block and
        next_free_block set (linked to sentinels or siblings); popleft /
        popleft_n / remove clear both to None. #1016: evict_block_permanently
        uses this to avoid double-appending a block that free_block already
        returned to the queue — a double-append links the same node twice,
        corrupting the list and inflating free_blocks.
        """
        return block.prev_free_block is not None and block.next_free_block is not None

    def get_all_free_blocks(self) -> list[CacheBlock]:
        """Get all free blocks (for testing)."""
        result = []
        curr = self.fake_head.next_free_block
        while curr and curr is not self.fake_tail:
            result.append(curr)
            curr = curr.next_free_block
        return result


# =============================================================================
# BlockHashToBlockMap - Hash-based prefix cache (vLLM style)
# =============================================================================


class BlockHashToBlockMap:
    """
    Cache mapping block hashes to blocks for prefix caching.

    Follows vLLM's design where the same hash can map to multiple
    blocks (for different KV cache groups in hybrid models).
    """

    def __init__(self) -> None:
        self._cache: dict[BlockHash, CacheBlock | dict[int, CacheBlock]] = {}

    def get_block(self, block_hash: BlockHash) -> CacheBlock | None:
        """Get any block with the given hash."""
        blocks = self._cache.get(block_hash)
        if blocks is None:
            return None
        if isinstance(blocks, CacheBlock):
            return blocks
        if isinstance(blocks, dict):
            return next(iter(blocks.values()))
        return None

    def get_best_block(self, block_hash: BlockHash) -> CacheBlock | None:
        blocks = self._cache.get(block_hash)
        if blocks is None:
            return None
        if isinstance(blocks, CacheBlock):
            return blocks
        if isinstance(blocks, dict):
            return max(blocks.values(), key=lambda b: b.last_access)
        return None

    def insert(self, block_hash: BlockHash, block: CacheBlock) -> None:
        """Insert a block into the cache."""
        existing = self._cache.get(block_hash)
        if existing is None:
            self._cache[block_hash] = block
        elif isinstance(existing, CacheBlock):
            self._cache[block_hash] = {
                existing.block_id: existing,
                block.block_id: block,
            }
        elif isinstance(existing, dict):
            existing[block.block_id] = block

    def pop(self, block_hash: BlockHash, block_id: int) -> CacheBlock | None:
        """Remove and return a specific block from the cache."""
        blocks = self._cache.pop(block_hash, None)
        if blocks is None:
            return None

        if isinstance(blocks, CacheBlock):
            if blocks.block_id == block_id:
                return blocks
            # Wrong block ID, put it back
            self._cache[block_hash] = blocks
            return None

        if isinstance(blocks, dict):
            block = blocks.pop(block_id, None)
            if blocks:  # Still has other blocks
                self._cache[block_hash] = blocks
            return block

        return None

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        self._cache.clear()


# =============================================================================
# BlockTable - Per-request block mapping
# =============================================================================


@dataclass
class BlockTable:
    """
    Per-request block table mapping logical to physical blocks.

    Similar to vLLM's block table, this maps a request's token positions
    to physical cache blocks.

    Attributes:
        request_id: Unique request identifier
        block_ids: List of physical block IDs
        num_tokens: Total number of cached tokens
    """

    request_id: str
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0
    generation: int = 0
    block_hashes: list[bytes | None] = field(default_factory=list)
    block_epochs: list[int] = field(default_factory=list)

    def add_block(
        self, block_id: int, num_tokens: int, block_hash: bytes | None = None
    ) -> None:
        """Add a block to the table."""
        self.block_ids.append(block_id)
        self.block_hashes.append(block_hash)
        self.block_epochs.append(0)
        self.num_tokens += num_tokens

    def __len__(self) -> int:
        return len(self.block_ids)

    def copy(self, new_request_id: str) -> BlockTable:
        """Create a copy with new request ID."""
        return BlockTable(
            request_id=new_request_id,
            block_ids=self.block_ids.copy(),
            num_tokens=self.num_tokens,
            generation=self.generation,
            block_hashes=self.block_hashes.copy(),
            block_epochs=self.block_epochs.copy(),
        )


# =============================================================================
# PagedCacheManager - Main manager (vLLM BlockPool style)
# =============================================================================


class PagedCacheManager(CacheManager):
    """
    Paged KV cache manager following vLLM's BlockPool architecture.

    Features:
    - Block allocation/deallocation with reference counting
    - Prefix sharing via chain-based hash deduplication
    - Copy-on-Write for efficient forking
    - O(1) LRU eviction using doubly linked list

    Implements the CacheManager ABC interface for consistency with other
    cache implementations in FusionMLX.

    Args:
        block_size: Number of tokens per block (default: 64)
        max_blocks: Maximum number of blocks to allocate (default: 1000)
        enable_caching: Whether to enable prefix caching (default: True)
    """

    def __init__(
        self,
        block_size: int = 64,
        max_blocks: int = 1000,
        enable_caching: bool = True,
        model_name: str = "",
        initial_blocks: int = 256,
    ):
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.enable_caching = enable_caching
        # CS-6 (#811 audit 0906): fold a content signature of the weight dir
        # into the cache-isolation string so re-pull/re-quant at the SAME path
        # invalidates prior block hashes instead of returning stale KV. The
        # signature is computed once at init; missing weights fall back to the
        # raw path (no regression vs. the pre-fix path-only key).
        self.model_name = model_path_signature(model_name) if model_name else model_name
        self.initial_blocks = initial_blocks

        # Warn if model_name is not set (cache isolation may not work)
        if not model_name:
            logger.debug(
                "PagedCacheManager initialized without model_name. "
                "Cache isolation between models may not work correctly."
            )

        # Dynamic allocation tracking
        # Only create initial blocks; grow dynamically as needed up to max_blocks
        initial_count = min(initial_blocks, max_blocks)
        self._current_allocated_count = initial_count

        # Create only initial blocks (memory optimization)
        self.blocks: list[CacheBlock] = [
            CacheBlock(block_id=i) for i in range(initial_count)
        ]

        # Free block queue (doubly linked list for O(1) LRU)
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Hash-to-block cache for prefix caching
        self.cached_block_hash_to_block = BlockHashToBlockMap()

        # #1532: terminal partial blocks (token_count < block_size) indexed by
        # chain parent hash so a repeated prompt can reuse its unaligned tail.
        # Entries are (block_id, block_hash) pairs; liveness and content are
        # re-verified at lookup (blocks do not store token ids), so stale
        # entries after free/evict/realloc are harmless and pruned lazily.
        self._partial_blocks_by_parent: dict[
            BlockHash | None, list[tuple[int, BlockHash]]
        ] = {}

        # Request to block table mapping
        self.request_tables: dict[str, BlockTable] = {}
        self._generation = 0
        self._allocation_epoch = 1
        self._block_allocation_epochs: dict[int, int] = {}

        # Allocated blocks (for fast lookup)
        self.allocated_blocks: dict[int, CacheBlock] = {}

        # Reserve null block (block 0) - never freed
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
        self.null_block.ref_count = 1
        self.allocated_blocks[self.null_block.block_id] = self.null_block

        # Statistics - track actual created blocks, not max
        self.stats = PagedCacheStats(
            total_blocks=initial_count,
            allocated_blocks=1,  # null block
            free_blocks=initial_count - 1,
        )

        # EvolvingInfra P0 loss ledger: hashes of pressure-evicted prefixes,
        # capped ring of (tokens, eviction_time). A later hit on the same
        # hash records how long a re-request had to wait. Observation only.
        self._init_eviction_ledger()

        # Thread safety — RLock allows reentrant acquisition from the same
        # thread (e.g. delete_block_table holds all 3 locks then calls
        # free_block which also acquires them).  Lock order (when multiple
        # needed): _block_table_lock > _hash_map_lock > _free_queue_lock
        self._block_table_lock = threading.RLock()
        self._hash_map_lock = threading.RLock()
        self._free_queue_lock = threading.RLock()

        # paged SSD cache manager for storage (set via set_paged_ssd_cache_manager)
        self._paged_ssd_cache_manager: Any | None = None

        # Block-content invalidation callbacks. Fired when a block's content
        # hash is cleared (eviction/free), so external indexes that key on
        # block_id (e.g. RadixPrefixCache trie) can detach the stale pointer
        # and avoid serving wrong KV after the block_id is reallocated (#807 P0).
        self._block_freed_callbacks: list[Callable[[int], None]] = []
        # #1269: block-content invalidation callbacks must never fire while
        # the paged-cache locks are held. Eviction/free paths run under
        # (_block_table_lock, _hash_map_lock, _free_queue_lock) and the
        # registered callbacks acquire the prefix cache's _cache_lock —
        # while the store worker holds _cache_lock and acquires
        # _hash_map_lock (find_cached_block): firing inline is an ABBA
        # deadlock (production wedge 2026-10-19). Notifications are queued
        # here and flushed by the public entry points after their locks
        # are released.
        self._pending_content_invalidated: list[int] = []

        logger.info(
            f"PagedCacheManager initialized: block_size={block_size}, "
            f"initial_blocks={initial_count}, max_blocks={max_blocks}, "
            f"max_tokens={block_size * max_blocks}"
        )

    def set_paged_ssd_cache_manager(self, paged_ssd_cache_manager: Any) -> None:
        """
        Set paged SSD cache manager for tiered storage.

        When set, evicted blocks will be saved to paged SSD before clearing
        GPU memory, allowing them to be restored later.

        Args:
            paged_ssd_cache_manager: PagedSSDCacheManager instance
        """
        self._paged_ssd_cache_manager = paged_ssd_cache_manager
        logger.info("paged SSD cache manager connected to PagedCacheManager")

    def register_block_freed_callback(self, callback: Callable[[int], None]) -> None:
        self._block_freed_callbacks.append(callback)

    def _notify_block_content_invalidated(self, block_id: int) -> None:
        # #1269: queue-only under the paged-cache locks; the registered
        # callbacks take the prefix cache's _cache_lock, which must never be
        # acquired while _hash_map_lock is held (ABBA with the store worker).
        self._pending_content_invalidated.append(block_id)

    def _flush_content_invalidated(self) -> None:
        # Fire queued invalidation callbacks with no paged-cache lock held.
        # Safe against re-entrancy: callbacks only mutate their own indexes
        # (prefix _cache_lock / radix trie lock) and never call back into
        # PagedCacheManager. List swap is atomic under the GIL; appends that
        # race the swap land in the fresh list and flush on the next call.
        if not self._block_freed_callbacks or not self._pending_content_invalidated:
            return
        pending, self._pending_content_invalidated = (
            self._pending_content_invalidated,
            [],
        )
        for block_id in pending:
            for cb in self._block_freed_callbacks:
                try:
                    cb(block_id)
                except Exception as e:
                    logger.debug(
                        "block-freed callback error for block %d: %s", block_id, e
                    )

    # =========================================================================
    # Dynamic Block Pool Growth (Elastic KV Cache)
    # =========================================================================

    def _grow_blocks(self, additional_blocks: int) -> int:
        """
        Dynamically expand the block pool.

        This method is called when more blocks are needed but the current
        pool is exhausted. It creates new blocks up to max_blocks limit.

        Args:
            additional_blocks: Number of blocks to add.

        Returns:
            Number of blocks actually created.
        """
        available = self.max_blocks - self._current_allocated_count
        to_create = min(additional_blocks, available)

        if to_create <= 0:
            return 0

        start_id = self._current_allocated_count
        new_blocks = [
            CacheBlock(block_id=i) for i in range(start_id, start_id + to_create)
        ]

        self.blocks.extend(new_blocks)
        self.free_block_queue.append_n(new_blocks)
        self._current_allocated_count += to_create

        self.stats.total_blocks = self._current_allocated_count
        self.stats.free_blocks = self.free_block_queue.num_free_blocks

        logger.info(
            f"Block pool grown: +{to_create}, "
            f"total={self._current_allocated_count}/{self.max_blocks}"
        )
        return to_create

    # =========================================================================
    # Block Allocation (vLLM style)
    # =========================================================================

    def allocate_block(self) -> CacheBlock | None:
        """
        Allocate a new cache block.

        Returns:
            CacheBlock if available, None if out of memory.
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            block = self._allocate_block_internal()
        self._flush_content_invalidated()
        return block

    def _allocate_block_internal(self) -> CacheBlock | None:
        """Lock-free allocation body. Caller must hold all 3 locks."""
        if self.free_block_queue.num_free_blocks == 0:
            # Try to grow the block pool dynamically
            grown = self._grow_blocks(
                min(256, self.max_blocks - self._current_allocated_count)
            )
            if grown == 0:
                # #1264: surface block-cap exhaustion in /metrics too, and
                # log the cap so an operator can tell "cap below model
                # context" (structurally undersized) from transient pressure.
                from ..server_metrics import get_server_metrics

                get_server_metrics().record_kv_block_oob("paged")
                logger.warning(
                    "Out of cache blocks (max reached): max_blocks=%d "
                    "allocated=%d model=%r",
                    self.max_blocks,
                    self._current_allocated_count,
                    self.model_name,
                )
                return None

        block = self.free_block_queue.popleft()

        # Evict from hash cache if needed
        if self.enable_caching:
            self._maybe_evict_cached_block(block)

        block.ref_count = 1
        block.touch()
        self._allocation_epoch += 1
        self._block_allocation_epochs[block.block_id] = self._allocation_epoch
        self.allocated_blocks[block.block_id] = block

        self.stats.allocated_blocks += 1
        self.stats.free_blocks -= 1

        return block

    def get_new_blocks(self, num_blocks: int) -> list[CacheBlock]:
        """
        Allocate multiple blocks at once (vLLM style).

        Args:
            num_blocks: Number of blocks to allocate

        Returns:
            List of allocated blocks

        Raises:
            ValueError: If not enough free blocks even after dynamic growth
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            if num_blocks > self.free_block_queue.num_free_blocks:
                # Try to grow the block pool dynamically
                needed = num_blocks - self.free_block_queue.num_free_blocks
                self._grow_blocks(needed + 128)  # Extra buffer for future allocations

            if num_blocks > self.free_block_queue.num_free_blocks:
                raise ValueError(
                    f"Cannot allocate {num_blocks} blocks, "
                    f"only {self.free_block_queue.num_free_blocks} available "
                    f"(max={self.max_blocks})"
                )

            blocks = self.free_block_queue.popleft_n(num_blocks)

            for block in blocks:
                if self.enable_caching:
                    self._maybe_evict_cached_block(block)

                block.ref_count = 1
                block.touch()
                self._allocation_epoch += 1
                self._block_allocation_epochs[block.block_id] = self._allocation_epoch
                self.allocated_blocks[block.block_id] = block

            self.stats.allocated_blocks += num_blocks
            self.stats.free_blocks -= num_blocks

            return blocks

        self._flush_content_invalidated()

    def _maybe_evict_cached_block(self, block: CacheBlock) -> bool:
        """
        Evict a block from the hash cache if present.

        In paged SSD-only mode, block data is always on paged SSD, so this just
        removes the block from the cache index.

        Args:
            block: Block to evict

        Returns:
            True if block was evicted from cache
        """
        if block.block_hash is None:
            return False

        # #1645 fix: the block_id must be passed so single-CacheBlock index
        # entries actually pop — pop(hash, None) never matched (block_id
        # comparison against None) and the eviction was a silent no-op.
        evicted_id = self.cached_block_hash_to_block.pop(
            block.block_hash, block.block_id
        )

        if evicted_id is not None:
            self._record_evicted_prefix(block.block_hash, block.token_count)
            block.reset_hash()
            self._notify_block_content_invalidated(block.block_id)
            self.stats.evictions += 1
            return True

        return False

    def _free_block_locked(self, block: CacheBlock) -> bool:
        # Audit 1019 L15: the single-block and batch free paths used to keep
        # two copies of this teardown, and #1034 fixed the orphan cascade in
        # only one of them. Returns True when the block reached zero refs.
        # Caller must hold _block_table_lock, _hash_map_lock, _free_queue_lock.
        if block.is_null:
            return False
        block.ref_count -= 1
        if block.ref_count > 0:
            return False
        if block.block_hash is not None:
            freed_parent_hash = block.block_hash
            self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
            self._notify_block_content_invalidated(block.block_id)
            # P3-1: cascade-clear orphaned descendant hash entries whose chain
            # parent was this block. They are unreachable via the chain now
            # and would linger until LRU reuse.
            self._cascade_evict_orphans_locked(freed_parent_hash)
        del self.allocated_blocks[block.block_id]
        self.stats.allocated_blocks -= 1
        self.stats.free_blocks += 1
        self.stats.total_tokens_cached -= block.token_count
        return True

    def free_block(self, block_id: int) -> bool:
        """
        Free a cache block (decrements ref_count, frees if 0).

        Returns:
            True if block was freed, False if still referenced.
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            if block_id not in self.allocated_blocks:
                logger.warning(f"Attempted to free unknown block: {block_id}")
                return False

            block = self.allocated_blocks[block_id]
            freed = self._free_block_locked(block)
            if freed:
                # Add to free queue (back = MRU)
                self.free_block_queue.append(block)
        self._flush_content_invalidated()
        return freed

    def free_blocks_batch(self, blocks: Iterable[CacheBlock]) -> None:
        """
        Free multiple blocks (vLLM style).

        Named `free_blocks_batch` (not `free_blocks`) to avoid colliding with
        the `free_blocks` count property below, which would shadow this method
        and make it dead code.

        Blocks with ref_count=0 are added to the free queue.

        Args:
            blocks: Blocks to free (in eviction order)
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            # Shared teardown with free_block() (audit 1019 L15).
            to_free = [b for b in blocks if self._free_block_locked(b)]
            # Add to free queue (back = MRU, evicted last)
            self.free_block_queue.append_n(to_free)

        self._flush_content_invalidated()

    def touch(self, blocks: Iterable[CacheBlock]) -> None:
        """
        Touch blocks to prevent eviction (cache hit, vLLM style).

        Increments ref_count and removes from free queue if needed.

        Args:
            blocks: Blocks to touch
        """
        with self._block_table_lock, self._free_queue_lock:
            for block in blocks:
                if block.ref_count == 0 and not block.is_null:
                    # Block is in free queue, remove it
                    try:
                        self.free_block_queue.remove(block)
                    except RuntimeError:
                        # #1035: ref_count==0 but not actually linked into the
                        # free queue. The old `pass` fell through to
                        # `ref_count += 1` below, creating a ghost block
                        # (ref>0 but in no container, never freed). Skip it and
                        # count.
                        self.stats.touch_ghost_skips += 1
                        logger.debug(
                            "paged touch: block %d not in free queue, skipping",
                            block.block_id,
                        )
                        continue
                    self.stats.free_blocks -= 1
                    self.stats.allocated_blocks += 1
                    self.allocated_blocks[block.block_id] = block

                block.ref_count += 1
                block.touch()

    # =========================================================================
    # Reference Counting
    # =========================================================================

    def increment_ref(self, block_id: int) -> bool:
        """Increment reference count for a block."""
        with self._block_table_lock:
            if block_id not in self.allocated_blocks:
                return False

            block = self.allocated_blocks[block_id]
            block.ref_count += 1
            block.touch()

            if block.ref_count == 2:
                self.stats.shared_blocks += 1

            return True

    def decrement_ref(self, block_id: int) -> bool:
        """Decrement reference count (alias for free_block)."""
        return self.free_block(block_id)

    def is_current_table(self, table: BlockTable | None) -> bool:
        with self._block_table_lock:
            return (
                table is not None
                and getattr(table, "generation", self._generation) == self._generation
            )

    def release_for_eviction(
        self, block_ids: list[int], generation: int | None = None
    ) -> int:
        """
        Release blocks for eviction without removing from allocated_blocks.

        Decrements ref_count so blocks become evictable, but keeps them in
        allocated_blocks so they can still be found by cache lookups.

        Args:
            block_ids: List of block IDs to release.

        Returns:
            Number of blocks released.
        """
        released = 0
        with self._block_table_lock:
            if generation is not None and generation != self._generation:
                logger.warning(
                    "stale block release rejected: generation=%d", generation
                )
                return 0
            for block_id in block_ids:
                block = self.allocated_blocks.get(block_id)
                if block is None or block.is_null:
                    continue

                if block.ref_count > 0:
                    block.ref_count -= 1
                    released += 1

                    if block.ref_count == 1:
                        self.stats.shared_blocks = max(0, self.stats.shared_blocks - 1)

        return released

    def _table_claim_identity_matches(
        self, table: BlockTable, index: int, block: CacheBlock | None
    ) -> bool:
        if block is None or block.is_null:
            return False
        if index >= len(table.block_ids) or table.block_ids[index] != block.block_id:
            return False
        return self.allocated_blocks.get(block.block_id) is block

    def _table_claim_matches(
        self, table: BlockTable, index: int, block: CacheBlock | None
    ) -> bool:
        if block is None or block.is_null:
            return False
        if not self._table_claim_identity_matches(table, index, block):
            return False
        hashes = getattr(table, "block_hashes", ())
        epochs = getattr(table, "block_epochs", ())
        expected_hash = hashes[index] if index < len(hashes) else None
        expected_epoch = epochs[index] if index < len(epochs) else 0
        if expected_epoch:
            return (
                self._block_allocation_epochs.get(block.block_id, 0) == expected_epoch
            )
        if expected_hash is None:
            # #1989 review: the O(N·B) back-fill scan in register_block_hash
            # was removed; a claim recorded before the block's hash was
            # registered resolves lazily here. The claim is valid when the
            # block still carries a registered hash and still sits on its
            # original (epoch-0) allocation. A re-allocated block bumps its
            # epoch, which invalidates the claim exactly as the old
            # back-fill's epoch guard did.
            return (
                block.block_hash is not None
                and self._block_allocation_epochs.get(block.block_id, 0) == 0
            )
        return block.block_hash == expected_hash

    def _table_block_content_matches(
        self, table: BlockTable, index: int, block: CacheBlock | None
    ) -> bool:
        hashes = getattr(table, "block_hashes", ())
        expected_hash = hashes[index] if index < len(hashes) else None
        return (
            self._table_claim_matches(table, index, block)
            and block.block_hash is not None
            and (expected_hash is None or block.block_hash == expected_hash)
        )

    def validate_table_block_claim(
        self, table: BlockTable, index: int, block: CacheBlock | None
    ) -> bool:
        with self._block_table_lock:
            if getattr(table, "generation", self._generation) != self._generation:
                return False
            hashes = getattr(table, "block_hashes", ())
            epochs = getattr(table, "block_epochs", ())
            if not hashes and not epochs:
                # Legacy claim-tracked-absent table (pre-#1983 flows and
                # tables assembled without record_block_claim): the block_id
                # + allocated_blocks identity checks in _table_claim_matches
                # are the strongest available validation. Its epoch/hash
                # rules assume claim records exist; applying them here would
                # reject legitimately live blocks (e.g. a block allocated
                # before its table has epoch >= 1). Release paths keep the
                # conservative no-record-no-release stance.
                return self._table_claim_identity_matches(table, index, block)
            return self._table_claim_matches(table, index, block)

    def validate_table_block(
        self, table: BlockTable, index: int, block: CacheBlock | None
    ) -> bool:
        with self._block_table_lock:
            if getattr(table, "generation", self._generation) != self._generation:
                return False
            return self._table_block_content_matches(table, index, block)

    def _release_table_blocks_impl(
        self, table: BlockTable, start_index: int, free: bool
    ) -> int:
        # Caller must hold _block_table_lock, _hash_map_lock, _free_queue_lock.
        generation = getattr(table, "generation", self._generation)
        if generation != self._generation:
            logger.warning("stale table release rejected: generation=%d", generation)
            return 0
        released = 0
        freed_blocks = []
        for index in range(start_index, len(table.block_ids)):
            block_id = table.block_ids[index]
            block = self.allocated_blocks.get(block_id)
            if not self._table_claim_matches(table, index, block):
                logger.warning(
                    "stale table claim release skipped: request=%s block=%d",
                    table.request_id,
                    block_id,
                )
                continue
            if block.ref_count > 0:
                if free:
                    if self._free_block_locked(block):
                        freed_blocks.append(block)
                else:
                    block.ref_count -= 1
                    if block.ref_count == 1:
                        self.stats.shared_blocks = max(0, self.stats.shared_blocks - 1)
                released += 1
        if free and freed_blocks:
            self.free_block_queue.append_n(freed_blocks)
        return released

    def release_table_blocks_for_eviction(
        self, table: BlockTable | None, start_index: int = 0, free: bool = False
    ) -> int:
        if table is None:
            return 0
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            released = self._release_table_blocks_impl(table, start_index, free)
        # #1989 review: flush the queued content-invalidations outside the
        # paged locks (#1269 contract) so freed blocks detach from external
        # indexes promptly instead of waiting for an unrelated flush.
        self._flush_content_invalidated()
        return released

    def release_table_for_eviction(self, table: BlockTable | None) -> int:
        return self.release_table_blocks_for_eviction(table)

    def truncate_table_for_eviction(
        self, table: BlockTable, keep_blocks: int, num_tokens: int
    ) -> int:
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            released = self._release_table_blocks_impl(table, keep_blocks, free=True)
            table.block_ids = table.block_ids[:keep_blocks]
            if hasattr(table, "block_hashes"):
                table.block_hashes = table.block_hashes[:keep_blocks]
            if hasattr(table, "block_epochs"):
                table.block_epochs = table.block_epochs[:keep_blocks]
            table.num_tokens = num_tokens
        self._flush_content_invalidated()
        return released

    # =========================================================================
    # Prefix Caching (vLLM chain-hash style)
    # =========================================================================

    def detach_block_from_index(self, block_id: int) -> bool:
        """Remove a block from the prefix hash index WITHOUT freeing it.

        M9 drop/pin primitive (arXiv 2610.28577): an agent marks part of
        an active request's context as droppable; the block's KV content
        and ref stay valid for the owning request's decode, but no future
        fetch_cache can match it (index entry popped, hash cleared,
        content-invalidated callback strips prefix-index entries). Downstream
        chain hashes become unreachable — callers must detach the whole
        tail after an interior drop.

        Returns True if the block was indexed and is now detached.
        """
        block = self.allocated_blocks.get(block_id)
        if block is None:
            return False
        with self._hash_map_lock:
            return self._maybe_evict_cached_block(block)

    def get_cached_block(self, block_hash: BlockHash) -> CacheBlock | None:
        """
        Get a cached block by its hash (vLLM style).

        Args:
            block_hash: Content hash of the block

        Returns:
            Cached block if found, None otherwise
        """
        if not self.enable_caching:
            return None

        with self._hash_map_lock:
            block = self.cached_block_hash_to_block.get_block(block_hash)
            if block:
                self.stats.hits += 1
                self.record_prefix_refetch(block_hash)
            else:
                self.stats.misses += 1
            return block

    def cache_full_blocks(
        self,
        blocks: list[CacheBlock],
        token_ids: list[int],
        num_cached_blocks: int,
        num_full_blocks: int,
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> None:
        """
        Cache full blocks for prefix caching (vLLM style).

        Computes chain hashes and adds blocks to the cache.

        Args:
            blocks: All blocks for the request
            token_ids: All token IDs for the request
            num_cached_blocks: Number of blocks already cached
            num_full_blocks: Number of full blocks to cache
            extra_keys: Additional keys for hash (e.g., VLM image hash)
        """
        if not self.enable_caching:
            return

        if num_cached_blocks >= num_full_blocks:
            return

        with self._hash_map_lock:
            # Get parent hash from last cached block
            parent_hash = None
            if num_cached_blocks > 0:
                parent_hash = blocks[num_cached_blocks - 1].block_hash

            for i in range(num_cached_blocks, num_full_blocks):
                block = blocks[i]
                if block.block_hash is not None:
                    parent_hash = block.block_hash
                    continue  # Already cached

                # Get tokens for this block
                start = i * self.block_size
                end = start + self.block_size
                block_tokens = token_ids[start:end]

                # Compute chain hash
                block_hash = compute_block_hash(
                    parent_hash,
                    block_tokens,
                    extra_keys=extra_keys,
                    model_name=self.model_name,
                    cache_namespace=cache_namespace,
                )
                block.block_hash = block_hash
                block.parent_hash = parent_hash
                block.token_count = len(block_tokens)

                # Add to cache
                self.cached_block_hash_to_block.insert(block_hash, block)

                parent_hash = block_hash

    def get_computed_blocks(
        self,
        token_ids: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        claim: bool = False,
        cache_namespace: str = "default",
    ) -> tuple[list[CacheBlock], int]:
        # #1354 audit H3: with claim=True the caller's reference is taken
        # inside the paged locks, in the same hold as the hash lookup. The
        # old contract returned blocks unclaimed and the caller incremented
        # ref_count afterwards, so a block evicted in that gap could be
        # reclaimed under a stale id and then pinned with different content
        # (silent KV hole, garbage decode). A block restored from SSD in this
        # call already holds the lazy-restore pin (ref_count=1) — for the
        # claiming caller that pin transfers, so it is not incremented again
        # (M11: the old flow left the pin + the caller's ref and the block
        # could never be evicted).
        if not self.enable_caching or self.block_size <= 0:
            return [], 0

        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            cached_blocks = []
            parent_hash = None
            num_cached_tokens = 0
            # #1354 H3: blocks restored from SSD during this call already hold
            # the lazy-restore pin, which transfers to the claiming caller.
            restored_ids: set[int] = set()

            num_full_blocks = len(token_ids) // self.block_size

            for i in range(num_full_blocks):
                start = i * self.block_size
                end = start + self.block_size
                block_tokens = token_ids[start:end]
                block_extra_keys = resolve_block_extra_keys(
                    end,
                    extra_keys=extra_keys,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                )

                # Compute expected hash
                block_hash = compute_block_hash(
                    parent_hash,
                    block_tokens,
                    extra_keys=block_extra_keys,
                    model_name=self.model_name,
                    cache_namespace=cache_namespace,
                )

                # Look up in cache
                cached_block = self.cached_block_hash_to_block.get_block(block_hash)

                # Lazy restore: if not in memory but exists on SSD, register it.
                # Audit M11: only on the claiming path. A non-claiming lookup
                # (find_shared_prefix) would allocate the block with the lazy
                # pin (ref_count=1) and nothing would ever claim or release it,
                # so the block became permanently unevictable while the prefix
                # kept matching a block whose data was never loaded.
                if (
                    cached_block is None
                    and claim
                    and self._paged_ssd_cache_manager is not None
                ):
                    if self._paged_ssd_cache_manager.has_block(block_hash):
                        # Use standard allocation path so we handle an empty
                        # free queue gracefully (grow/evict) and keep stats in sync.
                        block = self._allocate_block_internal()
                        if block is not None:
                            block.block_hash = block_hash
                            block.parent_hash = parent_hash
                            block.token_count = self.block_size
                            # P2-22 (#0909 audit): pin block with ref_count=1
                            # during lazy restore so it cannot be immediately
                            # LRU-evicted before the caller claims it via
                            # increment_ref(). _allocate_block_internal already
                            # sets ref_count=1; the old override to 0 created a
                            # window where handle_memory_pressure could evict
                            # the block, turning a cache hit into a miss.
                            self.cached_block_hash_to_block.insert(block_hash, block)
                            cached_block = block
                            restored_ids.add(block.block_id)

                if cached_block is None:
                    self.stats.misses += 1
                    break  # Cache miss, stop here

                if claim and cached_block.block_id not in restored_ids:
                    # Inline increment_ref — all paged locks are already held.
                    cached_block.ref_count += 1
                    cached_block.touch()
                    if cached_block.ref_count == 2:
                        self.stats.shared_blocks += 1

                cached_blocks.append(cached_block)
                parent_hash = block_hash
                num_cached_tokens += self.block_size
                self.stats.hits += 1

            # #1532: terminal partial-block match. store_cache persists the
            # trailing partial block (token_count < block_size), so a repeated
            # prompt reuses its unaligned tail instead of re-prefilling up to
            # block_size-1 tokens on every request. Candidates come from the
            # partial index by chain parent; content is verified by
            # recomputing the chain hash over the request's own tokens.
            if num_cached_tokens < len(token_ids):
                # The full-block loop may have stopped early on a miss; the
                # tail match starts at the matched boundary, not at the
                # arithmetic block count.
                partial_start = num_cached_tokens
                best_block: CacheBlock | None = None
                best_len = 0
                for block_id, saved_hash in self._partial_candidates_locked(
                    parent_hash
                ):
                    block = self.allocated_blocks.get(block_id)
                    if (
                        block is None
                        or block.block_hash is None
                        or block.block_hash != saved_hash
                        or block.parent_hash != parent_hash
                    ):
                        continue
                    tc = block.token_count
                    if (
                        tc <= best_len
                        or tc >= self.block_size
                        or partial_start + tc > len(token_ids)
                    ):
                        continue
                    block_extra_keys = resolve_block_extra_keys(
                        partial_start + tc,
                        extra_keys=extra_keys,
                        extra_key_token_start=extra_key_token_start,
                        extra_key_ranges=extra_key_ranges,
                    )
                    candidate_hash = compute_block_hash(
                        parent_hash,
                        token_ids[partial_start : partial_start + tc],
                        extra_keys=block_extra_keys,
                        model_name=self.model_name,
                        cache_namespace=cache_namespace,
                    )
                    if candidate_hash == block.block_hash:
                        best_block = block
                        best_len = tc
                if best_block is not None:
                    # Same claim protocol as the full-block loop above.
                    best_block.ref_count += 1
                    best_block.touch()
                    if best_block.ref_count == 2:
                        self.stats.shared_blocks += 1
                    cached_blocks.append(best_block)
                    num_cached_tokens += best_len
                    self.stats.hits += 1

        # Lazy restore may have evicted hash entries; flush their
        # invalidation callbacks outside the paged locks (#1269).
        self._flush_content_invalidated()
        return cached_blocks, num_cached_tokens

    def try_claim_terminal_partial(
        self,
        token_ids: list[int],
        matched_len: int,
        parent_hash: BlockHash | None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
    ) -> tuple[int, CacheBlock | None]:
        # #1532 follow-up: fetch_cache's prefix-index hit path returns full
        # blocks only — the index keys on block-chunk-aligned chain hashes, so
        # a request whose tail is one token longer than the stored terminal
        # partial (e.g. stored prompt-end snapshot at N-1, request at N) can
        # never index-match it. This extends an index hit with the same
        # hash-verified terminal partial match that get_computed_blocks
        # performs on the hash-map path. Caller (fetch_cache) has already
        # claimed the full blocks; this claims the partial block for the
        # same request.
        if not self.enable_caching or self.block_size <= 0:
            return 0, None
        if matched_len <= 0 or matched_len >= len(token_ids):
            return 0, None

        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            best_block: CacheBlock | None = None
            best_len = 0
            for block_id, saved_hash in self._partial_candidates_locked(parent_hash):
                block = self.allocated_blocks.get(block_id)
                if (
                    block is None
                    or block.block_hash is None
                    or block.block_hash != saved_hash
                    or block.parent_hash != parent_hash
                ):
                    continue
                tc = block.token_count
                if (
                    tc <= best_len
                    or tc >= self.block_size
                    or matched_len + tc > len(token_ids)
                ):
                    continue
                block_extra_keys = resolve_block_extra_keys(
                    matched_len + tc,
                    extra_keys=extra_keys,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                )
                candidate_hash = compute_block_hash(
                    parent_hash,
                    token_ids[matched_len : matched_len + tc],
                    extra_keys=block_extra_keys,
                    model_name=self.model_name,
                    cache_namespace=cache_namespace,
                )
                if candidate_hash == block.block_hash:
                    best_block = block
                    best_len = tc
            if best_block is None:
                return 0, None
            best_block.ref_count += 1
            best_block.touch()
            if best_block.ref_count == 2:
                self.stats.shared_blocks += 1
            self.stats.hits += 1

        self._flush_content_invalidated()
        return best_len, best_block

    def _partial_candidates_locked(
        self, parent_hash: BlockHash | None
    ) -> list[tuple[int, BlockHash]]:
        """Return live (block_id, block_hash) partial entries for a parent.

        Caller must hold the paged locks (same hold as get_computed_blocks).
        Stale entries — freed, evicted, or block_id reused by other content —
        are pruned here so the index cannot grow without bound.
        """
        entries = self._partial_blocks_by_parent.get(parent_hash)
        if not entries:
            return []
        live: list[tuple[int, BlockHash]] = []
        for block_id, saved_hash in entries:
            block = self.allocated_blocks.get(block_id)
            if block is not None and block.block_hash == saved_hash:
                live.append((block_id, saved_hash))
        if len(live) != len(entries):
            if live:
                self._partial_blocks_by_parent[parent_hash] = live
            else:
                self._partial_blocks_by_parent.pop(parent_hash, None)
        return live

    # =========================================================================
    # Legacy hash methods (for backwards compatibility)
    # =========================================================================

    def find_cached_block(
        self,
        tokens: list[int],
        parent_hash: BlockHash | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> CacheBlock | None:
        """
        Find a cached block matching the given tokens using chain hash.

        Args:
            tokens: Token IDs to look up
            parent_hash: Hash of the parent block (for chain), or None for first block
            extra_keys: Additional keys for hash (e.g., VLM image hash)

        Returns:
            Cached block if found, None otherwise
        """
        if not self.enable_caching:
            return None

        with self._hash_map_lock:
            block_hash = compute_block_hash(
                parent_hash,
                tokens,
                extra_keys=extra_keys,
                model_name=self.model_name,
                cache_namespace=cache_namespace,
            )
            block = self.cached_block_hash_to_block.get_block(block_hash)
            if block:
                block.touch()
                self.stats.hits += 1
                self.record_prefix_refetch(block_hash)
                return block

            self.stats.misses += 1
            return None

    def register_block_hash(
        self,
        block: CacheBlock,
        tokens: list[int],
        parent_hash: BlockHash | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        cache_namespace: str = "default",
    ) -> None:
        """
        Register a block's hash for deduplication using chain hash.

        Args:
            block: Block to register
            tokens: Token IDs in this block
            parent_hash: Hash of the parent block (for chain), or None for first block
            extra_keys: Additional keys for hash (e.g., VLM image hash)
        """
        if not self.enable_caching:
            return

        with self._block_table_lock, self._hash_map_lock:
            block_hash = compute_block_hash(
                parent_hash,
                tokens,
                extra_keys=extra_keys,
                model_name=self.model_name,
                cache_namespace=cache_namespace,
            )
            block.block_hash = block_hash
            self.cached_block_hash_to_block.insert(block_hash, block)

            if 0 < len(tokens) < self.block_size:
                # #1532: index terminal partial blocks by chain parent for
                # get_computed_blocks' tail match. Capped lists keep the index
                # bounded; stale entries are pruned lazily at lookup.
                entries = self._partial_blocks_by_parent.setdefault(parent_hash, [])
                entries.append((block.block_id, block_hash))
                if len(entries) > 8:
                    del entries[:-8]
                if len(self._partial_blocks_by_parent) > 4096:
                    self._partial_blocks_by_parent.pop(
                        next(iter(self._partial_blocks_by_parent))
                    )

    # =========================================================================
    # Block Table Management
    # =========================================================================

    def create_block_table(self, request_id: str) -> BlockTable:
        """Create a new block table for a request."""
        with self._block_table_lock:
            table = BlockTable(request_id=request_id, generation=self._generation)
            self.request_tables[request_id] = table
            return table

    def get_block_table(self, request_id: str) -> BlockTable | None:
        """Get block table for a request."""
        with self._block_table_lock:
            return self.request_tables.get(request_id)

    def get_or_create_block_table(self, request_id: str) -> BlockTable:
        """Get or create block table for a request."""
        with self._block_table_lock:
            if request_id not in self.request_tables:
                self.request_tables[request_id] = BlockTable(
                    request_id=request_id, generation=self._generation
                )
            return self.request_tables[request_id]

    def delete_block_table(self, request_id: str) -> None:
        """Delete a table and release only claims still owned by that table."""
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            table = self.request_tables.pop(request_id, None)
            if table:
                self._release_table_blocks_impl(table, 0, free=True)
                table.block_ids = []
                if hasattr(table, "block_hashes"):
                    table.block_hashes = []
                if hasattr(table, "block_epochs"):
                    table.block_epochs = []
                table.num_tokens = 0
        self._flush_content_invalidated()

    def detach_request_table(self, request_id: str) -> BlockTable | None:
        # Pop a request's block table from tracking WITHOUT freeing the
        # underlying blocks. Used by the store_cache worker after
        # release_for_eviction has already decremented refs to 0: the
        # cached blocks stay in the hash index (findable for future prefix
        # reuse) and become reclaimable by LRU eviction. Calling
        # delete_block_table here instead would double-decrement refs
        # (release_for_eviction already ran) and pop the block out of the
        # hash index, defeating cross-request prefix caching.
        with self._block_table_lock:
            return self.request_tables.pop(request_id, None)

    def claim_block_for_table(self, table: BlockTable, block: CacheBlock) -> None:
        with self._block_table_lock:
            if table.generation != self._generation:
                raise ValueError("Cannot claim a block for a stale block table")
            block.ref_count += 1
            block.touch()
            if block.ref_count == 2:
                self.stats.shared_blocks += 1
            self.record_block_claim(table, block)

    def record_block_claim(self, table: BlockTable, block: CacheBlock) -> None:
        with self._block_table_lock:
            table.block_hashes.append(block.block_hash)
            table.block_epochs.append(
                self._block_allocation_epochs.get(block.block_id, 0)
            )

    def add_block_to_table(
        self,
        table: BlockTable,
        block: CacheBlock,
        tokens_in_block: int,
    ) -> None:
        """Add a block to a block table."""
        with self._block_table_lock:
            table.block_ids.append(block.block_id)
            self.record_block_claim(table, block)
            block.token_count = tokens_in_block
            table.num_tokens += tokens_in_block
            self.stats.total_tokens_cached += tokens_in_block

    # =========================================================================
    # Prefix Sharing & COW
    # =========================================================================

    def find_shared_prefix(
        self,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
    ) -> tuple[list[int], list[int]]:
        """
        Find shared prefix blocks for a token sequence.

        Uses get_computed_blocks for consistent chain-hash lookup.
        """
        cached_blocks, num_cached_tokens = self.get_computed_blocks(
            tokens,
            extra_keys=extra_keys,
            extra_key_token_start=extra_key_token_start,
            extra_key_ranges=extra_key_ranges,
            cache_namespace=cache_namespace,
        )

        shared_block_ids = [b.block_id for b in cached_blocks]
        remaining_tokens = tokens[num_cached_tokens:]

        return shared_block_ids, remaining_tokens

    def fork_block_table(
        self,
        source_table: BlockTable,
        new_request_id: str,
    ) -> BlockTable:
        """
        Fork a block table for a new request (COW).
        """
        with self._block_table_lock, self._hash_map_lock:
            if source_table.generation != self._generation:
                raise ValueError("Cannot fork a stale block table")
            for index, block_id in enumerate(source_table.block_ids):
                if not self._table_claim_matches(
                    source_table, index, self.allocated_blocks.get(block_id)
                ):
                    raise ValueError("Cannot fork a stale block table claim")
            new_table = source_table.copy(new_request_id)

            for block_id in new_table.block_ids:
                # Inline increment_ref (lock already held)
                if block_id in self.allocated_blocks:
                    blk = self.allocated_blocks[block_id]
                    blk.ref_count += 1
                    blk.last_access = time.time()
                    if blk.ref_count == 2:
                        self.stats.shared_blocks += 1

            self.request_tables[new_request_id] = new_table

            logger.debug(
                f"Forked block table: {source_table.request_id} -> {new_request_id}, "
                f"blocks={len(new_table.block_ids)}"
            )

            return new_table

    def get_blocks_for_generation(
        self,
        table: BlockTable,
    ) -> tuple[list[CacheBlock], bool]:
        """
        Get blocks for generation, applying COW if needed.
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            blocks = []
            was_copied = False

            for i, block_id in enumerate(table.block_ids):
                block = self.allocated_blocks.get(block_id)
                if not block:
                    continue

                if block.is_shared():
                    # Inline _cow_copy_block + allocate_block (locks already held)
                    if self.free_block_queue.num_free_blocks == 0:
                        # #1352 H1: COW needs a private block. Grow the pool,
                        # then reclaim ref-0 cached blocks; if both fail, fail
                        # the allocation visibly. Reusing the still-shared
                        # block would let this request write KV that another
                        # request still references.
                        self._grow_blocks(
                            min(256, self.max_blocks - self._current_allocated_count)
                        )
                        if self.free_block_queue.num_free_blocks == 0:
                            self._evict_cached_blocks_locked(1)
                        if self.free_block_queue.num_free_blocks == 0:
                            from ..server_metrics import get_server_metrics

                            get_server_metrics().record_kv_block_oob("cow")
                            # #2111: this raise kills the request — no pause
                            # alternative exists yet.
                            get_server_metrics().record_request_pressure_kill("cow")
                            logger.error(
                                "COW allocation failed for block %d (request=%s): "
                                "no free blocks (max_blocks=%d allocated=%d)",
                                block.block_id,
                                table.request_id,
                                self.max_blocks,
                                self._current_allocated_count,
                            )
                            raise CacheEvictionError(
                                f"COW allocation failed for block {block.block_id} "
                                f"(request={table.request_id}): no free blocks "
                                f"(max_blocks={self.max_blocks})"
                            )
                    new_block = self.free_block_queue.popleft()
                    if self.enable_caching:
                        # Inline _maybe_evict_cached_block
                        if new_block.block_hash is not None:
                            self.cached_block_hash_to_block.pop(
                                new_block.block_hash, new_block.block_id
                            )
                    new_block.ref_count = 1
                    new_block.touch()
                    self._allocation_epoch += 1
                    self._block_allocation_epochs[new_block.block_id] = (
                        self._allocation_epoch
                    )
                    self.allocated_blocks[new_block.block_id] = new_block
                    new_block.token_count = block.token_count
                    # #1352 H2: a COW copy holds no KV until it is written, so
                    # it must not inherit the source hash — a hash lookup could
                    # then serve an empty block. The normal write path
                    # (cache_full_blocks / store_cache) registers it once full.
                    new_block.reset_hash()
                    block.ref_count -= 1
                    if block.ref_count == 1:
                        self.stats.shared_blocks -= 1
                    table.block_ids[i] = new_block.block_id
                    if i < len(table.block_hashes):
                        table.block_hashes[i] = None
                    if i < len(table.block_epochs):
                        table.block_epochs[i] = self._block_allocation_epochs[
                            new_block.block_id
                        ]
                    blocks.append(new_block)
                    was_copied = True
                    self.stats.cow_copies += 1
                else:
                    blocks.append(block)

                # Inline touch (lock already held)
                block.last_access = time.time()

        # #1352: COW may have evicted ref-0 cached blocks above; flush their
        # queued invalidation callbacks with no paged lock held (#1269).
        self._flush_content_invalidated()
        return blocks, was_copied

    # Audit 1019 L16: the standalone _cow_copy_block() helper was removed. It
    # diverged from the inline COW in get_blocks_for_generation (no metrics,
    # no free-queue growth, no pool-exhaustion error) and had no production
    # caller — only a test kept it alive.

    # =========================================================================
    # Legacy allocation methods (for backwards compatibility)
    # =========================================================================

    def allocate_blocks_for_tokens(self, num_tokens: int) -> list[CacheBlock]:
        """Allocate enough blocks to hold num_tokens."""
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        return self.get_new_blocks(num_blocks_needed)

    # =========================================================================
    # Eviction
    # =========================================================================

    def _evict_lru_blocks_locked(self, num_blocks: int) -> int:
        """Evict LRU blocks — caller must hold _block_table_lock, _hash_map_lock, _free_queue_lock."""
        evicted = 0
        purged_orphans = 0
        curr = self.free_block_queue.fake_head.next_free_block
        while curr is not None and curr is not self.free_block_queue.fake_tail:
            if evicted >= num_blocks:
                break
            if curr.ref_count > 0 or bool(curr.is_null):
                curr = curr.next_free_block
                continue
            # P3-1: remember the parent hash before reset so we can cascade
            # to orphaned descendants — blocks whose chain parent was this
            # block are now unreachable via the hash chain and would linger
            # in the hash map until LRU eventually reaches them.
            evicted_parent_hash = curr.block_hash
            if curr.block_hash is not None:
                self._record_evicted_prefix(curr.block_hash, curr.token_count)
                self.cached_block_hash_to_block.pop(curr.block_hash, None)
            self.stats.total_tokens_cached -= curr.token_count
            curr.reset_hash()
            self._notify_block_content_invalidated(curr.block_id)
            curr.token_count = 0
            if curr.block_id in self.allocated_blocks:
                del self.allocated_blocks[curr.block_id]
                self.stats.allocated_blocks -= 1
            self.stats.evictions += 1
            evicted += 1
            curr = curr.next_free_block
            if evicted_parent_hash is not None:
                # Audit M18: keep the two counts apart. The cascade only
                # purges stale hash entries for orphaned descendants — it
                # does NOT free a block — so folding it into `evicted` made
                # callers believe they had reclaimed N blocks and exit the
                # eviction loop early with the pool still full.
                cascaded = self._cascade_evict_orphans_locked(evicted_parent_hash)
                purged_orphans += cascaded
        if evicted > 0 or purged_orphans > 0:
            logger.info(
                "Evicted %d LRU blocks from cache (%d orphaned hash entries purged)",
                evicted,
                purged_orphans,
            )
        return evicted

    def _cascade_evict_orphans_locked(self, parent_hash: BlockHash) -> int:
        # P3-1: a parent block's hash entry was just removed. Descendants whose
        # chain parent was that block are now unreachable via the hash chain
        # and their stale entries linger in cached_block_hash_to_block until
        # LRU reuse eventually clears them. Drop those entries eagerly here.
        # We only clear ref-0 descendants (the block itself stays in the free
        # queue for reuse — free_block already reclaimed its memory; we are
        # only purging the stale hash lookup so a future prefix walk stops at
        # the broken link instead of matching an orphaned child).
        evicted = 0
        work = [parent_hash]
        max_cascade = 256
        scanned = 0
        while work and scanned < max_cascade:
            ph = work.pop()
            scanned += 1
            orphans: list[tuple[BlockHash, int, CacheBlock]] = []
            for b_hash, entry in list(self.cached_block_hash_to_block._cache.items()):
                blocks = entry if isinstance(entry, dict) else {entry.block_id: entry}
                for block in blocks.values():
                    if block.parent_hash == ph and block.ref_count <= 0:
                        orphans.append((b_hash, block.block_id, block))
            for b_hash, block_id, block in orphans:
                if block.ref_count > 0:
                    continue
                child_hash = block.block_hash
                self.cached_block_hash_to_block.pop(b_hash, block_id)
                block.reset_hash()
                self._notify_block_content_invalidated(block.block_id)
                evicted += 1
                if child_hash is not None:
                    work.append(child_hash)
        if evicted > 0:
            logger.info(
                "Cascade-cleared %d orphaned descendant hash entries (scanned=%d)",
                evicted,
                scanned,
            )
        return evicted

    def evict_lru_blocks(self, num_blocks: int) -> int:
        """Evict least recently used free blocks from the cache."""
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            evicted = self._evict_lru_blocks_locked(num_blocks)
        self._flush_content_invalidated()
        return evicted

    def _init_eviction_ledger(self, cap: int = 8192) -> None:
        self._evicted_prefix_ledger: OrderedDict[BlockHash, tuple[int, float]] = (
            OrderedDict()
        )
        self._evicted_prefix_ledger_cap = cap

    def _record_evicted_prefix(self, block_hash: BlockHash, tokens: int) -> None:
        ledger = self._evicted_prefix_ledger
        ledger[block_hash] = (tokens, time.monotonic())
        while len(ledger) > self._evicted_prefix_ledger_cap:
            ledger.popitem(last=False)

    def record_prefix_refetch(self, block_hash: BlockHash) -> None:
        entry = self._evicted_prefix_ledger.pop(block_hash, None)
        if entry is None:
            return
        tokens, evicted_at = entry
        self.stats.evicted_refetch_count += 1
        self.stats.evicted_refetch_tokens += tokens
        self.stats.evicted_refetch_latency_ms_sum += (
            time.monotonic() - evicted_at
        ) * 1000.0

    def handle_memory_pressure(self, requested_blocks: int) -> bool:
        """Handle memory pressure by evicting blocks."""
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            if self.free_block_queue.num_free_blocks >= requested_blocks:
                ok = True
            else:
                needed = requested_blocks - self.free_block_queue.num_free_blocks
                self._evict_lru_blocks_locked(needed)
                if self.free_block_queue.num_free_blocks < requested_blocks:
                    # Free-queue LRU exhausted — reclaim ref==0 cached blocks
                    # that survived request completion (store_cache worker
                    # retains them in the hash index for prefix reuse). Evict
                    # oldest by last_access so hot prefixes stay resident.
                    still_needed = (
                        requested_blocks - self.free_block_queue.num_free_blocks
                    )
                    self._evict_cached_blocks_locked(still_needed)
                ok = self.free_block_queue.num_free_blocks >= requested_blocks
        self._flush_content_invalidated()
        return ok

    def _evict_cached_blocks_locked(self, num_blocks: int) -> int:
        # Evict ref==0 cached blocks still held in allocated_blocks (kept
        # findable in the hash index for prefix reuse by the store_cache
        # worker's clear_request_entry_no_free path). Caller must hold all
        # 3 locks. Evicts oldest by last_access; skips ref>0 (in-use) and
        # null blocks.
        if num_blocks <= 0:
            return 0
        candidates = [
            b
            for b in self.allocated_blocks.values()
            if b.ref_count <= 0 and not b.is_null and b.block_hash is not None
        ]
        if not candidates:
            return 0
        candidates.sort(key=lambda b: b.last_access)
        evicted = 0
        for block in candidates:
            if evicted >= num_blocks:
                break
            freed_parent_hash = block.block_hash
            self._record_evicted_prefix(block.block_hash, block.token_count)
            self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
            self.stats.total_tokens_cached -= block.token_count
            block.reset_hash()
            self._notify_block_content_invalidated(block.block_id)
            block.token_count = 0
            if block.block_id in self.allocated_blocks:
                del self.allocated_blocks[block.block_id]
                self.stats.allocated_blocks -= 1
            self.stats.free_blocks += 1
            self.free_block_queue.append(block)
            self.stats.evictions += 1
            evicted += 1
            if freed_parent_hash is not None:
                evicted += self._cascade_evict_orphans_locked(freed_parent_hash)
        if evicted > 0:
            logger.info("Evicted %d cached prefix blocks (LRU by last_access)", evicted)
        return evicted

    # =========================================================================
    # Statistics and Properties
    # =========================================================================

    @property
    def free_blocks(self) -> int:
        """Number of free blocks available."""
        return self.free_block_queue.num_free_blocks

    @property
    def usage(self) -> float:
        """Cache usage ratio (0.0 to 1.0)."""
        # #1033: denominator is the real (lazily-grown) pool size, not
        # max_blocks. The pool starts at initial_blocks and grows on demand,
        # so max_blocks overstates the denominator until fully grown, skewing
        # the ratio. _current_allocated_count tracks the blocks actually
        # created (see _grow_blocks).
        total = self._current_allocated_count - 1  # Exclude null block
        if total == 0:
            return 0.0
        return 1.0 - (self.free_blocks / total)

    def get_stats(self) -> PagedCacheStats:
        """Get current cache statistics."""
        with self._block_table_lock, self._free_queue_lock:
            self.stats.shared_blocks = sum(
                1 for b in self.allocated_blocks.values() if b.ref_count > 1
            )
            self.stats.free_blocks = self.free_block_queue.num_free_blocks
            return self.stats

    def get_stats_snapshot(self) -> PagedCacheStats:
        from dataclasses import replace

        # Read-only observability view. Counters are last-maintained values;
        # unlike get_stats(), this never takes cache locks or recomputes sharing.
        return replace(self.stats)

    def get_memory_usage_snapshot(self) -> dict[str, Any]:
        stats = self.get_stats_snapshot()
        return {
            "block_size": self.block_size,
            "max_blocks": self.max_blocks,
            "allocated_blocks": stats.allocated_blocks,
            "free_blocks": self.free_block_queue.num_free_blocks,
            "shared_blocks": stats.shared_blocks,
            "total_tokens_cached": stats.total_tokens_cached,
            "utilization": stats.allocated_blocks / self.max_blocks,
            "cache_hit_rate": (
                stats.hits / (stats.hits + stats.misses)
                if (stats.hits + stats.misses) > 0
                else 0
            ),
        }

    def get_memory_usage(self) -> dict[str, Any]:
        """Get memory usage information."""
        with self._block_table_lock, self._free_queue_lock:
            stats = self.get_stats()
            return {
                "block_size": self.block_size,
                "max_blocks": self.max_blocks,
                "allocated_blocks": stats.allocated_blocks,
                "free_blocks": stats.free_blocks,
                "shared_blocks": stats.shared_blocks,
                "total_tokens_cached": stats.total_tokens_cached,
                "utilization": stats.allocated_blocks / self.max_blocks,
                "cache_hit_rate": (
                    stats.hits / (stats.hits + stats.misses)
                    if (stats.hits + stats.misses) > 0
                    else 0
                ),
            }

    def reset_stats(self) -> None:
        """Reset statistics counters."""
        # stats are simple counters — no lock needed
        self.stats.hits = 0
        self.stats.misses = 0
        self.stats.cow_copies = 0
        self.stats.evictions = 0

    def reset_prefix_cache(self) -> bool:
        """Reset the prefix cache."""
        with self._hash_map_lock, self._free_queue_lock:
            num_used = self.max_blocks - self.free_block_queue.num_free_blocks
            if num_used > 1:  # null_block is always "used"
                logger.warning(f"Cannot reset cache: {num_used - 1} blocks in use")
                return False

            self.cached_block_hash_to_block.clear()
            self._partial_blocks_by_parent.clear()

            for block in self.blocks:
                block.reset_hash()

            self.stats.evictions = 0
            self.stats.hits = 0
            self.stats.misses = 0

            logger.info("Prefix cache reset successfully")
            return True

    def clear(self) -> int:
        """
        Clear all cached data and reset to initial block count.

        Returns:
            Number of entries cleared.
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            self._generation += 1
            # Count entries before clearing
            cleared_count = len(self.allocated_blocks) - 1  # Exclude null block

            # Fire block-content invalidation callbacks for every allocated block
            # so external indexes (RadixPrefixCache trie, BlockAwarePrefixCache
            # _prefix_index, BoundarySnapshotSSDStore) detach stale block_id
            # pointers BEFORE block_ids get reallocated to new content. Without
            # this, a post-clear fetch hits a stale index -> wrong KV (#808 P0).
            stale_block_ids = [
                b.block_id for b in self.allocated_blocks.values() if not b.is_null
            ]

            # Reset to initial blocks (memory optimization)
            initial_count = min(self.initial_blocks, self.max_blocks)
            self._current_allocated_count = initial_count

            # Recreate blocks and queue with only initial blocks
            self.blocks = [CacheBlock(block_id=i) for i in range(initial_count)]
            self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

            self.cached_block_hash_to_block.clear()
            self._partial_blocks_by_parent.clear()
            self.request_tables.clear()
            self.allocated_blocks.clear()

            # Reserve null block
            self.null_block = self.free_block_queue.popleft()
            self.null_block.is_null = True
            self.null_block.ref_count = 1
            self.allocated_blocks[self.null_block.block_id] = self.null_block

            self.stats = PagedCacheStats(
                total_blocks=initial_count,
                allocated_blocks=1,
                free_blocks=initial_count - 1,
            )

            # Notify external indexes after maps are rebuilt so callbacks reading
            # paged state see a consistent pool.
            for bid in stale_block_ids:
                self._notify_block_content_invalidated(bid)

            logger.info(
                f"PagedCacheManager cleared (reset to {initial_count} initial blocks, "
                f"invalidated {len(stale_block_ids)} external index entries)"
            )

            return max(0, cleared_count)

    # =========================================================================
    # SSD Cache Support
    # =========================================================================

    def get_evictable_blocks(self, count: int) -> list[CacheBlock]:
        """
        Get LRU blocks that can be evicted (metadata cleared).

        In paged SSD-only mode, blocks don't store data in GPU memory,
        so this returns blocks that can be freed from the metadata index.

        Args:
            count: Maximum number of blocks to return.

        Returns:
            List of evictable blocks in LRU order.
        """
        with self._block_table_lock, self._free_queue_lock:
            candidates = []

            # Iterate through free queue (LRU order)
            current = self.free_block_queue.fake_head.next_free_block
            while (
                current is not None
                and current != self.free_block_queue.fake_tail
                and len(candidates) < count
            ):
                # Block must not be null and have ref_count == 0
                if not current.is_null and current.ref_count == 0:
                    candidates.append(current)
                current = current.next_free_block

            # Also check allocated blocks with ref_count == 0 (not in free queue yet)
            if len(candidates) < count:
                # #1039: O(1) dedup via block_id set. The old
                # `block not in candidates` was an O(len(candidates)) field-wise
                # `__eq__` scan per block, making this pass O(N*F) under the lock
                # (F = free-queue length). The set keeps it O(N).
                seen_ids = {b.block_id for b in candidates}
                remaining = [
                    block
                    for block in self.allocated_blocks.values()
                    if (
                        not block.is_null
                        and block.ref_count == 0
                        and block.block_id not in seen_ids
                    )
                ]

                # #1039 note: kept the C-Timsort `sort` rather than
                # `heapq.nsmallest` top-K — benchmarked at N=100k, nsmallest is
                # a pure-Python heap loop and 1.7-3.5x SLOWER than the C sort
                # for K>=2% of N, so the sort is not the spike; the O(N*F)
                # dedup above is.
                remaining.sort(key=lambda b: b.last_access)
                candidates.extend(remaining[: count - len(candidates)])

            return candidates[:count]

    def mark_block_cold(self, block_id: int) -> bool:
        """
        Mark a block as evicted (metadata preserved).

        In paged SSD-only mode, this is a no-op since block data is always on paged SSD.
        Kept for API compatibility.

        Args:
            block_id: Block ID to mark.

        Returns:
            True if successful, False if block not found or has data users.
        """
        with self._block_table_lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found")
                return False

            if block.ref_count > 0:
                logger.warning(
                    f"Cannot mark block {block_id}: ref_count={block.ref_count}"
                )
                return False

            if block.is_null:
                logger.warning("Cannot mark null block")
                return False

            # In paged SSD-only mode, data is already on paged SSD
            self.stats.evictions += 1

            logger.debug(
                f"Marked block {block_id} "
                f"(hash={block.block_hash.hex()[:16] if block.block_hash else 'None'}...)"
            )
            return True

    def evict_block_permanently(self, block_id: int) -> bool:
        """
        Evict a block permanently (removes from metadata index).

        This method:
        - Removes from hash cache (block won't be found in cache lookups)
        - Returns block to free queue (can be reallocated)
        - Removes from allocated_blocks

        Note: In paged SSD-only mode, the data remains on paged SSD and may be deleted
        by PagedSSDCacheManager's LRU eviction if needed.

        Args:
            block_id: Block ID to evict.

        Returns:
            True if successful, False if block not found or in use.
        """
        with self._block_table_lock, self._hash_map_lock, self._free_queue_lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found for permanent eviction")
                return False

            if block.ref_count > 0:
                logger.warning(
                    f"Cannot permanently evict block {block_id}: ref_count={block.ref_count}"
                )
                return False

            if block.is_null:
                logger.warning("Cannot evict null block")
                return False

            # Remove from hash cache
            if block.block_hash is not None:
                self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
                self._notify_block_content_invalidated(block_id)

            # Clear metadata
            block.reset_hash()
            block.token_count = 0

            # Remove from allocated_blocks and add to free queue
            if block_id in self.allocated_blocks:
                del self.allocated_blocks[block_id]
                self.stats.allocated_blocks -= 1

            # #1016: if the block is already in the free queue (freed by
            # free_block / free_blocks_batch before this call), do NOT
            # append again — a double-append links the same node twice,
            # corrupting the list and inflating free_blocks.
            if not self.free_block_queue.is_in_queue(block):
                self.free_block_queue.append(block)
                self.stats.free_blocks += 1
            self.stats.evictions += 1

            logger.debug(f"Permanently evicted block {block_id}")
            return True

    def _evict_block_permanently_inline(self, block_id: int) -> bool:
        """Lock-free version for use when caller already holds all three locks."""
        if block_id >= len(self.blocks):
            logger.warning(f"Block {block_id} not found for permanent eviction")
            return False
        block = self.blocks[block_id]
        if block.ref_count > 0:
            logger.warning(
                f"Cannot permanently evict block {block_id}: ref_count={block.ref_count}"
            )
            return False
        if block.is_null:
            logger.warning("Cannot evict null block")
            return False
        if block.block_hash is not None:
            self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
        block.reset_hash()
        block.token_count = 0
        if block_id in self.allocated_blocks:
            del self.allocated_blocks[block_id]
            self.stats.allocated_blocks -= 1
        # #1016: guard against double-append (see evict_block_permanently).
        if not self.free_block_queue.is_in_queue(block):
            self.free_block_queue.append(block)
            self.stats.free_blocks += 1
        self.stats.evictions += 1
        return True

    def restore_block(
        self,
        block_id: int,
        cache_data: list[tuple[Any, Any]],
    ) -> bool:
        """
        Restore block data from cold storage.

        In paged SSD-only mode, this is a no-op since data is always loaded
        directly from paged SSD when needed. Kept for API compatibility.

        Args:
            block_id: Block ID to restore.
            cache_data: KV cache data (unused in paged SSD-only mode).

        Returns:
            True if successful, False if block not found.
        """
        with self._block_table_lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found for restoration")
                return False

            block.touch()

            logger.debug(
                f"Block {block_id} touched "
                f"(hash={block.block_hash.hex()[:16] if block.block_hash else 'None'}...)"
            )
            return True

    def get_cold_blocks(self) -> list[CacheBlock]:
        """
        Get all blocks that have data on paged SSD.

        In paged SSD-only mode, returns all blocks with block_hash set
        (i.e., blocks that have data stored on paged SSD).

        Returns:
            List of blocks with paged SSD data.
        """
        with self._block_table_lock:
            return [
                b for b in self.blocks if b.block_hash is not None and not b.is_null
            ]

    @property
    def cold_block_count(self) -> int:
        """Number of blocks with data on paged SSD."""
        with self._block_table_lock:
            return sum(
                1 for b in self.blocks if b.block_hash is not None and not b.is_null
            )

    def get_ref_count_distribution(self) -> dict[int, int]:
        """
        Get distribution of blocks by ref_count.

        Returns:
            Dict mapping ref_count -> number of blocks with that count.
            Only includes ref_counts that have at least one block.
        """
        with self._block_table_lock:
            distribution: dict[int, int] = {}
            for block in self.allocated_blocks.values():
                rc = block.ref_count
                distribution[rc] = distribution.get(rc, 0) + 1
            return distribution

    def get_ref_count_summary(self) -> str:
        """
        Get a compact string summary of ref_count distribution.

        Returns:
            String like "rc0=5(ssd=3),rc1=100" showing counts per ref_count.
            In paged SSD-only mode, all blocks have data on paged SSD.
        """
        dist = self.get_ref_count_distribution()
        if not dist:
            return "rc=none"

        # Count blocks with paged SSD data (blocks with block_hash)
        ssd_count = 0
        with self._block_table_lock:
            for block in self.allocated_blocks.values():
                if block.ref_count == 0 and block.block_hash is not None:
                    ssd_count += 1

        parts = []
        for k, v in sorted(dist.items()):
            if k == 0:
                # Show paged SSD count for rc0
                parts.append(f"rc0={v}(ssd={ssd_count})")
            else:
                parts.append(f"rc{k}={v}")
        return ",".join(parts)

    # =========================================================================
    # CacheManager ABC Interface Implementation
    # =========================================================================

    def fetch(self, key: Any) -> tuple[Any | None, bool]:
        """
        Fetch a cached block by its hash.

        Args:
            key: BlockHash (bytes) to look up.

        Returns:
            Tuple of (CacheBlock, True) if found, (None, False) otherwise.
        """
        if not isinstance(key, bytes):
            return None, False

        block = self.get_cached_block(BlockHash(key))
        if block is not None:
            return block, True
        return None, False

    def store(self, key: Any, value: Any) -> bool:
        """
        Store a block in the cache.

        For PagedCacheManager, use allocate_block() and register_block_hash()
        for the full workflow. This method provides a simplified interface.

        Args:
            key: BlockHash (bytes) for the block.
            value: CacheBlock to store.

        Returns:
            True if stored successfully.
        """
        if not isinstance(key, bytes) or not isinstance(value, CacheBlock):
            return False

        with self._hash_map_lock:
            block_hash = BlockHash(key)
            value.block_hash = block_hash
            self.cached_block_hash_to_block.insert(block_hash, value)
            return True

    def evict(self, key: Any) -> bool:
        """
        Evict a specific block from the cache.

        Args:
            key: BlockHash (bytes) or block_id (int) to evict.

        Returns:
            True if evicted, False if not found.
        """
        if isinstance(key, bytes):
            # Evict by block hash
            block = self.cached_block_hash_to_block.get_block(BlockHash(key))
            if block is not None:
                return self.evict_block_permanently(block.block_id)
            return False
        elif isinstance(key, int):
            # Evict by block ID
            return self.evict_block_permanently(key)
        return False

    @property
    def size(self) -> int:
        """
        Get the current number of allocated blocks.

        Returns:
            Number of allocated blocks (excluding null block).
        """
        return max(0, len(self.allocated_blocks) - 1)  # Exclude null block

    @property
    def max_size(self) -> int:
        """
        Get the maximum number of blocks.

        Returns:
            Maximum number of blocks.
        """
        return self.max_blocks
