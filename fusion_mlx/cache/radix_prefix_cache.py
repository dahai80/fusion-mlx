# SPDX-License-Identifier: Apache-2.0
"""True radix-tree prefix KV cache.

Drop-in alternative to ``BlockAwarePrefixCache``. Instead of hashing whole
block sequences and hoping for an exact prefix collision, this walks a radix
trie over token-id blocks and returns the longest *real* prefix that has
cached KV blocks. Selected via env ``FUSION_MLX_PREFIX_CACHE=radix``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .paged_cache import BlockTable, PagedCacheManager
from .prefix_cache import BlockAwarePrefixCache, BlockCacheEntry

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _RadixNode:
    # token-id key for the edge into this node (block-aligned tuple; the
    # leading element is the tenant salt for tenant-namespaced nodes, see
    # issue #2000)
    key: tuple[int, ...] = ()
    # physical block id backing this node's KV, if materialized
    block_id: int | None = None
    # children keyed by their FULL edge key tuple (first token id, plus the
    # tenant salt prefix for namespaced nodes) for O(1) descent. Full-tuple
    # keying lets a salted block and the plain block with the same tokens
    # coexist as siblings without colliding on a first-token key (#2000).
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)
    # parent link + the key under which this node sits in parent.children,
    # so a freed block whose node is now a dead leaf (no block_id, no
    # children) can be unlinked up the trie instead of accumulating
    # forever (E-33). None on the root.
    parent: _RadixNode | None = None
    parent_key: tuple[int, ...] | None = None
    # last access epoch for LRU eviction
    last_access: float = 0.0
    # number of cached token positions this node represents
    num_tokens: int = 0
    # tenant namespace this node belongs to, if tenant-salted (#2000)
    tenant: str | None = None

    def is_leaf(self) -> bool:
        return not self.children


class RadixPrefixCache:
    """Radix-trie prefix cache over token-id blocks.

    Public surface mirrors ``BlockAwarePrefixCache`` so the scheduler /
    engine can swap implementations with no call-site changes: ``fetch_cache``,
    ``store_cache``, ``release_cache``, ``clear_request_entry``, ``fork_cache``,
    ``block_size``.

    Tenant isolation (#2000): when a fetch/store carries ``tenant_id``,
    blocks beyond the registered shared-prefix head are keyed with a
    tenant salt, so one tenant can never hit or evict-pollute another
    tenant's cached prefixes. Registered shared prefixes (static kernel
    System Prompt, identical bytes across tenants) stay on plain keys and
    remain globally shared.
    """

    # Scheduler feature probe: this implementation understands the
    # ``tenant_id`` kwarg on fetch/store (#2000).
    supports_tenant_namespace = True

    # Env knob: per-tenant cap on salted trie nodes. 0 (default) = unlimited.
    TENANT_QUOTA_ENV = "FUSION_MLX_TENANT_KV_NODE_QUOTA"

    def __init__(
        self,
        model: Any,
        paged_cache_manager: PagedCacheManager,
        paged_ssd_cache_manager: Any | None = None,
        paged_ssd_turboquant: bool = False,
        prefix_quota_bytes: int | None = None,
    ):
        self.model = model
        self.model_key = id(model)
        self.paged_cache = paged_cache_manager
        self.block_size = paged_cache_manager.block_size
        self.expected_num_layers = self._get_model_num_layers(model)

        # KV persistence (extraction + SSD save + reconstruction) is delegated
        # to a BlockAwarePrefixCache over the SAME paged cache manager. The
        # radix trie below is a pure token-id index over the block_ids
        # BlockAware returns from store_cache — it does not store KV itself.
        # This reuses the 800+ line extract/reconstruct path verbatim (#807).
        self._kv_cache = BlockAwarePrefixCache(
            model=model,
            paged_cache_manager=paged_cache_manager,
            paged_ssd_cache_manager=paged_ssd_cache_manager,
            paged_ssd_turboquant=paged_ssd_turboquant,
            prefix_quota_bytes=prefix_quota_bytes,
        )
        self.paged_ssd_cache = self._kv_cache.paged_ssd_cache

        # Register for block-content invalidation so the trie does not hold a
        # dangling block_id after PagedCacheManager frees/evicts the block.
        # Without this, a freed block_id can be reallocated for different
        # content and fetch_cache would serve the wrong KV (#807 P0-1).
        paged_cache_manager.register_block_freed_callback(self._on_block_freed)

        self._roots: dict[str, _RadixNode] = {
            "default": _RadixNode(last_access=time.monotonic())
        }
        # request_id -> BlockCacheEntry (block table tracking)
        self._request_tables: dict[str, BlockCacheEntry] = {}
        # node -> block_id reverse index for eviction
        self._node_index: dict[int, _RadixNode] = {}
        self._block_tokens: dict[int, tuple[int, ...]] = {}
        self._block_token_paths: dict[tuple[str, int], tuple[int, ...]] = {}
        # #2000: exact token-id prefixes that stay globally shared (static
        # kernel System Prompts registered by the deployment). Sorted at
        # registration time is unnecessary — longest match is computed per
        # lookup over a small list.
        self._shared_prefixes: list[tuple[int, ...]] = []
        # #2000: tenant -> set of salted nodes owned by that namespace, for
        # per-tenant quota accounting + LRU eviction.
        self._tenant_nodes: dict[str, set[_RadixNode]] = {}

        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self._tokens_matched_total = 0
        self._tokens_requested_total = 0
        # D2.2: windowed lookup-latency samples (seconds) for p50/p99.
        # Bounded deque so memory stays flat under sustained load.
        self._lookup_latencies: deque[float] = deque(maxlen=1024)
        # P1-1: all trie mutations (fetch/store/release/fork/clear) and the
        # block-freed callback run from different threads (executor thread
        # vs PagedCacheManager's caller). A threading.Lock serializes index
        # access; the previous asyncio.Lock was never acquired anywhere.
        self._cache_lock = threading.Lock()
        self._prefix_pins = None
        self._prefix_pins_lock = threading.Lock()
        self.tagged_hits = 0
        self.tagged_misses = 0
        self.tagged_tokens_saved = 0

    @property
    def _root(self) -> _RadixNode:
        return self._roots["default"]

    @_root.setter
    def _root(self, node: _RadixNode) -> None:
        self._roots["default"] = node

    def _root_for(self, cache_namespace: str) -> _RadixNode:
        namespace = str(cache_namespace or "default")
        root = self._roots.get(namespace)
        if root is None:
            root = _RadixNode(last_access=time.monotonic())
            self._roots[namespace] = root
            logger.info("radix namespace initialized: %s", namespace)
        return root

    # ------------------------------------------------------------------ utils

    def _now(self) -> float:
        return time.monotonic()

    def _on_block_freed(self, block_id: int) -> None:
        # PagedCacheManager invalidated a block's content (hash cleared, block
        # returned to free pool). Detach the trie node so fetch_cache does not
        # treat the reallocated block_id as a valid KV pointer (#807 P0-1).
        with self._cache_lock:
            node = self._node_index.pop(block_id, None)
            self._block_tokens.pop(block_id, None)
            for key in [key for key in self._block_token_paths if key[1] == block_id]:
                self._block_token_paths.pop(key, None)
            if node is not None:
                node.block_id = None
                if node.tenant is not None:
                    self._tenant_nodes.get(node.tenant, set()).discard(node)
                # E-33: prune now-dead nodes up the trie. A node is dead when
                # it holds no block_id and has no children — it is pure dead
                # structure. Walk parentward unlinking dead leaves so the trie
                # and its memory do not grow without bound on block churn.
                # Stop at the root (parent is None) or the first ancestor that
                # is still live (has a block_id or remaining children).
                prune = node
                while (
                    prune.parent is not None
                    and prune.block_id is None
                    and not prune.children
                ):
                    parent = prune.parent
                    pkey = prune.parent_key
                    if pkey is not None and parent.children.get(pkey) is prune:
                        del parent.children[pkey]
                    prune = parent
                logger.debug("radix detached freed block %d from trie", block_id)

    def _block_slices(self, tokens: list[int]):
        n = len(tokens)
        for start in range(0, n - n % self.block_size, self.block_size):
            yield (
                start,
                start + self.block_size,
                tuple(tokens[start : start + self.block_size]),
            )

    def _get_model_num_layers(self, model: Any) -> int:
        make_cache = getattr(model, "make_cache", None)
        if callable(make_cache):
            try:
                cache_list = make_cache()
                if isinstance(cache_list, list) and len(cache_list) > 0:
                    return len(cache_list)
            except Exception as e:
                logger.debug(f"radix: make_cache() failed: {e}")
        if hasattr(model, "layers"):
            return len(model.layers)
        if hasattr(model, "args") and hasattr(model.args, "num_hidden_layers"):
            return model.args.num_hidden_layers
        if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers"):
            return model.config.num_hidden_layers
        logger.debug("radix: cannot determine num_layers, validation disabled")
        return 0

    def set_paged_ssd_cache_manager(self, paged_ssd_cache_manager: Any) -> None:
        self.paged_ssd_cache = paged_ssd_cache_manager
        self._kv_cache.set_paged_ssd_cache_manager(paged_ssd_cache_manager)
        if paged_ssd_cache_manager is not None:
            logger.info("PagedSSDCacheManager connected to RadixPrefixCache")

    def preload_blocks(self, block_table: Any) -> int:
        return self._kv_cache.preload_blocks(block_table)

    def preload_blocks_async(self, block_table: Any):
        return self._kv_cache.preload_blocks_async(block_table)

    def estimate_restore_bytes(self, block_table: Any) -> int:
        return self._kv_cache.estimate_restore_bytes(block_table)

    def reconstruct_cache(
        self, block_table: Any, promote_to_hot_cache: bool = True
    ) -> list[Any] | None:
        return self._kv_cache.reconstruct_cache(
            block_table, promote_to_hot_cache=promote_to_hot_cache
        )

    def get_stats_dict(self) -> dict[str, Any]:
        paged_stats = self.paged_cache.get_memory_usage()
        total = self._hits + self._misses
        p50, p99 = self._lookup_percentiles()
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (self._hits / total) if total > 0 else 0,
            "tokens_saved": self._tokens_saved,
            "block_size": self.block_size,
            "tokens_matched_total": self._tokens_matched_total,
            "tokens_requested_total": self._tokens_requested_total,
            "active_requests": len(self._request_tables),
            "pinned": self.get_pinned_prefix_stats(),
            "pinned_blocks": self.get_pinned_prefix_stats()["blocks"],
            "tagged_hits": self.tagged_hits,
            "tagged_misses": self.tagged_misses,
            "tagged_tokens_saved": self.tagged_tokens_saved,
            "lookup_p50_seconds": p50,
            "lookup_p99_seconds": p99,
            **paged_stats,
        }

    def _lookup_percentiles(self) -> tuple[float, float]:
        """D2.2: p50/p99 of windowed lookup latency (seconds)."""
        n = len(self._lookup_latencies)
        if n == 0:
            return 0.0, 0.0
        s = sorted(self._lookup_latencies)
        p50 = s[n // 2]
        p99 = s[min(n - 1, int(n * 0.99))]
        return round(p50, 6), round(p99, 6)

    def clear(self) -> int:
        with self._cache_lock:
            cleared = len(self._request_tables) + len(self._node_index)
            self._request_tables.clear()
            self._node_index.clear()
            self._block_tokens.clear()
            self._block_token_paths.clear()
            self._tenant_nodes.clear()
            self._shared_prefixes.clear()
            self._roots = {"default": _RadixNode(last_access=time.monotonic())}
        with self._prefix_pins_lock:
            if self._prefix_pins is not None:
                logger.info(
                    "radix prefix pins discarded with cache clear: count=%d",
                    len(self._prefix_pins._pins),
                )
                self._prefix_pins = None
        self._kv_cache.clear()
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self.tagged_hits = 0
        self.tagged_misses = 0
        self.tagged_tokens_saved = 0
        self._tokens_matched_total = 0
        self._tokens_requested_total = 0
        self._lookup_latencies.clear()
        return cleared

    def reset_stats(self) -> None:
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self.tagged_hits = 0
        self.tagged_misses = 0
        self.tagged_tokens_saved = 0
        self._tokens_matched_total = 0
        self._tokens_requested_total = 0
        self._lookup_latencies.clear()

    def __len__(self) -> int:
        return len(self._request_tables)

    def pin_prefix(
        self,
        prefix_id: str,
        block_table: BlockTable,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        pinned = self._kv_cache.pin_prefix(
            prefix_id,
            block_table,
            cache_namespace=cache_namespace,
            prefix_role=prefix_role,
        )
        self._prefix_pins = self._kv_cache._prefix_pins
        return bool(pinned)

    def _detach_token_prefix(self, tokens: tuple[int, ...], namespace: str) -> None:
        with self._cache_lock:
            node = self._roots.get(namespace)
            if node is None:
                return
            nodes = []
            for _start, _end, block_key in self._block_slices(list(tokens)):
                child = node.children.get(block_key)
                if child is None or child.key != block_key:
                    return
                nodes.append(child)
                node = child
            terminal = nodes[-1]
            for target in reversed(nodes):
                if target is not terminal and target.children:
                    break
                bid = target.block_id
                if bid is not None and self._node_index.get(bid) is target:
                    self._node_index.pop(bid, None)
                    self._block_tokens.pop(bid, None)
                    self._block_token_paths.pop((namespace, bid), None)
                target.block_id = None
                if target.children:
                    break
                parent = target.parent
                if (
                    parent is not None
                    and parent.children.get(target.parent_key) is target
                ):
                    del parent.children[target.parent_key]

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
        released = self._kv_cache.release_prefix(
            prefix_id,
            cache_namespace=cache_namespace,
            prefix_role=prefix_role,
        )
        if released:
            terminal = self._block_token_paths.get(
                (cache_namespace, previous.block_ids[-1])
            )
            if terminal is not None:
                self._detach_token_prefix(terminal, cache_namespace)
        return released

    def pin_named_prefix(
        self,
        prefix_id: str,
        block_table: BlockTable,
        *,
        prefix_tokens: int | None = None,
        tokens: list[int] | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
    ) -> bool:
        with self._prefix_pins_lock:
            if self._prefix_pins is None:
                from .pinned_prefix import PinnedPrefixRegistry

                self._prefix_pins = PinnedPrefixRegistry(self.paged_cache)
            return self._pin_named_prefix(
                self._prefix_pins,
                prefix_id,
                block_table,
                prefix_tokens=prefix_tokens,
                tokens=tokens,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )

    def _pin_named_prefix(self, pins, prefix_id, block_table, **kwargs) -> bool:
        return BlockAwarePrefixCache._pin_named_prefix(
            self, pins, prefix_id, block_table, **kwargs
        )

    def match_named_prefix(
        self,
        prefix_id: str,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
    ) -> int:
        with self._prefix_pins_lock:
            return self._match_named_prefix(
                prefix_id,
                tokens,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )

    def _match_named_prefix(self, prefix_id, tokens, **kwargs) -> int:
        return BlockAwarePrefixCache._match_named_prefix(
            self, prefix_id, tokens, **kwargs
        )

    def get_pinned_prefix_stats(self) -> dict:
        pins = getattr(self, "_prefix_pins", None)
        return (
            pins.stats() if pins is not None else {"count": 0, "blocks": 0, "tokens": 0}
        )

    # -------------------------------------------------- tenant namespacing

    def register_shared_prefix(self, tokens: list[int]) -> None:
        # #2000: register an exact token-id prefix (the static kernel System
        # Prompt) whose blocks stay on plain, globally shared keys. Only
        # gateway-controlled deployments should register; registration is
        # idempotent.
        key = tuple(tokens)
        if key and key not in self._shared_prefixes:
            self._shared_prefixes.append(key)
            logger.info("radix registered shared prefix: tokens=%d", len(key))

    def _shared_prefix_len(self, tokens: list[int]) -> int:
        if not self._shared_prefixes or not tokens:
            return 0
        best = 0
        for prefix in self._shared_prefixes:
            n = len(prefix)
            if n <= len(tokens) and n > best and tuple(tokens[:n]) == prefix:
                best = n
        return best

    @staticmethod
    def _tenant_salt(tenant_id: str) -> int:
        # Deterministic in-process salt. The trie is memory-only, so a stable
        # cross-process hash is not required; crc32 keeps the key tuple small.
        return zlib.crc32(tenant_id.encode("utf-8"))

    def _tenant_quota(self) -> int:
        try:
            return max(0, int(os.environ.get(self.TENANT_QUOTA_ENV, "0") or 0))
        except ValueError:
            return 0

    def _evict_tenant_lru(self, tenant_id: str, cap: int) -> int:
        # Evict this tenant's LRU leaf nodes until under cap. Leaves only, so
        # no descendant is orphaned. Detaching drops the block_id from the trie
        # (the node index entry goes too); the underlying block is reclaimed by
        # the existing paged-cache pressure path. Shared-prefix (plain) nodes
        # are never members of _tenant_nodes and cannot be evicted here.
        evicted = 0
        nodes = self._tenant_nodes.get(tenant_id)
        if nodes is None:
            return 0
        while len(nodes) > cap:
            leaf = None
            for node in sorted(nodes, key=lambda n: n.last_access):
                if node.is_leaf():
                    leaf = node
                    break
            if leaf is None:
                break
            if leaf.block_id is not None:
                self._node_index.pop(leaf.block_id, None)
                leaf.block_id = None
            if leaf.parent is not None and leaf.parent_key is not None:
                if leaf.parent.children.get(leaf.parent_key) is leaf:
                    del leaf.parent.children[leaf.parent_key]
            nodes.discard(leaf)
            leaf.tenant = None
            evicted += 1
        if evicted:
            logger.info(
                "radix tenant quota evicted %d nodes for tenant (cap=%d)",
                evicted,
                cap,
            )
        return evicted

    def _block_edge_key(
        self, block_key: tuple[int, ...], end: int, shared_len: int, salt: int
    ) -> tuple[int, ...]:
        # Plain key inside the registered shared head (globally shared across
        # tenants); salted beyond it (tenant-namespaced, probe-safe).
        if salt and end > shared_len:
            return (salt,) + block_key
        return block_key

    # ------------------------------------------------------------------ fetch

    def fetch_cache(
        self,
        request_id: str,
        tokens: list[int],
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
        tenant_id: str | None = None,
    ) -> tuple[BlockTable | None, list[int]]:
        if not tokens:
            return None, tokens

        _t0 = time.perf_counter()
        # #2000: namespaced edge keys. salt=0 keeps every edge plain, which
        # reproduces the legacy (single-tenant) walk exactly.
        shared_len = self._shared_prefix_len(tokens)
        salt = self._tenant_salt(tenant_id) if tenant_id else 0
        # P1-1: hold the index lock across the trie walk + refcount/entry
        # mutation so the block-freed callback cannot detach a node we are
        # mid-descent on. No delegation to _kv_cache happens here, so there
        # is no reentrant free-callback deadlock risk.
        with self._cache_lock:
            matched_block_ids: list[int] = []
            matched_tokens = 0
            node = self._root_for(cache_namespace)
            remaining_after = len(tokens)

            for start, end, block_key in self._block_slices(tokens):
                edge_key = self._block_edge_key(block_key, end, shared_len, salt)
                child = node.children.get(edge_key)
                if child is None or child.key != edge_key or child.block_id is None:
                    break
                # Only match blocks whose KV was actually persisted by BlockAware
                # (block_hash set means a chain hash + SSD entry exist). A node
                # whose block has no hash carries no restorable KV — stop here so
                # reconstruct_cache gets only fully-backed blocks.
                block = self.paged_cache.allocated_blocks.get(child.block_id)
                if block is None or block.block_hash is None:
                    break
                node = child
                node.last_access = self._now()
                matched_block_ids.append(node.block_id)
                matched_tokens += self.block_size
                remaining_after = len(tokens) - (start + self.block_size)

            self._tokens_requested_total += len(tokens)

            if matched_block_ids:
                # #1989 review: eviction can free a matched block between the
                # walk above and this claim loop (the paged hash lock is not
                # covered by self._cache_lock). Keep only the certified
                # prefix instead of raising into add_request.
                certified_blocks = []
                for bid in matched_block_ids:
                    block = self.paged_cache.allocated_blocks.get(bid)
                    if block is None:
                        logger.info(
                            "radix cache req=%s lost %d of %d matched blocks "
                            "to eviction; truncating match",
                            request_id,
                            len(matched_block_ids) - len(certified_blocks),
                            len(matched_block_ids),
                        )
                        break
                    certified_blocks.append(block)
                if not certified_blocks:
                    self._misses += 1
                    logger.debug(
                        "radix cache miss req=%s tokens=%d (all matched blocks evicted)",
                        request_id,
                        len(tokens),
                    )
                    self._lookup_latencies.append(time.perf_counter() - _t0)
                    return None, tokens

                matched_tokens = len(certified_blocks) * self.block_size
                block_table = self.paged_cache.create_block_table(request_id)
                for block in certified_blocks:
                    self.paged_cache.claim_block_for_table(block_table, block)
                    block_table.block_ids.append(block.block_id)
                    block_table.num_tokens += block.token_count

                self._request_tables[request_id] = BlockCacheEntry(
                    block_table=block_table, last_access=self._now()
                )

                remaining = tokens[matched_tokens:]
                self._hits += 1
                self._tokens_saved += matched_tokens
                self._tokens_matched_total += matched_tokens
                logger.debug(
                    "radix cache hit req=%s matched=%d blocks=%d remaining=%d",
                    request_id,
                    matched_tokens,
                    len(matched_block_ids),
                    len(remaining),
                )
                self._lookup_latencies.append(time.perf_counter() - _t0)
                return block_table, remaining

            self._misses += 1
            logger.debug("radix cache miss req=%s tokens=%d", request_id, len(tokens))
            self._lookup_latencies.append(time.perf_counter() - _t0)
            return None, tokens

    # ------------------------------------------------------------------ store

    def store_cache(
        self,
        request_id: str,
        tokens: list[int],
        cache_data: list[Any],
        model_cache_config: Any | None = None,
        boundary_snapshots: dict[int, list[Any]] | None = None,
        extra_keys: tuple[Any, ...] | None = None,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[int, tuple[Any, ...]]] | None = None,
        cache_namespace: str = "default",
        tenant_id: str | None = None,
    ) -> BlockTable | None:
        if not tokens:
            return None

        # Delegate KV persistence (block allocation, tensor-slice extraction,
        # SSD save, chain-hash registration) to BlockAwarePrefixCache. It
        # returns a BlockTable over the SAME paged_cache_manager the trie
        # indexes — so the block_ids it returns are the ones we record.
        # Delegate KV persistence OUTSIDE the index lock: BlockAware.store_cache
        # may free a block on persistence failure, which fires the block-freed
        # callback back into this cache — holding the lock here would deadlock.
        # Serialize the full store/index lifecycle with clear(). The index lock
        # stays off the delegated call because free callbacks re-enter it.
        with self._prefix_pins_lock:
            block_table = self._kv_cache.store_cache(
                request_id,
                tokens,
                cache_data,
                model_cache_config=model_cache_config,
                boundary_snapshots=boundary_snapshots,
                extra_keys=extra_keys,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
                cache_namespace=cache_namespace,
            )
            if block_table is None or not block_table.block_ids:
                return block_table

        if not self.paged_cache.is_current_table(block_table):
            logger.warning(
                "radix store req=%s rejected stale block table generation=%d",
                request_id,
                block_table.generation,
            )
            return None

        # P2-1: the indexing below assumes BlockAware returns one block_id
        # per full token block, aligned to tokens[0:]. Guard the undocumented
        # invariant loudly instead of silently mis-indexing on any future
        # change to BlockAware's block-table shape.
        expected_full = len(tokens) - (len(tokens) % self.block_size)
        if len(block_table.block_ids) * self.block_size != expected_full:
            logger.error(
                "radix store req=%s block-table shape mismatch: %d blocks for "
                "%d full-block tokens (block_size=%d) — skipping trie index",
                request_id,
                len(block_table.block_ids),
                expected_full,
                self.block_size,
            )
            return block_table

        # Index the returned full-block ids into the radix trie by token-id
        # block key. Only full blocks (floor of token count) are indexed —
        # matching BlockAware's own full-block-only lookup semantics.
        # #2000: blocks beyond the registered shared head are salted with the
        # tenant identity so they live in that tenant's namespace only.
        shared_len = self._shared_prefix_len(tokens)
        salt = self._tenant_salt(tenant_id) if tenant_id else 0
        with self._prefix_pins_lock, self._cache_lock:
            if not self.paged_cache.is_current_table(block_table):
                logger.warning(
                    "radix store req=%s rejected stale block table generation=%d",
                    request_id,
                    block_table.generation,
                )
                return None
            node = self._root_for(cache_namespace)
            inserted = 0
            full_blocks = len(block_table.block_ids)
            for start, end, block_key in self._block_slices(tokens):
                if inserted >= full_blocks:
                    break
                edge_key = self._block_edge_key(block_key, end, shared_len, salt)
                child = node.children.get(edge_key)
                if child is None or child.key != edge_key:
                    child = _RadixNode(
                        key=edge_key,
                        last_access=self._now(),
                        num_tokens=self.block_size,
                        tenant=tenant_id if edge_key != block_key else None,
                    )
                    node.children[edge_key] = child
                    # E-33: record parent link so dead leaves can be pruned
                    # in _on_block_freed instead of accumulating forever.
                    child.parent = node
                    child.parent_key = edge_key

                # Attach the block_id BlockAware allocated for this token range.
                bid = block_table.block_ids[inserted]
                if child.block_id is None:
                    child.block_id = bid
                    self._node_index[bid] = child
                    self._block_tokens[bid] = block_key
                    self._block_token_paths[(cache_namespace, bid)] = tuple(
                        tokens[: (inserted + 1) * self.block_size]
                    )
                if child.tenant is not None:
                    self._tenant_nodes.setdefault(child.tenant, set()).add(child)
                child.last_access = self._now()
                node = child
                inserted += 1

            self._request_tables[request_id] = BlockCacheEntry(
                block_table=block_table, last_access=self._now()
            )
            # #2000: enforce the per-tenant quota AFTER insertion so the cap
            # bounds steady-state namespace occupancy (LRU leaves evicted).
            if salt:
                quota = self._tenant_quota()
                if quota:
                    self._evict_tenant_lru(tenant_id, quota)
        logger.debug(
            "radix store req=%s tokens=%d blocks_indexed=%d total_blocks=%d",
            request_id,
            len(tokens),
            inserted,
            len(block_table.block_ids),
        )
        return block_table

    # ------------------------------------------------------------------ release

    def release_cache(self, request_id: str) -> None:
        # Delegate to BlockAware so its refcount + block-table bookkeeping
        # stays balanced (store_cache registered the request there too).
        # free_block inside release may fire the block-freed callback, so the
        # delegate call runs outside the index lock.
        self._kv_cache.release_cache(request_id)
        with self._cache_lock:
            self._request_tables.pop(request_id, None)
        logger.debug("radix released cache for %s", request_id)

    def evict(self, key: Any) -> bool:
        if not isinstance(key, str):
            return False
        with self._cache_lock:
            present = key in self._request_tables
        if present:
            self.release_cache(key)
            logger.info("radix evicted request cache: %s", key)
        return present

    def clear_request_entry_no_free(self, request_id: str) -> None:
        self._kv_cache.clear_request_entry_no_free(request_id)
        with self._cache_lock:
            self._request_tables.pop(request_id, None)

    def clear_request_entry(self, request_id: str) -> None:
        self._kv_cache.clear_request_entry(request_id)
        # Radix fetch creates only the paged manager table, not a BlockAware
        # request entry. Release that claim exactly once when the delegate had
        # no entry of its own to clean up.
        if self.paged_cache.get_block_table(request_id) is not None:
            self.paged_cache.delete_block_table(request_id)
        with self._cache_lock:
            self._request_tables.pop(request_id, None)
        logger.debug("radix cleared request entry for %s (blocks retained)", request_id)

    def clear_request_entry_no_free(self, request_id: str) -> None:
        self._kv_cache.clear_request_entry_no_free(request_id)
        try:
            self.paged_cache.detach_request_table(request_id)
        except Exception as e:
            logger.debug(
                "radix clear_request_entry_no_free: detach(%s) failed: %s",
                request_id,
                e,
            )
        with self._cache_lock:
            self._request_tables.pop(request_id, None)
        logger.debug("radix detached request entry for %s", request_id)

    def fork_cache(
        self,
        source_request_id: str,
        new_request_id: str,
    ) -> BlockTable | None:
        # Delegate: BlockAware forks the block table (refcounts + paged cache).
        # The trie is token-id keyed and shared-prefix-only, so a forked
        # request reuses the same trie nodes — no new trie entry needed.
        new_table = self._kv_cache.fork_cache(source_request_id, new_request_id)
        if new_table is not None:
            with self._cache_lock:
                self._request_tables[new_request_id] = BlockCacheEntry(
                    block_table=new_table, last_access=self._now()
                )
            logger.debug(
                "radix fork %s -> %s blocks=%d",
                source_request_id,
                new_request_id,
                len(new_table.block_ids),
            )
        return new_table

    # ------------------------------------------------------------------ stats

    def rebuild_from_keys(self) -> int:
        """D2.2: rebuild the block_id -> node index from allocated blocks.

        Read-path consistency repair: after block churn (crash recovery,
        concurrent invalidation races), _node_index may hold stale
        block_ids that no longer exist in paged_cache.allocated_blocks,
        or miss blocks that do. This scans allocated_blocks and prunes
        stale _node_index entries (block_id absent or block_hash cleared).

        Returns the number of stale entries pruned. Does NOT reconstruct
        trie position from hash alone (token-block keys are not derivable
        from a block hash) — that requires a full SSD key replay, out of
        scope here. The trie structure itself is preserved; only the
        reverse index is reconciled.
        """
        pruned = 0
        with self._cache_lock:
            allocated = self.paged_cache.allocated_blocks
            stale_ids = []
            for block_id, node in list(self._node_index.items()):
                block = allocated.get(block_id)
                if block is None or block.block_hash is None:
                    node.block_id = None
                    stale_ids.append(block_id)
            for bid in stale_ids:
                self._node_index.pop(bid, None)
                pruned += 1
        if pruned:
            logger.info(
                "radix rebuild_from_keys: pruned %d stale index entries", pruned
            )
        return pruned

    def get_stats(self) -> dict[str, Any]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "tokens_saved": self._tokens_saved,
            "tokens_matched": self._tokens_matched_total,
            "tokens_requested": self._tokens_requested_total,
            "nodes": len(self._node_index),
            # #2000: per-tenant salted-node counts (namespace occupancy).
            "tenant_nodes": {
                tenant: len(nodes)
                for tenant, nodes in self._tenant_nodes.items()
                if nodes
            },
        }
