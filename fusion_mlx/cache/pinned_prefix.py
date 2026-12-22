# SPDX-License-Identifier: Apache-2.0
# #1983: named prefix pinning on the shared radix prefix cache.
import logging
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PinnedPrefix:
    prefix_id: str
    block_ids: tuple[int, ...]
    tokens: int
    cache_namespace: str = "default"
    role: str = "system"


class PinnedPrefixRegistry:
    # A pin owns one paged-cache reference per retained block until explicit
    # release. Eviction paths therefore need no alternate retention policy.
    def __init__(self, paged_cache):
        self._paged_cache = paged_cache
        self._lock = threading.Lock()
        self._pins: dict[tuple[str, str, str], PinnedPrefix] = {}

    def pin(
        self,
        prefix_id: str,
        block_ids: list[int],
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> PinnedPrefix | None:
        if not prefix_id or not block_ids:
            return None
        key = (cache_namespace, prefix_role, prefix_id)
        with self._lock:
            previous = self._pins.get(key)
        if previous is not None:
            if tuple(block_ids) == previous.block_ids:
                return previous
            logger.warning(
                "prefix pin conflict: prefix_id=%s existing_blocks=%d requested_blocks=%d",
                prefix_id,
                len(previous.block_ids),
                len(block_ids),
            )
            return None
        tokens = 0
        held: list[int] = []
        for block_id in block_ids:
            if not self._paged_cache.increment_ref(block_id):
                self._paged_cache.release_for_eviction(held)
                logger.warning("prefix pin failed: block %d unavailable", block_id)
                return None
            held.append(block_id)
            block = self._paged_cache.allocated_blocks.get(block_id)
            tokens += getattr(block, "token_count", 0)
        pinned = PinnedPrefix(
            prefix_id, tuple(block_ids), tokens, cache_namespace, prefix_role
        )
        with self._lock:
            self._pins[key] = pinned
        logger.info(
            "prefix pinned: prefix_id=%s namespace=%s role=%s blocks=%d tokens=%d",
            prefix_id,
            cache_namespace,
            prefix_role,
            len(block_ids),
            tokens,
        )
        return pinned

    def release(
        self,
        prefix_id: str,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> bool:
        key = (cache_namespace, prefix_role, prefix_id)
        with self._lock:
            previous = self._pins.pop(key, None)
        if previous is None:
            return False

        self._paged_cache.release_for_eviction(list(previous.block_ids))
        logger.info(
            "prefix released: prefix_id=%s namespace=%s role=%s blocks=%d tokens=%d",
            prefix_id,
            cache_namespace,
            prefix_role,
            len(previous.block_ids),
            previous.tokens,
        )
        return True

    def get(
        self,
        prefix_id: str,
        cache_namespace: str = "default",
        prefix_role: str = "system",
    ) -> PinnedPrefix | None:
        with self._lock:
            return self._pins.get((cache_namespace, prefix_role, prefix_id))

    def snapshot(self, limit: int = 100) -> list[dict]:
        with self._lock:
            pins = list(self._pins.values())[: max(0, min(int(limit), 1000))]
        return [
            {
                "prefix_id": pin.prefix_id,
                "cache_namespace": pin.cache_namespace,
                "role": pin.role,
                "blocks": len(pin.block_ids),
                "tokens": pin.tokens,
            }
            for pin in pins
        ]

    def stats(self) -> dict:
        with self._lock:
            pins = list(self._pins.values())
        return {
            "count": len(pins),
            "blocks": sum(len(pin.block_ids) for pin in pins),
            "tokens": sum(pin.tokens for pin in pins),
        }
