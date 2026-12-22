# SPDX-License-Identifier: Apache-2.0
# #1983: named prefix pinning on the shared radix prefix cache.
import hashlib
import logging
import os
import threading
from contextlib import nullcontext
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def _pin_limit(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("invalid %s=%r; using default %d", name, raw, default)
        return default
    if value < 0:
        logger.warning("negative %s=%d; using default %d", name, value, default)
        return default
    return value


@dataclass(frozen=True)
class PinnedPrefix:
    prefix_id: str
    block_ids: tuple[int, ...]
    tokens: int
    cache_namespace: str = "default"
    role: str = "system"
    generation: int | None = None
    content_digest: str | None = None


class PinnedPrefixRegistry:
    # A pin owns one paged-cache reference per retained block until explicit
    # release. Eviction paths therefore need no alternate retention policy.
    def __init__(
        self,
        paged_cache,
        max_prefixes: int | None = None,
        max_blocks: int | None = None,
        max_tokens: int | None = None,
    ):
        self._paged_cache = paged_cache
        self._lock = threading.Lock()
        self._pins: dict[tuple[str, str, str], PinnedPrefix] = {}
        self._max_prefixes = (
            _pin_limit("FUSION_MLX_NAMED_PREFIX_MAX_PINS", 128)
            if max_prefixes is None
            else max_prefixes
        )
        self._max_blocks = (
            _pin_limit("FUSION_MLX_NAMED_PREFIX_MAX_BLOCKS", 4096)
            if max_blocks is None
            else max_blocks
        )
        self._max_tokens = (
            _pin_limit("FUSION_MLX_NAMED_PREFIX_MAX_TOKENS", 1048576)
            if max_tokens is None
            else max_tokens
        )

    def _release(self, block_ids: list[int], generation: int | None) -> None:
        if generation is None:
            self._paged_cache.release_for_eviction(block_ids)
        else:
            self._paged_cache.release_for_eviction(block_ids, generation=generation)

    def pin(
        self,
        prefix_id: str,
        block_ids: list[int],
        cache_namespace: str = "default",
        prefix_role: str = "system",
        generation: int | None = None,
        tokens: list[int] | None = None,
        prefix_tokens: int | None = None,
    ) -> PinnedPrefix | None:
        if not prefix_id or not prefix_id.strip() or not block_ids:
            return None
        content_digest = None
        if tokens is not None:
            if (
                prefix_tokens is None
                or prefix_tokens <= 0
                or prefix_tokens > len(tokens)
            ):
                logger.warning("prefix pin rejected: invalid shared token boundary")
                return None
            digest = hashlib.sha256()
            for token in tokens[:prefix_tokens]:
                digest.update(int(token).to_bytes(8, "little", signed=True))
            content_digest = digest.hexdigest()
        if len(prefix_id) > 256:
            logger.warning("prefix pin rejected: id exceeds 256 characters")
            return None
        if len(set(block_ids)) != len(block_ids):
            logger.warning("prefix pin rejected: duplicate block ids")
            return None
        key = (cache_namespace, prefix_role, prefix_id)
        lifecycle_lock = getattr(self._paged_cache, "_block_table_lock", None)
        with lifecycle_lock if lifecycle_lock is not None else nullcontext():
            if generation is not None and generation != getattr(
                self._paged_cache, "_generation", generation
            ):
                logger.warning(
                    "prefix pin rejected: stale generation=%d prefix_id=%s",
                    generation,
                    prefix_id,
                )
                return None
            total_tokens = 0
            for block_id in block_ids:
                block = self._paged_cache.allocated_blocks.get(block_id)
                if block is None:
                    logger.warning("prefix pin failed: block %d unavailable", block_id)
                    return None
                total_tokens += max(0, int(getattr(block, "token_count", 0) or 0))
            with self._lock:
                previous = self._pins.get(key)
                if previous is not None:
                    if (
                        tuple(block_ids) == previous.block_ids
                        and generation == previous.generation
                        and content_digest == previous.content_digest
                    ):
                        return previous
                    logger.warning(
                        "prefix pin conflict: prefix_id=%s existing_blocks=%d "
                        "requested_blocks=%d",
                        prefix_id,
                        len(previous.block_ids),
                        len(block_ids),
                    )
                    return None
                used_blocks = sum(len(pin.block_ids) for pin in self._pins.values())
                used_tokens = sum(pin.tokens for pin in self._pins.values())
                current = {
                    "count": len(self._pins),
                    "blocks": used_blocks,
                    "tokens": used_tokens,
                }
                over = (
                    current["count"] >= self._max_prefixes
                    or current["blocks"] + len(block_ids) > self._max_blocks
                    or current["tokens"] + total_tokens > self._max_tokens
                )
                if over:
                    logger.warning(
                        "prefix pin budget exceeded: prefix_id=%s blocks=%d tokens=%d "
                        "current=%s",
                        prefix_id,
                        len(block_ids),
                        total_tokens,
                        current,
                    )
                    return None
                held: list[int] = []
                for block_id in block_ids:
                    if not self._paged_cache.increment_ref(block_id):
                        self._release(held, generation)
                        logger.warning(
                            "prefix pin failed: block %d unavailable", block_id
                        )
                        return None
                    held.append(block_id)
                pinned = PinnedPrefix(
                    prefix_id,
                    tuple(block_ids),
                    total_tokens,
                    cache_namespace,
                    prefix_role,
                    generation,
                    content_digest,
                )
                if self._pins.get(key) not in (None, pinned):
                    self._release(held, generation)
                    logger.warning(
                        "prefix pin lost concurrent reservation: %s", prefix_id
                    )
                    return None
                self._pins[key] = pinned
        logger.info(
            "prefix pinned: prefix_id=%s namespace=%s role=%s blocks=%d tokens=%d",
            prefix_id,
            cache_namespace,
            prefix_role,
            len(block_ids),
            total_tokens,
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

        self._release(list(previous.block_ids), previous.generation)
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
                "generation": pin.generation,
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
