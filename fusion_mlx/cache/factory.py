# SPDX-License-Identifier: Apache-2.0
"""
Factory for creating cache instances from configuration.

This module provides a unified way to instantiate cache components
based on configuration settings.

Note: FusionMLX supports both pure-memory paged caching and SSD-backed caching.
Memory KV cache is managed by mlx-lm's BatchGenerator. When paged_ssd_cache_dir
is None, a pure-memory PagedCacheManager is created with LRU eviction.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from ..memory_monitor import MemoryMonitor
    from .paged_cache import PagedCacheManager
    from .paged_ssd_cache import PagedSSDCacheManager
    from .prefix_cache import BlockAwarePrefixCache
    from .tiered_cache import TieredCacheManager

from .selection import DEFAULT_PREFIX_CACHE_INDEX, resolve_prefix_cache_index

logger = logging.getLogger(__name__)


@dataclass
class CacheConfig:
    """
    Configuration for cache system (paged SSD-only).

    Note: FusionMLX only supports paged SSD-based caching via BlockAwarePrefixCache.
    Memory KV cache is managed entirely by mlx-lm's BatchGenerator.

    Attributes:
        block_size: Number of tokens per cache block.
        max_num_blocks: Maximum number of cache blocks.
        initial_blocks: Initial number of blocks to allocate.
        paged_ssd_cache_dir: Directory for paged SSD cache storage. If None, caching is disabled.
        max_paged_ssd_cache_size: Maximum size of paged SSD cache in bytes.
        max_kv_cache_memory: Maximum GPU memory for KV cache.
        model_name: Model name for cache isolation.
    """

    block_size: int = 64
    max_num_blocks: int = 1024
    initial_blocks: int = 256
    paged_ssd_cache_dir: Path | None = None
    # P1-4: compress SSD cold-tier blocks to TurboQuant packed states.
    paged_ssd_turboquant: bool = False
    max_paged_ssd_cache_size: int = 100 * 1024 * 1024 * 1024  # 100GB
    max_kv_cache_memory: int | None = None
    model_name: str = ""
    prefix_cache_index: str = DEFAULT_PREFIX_CACHE_INDEX


class CacheFactory:
    """
    Factory for creating cache instances (paged SSD-only).

    This class provides static methods to create cache components
    based on a unified CacheConfig. FusionMLX only supports paged SSD-based caching
    via BlockAwarePrefixCache.

    Example:
        config = CacheConfig(
            block_size=64,
            paged_ssd_cache_dir=Path("/tmp/cache"),
        )

        paged_cache = CacheFactory.create_paged_cache(config)
        paged_ssd_cache = CacheFactory.create_paged_ssd_cache(config, "llama-3b")
        prefix_cache = CacheFactory.create_prefix_cache(
            config, paged_cache, paged_ssd_cache
        )
    """

    @staticmethod
    def create_paged_cache(
        config: CacheConfig,
        num_layers: int | None = None,
    ) -> Optional["PagedCacheManager"]:
        """
        Create a PagedCacheManager instance.

        Args:
            config: Cache configuration.
            num_layers: Number of model layers (unused, kept for API compat).

        Returns:
            Configured PagedCacheManager instance, Pure-memory mode when paged_ssd_cache_dir is None; SSD-backed when set..
        """
        from .paged_cache import PagedCacheManager

        return PagedCacheManager(
            block_size=config.block_size,
            max_blocks=config.max_num_blocks,
            enable_caching=True,
            model_name=config.model_name,
            initial_blocks=config.initial_blocks,
        )

    @staticmethod
    def create_paged_ssd_cache(
        config: CacheConfig,
        model_name: str | None = None,
    ) -> Optional["PagedSSDCacheManager"]:
        """
        Create a PagedSSDCacheManager instance.

        Args:
            config: Cache configuration.
            model_name: Override model name for cache isolation.

        Returns:
            Configured PagedSSDCacheManager instance, or None if disabled.
        """
        if config.paged_ssd_cache_dir is None:
            return None

        from .paged_ssd_cache import PagedSSDCacheManager

        cache_dir = config.paged_ssd_cache_dir
        if model_name:
            cache_dir = cache_dir / model_name

        return PagedSSDCacheManager(
            cache_dir=cache_dir,
            max_cache_size=config.max_paged_ssd_cache_size,
            expected_block_size_tokens=config.block_size,
        )

    @staticmethod
    def create_prefix_cache(
        config: CacheConfig,
        model: Any = None,
        paged_cache: Optional["PagedCacheManager"] = None,
        paged_ssd_cache: Optional["PagedSSDCacheManager"] = None,
    ) -> Optional["BlockAwarePrefixCache"]:
        """
        Create a BlockAwarePrefixCache instance.

        Note: FusionMLX only supports paged SSD-based caching via BlockAwarePrefixCache.
        Returns None if paged SSD cache is disabled.

        Args:
            config: Cache configuration.
            model: Model instance for cache identification.
            paged_cache: PagedCacheManager for block-based caching.
            paged_ssd_cache: PagedSSDCacheManager for SSD storage.

        Returns:
            Configured BlockAwarePrefixCache instance, or None if disabled.
        """
        if paged_cache is None:
            return None

        impl = resolve_prefix_cache_index(config)
        if impl == "radix":
            from .radix_prefix_cache import RadixPrefixCache

            logger.info("prefix cache implementation: radix tree")
            return RadixPrefixCache(
                model=model,
                paged_cache_manager=paged_cache,
                paged_ssd_cache_manager=paged_ssd_cache,
                paged_ssd_turboquant=getattr(config, "paged_ssd_turboquant", False),
            )

        from .prefix_cache import BlockAwarePrefixCache

        return BlockAwarePrefixCache(
            model=model,
            paged_cache_manager=paged_cache,
            paged_ssd_cache_manager=paged_ssd_cache,
            paged_ssd_turboquant=getattr(config, "paged_ssd_turboquant", False),
        )

    @staticmethod
    def create_memory_monitor(
        config: CacheConfig,
        paged_cache: Optional["PagedCacheManager"] = None,
    ) -> "MemoryMonitor":
        """
        Create a MemoryMonitor instance.

        Args:
            config: Cache configuration.
            paged_cache: PagedCacheManager to monitor.

        Returns:
            Configured MemoryMonitor instance.
        """
        from ..memory_monitor import MemoryMonitor

        # Use configured max KV cache memory, or default to 4GB
        max_kv_cache_memory = config.max_kv_cache_memory or (4 * 1024 * 1024 * 1024)

        monitor = MemoryMonitor(
            max_kv_cache_memory=max_kv_cache_memory,
        )

        if paged_cache is not None:
            monitor.set_paged_cache_manager(paged_cache)

        return monitor

    @staticmethod
    def create_full_cache_stack(
        config: CacheConfig,
        model: Any = None,
        num_layers: int | None = None,
    ) -> dict:
        """
        Create a complete cache stack with all components.

        This is a convenience method that creates all cache components
        and wires them together. Returns all None values if paged SSD cache
        is disabled (FusionMLX only supports paged SSD-based caching).

        Args:
            config: Cache configuration.
            model: Model instance for cache identification.
            num_layers: Number of model layers.

        Returns:
            Dictionary with keys: paged_cache, paged_ssd_cache, prefix_cache, memory_monitor
        """
        paged_cache = None
        paged_ssd_cache = None
        prefix_cache = None
        memory_monitor = None

        # Create paged cache (always), SSD cache (when configured)
        paged_cache = CacheFactory.create_paged_cache(config, num_layers)
        paged_ssd_cache = CacheFactory.create_paged_ssd_cache(config, config.model_name)

        if paged_cache is not None and paged_ssd_cache is not None:
            paged_cache.set_paged_ssd_cache_manager(paged_ssd_cache)

        prefix_cache = CacheFactory.create_prefix_cache(
            config, model, paged_cache, paged_ssd_cache
        )

        if paged_cache is not None:
            memory_monitor = CacheFactory.create_memory_monitor(config, paged_cache)

        # D2.1: mount tiered cache coordinator (hot paged_cache -> cold
        # paged_ssd). Env-gated default ON; None when hot layer absent.
        tiered_cache = None
        if paged_cache is not None:
            import os

            _tiered_on = os.environ.get(
                "FUSION_MLX_TIERED_CACHE", "1"
            ).strip().lower() not in ("0", "false", "off")
            if _tiered_on:
                try:
                    tiered_cache = CacheFactory.create_tiered_cache(
                        hot=paged_cache,
                        cold=paged_ssd_cache,
                    )
                except Exception as e:
                    logger.warning(
                        "create_full_cache_stack: tiered mount failed: %s", e
                    )
                    tiered_cache = None

        return {
            "paged_cache": paged_cache,
            "paged_ssd_cache": paged_ssd_cache,
            "prefix_cache": prefix_cache,
            "memory_monitor": memory_monitor,
            "tiered_cache": tiered_cache,
        }

    @staticmethod
    def create_tiered_cache(
        hot: "PagedCacheManager",
        cold: Any | None = None,
        demotion_threshold: float = 0.85,
        promotion_on_cold_hit: bool = True,
    ) -> "TieredCacheManager":
        from .tiered_cache import TieredCacheManager

        return TieredCacheManager(
            hot=hot,
            cold=cold,
            demotion_threshold=demotion_threshold,
            promotion_on_cold_hit=promotion_on_cold_hit,
        )
