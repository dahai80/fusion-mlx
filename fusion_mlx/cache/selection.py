# SPDX-License-Identifier: Apache-2.0

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_PREFIX_CACHE_INDEX = "hash"


def resolve_prefix_cache_index(config: Any = None) -> str:
    configured = getattr(config, "prefix_cache_index", DEFAULT_PREFIX_CACHE_INDEX)
    if configured is None:
        configured = DEFAULT_PREFIX_CACHE_INDEX
    choice = str(configured).strip().lower()
    if choice not in ("radix", "hash"):
        logger.warning("Unknown prefix cache index %r; using hash", configured)
        choice = DEFAULT_PREFIX_CACHE_INDEX
    env_choice = os.environ.get("FUSION_MLX_PREFIX_CACHE", "").strip().lower()
    if env_choice in ("radix", "hash"):
        choice = env_choice
    elif env_choice:
        logger.warning(
            "Unknown FUSION_MLX_PREFIX_CACHE=%r; using %s", env_choice, choice
        )
    logger.info("Prefix cache index selected: %s", choice)
    return choice
