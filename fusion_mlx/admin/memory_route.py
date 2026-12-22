# SPDX-License-Identifier: Apache-2.0
"""Admin memory-limits readout (#1914).

Single canonical contract for tooling that needs to know what memory cap
the engine will actually enforce (fusion-cli `doctor`, external
provisioners): kernel sysctl leg, Apple's default Metal cap, the effective
cap MLX clamps against, and the engine's currently applied wired limit.
Read-only by contract — raising the kernel iogpu.wired_limit_mb needs root
and is never done here.
"""

import logging

from fastapi import APIRouter, Depends

from .auth import require_admin
from .helpers import get_system_memory_info

logger = logging.getLogger(__name__)

_router = APIRouter(prefix="/api/memory", tags=["admin-memory"])


@_router.get("/limits")
async def get_memory_limits(is_admin: bool = Depends(require_admin)):
    from ..pool.memory_enforcer import (
        _WIRED_LIMIT_KERNEL_HEADROOM_BYTES,
        get_effective_metal_cap_bytes,
        get_iogpu_wired_limit_bytes,
    )

    memory = get_system_memory_info()
    kernel_sysctl = get_iogpu_wired_limit_bytes()

    engine_wired = None
    try:
        import mlx.core as mx

        engine_wired = int(mx.get_wired_limit())
    except Exception:
        logger.debug("memory-limits: mx.get_wired_limit unavailable", exc_info=True)

    return {
        "total_ram_bytes": memory.get("total_bytes", 0),
        "available_bytes": memory.get("available_bytes", 0),
        "iogpu_wired_limit_bytes": kernel_sysctl,
        "effective_metal_cap_bytes": get_effective_metal_cap_bytes(),
        "engine_wired_limit_bytes": engine_wired,
        "fusionmlx_wired_limit_request_bytes": memory.get(
            "fusionmlx_wired_limit_request_bytes", 0
        ),
        "wired_headroom_env": "FUSION_MLX_WIRED_HEADROOM_GB",
        "wired_headroom_bytes": _WIRED_LIMIT_KERNEL_HEADROOM_BYTES,
        "wired_headroom_gib": _WIRED_LIMIT_KERNEL_HEADROOM_BYTES / 1024**3,
        "ssd_cold_kv_config": {
            "settings_key": "cache.paged_ssd_cache_dir",
            "alias_key": "cache.ssd_cache_dir",
        },
    }


router = _router
