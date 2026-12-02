# SPDX-License-Identifier: Apache-2.0
"""Admin pool operations — safe idle-unpinned unload (#1815).

Exposes EnginePool.unload_if_idle_unpinned so an operator can free
resident memory without a full restart when the prefill memory guard
rejects all requests. force=true falls back to a hard unload for
engines that are busy, loading, or pinned.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from .auth import require_admin
from .helpers import _get_engine_pool

logger = logging.getLogger(__name__)

_router = APIRouter(prefix="/api/pool", tags=["admin-pool"])


class PoolUnloadRequest(BaseModel):
    model: str
    force: bool = False


@_router.post("/unload")
async def unload_pool_model(
    req: PoolUnloadRequest,
    is_admin: bool = Depends(require_admin),
):
    engine_pool = _get_engine_pool()
    if engine_pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    entry = engine_pool.get_entry(req.model)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model}")
    if entry.engine is None:
        return {
            "status": "ok",
            "model": req.model,
            "unloaded": False,
            "forced": False,
            "message": f"Model not loaded: {req.model}",
        }

    unloaded = await engine_pool.unload_if_idle_unpinned(req.model)
    forced = False
    if not unloaded and req.force:
        logger.warning(
            "pool-unload: safe unload refused for %s (busy/loading/pinned) — forcing",
            req.model,
        )
        await engine_pool.unload_engine_async(req.model)
        unloaded = True
        forced = True

    if not unloaded:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Model {req.model} is busy, loading, or pinned; "
                "retry with force=true to hard-unload"
            ),
        )

    logger.info(
        "pool-unload: model=%s forced=%s (is_admin=%s)", req.model, forced, is_admin
    )
    return {
        "status": "ok",
        "model": req.model,
        "unloaded": True,
        "forced": forced,
    }


router = _router
