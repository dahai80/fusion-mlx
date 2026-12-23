# SPDX-License-Identifier: Apache-2.0
# #1983: explicit lifecycle for named cross-role prefix pins.
import asyncio
import logging
from functools import partial

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from ..middleware.auth import request_principal
from .auth import require_admin
from .cache_namespaces import REGISTRY
from .helpers import _audit_admin_action

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/prefix-cache", tags=["admin-prefix-cache"])


class PrefixReleaseRequest(BaseModel):
    prefix_id: str = Field(min_length=1, max_length=256)
    cache_namespace: str = Field(default="default", min_length=1, max_length=128)
    role: str = Field(default="system", min_length=1, max_length=64)

    @field_validator("prefix_id")
    @classmethod
    def _validate_prefix_id(cls, v):
        if not v.strip():
            logger.warning("prefix pin release rejected blank prefix_id")
            raise ValueError("prefix_id must contain non-whitespace characters")
        return v


def _loaded_pool_entries(pool):
    entries = getattr(pool, "_entries", {})
    return [
        (model, engine)
        for model, entry in entries.items()
        if (engine := entry.engine) is not None
    ]


def _scheduler(engine):
    from ..pool.engine_pool import EnginePool

    return EnginePool._resolve_scheduler_from_engine(engine)


def _release_one(
    engine,
    prefix_id: str,
    cache_namespace: str = "default",
    prefix_role: str = "system",
) -> bool:
    sched = _scheduler(engine)
    cache = getattr(sched, "block_aware_cache", None)
    release = getattr(cache, "release_prefix", None)
    return (
        bool(
            release(
                prefix_id,
                cache_namespace=cache_namespace,
                prefix_role=prefix_role,
            )
        )
        if callable(release)
        else False
    )


@router.delete("/pins")
async def release_prefix_pin(
    body: PrefixReleaseRequest,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    try:
        REGISTRY.authorize(request_principal(request), body.cache_namespace)
    except PermissionError as exc:
        logger.warning("prefix pin release rejected: unauthorized namespace")
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    from ..server import _server_state

    pool = _server_state.get("engine_pool")
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    entries = _loaded_pool_entries(pool)
    released = 0
    loop = asyncio.get_running_loop()
    for _model, engine in entries:
        sched = _scheduler(engine)
        executor = getattr(getattr(engine, "_engine", None), "_mlx_executor", None)
        if executor is not None:
            ok = await loop.run_in_executor(
                executor,
                partial(
                    _release_one,
                    engine,
                    body.prefix_id,
                    body.cache_namespace,
                    body.role,
                ),
            )
        else:
            ok = _release_one(engine, body.prefix_id, body.cache_namespace, body.role)
        released += int(ok)
    if released == 0:
        raise HTTPException(status_code=404, detail="Prefix pin not found")
    _audit_admin_action("prefix_pin_release", detail={"prefix_id": body.prefix_id})
    logger.info("prefix pin release: prefix_id=%s engines=%d", body.prefix_id, released)
    return {"status": "released", "prefix_id": body.prefix_id, "engines": released}
