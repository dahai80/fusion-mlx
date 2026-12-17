# SPDX-License-Identifier: Apache-2.0
# #1985: local authenticated polling after missed downstream terminal frames.
import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from .auth import require_admin
from .helpers import _get_engine_pool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/terminal-usage", tags=["admin-terminal-usage"])


def _engines(pool):
    for model_id in pool.get_loaded_model_ids():
        entry = pool.get_entry(model_id)
        engine = getattr(entry, "engine", None)
        if engine is not None:
            yield engine


def _core(engine):
    inner = getattr(engine, "_engine", None)
    return getattr(inner, "engine", inner) if inner is not None else engine


@router.get("/{request_id:path}")
async def lookup_terminal_usage(
    request_id: str,
    after_sequence: int = Query(default=0, ge=0),
    is_admin: bool = Depends(require_admin),
):
    pool = _get_engine_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    for engine in _engines(pool):
        core = _core(engine)
        registry = getattr(core, "_terminal_usage", None)
        if registry is not None:
            result = registry.lookup(request_id, after_sequence)
            if result["status"] != "not_found":
                return result
    return {"status": "not_found", "reason": "unknown request or prior engine instance"}
