# SPDX-License-Identifier: Apache-2.0
# #1982: cowork-triggered LoRA delta prefetch.
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from .auth import require_admin
from .helpers import _get_engine_pool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/adapters", tags=["admin-adapters"])


class AdapterPrefetchRequest(BaseModel):
    base_model_id: str = Field(min_length=1)
    adapter_path: str = Field(min_length=1)


@router.post("/prefetch", status_code=202)
async def prefetch_adapter(
    body: AdapterPrefetchRequest, is_admin: bool = Depends(require_admin)
):
    pool = _get_engine_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    try:
        await pool.prefetch_adapter(body.base_model_id, body.adapter_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "scheduled", "base_model_id": body.base_model_id}
