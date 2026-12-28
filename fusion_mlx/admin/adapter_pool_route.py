# SPDX-License-Identifier: Apache-2.0
# #1982: cowork-triggered LoRA delta prefetch.
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from fusion_mlx.pool.adapter_provenance import AdapterProvenanceError
from fusion_mlx.pool.execution_identity import ExecutionIdentityMismatch

from .auth import require_admin
from .helpers import _get_engine_pool

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/adapters", tags=["admin-adapters"])


class AdapterPrefetchRequest(BaseModel):
    base_model_id: str = Field(min_length=1)
    adapter_path: str = Field(min_length=1)


class AdapterLoadRequest(BaseModel):
    base_model_id: str = Field(min_length=1)
    adapter_path: str = Field(min_length=1)
    # M1 (#2018 review): a malformed digest is a bad request (422 via
    # pydantic), not an identity conflict; the pool-level check stays as
    # defense-in-depth for non-HTTP callers.
    expected_adapter_sha256: str = Field(min_length=1, pattern=r"[0-9a-f]{64}")
    reload: bool = True
    # P49: explicit operator confirmation required to load an adapter whose
    # training manifest records live-traffic-derived data sources (T1).
    provenance_confirmed: bool = False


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


@router.post("/load")
async def load_adapter_verified(
    body: AdapterLoadRequest, is_admin: bool = Depends(require_admin)
):
    # #2018: verified adapter load/reload keyed by expected content hash.
    pool = _get_engine_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")
    try:
        identity = await pool.load_adapter_with_identity(
            body.base_model_id,
            body.adapter_path,
            body.expected_adapter_sha256,
            reload=body.reload,
            provenance_confirmed=body.provenance_confirmed,
        )
    except ExecutionIdentityMismatch as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.http_detail()
        ) from exc
    except AdapterProvenanceError as exc:
        raise HTTPException(
            status_code=exc.status_code, detail=exc.http_detail()
        ) from exc
    return {
        "status": "loaded",
        "execution_identity": identity.to_dict(),
    }
