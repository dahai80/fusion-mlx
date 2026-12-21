# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..eval_ppl import discover_quant_variants
from . import eval_jobs
from .auth import require_admin
from .memory_lease import LeaseDenied as LeaseDenied  # noqa: F401

logger = logging.getLogger(__name__)

_router = APIRouter(prefix="/api/eval", tags=["admin-eval"])


class PplEvalRequest(BaseModel):
    model: str
    dataset_path: str | None = None
    window: int = Field(default=2048, ge=2)
    max_windows: int | None = Field(default=None, ge=1)
    lease_gb: float = 8.0
    min_lease_gb: float = 0.0


class EvalJobRequest(PplEvalRequest):
    pass


@_router.get("/quant-variants")
async def get_quant_variants(
    model: str,
    is_admin: bool = Depends(require_admin),
):
    return {"model": model, "variants": discover_quant_variants(model)}


@_router.post("/jobs")
async def create_eval_job(
    req: EvalJobRequest,
    is_admin: bool = Depends(require_admin),
):
    job_id = await eval_jobs.create_eval_job(req.model_dump())
    return {"job_id": job_id}


@_router.get("/jobs")
async def list_eval_jobs(is_admin: bool = Depends(require_admin)):
    return {"jobs": eval_jobs.get_eval_job_service().list_jobs()}


@_router.get("/jobs/{job_id}")
async def get_eval_job(job_id: str, is_admin: bool = Depends(require_admin)):
    job = await eval_jobs.get_eval_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Eval job not found")
    return job


@_router.post("/jobs/{job_id}/cancel")
async def cancel_eval_job(job_id: str, is_admin: bool = Depends(require_admin)):
    try:
        snapshot = await eval_jobs.cancel_eval_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Eval job not found")
    return JSONResponse(status_code=202, content=snapshot)


@_router.post("/ppl")
async def run_ppl_eval(
    req: PplEvalRequest,
    is_admin: bool = Depends(require_admin),
):
    service = eval_jobs.get_eval_job_service()
    job_id = await service.create_eval_job(req.model_dump())
    task = service._tasks[job_id]
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.done():
            await service.cancel(job_id)
        raise
    job = service.snapshot(job_id)
    http_error = service._http_errors.get(job_id)
    if http_error is not None:
        raise http_error
    if job["status"] == "succeeded":
        result = {"model": job["model"], **job["result"]}
        result.setdefault("dataset", "injected-worker")
        return {**result, "lease_id": job["lease"]["lease_id"], "job_id": job_id}
    if job["status"] == "cancelled":
        raise HTTPException(status_code=409, detail="PPL eval was cancelled")
    if job["error_code"] == "insufficient_memory":
        raise HTTPException(status_code=503, detail=job["error"])
    raise HTTPException(status_code=500, detail=f"ppl eval failed: {job['error']}")


router = _router
