# SPDX-License-Identifier: Apache-2.0
"""Admin eval plane (#1914 part 3, #1947).

POST /api/eval/ppl — real-weights perplexity for one model, orchestrated
through the memory-lease plane (#1936): acquire before the load, release
in a finally. The lease also gives the router its training-active signal.
GET /api/eval/quant-variants — discover on-disk quantization variants so
external benches never hardcode quant names.
"""

import logging
import os
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ..eval_ppl import compute_ppl, discover_quant_variants, load_dataset_text
from .auth import require_admin
from .memory_lease import MANAGER, LeaseDenied

logger = logging.getLogger(__name__)

_router = APIRouter(prefix="/api/eval", tags=["admin-eval"])


class PplEvalRequest(BaseModel):
    model: str
    dataset_path: str | None = None
    window: int = 2048
    max_windows: int | None = None
    # Lease plane: GB the eval expects to hold. Default covers a 0.6B-4B
    # eval load; callers may raise for bigger models.
    lease_gb: float = 8.0
    min_lease_gb: float = 0.0


@_router.get("/quant-variants")
async def get_quant_variants(
    model: str,
    is_admin: bool = Depends(require_admin),
):
    return {"model": model, "variants": discover_quant_variants(model)}


@_router.post("/ppl")
async def run_ppl_eval(
    req: PplEvalRequest,
    is_admin: bool = Depends(require_admin),
):
    text, dataset_label = load_dataset_text(req.dataset_path)

    job_id = f"ppl-eval-{int(time.time())}"
    try:
        lease = MANAGER.acquire(
            job_id=job_id,
            requested_gb=req.lease_gb,
            min_gb=req.min_lease_gb,
            pid=os.getpid(),
        )
    except LeaseDenied as exc:
        raise exc

    lease_id = lease.lease_id
    started = time.monotonic()
    model = None
    try:
        from mlx_lm import load as mlx_lm_load

        logger.info("ppl-eval: loading model=%s (job=%s)", req.model, job_id)
        model, tokenizer = mlx_lm_load(req.model)
        result = compute_ppl(
            model,
            tokenizer,
            text,
            window=req.window,
            max_windows=req.max_windows,
        )
        duration = time.monotonic() - started
        return {
            "model": req.model,
            "dataset": dataset_label,
            "duration_s": round(duration, 3),
            "lease_id": lease_id,
            "job_id": job_id,
            **result,
        }
    except LeaseDenied:
        raise
    except Exception as exc:
        logger.error("ppl-eval failed model=%s: %s", req.model, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"ppl eval failed: {exc}")
    finally:
        if model is not None:
            del model
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass
        try:
            MANAGER.release(lease_id)
        except Exception:
            logger.warning("ppl-eval: lease release failed lease=%s", lease_id)


router = _router
