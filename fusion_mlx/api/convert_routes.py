# SPDX-License-Identifier: Apache-2.0
# Async job API for HF->MLX conversion + weight quantization. Reuses the
# `fusion-mlx convert` CLI pipeline (fusion_mlx.cli_convert) as the job body.
# Conversion is long-running + memory-heavy (loads a full model, writes a new
# artifact), so a synchronous endpoint is the wrong shape: jobs run on a
# single-worker thread pool - serialized to avoid OOM on one machine - and are
# polled via GET .../jobs/{job_id}. This implements issue #103's 0.4.8 design.

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ..admin.auth import require_admin
from ..middleware import require_model_hub_source
from .convert_models import ConvertRequest, MergeAdapterRequest, QuantizeRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["convert"])

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()

# #1078: track submitted futures so queued jobs can be cancelled before the
# single-worker executor picks them up. Running jobs cannot be cancelled
# (mlx-lm convert() has no cancel hook) — the cancel endpoint returns 409
# for those so the GUI can show an honest "cannot cancel" state.
_futures: dict[str, Future] = {}

# Single-worker pool: a conversion loads a full model into memory, so serialize
# jobs to avoid OOM. A queued job waits for the prior one to finish.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="convert-job")

# #1010: terminal jobs accumulate forever without a DELETE endpoint or TTL.
# Cap retained jobs + sweep terminal ones older than TTL on every submit.
_MAX_JOBS = 200
_JOB_TTL_SECONDS = 3600
_TERMINAL_STATUSES = frozenset({"completed", "failed", "interrupted", "cancelled"})


def _prune_jobs() -> None:
    # #1010: called under _jobs_lock on submit. Evict terminal jobs older than
    # TTL first; if still over cap, drop oldest terminal jobs until under cap.
    now = _now()
    stale = [
        jid
        for jid, j in _jobs.items()
        if j["status"] in _TERMINAL_STATUSES
        and (now - j.get("updated_at", j.get("created_at", now))) > _JOB_TTL_SECONDS
    ]
    for jid in stale:
        _jobs.pop(jid, None)
        _futures.pop(jid, None)
    if stale:
        logger.info(
            "convert: pruned %d stale terminal job(s) (TTL=%ds)",
            len(stale),
            _JOB_TTL_SECONDS,
        )
    if len(_jobs) > _MAX_JOBS:
        terminal = sorted(
            (
                (j.get("updated_at", 0.0), jid)
                for jid, j in _jobs.items()
                if j["status"] in _TERMINAL_STATUSES
            ),
            key=lambda x: x[0],
        )
        excess = len(_jobs) - _MAX_JOBS
        for _, jid in terminal[:excess]:
            _jobs.pop(jid, None)
            _futures.pop(jid, None)
        logger.info(
            "convert: pruned %d oldest terminal job(s) (cap=%d)",
            min(excess, len(terminal)),
            _MAX_JOBS,
        )


def shutdown_convert_executor(wait: bool = False) -> None:
    # E-11 (#811): the convert/quantize executor was never closed. On
    # SIGTERM a running conversion left a half-written output dir on
    # disk AND a lingering worker thread. Mark every in-flight job as
    # interrupted so the half-written state is visible to pollers, then
    # shut the executor down. Best-effort: the running job cannot be
    # cancelled mid-convert (mlx-lm convert() has no cancel hook), but
    # shutdown(wait=False) drains the queue and lets the worker exit
    # without starting queued jobs.
    with _jobs_lock:
        for job in _jobs.values():
            if job["status"] in ("queued", "running"):
                job["status"] = "interrupted"
                job["error"] = "server shutdown"
                job["updated_at"] = _now()
    try:
        _executor.shutdown(wait=wait, cancel_futures=True)
    except Exception:
        logger.debug("convert executor shutdown raised", exc_info=True)


import atexit

atexit.register(shutdown_convert_executor)

_FP_QUANT_MODES = ("mxfp4", "nvfp4", "mxfp8")


def _now() -> float:
    return time.time()


def _new_job(kind: str, model: str) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:16]
    now = _now()
    return {
        "job_id": job_id,
        "kind": kind,
        "model": model,
        "status": "queued",
        "progress": 0.0,
        "output_path": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }


def _set(job: dict[str, Any], **fields: Any) -> None:
    with _jobs_lock:
        job.update(fields)
        job["updated_at"] = _now()


def _run_job(job: dict[str, Any], req: ConvertRequest | QuantizeRequest) -> None:
    # Reuse the convert CLI pipeline: alias resolution -> kwargs build -> run.
    from fusion_mlx.cli_convert import _build_convert_kwargs, _run_convert
    from fusion_mlx.model_aliases import resolve_model

    # #1078: a queued job may have been cancelled before the executor picked
    # it up. Skip the work and leave the cancelled status in place.
    with _jobs_lock:
        if job["status"] == "cancelled":
            logger.info(
                "convert job %s skipped (cancelled while queued)", job["job_id"]
            )
            return

    try:
        model = resolve_model(req.model)
        args_ns = SimpleNamespace(
            out=req.output_path,
            quant_bits=req.quant_bits,
            quant_mode=req.quant_mode,
            quant_group_size=req.quant_group_size,
            dtype=req.dtype,
            upload_repo=req.upload_repo,
            dequantize=getattr(req, "dequantize", False),
            trust_remote_code=req.trust_remote_code,
        )
        kwargs = _build_convert_kwargs(args_ns, model)
        _set(job, status="running", progress=0.1)
        logger.info(
            "convert job %s running: model=%s -> %s (quantize=%s bits=%s mode=%s)",
            job["job_id"],
            model,
            kwargs["mlx_path"],
            kwargs["quantize"],
            kwargs["q_bits"],
            kwargs["q_mode"],
        )
        # mlx-lm's convert() exposes no stable progress callback, so progress is
        # coarse: 0.1 (running) -> 1.0 (done|failed). Do not fake intermediate values.
        out = _run_convert(model, **kwargs)
        _set(job, status="completed", progress=1.0, output_path=out)
        logger.info("convert job %s done: output=%s", job["job_id"], out)
    except Exception as exc:
        _set(job, status="failed", progress=1.0, error=str(exc))
        logger.exception("convert job %s failed", job["job_id"])


def _submit(kind: str, req: ConvertRequest | QuantizeRequest) -> dict[str, Any]:
    job = _new_job(kind, req.model)
    with _jobs_lock:
        _prune_jobs()
        _jobs[job["job_id"]] = job
    logger.info("%s job %s queued: model=%s", kind, job["job_id"], req.model)
    fut = _executor.submit(_run_job, job, req)
    with _jobs_lock:
        _futures[job["job_id"]] = fut
    return {"job_id": job["job_id"], "status": "queued"}


def _cancel_job(job_id: str, kind: str) -> dict[str, Any]:
    # #1078: cancel a queued job. Running jobs cannot be cancelled (mlx-lm
    # convert() has no cancel hook) — return 409 so the GUI shows an honest
    # "cannot cancel" state. Terminal jobs are idempotent no-ops.
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None or job["kind"] != kind:
            raise HTTPException(404, detail=f"Job '{job_id}' not found")
        status = job["status"]
        if status in _TERMINAL_STATUSES:
            return {"job_id": job_id, "status": status}
        if status == "running":
            raise HTTPException(
                409,
                detail=f"Job '{job_id}' is running — mlx-lm convert() has no "
                "cancel hook; wait for completion or restart the server",
            )
        # queued — cancel the future + mark cancelled. _run_job checks the
        # status at entry and skips if already cancelled (race: the executor
        # may have just picked it up).
        fut = _futures.pop(job_id, None)
        job["status"] = "cancelled"
        job["updated_at"] = _now()
    if fut is not None:
        fut.cancel()
    logger.info("%s job %s cancelled (was queued)", kind, job_id)
    return {"job_id": job_id, "status": "cancelled"}


def _list_jobs(kind: str) -> list[dict[str, Any]]:
    with _jobs_lock:
        items = [dict(j) for j in _jobs.values() if j["kind"] == kind]
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items


def _get_job(job_id: str, kind: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None or job["kind"] != kind:
            raise HTTPException(404, detail=f"Job '{job_id}' not found")
        return dict(job)


def _delete_job(job_id: str, kind: str) -> dict[str, Any]:
    # #1010: DELETE endpoint for terminal jobs. Running/queued jobs cannot be
    # deleted (safety — a half-deleted running job would confuse pollers).
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None or job["kind"] != kind:
            raise HTTPException(404, detail=f"Job '{job_id}' not found")
        if job["status"] not in _TERMINAL_STATUSES:
            raise HTTPException(
                409,
                detail=f"Job '{job_id}' is still {job['status']} — "
                "wait for completion or interrupt via server shutdown",
            )
        _jobs.pop(job_id, None)
        _futures.pop(job_id, None)
    logger.info("%s job %s deleted", kind, job_id)
    return {"job_id": job_id, "status": "deleted"}


@router.post("/convert")
async def start_convert(
    request: ConvertRequest,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    return _submit("convert", request)


@router.post("/quantize")
async def start_quantize(
    request: QuantizeRequest,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    if request.quant_bits is None and request.quant_mode not in _FP_QUANT_MODES:
        raise HTTPException(
            400,
            detail="/v1/quantize requires quant_bits or a float quant_mode "
            "(mxfp4/nvfp4/mxfp8)",
        )
    return _submit("quantize", request)


@router.get("/convert/jobs")
async def list_convert_jobs(
    _is_admin: bool = Depends(require_admin),
) -> list[dict[str, Any]]:
    return _list_jobs("convert")


@router.get("/convert/jobs/{job_id}")
async def get_convert_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    return _get_job(job_id, "convert")


@router.delete("/convert/jobs/{job_id}")
async def delete_convert_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    return _delete_job(job_id, "convert")


@router.post("/convert/jobs/{job_id}/cancel")
async def cancel_convert_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    # #1078: cancel a queued convert job. Running jobs return 409.
    return _cancel_job(job_id, "convert")


@router.get("/quantize/jobs")
async def list_quantize_jobs(
    _is_admin: bool = Depends(require_admin),
) -> list[dict[str, Any]]:
    return _list_jobs("quantize")


@router.get("/quantize/jobs/{job_id}")
async def get_quantize_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    return _get_job(job_id, "quantize")


@router.delete("/quantize/jobs/{job_id}")
async def delete_quantize_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    return _delete_job(job_id, "quantize")


@router.post("/quantize/jobs/{job_id}/cancel")
async def cancel_quantize_job(
    job_id: str,
    _is_admin: bool = Depends(require_admin),
) -> dict[str, Any]:
    # #1078: cancel a queued quantize job. Running jobs return 409.
    return _cancel_job(job_id, "quantize")


# --- LoRA/DoRA adapter merge (#584) -------------------------------------
# Fuses trained adapters into the base model and persists the merged weights,
# mirroring `mlx_lm.fuse`. Unlike /convert, fusion-mlx's hub client
# (fusion-model-hub #22 _run_merge) calls this synchronously and expects the
# output_path in the response body, so we run on the same serialized
# single-worker _executor (OOM-safe alongside convert/quantize) and await via
# asyncio.wrap_future rather than spawning an async job. Small LoRA merges are
# fast; large bases are bounded by the hub's 300s client timeout.


def _copy_lastkv_aux_weights(
    base_model: str, config: dict[str, Any], save_path: Path
) -> None:
    # LastKV fused exports keep lastkv_alphas_path (blend params relative to
    # the base model dir) in config.json, but mlx_lm.save writes only weights,
    # config, and tokenizer. Serving the merged model then dies with
    # "[load_safetensors] Failed to open file lastkv_alphas.safetensors"
    # because the aux file never made it into the output dir. Copy it when
    # the base dir carries it; anything else stays a logged no-op so
    # non-LastKV and HF-repo bases are untouched.
    import shutil

    name = config.get("lastkv_alphas_path")
    if not name:
        return
    src = Path(name)
    if not src.is_absolute():
        src = Path(base_model) / name
    if not src.is_file():
        logger.warning(
            "merge-adapter: config references %s but %s has no such file; "
            "merged model may fail to serve",
            name,
            base_model,
        )
        return
    dst = save_path / src.name
    if dst.exists():
        return
    shutil.copy2(src, dst)
    logger.info("merge-adapter: copied LastKV aux weights %s -> %s", src, dst)


def _run_merge_sync(
    base_model: str,
    adapter_path: str,
    output_path: str,
    dequantize: bool,
    upload_repo: str | None,
) -> str:
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.utils import dequantize_model, load, save, upload_to_hub

    # Apply the same pre-load patch dispatch the serving path uses, BEFORE
    # mlx_lm.load: a vendored model type like qwen4_moe has no mlx_lm
    # registration in this interpreter, so load would die with
    # "Model type qwen4_moe not supported." Idempotent.
    from ..utils.model_loading import maybe_apply_pre_load_patches

    maybe_apply_pre_load_patches(base_model)

    logger.info(
        "merge-adapter: base=%s adapter=%s -> %s (dequantize=%s)",
        base_model,
        adapter_path,
        output_path,
        dequantize,
    )
    # trust_remote_code=True: this merge runs in a worker thread where the
    # transformers custom-code SIGALRM prompt path cannot run (signal only
    # works in the main thread). Opt in explicitly like the serving path.
    model, tokenizer, config = load(
        base_model,
        adapter_path=adapter_path,
        return_config=True,
        tokenizer_config={"trust_remote_code": True},
    )

    fused_linears = [
        (name, module.fuse(dequantize=dequantize))
        for name, module in model.named_modules()
        if hasattr(module, "fuse")
    ]
    if fused_linears:
        model.update_modules(tree_unflatten(fused_linears))
        logger.info("merge-adapter: fused %d LoRA/DoRA layers", len(fused_linears))
    else:
        logger.warning(
            "merge-adapter: no fuse() layers found in %s (adapter_path mismatch?)",
            base_model,
        )

    if dequantize:
        logger.info("merge-adapter: dequantizing merged model")
        model = dequantize_model(model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)

    save_path = Path(output_path)
    save(save_path, base_model, model, tokenizer, config, donate_model=False)
    logger.info("merge-adapter: wrote fused model to %s", save_path)
    _copy_lastkv_aux_weights(base_model, config, save_path)

    if upload_repo is not None:
        upload_to_hub(str(save_path), upload_repo)
        logger.info("merge-adapter: uploaded fused model to %s", upload_repo)

    _ = tree_flatten
    return str(save_path)


def _merge_base_local_candidates() -> list[str]:
    # Model directories a bare model id may resolve against for merge.
    # Mirrors model_aliases._allowed_model_dirs so merge-adapter accepts the
    # same local model ids the rest of the engine does.
    from ..model_aliases import _allowed_model_dirs

    return _allowed_model_dirs()


def _resolve_merge_base(base_model: str) -> str:
    # mlx_lm.load treats a bare name as an HF repo id and hits
    # snapshot_download, which fails offline even when the model is cached
    # locally under a models dir (base-path multi-model serve mode). Resolve
    # a non-directory base to a local model dir first; unknown names pass
    # through unchanged so real HF repo paths still download.
    if Path(base_model).is_dir():
        return base_model
    for d in _merge_base_local_candidates():
        candidate = Path(d) / base_model
        if candidate.is_dir():
            return str(candidate)
    return base_model


@router.post("/merge-adapter")
async def merge_adapter(
    request: MergeAdapterRequest,
    _is_admin: bool = Depends(require_admin),
    _source: bool = Depends(require_model_hub_source),
) -> dict[str, Any]:
    if _executor._broken:  # executor was shut down (e.g. during shutdown)
        raise HTTPException(503, detail="Convert/merge executor unavailable")
    from ..model_aliases import resolve_model

    base_model = _resolve_merge_base(resolve_model(request.model))
    save_path = request.output_path or f"{Path(request.model).name}-fused"
    logger.info(
        "merge-adapter job: model=%s resolved=%s adapter=%s",
        request.model,
        base_model,
        request.adapter_path,
    )
    try:
        future: Future = _executor.submit(
            _run_merge_sync,
            base_model,
            request.adapter_path,
            save_path,
            request.dequantize,
            request.upload_repo,
        )
        output_path = await asyncio.wrap_future(future)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("merge-adapter failed: model=%s", request.model)
        raise HTTPException(500, detail=f"merge-adapter failed: {exc}") from exc
    return {
        "status": "ok",
        "model": request.model,
        "output_path": output_path,
    }
