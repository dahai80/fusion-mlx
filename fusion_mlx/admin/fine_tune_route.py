# SPDX-License-Identifier: Apache-2.0
"""Admin routes for LoRA/DORA fine-tuning.

Importers/callers:
  - fusion_mlx.server imports router + set_fine_tune_context for startup wiring
  - fusion_mlx.admin.helpers (no direct import, uses _get_engine_pool)

Affected API:
  POST   /admin/api/fine-tune/jobs              — create training job
  POST   /admin/api/fine-tune/distributed/jobs   — create distributed job (submitter, #1566)
  POST   /admin/api/fine-tune/distributed/worker — join distributed job (worker node, #1566)
  GET    /admin/api/fine-tune/jobs              — list all jobs
  GET    /admin/api/fine-tune/jobs/{id}         — get job details
  POST   /admin/api/fine-tune/jobs/{id}/cancel  — cancel job
  DELETE /admin/api/fine-tune/jobs/{id}         — delete job record
  GET    /admin/api/fine-tune/jobs/{id}/stream   — SSE progress stream
  GET    /admin/api/fine-tune/adapters           — list saved adapters
  DELETE /admin/api/fine-tune/adapters           — delete adapter
  POST   /admin/api/fine-tune/adapters/{model_id}/{adapter_name}/serve  — serve adapter via EnginePool
  POST   /admin/api/fine-tune/adapters/{model_id}/{adapter_name}/unload — unload adapter engine
  GET    /admin/api/fine-tune/models             — list fine-tunable models

Data schemas: FineTuneConfig, FineTuneProgress, FineTuneJob (from fusion_mlx.training.service)

User verbatim instruction: "开始做，注意设计方案需要有GUI的设计和落地方案，提交给macos app，可以先提pr，晚点在梳理macos app都还需要哪些GUI落地"
"""

import asyncio
import json
import logging

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse

from .auth import require_admin
from .helpers import _get_engine_pool

logger = logging.getLogger(__name__)

_fine_tune_service = None
_engine_pool_ref = None
_grpo_service = None
_rft_service = None
_vlm_service = None
_dpo_service = None
_reward_service = None
_voice_service = None
_adapter_registry = None


def _adapter_registry_path():
    from pathlib import Path

    return Path.home() / ".fusion-mlx" / "adapters" / "registry.jsonl"


_router = APIRouter()


def set_fine_tune_context(pool, service=None, adapter_registry=None):
    global _engine_pool_ref, _fine_tune_service, _adapter_registry
    _engine_pool_ref = pool
    _fine_tune_service = service
    if adapter_registry is not None:
        _adapter_registry = adapter_registry
    elif _adapter_registry is None:
        from fusion_mlx.adapter.multi_lora import MultiLoRARegistry

        _adapter_registry = MultiLoRARegistry(str(_adapter_registry_path()))
    if service is not None and pool is not None:
        service.set_engine_pool(pool)
    if service is not None:
        service.set_adapter_registry(_adapter_registry)


def set_grpo_context(pool, service=None):
    global _grpo_service
    _grpo_service = service
    if service is not None and pool is not None:
        service.set_engine_pool(pool)


def set_rft_context(pool, service=None):
    global _rft_service
    _rft_service = service
    if service is not None and pool is not None:
        service.set_engine_pool(pool)


def set_vlm_context(pool, service=None):
    global _vlm_service
    _vlm_service = service
    if service is not None and pool is not None:
        service.set_engine_pool(pool)


def set_dpo_context(pool, service=None):
    global _dpo_service
    _dpo_service = service
    if service is not None and pool is not None:
        service.set_engine_pool(pool)


def set_reward_context(pool, service=None):
    global _reward_service
    _reward_service = service
    if service is not None and pool is not None:
        service.set_engine_pool(pool)


def set_voice_context(pool=None, service=None):
    global _voice_service
    _voice_service = service


def _get_grpo_service():
    global _grpo_service
    if _grpo_service is None:
        from fusion_mlx.training.grpo_service import GRPOService

        _grpo_service = GRPOService()
        if _engine_pool_ref is not None:
            _grpo_service.set_engine_pool(_engine_pool_ref)
    return _grpo_service


def _get_rft_service():
    global _rft_service
    if _rft_service is None:
        from fusion_mlx.training.rft_service import RFTService

        _rft_service = RFTService()
        if _engine_pool_ref is not None:
            _rft_service.set_engine_pool(_engine_pool_ref)
    return _rft_service


def _get_vlm_service():
    global _vlm_service
    if _vlm_service is None:
        from fusion_mlx.training.vlm_service import VLMFineTuneService

        _vlm_service = VLMFineTuneService()
        if _engine_pool_ref is not None:
            _vlm_service.set_engine_pool(_engine_pool_ref)
    return _vlm_service


def _get_dpo_service():
    global _dpo_service
    if _dpo_service is None:
        from fusion_mlx.training.dpo_service import DPOService

        _dpo_service = DPOService()
        if _engine_pool_ref is not None:
            _dpo_service.set_engine_pool(_engine_pool_ref)
    return _dpo_service


def _get_reward_service():
    global _reward_service
    if _reward_service is None:
        from fusion_mlx.training.reward_service import RewardService

        _reward_service = RewardService()
        if _engine_pool_ref is not None:
            _reward_service.set_engine_pool(_engine_pool_ref)
    return _reward_service


def _get_service():
    global _fine_tune_service
    if _fine_tune_service is None:
        from fusion_mlx.training.service import FineTuneService

        _fine_tune_service = FineTuneService()
        if _engine_pool_ref is not None:
            _fine_tune_service.set_engine_pool(_engine_pool_ref)
        _fine_tune_service.set_adapter_registry(_get_adapter_registry())
    return _fine_tune_service


def _get_voice_service():
    global _voice_service
    if _voice_service is None:
        from fusion_mlx.training.voice_service import VoiceService

        _voice_service = VoiceService()
    return _voice_service


# =============================================================================
# Job CRUD
# =============================================================================


# =========================================================================
# Distributed fine-tune jobs (#1566)
#
# Submitter (rank 0) fans out to worker nodes over HTTP; every node's
# fusion-mlx server spawns its own training child whose mlx_lm train()
# joins an mx.distributed ring via MLX_RANK / MLX_WORLD_SIZE /
# MLX_HOSTFILE. Rank 0 saves the adapter, so the final adapter lands in
# the standard adapters dir on the submitting node. All nodes share the
# submitter's job id so the trainer can poll any node.
# =========================================================================


def _validate_distributed_body(body: dict) -> tuple[str, "object", list[dict], int]:
    model_id = body.get("model_id", "")
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    nodes = body.get("nodes") or []
    if not nodes:
        raise HTTPException(
            status_code=400, detail="nodes is required (at least one entry)"
        )
    for i, node in enumerate(nodes):
        if not node.get("host") or not node.get("port"):
            raise HTTPException(
                status_code=400,
                detail=f"nodes[{i}] must carry host and port",
            )
        if not node.get("dataset"):
            raise HTTPException(
                status_code=400,
                detail=f"nodes[{i}] must carry a dataset path present on that node",
            )
    from fusion_mlx.training.service import FineTuneConfig

    try:
        config = FineTuneConfig(**(body.get("config") or {}))
        config.validate()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")
    # #2018: identity-pinned warm start is a parent-service contract — the
    # live resident base is validated through THIS node's engine pool before
    # eviction. Spawned workers share no pool, so accepting expectations here
    # would imply worker-local evidence that can never be verified. Fail
    # closed before job creation.
    if any(
        (
            config.expected_model_path,
            config.expected_snapshot_revision,
            config.expected_engine_generation,
            config.expected_init_adapter_sha256,
        )
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "error": {
                    "message": (
                        "identity-pinned fine-tune (expected_* config fields) "
                        "is not supported for distributed jobs; run a "
                        "single-node job instead"
                    ),
                    "type": "execution_identity_unsupported",
                    "code": "execution_identity_unsupported",
                }
            },
        )
    try:
        ring_base_port = int(body.get("ring_base_port", 45100))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="ring_base_port must be an int")
    return model_id, config, nodes, ring_base_port


def _ring_hostfile(nodes: list[dict], ring_base_port: int) -> str:
    # mlx ring contract (verified vs mlx._distributed_utils.launch): the
    # hostfile is a JSON list-of-lists of "ip:port" — one inner list per
    # rank, one entry per connection. Hosts must be IPs, not hostnames.
    import json as _json

    if len(nodes) <= 1:
        return ""
    return _json.dumps(
        [[f"{node['host']}:{ring_base_port + i}"] for i, node in enumerate(nodes)]
    )


def _write_hostfile_temp(hostfile_json: str, job_id: str) -> str:
    # MLX_HOSTFILE is a PATH, not content (launch.py writes a temp file and
    # exports the path). Mirror that: write a temp file and hand mlx the path.
    import os
    import tempfile

    fd, path = tempfile.mkstemp(prefix=f"mlx-hostfile-{job_id}-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        f.write(hostfile_json)
    return path


@_router.post("/api/fine-tune/distributed/jobs")
async def create_distributed_fine_tune_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    body = await request.json()
    model_id, config, nodes, ring_base_port = _validate_distributed_body(body)
    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    world_size = len(nodes)
    hostfile_json = _ring_hostfile(nodes, ring_base_port)
    hostfile_path = ""
    if hostfile_json:
        hostfile_path = _write_hostfile_temp(hostfile_json, "submit")
        logger.info(
            "Distributed fine-tune hostfile written: %s -> %s",
            hostfile_json,
            hostfile_path,
        )

    job = svc.create_job(
        model_id=model_id,
        dataset=nodes[0]["dataset"],
        config=config,
        adapter_name=body.get("adapter_name", ""),
        distributed={
            "role": "submitter",
            "rank": 0,
            "world_size": world_size,
            "hostfile": hostfile_path,
            "nodes": nodes,
            "ring_base_port": ring_base_port,
        },
    )

    # Fan out to worker ranks BEFORE the local rank starts training: the
    # ranks rendezvous inside mx.distributed.init(), so every worker must
    # be launched (HTTP + its own model load) while rank 0 is still early.
    # Rank 0 spends ~30s on model load before init(), which is the slack.
    import httpx

    auth_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() in ("authorization", "x-api-key")
    }
    workers: list[dict] = []
    try:
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            for rank, node in enumerate(nodes[1:], start=1):
                resp = await client.post(
                    f"http://{node['host']}:{node['port']}"
                    "/admin/api/fine-tune/distributed/worker",
                    json={
                        "job_id": job.job_id,
                        "model_id": model_id,
                        "config": body.get("config") or {},
                        "dataset": node["dataset"],
                        "rank": rank,
                        "world_size": world_size,
                        "ring_base_port": ring_base_port,
                        "hostfile_json": hostfile_json,
                        "adapter_name": job.adapter_name,
                    },
                    headers=auth_headers,
                )
                if resp.status_code != 200:
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"worker rank {rank} at {node['host']}:{node['port']} "
                            f"rejected the job: {resp.status_code} {resp.text[:200]}"
                        ),
                    )
                workers.append(
                    {"rank": rank, "node": node, "job_id": resp.json().get("job_id")}
                )
    except HTTPException:
        from fusion_mlx.training.service import JobStatus

        job.status = JobStatus.FAILED
        job.terminal = True
        job.error = "distributed fan-out failed — see events"
        svc._persist_jobs()
        raise

    svc.start_processing()
    result = job.to_dict()
    result["workers"] = workers
    return result


@_router.post("/api/fine-tune/distributed/worker")
async def create_distributed_worker_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    body = await request.json()
    model_id = body.get("model_id", "")
    dataset = body.get("dataset", "")
    rank = body.get("rank")
    world_size = body.get("world_size")
    if not model_id or not dataset or rank is None or not world_size:
        raise HTTPException(
            status_code=400,
            detail="model_id, dataset, rank and world_size are required",
        )
    from fusion_mlx.training.service import FineTuneConfig

    try:
        config = FineTuneConfig(**(body.get("config") or {}))
        config.validate()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    import os
    import tempfile

    hostfile_json = body.get("hostfile_json") or ""
    hostfile_path = ""
    if hostfile_json and int(world_size) > 1:
        fd, hostfile_path = tempfile.mkstemp(
            prefix=f"mlx-hostfile-{body.get('job_id', 'worker')}-", suffix=".json"
        )
        with os.fdopen(fd, "w") as f:
            f.write(hostfile_json)

    job = svc.create_job(
        model_id=model_id,
        dataset=dataset,
        config=config,
        adapter_name=body.get("adapter_name", ""),
        job_id=body.get("job_id", ""),
        distributed={
            "role": "worker",
            "rank": int(rank),
            "world_size": int(world_size),
            "hostfile": hostfile_path,
        },
    )
    svc.start_processing()
    return job.to_dict()


@_router.post("/api/fine-tune/jobs")
async def create_fine_tune_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    body = await request.json()

    model_id = body.get("model_id", "")
    dataset = body.get("dataset", "")
    adapter_name = body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not dataset:
        raise HTTPException(status_code=400, detail="dataset is required")

    from fusion_mlx.training.service import FineTuneConfig

    config_body = body.get("config", {})
    try:
        config = FineTuneConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        # Clients may send the HF repo id; the pool entry lives under the
        # canonical registry key. Same resolution contract as the engine
        # pool's identity paths (found by the #2018 real-model smoke).
        model_id = pool.resolve_registry_key(model_id)
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a text model (type: {entry.model_type})",
            )

    job = svc.create_job(
        model_id=model_id,
        dataset=dataset,
        config=config,
        adapter_name=adapter_name,
    )

    svc.start_processing()

    return job.to_dict()


@_router.get("/api/fine-tune/jobs")
async def list_fine_tune_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/jobs/models")
async def list_finetunable_models_jobs_path(
    is_admin: bool = Depends(require_admin),
):
    # #397: fusion-trainer calls /admin/api/fine-tune/jobs/models to
    # enumerate trainable models. Register this STATIC path before the
    # parameterized /jobs/{job_id} route, else job_id=="models" shadows it.
    return await list_finetunable_models(is_admin=is_admin)


@_router.get("/api/fine-tune/jobs/{job_id}")
async def get_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/jobs/{job_id}/cancel")
async def cancel_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/jobs/{job_id}")
async def delete_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


# =============================================================================
# SSE Progress Stream
# =============================================================================


@_router.get("/api/fine-tune/jobs/{job_id}/stream")
async def stream_fine_tune_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# Adapter Management
# =============================================================================


def _get_adapter_registry():
    global _adapter_registry
    if _adapter_registry is None:
        from fusion_mlx.adapter.multi_lora import MultiLoRARegistry

        _adapter_registry = MultiLoRARegistry(str(_adapter_registry_path()))
    return _adapter_registry


def _live_adapter_pool():
    return _get_engine_pool() or _engine_pool_ref


@_router.get("/api/adapters")
async def list_live_adapters(is_admin: bool = Depends(require_admin)):
    return {
        "adapters": [
            entry.to_dict() for entry in _get_adapter_registry().list_adapters()
        ]
    }


@_router.post("/api/adapters")
async def mount_live_adapter(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    _check_adapter_lease(body)
    registry = _get_adapter_registry()
    adapter_id = str(body.get("adapter_id") or "").strip()
    if not adapter_id:
        raise HTTPException(status_code=422, detail="adapter_id required")
    try:
        pool = _get_engine_pool()
        if pool is None:
            pool = _engine_pool_ref
        entry = await registry.mount(
            pool,
            adapter_id,
            str(body.get("adapter_path") or ""),
            str(body.get("base_model") or ""),
        )
        if body.get("lease_id"):
            try:
                _check_adapter_lease(body)
            except HTTPException:
                await _compensate_adapter_mount(registry, entry)
                raise
    except HTTPException:
        raise
    except ValueError as exc:
        if "already registered" in str(exc):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return entry.to_dict()


async def _compensate_adapter_mount(registry, entry) -> None:
    try:
        await registry.remove_live(_live_adapter_pool(), entry.adapter_id)
    except Exception:
        logger.exception("adapter lease compensation failed for %s", entry.adapter_id)
        raise


@_router.post("/api/adapters/{adapter_id}/activate")
async def activate_live_adapter(
    adapter_id: str,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    _check_adapter_lease(body)
    registry = _get_adapter_registry()
    snapshot = registry.snapshot(adapter_id)
    if snapshot["entry"] is None:
        raise HTTPException(status_code=404, detail="adapter not found")
    try:
        entry = await registry.activate_live(
            _live_adapter_pool(), adapter_id, float(body.get("traffic_share", 0))
        )
        if body.get("lease_id"):
            try:
                _check_adapter_lease(body)
            except HTTPException:
                registry.restore(snapshot)
                raise
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="adapter not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return entry.to_dict()


@_router.post("/api/adapters/{adapter_id}/retire")
async def retire_live_adapter(
    adapter_id: str,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    _check_adapter_lease(body)
    registry = _get_adapter_registry()
    snapshot = registry.snapshot(adapter_id)
    if snapshot["entry"] is None:
        raise HTTPException(status_code=404, detail="adapter not found")
    entry = registry.get(adapter_id)
    try:
        await registry.retire_live(_live_adapter_pool(), adapter_id)
        if body.get("lease_id"):
            try:
                _check_adapter_lease(body)
            except HTTPException:
                await registry.remount(_live_adapter_pool(), snapshot)
                raise
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="adapter not found") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return entry.to_dict()


@_router.get("/api/fine-tune/adapters")
async def list_adapters(
    model_id: str = "",
    is_admin: bool = Depends(require_admin),
):
    svc = _get_service()
    return svc.list_adapters(model_id=model_id or None)


@_router.delete("/api/fine-tune/adapters")
async def delete_adapter(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    model_id = body.get("model_id", "")
    adapter_name = body.get("adapter_name", "")
    if not model_id or not adapter_name:
        raise HTTPException(
            status_code=400, detail="model_id and adapter_name required"
        )

    svc = _get_service()
    if not svc.delete_adapter(model_id, adapter_name):
        raise HTTPException(status_code=404, detail="Adapter not found")
    return {"status": "deleted"}


# =============================================================================
# Adapter Serving (hot-swap via EnginePool)
# =============================================================================


# #1319: model_id may itself contain slashes (repo-style ids like
# "mlx-community/Qwen3.5-4B-MLX-4bit"), so the adapter ref is captured as a
# single path param and split at the last "/" — adapter names never do.
def _split_adapter_ref(adapter_ref: str) -> tuple[str, str]:
    model_id, _, adapter_name = adapter_ref.rpartition("/")
    if not model_id or not adapter_name:
        raise HTTPException(
            status_code=400,
            detail="adapter ref must be <model_id>/<adapter_name>",
        )
    return model_id, adapter_name


# #1975: fail-closed fencing gate for adapter hot-load/unload. A request
# that claims a memory lease (lease_id + fencing_token from the lease
# plane) is validated against the live lease record both before the swap
# and after it returns: a lease released/expired/swept mid-swap (410) or
# a stale token (409) rejects the mutation. The post-check compensates a
# swap that applied under a revoked lease by unloading the adapter it
# just served. Requests without lease fields keep the legacy open path.
def _check_adapter_lease(body: dict) -> None:
    lease_id = body.get("lease_id") or ""
    if not lease_id:
        return
    from .memory_lease import MANAGER

    MANAGER.check_fencing(lease_id, int(body.get("fencing_token") or 0))


@_router.post("/api/fine-tune/adapters/{adapter_ref:path}/serve")
async def serve_adapter(
    adapter_ref: str,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    model_id, adapter_name = _split_adapter_ref(adapter_ref)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    _check_adapter_lease(body)
    svc = _get_service()
    try:
        result = await svc.serve_adapter(model_id, adapter_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if body.get("lease_id"):
        try:
            _check_adapter_lease(body)
        except HTTPException:
            # Lease died while the swap was in flight: fail closed by
            # unloading what this call just served, then re-raise.
            logger.warning(
                "adapter lease revoked mid-serve, unloading %s/%s",
                model_id,
                adapter_name,
            )
            try:
                await svc.unload_adapter_engine(model_id, adapter_name)
            except Exception:
                logger.exception(
                    "compensation unload failed for %s/%s", model_id, adapter_name
                )
            raise
    return result


@_router.post("/api/fine-tune/adapters/{adapter_ref:path}/unload")
async def unload_adapter(
    adapter_ref: str,
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    model_id, adapter_name = _split_adapter_ref(adapter_ref)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    _check_adapter_lease(body)
    svc = _get_service()
    registry = getattr(svc, "_adapter_registry", None)
    snapshot = registry.snapshot(adapter_name) if registry is not None else None
    ok = await svc.unload_adapter_engine(model_id, adapter_name)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail=f"Adapter engine not found or not loaded: {model_id}/{adapter_name}",
        )
    if body.get("lease_id"):
        try:
            _check_adapter_lease(body)
        except HTTPException:
            logger.warning(
                "adapter lease revoked mid-unload, restoring %s/%s",
                model_id,
                adapter_name,
            )
            try:
                if registry is not None and snapshot is not None:
                    await registry.remount(_live_adapter_pool(), snapshot)
                else:
                    await svc.serve_adapter(model_id, adapter_name)
            except Exception:
                logger.exception(
                    "compensation remount failed for %s/%s",
                    model_id,
                    adapter_name,
                )
            raise
    return {"status": "unloaded"}


# =============================================================================
# Fine-Tunable Models
# =============================================================================


@_router.get("/api/fine-tune/models")
async def list_finetunable_models(
    is_admin: bool = Depends(require_admin),
):
    pool = _get_engine_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Engine pool not initialized")

    models = []
    # AS-6 (#0907 audit): iterate a point-in-time snapshot under the
    # EnginePool lock instead of reading `_entries` directly, which could
    # raise "dictionary changed size during iteration" when a concurrent
    # load/unload mutates the dict mid-loop.
    for model_id, entry in await pool.iter_entries():
        if entry.model_type in ("llm", "vlm", None):
            models.append(
                {
                    "model_id": model_id,
                    "model_type": entry.model_type,
                    "model_path": getattr(entry, "model_path", ""),
                    "loaded": entry.engine is not None,
                }
            )
    return models


# =============================================================================
# Logprob Scoring Endpoint (#363 Phase 1)
# =============================================================================


@_router.post("/api/fine-tune/logprob")
async def compute_logprob_endpoint(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Score sum log p(completion | prompt) under model_id, optionally with a
    # trained adapter. Loads standalone (separate from inference pool), scores,
    # evicts. Used by external RL trainers to get per-sample logprobs.
    body = await request.json()

    model_id = body.get("model_id", "")
    prompt = body.get("prompt", "")
    completion = body.get("completion", "")
    adapter_name = body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not completion:
        raise HTTPException(status_code=400, detail="completion is required")

    svc = _get_service()
    model_path = svc._resolve_model_path(model_id)
    if model_path is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    adapter_path = None
    if adapter_name:
        from fusion_mlx.training.service import ADAPTER_BASE_DIR

        adapter_path = str(ADAPTER_BASE_DIR / model_id / adapter_name)
        import os

        if not os.path.isdir(adapter_path):
            raise HTTPException(
                status_code=404,
                detail=f"Adapter not found: {model_id}/{adapter_name}",
            )

    from fusion_mlx.training.logprob import score_text

    logger.info("logprob endpoint: model=%s adapter=%s", model_path, adapter_path)
    try:
        result = await asyncio.to_thread(
            score_text, model_path, prompt, completion, adapter_path
        )
    except Exception as e:
        logger.exception("logprob scoring failed")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

    return result.to_dict()


# =============================================================================
# Reward Scoring Endpoint (#431 Phase1->Phase2 closed loop)
# =============================================================================


@_router.post("/api/fine-tune/reward/score")
async def score_reward_endpoint(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Score completions under a trained reward-model adapter (value head).
    # Closes the RLSL loop: Phase 1 RM (#424) -> this endpoint -> Phase 2 GRPO
    # (#363) reward_endpoint callback. Standalone load-and-evict (same pattern
    # as logprob), not routed through the inference pool.
    body = await request.json()

    model_id = body.get("model_id", "")
    adapter_name = body.get("adapter_name", "")
    prompt = body.get("prompt", "")
    completions = body.get("completions", [])

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not adapter_name:
        raise HTTPException(status_code=400, detail="adapter_name is required")
    if not isinstance(completions, list) or not completions:
        raise HTTPException(
            status_code=400, detail="completions (non-empty list) required"
        )

    svc = _get_service()
    model_path = svc._resolve_model_path(model_id)
    if model_path is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    from fusion_mlx.training.service import ADAPTER_BASE_DIR

    adapter_path = str(ADAPTER_BASE_DIR / model_id / adapter_name)
    import os

    if not os.path.isdir(adapter_path):
        raise HTTPException(
            status_code=404,
            detail=f"Adapter not found: {model_id}/{adapter_name}",
        )

    from fusion_mlx.training.reward_score import score_completions

    logger.info(
        "reward/score endpoint: model=%s adapter=%s n_completions=%d",
        model_id,
        adapter_name,
        len(completions),
    )
    try:
        rewards = await asyncio.to_thread(
            score_completions, model_path, adapter_path, prompt, list(completions)
        )
    except ValueError as e:
        logger.warning("reward/score rejected: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("reward/score scoring failed")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

    return {
        "rewards": rewards,
        "model_id": model_id,
        "adapter_name": adapter_name,
    }


# =============================================================================
# Code-Sandbox Reward Endpoint (#743)
# =============================================================================


@_router.post("/api/fine-tune/reward/code")
async def code_reward_endpoint(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Run model-generated ``code`` against dataset ``tests`` inside a macOS
    # ``sandbox-exec`` deny-by-default profile and return the unittest pass
    # rate as the GRPO reward. Keeps the trainer a pure HTTP delegation
    # layer: the untrusted-exec isolation lives HERE (fusion-mlx), not in
    # the trainer process.
    #
    # Gated behind ``FUSION_CODE_SANDBOX=on`` (default OFF) so the
    # untrusted-exec path is opt-in, never on by default — mirrors the
    # trainer-side ``FUSION_CODE_SANDBOX_TRUSTED`` posture.
    body = await request.json()

    code = body.get("code", "")
    tests = body.get("tests", "")
    timeout = body.get("timeout")

    if not isinstance(code, str) or not code.strip():
        raise HTTPException(status_code=400, detail="code (non-empty string) required")
    if not isinstance(tests, str) or not tests.strip():
        raise HTTPException(status_code=400, detail="tests (non-empty string) required")
    if timeout is not None:
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise HTTPException(
                status_code=400, detail="timeout must be a positive number"
            )
        timeout = float(timeout)

    from fusion_mlx.training.code_sandbox import run_code_reward

    logger.info(
        "reward/code endpoint: code_len=%d tests_len=%d timeout=%s",
        len(code),
        len(tests),
        timeout,
    )
    try:
        result = await asyncio.to_thread(
            run_code_reward, code, tests, **({"timeout": timeout} if timeout else {})
        )
    except ValueError as e:
        logger.warning("reward/code rejected: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("reward/code sandbox failed")
        raise HTTPException(status_code=500, detail=f"Code reward failed: {e}")

    # 503 fail-visible when the sandbox is disabled (gate OFF) — distinct
    # from a 200 with reward 0.0, which would read as "code ran, scored 0".
    if result.error and "disabled" in result.error:
        raise HTTPException(status_code=503, detail=result.error)

    return result.to_dict()


# =============================================================================
# GRPO Training Endpoints (#363 Phase 2)
# =============================================================================


@_router.post("/api/fine-tune/grpo/jobs")
async def create_grpo_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Create a GRPO (reinforcement learning) training job. Body:
    # {model_id, prompts: [str], adapter_name?, config?: GRPOConfig}.
    body = await request.json()

    model_id = body.get("model_id", "")
    prompts = body.get("prompts", [])
    adapter_name = body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not prompts or not isinstance(prompts, list):
        raise HTTPException(status_code=400, detail="prompts (non-empty list) required")

    from fusion_mlx.training.grpo import GRPOConfig

    config_body = body.get("config", {})
    try:
        config = GRPOConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a text model (type: {entry.model_type})",
            )

    svc = _get_grpo_service()
    job = svc.create_job(
        model_id=model_id,
        prompts=prompts,
        config=config,
        adapter_name=adapter_name,
    )
    svc.start_processing()
    return job.to_dict()


@_router.get("/api/fine-tune/grpo/jobs")
async def list_grpo_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_grpo_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/grpo/jobs/{job_id}")
async def get_grpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_grpo_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/grpo/jobs/{job_id}/cancel")
async def cancel_grpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_grpo_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/grpo/jobs/{job_id}")
async def delete_grpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_grpo_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


@_router.get("/api/fine-tune/grpo/jobs/{job_id}/stream")
async def stream_grpo_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_grpo_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# RFT (rejection-sampling fine-tuning) Endpoints (#9)
# =============================================================================


@_router.post("/api/fine-tune/rft/jobs")
async def create_rft_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Create an RFT (rejection-sampling fine-tuning) job. Body:
    # {model_id, prompts: [str], adapter_name?, config?: RFTConfig}.
    # RFT samples N completions per prompt, scores via reward, keeps top_k
    # winners, then applies a plain SFT CE loss — no PPO/value-model needed.
    body = await request.json()

    model_id = body.get("model_id", "")
    prompts = body.get("prompts", [])
    adapter_name = body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not prompts or not isinstance(prompts, list):
        raise HTTPException(status_code=400, detail="prompts (non-empty list) required")

    from fusion_mlx.training.rft import RFTConfig

    config_body = body.get("config", {})
    try:
        config = RFTConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a text model (type: {entry.model_type})",
            )

    svc = _get_rft_service()
    job = svc.create_job(
        model_id=model_id,
        prompts=prompts,
        config=config,
        adapter_name=adapter_name,
    )
    svc.start_processing()
    return job.to_dict()


@_router.get("/api/fine-tune/rft/jobs")
async def list_rft_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_rft_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/rft/jobs/{job_id}")
async def get_rft_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_rft_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/rft/jobs/{job_id}/cancel")
async def cancel_rft_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_rft_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/rft/jobs/{job_id}")
async def delete_rft_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_rft_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


@_router.get("/api/fine-tune/rft/jobs/{job_id}/stream")
async def stream_rft_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_rft_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# VLM (vision-language) fine-tune Endpoints (#797)
# =============================================================================


@_router.post("/api/fine-tune/vlm/jobs")
async def create_vlm_fine_tune_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Create a VL (vision-language) fine-tune job. Body:
    # {model_id, dataset, adapter_name?, config?: VLMFineTuneConfig}.
    # dataset = HuggingFace dataset id or local dir (images + jsonl) consumed
    # by mlx_vlm.lora.load_dataset -> VisionDataset. LoRA/SFT over HTTP,
    # mirrors text SFT lifecycle. Blocks fusion-trainer #55.
    body = await request.json()

    model_id = body.get("model_id", "")
    dataset = body.get("dataset", "")
    adapter_name = body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not dataset:
        raise HTTPException(status_code=400, detail="dataset is required")

    from fusion_mlx.training.vlm_service import VLMFineTuneConfig

    config_body = body.get("config", {})
    try:
        config = VLMFineTuneConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a vision-language model "
                f"(type: {entry.model_type})",
            )

    svc = _get_vlm_service()
    job = svc.create_job(
        model_id=model_id,
        dataset=dataset,
        config=config,
        adapter_name=adapter_name,
    )
    svc.start_processing()
    return job.to_dict()


@_router.get("/api/fine-tune/vlm/jobs")
async def list_vlm_fine_tune_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_vlm_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/vlm/jobs/{job_id}")
async def get_vlm_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_vlm_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/vlm/jobs/{job_id}/cancel")
async def cancel_vlm_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_vlm_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/vlm/jobs/{job_id}")
async def delete_vlm_fine_tune_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_vlm_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


@_router.get("/api/fine-tune/vlm/jobs/{job_id}/stream")
async def stream_vlm_fine_tune_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_vlm_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# DPO / ORPO preference-alignment training (#399)
# =============================================================================


def _create_pref_job(request_body: dict):
    # Shared create path for /dpo/jobs and /orpo/jobs. Body:
    # {model_id, preference_pairs: [{prompt, chosen, rejected}], adapter_name?, config?}.
    # config.method is forced to match the endpoint.
    model_id = request_body.get("model_id", "")
    pairs = request_body.get("preference_pairs", [])
    adapter_name = request_body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not pairs or not isinstance(pairs, list):
        raise HTTPException(
            status_code=400, detail="preference_pairs (non-empty list) required"
        )
    for idx, p in enumerate(pairs):
        if not isinstance(p, dict) or not all(
            k in p for k in ("prompt", "chosen", "rejected")
        ):
            raise HTTPException(
                status_code=400,
                detail=f"preference_pairs[{idx}] must have prompt/chosen/rejected",
            )

    from fusion_mlx.training.dpo import DPOConfig

    config_body = dict(request_body.get("config", {}))
    try:
        config = DPOConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a text model (type: {entry.model_type})",
            )

    svc = _get_dpo_service()
    job = svc.create_job(
        model_id=model_id,
        preference_pairs=pairs,
        config=config,
        adapter_name=adapter_name,
    )
    svc.start_processing()
    return job.to_dict()


@_router.post("/api/fine-tune/dpo/jobs")
async def create_dpo_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    body.setdefault("config", {})["method"] = "dpo"
    return _create_pref_job(body)


@_router.post("/api/fine-tune/orpo/jobs")
async def create_orpo_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    body.setdefault("config", {})["method"] = "orpo"
    return _create_pref_job(body)


@_router.get("/api/fine-tune/dpo/jobs")
async def list_dpo_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_dpo_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/dpo/jobs/{job_id}")
async def get_dpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_dpo_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/dpo/jobs/{job_id}/cancel")
async def cancel_dpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_dpo_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/dpo/jobs/{job_id}")
async def delete_dpo_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_dpo_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


@_router.get("/api/fine-tune/dpo/jobs/{job_id}/stream")
async def stream_dpo_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_dpo_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# Reward model training (#424) — /api/fine-tune/reward/jobs
# =============================================================================


def _create_reward_job(request_body: dict):
    # Body: {model_id, preference_pairs: [{prompt, chosen, rejected}],
    #        adapter_name?, config?}.
    model_id = request_body.get("model_id", "")
    pairs = request_body.get("preference_pairs", [])
    adapter_name = request_body.get("adapter_name", "")

    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not pairs or not isinstance(pairs, list):
        raise HTTPException(
            status_code=400, detail="preference_pairs (non-empty list) required"
        )
    for idx, p in enumerate(pairs):
        if not isinstance(p, dict) or not all(
            k in p for k in ("prompt", "chosen", "rejected")
        ):
            raise HTTPException(
                status_code=400,
                detail=f"preference_pairs[{idx}] must have prompt/chosen/rejected",
            )

    from fusion_mlx.training.reward import RewardConfig

    config_body = dict(request_body.get("config", {}))
    try:
        config = RewardConfig(**config_body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    pool = _get_engine_pool()
    if pool is not None:
        entry = pool.get_entry(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        if entry.model_type not in ("llm", "vlm", None):
            raise HTTPException(
                status_code=400,
                detail=f"Model {model_id} is not a text model (type: {entry.model_type})",
            )

    svc = _get_reward_service()
    job = svc.create_job(
        model_id=model_id,
        preference_pairs=pairs,
        config=config,
        adapter_name=adapter_name,
    )
    svc.start_processing()
    return job.to_dict()


@_router.post("/api/fine-tune/reward/jobs")
async def create_reward_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    body = await request.json()
    return _create_reward_job(body)


@_router.get("/api/fine-tune/reward/jobs")
async def list_reward_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_reward_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/reward/jobs/{job_id}")
async def get_reward_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_reward_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/reward/jobs/{job_id}/cancel")
async def cancel_reward_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_reward_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/reward/jobs/{job_id}")
async def delete_reward_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_reward_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


# =============================================================================
# Voice fine-tune endpoints (#1336)
# =============================================================================


@_router.get("/api/fine-tune/voice/backends")
async def list_voice_backends(
    is_admin: bool = Depends(require_admin),
):
    from fusion_mlx.training.voice import SUPPORTED_BACKENDS
    from fusion_mlx.training.voice_service import list_trained_voices

    return {
        "backends": SUPPORTED_BACKENDS,
        "default": "kokoro",
        "voices": list_trained_voices(),
    }


@_router.get("/api/audio/voice-bundles")
async def list_voice_bundle_library(
    is_admin: bool = Depends(require_admin),
):
    from fusion_mlx.audio.voice_bundles import (
        list_voice_bundles,
        voice_bundle_dir,
    )

    return {
        "bundles": list_voice_bundles(),
        "directory": str(voice_bundle_dir()),
    }


@_router.post("/api/audio/voice-bundles")
async def create_voice_bundle_library_entry(
    name: str = Form(...),
    ref_text: str = Form(...),
    file: UploadFile = File(...),
    overwrite: bool = Form(False),
    is_admin: bool = Depends(require_admin),
):
    from fusion_mlx.api.audio_routes import MAX_AUDIO_UPLOAD_BYTES
    from fusion_mlx.audio.voice_bundles import (
        bundle_to_dict,
        write_voice_bundle,
    )

    data = await file.read()
    if len(data) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                "reference clip exceeds the maximum allowed size "
                f"({MAX_AUDIO_UPLOAD_BYTES} bytes)"
            ),
        )
    try:
        bundle = write_voice_bundle(name, data, ref_text, overwrite=overwrite)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return bundle_to_dict(bundle)


@_router.delete("/api/audio/voice-bundles/{name}")
async def delete_voice_bundle_library_entry(
    name: str,
    is_admin: bool = Depends(require_admin),
):
    from fusion_mlx.audio.voice_bundles import delete_voice_bundle

    if not delete_voice_bundle(name):
        raise HTTPException(
            status_code=404,
            detail=(
                f"voice bundle {name!r} not found (fine-tune packs are not "
                "deleted by this endpoint)"
            ),
        )
    return {"status": "deleted", "name": name}


@_router.post("/api/fine-tune/voice/jobs")
async def create_voice_job(
    request: Request,
    is_admin: bool = Depends(require_admin),
):
    # Body: {model_id, dataset_dir, voice_id?, tenant_id?, config?}.
    # dataset_dir holds the paired audio + transcripts (metadata.csv,
    # metadata.jsonl, or <name>.wav + <name>.txt).
    body = await request.json()
    model_id = body.get("model_id", "")
    dataset_dir = body.get("dataset_dir", "")
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id is required")
    if not dataset_dir:
        raise HTTPException(status_code=400, detail="dataset_dir is required")
    if "kokoro" not in model_id.lower():
        raise HTTPException(
            status_code=400,
            detail=(
                f"voice fine-tune backend unavailable for {model_id!r}: only the "
                "kokoro family ships a trainable voice package; see "
                "/admin/api/fine-tune/voice/backends"
            ),
        )

    from fusion_mlx.training.voice import VoiceTrainConfig, load_dataset

    try:
        config = VoiceTrainConfig(**body.get("config", {}))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config: {exc}")

    try:
        samples = load_dataset(dataset_dir, config.max_samples)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    svc = _get_voice_service()
    try:
        job = svc.create_job(
            model_id=model_id,
            dataset_dir=dataset_dir,
            voice_id=body.get("voice_id", ""),
            config=config,
            tenant_id=body.get("tenant_id", "default"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    svc.start_processing()
    payload = job.to_dict()
    payload["dataset_seconds"] = round(sum(s.duration for s in samples), 2)
    payload["dataset_samples"] = len(samples)
    return payload


@_router.get("/api/fine-tune/voice/jobs")
async def list_voice_jobs(
    is_admin: bool = Depends(require_admin),
):
    svc = _get_voice_service()
    return [job.to_dict() for job in svc.list_jobs()]


@_router.get("/api/fine-tune/voice/jobs/{job_id}")
async def get_voice_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_voice_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_dict()


@_router.post("/api/fine-tune/voice/jobs/{job_id}/cancel")
async def cancel_voice_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_voice_service()
    if not svc.cancel_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or not cancellable: {job_id}"
        )
    job = svc.get_job(job_id)
    return job.to_dict() if job else {"status": "cancelled"}


@_router.delete("/api/fine-tune/voice/jobs/{job_id}")
async def delete_voice_job(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_voice_service()
    if not svc.delete_job(job_id):
        raise HTTPException(
            status_code=404, detail=f"Job not found or currently running: {job_id}"
        )
    return {"status": "deleted"}


@_router.get("/api/fine-tune/voice/jobs/{job_id}/stream")
async def stream_voice_progress(
    job_id: str,
    is_admin: bool = Depends(require_admin),
):
    svc = _get_voice_service()
    job = svc.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    async def event_generator():
        seen = 0
        try:
            while True:
                async with job.cond:
                    while seen >= len(job.events) and not job.terminal:
                        try:
                            await asyncio.wait_for(job.cond.wait(), timeout=60.0)
                        except TimeoutError:
                            break
                    new = list(job.events[seen:])
                    seen = len(job.events)
                    done = job.terminal

                for ev in new:
                    yield f"data: {json.dumps(ev)}\n\n"
                if not new and not done:
                    yield ": keepalive\n\n"
                if done:
                    break
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


router = _router
