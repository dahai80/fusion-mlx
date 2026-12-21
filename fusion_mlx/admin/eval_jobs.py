# SPDX-License-Identifier: Apache-2.0

import logging
import time
import uuid
from pathlib import Path

from .job_lease import ServerJobService

logger = logging.getLogger(__name__)

_service = None


async def run_ppl_worker(job, lease):
    import asyncio

    from ..eval_ppl import compute_ppl, load_dataset_text

    text, dataset_label = load_dataset_text(job.get("dataset_path"))
    started = time.monotonic()
    loop = asyncio.get_running_loop()

    def execute():
        from mlx_lm import load as mlx_lm_load

        model = None
        try:
            logger.info(
                "ppl-eval: loading model=%s job=%s", job["model"], job["job_id"]
            )
            model, tokenizer = mlx_lm_load(job["model"])

            def progress(step):
                future = asyncio.run_coroutine_threadsafe(lease.heartbeat(step), loop)
                future.result()

            result = compute_ppl(
                model,
                tokenizer,
                text,
                window=job["window"],
                max_windows=job.get("max_windows"),
                progress_callback=progress,
            )
            return result
        finally:
            if model is not None:
                del model
                try:
                    import mlx.core as mx

                    mx.clear_cache()
                except Exception:
                    logger.debug("ppl-eval cache cleanup failed", exc_info=True)

    worker_future = loop.run_in_executor(lease.service.worker_executor(), execute)
    try:
        result = await asyncio.shield(worker_future)
    except asyncio.CancelledError:
        logger.info("ppl-eval: waiting for current MLX window to finish")
        try:
            await asyncio.shield(worker_future)
        except (Exception, asyncio.CancelledError):
            logger.debug(
                "ppl-eval stopped after cooperative cancellation", exc_info=True
            )
        raise
    if asyncio.current_task().cancelling() or job.get("status") in (
        "cancelling",
        "cancelled",
    ):
        raise asyncio.CancelledError()
    return {
        "model": job["model"],
        "dataset": dataset_label,
        "duration_s": round(time.monotonic() - started, 3),
        **result,
    }


def get_eval_job_service():
    global _service
    if _service is None:
        _service = EvalJobService(
            store_path=Path.home() / ".fusion-mlx" / "jobs" / "eval-jobs.json",
            worker=run_ppl_worker,
        )
    return _service


def set_eval_job_service(service):
    global _service
    _service = service


class EvalJobService(ServerJobService):
    async def create_eval_job(self, spec):
        spec = dict(spec)
        spec["job_id"] = f"ppl-eval-{uuid.uuid4().hex[:16]}"
        await self.create(spec)
        return spec["job_id"]


async def create_eval_job(spec):
    return await get_eval_job_service().create_eval_job(spec)


async def get_eval_job(job_id):
    return get_eval_job_service().snapshot(job_id)


async def cancel_eval_job(job_id):
    return await get_eval_job_service().cancel(job_id)


async def shutdown_eval_jobs():
    global _service
    service = _service
    if service is not None:
        await service.shutdown()
    _service = None
