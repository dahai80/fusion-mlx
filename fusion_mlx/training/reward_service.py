# SPDX-License-Identifier: Apache-2.0
"""Reward model training service (#424).

Importers/callers:
  - fusion_mlx.admin.fine_tune_route imports RewardService + RewardJob for routes
  - fusion_mlx.server instantiates + wires via set_reward_context

Affected API: new /admin/api/fine-tune/reward/jobs endpoints
  (POST create, GET list/{id}, POST cancel, DELETE)

Data schemas:
  RewardJob     — job record (job_id, model_id, preference_pairs, config, events[], cond)
  RewardService — singleton service (queue, CRUD, _execute_reward, SSE progress)

User verbatim instruction: "对上游依赖给上游提issue和pr"
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mlx.core as mx

from fusion_mlx.training.reward import RewardConfig, RewardTrainer
from fusion_mlx.training.service import (
    ADAPTER_BASE_DIR,
    JobStatus,
    format_job_error,
    lora_scale,
)

logger = logging.getLogger(__name__)


@dataclass
class RewardJob:
    job_id: str
    model_id: str
    preference_pairs: list = field(default_factory=list)
    config: RewardConfig = field(default_factory=RewardConfig)
    adapter_name: str = ""
    adapter_path: str = ""
    status: JobStatus = JobStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    events: list = field(default_factory=list)
    progress: dict = field(default_factory=dict)
    terminal: bool = False
    cond: asyncio.Condition = field(default_factory=asyncio.Condition, repr=False)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "preference_pairs": self.preference_pairs,
            "config": asdict(self.config),
            "adapter_name": self.adapter_name,
            "adapter_path": self.adapter_path,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "progress": self.progress,
        }


class RewardService:
    # Singleton managing reward-model job queue + execution. One concurrent job
    # (Apple Silicon memory constraint — training evicts inference model).

    def __init__(self):
        self._jobs: dict[str, RewardJob] = {}
        self._queue: list[str] = []
        self._current_job_id: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._engine_pool = None
        self._running = False
        self._pending_tasks: set = set()
        self._load_jobs()

    def set_engine_pool(self, pool):
        self._engine_pool = pool

    def set_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    async def shutdown(self):
        # ENG-02 (#0909 audit): cancel pending tasks on server shutdown.
        cancelled = 0
        for task in list(self._pending_tasks):
            if not task.done():
                task.cancel()
                cancelled += 1
        if self._pending_tasks:
            await asyncio.gather(*self._pending_tasks, return_exceptions=True)
        self._pending_tasks.clear()
        self._running = False
        if cancelled:
            logger.info(
                "RewardService shutdown: cancelled %d pending task(s)", cancelled
            )

    def _resolve_model_path(self, model_id: str) -> str | None:
        if self._engine_pool is None:
            return model_id
        entry = self._engine_pool.get_entry(model_id)
        if entry is not None and hasattr(entry, "model_path"):
            return entry.model_path
        candidate = Path(os.path.expanduser("~/.fusion-mlx/models")) / model_id
        if candidate.exists():
            return str(candidate)
        return model_id

    # =========================================================================
    # Job CRUD
    # =========================================================================

    def create_job(
        self,
        model_id: str,
        preference_pairs: list,
        config: RewardConfig | None = None,
        adapter_name: str = "",
    ) -> RewardJob:
        cfg = config or RewardConfig()
        adapter_name = adapter_name or f"reward-{uuid.uuid4().hex[:6]}"
        adapter_path = str(ADAPTER_BASE_DIR / model_id / adapter_name)

        job = RewardJob(
            job_id=uuid.uuid4().hex[:12],
            model_id=model_id,
            preference_pairs=list(preference_pairs),
            config=cfg,
            adapter_name=adapter_name,
            adapter_path=adapter_path,
        )
        self._jobs[job.job_id] = job
        self._queue.append(job.job_id)
        self._persist_jobs()
        logger.info(
            "REWARD job created: %s model=%s adapter=%s queued=%d",
            job.job_id,
            model_id,
            adapter_name,
            len(self._queue),
        )
        return job

    def get_job(self, job_id: str) -> RewardJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[RewardJob]:
        return list(self._jobs.values())

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.status == JobStatus.QUEUED:
            job.status = JobStatus.CANCELLED
            job.terminal = True
            if job_id in self._queue:
                self._queue.remove(job_id)
            self._notify_job(job)
            self._persist_jobs()
            return True
        if job.status == JobStatus.RUNNING:
            job.status = JobStatus.CANCELLED
            job.terminal = True
            job.finished_at = time.time()
            self._current_job_id = None
            self._notify_job(job)
            self._persist_jobs()
            self._process_queue()
            return True
        return False

    def delete_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.status == JobStatus.RUNNING:
            return False
        self._jobs.pop(job_id, None)
        if job_id in self._queue:
            self._queue.remove(job_id)
        self._persist_jobs()
        return True

    # =========================================================================
    # Queue processing
    # =========================================================================

    def start_processing(self):
        self._running = True
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = asyncio.new_event_loop()
        self._process_queue()
        logger.info("Reward service processing queue (jobs=%d)", len(self._queue))

    def _process_queue(self):
        if not self._running:
            return
        if self._current_job_id is not None:
            return
        if not self._queue:
            return
        job_id = self._queue.pop(0)
        job = self._jobs.get(job_id)
        if job is None or job.status == JobStatus.CANCELLED:
            self._process_queue()
            return

        # #1187: unified heavy-admission gate before the job claims the
        # execution slot. Deferred while paused (recheck scheduled); FAILED
        # when the safety line is exceeded — a clear error instead of
        # saturating the GPU for hours (#1184/#1186).
        from ..admission import (
            ADMISSION_RECHECK_SECONDS,
            get_heavy_admission_gate,
            schedule_recheck,
        )

        _gate = get_heavy_admission_gate()
        # #1473: real per-job budget from the model on disk instead of the
        # blind 60%-of-RAM default; fail-closed preflight against the
        # memory ceiling before any weights load. Reward training has no
        # reference model (Bradley-Terry).
        from .mem_preflight import resolve_training_budget_bytes

        _budget, _preflight_reason = resolve_training_budget_bytes(
            job_id=job_id,
            memory_limit_gb=getattr(job.config, "memory_limit_gb", 0.0),
            model_path=self._resolve_model_path(job.model_id),
            needs_reference=False,
        )
        if _preflight_reason is not None:
            job.status = JobStatus.FAILED
            job.error = _preflight_reason
            job.terminal = True
            job.finished_at = time.time()
            self._persist_jobs()
            self._notify_job(job)
            logger.warning(
                "Reward job %s rejected by training memory preflight (#1473)", job_id
            )
            self._process_queue()
            return
        _decision = _gate.admit_training(_budget)
        if not _decision.admitted:
            if _decision.deferred:
                self._queue.insert(0, job_id)
                schedule_recheck(self)
                logger.info(
                    "Reward job %s deferred by admission gate; recheck in %.0fs",
                    job_id,
                    ADMISSION_RECHECK_SECONDS,
                )
                return
            job.status = JobStatus.FAILED
            job.error = _decision.reason
            job.terminal = True
            job.finished_at = time.time()
            self._persist_jobs()
            self._notify_job(job)
            logger.warning("Reward job %s rejected by admission gate", job_id)
            self._process_queue()
            return

        self._current_job_id = job_id
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        self._persist_jobs()
        self._notify_job(job)

        if self._loop is None:
            logger.error("No event loop for reward execution")
            job.status = JobStatus.FAILED
            job.error = "No event loop available"
            job.terminal = True
            self._current_job_id = None
            return

        _t = asyncio.ensure_future(self._run_job(job), loop=self._loop)
        self._pending_tasks.add(_t)
        _t.add_done_callback(self._pending_tasks.discard)

    async def _run_job(self, job: RewardJob):
        try:
            await asyncio.to_thread(self._execute_reward, job)
        except Exception as exc:
            logger.exception("Reward job %s failed: %s", job.job_id, exc)
            job.status = JobStatus.FAILED
            job.error = format_job_error(exc)
            job.terminal = True
            job.finished_at = time.time()
            self._persist_jobs()
            self._notify_job(job)
        finally:
            self._current_job_id = None
            self._process_queue()

    def _execute_reward(self, job: RewardJob):
        # Run reward-model training in a background thread (blocking). Load
        # model, apply LoRA, run preference-pair loop, save adapter, cleanup.
        import mlx_lm.utils as mlx_utils
        from mlx_lm.tuner.utils import linear_to_lora_layers

        from .abort import deregister_job, register_job

        register_job(job.job_id, "reward")
        try:
            self._run_reward_inner(job, mlx_utils, linear_to_lora_layers)
        finally:
            deregister_job(job.job_id)

    def _run_reward_inner(self, job: RewardJob, mlx_utils, linear_to_lora_layers):
        model_path = self._resolve_model_path(job.model_id)
        if model_path is None:
            raise ValueError(f"Cannot resolve model path for {job.model_id}")
        cfg = job.config
        logger.info("REWARD execute: model=%s job=%s", model_path, job.job_id)

        model, tokenizer = mlx_utils.load(model_path)

        mx.random.seed(cfg.seed)
        model.freeze()
        lora_params = {
            "rank": cfg.lora_rank,
            "dropout": cfg.lora_dropout,
            "scale": lora_scale(cfg.lora_alpha, cfg.lora_rank),
        }
        linear_to_lora_layers(model, cfg.lora_layers, lora_params, use_dora=False)
        # #1463: route hybrid linear-attn (qwen3_5/qwen3_next) forwards
        # through the differentiable ops path — see dpo_service note.
        model.train()

        trainer = RewardTrainer(model, tokenizer, model_path, cfg)

        pairs = job.preference_pairs
        batch_size = max(cfg.batch_size, 1)
        n_pairs = len(pairs)
        if n_pairs == 0:
            raise ValueError("reward job has no preference_pairs")

        from .abort import check_abort

        for it in range(cfg.iters):
            # #1480 item 2b: cooperative abort between steps (#1480).
            check_abort(job.job_id)
            start = (it * batch_size) % n_pairs
            batch = [pairs[(start + i) % n_pairs] for i in range(batch_size)]
            result = trainer.train_step(batch)
            self._push_event(
                job,
                {
                    "type": "reward_step",
                    "iter": it,
                    "total_iters": cfg.iters,
                    "loss": result.loss,
                    "reward_margin": result.reward_margin,
                    "acc_chosen": result.acc_chosen,
                    "n_pairs": len(batch),
                },
            )
            job.progress = {
                "iter": it + 1,
                "total_iters": cfg.iters,
                "loss": result.loss,
                "reward_margin": result.reward_margin,
                "acc_chosen": result.acc_chosen,
            }

        Path(job.adapter_path).mkdir(parents=True, exist_ok=True)
        trainer.save_adapter(str(Path(job.adapter_path) / "adapters.safetensors"))

        adapter_cfg = {
            "adapter_path": job.adapter_path,
            "num_layers": cfg.lora_layers,
            "lora_parameters": {
                "rank": cfg.lora_rank,
                "scale": lora_scale(cfg.lora_alpha, cfg.lora_rank),
                "dropout": cfg.lora_dropout,
            },
            "fine_tune_type": "lora",
            "reward_model": True,
        }
        with open(Path(job.adapter_path) / "adapter_config.json", "w") as f:
            json.dump(adapter_cfg, f, indent=2)

        del model
        del tokenizer
        gc.collect()
        mx.clear_cache()

        job.status = JobStatus.COMPLETED
        job.terminal = True
        job.finished_at = time.time()
        self._persist_jobs()
        self._push_event(job, {"type": "done", "adapter_path": job.adapter_path})
        logger.info(
            "REWARD job %s completed: adapter=%s",
            job.job_id,
            job.adapter_path,
        )

    def _push_event(self, job: RewardJob, event: dict):
        job.events.append(event)

        async def _notify():
            async with job.cond:
                job.cond.notify_all()

        try:
            if self._loop and self._loop.is_running():
                self._loop.call_soon_threadsafe(
                    lambda: asyncio.ensure_future(_notify())
                )
        except RuntimeError:
            pass

    def _notify_job(self, job: RewardJob):
        async def _do():
            async with job.cond:
                job.cond.notify_all()

        if self._loop and self._loop.is_running():
            asyncio.ensure_future(_do(), loop=self._loop)

    # =========================================================================
    # Persistence
    # =========================================================================

    @property
    def _jobs_file(self) -> Path:
        return ADAPTER_BASE_DIR / "reward_jobs.json"

    def _persist_jobs(self):
        ADAPTER_BASE_DIR.mkdir(parents=True, exist_ok=True)
        data = [job.to_dict() for job in self._jobs.values()]
        try:
            with open(self._jobs_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to persist reward jobs: %s", exc)

    def _load_jobs(self):
        if not self._jobs_file.exists():
            return
        try:
            with open(self._jobs_file) as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Failed to load reward jobs: %s", exc)
            return
        for item in data:
            try:
                cfg = RewardConfig(**item.get("config", {}))
                status = JobStatus(item.get("status", "queued"))
                if status in (JobStatus.RUNNING, JobStatus.QUEUED):
                    status = JobStatus.CANCELLED
                job = RewardJob(
                    job_id=item.get("job_id", uuid.uuid4().hex[:12]),
                    model_id=item.get("model_id", ""),
                    preference_pairs=item.get("preference_pairs", []),
                    config=cfg,
                    adapter_name=item.get("adapter_name", ""),
                    adapter_path=item.get("adapter_path", ""),
                    status=status,
                    created_at=item.get("created_at", 0.0),
                    started_at=item.get("started_at", 0.0),
                    finished_at=item.get("finished_at", 0.0),
                    error=item.get("error", ""),
                    progress=item.get("progress", {}),
                )
                job.terminal = status in (
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                )
                self._jobs[job.job_id] = job
            except Exception as exc:
                logger.warning("Skipping malformed reward job: %s", exc)
