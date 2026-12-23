# SPDX-License-Identifier: Apache-2.0
"""GRPO (reinforcement learning) training service (#363 Phase 2).

Importers/callers:
  - fusion_mlx.admin.fine_tune_route imports GRPOService + GRPOJob for routes
  - fusion_mlx.server instantiates + wires via set_grpo_context

Affected API: new /admin/api/fine-tune/grpo/* endpoints (POST create, GET
list/stream, POST cancel)

Data schemas:
  GRPOJob   — job record (job_id, model_id, prompts, config, status, events[], cond)
  GRPOService — singleton service (queue, CRUD, _execute_grpo, SSE progress)

User verbatim instruction: "继续修复 #363"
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

from fusion_mlx.training.grpo import GRPOConfig, GRPOTrainer
from fusion_mlx.training.service import (
    ADAPTER_BASE_DIR,
    JobStatus,
    format_job_error,
    lora_scale,
)

logger = logging.getLogger(__name__)


@dataclass
class GRPOJob:
    job_id: str
    model_id: str
    prompts: list = field(default_factory=list)
    config: GRPOConfig = field(default_factory=GRPOConfig)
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
            "prompts": self.prompts,
            "config": asdict(self.config),
            "adapter_name": self.adapter_name,
            "adapter_path": self.adapter_path,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "progress": self.progress,
            # trainer#151 contract: the trainer's _JobEventCursor reads the
            # polled `events` array to stream grpo_step rewards into its
            # reward_trajectory. Omitting it here made the trajectory
            # permanently empty (the engine recorded grpo_step events but
            # never returned them over the polling API).
            "events": list(self.events),
        }


class GRPOService:
    # Singleton managing GRPO job queue + execution. One concurrent job
    # (Apple Silicon memory constraint — training evicts inference model).

    def __init__(self):
        self._jobs: dict[str, GRPOJob] = {}
        self._queue: list[str] = []
        self._current_job_id: str | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._engine_pool = None
        self._running = False
        self._pending_tasks: set = set()
        self._load_jobs()

    def set_engine_pool(self, pool):
        self._engine_pool = pool

    @staticmethod
    def _load_policy_weights(model, resume_dir, cfg):
        # #1564: load resumed policy weights into the freshly built LoRA
        # tree. Resolves the dir via dpo_service.resolve_resume_file (final
        # adapters.safetensors or newest numbered checkpoint) and rejects a
        # rank/layers mismatch loudly — strict=False would otherwise load
        # nothing and train from fresh LoRA silently (issue #1461 pattern).
        from .dpo_service import resolve_resume_file

        resume_file = resolve_resume_file(Path(resume_dir))
        if resume_file is None:
            raise ValueError(
                f"init_adapter_path has no adapters.safetensors or numbered "
                f"checkpoint: {resume_dir} (issue #1564)"
            )
        config_file = Path(resume_dir) / "adapter_config.json"
        if config_file.exists():
            try:
                saved = json.loads(config_file.read_text())
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"init_adapter_path adapter_config.json unreadable: "
                    f"{config_file} ({exc}) (issue #1564)"
                ) from exc
            saved_rank = (saved.get("lora_parameters") or {}).get("rank")
            if saved_rank is not None and int(saved_rank) != int(cfg.lora_rank):
                raise ValueError(
                    f"init_adapter_path adapter rank {saved_rank} != "
                    f"cfg.lora_rank {cfg.lora_rank} ({resume_dir}) — a "
                    f"mismatch silently trains from fresh LoRA (issue #1564)"
                )
            saved_layers = saved.get("num_layers")
            if saved_layers is not None and int(saved_layers) != int(cfg.lora_layers):
                raise ValueError(
                    f"init_adapter_path adapter num_layers {saved_layers} != "
                    f"cfg.lora_layers {cfg.lora_layers} ({resume_dir}) "
                    f"(issue #1564)"
                )
        model.load_weights(str(resume_file), strict=False)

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
            logger.info("GRPOService shutdown: cancelled %d pending task(s)", cancelled)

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
        prompts: list,
        config: GRPOConfig | None = None,
        adapter_name: str = "",
    ) -> GRPOJob:
        cfg = config or GRPOConfig()
        adapter_name = adapter_name or f"grpo-{uuid.uuid4().hex[:6]}"
        adapter_path = str(ADAPTER_BASE_DIR / model_id / adapter_name)

        job = GRPOJob(
            job_id=uuid.uuid4().hex[:12],
            model_id=model_id,
            prompts=list(prompts),
            config=cfg,
            adapter_name=adapter_name,
            adapter_path=adapter_path,
        )
        self._jobs[job.job_id] = job
        self._queue.append(job.job_id)
        self._persist_jobs()
        logger.info(
            "GRPO job created: %s model=%s adapter=%s queued=%d",
            job.job_id,
            model_id,
            adapter_name,
            len(self._queue),
        )
        return job

    def get_job(self, job_id: str) -> GRPOJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[GRPOJob]:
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

    def interrupt_active_jobs(self) -> int:
        # #1949: pre-exit mark for the enforcer fatal hook — persist RUNNING
        # jobs as cancelled WITHOUT pulling the next job off the queue
        # (cancel_job would start it; the process is about to exit).
        marked = 0
        for job in self._jobs.values():
            if job.status == JobStatus.RUNNING:
                job.status = JobStatus.CANCELLED
                job.terminal = True
                job.finished_at = time.time()
                marked += 1
        if marked:
            self._current_job_id = None
            self._persist_jobs()
        return marked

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
        logger.info("GRPO service processing queue (jobs=%d)", len(self._queue))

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
        # memory ceiling before any weights load. GRPO scores reference
        # logprobs (load-and-evict) so the reference counts toward peak.
        from .mem_preflight import resolve_training_budget_bytes

        _budget, _preflight_reason = resolve_training_budget_bytes(
            job_id=job_id,
            memory_limit_gb=getattr(job.config, "memory_limit_gb", 0.0),
            model_path=self._resolve_model_path(job.model_id),
            needs_reference=True,
        )
        if _preflight_reason is not None:
            job.status = JobStatus.FAILED
            job.error = _preflight_reason
            job.terminal = True
            job.finished_at = time.time()
            self._persist_jobs()
            self._notify_job(job)
            logger.warning(
                "GRPO job %s rejected by training memory preflight (#1473)", job_id
            )
            self._process_queue()
            return
        _decision = _gate.admit_training(_budget)
        if not _decision.admitted:
            if _decision.deferred:
                self._queue.insert(0, job_id)
                schedule_recheck(self)
                logger.info(
                    "GRPO job %s deferred by admission gate; recheck in %.0fs",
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
            logger.warning("GRPO job %s rejected by admission gate", job_id)
            self._process_queue()
            return

        self._current_job_id = job_id
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        self._persist_jobs()
        self._notify_job(job)

        if self._loop is None:
            logger.error("No event loop for GRPO execution")
            job.status = JobStatus.FAILED
            job.error = "No event loop available"
            job.terminal = True
            self._current_job_id = None
            return

        _t = asyncio.ensure_future(self._run_job(job), loop=self._loop)
        self._pending_tasks.add(_t)
        _t.add_done_callback(self._pending_tasks.discard)

    async def _run_job(self, job: GRPOJob):
        try:
            await asyncio.to_thread(self._execute_grpo, job)
        except Exception as exc:
            logger.exception("GRPO job %s failed: %s", job.job_id, exc)
            job.status = JobStatus.FAILED
            job.error = format_job_error(exc)
            job.terminal = True
            job.finished_at = time.time()
            self._persist_jobs()
            self._notify_job(job)
        finally:
            self._current_job_id = None
            self._process_queue()

    def _execute_grpo(self, job: GRPOJob):
        # Run GRPO training in a background thread (blocking). Load model,
        # apply LoRA, run train loop, save adapter, cleanup.
        # This runs under asyncio.to_thread, so MLX's module-level
        # generation_stream (mlx_lm.generate, captured at import time on the
        # main thread) is not bound on this worker thread. generate_step does
        # `with mx.stream(generation_stream)` explicitly, so merely setting the
        # default stream (the old #430 / PR#432 fix) is NOT enough -- the stale
        # main-thread stream still raises "There is no Stream(gpu, N) in
        # current thread." (#751, regression of #430). Rebind the module global
        # to a fresh worker-thread-local stream so generate_step resolves it
        # here, and also set it as the active default stream.
        import importlib

        import mlx.core as mx

        # NOTE: `import mlx_lm.generate as x` does NOT bind the submodule --
        # mlx_lm/__init__ re-exports a `generate` FUNCTION that shadows the
        # submodule name, so `x` is the function (no .generation_stream attr).
        # Resolve the real module object via importlib so we can rebind its
        # module-level generation_stream.
        _mlx_gen = importlib.import_module("mlx_lm.generate")

        logger.info(
            "GRPO execute(worker): rebinding generation_stream job=%s", job.job_id
        )
        worker_stream = mx.new_thread_local_stream(mx.default_device())
        saved_gen_stream = getattr(_mlx_gen, "generation_stream", None)
        _mlx_gen.generation_stream = worker_stream
        from .abort import deregister_job, register_job

        register_job(job.job_id, "grpo")
        try:
            with mx.stream(worker_stream):
                self._run_grpo(job)
        finally:
            _mlx_gen.generation_stream = saved_gen_stream
            deregister_job(job.job_id)

    def _run_grpo(self, job: GRPOJob):
        import mlx_lm.utils as mlx_utils
        from mlx_lm.tuner.utils import linear_to_lora_layers

        model_path = self._resolve_model_path(job.model_id)
        if model_path is None:
            raise ValueError(f"Cannot resolve model path for {job.model_id}")
        logger.info("GRPO execute: model=%s job=%s", model_path, job.job_id)

        model, tokenizer = mlx_utils.load(model_path)
        cfg = job.config

        mx.random.seed(cfg.seed)
        model.freeze()
        lora_params = {
            "rank": cfg.lora_rank,
            "dropout": cfg.lora_dropout,
            "scale": lora_scale(cfg.lora_alpha, cfg.lora_rank),
        }
        linear_to_lora_layers(model, cfg.lora_layers, lora_params, use_dora=False)
        # #1564: policy resume — load a staged adapter's weights into the
        # freshly built LoRA tree (strict=False; rank/layers mismatch leaves
        # weights unloaded silently, so validate against adapter_config.json
        # first, same convention as dpo_service._chain_adapter_weights).
        if cfg.init_adapter_path:
            self._load_policy_weights(model, Path(cfg.init_adapter_path), cfg)
            logger.info(
                "GRPO job %s: resumed policy weights from %s (#1564)",
                job.job_id,
                cfg.init_adapter_path,
            )
        # #1463: route hybrid linear-attn (qwen3_5/qwen3_next) forwards
        # through the differentiable ops path — see dpo_service note.
        model.train()

        trainer = GRPOTrainer(model, tokenizer, model_path, cfg, job_id=job.job_id)

        prompts = job.prompts
        batch_size = max(cfg.batch_size, 1)
        n_prompts = len(prompts)
        if n_prompts == 0:
            raise ValueError("GRPO job has no prompts")

        from .abort import check_abort

        for it in range(cfg.iters):
            # #1480 item 2b: cooperative abort between steps (#1480).
            check_abort(job.job_id)
            start = (it * batch_size) % n_prompts
            batch = [prompts[(start + i) % n_prompts] for i in range(batch_size)]
            result = trainer.train_step(batch)
            self._push_event(
                job,
                {
                    "type": "grpo_step",
                    "iter": it,
                    "total_iters": cfg.iters,
                    "loss": result.loss,
                    "mean_reward": result.mean_reward,
                    "mean_ratio": result.mean_ratio,
                    "n_samples": result.n_samples,
                },
            )
            job.progress = {
                "iter": it + 1,
                "total_iters": cfg.iters,
                "loss": result.loss,
                "mean_reward": result.mean_reward,
            }
            # #1564: numbered policy checkpoint — same convention as DPO
            # (1-based step count, NNNNNNN_adapters.safetensors under the
            # adapter dir) so an interrupted RL run has a resume point.
            if cfg.save_every and (it + 1) % cfg.save_every == 0:
                _ckpt = Path(job.adapter_path) / f"{it + 1:07d}_adapters.safetensors"
                _ckpt.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_adapter(str(_ckpt))
                logger.info("GRPO job %s checkpoint saved: %s", job.job_id, _ckpt)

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
        logger.info("GRPO job %s completed: adapter=%s", job.job_id, job.adapter_path)

    def _push_event(self, job: GRPOJob, event: dict):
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

    def _notify_job(self, job: GRPOJob):
        async def _do():
            async with job.cond:
                job.cond.notify_all()

        if self._loop and self._loop.is_running():
            asyncio.ensure_future(_do(), loop=self._loop)

        # P1-5 (catch-up G6): training.status event. Best-effort — the
        # notifier only logs failures, never raises into the trainer.
        try:
            from ..notifications import get_notifier

            get_notifier().emit(
                "training.status",
                {
                    "job_id": getattr(job, "job_id", None),
                    "status": getattr(job, "status", None),
                    "step": getattr(job, "current_step", None),
                    "loss": getattr(job, "last_loss", None),
                },
            )
        except Exception:
            logger.debug("training.status event emit failed", exc_info=True)

    # =========================================================================
    # Persistence
    # =========================================================================

    @property
    def _jobs_file(self) -> Path:
        return ADAPTER_BASE_DIR / "grpo_jobs.json"

    def _persist_jobs(self):
        ADAPTER_BASE_DIR.mkdir(parents=True, exist_ok=True)
        data = [job.to_dict() for job in self._jobs.values()]
        try:
            with open(self._jobs_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to persist GRPO jobs: %s", exc)

    def _load_jobs(self):
        if not self._jobs_file.exists():
            return
        try:
            with open(self._jobs_file) as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Failed to load GRPO jobs: %s", exc)
            return
        for item in data:
            try:
                cfg = GRPOConfig(**item.get("config", {}))
                status = JobStatus(item.get("status", "queued"))
                if status in (JobStatus.RUNNING, JobStatus.QUEUED):
                    status = JobStatus.CANCELLED
                job = GRPOJob(
                    job_id=item.get("job_id", uuid.uuid4().hex[:12]),
                    model_id=item.get("model_id", ""),
                    prompts=item.get("prompts", []),
                    config=cfg,
                    adapter_name=item.get("adapter_name", ""),
                    adapter_path=item.get("adapter_path", ""),
                    status=status,
                    created_at=item.get("created_at", 0.0),
                    started_at=item.get("started_at", 0.0),
                    finished_at=item.get("finished_at", 0.0),
                    error=item.get("error", ""),
                    progress=item.get("progress", {}),
                    # #1833: events were persisted (via to_dict) but never
                    # restored, so a restart silently dropped the grpo_step
                    # history and polling after a restart returned an empty
                    # events array — the trainer's reward ingestion lost
                    # everything before the restart.
                    events=item.get("events", []),
                )
                job.terminal = status in (
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                )
                self._jobs[job.job_id] = job
            except Exception as exc:
                logger.warning("Skipping malformed GRPO job: %s", exc)
