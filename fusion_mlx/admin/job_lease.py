# SPDX-License-Identifier: Apache-2.0

import asyncio
import concurrent.futures
import json
import logging
import os
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import HTTPException

from .memory_lease import MANAGER, LeaseDenied

logger = logging.getLogger(__name__)


class JobCancelled(asyncio.CancelledError):
    pass


class ServerJobLease:
    def __init__(self, service, record, acquire):
        self.service = service
        self.record = record
        self._acquire = acquire
        self.lease_id = ""
        self.fencing_token = 0
        self._last_heartbeat = self.service.clock()

    def __getitem__(self, key):
        if key == "fencing_token":
            return self.fencing_token
        if key == "lease_id":
            return self.lease_id
        raise KeyError(key)

    async def heartbeat(self, step: int) -> dict:
        if self.record["status"] in ("cancelling", "cancelled"):
            raise JobCancelled()
        if self.service.clock() >= self.record["lease_deadline"]:
            self.record["status"] = "failed"
            self.record["error"] = "Memory lease expired during execution"
            self.record["error_code"] = "lease_expired"
            raise JobCancelled()
        response = await self.service.heartbeat_fn(self.lease_id, step)
        self._update_lease(step, response)
        directive = response["directive"]
        self.service.persist()
        if directive == "PREEMPT":
            self.record["status"] = "failed"
            self.record["error"] = "Memory lease preempted the job"
            self.record["error_code"] = "lease_preempted"
            raise JobCancelled()
        if directive == "THROTTLE":
            await asyncio.sleep((response.get("throttle_ms") or 100) / 1000.0)
        while directive == "SOFT_PAUSE":
            await asyncio.sleep(self.service.pause_poll_s)
            if self.record["status"] in ("cancelling", "cancelled"):
                raise JobCancelled()
            response = await self.service.heartbeat_fn(self.lease_id, step)
            self._update_lease(step, response)
            self.service.persist()
            directive = response["directive"]
            if directive == "PREEMPT":
                self.record["status"] = "failed"
                self.record["error"] = "Memory lease preempted the job"
                self.record["error_code"] = "lease_preempted"
                raise JobCancelled()
            if directive == "THROTTLE":
                await asyncio.sleep((response.get("throttle_ms") or 100) / 1000.0)
                break
        return response

    def _update_lease(self, step, response):
        now = self.service.clock()
        self._last_heartbeat = now
        self.record["lease"] = {
            "lease_id": self.lease_id,
            "job_id": self.record["job_id"],
            "step": int(step),
            "granted_gb": response.get("granted_gb", 0.0),
            "directive": response["directive"],
            "heartbeat_age_s": 0.0,
            "heartbeat_at": now,
        }
        self.record["lease_deadline"] = now + self.service.lease_ttl_s


class ServerJobService:
    def __init__(
        self,
        store_path,
        worker,
        manager=MANAGER,
        max_records=100,
        heartbeat_fn=None,
        release_fn=None,
        clock=time.monotonic,
        lease_ttl_s=30.0,
        pause_poll_s=1.0,
    ):
        self.store_path = Path(store_path)
        self.worker = worker
        self.manager = manager
        self.max_records = max(1, int(max_records))
        self.heartbeat_fn = heartbeat_fn or self._default_heartbeat
        self.release_fn = release_fn or self._default_release
        self.clock = clock
        self.lease_ttl_s = float(lease_ttl_s)
        self.pause_poll_s = float(pause_poll_s)
        self.jobs = OrderedDict()
        self._tasks = {}
        self._http_errors = {}
        self._worker_executor = None
        self._load()

    def worker_executor(self):
        if self._worker_executor is None:
            self._worker_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(32, (os.cpu_count() or 1) + 4),
                thread_name_prefix="fusionmlx-server-job",
            )
        return self._worker_executor

    async def _default_heartbeat(self, lease_id, step):
        return await asyncio.to_thread(self.manager.heartbeat, lease_id, step)

    async def _default_release(self, lease_id):
        return await asyncio.to_thread(self.manager.release, lease_id)

    def _load(self):
        if not self.store_path.exists():
            return
        try:
            records = json.loads(self.store_path.read_text())
            if not isinstance(records, list):
                raise ValueError("job store must contain a list")
        except Exception as exc:
            logger.error("Failed to load server jobs %s: %s", self.store_path, exc)
            return
        now = time.time()
        for record in records[-self.max_records :]:
            if not isinstance(record, dict) or not record.get("job_id"):
                continue
            if record.get("status") in ("queued", "running", "cancelling"):
                record["status"] = "failed"
                record["error"] = "interrupted by server restart"
                record["error_code"] = "interrupted"
                record["finished_at"] = now
            record.pop("lease_deadline", None)
            self.jobs[record["job_id"]] = record
        self.persist()
        logger.info("Recovered %d server jobs from %s", len(self.jobs), self.store_path)

    def _trim(self):
        while len(self.jobs) > self.max_records:
            job_id, record = next(iter(self.jobs.items()))
            if job_id in self._tasks:
                self.jobs.move_to_end(job_id)
                if all(key in self._tasks for key in self.jobs):
                    break
                continue
            del self.jobs[job_id]

    def _public_record(self, record):
        result = {
            key: dict(value) if key == "lease" and isinstance(value, dict) else value
            for key, value in record.items()
            if key != "lease_deadline"
        }
        lease = result.get("lease")
        if lease and lease.get("heartbeat_at") is not None:
            lease["heartbeat_age_s"] = max(
                0.0, self.clock() - lease.pop("heartbeat_at")
            )
        return result

    def persist(self):
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        records = [self._public_record(record) for record in self.jobs.values()]
        fd, temporary = tempfile.mkstemp(
            prefix=self.store_path.name + ".", dir=self.store_path.parent
        )
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(records, handle)
            os.replace(temporary, self.store_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def snapshot(self, job_id):
        record = self.jobs.get(job_id)
        if record is None:
            return None
        return self._public_record(record)

    def list_jobs(self):
        return [self.snapshot(job_id) for job_id in self.jobs]

    async def create(self, spec):
        job_id = spec["job_id"]
        now = time.time()
        self.jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "model": spec["model"],
            "request": dict(spec),
            "result": None,
            "error": "",
            "error_code": "",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "lease": None,
            "lease_deadline": None,
        }
        self._trim()
        self.persist()
        task = asyncio.create_task(self._run(job_id))
        self._tasks[job_id] = task
        task.add_done_callback(
            lambda completed, job_id=job_id: (
                self._tasks.pop(job_id, None)
                if self._tasks.get(job_id) is completed
                else None
            )
        )
        return job_id

    async def _run(self, job_id):
        record = self.jobs[job_id]
        spec = record["request"]
        lease = None
        try:
            record["status"] = "running"
            record["started_at"] = time.time()
            record["lease_deadline"] = self.clock() + self.lease_ttl_s
            self.persist()
            acquired = await asyncio.to_thread(
                self.manager.acquire,
                job_id=job_id,
                requested_gb=spec["lease_gb"],
                min_gb=spec["min_lease_gb"],
                pid=os.getpid(),
            )
            lease = ServerJobLease(self, record, acquired)
            lease.lease_id = acquired.lease_id
            lease.fencing_token = acquired.fencing_token
            record["lease"] = {
                "lease_id": acquired.lease_id,
                "job_id": job_id,
                "step": 0,
                "granted_gb": acquired.granted_gb,
                "directive": "RUN",
                "heartbeat_age_s": None,
            }
            self.persist()
            result = await self.worker(spec, lease)
            if record["status"] == "cancelling":
                record["status"] = "cancelled"
                logger.info(
                    "Server job %s completed after cancellation request", job_id
                )
            else:
                record["status"] = "succeeded"
                record["result"] = result
        except JobCancelled:
            if record["status"] != "failed":
                record["status"] = "cancelled"
        except LeaseDenied as exc:
            self._http_errors[job_id] = exc
            record["status"] = "failed"
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            record["error"] = str(exc.detail)
            record["error_code"] = detail.get("error", "insufficient_memory")
        except asyncio.CancelledError:
            if record["status"] not in ("failed", "succeeded"):
                record["status"] = "cancelled"
        except HTTPException as exc:
            self._http_errors[job_id] = exc
            record["status"] = "failed"
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            record["error"] = str(exc.detail)
            record["error_code"] = detail.get("error", "lease_error")
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            record["error_code"] = "worker_failed"
            logger.exception("Server job %s failed", job_id)
        finally:
            if lease is not None:
                try:
                    await self.release_fn(lease.lease_id)
                except Exception:
                    logger.exception(
                        "Failed to release lease for server job %s", job_id
                    )
            record["finished_at"] = time.time()
            record["lease_deadline"] = None
            self._trim()
            self.persist()
            logger.info("Server job %s finished status=%s", job_id, record["status"])

    async def cancel(self, job_id):
        record = self.jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        if record["status"] in ("succeeded", "failed", "cancelled"):
            return self.snapshot(job_id)
        record["status"] = "cancelling"
        self.persist()
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return self.snapshot(job_id)

    async def shutdown(self):
        tasks = list(self._tasks.values())
        for job_id in list(self._tasks):
            if self.jobs[job_id]["status"] not in ("succeeded", "failed", "cancelled"):
                self.jobs[job_id]["status"] = "cancelling"
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._worker_executor is not None:
            self._worker_executor.shutdown(wait=False)
            self._worker_executor = None
