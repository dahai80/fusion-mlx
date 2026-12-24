# Server-owned leased job lifecycle and eval/training integration.

import asyncio
import json
import os
import threading
import time

import pytest
from fastapi import HTTPException

from fusion_mlx.admin.memory_lease import MemoryLeaseManager

_GB = 1024**3


# lifecycle tests


class _ManagerFixture:
    def __init__(self, tmp_path, free_gb=64.0):
        self.free_gb = free_gb
        self.cache_gb = 0.0
        self.manager = MemoryLeaseManager(
            free_headroom_fn=lambda: int(self.free_gb * _GB), ttl_s=60.0
        )


async def test_acquire_http_response_includes_fencing_token(monkeypatch):
    from fusion_mlx.admin import memory_lease as route

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    monkeypatch.setattr(route, "MANAGER", manager)
    response = await route.acquire_lease(
        route.LeaseAcquireRequest(
            job_id="lease-response", requested_gb=1, min_gb=0, pid=os.getpid()
        ),
        is_admin=True,
    )
    assert response["fencing_token"] == 1


@pytest.mark.parametrize("requested,min_gb", [(0, 0), (-1, 0), (1, -1)])
def test_acquire_rejects_nonpositive_or_negative_memory(requested, min_gb):
    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    with pytest.raises(HTTPException) as exc:
        manager.acquire("invalid-memory", requested, min_gb, os.getpid())
    assert exc.value.status_code == 400
    assert manager.active_count() == 0


def test_snapshot_filters_job_and_exposes_directive():
    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    first = manager.acquire("job-one", 8, 2, os.getpid())
    manager.acquire("job-two", 8, 2, os.getpid())
    manager.heartbeat(first.lease_id, step=7)
    snapshots = manager.snapshot("job-one")
    assert len(snapshots) == 1
    assert snapshots[0]["job_id"] == "job-one"
    assert snapshots[0]["step"] == 7
    assert snapshots[0]["directive"] == "RUN"
    assert snapshots[0]["granted_gb"] == 8
    assert "fencing_token" not in snapshots[0]
    assert "expires_at" not in snapshots[0]


def test_snapshot_reports_all_memory_directives(monkeypatch):
    fixture = _ManagerFixture(None)
    record = fixture.manager.acquire("directive-job", 32, 16, os.getpid())
    fixture.manager.heartbeat(record.lease_id, step=1)
    fixture.free_gb = 20
    fixture.manager.heartbeat(record.lease_id, step=2)
    assert fixture.manager.snapshot("directive-job")[0]["directive"] == "THROTTLE"
    fixture.free_gb = 2
    monkeypatch.setattr(
        "fusion_mlx.admin.memory_lease._reclaimable_cache_bytes", lambda: 20 * _GB
    )
    fixture.manager.heartbeat(record.lease_id, step=3)
    assert fixture.manager.snapshot("directive-job")[0]["directive"] == "SOFT_PAUSE"
    monkeypatch.setattr(
        "fusion_mlx.admin.memory_lease._reclaimable_cache_bytes", lambda: 0
    )
    fixture.manager.heartbeat(record.lease_id, step=4)
    assert fixture.manager.snapshot("directive-job")[0]["directive"] == "PREEMPT"
    assert fixture.manager.snapshot("missing") == []


# eval route tests


async def test_real_ppl_worker_cancellation_waits_for_thread_and_heartbeat(
    tmp_path, monkeypatch
):
    import mlx.core as mx

    from fusion_mlx.admin import eval_jobs

    progress_started = threading.Event()
    allow_progress_return = threading.Event()

    class _Tokenizer:
        def encode(self, text):
            return [1, 2, 3, 4, 5, 6, 7]

    class _Model:
        def __call__(self, source):
            return mx.zeros((1, source.shape[1], 10))

    def load_model(_):
        return _Model(), _Tokenizer()

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, eval_jobs.run_ppl_worker, manager)
    eval_jobs.set_eval_job_service(service)
    service.lease_ttl_s = 60.0

    async def heartbeat(lease_id, step):
        heartbeat_calls.append(step)
        progress_started.set()
        await asyncio.to_thread(allow_progress_return.wait, 5)
        return {"directive": "RUN", "granted_gb": 1.0}

    heartbeat_calls = []
    service.heartbeat_fn = heartbeat
    job_id = await eval_jobs.create_eval_job(
        {
            "model": "test-model",
            "dataset_path": None,
            "window": 4,
            "max_windows": 1,
            "lease_gb": 1,
            "min_lease_gb": 0,
        }
    )
    monkeypatch.setattr("mlx_lm.load", load_model)
    monkeypatch.setattr(
        "fusion_mlx.eval_ppl.load_dataset_text", lambda _: ("text", "stub")
    )
    worker = service._tasks[job_id]
    await asyncio.to_thread(progress_started.wait, 5)
    cancel_request = asyncio.create_task(service.cancel(job_id))
    await asyncio.sleep(0.05)
    assert not worker.done()
    assert manager.snapshot(job_id)
    allow_progress_return.set()
    await asyncio.wait_for(cancel_request, timeout=5)
    await asyncio.wait_for(asyncio.shield(worker), timeout=5)
    assert heartbeat_calls == [1]
    assert service.snapshot(job_id)["status"] == "cancelled"
    assert manager.snapshot(job_id) == []


async def _wait_for_status(route, job_id, statuses, timeout=4.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        snapshot = await route.get_eval_job(job_id, is_admin=True)
        if snapshot["status"] in statuses:
            return snapshot
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(f"Timed out waiting for {statuses}: {snapshot}")
        await asyncio.sleep(0.01)


async def _wait_for_tasks_drained(service, timeout=4.0):
    # Status flips to terminal inside the _run coroutine, but the
    # done_callback that pops service._tasks fires only after the
    # coroutine's post-status cleanup (lease release, persist) exits —
    # under load that window exceeds one poll interval, so asserting
    # immediately after _wait_for_status races the bookkeeping.
    deadline = asyncio.get_running_loop().time() + timeout
    while service._tasks:
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for tasks to drain: {list(service._tasks)}"
            )
        await asyncio.sleep(0.01)


async def _wait_for_lease_released(manager, job_id, timeout=4.0):
    # Same post-status cleanup race as _wait_for_tasks_drained: the lease
    # is released after the terminal status is visible to the poller.
    deadline = asyncio.get_running_loop().time() + timeout
    while manager.snapshot(job_id):
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for lease release: {manager.snapshot(job_id)}"
            )
        await asyncio.sleep(0.01)


def _eval_service(tmp_path, worker, manager=None, max_records=100):
    from fusion_mlx.admin.eval_jobs import EvalJobService

    if manager is None:
        manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    return EvalJobService(
        store_path=tmp_path / "eval-jobs.json",
        worker=worker,
        manager=manager,
        max_records=max_records,
    )


async def test_eval_job_acquires_heartbeats_persists_and_releases(tmp_path):
    from fusion_mlx.admin import eval_jobs, eval_route

    async def worker(job, lease):
        assert lease["fencing_token"] > 0
        await lease.heartbeat(1)
        await lease.heartbeat(2)
        return {"ppl": 12.5, "windows": 2}

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(model="test-model", lease_gb=8, min_lease_gb=2),
            is_admin=True,
        )
        final = await _wait_for_status(eval_route, created["job_id"], {"succeeded"})
        assert final["model"] == "test-model"
        assert final["result"] == {"ppl": 12.5, "windows": 2}
        assert final["lease"]["step"] == 2
        assert final["lease"]["directive"] == "RUN"
        assert final["lease"]["heartbeat_age_s"] is not None
        await _wait_for_lease_released(manager, created["job_id"])
        assert manager.snapshot(created["job_id"]) == []
        await _wait_for_tasks_drained(service)
        assert len(service._tasks) == 0
        persisted = json.loads((tmp_path / "eval-jobs.json").read_text())
        assert persisted[0]["job_id"] == created["job_id"]
        assert persisted[0]["status"] == "succeeded"
        assert "fencing_token" not in persisted[0]["lease"]
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_cancel_returns_promptly_without_awaiting_worker(tmp_path):
    from fusion_mlx.admin import eval_jobs, eval_route

    started = asyncio.Event()

    async def worker(job, lease):
        started.set()
        await asyncio.sleep(30)

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(
                model="cancel-fast-model", lease_gb=1, min_lease_gb=0
            ),
            is_admin=True,
        )
        job_id = created["job_id"]
        await asyncio.wait_for(started.wait(), timeout=2)
        reply = await asyncio.wait_for(
            eval_route.cancel_eval_job(job_id, is_admin=True), timeout=1.0
        )
        assert reply.status_code == 202
        body = json.loads(bytes(reply.body))
        assert body["status"] == "cancelling"
        task = service._tasks.get(job_id)
        if task is not None:
            await task
        final = await _wait_for_status(eval_route, job_id, {"cancelled"})
        assert final["status"] == "cancelled"
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_heartbeat_survives_saturated_default_executor(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from fusion_mlx.admin import eval_jobs, eval_route

    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=2))

    def worker(job, lease):
        async def _worker(job, lease):
            worker_loop = asyncio.get_running_loop()

            def execute():
                future = asyncio.run_coroutine_threadsafe(
                    lease.heartbeat(1), worker_loop
                )
                future.result(timeout=10)

            await worker_loop.run_in_executor(lease.service.worker_executor(), execute)
            return {"ok": True}

        return _worker(job, lease)

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        ids = []
        for model in ("starve-1", "starve-2"):
            created = await eval_route.create_eval_job(
                eval_route.EvalJobRequest(model=model, lease_gb=1, min_lease_gb=0),
                is_admin=True,
            )
            ids.append(created["job_id"])

        async def both_heartbeats():
            while True:
                snapshots = [
                    await eval_route.get_eval_job(i, is_admin=True) for i in ids
                ]
                if all((s.get("lease") or {}).get("step") == 1 for s in snapshots):
                    return snapshots
                await asyncio.sleep(0.01)

        await asyncio.wait_for(both_heartbeats(), timeout=5.0)
        for job_id in ids:
            final = await _wait_for_status(eval_route, job_id, {"succeeded", "failed"})
            assert final["status"] == "succeeded"
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_cancel_cooperatively_cleans_task_and_lease(tmp_path):
    from fusion_mlx.admin import eval_jobs, eval_route

    started = asyncio.Event()

    async def worker(job, lease):
        for step in range(1000):
            started.set()
            await lease.heartbeat(step)
            await asyncio.sleep(0.01)

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(model="cancel-model", lease_gb=1, min_lease_gb=0),
            is_admin=True,
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        await eval_route.cancel_eval_job(created["job_id"], is_admin=True)
        final = await _wait_for_status(eval_route, created["job_id"], {"cancelled"})
        assert final["status"] == "cancelled"
        await _wait_for_lease_released(manager, created["job_id"])
        assert manager.snapshot(created["job_id"]) == []
        await _wait_for_tasks_drained(service)
        assert len(service._tasks) == 0
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_failure_and_denied_lease_are_terminal_and_released(tmp_path):
    from fusion_mlx.admin import eval_jobs, eval_route

    async def worker(job, lease):
        await lease.heartbeat(1)
        raise ValueError("synthetic worker failure")

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(model="error-model", lease_gb=8, min_lease_gb=0),
            is_admin=True,
        )
        failed = await _wait_for_status(eval_route, created["job_id"], {"failed"})
        assert "synthetic worker failure" in failed["error"]
        await _wait_for_lease_released(manager, created["job_id"])
        assert manager.snapshot(created["job_id"]) == []
        denied_manager = MemoryLeaseManager(free_headroom_fn=lambda: 0)
        denied_service = _eval_service(tmp_path, worker, denied_manager)
        eval_jobs.set_eval_job_service(denied_service)
        try:
            created = await eval_route.create_eval_job(
                eval_route.EvalJobRequest(model="denied", lease_gb=8, min_lease_gb=4),
                is_admin=True,
            )
            denied = await _wait_for_status(eval_route, created["job_id"], {"failed"})
            assert denied["error_code"] == "insufficient_memory"
            await _wait_for_lease_released(denied_manager, created["job_id"])
            assert denied_manager.snapshot(created["job_id"]) == []
        finally:
            await denied_service.shutdown()
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_records_recover_bounded_and_interrupted(tmp_path):
    from fusion_mlx.admin import eval_jobs

    async def worker(job, lease):
        return {"ppl": 1.0}

    path = tmp_path / "eval-jobs.json"
    records = [
        {"job_id": f"old-{index}", "status": "succeeded", "model": "m"}
        for index in range(3)
    ]
    records.append({"job_id": "running-old", "status": "running", "model": "m"})
    path.write_text(json.dumps(records))
    service = eval_jobs.EvalJobService(store_path=path, worker=worker, max_records=2)
    eval_jobs.set_eval_job_service(service)
    try:
        recovered = await eval_jobs.get_eval_job("running-old")
        assert recovered["status"] == "failed"
        assert "interrupted" in recovered["error"]
        assert len(service.list_jobs()) == 2
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_http_contract_and_compatibility_ppl(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fusion_mlx.admin import eval_jobs, eval_route
    from fusion_mlx.admin.auth import require_admin

    async def worker(job, lease):
        await lease.heartbeat(1)
        return {
            "ppl": 100.0,
            "nll_per_token": 4.605,
            "tokens_evaluated": 10,
            "windows": 1,
            "window": 64,
        }

    service = _eval_service(tmp_path, worker)
    eval_jobs.set_eval_job_service(service)
    app = FastAPI()
    app.include_router(eval_route.router)
    app.include_router(eval_route.router, prefix="/admin")
    app.dependency_overrides[require_admin] = lambda: True
    client = TestClient(app)
    try:
        created = client.post(
            "/admin/api/eval/jobs", json={"model": "m", "lease_gb": 1}
        )
        assert created.status_code == 200
        assert set(created.json()) == {"job_id"}
        response = client.post(
            "/api/eval/ppl",
            json={"model": "m", "window": 64, "max_windows": 1, "lease_gb": 1},
        )
        assert response.status_code == 200
        result = response.json()
        assert result["ppl"] == 100.0
        assert result["model"] == "m"
        assert result["dataset"] == "injected-worker"
        assert result["lease_id"]
        assert result["job_id"]
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_production_app_mounts_eval_jobs_and_compatibility_route():
    from fusion_mlx.server import Server

    paths = Server().app.openapi()["paths"]
    assert "/admin/api/eval/jobs" in paths
    assert "/api/eval/ppl" in paths


async def test_eval_job_expired_lease_fails_without_second_window(
    tmp_path, monkeypatch
):
    from fusion_mlx.admin import eval_jobs, eval_route

    service = _eval_service(
        tmp_path,
        eval_jobs.run_ppl_worker,
        MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB, ttl_s=0.01),
    )
    eval_jobs.set_eval_job_service(service)
    service.lease_ttl_s = 0.01

    class _Tokenizer:
        def encode(self, text):
            return list(range(20))

    class _Model:
        def __call__(self, source):
            import mlx.core as mx

            return mx.zeros((1, source.shape[1], 10))

    async def heartbeat(lease_id, step):
        await asyncio.sleep(0.02)
        return {"directive": "RUN", "granted_gb": 1.0}

    service.heartbeat_fn = heartbeat
    monkeypatch.setattr(
        "fusion_mlx.eval_ppl.load_dataset_text", lambda _: ("text", "stub")
    )
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(
                model="expired",
                window=4,
                max_windows=2,
                lease_gb=1,
                min_lease_gb=0,
            ),
            is_admin=True,
        )
        from unittest.mock import patch

        def slow_load(*_a, **_kw):
            # Model load outlives lease_ttl_s so the first heartbeat entry
            # deterministically finds the lease expired (deadline is set at
            # job start and the load happens before any heartbeat refresh).
            time.sleep(0.05)
            return _Model(), _Tokenizer()

        with patch("mlx_lm.load", side_effect=slow_load):
            final = await _wait_for_status(eval_route, created["job_id"], {"failed"})
        assert final["error_code"] == "lease_expired"
        assert service.snapshot(created["job_id"])["lease"]["step"] == 0
        assert service.manager.snapshot(created["job_id"]) == []
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_preempt_directive_fails_and_releases(tmp_path, monkeypatch):
    from fusion_mlx.admin import eval_jobs, eval_route

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)

    async def worker(job, lease):
        monkeypatch.setattr(manager, "_free_headroom_bytes", lambda: 0)
        monkeypatch.setattr(
            "fusion_mlx.admin.memory_lease._reclaimable_cache_bytes", lambda: 0
        )
        await lease.heartbeat(1)
        return {"unexpected": "success"}

    service = _eval_service(tmp_path, worker, manager)
    eval_jobs.set_eval_job_service(service)
    try:
        created = await eval_route.create_eval_job(
            eval_route.EvalJobRequest(model="preempt", lease_gb=8, min_lease_gb=4),
            is_admin=True,
        )
        final = await _wait_for_status(eval_route, created["job_id"], {"failed"})
        assert final["error_code"] == "lease_preempted"
        assert final["lease"]["directive"] == "PREEMPT"
        await _wait_for_lease_released(manager, created["job_id"])
        assert manager.snapshot(created["job_id"]) == []
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


async def test_eval_job_list_and_missing_routes(tmp_path):
    from fusion_mlx.admin import eval_jobs, eval_route

    async def worker(job, lease):
        return {"ppl": 1.0}

    service = _eval_service(tmp_path, worker)
    eval_jobs.set_eval_job_service(service)
    try:
        with pytest.raises(HTTPException) as exc:
            await eval_route.get_eval_job("missing", is_admin=True)
        assert exc.value.status_code == 404
        with pytest.raises(HTTPException) as exc:
            await eval_route.cancel_eval_job("missing", is_admin=True)
        assert exc.value.status_code == 404
        listed = await eval_route.list_eval_jobs(is_admin=True)
        assert listed == {"jobs": []}
    finally:
        await service.shutdown()
        eval_jobs.set_eval_job_service(None)


# training integration tests


def test_gate_for_job_heartbeats_real_step_and_applies_directive(monkeypatch):
    from fusion_mlx.admin import memory_lease

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    rec = manager.acquire("training-gate", 32, 4, os.getpid())
    monkeypatch.setattr(memory_lease, "MANAGER", manager)
    monkeypatch.setattr(manager, "_free_headroom_bytes", lambda: 20 * _GB)
    sleeps = []
    monkeypatch.setattr(memory_lease.time, "sleep", sleeps.append)
    memory_lease.gate_for_job("training-gate", step=12)
    assert rec.step == 12
    assert sleeps
    manager.release(rec.lease_id)


def _training_service(training, monkeypatch):
    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    monkeypatch.setattr("fusion_mlx.admin.memory_lease.MANAGER", manager)
    svc = training.FineTuneService.__new__(training.FineTuneService)
    svc._current_job_id = "training-job"
    svc._proc = None
    svc._child_kill_note = None
    svc._process_queue = lambda: None
    svc._persist_jobs = lambda: None
    svc._notify_job = lambda job: None
    svc._jobs = {}
    svc._kill_training_process = lambda: None
    return svc, manager


def _training_job(training):
    return training.FineTuneJob(
        job_id="training-job",
        model_id="m",
        dataset="d",
        config=training.FineTuneConfig(memory_limit_gb=4, execution_mode="thread"),
        status=training.JobStatus.RUNNING,
    )


async def test_training_cancel_waits_for_current_step_and_never_succeeds(monkeypatch):
    from fusion_mlx.training import service as training

    svc, manager = _training_service(training, monkeypatch)
    job = _training_job(training)
    svc._jobs[job.job_id] = job
    step_running = threading.Event()
    finish_step = threading.Event()

    def execute(_job):
        step_running.set()
        assert finish_step.wait(5)

    svc._execute_training = execute
    worker = asyncio.create_task(svc._run_job(job))
    await asyncio.to_thread(step_running.wait, 5)
    assert svc.cancel_job(job.job_id) is True
    assert svc._current_job_id == job.job_id
    assert manager.snapshot(job.job_id)
    finish_step.set()
    await asyncio.wait_for(worker, timeout=5)
    assert job.status == training.JobStatus.CANCELLED
    assert manager.snapshot(job.job_id) == []
    assert svc._current_job_id is None


async def test_training_run_acquires_releases_and_preserves_cancel(monkeypatch):
    from fusion_mlx.training import service as training

    svc, manager = _training_service(training, monkeypatch)
    job = _training_job(training)
    svc._jobs[job.job_id] = job
    observed = {}

    async def execute(job):
        observed["snapshots"] = manager.snapshot(job.job_id)
        svc.cancel_job(job.job_id)
        raise RuntimeError("worker stopped after cancellation")

    svc._run_job_in_process = execute
    job.config.execution_mode = "process"
    await svc._run_job(job)
    assert job.status == training.JobStatus.CANCELLED
    assert observed["snapshots"][0]["job_id"] == "training-job"
    assert "fencing_token" not in observed["snapshots"][0]
    assert manager.snapshot(job.job_id) == []
    assert job.to_dict()["leases"] == []


def test_training_job_exposes_external_lease_snapshot(monkeypatch):
    from fusion_mlx.training import service as training

    manager = MemoryLeaseManager(free_headroom_fn=lambda: 64 * _GB)
    monkeypatch.setattr("fusion_mlx.admin.memory_lease.MANAGER", manager)
    rec = manager.acquire("external-training", 4, 1, os.getpid())
    job = training.FineTuneJob(job_id="external-training")
    snapshot = job.to_dict()["leases"][0]
    assert snapshot["lease_id"] == rec.lease_id
    assert snapshot["granted_gb"] == 4
    manager.release(rec.lease_id)
