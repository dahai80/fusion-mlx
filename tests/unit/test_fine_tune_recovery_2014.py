import json
import logging
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.testclient import TestClient

from fusion_mlx.admin.auth import require_admin
from fusion_mlx.admin.fine_tune_route import _router, set_fine_tune_context
from fusion_mlx.training.service import FineTuneJob, FineTuneService, JobStatus


def _persisted_job(
    tmp_path,
    job_id="stale-running",
    status="running",
    started_at=100.0,
    finished_at=None,
):
    adapter_dir = tmp_path / "model" / "adapter"
    adapter_dir.mkdir(parents=True)
    job = FineTuneJob(
        job_id=job_id,
        model_id="model",
        dataset="/data/train.jsonl",
        status=JobStatus(status),
        created_at=50.0,
        started_at=started_at,
        finished_at=finished_at,
        adapter_path=str(adapter_dir),
        adapter_name="adapter",
    )
    (tmp_path / "jobs.json").write_text(json.dumps([job.to_dict()]))
    return job, adapter_dir


def _load_service(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    return FineTuneService()


def test_restart_marks_stale_job_failed_with_recovery_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.time.time", lambda: 250.0)
    _persisted_job(tmp_path)

    job = _load_service(tmp_path, monkeypatch).get_job("stale-running")

    assert job.status == JobStatus.FAILED
    assert job.terminal is True
    assert job.started_at == 100.0
    assert job.finished_at == 250.0
    assert job.error == "interrupted by server restart; no surviving training worker"
    assert job.to_dict()["recovery"] == {
        "reason": "server_restart",
        "recovered_at": 250.0,
        "resumable": False,
        "resume_checkpoint": None,
    }


def test_restart_recovery_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.time.time", lambda: 250.0)
    _persisted_job(tmp_path)
    _load_service(tmp_path, monkeypatch)
    monkeypatch.setattr("fusion_mlx.training.service.time.time", lambda: 999.0)

    job = _load_service(tmp_path, monkeypatch).get_job("stale-running")

    assert job.status == JobStatus.FAILED
    assert job.finished_at == 250.0
    assert job.to_dict()["recovery"]["recovered_at"] == 250.0


def test_queued_job_also_becomes_failed_and_never_rejoins_queue(tmp_path, monkeypatch):
    _persisted_job(tmp_path, job_id="stale-queued", status="queued", started_at=None)

    service = _load_service(tmp_path, monkeypatch)
    job = service.get_job("stale-queued")

    assert job.status == JobStatus.FAILED
    assert job.finished_at is not None
    assert service._queue == []


def test_completed_job_is_not_rewritten_as_a_restart_failure(tmp_path, monkeypatch):
    _persisted_job(
        tmp_path,
        job_id="complete",
        status="completed",
        finished_at=200.0,
    )

    job = _load_service(tmp_path, monkeypatch).get_job("complete")

    assert job.status == JobStatus.COMPLETED
    assert job.finished_at == 200.0
    assert "recovery" not in job.to_dict()


def test_newest_valid_checkpoint_makes_interrupted_job_resumable(tmp_path, monkeypatch):
    _, adapter_dir = _persisted_job(tmp_path)
    (adapter_dir / "0000020_adapters.safetensors").write_bytes(b"older")
    checkpoint = adapter_dir / "0000040_adapters.safetensors"
    checkpoint.write_bytes(b"newest")

    job = _load_service(tmp_path, monkeypatch).get_job("stale-running")

    assert job.to_dict()["recovery"]["resumable"] is True
    assert job.to_dict()["recovery"]["resume_checkpoint"] == str(checkpoint)


def test_config_only_adapter_is_not_reported_as_resumable(tmp_path, monkeypatch):
    _, adapter_dir = _persisted_job(tmp_path)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"num_layers": 16, "lora_parameters": {"rank": 8}})
    )

    job = _load_service(tmp_path, monkeypatch).get_job("stale-running")

    assert job.to_dict()["recovery"]["resumable"] is False
    assert job.to_dict()["recovery"]["resume_checkpoint"] is None


def test_concurrent_persistence_leaves_complete_valid_json(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    service = FineTuneService()

    def write_job(index):
        service.create_job(
            model_id=f"model-{index}",
            dataset=f"/data/{index}.jsonl",
            job_id=f"job-{index:02d}",
        )
        service._persist_jobs()

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(write_job, range(24)))

    reloaded = _load_service(tmp_path, monkeypatch)
    assert len(reloaded.list_jobs()) == 24
    assert json.loads((tmp_path / "jobs.json").read_text())
    assert not list(tmp_path.glob("jobs.json.*.new"))


def test_concurrent_writes_preserve_all_previously_persisted_jobs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    service = FineTuneService()
    for index in range(24):
        service.create_job(
            model_id=f"model-{index}",
            dataset=f"/data/{index}.jsonl",
            job_id=f"job-{index:02d}",
        )
        service._persist_jobs()

    def write_existing_jobs():
        for _ in range(12):
            service._persist_jobs()

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: write_existing_jobs(), range(8)))

    reloaded = _load_service(tmp_path, monkeypatch)
    assert len(reloaded.list_jobs()) == 24
    assert json.loads((tmp_path / "jobs.json").read_text())
    assert not list(tmp_path.glob("jobs.json.*.new"))


def test_old_snapshot_cannot_overwrite_newer_persisted_job(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    service = FineTuneService()
    first = service.create_job(
        model_id="model", dataset="/data/first.jsonl", job_id="first"
    )
    stale_replace_started = threading.Event()
    finish_stale_replace = threading.Event()
    paused = False
    real_replace = os.replace

    def pause_first_replace(source, destination):
        nonlocal paused
        if not paused:
            paused = True
            stale_replace_started.set()
            assert finish_stale_replace.wait(10)
        real_replace(source, destination)

    monkeypatch.setattr("fusion_mlx.training.service.os.replace", pause_first_replace)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(service._persist_jobs)
            assert stale_replace_started.wait(10)
            first.status = JobStatus.COMPLETED
            service.create_job(
                model_id="model", dataset="/data/second.jsonl", job_id="second"
            )
            new_snapshot = json.loads((tmp_path / "jobs.json").read_text())
            assert new_snapshot == [
                first.to_dict(),
                service.get_job("second").to_dict(),
            ]
            finish_stale_replace.set()
            pending.result(10)
    finally:
        finish_stale_replace.set()

    persisted = json.loads((tmp_path / "jobs.json").read_text())
    assert persisted == new_snapshot


def _recover_in_fresh_process(adapter_dir, checkpoint_step, result_queue):
    import fusion_mlx.training.service as service_module

    service_module.ADAPTER_BASE_DIR = adapter_dir
    logging.disable(logging.CRITICAL)
    service = service_module.FineTuneService()
    job = service.get_job("stale-running")
    result_queue.put(
        {
            "job": job.to_dict(),
            "terminal": job.terminal,
            "queue": service._queue,
            "checkpoint_step": checkpoint_step,
        }
    )


def test_recovery_runs_in_a_fresh_python_process(tmp_path):
    _, adapter_dir = _persisted_job(tmp_path)
    checkpoint = adapter_dir / "0000040_adapters.safetensors"
    checkpoint.write_bytes(b"newest")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_recover_in_fresh_process,
        args=(tmp_path, 40, result_queue),
    )
    process.start()
    try:
        process.join(60)
        assert process.exitcode == 0
        result = result_queue.get(timeout=5)
        job = result["job"]
        assert job["status"] == "failed"
        assert result["terminal"] is True
        assert job["finished_at"] == job["recovery"]["recovered_at"]
        assert (
            job["error"]
            == "interrupted by server restart; no surviving training worker"
        )
        assert job["recovery"]["reason"] == "server_restart"
        assert job["recovery"]["resumable"] is True
        assert job["recovery"]["resume_checkpoint"] == str(checkpoint)
        assert result["queue"] == []
        assert json.loads((tmp_path / "jobs.json").read_text())[0] == job
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)
        result_queue.close()


def test_reloaded_recovery_is_visible_through_real_admin_route(tmp_path, monkeypatch):
    _persisted_job(tmp_path)
    service = _load_service(tmp_path, monkeypatch)
    app = FastAPI()
    app.include_router(_router)
    app.dependency_overrides[require_admin] = lambda: True
    set_fine_tune_context(None, service)

    with TestClient(app) as client:
        listed = client.get("/api/fine-tune/jobs")
        detail = client.get("/api/fine-tune/jobs/stale-running")

    assert listed.status_code == 200
    assert detail.status_code == 200
    assert listed.json() == [detail.json()]
    assert detail.json()["status"] == "failed"
    assert detail.json()["recovery"]["reason"] == "server_restart"
