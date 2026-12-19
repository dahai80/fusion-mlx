# SPDX-License-Identifier: Apache-2.0
"""Tests for #2014: stale running/queued fine-tune jobs must be recovered
explicitly and persisted on load, not left ambiguous on disk.

Semantics chosen: restart recovery is explicit CANCELLATION, not silent
resume. A job whose worker process is gone cannot safely resume (checkpoint
/optimizer/adapter artifacts may be partial), so it is transitioned to
CANCELLED with a truthful reason and a terminal timestamp, and the transition
is persisted atomically before or as part of a successful load. Unknown-job
tolerance and config-only adapter handling are preserved.
"""

from __future__ import annotations

import json

from fusion_mlx.training.service import (
    FineTuneService,
    JobStatus,
)


def _with_jobs_dir(monkeypatch, tmp_path) -> None:
    import fusion_mlx.training.service as svc_mod

    monkeypatch.setattr(svc_mod, "ADAPTER_BASE_DIR", tmp_path)


def _write_jobs(tmp_path, entries) -> None:
    (tmp_path / "jobs.json").write_text(json.dumps(entries))


def _entry(job_id, status, **over):
    base = {
        "job_id": job_id,
        "model_id": "m",
        "dataset": "/d",
        "status": status,
        "config": {},
        "progress": {"step": 0, "total_steps": 0},
        "created_at": 1.0,
        "started_at": 1.0,
        "finished_at": None,
        "adapter_path": "",
        "adapter_name": "",
        "error": "",
    }
    base.update(over)
    return base


class TestStaleRecoveryPersists:
    def test_running_job_cancelled_and_persisted(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("runjob000001", "running")])
        svc = FineTuneService()
        job = svc.get_job("runjob000001")
        assert job.status == JobStatus.CANCELLED
        assert job.finished_at is not None
        assert job.error, "recovery must record a truthful reason"
        # Reload from disk must observe the persisted cancellation, not the
        # original ambiguous running state.
        on_disk = json.loads((tmp_path / "jobs.json").read_text())
        rec = next(j for j in on_disk if j["job_id"] == "runjob000001")
        assert rec["status"] == "cancelled"
        assert rec["finished_at"] is not None
        assert rec["error"]

    def test_queued_job_cancelled_and_persisted(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("queuejob0001", "queued")])
        svc = FineTuneService()
        job = svc.get_job("queuejob0001")
        assert job.status == JobStatus.CANCELLED
        on_disk = json.loads((tmp_path / "jobs.json").read_text())
        rec = next(j for j in on_disk if j["job_id"] == "queuejob0001")
        assert rec["status"] == "cancelled"

    def test_terminal_job_untouched(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(
            tmp_path,
            [_entry("donejob00001", "completed", finished_at=2.0, adapter_path="/a")],
        )
        svc = FineTuneService()
        job = svc.get_job("donejob00001")
        assert job.status == JobStatus.COMPLETED
        assert job.finished_at == 2.0
        assert job.error == ""

    def test_recovery_reason_mentions_restart(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("runjob000002", "running")])
        svc = FineTuneService()
        job = svc.get_job("runjob000002")
        assert "restart" in job.error.lower() or "recover" in job.error.lower()

    def test_mixed_stale_and_terminal(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(
            tmp_path,
            [
                _entry("stale0000001", "running"),
                _entry("stale0000002", "queued"),
                _entry("okjob0000001", "completed", finished_at=2.0),
            ],
        )
        svc = FineTuneService()
        assert svc.get_job("stale0000001").status == JobStatus.CANCELLED
        assert svc.get_job("stale0000002").status == JobStatus.CANCELLED
        assert svc.get_job("okjob0000001").status == JobStatus.COMPLETED
        on_disk = {
            j["job_id"]: j["status"]
            for j in json.loads((tmp_path / "jobs.json").read_text())
        }
        assert on_disk["stale0000001"] == "cancelled"
        assert on_disk["stale0000002"] == "cancelled"
        assert on_disk["okjob0000001"] == "completed"

    def test_no_stale_jobs_no_rewrite(self, tmp_path, monkeypatch):
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("okjob0000002", "completed", finished_at=2.0)])
        before = (tmp_path / "jobs.json").read_text()
        FineTuneService()
        # Nothing stale -> file content unchanged (no spurious rewrite).
        assert (tmp_path / "jobs.json").read_text() == before


class TestRestartIntegration:
    def test_two_service_instances_observe_cancelled(self, tmp_path, monkeypatch):
        # Simulate a process restart: instance A loads a stale running job,
        # persists the recovery, and a fresh instance B (the "restarted"
        # process) reloads from the same on-disk store.
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("restart00001", "running")])
        svc_a = FineTuneService()
        assert svc_a.get_job("restart00001").status == JobStatus.CANCELLED
        svc_b = FineTuneService()
        job_b = svc_b.get_job("restart00001")
        assert job_b.status == JobStatus.CANCELLED
        assert job_b.finished_at is not None
        assert job_b.error
        # Second load must not re-stamp the terminal timestamp.
        assert job_b.finished_at == svc_a.get_job("restart00001").finished_at

    def test_config_only_adapter_not_resumable(self, tmp_path, monkeypatch):
        # A config-only adapter directory (adapter_config.json but no weights)
        # is never treated as a completed/resumable adapter after recovery.
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 8}))
        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(
            tmp_path,
            [_entry("cfgonly00001", "running", adapter_path=str(adapter_dir))],
        )
        svc = FineTuneService()
        job = svc.get_job("cfgonly00001")
        assert job.status == JobStatus.CANCELLED
        weights = adapter_dir / "adapters.safetensors"
        assert not weights.exists(), "config-only adapter must not appear completed"

    def test_partial_json_tolerated(self, tmp_path, monkeypatch):
        # A partially-written jobs.json (truncated) must not crash load.
        _with_jobs_dir(monkeypatch, tmp_path)
        (tmp_path / "jobs.json").write_text('[{"job_id": "x", "status": "run')
        svc = FineTuneService()
        assert svc.get_job("x") is None


class TestApiReloadIntegration:
    def test_admin_route_reports_cancelled_after_reload(self, tmp_path, monkeypatch):
        # Drive the admin GET route against a stale on-disk store, then reset
        # the cached service (simulating an API reload) and confirm the second
        # read observes the persisted cancellation rather than the original
        # ambiguous running state.
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from fusion_mlx.admin import fine_tune_route as ftr
        from fusion_mlx.admin.auth import require_admin
        from fusion_mlx.admin.routes import router as admin_router

        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("apijob000001", "running")])

        app = FastAPI()
        app.include_router(admin_router)
        app.dependency_overrides[require_admin] = lambda: True
        monkeypatch.setattr(ftr, "_fine_tune_service", None)
        client = TestClient(app)

        r1 = client.get("/admin/api/fine-tune/jobs/apijob000001")
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["status"] == "cancelled"
        assert body1["finished_at"] is not None
        assert body1["error"]

        # Reset the cached service to force a fresh load from disk.
        monkeypatch.setattr(ftr, "_fine_tune_service", None)
        r2 = client.get("/admin/api/fine-tune/jobs/apijob000001")
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["status"] == "cancelled"
        assert body2["finished_at"] == body1["finished_at"]
        assert body2["error"] == body1["error"]


class TestTrueProcessRestart:
    def test_subprocess_restart_persists_cancellation(self, tmp_path):
        # Spawn a real child process that loads the stale store, then a second
        # child that reloads it. This is a true cross-process restart, not two
        # instances in one pytest process.
        import subprocess
        import sys

        _write_jobs(tmp_path, [_entry("procjob00001", "running")])
        jobs_file = tmp_path / "jobs.json"
        child = (
            "import json,sys;"
            "import fusion_mlx.training.service as m;"
            "from pathlib import Path;"
            "m.ADAPTER_BASE_DIR=Path(sys.argv[1]);"
            "s=m.FineTuneService();"
            "j=s.get_job('procjob00001');"
            "assert j is not None and j.status==m.JobStatus.CANCELLED, j;"
            "assert j.finished_at is not None;"
            "d=json.loads((Path(sys.argv[1])/'jobs.json').read_text());"
            "r=next(x for x in d if x['job_id']=='procjob00001');"
            "assert r['status']=='cancelled' and r['finished_at'] is not None;"
            "print(r['finished_at'])"
        )
        env = {"PYTHONPATH": str(tmp_path)}
        out1 = subprocess.run(
            [sys.executable, "-c", child, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out1.returncode == 0, out1.stderr
        ts1 = out1.stdout.strip().splitlines()[-1]
        assert float(ts1) > 0

        out2 = subprocess.run(
            [sys.executable, "-c", child, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert out2.returncode == 0, out2.stderr
        ts2 = out2.stdout.strip().splitlines()[-1]
        # Second process must observe the same persisted terminal timestamp.
        assert ts2 == ts1
        assert jobs_file.exists()


class TestConcurrentLoad:
    def test_concurrent_load_no_corruption(self, tmp_path, monkeypatch):
        # Two threads loading concurrently must not corrupt the store or lose
        # the cancellation. os.replace is atomic, so the file must always
        # parse and reflect cancelled state afterwards.
        import threading

        _with_jobs_dir(monkeypatch, tmp_path)
        _write_jobs(tmp_path, [_entry("concjob00001", "running")])
        errors = []

        def _load():
            try:
                svc = FineTuneService()
                assert svc.get_job("concjob00001").status == JobStatus.CANCELLED
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_load) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        on_disk = json.loads((tmp_path / "jobs.json").read_text())
        rec = next(j for j in on_disk if j["job_id"] == "concjob00001")
        assert rec["status"] == "cancelled"
        assert rec["finished_at"] is not None
