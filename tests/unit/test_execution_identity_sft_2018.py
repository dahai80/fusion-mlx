# SPDX-License-Identifier: Apache-2.0
"""#2018: warm-start SFT execution identity contract.

Pinned warm-start fine-tuning validates the live resident base engine and
the parent adapter bytes immediately before eviction/spawn, carries the
source identity on the job and child spec, revalidates the parent digest
file-only inside the child, and records verified child artifact identity
at completion. Legacy unpinned warm starts are byte-identical in behavior.
"""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from fusion_mlx.pool.execution_identity import (
    ExecutionIdentityMismatch,
    adapter_sha256,
)
from fusion_mlx.training.service import (
    FineTuneConfig,
    FineTuneService,
    JobStatus,
    _resume_adapter_weights,
)

PARENT_BYTES = b"parent-weights-v1"
CHILD_BYTES = b"child-weights-trained"


def _write_parent(tmp_path: Path, payload: bytes = PARENT_BYTES) -> Path:
    parent = tmp_path / "parent-adapter"
    parent.mkdir(parents=True, exist_ok=True)
    (parent / "adapters.safetensors").write_bytes(payload)
    return parent


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class _FakeModel:
    def __init__(self):
        self.load_calls = []

    def load_weights(self, path, strict=True):
        self.load_calls.append((str(path), strict))


class _FakeEntry:
    def __init__(self, model_path, generation):
        self.model_path = model_path
        self.generation = generation
        self.engine = object() if generation else None


class _FakePool:
    def __init__(self, entries):
        self.entries = entries

    def get_entry(self, model_id):
        return self.entries.get(model_id)

    def capture_execution_identity(
        self, requested_model_id, adapter_path=None, engine=None, expected=None
    ):
        entry = self.entries.get(requested_model_id)
        if entry is None or entry.engine is None or not entry.generation:
            raise ExecutionIdentityMismatch(
                field="engine_generation",
                reason=f"no live resident engine for {requested_model_id}",
            )
        if expected is not None:
            if (
                expected.expected_model_path
                and entry.model_path != expected.expected_model_path
            ):
                raise ExecutionIdentityMismatch(
                    field="model_path",
                    reason=(
                        f"resident {entry.model_path} != expected "
                        f"{expected.expected_model_path}"
                    ),
                )
            if (
                expected.expected_engine_generation
                and entry.generation != expected.expected_engine_generation
            ):
                raise ExecutionIdentityMismatch(
                    field="engine_generation",
                    reason="resident generation changed",
                )
        adapter_digest = adapter_sha256(Path(adapter_path)) if adapter_path else None
        if (
            expected is not None
            and expected.expected_adapter_sha256
            and adapter_digest != expected.expected_adapter_sha256
        ):
            raise ExecutionIdentityMismatch(
                field="adapter_sha256",
                reason="parent adapter bytes do not match the pinned digest",
            )
        from fusion_mlx.pool.execution_identity import ExecutionIdentity

        return ExecutionIdentity(
            model_id=requested_model_id,
            model_path=entry.model_path,
            snapshot_revision="rev-test",
            engine_generation=entry.generation,
            base_engine_generation=None,
            adapter_path=adapter_path,
            adapter_sha256=adapter_digest,
        )


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr("fusion_mlx.training.service.ADAPTER_BASE_DIR", tmp_path)
    return FineTuneService()


def _job(svc, model_id="m", dataset="/tmp/ds.jsonl", **cfg_kwargs):
    cfg = FineTuneConfig(**cfg_kwargs)
    return svc.create_job(model_id, dataset, cfg, "out-adapter")


# ---------------------------------------------------------------------------
# Step 1: config validation, alias rejection, distributed rejection
# ---------------------------------------------------------------------------


def test_expected_parent_digest_requires_init_adapter_path():
    cfg = FineTuneConfig(expected_init_adapter_sha256="a" * 64)
    with pytest.raises(ValueError, match="init_adapter_path"):
        cfg.validate()


def test_pinned_warm_start_requires_expected_parent_digest():
    cfg = FineTuneConfig(
        init_adapter_path="/tmp/parent", expected_model_path="/models/base"
    )
    with pytest.raises(ValueError, match="expected_init_adapter_sha256"):
        cfg.validate()


def test_expected_digest_must_be_hex():
    with pytest.raises(ValueError, match="expected_init_adapter_sha256"):
        FineTuneConfig(
            init_adapter_path="/tmp/parent",
            expected_init_adapter_sha256="not-hex",
        ).validate()


def test_unpinned_config_still_validates():
    FineTuneConfig().validate()


def test_parent_output_alias_rejected_before_training(tmp_path):
    parent = tmp_path / "adapter"
    parent.mkdir()
    payload = b"parent-must-survive"
    (parent / "adapters.safetensors").write_bytes(payload)
    cfg = FineTuneConfig(init_adapter_path=str(parent))
    with pytest.raises(
        ValueError, match="parent.*output|init_adapter_path.*adapter_path"
    ):
        _resume_adapter_weights(_FakeModel(), cfg, parent)
    assert (parent / "adapters.safetensors").read_bytes() == payload


def test_distributed_pinned_config_rejected_before_job_creation():
    from fastapi import HTTPException

    from fusion_mlx.admin.fine_tune_route import _validate_distributed_body

    body = {
        "model_id": "m",
        "nodes": [{"host": "10.0.0.1", "port": 45100, "dataset": "/ds"}],
        "config": {
            "init_adapter_path": "/tmp/parent",
            "expected_init_adapter_sha256": "a" * 64,
        },
    }
    with pytest.raises(HTTPException) as exc:
        _validate_distributed_body(body)
    assert exc.value.status_code == 409
    assert "execution_identity" in json.dumps(exc.value.detail)


def test_distributed_unpinned_config_still_accepted():
    from fusion_mlx.admin.fine_tune_route import _validate_distributed_body

    body = {
        "model_id": "m",
        "nodes": [{"host": "10.0.0.1", "port": 45100, "dataset": "/ds"}],
        "config": {},
    }
    model_id, config, nodes, port = _validate_distributed_body(body)
    assert model_id == "m"
    assert len(nodes) == 1


# ---------------------------------------------------------------------------
# Step 3: execution-boundary validation (process + thread)
# ---------------------------------------------------------------------------


class _BoundaryHarness:
    def __init__(self, svc, tmp_path):
        self.svc = svc
        self.tmp_path = tmp_path
        self.evict_calls = 0
        self.specs = []
        svc._engine_pool = None
        svc._evict_model = self._evict

    def _evict(self, model_id):
        self.evict_calls += 1

    def set_pool(self, entries):
        self.svc._engine_pool = _FakePool(entries)

    def install_spawn_writer(self, write_child=None):
        import fusion_mlx.training.proc as proc_mod

        harness = self

        def fake_spawn(spec, on_event, mem, on_started=None):
            harness.specs.append(spec)
            if write_child is not None:
                write_child(spec)
            return {"adapter_path": spec["adapter_path"]}

        self._orig_spawn = proc_mod.run_training_process
        proc_mod.run_training_process = fake_spawn

    def restore_spawn(self):
        import fusion_mlx.training.proc as proc_mod

        proc_mod.run_training_process = self._orig_spawn


def _pinned_kwargs(parent: Path, generation="gen-live", model_path="/models/base"):
    return {
        "init_adapter_path": str(parent),
        "expected_model_path": model_path,
        "expected_engine_generation": generation,
        "expected_init_adapter_sha256": _digest(PARENT_BYTES),
    }


def test_unloaded_base_fails_before_eviction(svc, tmp_path):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING
    harness.install_spawn_writer()
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert "engine_generation" in job.error or "resident" in job.error
    assert harness.evict_calls == 0
    assert harness.specs == []


def test_missing_parent_digest_fails_before_eviction(svc, tmp_path):
    parent = tmp_path / "empty-parent"
    parent.mkdir()
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING
    harness.install_spawn_writer()
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert harness.evict_calls == 0


def test_mismatched_model_path_fails_before_eviction(svc, tmp_path):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/other", "gen-live")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING
    harness.install_spawn_writer()
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert harness.evict_calls == 0


def test_mismatched_generation_fails_before_eviction(svc, tmp_path):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-stale")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING
    harness.install_spawn_writer()
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert harness.evict_calls == 0


def test_parent_rewritten_after_submission_detected(svc, tmp_path):
    parent = _write_parent(tmp_path)
    kwargs = _pinned_kwargs(parent)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    job = _job(svc, **kwargs)
    job.status = JobStatus.RUNNING
    # Rewrite the same-path parent AFTER the pinned expectation was fixed.
    (parent / "adapters.safetensors").write_bytes(b"rewritten-by-third-party")
    harness.install_spawn_writer()
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert harness.evict_calls == 0


def test_correct_resident_base_produces_source_identity(svc, tmp_path):
    parent = _write_parent(tmp_path)
    child = tmp_path / "child-out"
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING

    def _write_child(spec):
        out = Path(spec["adapter_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(CHILD_BYTES)

    harness.install_spawn_writer(write_child=_write_child)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.COMPLETED, job.error
    assert job.source_execution_identity["engine_generation"] == "gen-live"
    assert job.source_execution_identity["adapter_sha256"] == _digest(PARENT_BYTES)
    assert harness.evict_calls == 1
    assert harness.specs, "spec must reach the spawn boundary"
    spec = harness.specs[0]
    assert spec["source_execution_identity"]["adapter_sha256"] == _digest(PARENT_BYTES)


def test_legacy_warm_start_no_expectation_executes(svc, tmp_path):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    job = _job(svc, init_adapter_path=str(parent))
    job.status = JobStatus.RUNNING

    def _write_child(spec):
        out = Path(spec["adapter_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(CHILD_BYTES)

    harness.install_spawn_writer(write_child=_write_child)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.COMPLETED, job.error
    assert job.source_execution_identity is None
    assert harness.evict_calls == 1


def test_thread_mode_validates_before_evict(svc, tmp_path, monkeypatch):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-stale")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING

    def fake_core(**kwargs):
        raise AssertionError("training must not start on identity mismatch")

    monkeypatch.setattr("fusion_mlx.training.service.execute_training_core", fake_core)
    asyncio.run(svc._run_job(job))
    assert job.status == JobStatus.FAILED
    assert harness.evict_calls == 0


# ---------------------------------------------------------------------------
# Step 5: child file-only revalidation
# ---------------------------------------------------------------------------


def test_child_resume_digest_mismatch_raises_before_load(tmp_path):
    parent = _write_parent(tmp_path)
    cfg = FineTuneConfig(
        init_adapter_path=str(parent),
        expected_init_adapter_sha256=_digest(PARENT_BYTES),
    )
    # Same-path bytes replaced after submission.
    (parent / "adapters.safetensors").write_bytes(b"tampered")
    model = _FakeModel()
    with pytest.raises(Exception, match="adapter_sha256|digest"):
        _resume_adapter_weights(model, cfg, tmp_path / "out")
    assert model.load_calls == []


def test_child_resume_correct_digest_loads_parent(tmp_path):
    parent = _write_parent(tmp_path)
    cfg = FineTuneConfig(
        init_adapter_path=str(parent),
        expected_init_adapter_sha256=_digest(PARENT_BYTES),
    )
    model = _FakeModel()
    out = _resume_adapter_weights(model, cfg, tmp_path / "out")
    assert out is model
    assert len(model.load_calls) == 1
    path, strict = model.load_calls[0]
    assert path == str(parent / "adapters.safetensors")
    assert strict is False


def test_child_resume_without_expectation_unchanged(tmp_path):
    parent = _write_parent(tmp_path)
    cfg = FineTuneConfig(init_adapter_path=str(parent))
    model = _FakeModel()
    _resume_adapter_weights(model, cfg, tmp_path / "out")
    assert len(model.load_calls) == 1


# ---------------------------------------------------------------------------
# Step 7: completion evidence + recovery
# ---------------------------------------------------------------------------


def test_completed_job_records_source_and_child_identity(svc, tmp_path):
    parent = _write_parent(tmp_path)
    child = tmp_path / "child-out"
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING

    def _write_child(spec):
        out = Path(spec["adapter_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(CHILD_BYTES)

    harness.install_spawn_writer(write_child=_write_child)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.COMPLETED, job.error
    body = job.to_dict()
    assert body["source_execution_identity"]["adapter_sha256"] == _digest(PARENT_BYTES)
    assert body["child_adapter_identity"] == {
        "adapter_path": str(Path(job.adapter_path).resolve()),
        "adapter_sha256": _digest(CHILD_BYTES),
    }
    completed = [e for e in job.events if e.get("type") == "completed"]
    assert completed


def test_missing_child_output_fails_job(svc, tmp_path):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING
    harness.install_spawn_writer(write_child=None)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.FAILED
    assert not [e for e in job.events if e.get("type") == "completed"]
    assert job.child_adapter_identity is None


def test_child_bytes_differ_from_parent_ok(svc, tmp_path):
    parent = _write_parent(tmp_path)
    child = tmp_path / "child-out"
    harness = _BoundaryHarness(svc, tmp_path)
    job = _job(svc, init_adapter_path=str(parent))
    job.status = JobStatus.RUNNING

    def _write_child(spec):
        out = Path(spec["adapter_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(CHILD_BYTES)

    harness.install_spawn_writer(write_child=_write_child)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()
    assert job.status == JobStatus.COMPLETED, job.error


def test_recovery_preserves_identity_fields(svc, tmp_path, monkeypatch):
    parent = _write_parent(tmp_path)
    harness = _BoundaryHarness(svc, tmp_path)
    harness.set_pool({"m": _FakeEntry("/models/base", "gen-live")})
    child = tmp_path / "child-out"
    job = _job(svc, **_pinned_kwargs(parent))
    job.status = JobStatus.RUNNING

    def _write_child(spec):
        out = Path(spec["adapter_path"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(CHILD_BYTES)

    harness.install_spawn_writer(write_child=_write_child)
    try:
        asyncio.run(svc._run_job(job))
    finally:
        harness.restore_spawn()

    # Rehydrate from the persisted store exactly as a restart would.
    recovered = FineTuneService()
    loaded = recovered.get_job(job.job_id)
    assert loaded is not None
    assert loaded.source_execution_identity["adapter_sha256"] == _digest(PARENT_BYTES)
    assert loaded.child_adapter_identity["adapter_sha256"] == _digest(CHILD_BYTES)


def test_create_job_resolves_hf_repo_id_before_pool_lookup(monkeypatch):
    # The submit route must resolve HF repo ids to the canonical registry
    # key before get_entry, or every fine-tune submit for an HF-id request
    # 404s even with the model loaded (found by the #2018 real-model smoke).
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from fusion_mlx.admin import fine_tune_route
    from fusion_mlx.admin.auth import require_admin

    canonical = "mlx-community--Qwen3.5-0.8B-MLX-8bit"

    class _Entry:
        model_id = canonical
        model_type = "llm"
        model_path = "/models/x"

    class _Pool:
        def resolve_registry_key(self, model_id):
            return canonical

        def get_entry(self, model_id):
            return _Entry() if model_id == canonical else None

    captured = {}

    class _Svc:
        def create_job(self, **kw):
            captured.update(kw)
            return SimpleNamespace(to_dict=lambda: {"job_id": "j1", **kw})

        def start_processing(self):
            pass

    monkeypatch.setattr(fine_tune_route, "_get_engine_pool", lambda: _Pool())
    monkeypatch.setattr(fine_tune_route, "_get_service", lambda: _Svc())

    app = FastAPI()
    app.include_router(fine_tune_route._router, prefix="/admin")
    app.dependency_overrides[require_admin] = lambda: True
    client = TestClient(app)

    r = client.post(
        "/admin/api/fine-tune/jobs",
        json={
            "model_id": "mlx-community/Qwen3.5-0.8B-MLX-8bit",
            "dataset": "/tmp/ds.jsonl",
            "adapter_name": "smoke-alias",
            "config": {},
        },
    )
    assert r.status_code == 200, r.text
    assert captured["model_id"] == canonical
