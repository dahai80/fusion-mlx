# SPDX-License-Identifier: Apache-2.0
"""Tests for execution identity (#2018): resident engine descriptors,
generation lifecycle, expected-value validation, and leased capture."""

import hashlib
from unittest.mock import MagicMock

import pytest

from fusion_mlx.pool.engine_pool import EnginePool
from fusion_mlx.pool.execution_identity import (
    ExecutionIdentityMismatch,
    adapter_sha256,
    canonical_model_identity,
)


def _make_pool(ceiling: int | None = None, **kwargs) -> EnginePool:
    pool = EnginePool(**kwargs)
    if ceiling is None or ceiling <= 0:
        pool._get_final_ceiling = lambda: 0
    else:
        pool._get_final_ceiling = lambda c=int(ceiling): c
    return pool


def _mock_engine():
    eng = MagicMock(spec=["start", "stop", "safe_evict", "has_active_requests"])
    return eng


@pytest.fixture
def pool():
    return _make_pool(ceiling=10 * 1024**3)


def test_registered_unloaded_entry_has_no_identity(pool):
    pool.register_engine("registered", None, model_path="/tmp/nowhere")
    entry = pool.get_entry("registered")
    assert entry is not None
    assert entry.engine is None
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        pool.capture_execution_identity("registered")
    assert exc.value.field == "engine_generation"
    assert exc.value.status_code == 409
    assert exc.value.code == "execution_identity_mismatch"


def test_resident_descriptor_and_generation_lifecycle(pool, tmp_path):
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    engine = _mock_engine()
    pool.register_engine("model", engine, model_path=str(snapshot))
    first = pool.capture_execution_identity("model")
    assert first.model_id == "model"
    assert first.model_path == str(snapshot.resolve())
    assert first.snapshot_revision == "abc123"
    assert first.engine_generation
    first_generation = first.engine_generation
    pool.unregister_engine("model")
    with pytest.raises(ExecutionIdentityMismatch):
        pool.capture_execution_identity("model")
    pool.register_engine("model", _mock_engine(), model_path=str(snapshot))
    second = pool.capture_execution_identity("model")
    assert second.engine_generation != first_generation


def test_local_path_has_null_snapshot_revision(pool, tmp_path):
    local_dir = tmp_path / "plain-model"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}")
    pool.register_engine("local", _mock_engine(), model_path=str(local_dir))
    identity = pool.capture_execution_identity("local")
    assert identity.model_path == str(local_dir.resolve())
    assert identity.snapshot_revision is None


def test_alias_entry_capture_follows_canonical(pool, tmp_path):
    # Legacy adapter-bearing requests may arrive under an alias spelling
    # that shares the canonical resident engine. Capture follows alias_of
    # to the canonical entry instead of failing closed — an unpinned
    # legacy request must keep working (review I1; spec Goal 9).
    snapshot = tmp_path / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    pool.register_engine("real", _mock_engine(), model_path=str(snapshot))
    pool.register_engine(
        "alias", _mock_engine(), model_path=str(snapshot), alias_of="real"
    )
    identity = pool.capture_execution_identity("alias")
    assert identity.model_id == "real"
    assert identity.engine_generation == pool.get_entry("real").generation


def test_canonical_model_identity_snapshot_extraction(tmp_path):
    snapshot = tmp_path / "snapshots" / "deadbeef"
    snapshot.mkdir(parents=True)
    model_id, revision = canonical_model_identity(snapshot)
    assert model_id == str(snapshot.resolve())
    assert revision == "deadbeef"
    local_dir = tmp_path / "plain"
    local_dir.mkdir()
    model_id, revision = canonical_model_identity(local_dir)
    assert model_id == str(local_dir.resolve())
    assert revision is None


def test_adapter_sha256_matches_reference(tmp_path):
    adapter_file = tmp_path / "adapters.safetensors"
    payload = b"adapter-bytes" * 100000
    adapter_file.write_bytes(payload)
    assert adapter_sha256(str(tmp_path)) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(ExecutionIdentityMismatch):
        adapter_sha256(str(tmp_path / "missing-adapter-dir"))


def test_capture_expected_mismatches_rejected(pool, tmp_path):
    snapshot = tmp_path / "snapshots" / "revA"
    snapshot.mkdir(parents=True)
    pool.register_engine("pinned", _mock_engine(), model_path=str(snapshot))
    identity = pool.capture_execution_identity("pinned")
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    ok = ExpectedExecutionIdentity(
        expected_model_path=str(snapshot.resolve()),
        expected_snapshot_revision="revA",
        expected_engine_generation=identity.engine_generation,
    )
    assert pool.capture_execution_identity("pinned", expected=ok) == identity

    bad_path = ExpectedExecutionIdentity(
        expected_model_path="/other/path",
    )
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        pool.capture_execution_identity("pinned", expected=bad_path)
    assert exc.value.field == "model_path"

    bad_rev = ExpectedExecutionIdentity(
        expected_model_path=str(snapshot.resolve()),
        expected_snapshot_revision="revB",
    )
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        pool.capture_execution_identity("pinned", expected=bad_rev)
    assert exc.value.field == "snapshot_revision"

    bad_gen = ExpectedExecutionIdentity(
        expected_engine_generation="stale-generation",
    )
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        pool.capture_execution_identity("pinned", expected=bad_gen)
    assert exc.value.field == "engine_generation"

    bad_digest = ExpectedExecutionIdentity(expected_adapter_sha256="z" * 64)
    with pytest.raises(ExecutionIdentityMismatch):
        pool.capture_execution_identity("pinned", expected=bad_digest)


def test_identity_to_dict_exact_keys(pool, tmp_path):
    snapshot = tmp_path / "snapshots" / "revX"
    snapshot.mkdir(parents=True)
    pool.register_engine("keys", _mock_engine(), model_path=str(snapshot))
    identity = pool.capture_execution_identity("keys")
    assert set(identity.to_dict().keys()) == {
        "model_id",
        "model_path",
        "snapshot_revision",
        "engine_generation",
        "base_engine_generation",
        "adapter_path",
        "adapter_sha256",
    }


@pytest.mark.asyncio
async def test_get_engine_with_identity_success_holds_lease(pool, tmp_path):
    snapshot = tmp_path / "snapshots" / "revL"
    snapshot.mkdir(parents=True)
    engine = _mock_engine()
    pool.register_engine("leased", engine, model_path=str(snapshot))
    got_engine, identity = await pool.get_engine_with_identity("leased")
    assert got_engine is engine
    entry = pool.get_entry("leased")
    assert entry.engine is engine
    assert identity.engine_generation == entry.generation
    assert entry.in_use == 1
    await pool.release_engine("leased")
    assert entry.in_use == 0


@pytest.mark.asyncio
async def test_get_engine_with_identity_rejects_replaced_entry_and_releases(
    pool, tmp_path
):
    snapshot = tmp_path / "snapshots" / "revR"
    snapshot.mkdir(parents=True)
    engine = _mock_engine()
    pool.register_engine("race", engine, model_path=str(snapshot))
    original_capture = pool.capture_execution_identity

    def replace_then_fail(requested_model_id, **kwargs):
        entry = pool.get_entry(requested_model_id)
        assert entry is not None
        entry.engine = None
        entry.generation = ""
        raise ExecutionIdentityMismatch(
            field="engine_generation",
            reason="entry replaced between acquisition and capture",
        )

    pool.capture_execution_identity = replace_then_fail
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.get_engine_with_identity("race")
    assert exc.value.status_code == 409
    entry = pool.get_entry("race")
    assert entry.in_use == 0
    pool.capture_execution_identity = original_capture


def _adapter_dir(tmp_path, payload: bytes):
    (tmp_path / "adapter_config.json").write_text("{}")
    (tmp_path / "adapters.safetensors").write_bytes(payload)
    return str(tmp_path)


class _FakeWeight:
    def __init__(self):
        self.nbytes = 4


@pytest.fixture
def adapter_pool(monkeypatch):
    monkeypatch.setattr(
        "fusion_mlx.adapter.pool.mx.load",
        lambda path: {"w": _FakeWeight()},
    )
    monkeypatch.setattr("fusion_mlx.adapter.pool.mx.eval", lambda *values: None)
    from fusion_mlx.adapter.pool import AdapterPool

    return AdapterPool()


@pytest.mark.asyncio
async def test_cached_same_path_rewrite_rejects_old_digest(adapter_pool, tmp_path):
    first = b"adapter-a"
    adapter_dir = _adapter_dir(tmp_path, first)
    old_digest = hashlib.sha256(first).hexdigest()
    loaded = await adapter_pool.get_adapter("base", adapter_dir)
    assert loaded.adapter_sha256 == old_digest
    (tmp_path / "adapters.safetensors").write_bytes(b"adapter-b")
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await adapter_pool.get_adapter(
            "base", adapter_dir, expected_adapter_sha256=old_digest
        )
    assert exc.value.field == "adapter_sha256"


@pytest.mark.asyncio
async def test_matching_digest_cache_hit_succeeds(adapter_pool, tmp_path):
    payload = b"adapter-good"
    adapter_dir = _adapter_dir(tmp_path, payload)
    digest = hashlib.sha256(payload).hexdigest()
    first = await adapter_pool.get_adapter("base", adapter_dir)
    again = await adapter_pool.get_adapter(
        "base", adapter_dir, expected_adapter_sha256=digest
    )
    assert again is first


@pytest.mark.asyncio
async def test_malformed_expected_digest_rejected(adapter_pool, tmp_path):
    adapter_dir = _adapter_dir(tmp_path, b"adapter-x")
    with pytest.raises(ExecutionIdentityMismatch):
        await adapter_pool.get_adapter(
            "base", adapter_dir, expected_adapter_sha256="NOTHEX"
        )


@pytest.mark.asyncio
async def test_legacy_get_adapter_without_expectation_unchanged(adapter_pool, tmp_path):
    adapter_dir = _adapter_dir(tmp_path, b"adapter-legacy")
    loaded = await adapter_pool.get_adapter("base", adapter_dir)
    (tmp_path / "adapters.safetensors").write_bytes(b"rewritten")
    cached = adapter_pool.get("base", adapter_dir)
    assert cached is loaded


def _register_base_and_derived(pool, tmp_path, adapter_dir, payload):
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    base_engine = _mock_engine()
    derived_engine = _mock_engine()
    pool.register_engine("base", base_engine, model_path=str(model_dir))
    derived_key = pool._adapter_key("base", adapter_dir)
    pool.register_engine(derived_key, derived_engine, model_path=str(model_dir))
    derived_entry = pool.get_entry(derived_key)
    derived_entry.base_model_id = "base"
    derived_entry.adapter_path = adapter_dir
    return base_engine, derived_engine, derived_key


@pytest.mark.asyncio
async def test_derived_expected_adapter_mismatch_rejects_before_generation(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"derived-weights"
    adapter_dir = _adapter_dir(tmp_path / "ad" if False else tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    base_engine, derived_engine, derived_key = _register_base_and_derived(
        pool, tmp_path, adapter_dir, payload
    )
    old_digest = hashlib.sha256(payload).hexdigest()
    (tmp_path / "adapters.safetensors").write_bytes(b"tampered")
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.get_engine_with_identity(
            "base",
            adapter_path=adapter_dir,
            expected=ExpectedExecutionIdentity(expected_adapter_sha256=old_digest),
        )
    assert exc.value.field == "adapter_sha256"
    assert pool.get_entry(derived_key).in_use == 0


@pytest.mark.asyncio
async def test_derived_expected_identity_returns_actual_adapter_digest(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"derived-weights-ok"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    base_engine, derived_engine, derived_key = _register_base_and_derived(
        pool, tmp_path, adapter_dir, payload
    )
    digest = hashlib.sha256(payload).hexdigest()
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    engine, identity = await pool.get_engine_with_identity(
        "base",
        adapter_path=adapter_dir,
        expected=ExpectedExecutionIdentity(expected_adapter_sha256=digest),
    )
    assert engine is derived_engine
    assert identity.adapter_sha256 == digest
    base_entry = pool.get_entry("base")
    assert identity.base_engine_generation == base_entry.generation
    await pool.release_engine("base", adapter_path=adapter_dir)


class _FakeSwap:
    instances = []

    def __init__(self, model, adapter_path):
        self.model = model
        self.adapter_path = adapter_path
        self.applied = 0
        self.restored = 0
        _FakeSwap.instances.append(self)

    def apply(self):
        self.applied += 1

    def restore(self):
        self.restored += 1


@pytest.mark.asyncio
async def test_inplace_mismatch_rejected_before_swap(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"inplace-weights"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._inplace_swap = True
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    engine = _mock_engine()
    engine._model = object()
    pool.register_engine("base", engine, model_path=str(model_dir))
    _FakeSwap.instances = []
    monkeypatch.setattr("fusion_mlx.adapter.weight_swap.InPlaceLoRASwap", _FakeSwap)
    old_digest = hashlib.sha256(payload).hexdigest()
    (tmp_path / "adapters.safetensors").write_bytes(b"tampered-inplace")
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    with pytest.raises(ExecutionIdentityMismatch):
        await pool.get_engine_with_identity(
            "base",
            adapter_path=adapter_dir,
            expected=ExpectedExecutionIdentity(expected_adapter_sha256=old_digest),
        )
    assert all(s.applied == 0 for s in _FakeSwap.instances)
    assert pool.get_entry("base").in_use == 0


@pytest.mark.asyncio
async def test_inplace_identity_captured_before_swap_unlock(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"inplace-weights-ok"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._inplace_swap = True
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    engine = _mock_engine()
    engine._model = object()
    pool.register_engine("base", engine, model_path=str(model_dir))
    _FakeSwap.instances = []
    monkeypatch.setattr("fusion_mlx.adapter.weight_swap.InPlaceLoRASwap", _FakeSwap)
    digest = hashlib.sha256(payload).hexdigest()
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    got_engine, identity = await pool.get_engine_with_identity(
        "base",
        adapter_path=adapter_dir,
        expected=ExpectedExecutionIdentity(expected_adapter_sha256=digest),
    )
    assert got_engine is engine
    assert identity.adapter_sha256 == digest
    assert identity.engine_generation == pool.get_entry("base").generation
    assert len(_FakeSwap.instances) == 1
    assert _FakeSwap.instances[0].applied == 1
    assert pool.get_entry("base").in_use == 1
    await pool.release_engine("base", adapter_path=adapter_dir)


@pytest.mark.asyncio
async def test_inplace_swap_targets_vlm_engine_model(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"inplace-weights-vlm"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._inplace_swap = True
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    engine = _mock_engine()
    engine._vlm_model = object()
    pool.register_engine("base", engine, model_path=str(model_dir))
    _FakeSwap.instances = []
    monkeypatch.setattr("fusion_mlx.adapter.weight_swap.InPlaceLoRASwap", _FakeSwap)
    digest = hashlib.sha256(payload).hexdigest()
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    got_engine, identity = await pool.get_engine_with_identity(
        "base",
        adapter_path=adapter_dir,
        expected=ExpectedExecutionIdentity(expected_adapter_sha256=digest),
    )
    assert got_engine is engine
    assert identity.adapter_sha256 == digest
    assert len(_FakeSwap.instances) == 1
    assert _FakeSwap.instances[0].applied == 1
    await pool.release_engine("base", adapter_path=adapter_dir)


@pytest.mark.asyncio
async def test_inplace_generation_pin_served_from_base_entry(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"inplace-weights-gen"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._inplace_swap = True
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    engine = _mock_engine()
    engine._model = object()
    pool.register_engine("base", engine, model_path=str(model_dir))
    _FakeSwap.instances = []
    monkeypatch.setattr("fusion_mlx.adapter.weight_swap.InPlaceLoRASwap", _FakeSwap)
    digest = hashlib.sha256(payload).hexdigest()
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    expected = ExpectedExecutionIdentity(
        expected_engine_generation=pool.get_entry("base").generation,
        expected_adapter_sha256=digest,
    )
    got_engine, identity = await pool.get_engine_with_identity(
        "base",
        adapter_path=adapter_dir,
        expected=expected,
    )
    assert got_engine is engine
    assert identity.engine_generation == pool.get_entry("base").generation
    assert identity.adapter_sha256 == digest
    await pool.release_engine("base", adapter_path=adapter_dir)


@pytest.mark.asyncio
async def test_verified_load_requires_resident_base(pool, tmp_path):
    adapter_dir = _adapter_dir(tmp_path, b"payload")
    from fusion_mlx.pool.execution_identity import ExecutionIdentityMismatch as M

    with pytest.raises(M) as exc:
        await pool.load_adapter_with_identity(
            "ghost", adapter_dir, hashlib.sha256(b"payload").hexdigest()
        )
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_verified_load_mismatch_fails_before_eviction(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    adapter_dir = _adapter_dir(tmp_path, b"resident-payload")
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    await adapter_pool.get_adapter("base", adapter_dir)
    stale = hashlib.sha256(b"different").hexdigest()
    with pytest.raises(ExecutionIdentityMismatch):
        await pool.load_adapter_with_identity("base", adapter_dir, stale)
    assert adapter_pool.get("base", adapter_dir) is not None


@pytest.mark.asyncio
async def test_verified_load_active_lease_refused(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    adapter_dir = _adapter_dir(tmp_path, b"leased-payload")
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    pool.get_entry("base").in_use = 1
    digest = hashlib.sha256(b"leased-payload").hexdigest()
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.load_adapter_with_identity("base", adapter_dir, digest, reload=True)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_verified_load_matching_resident_still_refused_on_lease(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"resident-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    digest = hashlib.sha256(payload).hexdigest()
    await adapter_pool.get_adapter("base", adapter_dir, expected_adapter_sha256=digest)
    pool.get_entry("base").in_use = 1
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.load_adapter_with_identity("base", adapter_dir, digest, reload=True)
    assert exc.value.status_code == 409
    assert pool.get_entry("base").in_use == 1


@pytest.mark.asyncio
async def test_verified_load_idle_reload_replaces_stale(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"fresh-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    await adapter_pool.get_adapter("base", adapter_dir)
    (tmp_path / "adapters.safetensors").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    identity = await pool.load_adapter_with_identity(
        "base", adapter_dir, digest, reload=True
    )
    assert identity.adapter_sha256 == digest
    assert identity.model_id == "base"
    assert identity.engine_generation == pool.get_entry("base").generation


@pytest.mark.asyncio
async def test_verified_load_no_reload_stale_refused(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    adapter_dir = _adapter_dir(tmp_path, b"stale-payload")
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    await adapter_pool.get_adapter("base", adapter_dir)
    (tmp_path / "adapters.safetensors").write_bytes(b"rewritten-payload")
    stale = hashlib.sha256(b"stale-payload").hexdigest()
    with pytest.raises(ExecutionIdentityMismatch):
        await pool.load_adapter_with_identity("base", adapter_dir, stale, reload=False)


def _load_route_app(monkeypatch, pool):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import fusion_mlx.admin.adapter_pool_route as route_mod
    from fusion_mlx.admin.adapter_pool_route import router
    from fusion_mlx.admin.auth import require_admin

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_admin] = lambda: True
    monkeypatch.setattr(route_mod, "_get_engine_pool", lambda: pool)
    return TestClient(app)


@pytest.mark.asyncio
async def test_admin_load_endpoint_returns_identity(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"endpoint-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    digest = hashlib.sha256(payload).hexdigest()
    client = _load_route_app(monkeypatch, pool)
    response = client.post(
        "/api/adapters/load",
        json={
            "base_model_id": "base",
            "adapter_path": adapter_dir,
            "expected_adapter_sha256": digest,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["execution_identity"]["adapter_sha256"] == digest


@pytest.mark.asyncio
async def test_admin_load_endpoint_mismatch_is_409(
    pool, adapter_pool, tmp_path, monkeypatch
):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    adapter_dir = _adapter_dir(tmp_path, b"endpoint-payload")
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    client = _load_route_app(monkeypatch, pool)
    response = client.post(
        "/api/adapters/load",
        json={
            "base_model_id": "base",
            "adapter_path": adapter_dir,
            "expected_adapter_sha256": "a" * 64,
        },
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["error"]["code"] == "execution_identity_mismatch"


@pytest.mark.asyncio
async def test_pinned_generation_unloaded_model_fails_without_load(pool, tmp_path):
    model_dir = tmp_path / "reg-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("m", _mock_engine(), model_path=str(model_dir))
    entry = pool.get_entry("m")
    entry.engine = None
    entry.generation = ""
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.get_engine_with_identity(
            "m",
            expected=ExpectedExecutionIdentity(expected_engine_generation="gen-x"),
        )
    assert exc.value.field == "engine_generation"
    assert pool.get_entry("m").engine is None


@pytest.mark.asyncio
async def test_hf_repo_id_resolved_before_identity_capture(pool, tmp_path):
    # #2018 smoke finding: get_engine resolves HF repo ids to the canonical
    # registry key internally; get_engine_with_identity must capture identity
    # under the same resolved id or the entry lookup misses on a cold request.
    model_dir = tmp_path / "hf-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("canonical-name", _mock_engine(), model_path=str(model_dir))
    entry = pool.get_entry("canonical-name")
    entry.generation = "gen-hf"

    async def _fake_register(model_id):
        return model_id

    pool._ensure_local_path_registered = _fake_register
    pool._resolve_hf_repo_id = lambda model_id, log_level=20: "canonical-name"

    engine, identity = await pool.get_engine_with_identity("mlx-community/HF-Name")
    assert engine is entry.engine
    assert identity.engine_generation == "gen-hf"


@pytest.mark.asyncio
async def test_verified_load_resolves_hf_repo_id(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # #2018 smoke finding: the live-base check must address the entry by the
    # resolved registry key, not the raw HF repo id the caller sent.
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    adapter_dir = _adapter_dir(tmp_path, b"hf-payload")
    model_dir = tmp_path / "hf-base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("canonical-name", _mock_engine(), model_path=str(model_dir))
    pool._adapter_delta_pool = adapter_pool

    async def _fake_register(model_id):
        return model_id

    pool._ensure_local_path_registered = _fake_register
    pool._resolve_hf_repo_id = lambda model_id, log_level=20: "canonical-name"

    identity = await pool.load_adapter_with_identity(
        "mlx-community/HF-Name",
        adapter_dir,
        hashlib.sha256(b"hf-payload").hexdigest(),
    )
    assert identity.adapter_sha256 == hashlib.sha256(b"hf-payload").hexdigest()
    assert identity.engine_generation == pool.get_entry("canonical-name").generation


@pytest.mark.asyncio
async def test_verified_load_lazy_inits_staged_pool(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # #2018 smoke finding: on a fresh boot _adapter_delta_pool is None and
    # verified load crashed with AttributeError (HTTP 500). It must lazily
    # create the staged pool like prefetch_adapter does.
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    # adapter_pool fixture patches fusion_mlx.adapter.pool.mx.load, so the
    # lazily-created staged pool reads the stub weights, not safetensors.
    adapter_dir = _adapter_dir(tmp_path, b"cold-payload")
    model_dir = tmp_path / "cold-base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    assert pool._adapter_delta_pool is None

    identity = await pool.load_adapter_with_identity(
        "base", adapter_dir, hashlib.sha256(b"cold-payload").hexdigest()
    )
    assert pool._adapter_delta_pool is not None
    assert identity.adapter_sha256 == hashlib.sha256(b"cold-payload").hexdigest()


@pytest.mark.asyncio
async def test_verified_reload_rechecks_derived_lease_in_lock(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # A lease acquired on the derived entry between the outer lease check
    # and the swap lock must be seen: the in-lock path re-resolves the
    # derived entry and refuses eviction while it is in use (review I3).
    import types

    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"racy-derived-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    derived_key = pool._adapter_key("base", str(adapter_dir))
    pool.register_engine(derived_key, _mock_engine(), model_path=str(model_dir))
    pool.get_entry(derived_key).in_use = 1
    digest = hashlib.sha256(payload).hexdigest()

    real_get_entry = pool.get_entry
    seen = {"first": False}
    stale_snapshot = types.SimpleNamespace(
        in_use=0, engine=object(), generation="stale"
    )

    def spy_get_entry(key):
        if key == derived_key and not seen["first"]:
            seen["first"] = True
            return stale_snapshot
        return real_get_entry(key)

    monkeypatch.setattr(pool, "get_entry", spy_get_entry)

    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.load_adapter_with_identity(
            "base", str(adapter_dir), digest, reload=True
        )
    assert exc.value.status_code == 409
    assert pool.get_entry(derived_key) is not None
    assert pool.get_entry(derived_key).in_use == 1


@pytest.mark.asyncio
async def test_path_revision_pin_refuted_before_lazy_load(pool, tmp_path):
    # A registered-but-unloaded entry whose path/revision already
    # disagrees with the pin must 409 BEFORE get_engine lazily loads the
    # wrong model (review I4; spec Review Focus item 2).
    model_dir = tmp_path / "reg-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("m", _mock_engine(), model_path=str(model_dir))
    entry = pool.get_entry("m")
    entry.engine = None
    entry.generation = ""
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    wrong_dir = tmp_path / "other-model"
    wrong_dir.mkdir()

    async def _no_load(*args, **kwargs):
        raise AssertionError("lazy load must not run for a refutable pin")

    monkey_target = "get_engine"
    original = getattr(pool, monkey_target)

    async def spy(*args, **kwargs):
        await _no_load()

    pool.get_engine = spy
    try:
        with pytest.raises(ExecutionIdentityMismatch) as exc:
            await pool.get_engine_with_identity(
                "m",
                expected=ExpectedExecutionIdentity(expected_model_path=str(wrong_dir)),
            )
        assert exc.value.field == "model_path"
        with pytest.raises(ExecutionIdentityMismatch) as exc2:
            await pool.get_engine_with_identity(
                "m",
                expected=ExpectedExecutionIdentity(
                    expected_snapshot_revision="deadbeef"
                ),
            )
        assert exc2.value.field == "snapshot_revision"
    finally:
        pool.get_engine = original
    assert pool.get_entry("m").engine is None


@pytest.mark.asyncio
async def test_derived_loaded_digest_refutes_ab_a_rewrite(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # Derived engines store the digest of the bytes their weights were
    # built from. If the file is rewritten B then back to A, a pin on A
    # must 409 because the engine executes B — the current-file hash
    # alone would bless the request (review I2).
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload_b = b"loaded-weights-b"
    adapter_dir = _adapter_dir(tmp_path, payload_b)
    pool._adapter_delta_pool = adapter_pool
    base_engine, derived_engine, derived_key = _register_base_and_derived(
        pool, tmp_path, adapter_dir, payload_b
    )
    pool.get_entry(derived_key).adapter_sha256_loaded = hashlib.sha256(
        payload_b
    ).hexdigest()
    payload_a = b"current-file-a"
    (tmp_path / "adapters.safetensors").write_bytes(payload_a)
    digest_a = hashlib.sha256(payload_a).hexdigest()
    from fusion_mlx.pool.execution_identity import ExpectedExecutionIdentity

    with pytest.raises(ExecutionIdentityMismatch) as exc:
        await pool.get_engine_with_identity(
            "base",
            adapter_path=adapter_dir,
            expected=ExpectedExecutionIdentity(expected_adapter_sha256=digest_a),
        )
    assert exc.value.field == "adapter_sha256"
    assert pool.get_entry(derived_key).in_use == 0


@pytest.mark.asyncio
async def test_symlinked_adapter_path_captures_derived_identity(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # Adapter paths must be normalized before entry keying. On macOS /tmp
    # is a symlink to /private/tmp: a request spelling the symlink creates
    # lookups under a different key than the entry get_engine created, so
    # capture fell back to the base entry and 409'd every adapter-bearing
    # pinned chat with "engine was replaced".
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"symlink-weights"
    real_dir = tmp_path / "real-adapter"
    real_dir.mkdir()
    (real_dir / "adapters.safetensors").write_bytes(payload)
    link_dir = tmp_path / "link-adapter"
    link_dir.symlink_to(real_dir)
    pool._adapter_delta_pool = adapter_pool
    _base_engine, derived_engine, derived_key = _register_base_and_derived(
        pool, tmp_path, real_dir, payload
    )
    engine, identity = await pool.get_engine_with_identity(
        "base", adapter_path=str(link_dir)
    )
    assert engine is derived_engine
    assert identity.adapter_sha256 == hashlib.sha256(payload).hexdigest()
    assert identity.model_id == "base"
    # Success keeps the lease for the caller; release must address the
    # derived entry under the same normalized spelling.
    await pool.release_engine("base", adapter_path=str(link_dir))
    assert pool.get_entry(derived_key).in_use == 0


@pytest.mark.asyncio
async def test_admin_load_malformed_digest_is_422(pool, monkeypatch):
    # M1 (#2018 review): a syntactically invalid digest is a malformed
    # request, not an identity conflict. Pydantic pattern validation must
    # reject it with 422 before the pool ever sees it.
    import fusion_mlx.admin.adapter_pool_route as route_mod

    called = {"pool": False}

    class _GuardPool:
        def load_adapter_with_identity(self, *args, **kwargs):
            called["pool"] = True
            raise AssertionError("pool must not be reached for malformed input")

    monkeypatch.setattr(route_mod, "_get_engine_pool", lambda: _GuardPool())
    client = _load_route_app(monkeypatch, _GuardPool())
    response = client.post(
        "/api/adapters/load",
        json={
            "base_model_id": "base",
            "adapter_path": "/tmp/adapter",
            "expected_adapter_sha256": "not-hex",
        },
    )
    assert response.status_code == 422
    assert called["pool"] is False


@pytest.mark.asyncio
async def test_verified_load_pre_swap_hash_runs_off_event_loop(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # M2 (#2018 review): the full-file sha256 before a verified reload is
    # blocking I/O+CPU on potentially large adapters; it must run in a
    # worker thread, not on the event loop. The FIRST adapter_sha256 call
    # in the flow is the pre-swap digest check, so its thread is the
    # observable.
    import threading

    import fusion_mlx.pool.engine_pool as pool_mod

    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    real_hash = pool_mod.adapter_sha256
    first_flags = []

    def _spy(path):
        first_flags.append(threading.current_thread() is threading.main_thread())
        return real_hash(path)

    monkeypatch.setattr(pool_mod, "adapter_sha256", _spy)
    payload = b"offloop-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    digest = hashlib.sha256(payload).hexdigest()
    await pool.load_adapter_with_identity("base", adapter_dir, digest, reload=True)
    assert first_flags, "pre-swap digest check never ran"
    assert first_flags[0] is False


@pytest.mark.asyncio
async def test_verified_load_resident_hit_captures_under_swap_lock(
    pool, adapter_pool, tmp_path, monkeypatch
):
    # M3 (#2018 review): the resident-cache early return captured identity
    # OUTSIDE the swap lock, so a concurrent reload for the same base could
    # interleave between the resident check and the capture. The capture on
    # the early-return path must observe the swap lock held.
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    payload = b"resident-hit-payload"
    adapter_dir = _adapter_dir(tmp_path, payload)
    pool._adapter_delta_pool = adapter_pool
    model_dir = tmp_path / "base-model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text("{}")
    pool.register_engine("base", _mock_engine(), model_path=str(model_dir))
    await adapter_pool.get_adapter("base", adapter_dir)
    digest = hashlib.sha256(payload).hexdigest()
    real_capture = pool.capture_execution_identity
    lock_states = []

    def _spy_capture(*args, **kwargs):
        lock_states.append(pool._swap_lock("base").locked())
        return real_capture(*args, **kwargs)

    pool.capture_execution_identity = _spy_capture
    identity = await pool.load_adapter_with_identity(
        "base", adapter_dir, digest, reload=True
    )
    assert identity.adapter_sha256 == digest
    assert lock_states == [True]
