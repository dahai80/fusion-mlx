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


def test_alias_entry_has_no_identity(pool, tmp_path):
    snapshot = tmp_path / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    pool.register_engine("real", _mock_engine(), model_path=str(snapshot))
    pool.register_engine("alias", _mock_engine(), model_path=str(snapshot), alias_of="real")
    with pytest.raises(ExecutionIdentityMismatch) as exc:
        pool.capture_execution_identity("alias")
    assert exc.value.status_code == 409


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
