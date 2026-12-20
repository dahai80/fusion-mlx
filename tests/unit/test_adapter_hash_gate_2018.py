# Issue #2018: expected-SHA gate on engine acquire + identity echo helper.
import hashlib
from unittest.mock import MagicMock

import pytest

from fusion_mlx.exceptions import (
    AdapterIdentityMismatchError,
    ModelNotFoundError,
)
from fusion_mlx.pool.engine_pool import EnginePool


def _adapter_dir(tmp_path, payload: bytes):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text("{}")
    (adapter_dir / "adapters.safetensors").write_bytes(payload)
    return adapter_dir


@pytest.fixture
def allow_env(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_LORA_ALLOWED_DIRS", str(tmp_path))
    return tmp_path


def _pool(tmp_path):
    pool = EnginePool()
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    pool._register_entry("base", str(model_dir), "llm", "batched")
    return pool


@pytest.mark.asyncio
async def test_mismatched_expected_sha_rejected_before_load(
    tmp_path, allow_env, monkeypatch
):
    adapter_dir = _adapter_dir(tmp_path, b"actual")
    pool = _pool(tmp_path)
    load_spy = MagicMock()
    monkeypatch.setattr(pool, "_load_engine", load_spy)
    with pytest.raises(AdapterIdentityMismatchError):
        await pool.get_engine(
            "base",
            adapter_path=str(adapter_dir),
            expected_adapter_sha256="f" * 64,
        )
    load_spy.assert_not_called()


@pytest.mark.asyncio
async def test_matching_expected_sha_passes_gate(tmp_path, allow_env, monkeypatch):
    adapter_dir = _adapter_dir(tmp_path, b"actual")
    pool = _pool(tmp_path)
    load_spy = MagicMock(side_effect=ModelNotFoundError("base"))
    monkeypatch.setattr(pool, "_load_engine", load_spy)
    with pytest.raises(ModelNotFoundError):
        # Gets past the hash gate (good hash) and fails at the stubbed load,
        # proving the gate did not reject the matching hash.
        await pool.get_engine(
            "base",
            adapter_path=str(adapter_dir),
            expected_adapter_sha256=hashlib.sha256(b"actual").hexdigest(),
        )
    load_spy.assert_called_once()


@pytest.mark.asyncio
async def test_missing_adapter_file_fails_closed(tmp_path, allow_env):
    adapter_dir = tmp_path / "empty-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}")
    pool = _pool(tmp_path)
    with pytest.raises(AdapterIdentityMismatchError):
        await pool.get_engine(
            "base",
            adapter_path=str(adapter_dir),
            expected_adapter_sha256="a" * 64,
        )


def test_get_engine_identity_reflects_entry(tmp_path):
    pool = EnginePool()
    model_dir = tmp_path / "base"
    model_dir.mkdir()
    pool._register_entry(
        "base",
        str(model_dir),
        "llm",
        "batched",
        engine=MagicMock(),
        estimated_size=1,
    )
    identity = pool.get_engine_identity("base")
    assert identity is not None
    assert identity["engine_generation"] == 1
    assert identity["resolved_model_path"] == str(model_dir)

    adapter_dir = _adapter_dir(tmp_path, b"delta")
    entry = pool.get_entry("base")
    entry.adapter_path = str(adapter_dir)
    entry.adapter_sha256 = hashlib.sha256(b"delta").hexdigest()
    identity = pool.get_engine_identity("base")
    assert identity["adapter_sha256"] == hashlib.sha256(b"delta").hexdigest()
    assert identity["adapter_path"] == str(adapter_dir)


def test_get_engine_identity_none_for_unloaded():
    pool = EnginePool()
    assert pool.get_engine_identity("ghost") is None


def test_response_model_accepts_engine_identity_echo():
    from fusion_mlx.api.openai_models import ChatCompletionResponse, Usage

    resp = ChatCompletionResponse(
        model="m",
        choices=[],
        usage=Usage(),
        engine_identity={
            "model_id": "m",
            "resolved_model_path": "/models/m",
            "snapshot_revision": None,
            "engine_generation": 1,
            "adapter_path": None,
            "adapter_sha256": None,
        },
    )
    assert resp.engine_identity.engine_generation == 1


def test_attach_engine_identity_injects_into_dict(monkeypatch):
    from fusion_mlx.api.openai import _common

    identity = {
        "model_id": "m",
        "resolved_model_path": "/models/m",
        "snapshot_revision": None,
        "engine_generation": 3,
        "adapter_path": None,
        "adapter_sha256": None,
    }
    monkeypatch.setattr(
        _common,
        "_pool",
        MagicMock(get_engine_identity=MagicMock(return_value=identity)),
    )
    resp_dict = {"model": "m"}
    _common._attach_engine_identity(resp_dict, "m")
    assert resp_dict["engine_identity"]["engine_generation"] == 3


def test_attach_engine_identity_skips_when_unresident(monkeypatch):
    from fusion_mlx.api.openai import _common

    monkeypatch.setattr(
        _common,
        "_pool",
        MagicMock(get_engine_identity=MagicMock(return_value=None)),
    )
    resp_dict = {"model": "m"}
    _common._attach_engine_identity(resp_dict, "m")
    assert "engine_identity" not in resp_dict
