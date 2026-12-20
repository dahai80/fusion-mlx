# Issue #2018: warm-start SFT validates parent adapter content identity and
# base engine identity; the parent adapter cannot be overwritten by its child.
from unittest.mock import MagicMock

import pytest

from fusion_mlx.training.service import (
    FineTuneConfig,
    FineTuneService,
    _resume_adapter_weights,
)


def _service() -> FineTuneService:
    return FineTuneService()


def test_create_job_rejects_parent_as_output_path():
    from fusion_mlx.training.service import ADAPTER_BASE_DIR

    service = _service()
    parent = str(ADAPTER_BASE_DIR / "m" / "parent-adapter")
    with pytest.raises(ValueError, match="output adapter path"):
        service.create_job(
            "m",
            "dataset",
            config=FineTuneConfig(init_adapter_path=parent),
            adapter_name="parent-adapter",
        )


def test_create_job_accepts_distinct_output_path(tmp_path):
    service = _service()
    parent = tmp_path / "parent-adapter"
    parent.mkdir()
    job = service.create_job(
        "m",
        "dataset",
        config=FineTuneConfig(init_adapter_path=str(parent)),
        adapter_name="child-adapter",
    )
    assert job.adapter_path.endswith("child-adapter")


def test_create_job_records_base_engine_identity(tmp_path):
    service = _service()
    identity = {
        "model_id": "m",
        "resolved_model_path": "/models/m",
        "snapshot_revision": "abc",
        "engine_generation": 2,
        "adapter_path": None,
        "adapter_sha256": None,
    }
    pool = MagicMock()
    pool.get_engine_identity.return_value = identity
    service.set_engine_pool(pool)
    job = service.create_job("m", "dataset")
    assert job.base_engine_identity == identity


def test_create_job_identity_none_when_model_not_resident(tmp_path):
    service = _service()
    pool = MagicMock()
    pool.get_engine_identity.return_value = None
    service.set_engine_pool(pool)
    job = service.create_job("m", "dataset")
    assert job.base_engine_identity is None


def test_resume_rejects_inplace_overwrite(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "adapters.safetensors").write_bytes(b"parent")
    model = MagicMock()
    cfg = FineTuneConfig(init_adapter_path=str(output_dir))
    with pytest.raises(ValueError, match="would overwrite"):
        _resume_adapter_weights(model, cfg, output_dir)


def test_resume_loads_parent_and_reports_identity(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "adapters.safetensors").write_bytes(b"parent-weights")
    model = MagicMock()
    cfg = FineTuneConfig(init_adapter_path=str(parent))
    result = _resume_adapter_weights(model, cfg, tmp_path / "out")
    assert result is model
    model.load_weights.assert_called_once()


def test_resume_missing_parent_weights_raises(tmp_path):
    parent = tmp_path / "empty-parent"
    parent.mkdir()
    model = MagicMock()
    cfg = FineTuneConfig(init_adapter_path=str(parent))
    with pytest.raises(ValueError, match="no adapters.safetensors"):
        _resume_adapter_weights(model, cfg, tmp_path / "out")
