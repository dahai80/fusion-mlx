# SPDX-License-Identifier: Apache-2.0
# Deleting a library model must work for every layout discovery registers.
# Regression: the Models screen trash button did nothing for models stored as
# HF Hub cache entries (models--Org--Name) or as symlinks, because
# DELETE /admin/api/hf/models/{id} only knew flat and org-folder layouts.

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import fusion_mlx.admin.hf_download as hf_download


def _write_model(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text('{"architectures": ["Qwen2ForCausalLM"]}')
    (path / "model.safetensors").write_bytes(b"x" * 8)
    return path


def _write_hf_cache_entry(model_dir: Path, org: str, name: str) -> Path:
    entry = model_dir / f"models--{org}--{name}"
    snapshot = entry / "snapshots" / "abc123"
    _write_model(snapshot)
    (entry / "refs").mkdir()
    (entry / "refs" / "main").write_text("abc123")
    (entry / "blobs").mkdir()
    (entry / "blobs" / "deadbeef").write_bytes(b"y" * 8)
    return entry


@pytest.fixture
def env(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    pool = MagicMock()
    pool.get_loaded_model_ids.return_value = []
    pool.unload_engine_async = AsyncMock()
    pool.remove_entry = AsyncMock()
    pool.discover_models_async = AsyncMock()
    mgr = MagicMock()
    mgr.get_pinned_model_ids.return_value = []
    monkeypatch.setattr(hf_download, "_get_model_dirs", lambda: [model_dir])
    monkeypatch.setattr(hf_download, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(hf_download, "_get_settings_manager", lambda: mgr)
    return model_dir, pool, mgr


@pytest.mark.asyncio
async def test_delete_flat_model(env):
    model_dir, pool, mgr = env
    target = _write_model(model_dir / "Qwen3-0.6B-4bit")
    result = await hf_download.delete_hf_model("Qwen3-0.6B-4bit", is_admin=True)
    assert result["success"] is True
    assert not target.exists()
    pool.remove_entry.assert_awaited_once_with("Qwen3-0.6B-4bit")
    mgr.delete_settings.assert_called_once_with("Qwen3-0.6B-4bit")


@pytest.mark.asyncio
async def test_delete_org_folder_model_drops_empty_org(env):
    model_dir, _, _ = env
    target = _write_model(model_dir / "mlx-community" / "Qwen3.5-0.8B-8bit")
    await hf_download.delete_hf_model("Qwen3.5-0.8B-8bit", is_admin=True)
    assert not target.exists()
    assert not (model_dir / "mlx-community").exists()


@pytest.mark.asyncio
async def test_delete_hf_cache_entry_removes_whole_entry(env):
    model_dir, pool, _ = env
    entry = _write_hf_cache_entry(model_dir, "mlx-community", "Qwen3.5-4B-MLX-4bit")
    locks = model_dir / ".locks" / entry.name
    locks.mkdir(parents=True)
    pool.get_loaded_model_ids.return_value = ["mlx-community--Qwen3.5-4B-MLX-4bit"]

    result = await hf_download.delete_hf_model(
        "mlx-community--Qwen3.5-4B-MLX-4bit", is_admin=True
    )

    assert result["success"] is True
    assert not entry.exists()
    assert not locks.exists()
    pool.unload_engine_async.assert_awaited_once_with(
        "mlx-community--Qwen3.5-4B-MLX-4bit"
    )


@pytest.mark.asyncio
async def test_delete_symlinked_model_removes_link_only(env, tmp_path):
    model_dir, _, _ = env
    external = _write_model(tmp_path / "other-app-store" / "Inkling-2-Mini")
    link = model_dir / "Inkling-2-Mini"
    link.symlink_to(external, target_is_directory=True)

    result = await hf_download.delete_hf_model("Inkling-2-Mini", is_admin=True)

    assert result["success"] is True
    assert not link.exists() and not link.is_symlink()
    assert (external / "config.json").exists()


@pytest.mark.asyncio
async def test_delete_symlink_into_hf_snapshot_keeps_cache(env):
    model_dir, _, _ = env
    entry = _write_hf_cache_entry(model_dir, "mlx-community", "Qwen3.5-4B-MLX-4bit")
    link = model_dir / "qwen3.5-4b-4bit"
    link.symlink_to(entry / "snapshots" / "abc123", target_is_directory=True)

    await hf_download.delete_hf_model("qwen3.5-4b-4bit", is_admin=True)

    assert not link.is_symlink()
    assert (entry / "snapshots" / "abc123" / "config.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["..", "../../etc", "a/b", "a\\b", ""])
async def test_delete_rejects_traversal_names(env, bad):
    with pytest.raises(HTTPException) as exc:
        await hf_download.delete_hf_model(bad, is_admin=True)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_delete_unknown_model_is_404(env):
    model_dir, _, _ = env
    _write_model(model_dir / "keep-me")
    with pytest.raises(HTTPException) as exc:
        await hf_download.delete_hf_model("missing", is_admin=True)
    assert exc.value.status_code == 404
    assert (model_dir / "keep-me").exists()


@pytest.mark.asyncio
async def test_list_includes_hf_cache_entries(env):
    model_dir, _, _ = env
    _write_model(model_dir / "flat-model")
    _write_hf_cache_entry(model_dir, "mlx-community", "Qwen3.5-4B-MLX-4bit")

    result = await hf_download.list_hf_models(is_admin=True)

    names = [m["name"] for m in result["models"]]
    assert names == ["flat-model", "mlx-community--Qwen3.5-4B-MLX-4bit"]
