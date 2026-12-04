# SPDX-License-Identifier: Apache-2.0
"""#1838: /distributed/* model-id resolution must not depend on a
process-local env var. Bare ids resolve through (1) FUSION_MLX_MODEL_DIR,
(2) settings.json model.model_dirs (restart-stable), (3) the default
~/.fusion-mlx/models — each accepting a plain subdir or an HF-cache
snapshot dir; bare aliases map through the server-wide alias registry.
Confinement is unchanged: everything must stay under an allowed root.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture()
def roots_env(tmp_path, monkeypatch):
    monkeypatch.delenv("FUSION_MLX_MODEL_DIR", raising=False)
    return [str(tmp_path)]


def _touch_model_dir(path):
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, "config.json"), "w").write("{}")
    return path


def test_bare_name_resolves_via_env_dir(tmp_path, monkeypatch):
    from fusion_mlx.distributed.shard import _resolve_model_path

    mdir = _touch_model_dir(tmp_path / "models" / "test-1838-model-xyz")
    monkeypatch.setenv("FUSION_MLX_MODEL_DIR", str(tmp_path / "models"))
    assert _resolve_model_path("test-1838-model-xyz") == os.path.realpath(mdir)


def test_bare_name_resolves_via_settings_model_dirs(tmp_path, monkeypatch):
    # Env unset: settings-configured dirs keep resolution stable across
    # restarts (#1838 operational impact).
    import fusion_mlx.distributed.shard as shard

    mdir = _touch_model_dir(tmp_path / "pool" / "test-1838-model-xyz")
    monkeypatch.setattr(shard, "_settings_model_dirs", lambda: [str(tmp_path / "pool")])
    assert shard._resolve_model_path("test-1838-model-xyz") == os.path.realpath(mdir)


def test_hf_cache_snapshot_layout_resolves(tmp_path, monkeypatch):
    import fusion_mlx.distributed.shard as shard

    snap = _touch_model_dir(
        tmp_path
        / "models"
        / "models--mlx-community--Qwen3.5-4B-4bit"
        / "snapshots"
        / "abc123"
    )
    monkeypatch.setattr(
        shard, "_settings_model_dirs", lambda: [str(tmp_path / "models")]
    )
    resolved = shard._resolve_model_path("mlx-community/Qwen3.5-4B-4bit")
    assert resolved == os.path.realpath(snap)


def test_bare_alias_maps_through_alias_registry(tmp_path, monkeypatch):
    import fusion_mlx.distributed.shard as shard

    snap = _touch_model_dir(
        tmp_path
        / "models"
        / "models--mlx-community--Qwen3.5-4B-4bit"
        / "snapshots"
        / "abc123"
    )
    monkeypatch.setattr(
        shard, "_settings_model_dirs", lambda: [str(tmp_path / "models")]
    )

    import fusion_mlx.model_aliases as aliases

    monkeypatch.setattr(
        aliases, "resolve_model", lambda name: "mlx-community/Qwen3.5-4B-4bit"
    )
    assert shard._resolve_model_path("test-1838-model-xyz") == os.path.realpath(snap)


def test_resolution_survives_missing_env_on_restart(tmp_path, monkeypatch):
    # The #1838 repro: engine restart without the env -> bare id used to
    # fall through to CWD and 502. With settings dirs configured it must
    # resolve identically with and without the env var.
    import fusion_mlx.distributed.shard as shard

    mdir = _touch_model_dir(tmp_path / "pool" / "test-1838-model-xyz")
    monkeypatch.setattr(shard, "_settings_model_dirs", lambda: [str(tmp_path / "pool")])
    monkeypatch.delenv("FUSION_MLX_MODEL_DIR", raising=False)
    without_env = shard._resolve_model_path("test-1838-model-xyz")
    monkeypatch.setenv("FUSION_MLX_MODEL_DIR", str(tmp_path / "other"))
    with_env = shard._resolve_model_path("test-1838-model-xyz")
    assert without_env == with_env == os.path.realpath(mdir)


def test_confinement_still_enforced(tmp_path, monkeypatch):
    from fusion_mlx.distributed.shard import ShardError, _resolve_model_path

    monkeypatch.delenv("FUSION_MLX_MODEL_DIR", raising=False)
    outside = _touch_model_dir(tmp_path / "outside" / "m")
    with pytest.raises(ShardError):
        _resolve_model_path(str(outside))
    with pytest.raises(ShardError):
        _resolve_model_path("no-such-model-anywhere-xyz")
