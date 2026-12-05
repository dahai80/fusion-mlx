# SPDX-License-Identifier: Apache-2.0
"""#1846: /distributed/load_shard must resolve bare alias / cache-dir model
ids without FUSION_MLX_MODEL_DIR. The resolution chain landed in #1839
(fb2898ee); these tests pin the exact repro scenarios from the issue —
no env var, no settings model_dirs, default ~/.fusion-mlx/models only.
"""

from __future__ import annotations

import os

import pytest

mlx = pytest.importorskip("mlx.core")


def _touch_model_dir(path):
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, "config.json"), "w").write("{}")
    return path


@pytest.fixture()
def isolated_home(tmp_path, monkeypatch):
    # No FUSION_MLX_MODEL_DIR, no settings model_dirs: only the default
    # ~/.fusion-mlx/models cache is consulted.
    monkeypatch.delenv("FUSION_MLX_MODEL_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    import fusion_mlx.distributed.shard as shard

    monkeypatch.setattr(shard, "_settings_model_dirs", lambda: [])
    return tmp_path


def test_bare_cache_dir_name_resolves_without_env(isolated_home):
    # Exact #1846 repro 1: bare cache-dir name under the default models
    # cache. (Non-alias name: a registered alias like 'qwen3.5-4b-4bit'
    # maps to an HF repo id, and if only an unrelated local dir exists
    # the loud ShardError is the correct outcome.)
    from fusion_mlx.distributed.shard import _resolve_model_path

    mdir = _touch_model_dir(
        isolated_home / ".fusion-mlx" / "models" / "test-1846-model-xyz"
    )
    assert _resolve_model_path("test-1846-model-xyz") == os.path.realpath(mdir)


def test_bare_mlxcache_dashdash_name_resolves_without_env(isolated_home):
    # Exact #1846 repro 2: models-cache directory entry
    # 'mlx-community--Qwen3.5-4B-MLX-4bit' (dashes, no slash).
    from fusion_mlx.distributed.shard import _resolve_model_path

    mdir = _touch_model_dir(
        isolated_home / ".fusion-mlx" / "models" / "mlx-community--Qwen3.5-4B-MLX-4bit"
    )
    assert _resolve_model_path(
        "mlx-community--Qwen3.5-4B-MLX-4bit"
    ) == os.path.realpath(mdir)


def test_unknown_bare_name_fails_loudly_not_cwd_relative(isolated_home, monkeypatch):
    # A bare id matching nothing must raise ShardError instead of
    # silently resolving against the server CWD (the #1846 502 path).
    from fusion_mlx.distributed.shard import ShardError, _resolve_model_path

    monkeypatch.chdir(isolated_home)
    with pytest.raises(ShardError, match="not found"):
        _resolve_model_path("definitely-not-a-model-1846")
