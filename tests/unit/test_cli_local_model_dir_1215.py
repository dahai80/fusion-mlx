# SPDX-License-Identifier: Apache-2.0
"""#1215-class fix: CLI serve fail-fast must not reject bare names that
exist as local model dirs under ~/.fusion-mlx/models (or HF-cache
snapshots). The old guard only checked os.path.exists relative to the
cwd, so `serve qwen3.5-4b-4bit-mtp` exited with "not a known alias"
before serve_command's resolver could find the local directory.
"""


import pytest

from fusion_mlx._cli_base import _local_model_dir_exists


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_bare_name_local_dir_detected(fake_home):
    d = fake_home / ".fusion-mlx" / "models" / "qwen3.5-4b-4bit-mtp"
    d.mkdir(parents=True)
    assert _local_model_dir_exists("qwen3.5-4b-4bit-mtp") is True


def test_mlx_community_layout_detected(fake_home):
    d = fake_home / ".fusion-mlx" / "models" / "mlx-community" / "Qwen3-8B-4bit"
    d.mkdir(parents=True)
    assert _local_model_dir_exists("mlx-community/Qwen3-8B-4bit") is True


def test_hf_snapshot_layout_detected(fake_home):
    base = (
        fake_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen3-8B"
        / "snapshots"
        / "abc123"
    )
    base.mkdir(parents=True)
    assert _local_model_dir_exists("mlx-community/Qwen3-8B") is True


def test_empty_models_dir_marker_ignored(fake_home):
    # An empty models--* dir (interrupted download) must not count.
    (fake_home / ".cache" / "huggingface" / "hub" / "models--x--y").mkdir(parents=True)
    assert _local_model_dir_exists("x/y") is False


def test_unknown_name_rejected(fake_home):
    (fake_home / ".fusion-mlx" / "models").mkdir(parents=True)
    assert _local_model_dir_exists("definitely-not-here") is False
