from pathlib import Path

import pytest

from fusion_mlx.server import _resolve_single_model_path


@pytest.fixture
def fake_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


def test_slash_repo_resolves_from_models_minus_layout(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = "mlx-community/Qwen3.5-4B-MLX-4bit"
    snap = (
        fake_home
        / ".fusion-mlx"
        / "models"
        / "models--mlx-community--Qwen3.5-4B-MLX-4bit"
        / "snapshots"
        / "abc123"
    )
    snap.mkdir(parents=True)
    resolved = _resolve_single_model_path(repo)
    assert resolved == str(snap)


def test_slash_repo_resolves_from_hf_cache(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = "mlx-community/Qwen3.5-4B-MLX-4bit"
    snap = (
        fake_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen3.5-4B-MLX-4bit"
        / "snapshots"
        / "def456"
    )
    snap.mkdir(parents=True)
    resolved = _resolve_single_model_path(repo)
    assert resolved == str(snap)


def test_slash_repo_resolves_from_plain_dir(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = "mlx-community/Qwen3.5-4B-MLX-4bit"
    plain = fake_home / ".fusion-mlx" / "models" / repo.replace("/", "--")
    plain.mkdir(parents=True)
    resolved = _resolve_single_model_path(repo)
    assert resolved == str(plain)


def test_bare_name_still_resolves_plain_dir(
    fake_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = fake_home / ".fusion-mlx" / "models" / "my-model"
    plain.mkdir(parents=True)
    resolved = _resolve_single_model_path("my-model")
    assert resolved == str(plain)


def test_missing_model_passes_through_for_hf_lookup(fake_home: Path) -> None:
    repo = "mlx-community/Qwen3.5-4B-MLX-4bit"
    assert _resolve_single_model_path(repo) == repo
