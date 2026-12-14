"""#1965: first-serve API key bootstrap tests."""

import json
from pathlib import Path

import pytest

from fusion_mlx.server import _bootstrap_first_run_key
from fusion_mlx.settings import Settings


@pytest.fixture(autouse=True)
def _clean_anonymous_env(monkeypatch):
    monkeypatch.delenv("FUSION_ALLOW_ANONYMOUS", raising=False)


def _run(tmp_path: Path):
    settings = Settings()
    settings_dir = tmp_path / "fusion-mlx-home"
    return settings, _bootstrap_first_run_key(settings, settings_dir)


def test_generates_and_persists_key_when_unset(tmp_path):
    settings, (key, source) = _run(tmp_path)
    assert key
    assert source == "generated"
    on_disk = json.loads((tmp_path / "fusion-mlx-home" / "settings.json").read_text())
    assert on_disk["api_key"] == key
    assert settings.api_key == key


def test_generates_distinct_keys_per_call(tmp_path):
    _, (key_a, _) = _run(tmp_path)
    _, (key_b, _) = _run(tmp_path)
    assert key_a != key_b


def test_skips_generation_when_anonymous_override_set(tmp_path, monkeypatch):
    monkeypatch.setenv("FUSION_ALLOW_ANONYMOUS", "true")
    settings, (key, source) = _run(tmp_path)
    assert key is None
    assert source == "none"
    assert settings.api_key is None
    assert not (tmp_path / "fusion-mlx-home" / "settings.json").exists()


def test_refuses_to_serve_when_persistence_fails(tmp_path, monkeypatch):
    settings = Settings()
    monkeypatch.setattr(
        settings, "save", lambda p: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(OSError):
        _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")
