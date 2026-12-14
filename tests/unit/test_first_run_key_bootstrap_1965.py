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

    def _boom(self, data):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", _boom)
    with pytest.raises(OSError):
        _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")


def test_legacy_auth_key_blocks_generation_and_preserves_file(tmp_path):
    # Legacy schema: top-level auth dict + model_settings the Settings model
    # does not round-trip. Generation must not fire and the file must stay
    # byte-identical (a flatten-and-save here wiped model_settings in the
    # field).
    settings_path = tmp_path / "fusion-mlx-home" / "settings.json"
    legacy = {
        "auth": {"api_key": "legacy-key", "strict": True},
        "model_settings": {"/models/mtp": {"mtp_enabled": True}},
    }
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps(legacy))
    settings = Settings()
    key, source = _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")
    assert key is None
    assert source == "none"
    assert settings.api_key is None
    assert json.loads(settings_path.read_text()) == legacy


def test_global_settings_auth_key_blocks_generation(tmp_path):
    settings_path = tmp_path / "fusion-mlx-home" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(
        json.dumps({"global_settings": {"auth": {"api_key": "admin-key"}}})
    )
    settings = Settings()
    key, source = _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")
    assert key is None
    assert source == "none"


def test_generated_key_merges_into_existing_file(tmp_path):
    settings_path = tmp_path / "fusion-mlx-home" / "settings.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps({"integrations": {"a": True}}))
    settings = Settings()
    key, source = _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")
    assert source == "generated"
    on_disk = json.loads(settings_path.read_text())
    assert on_disk["api_key"] == key
    assert on_disk["integrations"] == {"a": True}
