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


def test_consumes_managed_bootstrap_and_removes_one_time_file(tmp_path):
    home = tmp_path / "fusion-mlx-home"
    home.mkdir()
    bootstrap = home / "bootstrap-auth.json"
    bootstrap.write_text(json.dumps({"api_key": "app-managed-secret"}))
    settings, (key, source) = _run(tmp_path)
    assert key == "app-managed-secret"
    assert source == "managed"
    assert settings.api_key == key
    assert not bootstrap.exists()
    assert json.loads((home / "settings.json").read_text())["auth"]["api_key"] == key


def test_environment_bootstrap_path_is_the_consumed_file(tmp_path, monkeypatch):
    home = tmp_path / "fusion-mlx-home"
    home.mkdir()
    bootstrap = tmp_path / "managed-secret.json"
    bootstrap.write_text(json.dumps({"api_key": "custom-path-secret"}))
    monkeypatch.setenv("FUSION_MLX_BOOTSTRAP_AUTH_FILE", str(bootstrap))
    settings = Settings()
    key, source = _bootstrap_first_run_key(settings, home)
    assert key == "custom-path-secret"
    assert source == "managed"
    assert not bootstrap.exists()
    assert json.loads((home / "settings.json").read_text())["auth"]["api_key"] == key


def test_explicit_key_takes_precedence_and_stale_bootstrap_is_removed(
    tmp_path, monkeypatch
):
    home = tmp_path / "fusion-mlx-home"
    home.mkdir()
    bootstrap = home / "bootstrap-auth.json"
    bootstrap.write_text(json.dumps({"api_key": "stale-managed-secret"}))
    monkeypatch.setenv("FUSION_MLX_BOOTSTRAP_AUTH_FILE", str(bootstrap))
    settings = Settings()
    settings.api_key = "explicit-secret"
    key, source = _bootstrap_first_run_key(settings, home)
    assert key is None
    assert source == "none"
    assert settings.api_key == "explicit-secret"
    assert not bootstrap.exists()


def test_invalid_managed_bootstrap_refuses_anonymous_startup(tmp_path):
    home = tmp_path / "fusion-mlx-home"
    home.mkdir()
    bootstrap = home / "bootstrap-auth.json"
    bootstrap.write_text("{}")
    with pytest.raises(RuntimeError, match="managed bootstrap"):
        _bootstrap_first_run_key(Settings(), home)
    assert not bootstrap.exists()


def test_anonymous_override_consumes_stale_managed_bootstrap(tmp_path, monkeypatch):
    home = tmp_path / "fusion-mlx-home"
    home.mkdir()
    bootstrap = home / "bootstrap-auth.json"
    bootstrap.write_text(json.dumps({"api_key": "stale-managed-secret"}))
    monkeypatch.setenv("FUSION_ALLOW_ANONYMOUS", "true")
    settings, (key, source) = _run(tmp_path)
    assert key is None
    assert source == "none"
    assert settings.api_key is None
    assert not bootstrap.exists()


def test_generates_and_persists_key_when_unset(tmp_path):
    settings, (key, source) = _run(tmp_path)
    assert key
    assert source == "generated"
    on_disk = json.loads((tmp_path / "fusion-mlx-home" / "settings.json").read_text())
    assert on_disk["auth"]["api_key"] == key
    assert "api_key" not in on_disk
    assert settings.api_key == key


def test_does_not_regenerate_managed_key_on_next_start(tmp_path):
    _run(tmp_path)
    first = json.loads((tmp_path / "fusion-mlx-home" / "settings.json").read_text())[
        "auth"
    ]["api_key"]
    settings = Settings.load(tmp_path / "fusion-mlx-home" / "settings.json")
    key, source = _bootstrap_first_run_key(settings, tmp_path / "fusion-mlx-home")
    assert key is None
    assert source == "none"
    assert settings.api_key == first


def test_skips_generation_when_anonymous_override_set(tmp_path, monkeypatch):
    monkeypatch.setenv("FUSION_ALLOW_ANONYMOUS", "true")
    settings, (key, source) = _run(tmp_path)
    assert key is None
    assert source == "none"
    assert settings.api_key is None
    assert not (tmp_path / "fusion-mlx-home" / "settings.json").exists()


def test_refuses_to_serve_when_persistence_fails(tmp_path, monkeypatch):
    settings = Settings()

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("tempfile.mkstemp", _boom)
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
    assert on_disk["auth"]["api_key"] == key
    assert on_disk["integrations"] == {"a": True}
