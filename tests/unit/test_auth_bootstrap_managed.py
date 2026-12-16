import json
import logging
import stat

import pytest

from fusion_mlx.auth_bootstrap import (
    consume_bootstrap_api_key,
    persist_api_key,
)


def test_persist_api_key_uses_auth_shape_and_preserves_existing_data(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"model_settings": {"m": {"draft_tokens": 4}}}))
    persist_api_key(path, "first-secret")
    data = json.loads(path.read_text())
    assert data["auth"]["api_key"] == "first-secret"
    assert "api_key" not in data
    assert data["model_settings"]["m"]["draft_tokens"] == 4
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    persist_api_key(path, "rotated-secret")
    assert json.loads(path.read_text())["auth"]["api_key"] == "rotated-secret"


def test_consume_bootstrap_is_one_time_and_never_logs_key(tmp_path, caplog):
    path = tmp_path / "bootstrap-auth.json"
    path.write_text(json.dumps({"api_key": "managed-secret"}))
    path.chmod(0o600)
    with caplog.at_level(logging.INFO):
        assert consume_bootstrap_api_key(path) == "managed-secret"
        assert consume_bootstrap_api_key(path) is None
    assert not path.exists()
    assert "managed-secret" not in caplog.text


@pytest.mark.parametrize("payload", ["not-json", "{}", '{"api_key": 1}'])
def test_invalid_bootstrap_is_removed_and_rejected(tmp_path, payload):
    path = tmp_path / "bootstrap-auth.json"
    path.write_text(payload)
    assert consume_bootstrap_api_key(path) is None
    assert not path.exists()


def test_missing_bootstrap_is_anonymous_compatible(tmp_path):
    assert consume_bootstrap_api_key(tmp_path / "missing.json") is None
