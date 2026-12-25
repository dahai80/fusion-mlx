# Tests for #2081 part 1: auth-key provenance opaqueness.
#
# 2026-12-23/24: the engine booted with a CLI key while settings.json had
# auth.api_key: null. The boot log line only said "source=cli, configured=True"
# — no fingerprint, so callers whose configured key drifted (gateway, eval
# runners) got 401 for hours with no actionable signal.
#
# Fix contract: Server.__init__ logs the sha256[:8] fingerprint of the
# effective key at INFO, and emits an explicit WARNING when auth is enforced
# via a cli/env key while settings.json auth.api_key is null/empty.
#
# Importers/callers: fusion_mlx.server.Server.__init__ (boot log line);
# operators matching caller configs against server logs.

import hashlib
import logging

from fusion_mlx.server import _log_key_provenance


def _records(caplog):
    return [r for r in caplog.records if "api_key" in r.getMessage()]


def test_logs_sha256_8_fingerprint_of_effective_key(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    key = "fg-super-secret-operator-key"
    _log_key_provenance(key, "cli", None)
    msgs = [r.getMessage() for r in _records(caplog)]
    assert any("key_sha256_8=" in m for m in msgs)
    expected = hashlib.sha256(key.encode()).hexdigest()[:8]
    assert any(expected in m for m in msgs)
    assert not any(key in m for m in msgs)


def test_logs_none_fingerprint_when_no_key(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    _log_key_provenance(None, "none", None)
    msgs = [r.getMessage() for r in _records(caplog)]
    assert any("key_sha256_8=none" in m for m in msgs)


def test_warns_when_cli_key_with_null_settings_key(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    _log_key_provenance("fg-some-key", "cli", None)
    msgs = [r.getMessage() for r in _records(caplog)]
    assert any("settings.json auth.api_key is null/empty" in m for m in msgs)


def test_warns_when_env_key_with_empty_settings_key(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    _log_key_provenance("fg-some-key", "env", "")
    msgs = [r.getMessage() for r in _records(caplog)]
    assert any("settings.json auth.api_key is null/empty" in m for m in msgs)


def test_no_drift_warning_when_settings_key_present(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    _log_key_provenance("fg-some-key", "cli", "fg-settings-key")
    msgs = [r.getMessage() for r in _records(caplog)]
    assert not any("null/empty" in m for m in msgs)


def test_no_drift_warning_when_source_is_settings(caplog):
    caplog.set_level(logging.INFO, logger="fusion_mlx.server")
    _log_key_provenance("fg-some-key", "settings", None)
    msgs = [r.getMessage() for r in _records(caplog)]
    assert not any("null/empty" in m for m in msgs)
