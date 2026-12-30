# Tests for #2034: start.sh resolve_api_key loses the API key after the
# #770 Keychain migration clears settings.json plaintext.
#
# With FUSION_KEYCHAIN=on, Settings.load() migrates the plaintext api_key
# into the macOS Keychain and rewrites auth.api_key = null on disk. The
# launcher's resolve_api_key() only read the JSON field, so every later
# ./start.sh start launched the server with API_KEY="" (auth silently
# disabled). Fix: resolve_api_key falls back to the Keychain credential
# via the `security` CLI when the plaintext field is empty and
# FUSION_KEYCHAIN=on.
#
# Importers/callers: resolve_api_key is called by do_start and status
# paths of start.sh; the server process itself resolves the Keychain
# independently through fusion_mlx.settings.
#
# Strategy: extract resolve_api_key() from start.sh via awk (same
# pattern as test_issue_398_standalone_route_warn_only.py), stub a fake
# `security` CLI on PATH, and assert API_KEY resolution per mode.
# #2176: the Keychain lookup is now the DEFAULT (FUSION_KEYCHAIN=off opts
# out) so restarts resolve the migrated credential without an env var.

import os
import subprocess

_START_SH = os.path.join(os.path.dirname(__file__), "..", "..", "start.sh")


def _run_resolve(
    settings_json: str | None,
    keychain_out: str | None,
    fusion_keychain: str | None,
    stub_security: bool = False,
) -> str:
    env = {
        "HOME": os.environ.get("HOME", "/tmp"),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    if fusion_keychain is not None:
        env["FUSION_KEYCHAIN"] = fusion_keychain
    tmpdir = env["HOME"]
    settings_path = os.path.join(tmpdir, ".fusion-mlx", "settings.json")
    if settings_json is not None:
        os.makedirs(os.path.dirname(settings_path), exist_ok=True)
        with open(settings_path, "w") as f:
            f.write(settings_json)
    elif os.path.exists(settings_path):
        os.remove(settings_path)
    # stub_security=True forces a failing `security` stub even when the
    # expected outcome is "no credential": without it the real keychain on
    # a dev/self-hosted host answers the lookup and breaks hermeticity.
    if keychain_out is not None or stub_security:
        fake_bin = os.path.join(tmpdir, "fakebin")
        os.makedirs(fake_bin, exist_ok=True)
        fake_security = os.path.join(fake_bin, "security")
        with open(fake_security, "w") as f:
            f.write("#!/bin/sh\n")
            if keychain_out:
                f.write(f"printf '%s' '{keychain_out}'\n")
            else:
                f.write("exit 44\n")
        os.chmod(fake_security, 0o700)
        env["PATH"] = fake_bin + ":" + env["PATH"]
    script = r"""
set -euo pipefail
SETTINGS="${HOME}/.fusion-mlx/settings.json"
# Extract resolve_api_key() definition only.
awk '/^resolve_api_key\(\)/{f=1} f{print} f&&/^}/{exit}' "$1" > /tmp/_rak_2034.sh
source /tmp/_rak_2034.sh
resolve_api_key
printf 'API_KEY=%s' "${API_KEY}"
rm -f /tmp/_rak_2034.sh
"""
    proc = subprocess.run(
        ["bash", "-c", script, "_", _START_SH],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        raise AssertionError(f"resolve_api_key failed: {proc.stderr}")
    prefix = "API_KEY="
    line = [l for l in proc.stdout.splitlines() if l.startswith(prefix)][0]
    return line[len(prefix) :]


def test_plaintext_still_wins_when_present():
    key = _run_resolve(
        settings_json='{"auth": {"api_key": "plain-key"}}',
        keychain_out="kc-key",
        fusion_keychain="on",
    )
    assert key == "plain-key"


def test_keychain_fallback_when_plaintext_cleared():
    key = _run_resolve(
        settings_json='{"auth": {"api_key": null}}',
        keychain_out="kc-key",
        fusion_keychain="on",
    )
    assert key == "kc-key"


def test_keychain_lookup_by_default():
    key = _run_resolve(
        settings_json='{"auth": {"api_key": null}}',
        keychain_out="kc-key",
        fusion_keychain=None,
    )
    assert key == "kc-key"


def test_keychain_opt_out_when_disabled():
    key = _run_resolve(
        settings_json='{"auth": {"api_key": null}}',
        keychain_out="kc-key",
        fusion_keychain="off",
        stub_security=True,
    )
    assert key == ""


def test_keychain_missing_credential_resolves_empty():
    key = _run_resolve(
        settings_json='{"auth": {"api_key": null}}',
        keychain_out=None,
        fusion_keychain="on",
        stub_security=True,
    )
    assert key == ""
