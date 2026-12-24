# Tests for #2081 part 1: start.sh doctor key-drift check.
#
# The 2026-12-23/24 outage: server booted with an effective key whose source
# differed from what callers (gateway, eval runners) had configured; every
# request 401'd for 11+ hours and no component surfaced the drift. Request:
# `start.sh doctor` must call /v1/models with the configured key and warn on
# mismatch.
#
# Strategy: extract key_auth_check() from start.sh via awk (same pattern as
# test_start_sh_keychain_fallback.py), stub curl + the helpers it calls, and
# assert the warn/info lines per http outcome.

import os
import subprocess
import tempfile

_START_SH = os.path.join(os.path.dirname(__file__), "..", "..", "start.sh")


def _run_check(curl_status: str, api_key: str | None) -> str:
    with tempfile.TemporaryDirectory() as tmpdir:
        if curl_status is not None:
            fake_bin = os.path.join(tmpdir, "fakebin")
            os.makedirs(fake_bin, exist_ok=True)
            fake_curl = os.path.join(fake_bin, "curl")
            with open(fake_curl, "w") as f:
                f.write("#!/bin/sh\n")
                f.write(f"printf '{curl_status}'\n")
            os.chmod(fake_curl, 0o700)
            path = fake_bin + ":/usr/bin:/bin"
        else:
            path = "/usr/bin:/bin"
        env = {
            "HOME": os.environ.get("HOME", tmpdir),
            "PATH": path,
        }
        script = r"""
set -uo pipefail
HOST=127.0.0.1
PORT=11434
API_KEY="${TEST_API_KEY:-}"
log_info() { echo "INFO: $*"; }
log_warn() { echo "WARN: $*"; }
is_uds() { return 1; }
uds_socket() { echo ""; }
resolve_api_key() { API_KEY="${TEST_API_KEY:-}"; }
awk '/^key_auth_check\(\)/{f=1} f{print} f&&/^}/{exit}' "$1" > /tmp/_kac_2081.sh
source /tmp/_kac_2081.sh
key_auth_check
rm -f /tmp/_kac_2081.sh
"""
        proc = subprocess.run(
            ["bash", "-c", script, "_", _START_SH],
            capture_output=True,
            text=True,
            env={**env, "TEST_API_KEY": api_key or ""},
        )
        if proc.returncode != 0:
            raise AssertionError(f"key_auth_check failed: {proc.stderr}")
        return proc.stdout


def test_warns_on_401_key_drift():
    out = _run_check("401", "fg-configured-key")
    assert "WARN:" in out
    assert "REJECTED" in out
    assert "401" in out


def test_info_on_200_match():
    out = _run_check("200", "fg-good-key")
    assert "INFO:" in out
    assert "authenticates" in out
    assert "fg-good-key" not in out


def test_warn_on_unreachable_server():
    out = _run_check("000", "fg-key")
    assert "WARN:" in out
    assert "could not verify" in out


def test_no_call_when_no_key_configured():
    out = _run_check("200", None)
    assert "no API key configured" in out
