# Tests for #2083: start.sh single-instance start lock.
#
# Concurrent `start.sh start` invocations both passed the is_running check
# before the server came up and loaded the same model twice, exhausting
# unified memory. acquire_start_lock() serializes the start critical section
# with an atomic mkdir lock + PID liveness check (portable — macOS ships no
# flock(1)); a dead owner's lock is reclaimed as stale, a live owner blocks
# the second invocation until the wait deadline.
#
# Strategy: extract acquire_start_lock() from start.sh via awk (same pattern
# as test_start_sh_keychain_fallback.py) and exercise it against a temp
# FUSION_MLX_RUNTIME_DIR.

import os
import subprocess
import tempfile
import textwrap
import time

_START_SH = os.path.join(os.path.dirname(__file__), "..", "..", "start.sh")

_HOLD_LOCK_SH = textwrap.dedent("""
    lock="$1"
    mkdir "$lock" 2>/dev/null || true
    echo $$ > "$lock/pid"
    sleep 300
    """)


def _extract_fn() -> str:
    out = subprocess.run(
        [
            "awk",
            "/^acquire_start_lock\\(\\)/{f=1} f{print} f&&/^}/{exit}",
            _START_SH,
        ],
        capture_output=True,
        text=True,
    )
    assert "acquire_start_lock" in out.stdout
    return out.stdout


def _run_script(script: str, env_extra: dict) -> subprocess.CompletedProcess:
    env = {
        "HOME": tempfile.mkdtemp(),
        "PATH": "/usr/bin:/bin",
        **env_extra,
    }
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )


def _base_script(runtime_dir: str, fn_path: str) -> str:
    return (
        "set -uo pipefail\n"
        'log_info() { echo "INFO: $*"; }\n'
        'log_warn() { echo "WARN: $*"; }\n'
        f"FUSION_MLX_RUNTIME_DIR={runtime_dir}\n"
        f"source {fn_path}\n"
        "acquire_start_lock\n"
        'echo "rc=$?"\n'
    )


def _write_fn(tmpdir: str) -> str:
    fn_path = os.path.join(tmpdir, "acquire_start_lock.sh")
    with open(fn_path, "w") as f:
        f.write(_extract_fn())
    return fn_path


def test_lock_acquired_when_free():
    with tempfile.TemporaryDirectory() as tmpdir:
        fn_path = _write_fn(tmpdir)
        proc = _run_script(_base_script(tmpdir, fn_path), {})
        assert proc.returncode == 0, proc.stderr
        assert "rc=0" in proc.stdout
        assert os.path.isdir(os.path.join(tmpdir, "start.lock"))


def test_refuses_when_live_owner_holds_beyond_wait():
    with tempfile.TemporaryDirectory() as tmpdir:
        fn_path = _write_fn(tmpdir)
        holder = subprocess.Popen(
            ["bash", "-c", _HOLD_LOCK_SH, "_", os.path.join(tmpdir, "start.lock")],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            lockfile = os.path.join(tmpdir, "start.lock", "pid")
            for _ in range(50):
                if os.path.exists(lockfile):
                    break
                time.sleep(0.1)
            assert os.path.exists(lockfile)
            proc = _run_script(
                _base_script(tmpdir, fn_path), {"FUSION_MLX_START_LOCK_WAIT": "1"}
            )
        finally:
            holder.terminate()
        assert proc.returncode == 0, proc.stderr
        assert "rc=1" in proc.stdout
        assert "WARN:" in proc.stdout
        assert "#2083" in proc.stdout
        assert str(holder.pid) in proc.stdout


def test_reclaims_stale_lock_from_dead_owner():
    with tempfile.TemporaryDirectory() as tmpdir:
        fn_path = _write_fn(tmpdir)
        lock_dir = os.path.join(tmpdir, "start.lock")
        os.makedirs(lock_dir)
        with open(os.path.join(lock_dir, "pid"), "w") as f:
            f.write("999999999")
        proc = _run_script(_base_script(tmpdir, fn_path), {})
        assert proc.returncode == 0, proc.stderr
        assert "rc=0" in proc.stdout
        assert "stale" in proc.stdout


def test_acquires_after_owner_exits():
    with tempfile.TemporaryDirectory() as tmpdir:
        fn_path = _write_fn(tmpdir)
        holder = subprocess.Popen(
            ["bash", "-c", _HOLD_LOCK_SH, "_", os.path.join(tmpdir, "start.lock")],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        lockfile = os.path.join(tmpdir, "start.lock", "pid")
        try:
            for _ in range(50):
                if os.path.exists(lockfile):
                    break
                time.sleep(0.1)
            assert os.path.exists(lockfile)
            holder.terminate()
            holder.wait(timeout=10)
            proc = _run_script(_base_script(tmpdir, fn_path), {})
        finally:
            if holder.poll() is None:
                holder.terminate()
        assert proc.returncode == 0, proc.stderr
        assert "rc=0" in proc.stdout
        assert "stale" in proc.stdout
