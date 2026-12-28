from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from fusion_mlx import server_lock as sl


@pytest.fixture()
def lock_path(tmp_path, monkeypatch):
    p = tmp_path / "fusion-mlx-home" / "server.lock"
    monkeypatch.setattr(sl, "SERVER_LOCK_PATH", p)
    yield p
    sl._lock_fd = None
    sl._SERVER_MARKED = False


@contextmanager
def _live_pid():
    proc = subprocess.Popen(["sleep", "30"])
    try:
        yield proc.pid
    finally:
        proc.terminate()
        proc.wait()


def test_acquire_sets_holder_and_is_idempotent(lock_path):
    sl.acquire_server_lock()
    assert sl.holds_server_lock()
    assert sl.lock_holder_pid() == os.getpid()
    sl.acquire_server_lock()  # no raise: same process already owns it


def test_foreign_process_refused(lock_path):
    import sys

    sl.acquire_server_lock()
    script = (
        "from pathlib import Path\n"
        "from fusion_mlx import server_lock as sl\n"
        f"sl.SERVER_LOCK_PATH = Path({str(lock_path)!r})\n"
        "try:\n"
        "    sl.acquire_server_lock()\n"
        "    print('ACQUIRED')\n"
        "except sl.ServerLockHeldError:\n"
        "    print('HELD')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env
    )
    assert out.stdout.strip().endswith("HELD"), out.stdout + out.stderr


def test_acquire_succeeds_after_stale_holder(lock_path):
    # Orphan died without cleanup: pid in the file is dead, the flock is
    # released by the OS, so a fresh server must be able to start.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    dead = max(os.getpid() + 10000, 4_000_000)
    lock_path.write_text(str(dead))
    sl.acquire_server_lock()
    assert sl.holds_server_lock()


def test_guard_blocks_marked_server_without_lock(lock_path):
    # Defense-in-depth for the deleted-lock-file race: a process marked as
    # the server that does NOT hold the lock while another live pid does
    # must never rewrite settings.json (orphan corruption, #2145).
    sl.mark_server_process()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _live_pid() as pid:
        lock_path.write_text(str(pid))
        with pytest.raises(sl.SettingsWriteBlockedError):
            sl.assert_settings_writable()


def test_guard_allows_lock_owner(lock_path):
    sl.mark_server_process()
    sl.acquire_server_lock()
    sl.assert_settings_writable()


def test_guard_allows_cli_process_with_foreign_holder(lock_path):
    # CLI one-shot writes stay allowed while a server runs: the guard only
    # binds server processes (marked at serve boot).
    sl._SERVER_MARKED = False
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _live_pid() as pid:
        lock_path.write_text(str(pid))
        sl.assert_settings_writable()


def test_guard_allows_marked_server_when_holder_stale(lock_path):
    sl.mark_server_process()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(str(4_000_001))
    sl.assert_settings_writable()


def test_guard_allows_when_no_lock_file(lock_path):
    sl.mark_server_process()
    sl.assert_settings_writable()


def test_models_route_writer_calls_guard(monkeypatch, tmp_path):
    import fusion_mlx.admin.models_route as mr

    monkeypatch.setenv("HOME", str(tmp_path))
    called = []
    monkeypatch.setattr(sl, "assert_settings_writable", lambda: called.append(1))
    mr._write_settings_json({"auth": {"api_key": None}})
    assert called


def test_settings_save_calls_guard(monkeypatch, tmp_path):
    from fusion_mlx.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    called = []
    monkeypatch.setattr(sl, "assert_settings_writable", lambda: called.append(1))
    s = Settings()
    s.save(Path(tmp_path) / "settings.json")
    assert called
