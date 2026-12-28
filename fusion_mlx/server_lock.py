from __future__ import annotations

import errno
import fcntl
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

SERVER_LOCK_PATH = Path.home() / ".fusion-mlx" / "server.lock"

_lock_fd: int | None = None
_SERVER_MARKED = False


class ServerLockHeldError(RuntimeError):
    def __init__(self, holder_pid: int | None):
        self.holder_pid = holder_pid
        super().__init__(
            "another fusion-mlx server is already running "
            f"(pid={holder_pid}); refusing to start a second instance "
            "so it cannot corrupt settings.json (#2145)"
        )


class SettingsWriteBlockedError(RuntimeError):
    def __init__(self, holder_pid: int):
        self.holder_pid = holder_pid
        super().__init__(
            "refusing to write settings.json: this process is a fusion-mlx "
            f"server but another instance (pid={holder_pid}) owns the "
            "single-instance lock; a non-owner write would clobber the "
            "file with stale in-memory state (#2145)"
        )


def mark_server_process() -> None:
    # Called at serve boot before the lock is taken so the settings-write
    # guard can tell server processes from one-shot CLI processes.
    global _SERVER_MARKED
    _SERVER_MARKED = True


def is_server_process() -> bool:
    return _SERVER_MARKED


def acquire_server_lock(path: Path | None = None) -> None:
    # #2145: only one fusion-mlx server may run per user account. Orphaned
    # servers (survivors of restarts) rewrite settings.json from stale
    # in-memory state and corrupt auth.api_key. Take an exclusive flock
    # held for the process lifetime; a second server fails loudly instead
    # of racing the first.
    global _lock_fd
    if _lock_fd is not None:
        return
    p = path or SERVER_LOCK_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        raise ServerLockHeldError(lock_holder_pid(p)) from exc
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    _lock_fd = fd
    logger.info("server single-instance lock acquired pid=%d path=%s", os.getpid(), p)


def holds_server_lock() -> bool:
    return _lock_fd is not None


def lock_holder_pid(path: Path | None = None) -> int | None:
    p = path or SERVER_LOCK_PATH
    try:
        raw = p.read_text(encoding="utf-8").strip()
        return int(raw)
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        logger.warning("server lock file unreadable, treating as unheld: %s", p)
        return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def assert_settings_writable(path: Path | None = None) -> None:
    # #2145: a server process that does NOT own the single-instance lock
    # must never rewrite settings.json — that is exactly how orphans
    # corrupted auth.api_key. The lock owner, one-shot CLI processes
    # (never marked), and dead-holder leftovers all pass.
    if _lock_fd is not None:
        return
    if not _SERVER_MARKED:
        return
    holder = lock_holder_pid(path)
    if holder is None or holder == os.getpid() or not _pid_alive(holder):
        return
    raise SettingsWriteBlockedError(holder)
