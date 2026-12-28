# SPDX-License-Identifier: Apache-2.0
# #2145: single-instance lock. Concurrent fusion-mlx-server processes
# (orphans left behind by restarts) fight over settings.json and silently
# corrupt auth.api_key. The server acquires an exclusive flock on
# <data-dir>/server.lock before binding; only the lock holder may write
# settings.json. macOS ships no flock(1) command, so this is fcntl-based.

import fcntl
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class InstanceLockError(RuntimeError):
    pass


def acquire(lock_path: Path) -> int | None:
    # Non-blocking: returns the fd on success, None when another live
    # process already holds the instance lock.
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, json.dumps({"pid": os.getpid()}).encode())
    return fd


def release(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def held_elsewhere(lock_path: Path) -> bool:
    # True when another live process holds the lock. Probe on a separate fd
    # so the holder's lock is never disturbed.
    if not lock_path.exists():
        return False
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    finally:
        os.close(fd)
    return False


def guard_settings_write(target_path: Path) -> None:
    # Refuse settings.json writes when a different live server instance
    # holds the adjacent server.lock (issue #2145: the orphan was rewriting
    # the file under the listener). No lock file / we hold it -> write ok.
    lock_path = target_path.parent / "server.lock"
    if held_elsewhere(lock_path):
        logger.error(
            "settings: refusing write to %s — another fusion-mlx-server "
            "instance holds %s (single-instance lock, #2145)",
            target_path,
            lock_path,
        )
        raise InstanceLockError(
            f"another fusion-mlx-server instance holds {lock_path}"
        )
