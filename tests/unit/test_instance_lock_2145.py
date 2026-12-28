# SPDX-License-Identifier: Apache-2.0
# #2145: single-instance lock — concurrent fusion-mlx-server processes must
# not both run (and both rewrite settings.json, corrupting auth.api_key).

import json
import logging

import pytest

from fusion_mlx import instance_lock
from fusion_mlx.settings import Settings


@pytest.fixture
def lock_path(tmp_path):
    return tmp_path / "server.lock"


def test_acquire_then_refuse_second(lock_path):
    first = instance_lock.acquire(lock_path)
    assert first is not None
    try:
        assert instance_lock.acquire(lock_path) is None
    finally:
        instance_lock.release(first)


def test_release_allows_reacquire(lock_path):
    fd = instance_lock.acquire(lock_path)
    instance_lock.release(fd)
    second = instance_lock.acquire(lock_path)
    assert second is not None
    instance_lock.release(second)


def test_lock_file_records_pid(lock_path):
    import os

    fd = instance_lock.acquire(lock_path)
    try:
        assert json.loads(lock_path.read_text())["pid"] == os.getpid()
    finally:
        instance_lock.release(fd)


def test_held_elsewhere_true_while_held(lock_path):
    fd = instance_lock.acquire(lock_path)
    try:
        assert instance_lock.held_elsewhere(lock_path) is True
    finally:
        instance_lock.release(fd)
    assert instance_lock.held_elsewhere(lock_path) is False


def test_held_elsewhere_false_without_lock_file(lock_path):
    assert instance_lock.held_elsewhere(lock_path) is False


def test_release_without_fd_is_noop(lock_path):
    instance_lock.release(None)


def test_settings_save_refused_when_lock_held_elsewhere(
    tmp_path, lock_path, caplog
):
    other = instance_lock.acquire(lock_path)
    try:
        settings = Settings(api_key="k-36-chars-aaaaaaaaaaaaaaaaaaaa")
        with caplog.at_level(logging.ERROR):
            with pytest.raises(instance_lock.InstanceLockError):
                settings.save(tmp_path / "settings.json")
    finally:
        instance_lock.release(other)


def test_settings_save_allowed_without_lock(tmp_path, lock_path):
    settings = Settings(api_key="k-36-chars-aaaaaaaaaaaaaaaaaaaa")
    target = tmp_path / "settings.json"
    settings.save(target)
    assert json.loads(target.read_text())["auth"]["api_key"].startswith("k-36")
