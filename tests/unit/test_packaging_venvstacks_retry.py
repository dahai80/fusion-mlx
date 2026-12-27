"""Tests for build.py venvstacks subprocess retry (flaky proxy resilience)."""

import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_PY = REPO_ROOT / "packaging" / "build.py"


def _load_build_py():
    spec = importlib.util.spec_from_file_location("packaging_build", BUILD_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fail_fn(fail_times):
    calls = {"n": 0}

    def fn(cmd, **kwargs):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise subprocess.CalledProcessError(1, cmd)
        return 0

    return fn, calls


def test_retry_succeeds_after_transient_failures():
    mod = _load_build_py()
    fn, calls = _make_fail_fn(fail_times=2)
    with patch.object(mod.time, "sleep"):
        rc = mod.run_with_retry(["venvstacks", "lock"], fn=fn, attempts=5, delay_s=0)
    assert rc == 0
    assert calls["n"] == 3


def test_retry_exhausts_attempts_and_raises():
    mod = _load_build_py()

    def always_fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    with patch.object(mod.time, "sleep"):
        try:
            mod.run_with_retry(
                ["venvstacks", "lock"], fn=always_fail, attempts=3, delay_s=0
            )
        except subprocess.CalledProcessError:
            return
    raise AssertionError("expected CalledProcessError after exhausting attempts")


def test_venvstacks_only_uses_retry_wrapper(tmp_path):
    mod = _load_build_py()
    (tmp_path / "_export").mkdir()
    with (
        patch.object(mod, "prepare_venvstacks_toml"),
        patch.object(mod, "run_with_retry") as retry_mock,
        patch.object(mod, "SCRIPT_DIR", tmp_path),
        patch.object(mod, "_read_layer_requirements", return_value={}),
    ):
        mod.venvstacks_only()
    assert retry_mock.call_count == 3
    invoked = [c.args[0][1] for c in retry_mock.call_args_list]
    assert invoked == ["lock", "build", "local-export"]
    cwds = [c.kwargs["cwd"] for c in retry_mock.call_args_list]
    assert all(str(cwd) == str(tmp_path) for cwd in cwds)
