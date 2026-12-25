import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_directory_shard_matches_explicit_files_before_import(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for source in (ROOT / "scripts").glob("*shard*.py"):
        shutil.copy(source, scripts)
    unit = tmp_path / "tests" / "unit"
    unit.mkdir(parents=True)
    (unit / "debt_modules.txt").write_text("test_cli_debt.py\n")
    (unit / "conftest.py").write_text('collect_ignore = ["test_cli_live.py"]\n')
    for name in ("test_cli_live.py", "test_auth_live.py"):
        (unit / name).write_text("def test_ok():\n    assert True\n")
    for name in ("test_cli_debt.py", "test_video_other.py"):
        (unit / name).write_text('raise AssertionError("wrong shard imported")\n')

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
            cwd=tmp_path,
            env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
            text=True,
            capture_output=True,
            timeout=30,
        )

    explicit = run("tests/unit/test_auth_live.py", "tests/unit/test_cli_live.py")
    assert explicit.returncode == 0, explicit.stderr
    plugin = ("-p", "scripts.pytest_shard", "--ci-shard")
    actual = run(*plugin, "core", "tests/unit")
    assert actual.returncode == 0, actual.stderr + actual.stdout
    expected = [line for line in explicit.stdout.splitlines() if "::" in line]
    assert len(expected) == 2
    assert [line for line in actual.stdout.splitlines() if "::" in line] == expected
    assert run(*plugin, "infra", "tests/unit").returncode == 4
    assert run(*plugin, "typo", "tests/unit").returncode == 4


def test_ci_uses_directory_collection_in_both_matrices():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    for name, shard in (("test", "${{ matrix.shard }}"), ("test-versions", "core")):
        # #2079: PR shards dropped report-only pytest-cov — select the step
        # by the collect-once plugin flag, not a coverage flag.
        command = next(
            s["run"] for s in jobs[name]["steps"] if "pytest_shard" in s.get("run", "")
        )
        assert f"-p scripts.pytest_shard --ci-shard {shard} tests/unit" in command
        assert "set -eo pipefail" in command
        assert "--timeout=600" in command
        # #2079: report-only coverage stays off the PR shards.
        assert "--cov" not in command
