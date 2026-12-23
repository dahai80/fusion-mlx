import logging
from pathlib import Path

import pytest

from scripts.shard_tests import KNOWN_SHARDS, TESTS_DIR, files_for

logger = logging.getLogger(__name__)
_SELECTED = pytest.StashKey[set[Path]]()


def pytest_addoption(parser):
    parser.addoption("--ci-shard", choices=KNOWN_SHARDS, required=True)


def pytest_configure(config):
    shard = config.getoption("ci_shard")
    if len(config.args) != 1 or Path(config.args[0]).resolve() != TESTS_DIR:
        raise pytest.UsageError("--ci-shard requires the tests/unit directory")
    selected = {Path(path) for path in files_for(shard)}
    if not selected:
        raise pytest.UsageError(f"No test files for CI shard {shard}")
    config.stash[_SELECTED] = selected
    logger.info("CI shard %s: %d files", shard, len(selected))


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path, config):
    if collection_path.parent != TESTS_DIR:
        return None
    # False preserves explicit-file selection even for collect_ignore entries.
    # files_for excludes debt; the unit conftest still marks macOS CI skips.
    return collection_path not in config.stash[_SELECTED]
