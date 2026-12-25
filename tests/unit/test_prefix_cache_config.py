# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from fusion_mlx import cli
from fusion_mlx.cache.factory import CacheConfig, CacheFactory
from fusion_mlx.cache.prefix_cache import BlockAwarePrefixCache
from fusion_mlx.cache.radix_prefix_cache import RadixPrefixCache
from fusion_mlx.cache.selection import resolve_prefix_cache_index
from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _set_prefix_cache_env(monkeypatch, env):
    if env is None:
        monkeypatch.delenv("FUSION_MLX_PREFIX_CACHE", raising=False)
    else:
        monkeypatch.setenv("FUSION_MLX_PREFIX_CACHE", env)


def _shutdown_prefix_cache(cache):
    targets = [cache]
    if isinstance(cache, RadixPrefixCache):
        targets = [cache._kv_cache]
    for target in targets:
        target._preload_executor.shutdown(wait=True, cancel_futures=True)


def _make_factory_cache(monkeypatch, index=None, env=None):
    _set_prefix_cache_env(monkeypatch, env)
    kwargs = {"max_num_blocks": 8, "initial_blocks": 4}
    if index is not None:
        kwargs["prefix_cache_index"] = index
    config = CacheConfig(**kwargs)
    paged_cache = CacheFactory.create_paged_cache(config)
    cache = CacheFactory.create_prefix_cache(config, paged_cache=paged_cache)
    _shutdown_prefix_cache(cache)
    return cache


@pytest.mark.parametrize(
    ("index", "env", "expected"),
    [
        (None, None, BlockAwarePrefixCache),
        (None, "radix", RadixPrefixCache),
        (None, "hash", BlockAwarePrefixCache),
        ("radix", None, RadixPrefixCache),
        ("hash", None, BlockAwarePrefixCache),
        ("hash", "radix", RadixPrefixCache),
        ("radix", "hash", BlockAwarePrefixCache),
    ],
)
def test_factory_prefix_cache_index_precedence(monkeypatch, index, env, expected):
    cache = _make_factory_cache(monkeypatch, index, env)

    assert type(cache) is expected


def _make_scheduler(monkeypatch, mock_model, mock_tokenizer, index, env):
    _set_prefix_cache_env(monkeypatch, env)
    config = SchedulerConfig(
        prefix_cache_index=index,
        max_cache_blocks=8,
        initial_cache_blocks=4,
    )
    return Scheduler(model=mock_model, tokenizer=mock_tokenizer, config=config)


@pytest.mark.parametrize(
    ("index", "env", "expected"),
    [
        ("hash", None, BlockAwarePrefixCache),
        ("hash", "radix", RadixPrefixCache),
        ("radix", None, RadixPrefixCache),
        ("radix", "hash", BlockAwarePrefixCache),
    ],
)
def test_scheduler_prefix_cache_index_precedence(
    monkeypatch, mock_model, mock_tokenizer, index, env, expected
):
    scheduler = _make_scheduler(monkeypatch, mock_model, mock_tokenizer, index, env)
    try:
        assert type(scheduler.block_aware_cache) is expected
    finally:
        _shutdown_prefix_cache(scheduler.block_aware_cache)
        scheduler.shutdown()


def test_scheduler_radix_registers_request_level_rollback(
    monkeypatch, mock_model, mock_tokenizer
):
    scheduler = _make_scheduler(monkeypatch, mock_model, mock_tokenizer, "radix", None)
    try:
        manager = scheduler._rollback_manager
        assert manager is not None
        assert any(
            getattr(leaf.evict_fn, "__self__", None) is scheduler.block_aware_cache
            for leaf in manager.leaves()
        )
    finally:
        _shutdown_prefix_cache(scheduler.block_aware_cache)
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("configured", "env", "expected"),
    [
        ("unknown", None, "hash"),
        (None, None, "hash"),
        (" RADIX ", None, "radix"),
        ("radix", "unknown", "radix"),
        ("hash", " RADIX ", "radix"),
    ],
)
def test_prefix_cache_selection_fallbacks(monkeypatch, configured, env, expected):
    _set_prefix_cache_env(monkeypatch, env)

    assert (
        resolve_prefix_cache_index(SimpleNamespace(prefix_cache_index=configured))
        == expected
    )


def _capture_serve_args(argv):
    captured = []
    with (
        patch.object(sys, "argv", argv),
        patch.object(cli, "serve_command", side_effect=captured.append),
    ):
        cli.main()
    return captured[0]


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        ([], "hash"),
        (["--prefix-cache-index", "hash"], "hash"),
        (["--prefix-cache-index", "radix"], "radix"),
    ],
)
def test_serve_prefix_cache_index_cli(extra_args, expected):
    args = _capture_serve_args(["rapid-mlx", "serve", "qwen3.5-4b-4bit", *extra_args])

    assert args.prefix_cache_index == expected
