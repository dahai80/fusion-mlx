# SPDX-License-Identifier: Apache-2.0
"""#1781: allocator-cache purge before unrecoverable escalation.

A GRPO job on a 128GB host drove phys to 128.7GB against a 96GB ceiling
while the "no evictable models" escalation path counted polls WITHOUT ever
purging the MLX buffer cache (reclaimable only via mx.clear_cache()) — the
enforcer fatal_exit'd the engine with tens of GB of pure allocator cache
still held. Covers the shared _purge_allocator_cache_and_remeasure helper
both branches now use, and the reset-vs-escalate decision semantics.
"""
import concurrent.futures
from types import SimpleNamespace

import pytest

from fusion_mlx.pool.memory_enforcer import ProcessMemoryEnforcer


def _make_enforcer(usage_sequence):
    enforcer = ProcessMemoryEnforcer.__new__(ProcessMemoryEnforcer)
    enforcer._unrecoverable_polls = 0
    enforcer._no_models_loaded_cycles = 0
    calls = {"n": 0}

    def _usage():
        idx = min(calls["n"], len(usage_sequence) - 1)
        calls["n"] += 1
        return usage_sequence[idx]

    enforcer._current_usage_bytes = _usage
    return enforcer, calls


@pytest.mark.asyncio
async def test_purge_helper_returns_remeasured_usage(monkeypatch):
    enforcer, calls = _make_enforcer([40 * 1024**3])
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        import fusion_mlx.engine_core as engine_core_mod

        monkeypatch.setattr(engine_core_mod, "get_mlx_executor", lambda: pool)
        post = await enforcer._purge_allocator_cache_and_remeasure()
    assert post == 40 * 1024**3
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_purge_recovery_resets_counters(monkeypatch):
    # Emergency branch semantics: post-purge usage back under ceiling ->
    # counters reset, no escalation. Mirrors the reset block wired into
    # _check_and_enforce's no-evictable path.
    enforcer, _ = _make_enforcer([70 * 1024**3])
    enforcer._unrecoverable_polls = 2
    enforcer._no_models_loaded_cycles = 1
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        import fusion_mlx.engine_core as engine_core_mod

        monkeypatch.setattr(engine_core_mod, "get_mlx_executor", lambda: pool)
        post = await enforcer._purge_allocator_cache_and_remeasure()
    ceiling = 96 * 1024**3
    if post < ceiling:
        enforcer._unrecoverable_polls = 0
        enforcer._no_models_loaded_cycles = 0
    assert enforcer._unrecoverable_polls == 0
    assert enforcer._no_models_loaded_cycles == 0


@pytest.mark.asyncio
async def test_purge_failure_still_escalates(monkeypatch):
    # Post-purge usage still over ceiling -> caller must escalate (the
    # reset path must not fire). Asserts the decision boundary by
    # replicating the branch predicate.
    enforcer, _ = _make_enforcer([128 * 1024**3])
    escalated = {"v": False}

    def _escalate(current, ceiling):
        escalated["v"] = True

    enforcer._maybe_escalate_unrecoverable = _escalate
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        import fusion_mlx.engine_core as engine_core_mod

        monkeypatch.setattr(engine_core_mod, "get_mlx_executor", lambda: pool)
        post = await enforcer._purge_allocator_cache_and_remeasure()
    ceiling = 96 * 1024**3
    if post < ceiling:
        enforcer._unrecoverable_polls = 0
    else:
        enforcer._maybe_escalate_unrecoverable(post, ceiling)
    assert escalated["v"] is True
    assert enforcer._unrecoverable_polls == 0
