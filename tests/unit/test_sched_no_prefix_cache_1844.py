# SPDX-License-Identifier: Apache-2.0
"""Tests for #1844: scheduler crashes when prefix caching is disabled.

With --no-prefix-cache and no paged_ssd_cache_dir, sched_init skipped the
cache-setup branch, leaving _tiered_cache_manager/_rollback_manager
unset. The full-step path (sched_step.step) then read
_tiered_cache_manager unconditionally -> AttributeError -> HTTP 500 on
the first request.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from fusion_mlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler(**overrides) -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    kwargs = {
        "max_num_seqs": 4,
        "paged_cache_block_size": 0,
        "enable_prefix_cache": False,
        "paged_ssd_cache_dir": None,
    }
    kwargs.update(overrides)
    config = SchedulerConfig(**kwargs)
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def test_cache_coordinator_fields_exist_when_prefix_cache_disabled():
    # Regression for #1844: fields must be initialized unconditionally,
    # not only inside the prefix-cache/SSD setup branch.
    scheduler = _make_scheduler()
    assert scheduler._tiered_cache_manager is None
    assert scheduler._rollback_manager is None


def test_full_step_with_prefix_cache_disabled():
    # Full-step path reads _tiered_cache_manager every
    # memory_check_interval steps; with everything idle the step must
    # complete without AttributeError.
    scheduler = _make_scheduler()
    scheduler.batch_generator = MagicMock()
    scheduler.batch_generator.next_generated.return_value = iter([])
    scheduler._current_sampler_params = ()
    scheduler._prefill_memory_guard = False
    scheduler._memory_limit_bytes = 0
    out = scheduler.step()
    assert out is not None


def test_fields_still_initialized_with_prefix_cache_enabled():
    # Enabled path keeps working: fields initialized then activated.
    scheduler = _make_scheduler(enable_prefix_cache=True)
    assert hasattr(scheduler, "_tiered_cache_manager")
    assert hasattr(scheduler, "_rollback_manager")
