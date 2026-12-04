# SPDX-License-Identifier: Apache-2.0
"""async_control: dynamic timeout formula, watchdog fast-fail hook,
GPU slot token table roundtrip. NO .item()/eval on the table hot path
contract is enforced by API shape (write/gather return arrays only).
"""

from __future__ import annotations

import threading

import pytest

mlx = pytest.importorskip("mlx.core")

from fusion_mlx.tp.async_control import (
    SlotTokenTable,
    StepWatchdog,
    dynamic_step_timeout,
)


def test_dynamic_step_timeout_formula():
    assert dynamic_step_timeout(5.0, [], 0) == 5.0
    assert dynamic_step_timeout(5.0, [1024, 2048], 3) == pytest.approx(
        5.0 + 0.002 * 3072 + 0.5 * 3
    )
    with pytest.raises(ValueError, match="base_s"):
        dynamic_step_timeout(0.0, [], 0)
    with pytest.raises(ValueError, match="non-negative"):
        dynamic_step_timeout(1.0, [], 0, k1=-0.1)


def test_watchdog_fires_injected_timeout():
    fired = threading.Event()
    code = []
    wd = StepWatchdog(
        timeout_fn=lambda: 0.05,
        on_timeout=lambda c: (code.append(c), fired.set()),
        poll_interval_s=0.02,
    )
    wd.start()
    assert wd.wait_fired(timeout=5.0), "watchdog did not fire"
    wd.stop()
    assert code == [1]


def test_watchdog_heartbeat_keeps_alive():
    fired = threading.Event()
    wd = StepWatchdog(
        timeout_fn=lambda: 0.1,
        on_timeout=lambda c: fired.set(),
        poll_interval_s=0.02,
    )
    # Heartbeat faster than the timeout: must never fire in this window.
    for _ in range(10):
        wd.heartbeat()
        threading.Event().wait(0.03)
    assert not wd.wait_fired(timeout=0.1)
    wd.stop()
    with pytest.raises(RuntimeError, match="already started"):
        wd2 = StepWatchdog(timeout_fn=lambda: 1e9, poll_interval_s=0.02)
        wd2.start()
        wd2.start()


def test_slot_token_table_roundtrip():
    t = SlotTokenTable(64)
    slots = [3, 17, 50]
    tokens = [101, 202, 303]
    t.write(slots, tokens)
    got = t.gather(slots)
    assert got.dtype == mlx.int32
    assert got.tolist() == tokens
    # Overwrite by slot_id (batch reorder cannot cross-wire).
    t.write([17], [999])
    assert t.gather([3, 17, 50]).tolist() == [101, 999, 303]
    t.clear_slots([3, 50])
    assert t.gather([3, 17, 50]).tolist() == [0, 999, 0]
    with pytest.raises(ValueError, match="max_slots"):
        SlotTokenTable(0)
    with pytest.raises(ValueError, match="slots"):
        t.write([1, 2], [5])
