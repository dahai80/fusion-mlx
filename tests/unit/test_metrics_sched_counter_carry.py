import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fusion_mlx.routes_internal.metrics import SchedulerCounterCarry


def test_carry_reports_current_when_monotonic():
    carry = SchedulerCounterCarry()
    assert carry.report("engine-a", "mixed_merges", 10.0) == 10.0
    assert carry.report("engine-a", "mixed_merges", 15.0) == 15.0


def test_carry_survives_scheduler_reset():
    carry = SchedulerCounterCarry()
    assert carry.report("engine-a", "mixed_merges", 212.0) == 212.0
    assert carry.report("engine-a", "mixed_merges", 3.0) == 215.0
    assert carry.report("engine-a", "mixed_merges", 7.0) == 219.0


def test_carry_is_per_engine_and_per_metric():
    carry = SchedulerCounterCarry()
    assert carry.report("engine-a", "mixed_merges", 100.0) == 100.0
    assert carry.report("engine-b", "mixed_merges", 5.0) == 5.0
    assert carry.report("engine-a", "decode_steps", 2.0) == 2.0
    assert carry.report("engine-a", "mixed_merges", 1.0) == 101.0


def test_carry_ignores_nonfinite_and_negative():
    carry = SchedulerCounterCarry()
    assert carry.report("engine-a", "mixed_merges", float("nan")) == 0.0
    assert carry.report("engine-a", "mixed_merges", 4.0) == 4.0
    assert carry.report("engine-a", "mixed_merges", -1.0) == 4.0
