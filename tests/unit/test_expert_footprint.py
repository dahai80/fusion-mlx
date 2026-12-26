from unittest.mock import MagicMock

import mlx.core as mx
import numpy as np
import pytest

from fusion_mlx import expert_footprint


@pytest.fixture(autouse=True)
def _reset_singleton():
    expert_footprint.reset()
    yield
    expert_footprint.reset()


def test_accumulate_matches_numpy_reference():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=2, num_experts=8)
    fp.set_verify_active(True)

    idx_a = mx.array([[0, 3, 3, 7], [1, 1, 5, 6]], dtype=mx.uint32)
    idx_b = mx.array([[2, 2, 2, 2]], dtype=mx.uint32)
    fp.accumulate(0, idx_a)
    fp.accumulate(1, idx_b)

    snap = fp.drain()
    ref_a = np.bincount(np.array(idx_a, copy=False).ravel(), minlength=8)
    ref_b = np.bincount(np.array(idx_b, copy=False).ravel(), minlength=8)
    assert snap["layers"][0]["counts"] == ref_a.tolist()
    assert snap["layers"][1]["counts"] == ref_b.tolist()
    assert snap["layers"][0]["distinct"] == 6
    assert snap["layers"][1]["distinct"] == 1
    assert snap["distinct_total"] == 7


def test_drain_resets_accumulators():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=1, num_experts=4)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1, 2, 3]], dtype=mx.uint32))
    first = fp.drain()
    second = fp.drain()
    assert first["distinct_total"] == 4
    assert second["distinct_total"] == 0
    assert second["samples"] == 0


def test_disabled_gate_makes_accumulate_noop(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_EXPERT_FOOTPRINT", "0")
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=1, num_experts=4)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1]], dtype=mx.uint32))
    assert fp.drain()["samples"] == 0


def test_accumulate_ignored_when_not_in_verify_cycle():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=1, num_experts=4)
    fp.set_verify_active(False)
    fp.accumulate(0, mx.array([[0, 1, 2]], dtype=mx.uint32))
    assert fp.drain()["samples"] == 0


def test_drain_records_into_server_metrics():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=1, num_experts=4)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1, 2, 3]], dtype=mx.uint32))

    sm = MagicMock()
    fp.drain(metrics=sm)
    sm.record_expert_footprint.assert_called_once()
    args, kwargs = sm.record_expert_footprint.call_args
    assert kwargs.get("distinct_total", args[0] if args else None) == 4
    assert kwargs.get("samples", args[1] if len(args) > 1 else None) == 1


def test_unconfigured_accumulate_is_safe():
    fp = expert_footprint.get_expert_footprint()
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1]], dtype=mx.uint32))
    assert fp.drain()["samples"] == 0
