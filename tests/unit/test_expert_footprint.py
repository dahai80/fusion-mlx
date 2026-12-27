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


def test_note_verify_window_and_hint():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=2, num_experts=8)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1, 2]], dtype=mx.uint32))
    fp.accumulate(1, mx.array([[0, 1, 2]], dtype=mx.uint32))
    fp.note_verify_window(3)
    fp.note_verify_window(5)
    fp.drain()
    hint = fp.policy_hint()
    assert hint is not None
    assert hint["avg_depth"] == pytest.approx(4.0)
    assert hint["distinct_per_forward"] == pytest.approx(3.0)
    assert hint["num_experts"] == 8
    assert 0.0 < hint["alpha"] < 1.0


def test_hint_none_without_windows():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=2, num_experts=8)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1]], dtype=mx.uint32))
    fp.drain()
    assert fp.policy_hint() is None


def test_hint_none_when_saturated():
    fp = expert_footprint.get_expert_footprint()
    fp.configure(num_layers=1, num_experts=2)
    fp.set_verify_active(True)
    fp.accumulate(0, mx.array([[0, 1]], dtype=mx.uint32))
    fp.note_verify_window(4)
    fp.drain()
    assert fp.policy_hint() is None


def test_relative_cost_curve_shape():
    hint = {"alpha": 0.2, "num_experts": 64}
    r = expert_footprint.expert_relative_cost(hint, 4, 2)
    assert r is not None
    assert r == pytest.approx(
        (1.0 - pow(2.718281828, -0.2 * 4)) / (1.0 - pow(2.718281828, -0.2 * 2)),
        rel=1e-3,
    )
    assert r > 1.0
    assert expert_footprint.expert_relative_cost(None, 4, 2) is None
    assert expert_footprint.expert_relative_cost({"alpha": 0.0}, 4, 2) is None


def test_qwen4_moe_vendored_module_registers_layers():
    # Issue #2117: the vendored qwen4_moe model file is loaded via
    # spec_from_file_location with __package__="mlx_lm.models", so a
    # relative "from ...expert_footprint import" escapes fusion_mlx and
    # every MoE block silently got _footprint=None (telemetry and the
    # depth-policy hint were both dead on real qwen4_moe loads). The
    # module must import the footprint singleton absolutely.
    from fusion_mlx.patches.qwen4 import apply_qwen4_patch

    apply_qwen4_patch()
    qwen4 = pytest.importorskip("mlx_lm.models.qwen4_moe")
    fp = expert_footprint.get_expert_footprint()
    before = len(fp._hists)

    class _Args:
        hidden_size = 32
        num_experts = 8
        num_experts_per_tok = 2
        moe_intermediate_size = 16
        shared_expert_intermediate_size = 16

    block = qwen4.SparseMoeBlock(_Args())
    assert block._footprint is fp
    assert len(fp._hists) == before + 1
    assert fp._num_experts == 8
