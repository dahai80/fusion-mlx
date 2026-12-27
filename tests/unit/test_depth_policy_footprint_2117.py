import pytest

from fusion_mlx import expert_footprint
from fusion_mlx.speculative.mtp.draft_k_controller_v2 import CostModel


@pytest.fixture(autouse=True)
def _reset_singleton():
    expert_footprint.reset()
    yield
    expert_footprint.reset()


def _seed_cost(cm: CostModel):
    cm.observe(2, 10.0)
    cm.observe(4, 20.0)


def test_gate_off_keeps_cost_identical(monkeypatch):
    monkeypatch.delenv("FUSION_MLX_EXPERT_FOOTPRINT_POLICY", raising=False)
    cm = CostModel()
    _seed_cost(cm)
    assert cm.cost(3) == pytest.approx(15.0)


def test_gate_on_bends_unsampled_depth_toward_saturation(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_EXPERT_FOOTPRINT_POLICY", "1")
    fp = expert_footprint.get_expert_footprint()
    fp._policy_hint = {"alpha": 0.5, "num_experts": 64}
    cm = CostModel()
    _seed_cost(cm)
    # Sampled depths keep their measured cost.
    assert cm.cost(2) == pytest.approx(10.0)
    assert cm.cost(4) == pytest.approx(20.0)
    # Interpolated midpoint keeps linear interpolation of measured anchors.
    assert cm.cost(3) == pytest.approx(15.0)
    # Extrapolated depth 5: flat endpoint would give 20.0; the saturation
    # curve grows but sublinearly — growth beyond 4 keeps decelerating.
    assert cm.cost(5) > 20.0
    assert cm.cost(6) > cm.cost(5) > 0.0
    assert (cm.cost(6) - cm.cost(5)) < (cm.cost(5) - cm.cost(4))


def test_gate_on_without_hint_falls_back(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_EXPERT_FOOTPRINT_POLICY", "1")
    cm = CostModel()
    _seed_cost(cm)
    assert cm.cost(3) == pytest.approx(15.0)


def _make_ctrl():
    from fusion_mlx.speculative.inkling2.block_drafter import (
        _AdaptiveDepthController,
    )

    c = _AdaptiveDepthController(4, fixed=False)
    # After one observe(depth=4, accepted=0) the ema lands on the target
    # acceptance profile (hit=0 everywhere -> ema *= 0.88).
    c._ema = [0.9 / 0.88, 0.6 / 0.88, 0.35 / 0.88, 0.2 / 0.88]
    c._cycles = 4
    c._costs = {4: _dq([10.0])}
    return c


def _dq(xs):
    from collections import deque

    return deque(xs, maxlen=12)


def test_adaptive_fallback_gate_off_linear_anchor():
    c = _make_ctrl()
    c.observe(4, 0, None)
    assert c.cur == 2


def test_adaptive_fallback_gate_on_saturation_anchor(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_EXPERT_FOOTPRINT_POLICY", "1")
    fp = expert_footprint.get_expert_footprint()
    fp._policy_hint = {"alpha": 0.5, "num_experts": 64}
    c = _make_ctrl()
    c.observe(4, 0, None)
    assert c.cur == 1


def test_adaptive_fallback_gate_on_no_hint_matches_off(monkeypatch):
    monkeypatch.setenv("FUSION_MLX_EXPERT_FOOTPRINT_POLICY", "1")
    c = _make_ctrl()
    c.observe(4, 0, None)
    assert c.cur == 2
