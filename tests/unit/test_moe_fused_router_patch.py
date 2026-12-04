import mlx.core as mx
import pytest

from fusion_mlx.patches.moe_fused_router import (
    _ENV_FLAG,
    apply_moe_fused_router_patch,
)

try:
    from mlx_lm.models.kimi_linear import KimiSparseMoE

    _HAS_KIMI = True
except Exception:
    _HAS_KIMI = False


def _restore_class():
    original = getattr(KimiSparseMoE, "_fusion_fused_router_original", None)
    if original is not None:
        KimiSparseMoE.__call__ = original
        KimiSparseMoE._fusion_fused_router_active = False
        del KimiSparseMoE._fusion_fused_router_original


@pytest.fixture(autouse=True)
def _clean_class():
    _restore_class()
    yield
    _restore_class()


def test_force_off_skips(monkeypatch):
    monkeypatch.setenv(_ENV_FLAG, "0")
    assert apply_moe_fused_router_patch() is False


def test_enabled_without_native_ext_fails_visibly(monkeypatch):
    monkeypatch.setenv(_ENV_FLAG, "1")
    from fusion_mlx.custom_kernels import moe_router

    if moe_router.is_native_available():
        pytest.skip("native ext built — failure path not reachable")
    with pytest.raises(RuntimeError, match="FUSION_MOE_FUSED_ROUTER"):
        apply_moe_fused_router_patch()


@pytest.mark.skipif(not _HAS_KIMI, reason="mlx_lm kimi_linear unavailable")
def test_auto_enables_and_is_idempotent(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_router

    if not moe_router.is_native_available():
        pytest.skip("native ext not built")
    original = KimiSparseMoE.__call__
    assert apply_moe_fused_router_patch() is True
    assert KimiSparseMoE._fusion_fused_router_active is True
    assert KimiSparseMoE.__call__ is not original
    assert apply_moe_fused_router_patch() is True


@pytest.mark.skipif(not _HAS_KIMI, reason="mlx_lm kimi_linear unavailable")
def test_out_of_domain_config_falls_back(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_router

    if not moe_router.is_native_available():
        pytest.skip("native ext not built")
    calls = []

    def _fake_original(self, x):
        calls.append(x)
        return "fallback"

    KimiSparseMoE.__call__ = _fake_original
    assert apply_moe_fused_router_patch() is True

    class _Args:
        num_experts = 128
        num_experts_per_token = 8
        moe_router_activation_func = "softmax"
        moe_renormalize = False
        routed_scaling_factor = 1.0

    inst = KimiSparseMoE.__new__(KimiSparseMoE)
    inst.args = _Args()
    inst.gate = None
    out = KimiSparseMoE.__call__(inst, mx.zeros((1, 4)))
    assert out == "fallback"
    assert len(calls) == 1


@pytest.mark.skipif(not _HAS_KIMI, reason="mlx_lm kimi_linear unavailable")
def test_native_failure_reverts_class(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_router
    from fusion_mlx.custom_kernels.moe_router import _ext

    if not moe_router.is_native_available():
        pytest.skip("native ext not built")
    original = KimiSparseMoE.__call__

    class _Boom:
        @staticmethod
        def moe_fused_router(*args, **kwargs):
            raise RuntimeError("kernel exploded")

    monkeypatch.setattr(_ext, "moe_fused_router", _Boom.moe_fused_router)
    assert apply_moe_fused_router_patch() is True

    class _Args:
        num_experts = 256
        num_experts_per_token = 8
        moe_router_activation_func = "sigmoid"
        moe_renormalize = True
        routed_scaling_factor = 1.0

    inst = KimiSparseMoE.__new__(KimiSparseMoE)
    inst.args = _Args()
    inst.gate = None
    inst.e_score_correction_bias = None

    def _fake_switch(self, *a, **k):
        raise AssertionError("switch_mlp must not run after revert")

    inst.switch_mlp = _fake_switch

    def _fake_original(self, x):
        return "fallback"

    KimiSparseMoE.__call__ = _fake_original  # revert target
    # disarm so re-arming captures _fake_original as the revert target
    KimiSparseMoE._fusion_fused_router_active = False
    del KimiSparseMoE._fusion_fused_router_original
    assert apply_moe_fused_router_patch() is True
    out = KimiSparseMoE.__call__(inst, mx.zeros((1, 4)))
    assert out == "fallback"
    assert KimiSparseMoE._fusion_fused_router_active is False
