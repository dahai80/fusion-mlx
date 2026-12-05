import mlx.core as mx
import pytest

from fusion_mlx.patches.moe_ffn_native import (
    _ENV_FLAG,
    _in_domain,
    apply_moe_ffn_native_patch,
)

try:
    from mlx_lm.models.switch_layers import SwitchGLU

    _HAS_SWITCH = True
except Exception:
    _HAS_SWITCH = False


def _restore_class():
    original = getattr(SwitchGLU, "_fusion_ffn_native_original", None)
    if original is not None:
        SwitchGLU.__call__ = original
        SwitchGLU._fusion_ffn_native_active = False
        del SwitchGLU._fusion_ffn_native_original


@pytest.fixture(autouse=True)
def _clean_class():
    _restore_class()
    yield
    _restore_class()


def test_force_off_skips(monkeypatch):
    monkeypatch.setenv(_ENV_FLAG, "0")
    assert apply_moe_ffn_native_patch() is False


def test_enabled_without_native_ext_fails_visibly(monkeypatch):
    monkeypatch.setenv(_ENV_FLAG, "1")
    from fusion_mlx.custom_kernels import moe_ffn

    if moe_ffn.is_native_available():
        pytest.skip("native ext built — failure path not reachable")
    with pytest.raises(RuntimeError, match="FUSION_MOE_FFN_NATIVE"):
        apply_moe_ffn_native_patch()


def _fake_mlp(quantized=True, k_in=2304, inter=1024, k_out=2304):
    class _Proj:
        pass

    gate = _Proj()
    up = _Proj()
    down = _Proj()
    if quantized:
        gate.scales = mx.zeros((8, inter, k_in // 64), dtype=mx.bfloat16)
        gate.group_size = 64
        gate.bits = 4
        gate.input_dims = k_in
        gate.output_dims = inter
        down.output_dims = k_out
    return type("MLP", (), {"gate_proj": gate, "up_proj": up, "down_proj": down})


def test_dispatch_window(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_ffn

    if not moe_ffn.is_native_available():
        pytest.skip("native ext not built")
    assert apply_moe_ffn_native_patch() is True

    calls = []
    monkeypatch.setattr(
        moe_ffn, "moe_ffn_affine", lambda x, p, i: calls.append("native") or "native"
    )

    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    inst = SwitchGLU.__new__(SwitchGLU)
    inst.gate_proj = QuantizedSwitchLinear(2304, 1024, 8, bias=False)
    inst.up_proj = QuantizedSwitchLinear(2304, 1024, 8, bias=False)
    inst.down_proj = QuantizedSwitchLinear(1024, 2304, 8, bias=False)
    import mlx.nn as nn

    inst.activation = lambda up, gate: nn.activations.silu(gate) * up
    inst._fusion_ffn_packed = {"pre": True}

    def _call(n_tokens):
        return SwitchGLU.__call__(
            inst, mx.zeros((n_tokens, 2304)), mx.zeros((n_tokens, 8), dtype=mx.int32)
        )

    # rows=8 and rows=1024 sit outside the native window (17..512): the
    # stock gather_qmm path must run and the native affine must not be touched.
    assert _call(1).shape == (1, 8, 2304)
    assert _call(128).shape == (128, 8, 2304)
    assert calls == []
    # rows=32 and rows=512 sit inside the window: the native affine runs.
    assert _call(4) == "native"
    assert _call(64) == "native"
    assert calls == ["native", "native"]


def test_in_domain_checks():
    assert _in_domain(_fake_mlp()) is True
    assert _in_domain(_fake_mlp(quantized=False)) is False
    assert _in_domain(_fake_mlp(k_in=4096)) is False
    assert _in_domain(_fake_mlp(k_out=4096)) is False


@pytest.mark.skipif(not _HAS_SWITCH, reason="mlx_lm switch_layers unavailable")
def test_auto_enables_and_is_idempotent(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_ffn

    if not moe_ffn.is_native_available():
        pytest.skip("native ext not built")
    original = SwitchGLU.__call__
    assert apply_moe_ffn_native_patch() is True
    assert SwitchGLU._fusion_ffn_native_active is True
    assert SwitchGLU.__call__ is not original
    assert apply_moe_ffn_native_patch() is True


@pytest.mark.skipif(not _HAS_SWITCH, reason="mlx_lm switch_layers unavailable")
def test_native_failure_reverts_class(monkeypatch):
    monkeypatch.delenv(_ENV_FLAG, raising=False)
    from fusion_mlx.custom_kernels import moe_ffn

    if not moe_ffn.is_native_available():
        pytest.skip("native ext not built")
    original = SwitchGLU.__call__

    def _fake_original(self, x, indices):
        return "fallback"

    SwitchGLU.__call__ = _fake_original
    SwitchGLU._fusion_ffn_native_active = False
    assert apply_moe_ffn_native_patch() is True

    inst = _fake_mlp()()
    inst._fusion_ffn_packed = None
    # rows=32 sits inside the native window (17..64); the fake mlp lacks
    # quantized weights so repack raises and the class must revert.
    out = SwitchGLU.__call__(
        inst, mx.zeros((4, 2304)), mx.zeros((4, 8), dtype=mx.int32)
    )
    assert out == "fallback"
    assert SwitchGLU._fusion_ffn_native_active is False
