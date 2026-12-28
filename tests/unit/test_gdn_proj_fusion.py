from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from fusion_mlx.patches.qwen35_gdn_proj_fusion import (
    install_gdn_proj_fusion,
    iter_gdn_layers,
)


def _tiny_gdn():
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    cfg = SimpleNamespace(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    return GatedDeltaNet(cfg)


def _quantize_linear_modules(module):
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
        mod = module[name]
        if isinstance(mod, nn.Linear) and not isinstance(mod, nn.QuantizedLinear):
            module[name] = nn.QuantizedLinear.from_linear(mod, group_size=64, bits=4)


def _prep_quantized_gdn():
    layer = _tiny_gdn()
    mx.eval(layer.parameters())
    _quantize_linear_modules(layer)
    return layer


def test_iter_gdn_layers_finds_linear_attn():
    lyr = SimpleNamespace()
    lyr.linear_attn = _prep_quantized_gdn()
    lyr.self_attn = SimpleNamespace()
    holder = SimpleNamespace(layers=[lyr])
    found = list(iter_gdn_layers(holder))
    assert len(found) == 1


def test_install_fuses_and_keeps_parity():
    lyr = SimpleNamespace()
    lyr.linear_attn = _prep_quantized_gdn()
    model = SimpleNamespace(layers=[lyr])
    gdn = lyr.linear_attn
    x = mx.random.normal((1, 4, 64))
    stock_out = gdn(x, mask=None, cache=None)
    mx.eval(stock_out)

    n = install_gdn_proj_fusion(model)
    assert n == 1
    assert getattr(gdn, "_fusion_gdn_proj_fused", False) is True

    fused_out = gdn(x, mask=None, cache=None)
    mx.eval(fused_out)
    assert mx.array_equal(fused_out, stock_out)


def test_install_skips_unquantized():
    layer = SimpleNamespace()
    layer.linear_attn = _tiny_gdn()
    mx.eval(layer.linear_attn.parameters())
    n = install_gdn_proj_fusion(layer)
    assert n == 0
    assert not hasattr(layer.linear_attn, "in_proj_fused")


def test_env_kill_switch(monkeypatch):
    layer = SimpleNamespace()
    layer.linear_attn = _prep_quantized_gdn()
    monkeypatch.setenv("FUSION_MLX_GDN_PROJ_FUSION", "0")
    assert install_gdn_proj_fusion(layer) == 0
    assert not hasattr(layer.linear_attn, "in_proj_fused")


def test_install_skips_mtp_wrapped_model():
    gdn = _prep_quantized_gdn()
    lyr = SimpleNamespace()
    lyr.linear_attn = gdn
    model = SimpleNamespace(
        language_model=SimpleNamespace(),
        model=SimpleNamespace(layers=[lyr]),
    )
    n = install_gdn_proj_fusion(model)
    assert n == 0
    assert not hasattr(gdn, "in_proj_fused")
    assert hasattr(gdn, "in_proj_qkv")
    assert hasattr(gdn, "in_proj_z")
    assert hasattr(gdn, "in_proj_b")
    assert hasattr(gdn, "in_proj_a")
