# SPDX-License-Identifier: Apache-2.0
"""#2016: source (non-oQ) Inkling 2 checkpoints must declare per-tensor
expert quantization entries so mlx-lm's class_predicate never falls into
infer_quant_config (which cannot recover the format from an already-packed
stacked carrier)."""

from types import SimpleNamespace

from fusion_mlx.patches.inkling2.omlx_impl.loader import (
    _declare_expert_formats,
)


class _Args:
    def __init__(self, quantization):
        self.quantization = quantization
        self.text = SimpleNamespace(hidden_size=2304, sconv_kernel_size=4)


def _model(quantization):
    return SimpleNamespace(args=_Args(quantization))


def _weights_out(idx):
    return {
        f"model.layers.{idx}.mlp.experts.w13.scales": object(),
        f"model.layers.{idx}.mlp.experts.w13.weight": object(),
        f"model.layers.{idx}.mlp.experts.w13.global_scale": object(),
        f"model.layers.{idx}.mlp.experts.w2.scales": object(),
        f"model.layers.{idx}.mlp.experts.w2.weight": object(),
        f"model.layers.{idx}.mlp.experts.w2.global_scale": object(),
    }


def test_declare_injects_nvfp4_entries_for_source_checkpoint():
    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    out = _weights_out(0)
    _declare_expert_formats(_model(quant), {0: "nvfp4"}, out)
    for which in ("w13", "w2"):
        key = f"model.layers.0.mlp.experts.{which}"
        assert quant[key] == {"bits": 4, "group_size": 16, "mode": "nvfp4"}


def test_declare_mxfp8_format():
    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    out = _weights_out(3)
    _declare_expert_formats(_model(quant), {3: "mxfp8"}, out)
    assert quant["model.layers.3.mlp.experts.w13"] == {
        "bits": 8,
        "group_size": 32,
        "mode": "mxfp8",
    }


def test_declare_skips_existing_entries():
    existing = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
    quant = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "model.layers.0.mlp.experts.w13": existing,
    }
    out = _weights_out(0)
    _declare_expert_formats(_model(quant), {0: "nvfp4"}, out)
    assert quant["model.layers.0.mlp.experts.w13"] is existing


def test_declare_skips_layers_without_expert_scales():
    quant = {"group_size": 64, "bits": 4, "mode": "affine"}
    _declare_expert_formats(_model(quant), {0: "nvfp4"}, {})
    assert "model.layers.0.mlp.experts.w13" not in quant


def test_declare_noop_when_quantization_absent():
    quant = None
    _declare_expert_formats(_model(quant), {0: "nvfp4"}, _weights_out(0))
    assert quant is None


def test_sanitize_mlx_lm_weights_declares_entries(monkeypatch):
    import fusion_mlx.patches.inkling2.omlx_impl.loader as loader

    captured = {}

    def fake_layer(d, idx, args, spec, out):
        captured[idx] = dict(d)
        return "nvfp4"

    monkeypatch.setattr(loader, "_lm_layer", fake_layer)

    seen = {}
    monkeypatch.setattr(
        loader,
        "_declare_expert_formats",
        lambda model, formats, out: seen.update(
            formats=dict(formats), out=dict(out), model=model
        ),
    )

    model = _model({"group_size": 64, "bits": 4, "mode": "affine"})
    loader.sanitize_mlx_lm_weights(model, {})
    assert seen["formats"] == {}
    assert seen["model"] is model
