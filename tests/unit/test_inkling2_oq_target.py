import json

import pytest

from fusion_mlx.speculative.inkling2.oq_target import (
    _attn_dims,
    _split_rows,
    _write_config,
    is_oq_layout,
)


@pytest.fixture
def oq_config():
    return {
        "model_type": "inkling2_loop",
        "text_config": {
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "d_rel": 4,
            "sconv_kernel_size": 4,
            "loop_config": {"core_start": 2, "core_end": 4, "gate_rank": 8},
        },
        "quantization": {
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
            "model.embed": {"bits": 8, "group_size": 64, "mode": "affine"},
            "lm_head": {"bits": 8, "group_size": 64, "mode": "affine"},
            "model.layers.0.attn.in_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
            "model.layers.0.attn.o_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
            "model.layers.0.mlp.experts.w13": {
                "bits": 4,
                "group_size": 16,
                "mode": "nvfp4",
            },
            "model.layers.0.mlp.experts.w2": {
                "bits": 4,
                "group_size": 16,
                "mode": "nvfp4",
            },
            "model.layers.1.attn.q_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
            "model.layers.1.attn.k_proj": {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            },
        },
        "vision_config": {"hidden_size": 32},
    }


def test_attn_dims(oq_config):
    dims = _attn_dims(oq_config)
    assert dims["sliding"]["q"] == 32
    assert dims["sliding"]["k"] == 16
    assert dims["sliding"]["r"] == 16
    assert dims["sliding"]["sink"] == 4
    assert dims["full"]["taps"] == 8
    assert dims["kernel"] == 4
    assert dims["core"] == [2, 3]
    assert dims["gate_rank"] == 8


def test_split_rows():
    parts = _split_rows([0, 1, 2, 3, 4, 5, 6], [3, 2])
    assert [list(p) for p in parts] == [[0, 1, 2], [3, 4], [5, 6]]
    parts = _split_rows([0, 1, 2, 3], [2, 2])
    assert [list(p) for p in parts] == [[0, 1], [2, 3]]


def test_is_oq_layout(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.attn.in_proj.weight": "a.safetensors",
                    "model.layers.0.attn.o_proj.weight": "a.safetensors",
                }
            }
        )
    )
    assert is_oq_layout(tmp_path) is True
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.layers.0.self_attn.q_proj.weight": "a"
                }
            }
        )
    )
    assert is_oq_layout(tmp_path) is False


def test_write_config_rekeys_quantization(tmp_path, oq_config):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "config.json").write_text(json.dumps(oq_config))
    _write_config(str(src), str(dst), oq_config, full_layers=[1])
    out = json.loads((dst / "config.json").read_text())
    # Vision tower dropped for text-only serving.
    assert "vision_config" not in out
    q = out["quantization"]
    assert "model.layers.0.attn.in_proj" not in q
    assert q["model.language_model.layers.0.self_attn.q_proj"]["bits"] == 8
    assert q["model.language_model.layers.0.self_attn.sink_proj"]["mode"] == "affine"
    assert q["model.language_model.layers.0.self_attn.o_proj"]["bits"] == 8
    gate_up = q["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    assert gate_up["mode"] == "nvfp4"
    assert gate_up["global_scale"] is True
    down = q["model.language_model.layers.0.mlp.experts.down_proj"]
    assert down["global_scale"] is True
    # Full-layer q_proj splits into q/r/gate/sink; k_proj also feeds the
    # dynamic short-conv weight_proj.
    for name in ("q_proj", "r_proj", "gate_proj", "sink_proj"):
        assert f"model.language_model.layers.1.self_attn.{name}" in q
    assert q["model.language_model.layers.1.self_attn.k_sconv.weight_proj"]["bits"] == 8
    assert q["model.language_model.layers.1.self_attn.v_sconv.weight_proj"]["bits"] == 8
    assert "model.embed" not in q
    assert "model.language_model.embed_tokens" in q
    assert q["lm_head"]["bits"] == 8
    # Message gates must stay unquantized.
    assert not any("message_gate" in key for key in q)
