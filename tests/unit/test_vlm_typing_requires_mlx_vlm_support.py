# SPDX-License-Identifier: Apache-2.0
# A checkpoint with a vision sub-config must only be typed VLM when
# mlx-vlm can actually load its model_type; otherwise the VLM engine
# crashes at startup with "Model type X not supported" (measured on
# Qwen4-35B-A3B-oQ4e-mtp / qwen4_moe, which ships vision_config +
# processor_config but has no mlx_vlm module yet).

import json

import pytest

from fusion_mlx.pool.model_discovery import (
    detect_model_type,
    mlx_vlm_supports_model_type,
)


@pytest.fixture
def vision_text_checkpoint(tmp_path, monkeypatch):
    model_dir = tmp_path / "qwen4-35b"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "vision_config": {"depth": 8, "hidden_size": 1024},
            }
        )
    )
    (model_dir / "processor_config.json").write_text(json.dumps({}))
    return model_dir


def test_unsupported_vision_config_types_as_llm(vision_text_checkpoint, monkeypatch):
    monkeypatch.delitem(fusion_vlm_support_cache(), "qwen4_moe", raising=False)
    assert mlx_vlm_supports_model_type("qwen4_moe") is False
    assert detect_model_type(vision_text_checkpoint) == "llm"


def test_supported_vision_config_still_vlm(tmp_path, monkeypatch):
    model_dir = tmp_path / "qwen3-5-vl"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"depth": 4, "hidden_size": 512},
            }
        )
    )
    monkeypatch.delitem(fusion_vlm_support_cache(), "qwen3_5_moe", raising=False)
    assert detect_model_type(model_dir) == "vlm"


def fusion_vlm_support_cache():
    from fusion_mlx.pool import model_discovery

    return model_discovery._mlx_vlm_support_cache
