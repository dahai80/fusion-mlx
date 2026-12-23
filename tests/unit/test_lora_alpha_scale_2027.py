# SPDX-License-Identifier: Apache-2.0
# Issue #2027: fine-tune services passed lora_alpha directly as mlx-lm's raw
# `scale` multiplier. mlx-lm applies scale as y + scale * (B@A) (raw), not
# the HF convention where the effective multiplier is alpha/rank. With
# rank 128 / alpha 256 the engine applied a 128x over-amplified update.
import pytest

from fusion_mlx.training.service import FineTuneConfig, lora_scale


def test_lora_scale_divides_alpha_by_rank():
    assert lora_scale(256, 128) == pytest.approx(2.0)


def test_lora_scale_default_config_matches_hf_convention():
    cfg = FineTuneConfig()
    assert lora_scale(cfg.lora_alpha, cfg.lora_rank) == pytest.approx(2.0)


def test_lora_scale_zero_rank_does_not_raise():
    assert lora_scale(16, 0) == pytest.approx(16.0)


def test_to_mlx_args_scale_is_alpha_over_rank():
    cfg = FineTuneConfig(lora_rank=128, lora_alpha=256)
    args = cfg.to_mlx_args("/tmp/adt", "/tmp/data", "/tmp/model")
    assert args.lora_parameters["scale"] == pytest.approx(2.0)
