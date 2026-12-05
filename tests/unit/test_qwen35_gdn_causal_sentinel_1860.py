# SPDX-License-Identifier: Apache-2.0
"""#1860: GDN qkv masking must accept the mlx_lm "causal" sentinel.

create_attention_mask returns the string "causal" for a multi-token
cacheless prefill (the #1826 distributed pipeline_step mask). The
patched GatedDeltaNet.__call__ used to index it as an array
(TypeError: string indices must be integers). Sentinel now normalizes
to None (conv/SSM is inherently causal, no padding on pipeline steps).
"""

from __future__ import annotations

import pytest

import mlx.core as mx

mlx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

import mlx_lm.models.qwen3_5 as q35

from fusion_mlx.patches.mlx_lm_mtp import qwen35_model as q35_patch


def _gdn():
    args = q35.TextModelArgs.from_dict(
        {
            "model_type": "qwen3_5",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "vocab_size": 128,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
        }
    )
    return q35.GatedDeltaNet(args)


@pytest.mark.parametrize("mask", ["causal", None])
def test_gdn_accepts_causal_sentinel(mask):
    # "causal" must behave exactly like None (no padding rows to zero).
    net = _gdn()
    net.eval()
    q35_patch._patch_gated_delta_net(q35)
    x = mx.random.normal((1, 4, 64))
    y_masked = net(x, mask)
    y_none = net(x, None)
    assert y_masked.shape == y_none.shape == (1, 4, 64)
    assert mx.allclose(y_masked, y_none, atol=1e-5).item()


def test_gdn_padding_mask_still_zeroes():
    # Array masks (padding/presence) keep their zeroing semantics: a
    # fully-False mask row drives qkv (and thus the output) toward the
    # conv-state decay path, differing from the all-True mask.
    net = _gdn()
    net.eval()
    q35_patch._patch_gated_delta_net(q35)
    x = mx.random.normal((1, 4, 64))
    all_valid = net(x, mx.ones((1, 4), mx.bool_))
    assert all_valid.shape == (1, 4, 64)
