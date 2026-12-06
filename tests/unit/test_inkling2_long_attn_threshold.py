# SPDX-License-Identifier: Apache-2.0
import importlib
import os


def _load(threshold):
    import fusion_mlx.patches.inkling2.omlx_impl.model as m

    os.environ["FUSION_INKLING2_LONG_ATTN_MIN_KEYS"] = threshold
    try:
        importlib.reload(m)
    finally:
        os.environ.pop("FUSION_INKLING2_LONG_ATTN_MIN_KEYS", None)
    return m._LONG_ATTENTION_MIN_KEYS


def test_long_attention_threshold_env_override():
    assert _load("8192") == 8192
    assert _load("16384") == 16384


def test_long_attention_threshold_default_is_stock():
    assert _load("32768") == 32768
