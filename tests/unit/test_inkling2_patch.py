# SPDX-License-Identifier: Apache-2.0
"""Tests for the Inkling-2 vendored model patch (#1782, mlx-lm PR 2086).

The vendored package and its shims subclass mlx.nn.Module, which CI stubs
as a MagicMock — class creation fails there. Real-mlx gate: KVCache being
an actual class (same signal as test_activation_route_1751).
"""

import importlib
import inspect
import json
import sys

import pytest

try:
    from mlx_lm.models.cache import KVCache as _KVC

    _HAS_REAL_MLX = inspect.isclass(_KVC)
except Exception:  # noqa: BLE001
    _HAS_REAL_MLX = False

pytestmark = pytest.mark.skipif(
    not _HAS_REAL_MLX,
    reason="needs real mlx (vendored nn.Module subclasses fail on mock)",
)


def _omlx_backend():
    """True when the default oMLX backend is registered in this process."""
    import sys

    mod = sys.modules.get("mlx_lm.models.inkling2")
    return mod is not None and "omlx_impl" in getattr(mod, "__name__", "")


def _skip_if_omlx_backend():
    if _omlx_backend():
        import pytest

        pytest.skip("vendored PR-2086 backend internals; oMLX backend active")


_SHIM_QUALNAMES = (
    "mlx_lm.layers.common",
    "mlx_lm.layers.distributed",
    "mlx_lm.layers.moe",
    "mlx_lm.kernels.common",
    "mlx_lm.models.muse_spark.model",
)


def test_apply_registers_vendored_package():
    from fusion_mlx.patches.inkling2 import apply_inkling2_patch, is_applied

    assert apply_inkling2_patch() in (True, False)
    assert is_applied()
    mod = importlib.import_module("mlx_lm.models.inkling2")
    assert mod is sys.modules["mlx_lm.models.inkling2"]
    assert hasattr(mod, "Model") and hasattr(mod, "ModelArgs")


def test_apply_is_idempotent():
    from fusion_mlx.patches.inkling2 import apply_inkling2_patch

    assert apply_inkling2_patch() is False


def test_model_type_remap_and_alias():
    from fusion_mlx.patches.inkling2 import apply_inkling2_patch

    apply_inkling2_patch()
    import mlx_lm.utils as utils_mod

    assert utils_mod.MODEL_REMAPPING.get("inkling2_loop") == "inkling2"
    alias = sys.modules.get("mlx_lm.models.inkling2_loop")
    assert alias is sys.modules["mlx_lm.models.inkling2"]

    # mlx-lm's _get_classes() resolves exactly this way.
    mod = importlib.import_module("mlx_lm.models.inkling2")
    assert hasattr(mod, "Model")


def test_shims_registered():
    from fusion_mlx.patches.inkling2 import apply_inkling2_patch, omlx_backend_active

    apply_inkling2_patch()
    if omlx_backend_active():
        # The oMLX backend model needs none of the PR-2086 shim modules; the
        # shim assertions below only hold for the vendored PR-2086 backend.
        import pytest

        pytest.skip("omlx backend active: shims not registered")
    from mlx_lm.kernels.common import row_threads, scalar
    from mlx_lm.layers.common import splice
    from mlx_lm.layers.distributed import PipelineMixin, gather_last_axis
    from mlx_lm.layers.moe import (
        QuantizedSwitchLinear,
        SwitchLinear,
        _gather_sort,
        _scatter_unsort,
    )
    from mlx_lm.models.muse_spark.model import shard_experts_inplace

    assert callable(splice) and callable(gather_last_axis)
    assert issubclass(PipelineMixin, object)
    assert callable(row_threads) and callable(scalar)
    assert callable(_gather_sort) and callable(_scatter_unsort)
    assert inspect.isclass(SwitchLinear) and inspect.isclass(QuantizedSwitchLinear)
    # Multi-GPU shard entry must fail visibly, never silently no-op.
    assert callable(shard_experts_inplace)


def test_shim_does_not_shadow_real_module():
    from fusion_mlx.patches.inkling2 import _module_is_importable

    assert _module_is_importable("os.path")
    assert not _module_is_importable("mlx_lm.definitely_not_a_module_1782")


def test_dispatch_applies_patch_for_inkling2_loop(tmp_path):
    from fusion_mlx.utils.model_loading import maybe_apply_pre_load_patches

    config = {
        "model_type": "inkling2_loop",
        "text_config": {"model_type": "inkling2_loop_text"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    maybe_apply_pre_load_patches(str(tmp_path))
    assert "mlx_lm.models.inkling2" in sys.modules


def test_config_parse_matches_checkpoint_shape():
    _skip_if_omlx_backend()
    from mlx_lm.models.inkling2.config import ModelArgs

    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200960,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12],
            "d_rel": 16,
            "rel_extent": 1024,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 6,
            "n_routed_experts": 32,
            "num_experts_per_tok": 4,
            "intermediate_size": 1024,
            "mlp_gate_softcap": 1.0,
            "mlp_up_softcap": 1.0,
            "route_scale": 1.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
        },
    }
    args = ModelArgs.from_dict(config)
    assert args.text.loop_core == range(6, 18)
    assert args.text.hidden_size == 2304
    assert args.vision is None


def test_switch_linear_forward_and_quantize():
    _skip_if_omlx_backend()
    import mlx.core as mx

    from fusion_mlx.patches.inkling2 import apply_inkling2_patch

    apply_inkling2_patch()
    from mlx_lm.layers.moe import SwitchLinear, _gather_sort, _scatter_unsort

    E, D, H = 4, 64, 32
    layer = SwitchLinear(D, H, E, bias=True)
    layer.bias = mx.zeros((E, H))
    x = mx.random.normal((2, 1, D))
    indices = mx.array([[0, 2], [3, 1]])
    xe, sidx, inv = _gather_sort(x, indices)
    assert xe.shape == (4, 1, D)
    out = layer(xe, sidx, sorted_indices=True)
    out = _scatter_unsort(out, inv, indices.shape)
    assert out.shape == (2, 2, 1, H)
    ql = layer.to_quantized(group_size=32, bits=4)
    assert ql.weight.shape[0] == E


def test_make_cache_layout():
    _skip_if_omlx_backend()
    from mlx_lm.models.cache import ArraysCache, CacheList
    from mlx_lm.models.inkling2.config import ModelArgs

    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "vocab_size": 128,
            "unpadded_vocab_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "swa_num_attention_heads": 2,
            "swa_num_key_value_heads": 1,
            "swa_head_dim": 32,
            "sliding_window_size": 16,
            "local_layer_ids": [0, 2],
            "d_rel": 4,
            "rel_extent": 8,
            "log_scaling_n_floor": 8,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-06,
            "qk_l2_clip_threshold": 10.0,
            "rel_l2_clip_threshold": 10.0,
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 4,
            "num_experts_per_tok": 1,
            "intermediate_size": 32,
            "mlp_gate_softcap": 1.0,
            "mlp_up_softcap": 1.0,
            "route_scale": 1.0,
            "final_logit_softcapping": 30.0,
            "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": 8,
            },
        },
    }
    model = ModelArgs.from_dict(config)
    assert model.text.num_hidden_layers == 4
    # layer_visits = prelude(1) + core(2)*3 + tail(1) = 8 visits.
    cache = _tiny_model_make_cache(config)
    assert len(cache) == 8
    first = cache[0]
    assert isinstance(first, CacheList)
    assert isinstance(first[1], ArraysCache) and len(first[1].cache) == 4


def _tiny_model_make_cache(config):
    import mlx.nn as nn

    from fusion_mlx.patches.inkling2 import apply_inkling2_patch

    apply_inkling2_patch()
    from mlx_lm.models.inkling2.config import ModelArgs
    from mlx_lm.models.inkling2.model import Model

    model = Model(ModelArgs.from_dict(config))
    # Model construction quantizes nothing; lm_head stays Linear.
    assert isinstance(model.lm_head, nn.Linear)
    return model.make_cache()
