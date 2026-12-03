import mlx.core as mx
import numpy as np
import pytest

from fusion_mlx.custom_kernels.moe_router import (
    _ext,
    import_error,
    is_native_available,
)

pytestmark = pytest.mark.skipif(
    not is_native_available(),
    reason=f"native moe_router extension not built: {import_error()}",
)


def _oracle(scores, bias, scale=1.0, k=8):
    from mlx_lm.models.kimi_linear import _group_expert_select

    inds, wts = _group_expert_select(scores, bias, k, 1, 1, scale, True, "sigmoid")
    return inds.astype(mx.int32), wts


def test_output_shapes_and_dtypes():
    scores = mx.random.normal((3, 256)).astype(mx.bfloat16)
    bias = mx.zeros((256,), dtype=mx.bfloat16)
    scale = mx.array([1.0], dtype=mx.float32)
    inds, wts = _ext.moe_fused_router(scores, bias, scale, 8)
    assert inds.shape == (3, 8)
    assert wts.shape == (3, 8)
    assert inds.dtype == mx.int32
    assert wts.dtype == mx.bfloat16
    mx.eval(inds, wts)


def test_topk_and_renorm_match_oracle():
    rng = np.random.default_rng(42)
    gates_np = rng.standard_normal((17, 256)).astype(np.float32)
    bias_np = (rng.standard_normal(256) * 0.05).astype(np.float32)
    gates = mx.array(gates_np).astype(mx.bfloat16)
    bias = mx.array(bias_np).astype(mx.bfloat16)
    scale = mx.array([1.0], dtype=mx.float32)

    scores = mx.sigmoid(gates)
    inds_n, wts_n = _ext.moe_fused_router(scores, bias, scale, 8)
    mx.eval(inds_n, wts_n)
    inds_o, wts_o = _oracle(gates, bias, 1.0, 8)
    mx.eval(inds_o, wts_o)

    i1 = np.sort(np.asarray(inds_n), axis=-1)
    i2 = np.sort(np.asarray(inds_o), axis=-1)
    np.testing.assert_array_equal(i1, i2)
    w1 = np.asarray(wts_n.astype(mx.float32))
    w2 = np.asarray(wts_o.astype(mx.float32))
    perm2 = np.argsort(np.asarray(inds_o), axis=-1)
    w2_sorted = np.take_along_axis(w2, perm2, axis=-1)
    perm1 = np.argsort(np.asarray(inds_n), axis=-1)
    w1_sorted = np.take_along_axis(w1, perm1, axis=-1)
    assert float(np.max(np.abs(w1_sorted - w2_sorted))) < 5e-2


def test_rejects_non_256_experts():
    scores = mx.random.normal((2, 128)).astype(mx.bfloat16)
    bias = mx.zeros((128,), dtype=mx.bfloat16)
    scale = mx.array([1.0], dtype=mx.float32)
    with pytest.raises(Exception):
        _ext.moe_fused_router(scores, bias, scale, 8)
