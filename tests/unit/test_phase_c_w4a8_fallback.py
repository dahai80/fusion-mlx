# SPDX-License-Identifier: Apache-2.0
"""Phase C w4a8_fused_matmul fallback argument-order regression tests.

mx.quantized_matmul takes (activations, w, scales, biases). The Phase C
fallback passed the packed weight triple first, so every real-MLX call
failed with "The weight matrix should be uint32 but received float16".
These tests run against real MLX (no mock) and must stay exact against
the upstream primitive used as oracle.
"""

import pytest

mx = pytest.importorskip("mlx.core")


def test_w4a8_fused_matmul_fallback_matches_quantized_matmul_oracle():
    from fusion_mlx.custom_kernels.phase_c import w4a8_fused_matmul

    x = mx.random.normal((1, 64), dtype=mx.float16)
    w_fp = mx.random.normal((4, 64), dtype=mx.float16) * 0.3
    w, s, b = mx.quantize(w_fp, group_size=64, bits=4)
    oracle = mx.quantized_matmul(x, w, s, b, group_size=64, bits=4)
    mx.eval(oracle)
    out = w4a8_fused_matmul(w, s, b, x, group_size=64, bits=4)
    mx.eval(out)
    assert out.shape == (1, 4)
    assert mx.allclose(out, oracle, atol=1e-6).item()


def test_w4a8_fused_matmul_fallback_batched_x_wt_semantics():
    from fusion_mlx.custom_kernels.phase_c import w4a8_fused_matmul

    x = mx.random.normal((3, 64), dtype=mx.float16) * 0.3
    w_fp = mx.random.normal((8, 64), dtype=mx.float16) * 0.3
    w, s, b = mx.quantize(w_fp, group_size=64, bits=4)
    out = w4a8_fused_matmul(w, s, b, x, group_size=64, bits=4)
    mx.eval(out)
    assert out.shape == (3, 8)
    # Linear semantics: x @ W.T within W4 quantization error.
    w_dq = mx.dequantize(w, s, b, group_size=64, bits=4)
    ref = x @ w_dq.T
    mx.eval(ref)
    assert mx.allclose(out, ref, atol=0.1).item()
