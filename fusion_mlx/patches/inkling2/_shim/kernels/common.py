# Copyright © 2026 Apple Inc.
# Vendored verbatim from mlx-lm (PR #2086 base, "New models layout").
# fusion-migration: installed mlx-lm 0.32.3.dev8 lacks mlx_lm.kernels.common.

from functools import lru_cache

import mlx.core as mx

__all__ = [
    "BLOCK_SUM_HEADER",
    "row_threads",
    "scalar",
]

BLOCK_SUM_HEADER = """
template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < TG / 32 ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}
"""


@lru_cache
def scalar(value: float, dtype: mx.Dtype = mx.float32) -> mx.array:
    return mx.array(value, dtype=dtype)


def row_threads(dim: int) -> int:
    return min(1024, max(32, dim // 8 // 32 * 32))
