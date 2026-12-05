# Verify-width (5-16 rows) 4-bit group-64 quantized matmul on simdgroup
# tensor units, for the inkling2 compiled verify path.
#
# Ported from oMLX patches/m1_verify_mma.py (Apache-2.0), which adapts
# mlx-dspark (src/mlx_dspark/skinny_qmm.py, MIT,
# https://github.com/ARahim3/mlx-dspark), itself crediting TensorFold's
# simd_qmm and llama.cpp's pre-scaled-input trick.
#
# Mechanism: y[M, N] = x[M, K] @ dequant(W[N, K])^T with M in 5..16. The
# weight is operand A of 8x8 simdgroup_matrix MMA fragments; each lane
# holds two packed words of its weight row in registers (no threadgroup
# staging, no barriers in the K loop). The 4-bit nibble field s is masked
# in place (word & (0xF << 4s)) against inputs pre-scaled by 2^-4s (exact
# in fp32), so no shift/extract per step. Group scale/bias factor out:
# acc += scale * P + bias * sum(x). Split-K over simdgroups, fp32
# accumulation. Not bit-identical to stock mx.quantized_matmul (same
# class as oMLX's verify kernels); output shape identical.
#
# Only the 4-bit path is ported: the inkling2 checkpoint is 4-bit
# group-64. Dispatch helper qmm_linear() falls back to
# mx.quantized_matmul whenever any eligibility condition fails, so
# correctness never depends on entering this path.
import logging
import math
import os
from functools import cache

import mlx.core as mx

logger = logging.getLogger(__name__)

# Kill switch: FUSION_INKLING2_VERIFY_MMA=0 routes every call back to the
# stock mx.quantized_matmul path.
_MMA_ON = os.environ.get("FUSION_INKLING2_VERIFY_MMA", "1") == "1"

GROUP = 64
MIN_ROWS = 5
MAX_ROWS = 16
_MIN_N = 1024

_HEADER = r"""
// Element e of a packed word holding two 16-bit inputs, as fp32.
template <typename T>
inline float x_at(uint w, int e) {
  if (metal::is_same_v<T, bfloat>) {
    return as_type<float>((e & 1) ? (w & 0xFFFF0000u) : (w << 16));
  }
  return float(as_type<half2>(w)[e & 1]);
}
"""

_SRC = r"""
  constexpr int G = K / 64;                   // quant groups along K
  constexpr int FIELDS = 8;                   // 4-bit fields per word = MMA steps
  constexpr int WPR = K / 8;                  // packed words per weight row
  const int lane = int(thread_index_in_simdgroup);
  const int c = int(simdgroup_index_in_threadgroup);
  const int fm = ((lane >> 4) << 2) + ((lane >> 1) & 3);       // fragment row
  const int fn = (((lane >> 3) & 1) << 2) + ((lane & 1) << 1);  // fragment col pair
  const int R = X_shape[0];
  const int n0 = int(threadgroup_position_in_grid.x) * (8 * NT);
  const int m0 = int(threadgroup_position_in_grid.y) * (8 * RT);

  int nrow[NT];
  for (int t = 0; t < NT; ++t) nrow[t] = min(n0 + 8 * t + fm, N - 1);
  const device T* x0[RT];
  const device T* x1[RT];
  for (int r = 0; r < RT; ++r) {
    x0[r] = X + size_t(min(m0 + 8 * r + fn, R - 1)) * K;
    x1[r] = X + size_t(min(m0 + 8 * r + fn + 1, R - 1)) * K;
  }
  float acc[RT][NT][2];
  for (int r = 0; r < RT; ++r)
    for (int t = 0; t < NT; ++t) { acc[r][t][0] = 0.0f; acc[r][t][1] = 0.0f; }

  for (int g = c; g < G; g += S) {
    simdgroup_matrix<float, 8, 8> P[RT][NT];
    float sum0[RT], sum1[RT];
    for (int r = 0; r < RT; ++r) {
      sum0[r] = 0.0f; sum1[r] = 0.0f;
      for (int t = 0; t < NT; ++t) P[r][t] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint2 w[NT];
    for (int t = 0; t < NT; ++t)
      w[t] = *(const device uint2*)((const device uint*)Wq + size_t(nrow[t]) * WPR + 8 * g + fn);
    const int xo = 64 * g + FIELDS * fm;      // this lane's 8-input run
    uint4 xa[RT], xb[RT];
    for (int r = 0; r < RT; ++r) {
      xa[r] = *(const device uint4*)(x0[r] + xo);
      xb[r] = *(const device uint4*)(x1[r] + xo);
      for (int e = 0; e < FIELDS; ++e) {
        sum0[r] += x_at<T>(xa[r][e / 2], e);
        sum1[r] += x_at<T>(xb[r][e / 2], e);
      }
    }
    #pragma clang loop unroll(full)
    for (int s = 0; s < FIELDS; ++s) {
      const uint mask = 0xFu << (4 * s);
      const float pre = as_type<float>(uint(127 - 4 * s) << 23);  // 2^-(4s)
      simdgroup_matrix<float, 8, 8> b[RT];
      for (int r = 0; r < RT; ++r) {
        b[r].thread_elements()[0] = x_at<T>(xa[r][s / 2], s) * pre;
        b[r].thread_elements()[1] = x_at<T>(xb[r][s / 2], s) * pre;
      }
      for (int t = 0; t < NT; ++t) {
        simdgroup_matrix<float, 8, 8> a;
        a.thread_elements()[0] = float(w[t].x & mask);
        a.thread_elements()[1] = float(w[t].y & mask);
        for (int r = 0; r < RT; ++r) simdgroup_multiply_accumulate(P[r][t], a, b[r], P[r][t]);
      }
    }
    for (int r = 0; r < RT; ++r) {            // group input sums over the 8 fm lanes
      for (int d = 2; d <= 16; d <<= 1) {
        if (d == 8) continue;
        sum0[r] += simd_shuffle_xor(sum0[r], ushort(d));
        sum1[r] += simd_shuffle_xor(sum1[r], ushort(d));
      }
    }
    for (int t = 0; t < NT; ++t) {
      const float sc = float(SC[size_t(nrow[t]) * G + g]);
      const float bi = float(BI[size_t(nrow[t]) * G + g]);
      for (int r = 0; r < RT; ++r) {
        acc[r][t][0] = fma(bi, sum0[r], fma(sc, P[r][t].thread_elements()[0], acc[r][t][0]));
        acc[r][t][1] = fma(bi, sum1[r], fma(sc, P[r][t].thread_elements()[1], acc[r][t][1]));
      }
    }
  }

  threadgroup float part[S * RT * NT * 64];   // split-K partials
  for (int r = 0; r < RT; ++r)
    for (int t = 0; t < NT; ++t)
      for (int e = 0; e < 2; ++e) part[((c * RT + r) * NT + t) * 64 + fm * 8 + fn + e] = acc[r][t][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = c * 32 + lane; i < RT * NT * 64; i += S * 32) {
    float v = 0.0f;
    for (int q = 0; q < S; ++q) v += part[q * (RT * NT * 64) + i];
    const int r = i / (NT * 64), t = (i / 64) % NT, e = i % 64;
    const int row = m0 + 8 * r + (e % 8), n = n0 + 8 * t + (e / 8);
    if (row < R && n < N) OUT[size_t(row) * N + n] = T(v);
  }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="fusion_verify_mma_qmm4",
        input_names=["X", "Wq", "SC", "BI"],
        output_names=["OUT"],
        source=_SRC,
        header=_HEADER,
    )


def _geometry(n: int) -> tuple[int, int]:
    # Single row tile (RT=1); 4 x 8 simdgroups for wide outputs, 2 x 8 for
    # small N (matches oMLX's measured windows; N >= 1024 is gated below).
    if n >= 4096:
        return 4, 8
    return 2, 8


def eligible(
    M: int, K: int, N: int, bits: int, group_size: int, dtype, mode: str
) -> bool:
    return (
        int(bits) == 4
        and int(group_size) == GROUP
        and mode == "affine"
        and MIN_ROWS <= int(M) <= MAX_ROWS
        and dtype in (mx.float16, mx.bfloat16)
        and int(K) % GROUP == 0
        and int(N) % 8 == 0
        and int(N) >= _MIN_N
    )


def mma_qmm(x2, w_q, scales, biases):
    """(M, K) x (N, K)^T -> (M, N), 4-bit affine groups of 64, M in 5..16."""
    rows, k = int(x2.shape[0]), int(x2.shape[1])
    n = int(w_q.shape[0])
    rt = 1
    nt, s = _geometry(n)
    (y,) = _kernel()(
        inputs=[x2, w_q, scales, biases],
        template=[
            ("T", x2.dtype),
            ("K", k),
            ("N", n),
            ("NT", nt),
            ("RT", rt),
            ("S", s),
        ],
        grid=(math.ceil(n / (8 * nt)) * s * 32, math.ceil(rows / (8 * rt)), 1),
        threadgroup=(s * 32, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x2.dtype],
    )
    return y


def qmm_linear(x, layer):
    """Dispatch a QuantizedLinear call on x (..., K) through the MMA kernel
    when the verify-width conditions hold, else fall back to stock
    mx.quantized_matmul. Output dtype/shape match the stock path."""
    K = layer.weight.shape[1]
    N = layer.weight.shape[0]
    M = int(x.size // K)
    if _MMA_ON and eligible(M, K, N, layer.bits, layer.group_size, x.dtype, layer.mode):
        y = mma_qmm(x.reshape(M, K), layer.weight, layer.scales, layer.biases)
        y = y.reshape(*x.shape[:-1], N)
    else:
        y = mx.quantized_matmul(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            transpose=True,
            group_size=layer.group_size,
            bits=layer.bits,
        )
    bias = getattr(layer, "bias", None)
    if bias is not None:
        y = y + bias
    return y
