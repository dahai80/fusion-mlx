# Routed-expert projection for short verify blocks, grouped by expert.
#
# Port of oMLX 0.8.4 omlx/patches/moe_verify_gather.py (Apache-2.0).
#
# A verify block routes every row to its own top-k experts, and stock
# ``gather_qmm`` runs one quantized mat-vec per (row, expert) pair in
# routing order, so the same expert weights are fetched once per row that
# selects them. This kernel runs the same pairs one threadgroup per pair
# and output tile, but in expert order (``pair_order`` ranks the pairs by
# (expert, pair index) on the GPU), so pairs sharing an expert run back to
# back and read the expert tile from cache. Per pair the arithmetic is
# MLX's ``qmv_fast``/``qmv`` traversal, transcribed from MLX quantized.h,
# so each output equals the ``gather_qmm`` output bit for bit.
#
# Kill switch: FUSION_INKLING2_VERIFY_MOE_GATHER=0 restores the stock
# gather_qmm path.
import logging
import os
from functools import cache

import mlx.core as mx

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("FUSION_INKLING2_VERIFY_MOE_GATHER", "1") != "0"

MAX_ROWS = 8
_BITS = (4,)
_GROUP_SIZES = (64,)

_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR = 32 / BITS;
constant constexpr int BYTES_PER_PACK = 4;
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1] / 16.0f;
    x_thread[i + 2] = x[i + 2] / 256.0f;
    x_thread[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  for (int i = 0; i < N; i += 4) {
    sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1] / 16.0f;
    x_thread[i + 2] = x[i + 2] / 256.0f;
    x_thread[i + 3] = x[i + 3] / 4096.0f;
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (N / 4); i++) {
    accum +=
        (x_thread[4 * i] * (ws[i] & 0x000f) +
         x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
         x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
         x_thread[4 * i + 3] * (ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}
"""

_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int pair = int(order[threadgroup_position_in_grid.y]);
    // An expert stack can pass 2 GiB, so its offsets need 64 bits.
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (N_SIZE * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc = scales + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs = biases + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
    for (; k < full_limit; k += BLOCK_SIZE) {
      float sum = load_vector<T>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = sc[row * in_vec_size_g];
        float b = bs[row * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    if (!FAST) {
      const int remaining = clamp(
          int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
          0,
          VALUES_PER_THREAD);
      if (remaining > 0) {
        float sum = load_vector_safe<T>(xp, x_thread, remaining);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          const device uint8_t* wl = ws + row * in_vec_size_w;
          float s = sc[row * in_vec_size_g];
          float b = bs[row * in_vec_size_g];
          result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[pair * N_SIZE + out_row + row] = static_cast<T>(v);
      }
    }
"""

# One thread per pair: its rank by (expert, pair index) is its sorted position.
_RANK_SOURCE = r"""
    const uint p = thread_position_in_grid.x;
    if (p >= N_PAIRS) return;
    const uint e = rhs[p];
    uint rank = 0;
    for (uint q = 0; q < N_PAIRS; ++q) {
      const uint f = rhs[q];
      rank += (f < e || (f == e && q < p)) ? 1u : 0u;
    }
    order[rank] = p;
"""


def qmv_fast_layout(k: int, n: int, bits: int, *, gathered: bool = False) -> bool:
    # MLX's one-row affine dispatch: K must align to the kernel block
    # (512 for 4-bit); gathered QMV also requires N % 8 == 0.
    pack_factor = 32 // bits
    return (not gathered or n % 8 == 0) and k % (pack_factor * 2 * 32) == 0


@cache
def _rank_kernel():
    return mx.fast.metal_kernel(
        name="fusion_moe_verify_pair_rank",
        input_names=["rhs"],
        output_names=["order"],
        source=_RANK_SOURCE,
    )


def pair_order(rhs: mx.array) -> mx.array:
    """Pair positions sorted by expert, then by pair index."""
    pairs = int(rhs.shape[0])
    return _rank_kernel()(
        inputs=[rhs],
        template=[("N_PAIRS", pairs)],
        grid=(((pairs + 31) // 32) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(pairs,)],
        output_dtypes=[mx.uint32],
    )[0]


@cache
def _kernel(bits: int, group_size: int, fast: bool):
    header = (
        _HEADER.replace("__BITS__", str(bits))
        .replace("__GS__", str(group_size))
        .replace("__FAST__", "1" if fast else "0")
    )
    return mx.fast.metal_kernel(
        name=f"fusion_moe_verify_gather_b{bits}_gs{group_size}_{int(fast)}",
        input_names=["x", "w", "scales", "biases", "rhs", "order"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


def supported(linear, dtype) -> bool:
    """True when ``linear`` is an affine 4-bit group-64 quantized switch
    linear this kernel matches (no per-expert output bias)."""
    weight = getattr(linear, "weight", None)
    scales = getattr(linear, "scales", None)
    biases = getattr(linear, "biases", None)
    if weight is None or scales is None or biases is None:
        return False
    if getattr(linear, "mode", "affine") != "affine":
        return False
    bits = getattr(linear, "bits", None)
    group_size = getattr(linear, "group_size", None)
    if bits not in _BITS or group_size not in _GROUP_SIZES:
        return False
    n = int(weight.shape[-2])
    k = int(scales.shape[-1]) * group_size
    values_per_thread = (32 // bits) * (
        2 if qmv_fast_layout(k, n, bits, gathered=True) else 1
    )
    return (
        weight.ndim == 3
        and n % 8 == 0
        and k % 8 == 0
        and group_size % values_per_thread == 0
        and scales.dtype == dtype
        and biases.dtype == dtype
        and dtype in (mx.bfloat16, mx.float16)
    )


def gather_qmv(linear, x, rhs, pairs_per_row, order):
    """``gather_qmm`` over P (row, expert) pairs, pairs grouped by expert.

    ``rhs`` holds the expert of each pair; pair ``p`` reads row
    ``p // pairs_per_row`` of ``x`` (``[R, K]``). Returns ``[P, N]``.
    """
    k = int(x.shape[-1])
    n = int(linear.weight.shape[-2])
    pairs = int(rhs.shape[0])
    fast = qmv_fast_layout(k, n, int(linear.bits), gathered=True)
    kernel = _kernel(int(linear.bits), int(linear.group_size), fast)
    return kernel(
        inputs=[x, linear.weight, linear.scales, linear.biases, rhs, order],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("N_PAIRS", pairs),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]


def fused_switch(switch_mlp, x, indices):
    """Fused gate/up then down routed projections for 1..MAX_ROWS rows.

    Returns ``[B, L, top_k, D]`` like the stock gather path, or None when
    the block size or weight format is outside this kernel.
    """
    batch, length, width = x.shape
    rows = batch * length
    gate_up = getattr(switch_mlp, "gate_up_proj", None)
    down = getattr(switch_mlp, "down_proj", None)
    if not (
        0 < rows <= MAX_ROWS
        and gate_up is not None
        and down is not None
        and supported(gate_up, x.dtype)
        and supported(down, x.dtype)
    ):
        return None
    top_k = int(indices.shape[-1])
    pairs = indices.reshape(rows * top_k).astype(mx.uint32)
    order = pair_order(pairs)
    gate_up_out = gather_qmv(gate_up, x.reshape(rows, width), pairs, top_k, order)
    gate, up = mx.split(gate_up_out, 2, axis=-1)
    out = gather_qmv(down, switch_mlp.act_fn(gate, up), pairs, 1, order)
    return out.reshape(batch, length, top_k, -1)
