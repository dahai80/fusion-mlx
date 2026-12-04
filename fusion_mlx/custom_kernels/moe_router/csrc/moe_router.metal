// Fused MoE router: bias-add + exact top-K + renormalize + scaling.
// One threadgroup (E threads) per token row; iterative shared-memory argmax.
// Input `scores` is the POST-sigmoid router score (the native mx.sigmoid op is
// deliberately kept outside: MLX's bf16 sigmoid uses a fast path that cannot
// be reproduced with fp32 exp in a custom kernel, which flips top-K boundary
// picks; see MlxGEMM-research docs/2026-12-02-moe-kimi-recon.md).
// Selection uses O-quantized biased scores (matches MLX bf16 add semantics).
// Weights are taken from the UNBIASED sigmoid score at the selected index,
// then renormalized over the K picks and scaled (matches
// mlx_lm _group_expert_select with n_expert_group=1, renormalize=True).

#include "mlx/backend/metal/kernels/utils.h"

#define MOE_ROUTER_TOPK_BLOCK                                         \
  for (int k = 0; k < K; ++k) {                                       \
    if (sl == 0) {                                                    \
      float m = sh[sgid * 32];                                        \
      int idx = sgid * 32;                                            \
      for (int i = 1; i < 32; ++i) {                                  \
        float c = sh[sgid * 32 + i];                                  \
        if (c > m) { m = c; idx = sgid * 32 + i; }                    \
      }                                                               \
      sgmax[sgid] = m;                                                \
      sgidx[sgid] = idx;                                              \
    }                                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);                  \
    if (lane == 0) {                                                  \
      float m = sgmax[0];                                             \
      int pick = sgidx[0];                                            \
      for (int g = 1; g < 8; ++g) {                                   \
        if (sgmax[g] > m) { m = sgmax[g]; pick = sgidx[g]; }          \
      }                                                               \
      inds[row * K + k] = pick;                                       \
      wts[row * K + k] = static_cast<O>(orig[pick]);                  \
      sh[pick] = -3.0e38f;                                            \
    }                                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);                  \
  }                                                                   \
  if (lane == 0) {                                                    \
    float sum = 0.0f;                                                 \
    for (int k = 0; k < K; ++k) { sum += wts[row * K + k]; }          \
    for (int k = 0; k < K; ++k) {                                     \
      float w = wts[row * K + k] / (sum + 1e-20f) * scale_f;          \
      wts[row * K + k] = static_cast<O>(w);                           \
    }                                                                 \
  }

template <typename T, typename O, int E, int K>
kernel void moe_router_e256_k8(
    device const T* scores [[buffer(0)]],
    device const T* bias [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device int* inds [[buffer(3)]],
    device O* wts [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sl [[thread_index_in_simdgroup]]) {
  const float scale_f = scale[0];
  device const T* srow = scores + (size_t)gid * E;
  threadgroup float sh[E];
  threadgroup float orig[E];
  threadgroup float sgmax[8];
  threadgroup int sgidx[8];
  float sig = static_cast<float>(srow[lane]);
  float b = static_cast<float>(static_cast<O>(bias[lane]));
  orig[lane] = sig;
  sh[lane] = static_cast<float>(static_cast<O>(sig + b));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row = gid;
  MOE_ROUTER_TOPK_BLOCK
}

#define INSTANTIATE_MOE_ROUTER(T, O)                                  \
  template [[host_name("moe_router_bfloat16_e256_k8")]] kernel void   \
  moe_router_e256_k8<bfloat16_t, bfloat16_t, 256, 8>(                 \
      device const bfloat16_t*, device const bfloat16_t*,             \
      device const float*, device int*, device bfloat16_t*,           \
      uint, uint, uint, uint);                                        \
  template [[host_name("moe_router_float16_e256_k8")]] kernel void    \
  moe_router_e256_k8<float16_t, float16_t, 256, 8>(                   \
      device const float16_t*, device const float16_t*,               \
      device const float*, device int*, device float16_t*,            \
      uint, uint, uint, uint);                                        \
  template [[host_name("moe_router_float32_e256_k8")]] kernel void    \
  moe_router_e256_k8<float, float, 256, 8>(                           \
      device const float*, device const float*,                       \
      device const float*, device int*, device float*,                \
      uint, uint, uint, uint);

INSTANTIATE_MOE_ROUTER(T, O)
