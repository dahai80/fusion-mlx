// Per-expert fused MoE FFN (masked style: tokens stay in place, no gather).
// Kernel A: for each (token, expert) row, hidden = silu(x@Wg^T) * (x@Wu^T).
// Kernel B: out = hidden @ Wd^T.
// Weights are MLX affine-quantized (bits=4, group_size=64):
//   weight uint32 [E, OUT, IN/8] with element k in nibble k%8 of word k/8
//   (LSB-first), scales/biases [E, OUT, IN/64] with deq = q*scale + bias
//   (matches mlx affine_dequantize semantics).
// x/hidden rows are staged in threadgroup memory.
// T = activation dtype, S = scales/biases dtype (may differ from T).
// Weights/scales use the TRANSPOSED repacked layout so that adjacent threads
// (adjacent output columns) read adjacent addresses:
//   weight uint32 [E, IN/8, OUT], scales/biases [E, IN/64, OUT].
// Two gate_up variants, host-dispatched by row count:
//   moe_ffn_gate_up_  : 1 column per thread — measured faster for small row
//                       counts (rows<=16, decode) where more threadgroups
//                       means better GPU occupancy.
//   moe_ffn_gate_up2_ : 2 columns per thread — ILP + half the x-staging
//                       traffic, measured faster for larger batches.
// down stays 1 column (k_out=2304 is not divisible by 512).

#include "mlx/backend/metal/kernels/utils.h"

#define MOE_FFN_GATE_UP(T, S, SUFFIX)                                         \
  [[kernel, host_name("moe_ffn_gate_up_" #SUFFIX)]]                           \
  kernel void moe_ffn_gate_up_##SUFFIX(                                       \
      device const T* x [[buffer(0)]],                                        \
      device const uint32_t* gate_w [[buffer(1)]],                            \
      device const S* gate_s [[buffer(2)]],                                   \
      device const S* gate_b [[buffer(3)]],                                   \
      device const uint32_t* up_w [[buffer(4)]],                              \
      device const S* up_s [[buffer(5)]],                                     \
      device const S* up_b [[buffer(6)]],                                     \
      device const int* indices [[buffer(7)]],                                \
      device float* hidden [[buffer(8)]],                                     \
      const constant int& topk [[buffer(9)]],                                 \
      const constant int& k_in [[buffer(10)]],                                \
      const constant int& inter [[buffer(11)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = inter / 256;                                            \
    const int row = tgid / tiles;                                             \
    const int m = row / topk;                                                 \
    const int e = indices[row];                                               \
    const int col = (tgid % tiles) * 256 + lane;                              \
    const int kwords = k_in / 8;                                              \
    const int ngroups = k_in / 64;                                            \
    threadgroup float xs[2304];                                               \
    for (int k = lane; k < k_in; k += 256) {                                  \
      xs[k] = static_cast<float>(x[m * k_in + k]);                            \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float gate_acc = 0.0f;                                                    \
    float up_acc = 0.0f;                                                      \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float gq = 0.0f;                                                        \
      float gx = 0.0f;                                                        \
      float uq = 0.0f;                                                        \
      float ux = 0.0f;                                                        \
      const int k0 = g * 64;                                                  \
      const float gsc = static_cast<float>(gate_s[(e * ngroups + g) * inter + col]); \
      const float usc = static_cast<float>(up_s[(e * ngroups + g) * inter + col]);   \
      for (int w = 0; w < 8; ++w) {                                           \
        uint32_t gw = gate_w[(e * kwords + g * 8 + w) * inter + col];         \
        uint32_t uw = up_w[(e * kwords + g * 8 + w) * inter + col];           \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float xk = xs[k0 + w * 8 + nib];                              \
          const uint32_t sh = 4 * nib;                                        \
          gq += xk * static_cast<float>((gw >> sh) & 0xF);                    \
          uq += xk * static_cast<float>((uw >> sh) & 0xF);                    \
          gx += xk;                                                           \
          ux += xk;                                                           \
        }                                                                     \
      }                                                                       \
      const float gbs = static_cast<float>(gate_b[(e * ngroups + g) * inter + col]); \
      const float ubs = static_cast<float>(up_b[(e * ngroups + g) * inter + col]);   \
      gate_acc += gsc * gq + gbs * gx;                                        \
      up_acc += usc * uq + ubs * ux;                                          \
    }                                                                         \
    const float act = gate_acc / (1.0f + exp(-gate_acc));                     \
    hidden[row * inter + col] = act * up_acc;                                 \
  }

#define MOE_FFN_GATE_UP2(T, S, SUFFIX)                                        \
  [[kernel, host_name("moe_ffn_gate_up2_" #SUFFIX)]]                          \
  kernel void moe_ffn_gate_up2_##SUFFIX(                                      \
      device const T* x [[buffer(0)]],                                        \
      device const uint32_t* gate_w [[buffer(1)]],                            \
      device const S* gate_s [[buffer(2)]],                                   \
      device const S* gate_b [[buffer(3)]],                                   \
      device const uint32_t* up_w [[buffer(4)]],                              \
      device const S* up_s [[buffer(5)]],                                     \
      device const S* up_b [[buffer(6)]],                                     \
      device const int* indices [[buffer(7)]],                                \
      device float* hidden [[buffer(8)]],                                     \
      const constant int& topk [[buffer(9)]],                                 \
      const constant int& k_in [[buffer(10)]],                                \
      const constant int& inter [[buffer(11)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = inter / 512;                                            \
    const int row = tgid / tiles;                                             \
    const int m = row / topk;                                                 \
    const int e = indices[row];                                               \
    const int col = (tgid % tiles) * 512 + lane * 2;                          \
    const int kwords = k_in / 8;                                              \
    const int ngroups = k_in / 64;                                            \
    threadgroup float xs[2304];                                               \
    for (int k = lane; k < k_in; k += 256) {                                  \
      xs[k] = static_cast<float>(x[m * k_in + k]);                            \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float gate_acc0 = 0.0f;                                                   \
    float gate_acc1 = 0.0f;                                                   \
    float up_acc0 = 0.0f;                                                     \
    float up_acc1 = 0.0f;                                                     \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float gq0 = 0.0f;                                                       \
      float gx0 = 0.0f;                                                       \
      float uq0 = 0.0f;                                                       \
      float ux0 = 0.0f;                                                       \
      float gq1 = 0.0f;                                                       \
      float uq1 = 0.0f;                                                       \
      const int k0 = g * 64;                                                  \
      const float s0 = static_cast<float>(gate_s[(e * ngroups + g) * inter + col]);     \
      const float s1 = static_cast<float>(gate_s[(e * ngroups + g) * inter + col + 1]); \
      const float us0 = static_cast<float>(up_s[(e * ngroups + g) * inter + col]);      \
      const float us1 = static_cast<float>(up_s[(e * ngroups + g) * inter + col + 1]);  \
      for (int w = 0; w < 8; ++w) {                                           \
        const device uint32_t* gwp = gate_w + (e * kwords + g * 8 + w) * inter + col;\
        const device uint32_t* uwp = up_w + (e * kwords + g * 8 + w) * inter + col;  \
        const uint32_t gw0 = gwp[0];                                          \
        const uint32_t gw1 = gwp[1];                                          \
        const uint32_t uw0 = uwp[0];                                          \
        const uint32_t uw1 = uwp[1];                                          \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float xk = xs[k0 + w * 8 + nib];                              \
          gx0 += xk;                                                          \
          ux0 += xk;                                                          \
          const uint32_t sh = 4 * nib;                                        \
          gq0 += xk * static_cast<float>((gw0 >> sh) & 0xF);                  \
          gq1 += xk * static_cast<float>((gw1 >> sh) & 0xF);                  \
          uq0 += xk * static_cast<float>((uw0 >> sh) & 0xF);                  \
          uq1 += xk * static_cast<float>((uw1 >> sh) & 0xF);                  \
        }                                                                     \
      }                                                                       \
      const float gb0 = static_cast<float>(gate_b[(e * ngroups + g) * inter + col]);    \
      const float gb1 = static_cast<float>(gate_b[(e * ngroups + g) * inter + col + 1]);\
      const float ub0 = static_cast<float>(up_b[(e * ngroups + g) * inter + col]);      \
      const float ub1 = static_cast<float>(up_b[(e * ngroups + g) * inter + col + 1]);  \
      gate_acc0 += s0 * gq0 + gb0 * gx0;                                      \
      gate_acc1 += s1 * gq1 + gb1 * gx0;                                      \
      up_acc0 += us0 * uq0 + ub0 * ux0;                                       \
      up_acc1 += us1 * uq1 + ub1 * ux0;                                       \
    }                                                                         \
    const float act0 = gate_acc0 / (1.0f + exp(-gate_acc0));                  \
    const float act1 = gate_acc1 / (1.0f + exp(-gate_acc1));                  \
    hidden[row * inter + col] = act0 * up_acc0;                               \
    hidden[row * inter + col + 1] = act1 * up_acc1;                           \
  }

#define MOE_FFN_GATE_UP4(T, S, SUFFIX)                                        \
  [[kernel, host_name("moe_ffn_gate_up4_" #SUFFIX)]]                          \
  kernel void moe_ffn_gate_up4_##SUFFIX(                                      \
      device const T* x [[buffer(0)]],                                        \
      device const uint32_t* gate_w [[buffer(1)]],                            \
      device const S* gate_s [[buffer(2)]],                                   \
      device const S* gate_b [[buffer(3)]],                                   \
      device const uint32_t* up_w [[buffer(4)]],                              \
      device const S* up_s [[buffer(5)]],                                     \
      device const S* up_b [[buffer(6)]],                                     \
      device const int* indices [[buffer(7)]],                                \
      device float* hidden [[buffer(8)]],                                     \
      const constant int& topk [[buffer(9)]],                                 \
      const constant int& k_in [[buffer(10)]],                                \
      const constant int& inter [[buffer(11)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = inter / 1024;                                           \
    const int row = tgid / tiles;                                             \
    const int m = row / topk;                                                 \
    const int e = indices[row];                                               \
    const int col = (tgid % tiles) * 1024 + lane * 4;                         \
    const int kwords = k_in / 8;                                              \
    const int ngroups = k_in / 64;                                            \
    threadgroup float xs[2304];                                               \
    for (int k = lane; k < k_in; k += 256) {                                  \
      xs[k] = static_cast<float>(x[m * k_in + k]);                            \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float4 gacc = 0.0f;                                                       \
    float4 uacc = 0.0f;                                                       \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float4 gq = 0.0f;                                                       \
      float4 uq = 0.0f;                                                       \
      float gx = 0.0f;                                                        \
      float ux = 0.0f;                                                        \
      const int k0 = g * 64;                                                  \
      const int sbase = (e * ngroups + g) * inter + col;                      \
      float4 gs = 0.0f;                                                       \
      float4 us = 0.0f;                                                       \
      for (int c = 0; c < 4; ++c) {                                           \
        gs[c] = static_cast<float>(gate_s[sbase + c]);                        \
        us[c] = static_cast<float>(up_s[sbase + c]);                          \
      }                                                                       \
      for (int w = 0; w < 8; ++w) {                                           \
        const device uint4* gwp = (const device uint4*)(gate_w + (e * kwords + g * 8 + w) * inter + col); \
        const device uint4* uwp = (const device uint4*)(up_w + (e * kwords + g * 8 + w) * inter + col);   \
        const uint4 gw = gwp[0];                                              \
        const uint4 uw = uwp[0];                                              \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float xk = xs[k0 + w * 8 + nib];                              \
          gx += xk;                                                           \
          ux += xk;                                                           \
          const uint32_t sh = 4 * nib;                                        \
          for (int c = 0; c < 4; ++c) {                                       \
            gq[c] += xk * static_cast<float>((gw[c] >> sh) & 0xF);            \
            uq[c] += xk * static_cast<float>((uw[c] >> sh) & 0xF);            \
          }                                                                   \
        }                                                                     \
      }                                                                       \
      float4 gb = 0.0f;                                                       \
      float4 ub = 0.0f;                                                       \
      for (int c = 0; c < 4; ++c) {                                           \
        gb[c] = static_cast<float>(gate_b[sbase + c]);                        \
        ub[c] = static_cast<float>(up_b[sbase + c]);                          \
      }                                                                       \
      gacc += gs * gq + gb * gx;                                              \
      uacc += us * uq + ub * ux;                                              \
    }                                                                         \
    const float4 act = gacc / (1.0f + exp(-gacc));                            \
    hidden[row * inter + col] = act[0] * uacc[0];                             \
    hidden[row * inter + col + 1] = act[1] * uacc[1];                         \
    hidden[row * inter + col + 2] = act[2] * uacc[2];                         \
    hidden[row * inter + col + 3] = act[3] * uacc[3];                         \
  }

#define MOE_FFN_DOWN(S, SUFFIX)                                            \
  [[kernel, host_name("moe_ffn_down_" #SUFFIX)]]                              \
  kernel void moe_ffn_down_##SUFFIX(                                          \
      device const float* hidden [[buffer(0)]],                               \
      device const uint32_t* down_w [[buffer(1)]],                            \
      device const S* down_s [[buffer(2)]],                                   \
      device const S* down_b [[buffer(3)]],                                   \
      device const int* indices [[buffer(4)]],                                \
      device float* out [[buffer(5)]],                                        \
      const constant int& topk [[buffer(6)]],                                 \
      const constant int& inter [[buffer(7)]],                                \
      const constant int& k_out [[buffer(8)]],                                \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = k_out / 256;                                            \
    const int row = tgid / tiles;                                             \
    const int e = indices[row];                                               \
    const int col = (tgid % tiles) * 256 + lane;                              \
    const int kwords = inter / 8;                                             \
    const int ngroups = inter / 64;                                           \
    threadgroup float hs[1024];                                               \
    for (int k = lane; k < inter; k += 256) {                                 \
      hs[k] = hidden[row * inter + k];                                        \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float acc = 0.0f;                                                         \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float hq = 0.0f;                                                        \
      float hh = 0.0f;                                                        \
      const int k0 = g * 64;                                                  \
      for (int w = 0; w < 8; ++w) {                                           \
        uint32_t wd = down_w[(e * kwords + g * 8 + w) * k_out + col];         \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float hk = hs[k0 + w * 8 + nib];                              \
          const uint32_t q_v = (wd >> (4 * nib)) & 0xF;                       \
          hq += hk * static_cast<float>(q_v);                                 \
          hh += hk;                                                           \
        }                                                                     \
      }                                                                       \
      const float sc = static_cast<float>(down_s[(e * ngroups + g) * k_out + col]);  \
      const float bs = static_cast<float>(down_b[(e * ngroups + g) * k_out + col]);  \
      acc += sc * hq + bs * hh;                                               \
    }                                                                         \
    out[row * k_out + col] = acc;                                             \
  }

#define INSTANTIATE_GATE_UP(T, TS)                                            \
  MOE_FFN_GATE_UP(T, bfloat16_t, TS##_bfloat16)                               \
  MOE_FFN_GATE_UP(T, float16_t, TS##_float16)                                 \
  MOE_FFN_GATE_UP(T, float, TS##_float32)                                     \
  MOE_FFN_GATE_UP2(T, bfloat16_t, TS##_bfloat16)                              \
  MOE_FFN_GATE_UP2(T, float16_t, TS##_float16)                                \
  MOE_FFN_GATE_UP2(T, float, TS##_float32)                                    \
  MOE_FFN_GATE_UP4(T, bfloat16_t, TS##_bfloat16)                              \
  MOE_FFN_GATE_UP4(T, float16_t, TS##_float16)                                \
  MOE_FFN_GATE_UP4(T, float, TS##_float32)

INSTANTIATE_GATE_UP(bfloat16_t, bfloat16)
INSTANTIATE_GATE_UP(float16_t, float16)
INSTANTIATE_GATE_UP(float, float32)

MOE_FFN_DOWN(bfloat16_t, bfloat16)
MOE_FFN_DOWN(float16_t, float16)
MOE_FFN_DOWN(float, float32)
