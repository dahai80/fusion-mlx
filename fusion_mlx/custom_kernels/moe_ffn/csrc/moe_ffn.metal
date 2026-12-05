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

// Sorted-panel variants: the host sorts routed rows by expert id, so a
// threadgroup covers TWO CONSECUTIVE ROWS OF THE SAME EXPERT and each
// weight word / nibble extraction is amortized over both rows. Targets the
// large-rows regime (rows>512) where weight DRAM traffic dominates: with
// rows/256 experts collisions, grouping same-expert rows divides weight
// traffic by ~R. hidden/out are in SORTED row order; the host un-permutes.
#define MOE_FFN_GATE_UP_S2(T, S, SUFFIX)                                      \
  [[kernel, host_name("moe_ffn_gate_up_s2_" #SUFFIX)]]                        \
  kernel void moe_ffn_gate_up_s2_##SUFFIX(                                    \
      device const T* x [[buffer(0)]],                                        \
      device const uint32_t* gate_w [[buffer(1)]],                            \
      device const S* gate_s [[buffer(2)]],                                   \
      device const S* gate_b [[buffer(3)]],                                   \
      device const uint32_t* up_w [[buffer(4)]],                              \
      device const S* up_s [[buffer(5)]],                                     \
      device const S* up_b [[buffer(6)]],                                     \
      device const int* indices [[buffer(7)]],                                \
      device const int* perm [[buffer(8)]],                                   \
      device float* hidden [[buffer(9)]],                                     \
      const constant int& topk [[buffer(10)]],                                \
      const constant int& k_in [[buffer(11)]],                                \
      const constant int& inter [[buffer(12)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = inter / 256;                                            \
    const int pair = tgid / tiles;                                            \
    const int row0 = pair * 2;                                                \
    const int col = (tgid % tiles) * 256 + lane;                              \
    const int e0 = indices[row0];                                             \
    const int e1 = indices[row0 + 1];                                         \
    const bool same = (e0 == e1);                                             \
    const int m0 = perm[row0] / topk;                                         \
    const int m1 = perm[row0 + 1] / topk;                                     \
    const int kwords = k_in / 8;                                              \
    const int ngroups = k_in / 64;                                            \
    threadgroup float xs[2][2304];                                            \
    for (int k = lane; k < k_in; k += 256) {                                  \
      xs[0][k] = static_cast<float>(x[m0 * k_in + k]);                        \
      xs[1][k] = static_cast<float>(x[m1 * k_in + k]);                        \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float gate_acc0 = 0.0f;                                                   \
    float gate_acc1 = 0.0f;                                                   \
    float up_acc0 = 0.0f;                                                     \
    float up_acc1 = 0.0f;                                                     \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float gx0 = 0.0f;                                                       \
      float gx1 = 0.0f;                                                       \
      float ux0 = 0.0f;                                                       \
      float ux1 = 0.0f;                                                       \
      const int k0 = g * 64;                                                  \
      const int sbase0 = (e0 * ngroups + g) * inter + col;                    \
      const int sbase1 = (e1 * ngroups + g) * inter + col;                    \
      const float gsc0 = static_cast<float>(gate_s[sbase0]);                  \
      const float usc0 = static_cast<float>(up_s[sbase0]);                    \
      const float gsc1 = same ? gsc0 : static_cast<float>(gate_s[sbase1]);    \
      const float usc1 = same ? usc0 : static_cast<float>(up_s[sbase1]);      \
      float gq0 = 0.0f;                                                       \
      float gq1 = 0.0f;                                                       \
      float uq0 = 0.0f;                                                       \
      float uq1 = 0.0f;                                                       \
      for (int w = 0; w < 8; ++w) {                                           \
        const uint32_t gw0 = gate_w[(e0 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw0 = up_w[(e0 * kwords + g * 8 + w) * inter + col];   \
        const uint32_t gw1 = same ? gw0 : gate_w[(e1 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw1 = same ? uw0 : up_w[(e1 * kwords + g * 8 + w) * inter + col];   \
        const int kb = k0 + w * 8;                                            \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float xk0 = xs[0][kb + nib];                                  \
          const float xk1 = xs[1][kb + nib];                                  \
          const float qg0 = static_cast<float>((gw0 >> (4 * nib)) & 0xF);     \
          const float qu0 = static_cast<float>((uw0 >> (4 * nib)) & 0xF);     \
          const float qg1 = same ? qg0 : static_cast<float>((gw1 >> (4 * nib)) & 0xF); \
          const float qu1 = same ? qu0 : static_cast<float>((uw1 >> (4 * nib)) & 0xF); \
          gq0 += xk0 * qg0;                                                   \
          gq1 += xk1 * qg1;                                                   \
          uq0 += xk0 * qu0;                                                   \
          uq1 += xk1 * qu1;                                                   \
          gx0 += xk0;                                                         \
          gx1 += xk1;                                                         \
          ux0 += xk0;                                                         \
          ux1 += xk1;                                                         \
        }                                                                     \
      }                                                                       \
      const float gb0 = static_cast<float>(gate_b[sbase0]);                   \
      const float ub0 = static_cast<float>(up_b[sbase0]);                     \
      const float gb1 = same ? gb0 : static_cast<float>(gate_b[sbase1]);      \
      const float ub1 = same ? ub0 : static_cast<float>(up_b[sbase1]);        \
      gate_acc0 += gsc0 * gq0 + gb0 * gx0;                                    \
      gate_acc1 += gsc1 * gq1 + gb1 * gx1;                                    \
      up_acc0 += usc0 * uq0 + ub0 * ux0;                                      \
      up_acc1 += usc1 * uq1 + ub1 * ux1;                                      \
    }                                                                         \
    const float act0 = gate_acc0 / (1.0f + exp(-gate_acc0));                  \
    const float act1 = gate_acc1 / (1.0f + exp(-gate_acc1));                  \
    hidden[row0 * inter + col] = act0 * up_acc0;                              \
    hidden[(row0 + 1) * inter + col] = act1 * up_acc1;                        \
  }

#define MOE_FFN_DOWN_S2(S, SUFFIX)                                            \
  [[kernel, host_name("moe_ffn_down_s2_" #SUFFIX)]]                           \
  kernel void moe_ffn_down_s2_##SUFFIX(                                       \
      device const float* hidden [[buffer(0)]],                               \
      device const uint32_t* down_w [[buffer(1)]],                            \
      device const S* down_s [[buffer(2)]],                                   \
      device const S* down_b [[buffer(3)]],                                   \
      device const int* indices [[buffer(4)]],                                \
      device float* out [[buffer(5)]],                                        \
      const constant int& inter [[buffer(6)]],                                \
      const constant int& k_out [[buffer(7)]],                                \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = k_out / 256;                                            \
    const int pair = tgid / tiles;                                            \
    const int row0 = pair * 2;                                                \
    const int col = (tgid % tiles) * 256 + lane;                              \
    const int e0 = indices[row0];                                             \
    const int e1 = indices[row0 + 1];                                         \
    const bool same = (e0 == e1);                                             \
    const int kwords = inter / 8;                                             \
    const int ngroups = inter / 64;                                           \
    threadgroup float hs[2][1024];                                            \
    for (int k = lane; k < inter; k += 256) {                                 \
      hs[0][k] = hidden[row0 * inter + k];                                    \
      hs[1][k] = hidden[(row0 + 1) * inter + k];                              \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float acc0 = 0.0f;                                                        \
    float acc1 = 0.0f;                                                        \
    for (int g = 0; g < ngroups; ++g) {                                       \
      float h0 = 0.0f;                                                        \
      float h1 = 0.0f;                                                        \
      const int k0 = g * 64;                                                  \
      const int sbase0 = (e0 * ngroups + g) * k_out + col;                    \
      const int sbase1 = (e1 * ngroups + g) * k_out + col;                    \
      const float sc0 = static_cast<float>(down_s[sbase0]);                   \
      const float bs0 = static_cast<float>(down_b[sbase0]);                   \
      const float sc1 = same ? sc0 : static_cast<float>(down_s[sbase1]);      \
      const float bs1 = same ? bs0 : static_cast<float>(down_b[sbase1]);      \
      float q0 = 0.0f;                                                        \
      float q1 = 0.0f;                                                        \
      for (int w = 0; w < 8; ++w) {                                           \
        const uint32_t wd0 = down_w[(e0 * kwords + g * 8 + w) * k_out + col]; \
        const uint32_t wd1 = same ? wd0 : down_w[(e1 * kwords + g * 8 + w) * k_out + col]; \
        const int kb = k0 + w * 8;                                            \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const float hk0 = hs[0][kb + nib];                                  \
          const float hk1 = hs[1][kb + nib];                                  \
          const float q0v = static_cast<float>((wd0 >> (4 * nib)) & 0xF);     \
          const float q1v = same ? q0v : static_cast<float>((wd1 >> (4 * nib)) & 0xF); \
          q0 += hk0 * q0v;                                                    \
          q1 += hk1 * q1v;                                                    \
          h0 += hk0;                                                          \
          h1 += hk1;                                                          \
        }                                                                     \
      }                                                                       \
      acc0 += sc0 * q0 + bs0 * h0;                                            \
      acc1 += sc1 * q1 + bs1 * h1;                                            \
    }                                                                         \
    out[row0 * k_out + col] = acc0;                                           \
    out[(row0 + 1) * k_out + col] = acc1;                                     \
  }

// R=4 sorted-panel variant: four consecutive same-expert rows per
// threadgroup (rows staged as bfloat16 — activations ARE bfloat16, so this
// loses nothing — keeping 4*2304*2 = 18.4 KB of threadgroup storage). Each
// weight word is loaded once and its nibble extraction amortized over 4
// rows. At rows=1024 the average expert has 4 routed rows, so this targets
// near-full weight-traffic amortization. Rows with differing experts fall
// back to per-row weight loads (branch uniform per threadgroup).
#define MOE_FFN_GATE_UP_S4(T, S, SUFFIX)                                      \
  [[kernel, host_name("moe_ffn_gate_up_s4_" #SUFFIX)]]                        \
  kernel void moe_ffn_gate_up_s4_##SUFFIX(                                    \
      device const T* x [[buffer(0)]],                                        \
      device const uint32_t* gate_w [[buffer(1)]],                            \
      device const S* gate_s [[buffer(2)]],                                   \
      device const S* gate_b [[buffer(3)]],                                   \
      device const uint32_t* up_w [[buffer(4)]],                              \
      device const S* up_s [[buffer(5)]],                                     \
      device const S* up_b [[buffer(6)]],                                     \
      device const int* indices [[buffer(7)]],                                \
      device const int* perm [[buffer(8)]],                                   \
      device float* hidden [[buffer(9)]],                                     \
      const constant int& topk [[buffer(10)]],                                \
      const constant int& k_in [[buffer(11)]],                                \
      const constant int& inter [[buffer(12)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_position_in_threadgroup]]) {                         \
    const int tiles = inter / 256;                                            \
    const int quad = tgid / tiles;                                            \
    const int row0 = quad * 4;                                                \
    const int col = (tgid % tiles) * 256 + lane;                              \
    const int e0 = indices[row0];                                             \
    const int e1 = indices[row0 + 1];                                         \
    const int e2 = indices[row0 + 2];                                         \
    const int e3 = indices[row0 + 3];                                         \
    const bool s01 = (e1 == e0);                                              \
    const bool s02 = (e2 == e0);                                              \
    const bool s03 = (e3 == e0);                                              \
    const int kwords = k_in / 8;                                              \
    const int ngroups = k_in / 64;                                            \
    threadgroup bfloat16_t xs[4][2304];                                       \
    for (int k = lane; k < k_in; k += 256) {                                  \
      xs[0][k] = static_cast<bfloat16_t>(x[perm[row0] / topk * k_in + k]);    \
      xs[1][k] = static_cast<bfloat16_t>(x[perm[row0 + 1] / topk * k_in + k]);\
      xs[2][k] = static_cast<bfloat16_t>(x[perm[row0 + 2] / topk * k_in + k]);\
      xs[3][k] = static_cast<bfloat16_t>(x[perm[row0 + 3] / topk * k_in + k]);\
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
    for (int g = 0; g < ngroups; ++g) {                                       \
      const int sb0 = (e0 * ngroups + g) * inter + col;                       \
      const int sb1 = (e1 * ngroups + g) * inter + col;                       \
      const int sb2 = (e2 * ngroups + g) * inter + col;                       \
      const int sb3 = (e3 * ngroups + g) * inter + col;                       \
      const float gsc0 = static_cast<float>(gate_s[sb0]);                     \
      const float usc0 = static_cast<float>(up_s[sb0]);                       \
      const float gsc1 = s01 ? gsc0 : static_cast<float>(gate_s[sb1]);        \
      const float usc1 = s01 ? usc0 : static_cast<float>(up_s[sb1]);          \
      const float gsc2 = s02 ? gsc0 : static_cast<float>(gate_s[sb2]);        \
      const float usc2 = s02 ? usc0 : static_cast<float>(up_s[sb2]);          \
      const float gsc3 = s03 ? gsc0 : static_cast<float>(gate_s[sb3]);        \
      const float usc3 = s03 ? usc0 : static_cast<float>(up_s[sb3]);          \
      float gq[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
      float uq[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
      float gx[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
      float ux[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                 \
      for (int w = 0; w < 8; ++w) {                                           \
        const int wb = (g * 8 + w) * inter + col;                             \
        const uint32_t gw0 = gate_w[(e0 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw0 = up_w[(e0 * kwords + g * 8 + w) * inter + col];   \
        const uint32_t gw1 = s01 ? gw0 : gate_w[(e1 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw1 = s01 ? uw0 : up_w[(e1 * kwords + g * 8 + w) * inter + col];   \
        const uint32_t gw2 = s02 ? gw0 : gate_w[(e2 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw2 = s02 ? uw0 : up_w[(e2 * kwords + g * 8 + w) * inter + col];   \
        const uint32_t gw3 = s03 ? gw0 : gate_w[(e3 * kwords + g * 8 + w) * inter + col]; \
        const uint32_t uw3 = s03 ? uw0 : up_w[(e3 * kwords + g * 8 + w) * inter + col];   \
        const int kb = g * 64 + w * 8;                                        \
        for (int nib = 0; nib < 8; ++nib) {                                   \
          const uint32_t sh = 4 * nib;                                        \
          const float qg0 = static_cast<float>((gw0 >> sh) & 0xF);            \
          const float qu0 = static_cast<float>((uw0 >> sh) & 0xF);            \
          const float qg1 = s01 ? qg0 : static_cast<float>((gw1 >> sh) & 0xF);\
          const float qu1 = s01 ? qu0 : static_cast<float>((uw1 >> sh) & 0xF);\
          const float qg2 = s02 ? qg0 : static_cast<float>((gw2 >> sh) & 0xF);\
          const float qu2 = s02 ? qu0 : static_cast<float>((uw2 >> sh) & 0xF);\
          const float qg3 = s03 ? qg0 : static_cast<float>((gw3 >> sh) & 0xF);\
          const float qu3 = s03 ? qu0 : static_cast<float>((uw3 >> sh) & 0xF);\
          const float x0 = static_cast<float>(xs[0][kb + nib]);               \
          const float x1 = static_cast<float>(xs[1][kb + nib]);               \
          const float x2 = static_cast<float>(xs[2][kb + nib]);               \
          const float x3 = static_cast<float>(xs[3][kb + nib]);               \
          gq[0] += x0 * qg0;                                                  \
          gq[1] += x1 * qg1;                                                  \
          gq[2] += x2 * qg2;                                                  \
          gq[3] += x3 * qg3;                                                  \
          uq[0] += x0 * qu0;                                                  \
          uq[1] += x1 * qu1;                                                  \
          uq[2] += x2 * qu2;                                                  \
          uq[3] += x3 * qu3;                                                  \
          gx[0] += x0;                                                        \
          gx[1] += x1;                                                        \
          gx[2] += x2;                                                        \
          gx[3] += x3;                                                        \
          ux[0] += x0;                                                        \
          ux[1] += x1;                                                        \
          ux[2] += x2;                                                        \
          ux[3] += x3;                                                        \
        }                                                                     \
      }                                                                       \
      const float gb0 = static_cast<float>(gate_b[sb0]);                      \
      const float ub0 = static_cast<float>(up_b[sb0]);                        \
      const float gb1 = s01 ? gb0 : static_cast<float>(gate_b[sb1]);          \
      const float ub1 = s01 ? ub0 : static_cast<float>(up_b[sb1]);            \
      const float gb2 = s02 ? gb0 : static_cast<float>(gate_b[sb2]);          \
      const float ub2 = s02 ? ub0 : static_cast<float>(up_b[sb2]);            \
      const float gb3 = s03 ? gb0 : static_cast<float>(gate_b[sb3]);          \
      const float ub3 = s03 ? ub0 : static_cast<float>(up_b[sb3]);            \
      gacc[0] += gsc0 * gq[0] + gb0 * gx[0];                                  \
      gacc[1] += gsc1 * gq[1] + gb1 * gx[1];                                  \
      gacc[2] += gsc2 * gq[2] + gb2 * gx[2];                                  \
      gacc[3] += gsc3 * gq[3] + gb3 * gx[3];                                  \
      uacc[0] += usc0 * uq[0] + ub0 * ux[0];                                  \
      uacc[1] += usc1 * uq[1] + ub1 * ux[1];                                  \
      uacc[2] += usc2 * uq[2] + ub2 * ux[2];                                  \
      uacc[3] += usc3 * uq[3] + ub3 * ux[3];                                  \
    }                                                                         \
    for (int r = 0; r < 4; ++r) {                                             \
      const float act = gacc[r] / (1.0f + exp(-gacc[r]));                     \
      hidden[(row0 + r) * inter + col] = act * uacc[r];                       \
    }                                                                         \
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

MOE_FFN_GATE_UP_S4(bfloat16_t, bfloat16_t, bfloat16_bfloat16)
MOE_FFN_GATE_UP_S4(bfloat16_t, float16_t, bfloat16_float16)
MOE_FFN_GATE_UP_S4(bfloat16_t, float, bfloat16_float32)
MOE_FFN_GATE_UP_S4(float16_t, bfloat16_t, float16_bfloat16)
MOE_FFN_GATE_UP_S4(float16_t, float16_t, float16_float16)
MOE_FFN_GATE_UP_S4(float16_t, float, float16_float32)
MOE_FFN_GATE_UP_S4(float, bfloat16_t, float32_bfloat16)
MOE_FFN_GATE_UP_S4(float, float16_t, float32_float16)
MOE_FFN_GATE_UP_S4(float, float, float32_float32)

MOE_FFN_GATE_UP_S2(bfloat16_t, bfloat16_t, bfloat16_bfloat16)
MOE_FFN_GATE_UP_S2(bfloat16_t, float16_t, bfloat16_float16)
MOE_FFN_GATE_UP_S2(bfloat16_t, float, bfloat16_float32)
MOE_FFN_GATE_UP_S2(float16_t, bfloat16_t, float16_bfloat16)
MOE_FFN_GATE_UP_S2(float16_t, float16_t, float16_float16)
MOE_FFN_GATE_UP_S2(float16_t, float, float16_float32)
MOE_FFN_GATE_UP_S2(float, bfloat16_t, float32_bfloat16)
MOE_FFN_GATE_UP_S2(float, float16_t, float32_float16)
MOE_FFN_GATE_UP_S2(float, float, float32_float32)

MOE_FFN_DOWN_S2(bfloat16_t, bfloat16)
MOE_FFN_DOWN_S2(float16_t, float16)
MOE_FFN_DOWN_S2(float, float32)
