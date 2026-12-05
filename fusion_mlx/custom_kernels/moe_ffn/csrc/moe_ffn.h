#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace fusion_mlx::moe_ffn {

// Per-expert fused MoE FFN (masked style: tokens stay in place, no gather).
// Weights are MLX affine-quantized (bits=4, group_size=64) switch tensors:
// uint32 packed [E, OUT, IN/8], scales/biases [E, OUT, IN/64].
// `indices` is int32 [M, TOPK] (row-contiguous).

// Returns {hidden}: fp32 [M*TOPK, INTER], silu(x@Wg^T) * (x@Wu^T) per row.
// `x` is [M, K_IN]; scalar dims (topk, k_in, inter) are passed as int32
// arrays because the kernel reads them as constant buffer scalars.
std::vector<mx::array> moe_ffn_gate_up(
    const mx::array& x,
    const mx::array& gate_w,
    const mx::array& gate_s,
    const mx::array& gate_b,
    const mx::array& up_w,
    const mx::array& up_s,
    const mx::array& up_b,
    const mx::array& indices,
    const mx::array& topk,
    const mx::array& k_in,
    const mx::array& inter,
    mx::StreamOrDevice s = {});

// Returns {out}: fp32 [M*TOPK, K_OUT], hidden @ Wd^T per row.
std::vector<mx::array> moe_ffn_down(
    const mx::array& hidden,
    const mx::array& down_w,
    const mx::array& down_s,
    const mx::array& down_b,
    const mx::array& indices,
    const mx::array& topk,
    const mx::array& inter,
    const mx::array& k_out,
    mx::StreamOrDevice s = {});

// Sorted-panel variants (large-rows regime): the host sorts routed rows by
// expert id. `indices` is the SORTED flat expert ids [ROWS] and `perm` maps
// sorted row -> original flat row (int32 [ROWS]); rows are processed in
// same-expert pairs so each weight word amortizes over 2 rows. Returns
// {hidden}: fp32 [ROWS, INTER] in SORTED row order.
std::vector<mx::array> moe_ffn_gate_up_s2(
    const mx::array& x,
    const mx::array& gate_w,
    const mx::array& gate_s,
    const mx::array& gate_b,
    const mx::array& up_w,
    const mx::array& up_s,
    const mx::array& up_b,
    const mx::array& indices,
    const mx::array& perm,
    const mx::array& topk,
    const mx::array& k_in,
    const mx::array& inter,
    mx::StreamOrDevice s = {});

// Sorted down: `indices` is the SORTED flat expert ids [ROWS]; hidden and
// the returned {out} are in SORTED row order (fp32 [ROWS, K_OUT]).
std::vector<mx::array> moe_ffn_down_s2(
    const mx::array& hidden,
    const mx::array& down_w,
    const mx::array& down_s,
    const mx::array& down_b,
    const mx::array& indices,
    const mx::array& inter,
    const mx::array& k_out,
    mx::StreamOrDevice s = {});

// R=4 sorted-panel gate_up: same contract as moe_ffn_gate_up_s2 but
// processes FOUR consecutive same-expert rows per threadgroup (rows must be
// divisible by 4). Returns {hidden}: fp32 [ROWS, INTER] in SORTED order.
std::vector<mx::array> moe_ffn_gate_up_s4(
    const mx::array& x,
    const mx::array& gate_w,
    const mx::array& gate_s,
    const mx::array& gate_b,
    const mx::array& up_w,
    const mx::array& up_s,
    const mx::array& up_b,
    const mx::array& indices,
    const mx::array& perm,
    const mx::array& topk,
    const mx::array& k_in,
    const mx::array& inter,
    mx::StreamOrDevice s = {});

} // namespace fusion_mlx::moe_ffn
