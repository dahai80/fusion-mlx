#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace fusion_mlx::moe_router {

// Fused MoE router: bias-add + exact top-K + renormalize + scale in one
// kernel. `scores` is the post-sigmoid router score (native mx.sigmoid kept
// outside the kernel). Returns {indices (int32, lead + [topk]), weights
// (scores dtype, lead + [topk])}.
std::vector<mx::array> moe_fused_router(
    const mx::array& scores,
    const mx::array& bias,
    const mx::array& scale,
    int topk,
    mx::StreamOrDevice s = {});

} // namespace fusion_mlx::moe_router
