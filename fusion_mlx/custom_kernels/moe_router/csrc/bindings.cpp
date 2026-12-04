#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "moe_router.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
    m.doc() = "Native fused MoE router kernel for FusionMLX";

    m.def(
        "moe_fused_router",
        &fusion_mlx::moe_router::moe_fused_router,
        "scores"_a,
        "bias"_a,
        "scale"_a,
        "topk"_a = 8,
        "stream"_a = nb::none());
}
