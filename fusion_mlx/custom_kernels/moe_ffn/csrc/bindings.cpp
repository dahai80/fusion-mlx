#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "moe_ffn.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
    m.doc() = "Native per-expert fused MoE FFN kernels for FusionMLX";

    m.def(
        "moe_ffn_gate_up",
        &fusion_mlx::moe_ffn::moe_ffn_gate_up,
        "x"_a,
        "gate_w"_a,
        "gate_s"_a,
        "gate_b"_a,
        "up_w"_a,
        "up_s"_a,
        "up_b"_a,
        "indices"_a,
        "topk"_a,
        "k_in"_a,
        "inter"_a,
        "stream"_a = nb::none());

    m.def(
        "moe_ffn_down",
        &fusion_mlx::moe_ffn::moe_ffn_down,
        "hidden"_a,
        "down_w"_a,
        "down_s"_a,
        "down_b"_a,
        "indices"_a,
        "topk"_a,
        "inter"_a,
        "k_out"_a,
        "stream"_a = nb::none());

    m.def(
        "moe_ffn_gate_up_s2",
        &fusion_mlx::moe_ffn::moe_ffn_gate_up_s2,
        "x"_a,
        "gate_w"_a,
        "gate_s"_a,
        "gate_b"_a,
        "up_w"_a,
        "up_s"_a,
        "up_b"_a,
        "indices"_a,
        "perm"_a,
        "topk"_a,
        "k_in"_a,
        "inter"_a,
        "stream"_a = nb::none());

    m.def(
        "moe_ffn_down_s2",
        &fusion_mlx::moe_ffn::moe_ffn_down_s2,
        "hidden"_a,
        "down_w"_a,
        "down_s"_a,
        "down_b"_a,
        "indices"_a,
        "inter"_a,
        "k_out"_a,
        "stream"_a = nb::none());

    m.def(
        "moe_ffn_gate_up_s4",
        &fusion_mlx::moe_ffn::moe_ffn_gate_up_s4,
        "x"_a,
        "gate_w"_a,
        "gate_s"_a,
        "gate_b"_a,
        "up_w"_a,
        "up_s"_a,
        "up_b"_a,
        "indices"_a,
        "perm"_a,
        "topk"_a,
        "k_in"_a,
        "inter"_a,
        "stream"_a = nb::none());
}
