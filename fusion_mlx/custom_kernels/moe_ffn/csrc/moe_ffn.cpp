#include "moe_ffn.h"

#include <dlfcn.h>
#include <filesystem>
#include <sstream>
#include <string>

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"

namespace fusion_mlx::moe_ffn {

namespace {

using namespace mlx::core;

std::string current_binary_dir() {
    static std::string binary_dir = []() {
        Dl_info info;
        if (!dladdr(reinterpret_cast<void*>(&current_binary_dir), &info)) {
            throw std::runtime_error("Unable to locate moe_ffn binary dir.");
        }
        return std::filesystem::path(info.dli_fname).parent_path().string();
    }();
    return binary_dir;
}

bool row_contiguous(const array& arr) {
    return arr.flags().row_contiguous && arr.strides(-1) == 1;
}

std::string type_name(Dtype dtype) {
    if (dtype == float16) {
        return "float16";
    }
    if (dtype == bfloat16) {
        return "bfloat16";
    }
    if (dtype == float32) {
        return "float32";
    }
    std::ostringstream msg;
    msg << "Unsupported MoE FFN dtype: " << dtype << ".";
    throw std::invalid_argument(msg.str());
}

void validate_quant(const array& w, const array& s, const array& b) {
    if (w.dtype() != uint32) {
        std::ostringstream msg;
        msg << "[moe_ffn] expected uint32 packed weights, got " << w.dtype()
            << ".";
        throw std::invalid_argument(msg.str());
    }
    if (s.dtype() != b.dtype() || s.shape() != b.shape()) {
        throw std::invalid_argument(
            "[moe_ffn] scales/biases dtype or shape mismatch.");
    }
    if (s.dtype() != bfloat16 && s.dtype() != float16 && s.dtype() != float32) {
        std::ostringstream msg;
        msg << "[moe_ffn] unsupported scales dtype: " << s.dtype() << ".";
        throw std::invalid_argument(msg.str());
    }
}

class MoEFFNGateUpPrimitive : public Primitive {
 public:
    explicit MoEFFNGateUpPrimitive(Stream stream) : Primitive(stream) {
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error("MoEFFNGateUpPrimitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        auto& hidden = outputs[0];
        hidden.set_data(allocator::malloc(hidden.nbytes()));

        // Row-count dispatch (measured on M2 Max, real Kimi weights): the
        // 1-column kernel wins for small row counts (occupancy), the
        // 2-column kernel for larger batches. A 4-column uint4-vectorized
        // variant was also tried and FALSIFIED at rows=32 (0.594-0.599 ms vs
        // 0.569-0.577 compiled; the 2-column variant measured 0.531-0.536,
        // -6% 3/3) — quartered threadgroups cost more occupancy than the
        // vector loads save at this shape. Recorded as a negative result.
        const int rows = inputs[0].shape(0) * inputs[8].item<int>();
        const char* variant = rows <= 16 ? "moe_ffn_gate_up_" : "moe_ffn_gate_up2_";
        std::string kname = variant + type_name(inputs[0].dtype()) +
                            "_" + type_name(inputs[2].dtype());
        auto lib = d.get_library("fusion_mlx_moe_ffn", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& enc = metal::get_command_encoder(s);
        enc.set_compute_pipeline_state(kernel);
        // inputs: x(0), gate_w(1), gate_s(2), gate_b(3), up_w(4), up_s(5),
        //         up_b(6), indices(7), topk(8), k_in(9), inter(10)
        enc.set_input_array(inputs[0], 0);
        enc.set_input_array(inputs[1], 1);
        enc.set_input_array(inputs[2], 2);
        enc.set_input_array(inputs[3], 3);
        enc.set_input_array(inputs[4], 4);
        enc.set_input_array(inputs[5], 5);
        enc.set_input_array(inputs[6], 6);
        enc.set_input_array(inputs[7], 7);
        enc.set_output_array(hidden, 8);
        enc.set_input_array(inputs[8], 9);
        enc.set_input_array(inputs[9], 10);
        enc.set_input_array(inputs[10], 11);
        const int tokens = inputs[0].shape(0);
        const int inter = hidden.shape(-1);
        // 1-col variant: 256 cols/tile; 2-col variant: 512 cols/tile.
        const int cols_per_tile = rows <= 16 ? 256 : 512;
        MTL::Size grid((inter / cols_per_tile) * rows, 1, 1);
        MTL::Size group(256, 1, 1);
        enc.dispatch_threadgroups(grid, group);
    }

    DEFINE_NAME(MoEFFNGateUpPrimitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        return static_cast<const MoEFFNGateUpPrimitive*>(&other) != nullptr;
    }
    auto state() const {
        return std::make_tuple();
    }
};

class MoEFFNDownPrimitive : public Primitive {
 public:
    explicit MoEFFNDownPrimitive(Stream stream) : Primitive(stream) {
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error("MoEFFNDownPrimitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        auto& out = outputs[0];
        out.set_data(allocator::malloc(out.nbytes()));

        // Down stays 1 column/thread at all row counts: the 2-column tail-
        // guarded variant measured SLOWER at rows 32/64 (halved threadgroups
        // -> occupancy loss, 0.586 vs 0.533 ms at rows=32), falsifying the
        // down-kernel-is-the-residual hypothesis. Recorded as a negative
        // result in the research ledger.
        std::string kname = "moe_ffn_down_" + type_name(inputs[2].dtype());
        auto lib = d.get_library("fusion_mlx_moe_ffn", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& enc = metal::get_command_encoder(s);
        enc.set_compute_pipeline_state(kernel);
        // inputs: hidden(0), down_w(1), down_s(2), down_b(3), indices(4),
        //         topk(5), inter(6), k_out(7)
        enc.set_input_array(inputs[0], 0);
        enc.set_input_array(inputs[1], 1);
        enc.set_input_array(inputs[2], 2);
        enc.set_input_array(inputs[3], 3);
        enc.set_input_array(inputs[4], 4);
        enc.set_output_array(out, 5);
        enc.set_input_array(inputs[5], 6);
        enc.set_input_array(inputs[6], 7);
        enc.set_input_array(inputs[7], 8);
        const int rows = inputs[0].shape(0);
        const int k_out = out.shape(-1);
        MTL::Size grid((k_out / 256) * rows, 1, 1);
        MTL::Size group(256, 1, 1);
        enc.dispatch_threadgroups(grid, group);
    }

    DEFINE_NAME(MoEFFNDownPrimitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        return static_cast<const MoEFFNDownPrimitive*>(&other) != nullptr;
    }
    auto state() const {
        return std::make_tuple();
    }
};

class MoEFFNGateUpS2Primitive : public Primitive {
 public:
    explicit MoEFFNGateUpS2Primitive(Stream stream) : Primitive(stream) {
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error(
            "MoEFFNGateUpS2Primitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        auto& hidden = outputs[0];
        hidden.set_data(allocator::malloc(hidden.nbytes()));

        std::string kname = "moe_ffn_gate_up_s2_" +
                            type_name(inputs[0].dtype()) + "_" +
                            type_name(inputs[2].dtype());
        auto lib = d.get_library("fusion_mlx_moe_ffn", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& enc = metal::get_command_encoder(s);
        enc.set_compute_pipeline_state(kernel);
        // inputs: x(0), gate_w(1), gate_s(2), gate_b(3), up_w(4), up_s(5),
        //         up_b(6), indices_sorted(7), perm(8), topk(9), k_in(10),
        //         inter(11)
        for (int i = 0; i < 9; ++i) {
            enc.set_input_array(inputs[i], i);
        }
        enc.set_output_array(hidden, 9);
        enc.set_input_array(inputs[9], 10);
        enc.set_input_array(inputs[10], 11);
        enc.set_input_array(inputs[11], 12);
        const int rows = inputs[7].shape(0);
        const int inter = hidden.shape(-1);
        // Same-expert row pairs: one threadgroup per (row pair, col tile).
        MTL::Size grid((inter / 256) * (rows / 2), 1, 1);
        MTL::Size group(256, 1, 1);
        enc.dispatch_threadgroups(grid, group);
    }

    DEFINE_NAME(MoEFFNGateUpS2Primitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        return static_cast<const MoEFFNGateUpS2Primitive*>(&other) != nullptr;
    }
    auto state() const {
        return std::make_tuple();
    }
};

class MoEFFNDownS2Primitive : public Primitive {
 public:
    explicit MoEFFNDownS2Primitive(Stream stream) : Primitive(stream) {
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error("MoEFFNDownS2Primitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        auto& out = outputs[0];
        out.set_data(allocator::malloc(out.nbytes()));

        std::string kname = "moe_ffn_down_s2_" + type_name(inputs[2].dtype());
        auto lib = d.get_library("fusion_mlx_moe_ffn", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& enc = metal::get_command_encoder(s);
        enc.set_compute_pipeline_state(kernel);
        // inputs: hidden(0), down_w(1), down_s(2), down_b(3),
        //         indices_sorted(4), inter(5), k_out(6)
        for (int i = 0; i < 5; ++i) {
            enc.set_input_array(inputs[i], i);
        }
        enc.set_output_array(out, 5);
        enc.set_input_array(inputs[5], 6);
        enc.set_input_array(inputs[6], 7);
        const int rows = inputs[0].shape(0);
        const int k_out = out.shape(-1);
        MTL::Size grid((k_out / 256) * (rows / 2), 1, 1);
        MTL::Size group(256, 1, 1);
        enc.dispatch_threadgroups(grid, group);
    }

    DEFINE_NAME(MoEFFNDownS2Primitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        return static_cast<const MoEFFNDownS2Primitive*>(&other) != nullptr;
    }
    auto state() const {
        return std::make_tuple();
    }
};

class MoEFFNGateUpS4Primitive : public Primitive {
 public:
    explicit MoEFFNGateUpS4Primitive(Stream stream) : Primitive(stream) {
    }

    void eval_cpu(
        const std::vector<array>&,
        std::vector<array>&) override {
        throw std::runtime_error(
            "MoEFFNGateUpS4Primitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        auto& hidden = outputs[0];
        hidden.set_data(allocator::malloc(hidden.nbytes()));

        std::string kname = "moe_ffn_gate_up_s4_" +
                            type_name(inputs[0].dtype()) + "_" +
                            type_name(inputs[2].dtype());
        auto lib = d.get_library("fusion_mlx_moe_ffn", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& enc = metal::get_command_encoder(s);
        enc.set_compute_pipeline_state(kernel);
        // Same input layout as MoEFFNGateUpS2Primitive.
        for (int i = 0; i < 9; ++i) {
            enc.set_input_array(inputs[i], i);
        }
        enc.set_output_array(hidden, 9);
        enc.set_input_array(inputs[9], 10);
        enc.set_input_array(inputs[10], 11);
        enc.set_input_array(inputs[11], 12);
        const int rows = inputs[7].shape(0);
        const int inter = hidden.shape(-1);
        // Same-expert row quads: one threadgroup per (row quad, col tile).
        MTL::Size grid((inter / 256) * (rows / 4), 1, 1);
        MTL::Size group(256, 1, 1);
        enc.dispatch_threadgroups(grid, group);
    }

    DEFINE_NAME(MoEFFNGateUpS4Primitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        return static_cast<const MoEFFNGateUpS4Primitive*>(&other) != nullptr;
    }
    auto state() const {
        return std::make_tuple();
    }
};

} // namespace

std::vector<array> moe_ffn_gate_up(
    const array& x,
    const array& gate_w,
    const array& gate_s,
    const array& gate_b,
    const array& up_w,
    const array& up_s,
    const array& up_b,
    const array& indices,
    const array& topk,
    const array& k_in,
    const array& inter,
    StreamOrDevice s) {
    auto stream = to_stream(s);
    if (stream.device == Device::cpu) {
        throw std::invalid_argument("[moe_ffn] requires a GPU stream.");
    }
    if (x.dtype() != float16 && x.dtype() != bfloat16 && x.dtype() != float32) {
        std::ostringstream msg;
        msg << "[moe_ffn] expected fp16/bf16/fp32 activations, got "
            << x.dtype() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (indices.dtype() != int32) {
        throw std::invalid_argument("[moe_ffn] indices must be int32.");
    }
    if (!row_contiguous(x) || !row_contiguous(indices)) {
        throw std::invalid_argument(
            "[moe_ffn] x/indices must be row contiguous.");
    }
    validate_quant(gate_w, gate_s, gate_b);
    validate_quant(up_w, up_s, up_b);

    const int k_in_v = k_in.item<int>();
    const int inter_v = inter.item<int>();
    if (k_in_v != 2304 || inter_v != 1024) {
        std::ostringstream msg;
        msg << "[moe_ffn] v1 built for Kimi shapes (k_in=2304, inter=1024), "
            << "got k_in=" << k_in_v << ", inter=" << inter_v << ".";
        throw std::invalid_argument(msg.str());
    }
    if (gate_w.shape(1) != k_in_v / 8 || gate_s.shape(1) != k_in_v / 64) {
        throw std::invalid_argument("[moe_ffn] gate weight packing mismatch.");
    }
    if (gate_w.shape(2) != inter_v || up_w.shape(2) != inter_v) {
        throw std::invalid_argument("[moe_ffn] gate/up inter dim mismatch.");
    }
    if (indices.size() != x.shape(0) * topk.item<int>()) {
        throw std::invalid_argument("[moe_ffn] indices size != M * topk.");
    }

    Shape out_shape = {x.shape(0) * topk.item<int>(), inter_v};
    std::vector<array> inputs = {
        x, gate_w, gate_s, gate_b, up_w, up_s, up_b, indices, topk, k_in, inter};
    auto hidden = array::make_arrays(
        {out_shape},
        {float32},
        std::make_shared<MoEFFNGateUpPrimitive>(stream),
        inputs);
    return hidden;
}

std::vector<array> moe_ffn_down(
    const array& hidden,
    const array& down_w,
    const array& down_s,
    const array& down_b,
    const array& indices,
    const array& topk,
    const array& inter,
    const array& k_out,
    StreamOrDevice s) {
    auto stream = to_stream(s);
    if (stream.device == Device::cpu) {
        throw std::invalid_argument("[moe_ffn] requires a GPU stream.");
    }
    if (hidden.dtype() != float32) {
        throw std::invalid_argument("[moe_ffn] hidden must be float32.");
    }
    if (indices.dtype() != int32) {
        throw std::invalid_argument("[moe_ffn] indices must be int32.");
    }
    if (!row_contiguous(hidden) || !row_contiguous(indices)) {
        throw std::invalid_argument(
            "[moe_ffn] hidden/indices must be row contiguous.");
    }
    validate_quant(down_w, down_s, down_b);

    const int inter_v = inter.item<int>();
    const int k_out_v = k_out.item<int>();
    if (inter_v != 1024 || k_out_v != 2304) {
        std::ostringstream msg;
        msg << "[moe_ffn] v1 built for Kimi shapes (inter=1024, k_out=2304), "
            << "got inter=" << inter_v << ", k_out=" << k_out_v << ".";
        throw std::invalid_argument(msg.str());
    }
    if (down_w.shape(1) != inter_v / 8 || down_s.shape(1) != inter_v / 64) {
        throw std::invalid_argument("[moe_ffn] down weight packing mismatch.");
    }
    if (down_w.shape(2) != k_out_v) {
        throw std::invalid_argument("[moe_ffn] down k_out dim mismatch.");
    }
    if (indices.size() != hidden.shape(0)) {
        throw std::invalid_argument("[moe_ffn] indices size != hidden rows.");
    }

    Shape out_shape = {hidden.shape(0), k_out_v};
    std::vector<array> inputs = {
        hidden, down_w, down_s, down_b, indices, topk, inter, k_out};
    auto out = array::make_arrays(
        {out_shape},
        {float32},
        std::make_shared<MoEFFNDownPrimitive>(stream),
        inputs);
    return out;
}

std::vector<array> moe_ffn_gate_up_s2(
    const array& x,
    const array& gate_w,
    const array& gate_s,
    const array& gate_b,
    const array& up_w,
    const array& up_s,
    const array& up_b,
    const array& indices,
    const array& perm,
    const array& topk,
    const array& k_in,
    const array& inter,
    StreamOrDevice s) {
    auto stream = to_stream(s);
    if (stream.device == Device::cpu) {
        throw std::invalid_argument("[moe_ffn] requires a GPU stream.");
    }
    if (x.dtype() != float16 && x.dtype() != bfloat16 && x.dtype() != float32) {
        std::ostringstream msg;
        msg << "[moe_ffn] expected fp16/bf16/fp32 activations, got "
            << x.dtype() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (indices.dtype() != int32 || perm.dtype() != int32) {
        throw std::invalid_argument(
            "[moe_ffn] indices/perm must be int32.");
    }
    if (!row_contiguous(x) || !row_contiguous(indices) ||
        !row_contiguous(perm)) {
        throw std::invalid_argument(
            "[moe_ffn] x/indices/perm must be row contiguous.");
    }
    validate_quant(gate_w, gate_s, gate_b);
    validate_quant(up_w, up_s, up_b);

    const int k_in_v = k_in.item<int>();
    const int inter_v = inter.item<int>();
    if (k_in_v != 2304 || inter_v != 1024) {
        std::ostringstream msg;
        msg << "[moe_ffn] v1 built for Kimi shapes (k_in=2304, inter=1024), "
            << "got k_in=" << k_in_v << ", inter=" << inter_v << ".";
        throw std::invalid_argument(msg.str());
    }
    if (gate_w.shape(1) != k_in_v / 8 || gate_s.shape(1) != k_in_v / 64) {
        throw std::invalid_argument("[moe_ffn] gate weight packing mismatch.");
    }
    if (gate_w.shape(2) != inter_v || up_w.shape(2) != inter_v) {
        throw std::invalid_argument("[moe_ffn] gate/up inter dim mismatch.");
    }
    const int rows = indices.size();
    if (rows != perm.size() || rows % 2 != 0) {
        throw std::invalid_argument(
            "[moe_ffn] sorted-panel expects even rows == perm size.");
    }
    if (indices.size() != x.shape(0) * topk.item<int>()) {
        throw std::invalid_argument("[moe_ffn] indices size != M * topk.");
    }

    Shape out_shape = {rows, inter_v};
    std::vector<array> inputs = {x,       gate_w, gate_s, gate_b, up_w,
                                 up_s,    up_b,   indices, perm,  topk,
                                 k_in,    inter};
    auto hidden = array::make_arrays(
        {out_shape},
        {float32},
        std::make_shared<MoEFFNGateUpS2Primitive>(stream),
        inputs);
    return hidden;
}

std::vector<array> moe_ffn_gate_up_s4(
    const array& x,
    const array& gate_w,
    const array& gate_s,
    const array& gate_b,
    const array& up_w,
    const array& up_s,
    const array& up_b,
    const array& indices,
    const array& perm,
    const array& topk,
    const array& k_in,
    const array& inter,
    StreamOrDevice s) {
    auto stream = to_stream(s);
    if (stream.device == Device::cpu) {
        throw std::invalid_argument("[moe_ffn] requires a GPU stream.");
    }
    if (x.dtype() != float16 && x.dtype() != bfloat16 && x.dtype() != float32) {
        std::ostringstream msg;
        msg << "[moe_ffn] expected fp16/bf16/fp32 activations, got "
            << x.dtype() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (indices.dtype() != int32 || perm.dtype() != int32) {
        throw std::invalid_argument(
            "[moe_ffn] indices/perm must be int32.");
    }
    if (!row_contiguous(x) || !row_contiguous(indices) ||
        !row_contiguous(perm)) {
        throw std::invalid_argument(
            "[moe_ffn] x/indices/perm must be row contiguous.");
    }
    validate_quant(gate_w, gate_s, gate_b);
    validate_quant(up_w, up_s, up_b);

    const int k_in_v = k_in.item<int>();
    const int inter_v = inter.item<int>();
    if (k_in_v != 2304 || inter_v != 1024) {
        std::ostringstream msg;
        msg << "[moe_ffn] v1 built for Kimi shapes (k_in=2304, inter=1024), "
            << "got k_in=" << k_in_v << ", inter=" << inter_v << ".";
        throw std::invalid_argument(msg.str());
    }
    if (gate_w.shape(1) != k_in_v / 8 || gate_s.shape(1) != k_in_v / 64) {
        throw std::invalid_argument("[moe_ffn] gate weight packing mismatch.");
    }
    if (gate_w.shape(2) != inter_v || up_w.shape(2) != inter_v) {
        throw std::invalid_argument("[moe_ffn] gate/up inter dim mismatch.");
    }
    const int rows = indices.size();
    if (rows != perm.size() || rows % 4 != 0) {
        throw std::invalid_argument(
            "[moe_ffn] sorted-panel s4 expects rows % 4 == 0 == perm size.");
    }
    if (indices.size() != x.shape(0) * topk.item<int>()) {
        throw std::invalid_argument("[moe_ffn] indices size != M * topk.");
    }

    Shape out_shape = {rows, inter_v};
    std::vector<array> inputs = {x,       gate_w, gate_s, gate_b, up_w,
                                 up_s,    up_b,   indices, perm,  topk,
                                 k_in,    inter};
    auto hidden = array::make_arrays(
        {out_shape},
        {float32},
        std::make_shared<MoEFFNGateUpS4Primitive>(stream),
        inputs);
    return hidden;
}

std::vector<array> moe_ffn_down_s2(
    const array& hidden,
    const array& down_w,
    const array& down_s,
    const array& down_b,
    const array& indices,
    const array& inter,
    const array& k_out,
    StreamOrDevice s) {
    auto stream = to_stream(s);
    if (stream.device == Device::cpu) {
        throw std::invalid_argument("[moe_ffn] requires a GPU stream.");
    }
    if (hidden.dtype() != float32) {
        throw std::invalid_argument("[moe_ffn] hidden must be float32.");
    }
    if (indices.dtype() != int32) {
        throw std::invalid_argument("[moe_ffn] indices must be int32.");
    }
    if (!row_contiguous(hidden) || !row_contiguous(indices)) {
        throw std::invalid_argument(
            "[moe_ffn] hidden/indices must be row contiguous.");
    }
    validate_quant(down_w, down_s, down_b);

    const int inter_v = inter.item<int>();
    const int k_out_v = k_out.item<int>();
    if (inter_v != 1024 || k_out_v != 2304) {
        std::ostringstream msg;
        msg << "[moe_ffn] v1 built for Kimi shapes (inter=1024, k_out=2304), "
            << "got inter=" << inter_v << ", k_out=" << k_out_v << ".";
        throw std::invalid_argument(msg.str());
    }
    if (down_w.shape(1) != inter_v / 8 || down_s.shape(1) != inter_v / 64) {
        throw std::invalid_argument("[moe_ffn] down weight packing mismatch.");
    }
    if (down_w.shape(2) != k_out_v) {
        throw std::invalid_argument("[moe_ffn] down k_out dim mismatch.");
    }
    const int rows = hidden.shape(0);
    if (indices.size() != rows || rows % 2 != 0) {
        throw std::invalid_argument(
            "[moe_ffn] sorted-panel expects even rows == indices size.");
    }

    Shape out_shape = {rows, k_out_v};
    std::vector<array> inputs = {
        hidden, down_w, down_s, down_b, indices, inter, k_out};
    auto out = array::make_arrays(
        {out_shape},
        {float32},
        std::make_shared<MoEFFNDownS2Primitive>(stream),
        inputs);
    return out;
}

} // namespace fusion_mlx::moe_ffn
