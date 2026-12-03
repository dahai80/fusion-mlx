#include "moe_router.h"

#include <dlfcn.h>
#include <filesystem>
#include <sstream>
#include <string>

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"

namespace fusion_mlx::moe_router {

namespace {

using namespace mlx::core;

std::string current_binary_dir() {
    static std::string binary_dir = []() {
        Dl_info info;
        if (!dladdr(reinterpret_cast<void*>(&current_binary_dir), &info)) {
            throw std::runtime_error(
                "Unable to locate moe_router binary dir.");
        }
        return std::filesystem::path(info.dli_fname).parent_path().string();
    }();
    return binary_dir;
}

bool row_contiguous(const array& arr) {
    return arr.flags().row_contiguous && arr.strides(-1) == 1;
}

std::string router_type_name(Dtype dtype) {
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
    msg << "Unsupported MoE router dtype: " << dtype << ".";
    throw std::invalid_argument(msg.str());
}

class MoERouterPrimitive : public Primitive {
 public:
    explicit MoERouterPrimitive(Stream stream, int topk) :
        Primitive(stream), topk_(topk) {
    }

    static bool unsupported(
        const array& scores,
        const array& bias,
        const array& scale,
        int topk,
        Stream s) {
        if (s.device == Device::cpu) {
            return true;
        }
        if (scores.dtype() != float16 && scores.dtype() != bfloat16 &&
            scores.dtype() != float32) {
            return true;
        }
        if (bias.dtype() != scores.dtype() || scale.dtype() != float32) {
            return true;
        }
        if (scores.ndim() < 1 || scores.shape(-1) != 256) {
            return true;
        }
        if (bias.size() != 256 || scale.size() != 1) {
            return true;
        }
        if (topk != 8 || scores.shape(-1) != 256) {
            return true;
        }
        if (!row_contiguous(scores) || !row_contiguous(bias) ||
            !row_contiguous(scale)) {
            return true;
        }
        return false;
    }

    void eval_cpu(
        const std::vector<array>& /* inputs */,
        std::vector<array>& /* outputs */) override {
        throw std::runtime_error("MoERouterPrimitive has no CPU path.");
    }

    void eval_gpu(
        const std::vector<array>& inputs,
        std::vector<array>& outputs) override {
        auto& s = stream();
        auto& d = metal::device(s.device);

        const auto& scores = inputs[0];
        const auto& bias = inputs[1];
        const auto& scale = inputs[2];
        auto& inds = outputs[0];
        auto& wts = outputs[1];

        inds.set_data(allocator::malloc(inds.nbytes()));
        wts.set_data(allocator::malloc(wts.nbytes()));

        const int rows = scores.size() / 256;

        std::string kname;
        concatenate(
            kname,
            "moe_router_",
            router_type_name(scores.dtype()),
            "_e256_k",
            topk_);

        auto lib = d.get_library("fusion_mlx_moe_router", current_binary_dir());
        auto kernel = d.get_kernel(kname, lib);
        auto& compute_encoder = metal::get_command_encoder(s);
        compute_encoder.set_compute_pipeline_state(kernel);
        compute_encoder.set_input_array(scores, 0);
        compute_encoder.set_input_array(bias, 1);
        compute_encoder.set_input_array(scale, 2);
        compute_encoder.set_output_array(inds, 3);
        compute_encoder.set_output_array(wts, 4);
        MTL::Size grid_dims(rows, 1, 1);
        MTL::Size group_dims(256, 1, 1);
        compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    }

    DEFINE_NAME(MoERouterPrimitive)
    DEFINE_INPUT_OUTPUT_SHAPE()
    bool is_equivalent(const Primitive& other) const override {
        auto* p = static_cast<const MoERouterPrimitive*>(&other);
        return p->topk_ == topk_;
    }
    auto state() const {
        return std::make_tuple(topk_);
    }

 private:
    int topk_;
};

} // namespace

std::vector<array> moe_fused_router(
    const array& scores,
    const array& bias,
    const array& scale,
    int topk,
    StreamOrDevice s /* = {} */) {
    if (scores.ndim() < 1 || scores.shape(-1) != 256) {
        std::ostringstream msg;
        msg << "[fusion_mlx_moe_router.moe_fused_router] expected scores with "
            << "last dim 256, got shape " << scores.shape() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (topk != 8) {
        std::ostringstream msg;
        msg << "[fusion_mlx_moe_router.moe_fused_router] only topk=8 is built, "
            << "got " << topk << ".";
        throw std::invalid_argument(msg.str());
    }
    if (scores.dtype() != float16 && scores.dtype() != bfloat16 &&
        scores.dtype() != float32) {
        std::ostringstream msg;
        msg << "[fusion_mlx_moe_router.moe_fused_router] expected float16/"
            << "bfloat16/float32 scores, got " << scores.dtype() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (bias.dtype() != scores.dtype() || bias.size() != 256) {
        std::ostringstream msg;
        msg << "[fusion_mlx_moe_router.moe_fused_router] expected bias with "
            << "dtype " << scores.dtype() << " and 256 elements, got "
            << bias.dtype() << "/" << bias.size() << ".";
        throw std::invalid_argument(msg.str());
    }
    if (scale.dtype() != float32 || scale.size() != 1) {
        std::ostringstream msg;
        msg << "[fusion_mlx_moe_router.moe_fused_router] expected 1-element "
            << "float32 scale, got " << scale.dtype() << "/" << scale.size()
            << ".";
        throw std::invalid_argument(msg.str());
    }

    auto stream = to_stream(s);
    if (MoERouterPrimitive::unsupported(scores, bias, scale, topk, stream)) {
        throw std::invalid_argument(
            "[fusion_mlx_moe_router.moe_fused_router] unsupported "
            "configuration (device/dtype/layout).");
    }

    Shape lead(scores.shape().begin(), scores.shape().end() - 1);
    Shape flat = lead;
    flat.push_back(topk);
    std::vector<array> inputs = {scores, bias, scale};
    auto outs = array::make_arrays(
        {flat, flat},
        {int32, scores.dtype()},
        std::make_shared<MoERouterPrimitive>(stream, topk),
        inputs);
    return outs;
}

} // namespace fusion_mlx::moe_router
