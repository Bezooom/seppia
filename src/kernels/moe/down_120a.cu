#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "down_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#define SEPPIA_MOE_KERNEL_NS sm120a
#include "kernels/moe/down_fast_mma.cuh"

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, bool evict_first, bool enable_pdl, const Shape& shape,
               cudaStream_t stream) {
    const bool use_tree = tree_mask != nullptr && m > 1;
    dispatch_tile_spec(shape, "moe::down_120a: unsupported MoE shape", [&](auto dims) {
        using D = decltype(dims);
        dispatch_bool(use_tree, [&](auto tree_c) {
            dispatch_fast_fmt(expert.w2_format, [&](auto fmt_c) {
                launch_down_fast_impl<D::k_h, D::k_i, D::k_experts,
                                      std::decay_t<decltype(fmt_c)>::value,
                                      std::decay_t<decltype(tree_c)>::value>(
                    act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                    tree_mask, ws, policy, evict_first, enable_pdl, stream);
            });
        });
    });
}

}  // namespace seppia::kernels::moe::detail
