#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "nvfp4_bf16tc_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#define SEPPIA_NVFP4_BF16TC_NS sm120a
#include "kernels/moe/nvfp4_bf16tc.cuh"

#include <cstdint>

namespace seppia::kernels::moe::detail {

void up_nvfp4_bf16tc_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                          uint16_t* out_bf16, const Nvfp4Worklist* wl, const LaunchPolicy& policy,
                          const Shape& shape, cudaStream_t stream, const float2* delta_gu) {
    launch_up_nvfp4_bf16tc_impl(x_bf16, m, idx, expert, out_bf16, wl, policy, shape, stream,
                                delta_gu);
}

void down_nvfp4_bf16tc_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                            const Expert& expert, const float* conv_w, float* conv_state,
                            float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                            const float* y_shared, const Workspace& ws, const LaunchPolicy& policy,
                            const Shape& shape, cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_default_impl(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                          out_f32, conv_hist_f32, tree_mask, y_shared, ws, policy,
                                          shape, stream);
}

void down_nvfp4_bf16tc_slots_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                  const Nvfp4Worklist* wl, const float* wts, const Expert& expert,
                                  float* slots_f32, const LaunchPolicy& policy, const Shape& shape,
                                  cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_slots_impl(act_bf16, m, idx, wl, wts, expert, slots_f32, policy, shape,
                                        stream);
}

void down_nvfp4_bf16tc_residual_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, float* dst_f32,
                                     const float* y_shared, const float* scale, const Workspace& ws,
                                     const LaunchPolicy& policy, const Shape& shape,
                                     cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::ScaledResidualAdd{dst_f32, y_shared, scale});
}

void down_nvfp4_bf16tc_sigmoid_gate_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                         const float* wts, const Expert& expert, float* dst_f32,
                                         const float* y_shared, const float* gate,
                                         bool per_token_gate, const Workspace& ws,
                                         const LaunchPolicy& policy, const Shape& shape,
                                         cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::SigmoidGateAdd{dst_f32, y_shared, gate, per_token_gate});
}

void down_nvfp4_bf16tc_hc_write_120a(const uint16_t* act_bf16, int m, const int32_t* idx,
                                     const float* wts, const Expert& expert, const HcWrite& hc,
                                     const Workspace& ws, const LaunchPolicy& policy,
                                     const Shape& shape, cudaStream_t stream) {
    launch_down_nvfp4_bf16tc_hc_write_impl(act_bf16, m, idx, wts, expert, hc, ws, policy, shape,
                                           stream);
}

}  // namespace seppia::kernels::moe::detail
