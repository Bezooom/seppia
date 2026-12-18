#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/moe/nvfp4_bf16tc.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

__global__ void __launch_bounds__(128)
nvfp4_build_worklist_kernel(const int32_t* __restrict__ idx, int nslots, int top_k,
                            Nvfp4Worklist* __restrict__ wl) {
    pdl_wait();
    build_nvfp4_worklist_cta128(idx, nslots, top_k, wl);
    pdl_trigger();
}

void validate_nvfp4_up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                       const uint16_t* out_bf16, const Shape& shape) {
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0,
                 "moe::up_nvfp4_bf16tc: invalid shape");
    SEPPIA_CHECK(m >= 1 && m <= k_nvfp4_max_decode_m &&
                     static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                         static_cast<std::size_t>(k_nvfp4_max_slots),
                 "moe::up_nvfp4_bf16tc: m or slot count out of range");
    SEPPIA_CHECK((shape.hidden % 32) == 0,
                 "moe::up_nvfp4_bf16tc: hidden must be divisible by 32");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && out_bf16 != nullptr &&
                     expert.w13 != nullptr && expert.w13_scale != nullptr &&
                     expert.w13_factor != nullptr,
                 "moe::up_nvfp4_bf16tc: null argument");
    SEPPIA_CHECK(expert.w13_format == ExpertFormat::nvfp4,
                 "moe::up_nvfp4_bf16tc: requires nvfp4 format");
}

void validate_nvfp4_down(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                         const Expert& expert, const void* out_ptr, const Shape& shape,
                         const char* tag) {
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0, tag);
    SEPPIA_CHECK(m >= 1 && m <= k_nvfp4_max_decode_m &&
                     static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) <=
                         static_cast<std::size_t>(k_nvfp4_max_slots),
                 tag);
    SEPPIA_CHECK((shape.hidden % 32) == 0 && (shape.inter % 32) == 0, tag);
    SEPPIA_CHECK(act_bf16 != nullptr && idx != nullptr && wts != nullptr && out_ptr != nullptr &&
                     expert.w2 != nullptr && expert.w2_scale != nullptr &&
                     expert.w2_factor != nullptr,
                 tag);
    SEPPIA_CHECK(expert.w2_format == ExpertFormat::nvfp4, tag);
}

void dispatch_up_with_wl(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                         uint16_t* out_bf16, const Nvfp4Worklist* wl, const LaunchPolicy& policy,
                         const Shape& shape, cudaStream_t stream, const float2* delta_gu) {
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::up_nvfp4_bf16tc_120a(x_bf16, m, idx, expert, out_bf16, wl, policy, shape, stream,
                                     delta_gu);
        return;
    }
#endif
    launch_up_nvfp4_bf16tc_impl(x_bf16, m, idx, expert, out_bf16, wl, policy, shape, stream,
                                delta_gu);
}

void dispatch_down_slots_with_wl(const uint16_t* act_bf16, int m, const int32_t* idx,
                                 const Nvfp4Worklist* wl, const float* wts, const Expert& expert,
                                 float* slots_f32, const LaunchPolicy& policy, const Shape& shape,
                                 cudaStream_t stream) {
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::down_nvfp4_bf16tc_slots_120a(act_bf16, m, idx, wl, wts, expert, slots_f32, policy,
                                             shape, stream);
        return;
    }
#endif
    launch_down_nvfp4_bf16tc_slots_impl(act_bf16, m, idx, wl, wts, expert, slots_f32, policy, shape,
                                        stream);
}

}  // namespace

namespace detail {

void launch_nvfp4_build_worklist(const int32_t* idx, int m, int top_k, Nvfp4Worklist* wl,
                                 bool enable_pdl, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(nvfp4_build_worklist_kernel, dim3(1), dim3(128), 0, stream, enable_pdl,
                          idx, m * top_k, top_k, wl));
}

}  // namespace detail

bool supports_nvfp4_bf16tc_decode(const Expert& expert, int m, const Shape& shape) noexcept {
    if (m < 1 || m > k_nvfp4_max_decode_m) return false;
    if (expert.gate_up == GateUpLayout::nongated || shape.act != MoeAct::swiglu) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.experts <= 0 || shape.top_k <= 0) {
        return false;
    }
    if (static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k) >
        static_cast<std::size_t>(k_nvfp4_max_slots)) {
        return false;
    }
    if ((shape.hidden % 32) != 0 || (shape.inter % 32) != 0) return false;
    if (expert.w13 == nullptr || expert.w13_scale == nullptr || expert.w13_factor == nullptr ||
        expert.w2 == nullptr || expert.w2_scale == nullptr || expert.w2_factor == nullptr) {
        return false;
    }
    return expert.w13_format == ExpertFormat::nvfp4 && expert.w2_format == ExpertFormat::nvfp4;
}

void up_nvfp4_bf16tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                     uint16_t* out_bf16, const Workspace* ws, const LaunchPolicy& policy,
                     cudaStream_t stream, const Shape& shape, const float2* delta_gu) {
    validate_nvfp4_up(x_bf16, m, idx, expert, out_bf16, shape);
    const bool need_wl = (m > k_max_decode_m || shape.top_k > 8);
    const Nvfp4Worklist* wl = nullptr;
    if (need_wl && ws != nullptr && ws->scratch != nullptr &&
        ws->scratch_bytes >= k_nvfp4_wl_bytes) {
        auto* wl_mut = static_cast<Nvfp4Worklist*>(ws->scratch);
        detail::launch_nvfp4_build_worklist(idx, m, shape.top_k, wl_mut, policy.pdl, stream);
        wl = wl_mut;
    }
    dispatch_up_with_wl(x_bf16, m, idx, expert, out_bf16, wl, policy, shape, stream, delta_gu);
}

void down_nvfp4_bf16tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                       const Expert& expert, const float* conv_w, float* conv_state,
                       float* out_f32, float* conv_hist_f32, const uint8_t* tree_mask,
                       const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream,
                       const Shape& shape, const float* y_shared) {
    validate_nvfp4_down(act_bf16, m, idx, wts, expert, out_f32, shape,
                        "moe::down_nvfp4_bf16tc: invalid argument");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::down_nvfp4_bf16tc: conv_w and conv_state mismatch");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::down_nvfp4_bf16tc: conv_hist_f32 requires conv_w");
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::down_nvfp4_bf16tc_120a(act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32,
                                       conv_hist_f32, tree_mask, y_shared, ws, policy, shape,
                                       stream);
        return;
    }
#endif
    launch_down_nvfp4_bf16tc_default_impl(act_bf16, m, idx, wts, expert, conv_w, conv_state,
                                          out_f32, conv_hist_f32, tree_mask, y_shared, ws, policy,
                                          shape, stream);
}

void down_nvfp4_bf16tc_slots(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                             const Expert& expert, float* slots_f32, const Workspace& ws,
                             const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    validate_nvfp4_down(act_bf16, m, idx, wts, expert, slots_f32, shape,
                        "moe::down_nvfp4_bf16tc_slots: invalid argument");
    const bool need_wl = (m > k_max_decode_m || shape.top_k > 8);
    const Nvfp4Worklist* wl = nullptr;
    if (need_wl) {
        SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= k_nvfp4_wl_bytes,
                     "moe::down_nvfp4_bf16tc_slots: insufficient workspace scratch");
        auto* wl_mut = static_cast<Nvfp4Worklist*>(ws.scratch);
        detail::launch_nvfp4_build_worklist(idx, m, shape.top_k, wl_mut, policy.pdl, stream);
        wl = wl_mut;
    }
    dispatch_down_slots_with_wl(act_bf16, m, idx, wl, wts, expert, slots_f32, policy, shape,
                                stream);
}

void down_nvfp4_bf16tc_residual(const uint16_t* act_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, float* dst_f32,
                                const float* y_shared, const float* scale, const Workspace& ws,
                                const LaunchPolicy& policy, cudaStream_t stream,
                                const Shape& shape) {
    validate_nvfp4_down(act_bf16, m, idx, wts, expert, dst_f32, shape,
                        "moe::down_nvfp4_bf16tc_residual: invalid argument");
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::down_nvfp4_bf16tc_residual_120a(act_bf16, m, idx, wts, expert, dst_f32, y_shared,
                                                scale, ws, policy, shape, stream);
        return;
    }
#endif
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::ScaledResidualAdd{dst_f32, y_shared, scale});
}

void down_nvfp4_bf16tc_sigmoid_gate(const uint16_t* act_bf16, int m, const int32_t* idx,
                                    const float* wts, const Expert& expert, float* dst_f32,
                                    const float* y_shared, const float* gate, bool per_token_gate,
                                    const Workspace& ws, const LaunchPolicy& policy,
                                    cudaStream_t stream, const Shape& shape) {
    validate_nvfp4_down(act_bf16, m, idx, wts, expert, dst_f32, shape,
                        "moe::down_nvfp4_bf16tc_sigmoid_gate: invalid argument");
    SEPPIA_CHECK(gate != nullptr, "moe::down_nvfp4_bf16tc_sigmoid_gate: null gate");
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::down_nvfp4_bf16tc_sigmoid_gate_120a(act_bf16, m, idx, wts, expert, dst_f32,
                                                    y_shared, gate, per_token_gate, ws, policy,
                                                    shape, stream);
        return;
    }
#endif
    launch_down_nvfp4_bf16tc_epilogue(
        act_bf16, m, idx, wts, expert, ws, policy, shape, stream,
        nvfp4_epilogue::SigmoidGateAdd{dst_f32, y_shared, gate, per_token_gate});
}

void down_nvfp4_bf16tc_hc_write(const uint16_t* act_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const HcWrite& hc,
                                const Workspace& ws, const LaunchPolicy& policy,
                                cudaStream_t stream, const Shape& shape) {
    validate_nvfp4_down(act_bf16, m, idx, wts, expert, hc.hc_state, shape,
                        "moe::down_nvfp4_bf16tc_hc_write: invalid argument");
    SEPPIA_CHECK(hc.hc_inject != nullptr && hc.hc_count > 0,
                 "moe::down_nvfp4_bf16tc_hc_write: invalid hc_inject or hc_count");
    SEPPIA_CHECK(hc.shared_gate == nullptr || hc.y_shared != nullptr,
                 "moe::down_nvfp4_bf16tc_hc_write: shared_gate requires y_shared");
#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma) {
        detail::down_nvfp4_bf16tc_hc_write_120a(act_bf16, m, idx, wts, expert, hc, ws, policy,
                                                shape, stream);
        return;
    }
#endif
    launch_down_nvfp4_bf16tc_hc_write_impl(act_bf16, m, idx, wts, expert, hc, ws, policy, shape,
                                           stream);
}

const float* up_down_nvfp4_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                 const float* wts, const Expert& expert, const Workspace& ws,
                                 const LaunchPolicy& policy, cudaStream_t stream,
                                 const Shape& shape, const float2* delta_gu) {
    SEPPIA_CHECK(supports_nvfp4_bf16tc_decode(expert, m, shape),
                 "moe::up_down_nvfp4_slots: unsupported format or shape");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && wts != nullptr,
                 "moe::up_down_nvfp4_slots: null argument");
    const std::size_t need = nvfp4_bf16tc_scratch_bytes(m, shape);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need,
                 "moe::up_down_nvfp4_slots: insufficient workspace scratch");

    auto* base = static_cast<uint8_t*>(ws.scratch);
    auto* wl = reinterpret_cast<Nvfp4Worklist*>(base);
    std::size_t off = math::align_up(k_nvfp4_wl_bytes, k_workspace_align_bytes);
    const std::size_t nslots = static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.top_k);
    auto* slots_f32 = reinterpret_cast<float*>(base + off);
    off += math::align_up(nslots * static_cast<std::size_t>(shape.hidden) * sizeof(float),
                          k_workspace_align_bytes);
    auto* act_bf16 = reinterpret_cast<uint16_t*>(base + off);

    const bool need_wl = (m > k_max_decode_m || shape.top_k > 8);
    if (need_wl) {
        detail::launch_nvfp4_build_worklist(idx, m, shape.top_k, wl, policy.pdl, stream);
    }
    dispatch_up_with_wl(x_bf16, m, idx, expert, act_bf16, need_wl ? wl : nullptr, policy, shape,
                        stream, delta_gu);
    dispatch_down_slots_with_wl(act_bf16, m, idx, need_wl ? wl : nullptr, wts, expert, slots_f32,
                                policy, shape, stream);
    return slots_f32;
}

}  // namespace seppia::kernels::moe
