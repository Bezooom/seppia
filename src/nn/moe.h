#pragma once

#include "kernels/blas/blas.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace seppia::nn {

using PrefillMissStage = kernels::PrefillMissStage;

constexpr kernels::moe::LaunchPolicy moe_policy(const gpu::Facts& facts,
                                                const gpu::Paths& paths = {}) noexcept {
    return kernels::moe::LaunchPolicy{
        .cc = facts.cc(),
        .sms = facts.sms,
        .smem_block_optin_bytes = facts.smem_block_optin_bytes,
        .has_fp8 = facts.has_fp8,
        .has_clusters = facts.has_clusters,
        .pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl,
        .l2_evict_first =
            paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first,
        .block_scaled_mma =
            paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a && facts.has_block_scaled_mma,
        .split_down_nvfp4 = paths.moe_down_nvfp4 == gpu::MoeDownPath::split_k,
        .split_down_mxfp8 = paths.moe_down_mxfp8 == gpu::MoeDownPath::split_k,
    };
}

constexpr kernels::moe::Shape moe_shape(const ModelConfig& cfg,
                                        bool has_softcap = false) noexcept {
    return kernels::moe::Shape{
        .hidden = cfg.hidden,
        .inter = cfg.inter_size,
        .experts = cfg.experts,
        .top_k = cfg.top_k,
        .softcap_act = has_softcap,
        .swiglu_limit = cfg.swiglu_limit,
    };
}

struct MoE {
    weights::Expert experts{};
    const __nv_bfloat16* router_w = nullptr;
    const float* router_bias = nullptr;
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::moe::Shape shape{};
    std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;
    const kernels::moe::ExpertLora* lora = nullptr;
    RouterScore router_score = RouterScore::sigmoid;
    float routed_scaling_factor = 1.0f;
    const float* router_bias_alt = nullptr;

    kernels::moe::WorkspaceBytes workspace_bytes(int max_m, int max_prefill_tokens) const noexcept;

    void decode(Ctx& c, Tensor<const __nv_bfloat16> x, const std::int32_t* idx, const float* wts,
                const float* conv_w, float* conv_state, float* out_f32,
                float* conv_hist_f32 = nullptr, const std::uint8_t* tree_mask = nullptr,
                const kernels::moe::Workspace& ws = {}) const;

    bool can_prefill_routed(int tokens, const kernels::moe::cache::Table* cache = nullptr,
                            const PrefillMissStage* prefill_miss_stage = nullptr) const noexcept;

    void prefill_routed(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                        Tensor<__nv_bfloat16> down_out, Tensor<float> wts_out,
                        const kernels::moe::Workspace& ws = {},
                        const kernels::moe::cache::Table* cache = nullptr,
                        std::optional<RouterScore> score = std::nullopt,
                        const std::uint8_t* alt_bias_mask = nullptr,
                        const PrefillMissStage* prefill_miss_stage = nullptr,
                        std::int32_t* top_idx_out = nullptr) const;

    void prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                 Tensor<__nv_bfloat16> out, const kernels::moe::Workspace& ws = {},
                 const kernels::moe::cache::Table* cache = nullptr,
                 std::optional<RouterScore> score = std::nullopt,
                 const std::uint8_t* alt_bias_mask = nullptr,
                 const PrefillMissStage* prefill_miss_stage = nullptr,
                 std::int32_t* top_idx_out = nullptr) const;

    Tensor<__nv_bfloat16> prefill(Ctx& c, Tensor<const __nv_bfloat16> x, const float* router_logits,
                                  const kernels::moe::Workspace& ws = {},
                                  const kernels::moe::cache::Table* cache = nullptr,
                                  std::optional<RouterScore> score = std::nullopt,
                                  const std::uint8_t* alt_bias_mask = nullptr,
                                  const PrefillMissStage* prefill_miss_stage = nullptr,
                                  std::int32_t* top_idx_out = nullptr) const {
        auto out = c.alloc<__nv_bfloat16>(x.rows, x.cols);
        prefill(c, x, router_logits, out, ws, cache, score, alt_bias_mask, prefill_miss_stage,
                top_idx_out);
        return out;
    }
};

static_assert(std::is_trivially_copyable_v<MoE>);
static_assert(!std::is_polymorphic_v<MoE>);

}
