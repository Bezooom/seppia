#pragma once

#include "core/checkpoint.h"
#include "core/memory.h"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#include "models/common/expert_tier.h"
#include "models/common/model.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/engram_host.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace seppia::models::deepseek {

struct LayerWeights {
    weights::Dense hc_attn_fn{};
    const float* hc_attn_bias = nullptr;
    const float* hc_attn_scale = nullptr;
    weights::Dense hc_ffn_fn{};
    const float* hc_ffn_bias = nullptr;
    const float* hc_ffn_scale = nullptr;

    const float* input_norm = nullptr;
    const float* post_attn_norm = nullptr;

    weights::Dense wq_a{};
    const float* q_norm = nullptr;
    weights::Dense wq_b{};
    weights::Dense wkv_a{};
    const float* kv_norm = nullptr;
    weights::Dense wo_a{};
    weights::Dense wo_b{};
    const float* attn_sink = nullptr;

    weights::Dense compress_kv{};
    weights::Dense compress_gate_mat{};
    const float* compress_gate = nullptr;
    const float* compress_norm = nullptr;
    weights::Dense indexer_wq{};
    weights::Dense indexer_wk{};
    weights::Dense indexer_w_proj{};
    const float* indexer_k_norm_w = nullptr;
    const float* indexer_k_norm_b = nullptr;

    const void* router_w = nullptr;
    const float* router_bias = nullptr;
    const float* router_bias_vl = nullptr;
    weights::Dense shared_gate{};
    weights::Dense shared_up{};
    weights::Dense shared_down{};
    weights::Expert experts{};
    kernels::moe::ExpertLora expert_lora{};
    bool experts_offloaded = false;
    bool experts_in_graph_cache = false;
    int expert_tier_index = -1;
    kernels::moe::cache::Table moe_cache{};

    bool has_engram = false;
    EngramGpuWeights engram_gpu{};
    EngramHostTable engram_host;
};

struct LoadedWeights {
    ModelConfig cfg{};
    Schedule schedule{};
    weights::Dense embed{};
    const float* final_norm = nullptr;
    weights::Dense lm_head{};
    std::vector<LayerWeights> layers;
    std::vector<cuda::DeviceBuffer> gpu_bufs;
    std::vector<cuda::PinnedHost> host_pinned_bufs;
    std::unique_ptr<checkpoint::Bundle> backing_bundle;
    std::unique_ptr<ExpertTier> expert_tier;
    std::vector<std::vector<std::byte>> sleep_backup;
    std::vector<const void*> sleep_old_ptrs;
    bool sleeping = false;
    bool has_offloaded_experts = false;
    bool supports_in_graph_experts = true;
    uint64_t active_lora_hash = 0;

    void sleep_to_ram(Stream stream);
    void wake_from_ram(Stream stream);
    std::size_t resident_vram_bytes() const noexcept;
};

std::unique_ptr<LoadedWeights> load_weights(const RuntimeConfig& cfg, const Schedule& sched,
                                            const gpu::Facts& facts, Stream stream);

}  // namespace seppia::models::deepseek
