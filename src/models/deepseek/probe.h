#pragma once

#include "models/common/registry.h"
#include "models/deepseek/arch.h"

#include <filesystem>
#include <vector>

namespace seppia::models::deepseek {

struct VisionConfig {
    int hidden_size = k_vit_hidden;
    int num_layers = k_vit_layers;
    int num_heads = k_vit_heads;
    int head_dim = k_vit_head_dim;
    int intermediate_size = k_vit_inter;
    int patch_size = k_vit_patch_size;
    int merge_size = k_vit_merge_size;
    float rms_norm_eps = k_rms_norm_eps;
    float rope_theta = k_rope_theta_local;
    image::GridSpec grid = k_vision_grid;
};

struct Schedule {
    std::vector<int> compress_ratios;
    std::vector<int> kv_source_layer_ids;
    std::vector<int> index_source_layer_ids;
    std::vector<int> engram_layer_ids;
    int mtp_layers = k_mtp_layers;
    int mtp_experts = k_mtp_experts;
    int mtp_top_k = k_mtp_top_k;
    VisionConfig vision{};

    static Schedule default_schedule(int num_layers = k_num_layers);
    static Schedule from_model_path(const std::filesystem::path& model_path,
                                    const ModelConfig& cfg);

    int kv_source_of(int layer) const noexcept;
    int index_source_of(int layer) const noexcept;
    int compress_ratio_of(int layer) const noexcept;
    bool is_kv_source(int layer) const noexcept;
    bool is_index_source(int layer) const noexcept;
    bool is_engram_layer(int layer) const noexcept;
    int kv_source_slot(int layer) const noexcept;
    int kv_bytes_per_token(bool fp16) const noexcept;
};

struct DecoderSuffixBounds {
    int full_start = 0;
    int full_rows = 0;
    int warm_start = 0;
    int warm_rows = 0;
};

constexpr DecoderSuffixBounds compute_decoder_suffix_bounds(int total_tokens, int layer,
                                                            int num_layers,
                                                            int last_kv_source_layer,
                                                            int window_size,
                                                            int final_rows = 1) noexcept {
    DecoderSuffixBounds b{};
    if (total_tokens <= 0) return b;
    if (layer <= last_kv_source_layer || layer >= num_layers) {
        b.full_start = 0;
        b.full_rows = total_tokens;
        return b;
    }
    const int step = window_size > 1 ? (window_size - 1) : 0;
    const int layers_after = (num_layers - 1) > layer ? ((num_layers - 1) - layer) : 0;
    const int64_t need = static_cast<int64_t>(final_rows > 1 ? final_rows : 1) +
                         static_cast<int64_t>(layers_after) * static_cast<int64_t>(step);
    b.full_rows = static_cast<int>(need < static_cast<int64_t>(total_tokens)
                                       ? need
                                       : static_cast<int64_t>(total_tokens));
    b.full_start = total_tokens - b.full_rows;
    b.warm_start = (b.full_start > step) ? (b.full_start - step) : 0;
    b.warm_rows = b.full_start - b.warm_start;
    return b;
}

const Family& family() noexcept;

}  // namespace seppia::models::deepseek
