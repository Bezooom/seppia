#pragma once

#include "core/checkpoint.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::deepseek {

enum class CheckpointStyle : uint8_t {
    hf_fp8_mxfp4 = 0,
    nvidia_nvfp4,
    gguf,
    pack_v3,
};

struct TensorSlot {
    std::string weight;
    std::string scale;
    std::string factor;
};

struct LayerTensorMap {
    TensorSlot hc_attn_fn;
    TensorSlot hc_attn_bias;
    TensorSlot hc_attn_scale;
    TensorSlot hc_ffn_fn;
    TensorSlot hc_ffn_bias;
    TensorSlot hc_ffn_scale;
    TensorSlot input_norm;
    TensorSlot post_attn_norm;

    TensorSlot wq_a;
    TensorSlot q_norm;
    TensorSlot wq_b;
    TensorSlot wkv_a;
    TensorSlot kv_norm;
    TensorSlot wo_a;
    TensorSlot wo_b;
    TensorSlot attn_sink;

    TensorSlot compress_kv;
    TensorSlot compress_gate;
    TensorSlot compress_norm;
    TensorSlot indexer_wq;
    TensorSlot indexer_wk;
    TensorSlot indexer_w_proj;
    TensorSlot indexer_k_norm_w;
    TensorSlot indexer_k_norm_b;

    TensorSlot router_w;
    TensorSlot router_bias;
    TensorSlot router_bias_vl;
    TensorSlot shared_gate;
    TensorSlot shared_up;
    TensorSlot shared_down;

    std::string experts_w13_packed;
    std::string experts_w13_scale;
    std::string experts_w13_factor;
    std::string experts_w1_packed;
    std::string experts_w1_scale;
    std::string experts_w1_factor;
    std::string experts_w3_packed;
    std::string experts_w3_scale;
    std::string experts_w3_factor;
    std::string experts_w2_packed;
    std::string experts_w2_scale;
    std::string experts_w2_factor;

    TensorSlot engram_wkv;
    TensorSlot engram_gate;
    TensorSlot engram_q_norm;
    TensorSlot engram_k_norm;
    std::vector<std::string> engram_table_shards;
    bool engram_table_is_concat = false;
};

struct MtpTensorMap {
    TensorSlot main_proj;
    TensorSlot main_norm;
    LayerTensorMap block;
    TensorSlot final_norm;
    TensorSlot markov_w1;
    TensorSlot markov_w2;
    TensorSlot conf_proj;
};

struct GlobalTensorMap {
    CheckpointStyle style = CheckpointStyle::hf_fp8_mxfp4;
    TensorSlot embed;
    TensorSlot final_norm;
    TensorSlot lm_head;
};

CheckpointStyle detect_checkpoint_style(const checkpoint::Bundle& bundle) noexcept;

GlobalTensorMap resolve_global_tensors(const checkpoint::Bundle& bundle);

LayerTensorMap resolve_layer_tensors(const checkpoint::Bundle& bundle, int layer,
                                     bool is_kv_source, bool is_index_source, bool is_engram);

inline LayerTensorMap resolve_layer_tensors(const checkpoint::Bundle& bundle, int layer,
                                            bool is_kv_source, bool is_engram) {
    return resolve_layer_tensors(bundle, layer, is_kv_source, is_kv_source, is_engram);
}

MtpTensorMap resolve_mtp_tensors(const checkpoint::Bundle& bundle, int mtp_idx,
                                 int num_backbone_layers);

std::optional<std::string> resolve_first_present(const checkpoint::Bundle& bundle,
                                                 std::span<const std::string> candidates);

void repack_mxfp4_hf_to_ggml(std::span<const uint8_t> hf_codes, std::span<const uint8_t> hf_scales,
                             std::span<uint8_t> ggml_blocks, int rows, int cols);

}  // namespace seppia::models::deepseek
