#pragma once

#include <cstdint>
#include <type_traits>

namespace seppia {

enum class RopeKind : uint8_t {
    none = 0,
    neox,
    interleaved,
    alibi_rel,
};

enum class RouterScore : uint8_t {
    softmax = 0,
    sigmoid,
    softplus_sqrt,
    normalized_sigmoid_score_bias,
    normalized_sigmoid_logit_bias,
};

struct ModelConfig {
    int hidden = 0;
    int num_layers = 0;
    int num_visits = 0;
    int full_visits = 0;
    int sliding_visits = 0;
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int d_rel = 0;
    int rel_extent = 0;
    int sliding_window = 0;
    int inter_size = 0;
    int experts = 0;
    int top_k = 0;
    int vocab_size = 0;
    int vocab_padded = 0;
    int loop_start = 0;
    int loop_end = 0;
    int loop_passes = 1;
    int gate_rank = 0;
    int rotary_dim = 0;
    int shared_inter_size = 0;
    int hc_count = 1;
    int hc_lowrank = 0;
    int full_attn_interval = 0;
    int gdn_k_heads = 0;
    int gdn_v_heads = 0;
    int gdn_head_dim = 0;
    int gdn_conv_k = 0;
    int indexer_q_heads = 0;
    int indexer_kv_heads = 0;
    int indexer_head_dim = 0;
    int indexer_budget = 0;
    int indexer_compress_ratio = 0;
    int ple_layer_idx = -1;
    int ple_embed_dim = 0;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_conv_k = 0;
    int ple_eos_token_id = 0;
    int ple_image_token_id = 0;
    int ple_vocab_base = 0;
    int ple_vocab_divisor = 0;
    int q_lora_rank = 0;
    int o_lora_rank = 0;
    int o_groups = 0;
    int num_nextn_predict_layers = 0;
    int candidate_topk_blocks = 0;
    int candidate_block_size = 0;
    int hc_sinkhorn_iters = 0;
    int kv_bytes_per_token_fp8 = 0;
    int kv_bytes_per_token_fp16 = 0;
    float routed_scaling_factor = 1.0f;
    float swiglu_limit = 0.0f;
    float hc_eps = 1e-6f;
    float yarn_rope_theta = 0.0f;
    float yarn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float yarn_mscale = 1.0f;
    int orig_max_pos = 0;
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-6f;
    RopeKind rope_kind = RopeKind::neox;
    RouterScore router_score = RouterScore::softmax;
    bool has_vision = false;
    bool has_mtp = false;
    int kv_lora_rank = 0;
    int qk_rope_head_dim = 0;
    int mla_page_tokens = 0;

    constexpr int gqa() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
    constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
    constexpr bool is_moe() const noexcept { return experts > 0 && top_k > 0; }
    constexpr bool is_mla() const noexcept { return kv_lora_rank > 0; }
    constexpr bool is_looped() const noexcept { return loop_passes > 1 && loop_end > loop_start; }
    constexpr int effective_mla_page_tokens() const noexcept {
        return mla_page_tokens > 0 ? mla_page_tokens : 64;
    }
    constexpr int effective_visits() const noexcept {
        return num_visits > 0 ? num_visits : num_layers;
    }
    constexpr int effective_full_visits() const noexcept {
        return full_visits > 0 ? full_visits : effective_visits();
    }
    constexpr int effective_vocab_padded() const noexcept {
        return vocab_padded > 0 ? vocab_padded : vocab_size;
    }

    constexpr int effective_rotary_dim() const noexcept {
        return rotary_dim > 0 ? rotary_dim : head_dim;
    }

    static constexpr ModelConfig qwen35_35b_a3b() noexcept {
        return ModelConfig{
            .hidden = 2048,
            .num_layers = 40,
            .num_visits = 40,
            .full_visits = 10,
            .sliding_visits = 0,
            .q_heads = 16,
            .kv_heads = 2,
            .head_dim = 256,
            .inter_size = 512,
            .experts = 256,
            .top_k = 8,
            .vocab_size = 248320,
            .vocab_padded = 248320,
            .rotary_dim = 64,
            .shared_inter_size = 512,
            .hc_count = 1,
            .hc_lowrank = 0,
            .full_attn_interval = 4,
            .gdn_k_heads = 16,
            .gdn_v_heads = 32,
            .gdn_head_dim = 128,
            .gdn_conv_k = 4,
            .ple_layer_idx = -1,
            .ple_eos_token_id = 248044,
            .ple_image_token_id = 248056,
            .num_nextn_predict_layers = 1,
            .rope_theta = 10000000.0f,
            .rms_norm_eps = 1e-6f,
            .rope_kind = RopeKind::neox,
            .has_vision = true,
            .has_mtp = true,
        };
    }

    static constexpr ModelConfig qwen4_35b_a3b() noexcept {
        return ModelConfig{
            .hidden = 2048,
            .num_layers = 40,
            .num_visits = 40,
            .full_visits = 10,
            .sliding_visits = 0,
            .q_heads = 16,
            .kv_heads = 2,
            .head_dim = 256,
            .inter_size = 512,
            .experts = 256,
            .top_k = 8,
            .vocab_size = 248320,
            .vocab_padded = 248320,
            .rotary_dim = 64,
            .shared_inter_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .full_attn_interval = 4,
            .gdn_k_heads = 16,
            .gdn_v_heads = 32,
            .gdn_head_dim = 128,
            .gdn_conv_k = 4,
            .indexer_q_heads = 4,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 128,
            .indexer_budget = 2048,
            .indexer_compress_ratio = 4,
            .ple_layer_idx = 1,
            .ple_embed_dim = 2048,
            .ple_ngram_size = 3,
            .ple_heads_per_ngram = 8,
            .ple_conv_k = 4,
            .ple_eos_token_id = 248044,
            .ple_image_token_id = 248056,
            .ple_vocab_base = 10000000,
            .ple_vocab_divisor = 512,
            .rope_theta = 10000000.0f,
            .rms_norm_eps = 1e-6f,
            .rope_kind = RopeKind::neox,
            .has_vision = true,
            .has_mtp = true,
        };
    }

    static constexpr ModelConfig inkling2_mini() noexcept {
        return ModelConfig{
            .hidden = 2304,
            .num_layers = 24,
            .num_visits = 48,
            .full_visits = 8,
            .sliding_visits = 40,
            .q_heads = 24,
            .kv_heads = 8,
            .head_dim = 128,
            .d_rel = 16,
            .rel_extent = 1024,
            .sliding_window = 1024,
            .inter_size = 1152,
            .experts = 128,
            .top_k = 8,
            .vocab_size = 200058,
            .vocab_padded = 201024,
            .loop_start = 6,
            .loop_end = 18,
            .loop_passes = 3,
            .gate_rank = 64,
            .rope_theta = 0.0f,
            .rms_norm_eps = 1e-6f,
            .rope_kind = RopeKind::alibi_rel,
            .has_vision = true,
            .has_mtp = true,
        };
    }

    constexpr bool operator==(const ModelConfig&) const noexcept = default;
};

static_assert(std::is_trivially_copyable_v<ModelConfig>);
static_assert(!std::is_polymorphic_v<ModelConfig>);

}  // namespace seppia
