#pragma once

#include "seppia/engine.h"
#include "seppia/model_config.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace seppia::models::deepseek {

inline constexpr std::string_view k_default_model_id = "deepseek-v4.1-flash";

inline constexpr int k_vocab_size = 129280;
inline constexpr int k_hidden_dim = 5120;
inline constexpr int k_num_layers = 40;
inline constexpr int k_mtp_layers = 3;
inline constexpr int k_q_heads = 64;
inline constexpr int k_head_dim = 512;
inline constexpr int k_nope_dim = 448;
inline constexpr int k_rope_dim = 64;
inline constexpr int k_q_lora_rank = 1280;
inline constexpr int k_o_lora_rank = 1024;
inline constexpr int k_o_groups = 8;
inline constexpr int k_window_tokens = 128;
inline constexpr int k_window_ring_slots = 136;
inline constexpr int k_experts = 384;
inline constexpr int k_top_k = 6;
inline constexpr int k_mtp_experts = 128;
inline constexpr int k_mtp_top_k = 3;
inline constexpr int k_moe_inter_dim = 2304;
inline constexpr int k_shared_inter_dim = 2304;
inline constexpr int k_hc_count = 4;
inline constexpr int k_hc_sinkhorn_iters = 20;
inline constexpr int k_indexer_heads = 32;
inline constexpr int k_indexer_head_dim = 128;
inline constexpr int k_indexer_topk = 512;
inline constexpr int k_candidate_block_size = 8;
inline constexpr int k_candidate_topk_blocks = 2048;
inline constexpr int k_prompt_skip_layer = 20;
inline constexpr int k_prompt_skip_tail_tokens = 2668;
inline constexpr int32_t k_dspark_noise_token_id = 128799;
inline constexpr int32_t k_image_token_id = 129264;
inline constexpr int32_t k_pad_token_id = 2;
inline constexpr int k_kv_bytes_fp8 = 920;
inline constexpr int k_kv_bytes_fp16 = 3200;
inline constexpr int k_max_context_tokens = 1048576;
inline constexpr int k_orig_max_pos = 65536;

inline constexpr float k_rms_norm_eps = 1e-6f;
inline constexpr float k_mhc_rms_eps = 1e-20f;
inline constexpr float k_hc_eps = 1e-6f;
inline constexpr float k_routed_scaling_factor = 1.5f;
inline constexpr float k_swiglu_limit = 10.0f;
inline constexpr float k_rope_theta_local = 10000.0f;
inline constexpr float k_rope_theta_yarn = 160000.0f;
inline constexpr float k_yarn_factor = 16.0f;
inline constexpr float k_yarn_beta_fast = 32.0f;
inline constexpr float k_yarn_beta_slow = 1.0f;
inline constexpr float k_yarn_mscale = 1.0f;

inline constexpr int k_engram_max_ngram = 4;
inline constexpr int k_engram_heads_per_ngram = 8;
inline constexpr int k_engram_total_heads = 24;
inline constexpr int k_engram_head_dim = 256;
inline constexpr int k_engram_embed_dim = 6144;
inline constexpr int k_engram_vocab_base = 16000000;
inline constexpr std::array<int, 2> k_default_engram_layers = {1, 14};
inline constexpr std::array<int, 4> k_default_kv_sources = {2, 8, 14, 20};
inline constexpr std::array<int, 3> k_default_tap_layers = {37, 38, 39};

inline constexpr int k_vit_hidden = 1024;
inline constexpr int k_vit_layers = 32;
inline constexpr int k_vit_heads = 16;
inline constexpr int k_vit_head_dim = 64;
inline constexpr int k_vit_inter = 2816;
inline constexpr int k_vit_patch_size = 14;
inline constexpr int k_vit_merge_size = 3;

inline constexpr image::GridSpec k_vision_grid{
    .tile_px = k_vit_patch_size * k_vit_merge_size,
    .row_extra_tokens = 1,
    .image_extra_tokens = 2,
    .min_pixels = 295936,
    .max_tokens = 1024,
};

constexpr ModelConfig default_config() noexcept {
    return ModelConfig{
        .hidden = k_hidden_dim,
        .num_layers = k_num_layers,
        .num_visits = k_num_layers,
        .full_visits = k_num_layers,
        .sliding_visits = 0,
        .q_heads = k_q_heads,
        .kv_heads = 1,
        .head_dim = k_head_dim,
        .sliding_window = k_window_tokens,
        .inter_size = k_moe_inter_dim,
        .experts = k_experts,
        .top_k = k_top_k,
        .vocab_size = k_vocab_size,
        .vocab_padded = k_vocab_size,
        .rotary_dim = k_rope_dim,
        .shared_inter_size = k_shared_inter_dim,
        .hc_count = k_hc_count,
        .hc_lowrank = 0,
        .full_attn_interval = 0,
        .gdn_k_heads = 0,
        .gdn_v_heads = 0,
        .gdn_head_dim = 0,
        .gdn_conv_k = 0,
        .indexer_q_heads = k_indexer_heads,
        .indexer_kv_heads = 1,
        .indexer_head_dim = k_indexer_head_dim,
        .indexer_budget = k_indexer_topk,
        .indexer_compress_ratio = 2,
        .ple_layer_idx = 1,
        .ple_embed_dim = k_engram_embed_dim,
        .ple_ngram_size = k_engram_max_ngram,
        .ple_heads_per_ngram = k_engram_heads_per_ngram,
        .ple_conv_k = 0,
        .ple_eos_token_id = 1,
        .ple_image_token_id = k_image_token_id,
        .ple_vocab_base = k_engram_vocab_base,
        .ple_vocab_divisor = 0,
        .q_lora_rank = k_q_lora_rank,
        .o_lora_rank = k_o_lora_rank,
        .o_groups = k_o_groups,
        .num_nextn_predict_layers = k_mtp_layers,
        .candidate_topk_blocks = k_candidate_topk_blocks,
        .candidate_block_size = k_candidate_block_size,
        .hc_sinkhorn_iters = k_hc_sinkhorn_iters,
        .kv_bytes_per_token_fp8 = k_kv_bytes_fp8,
        .kv_bytes_per_token_fp16 = k_kv_bytes_fp16,
        .routed_scaling_factor = k_routed_scaling_factor,
        .swiglu_limit = k_swiglu_limit,
        .hc_eps = k_hc_eps,
        .yarn_rope_theta = k_rope_theta_yarn,
        .yarn_factor = k_yarn_factor,
        .yarn_beta_fast = k_yarn_beta_fast,
        .yarn_beta_slow = k_yarn_beta_slow,
        .yarn_mscale = k_yarn_mscale,
        .orig_max_pos = k_orig_max_pos,
        .rope_theta = k_rope_theta_local,
        .rms_norm_eps = k_rms_norm_eps,
        .rope_kind = RopeKind::interleaved,
        .router_score = RouterScore::softplus_sqrt,
        .has_vision = true,
        .has_mtp = true,
    };
}

}  // namespace seppia::models::deepseek
