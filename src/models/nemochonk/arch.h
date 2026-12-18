#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "seppia/engine.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::nemochonk {

inline constexpr std::string_view k_nano_pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr std::string_view k_flash_pattern =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";

inline constexpr int k_hidden = 3072;
inline constexpr int k_num_blocks = 40;
inline constexpr int k_num_gdp = 32;
inline constexpr int k_num_dsa = 8;
inline constexpr int k_num_moe = 28;
inline constexpr int k_hc_count = 3;
inline constexpr int k_q_heads = 16;
inline constexpr int k_kv_heads = 1;
inline constexpr int k_head_dim = 256;
inline constexpr int k_dense_inter = 12288;
inline constexpr int k_moe_inter = 4096;
inline constexpr int k_moe_latent = 768;
inline constexpr int k_experts = 512;
inline constexpr int k_top_k = 10;
inline constexpr int k_shared_experts = 1;
inline constexpr float k_routed_scale = 3.16f;
inline constexpr float k_act_clamp = 16.0f;
inline constexpr float k_rms_norm_eps = 1e-5f;
inline constexpr float k_indexer_norm_eps = 1e-6f;
inline constexpr float k_wide_max_forget = 0.1f;

inline constexpr int k_gdp_heads = 24;
inline constexpr int k_gdp_qk_dim = 128;
inline constexpr int k_gdp_v_dim = 64;
inline constexpr int k_gdp_householder = 3;
inline constexpr int k_gdp_conv_k = 4;

inline constexpr int k_idx_heads = 4;
inline constexpr int k_idx_dim = 128;
inline constexpr int k_idx_topk = 2048;
inline constexpr int k_idx_compress = 1;

inline constexpr int k_vocab_size = 262144;
inline constexpr int k_max_ctx_tokens = 1048576;
inline constexpr int k_max_decode_m = 8;
inline constexpr int k_mtp_default_depth = 3;

inline constexpr int k_vision_layers = 30;
inline constexpr int k_vision_hidden = 2048;
inline constexpr int k_vision_heads = 16;
inline constexpr int k_vision_head_dim = 128;
inline constexpr int k_vision_ffn = 6144;
inline constexpr int k_vision_patch_size = 14;
inline constexpr int k_vision_spatial_merge = 2;
inline constexpr int k_vision_max_image_size = 1540;
inline constexpr float k_vision_rope_theta = 10000.0f;
inline constexpr float k_vision_norm_eps = 1e-5f;
inline constexpr int k_img_token_id = 10;
inline constexpr int k_img_break_token_id = 12;
inline constexpr int k_img_end_token_id = 13;

inline constexpr float k_clip_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float k_clip_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

enum class MixerKind : uint8_t {
    gdp = 0,
    dsa = 1,
};

enum class FfnKind : uint8_t {
    none = 0,
    dense = 1,
    moe = 2,
};

enum class MtpNormStrategy : uint8_t {
    megatron = 0,
    eagle = 1,
};

struct BlockSpec {
    MixerKind mixer = MixerKind::gdp;
    FfnKind ffn = FfnKind::none;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    int gdp_index = -1;
    int dsa_index = -1;
    int moe_index = -1;
};

struct Schedule {
    std::string pattern;
    std::vector<BlockSpec> blocks;
    std::vector<int> sublayer_to_block;
    int num_gdp = 0;
    int num_dsa = 0;
    int num_moe = 0;
    int num_dense_ffn = 0;

    int num_blocks() const noexcept { return static_cast<int>(blocks.size()); }
    int num_sublayers() const noexcept { return static_cast<int>(sublayer_to_block.size()); }
};

struct VisionConfig {
    int num_layers = k_vision_layers;
    int hidden = k_vision_hidden;
    int heads = k_vision_heads;
    int head_dim = k_vision_head_dim;
    int ffn_hidden = k_vision_ffn;
    int patch_size = k_vision_patch_size;
    int spatial_merge = k_vision_spatial_merge;
    int max_image_size = k_vision_max_image_size;
    float rope_theta = k_vision_rope_theta;
    float norm_eps = k_vision_norm_eps;
    int image_token_id = k_img_token_id;
    int image_break_id = k_img_break_token_id;
    int image_end_id = k_img_end_token_id;
    bool gelu_tanh = true;
};

struct MtpConfig {
    bool enabled = false;
    int n_layers = 1;
    int depth = k_mtp_default_depth;
    bool is_moe = true;
    bool shortcut_moe = true;
    MtpNormStrategy norm_strategy = MtpNormStrategy::megatron;
    bool index_share_for_mtp_iteration = false;
    bool fp8_kv_cache = true;
    int dsa_heads = 0;
    int dsa_head_dim = k_idx_dim;
    int dsa_topk = k_idx_topk;
    float dsa_norm_eps = k_indexer_norm_eps;
};

struct ArchConfig {
    ModelConfig base{};
    Schedule schedule{};
    int dense_inter_size = k_dense_inter;
    int moe_inter_size = k_moe_inter;
    int moe_latent_dim = k_moe_latent;
    int num_shared_experts = k_shared_experts;
    int num_householder = k_gdp_householder;
    int gdp_v_head_dim = k_gdp_v_dim;
    float gdp_decay_min = 0.0f;
    float act_clamp = k_act_clamp;
    float wide_max_forget = k_wide_max_forget;
    float indexer_norm_eps = k_indexer_norm_eps;
    float softmax_tanh_gating = 0.0f;
    bool expert_weights_norm = true;
    bool shortcut_moe_pos1 = true;
    bool fp8_kv_cache = true;
    bool has_vision = false;
    VisionConfig vision{};
    MtpConfig mtp{};
};

inline std::size_t checked_mul_bytes(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string("nemochonk: size overflow in ") + what);
    }
    return a * b;
}

inline Schedule parse_hybrid_pattern(std::string_view pattern) {
    if (pattern.empty()) {
        throw std::invalid_argument("nemochonk: empty hybrid_layer_pattern");
    }
    Schedule sched{};
    sched.pattern.assign(pattern.data(), pattern.size());
    sched.sublayer_to_block.resize(pattern.size(), -1);

    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            BlockSpec blk{};
            blk.mixer = (ch == 'M') ? MixerKind::gdp : MixerKind::dsa;
            blk.mixer_sublayer = static_cast<int>(i);
            if (blk.mixer == MixerKind::gdp) {
                blk.gdp_index = sched.num_gdp++;
            } else {
                blk.dsa_index = sched.num_dsa++;
            }
            const int bid = static_cast<int>(sched.blocks.size());
            sched.blocks.push_back(blk);
            sched.sublayer_to_block[i] = bid;
        } else if (ch == '-' || ch == 'E') {
            if (sched.blocks.empty()) {
                throw std::invalid_argument(
                    "nemochonk: hybrid_layer_pattern cannot start with FFN token");
            }
            BlockSpec& cur = sched.blocks.back();
            if (cur.ffn != FfnKind::none) {
                throw std::invalid_argument(
                    "nemochonk: consecutive FFN tokens in hybrid_layer_pattern");
            }
            cur.ffn = (ch == '-') ? FfnKind::dense : FfnKind::moe;
            cur.ffn_sublayer = static_cast<int>(i);
            if (cur.ffn == FfnKind::moe) {
                cur.moe_index = sched.num_moe++;
            } else {
                ++sched.num_dense_ffn;
            }
            sched.sublayer_to_block[i] = static_cast<int>(sched.blocks.size()) - 1;
        } else {
            throw std::invalid_argument(
                std::string("nemochonk: invalid character '") + ch +
                "' in hybrid_layer_pattern");
        }
    }

    if (sched.blocks.empty()) {
        throw std::invalid_argument("nemochonk: hybrid_layer_pattern has zero blocks");
    }
    if (sched.num_dsa > kv::k_max_full_visits) {
        throw std::invalid_argument("nemochonk: DSA block count exceeds k_max_full_visits");
    }
    return sched;
}

inline Schedule schedule_from_gguf_arrays(int block_count,
                                          const std::vector<uint64_t>& kv_heads_arr,
                                          const std::vector<uint64_t>& ffn_arr,
                                          const std::vector<uint64_t>& exp_ffn_arr) {
    if (block_count <= 0) {
        throw std::invalid_argument("nemochonk: block_count must be > 0");
    }
    const auto n = static_cast<std::size_t>(block_count);
    std::string pattern;
    pattern.reserve(n * 2);
    for (std::size_t b = 0; b < n; ++b) {
        const uint64_t kv_h = b < kv_heads_arr.size() ? kv_heads_arr[b] : 0u;
        const uint64_t d_ffn = b < ffn_arr.size() ? ffn_arr[b] : 0u;
        const uint64_t e_ffn = b < exp_ffn_arr.size() ? exp_ffn_arr[b] : 0u;
        if (d_ffn > 0 && e_ffn > 0) {
            throw std::invalid_argument(
                "nemochonk: GGUF block has both dense and MoE feed_forward_length");
        }
        pattern.push_back(kv_h > 0 ? '*' : 'M');
        if (e_ffn > 0) {
            pattern.push_back('E');
        } else if (d_ffn > 0) {
            pattern.push_back('-');
        }
    }
    return parse_hybrid_pattern(pattern);
}

constexpr std::optional<kv::Format> resolve_kv_format(kv::Format requested) noexcept {
    switch (requested) {
        case kv::Format::bf16:
        case kv::Format::fp8:
        case kv::Format::int8:
        case kv::Format::seal4:
        case kv::Format::seal42:
        case kv::Format::seal3:
        case kv::Format::seal2:
            return requested;
        case kv::Format::k8v4:
        case kv::Format::int4:
        case kv::Format::fp4:
        case kv::Format::tq4:
        case kv::Format::tq3:
            return std::nullopt;
    }
    return std::nullopt;
}

constexpr bool is_supported_kv_format(kv::Format fmt) noexcept {
    return resolve_kv_format(fmt).has_value();
}

inline kv::Format require_kv_format(kv::Format requested) {
    if (const auto ok = resolve_kv_format(requested); ok.has_value()) return *ok;
    throw std::invalid_argument(
        "nemochonk: unsupported KV format '" + std::string(kv::name_of(requested)) +
        "' (supported: " + std::string(k_supported_kv_formats) + ")");
}

constexpr ModelConfig default_nano_model_config() noexcept {
    return ModelConfig{
        .hidden = k_hidden,
        .num_layers = k_num_blocks,
        .num_visits = k_num_blocks,
        .full_visits = k_num_dsa,
        .sliding_visits = 0,
        .q_heads = k_q_heads,
        .kv_heads = k_kv_heads,
        .head_dim = k_head_dim,
        .inter_size = k_moe_inter,
        .experts = k_experts,
        .top_k = k_top_k,
        .vocab_size = k_vocab_size,
        .vocab_padded = k_vocab_size,
        .rotary_dim = 0,
        .shared_inter_size = k_moe_inter,
        .hc_count = k_hc_count,
        .gdn_k_heads = k_gdp_heads,
        .gdn_v_heads = k_gdp_heads,
        .gdn_head_dim = k_gdp_qk_dim,
        .gdn_conv_k = k_gdp_conv_k,
        .indexer_q_heads = k_idx_heads,
        .indexer_kv_heads = 1,
        .indexer_head_dim = k_idx_dim,
        .indexer_budget = k_idx_topk,
        .indexer_compress_ratio = k_idx_compress,
        .routed_scaling_factor = k_routed_scale,
        .rope_theta = 10000.0f,
        .rms_norm_eps = k_rms_norm_eps,
        .rope_kind = RopeKind::none,
        .router_score = RouterScore::normalized_sigmoid_score_bias,
        .has_vision = true,
        .has_mtp = true,
    };
}

constexpr int gdp_channels(int heads, int qk_dim = k_gdp_qk_dim, int v_dim = k_gdp_v_dim,
                           int r = k_gdp_householder) noexcept {
    return heads * (qk_dim + r * (qk_dim + v_dim));
}

constexpr std::size_t gdp_conv_layer_elems(int heads, int qk_dim = k_gdp_qk_dim,
                                           int v_dim = k_gdp_v_dim, int conv_k = k_gdp_conv_k,
                                           int r = k_gdp_householder) noexcept {
    if (heads <= 0 || conv_k <= 1) return 0;
    return static_cast<std::size_t>(conv_k - 1) *
           static_cast<std::size_t>(gdp_channels(heads, qk_dim, v_dim, r));
}

constexpr std::size_t gdp_rec_layer_elems(int heads, int qk_dim = k_gdp_qk_dim,
                                          int v_dim = k_gdp_v_dim) noexcept {
    if (heads <= 0 || qk_dim <= 0 || v_dim <= 0) return 0;
    return static_cast<std::size_t>(heads) * static_cast<std::size_t>(v_dim) *
           static_cast<std::size_t>(qk_dim);
}

constexpr std::size_t gdp_state_bytes(int num_gdp_layers, int heads, int qk_dim = k_gdp_qk_dim,
                                      int v_dim = k_gdp_v_dim, int conv_k = k_gdp_conv_k,
                                      int r = k_gdp_householder) noexcept {
    if (num_gdp_layers <= 0) return 0;
    return static_cast<std::size_t>(num_gdp_layers) *
           (gdp_conv_layer_elems(heads, qk_dim, v_dim, conv_k, r) +
            gdp_rec_layer_elems(heads, qk_dim, v_dim)) *
           sizeof(float);
}

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;

    constexpr std::size_t sum() const noexcept { return k + v + aux + pool; }
};

constexpr KvLayerBytes single_layer_kv_bytes(kv::Format fmt, int tokens,
                                             const ModelConfig& cfg) noexcept {
    if (!is_supported_kv_format(fmt) || tokens <= 0) return {};
    const int kvh = cfg.kv_heads > 0 ? cfg.kv_heads : k_kv_heads;
    const int hd = cfg.head_dim > 0 ? cfg.head_dim : k_head_dim;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_dim;
    const int ratio = cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    return {kernels::attn::gqa_k_bytes(fmt, tokens, kvh, hd),
            kernels::attn::gqa_v_bytes(fmt, tokens, kvh, hd),
            kernels::attn::gqa_aux_bytes(fmt, tokens, kvh, hd),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

constexpr int adaptive_mtp_depth(int base_depth, int64_t ctx_tokens,
                                 bool max_tokens_explicit) noexcept {
    if (base_depth <= 0) return 0;
    if (max_tokens_explicit) return base_depth;
    if (ctx_tokens >= 262144) return 0;
    if (ctx_tokens >= 131072) return base_depth < 2 ? base_depth : 2;
    return base_depth;
}

constexpr image::GridSpec vision_grid_spec(const VisionConfig& vc = {}) noexcept {
    const int tile_px = vc.patch_size * vc.spatial_merge;
    const int max_side = vc.max_image_size;
    const int max_grid = tile_px > 0 ? (max_side / tile_px) : 0;
    const int max_toks = max_grid * (max_grid + 1);
    return image::GridSpec{
        .tile_px = tile_px,
        .row_extra_tokens = 1,
        .image_extra_tokens = 0,
        .min_pixels = 0,
        .max_tokens = max_toks > 0 ? max_toks : 3080,
        .max_side_px = max_side,
        .resize_policy = image::ResizePolicy::max_side_deferred_f32,
        .alpha_bg = image::AlphaBg::white,
    };
}

inline void validate_arch_config(const ArchConfig& arch) {
    const ModelConfig& cfg = arch.base;
    if (cfg.hidden <= 0 || (cfg.hidden % 4) != 0) {
        throw std::invalid_argument("nemochonk: hidden dim must be positive and divisible by 4");
    }
    if (arch.schedule.blocks.empty()) {
        throw std::invalid_argument("nemochonk: schedule has zero blocks");
    }
    if (cfg.num_layers != arch.schedule.num_blocks()) {
        throw std::invalid_argument("nemochonk: num_layers must equal schedule block count");
    }
    if (arch.schedule.num_dsa > kv::k_max_full_visits) {
        throw std::invalid_argument("nemochonk: DSA layer count exceeds k_max_full_visits");
    }
    if (cfg.hc_count != k_hc_count) {
        throw std::invalid_argument("nemochonk: num_residuals must be 3");
    }
    if (arch.num_householder != k_gdp_householder) {
        throw std::invalid_argument("nemochonk: num_householder must be 3");
    }
    if (cfg.gdn_conv_k != k_gdp_conv_k) {
        throw std::invalid_argument("nemochonk: conv_kernel_size must be 4");
    }
    if (cfg.gdn_head_dim != k_gdp_qk_dim) {
        throw std::invalid_argument("nemochonk: qk_head_dim must be 128");
    }
    if (arch.gdp_v_head_dim != k_gdp_v_dim) {
        throw std::invalid_argument("nemochonk: v_head_dim must be 64");
    }
    if (cfg.gdn_k_heads <= 0 || cfg.gdn_k_heads > 256 || cfg.gdn_k_heads != cfg.gdn_v_heads) {
        throw std::invalid_argument(
            "nemochonk: n_qk_heads must equal n_v_heads and be in [1, 256]");
    }
    if (!std::isfinite(arch.act_clamp) || arch.act_clamp != k_act_clamp) {
        throw std::invalid_argument("nemochonk: squared_relu_tanh_clamp_scale must be 16.0");
    }
    if (!arch.expert_weights_norm) {
        throw std::invalid_argument("nemochonk: expert_weights_norm must be true");
    }
    if (arch.schedule.num_moe > 0 && arch.num_shared_experts != 1) {
        throw std::invalid_argument("nemochonk: n_expert_shared must be 1");
    }
    if (!std::isfinite(arch.gdp_decay_min) || arch.gdp_decay_min > 0.0f) {
        throw std::invalid_argument("nemochonk: gdp decay_min must be finite and <= 0");
    }
    if (arch.schedule.num_dsa > 0) {
        if (cfg.kv_heads != 1) {
            throw std::invalid_argument("nemochonk: DSA blocks require n_kv_heads == 1");
        }
        if (cfg.q_heads <= 0 || cfg.head_dim != k_head_dim) {
            throw std::invalid_argument("nemochonk: DSA blocks require head_dim == 256");
        }
        if (cfg.indexer_q_heads <= 0 || cfg.indexer_head_dim != k_idx_dim ||
            cfg.indexer_budget <= 0 || cfg.indexer_budget > kernels::attn::k_qsa_max_top_blocks) {
            throw std::invalid_argument("nemochonk: invalid DSA indexer geometry");
        }
    }
    if (cfg.router_score != RouterScore::normalized_sigmoid_score_bias &&
        cfg.router_score != RouterScore::normalized_sigmoid_logit_bias) {
        throw std::invalid_argument("nemochonk: invalid router_score");
    }
    if (!std::isfinite(arch.softmax_tanh_gating) || arch.softmax_tanh_gating < 0.0f) {
        throw std::invalid_argument("nemochonk: softmax_tanh_gating must be finite and >= 0");
    }
    if (arch.mtp.enabled) {
        if (arch.mtp.n_layers != 1) {
            throw std::invalid_argument("nemochonk: mtp.n_layers must be 1");
        }
        if (arch.mtp.index_share_for_mtp_iteration) {
            throw std::invalid_argument(
                "nemochonk: mtp.index_share_for_mtp_iteration=true is unsupported");
        }
        if (arch.mtp.depth < 1 || arch.mtp.depth > k_max_decode_m) {
            throw std::invalid_argument("nemochonk: invalid mtp.depth");
        }
    }
    if (arch.has_vision) {
        if (arch.vision.patch_size <= 0 || arch.vision.spatial_merge <= 0 ||
            arch.vision.max_image_size <= 0 || arch.vision.hidden <= 0 ||
            arch.vision.heads <= 0 || arch.vision.head_dim <= 0) {
            throw std::invalid_argument("nemochonk: invalid Pixtral vision config");
        }
    }
    (void)checked_mul_bytes(static_cast<std::size_t>(std::max(1, cfg.vocab_size)),
                            static_cast<std::size_t>(cfg.hidden), "vocab*hidden");
    (void)checked_mul_bytes(static_cast<std::size_t>(arch.schedule.num_gdp),
                            gdp_rec_layer_elems(cfg.gdn_k_heads, cfg.gdn_head_dim,
                                                arch.gdp_v_head_dim) *
                                sizeof(float),
                            "gdp_state");
}

}  // namespace seppia::models::nemochonk
