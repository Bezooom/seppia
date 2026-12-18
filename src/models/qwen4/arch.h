#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seppia::models::qwen4 {

inline constexpr int k_hidden = 2048;
inline constexpr int k_layers = 40;
inline constexpr int k_full_interval = 4;
inline constexpr int k_full_layers = 10;
inline constexpr int k_gdn_layers = 30;
inline constexpr int k_hc_count = 4;
inline constexpr int k_hc_lowrank = 256;
inline constexpr int k_hc_dim = k_hc_count * k_hidden;

inline constexpr int k_q_heads = 16;
inline constexpr int k_kv_heads = 2;
inline constexpr int k_head_dim = 256;
inline constexpr int k_rotary_dim = 64;

inline constexpr int k_gdn_k_heads = 16;
inline constexpr int k_gdn_v_heads = 32;
inline constexpr int k_gdn_head_dim = 128;
inline constexpr int k_gdn_conv_k = 4;
inline constexpr int k_gdn_key_dim = k_gdn_k_heads * k_gdn_head_dim;
inline constexpr int k_gdn_val_dim = k_gdn_v_heads * k_gdn_head_dim;
inline constexpr int k_gdn_qkv_dim = 2 * k_gdn_key_dim + k_gdn_val_dim;

inline constexpr int k_idx_q_heads = 4;
inline constexpr int k_idx_kv_heads = 1;
inline constexpr int k_idx_head_dim = 128;
inline constexpr int k_idx_budget = 2048;
inline constexpr int k_idx_compress = 4;
inline constexpr int k_idx_top_blocks = k_idx_budget / k_idx_compress;

inline constexpr int k_experts = 256;
inline constexpr int k_top_k = 8;
inline constexpr int k_moe_inter = 512;
inline constexpr int k_shared_inter = 512;

inline constexpr int k_ple_layer = 1;
inline constexpr int k_ple_embed_dim = 2048;
inline constexpr int k_ple_ngram_size = 3;
inline constexpr int k_ple_heads_per_ngram = 8;
inline constexpr int k_ple_n_heads = (k_ple_ngram_size - 1) * k_ple_heads_per_ngram;
inline constexpr int k_ple_head_dim = k_ple_embed_dim / k_ple_n_heads;
inline constexpr int k_ple_conv_k = 4;
inline constexpr int k_ple_conv_hist = (k_ple_conv_k - 1) * k_ple_ngram_size;

inline constexpr int k_max_decode_m = 8;
inline constexpr int k_max_ple_ngram = 4;
inline constexpr int k_max_ple_heads = 32;

constexpr bool is_full_attn(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

constexpr int full_attn_index(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer / interval) : layer;
}

constexpr int gdn_index(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer - (layer + 1) / interval) : 0;
}

constexpr int num_full_layers(const ModelConfig& cfg) noexcept {
    const int iv = cfg.full_attn_interval > 0 ? cfg.full_attn_interval : k_full_interval;
    return cfg.num_layers / iv;
}

constexpr int num_gdn_layers(const ModelConfig& cfg) noexcept {
    return cfg.num_layers - num_full_layers(cfg);
}

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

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
        "qwen4: unsupported KV format '" + std::string(kv::name_of(requested)) +
        "' (supported: " + std::string(k_supported_kv_formats) + ")");
}

struct KvLayerBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;
    std::size_t pool = 0;

    constexpr std::size_t sum() const noexcept { return k + v + aux + pool; }
};

constexpr std::size_t qsa_pool_bytes_per_token(const ModelConfig& cfg) noexcept {
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return static_cast<std::size_t>(num_full_layers(cfg)) *
           static_cast<std::size_t>(hd / ratio);
}

constexpr KvLayerBytes single_layer_kv_bytes(kv::Format fmt, int tokens,
                                             const ModelConfig& cfg) noexcept {
    if (!is_supported_kv_format(fmt) || tokens <= 0) return {};
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    return {kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
            static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                static_cast<std::size_t>(idx_hd)};
}

constexpr std::size_t kv_cache_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!is_supported_kv_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvLayerBytes lb = single_layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(num_full_layers(cfg)) * (lb.k + lb.v + lb.aux) +
           kv::fixed_bytes(fmt, cfg);
}

constexpr std::size_t gdn_conv_layer_elems(const ModelConfig& cfg) noexcept {
    const int kh = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int ck = cfg.gdn_conv_k > 0 ? cfg.gdn_conv_k : k_gdn_conv_k;
    const std::size_t qkv_dim = static_cast<std::size_t>(2 * kh * hd + vh * hd);
    return static_cast<std::size_t>(ck - 1) * qkv_dim;
}

constexpr std::size_t gdn_rec_layer_elems(const ModelConfig& cfg) noexcept {
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    return static_cast<std::size_t>(vh) * static_cast<std::size_t>(hd) *
           static_cast<std::size_t>(hd);
}

constexpr std::size_t gdn_state_bytes(const ModelConfig& cfg) noexcept {
    const std::size_t layers = static_cast<std::size_t>(num_gdn_layers(cfg));
    return layers * (gdn_conv_layer_elems(cfg) + gdn_rec_layer_elems(cfg)) * sizeof(float);
}

constexpr std::size_t qsa_index_bytes(int max_ctx_tokens, const ModelConfig& cfg) noexcept {
    const int ratio =
        cfg.indexer_compress_ratio > 0 ? cfg.indexer_compress_ratio : k_idx_compress;
    const int hd = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : k_idx_head_dim;
    const std::size_t max_blocks = static_cast<std::size_t>((max_ctx_tokens + ratio - 1) / ratio);
    const std::size_t tail_bytes = static_cast<std::size_t>(ratio) * static_cast<std::size_t>(hd) *
                                   sizeof(float);
    const std::size_t pool_bytes = max_blocks * static_cast<std::size_t>(hd);
    return static_cast<std::size_t>(num_full_layers(cfg)) * (tail_bytes + pool_bytes);
}

constexpr std::size_t ple_conv_state_elems(const ModelConfig& cfg) noexcept {
    if (cfg.ple_layer_idx < 0) return 0;
    const int ck = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    const int ng = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    const int hc = cfg.hc_count > 0 ? cfg.hc_count : k_hc_count;
    return static_cast<std::size_t>((ck - 1) * ng) * static_cast<std::size_t>(hc * cfg.hidden);
}

constexpr std::size_t ple_conv_state_bytes(const ModelConfig& cfg) noexcept {
    return ple_conv_state_elems(cfg) * sizeof(float);
}

struct Fp8BlockExpertPlanes {
    std::size_t gate_w_bytes = 0;
    std::size_t gate_sc_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t down_sc_bytes = 0;
    std::size_t w13_total_bytes = 0;
    std::size_t w13_scale_total_bytes = 0;
    std::size_t w2_total_bytes = 0;
    std::size_t w2_scale_total_bytes = 0;

    constexpr std::size_t aligned_total_bytes() const noexcept {
        return math::align_up(w13_total_bytes, std::size_t{256}) +
               math::align_up(w13_scale_total_bytes, std::size_t{256}) +
               math::align_up(w2_total_bytes, std::size_t{256}) +
               math::align_up(w2_scale_total_bytes, std::size_t{256});
    }
};

constexpr Fp8BlockExpertPlanes fp8_block_expert_planes(int num_experts, int inter,
                                                       int hidden) noexcept {
    Fp8BlockExpertPlanes p{};
    if (num_experts <= 0 || inter <= 0 || hidden <= 0 || (inter % 128) != 0 ||
        (hidden % 128) != 0) {
        return p;
    }
    const auto e = static_cast<std::size_t>(num_experts);
    const auto i = static_cast<std::size_t>(inter);
    const auto h = static_cast<std::size_t>(hidden);
    p.gate_w_bytes = i * h;
    p.gate_sc_bytes = (i / 128u) * (h / 128u) * sizeof(float);
    p.down_w_bytes = h * i;
    p.down_sc_bytes = (h / 128u) * (i / 128u) * sizeof(float);
    p.w13_total_bytes = e * 2u * p.gate_w_bytes;
    p.w13_scale_total_bytes = e * 2u * p.gate_sc_bytes;
    p.w2_total_bytes = e * p.down_w_bytes;
    p.w2_scale_total_bytes = e * p.down_sc_bytes;
    return p;
}

constexpr bool moe_cache_fits_decode(bool cache_active, int live_slots, int fetch_scratch_slots,
                                     int experts, int tokens, int top_k) noexcept {
    if (!cache_active || live_slots >= experts) return true;
    return static_cast<int64_t>(tokens) * top_k <=
           static_cast<int64_t>(live_slots) + fetch_scratch_slots;
}

constexpr bool should_use_prefill_moe(bool is_prefill, int tokens, bool can_s8tc, bool can_nvfp4,
                                      bool cache_active, int live_slots, int fetch_scratch_slots,
                                      int experts, int top_k) noexcept {
    const bool fits_cache =
        moe_cache_fits_decode(cache_active, live_slots, fetch_scratch_slots, experts, tokens, top_k);
    return is_prefill || !fits_cache || (tokens > k_max_decode_m && !can_s8tc && !can_nvfp4);
}

}  // namespace seppia::models::qwen4
