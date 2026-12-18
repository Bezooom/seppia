#pragma once

#include "core/math.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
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

namespace seppia::models::qwen35 {

inline constexpr int k_hidden = 2048;
inline constexpr int k_layers = 40;
inline constexpr int k_full_interval = 4;
inline constexpr int k_full_layers = 10;
inline constexpr int k_gdn_layers = 30;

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

inline constexpr int k_experts = 256;
inline constexpr int k_top_k = 8;
inline constexpr int k_moe_inter = 512;
inline constexpr int k_shared_inter = 512;
inline constexpr int k_max_decode_m = 8;

inline constexpr std::string_view k_supported_kv_formats =
    "bf16, fp8, int8, seal4, seal42, seal3, seal2";

constexpr bool is_full_layer(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

constexpr int full_layer_slot(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer / interval) : layer;
}

constexpr int gdn_layer_slot(int layer, int interval = k_full_interval) noexcept {
    return interval > 0 ? (layer - (layer + 1) / interval) : 0;
}

constexpr int full_layer_count(const ModelConfig& cfg) noexcept {
    const int iv = cfg.full_attn_interval > 0 ? cfg.full_attn_interval : k_full_interval;
    return cfg.num_layers / iv;
}

constexpr int gdn_layer_count(const ModelConfig& cfg) noexcept {
    return cfg.num_layers - full_layer_count(cfg);
}

constexpr std::optional<kv::Format> pick_kv_format(kv::Format requested) noexcept {
    if (kernels::attn::gqa_supports_kv_format(requested)) return requested;
    return std::nullopt;
}

constexpr bool supports_kv_format(kv::Format fmt) noexcept {
    return kernels::attn::gqa_supports_kv_format(fmt);
}

inline kv::Format require_kv_format(kv::Format requested) {
    if (const auto ok = pick_kv_format(requested); ok.has_value()) return *ok;
    throw std::invalid_argument(
        "qwen35: unsupported KV format '" + std::string(kv::name_of(requested)) +
        "' (supported: " + std::string(k_supported_kv_formats) + ")");
}

struct KvPlaneBytes {
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t aux = 0;

    constexpr std::size_t total() const noexcept { return k + v + aux; }
};

constexpr KvPlaneBytes layer_kv_bytes(kv::Format fmt, int tokens,
                                      const ModelConfig& cfg) noexcept {
    if (!supports_kv_format(fmt) || tokens <= 0) return {};
    return {
        kernels::attn::gqa_k_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_v_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
        kernels::attn::gqa_aux_bytes(fmt, tokens, cfg.kv_heads, cfg.head_dim),
    };
}

constexpr std::size_t total_kv_bytes(kv::Format fmt, int max_ctx_tokens,
                                     const ModelConfig& cfg) noexcept {
    if (!supports_kv_format(fmt) || max_ctx_tokens <= 0) return 0;
    const KvPlaneBytes pb = layer_kv_bytes(fmt, max_ctx_tokens, cfg);
    return static_cast<std::size_t>(full_layer_count(cfg)) * pb.total() +
           kv::fixed_bytes(fmt, cfg);
}

constexpr std::size_t gdn_conv_elems(const ModelConfig& cfg) noexcept {
    const int kh = cfg.gdn_k_heads > 0 ? cfg.gdn_k_heads : k_gdn_k_heads;
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    const int ck = cfg.gdn_conv_k > 0 ? cfg.gdn_conv_k : k_gdn_conv_k;
    return static_cast<std::size_t>(ck - 1) * static_cast<std::size_t>(2 * kh * hd + vh * hd);
}

constexpr std::size_t gdn_rec_elems(const ModelConfig& cfg) noexcept {
    const int vh = cfg.gdn_v_heads > 0 ? cfg.gdn_v_heads : k_gdn_v_heads;
    const int hd = cfg.gdn_head_dim > 0 ? cfg.gdn_head_dim : k_gdn_head_dim;
    return static_cast<std::size_t>(vh) * static_cast<std::size_t>(hd) *
           static_cast<std::size_t>(hd);
}

constexpr std::size_t gdn_state_bytes(const ModelConfig& cfg) noexcept {
    return static_cast<std::size_t>(gdn_layer_count(cfg)) *
           (gdn_conv_elems(cfg) + gdn_rec_elems(cfg)) * sizeof(float);
}

constexpr bool fits_moe_decode_cache(bool cache_active, int live_slots, int fetch_scratch_slots,
                                     int experts, int tokens, int top_k) noexcept {
    if (!cache_active || live_slots >= experts) return true;
    return static_cast<int64_t>(tokens) * top_k <=
           static_cast<int64_t>(live_slots) + fetch_scratch_slots;
}

constexpr bool use_prefill_moe_path(bool is_prefill, int tokens, bool can_s8tc, bool can_nvfp4,
                                    bool cache_active, int live_slots, int fetch_scratch_slots,
                                    int experts, int top_k) noexcept {
    const bool fits = fits_moe_decode_cache(cache_active, live_slots, fetch_scratch_slots, experts,
                                            tokens, top_k);
    return is_prefill || !fits || (tokens > k_max_decode_m && !can_s8tc && !can_nvfp4);
}

inline std::optional<weights::Dense> slice_dense_rows(const weights::Dense& w, int row_off,
                                                      int row_cnt) noexcept {
    if (w.data == nullptr || w.row_map != nullptr || w.strip_map != nullptr || row_off < 0 ||
        row_cnt <= 0 || row_off > w.rows - row_cnt) {
        return std::nullopt;
    }
    weights::Dense out = w;
    out.rows = row_cnt;
    const auto* base = static_cast<const uint8_t*>(w.data);
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        if ((row_off % 16) != 0 || (row_cnt % 16) != 0) return std::nullopt;
        const std::size_t tile_b = kernels::dense::s8tc_tile_bytes(w.format);
        if (tile_b == 0 || (w.cols % 32) != 0) return std::nullopt;
        const std::size_t row_tile_bytes = static_cast<std::size_t>(w.cols / 32) * tile_b;
        out.data = base + static_cast<std::size_t>(row_off / 16) * row_tile_bytes;
        return out;
    }
    if (w.format == weights::DenseFormat::bf16) {
        out.data = base + static_cast<std::size_t>(row_off) * w.cols * sizeof(uint16_t);
        return out;
    }
    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        if (w.zeros != nullptr || w.group_elems != 0) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        if (w.scales != nullptr) {
            out.scales = static_cast<const float*>(w.scales) + row_off;
        }
        return out;
    }
    if (w.format == weights::DenseFormat::mxfp8) {
        if ((w.cols % 32) != 0 || w.scales == nullptr || w.zeros != nullptr) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        out.scales = static_cast<const uint8_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * (w.cols / 32);
        if (w.swizzled_scales != nullptr && (row_off % 128) == 0 && (out.rows % 128) == 0) {
            const std::size_t k_sf_tiles = static_cast<std::size_t>(((w.cols / 32) + 3) / 4);
            out.swizzled_scales = static_cast<const uint8_t*>(w.swizzled_scales) +
                                  static_cast<std::size_t>(row_off / 128) * k_sf_tiles * 512u;
        } else {
            out.swizzled_scales = nullptr;
        }
        return out;
    }
    if (w.format == weights::DenseFormat::q8_0 && w.scales != nullptr) {
        if ((w.cols % 32) != 0) return std::nullopt;
        out.data = base + static_cast<std::size_t>(row_off) * w.cols;
        out.scales = static_cast<const uint16_t*>(w.scales) +
                     static_cast<std::size_t>(row_off) * (w.cols / 32);
        return out;
    }
    return std::nullopt;
}

}  // namespace seppia::models::qwen35
