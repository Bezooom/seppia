#pragma once

#include "seppia/model_config.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace seppia::kv {

enum class Format : uint8_t {
    bf16,
    fp8,
    int8,
    k8v4,
    int4,
    fp4,
    tq4,
    tq3,
    seal4,
    seal42,
    seal3,
    seal2,
};

inline constexpr auto k_format_names = seppia_to_array<std::pair<std::string_view, Format>>({
    {"bf16", Format::bf16},
    {"fp8", Format::fp8},
    {"int8", Format::int8},
    {"k8v4", Format::k8v4},
    {"int4", Format::int4},
    {"fp4", Format::fp4},
    {"tq4", Format::tq4},
    {"tq3", Format::tq3},
    {"seal4", Format::seal4},
    {"seal42", Format::seal42},
    {"seal3", Format::seal3},
    {"seal2", Format::seal2},
});

inline constexpr std::size_t k_format_count = k_format_names.size();

static_assert([]() constexpr noexcept {
    for (std::size_t i = 0; i < k_format_count; ++i) {
        if (static_cast<std::size_t>(k_format_names[i].second) != i) return false;
    }
    return true;
}());

inline constexpr int k_max_full_visits = 128;
inline constexpr int k_seal_sink_tokens = 128;
inline constexpr int k_seal_ring_tokens = 256;
inline constexpr int k_seal_eff_tail_tokens = 240;
inline constexpr int k_seal_distance_tokens = 208;
inline constexpr int k_seal_block_tokens = 16;

struct Spec {
    Format format = Format::int8;
    bool is_low_bit = false;
    bool has_rotation = false;
    bool is_hw_fp8_required = false;
    int block_tokens = 1;
    std::size_t k_block_bytes = 0;
    std::size_t v_block_bytes = 0;
    std::size_t aux_block_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<Spec>);

struct MlaSpec {
    Format format = Format::fp8;
    int page_tokens = 64;
    std::size_t latent_pos_bytes = 0;
    std::size_t compressed_pos_bytes = 0;
    std::size_t indexer_pos_bytes = 0;

    constexpr std::size_t pos_bytes() const noexcept {
        return latent_pos_bytes + compressed_pos_bytes + indexer_pos_bytes;
    }
    constexpr std::size_t page_bytes() const noexcept {
        return static_cast<std::size_t>(page_tokens) * pos_bytes();
    }
};
static_assert(std::is_trivially_copyable_v<MlaSpec>);

constexpr MlaSpec mla_spec(Format fmt, const ModelConfig& cfg) noexcept {
    const std::size_t rank =
        cfg.kv_lora_rank > 0 ? static_cast<std::size_t>(cfg.kv_lora_rank) : std::size_t{0};
    const std::size_t rope =
        cfg.qk_rope_head_dim > 0 ? static_cast<std::size_t>(cfg.qk_rope_head_dim) : std::size_t{0};
    const std::size_t idx =
        cfg.indexer_head_dim > 0 ? static_cast<std::size_t>(cfg.indexer_head_dim) : std::size_t{0};
    const int page_tok = cfg.effective_mla_page_tokens();
    if (rank == 0) return MlaSpec{fmt, page_tok, 0, 0, 0};

    const auto ceil_div = [](std::size_t n, std::size_t d) constexpr noexcept {
        return (n + d - 1) / d;
    };
    switch (fmt) {
        case Format::bf16: {
            const std::size_t lat = (rank + rope) * sizeof(uint16_t);
            const std::size_t idx_b = idx * sizeof(uint16_t);
            return MlaSpec{fmt, page_tok, lat, 0, idx_b};
        }
        case Format::fp8: {
            const std::size_t lat = rank + rope + ceil_div(rank, 128);
            const std::size_t comp = ceil_div(rank, 2) + ceil_div(rank, 32);
            const std::size_t idx_b = idx > 0 ? (ceil_div(idx, 2) + ceil_div(idx, 32)) : 0;
            return MlaSpec{fmt, page_tok, lat, comp, idx_b};
        }
        case Format::int8:
        case Format::k8v4: {
            const std::size_t lat = rank + rope + ceil_div(rank, 32);
            const std::size_t idx_b = idx > 0 ? (idx + ceil_div(idx, 32)) : 0;
            return MlaSpec{fmt, page_tok, lat, 0, idx_b};
        }
        case Format::int4:
        case Format::fp4:
        case Format::tq4:
        case Format::seal4:
        case Format::seal42: {
            const std::size_t lat = ceil_div(rank, 2) + rope + ceil_div(rank, 32);
            const std::size_t idx_b = idx > 0 ? (ceil_div(idx, 2) + ceil_div(idx, 32)) : 0;
            return MlaSpec{fmt, page_tok, lat, 0, idx_b};
        }
        case Format::tq3:
        case Format::seal3: {
            const std::size_t lat = ceil_div(rank * 3, 8) + rope + ceil_div(rank, 32);
            const std::size_t idx_b = idx > 0 ? (ceil_div(idx, 2) + ceil_div(idx, 32)) : 0;
            return MlaSpec{fmt, page_tok, lat, 0, idx_b};
        }
        case Format::seal2: {
            const std::size_t lat = ceil_div(rank, 4) + rope + ceil_div(rank, 32);
            const std::size_t idx_b = idx > 0 ? (ceil_div(idx, 2) + ceil_div(idx, 32)) : 0;
            return MlaSpec{fmt, page_tok, lat, 0, idx_b};
        }
    }
    return MlaSpec{fmt, page_tok, 0, 0, 0};
}

constexpr Spec spec(Format fmt, int head_dim = 128) noexcept {
    const std::size_t d = head_dim > 0 ? static_cast<std::size_t>(head_dim) : std::size_t{0};
    const std::size_t h = head_dim >= 128 ? static_cast<std::size_t>(head_dim / 128) : std::size_t{1};
    switch (fmt) {
        case Format::bf16:   return {fmt, false, false, false, 1,  2 * d,           2 * d,           0};
        case Format::fp8:    return {fmt, false, false, false, 1,  d,               d,               0};
        case Format::int8:   return {fmt, true,  true,  false, 16, 16 * d + 32,     16 * d + 32,     0};
        case Format::k8v4:   return {fmt, true,  true,  false, 16, 16 * d + 32,     8 * d,           0};
        case Format::fp4:    return {fmt, true,  true,  false, 16, 9 * d,           9 * d,           0};
        case Format::int4:   return {fmt, true,  true,  false, 16, 8 * d + 32,      8 * d,           0};
        case Format::tq4:    return {fmt, true,  true,  false, 16, 8 * d + 32,      8 * d,           0};
        case Format::tq3:    return {fmt, true,  true,  false, 16, 6 * d + 32,      6 * d,           0};
        case Format::seal4:  return {fmt, true,  true,  false, 16, 8 * d + 32 * h,  8 * d + 32 * h,  144 * h};
        case Format::seal42: return {fmt, true,  true,  false, 16, 8 * d + 32 * h,  4 * d + 32 * h,  144 * h};
        case Format::seal3:  return {fmt, true,  true,  false, 16, 6 * d + 32 * h,  6 * d + 32 * h,  144 * h};
        case Format::seal2:  return {fmt, true,  true,  false, 16, 4 * d + 32 * h,  4 * d + 32 * h,  144 * h};
    }
    return Spec{fmt, false, false, false, 1, 0, 0, 0};
}

static_assert([]() constexpr noexcept {
    for (const auto& [name, fmt] : k_format_names) {
        (void)name;
        const Spec s = spec(fmt);
        if (s.block_tokens <= 0 || s.k_block_bytes % 16 != 0 ||
            s.v_block_bytes % 16 != 0 || s.aux_block_bytes % 16 != 0) {
            return false;
        }
    }
    return true;
}());

constexpr bool is_low_bit(Format fmt) noexcept { return spec(fmt).is_low_bit; }

constexpr bool is_sealed(Format fmt) noexcept {
    return fmt == Format::seal4 || fmt == Format::seal42 ||
           fmt == Format::seal3 || fmt == Format::seal2;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int seal_boundary(int tokens) noexcept {
    if (tokens < k_seal_sink_tokens + k_seal_eff_tail_tokens) {
        return tokens < k_seal_sink_tokens ? (tokens > 0 ? tokens : 0) : k_seal_sink_tokens;
    }
    const int stage = ((tokens + k_seal_block_tokens - 1) / k_seal_block_tokens) * k_seal_block_tokens;
    return stage - k_seal_eff_tail_tokens;
}

constexpr std::size_t seal_sink_visit_bytes(
    const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    return static_cast<std::size_t>(cfg.kv_heads) * k_seal_sink_tokens *
           static_cast<std::size_t>(cfg.head_dim) * sizeof(uint16_t);
}

constexpr std::size_t seal_win_visit_bytes(
    const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    return static_cast<std::size_t>(cfg.kv_heads) * k_seal_ring_tokens *
           static_cast<std::size_t>(cfg.head_dim) * sizeof(uint16_t);
}

constexpr std::size_t fixed_bytes(Format fmt,
                                  const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    if (!is_sealed(fmt)) return 0;
    return static_cast<std::size_t>(cfg.effective_full_visits()) * 2 *
           (seal_sink_visit_bytes(cfg) + seal_win_visit_bytes(cfg));
}

constexpr std::size_t blocks(Format fmt, int tokens) noexcept {
    if (tokens <= 0) return 0;
    const auto bt = static_cast<std::size_t>(spec(fmt).block_tokens);
    return (static_cast<std::size_t>(tokens) + bt - 1) / bt;
}

constexpr std::size_t k_bytes(Format fmt, int tokens,
                              const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(cfg.kv_heads) *
           spec(fmt, cfg.head_dim).k_block_bytes;
}

constexpr std::size_t v_bytes(Format fmt, int tokens,
                              const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(cfg.kv_heads) *
           spec(fmt, cfg.head_dim).v_block_bytes;
}

constexpr std::size_t aux_bytes(Format fmt, int tokens,
                                const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    return blocks(fmt, tokens) * static_cast<std::size_t>(cfg.kv_heads) *
           spec(fmt, cfg.head_dim).aux_block_bytes;
}

constexpr std::size_t mla_visit_bytes(Format fmt, int tokens, const ModelConfig& cfg) noexcept {
    if (tokens <= 0 || !cfg.is_mla()) return 0;
    const MlaSpec ms = mla_spec(fmt, cfg);
    const auto pt = static_cast<std::size_t>(ms.page_tokens);
    const std::size_t pages = (static_cast<std::size_t>(tokens) + pt - 1) / pt;
    return pages * ms.page_bytes();
}

constexpr std::size_t visit_bytes(Format fmt, int tokens,
                                  const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    if (cfg.is_mla()) return mla_visit_bytes(fmt, tokens, cfg);
    return k_bytes(fmt, tokens, cfg) + v_bytes(fmt, tokens, cfg) + aux_bytes(fmt, tokens, cfg);
}

constexpr std::size_t total_bytes(Format fmt, int tokens,
                                  const ModelConfig& cfg = ModelConfig::inkling2_mini()) noexcept {
    if (tokens <= 0) return 0;
    if (cfg.kv_bytes_per_token_fp8 > 0 || cfg.kv_bytes_per_token_fp16 > 0) {
        const int bpt = (fmt == Format::bf16 && cfg.kv_bytes_per_token_fp16 > 0)
                            ? cfg.kv_bytes_per_token_fp16
                            : (cfg.kv_bytes_per_token_fp8 > 0 ? cfg.kv_bytes_per_token_fp8
                                                              : cfg.kv_bytes_per_token_fp16);
        return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(bpt);
    }
    return static_cast<std::size_t>(cfg.effective_full_visits()) * visit_bytes(fmt, tokens, cfg);
}

struct CacheView {
    void* k[k_max_full_visits]{};
    void* v[k_max_full_visits]{};
    void* aux[k_max_full_visits]{};
    void* k_sink[k_max_full_visits]{};
    void* v_sink[k_max_full_visits]{};
    void* k_win[k_max_full_visits]{};
    void* v_win[k_max_full_visits]{};
    int full_visits = 0;
    int capacity_tokens = 0;
    Format format = Format::int8;
};
static_assert(std::is_trivially_copyable_v<CacheView>);

constexpr std::string_view name_of(Format fmt) noexcept { return lookup_name(k_format_names, fmt); }
constexpr std::optional<Format> parse(std::string_view s) noexcept { return lookup_value(k_format_names, s); }

}  // namespace seppia::kv
