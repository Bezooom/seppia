#pragma once

#include "kernels/common/expert_types.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace seppia::weights {

enum class Container : uint8_t {
    safetensors,
    gguf,
};

enum class Storage : uint8_t {
    f32,
    f16,
    bf16,
    fp8_e4m3,
    u8,
    i8,
    i16,
    i32,
    i64,
    q4_0,
    q4_1,
    q5_0,
    q8_0,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    nvfp4_ggml,
};

constexpr bool is_float_storage(Storage s) noexcept {
    return s == Storage::bf16 || s == Storage::f16 || s == Storage::f32;
}

enum class DenseFormat : uint8_t {
    bf16,
    fp8,
    int8,
    int4,
    q4_0,
    q5_0,
    q8_0,
    q2_k,
    q3_k,
    q4_k,
    q5_k,
    q6_k,
    iq4_nl,
    iq4_xs,
    mxfp4,
    exl3,
};

inline constexpr auto k_dense_names = std::to_array<std::pair<std::string_view, DenseFormat>>({
    {"bf16", DenseFormat::bf16},
    {"fp8", DenseFormat::fp8},
    {"int8", DenseFormat::int8},
    {"int4", DenseFormat::int4},
    {"q4_0", DenseFormat::q4_0},
    {"q5_0", DenseFormat::q5_0},
    {"q8_0", DenseFormat::q8_0},
    {"q2_k", DenseFormat::q2_k},
    {"q3_k", DenseFormat::q3_k},
    {"q4_k", DenseFormat::q4_k},
    {"q5_k", DenseFormat::q5_k},
    {"q6_k", DenseFormat::q6_k},
    {"iq4_nl", DenseFormat::iq4_nl},
    {"iq4_xs", DenseFormat::iq4_xs},
    {"mxfp4", DenseFormat::mxfp4},
    {"exl3", DenseFormat::exl3},
});

using kernels::ExpertFormat;

inline constexpr auto k_expert_names = std::to_array<std::pair<std::string_view, ExpertFormat>>({
    {"nvfp4", ExpertFormat::nvfp4},
    {"mxfp8", ExpertFormat::mxfp8},
    {"bf16", ExpertFormat::bf16},
    {"fp8", ExpertFormat::fp8},
    {"fp8_block", ExpertFormat::fp8_block},
    {"int8", ExpertFormat::int8},
    {"q4_0", ExpertFormat::q4_0},
    {"q5_0", ExpertFormat::q5_0},
    {"q8_0", ExpertFormat::q8_0},
    {"q2_k", ExpertFormat::q2_k},
    {"q3_k", ExpertFormat::q3_k},
    {"q4_k", ExpertFormat::q4_k},
    {"q5_k", ExpertFormat::q5_k},
    {"q6_k", ExpertFormat::q6_k},
    {"iq4_nl", ExpertFormat::iq4_nl},
    {"iq4_xs", ExpertFormat::iq4_xs},
    {"mxfp4", ExpertFormat::mxfp4},
    {"exl3", ExpertFormat::exl3},
});

enum class Exl3DenseMode : uint8_t {
    native = 0,
    q8_0 = 1,
};

inline constexpr auto k_exl3_dense_names =
    std::to_array<std::pair<std::string_view, Exl3DenseMode>>({
        {"native", Exl3DenseMode::native},
        {"q8_0", Exl3DenseMode::q8_0},
    });

using kernels::Exl3Codebook;
using kernels::ExpertLayout;
using kernels::GateUpLayout;
using kernels::k_exl3_flag_moe_strips;
using kernels::k_exl3_flag_shared_w13_suh;
using kernels::k_exl3_flag_strips;
using kernels::k_exl3_mcg_mult;

enum class DenseLayout : uint8_t {
    row_major = 0,
    s8tc_16x32 = 1,
};

struct Dense {
    const void* data = nullptr;
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const int32_t* row_map = nullptr;
    int rows = 0;
    int cols = 0;
    int group_elems = 0;
    DenseFormat format = DenseFormat::bf16;
    uint8_t exl3_bits = 0;
    uint8_t exl3_codebook = 0;
    uint8_t exl3_flags = 0;
    DenseLayout layout = DenseLayout::row_major;
    const int32_t* strip_map = nullptr;
    int map_strips = 0;
};

using kernels::Expert;

static_assert(std::is_trivially_copyable_v<Dense>);
static_assert(std::is_trivially_copyable_v<Expert>);

constexpr std::string_view name_of(DenseFormat fmt) noexcept { return lookup_name(k_dense_names, fmt); }
constexpr std::optional<DenseFormat> parse_dense(std::string_view s) noexcept {
    return lookup_value(k_dense_names, s);
}

constexpr std::string_view name_of(ExpertFormat fmt) noexcept { return lookup_name(k_expert_names, fmt); }
constexpr std::optional<ExpertFormat> parse_expert(std::string_view s) noexcept {
    return lookup_value(k_expert_names, s);
}

constexpr std::string_view name_of(Exl3DenseMode mode) noexcept {
    return lookup_name(k_exl3_dense_names, mode);
}
constexpr std::optional<Exl3DenseMode> parse_exl3_dense(std::string_view s) noexcept {
    return lookup_value(k_exl3_dense_names, s);
}

constexpr std::optional<std::size_t> storage_bytes(Storage type, std::size_t row_elems,
                                                   std::size_t rows = 1) noexcept {
    std::size_t qk = 1;
    std::size_t block_bytes = 0;
    switch (type) {
        case Storage::f32:        qk = 1;   block_bytes = 4;   break;
        case Storage::f16:        qk = 1;   block_bytes = 2;   break;
        case Storage::bf16:       qk = 1;   block_bytes = 2;   break;
        case Storage::fp8_e4m3:   qk = 1;   block_bytes = 1;   break;
        case Storage::u8:         qk = 1;   block_bytes = 1;   break;
        case Storage::i8:         qk = 1;   block_bytes = 1;   break;
        case Storage::i16:        qk = 1;   block_bytes = 2;   break;
        case Storage::i32:        qk = 1;   block_bytes = 4;   break;
        case Storage::i64:        qk = 1;   block_bytes = 8;   break;
        case Storage::q4_0:       qk = 32;  block_bytes = 18;  break;
        case Storage::q4_1:       qk = 32;  block_bytes = 20;  break;
        case Storage::q5_0:       qk = 32;  block_bytes = 22;  break;
        case Storage::q8_0:       qk = 32;  block_bytes = 34;  break;
        case Storage::q2_k:       qk = 256; block_bytes = 84;  break;
        case Storage::q3_k:       qk = 256; block_bytes = 110; break;
        case Storage::q4_k:       qk = 256; block_bytes = 144; break;
        case Storage::q5_k:       qk = 256; block_bytes = 176; break;
        case Storage::q6_k:       qk = 256; block_bytes = 210; break;
        case Storage::iq4_nl:     qk = 32;  block_bytes = 18;  break;
        case Storage::iq4_xs:     qk = 256; block_bytes = 136; break;
        case Storage::mxfp4:      qk = 32;  block_bytes = 17;  break;
        case Storage::nvfp4_ggml: qk = 64;  block_bytes = 36;  break;
    }
    if (block_bytes == 0 || (row_elems % qk) != 0) return std::nullopt;
    if (rows == 0) return std::size_t{0};
    const std::size_t blocks_per_row = row_elems / qk;
    if (blocks_per_row > (std::numeric_limits<std::size_t>::max() / block_bytes) / rows) {
        return std::nullopt;
    }
    return blocks_per_row * block_bytes * rows;
}

}  // namespace seppia::weights
