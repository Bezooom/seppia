#pragma once

#include "core/bump.h"
#include "core/gguf.h"
#include "core/math.h"
#include "seppia/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::model {

inline constexpr std::size_t k_align_bytes = 256;

constexpr std::optional<weights::DenseFormat> storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::DenseFormat::bf16;
        case weights::Storage::q4_0: return weights::DenseFormat::q4_0;
        case weights::Storage::q4_1: return weights::DenseFormat::q4_1;
        case weights::Storage::q5_0: return weights::DenseFormat::q5_0;
        case weights::Storage::q5_1: return weights::DenseFormat::q5_1;
        case weights::Storage::q8_0: return weights::DenseFormat::q8_0;
        case weights::Storage::q2_0: return weights::DenseFormat::q2_0;
        case weights::Storage::q2_k: return weights::DenseFormat::q2_k;
        case weights::Storage::q3_k: return weights::DenseFormat::q3_k;
        case weights::Storage::q4_k: return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k: return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k: return weights::DenseFormat::q6_k;
        case weights::Storage::iq1_s: return weights::DenseFormat::iq1_s;
        case weights::Storage::iq1_m: return weights::DenseFormat::iq1_m;
        case weights::Storage::iq2_xxs: return weights::DenseFormat::iq2_xxs;
        case weights::Storage::iq2_xs: return weights::DenseFormat::iq2_xs;
        case weights::Storage::iq2_s: return weights::DenseFormat::iq2_s;
        case weights::Storage::iq3_xxs: return weights::DenseFormat::iq3_xxs;
        case weights::Storage::iq3_s: return weights::DenseFormat::iq3_s;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::DenseFormat::mxfp4;
        default: return std::nullopt;
    }
}

constexpr std::optional<weights::ExpertFormat> storage_to_expert(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16: return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0: return weights::ExpertFormat::q4_0;
        case weights::Storage::q4_1: return weights::ExpertFormat::q4_1;
        case weights::Storage::q5_0: return weights::ExpertFormat::q5_0;
        case weights::Storage::q5_1: return weights::ExpertFormat::q5_1;
        case weights::Storage::q8_0: return weights::ExpertFormat::q8_0;
        case weights::Storage::q2_0: return weights::ExpertFormat::q2_0;
        case weights::Storage::q2_k: return weights::ExpertFormat::q2_k;
        case weights::Storage::q3_k: return weights::ExpertFormat::q3_k;
        case weights::Storage::q4_k: return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k: return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k: return weights::ExpertFormat::q6_k;
        case weights::Storage::iq1_s: return weights::ExpertFormat::iq1_s;
        case weights::Storage::iq1_m: return weights::ExpertFormat::iq1_m;
        case weights::Storage::iq2_xxs: return weights::ExpertFormat::iq2_xxs;
        case weights::Storage::iq2_xs: return weights::ExpertFormat::iq2_xs;
        case weights::Storage::iq2_s: return weights::ExpertFormat::iq2_s;
        case weights::Storage::iq3_xxs: return weights::ExpertFormat::iq3_xxs;
        case weights::Storage::iq3_s: return weights::ExpertFormat::iq3_s;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::mxfp4: return weights::ExpertFormat::mxfp4;
        default: return std::nullopt;
    }
}

inline std::vector<uint64_t> gguf_u64_array(const gguf::File& file, std::string_view key) {
    std::vector<uint64_t> out;
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return out;
    if (const auto* v_u64 = std::get_if<std::vector<uint64_t>>(&arr->data)) {
        out = *v_u64;
    } else if (const auto* v_i64 = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v_i64->size());
        for (int64_t x : *v_i64) out.push_back(static_cast<uint64_t>(x));
    } else if (const auto* v_u32 = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.assign(v_u32->begin(), v_u32->end());
    } else if (const auto* v_i32 = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v_i32->size());
        for (int32_t x : *v_i32) out.push_back(static_cast<uint64_t>(x));
    }
    return out;
}

inline std::size_t bump_offset(Bump& b, std::size_t bytes,
                               std::size_t align_bytes = k_align_bytes) {
    const std::size_t off = math::align_up(b.offset, align_bytes);
    b.offset = off;
    (void)b.alloc<std::byte>(bytes, align_bytes);
    return off;
}

}
