#pragma once

#include "core/checkpoint.h"
#include "core/convert.h"
#include "core/math.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace seppia::model {

inline constexpr int k_nvfp4_ggml_block_elems = 64;
inline constexpr int k_nvfp4_subblock_elems = 16;

struct Nvfp4ExpertPlanes {
    std::size_t gate_w_bytes = 0;
    std::size_t gate_sc_bytes = 0;
    std::size_t down_w_bytes = 0;
    std::size_t down_sc_bytes = 0;
    std::size_t w13_total_bytes = 0;
    std::size_t w13_scale_total_bytes = 0;
    std::size_t w2_total_bytes = 0;
    std::size_t w2_scale_total_bytes = 0;
    std::size_t factor_total_bytes = 0;

    constexpr std::size_t aligned_total_bytes() const noexcept {
        return math::align_up(w13_total_bytes, std::size_t{256}) +
               math::align_up(w13_scale_total_bytes, std::size_t{256}) +
               math::align_up(w2_total_bytes, std::size_t{256}) +
               math::align_up(w2_scale_total_bytes, std::size_t{256}) +
               2u * math::align_up(factor_total_bytes, std::size_t{256});
    }
};

constexpr Nvfp4ExpertPlanes nvfp4_expert_planes(int num_experts, int inter, int hidden) noexcept {
    Nvfp4ExpertPlanes p{};
    if (num_experts <= 0 || inter <= 0 || hidden <= 0 ||
        (inter % k_nvfp4_subblock_elems) != 0 || (hidden % k_nvfp4_subblock_elems) != 0) {
        return p;
    }
    const auto e = static_cast<std::size_t>(num_experts);
    const auto i = static_cast<std::size_t>(inter);
    const auto h = static_cast<std::size_t>(hidden);
    p.gate_w_bytes = i * (h / 2u);
    p.gate_sc_bytes = i * (h / static_cast<std::size_t>(k_nvfp4_subblock_elems));
    p.down_w_bytes = h * (i / 2u);
    p.down_sc_bytes = h * (i / static_cast<std::size_t>(k_nvfp4_subblock_elems));
    p.w13_total_bytes = e * 2u * p.gate_w_bytes;
    p.w13_scale_total_bytes = e * 2u * p.gate_sc_bytes;
    p.w2_total_bytes = e * p.down_w_bytes;
    p.w2_scale_total_bytes = e * p.down_sc_bytes;
    p.factor_total_bytes = e * sizeof(float);
    return p;
}

bool has_modelopt_nvfp4_experts(const checkpoint::Bundle& bundle, std::string_view experts_prefix);

struct BlockNvfp4Ggml {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(BlockNvfp4Ggml) == 36);

inline constexpr std::array<float, 16> k_e2m1_values = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline constexpr std::array<int8_t, 16> k_mxfp4_values = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline constexpr std::array<int8_t, 16> k_iq4nl_values = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

using seppia::f16_to_f32;
float ue4m3_to_f32(uint8_t bits) noexcept;

void unpack_mxfp8_ggml_row(const void* src, int cols, uint8_t* out_codes, uint8_t* out_scales);

void reorder_nvfp4_row(const void* ggml_blocks, int cols, uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_matrix(const void* ggml_data, int rows, int cols, uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_gate_up_experts(const void* ggml_data, int experts, int inter, int hidden,
                                   uint8_t* out_codes, uint8_t* out_scales);
void reorder_nvfp4_down_experts(const void* ggml_data, int experts, int hidden, int inter,
                                uint8_t* out_codes, uint8_t* out_scales);
float pack_modelopt_nvfp4_gate_up_expert(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                         float gate_scale_2, const uint8_t* up_codes,
                                         const uint8_t* up_scales, float up_scale_2, int inter,
                                         int hidden, uint8_t* out_codes, uint8_t* out_scales);
void pack_modelopt_nvfp4_gate_up_batch(const uint8_t* gate_codes, const uint8_t* gate_scales,
                                       std::span<const float> gate_scale_2,
                                       const uint8_t* up_codes, const uint8_t* up_scales,
                                       std::span<const float> up_scale_2, int count, int inter,
                                       int hidden, uint8_t* out_codes, uint8_t* out_scales,
                                       std::span<float> out_factors);
void resolve_nvfp4_factors(std::span<const float> gguf_scale, int experts, std::span<float> out_factors);

void dequant_row_f32(weights::Storage type, const void* src, int cols, float* out, float global_scale = 1.0f);
void dequant_nvfp4_native_row_f32(const uint8_t* codes, const uint8_t* scales, int cols, float* out,
                                  float global_scale = 1.0f);

}  // namespace seppia::model
