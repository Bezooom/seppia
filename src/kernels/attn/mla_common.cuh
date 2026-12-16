#pragma once

#include "kernels/attn/mla.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::mla::detail {

inline constexpr float k_fp8_amax_floor = 1e-4f;
inline constexpr float k_fp4_amax_floor = 6.0f * (1.0f / 512.0f);
inline constexpr float k_mxfp4_amax_floor = 6.0f * 1.1754943508222875e-38f;

struct YarnCoeff {
    float neg_2_log_theta_over_d = 0.0f;
    float inv_scale = 1.0f;
    float yarn_low = 0.0f;
    float yarn_inv_span = 0.0f;
    float attn_scale = 1.0f;
};

inline YarnCoeff make_yarn_coeff(const RopeSpec& p) noexcept {
    const int rotary_dim = p.rotary_dim > 0 ? p.rotary_dim : 64;
    const int half_dim = rotary_dim / 2;
    const double log_theta = std::log(static_cast<double>(p.theta));
    YarnCoeff out{};
    out.neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * log_theta / static_cast<double>(rotary_dim));
    out.inv_scale = p.scale > 0.0f ? (1.0f / p.scale) : 1.0f;
    out.attn_scale = p.yarn_attn_scale;
    if (p.orig_max_pos > 0 && p.scale > 1.0f) {
        constexpr double k_two_pi = 6.283185307179586476925286766559;
        auto corr_dim = [&](double n_rot) {
            return (static_cast<double>(rotary_dim) *
                    std::log(static_cast<double>(p.orig_max_pos) / (n_rot * k_two_pi))) /
                   (2.0 * log_theta);
        };
        const double lo = std::max(0.0, std::floor(corr_dim(static_cast<double>(p.yarn_beta_fast))));
        const double hi = std::min(static_cast<double>(half_dim - 1),
                                   std::ceil(corr_dim(static_cast<double>(p.yarn_beta_slow))));
        const double span = (hi > lo) ? (hi - lo) : 1e-3;
        out.yarn_low = static_cast<float>(lo);
        out.yarn_inv_span = static_cast<float>(1.0 / span);
    }
    return out;
}

__device__ __forceinline__ float pair_inv_freq(int pair, const YarnCoeff& yc) {
    const float base = expf(static_cast<float>(pair) * yc.neg_2_log_theta_over_d);
    if (yc.yarn_inv_span > 0.0f) {
        const float ramp =
            1.0f - fminf(fmaxf((static_cast<float>(pair) - yc.yarn_low) * yc.yarn_inv_span, 0.0f),
                         1.0f);
        return base * fmaf(ramp, 1.0f - yc.inv_scale, yc.inv_scale);
    }
    return base * yc.inv_scale;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t exp_bits) {
    return __uint_as_float(static_cast<uint32_t>(exp_bits) << 23);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    return __half2float(__nv_cvt_fp8_to_halfraw(raw, __NV_E4M3));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint8_t quant_e2m1_nibble(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return sign | mag;
}

__device__ __forceinline__ float dequant_e2m1_nibble(uint8_t nib) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint32_t u = static_cast<uint32_t>(nib & 0xFu);
    const float m = static_cast<float>((k_mag >> (8u * (u & 7u))) & 0xFFu) * 0.5f;
    return (u & 8u) ? -m : m;
}

__device__ __forceinline__ uint8_t ceil_ue8m0_exp(float raw_scale) {
    const int e = static_cast<int>(ceilf(log2f(fmaxf(raw_scale, 1.17549435e-38f)))) + 127;
    return static_cast<uint8_t>(max(1, min(253, e)));
}

__device__ __forceinline__ std::size_t paged_row_offset(int row, std::size_t row_bytes,
                                                        const int32_t* block_table,
                                                        int page_tokens) {
    if (block_table == nullptr) {
        return static_cast<std::size_t>(row) * row_bytes;
    }
    const int page = row / page_tokens;
    const int off = row - page * page_tokens;
    const int phys = __ldg(block_table + page);
    return (static_cast<std::size_t>(phys) * static_cast<std::size_t>(page_tokens) +
            static_cast<std::size_t>(off)) *
           row_bytes;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(float (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dequant_window_fp8_elem2(const uint8_t* row_ptr, int d2,
                                                         float& v0, float& v1) {
    const int blk = d2 >> 4;
    const float sc = ue8m0_to_f32(__ldg(row_ptr + k_latent_dim + blk));
    const uint16_t raw2 = *reinterpret_cast<const uint16_t*>(row_ptr + d2 * 2);
    v0 = fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 & 0xFFu)) * sc;
    v1 = fp8_e4m3_to_f32(static_cast<uint8_t>(raw2 >> 8)) * sc;
}

__device__ __forceinline__ void dequant_compressed_fp4_elem2(const uint8_t* row_ptr, int d2,
                                                             float& v0, float& v1) {
    const int blk = d2 >> 3;
    const float sc = fp8_e4m3_to_f32(__ldg(row_ptr + (k_latent_dim / 2) + blk));
    const uint8_t packed = __ldg(row_ptr + d2);
    v0 = dequant_e2m1_nibble(packed & 0xFu) * sc;
    v1 = dequant_e2m1_nibble(packed >> 4) * sc;
}

__device__ __forceinline__ void dequant_latent_fp16_elem2(const uint8_t* row_ptr, int d2,
                                                          float& v0, float& v1) {
    const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(row_ptr) + d2);
    const float2 f2 = __half22float2(h2);
    v0 = f2.x;
    v1 = f2.y;
}

}  // namespace seppia::kernels::attn::mla::detail
