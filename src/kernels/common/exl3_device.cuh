#pragma once

#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::exl3 {

inline constexpr float k_had_scale = 0.08838834764831845f;
inline constexpr uint32_t k_mcg_mult = 0xCBAC1FEDu;

__host__ __device__ constexpr bool is_supported_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4 || bits == 6 || bits == 8;
}

__host__ __device__ constexpr bool is_supported_moe_bits(int bits) noexcept {
    return bits == 2 || bits == 3 || bits == 4;
}

template <int K>
__host__ __device__ constexpr int tile_words() noexcept {
    static_assert(K == 2 || K == 3 || K == 4 || K == 6 || K == 8,
                  "exl3: only K in {2, 3, 4, 6, 8} bitrates are supported");
    return 8 * K;
}

__device__ __forceinline__ uint32_t lop3_mcg(uint32_t x) {
    uint32_t r;
    // (x & 0x8FFF8FFF) ^ 0x3B603B60 — PTX lop3 truth table 0x6A = (A & B) ^ C.
    asm("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(r) : "r"(x));
    return r;
}

__device__ __forceinline__ uint32_t decode_mcg2(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = lop3_mcg(s0 * k_mcg_mult);
    const uint32_t x1 = lop3_mcg(s1 * k_mcg_mult);
    const uint32_t lo = __byte_perm(x0, x1, 0x5410u);
    const uint32_t hi = __byte_perm(x0, x1, 0x7632u);
    const __half2 h = __hadd2(*reinterpret_cast<const __half2*>(&lo),
                              *reinterpret_cast<const __half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_k2_mcg_word(uint32_t comb, uint32_t (&b0)[2],
                                                   uint32_t (&b1)[2]) {
    const uint32_t s0 = (comb >> 14) & 0xFFFFu;
    const uint32_t s1 = (comb >> 12) & 0xFFFFu;
    const uint32_t s2 = (comb >> 10) & 0xFFFFu;
    const uint32_t s3 = (comb >> 8) & 0xFFFFu;
    const uint32_t s4 = (comb >> 6) & 0xFFFFu;
    const uint32_t s5 = (comb >> 4) & 0xFFFFu;
    const uint32_t s6 = (comb >> 2) & 0xFFFFu;
    const uint32_t s7 = comb & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

__device__ __forceinline__ void decode_k3_mcg_words(uint32_t v_lo, uint32_t v_hi,
                                                    uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t s0 = __funnelshift_r(v_lo, v_hi, 21u) & 0xFFFFu;
    const uint32_t s1 = __funnelshift_r(v_lo, v_hi, 18u) & 0xFFFFu;
    const uint32_t s2 = (v_lo >> 15) & 0xFFFFu;
    const uint32_t s3 = (v_lo >> 12) & 0xFFFFu;
    const uint32_t s4 = (v_lo >> 9) & 0xFFFFu;
    const uint32_t s5 = (v_lo >> 6) & 0xFFFFu;
    const uint32_t s6 = (v_lo >> 3) & 0xFFFFu;
    const uint32_t s7 = v_lo & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

__device__ __forceinline__ void decode_k4_mcg_words(uint32_t a, uint32_t b, uint32_t (&b0)[2],
                                                    uint32_t (&b1)[2]) {
    const uint32_t s = __funnelshift_r(b, a, 20u);
    const uint32_t s0 = (s >> 8) & 0xFFFFu;
    const uint32_t s1 = (s >> 4) & 0xFFFFu;
    const uint32_t s2 = s & 0xFFFFu;
    const uint32_t s3 = b >> 16;
    const uint32_t s4 = (b >> 12) & 0xFFFFu;
    const uint32_t s5 = (b >> 8) & 0xFFFFu;
    const uint32_t s6 = (b >> 4) & 0xFFFFu;
    const uint32_t s7 = b & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

__device__ __forceinline__ void decode_k6_mcg_words(uint32_t v_lo, uint32_t v_hi,
                                                    uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t s0 = (v_hi >> 10) & 0xFFFFu;
    const uint32_t s1 = (v_hi >> 4) & 0xFFFFu;
    const uint32_t s2 = __funnelshift_r(v_lo, v_hi, 30u) & 0xFFFFu;
    const uint32_t s3 = __funnelshift_r(v_lo, v_hi, 24u) & 0xFFFFu;
    const uint32_t s4 = __funnelshift_r(v_lo, v_hi, 18u) & 0xFFFFu;
    const uint32_t s5 = (v_lo >> 12) & 0xFFFFu;
    const uint32_t s6 = (v_lo >> 6) & 0xFFFFu;
    const uint32_t s7 = v_lo & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

__device__ __forceinline__ void decode_k8_mcg_words(uint32_t u0, uint32_t u1, uint32_t u2,
                                                    uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t s0 = __funnelshift_r(u1, u0, 24u) & 0xFFFFu;
    const uint32_t s1 = u1 >> 16;
    const uint32_t s2 = (u1 >> 8) & 0xFFFFu;
    const uint32_t s3 = u1 & 0xFFFFu;
    const uint32_t s4 = __funnelshift_r(u2, u1, 24u) & 0xFFFFu;
    const uint32_t s5 = u2 >> 16;
    const uint32_t s6 = (u2 >> 8) & 0xFFFFu;
    const uint32_t s7 = u2 & 0xFFFFu;
    b0[0] = decode_mcg2(s0, s1);
    b0[1] = decode_mcg2(s2, s3);
    b1[0] = decode_mcg2(s4, s5);
    b1[1] = decode_mcg2(s6, s7);
}

// Requires full-warp uniform call (0xFFFFFFFFu active mask) and 8-byte aligned tile for K=8.
template <int K>
__device__ __forceinline__ void ldg_decode_mcg(const uint32_t* tile, int lane, uint32_t (&b0)[2],
                                               uint32_t (&b1)[2]) {
    if constexpr (K == 2) {
        const uint32_t raw =
            (lane < 16) ? l2::ld_stream_u32<l2::Evict::normal>(tile + lane, 0) : 0u;
        const int p = lane >> 1;
        const uint32_t cur = __shfl_sync(0xFFFFFFFFu, raw, p);
        const uint32_t prev = __shfl_sync(0xFFFFFFFFu, raw, (p + 15) & 15);
        const uint32_t comb = (lane & 1) ? cur : __funnelshift_r(cur, prev, 16u);
        decode_k2_mcg_word(comb, b0, b1);
    } else if constexpr (K == 3) {
        const uint32_t raw =
            (lane < 24) ? l2::ld_stream_u32<l2::Evict::normal>(tile + lane, 0) : 0u;
        const int wb = 3 * (lane >> 2);
        const int r = lane & 3;
        const int wp = (wb == 0) ? 23 : (wb - 1);
        const uint32_t w_cur = __shfl_sync(0xFFFFFFFFu, raw, wb + (r < 3 ? r : 2));
        const uint32_t w_prev =
            __shfl_sync(0xFFFFFFFFu, raw, r == 0 ? wp : (wb + (r < 3 ? (r - 1) : 1)));
        uint32_t v_lo = w_cur;
        uint32_t v_hi = w_prev;
        if (r == 0) {
            v_lo = __funnelshift_r(w_cur, w_prev, 8u);
            v_hi = w_prev >> 8;
        } else if (r == 1) {
            v_lo = __funnelshift_r(w_cur, w_prev, 16u);
            v_hi = w_prev >> 16;
        } else if (r == 2) {
            v_lo = __funnelshift_r(w_cur, w_prev, 24u);
            v_hi = w_prev >> 24;
        }
        decode_k3_mcg_words(v_lo, v_hi, b0, b1);
    } else if constexpr (K == 4) {
        const uint32_t b = l2::ld_stream_u32<l2::Evict::normal>(tile + lane, 0);
        const uint32_t a = __shfl_sync(0xFFFFFFFFu, b, (lane + 31) & 31);
        decode_k4_mcg_words(a, b, b0, b1);
    } else if constexpr (K == 6) {
        const uint32_t lo_w = l2::ld_stream_u32<l2::Evict::normal>(tile + lane, 0);
        const uint32_t hi_w =
            (lane < 16) ? l2::ld_stream_u32<l2::Evict::normal>(tile + 32 + lane, 0) : 0u;
        auto shfl48 = [&](int idx) -> uint32_t {
            const uint32_t a = __shfl_sync(0xFFFFFFFFu, lo_w, idx & 31);
            const uint32_t b = __shfl_sync(0xFFFFFFFFu, hi_w, idx & 15);
            return (idx < 32) ? a : b;
        };
        const int wb = 3 * (lane >> 1);
        const int r = lane & 1;
        const int wp = (wb == 0) ? 47 : (wb - 1);
        const uint32_t w0 = shfl48(r == 0 ? (wb + 1) : (wb + 2));
        const uint32_t w1 = shfl48(r == 0 ? wb : (wb + 1));
        const uint32_t w2 = shfl48(wp);
        const uint32_t v_lo = r ? w0 : __funnelshift_r(w0, w1, 16u);
        const uint32_t v_hi = r ? w1 : __funnelshift_r(w1, w2, 16u);
        decode_k6_mcg_words(v_lo, v_hi, b0, b1);
    } else {
        const uint2 v = l2::ld_stream_u2<l2::Evict::normal>(tile + (2 * lane), 0);
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, v.y, (lane + 31) & 31);
        decode_k8_mcg_words(u0, v.x, v.y, b0, b1);
    }
}

template <int K>
__device__ __forceinline__ void smem_decode_mcg(const uint32_t* tile, int lane, uint32_t (&b0)[2],
                                                uint32_t (&b1)[2]) {
    if constexpr (K == 2) {
        const int p = lane >> 1;
        const uint32_t cur = tile[p];
        const uint32_t prev = tile[(p + 15) & 15];
        const uint32_t comb = (lane & 1) ? cur : __funnelshift_r(cur, prev, 16u);
        decode_k2_mcg_word(comb, b0, b1);
    } else if constexpr (K == 3) {
        const int wb = 3 * (lane >> 2);
        const int r = lane & 3;
        const int wp = (wb == 0) ? 23 : (wb - 1);
        const uint32_t w_cur = tile[wb + (r < 3 ? r : 2)];
        const uint32_t w_prev = tile[r == 0 ? wp : (wb + (r < 3 ? (r - 1) : 1))];
        uint32_t v_lo = w_cur;
        uint32_t v_hi = w_prev;
        if (r == 0) {
            v_lo = __funnelshift_r(w_cur, w_prev, 8u);
            v_hi = w_prev >> 8;
        } else if (r == 1) {
            v_lo = __funnelshift_r(w_cur, w_prev, 16u);
            v_hi = w_prev >> 16;
        } else if (r == 2) {
            v_lo = __funnelshift_r(w_cur, w_prev, 24u);
            v_hi = w_prev >> 24;
        }
        decode_k3_mcg_words(v_lo, v_hi, b0, b1);
    } else if constexpr (K == 4) {
        const uint32_t a = tile[(lane + 31) & 31];
        const uint32_t b = tile[lane];
        decode_k4_mcg_words(a, b, b0, b1);
    } else if constexpr (K == 6) {
        const int wb = 3 * (lane >> 1);
        const int r = lane & 1;
        const int wp = (wb == 0) ? 47 : (wb - 1);
        const uint32_t v_lo = r ? tile[wb + 2] : __funnelshift_r(tile[wb + 1], tile[wb], 16u);
        const uint32_t v_hi = r ? tile[wb + 1] : __funnelshift_r(tile[wb], tile[wp], 16u);
        decode_k6_mcg_words(v_lo, v_hi, b0, b1);
    } else {
        const uint32_t u0 = tile[(2 * lane + 63) & 63];
        const uint32_t u1 = tile[2 * lane];
        const uint32_t u2 = tile[2 * lane + 1];
        decode_k8_mcg_words(u0, u1, u2, b0, b1);
    }
}

__device__ __forceinline__ void store_f32x4(float* p, const float (&v)[4]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void finish_had_out(float (&v)[4], int lane, const __half* svh,
                                               const __half* bias, int col) {
    fwht128(v, lane);
    float sv[4];
    load_f16x4(svh + col, sv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * k_had_scale * sv[j];
    }
    if (bias != nullptr) {
        float bv[4];
        load_f16x4(bias + col, bv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += bv[j];
    }
}

}  // namespace seppia::kernels::exl3
