#pragma once

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/quant_decode.cuh"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace seppia::kernels::dense {

constexpr bool supports_dp4a_format(weights::DenseFormat fmt) noexcept {
    using F = weights::DenseFormat;
    return fmt == F::q8_0 || fmt == F::q2_k || fmt == F::q3_k || fmt == F::q4_k ||
           fmt == F::q5_k || fmt == F::q6_k || fmt == F::iq4_xs || fmt == F::q4_1 ||
           fmt == F::q5_1 || fmt == F::q2_0 || fmt == F::iq1_s || fmt == F::iq1_m ||
           fmt == F::iq2_xxs || fmt == F::iq2_xs || fmt == F::iq2_s || fmt == F::iq3_xxs ||
           fmt == F::iq3_s;
}

template <weights::DenseFormat Fmt>
inline constexpr bool k_dp4a_needs_sum = weights::dense_spec(Fmt).needs_q8_sum;

namespace detail {

template <l2::Evict E>
__device__ __forceinline__ uint32_t ld_u32_stream(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    if constexpr (l2::k_hinted<E>) {
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(r)
            : "l"(ptr), "l"(pol));
    } else {
        asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint32_t*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_u64_stream(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 r;
    if constexpr (l2::k_hinted<E>) {
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(r.x), "=r"(r.y)
            : "l"(ptr), "l"(pol));
    } else {
        asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
            : "=r"(r.x), "=r"(r.y)
            : "l"(ptr));
    }
    return r;
#else
    (void)pol;
    return __ldg(static_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t lds_u32_u16(const uint8_t* p) {
    const auto* u16p = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(u16p[0]) | (static_cast<uint32_t>(u16p[1]) << 16);
}

__device__ __forceinline__ float load_x_bf16_f32(const __nv_bfloat16* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned short v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return bf16_bits_to_f32(static_cast<uint16_t>(v));
#else
    return __bfloat162float(__ldg(ptr));
#endif
}

__device__ __forceinline__ void decode_k4_sc_m_u32(int j, uint32_t s0, uint32_t s1, uint32_t s2,
                                                   uint32_t& sc, uint32_t& m) {
    if (j < 4) {
        const int sh = 8 * j;
        sc = (s0 >> sh) & 63u;
        m = (s1 >> sh) & 63u;
    } else {
        const int sh = 8 * (j - 4);
        sc = ((s2 >> sh) & 0x0Fu) | ((((s0 >> sh) >> 6) & 3u) << 4);
        m = (((s2 >> sh) >> 4) & 0x0Fu) | ((((s1 >> sh) >> 6) & 3u) << 4);
    }
}

}  // namespace detail

template <bool NeedsSum>
__device__ __forceinline__ void quantize_f32_warp32(float xf, int32_t* dst_qs, float& dst_d,
                                                    float* dst_s, int lane) {
    const float amax = warp_reduce_max(fabsf(xf));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if constexpr (NeedsSum) {
        const float qsum = warp_reduce_sum(static_cast<float>(q));
        if (lane == 0) *dst_s = d * qsum;
    } else {
        (void)dst_s;
    }
    if (lane == 0) dst_d = d;
}

template <bool NeedsSum>
__device__ __forceinline__ void quantize_x32_warp(const __nv_bfloat16* x_ptr, int32_t* dst_qs,
                                                  float& dst_d, float* dst_s, int lane) {
    quantize_f32_warp32<NeedsSum>(detail::load_x_bf16_f32(x_ptr + lane), dst_qs, dst_d, dst_s,
                                  lane);
}

template <l2::Evict Evict>
__device__ __forceinline__ void load_q6k_raw_warp(const uint8_t* w_data, std::size_t global_blk,
                                                  uint64_t wpol, int lane, uint32_t& u0,
                                                  uint32_t& u1, bool& odd) {
    const uint8_t* ptr = w_data + global_blk * sizeof(BlockQ6_K);
    // BlockQ6_K is 210B (2 mod 4); odd blocks step back 2B and stitch via __byte_perm.
    odd = (global_blk & 1u) != 0u;
    const auto* base_u32 = reinterpret_cast<const uint32_t*>(odd ? (ptr - 2) : ptr);
    u0 = detail::ld_u32_stream<Evict>(base_u32 + lane, wpol);
    u1 = 0u;
    if (lane < 20) {
        u1 = detail::ld_u32_stream<Evict>(base_u32 + 32 + lane, wpol);
    } else if (lane == 20) {
        u1 = odd ? detail::ld_u32_stream<Evict>(base_u32 + 52, wpol)
                 : static_cast<uint32_t>(l2::ld_u16_hinted<Evict>(ptr + 208, wpol));
    }
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__device__ __forceinline__ void dot256_dp4a(const weights::Dense& w, int phys_row, int chunk_idx,
                                            int nchunks, const int32_t* __restrict__ q8_qs,
                                            const float2* __restrict__ q8_ds, int nblocks,
                                            uint64_t wpol, int lane, float (&acc)[M]) {
    const int blk_base = chunk_idx << 3;
    using F = weights::DenseFormat;
    const std::size_t global_blk = static_cast<std::size_t>(phys_row) * nchunks + chunk_idx;

    if constexpr (Fmt == F::q8_0) {
        const int sb = lane >> 2;
        const int q = lane & 3;
        int32_t q0 = 0;
        int32_t q1 = 0;
        float d = 0.0f;
        if (w.scales != nullptr) {
            const auto* qs_u2 =
                reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(w.data) + global_blk * 256);
            const auto* ds_u32 =
                reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(w.scales) + global_blk * 8);
            const uint2 qw = detail::ld_u64_stream<Evict>(qs_u2 + lane, wpol);
            const uint32_t d_pair =
                (lane < 4) ? detail::ld_u32_stream<Evict>(ds_u32 + lane, wpol) : 0u;
            const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_pair, sb >> 1);
            d = quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
            q0 = static_cast<int32_t>(qw.x);
            q1 = static_cast<int32_t>(qw.y);
        } else {
            const uint8_t* base =
                static_cast<const uint8_t*>(w.data) + global_blk * (8 * sizeof(BlockQ8_0));
            const auto* base_u2 = reinterpret_cast<const uint2*>(base);
            const uint2 v0 = detail::ld_u64_stream<Evict>(base_u2 + lane, wpol);
            const uint2 v1 = (lane < 2) ? detail::ld_u64_stream<Evict>(base_u2 + 32 + lane, wpol)
                                        : make_uint2(0u, 0u);
            const int w_base = ((sb * 17 + 1) >> 1) + (q << 1);
            const int u = w_base >> 1;
            const uint32_t u0x = __shfl_sync(0xFFFFFFFFu, v0.x, u & 31);
            const uint32_t u0y = __shfl_sync(0xFFFFFFFFu, v0.y, u & 31);
            const uint32_t u1x = __shfl_sync(0xFFFFFFFFu, v0.x, (u + 1) & 31);
            const uint32_t u1y = __shfl_sync(0xFFFFFFFFu, v0.y, (u + 1) & 31);
            const uint32_t t_x = __shfl_sync(0xFFFFFFFFu, v1.x, q & 1);
            const uint32_t t_y = __shfl_sync(0xFFFFFFFFu, v1.y, q & 1);
            const uint32_t w0 = (u >= 32) ? t_x : ((w_base & 1) ? u0y : u0x);
            const uint32_t w1 = (u >= 32) ? t_y : ((w_base & 1) ? u1x : u0y);
            const uint32_t w2 = (w_base & 1) ? u1y : u1x;
            q0 = static_cast<int32_t>((sb & 1) ? w0 : __byte_perm(w0, w1, 0x5432u));
            q1 = static_cast<int32_t>((sb & 1) ? w1 : __byte_perm(w1, w2, 0x5432u));
            const uint32_t d_src = ((lane >= 8 && lane <= 15) || lane >= 24) ? v0.y : v0.x;
            const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_src, (sb * 17) >> 2);
            d = quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
            const int2 xq =
                pdl_load_gpu_relaxed_i32x2(reinterpret_cast<const int2*>(q8_qs + b * 8) + q);
            const int32_t dp = __dp4a(q1, xq.y, __dp4a(q0, xq.x, 0));
            acc[m] = fmaf(d * pdl_load_gpu_relaxed_f32x2(q8_ds + b).x, static_cast<float>(dp), acc[m]);
        }
    } else if constexpr (Fmt == F::q2_k) {
        const auto* ptr_u32 = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockQ2_K));
        const uint32_t raw =
            (lane < 21) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
        const uint32_t dm_w = __shfl_sync(0xFFFFFFFFu, raw, 20);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(dm_w & 0xFFFFu));
        const float dmin = quant_f16_to_f32(static_cast<uint16_t>(dm_w >> 16));
        const int half128 = lane >> 4;
        const int j_pair = (lane >> 3) & 1;
        const int g = lane & 7;
        const int j0 = 2 * j_pair;
        const int j1 = j0 + 1;
        const int sb0 = 4 * half128 + j0;
        const int sb1 = sb0 + 1;
        const uint32_t qs_w = __shfl_sync(0xFFFFFFFFu, raw, 4 + half128 * 8 + g);
        const int32_t q0 = static_cast<int32_t>((qs_w >> (2 * j0)) & 0x03030303u);
        const int32_t q1 = static_cast<int32_t>((qs_w >> (2 * j1)) & 0x03030303u);
        const uint32_t sc_w = __shfl_sync(0xFFFFFFFFu, raw, sb0 >> 1);
        const int is_hi = g >> 2;
        const uint32_t sc0 = (sc_w >> (8 * is_hi)) & 0xFFu;
        const uint32_t sc1 = (sc_w >> (8 * (2 + is_hi))) & 0xFFu;
        const float ds0 = d * static_cast<float>(sc0 & 0x0Fu);
        const float dm0 = dmin * static_cast<float>(sc0 >> 4);
        const float ds1 = d * static_cast<float>(sc1 & 0x0Fu);
        const float dm1 = dmin * static_cast<float>(sc1 >> 4);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b0 = static_cast<std::size_t>(m) * nblocks + blk_base + sb0;
            const std::size_t b1 = static_cast<std::size_t>(m) * nblocks + blk_base + sb1;
            const int32_t x0 = pdl_load_gpu_relaxed_i32(q8_qs + b0 * 8 + g);
            const int32_t x1 = pdl_load_gpu_relaxed_i32(q8_qs + b1 * 8 + g);
            const int32_t dp0 = __dp4a(q0, x0, 0);
            const int32_t su0 = __dp4a(0x01010101, x0, 0);
            const int32_t dp1 = __dp4a(q1, x1, 0);
            const int32_t su1 = __dp4a(0x01010101, x1, 0);
            acc[m] = fmaf(pdl_load_gpu_relaxed_f32x2(q8_ds + b0).x,
                          fmaf(ds0, static_cast<float>(dp0), -dm0 * static_cast<float>(su0)),
                          acc[m]);
            acc[m] = fmaf(pdl_load_gpu_relaxed_f32x2(q8_ds + b1).x,
                          fmaf(ds1, static_cast<float>(dp1), -dm1 * static_cast<float>(su1)),
                          acc[m]);
        }
    } else if constexpr (Fmt == F::q3_k) {
        const uint8_t* ptr =
            static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockQ3_K);
        // BlockQ3_K is 110B (2 mod 4); odd blocks step back 2B and stitch via __byte_perm.
        const bool odd = (reinterpret_cast<std::uintptr_t>(ptr) & 2u) != 0u;
        const auto* base_u32 = reinterpret_cast<const uint32_t*>(odd ? (ptr - 2) : ptr);
        uint32_t raw = 0u;
        if (lane < 27) {
            raw = detail::ld_u32_stream<Evict>(base_u32 + lane, wpol);
        } else if (lane == 27) {
            raw = odd ? detail::ld_u32_stream<Evict>(base_u32 + 27, wpol)
                      : static_cast<uint32_t>(l2::ld_u16_hinted<Evict>(ptr + 108, wpol));
        }
        const uint32_t raw_next = __shfl_down_sync(0xFFFFFFFFu, raw, 1);
        const uint32_t ua = odd ? __byte_perm(raw, raw_next, 0x5432u) : raw;
        const uint32_t u27 = __shfl_sync(0xFFFFFFFFu, raw, 27);
        const float d = quant_f16_to_f32(
            static_cast<uint16_t>(odd ? (u27 >> 16) : (u27 & 0xFFFFu)));
        const int half128 = lane >> 4;
        const int j_pair = (lane >> 3) & 1;
        const int g = lane & 7;
        const int j0 = 2 * j_pair;
        const int j1 = j0 + 1;
        const int sb0 = 4 * half128 + j0;
        const int sb1 = sb0 + 1;
        const uint32_t hm_w = __shfl_sync(0xFFFFFFFFu, ua, g);
        const uint32_t qs_w = __shfl_sync(0xFFFFFFFFu, ua, 8 + half128 * 8 + g);
        const uint32_t ql0 = (qs_w >> (2 * j0)) & 0x03030303u;
        const uint32_t hm0 = (hm_w >> sb0) & 0x01010101u;
        const int32_t q0 = __vsub4(static_cast<int32_t>(ql0 | (hm0 << 2)), 0x04040404);
        const uint32_t ql1 = (qs_w >> (2 * j1)) & 0x03030303u;
        const uint32_t hm1 = (hm_w >> sb1) & 0x01010101u;
        const int32_t q1 = __vsub4(static_cast<int32_t>(ql1 | (hm1 << 2)), 0x04040404);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, ua, 24);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, ua, 25);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, ua, 26);
        const uint32_t s_lo = ((sb0 & 2) ? s1 : s0) >> (half128 ? 4 : 0);
        const uint32_t aux_w =
            (s_lo & 0x0F0F0F0Fu) | (((s2 >> (2 * (sb0 >> 1))) & 0x03030303u) << 4);
        const int is_hi = g >> 2;
        const float ds0 =
            d * static_cast<float>(static_cast<int>((aux_w >> (8 * is_hi)) & 0xFFu) - 32);
        const float ds1 =
            d * static_cast<float>(static_cast<int>((aux_w >> (8 * (2 + is_hi))) & 0xFFu) - 32);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b0 = static_cast<std::size_t>(m) * nblocks + blk_base + sb0;
            const std::size_t b1 = static_cast<std::size_t>(m) * nblocks + blk_base + sb1;
            const int32_t dp0 = __dp4a(q0, pdl_load_gpu_relaxed_i32(q8_qs + b0 * 8 + g), 0);
            const int32_t dp1 = __dp4a(q1, pdl_load_gpu_relaxed_i32(q8_qs + b1 * 8 + g), 0);
            acc[m] = fmaf(ds0 * pdl_load_gpu_relaxed_f32x2(q8_ds + b0).x, static_cast<float>(dp0), acc[m]);
            acc[m] = fmaf(ds1 * pdl_load_gpu_relaxed_f32x2(q8_ds + b1).x, static_cast<float>(dp1), acc[m]);
        }
    } else if constexpr (Fmt == F::q4_k || Fmt == F::q5_k) {
        constexpr std::size_t k_blk_bytes =
            (Fmt == F::q4_k) ? sizeof(BlockQ4_K) : sizeof(BlockQ5_K);
        constexpr int k_hdr_words = (Fmt == F::q4_k) ? 4 : 12;
        const auto* ptr_u32 = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.data) + global_blk * k_blk_bytes);
        const uint32_t hdr =
            (lane < k_hdr_words) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
        const uint32_t vl = detail::ld_u32_stream<Evict>(ptr_u32 + k_hdr_words + lane, wpol);
        const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr, 0);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr, 1);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr, 2);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr, 3);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
        const float dmin = quant_f16_to_f32(static_cast<uint16_t>(h0 >> 16));
        const int chunk64 = lane >> 3;
        const int g = lane & 7;
        const int sb_lo = 2 * chunk64;
        const int sb_hi = 2 * chunk64 + 1;
        uint32_t sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
        detail::decode_k4_sc_m_u32(sb_lo, s0, s1, s2, sc_lo, m_lo);
        detail::decode_k4_sc_m_u32(sb_hi, s0, s1, s2, sc_hi, m_hi);
        const float ds_lo = d * static_cast<float>(sc_lo);
        const float ds_hi = d * static_cast<float>(sc_hi);
        const float dm_lo = dmin * static_cast<float>(m_lo);
        const float dm_hi = dmin * static_cast<float>(m_hi);
        int32_t q_lo = static_cast<int32_t>(vl & 0x0F0F0F0Fu);
        int32_t q_hi = static_cast<int32_t>((vl >> 4) & 0x0F0F0F0Fu);
        if constexpr (Fmt == F::q5_k) {
            const uint32_t vh = __shfl_sync(0xFFFFFFFFu, hdr, 4 + g);
            const uint32_t hi_lo =
                ((chunk64 < 3) ? (vh << (4 - 2 * chunk64)) : (vh >> 2)) & 0x10101010u;
            const uint32_t hi_hi =
                ((chunk64 < 2) ? (vh << (3 - 2 * chunk64)) : (vh >> (2 * chunk64 - 3))) &
                0x10101010u;
            q_lo = static_cast<int32_t>(static_cast<uint32_t>(q_lo) | hi_lo);
            q_hi = static_cast<int32_t>(static_cast<uint32_t>(q_hi) | hi_hi);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b_lo = static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
            const std::size_t b_hi = static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
            const int32_t dp_lo = __dp4a(q_lo, pdl_load_gpu_relaxed_i32(q8_qs + b_lo * 8 + g), 0);
            const int32_t dp_hi = __dp4a(q_hi, pdl_load_gpu_relaxed_i32(q8_qs + b_hi * 8 + g), 0);
            const float2 xd_lo = pdl_load_gpu_relaxed_f32x2(q8_ds + b_lo);
            const float2 xd_hi = pdl_load_gpu_relaxed_f32x2(q8_ds + b_hi);
            acc[m] = fmaf(ds_lo * xd_lo.x, static_cast<float>(dp_lo), acc[m]);
            acc[m] = fmaf(ds_hi * xd_hi.x, static_cast<float>(dp_hi), acc[m]);
            if (g == 0) {
                acc[m] = fmaf(-dm_lo, xd_lo.y, acc[m]);
                acc[m] = fmaf(-dm_hi, xd_hi.y, acc[m]);
            }
        }
    } else if constexpr (Fmt == F::q6_k) {
        uint32_t u0 = 0u, u1 = 0u;
        bool odd = false;
        load_q6k_raw_warp<Evict>(static_cast<const uint8_t*>(w.data), global_blk, wpol, lane, u0,
                                 u1, odd);
        const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
        const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
        const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
        const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
        const uint32_t vl = odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
        const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
        const float d = quant_f16_to_f32(
            static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
        const int half128 = lane >> 4;
        const int odd_quad = (lane >> 3) & 1;
        const int g = lane & 7;
        const int is = g >> 2;
        const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
        const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
        const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
        const int32_t q_lo = static_cast<int32_t>(q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
        const int32_t q_hi = static_cast<int32_t>(q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
        const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
        const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
        const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
        const int shift = 8 * (sc_lo_idx & 3);
        const float ds_lo =
            d * static_cast<float>(static_cast<int8_t>((sc_lo_w >> shift) & 0xFFu));
        const float ds_hi =
            d * static_cast<float>(static_cast<int8_t>((sc_hi_w >> shift) & 0xFFu));
        const int sb_lo = half128 * 4 + odd_quad;
        const int sb_hi = half128 * 4 + odd_quad + 2;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b_lo = static_cast<std::size_t>(m) * nblocks + blk_base + sb_lo;
            const std::size_t b_hi = static_cast<std::size_t>(m) * nblocks + blk_base + sb_hi;
            const int32_t dp_lo = __dp4a(q_lo, pdl_load_gpu_relaxed_i32(q8_qs + b_lo * 8 + g), 0);
            const int32_t dp_hi = __dp4a(q_hi, pdl_load_gpu_relaxed_i32(q8_qs + b_hi * 8 + g), 0);
            acc[m] = fmaf(ds_lo * pdl_load_gpu_relaxed_f32x2(q8_ds + b_lo).x, static_cast<float>(dp_lo), acc[m]);
            acc[m] = fmaf(ds_hi * pdl_load_gpu_relaxed_f32x2(q8_ds + b_hi).x, static_cast<float>(dp_hi), acc[m]);
        }
    } else if constexpr (Fmt == F::iq4_xs) {
        const auto* ptr_u32 = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ4_XS));
        const uint32_t hdr =
            (lane < 2) ? detail::ld_u32_stream<Evict>(ptr_u32 + lane, wpol) : 0u;
        const uint32_t v = detail::ld_u32_stream<Evict>(ptr_u32 + 2 + lane, wpol);
        const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr, 0);
        const uint32_t scales_l = __shfl_sync(0xFFFFFFFFu, hdr, 1);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
        const uint32_t scales_h = h0 >> 16;
        const int ib = lane >> 2;
        const int g = lane & 3;
        const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const int32_t q_lo = iq4nl_decode4_nibbles(v & 0x0F0F0F0Fu);
        const int32_t q_hi = iq4nl_decode4_nibbles((v >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + ib;
            const int32_t dp = __dp4a(q_hi, pdl_load_gpu_relaxed_i32(q8_qs + b * 8 + g + 4),
                                      __dp4a(q_lo, pdl_load_gpu_relaxed_i32(q8_qs + b * 8 + g), 0));
            acc[m] = fmaf(dl * pdl_load_gpu_relaxed_f32x2(q8_ds + b).x, static_cast<float>(dp), acc[m]);
        }
    } else if constexpr (Fmt == F::q4_1) {
        const auto* rp = static_cast<const uint8_t*>(w.data) +
                         static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks) *
                             (8u * sizeof(BlockQ4_1));
        qdec::dp4a_256_q4_1<M>(rp, chunk_idx, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::q5_1) {
        const auto* rp = static_cast<const uint8_t*>(w.data) +
                         static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks) *
                             (8u * sizeof(BlockQ5_1));
        qdec::dp4a_256_q5_1<M>(rp, chunk_idx, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::q2_0) {
        const auto* rp = static_cast<const uint8_t*>(w.data) +
                         static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks) *
                             (4u * sizeof(BlockQ2_0));
        qdec::dp4a_256_q2_0<M>(rp, chunk_idx, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq1_s) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ1_S);
        qdec::dp4a_256_iq1_s<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq1_m) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ1_M);
        qdec::dp4a_256_iq1_m<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq2_xxs) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ2_XXS);
        qdec::dp4a_256_iq2_xxs<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq2_xs) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ2_XS);
        qdec::dp4a_256_iq2_xs<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq2_s) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ2_S);
        qdec::dp4a_256_iq2_s<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq3_xxs) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ3_XXS);
        qdec::dp4a_256_iq3_xxs<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    } else if constexpr (Fmt == F::iq3_s) {
        const auto* bp = static_cast<const uint8_t*>(w.data) + global_blk * sizeof(BlockIQ3_S);
        qdec::dp4a_256_iq3_s<M>(bp, blk_base, q8_qs, q8_ds, nblocks, lane, acc);
    }
}

template <int M, l2::Evict Evict>
__device__ __forceinline__ void dot512_q8_0_split(const weights::Dense& w, int phys_row,
                                                  int chunk512_idx, int nchunks512,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float2* __restrict__ q8_ds, int nblocks,
                                                  uint64_t wpol, int lane, float (&acc)[M]) {
    const int blk_base = chunk512_idx << 4;
    const std::size_t global_blk =
        static_cast<std::size_t>(phys_row) * nchunks512 + chunk512_idx;
    const auto* qs_u4 =
        reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.data) + global_blk * 512);
    const auto* ds_u32 =
        reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(w.scales) + global_blk * 16);
    const uint4 qw = l2::ld_stream<Evict>(qs_u4 + lane, wpol);
    const uint32_t d_pair = (lane < 8) ? detail::ld_u32_stream<Evict>(ds_u32 + lane, wpol) : 0u;
    const int sb = lane >> 1;
    const int half = lane & 1;
    const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_pair, sb >> 1);
    const float d =
        quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const uint4 xq = pdl_load_gpu_relaxed_u4(reinterpret_cast<const uint4*>(q8_qs + b * 8) + half);
        int32_t dp = __dp4a(static_cast<int32_t>(qw.x), static_cast<int32_t>(xq.x), 0);
        dp = __dp4a(static_cast<int32_t>(qw.y), static_cast<int32_t>(xq.y), dp);
        dp = __dp4a(static_cast<int32_t>(qw.z), static_cast<int32_t>(xq.z), dp);
        dp = __dp4a(static_cast<int32_t>(qw.w), static_cast<int32_t>(xq.w), dp);
        acc[m] = fmaf(d * pdl_load_gpu_relaxed_f32x2(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

__device__ __forceinline__ void unpack_q5k_to_smem(uint32_t hdr, uint32_t vl, int lane,
                                                   uint32_t* sm_w_row, float2* sm_ds_row) {
    const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, hdr, 0);
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, hdr, 1);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, hdr, 2);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, hdr, 3);
    const int chunk64 = lane >> 3;
    const int g = lane & 7;
    const int sb_lo = 2 * chunk64;
    const int sb_hi = 2 * chunk64 + 1;
    const uint32_t vh = __shfl_sync(0xFFFFFFFFu, hdr, 4 + g);
    const uint32_t hi_lo = ((chunk64 < 3) ? (vh << (4 - 2 * chunk64)) : (vh >> 2)) & 0x10101010u;
    const uint32_t hi_hi =
        ((chunk64 < 2) ? (vh << (3 - 2 * chunk64)) : (vh >> (2 * chunk64 - 3))) & 0x10101010u;
    sm_w_row[sb_lo * 8 + g] = (vl & 0x0F0F0F0Fu) | hi_lo;
    sm_w_row[sb_hi * 8 + g] = ((vl >> 4) & 0x0F0F0F0Fu) | hi_hi;
    if (lane < 8) {
        const float d = quant_f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
        const float dmin = quant_f16_to_f32(static_cast<uint16_t>(h0 >> 16));
        uint32_t sc = 0, mn = 0;
        detail::decode_k4_sc_m_u32(lane, s0, s1, s2, sc, mn);
        sm_ds_row[lane] = make_float2(d * static_cast<float>(sc), dmin * static_cast<float>(mn));
    }
}

__device__ __forceinline__ void unpack_q6k_to_smem(uint32_t u0, uint32_t u1, bool odd, int lane,
                                                   uint32_t* sm_w_row, float* sm_ds_row) {
    const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
    const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
    const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
    const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
    const uint32_t vl = odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
    const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g = lane & 7;
    const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
    const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
    const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;
    sm_w_row[sb_lo * 8 + g] = q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo);
    sm_w_row[sb_hi * 8 + g] = q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi);
    const uint32_t sc_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + ((lane & 15) >> 2));
    if (lane < 16) {
        const float d = quant_f16_to_f32(
            static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
        const int8_t sc = static_cast<int8_t>((sc_w >> (8 * (lane & 3))) & 0xFFu);
        sm_ds_row[lane] = d * static_cast<float>(sc);
    }
}

template <int M>
__device__ __forceinline__ void mma_q5k_smem_block(
    const uint32_t* ra, const uint32_t* rb, int grp, int rg, int t, int nblocks, int blk_base,
    const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds, float (&acc)[4]) {
    const uint4 ha = *reinterpret_cast<const uint4*>(ra);
    const uint4 hb = *reinterpret_cast<const uint4*>(rb);
    const float2 dma = __half22float2(*reinterpret_cast<const __half2*>(&ha.x));
    const float2 dmb = __half22float2(*reinterpret_cast<const __half2*>(&hb.x));

    const uint32_t qha0 = ra[4 + t];
    const uint32_t qha1 = ra[8 + t];
    const uint32_t qhb0 = rb[4 + t];
    const uint32_t qhb1 = rb[8 + t];

    const uint32_t qa0 = ra[12 + grp * 8 + t];
    const uint32_t qa1 = ra[12 + grp * 8 + 4 + t];
    const uint32_t qb0 = rb[12 + grp * 8 + t];
    const uint32_t qb1 = rb[12 + grp * 8 + 4 + t];

    const int rsh = 2 * grp;
    const uint32_t ha0_s = qha0 >> rsh;
    const uint32_t ha1_s = qha1 >> rsh;
    const uint32_t hb0_s = qhb0 >> rsh;
    const uint32_t hb1_s = qhb1 >> rsh;

    auto decode_k4_fast = [](int sb, uint32_t y, uint32_t z, uint32_t w, uint32_t& sc,
                             uint32_t& mn) {
        const int sh = (sb & 3) * 8;
        const uint32_t yb = y >> sh;
        const uint32_t zb = z >> sh;
        const uint32_t wb = w >> sh;
        const bool hi = (sb >= 4);
        sc = hi ? ((wb & 15u) | ((yb >> 2) & 48u)) : (yb & 63u);
        mn = hi ? (((wb >> 4) & 15u) | ((zb >> 2) & 48u)) : (zb & 63u);
    };

    auto do_sb = [&](int sb, uint32_t a0, uint32_t b0w, uint32_t a1, uint32_t b1w) {
        const uint32_t a_op[4] = {a0, b0w, a1, b1w};
        const uint32_t x0 =
            (rg < M) ? static_cast<uint32_t>(
                           pdl_load_gpu_relaxed_i32(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                     : 0u;
        const uint32_t x1 =
            (rg < M)
                ? static_cast<uint32_t>(
                      pdl_load_gpu_relaxed_i32(q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                : 0u;
        int32_t d_int[4] = {0, 0, 0, 0};
        mma_m16n8k32_s8(d_int, a_op, x0, x1);
        uint32_t sca = 0u, mna = 0u, scb = 0u, mnb = 0u;
        decode_k4_fast(sb, ha.y, ha.z, ha.w, sca, mna);
        decode_k4_fast(sb, hb.y, hb.z, hb.w, scb, mnb);
        const float2 xd0 = (2 * t < M)
                               ? pdl_load_gpu_relaxed_f32x2(q8_ds + (2 * t) * nblocks + blk_base + sb)
                               : make_float2(0.0f, 0.0f);
        const float2 xd1 =
            (2 * t + 1 < M)
                ? pdl_load_gpu_relaxed_f32x2(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                : make_float2(0.0f, 0.0f);
        acc[0] = fmaf((dma.x * static_cast<float>(sca)) * xd0.x, static_cast<float>(d_int[0]),
                      fmaf(-(dma.y * static_cast<float>(mna)), xd0.y, acc[0]));
        acc[1] = fmaf((dma.x * static_cast<float>(sca)) * xd1.x, static_cast<float>(d_int[1]),
                      fmaf(-(dma.y * static_cast<float>(mna)), xd1.y, acc[1]));
        acc[2] = fmaf((dmb.x * static_cast<float>(scb)) * xd0.x, static_cast<float>(d_int[2]),
                      fmaf(-(dmb.y * static_cast<float>(mnb)), xd0.y, acc[2]));
        acc[3] = fmaf((dmb.x * static_cast<float>(scb)) * xd1.x, static_cast<float>(d_int[3]),
                      fmaf(-(dmb.y * static_cast<float>(mnb)), xd1.y, acc[3]));
    };

    do_sb(2 * grp, (qa0 & 0x0F0F0F0Fu) | ((ha0_s << 4) & 0x10101010u),
          (qb0 & 0x0F0F0F0Fu) | ((hb0_s << 4) & 0x10101010u),
          (qa1 & 0x0F0F0F0Fu) | ((ha1_s << 4) & 0x10101010u),
          (qb1 & 0x0F0F0F0Fu) | ((hb1_s << 4) & 0x10101010u));

    do_sb(2 * grp + 1, ((qa0 >> 4) & 0x0F0F0F0Fu) | ((ha0_s << 3) & 0x10101010u),
          ((qb0 >> 4) & 0x0F0F0F0Fu) | ((hb0_s << 3) & 0x10101010u),
          ((qa1 >> 4) & 0x0F0F0F0Fu) | ((ha1_s << 3) & 0x10101010u),
          ((qb1 >> 4) & 0x0F0F0F0Fu) | ((hb1_s << 3) & 0x10101010u));
}

template <int M, class LoadXd>
__device__ __forceinline__ void mma_q6k_smem_block(
    const uint8_t* pa, const uint8_t* pb, int half, int q, int rg, int t, int nblocks, int blk_base,
    const int32_t* __restrict__ q8_qs, LoadXd&& load_xd, float (&acc)[4]) {
    const float d_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pa + 208));
    const float d_b = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pb + 208));

    const uint32_t qla0 = detail::lds_u32_u16(pa + half * 64 + q * 32 + t * 4);
    const uint32_t qla1 = detail::lds_u32_u16(pa + half * 64 + q * 32 + 16 + t * 4);
    const uint32_t qlb0 = detail::lds_u32_u16(pb + half * 64 + q * 32 + t * 4);
    const uint32_t qlb1 = detail::lds_u32_u16(pb + half * 64 + q * 32 + 16 + t * 4);

    const uint32_t qha0 = detail::lds_u32_u16(pa + 128 + half * 32 + t * 4);
    const uint32_t qha1 = detail::lds_u32_u16(pa + 128 + half * 32 + 16 + t * 4);
    const uint32_t qhb0 = detail::lds_u32_u16(pb + 128 + half * 32 + t * 4);
    const uint32_t qhb1 = detail::lds_u32_u16(pb + 128 + half * 32 + 16 + t * 4);

    auto run_sub = [&](int sb, uint32_t wa0, uint32_t wb0, uint32_t wa1, uint32_t wb1) {
        const float xd0 = (2 * t < M) ? load_xd(2 * t, blk_base + sb) : 0.0f;
        const float xd1 = (2 * t + 1 < M) ? load_xd(2 * t + 1, blk_base + sb) : 0.0f;
        const float dsa0 = d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb]);
        const float dsb0 = d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb]);
        const float dsa1 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb + 1]);
        const float dsb1 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb + 1]);
        {
            const uint32_t a_op[4] = {wa0, wb0, 0u, 0u};
            const uint32_t bx =
                (rg < M)
                    ? static_cast<uint32_t>(
                          pdl_load_gpu_relaxed_i32(q8_qs + (rg * nblocks + blk_base + sb) * 8 + t))
                    : 0u;
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx, 0u);
            acc[0] = fmaf(dsa0 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa0 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb0 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb0 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        {
            const uint32_t a_op[4] = {wa1, wb1, 0u, 0u};
            const uint32_t bx =
                (rg < M) ? static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(
                               q8_qs + (rg * nblocks + blk_base + sb) * 8 + 4 + t))
                         : 0u;
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx, 0u);
            acc[0] = fmaf(dsa1 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa1 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb1 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb1 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
    };

    const int sh_lo = (q == 0) ? 4 : 2;
    run_sub(half * 4 + q,
            q6_sub32_u32((qla0 & 0x0F0F0F0Fu) | ((qha0 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qlb0 & 0x0F0F0F0Fu) | ((qhb0 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qla1 & 0x0F0F0F0Fu) | ((qha1 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qlb1 & 0x0F0F0F0Fu) | ((qhb1 << sh_lo) & 0x30303030u)));

    const uint32_t ha_hi0 = ((q == 0) ? qha0 : (qha0 >> 2)) & 0x30303030u;
    const uint32_t hb_hi0 = ((q == 0) ? qhb0 : (qhb0 >> 2)) & 0x30303030u;
    const uint32_t ha_hi1 = ((q == 0) ? qha1 : (qha1 >> 2)) & 0x30303030u;
    const uint32_t hb_hi1 = ((q == 0) ? qhb1 : (qhb1 >> 2)) & 0x30303030u;
    run_sub(half * 4 + q + 2, q6_sub32_u32(((qla0 >> 4) & 0x0F0F0F0Fu) | ha_hi0),
            q6_sub32_u32(((qlb0 >> 4) & 0x0F0F0F0Fu) | hb_hi0),
            q6_sub32_u32(((qla1 >> 4) & 0x0F0F0F0Fu) | ha_hi1),
            q6_sub32_u32(((qlb1 >> 4) & 0x0F0F0F0Fu) | hb_hi1));
}

template <int MT>
__device__ __forceinline__ void mma_q5k_smem_block_tiled(
    const uint32_t* ra, const uint32_t* rb, int grp, int rg, int t, int m_rem, int nblocks,
    int blk_base, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    float (&acc)[MT][4]) {
    const uint4 ha = *reinterpret_cast<const uint4*>(ra);
    const uint4 hb = *reinterpret_cast<const uint4*>(rb);
    const float2 dma = __half22float2(*reinterpret_cast<const __half2*>(&ha.x));
    const float2 dmb = __half22float2(*reinterpret_cast<const __half2*>(&hb.x));

    const uint32_t qha0 = ra[4 + t];
    const uint32_t qha1 = ra[8 + t];
    const uint32_t qhb0 = rb[4 + t];
    const uint32_t qhb1 = rb[8 + t];

    const uint32_t qa0 = ra[12 + grp * 8 + t];
    const uint32_t qa1 = ra[12 + grp * 8 + 4 + t];
    const uint32_t qb0 = rb[12 + grp * 8 + t];
    const uint32_t qb1 = rb[12 + grp * 8 + 4 + t];

    const int rsh = 2 * grp;
    const uint32_t ha0_s = qha0 >> rsh;
    const uint32_t ha1_s = qha1 >> rsh;
    const uint32_t hb0_s = qhb0 >> rsh;
    const uint32_t hb1_s = qhb1 >> rsh;

    auto decode_k4_fast = [](int sb, uint32_t y, uint32_t z, uint32_t w, uint32_t& sc,
                             uint32_t& mn) {
        const int sh = (sb & 3) * 8;
        const uint32_t yb = y >> sh;
        const uint32_t zb = z >> sh;
        const uint32_t wb = w >> sh;
        const bool hi = (sb >= 4);
        sc = hi ? ((wb & 15u) | ((yb >> 2) & 48u)) : (yb & 63u);
        mn = hi ? (((wb >> 4) & 15u) | ((zb >> 2) & 48u)) : (zb & 63u);
    };

    auto do_sb = [&](int sb, uint32_t a0, uint32_t b0w, uint32_t a1, uint32_t b1w) {
        const uint32_t a_op[4] = {a0, b0w, a1, b1w};
        uint32_t sca = 0u, mna = 0u, scb = 0u, mnb = 0u;
        decode_k4_fast(sb, ha.y, ha.z, ha.w, sca, mna);
        decode_k4_fast(sb, hb.y, hb.z, hb.w, scb, mnb);
        const float sa = dma.x * static_cast<float>(sca);
        const float ma = -(dma.y * static_cast<float>(mna));
        const float sb_f = dmb.x * static_cast<float>(scb);
        const float mb = -(dmb.y * static_cast<float>(mnb));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m_off = mt * 8;
            const int mr = m_off + rg;
            const int m0 = m_off + 2 * t;
            const int m1 = m0 + 1;
            const uint32_t x0 =
                (mr < m_rem)
                    ? static_cast<uint32_t>(
                          pdl_load_gpu_relaxed_i32(q8_qs + (mr * nblocks + blk_base + sb) * 8 + t))
                    : 0u;
            const uint32_t x1 =
                (mr < m_rem)
                    ? static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(
                          q8_qs + (mr * nblocks + blk_base + sb) * 8 + 4 + t))
                    : 0u;
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, x0, x1);
            const float2 xd0 =
                (m0 < m_rem) ? pdl_load_gpu_relaxed_f32x2(q8_ds + m0 * nblocks + blk_base + sb)
                             : make_float2(0.0f, 0.0f);
            const float2 xd1 =
                (m1 < m_rem) ? pdl_load_gpu_relaxed_f32x2(q8_ds + m1 * nblocks + blk_base + sb)
                             : make_float2(0.0f, 0.0f);
            acc[mt][0] = fmaf(sa * xd0.x, static_cast<float>(d_int[0]),
                              fmaf(ma, xd0.y, acc[mt][0]));
            acc[mt][1] = fmaf(sa * xd1.x, static_cast<float>(d_int[1]),
                              fmaf(ma, xd1.y, acc[mt][1]));
            acc[mt][2] = fmaf(sb_f * xd0.x, static_cast<float>(d_int[2]),
                              fmaf(mb, xd0.y, acc[mt][2]));
            acc[mt][3] = fmaf(sb_f * xd1.x, static_cast<float>(d_int[3]),
                              fmaf(mb, xd1.y, acc[mt][3]));
        }
    };

    do_sb(2 * grp, (qa0 & 0x0F0F0F0Fu) | ((ha0_s << 4) & 0x10101010u),
          (qb0 & 0x0F0F0F0Fu) | ((hb0_s << 4) & 0x10101010u),
          (qa1 & 0x0F0F0F0Fu) | ((ha1_s << 4) & 0x10101010u),
          (qb1 & 0x0F0F0F0Fu) | ((hb1_s << 4) & 0x10101010u));

    do_sb(2 * grp + 1, ((qa0 >> 4) & 0x0F0F0F0Fu) | ((ha0_s << 3) & 0x10101010u),
          ((qb0 >> 4) & 0x0F0F0F0Fu) | ((hb0_s << 3) & 0x10101010u),
          ((qa1 >> 4) & 0x0F0F0F0Fu) | ((ha1_s << 3) & 0x10101010u),
          ((qb1 >> 4) & 0x0F0F0F0Fu) | ((hb1_s << 3) & 0x10101010u));
}

template <int MT>
__device__ __forceinline__ void mma_q6k_smem_block_tiled(
    const uint8_t* pa, const uint8_t* pb, int half, int q, int rg, int t, int m_rem, int nblocks,
    int blk_base, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
    float (&acc)[MT][4]) {
    const float d_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pa + 208));
    const float d_b = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pb + 208));

    const uint32_t qla0 = detail::lds_u32_u16(pa + half * 64 + q * 32 + t * 4);
    const uint32_t qla1 = detail::lds_u32_u16(pa + half * 64 + q * 32 + 16 + t * 4);
    const uint32_t qlb0 = detail::lds_u32_u16(pb + half * 64 + q * 32 + t * 4);
    const uint32_t qlb1 = detail::lds_u32_u16(pb + half * 64 + q * 32 + 16 + t * 4);

    const uint32_t qha0 = detail::lds_u32_u16(pa + 128 + half * 32 + t * 4);
    const uint32_t qha1 = detail::lds_u32_u16(pa + 128 + half * 32 + 16 + t * 4);
    const uint32_t qhb0 = detail::lds_u32_u16(pb + 128 + half * 32 + t * 4);
    const uint32_t qhb1 = detail::lds_u32_u16(pb + 128 + half * 32 + 16 + t * 4);

    auto run_sub = [&](int sb, uint32_t wa0, uint32_t wb0, uint32_t wa1, uint32_t wb1) {
        const float dsa0 = d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb]);
        const float dsb0 = d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb]);
        const float dsa1 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb + 1]);
        const float dsb1 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb + 1]);
        const uint32_t a_op0[4] = {wa0, wb0, 0u, 0u};
        const uint32_t a_op1[4] = {wa1, wb1, 0u, 0u};
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m_off = mt * 8;
            const int mr = m_off + rg;
            const int m0 = m_off + 2 * t;
            const int m1 = m0 + 1;
            const float xd0 =
                (m0 < m_rem) ? pdl_load_gpu_relaxed_f32x2(q8_ds + m0 * nblocks + blk_base + sb).x
                             : 0.0f;
            const float xd1 =
                (m1 < m_rem) ? pdl_load_gpu_relaxed_f32x2(q8_ds + m1 * nblocks + blk_base + sb).x
                             : 0.0f;
            {
                const uint32_t bx =
                    (mr < m_rem) ? static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(
                                       q8_qs + (mr * nblocks + blk_base + sb) * 8 + t))
                                 : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op0, bx, 0u);
                acc[mt][0] = fmaf(dsa0 * xd0, static_cast<float>(d_int[0]), acc[mt][0]);
                acc[mt][1] = fmaf(dsa0 * xd1, static_cast<float>(d_int[1]), acc[mt][1]);
                acc[mt][2] = fmaf(dsb0 * xd0, static_cast<float>(d_int[2]), acc[mt][2]);
                acc[mt][3] = fmaf(dsb0 * xd1, static_cast<float>(d_int[3]), acc[mt][3]);
            }
            {
                const uint32_t bx =
                    (mr < m_rem) ? static_cast<uint32_t>(pdl_load_gpu_relaxed_i32(
                                       q8_qs + (mr * nblocks + blk_base + sb) * 8 + 4 + t))
                                 : 0u;
                int32_t d_int[4] = {0, 0, 0, 0};
                mma_m16n8k32_s8(d_int, a_op1, bx, 0u);
                acc[mt][0] = fmaf(dsa1 * xd0, static_cast<float>(d_int[0]), acc[mt][0]);
                acc[mt][1] = fmaf(dsa1 * xd1, static_cast<float>(d_int[1]), acc[mt][1]);
                acc[mt][2] = fmaf(dsb1 * xd0, static_cast<float>(d_int[2]), acc[mt][2]);
                acc[mt][3] = fmaf(dsb1 * xd1, static_cast<float>(d_int[3]), acc[mt][3]);
            }
        }
    };

    const int sh_lo = (q == 0) ? 4 : 2;
    run_sub(half * 4 + q,
            q6_sub32_u32((qla0 & 0x0F0F0F0Fu) | ((qha0 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qlb0 & 0x0F0F0F0Fu) | ((qhb0 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qla1 & 0x0F0F0F0Fu) | ((qha1 << sh_lo) & 0x30303030u)),
            q6_sub32_u32((qlb1 & 0x0F0F0F0Fu) | ((qhb1 << sh_lo) & 0x30303030u)));

    const uint32_t ha_hi0 = ((q == 0) ? qha0 : (qha0 >> 2)) & 0x30303030u;
    const uint32_t hb_hi0 = ((q == 0) ? qhb0 : (qhb0 >> 2)) & 0x30303030u;
    const uint32_t ha_hi1 = ((q == 0) ? qha1 : (qha1 >> 2)) & 0x30303030u;
    const uint32_t hb_hi1 = ((q == 0) ? qhb1 : (qhb1 >> 2)) & 0x30303030u;
    run_sub(half * 4 + q + 2, q6_sub32_u32(((qla0 >> 4) & 0x0F0F0F0Fu) | ha_hi0),
            q6_sub32_u32(((qlb0 >> 4) & 0x0F0F0F0Fu) | hb_hi0),
            q6_sub32_u32(((qla1 >> 4) & 0x0F0F0F0Fu) | ha_hi1),
            q6_sub32_u32(((qlb1 >> 4) & 0x0F0F0F0Fu) | hb_hi1));
}

template <class Fn>
void dispatch_dp4a_format(weights::DenseFormat fmt, const char* err, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::q8_0:   fn(std::integral_constant<F, F::q8_0>{}); break;
        case F::q2_k:   fn(std::integral_constant<F, F::q2_k>{}); break;
        case F::q3_k:   fn(std::integral_constant<F, F::q3_k>{}); break;
        case F::q4_k:   fn(std::integral_constant<F, F::q4_k>{}); break;
        case F::q5_k:   fn(std::integral_constant<F, F::q5_k>{}); break;
        case F::q6_k:    fn(std::integral_constant<F, F::q6_k>{}); break;
        case F::iq4_xs:  fn(std::integral_constant<F, F::iq4_xs>{}); break;
        case F::q4_1:    fn(std::integral_constant<F, F::q4_1>{}); break;
        case F::q5_1:    fn(std::integral_constant<F, F::q5_1>{}); break;
        case F::q2_0:    fn(std::integral_constant<F, F::q2_0>{}); break;
        case F::iq1_s:   fn(std::integral_constant<F, F::iq1_s>{}); break;
        case F::iq1_m:   fn(std::integral_constant<F, F::iq1_m>{}); break;
        case F::iq2_xxs: fn(std::integral_constant<F, F::iq2_xxs>{}); break;
        case F::iq2_xs:  fn(std::integral_constant<F, F::iq2_xs>{}); break;
        case F::iq2_s:   fn(std::integral_constant<F, F::iq2_s>{}); break;
        case F::iq3_xxs: fn(std::integral_constant<F, F::iq3_xxs>{}); break;
        case F::iq3_s:   fn(std::integral_constant<F, F::iq3_s>{}); break;
        default: SEPPIA_CHECK(false, err);
    }
}

template <int M, int Warps>
__device__ __forceinline__ float mma_cpasync_reduce_row(float (&red)[Warps][M][17],
                                                        const float (&acc)[4], int tid, int warp,
                                                        int rg, int t, int r0, int rows) {
    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        red[warp][m0][rg] = acc[0];
        red[warp][m0][rg + 8] = acc[2];
    }
    if (m1 < M) {
        red[warp][m1][rg] = acc[1];
        red[warp][m1][rg + 8] = acc[3];
    }
    __syncthreads();
    const int pm = tid >> 4;
    const int pr = tid & 15;
    float sum = 0.0f;
    if (pm < M && (r0 + pr) < rows) {
#pragma unroll
        for (int wp = 0; wp < Warps; ++wp) sum += red[wp][pm][pr];
    }
    return sum;
}

}  // namespace seppia::kernels::dense
