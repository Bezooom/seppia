#pragma once

#include "kernels/attn/common.cuh"
#include "seppia/kv.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_lb_blk = 16;

namespace kvf {

__device__ __forceinline__ uint16_t f2h(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

namespace i4 {
inline constexpr float k_step = 0.3352f;
inline constexpr int k_k_bytes = k_lb_blk * k_d / 2 + k_lb_blk * 2;
inline constexpr int k_v_bytes = k_lb_blk * k_d / 2;

__device__ __forceinline__ constexpr int k_word(int j, int kk, int t4) {
    return ((j & 7) * 4 + t4) * 8 + kk * 2 + (j >> 3);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lb_blk * k_d / 2 + 2 * ((j & 7) * 2 + (j >> 3));
}

__device__ __forceinline__ constexpr int v_byte(int j, int d) {
    const int dt = d >> 4;
    const int gid = d & 7;
    return ((gid * 4 + ((j & 7) >> 1)) * 8 + dt) * 4 + (j & 1) * 2 + (j >> 3);
}

__device__ __forceinline__ int code_of(float x) {
    const float t = x * (1.0f / k_step);
    int n = static_cast<int>(t >= 0.0f ? t : t - 1.0f) + 8;
    if (t < 0.0f && static_cast<float>(static_cast<int>(t)) == t) n += 1;
    return clampi(n, 0, 15);
}
}  // namespace i4

namespace i8 {
inline constexpr int k_bytes = k_lb_blk * k_d + k_lb_blk * 2;
inline constexpr uint16_t k_v_scale_cap = 0x4000u;

__device__ __forceinline__ uint16_t scale_of(float amax) {
    return f2h(__fdiv_rn(amax, 127.0f));
}

__device__ __forceinline__ int code_of(float x, float s) {
    return s > 0.0f ? clampi(__float2int_rn(__fdiv_rn(x, s)), -127, 127) : 0;
}

__device__ __forceinline__ constexpr int k_byte(int j, int d) {
    const int ks = d >> 4;
    const int sl = d & 15;
    const int lane = (j & 7) * 4 + ((sl & 7) >> 1);
    return (lane * 16 + ks * 2 + (j >> 3)) * 4 + (sl & 1) + ((sl >> 3) << 1);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lb_blk * k_d + 4 * (j & 7) + 2 * (j >> 3);
}

__device__ __forceinline__ constexpr int v_byte(int j, int d) {
    const int dt = d >> 4;
    const int r = d & 15;
    const int lane = (r & 7) * 4 + ((j & 7) >> 1);
    return (lane * 16 + dt * 2 + (r >> 3)) * 4 + (j & 1) + ((j >> 3) << 1);
}

__device__ __forceinline__ constexpr int v_scale_off(int j) {
    return k_lb_blk * k_d + 8 * ((j & 7) >> 1) + 2 * ((j & 1) + 2 * (j >> 3));
}
}  // namespace i8

namespace f4 {
inline constexpr int k_bytes = k_lb_blk * k_d / 2 + k_lb_blk * k_d / 16;
inline constexpr float k_unit = 16.0f;
inline constexpr uint16_t k_v_scale_cap = 0x7B80u;

__device__ __forceinline__ uint8_t scale_of(float amax) {
    if (!(amax > 0.0f)) return 0;
    const uint32_t u = __float_as_uint(__fmul_rn(__fdiv_rn(amax, 6.0f), 1024.0f));
    int e = static_cast<int>(u >> 23) - 127;
    uint32_t r = (u & 0x7FFFFFu) >> 20;
    const uint32_t rem = u & 0xFFFFFu;
    r += (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ? 1u : 0u;
    if (r == 8u) {
        r = 0u;
        ++e;
    }
    if (e < -6) return static_cast<uint8_t>(9u << 3);
    if (e > 15) return static_cast<uint8_t>((30u << 3) | 7u);
    return static_cast<uint8_t>((static_cast<uint32_t>(e + 15) << 3) | r);
}

__device__ __forceinline__ float scale_val(uint8_t b) {
    return h2f(static_cast<uint16_t>(b << 7)) * (1.0f / 1024.0f);
}

__device__ __forceinline__ int mag_of(float t) {
    return static_cast<int>(t > 0.25f) + static_cast<int>(t >= 0.75f) +
           static_cast<int>(t > 1.25f) + static_cast<int>(t >= 1.75f) +
           static_cast<int>(t > 2.5f) + static_cast<int>(t >= 3.5f) +
           static_cast<int>(t > 5.0f);
}

__device__ __forceinline__ int code_of(float x, float s) {
    const float ax = __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
    return static_cast<int>((__float_as_uint(x) >> 28) & 8u) |
           (s > 0.0f ? mag_of(__fdiv_rn(ax, s)) : 0);
}

__device__ __forceinline__ constexpr int k_scale_off(int j, int g) {
    return k_lb_blk * k_d / 2 + 16 * (j & 7) + 8 * (j >> 3) + g;
}

__device__ __forceinline__ constexpr int v_scale_off(int j, int g) {
    return k_lb_blk * k_d / 2 + 32 * ((j & 7) >> 1) + 4 * g + (j & 1) + 2 * (j >> 3);
}
}  // namespace f4

namespace tq4 {
inline constexpr int k_k_bytes = k_lb_blk * k_d / 2 + k_lb_blk * 2;
inline constexpr int k_v_bytes = k_lb_blk * k_d / 2;
inline constexpr uint32_t k_lo0 = 0x8A41361Cu;
inline constexpr uint32_t k_lo1 = 0x77237906u;
inline constexpr uint32_t k_hi0 = 0x3B393630u;
inline constexpr uint32_t k_hi1 = 0x41403E3Du;

__device__ __forceinline__ int mag_of(float ax) {
    return static_cast<int>(ax > 0.2582f) + static_cast<int>(ax > 0.5224f) +
           static_cast<int>(ax > 0.7996f) + static_cast<int>(ax > 1.0993f) +
           static_cast<int>(ax > 1.4371f) + static_cast<int>(ax > 1.8435f) +
           static_cast<int>(ax > 2.4008f);
}

__device__ __forceinline__ int code_of(float x) {
    const uint32_t u = __float_as_uint(x);
    const float ax = __uint_as_float(u & 0x7FFFFFFFu);
    return static_cast<int>((u >> 28) & 8u) | mag_of(ax);
}

__device__ __forceinline__ float val_of(int code) {
    const uint32_t m = static_cast<uint32_t>(code & 7);
    const uint32_t lo = __byte_perm(k_lo0, k_lo1, m) & 0xFFu;
    const uint32_t hi = __byte_perm(k_hi0, k_hi1, m) & 0xFFu;
    return h2f(static_cast<uint16_t>(lo | (hi << 8) | (static_cast<uint32_t>(code & 8) << 12)));
}
}  // namespace tq4

namespace tq3 {
inline constexpr int k_lo_bytes = 32 * 16;
inline constexpr int k_hi_bytes = 32 * 8;
inline constexpr int k_k_bytes = k_lo_bytes + k_hi_bytes + k_lb_blk * 2;
inline constexpr int k_v_bytes = k_lo_bytes + k_hi_bytes;
inline constexpr uint32_t k_lo = 0x4E600CD8u;
inline constexpr uint32_t k_hi = 0x403D3A33u;

__device__ __forceinline__ int mag_of(float ax) {
    return static_cast<int>(ax > 0.5006f) + static_cast<int>(ax > 1.0500f) +
           static_cast<int>(ax > 1.7480f);
}

__device__ __forceinline__ int code_of(float x) {
    const uint32_t u = __float_as_uint(x);
    const float ax = __uint_as_float(u & 0x7FFFFFFFu);
    return static_cast<int>((u >> 29) & 4u) | mag_of(ax);
}

__device__ __forceinline__ float val_of(int code) {
    const uint32_t m = static_cast<uint32_t>(code & 3);
    const uint32_t lo = __byte_perm(k_lo, 0u, m) & 0xFFu;
    const uint32_t hi = __byte_perm(k_hi, 0u, m) & 0xFFu;
    return h2f(static_cast<uint16_t>(lo | (hi << 8) | (static_cast<uint32_t>(code & 4) << 13)));
}

__device__ __forceinline__ constexpr int k_lo_off(int j, int t4) {
    return 16 * ((j & 7) * 4 + t4) + 8 * (j >> 3);
}

__device__ __forceinline__ constexpr int k_hi_off(int j, int t4) {
    return k_lo_bytes + 8 * ((j & 7) * 4 + t4) + 4 * (j >> 3);
}

__device__ __forceinline__ constexpr int k_scale_off(int j) {
    return k_lo_bytes + k_hi_bytes + 2 * ((j & 7) * 2 + (j >> 3));
}

__device__ __forceinline__ constexpr int v_lo_off(int j, int gid) {
    return 16 * (gid * 4 + ((j & 7) >> 1)) + 4 * ((j & 1) + 2 * (j >> 3));
}

__device__ __forceinline__ constexpr int v_hi_off(int j, int gid) {
    return k_lo_bytes + 8 * (gid * 4 + ((j & 7) >> 1)) + 2 * ((j & 1) + 2 * (j >> 3));
}
}  // namespace tq3

}  // namespace kvf

__device__ __forceinline__ __half2 h2_of(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t u_of(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    return u_of(__hmul2(h2_of(a), h2_of(b)));
}

__device__ __forceinline__ uint32_t vclamp_u(uint32_t s, uint32_t cap2) {
    return u_of(__hmin2(h2_of(s & 0x7FFF7FFFu), h2_of(cap2)));
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint4 ld_blk16(const char* p, uint64_t pol) {
    if constexpr (Global) {
        return l2::ld_kv<E>(p, pol);
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint2 ld_blk8(const char* p, uint64_t pol) {
    if constexpr (Global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint2 v;
        if constexpr (l2::k_hinted<E>) {
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(p), "l"(pol)
                         : "memory");
        } else {
            asm volatile("ld.global.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(p)
                         : "memory");
        }
        return v;
#else
        (void)pol;
        return *reinterpret_cast<const uint2*>(p);
#endif
    } else {
        (void)pol;
        return *reinterpret_cast<const uint2*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ uint32_t ld_blk4(const char* p, uint64_t pol) {
    if constexpr (Global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t v;
        if constexpr (l2::k_hinted<E>) {
            asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                         : "=r"(v)
                         : "l"(p), "l"(pol)
                         : "memory");
        } else {
            asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                         : "=r"(v)
                         : "l"(p)
                         : "memory");
        }
        return v;
#else
        (void)pol;
        return *reinterpret_cast<const uint32_t*>(p);
#endif
    } else {
        (void)pol;
        return *reinterpret_cast<const uint32_t*>(p);
    }
}

template <bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ void load_u4_at(uint32_t* w, const char* p, uint64_t pol) {
    const uint4 v = ld_blk16<Global, E>(p, pol);
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
}

template <int N, bool Global, l2::Evict E = l2::Evict::first>
__device__ __forceinline__ void load_u4_chunks(uint32_t* w, const char* p, int lane, uint64_t pol) {
#pragma unroll
    for (int i = 0; i < N; ++i) load_u4_at<Global, E>(w + 4 * i, p + (N * 16) * lane + 16 * i, pol);
}

__device__ __forceinline__ float amax4(const float (&y)[4]) {
    return fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
}

// IEEE FP16 1024.0 mantissa-OR yields (n - 8); +0.5 offset folds into Qsum/l.
__device__ __forceinline__ void dq4(uint32_t w, uint32_t (&h)[4]) {
    constexpr uint32_t k_ex = 0x64006400u;
    const __half2 sub = h2_of(0x64086408u);
    const __half2 mul = h2_of(0x2C002C00u);
    const __half2 add = h2_of(0xD480D480u);
    uint32_t lo = lop3_and_or(w, 0x000F000Fu, k_ex);
    uint32_t hi = lop3_and_or(w, 0x00F000F0u, k_ex);
    h[0] = u_of(__hsub2(h2_of(lo), sub));
    h[1] = u_of(__hfma2(h2_of(hi), mul, add));
    w >>= 8;
    lo = lop3_and_or(w, 0x000F000Fu, k_ex);
    hi = lop3_and_or(w, 0x00F000F0u, k_ex);
    h[2] = u_of(__hsub2(h2_of(lo), sub));
    h[3] = u_of(__hfma2(h2_of(hi), mul, add));
}

__device__ __forceinline__ void dq_tq4(uint32_t w, uint32_t (&h)[4]) {
    const uint32_t sa = __byte_perm(w, 0u, 0x0020u) & 0x7777u;
    const uint32_t la = __byte_perm(kvf::tq4::k_lo0, kvf::tq4::k_lo1, sa);
    const uint32_t ha = __byte_perm(kvf::tq4::k_hi0, kvf::tq4::k_hi1, sa);
    h[0] = lop3_and_or(w << 12, 0x80008000u, __byte_perm(la, ha, 0x6240u));
    h[1] = lop3_and_or(w << 8, 0x80008000u, __byte_perm(la, ha, 0x7351u));
    const uint32_t sb = __byte_perm(w, 0u, 0x0031u) & 0x7777u;
    const uint32_t lb = __byte_perm(kvf::tq4::k_lo0, kvf::tq4::k_lo1, sb);
    const uint32_t hb = __byte_perm(kvf::tq4::k_hi0, kvf::tq4::k_hi1, sb);
    h[2] = lop3_and_or(w << 4, 0x80008000u, __byte_perm(lb, hb, 0x6240u));
    h[3] = lop3_and_or(w, 0x80008000u, __byte_perm(lb, hb, 0x7351u));
}

__device__ __forceinline__ void dq_tq3_8(uint32_t lo16, uint32_t s_word, int p_base,
                                         uint32_t (&h)[4]) {
    const uint32_t sa = lo16 & 0x3333u;
    const uint32_t sb = (lo16 >> 2) & 0x3333u;
    const uint32_t la = __byte_perm(kvf::tq3::k_lo, 0u, sa);
    const uint32_t ha = __byte_perm(kvf::tq3::k_hi, 0u, sa);
    const uint32_t lb = __byte_perm(kvf::tq3::k_lo, 0u, sb);
    const uint32_t hb = __byte_perm(kvf::tq3::k_hi, 0u, sb);
    h[0] = lop3_and_or(s_word << (15 - p_base), 0x80008000u, __byte_perm(la, ha, 0x5140u));
    h[1] = lop3_and_or(s_word << (14 - p_base), 0x80008000u, __byte_perm(la, ha, 0x7362u));
    h[2] = lop3_and_or(s_word << (13 - p_base), 0x80008000u, __byte_perm(lb, hb, 0x5140u));
    h[3] = lop3_and_or(s_word << (12 - p_base), 0x80008000u, __byte_perm(lb, hb, 0x7362u));
}

__device__ __forceinline__ void dq_tq3_v2(uint32_t lo_a, uint32_t lo_b, uint32_t s_ab, int dt,
                                          uint32_t& out0, uint32_t& out1) {
    const uint32_t b = static_cast<uint32_t>(dt >> 1);
    const uint32_t p = __byte_perm(lo_a, lo_b, 0x0040u + 0x0011u * b) >> (4 * (dt & 1));
    const uint32_t sel = (p & 0x0303u) | ((p << 2) & 0x3030u);
    const uint32_t lo = __byte_perm(kvf::tq3::k_lo, 0u, sel);
    const uint32_t hi = __byte_perm(kvf::tq3::k_hi, 0u, sel);
    out0 = lop3_and_or(s_ab << (15 - 2 * dt), 0x80008000u, __byte_perm(lo, hi, 0x6240u));
    out1 = lop3_and_or(s_ab << (14 - 2 * dt), 0x80008000u, __byte_perm(lo, hi, 0x7351u));
}

// Places E2M1 sign/magnitude directly into FP16 bits [15, 11:9] (= exact value * 2^-14).
__device__ __forceinline__ void e2m1x8(uint32_t w, uint32_t (&h)[4]) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const uint32_t q = w << (12 - 4 * n);
        h[n] = (q & 0x80008000u) | ((q >> 3) & 0x0E000E00u);
    }
}

__device__ __forceinline__ uint32_t sbcast_fp4(uint32_t w, int b) {
    return __byte_perm(w, 0u, 0x0404u | (b << 4) | (b << 12)) >> 1;
}

__device__ __forceinline__ uint32_t i8_lo_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4140u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ uint32_t i8_hi_f16x2(uint32_t w) {
    return u_of(__hsub2(h2_of(__byte_perm(w, 0x64646464u, 0x4342u)), h2_of(0x64806480u)));
}

__device__ __forceinline__ void pack_k4_shfl(uint32_t nibs4, int lane, int j, char* k_blk) {
    const int kk = lane >> 2;
    const int t4 = lane & 3;
    const int base_lane = 8 * kk + (t4 >> 1);
    const int sh_lo = (t4 & 1) * 8;
    const uint32_t q0 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 0) >> sh_lo;
    const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 2) >> sh_lo;
    const uint32_t q2 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 4) >> sh_lo;
    const uint32_t q3 = __shfl_sync(0xFFFFFFFFu, nibs4, base_lane + 6) >> sh_lo;
    if (lane < 16) {
        const uint32_t w = (q0 & 0xFu) | ((q1 & 0xFu) << 4) | ((q2 & 0xFu) << 8) |
                           ((q3 & 0xFu) << 12) | (((q0 >> 4) & 0xFu) << 16) |
                           (((q1 >> 4) & 0xFu) << 20) | (((q2 >> 4) & 0xFu) << 24) |
                           (((q3 >> 4) & 0xFu) << 28);
        reinterpret_cast<uint32_t*>(k_blk)[kvf::i4::k_word(j, kk, t4)] = w;
    }
}

__device__ __forceinline__ void pack_v4_shfl(uint32_t nibs4, int lane, int j, char* v_blk) {
    const uint32_t hi_nibs = __shfl_xor_sync(0xFFFFFFFFu, nibs4, 2);
    if ((lane & 2) == 0) {
        const int d0 = 4 * lane;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint8_t lo = static_cast<uint8_t>((nibs4 >> (4 * e)) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>((hi_nibs >> (4 * e)) & 0xFu);
            v_blk[kvf::i4::v_byte(j, d0 + e)] = static_cast<char>(lo | (hi << 4));
        }
    }
}

__device__ __forceinline__ void pack_ktq3_shfl(uint32_t c4, int lane, int j, char* k_blk) {
    const int kk = (lane >> 2) & 3;
    const int t4 = lane & 3;
    const int base_lane = 8 * kk + (t4 >> 1);
    const int sh_lo = (t4 & 1) * 8;
    const uint32_t q0 = __shfl_sync(0xFFFFFFFFu, c4, base_lane + 0) >> sh_lo;
    const uint32_t q1 = __shfl_sync(0xFFFFFFFFu, c4, base_lane + 2) >> sh_lo;
    const uint32_t q2 = __shfl_sync(0xFFFFFFFFu, c4, base_lane + 4) >> sh_lo;
    const uint32_t q3 = __shfl_sync(0xFFFFFFFFu, c4, base_lane + 6) >> sh_lo;
    const uint16_t lo16 = static_cast<uint16_t>(
        (q0 & 3u) | ((q2 & 3u) << 2) |
        (((q0 >> 4) & 3u) << 4) | (((q2 >> 4) & 3u) << 6) |
        ((q1 & 3u) << 8) | ((q3 & 3u) << 10) |
        (((q1 >> 4) & 3u) << 12) | (((q3 >> 4) & 3u) << 14));
    const uint32_t s_lo4 = ((q0 >> 2) & 1u) | (((q1 >> 2) & 1u) << 1) |
                           (((q2 >> 2) & 1u) << 2) | (((q3 >> 2) & 1u) << 3);
    const uint32_t s_hi4 = ((q0 >> 6) & 1u) | (((q1 >> 6) & 1u) << 1) |
                           (((q2 >> 6) & 1u) << 2) | (((q3 >> 6) & 1u) << 3);
    uint32_t s_all = (lane < 16) ? ((s_lo4 | (s_hi4 << 16)) << (4 * kk)) : 0u;
    s_all |= __shfl_xor_sync(0xFFFFFFFFu, s_all, 4);
    s_all |= __shfl_xor_sync(0xFFFFFFFFu, s_all, 8);
    if (lane < 16) {
        *reinterpret_cast<uint16_t*>(k_blk + kvf::tq3::k_lo_off(j, t4) + 2 * kk) = lo16;
    }
    if (lane < 4) {
        *reinterpret_cast<uint32_t*>(k_blk + kvf::tq3::k_hi_off(j, t4)) = s_all;
    }
}

__device__ __forceinline__ void pack_vtq3_shfl(uint32_t c4, int lane, int j, char* v_blk) {
    const int q = lane >> 3;
    const int gid = lane & 7;
    const int src_base = 8 * q + (gid >> 2);
    const int sh = 4 * (gid & 3);
    const uint32_t c00 = (__shfl_sync(0xFFFFFFFFu, c4, src_base + 0) >> sh) & 7u;
    const uint32_t c01 = (__shfl_sync(0xFFFFFFFFu, c4, src_base + 2) >> sh) & 7u;
    const uint32_t c10 = (__shfl_sync(0xFFFFFFFFu, c4, src_base + 4) >> sh) & 7u;
    const uint32_t c11 = (__shfl_sync(0xFFFFFFFFu, c4, src_base + 6) >> sh) & 7u;
    const uint32_t b_lo = (c00 & 3u) | ((c01 & 3u) << 2) | ((c10 & 3u) << 4) | ((c11 & 3u) << 6);
    const uint32_t b_hi = ((c00 >> 2) & 1u) | (((c01 >> 2) & 1u) << 1) |
                          (((c10 >> 2) & 1u) << 2) | (((c11 >> 2) & 1u) << 3);
    uint32_t w_lo = b_lo << (8 * q);
    uint32_t w_hi = b_hi << (4 * q);
    w_lo |= __shfl_xor_sync(0xFFFFFFFFu, w_lo, 8);
    w_lo |= __shfl_xor_sync(0xFFFFFFFFu, w_lo, 16);
    w_hi |= __shfl_xor_sync(0xFFFFFFFFu, w_hi, 8);
    w_hi |= __shfl_xor_sync(0xFFFFFFFFu, w_hi, 16);
    if (lane < 8) {
        *reinterpret_cast<uint32_t*>(v_blk + kvf::tq3::v_lo_off(j, gid)) = w_lo;
        *reinterpret_cast<uint16_t*>(v_blk + kvf::tq3::v_hi_off(j, gid)) = static_cast<uint16_t>(w_hi);
    }
}

__device__ __forceinline__ void pack_k8_shfl(const float (&y)[4], int lane, int j, char* k_blk) {
    const uint16_t s = kvf::i8::scale_of(warp_reduce_max(amax4(y)));
    const float sf = kvf::h2f(s);
    uint32_t c[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) c[e] = static_cast<uint32_t>(kvf::i8::code_of(y[e], sf) + 128);
    const uint32_t pair0 = c[0] | (c[1] << 8);
    const uint32_t pair1 = c[2] | (c[3] << 8);
    const int ks = lane >> 2;
    const int t4 = lane & 3;
    const int src0 = 4 * ks + (t4 >> 1);
    const uint32_t p0_lo = __shfl_sync(0xFFFFFFFFu, pair0, src0);
    const uint32_t p1_lo = __shfl_sync(0xFFFFFFFFu, pair1, src0);
    const uint32_t p0_hi = __shfl_sync(0xFFFFFFFFu, pair0, src0 + 2);
    const uint32_t p1_hi = __shfl_sync(0xFFFFFFFFu, pair1, src0 + 2);
    const uint32_t lo_w = (t4 & 1) ? p1_lo : p0_lo;
    const uint32_t hi_w = (t4 & 1) ? p1_hi : p0_hi;
    const int d = 16 * ks + 2 * t4;
    *reinterpret_cast<uint32_t*>(k_blk + kvf::i8::k_byte(j, d)) = lo_w | (hi_w << 16);
    if (lane == 0) *reinterpret_cast<uint16_t*>(k_blk + kvf::i8::k_scale_off(j)) = s;
}

__device__ __forceinline__ void copy_k4_slot(const char* src_blk, int js, char* dst_blk, int jd,
                                             int lane) {
    if (lane < 16) {
        const int kk = lane >> 2;
        const int t4 = lane & 3;
        reinterpret_cast<uint32_t*>(dst_blk)[kvf::i4::k_word(jd, kk, t4)] =
            reinterpret_cast<const uint32_t*>(src_blk)[kvf::i4::k_word(js, kk, t4)];
    }
}

__device__ __forceinline__ void copy_v4_slot(const char* src_blk, int js, char* dst_blk, int jd,
                                             int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int pr = lane + 32 * i;
        const int d = 16 * (pr >> 3) + (pr & 7);
        dst_blk[kvf::i4::v_byte(jd, d)] = src_blk[kvf::i4::v_byte(js, d)];
    }
}

__device__ __forceinline__ void pack_v8_shfl(const float (&y)[4], int lane, int j, char* v_blk) {
    const uint16_t s = kvf::i8::scale_of(warp_reduce_max(amax4(y)));
    const float sf = kvf::h2f(s);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d = 4 * lane + e;
        v_blk[kvf::i8::v_byte(j, d)] = static_cast<char>(kvf::i8::code_of(y[e], sf) + 128);
    }
    if (lane == 0) *reinterpret_cast<uint16_t*>(v_blk + kvf::i8::v_scale_off(j)) = s;
}

template <bool IsKey>
__device__ __forceinline__ uint32_t encode_fp4_nibs(const float (&y)[4], int lane, int j,
                                                    char* blk) {
    float a = amax4(y);
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
    const uint8_t b = kvf::f4::scale_of(a);
    const float sf = kvf::f4::scale_val(b);
    uint32_t nibs4 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        nibs4 |= static_cast<uint32_t>(kvf::f4::code_of(y[e], sf)) << (4 * e);
    }
    if ((lane & 3) == 0) {
        blk[IsKey ? kvf::f4::k_scale_off(j, lane >> 2) : kvf::f4::v_scale_off(j, lane >> 2)] =
            static_cast<char>(b);
    }
    return nibs4;
}

}  // namespace seppia::kernels::attn::detail
