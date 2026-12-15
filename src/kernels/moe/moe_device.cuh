#pragma once

#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifndef SEPPIA_MOE_KERNEL_NS
#define SEPPIA_MOE_KERNEL_NS portable
#endif

namespace seppia::kernels::moe::detail {
namespace SEPPIA_MOE_KERNEL_NS {

inline constexpr int k_h = 2304;
inline constexpr int k_i = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_topk = 8;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

template <int kH, int kI, int kExperts>
struct MoeDims {
    static constexpr int k_h = kH;
    static constexpr int k_i = kI;
    static constexpr int k_experts = kExperts;
    static constexpr int k_up_warps = kH / 128;
    static constexpr int k_down_groups = kI / 128;
    static constexpr int k_down_warps = k_down_groups * k_down_par;
    static constexpr int k_split_warps = k_down_groups;
    static constexpr int k_down_tiles = kH / k_tile;
};

// On sm_90+ PDL, memory-clobber loads keep dependent reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_ro_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int load_ro_i32(const int* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_ro_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_rw_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t q5k_hi_bit(uint32_t vh, int sub) {
    return ((sub <= 4) ? (vh << (4 - sub)) : (vh >> (sub - 4))) & 0x10101010u;
}

__device__ __forceinline__ uint32_t q6k_hi2_bits(uint32_t qh, int q_idx) {
    return ((q_idx <= 2) ? (qh << (4 - 2 * q_idx)) : (qh >> 2)) & 0x30303030u;
}

constexpr bool is_kquant_fast_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
           fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k;
}

template <ExpertFormat k_fmt>
inline constexpr bool k_q8_needs_sum =
    (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k);

__device__ __forceinline__ void decode_kquant_dm_scales(uint4 hdr, int g, float& d0, float& d1,
                                                        float& mn0, float& mn1) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
    if (g < 2) {
        const int sh = 16 * g;
        sc0 = (hdr.y >> sh) & 63u;
        sc1 = (hdr.y >> (sh + 8)) & 63u;
        m0 = (hdr.z >> sh) & 63u;
        m1 = (hdr.z >> (sh + 8)) & 63u;
    } else {
        const int sh = 16 * (g - 2);
        sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
        sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
        m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
        m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
    }
    d0 = dm.x * static_cast<float>(sc0);
    d1 = dm.x * static_cast<float>(sc1);
    mn0 = dm.y * static_cast<float>(m0);
    mn1 = dm.y * static_cast<float>(m1);
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// 4 packed E2M1 nibbles -> 4 scaled E4M3 bytes via 1 prmt.b32 magnitude LUT + sign scatter.
__device__ __forceinline__ uint32_t e2m1x4_lut_e4m3x4(uint32_t u16, uint32_t lut_lo,
                                                      uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t s = prmt(u16, 0u, 0x1100u);
    return mag | ((s << 4) & 0x00800080u) | (s & 0x80008000u);
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 e4m3, b=2x4 e4m3.
__device__ __forceinline__ void mma_m16n8k32_e4m3_z(float (&d)[4], const uint32_t (&a)[4],
                                                    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const float z = 0.0f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
#else
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_acc(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Positive E4M3 byte (0x00..0x7E) -> exact FP32 on INT32/FP32 pipes (zero HMUL2/HADD2/subnormals).
__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    const float norm = __uint_as_float((u << 20) + 0x3C000000u);
    const float sub = __uint_as_float(0x3C800000u | (u << 20)) - __uint_as_float(0x3C800000u);
    return u >= 8u ? norm : sub;
}

// |t| <= 128*127*120 = 1,950,720 < 2^22: adding 0x4B400000 (1.5*2^23) is bit-exact via IADD3+FADD (no XU I2FP).
__device__ __forceinline__ float s32_to_f32_fast(int32_t t) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(t)) - 12582912.0f;
}

// m*r in [0, 120]: FFMA(m, r, 1.5*2^23) rounds-to-nearest-even into byte 0; prmt packs without XU F2I.
__device__ __forceinline__ uint32_t e2m1_lut_u8x4(float m0, float m1, float m2, float m3,
                                                  float r) {
    const uint32_t u0 = __float_as_uint(fmaf(m0, r, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(m1, r, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(m2, r, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(m3, r, 12582912.0f));
    return prmt(prmt(u0, u1, 0x0040u), prmt(u2, u3, 0x0040u), 0x5410u);
}

__device__ __forceinline__ float rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t max_u8x4(uint32_t x) {
    const uint32_t a = max(x & 0xFFu, (x >> 8) & 0xFFu);
    const uint32_t b = max((x >> 16) & 0xFFu, x >> 24);
    return max(a, b);
}

// 4 packed E2M1 nibbles -> 4 s8 via magnitude prmt LUT + borrow-free two's-complement negate (mag in [0,120]).
__device__ __forceinline__ uint32_t e2m1x4_lut_s8x4(uint32_t u16, uint32_t lut_lo,
                                                    uint32_t lut_hi) {
    const uint32_t mag = prmt(lut_lo, lut_hi, u16 & 0x7777u);
    const uint32_t neg = (0x80808080u - mag) ^ 0x80808080u;
    const uint32_t smask = prmt(0x0000FF00u, 0u, (u16 >> 3) & 0x1111u);
    return (mag & ~smask) | (neg & smask);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8_z(int32_t (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
}

#if SEPPIA_HAS_BLACKWELL_CVT
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, uint32_t (&h)[4]) {
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
}
#endif

struct Nvfp4Lut {
    uint32_t l0;
    uint32_t l1;
    uint32_t h0;
    uint32_t h1;
};

__device__ __forceinline__ Nvfp4Lut make_nvfp4_lut(float s, float f) {
    const float a = s * f;
    const float b = (1.5f * s) * f;
    const uint32_t w0 = pack_bf16x2(0.0f, 0.5f * a);
    const uint32_t w1 = pack_bf16x2(a, b);
    const uint32_t w2 = pack_bf16x2(2.0f * a, 2.0f * b);
    const uint32_t w3 = pack_bf16x2(4.0f * a, 4.0f * b);
    return Nvfp4Lut{prmt(w0, w1, 0x6420), prmt(w2, w3, 0x6420),
                    prmt(w0, w1, 0x7531), prmt(w2, w3, 0x7531)};
}

// Masking to 0x77777777 prevents prmt sign-extension; sign nibbles XOR bit 15 of BF16 high bytes.
__device__ __forceinline__ void lut_word(uint32_t w, const Nvfp4Lut& t, uint32_t* o) {
    const uint32_t sel = w & 0x77777777u;
    const uint32_t lo03 = prmt(t.l0, t.l1, sel);
    const uint32_t lo47 = prmt(t.l0, t.l1, sel >> 16);
    uint32_t hi03 = prmt(t.h0, t.h1, sel);
    uint32_t hi47 = prmt(t.h0, t.h1, sel >> 16);
    const uint32_t x03 = prmt(w, 0u, 0x1100);
    const uint32_t x47 = prmt(w, 0u, 0x3322);
    hi03 ^= ((x03 << 4) & 0x00800080u) | (x03 & 0x80008000u);
    hi47 ^= ((x47 << 4) & 0x00800080u) | (x47 & 0x80008000u);
    o[0] = prmt(lo03, hi03, 0x5140);
    o[1] = prmt(lo03, hi03, 0x7362);
    o[2] = prmt(lo47, hi47, 0x5140);
    o[3] = prmt(lo47, hi47, 0x7362);
}

inline constexpr int k_fast_nvfp4 = 0;
inline constexpr int k_fast_mxfp8 = 1;
inline constexpr int k_fast_fp8_block = 2;

constexpr bool is_fast_expert_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::nvfp4 || fmt == ExpertFormat::mxfp8 ||
           fmt == ExpertFormat::fp8_block;
}

template <class Fn>
inline void dispatch_fast_fmt(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::nvfp4:
            fn(std::integral_constant<int, k_fast_nvfp4>{});
            return;
        case ExpertFormat::mxfp8:
            fn(std::integral_constant<int, k_fast_mxfp8>{});
            return;
        case ExpertFormat::fp8_block:
            fn(std::integral_constant<int, k_fast_fp8_block>{});
            return;
        default:
            SEPPIA_UNREACHABLE();
    }
}

template <int k_fmt>
struct FastChunk;

template <>
struct FastChunk<0> {
    uint4 q;
    uint16_t s;
};

template <>
struct FastChunk<1> {
    uint4 q0;
    uint4 q1;
    uint8_t s;
};

template <>
struct FastChunk<2> {
    uint4 q0;
    uint4 q1;
    float s;
};

template <int k_fmt>
struct FastLayout {
    static_assert(k_fmt == 0 || k_fmt == 1 || k_fmt == 2);
    __host__ __device__ static constexpr int code_bytes(int k) { return k_fmt == 0 ? k / 2 : k; }
    __host__ __device__ static constexpr int scale_bytes(int k) {
        if constexpr (k_fmt == 0) return k / 16;
        if constexpr (k_fmt == 1) return k / 32;
        return (k >> 7) * 4;
    }
    __device__ __forceinline__ static const uint8_t* scale_row_ptr(const uint8_t* ws,
                                                                   std::size_t global_row, int k) {
        if constexpr (k_fmt == 2) {
            return ws + (global_row >> 7) * static_cast<std::size_t>(scale_bytes(k));
        } else {
            return ws + global_row * static_cast<std::size_t>(scale_bytes(k));
        }
    }
};

template <int k_fmt, l2::Evict E>
__device__ __forceinline__ FastChunk<k_fmt> load_fast_chunk(const uint8_t* codes,
                                                            const uint8_t* scales, int c,
                                                            uint64_t pol) {
    FastChunk<k_fmt> ch;
    if constexpr (k_fmt == 0) {
        ch.q = l2::ld_stream_256b<E>(codes + 16 * c, pol);
        ch.s = l2::ld_u16_hinted<E>(scales + 2 * c, pol);
    } else if constexpr (k_fmt == 1) {
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = l2::ld_u8_hinted<E>(scales + c, pol);
    } else {
        static_assert(k_fmt == 2);
        ch.q0 = l2::ld_stream_256b<E>(codes + 32 * c, pol);
        ch.q1 = l2::ld_stream_256b<E>(codes + 32 * c + 16, pol);
        ch.s = load_ro_f32(reinterpret_cast<const float*>(scales) + (c >> 2));
    }
    return ch;
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(s ? (static_cast<uint32_t>(s) << 23) : 0x00400000u);
}

__device__ __forceinline__ __nv_bfloat162 mxfp8_scale_bf16x2(uint8_t s) {
    return __bfloat162bfloat162(__ushort_as_bfloat16(
        s ? static_cast<uint16_t>(static_cast<uint32_t>(s) << 7) : static_cast<uint16_t>(0x0040u)));
}

template <bool k_apply_factor = true>
__device__ __forceinline__ void decode_fast_chunk(const FastChunk<0>& ch, float factor,
                                                  uint32_t (&o)[16]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    const uint32_t s2 = fp8x::e4m3x2_to_f16x2(ch.s);
    const __half2 sc = *reinterpret_cast<const __half2*>(&s2);
    const __half2 slo = __low2half2(sc);
    const __half2 shi = __high2half2(sc);
    const uint32_t words[4] = {ch.q.x, ch.q.y, ch.q.z, ch.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t h[4];
        f16x2_from_e2m1x4(words[w], h);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __half2 cs = __hmul2(*reinterpret_cast<const __half2*>(&h[b]), w < 2 ? slo : shi);
            const float2 v = __half22float2(cs);
            if constexpr (k_apply_factor) {
                o[4 * w + b] = pack_bf16x2(v.x * factor, v.y * factor);
            } else {
                o[4 * w + b] = pack_bf16x2(v.x, v.y);
            }
        }
    }
#else
    const float f = k_apply_factor ? factor : 1.0f;
    const float2 sf = fp8x::e4m3x2_to_f32x2(ch.s);
    const Nvfp4Lut tlo = make_nvfp4_lut(sf.x, f);
    const Nvfp4Lut thi = make_nvfp4_lut(sf.y, f);
    lut_word(ch.q.x, tlo, o);
    lut_word(ch.q.y, tlo, o + 4);
    lut_word(ch.q.z, thi, o + 8);
    lut_word(ch.q.w, thi, o + 12);
#endif
}

__device__ __forceinline__ uint32_t mxfp8_pair_bf16x2(uint32_t u32, uint32_t sel,
                                                      __nv_bfloat162 sc2) {
    const uint32_t b = fp8x::e4m3x2_to_bf16x2((sel == 0x4140u) ? (u32 & 0xFFFFu) : (u32 >> 16));
    const __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), sc2);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void decode_fast_chunk(const FastChunk<1>& ch, float,
                                                  uint32_t (&o)[16]) {
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    const __nv_bfloat162 sc2 = mxfp8_scale_bf16x2(ch.s);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        o[2 * w + 0] = mxfp8_pair_bf16x2(words[w], 0x4140u, sc2);
        o[2 * w + 1] = mxfp8_pair_bf16x2(words[w], 0x4342u, sc2);
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk(const uint16_t* xptr, uint32_t (&x)[16]) {
    const auto* xp = reinterpret_cast<const uint8_t*>(xptr);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 q = k_dep ? pdl_load_dep_u4(xp + 16 * v) : load_ro_u4(xp + 16 * v);
        x[4 * v + 0] = q.x;
        x[4 * v + 1] = q.y;
        x[4 * v + 2] = q.z;
        x[4 * v + 3] = q.w;
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk_or_zero(const uint16_t* xrow, int c, uint32_t (&x)[16]) {
    if (xrow != nullptr) {
        load_x_chunk<k_dep>(xrow + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_fmt>
__device__ __forceinline__ void mma_fast_chunks(const FastChunk<k_fmt>& r0,
                                                const FastChunk<k_fmt>& r1, float factor,
                                                const uint32_t (&x)[16], float (&d)[4]) {
    if constexpr (k_fmt == 0) {
#if SEPPIA_HAS_BLACKWELL_CVT
        uint32_t a[16];
        uint32_t b[16];
        decode_fast_chunk<false>(r0, 1.0f, a);
        decode_fast_chunk<false>(r1, 1.0f, b);
        float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1]};
            mma_m16n8k16_bf16(ld, am, x[2 * i], x[2 * i + 1]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = fmaf(ld[i], factor, d[i]);
#else
        const float2 sf0 = fp8x::e4m3x2_to_f32x2(r0.s);
        const float2 sf1 = fp8x::e4m3x2_to_f32x2(r1.s);
        auto step_word = [&](uint32_t w0, uint32_t w1, const Nvfp4Lut& t0, const Nvfp4Lut& t1,
                             int xbase) {
            uint32_t a[4];
            uint32_t b[4];
            lut_word(w0, t0, a);
            lut_word(w1, t1, b);
            const uint32_t am0[4] = {a[0], b[0], a[1], b[1]};
            mma_m16n8k16_bf16(d, am0, x[xbase + 0], x[xbase + 1]);
            const uint32_t am1[4] = {a[2], b[2], a[3], b[3]};
            mma_m16n8k16_bf16(d, am1, x[xbase + 2], x[xbase + 3]);
        };
        const Nvfp4Lut t0_lo = make_nvfp4_lut(sf0.x, factor);
        const Nvfp4Lut t1_lo = make_nvfp4_lut(sf1.x, factor);
        step_word(r0.q.x, r1.q.x, t0_lo, t1_lo, 0);
        step_word(r0.q.y, r1.q.y, t0_lo, t1_lo, 4);
        const Nvfp4Lut t0_hi = make_nvfp4_lut(sf0.y, factor);
        const Nvfp4Lut t1_hi = make_nvfp4_lut(sf1.y, factor);
        step_word(r0.q.z, r1.q.z, t0_hi, t1_hi, 8);
        step_word(r0.q.w, r1.q.w, t0_hi, t1_hi, 12);
#endif
    } else if constexpr (k_fmt == 1) {
        const uint32_t w0[8] = {r0.q0.x, r0.q0.y, r0.q0.z, r0.q0.w,
                                r0.q1.x, r0.q1.y, r0.q1.z, r0.q1.w};
        const uint32_t w1[8] = {r1.q0.x, r1.q0.y, r1.q0.z, r1.q0.w,
                                r1.q1.x, r1.q1.y, r1.q1.z, r1.q1.w};
        const __nv_bfloat162 sc0 = mxfp8_scale_bf16x2(r0.s);
        const __nv_bfloat162 sc1 = mxfp8_scale_bf16x2(r1.s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {
                mxfp8_pair_bf16x2(w0[i], 0x4140u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4140u, sc1),
                mxfp8_pair_bf16x2(w0[i], 0x4342u, sc0), mxfp8_pair_bf16x2(w1[i], 0x4342u, sc1),
            };
            mma_m16n8k16_bf16(d, am, x[2 * i], x[2 * i + 1]);
        }
    } else {
        static_assert(k_fmt == 2);
        const uint32_t w0[8] = {r0.q0.x, r0.q0.y, r0.q0.z, r0.q0.w,
                                r0.q1.x, r0.q1.y, r0.q1.z, r0.q1.w};
        const uint32_t w1[8] = {r1.q0.x, r1.q0.y, r1.q0.z, r1.q0.w,
                                r1.q1.x, r1.q1.y, r1.q1.z, r1.q1.w};
        float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {
                fp8x::e4m3x2_to_bf16x2(w0[i] & 0xFFFFu), fp8x::e4m3x2_to_bf16x2(w1[i] & 0xFFFFu),
                fp8x::e4m3x2_to_bf16x2(w0[i] >> 16), fp8x::e4m3x2_to_bf16x2(w1[i] >> 16),
            };
            mma_m16n8k16_bf16(ld, am, x[2 * i], x[2 * i + 1]);
        }
        d[0] = fmaf(ld[0], r0.s, d[0]);
        d[1] = fmaf(ld[1], r0.s, d[1]);
        d[2] = fmaf(ld[2], r1.s, d[2]);
        d[3] = fmaf(ld[3], r1.s, d[3]);
    }
}

__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

template <bool k_softcap = true>
__device__ __forceinline__ float swiglu_act(float gate_f32, float up_f32) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    const float sig = 1.0f / (1.0f + expf(-gate));
    if constexpr (k_softcap) {
        return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
    } else {
        return __fmul_rn(__fmul_rn(gate, sig), up);
    }
}

__host__ __device__ constexpr int expert_block_qk(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::nvfp4:  return 16;
        case ExpertFormat::mxfp8:  return 32;
        case ExpertFormat::bf16:      return 1;
        case ExpertFormat::fp8:       return 1;
        case ExpertFormat::fp8_block: return 128;
        case ExpertFormat::int8:      return 1;
        case ExpertFormat::q4_0:   return 32;
        case ExpertFormat::q5_0:   return 32;
        case ExpertFormat::q8_0:   return 32;
        case ExpertFormat::q2_k:   return 256;
        case ExpertFormat::q3_k:   return 256;
        case ExpertFormat::q4_k:   return 256;
        case ExpertFormat::q5_k:   return 256;
        case ExpertFormat::q6_k:   return 256;
        case ExpertFormat::iq4_nl: return 32;
        case ExpertFormat::iq4_xs: return 256;
        case ExpertFormat::mxfp4:  return 32;
        case ExpertFormat::exl3:   return 128;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case ExpertFormat::nvfp4:  return c / 2;
        case ExpertFormat::mxfp8:  return c;
        case ExpertFormat::bf16:      return c * 2;
        case ExpertFormat::fp8:       return c;
        case ExpertFormat::fp8_block: return c;
        case ExpertFormat::int8:      return c;
        case ExpertFormat::q4_0:   return (c / 32) * sizeof(BlockQ4_0);
        case ExpertFormat::q5_0:   return (c / 32) * sizeof(BlockQ5_0);
        case ExpertFormat::q8_0:   return (c / 32) * sizeof(BlockQ8_0);
        case ExpertFormat::q2_k:   return (c / 256) * sizeof(BlockQ2_K);
        case ExpertFormat::q3_k:   return (c / 256) * sizeof(BlockQ3_K);
        case ExpertFormat::q4_k:   return (c / 256) * sizeof(BlockQ4_K);
        case ExpertFormat::q5_k:   return (c / 256) * sizeof(BlockQ5_K);
        case ExpertFormat::q6_k:   return (c / 256) * sizeof(BlockQ6_K);
        case ExpertFormat::iq4_nl: return (c / 32) * sizeof(BlockIQ4_NL);
        case ExpertFormat::iq4_xs: return (c / 256) * sizeof(BlockIQ4_XS);
        case ExpertFormat::mxfp4:  return (c / 32) * sizeof(BlockMXFP4);
        case ExpertFormat::exl3:   return 0;
    }
    return 0;
}

__device__ __forceinline__ void decode_iq4_chunk32(const uint8_t* qs, float scale,
                                                   uint32_t (&out_bf16x2)[16]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q4 = load_u32_unaligned(qs + 4 * j);
        const uint32_t lo = static_cast<uint32_t>(iq4nl_decode4_nibbles(q4 & 0x0F0F0F0Fu));
        const uint32_t hi = static_cast<uint32_t>(iq4nl_decode4_nibbles((q4 >> 4) & 0x0F0F0F0Fu));
        out_bf16x2[2 * j] = pack_bf16x2(scale * static_cast<float>(static_cast<int8_t>(lo)),
                                        scale * static_cast<float>(static_cast<int8_t>(lo >> 8)));
        out_bf16x2[2 * j + 1] = pack_bf16x2(scale * static_cast<float>(static_cast<int8_t>(lo >> 16)),
                                            scale * static_cast<float>(static_cast<int8_t>(lo >> 24)));
        out_bf16x2[8 + 2 * j] = pack_bf16x2(scale * static_cast<float>(static_cast<int8_t>(hi)),
                                            scale * static_cast<float>(static_cast<int8_t>(hi >> 8)));
        out_bf16x2[8 + 2 * j + 1] =
            pack_bf16x2(scale * static_cast<float>(static_cast<int8_t>(hi >> 16)),
                        scale * static_cast<float>(static_cast<int8_t>(hi >> 24)));
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_row_chunk32(const uint8_t* row_data, const void* scales,
                                                   const float* factors, int expert_idx,
                                                   std::size_t global_row, int k_cols, int chunk32,
                                                   uint32_t (&out_bf16x2)[16]) {
    if constexpr (k_fmt == ExpertFormat::nvfp4) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 16);
        FastChunk<0> ch;
        ch.q = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 16);
        ch.s = load_u16_unaligned(sc_row + static_cast<std::size_t>(chunk32) * 2);
        decode_fast_chunk(ch, factors[expert_idx], out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::mxfp8) {
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             global_row * static_cast<std::size_t>(k_cols / 32);
        FastChunk<1> ch;
        ch.q0 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        ch.q1 = *reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32 + 16);
        ch.s = sc_row[chunk32];
        decode_fast_chunk(ch, 1.0f, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::bf16) {
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 q = src[i];
            out_bf16x2[4 * i + 0] = q.x;
            out_bf16x2[4 * i + 1] = q.y;
            out_bf16x2[4 * i + 2] = q.z;
            out_bf16x2[4 * i + 3] = q.w;
        }
    } else if constexpr (k_fmt == ExpertFormat::fp8 || k_fmt == ExpertFormat::fp8_block) {
        const float sc =
            (k_fmt == ExpertFormat::fp8_block)
                ? static_cast<const float*>(scales)[(global_row >> 7) *
                                                        static_cast<std::size_t>(k_cols >> 7) +
                                                    static_cast<std::size_t>(chunk32 >> 2)]
                : (scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f);
        const auto* src = reinterpret_cast<const uint4*>(row_data + static_cast<std::size_t>(chunk32) * 32);
        const uint4 q0 = src[0];
        const uint4 q1 = src[1];
        const uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float2 lo = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
            const float2 hi = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
            out_bf16x2[2 * w + 0] = pack_bf16x2(lo.x * sc, lo.y * sc);
            out_bf16x2[2 * w + 1] = pack_bf16x2(hi.x * sc, hi.y * sc);
        }
    } else if constexpr (k_fmt == ExpertFormat::int8) {
        const float sc = scales != nullptr ? static_cast<const float*>(scales)[global_row] : 1.0f;
        const auto* src = reinterpret_cast<const int8_t*>(row_data + static_cast<std::size_t>(chunk32) * 32);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(static_cast<float>(src[2 * i]) * sc,
                                        static_cast<float>(src[2 * i + 1]) * sc);
        }
    } else if constexpr (k_fmt == ExpertFormat::iq4_nl) {
        const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32) * sizeof(BlockIQ4_NL);
        decode_iq4_chunk32(blk + 2, quant_f16_to_f32(load_u16_unaligned(blk)), out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int sb = chunk32 >> 3;
        const int ib = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        const float d = quant_f16_to_f32(load_u16_unaligned(blk));
        const uint16_t scales_h = load_u16_unaligned(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        decode_iq4_chunk32(blk + 8 + ib * 16, d * static_cast<float>(ls - 32), out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::q2_k) {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ2_K);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 80));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(blk + 82));
        const uint8_t sc0 = blk[2 * sub + 0];
        const uint8_t sc1 = blk[2 * sub + 1];
        const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
        const float ml0 = -dmin * static_cast<float>(sc0 >> 4);
        const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
        const float ml1 = -dmin * static_cast<float>(sc1 >> 4);
        const uint8_t* q = blk + 16 + half * 32;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float dl = (i < 8) ? dl0 : dl1;
            const float ml = (i < 8) ? ml0 : ml1;
            const uint32_t qpair = load_u16_unaligned(q + 2 * i);
            const int q0 = static_cast<int>((qpair >> shift) & 3u);
            const int q1 = static_cast<int>((qpair >> (shift + 8)) & 3u);
            out_bf16x2[i] = pack_bf16x2(fmaf(dl, static_cast<float>(q0), ml),
                                        fmaf(dl, static_cast<float>(q1), ml));
        }
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ3_K);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
        const uint8_t m_bit = static_cast<uint8_t>(1u << sub);
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 108));
        const float ds0 = d * static_cast<float>(q3_k_scale_at(blk + 96, 2 * sub + 0));
        const float ds1 = d * static_cast<float>(q3_k_scale_at(blk + 96, 2 * sub + 1));
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32 + half * 32;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float ds = (i < 8) ? ds0 : ds1;
            const int q0 =
                static_cast<int>((q[2 * i] >> shift) & 3u) - ((hm[2 * i] & m_bit) ? 0 : 4);
            const int q1 =
                static_cast<int>((q[2 * i + 1] >> shift) & 3u) - ((hm[2 * i + 1] & m_bit) ? 0 : 4);
            out_bf16x2[i] = pack_bf16x2(ds * static_cast<float>(q0), ds * static_cast<float>(q1));
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k) {
        constexpr bool k_q5 = (k_fmt == ExpertFormat::q5_k);
        const int sb = chunk32 >> 3, sub = chunk32 & 7;
        const uint8_t* blk =
            row_data + static_cast<std::size_t>(sb) * (k_q5 ? sizeof(BlockQ5_K) : sizeof(BlockQ4_K));
        uint8_t sc = 0, m = 0;
        decode_k4_scale_min(sub, blk + 4, sc, m);
        const float d_sub = quant_f16_to_f32(load_u16_unaligned(blk)) * static_cast<float>(sc);
        const float neg_m = -quant_f16_to_f32(load_u16_unaligned(blk + 2)) * static_cast<float>(m);
        const uint8_t* ql = blk + (k_q5 ? 48 : 16) + (sub >> 1) * 32;
        const int nib_sh = (sub & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t qpair = load_u16_unaligned(ql + 2 * i);
            int q0 = static_cast<int>((qpair >> nib_sh) & 0x0Fu);
            int q1 = static_cast<int>((qpair >> (nib_sh + 8)) & 0x0Fu);
            if constexpr (k_q5) {
                const uint32_t hpair = load_u16_unaligned(blk + 16 + 2 * i);
                if (((hpair >> sub) & 1u) != 0u) q0 += 16;
                if (((hpair >> (sub + 8)) & 1u) != 0u) q1 += 16;
            }
            out_bf16x2[i] = pack_bf16x2(fmaf(d_sub, static_cast<float>(q0), neg_m),
                                        fmaf(d_sub, static_cast<float>(q1), neg_m));
        }
    } else if constexpr (k_fmt == ExpertFormat::q6_k) {
        const int sb = chunk32 >> 3;
        const int sub = chunk32 & 7;
        const uint8_t* blk = row_data + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const int half = sub >> 2;
        const int q_idx = sub & 3;
        const uint8_t* ql = blk + half * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + half * 32;
        const auto* sc_base = reinterpret_cast<const int8_t*>(blk + 192) + half * 8 + q_idx * 2;
        const float d = quant_f16_to_f32(load_u16_unaligned(blk + 208));
        const float ds0 = d * static_cast<float>(sc_base[0]);
        const float ds1 = d * static_cast<float>(sc_base[1]);
        const bool hi_nib = q_idx >= 2;
        const int qh_shift = q_idx * 2;
        auto val_at = [&](int l, float ds) -> float {
            const uint8_t lo4 = hi_nib ? static_cast<uint8_t>(ql[l] >> 4)
                                       : static_cast<uint8_t>(ql[l] & 0x0Fu);
            const uint8_t hi2 = static_cast<uint8_t>((qh[l] >> qh_shift) & 3u);
            return ds * static_cast<float>(static_cast<int>(lo4 | (hi2 << 4)) - 32);
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float ds = (i < 8) ? ds0 : ds1;
            out_bf16x2[i] = pack_bf16x2(val_at(2 * i, ds), val_at(2 * i + 1, ds));
        }
    } else {
        float vals[32];
        auto dq32 = [&](auto tag) {
            using B = decltype(tag);
            dequant_block(load_block_unaligned<B>(row_data, static_cast<std::size_t>(chunk32)), vals);
        };
        if constexpr (k_fmt == ExpertFormat::q4_0) dq32(BlockQ4_0{});
        else if constexpr (k_fmt == ExpertFormat::q5_0) dq32(BlockQ5_0{});
        else if constexpr (k_fmt == ExpertFormat::q8_0) dq32(BlockQ8_0{});
        else if constexpr (k_fmt == ExpertFormat::mxfp4) dq32(BlockMXFP4{});
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            out_bf16x2[i] = pack_bf16x2(vals[2 * i], vals[2 * i + 1]);
        }
    }
}

__device__ __forceinline__ uint32_t iq4_lo_to_s8x4(uint32_t q32) {
    const uint32_t p = (q32 & 0x000F000Fu) | ((q32 >> 4) & 0x00F000F0u);
    return iq4nl_sel_to_s8x4(__byte_perm(p, 0u, 0x4420u));
}

__device__ __forceinline__ uint32_t iq4_hi_to_s8x4(uint32_t q32) {
    const uint32_t p = ((q32 >> 4) & 0x000F000Fu) | ((q32 >> 8) & 0x00F000F0u);
    return iq4nl_sel_to_s8x4(__byte_perm(p, 0u, 0x4420u));
}

__device__ __forceinline__ void decode_q4k_subblock(const uint4& h, int sidx, float2 dm,
                                                    float& d_out, float& mn_out) {
    uint32_t sc = 0u;
    uint32_t mn = 0u;
    if (sidx < 4) {
        const int sh = 8 * sidx;
        sc = (h.y >> sh) & 63u;
        mn = (h.z >> sh) & 63u;
    } else {
        const int sh = 8 * (sidx - 4);
        sc = ((h.w >> sh) & 0x0Fu) | (((h.y >> (sh + 6)) & 3u) << 4);
        mn = ((h.w >> (sh + 4)) & 0x0Fu) | (((h.z >> (sh + 6)) & 3u) << 4);
    }
    d_out = dm.x * static_cast<float>(sc);
    mn_out = dm.y * static_cast<float>(mn);
}

__device__ __forceinline__ float decode_iq4xs_subblock(uint32_t hy, uint32_t sh, float d_sup,
                                                       int sidx) {
    const int ls =
        static_cast<int>(((hy >> (4 * sidx)) & 0x0Fu) | (((sh >> (2 * sidx)) & 3u) << 4));
    return d_sup * static_cast<float>(ls - 32);
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_s8tc_row_chunk32(const uint8_t* codes, int expert_idx,
                                                        int local_row, int rows_per_expert,
                                                        int k_cols, int chunk32,
                                                        uint32_t (&out_bf16x2)[16]) {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    const int n_rt = rows_per_expert >> 4;
    const int n_sb = k_cols >> 8;
    const int rt = local_row >> 4;
    const int r_in_tile = local_row & 15;
    const int gid = r_in_tile & 7;
    const bool hi_row = (r_in_tile >= 8);
    const int sb = chunk32 >> 3;
    const int sub = chunk32 & 7;
    const std::size_t tile_idx =
        (static_cast<std::size_t>(expert_idx) * static_cast<std::size_t>(n_rt) +
         static_cast<std::size_t>(rt)) *
            static_cast<std::size_t>(n_sb) +
        static_cast<std::size_t>(sb);

    const auto* tile = reinterpret_cast<const MoeS8tcTile<k_fmt>*>(codes) + tile_idx;
    float d_sub = 0.0f;
    float mn_sub = 0.0f;
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const S8tcU32x2 hdr = tile->hdr[r_in_tile];
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        d_sub = decode_iq4xs_subblock(hdr.y, hdr.x >> 16, d, sub);
    } else {
        const S8tcU32x4 hdr = tile->hdr[r_in_tile];
        const uint4 h4 = make_uint4(hdr.x, hdr.y, hdr.z, hdr.w);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
        decode_q4k_subblock(h4, sub, dm, d_sub, mn_sub);
    }
    auto unpack4 = [&](uint32_t w, uint32_t* dst) {
        auto val = [&](int sh) -> float {
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                return d_sub * static_cast<float>(static_cast<int8_t>(w >> sh));
            } else {
                return fmaf(d_sub, static_cast<float>((w >> sh) & 0xFFu), -mn_sub);
            }
        };
        dst[0] = pack_bf16x2(val(0), val(8));
        dst[1] = pack_bf16x2(val(16), val(24));
    };
#pragma unroll
    for (int gth = 0; gth < 4; ++gth) {
        const S8tcU32x2 lp = moe_s8tc_ql_sub(tile->ql, sub, gid * 4 + gth);
        const uint32_t q4 = hi_row ? lp.y : lp.x;
        const uint32_t lo =
            (k_fmt == ExpertFormat::iq4_xs) ? iq4_lo_to_s8x4(q4) : (q4 & 0x0F0F0F0Fu);
        const uint32_t hi =
            (k_fmt == ExpertFormat::iq4_xs) ? iq4_hi_to_s8x4(q4) : ((q4 >> 4) & 0x0F0F0F0Fu);
        unpack4(lo, out_bf16x2 + 2 * gth);
        unpack4(hi, out_bf16x2 + 8 + 2 * gth);
    }
}

__device__ __forceinline__ float conv4_residual(float4 cw, float v3, float v2, float v1, float v0) {
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
    float acc = __fmul_rn(cw.x, v3);
    acc = __fadd_rn(acc, __fmul_rn(cw.y, v2));
    acc = __fadd_rn(acc, __fmul_rn(cw.z, v1));
    acc = __fadd_rn(acc, __fmul_rn(cw.w, v0));
    return __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
}

template <bool k_split, int kI = k_i>
__device__ __forceinline__ void up_row_pair(int e, int tile, int g, std::size_t& row0,
                                            std::size_t& row1) {
    constexpr int k_r = 2 * kI;
    row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                   : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
    row1 = k_split ? (row0 + kI) : (row0 + 8);
}

template <bool k_loop, class Fn>
__device__ __forceinline__ void for_each_unique_slot(const int32_t* __restrict__ idx, int nslots,
                                                     int lo, int hi, Fn&& fn) {
    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
        }
    }
}

template <int kI = k_i>
__device__ __forceinline__ const uint16_t* xrow_for_mask(
    const uint16_t* act, uint64_t mask, int g, int m) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    return kmask != 0u
               ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI)
               : nullptr;
}

template <bool k_dep = false, int kI = k_i>
__device__ __forceinline__ void load_act_chunk_or_zero(const uint16_t* act, uint64_t mask, int g,
                                                       int m, int c, uint32_t (&x)[16]) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    if (kmask != 0u) {
        load_x_chunk<k_dep>(
            act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_warps, bool k_split, int kI = k_i, bool k_softcap = true>
__device__ __forceinline__ void store_up_tile(int warp, int lane, int g, int t, int tile, int m,
                                              uint64_t mask, const float (&d)[4],
                                              float (&red)[k_warps][32][4],
                                              float (&tile_out)[k_tile][k_max_m + 1],
                                              uint16_t* __restrict__ out,
                                              const float2* __restrict__ delta_gu = nullptr) {
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_warps; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
    tile_out[g][2 * t] = s[0];
    tile_out[g][2 * t + 1] = s[1];
    tile_out[g + 8][2 * t] = s[2];
    tile_out[g + 8][2 * t + 1] = s[3];
    __syncwarp();
    for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
        const int p = idx2 & 7;
        const int n = idx2 >> 3;
        uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
        if (kmask != 0u) {
            const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
            const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
            if (delta_gu == nullptr) {
                const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
                }
            } else {
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    const std::size_t oi =
                        (static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p;
                    const float2 dg = delta_gu[oi];
                    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate + dg.x, up + dg.y));
                }
            }
        }
    }
}

__device__ __forceinline__ float dot_bf16x2_16(const uint32_t (&a)[16],
                                               const uint32_t (&b)[16]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc = fmaf(bf16_lo_to_f32(a[i]), bf16_lo_to_f32(b[i]), acc);
        acc = fmaf(bf16_hi_to_f32(a[i]), bf16_hi_to_f32(b[i]), acc);
    }
    return acc;
}

__device__ __forceinline__ void decode_tree_ancestors(uint8_t mask, int mm, int& i1, int& i2,
                                                      int& i3) {
    uint32_t anc = static_cast<uint32_t>(mask) & ((1u << mm) - 1u);
    i1 = 2;
    i2 = 1;
    i3 = 0;
    if (anc != 0u) {
        const int p1 = 31 - __clz(anc);
        i1 = 3 + p1;
        anc ^= (1u << p1);
        if (anc != 0u) {
            const int p2 = 31 - __clz(anc);
            i2 = 3 + p2;
            anc ^= (1u << p2);
            i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
        } else {
            i2 = 2;
            i3 = 1;
        }
    }
}

template <int TileCols = k_tile, bool Tree = false, int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][TileCols],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist,
                                                    const uint8_t* __restrict__ tree_mask = nullptr,
                                                    int hidden_rt = kH) {
    const int hidden = kH > 0 ? kH : hidden_rt;
    const int col = static_cast<int>(threadIdx.x);
    if (col >= TileCols) return;
    const int ch = tile * TileCols + col;
    if constexpr (kH == 0) {
        if (ch >= hidden) return;
    }
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * hidden + ch] = sbuf[mm][col];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    if constexpr (Tree) {
        auto load_e = [&](int idx) -> float {
            return idx < 3 ? pdl_load_dep_f32(conv_state + static_cast<std::size_t>(idx) * hidden + ch)
                           : sbuf[idx - 3][col];
        };
#pragma unroll 1
        for (int mm = 0; mm < m; ++mm) {
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            decode_tree_ancestors(__ldg(tree_mask + mm), mm, i1, i2, i3);
            const float v0 = sbuf[mm][col];
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + hidden + ch);
    ext[2] = pdl_load_dep_f32(conv_state + static_cast<std::size_t>(2) * hidden + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][col] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) {
                conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = ext[mm + 3];
            }
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[static_cast<std::size_t>(j) * hidden + ch] = v;
    }
}

__device__ __forceinline__ std::size_t down_y_offset(int tile, int slot, int r, int n, int m) {
    return ((static_cast<std::size_t>(tile) * (k_topk * m) + slot) * k_tile + r) * m + n;
}

__device__ __forceinline__ void compact_unique_with_slot_map_warp0(
    const int32_t* __restrict__ idx, int nslots, int (&uexp)[k_topk * k_max_m],
    unsigned long long (&umask)[k_topk * k_max_m], uint8_t (&slot_u)[k_topk * k_max_m],
    int& nuniq) {
    const int lane = threadIdx.x & 31;
    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    uint64_t remaining = nslots == 64 ? ~0ULL : ((1ULL << nslots) - 1ULL);
    int u = 0;
    for (; remaining != 0ULL; ++u) {
        const int s = __ffsll(static_cast<long long>(remaining)) - 1;
        const int e = __shfl_sync(0xFFFFFFFFu, s < 32 ? lo : hi, s & 31);
        const uint64_t mask = slot_mask(e, lo, hi);
        remaining &= ~mask;
        if (lane == 0) {
            uexp[u] = e;
            umask[u] = mask;
        }
        if ((mask >> lane) & 1ULL) slot_u[lane] = static_cast<uint8_t>(u);
        if ((mask >> (lane + 32)) & 1ULL) slot_u[lane + 32] = static_cast<uint8_t>(u);
    }
    if (lane == 0) nuniq = u;
}

template <int k_groups = k_down_groups, int k_warps = k_down_warps>
__device__ __forceinline__ void reduce_down_par_tile(int warp, int lane, int g, int t, int base,
                                                     int u_count, const float (&d)[4],
                                                     float (&part)[k_warps][32][4],
                                                     float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m]) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (threadIdx.x < k_down_par * 32 && base + (threadIdx.x >> 5) < u_count) {
        const int pp = threadIdx.x >> 5;
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_groups; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[pp * k_groups + j][lane][v];
        }
        float (&y)[k_tile][k_max_m] = ybuf[base + pp];
        y[g][2 * t] = round_bf16(s[0]);
        y[g][2 * t + 1] = round_bf16(s[1]);
        y[g + 8][2 * t] = round_bf16(s[2]);
        y[g + 8][2 * t + 1] = round_bf16(s[3]);
    }
    __syncthreads();
}

__device__ __forceinline__ void combine_ybuf_to_sbuf(
    int m, const float* __restrict__ wts, const uint8_t (&slot_u)[k_topk * k_max_m],
    const float (&ybuf)[k_topk * k_max_m][k_tile][k_max_m], float (&sbuf)[k_max_m][k_tile]) {
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), ybuf[slot_u[sl]][r][n]));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
}

template <int k_swarps = k_split_warps>
__device__ __forceinline__ void store_down_split_tile(int warp, int lane, int g, int t, int tile,
                                                      int slot, int m, const float (&d)[4],
                                                      float (&part)[k_swarps][32][4],
                                                      uint16_t* __restrict__ down_y) {
#pragma unroll
    for (int v = 0; v < 4; ++v) part[warp][lane][v] = d[v];
    __syncthreads();
    if (warp == 0) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < k_swarps; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] += part[j][lane][v];
        }
        if (2 * t < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t, m)] = f32_to_bf16_bits(s[0]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t, m)] = f32_to_bf16_bits(s[2]);
        }
        if (2 * t + 1 < m) {
            down_y[down_y_offset(tile, slot, g, 2 * t + 1, m)] = f32_to_bf16_bits(s[1]);
            down_y[down_y_offset(tile, slot, g + 8, 2 * t + 1, m)] = f32_to_bf16_bits(s[3]);
        }
    }
    __syncthreads();
}

template <bool Tree = false, int kH = k_h, int kExperts = k_experts>
__device__ __forceinline__ void finish_down_split(
    int tile, int m, int warp, int lane, int lo, int hi, const float* __restrict__ wts,
    const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
    float* __restrict__ conv_hist, const uint16_t* __restrict__ down_y,
    uint32_t* __restrict__ arrived, int (&first)[k_topk * k_max_m + kExperts],
    float (&sbuf)[k_max_m][k_tile], bool& last, const uint8_t* __restrict__ tree_mask = nullptr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&arrived[tile], 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) arrived[tile] = 0u;
    if (warp == 0) {
        for (int i = lane; i < kExperts; i += 32) first[i] = k_topk * k_max_m;
        __syncwarp();
        if (lo >= 0) atomicMin(&first[lo], lane);
        if (hi >= 0) atomicMin(&first[hi], lane + 32);
        __syncwarp();
        if (lo >= 0) first[kExperts + lane] = first[lo];
        if (hi >= 0) first[kExperts + lane + 32] = first[hi];
    }
    __syncthreads();
    if (threadIdx.x < k_tile * m) {
        const int r = threadIdx.x & (k_tile - 1);
        const int n = threadIdx.x / k_tile;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_topk; ++k) {
            const int sl = n * k_topk + k;
            const uint16_t y =
                __ldcg(&down_y[down_y_offset(tile, first[kExperts + sl], r, n, m)]);
            s = __fadd_rn(s, __fmul_rn(pdl_load_dep_f32(wts + sl), bf16_bits_to_f32(y)));
        }
        sbuf[n][r] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < kExperts / 4; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void load_wts_and_compact_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq, uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
    if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo);
}

template <int k_fmt>
struct FastWeights {
    FastChunk<k_fmt> r0;
    FastChunk<k_fmt> r1;
    float factor;
};

template <int k_fmt>
__device__ __forceinline__ void mma_fast_weights(const FastWeights<k_fmt>& fw,
                                                 const uint16_t* xrow, int c, float (&d)[4]) {
    uint32_t x[16];
    load_x_chunk_or_zero(xrow, c, x);
    mma_fast_chunks<k_fmt>(fw.r0, fw.r1, fw.factor, x, d);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32, 1)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k), c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k), c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, g == 0 ? x : nullptr, c, d);
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < D::k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            const std::size_t oi = static_cast<std::size_t>(u) * kI + tile * 8 + lane;
            if (delta_gu != nullptr) {
                const float2 dg = delta_gu[oi];
                gate += dg.x;
                up += dg.y;
            }
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k), c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k), c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        const bool on = g < m && (((umask[u] >> (8 * g)) & 0xFFu) != 0);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, umask[u], d,
                                                             red, tile_out, out, delta_gu);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                         const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                         const float2* __restrict__ delta_gu = nullptr) {
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_warps = kH / 256;
    constexpr int k_half_chunks = kH / 64;

    __shared__ float red[k_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c0 = 4 * warp + t;
    const int c1 = c0 + k_half_chunks;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const float fac = k_fmt == 0 ? load_ro_f32(wfactor + e) : 1.0f;
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const uint8_t* w0 = w + row0 * k_cb;
        const uint8_t* s0 = FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k);
        const uint8_t* w1 = w + row1 * k_cb;
        const uint8_t* s1 = FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k);

        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        const uint16_t* xrow = on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const FastWeights<k_fmt> fa{load_fast_chunk<k_fmt, E>(w0, s0, c0, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c0, pol), fac};
        const FastWeights<k_fmt> fb{load_fast_chunk<k_fmt, E>(w0, s0, c1, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c1, pol), fac};
        mma_fast_weights<k_fmt>(fa, xrow, c0, d);
        mma_fast_weights<k_fmt>(fb, xrow, c1, d);
        store_up_tile<k_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d, red,
                                                       tile_out, out, delta_gu);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

__device__ __forceinline__ void accum_weighted_mask2(
    uint64_t mask, int n, int m, float s0, float s2, const float* swts, float& acc0, float& acc2) {
    if (n >= m) return;
    uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
    if (km == 0u) return;
    const float b0 = round_bf16(s0);
    const float b2 = round_bf16(s2);
    while (km != 0u) {
        const int k = __ffs(km) - 1;
        km &= km - 1u;
        const float wt = swts[n * k_topk + k];
        acc0 = __fadd_rn(acc0, __fmul_rn(wt, b0));
        acc2 = __fadd_rn(acc2, __fmul_rn(wt, b2));
    }
}

template <int k_fmt, l2::Evict E, int kH = k_h, int kI = k_i>
__device__ __forceinline__ void load_down_weights_16(
    int e, int tile, int g, int c, uint64_t wpol, const uint8_t* w, const uint8_t* ws,
    const float* wfactor, FastWeights<k_fmt>& fw) {
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(kI);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * k_tile + g;
    const std::size_t row1 = row0 + 8;
    fw.r0 = load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, kI), c, wpol);
    fw.r1 = load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, kI), c, wpol);
    fw.factor = (k_fmt == 0) ? wfactor[e] : 1.0f;
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused_compact_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                              int m, const float* __restrict__ conv_w,
                              float* __restrict__ conv_state, float* __restrict__ out,
                              float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ uint16_t yslot[k_max_m][k_topk][k_tile];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt;
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp < 2) {
            const int r = (warp << 5) | lane;
            const int hi = r >> 5;
            const int rr = r & 31;
            const int p = rr >> 2;
            const int t2 = rr & 3;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
                s0 += part[buf][j][rr][hi ? 2 : 0];
                s1 += part[buf][j][rr][hi ? 3 : 1];
            }
            const int row_out = p + (hi ? 8 : 0);
            auto scatter_slot = [&](int n, float val) {
                if (n >= m) return;
                uint32_t km = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
                if (km == 0u) return;
                const uint16_t vb = f32_to_bf16_bits(val);
                while (km != 0u) {
                    const int kk = __ffs(km) - 1;
                    km &= km - 1;
                    yslot[n][kk][row_out] = vb;
                }
            };
            scatter_slot(2 * t2, s0);
            scatter_slot(2 * t2 + 1, s1);
        }
    }
    __syncthreads();

    const int total_out = m * k_tile;
    if (threadIdx.x < total_out) {
        const int mm = threadIdx.x >> 4;
        const int col = threadIdx.x & 15;
        float s = 0.0f;
#pragma unroll
        for (int kk = 0; kk < k_topk; ++kk) {
            s = fmaf(swts[mm * k_topk + kk], bf16_bits_to_f32(yslot[mm][kk][col]), s);
        }
        sbuf[mm][col] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_tile, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kWarps, bool Tree, bool SplitU>
__device__ __forceinline__ void finish_down_16r_tile(
    int tile, int sp, int tid, int m, const float (&wred)[kWarps][k_max_m][16],
    float (&sbuf)[k_max_m][16], float* __restrict__ split_partial,
    uint32_t* __restrict__ split_counters, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ out, float* __restrict__ conv_hist,
    const uint8_t* __restrict__ tree_mask, int hidden_rt = kH) {
    constexpr int k_rows = 16;
    const int hidden = kH > 0 ? kH : hidden_rt;
    const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;
    const bool active = tid < m * k_rows;
    const int r = tid & 15;
    const int mi = tid >> 4;
    float s = 0.0f;
    if (active) {
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) s = __fadd_rn(s, wred[wp][mi][r]);
    }
    if constexpr (SplitU) {
        __shared__ uint32_t s_last;
        const std::size_t tile_stride = static_cast<std::size_t>(k_max_m) * k_rows;
        if (active) {
            __stcg(split_partial + static_cast<std::size_t>(tile * 2 + sp) * tile_stride + tid, s);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ticket = 0u;
            // Acquire-release atomic orders split_partial stores before last-CTA reduction.
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(ticket)
                         : "l"(split_counters + tile)
                         : "memory");
            s_last = (ticket == 1u) ? 1u : 0u;
            if (s_last != 0u) split_counters[tile] = 0u;
        }
        __syncthreads();
        if (s_last == 0u) {
            pdl_trigger();
            return;
        }
        if (active) {
            const float* p0 =
                split_partial + static_cast<std::size_t>(tile * 2) * tile_stride + tid;
            s = __fadd_rn(__ldcg(p0), __ldcg(p0 + tile_stride));
        }
    } else {
        (void)sp;
        (void)split_partial;
        (void)split_counters;
        pdl_trigger();
    }
    if (active) {
        const float rounded = round_bf16(s);
        if (!Tree && conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * hidden + tile_row + r] = rounded;
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if (Tree || conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                              tree_mask, hidden);
    }
    if constexpr (SplitU) pdl_trigger();
}

__device__ __forceinline__ void compact_unique_any_experts_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq) {
    const int lane = threadIdx.x & 31;
    if (swts != nullptr) {
        if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
        if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    }
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo);
    }
    if (nslots <= 32) {
        if (lane == 0) *nuniq = n_lo;
        return;
    }
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    int matched_u = -1;
    if (first_hi_local) {
        for (int u = 0; u < n_lo; ++u) {
            if (uexp[u] == hi) {
                matched_u = u;
                break;
            }
        }
        if (matched_u >= 0) {
            umask[matched_u] |= (static_cast<uint64_t>(m_hi) << 32);
        }
    }
    const bool first_hi = first_hi_local && (matched_u < 0);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue_m1(int ch, float s0,
                                                       const float* __restrict__ conv_w,
                                                       float* __restrict__ conv_state,
                                                       float* __restrict__ out,
                                                       float* __restrict__ conv_hist,
                                                       int hidden_rt = kH) {
    if (conv_w == nullptr) {
        out[ch] = s0;
        return;
    }
    const std::size_t hidden = static_cast<std::size_t>(kH > 0 ? kH : hidden_rt);
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float e0 = load_rw_f32(conv_state + ch);
    const float e1 = load_rw_f32(conv_state + hidden + ch);
    const float e2 = load_rw_f32(conv_state + 2 * hidden + ch);
    out[ch] = conv4_residual(cw, e0, e1, e2, s0);
    if (conv_hist != nullptr) conv_hist[ch] = s0;
    conv_state[ch] = e1;
    conv_state[hidden + ch] = e2;
    conv_state[2 * hidden + ch] = s0;
}

template <int k_fmt>
__device__ __forceinline__ float dot_fp8_chunk(const FastChunk<k_fmt>& ch,
                                               const uint32_t (&xv)[16]) {
    static_assert(k_fmt == 1 || k_fmt == 2);
    const uint32_t words[8] = {ch.q0.x, ch.q0.y, ch.q0.z, ch.q0.w,
                               ch.q1.x, ch.q1.y, ch.q1.z, ch.q1.w};
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        acc = fp8x::dot_e4m3x4_bf16(words[w], xv[2 * w + 0], xv[2 * w + 1], acc);
    }
    const float sc = (k_fmt == 1) ? e8m0_to_f32(ch.s) : ch.s;
    return acc * sc;
}

__device__ __forceinline__ float dot_fp8_u4_bf16(uint4 wq, uint4 x0, uint4 x1) {
    float acc = fp8x::dot_e4m3x4_bf16(wq.x, x0.x, x0.y, 0.0f);
    acc = fp8x::dot_e4m3x4_bf16(wq.y, x0.z, x0.w, acc);
    acc = fp8x::dot_e4m3x4_bf16(wq.z, x1.x, x1.y, acc);
    return fp8x::dot_e4m3x4_bf16(wq.w, x1.z, x1.w, acc);
}

template <bool k_softcap>
__device__ __forceinline__ void store_swiglu_slot(std::size_t oi, float ag, float au,
                                                  const float2* __restrict__ delta_gu,
                                                  uint16_t* __restrict__ out) {
    if (delta_gu != nullptr) {
        const float2 dg = delta_gu[oi];
        ag += dg.x;
        au += dg.y;
    }
    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
}

template <int kH, int kI, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_fp8_block_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                           const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                           uint16_t* __restrict__ out,
                           const float2* __restrict__ delta_gu = nullptr) {
    static_assert((kH % 512) == 0 && (kI % 4) == 0);
    constexpr int k_steps = kH / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kH);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int task = static_cast<int>(blockIdx.x) * 4 + warp;
    const int exp_slot = task & (k_topk - 1);
    const int col = task >> 3;
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const std::size_t g_row = k_split ? (static_cast<std::size_t>(e) * (2 * kI) + col)
                                      : (static_cast<std::size_t>(e) * (2 * kI) + 2 * col);
    const std::size_t u_row = k_split ? (g_row + kI) : (g_row + 1);
    const uint8_t* wg_row = w + g_row * k_cb;
    const uint8_t* wu_row = w + u_row * k_cb;
    const auto* sg_row = reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, g_row, kH));
    const auto* su_row = reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, u_row, kH));

    uint4 ng = l2::ld_stream_256b<E>(wg_row + static_cast<std::size_t>(lane) * 16, wpol);
    uint4 nu = l2::ld_stream_256b<E>(wu_row + static_cast<std::size_t>(lane) * 16, wpol);

    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll
    for (int s = 0; s < k_steps; ++s) {
        const uint4 cg = ng;
        const uint4 cu = nu;
        if (s + 1 < k_steps) {
            const std::size_t noff = static_cast<std::size_t>(s + 1) * 512 + lane * 16;
            ng = l2::ld_stream_256b<E>(wg_row + noff, wpol);
            nu = l2::ld_stream_256b<E>(wu_row + noff, wpol);
        }
        const int xoff = s * 512 + lane * 16;
        const uint4 x0 = pdl_ldg_dep_u4(x + xoff);
        const uint4 x1 = pdl_ldg_dep_u4(x + xoff + 8);
        const int sb = s * 4 + (lane >> 3);
        const float scg = load_ro_f32(sg_row + sb);
        const float scu = load_ro_f32(su_row + sb);
        ag = fmaf(dot_fp8_u4_bf16(cg, x0, x1), scg, ag);
        au = fmaf(dot_fp8_u4_bf16(cu, x0, x1), scu, au);
    }

    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    pdl_trigger();
    if (lane == 0) {
        store_swiglu_slot<k_softcap>(static_cast<std::size_t>(exp_slot) * kI + col, ag, au,
                                     delta_gu, out);
    }
}

__device__ __forceinline__ void unpack_e2m1x8_f32(uint32_t w, float (&wf)[8]) {
#if SEPPIA_HAS_BLACKWELL_CVT
    uint32_t h[4];
    f16x2_from_e2m1x4(w, h);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[b]));
        wf[2 * b + 0] = f.x;
        wf[2 * b + 1] = f.y;
    }
#else
    constexpr uint32_t k_lo0 = 0xC0800000u;
    constexpr uint32_t k_lo1 = 0xC0804000u;
    constexpr uint32_t k_hi0 = 0x3F3F3F00u;
    constexpr uint32_t k_hi1 = 0x40404040u;
    const uint32_t sel = w & 0x77777777u;
    const uint32_t sgn = (w >> 3) & 0x11111111u;
    const uint32_t lo03 = prmt(k_lo0, k_lo1, sel);
    const uint32_t lo47 = prmt(k_lo0, k_lo1, sel >> 16);
    const uint32_t hi03 = prmt(k_hi0, k_hi1, sel) | prmt(0x00008000u, 0u, sgn);
    const uint32_t hi47 = prmt(k_hi0, k_hi1, sel >> 16) | prmt(0x00008000u, 0u, sgn >> 16);
    const uint32_t o0 = prmt(lo03, hi03, 0x5140u);
    const uint32_t o1 = prmt(lo03, hi03, 0x7362u);
    const uint32_t o2 = prmt(lo47, hi47, 0x5140u);
    const uint32_t o3 = prmt(lo47, hi47, 0x7362u);
    wf[0] = __uint_as_float(o0 << 16);
    wf[1] = __uint_as_float(o0 & 0xFFFF0000u);
    wf[2] = __uint_as_float(o1 << 16);
    wf[3] = __uint_as_float(o1 & 0xFFFF0000u);
    wf[4] = __uint_as_float(o2 << 16);
    wf[5] = __uint_as_float(o2 & 0xFFFF0000u);
    wf[6] = __uint_as_float(o3 << 16);
    wf[7] = __uint_as_float(o3 & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float dot_f32x8_bf16u4(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], __uint_as_float(xv.x << 16), acc);
    acc = fmaf(wf[1], __uint_as_float(xv.x & 0xFFFF0000u), acc);
    acc = fmaf(wf[2], __uint_as_float(xv.y << 16), acc);
    acc = fmaf(wf[3], __uint_as_float(xv.y & 0xFFFF0000u), acc);
    acc = fmaf(wf[4], __uint_as_float(xv.z << 16), acc);
    acc = fmaf(wf[5], __uint_as_float(xv.z & 0xFFFF0000u), acc);
    acc = fmaf(wf[6], __uint_as_float(xv.w << 16), acc);
    acc = fmaf(wf[7], __uint_as_float(xv.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot_e2m1x8_bf16u4(uint32_t w, uint4 xv, float acc) {
    float wf[8];
    unpack_e2m1x8_f32(w, wf);
    return dot_f32x8_bf16u4(wf, xv, acc);
}

__device__ __forceinline__ float dot_nvfp4_chunk_const(uint4 q, uint16_t s16,
                                                       const uint16_t* xptr) {
    const float2 sf = fp8x::e4m3x2_to_f32x2(s16);
    float acc0 = dot_e2m1x8_bf16u4(q.x, load_ro_u4(xptr + 0), 0.0f);
    acc0 = dot_e2m1x8_bf16u4(q.y, load_ro_u4(xptr + 8), acc0);
    float acc1 = dot_e2m1x8_bf16u4(q.z, load_ro_u4(xptr + 16), 0.0f);
    acc1 = dot_e2m1x8_bf16u4(q.w, load_ro_u4(xptr + 24), acc1);
    return fmaf(sf.x, acc0, sf.y * acc1);
}

__device__ __forceinline__ void unpack_e4m3x8_f32(uint2 q, float (&wf)[8]) {
    const uint32_t words[2] = {q.x, q.y};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
        const float2 f0 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu));
        const float2 f1 = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16));
        wf[4 * w + 0] = f0.x;
        wf[4 * w + 1] = f0.y;
        wf[4 * w + 2] = f1.x;
        wf[4 * w + 3] = f1.y;
#else
        const uint32_t b0 = fp8x::e4m3x2_to_bf16x2(words[w] & 0xFFFFu);
        const uint32_t b1 = fp8x::e4m3x2_to_bf16x2(words[w] >> 16);
        wf[4 * w + 0] = __uint_as_float(b0 << 16);
        wf[4 * w + 1] = __uint_as_float(b0 & 0xFFFF0000u);
        wf[4 * w + 2] = __uint_as_float(b1 << 16);
        wf[4 * w + 3] = __uint_as_float(b1 & 0xFFFF0000u);
#endif
    }
}

template <int k_words, l2::Evict E>
__device__ __forceinline__ void load_stream_u32_16(uint32_t* dst, const void* src, int hl,
                                                   uint64_t pol) {
    const auto* s = static_cast<const uint32_t*>(src);
#pragma unroll
    for (int base = 0; base + 16 <= k_words; base += 16) {
        dst[base + hl] = l2::ld_stream_u32<E>(s + base + hl, pol);
    }
    constexpr int k_rem = k_words % 16;
    if constexpr (k_rem > 0) {
        if (hl < k_rem) {
            dst[(k_words - k_rem) + hl] = l2::ld_stream_u32<E>(s + (k_words - k_rem) + hl, pol);
        }
    }
}

__device__ __forceinline__ float dot_mxfp8_u4_bf16(uint4 q, uint8_t s8, const uint16_t* xptr) {
    float wf[8];
    unpack_e4m3x8_f32(make_uint2(q.x, q.y), wf);
    float acc = dot_f32x8_bf16u4(wf, load_ro_u4(xptr), 0.0f);
    unpack_e4m3x8_f32(make_uint2(q.z, q.w), wf);
    acc = dot_f32x8_bf16u4(wf, load_ro_u4(xptr + 8), acc);
    return acc * e8m0_to_f32(s8);
}

__device__ __forceinline__ float2 dot_mxfp8_u4_bf16_2(uint4 q, uint8_t s8, const uint16_t* xptr0,
                                                      const uint16_t* xptr1) {
    float wf[8];
    unpack_e4m3x8_f32(make_uint2(q.x, q.y), wf);
    float a = dot_f32x8_bf16u4(wf, load_ro_u4(xptr0), 0.0f);
    float b = dot_f32x8_bf16u4(wf, load_ro_u4(xptr1), 0.0f);
    unpack_e4m3x8_f32(make_uint2(q.z, q.w), wf);
    a = dot_f32x8_bf16u4(wf, load_ro_u4(xptr0 + 8), a);
    b = dot_f32x8_bf16u4(wf, load_ro_u4(xptr1 + 8), b);
    const float sc = e8m0_to_f32(s8);
    return make_float2(a * sc, b * sc);
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_nvfp4_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          const float* __restrict__ wfactor,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr) {
    static_assert((kH % 256) == 0 && kH >= 512 && kI > 0 && k_topk == 8);
    constexpr int k_cb = FastLayout<0>::code_bytes(kH);
    constexpr int k_sb = FastLayout<0>::scale_bytes(kH);
    constexpr int k_chunks = kH / 32;
    constexpr int k_steps = (2 * k_chunks) / 16;
    constexpr int k_sc_u4 = (2 * k_sb) / 16;
    constexpr int k_total_tasks = k_topk * kI;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const int stride = k_topk * grid_x;
    const int task0 = hw * grid_x + static_cast<int>(blockIdx.x);
    const int exp_slot = task0 & (k_topk - 1);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[hw]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int task = task0; task < k_total_tasks; task += stride) {
        const int col = task >> 3;
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        {
            const uint8_t* sbase = ws + row * k_sb;
#pragma unroll
            for (int b = 0; b + 16 <= k_sc_u4; b += 16) {
                sc_sh[hw][b + hl] = l2::ld_stream_256b<E>(sbase + 16 * (b + hl), wpol);
            }
            constexpr int k_sc_rem = k_sc_u4 % 16;
            if constexpr (k_sc_rem > 0) {
                if (hl < k_sc_rem) {
                    sc_sh[hw][(k_sc_u4 - k_sc_rem) + hl] =
                        l2::ld_stream<E>(sbase + 16 * ((k_sc_u4 - k_sc_rem) + hl), wpol);
                }
            }
        }

        float ag = 0.0f;
        float au = 0.0f;
#if SEPPIA_HAS_BLACKWELL_CVT
        uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
        uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 + hl), wpol);
        __syncwarp(hmask);
#pragma unroll 1
        for (int s = 0; s < k_steps; ++s) {
            const uint4 q = q0;
            q0 = q1;
            if (s + 2 < k_steps) {
                q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 2) + hl), wpol);
            }
            const int ic = 16 * s + hl;
            const bool is_up = (k_chunks % 16 == 0) ? (s >= (k_chunks / 16)) : (ic >= k_chunks);
            const int c_idx = is_up ? (ic - k_chunks) : ic;
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
            if (!is_up) ag += d;
            else au += d;
        }
#else
        constexpr int k_batch = (k_steps % 3 == 0) ? 3 : ((k_steps % 2 == 0) ? 2 : 1);
        uint4 ring[k_batch];
#pragma unroll
        for (int s = 0; s < k_batch; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);
#pragma unroll 1
        for (int base = 0; base < k_steps; base += k_batch) {
#pragma unroll
            for (int b = 0; b < k_batch; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + k_batch < k_steps) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + k_batch) + hl), wpol);
                }
                const int ic = 16 * s + hl;
                const bool is_up = (k_chunks % 16 == 0) ? (s >= (k_chunks / 16)) : (ic >= k_chunks);
                const int c_idx = is_up ? (ic - k_chunks) : ic;
                const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
                if (!is_up) ag += d;
                else au += d;
            }
        }
#endif
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag * factor, au * factor, delta_gu,
                                         out);
        }
        if (task + stride < k_total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr) {
    static_assert(kH == 2304 && kI == 1152 && k_topk == 8);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_total_tasks = k_topk * kI;

    __shared__ uint8_t sc_sh[k_topk][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const int stride = k_topk * grid_x;
    const int task0 = hw * grid_x + static_cast<int>(blockIdx.x);
    const int exp_slot = task0 & (k_topk - 1);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int task = task0; task < k_total_tasks; task += stride) {
        const int col = task >> 3;
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);

        float ag = 0.0f;
        float au = 0.0f;
#pragma unroll 1
        for (int base = 0; base < 18; base += 3) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + 3 < 18) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
                }
                const int iu = 16 * s + hl;
                const bool is_up = (s >= 9);
                const int u_in_row = is_up ? (iu - k_u4_row) : iu;
                const float d = dot_mxfp8_u4_bf16(q, sc_sh[hw][iu >> 1], x + 16 * u_in_row);
                if (!is_up) ag += d;
                else au += d;
            }
        }
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag, au, delta_gu, out);
        }
        if (task + stride < k_total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_up_multi_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                             const int32_t* __restrict__ idx,
                                             const uint8_t* __restrict__ w,
                                             const uint8_t* __restrict__ ws, int m,
                                             uint16_t* __restrict__ out,
                                             const float2* __restrict__ delta_gu = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_steps = 18;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    if (tid < 32) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
    }
    __syncthreads();

    const int total_tasks = nuniq * kI;
    const int stride = static_cast<int>(gridDim.x) * 8;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

#pragma unroll 1
    for (int task = static_cast<int>(blockIdx.x) * 8 + hw; task < total_tasks; task += stride) {
        const int u = task / kI;
        const int col = task - u * kI;
        const int e = uexp[u];
        const uint64_t mask = umask[u];

        uint32_t tok_mask = 0u;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            if (mi < m && ((mask >> (8 * mi)) & 0xFFu) != 0u) tok_mask |= (1u << mi);
        }
        if (tok_mask == 0u) continue;

        const std::size_t row =
            static_cast<std::size_t>(e) * (2 * kI) + static_cast<std::size_t>(2 * col);
        const uint8_t* wg = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        auto load_w_step = [&](int s) -> uint4 {
            return l2::ld_stream_256b<E>(wg + 16 * (16 * s + hl), wpol);
        };
        auto finish_tok = [&](int mi, float ag, float au) {
            ag = half_warp_reduce_sum(ag);
            au = half_warp_reduce_sum(au);
            if (hl == 0) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu);
                if (delta_gu == nullptr) {
                    const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au));
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = ab;
                    }
                } else {
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        store_swiglu_slot<k_softcap>(
                            (static_cast<std::size_t>(mi) * k_topk + k) * kI + col, ag, au,
                            delta_gu, out);
                    }
                }
            }
        };

        uint4 q0 = load_w_step(0);
        uint4 q1 = load_w_step(1);
        __syncwarp(hmask);
#pragma unroll 1
        while (tok_mask != 0u) {
            const int mi0 = __ffs(tok_mask) - 1;
            tok_mask &= tok_mask - 1u;
            const uint16_t* x0 = x + static_cast<std::size_t>(mi0) * kH;
            if (tok_mask == 0u) {
                float ag = 0.0f;
                float au = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float d = dot_mxfp8_u4_bf16(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx);
                    if (!is_up) ag += d;
                    else au += d;
                }
                finish_tok(mi0, ag, au);
            } else {
                const int mi1 = __ffs(tok_mask) - 1;
                tok_mask &= tok_mask - 1u;
                const uint16_t* x1 = x + static_cast<std::size_t>(mi1) * kH;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                float ag1 = 0.0f;
                float au1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx,
                                                         x1 + 16 * u_idx);
                    if (!is_up) {
                        ag0 += d.x;
                        ag1 += d.y;
                    } else {
                        au0 += d.x;
                        au1 += d.y;
                    }
                }
                finish_tok(mi0, ag0, au0);
                finish_tok(mi1, ag1, au1);
                if (tok_mask != 0u) {
                    q0 = load_w_step(0);
                    q1 = load_w_step(1);
                }
            }
        }
        if (task + stride < total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int k_rows, int k_stride = k_rows, int kH = k_h>
__device__ __forceinline__ void finish_down_m1_ybuf(int tile, const float (&ybuf)[k_topk][k_stride],
                                                    const float* wts, const float* conv_w,
                                                    float* conv_state, float* out,
                                                    float* conv_hist) {
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows) {
        const int r = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < k_topk; ++u) {
            s = __fadd_rn(s, __fmul_rn(load_ro_f32(wts + u), ybuf[u][r]));
        }
        apply_down_epilogue_m1<kH>(tile * k_rows + r, round_bf16(s), conv_w, conv_state, out,
                                   conv_hist);
    }
}

template <int kH, int kI, int kRows, l2::Evict E, bool Pipe>
__global__ void __launch_bounds__((kRows == 4) ? 128 : 64, (kRows == 4) ? 8 : 16)
moe_down_m1_stream_nvfp4_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert((kRows == 2 || kRows == 4) && k_topk == 8);
    constexpr int k_lanes = (kRows == 4) ? 16 : 8;
    constexpr int k_lane_shift = (kRows == 4) ? 4 : 3;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<0>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<0>::scale_bytes(k_k);
    constexpr int k_chunks = k_k / 32;
    constexpr int k_steps = (kRows * k_chunks) / k_lanes;
    constexpr int k_sc_u4 = (kRows * k_sb) / 16;
    static_assert((kRows * k_chunks) % k_lanes == 0 && (kRows * k_sb) % 16 == 0 &&
                  k_sc_u4 <= 2 * k_lanes);
    constexpr int k_batch = (k_steps % 3 == 0) ? 3 : 2;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];
    __shared__ float ybuf[k_topk][kRows];

    const int exp_slot = static_cast<int>(threadIdx.x) >> k_lane_shift;
    const int hl = static_cast<int>(threadIdx.x) & (k_lanes - 1);
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int e = load_ro_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t row_base =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * kRows;
    const uint8_t* wbase = w + row_base * k_cb;
    const uint8_t* sbase = ws + row_base * k_sb;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

    if (hl < k_sc_u4) {
        sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
    }
    if constexpr (k_sc_u4 > k_lanes) {
        if (hl < k_sc_u4 - k_lanes) {
            sc_sh[exp_slot][k_lanes + hl] = l2::ld_stream<E>(sbase + 16 * (k_lanes + hl), wpol);
        }
    }

    auto reduce_exp = [](float v) {
        if constexpr (k_lanes == 16) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return v;
    };

    if constexpr (k_chunks == 16 && k_lanes == 16) {
        uint4 q_nxt = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
        __syncwarp();
        pdl_wait();
#pragma unroll 1
        for (int r = 0; r < kRows; ++r) {
            const uint4 q = q_nxt;
            if (r + 1 < kRows) {
                q_nxt = l2::ld_stream_256b<E>(wbase + 16 * (16 * (r + 1) + hl), wpol);
            }
            const float a = reduce_exp(dot_nvfp4_chunk_const(q, sc16[16 * r + hl], xrow + 32 * hl));
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(a * factor);
        }
    } else if constexpr (k_chunks == 16) {
        __syncwarp();
        pdl_wait();
#pragma unroll 1
        for (int r = 0; r < kRows; ++r) {
            float a = 0.0f;
            for (int c = hl; c < 16; c += k_lanes) {
                const uint4 q = l2::ld_stream_256b<E>(wbase + 16 * (16 * r + c), wpol);
                a += dot_nvfp4_chunk_const(q, sc16[16 * r + c], xrow + 32 * c);
            }
            a = reduce_exp(a);
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(a * factor);
        }
    } else {
        float acc[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
        auto accum_chunk = [&](int s, uint4 q) {
            const int ic = k_lanes * s + hl;
            const int r_lo = (k_lanes * s) / k_chunks;
            const int split_lane = (r_lo + 1) * k_chunks - k_lanes * s;
            const int c_idx = (split_lane >= k_lanes)
                                  ? (ic - r_lo * k_chunks)
                                  : (hl < split_lane ? (ic - r_lo * k_chunks) : (hl - split_lane));
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], xrow + 32 * c_idx);
            const int r = (split_lane >= k_lanes || hl < split_lane) ? r_lo : (r_lo + 1);
#pragma unroll
            for (int k = 0; k < kRows; ++k) {
                if (r == k) acc[k] += d;
            }
        };

        if constexpr (Pipe) {
#if SEPPIA_HAS_BLACKWELL_CVT
            uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
            uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes + hl), wpol);
            __syncwarp();
            pdl_wait();
#pragma unroll 1
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = q0;
                q0 = q1;
                if (s + 2 < k_steps) {
                    q1 = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (s + 2) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#else
            uint4 ring[k_batch];
#pragma unroll
            for (int s = 0; s < k_batch; ++s) {
                ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * s + hl), wpol);
            }
            __syncwarp();
            pdl_wait();
#pragma unroll
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = ring[s % k_batch];
                if (s + k_batch < k_steps) {
                    ring[s % k_batch] =
                        l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (s + k_batch) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#endif
        } else {
            __syncwarp();
#pragma unroll
            for (int base = 0; base < k_steps; base += k_batch) {
                uint4 qv[k_batch];
#pragma unroll
                for (int b = 0; b < k_batch; ++b) {
                    qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (base + b) + hl), wpol);
                }
                if (base == 0) pdl_wait();
#pragma unroll
                for (int b = 0; b < k_batch; ++b) accum_chunk(base + b, qv[b]);
            }
        }

#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float v = reduce_exp(acc[r]);
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(v * factor);
        }
    }
    finish_down_m1_ybuf<kRows, kRows, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, l2::Evict E, int kRows = 4>
__global__ void __launch_bounds__(k_topk * 32, 4)
moe_down_m1_fp8_block_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                             const float* __restrict__ wts, const uint8_t* __restrict__ w,
                             const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                             float* __restrict__ conv_state, float* __restrict__ out,
                             float* __restrict__ conv_hist) {
    static_assert((kI % 512) == 0 && (kH % kRows) == 0);
    constexpr int k_steps = kI / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kI);
    __shared__ float ybuf[k_topk][kRows + 1];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * kRows;
    const uint16_t* xrow = act + static_cast<std::size_t>(warp) * kI;

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

    uint4 nxt[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        nxt[r] = l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + static_cast<std::size_t>(lane) * 16,
                                       wpol);
    }
    pdl_wait();

    auto accum_step = [&](const uint4 (&cur)[kRows], int s) {
        const int xoff = s * 512 + lane * 16;
        const uint4 x0 = pdl_ldg_dep_u4(xrow + xoff);
        const uint4 x1 = pdl_ldg_dep_u4(xrow + xoff + 8);
        const int sb = s * 4 + (lane >> 3);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const auto* sr =
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0 + r, kI));
            acc[r] = fmaf(dot_fp8_u4_bf16(cur[r], x0, x1), load_ro_f32(sr + sb), acc[r]);
        }
    };

    if constexpr (k_steps == 1) {
        accum_step(nxt, 0);
    } else {
#pragma unroll 1
        for (int s = 0; s < k_steps; ++s) {
            uint4 cur[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) cur[r] = nxt[r];
            if (s + 1 < k_steps) {
                const std::size_t noff = static_cast<std::size_t>(s + 1) * 512 + lane * 16;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    nxt[r] = l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + noff, wpol);
                }
            }
            accum_step(cur, s);
        }
    }

#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0) ybuf[warp][r] = round_bf16(v);
    }
    finish_down_m1_ybuf<kRows, kRows + 1, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, int kRows, int kWarps, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__(kWarps * 32, (kWarps <= 4) ? 8 : 4)
moe_down_multi_fp8_block_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                const uint8_t* __restrict__ ws, int m,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist,
                                const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert((kI % 512) == 0 && (kH % 128) == 0 && (128 % kRows) == 0);
    static_assert(kRows == 2 || kRows == 4);
    constexpr int k_steps = kI / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kI);
    constexpr int k_row_shift = (kRows == 4) ? 2 : 1;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wacc[kWarps][k_max_m][kRows];
    __shared__ float sbuf[k_max_m][kRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, m * k_topk, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    if (lane < m * kRows) {
        wacc[warp][lane >> k_row_shift][lane & (kRows - 1)] = 0.0f;
    }
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * kRows;

    if constexpr (k_steps == 1) {
        uint4 nxt[kRows];
        if (warp < u_count) {
            const std::size_t row0 = static_cast<std::size_t>(uexp[warp]) * kH + row_off;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                nxt[r] = l2::ld_stream_256b<E>(
                    w + (row0 + r) * k_cb + static_cast<std::size_t>(lane) * 16, wpol);
            }
        }
        pdl_wait();

#pragma unroll 1
        for (int u = warp; u < u_count; u += kWarps) {
            uint4 cur[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) cur[r] = nxt[r];
            const std::size_t row0 = static_cast<std::size_t>(uexp[u]) * kH + row_off;
            const float sc = load_ro_f32(
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0, kI)) +
                (lane >> 3));
            if (u + kWarps < u_count) {
                const std::size_t nrow0 =
                    static_cast<std::size_t>(uexp[u + kWarps]) * kH + row_off;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    nxt[r] = l2::ld_stream_256b<E>(
                        w + (nrow0 + r) * k_cb + static_cast<std::size_t>(lane) * 16, wpol);
                }
            }
            uint64_t mask = umask[u];
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                const uint16_t* xrow = act + static_cast<std::size_t>(sl) * kI + lane * 16;
                const uint4 x0 = pdl_ldg_dep_u4(xrow);
                const uint4 x1 = pdl_ldg_dep_u4(xrow + 8);
                const int mi = sl >> 3;
                const float wt = swts[sl];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float v = warp_reduce_sum(dot_fp8_u4_bf16(cur[r], x0, x1) * sc);
                    if (lane == 0) {
                        wacc[warp][mi][r] =
                            __fadd_rn(wacc[warp][mi][r], __fmul_rn(wt, round_bf16(v)));
                    }
                }
            }
        }
    } else {
        pdl_wait();
#pragma unroll 1
        for (int u = warp; u < u_count; u += kWarps) {
            const std::size_t row0 = static_cast<std::size_t>(uexp[u]) * kH + row_off;
            const auto* sr =
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0, kI));
            uint64_t mask = umask[u];
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                float acc[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const int xoff = s * 512 + lane * 16;
                    const uint4 x0 = pdl_ldg_dep_u4(act + static_cast<std::size_t>(sl) * kI + xoff);
                    const uint4 x1 =
                        pdl_ldg_dep_u4(act + static_cast<std::size_t>(sl) * kI + xoff + 8);
                    const float sc = load_ro_f32(sr + s * 4 + (lane >> 3));
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        const uint4 cw =
                            l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + xoff, wpol);
                        acc[r] = fmaf(dot_fp8_u4_bf16(cw, x0, x1), sc, acc[r]);
                    }
                }
                const int mi = sl >> 3;
                const float wt = swts[sl];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float v = warp_reduce_sum(acc[r]);
                    if (lane == 0) {
                        wacc[warp][mi][r] = __fadd_rn(wacc[warp][mi][r], __fmul_rn(wt, round_bf16(v)));
                    }
                }
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < m * kRows) {
        const int r = tid & (kRows - 1);
        const int mi = tid >> k_row_shift;
        float s = 0.0f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) s = __fadd_rn(s, wacc[wp][mi][r]);
        const float rounded = round_bf16(s);
        if (!Tree && conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * kH + row_off + r] = rounded;
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if (Tree || conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<kRows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                             tree_mask);
    }
}

template <int kH, int kI, int k_fmt, l2::Evict E, int kRows = 8>
__global__ void __launch_bounds__(k_topk * 32, (kRows <= 2) ? 6 : 4)
moe_down_m1_warp_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist) {
    static_assert(k_fmt == 1 || k_fmt == 2);
    static_assert(kRows == 2 || kRows == 4 || kRows == 8);
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_lpr = 32 / kRows;
    constexpr int k_lpr_shift = (kRows == 8) ? 2 : ((kRows == 4) ? 3 : 4);
    constexpr int k_steps = kI / (k_lpr * 32);
    static_assert(kI % (k_lpr * 32) == 0);
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);

    __shared__ float ybuf[k_topk][kRows + 1];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> k_lpr_shift;
    const int t = lane & (k_lpr - 1);
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    const std::size_t row =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * kRows + g;
    const uint8_t* wrow = w + row * k_cb;
    const uint8_t* srow = FastLayout<k_fmt>::scale_row_ptr(ws, row, k_k);
    const uint16_t* xrow = act + static_cast<std::size_t>(warp) * k_k;

    FastChunk<k_fmt> nxt = load_fast_chunk<k_fmt, E>(wrow, srow, t, wpol);
    pdl_wait();

    float acc = 0.0f;
    auto accum_chunk = [&](const FastChunk<k_fmt>& cur, int c) {
        uint32_t xv[16];
        load_x_chunk(xrow + 32 * c, xv);
        acc += dot_fp8_chunk<k_fmt>(cur, xv);
    };
    if constexpr (k_steps == 1) {
        accum_chunk(nxt, t);
    } else {
#pragma unroll 1
        for (int step = 0; step < k_steps; ++step) {
            const FastChunk<k_fmt> cur = nxt;
            const int c = k_lpr * step + t;
            if (step + 1 < k_steps) {
                nxt = load_fast_chunk<k_fmt, E>(wrow, srow, c + k_lpr, wpol);
            }
            accum_chunk(cur, c);
        }
    }

#pragma unroll
    for (int off = k_lpr / 2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (t == 0) ybuf[warp][g] = round_bf16(acc);
    finish_down_m1_ybuf<kRows, kRows + 1, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream2_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_rows = 2;

    __shared__ uint8_t sc_sh[k_topk][k_rows * k_sb];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = load_ro_i32(idx + exp_slot);
    const std::size_t row_base =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * k_rows;
    const uint8_t* wbase = w + row_base * k_cb;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[exp_slot]);
    load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

    uint4 ring[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
    }
    __syncwarp();
    pdl_wait();

    float a0 = 0.0f;
    float a1 = 0.0f;
#pragma unroll 1
    for (int base = 0; base < 9; base += 3) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int s = base + b;
            const uint4 q = ring[b];
            if (s + 3 < 9) {
                ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
            }
            const int iu = 16 * s + hl;
            const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
            const int u_in_row = is_r1 ? (iu - k_u4_row) : iu;
            const float d =
                dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu >> 1], xrow + 16 * u_in_row);
            if (!is_r1) a0 += d;
            else a1 += d;
        }
    }
    a0 = half_warp_reduce_sum(a0);
    a1 = half_warp_reduce_sum(a1);
    if (hl == 0) {
        ybuf[exp_slot][0] = round_bf16(a0);
        ybuf[exp_slot][1] = round_bf16(a1);
    }
    finish_down_m1_ybuf<k_rows>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__(128, 8)
moe_down_multi_stream_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                   const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                   const uint8_t* __restrict__ ws, int m,
                                   const float* __restrict__ conv_w,
                                   float* __restrict__ conv_state, float* __restrict__ out,
                                   float* __restrict__ conv_hist,
                                   const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kI);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kI);
    constexpr int k_rows = 2;
    constexpr int k_tiles = kH / k_rows;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][k_rows * k_sb];
    __shared__ float wacc[8][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();

    if (tid < 32) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, m * k_topk, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    pdl_wait();

    const int u_count = nuniq;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

    auto accum_slot = [&](int sl, float a0, float a1) {
        a0 = half_warp_reduce_sum(a0);
        a1 = half_warp_reduce_sum(a1);
        if (hl == 0) {
            const int mi = sl >> 3;
            const float wt = swts[sl];
            wacc[hw][mi][0] = __fadd_rn(wacc[hw][mi][0], __fmul_rn(wt, round_bf16(a0)));
            wacc[hw][mi][1] = __fadd_rn(wacc[hw][mi][1], __fmul_rn(wt, round_bf16(a1)));
        }
    };

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < k_tiles; tile += grid_x) {
        if (hl == 0) {
#pragma unroll
            for (int mi = 0; mi < k_max_m; ++mi) {
                if (mi < m) {
                    wacc[hw][mi][0] = 0.0f;
                    wacc[hw][mi][1] = 0.0f;
                }
            }
        }
        const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

#pragma unroll 1
        for (int u = hw; u < u_count; u += 8) {
            const int e = uexp[u];
            uint64_t mask = umask[u];
            if (mask == 0ULL) continue;
            const std::size_t row_base = static_cast<std::size_t>(e) * kH + tile_row;
            const uint8_t* wbase = w + row_base * k_cb;
            load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

            auto load_step = [&](int s) -> uint4 {
                return l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
            };

            uint4 q0 = load_step(0);
            uint4 q1 = load_step(1);
            __syncwarp(hmask);
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl0 = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                const uint16_t* x0 = act + static_cast<std::size_t>(sl0) * kI;
                if (mask == 0ULL) {
                    float a0 = 0.0f;
                    float a1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float d =
                            dot_mxfp8_u4_bf16(q, sc_sh[hw][iu >> 1], x0 + 16 * u_idx);
                        if (!is_r1) a0 += d;
                        else a1 += d;
                    }
                    accum_slot(sl0, a0, a1);
                } else {
                    const int sl1 = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= mask - 1ULL;
                    const uint16_t* x1 = act + static_cast<std::size_t>(sl1) * kI;
                    float a0_0 = 0.0f;
                    float a1_0 = 0.0f;
                    float a0_1 = 0.0f;
                    float a1_1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][iu >> 1],
                                                             x0 + 16 * u_idx, x1 + 16 * u_idx);
                        if (!is_r1) {
                            a0_0 += d.x;
                            a0_1 += d.y;
                        } else {
                            a1_0 += d.x;
                            a1_1 += d.y;
                        }
                    }
                    accum_slot(sl0, a0_0, a1_0);
                    accum_slot(sl1, a0_1, a1_1);
                    if (mask != 0ULL) {
                        q0 = load_step(0);
                        q1 = load_step(1);
                    }
                }
            }
            if (u + 8 < u_count) __syncwarp(hmask);
        }

        __syncthreads();
        if (tid < m * k_rows) {
            const int r = tid & 1;
            const int mi = tid >> 1;
            float s = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < 8; ++g_idx) s = __fadd_rn(s, wacc[g_idx][mi][r]);
            sbuf[mi][r] = round_bf16(s);
        }
        __syncthreads();
        const bool last_tile = (tile + grid_x >= k_tiles);
        if (last_tile) pdl_trigger();
        apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                              tree_mask);
        if (!last_tile) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_fused16_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                               const float* __restrict__ wts, const uint8_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                               int m, const float* __restrict__ conv_w,
                               float* __restrict__ conv_state, float* __restrict__ out,
                               float* __restrict__ conv_hist,
                               const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][D::k_split_warps][32][4];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
        load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
    };

    FastWeights<k_fmt> nxt{};
    if (u_count > 0) load_w(0, nxt);
    pdl_wait();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const int n0 = 2 * t;
    const int n1 = 2 * t + 1;

#pragma unroll 1
    for (int u = 0; u < u_count; ++u) {
        const FastWeights<k_fmt> cur = nxt;
        if (u + 1 < u_count) load_w(u + 1, nxt);
        const uint64_t mask = umask[u];
        const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(cur, xrow, c, d);
        const int buf = u & 1;
#pragma unroll
        for (int v = 0; v < 4; ++v) part[buf][warp][lane][v] = d[v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < D::k_split_warps; ++j) {
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += part[buf][j][lane][v];
            }
            accum_weighted_mask2(mask, n0, m, s[0], s[2], swts, acc0, acc2);
            accum_weighted_mask2(mask, n1, m, s[1], s[3], swts, acc1, acc3);
        }
    }
    pdl_trigger();
    if (warp != 0) return;

    if (n0 < m) {
        sbuf[n0][g] = round_bf16(acc0);
        sbuf[n0][g + 8] = round_bf16(acc2);
    }
    if (n1 < m) {
        sbuf[n1][g] = round_bf16(acc1);
        sbuf[n1][g + 8] = round_bf16(acc3);
    }
    __syncwarp();
    apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_streamk, l2::Evict E,
          bool Tree = false>
__global__ void __launch_bounds__((kI / 128) * 32, 3)
moe_down_16_4wred_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w,
                         const uint8_t* __restrict__ ws, const float* __restrict__ wfactor, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         float* __restrict__ scratch, uint32_t* __restrict__ arrived,
                         int max_sharers, const uint8_t* __restrict__ tree_mask = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    __shared__ float part[2][4][D::k_split_warps][32];
    __shared__ float sbuf[k_max_m][k_tile];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int sched[6];
    __shared__ bool last;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = 4 * warp + t;
    const int nslots = m * k_topk;
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;

    if constexpr (k_streamk) {
        if (threadIdx.x == 0) {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int bid = static_cast<int>(blockIdx.x);
            const int wb = (bid * total_work) / grid_n;
            const int we = ((bid + 1) * total_work) / grid_n;
            if (wb >= we) {
                sched[0] = 0;
            } else {
                const int t0 = wb / u_count;
                const int u0 = wb - t0 * u_count;
                const int t0_end = (t0 + 1) * u_count;
                if (we <= t0_end) {
                    sched[0] = 1;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u0 + (we - wb);
                } else {
                    sched[0] = 2;
                    sched[1] = t0;
                    sched[2] = u0;
                    sched[3] = u_count;
                    sched[4] = t0 + 1;
                    sched[5] = we - t0_end;
                }
            }
        }
        __syncthreads();
    } else {
        (void)scratch;
        (void)arrived;
        (void)max_sharers;
    }

    const int n_phases = k_streamk ? sched[0] : 1;
    const int my_n = 2 * t + (warp & 1);
    const int my_r = g + ((warp & 2) ? 8 : 0);
    pdl_wait();

    for (int ph = 0; ph < n_phases; ++ph) {
        const int tile =
            k_streamk ? (ph == 0 ? sched[1] : sched[4]) : static_cast<int>(blockIdx.x);
        const int u_start = k_streamk ? (ph == 0 ? sched[2] : 0) : 0;
        const int u_stop = k_streamk ? (ph == 0 ? sched[3] : sched[5]) : u_count;

        auto load_w = [&](int u, FastWeights<k_fmt>& fw) {
            load_down_weights_16<k_fmt, E, kH, kI>(uexp[u], tile, g, c, wpol, w, ws, wfactor, fw);
        };

        FastWeights<k_fmt> nxt{};
        if (u_start < u_stop) load_w(u_start, nxt);

        float acc = 0.0f;
#pragma unroll 1
        for (int u = u_start; u < u_stop; ++u) {
            const FastWeights<k_fmt> cur = nxt;
            if (u + 1 < u_stop) load_w(u + 1, nxt);
            const uint64_t mask = umask[u];
            const uint16_t* xrow = xrow_for_mask<kI>(act, mask, g, m);
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_fast_weights<k_fmt>(cur, xrow, c, d);
            const int buf = u & 1;
            part[buf][0][warp][lane] = d[0];
            part[buf][1][warp][lane] = d[1];
            part[buf][2][warp][lane] = d[2];
            part[buf][3][warp][lane] = d[3];
            __syncthreads();
            if (warp < 4 && my_n < m) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * my_n)) & 0xFFu);
                if (km != 0u) {
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < D::k_split_warps; ++j) s += part[buf][warp][j][lane];
                    const float b = round_bf16(s);
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        acc = __fadd_rn(acc, __fmul_rn(swts[my_n * k_topk + k], b));
                    }
                }
            }
        }

        if constexpr (!k_streamk) {
            pdl_trigger();
            if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
            __syncthreads();
            if (warp == 0) apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist, tree_mask);
        } else {
            const int total_work = D::k_down_tiles * u_count;
            const int grid_n = static_cast<int>(gridDim.x);
            const int tw0 = tile * u_count;
            const int tw1 = tw0 + u_count - 1;
            const int b0 = (tw0 * grid_n + grid_n - 1) / total_work;
            const int b1 = (tw1 * grid_n + grid_n - 1) / total_work;
            const int n_sharers = b1 - b0 + 1;
            bool do_epi = false;
            if (n_sharers == 1) {
                if (warp < 4 && my_n < m) sbuf[my_n][my_r] = round_bf16(acc);
                __syncthreads();
                do_epi = (warp == 0);
            } else {
                const int slot = static_cast<int>(blockIdx.x) - b0;
                const int stride = m * k_tile;
                if (warp < 4 && my_n < m) {
                    scratch[static_cast<std::size_t>(tile * max_sharers + slot) * stride +
                            my_n * k_tile + my_r] = acc;
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    last = atomicAdd(&arrived[tile], 1u) == static_cast<uint32_t>(n_sharers - 1);
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    if (threadIdx.x == 0) arrived[tile] = 0u;
                    if (warp == 0) {
                        for (int i = lane; i < stride; i += 32) {
                            const int r = i & 15;
                            const int n = i >> 4;
                            float s = 0.0f;
                            for (int sh = 0; sh < n_sharers; ++sh) {
                                s = __fadd_rn(
                                    s, __ldcg(&scratch[static_cast<std::size_t>(tile * max_sharers +
                                                                                sh) *
                                                           stride +
                                                       i]));
                            }
                            sbuf[n][r] = round_bf16(s);
                        }
                        __syncwarp();
                        do_epi = true;
                    }
                }
            }
            if (do_epi) {
                apply_down_epilogue<16, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                                  tree_mask);
            }
            if (ph + 1 < n_phases) __syncthreads();
        }
    }
}

using l2::dispatch_evict;

template <class Fn>
inline void dispatch_tile_spec(const Shape& shape, const char* err, Fn&& fn) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            fn(MoeDims<2304, 1152, 128>{});
            return;
        case TileSpec::h2048_i512_e256:
            fn(MoeDims<2048, 512, 256>{});
            return;
        case TileSpec::generic:
            SEPPIA_CHECK(false, err);
            return;
    }
}

template <class Fn>
inline void dispatch_expert_format(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::nvfp4:  fn(std::integral_constant<ExpertFormat, ExpertFormat::nvfp4>{}); return;
        case ExpertFormat::mxfp8:  fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp8>{}); return;
        case ExpertFormat::bf16:      fn(std::integral_constant<ExpertFormat, ExpertFormat::bf16>{}); return;
        case ExpertFormat::fp8:       fn(std::integral_constant<ExpertFormat, ExpertFormat::fp8>{}); return;
        case ExpertFormat::fp8_block: fn(std::integral_constant<ExpertFormat, ExpertFormat::fp8_block>{}); return;
        case ExpertFormat::int8:      fn(std::integral_constant<ExpertFormat, ExpertFormat::int8>{}); return;
        case ExpertFormat::q4_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_0>{}); return;
        case ExpertFormat::q5_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_0>{}); return;
        case ExpertFormat::q8_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q8_0>{}); return;
        case ExpertFormat::q2_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_k>{}); return;
        case ExpertFormat::q3_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q3_k>{}); return;
        case ExpertFormat::q4_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{}); return;
        case ExpertFormat::q5_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{}); return;
        case ExpertFormat::q6_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q6_k>{}); return;
        case ExpertFormat::iq4_nl: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_nl>{}); return;
        case ExpertFormat::iq4_xs: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{}); return;
        case ExpertFormat::mxfp4:  fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp4>{}); return;
        case ExpertFormat::exl3:   break;
    }
    SEPPIA_UNREACHABLE();
}

template <bool kNeed, int kRows, int kBlocks>
struct Q8SumBuf {
    int16_t v[kRows][kBlocks];
};

template <int kRows, int kBlocks>
struct Q8SumBuf<false, kRows, kBlocks> {
    int16_t v[1][1];
};

template <int kThreads, int kMaxRows, int kCols, bool kNeedSum>
__device__ __forceinline__ void quantize_q8_1_coop(
    const uint16_t* __restrict__ src, int rows, int32_t (&q_qs)[kMaxRows][kCols / 32][8],
    float (&q_d)[kMaxRows][kCols / 32], Q8SumBuf<kNeedSum, kMaxRows, kCols / 32>& q_sum) {
    constexpr int k_blocks = kCols / 32;
    constexpr int k_groups = kThreads >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    const int total = rows * k_blocks;
    for (int bi = grp; bi < total; bi += k_groups) {
        const int r = bi / k_blocks;
        const int b = bi - r * k_blocks;
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        q_qs[r][b][2 * t + 0] = q0;
        q_qs[r][b][2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) q_sum.v[r][b] = static_cast<int16_t>(sq);
        }
        if (t == 0) q_d[r][b] = d;
    }
}

template <ExpertFormat k_fmt>
struct Sb256Lane;

template <>
struct Sb256Lane<ExpertFormat::iq4_xs> {
    int32_t w0[8];
    int32_t w1[8];
    float dl0;
    float dl1;
};

template <>
struct Sb256Lane<ExpertFormat::q4_k> {
    uint4 ql0;
    uint4 ql1;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Lane<ExpertFormat::q5_k> {
    int32_t w0[8];
    int32_t w1[8];
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Lane<ExpertFormat::q6_k> {
    int32_t w0[8];
    int32_t w1[8];
    float d0_lo;
    float d0_hi;
    float d1_lo;
    float d1_hi;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Lane<k_fmt> load_sb256_lane(const uint8_t* row_ptr, int sb, int g,
                                                            int sb_base_lane, uint64_t pol) {
    Sb256Lane<k_fmt> out{};
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        uint32_t hdr0 = 0u;
        uint32_t hdr1 = 0u;
        if (g == 0) {
            hdr0 = l2::ld_u32_hinted<E>(blk, pol);
            hdr1 = l2::ld_u32_hinted<E>(blk + 4, pol);
        }
        hdr0 = __shfl_sync(0xFFFFFFFFu, hdr0, sb_base_lane);
        hdr1 = __shfl_sync(0xFFFFFFFFu, hdr1, sb_base_lane);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr0 & 0xFFFFu));
        const uint32_t sh = hdr0 >> 16;
        const uint32_t sl_b = (hdr1 >> (8 * g)) & 0xFFu;
        const int ls0 = static_cast<int>((sl_b & 0x0Fu) | (((sh >> (4 * g)) & 3u) << 4));
        const int ls1 = static_cast<int>((sl_b >> 4) | (((sh >> (4 * g + 2)) & 3u) << 4));
        out.dl0 = d * static_cast<float>(ls0 - 32);
        out.dl1 = d * static_cast<float>(ls1 - 32);

        const uint8_t* qp = blk + 8 + 32 * g;
        const uint2 a0 = l2::ld_stream_u2<E>(qp + 0, pol);
        const uint2 a1 = l2::ld_stream_u2<E>(qp + 8, pol);
        const uint2 b0 = l2::ld_stream_u2<E>(qp + 16, pol);
        const uint2 b1 = l2::ld_stream_u2<E>(qp + 24, pol);
        const uint32_t qa[4] = {a0.x, a0.y, a1.x, a1.y};
        const uint32_t qb[4] = {b0.x, b0.y, b1.x, b1.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.w0[j] = iq4nl_decode4_nibbles(qa[j] & 0x0F0F0F0Fu);
            out.w0[j + 4] = iq4nl_decode4_nibbles((qa[j] >> 4) & 0x0F0F0F0Fu);
            out.w1[j] = iq4nl_decode4_nibbles(qb[j] & 0x0F0F0F0Fu);
            out.w1[j + 4] = iq4nl_decode4_nibbles((qb[j] >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        if (g == 0) hdr = l2::ld_stream_256b<E>(blk, pol);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base_lane);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base_lane);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base_lane);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base_lane);
        decode_kquant_dm_scales(hdr, g, out.d0, out.d1, out.mn0, out.mn1);
        out.ql0 = l2::ld_stream_256b<E>(blk + 16 + 32 * g, pol);
        out.ql1 = l2::ld_stream_256b<E>(blk + 32 + 32 * g, pol);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        uint4 aux = make_uint4(0u, 0u, 0u, 0u);
        if (g < 3) aux = l2::ld_stream_256b<E>(blk + 16 * g, pol);
        const uint4 hdr = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane));
        const uint4 qh0 = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane + 1),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane + 1));
        const uint4 qh1 = make_uint4(__shfl_sync(0xFFFFFFFFu, aux.x, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.y, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.z, sb_base_lane + 2),
                                     __shfl_sync(0xFFFFFFFFu, aux.w, sb_base_lane + 2));
        decode_kquant_dm_scales(hdr, g, out.d0, out.d1, out.mn0, out.mn1);
        const uint4 ql0 = l2::ld_stream_256b<E>(blk + 48 + 32 * g, pol);
        const uint4 ql1 = l2::ld_stream_256b<E>(blk + 64 + 32 * g, pol);
        const uint32_t qv[8] = {ql0.x, ql0.y, ql0.z, ql0.w, ql1.x, ql1.y, ql1.z, ql1.w};
        const uint32_t hv[8] = {qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out.w0[j] = static_cast<int32_t>((qv[j] & 0x0F0F0F0Fu) | q5k_hi_bit(hv[j], 2 * g));
            out.w1[j] =
                static_cast<int32_t>(((qv[j] >> 4) & 0x0F0F0F0Fu) | q5k_hi_bit(hv[j], 2 * g + 1));
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        // BlockQ6_K is 210B (2 mod 4); odd blocks step back 2B and stitch via prmt.
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
        const int half = g >> 1;
        const int hi_nib = g & 1;
        const int ql_base = half * 16;
        const int qh_base = 32 + half * 8;
        auto read_u32 = [&](int idx) -> uint32_t {
            const uint32_t a = l2::ld_stream_u32<E>(p32 + idx, pol);
            if (!odd) return a;
            const uint32_t b = l2::ld_stream_u32<E>(p32 + idx + 1, pol);
            return prmt(a, b, 0x5432u);
        };
        const uint32_t sc_w = read_u32(48 + g);
        const uint32_t d_raw =
            (g == 0) ? (odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                            : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol)))
                     : 0u;
        const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, d_raw, sb_base_lane);
        const float d =
            quant_f16_to_f32(static_cast<uint16_t>(odd ? (d_w >> 16) : (d_w & 0xFFFFu)));
        out.d0_lo = d * static_cast<float>(static_cast<int8_t>(sc_w & 0xFFu));
        out.d0_hi = d * static_cast<float>(static_cast<int8_t>((sc_w >> 8) & 0xFFu));
        out.d1_lo = d * static_cast<float>(static_cast<int8_t>((sc_w >> 16) & 0xFFu));
        out.d1_hi = d * static_cast<float>(static_cast<int8_t>((sc_w >> 24) & 0xFFu));
        const int q_idx0 = 2 * hi_nib;
        const int q_idx1 = q_idx0 + 1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t qla = read_u32(ql_base + j);
            const uint32_t qlb = read_u32(ql_base + 8 + j);
            const uint32_t qh = read_u32(qh_base + j);
            const uint32_t lo0 = hi_nib ? ((qla >> 4) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu);
            const uint32_t lo1 = hi_nib ? ((qlb >> 4) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
            out.w0[j] = static_cast<int32_t>(q6_sub32_u32(lo0 | q6k_hi2_bits(qh, q_idx0)));
            out.w1[j] = static_cast<int32_t>(q6_sub32_u32(lo1 | q6k_hi2_bits(qh, q_idx1)));
        }
    }
    return out;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_q8(const Sb256Lane<k_fmt>& w, int b0, int b1,
                                              const int32_t (&x_qs)[kBlocks][8],
                                              const float (&x_d)[kBlocks],
                                              const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    int s0 = 0;
    int s1 = 0;
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
        }
        return fmaf(w.dl0 * x_d[b0], static_cast<float>(s0),
                    (w.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint32_t qv[8] = {w.ql0.x, w.ql0.y, w.ql0.z, w.ql0.w,
                                w.ql1.x, w.ql1.y, w.ql1.z, w.ql1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][j], s1);
        }
        const float t0 =
            x_d[b0] * fmaf(w.d0, static_cast<float>(s0), -w.mn0 * static_cast<float>(x_sum[b0]));
        const float t1 =
            x_d[b1] * fmaf(w.d1, static_cast<float>(s1), -w.mn1 * static_cast<float>(x_sum[b1]));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
        }
        const float t0 =
            x_d[b0] * fmaf(w.d0, static_cast<float>(s0), -w.mn0 * static_cast<float>(x_sum[b0]));
        const float t1 =
            x_d[b1] * fmaf(w.d1, static_cast<float>(s1), -w.mn1 * static_cast<float>(x_sum[b1]));
        return t0 + t1;
    } else {
        (void)x_sum;
        int s0_hi = 0;
        int s1_hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(w.w0[j], x_qs[b0][j], s0);
            s0_hi = __dp4a(w.w0[j + 4], x_qs[b0][j + 4], s0_hi);
            s1 = __dp4a(w.w1[j], x_qs[b1][j], s1);
            s1_hi = __dp4a(w.w1[j + 4], x_qs[b1][j + 4], s1_hi);
        }
        const float t0 = x_d[b0] * fmaf(w.d0_lo, static_cast<float>(s0),
                                        w.d0_hi * static_cast<float>(s0_hi));
        const float t1 = x_d[b1] * fmaf(w.d1_lo, static_cast<float>(s1),
                                        w.d1_hi * static_cast<float>(s1_hi));
        return t0 + t1;
    }
}

template <ExpertFormat k_fmt>
struct Sb256Raw4L;

template <>
struct Sb256Raw4L<ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q4_k> {
    uint4 hdr;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q5_k> {
    uint4 hdr;
    uint2 qh;
    uint2 q[4];
};

template <>
struct Sb256Raw4L<ExpertFormat::q6_k> {
    uint32_t w[13];
    uint32_t tail;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw4L<k_fmt> load_sb256_raw_4l(const uint8_t* row_ptr, int sb,
                                                               int g, uint64_t pol) {
    Sb256Raw4L<k_fmt> raw{};
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (g == 0) raw.hdr = l2::ld_stream_u2<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 8 + 32 * s + 8 * g, pol);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ4_K);
        if (g == 0) raw.hdr = l2::ld_stream_256b<E>(blk, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 16 + 32 * s + 8 * g, pol);
        }
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        if (g == 0) raw.hdr = l2::ld_stream_256b<E>(blk, pol);
        raw.qh = l2::ld_stream_u2<E>(blk + 16 + 8 * g, pol);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw.q[s] = l2::ld_stream_u2<E>(blk + 48 + 32 * s + 8 * g, pol);
        }
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            raw.w[j] = l2::ld_stream_u32<E>(p32 + j * 4 + g, pol);
        }
        if (g == 0) {
            raw.tail = odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                           : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol));
        }
    }
    return raw;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_4l_smem(
    const Sb256Raw4L<k_fmt>& raw, int sb, int g, int sb_base,
    const int32_t (&x_qs)[kBlocks][8], const float (&x_d)[kBlocks],
    const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
        const uint32_t hx = __shfl_sync(0xFFFFFFFFu, raw.hdr.x, sb_base);
        const uint32_t hy = __shfl_sync(0xFFFFFFFFu, raw.hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hx & 0xFFFFu));
        const uint32_t sh = hx >> 16;
        const int h = (g & 1) * 2;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ib = 2 * s + (g >> 1);
            const int b = sb * 8 + ib;
            const int ls = static_cast<int>(((hy >> (4 * ib)) & 0x0Fu) |
                                            (((sh >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint2 qv = raw.q[s];
            int dp = __dp4a(iq4nl_decode4_nibbles(qv.x & 0x0F0F0F0Fu), x_qs[b][h + 0], 0);
            dp = __dp4a(iq4nl_decode4_nibbles(qv.y & 0x0F0F0F0Fu), x_qs[b][h + 1], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.x >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 4], dp);
            dp = __dp4a(iq4nl_decode4_nibbles((qv.y >> 4) & 0x0F0F0F0Fu), x_qs[b][h + 5], dp);
            acc = fmaf(dl * x_d[b], static_cast<float>(dp), acc);
        }
        return acc;
    } else if constexpr (k_fmt == ExpertFormat::q4_k ||
                         k_fmt == ExpertFormat::q5_k) {
        uint4 hdr = raw.hdr;
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, sb_base);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, sb_base);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, sb_base);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, sb_base);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t sc0 = 0u, sc1 = 0u, m0 = 0u, m1 = 0u;
            if (s < 2) {
                const int sh = 16 * s;
                sc0 = (hdr.y >> sh) & 63u;
                sc1 = (hdr.y >> (sh + 8)) & 63u;
                m0 = (hdr.z >> sh) & 63u;
                m1 = (hdr.z >> (sh + 8)) & 63u;
            } else {
                const int sh = 16 * (s - 2);
                sc0 = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
                sc1 = ((hdr.w >> (sh + 8)) & 0x0Fu) | (((hdr.y >> (sh + 14)) & 3u) << 4);
                m0 = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
                m1 = ((hdr.w >> (sh + 12)) & 0x0Fu) | (((hdr.z >> (sh + 14)) & 3u) << 4);
            }
            const int b0 = sb * 8 + 2 * s;
            const int b1 = b0 + 1;
            const uint2 qv = raw.q[s];
            uint32_t w0_x = qv.x & 0x0F0F0F0Fu;
            uint32_t w0_y = qv.y & 0x0F0F0F0Fu;
            uint32_t w1_x = (qv.x >> 4) & 0x0F0F0F0Fu;
            uint32_t w1_y = (qv.y >> 4) & 0x0F0F0F0Fu;
            if constexpr (k_fmt == ExpertFormat::q5_k) {
                w0_x |= q5k_hi_bit(raw.qh.x, 2 * s);
                w0_y |= q5k_hi_bit(raw.qh.y, 2 * s);
                w1_x |= q5k_hi_bit(raw.qh.x, 2 * s + 1);
                w1_y |= q5k_hi_bit(raw.qh.y, 2 * s + 1);
            }
            int s0 = __dp4a(static_cast<int32_t>(w0_x), x_qs[b0][2 * g + 0], 0);
            s0 = __dp4a(static_cast<int32_t>(w0_y), x_qs[b0][2 * g + 1], s0);
            int s1 = __dp4a(static_cast<int32_t>(w1_x), x_qs[b1][2 * g + 0], 0);
            s1 = __dp4a(static_cast<int32_t>(w1_y), x_qs[b1][2 * g + 1], s1);
            const float d0 = dm.x * static_cast<float>(sc0);
            const float d1 = dm.x * static_cast<float>(sc1);
            const float mn0 = dm.y * static_cast<float>(m0);
            const float mn1 = dm.y * static_cast<float>(m1);
            const float t0 = x_d[b0] * (g == 0 ? fmaf(d0, static_cast<float>(s0),
                                                      -mn0 * static_cast<float>(x_sum[b0]))
                                               : (d0 * static_cast<float>(s0)));
            const float t1 = x_d[b1] * (g == 0 ? fmaf(d1, static_cast<float>(s1),
                                                      -mn1 * static_cast<float>(x_sum[b1]))
                                               : (d1 * static_cast<float>(s1)));
            acc += t0 + t1;
        }
        return acc;
    } else {
        (void)x_sum;
        const bool odd = (sb & 1) != 0;
        const uint32_t tail0 = __shfl_sync(0xFFFFFFFFu, raw.tail, sb_base);
        const float d =
            quant_f16_to_f32(static_cast<uint16_t>(odd ? (tail0 >> 16) : (tail0 & 0xFFFFu)));
        uint32_t aw[13];
#pragma unroll
        for (int j = 0; j < 13; ++j) {
            const uint32_t next_in_j = __shfl_down_sync(0xFFFFFFFFu, raw.w[j], 1);
            const uint32_t next_j0 =
                (j < 12) ? __shfl_sync(0xFFFFFFFFu, raw.w[j + 1], sb_base) : tail0;
            aw[j] = odd ? prmt(raw.w[j], (g == 3) ? next_j0 : next_in_j, 0x5432u) : raw.w[j];
        }
        uint32_t sc_w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) sc_w[k] = __shfl_sync(0xFFFFFFFFu, aw[12], sb_base + k);
        float acc = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint32_t qh_lo = aw[8 + 2 * half];
            const uint32_t qh_hi = aw[9 + 2 * half];
            const uint32_t ql_a0 = aw[4 * half + 0];
            const uint32_t ql_a1 = aw[4 * half + 1];
            const uint32_t ql_b0 = aw[4 * half + 2];
            const uint32_t ql_b1 = aw[4 * half + 3];
#pragma unroll
            for (int q_idx = 0; q_idx < 4; ++q_idx) {
                const int sub = 4 * half + q_idx;
                const int b = sb * 8 + sub;
                const uint32_t ql0 = (q_idx & 1) ? ql_b0 : ql_a0;
                const uint32_t ql1 = (q_idx & 1) ? ql_b1 : ql_a1;
                const uint32_t lo0 = (q_idx >= 2) ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (q_idx >= 2) ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu);
                const int32_t w_lo =
                    static_cast<int32_t>(q6_sub32_u32(lo0 | q6k_hi2_bits(qh_lo, q_idx)));
                const int32_t w_hi =
                    static_cast<int32_t>(q6_sub32_u32(lo1 | q6k_hi2_bits(qh_hi, q_idx)));
                const int dp0 = __dp4a(w_lo, x_qs[b][g], 0);
                const int dp1 = __dp4a(w_hi, x_qs[b][g + 4], 0);
                const uint32_t sw = sc_w[sub >> 1];
                const int sh = (sub & 1) * 16;
                const int sc0 = static_cast<int>(static_cast<int8_t>((sw >> sh) & 0xFFu));
                const int sc1 = static_cast<int>(static_cast<int8_t>((sw >> (sh + 8)) & 0xFFu));
                acc = fmaf(d * x_d[b], static_cast<float>(sc0 * dp0 + sc1 * dp1), acc);
            }
        }
        return acc;
    }
}

template <int kH, int kI, ExpertFormat k_fmt, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, k_fmt == ExpertFormat::q6_k ? 2 : 3)
moe_up_q8_m1_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, uint16_t* __restrict__ out) {
    static_assert(kH == 2048 && k_topk == 8);
    constexpr int k_warps = 8;
    constexpr int k_blocks = kH / 32;
    constexpr int k_total_tasks = k_topk * kI;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[1][k_blocks][8];
    __shared__ float q_d[1][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, 1, k_blocks> q_sum;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int grid_x = static_cast<int>(gridDim.x);
    const int stride = k_warps * grid_x;
    const int task0 = warp * grid_x + static_cast<int>(blockIdx.x);
    const int slot = task0 & (k_topk - 1);
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + slot);
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    auto gate_row = [&](int col) -> std::size_t {
        return k_split ? (ebase + col) : (ebase + 2 * col);
    };
    auto up_row = [&](int col) -> std::size_t {
        return k_split ? (ebase + kI + col) : (ebase + 2 * col + 1);
    };

    Sb256Raw4L<k_fmt> r_gate{};
    if (task0 < k_total_tasks) {
        r_gate = load_sb256_raw_4l<k_fmt, E>(w + gate_row(task0 >> 3) * k_rb, sb, g, pol);
    }

    quantize_q8_1_coop<256, 1, kH, k_need_sum>(x, 1, q_qs, q_d, q_sum);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

#pragma unroll 1
    for (int task = task0; task < k_total_tasks; task += stride) {
        const int col = task >> 3;
        const Sb256Raw4L<k_fmt> r_up =
            load_sb256_raw_4l<k_fmt, E>(w + up_row(col) * k_rb, sb, g, pol);
        const float dg = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
            r_gate, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
        const int next_task = task + stride;
        if (next_task < k_total_tasks) {
            r_gate = load_sb256_raw_4l<k_fmt, E>(w + gate_row(next_task >> 3) * k_rb, sb, g, pol);
        }
        const float du = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
            r_up, sb, g, sb_base, q_qs[0], q_d[0], q_sum.v[0]));
        if (lane == 0) {
            out[static_cast<std::size_t>(slot) * kI + col] =
                f32_to_bf16_bits(swiglu_act<k_softcap>(dg, du));
        }
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_q8_multi_fast_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                            const uint8_t* __restrict__ w, int m, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = 8;
    constexpr int k_pairs_per_warp = 2;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);

    __shared__ int32_t q_qs[k_max_m][k_blocks][8];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_m, k_blocks> q_sum;
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ int tok_id[k_max_m];
    __shared__ uint8_t tok_km[k_max_m];
    __shared__ int ntok;
    __shared__ float s_gate[k_warps][k_max_m];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
        if (lane == 0) {
            const int u = static_cast<int>(blockIdx.y);
            int nt = 0;
            if (u < nuniq) {
                const uint64_t mask = umask[u];
#pragma unroll
                for (int mi = 0; mi < k_max_m; ++mi) {
                    const uint32_t km =
                        mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
                    if (km != 0u) {
                        tok_id[nt] = mi;
                        tok_km[nt] = static_cast<uint8_t>(km);
                        ++nt;
                    }
                }
            }
            ntok = nt;
        }
    }
    __syncthreads();

    const int u = static_cast<int>(blockIdx.y);
    if (u >= nuniq) return;

    const int nt = ntok;
    const int e = uexp[u];
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * kI);
    const int col0 = static_cast<int>(blockIdx.x) * (k_warps * k_pairs_per_warp) +
                     warp * k_pairs_per_warp;
    const std::size_t gr0 = k_split ? (ebase + col0) : (ebase + 2 * col0);
    const std::size_t ur0 = k_split ? (ebase + kI + col0) : (ebase + 2 * col0 + 1);
    const std::size_t gr1 = k_split ? (ebase + col0 + 1) : (ebase + 2 * (col0 + 1));
    const std::size_t ur1 = k_split ? (ebase + kI + col0 + 1) : (ebase + 2 * (col0 + 1) + 1);

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = nt * k_blocks;
        for (int bi = grp; bi < total; bi += 64) {
            const int ti = bi / k_blocks;
            const int b = bi - ti * k_blocks;
            const int mi = tok_id[ti];
            const uint4 v = load_ro_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
            __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                        __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
            vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                     __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
            const float2 fm = __bfloat1622float2(vm);
            float amax = fmaxf(fm.x, fm.y);
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
            const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
            q_qs[ti][b][2 * t + 0] = q0;
            q_qs[ti][b][2 * t + 1] = q1;
            if constexpr (k_need_sum) {
                int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
                sq += __shfl_xor_sync(gmask, sq, 2);
                sq += __shfl_xor_sync(gmask, sq, 1);
                if (t == 0) q_sum.v[ti][b] = static_cast<int16_t>(sq);
            }
            if (t == 0) q_d[ti][b] = d;
        }
    }
    const Sb256Raw4L<k_fmt> r0 = load_sb256_raw_4l<k_fmt, E>(w + gr0 * k_rb, sb, g, pol);
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    auto eval_gate = [&](const Sb256Raw4L<k_fmt>& wg) {
        for (int ti = 0; ti < nt; ++ti) {
            const float dg = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wg, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) s_gate[warp][ti] = dg;
        }
    };
    auto eval_up_store = [&](const Sb256Raw4L<k_fmt>& wu, int col) {
        for (int ti = 0; ti < nt; ++ti) {
            const float du = warp_sum(dot_sb256_4l_smem<k_fmt, k_blocks, k_need_sum>(
                wu, sb, g, sb_base, q_qs[ti], q_d[ti], q_sum.v[k_need_sum ? ti : 0]));
            if (lane == 0) {
                const uint16_t bits = f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][ti], du));
                const int mi = tok_id[ti];
                uint32_t km = static_cast<uint32_t>(tok_km[ti]);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
    };

    const Sb256Raw4L<k_fmt> r1 = load_sb256_raw_4l<k_fmt, E>(w + ur0 * k_rb, sb, g, pol);
    eval_gate(r0);
    const Sb256Raw4L<k_fmt> r2 = load_sb256_raw_4l<k_fmt, E>(w + gr1 * k_rb, sb, g, pol);
    eval_up_store(r1, col0);
    const Sb256Raw4L<k_fmt> r3 = load_sb256_raw_4l<k_fmt, E>(w + ur1 * k_rb, sb, g, pol);
    eval_gate(r2);
    pdl_trigger();
    eval_up_store(r3, col0 + 1);
}
struct alignas(16) Q8Block {
    int32_t qs[8];
    float d;
    int32_t sum;
    int32_t pad[2];
};
static_assert(sizeof(Q8Block) == 48 && alignof(Q8Block) == 16);

template <int kCols, bool kNeedSum>
__global__ void __launch_bounds__(64, 8)
quantize_q8_1_global_kernel(const uint16_t* __restrict__ src, int rows, Q8Block* __restrict__ dst) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    for (int b = grp; b < k_blocks; b += 16) {
        const uint4 v = load_ro_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        Q8Block* blk = dst + static_cast<std::size_t>(r) * k_blocks + b;
        blk->qs[2 * t + 0] = q0;
        blk->qs[2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) blk->sum = sq;
        }
        if (t == 0) blk->d = d;
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt>
struct Sb256Raw8L;

template <>
struct Sb256Raw8L<ExpertFormat::q4_k> {
    uint4 hdr;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::iq4_xs> {
    uint2 hdr;
    uint2 q0;
    uint2 q1;
};

template <>
struct Sb256Raw8L<ExpertFormat::q5_k> {
    uint4 hdr_qh;
    uint4 ql;
};

template <>
struct Sb256Raw8L<ExpertFormat::q6_k> {
    uint32_t ql[4];
    uint32_t qh[2];
    uint32_t sc_d;
};

template <ExpertFormat k_fmt>
struct Sb256Dec8L;

template <>
struct Sb256Dec8L<ExpertFormat::q4_k> {
    uint4 ql;
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::iq4_xs> {
    int32_t w0[4];
    int32_t w1[4];
    float dl0;
    float dl1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q5_k> {
    int32_t w0[4];
    int32_t w1[4];
    float d0;
    float d1;
    float mn0;
    float mn1;
};

template <>
struct Sb256Dec8L<ExpertFormat::q6_k> {
    int32_t w[8];
    uint32_t sc0;
    uint32_t sc1;
    float d;
};

template <ExpertFormat k_fmt, l2::Evict E>
__device__ __forceinline__ Sb256Raw8L<k_fmt> load_sb256_raw_8l(const uint8_t* row_ptr, int sb,
                                                               int l8, uint64_t pol) {
    Sb256Raw8L<k_fmt> raw{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int l16 = (sb << 3) | l8;
        raw.ql = l2::ld_stream_256b<E>(row_ptr + 16 * l16, pol);
        if (l16 < 2) raw.hdr = l2::ld_stream_256b<E>(row_ptr + 256 + 16 * l16, pol);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockIQ4_XS);
        if (l8 == 0) raw.hdr = l2::ld_stream_u2<E>(blk, pol);
        raw.q0 = l2::ld_stream_u2<E>(blk + 8 + 8 * l8, pol);
        raw.q1 = l2::ld_stream_u2<E>(blk + 72 + 8 * l8, pol);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ5_K);
        raw.ql = l2::ld_stream_256b<E>(blk + 48 + 16 * l8, pol);
        if (l8 < 3) raw.hdr_qh = l2::ld_stream_256b<E>(blk + 16 * l8, pol);
    } else {
        const uint8_t* blk = row_ptr + static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* p32 = reinterpret_cast<const uint32_t*>(odd ? (blk - 2) : blk);
        raw.ql[0] = l2::ld_stream_u32<E>(p32 + 0 + l8, pol);
        raw.ql[1] = l2::ld_stream_u32<E>(p32 + 8 + l8, pol);
        raw.ql[2] = l2::ld_stream_u32<E>(p32 + 16 + l8, pol);
        raw.ql[3] = l2::ld_stream_u32<E>(p32 + 24 + l8, pol);
        raw.qh[0] = l2::ld_stream_u32<E>(p32 + 32 + l8, pol);
        raw.qh[1] = l2::ld_stream_u32<E>(p32 + 40 + l8, pol);
        if (l8 < 4) {
            raw.sc_d = l2::ld_stream_u32<E>(p32 + 48 + l8, pol);
        } else if (l8 == 4) {
            raw.sc_d = odd ? l2::ld_stream_u32<E>(p32 + 52, pol)
                           : static_cast<uint32_t>(l2::ld_stream_u16<E>(blk + 208, pol));
        }
    }
    return raw;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ Sb256Dec8L<k_fmt> decode_sb256_8l(const Sb256Raw8L<k_fmt>& raw, int l8,
                                                             int sb_base, uint32_t hmask) {
    Sb256Dec8L<k_fmt> dec{};
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int hw_base = sb_base & ~15;
        const int sb = (sb_base >> 3) & 1;
        const int hdr_src = hw_base + (sb == 0 ? 0 : 9);
        uint4 hdr;
        hdr.x = __shfl_sync(hmask, raw.ql.x, hdr_src);
        hdr.y = __shfl_sync(hmask, raw.ql.y, hdr_src);
        hdr.z = __shfl_sync(hmask, raw.ql.z, hdr_src);
        hdr.w = __shfl_sync(hmask, raw.ql.w, hdr_src);
        const int ql_src = (sb == 0) ? (hw_base + 1 + l8)
                                     : (l8 < 6 ? (hw_base + 10 + l8) : (hw_base + l8 - 6));
        const uint4 q_a = make_uint4(__shfl_sync(hmask, raw.ql.x, ql_src),
                                     __shfl_sync(hmask, raw.ql.y, ql_src),
                                     __shfl_sync(hmask, raw.ql.z, ql_src),
                                     __shfl_sync(hmask, raw.ql.w, ql_src));
        const uint4 q_b = make_uint4(__shfl_sync(hmask, raw.hdr.x, ql_src),
                                     __shfl_sync(hmask, raw.hdr.y, ql_src),
                                     __shfl_sync(hmask, raw.hdr.z, ql_src),
                                     __shfl_sync(hmask, raw.hdr.w, ql_src));
        const bool from_tail = (sb == 1 && l8 >= 6);
        dec.ql = from_tail ? q_b : q_a;
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        uint2 hdr = raw.hdr;
        hdr.x = __shfl_sync(hmask, hdr.x, sb_base);
        hdr.y = __shfl_sync(hmask, hdr.y, sb_base);
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t sh = hdr.x >> 16;
        const int ib0 = l8 >> 1;
        const int ib1 = ib0 + 4;
        const int ls0 = static_cast<int>(((hdr.y >> (4 * ib0)) & 0x0Fu) |
                                         (((sh >> (2 * ib0)) & 3u) << 4));
        const int ls1 = static_cast<int>(((hdr.y >> (4 * ib1)) & 0x0Fu) |
                                         (((sh >> (2 * ib1)) & 3u) << 4));
        dec.dl0 = d * static_cast<float>(ls0 - 32);
        dec.dl1 = d * static_cast<float>(ls1 - 32);
        dec.w0[0] = iq4nl_decode4_nibbles(raw.q0.x & 0x0F0F0F0Fu);
        dec.w0[1] = iq4nl_decode4_nibbles(raw.q0.y & 0x0F0F0F0Fu);
        dec.w0[2] = iq4nl_decode4_nibbles((raw.q0.x >> 4) & 0x0F0F0F0Fu);
        dec.w0[3] = iq4nl_decode4_nibbles((raw.q0.y >> 4) & 0x0F0F0F0Fu);
        dec.w1[0] = iq4nl_decode4_nibbles(raw.q1.x & 0x0F0F0F0Fu);
        dec.w1[1] = iq4nl_decode4_nibbles(raw.q1.y & 0x0F0F0F0Fu);
        dec.w1[2] = iq4nl_decode4_nibbles((raw.q1.x >> 4) & 0x0F0F0F0Fu);
        dec.w1[3] = iq4nl_decode4_nibbles((raw.q1.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const uint4 hdr = make_uint4(__shfl_sync(hmask, raw.hdr_qh.x, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.y, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.z, sb_base),
                                     __shfl_sync(hmask, raw.hdr_qh.w, sb_base));
        const int qh_src = sb_base + 1 + (l8 & 1);
        const uint32_t qh[4] = {__shfl_sync(hmask, raw.hdr_qh.x, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.y, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.z, qh_src),
                                __shfl_sync(hmask, raw.hdr_qh.w, qh_src)};
        const uint32_t ql[4] = {raw.ql.x, raw.ql.y, raw.ql.z, raw.ql.w};
        const int g = l8 >> 1;
        decode_kquant_dm_scales(hdr, g, dec.d0, dec.d1, dec.mn0, dec.mn1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dec.w0[j] = static_cast<int32_t>((ql[j] & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g));
            dec.w1[j] =
                static_cast<int32_t>(((ql[j] >> 4) & 0x0F0F0F0Fu) | q5k_hi_bit(qh[j], 2 * g + 1));
        }
    } else {
        const bool odd = ((sb_base >> 3) & 1) != 0;
        uint32_t u[6] = {raw.ql[0], raw.ql[1], raw.ql[2], raw.ql[3], raw.qh[0], raw.qh[1]};
        const uint32_t sc0_l0 = __shfl_sync(hmask, raw.sc_d, sb_base);
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const uint32_t next_l = __shfl_down_sync(hmask, u[k], 1);
            const uint32_t next_0 = (k < 5) ? __shfl_sync(hmask, u[k + 1], sb_base) : sc0_l0;
            u[k] = odd ? prmt(u[k], (l8 == 7) ? next_0 : next_l, 0x5432u) : u[k];
        }
        const uint32_t sc_next = __shfl_down_sync(hmask, raw.sc_d, 1);
        const uint32_t sc_a = odd ? prmt(raw.sc_d, sc_next, 0x5432u) : raw.sc_d;
        const uint32_t d_w = __shfl_sync(hmask, raw.sc_d, sb_base + 4);
        dec.d = quant_f16_to_f32(static_cast<uint16_t>(odd ? (d_w >> 16) : (d_w & 0xFFFFu)));
        const uint32_t sw0 = __shfl_sync(hmask, sc_a, sb_base + 0);
        const uint32_t sw1 = __shfl_sync(hmask, sc_a, sb_base + 1);
        const uint32_t sw2 = __shfl_sync(hmask, sc_a, sb_base + 2);
        const uint32_t sw3 = __shfl_sync(hmask, sc_a, sb_base + 3);
        const uint32_t sel = (l8 < 4) ? 0x6420u : 0x7531u;
        dec.sc0 = prmt(sw0, sw1, sel);
        dec.sc1 = prmt(sw2, sw3, sel);
        dec.w[0] = static_cast<int32_t>(q6_sub32_u32((u[0] & 0x0F0F0F0Fu) | ((u[4] << 4) & 0x30303030u)));
        dec.w[1] = static_cast<int32_t>(q6_sub32_u32((u[1] & 0x0F0F0F0Fu) | ((u[4] << 2) & 0x30303030u)));
        dec.w[2] = static_cast<int32_t>(q6_sub32_u32(((u[0] >> 4) & 0x0F0F0F0Fu) | (u[4] & 0x30303030u)));
        dec.w[3] = static_cast<int32_t>(q6_sub32_u32(((u[1] >> 4) & 0x0F0F0F0Fu) | ((u[4] >> 2) & 0x30303030u)));
        dec.w[4] = static_cast<int32_t>(q6_sub32_u32((u[2] & 0x0F0F0F0Fu) | ((u[5] << 4) & 0x30303030u)));
        dec.w[5] = static_cast<int32_t>(q6_sub32_u32((u[3] & 0x0F0F0F0Fu) | ((u[5] << 2) & 0x30303030u)));
        dec.w[6] = static_cast<int32_t>(q6_sub32_u32(((u[2] >> 4) & 0x0F0F0F0Fu) | (u[5] & 0x30303030u)));
        dec.w[7] = static_cast<int32_t>(q6_sub32_u32(((u[3] >> 4) & 0x0F0F0F0Fu) | ((u[5] >> 2) & 0x30303030u)));
    }
    return dec;
}

template <ExpertFormat k_fmt, int kBlocks, bool kNeedSum>
__device__ __forceinline__ float dot_sb256_8l_smem(
    const Sb256Dec8L<k_fmt>& dec, int sb, int l8, const int32_t (&x_qs)[kBlocks][8],
    const float (&x_d)[kBlocks], const int16_t (&x_sum)[kNeedSum ? kBlocks : 1]) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), x_qs[b0][woff + j], s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu), x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        (void)x_sum;
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        int s0 = __dp4a(dec.w0[0], x_qs[b0][h + 0], 0);
        s0 = __dp4a(dec.w0[1], x_qs[b0][h + 1], s0);
        s0 = __dp4a(dec.w0[2], x_qs[b0][h + 4], s0);
        s0 = __dp4a(dec.w0[3], x_qs[b0][h + 5], s0);
        int s1 = __dp4a(dec.w1[0], x_qs[b1][h + 0], 0);
        s1 = __dp4a(dec.w1[1], x_qs[b1][h + 1], s1);
        s1 = __dp4a(dec.w1[2], x_qs[b1][h + 4], s1);
        s1 = __dp4a(dec.w1[3], x_qs[b1][h + 5], s1);
        return fmaf(dec.dl0 * x_d[b0], static_cast<float>(s0),
                    (dec.dl1 * x_d[b1]) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const int woff = h * 4;
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], x_qs[b0][woff + j], s0);
            s1 = __dp4a(dec.w1[j], x_qs[b1][woff + j], s1);
        }
        const float t0 = x_d[b0] * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                                  -dec.mn0 * static_cast<float>(x_sum[b0]))
                                           : (dec.d0 * static_cast<float>(s0)));
        const float t1 = x_d[b1] * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                                  -dec.mn1 * static_cast<float>(x_sum[b1]))
                                           : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        (void)x_sum;
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int b = sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], x_qs[b][l8], 0);
            acc = fmaf(dec.d * x_d[b], static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_sb256_8l_global(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                     const Q8Block* __restrict__ qrow) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
        const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
        const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(static_cast<int32_t>(qv[j] & 0x0F0F0F0Fu), static_cast<int32_t>(xv0[j]), s0);
            s1 = __dp4a(static_cast<int32_t>((qv[j] >> 4) & 0x0F0F0F0Fu),
                        static_cast<int32_t>(xv1[j]), s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0a = load_ro_u4(qb0->qs + 0);
        const uint4 x0b = load_ro_u4(qb0->qs + 4);
        const uint4 x1a = load_ro_u4(qb1->qs + 0);
        const uint4 x1b = load_ro_u4(qb1->qs + 4);
        int s0 = __dp4a(dec.w0[0], static_cast<int32_t>(h == 0 ? x0a.x : x0a.z), 0);
        s0 = __dp4a(dec.w0[1], static_cast<int32_t>(h == 0 ? x0a.y : x0a.w), s0);
        s0 = __dp4a(dec.w0[2], static_cast<int32_t>(h == 0 ? x0b.x : x0b.z), s0);
        s0 = __dp4a(dec.w0[3], static_cast<int32_t>(h == 0 ? x0b.y : x0b.w), s0);
        int s1 = __dp4a(dec.w1[0], static_cast<int32_t>(h == 0 ? x1a.x : x1a.z), 0);
        s1 = __dp4a(dec.w1[1], static_cast<int32_t>(h == 0 ? x1a.y : x1a.w), s1);
        s1 = __dp4a(dec.w1[2], static_cast<int32_t>(h == 0 ? x1b.x : x1b.z), s1);
        s1 = __dp4a(dec.w1[3], static_cast<int32_t>(h == 0 ? x1b.y : x1b.w), s1);
        return fmaf(dec.dl0 * load_ro_f32(&qb0->d), static_cast<float>(s0),
                    (dec.dl1 * load_ro_f32(&qb1->d)) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = load_ro_u4(qb0->qs + h * 4);
        const uint4 x1 = load_ro_u4(qb1->qs + h * 4);
        const int32_t xv0[4] = {static_cast<int32_t>(x0.x), static_cast<int32_t>(x0.y),
                                static_cast<int32_t>(x0.z), static_cast<int32_t>(x0.w)};
        const int32_t xv1[4] = {static_cast<int32_t>(x1.x), static_cast<int32_t>(x1.y),
                                static_cast<int32_t>(x1.z), static_cast<int32_t>(x1.w)};
        int s0 = 0;
        int s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = __dp4a(dec.w0[j], xv0[j], s0);
            s1 = __dp4a(dec.w1[j], xv1[j], s1);
        }
        const float xd0 = load_ro_f32(&qb0->d);
        const float xd1 = load_ro_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(load_ro_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(load_ro_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const Q8Block* qb = qrow + sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], load_ro_i32(qb->qs + l8), 0);
            acc = fmaf(dec.d * load_ro_f32(&qb->d), static_cast<float>(sc_i * dp), acc);
        }
        return acc;
    }
}

__device__ __forceinline__ float dot_q4k_8l_bf16(const Sb256Dec8L<ExpertFormat::q4_k>& dec,
                                                 int sb, int l8, const uint16_t* __restrict__ act_row) {
    const int g = l8 >> 1;
    const int h = l8 & 1;
    const int col0 = sb * 256 + g * 64 + h * 16;
    const int col1 = col0 + 32;
    const uint32_t qv[4] = {dec.ql.x, dec.ql.y, dec.ql.z, dec.ql.w};
    const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
    __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
    auto accum_pair = [&](uint32_t qword, uint32_t ax0, uint32_t ax1, uint32_t bx0, uint32_t bx1) {
        const uint32_t lo = qword & 0x0F0F0F0Fu;
        const uint32_t hi = (qword >> 4) & 0x0F0F0F0Fu;
        const uint32_t wl0_u = prmt(lo, 0x00000043u, 0x4140u);
        const uint32_t wl1_u = prmt(lo, 0x00000043u, 0x4342u);
        const uint32_t wh0_u = prmt(hi, 0x00000043u, 0x4140u);
        const uint32_t wh1_u = prmt(hi, 0x00000043u, 0x4342u);
        const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
        const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
        const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
        const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
        sx0 = __hadd2(sx0, __hadd2(a0, a1));
        s0 = __hfma2(wl0, a0, s0);
        s0 = __hfma2(wl1, a1, s0);
        sx1 = __hadd2(sx1, __hadd2(b0, b1));
        s1 = __hfma2(wh0, b0, s1);
        s1 = __hfma2(wh1, b1, s1);
    };
    {
        const uint4 x0a = load_ro_u4(act_row + col0);
        const uint4 x1a = load_ro_u4(act_row + col1);
        accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y);
        accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w);
    }
    {
        const uint4 x0b = load_ro_u4(act_row + col0 + 8);
        const uint4 x1b = load_ro_u4(act_row + col1 + 8);
        accum_pair(qv[2], x0b.x, x0b.y, x1b.x, x1b.y);
        accum_pair(qv[3], x0b.z, x0b.w, x1b.z, x1b.w);
    }
    const float2 fs0 = __bfloat1622float2(s0);
    const float2 fs1 = __bfloat1622float2(s1);
    const float2 fx0 = __bfloat1622float2(sx0);
    const float2 fx1 = __bfloat1622float2(sx1);
    return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
           fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_kquant_8l_bf16(const Sb256Dec8L<k_fmt>& dec, int sb, int l8,
                                                    const uint16_t* __restrict__ act_row) {
    if constexpr (k_fmt == ExpertFormat::q4_k) {
        return dot_q4k_8l_bf16(dec, sb, l8, act_row);
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int col0 = sb * 256 + g * 64 + h * 16;
        const int col1 = col0 + 32;
        const __nv_bfloat162 k128 = __float2bfloat162_rn(128.0f);
        __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx0 = __float2bfloat162_rn(0.0f);
        __nv_bfloat162 sx1 = __float2bfloat162_rn(0.0f);
        auto accum_pair = [&](uint32_t w0, uint32_t w1, uint32_t ax0, uint32_t ax1, uint32_t bx0,
                              uint32_t bx1) {
            const uint32_t wl0_u = prmt(w0, 0x00000043u, 0x4140u);
            const uint32_t wl1_u = prmt(w0, 0x00000043u, 0x4342u);
            const uint32_t wh0_u = prmt(w1, 0x00000043u, 0x4140u);
            const uint32_t wh1_u = prmt(w1, 0x00000043u, 0x4342u);
            const __nv_bfloat162 wl0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl0_u), k128);
            const __nv_bfloat162 wl1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wl1_u), k128);
            const __nv_bfloat162 wh0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh0_u), k128);
            const __nv_bfloat162 wh1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&wh1_u), k128);
            const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&ax0);
            const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&ax1);
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bx0);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bx1);
            sx0 = __hadd2(sx0, __hadd2(a0, a1));
            s0 = __hfma2(wl0, a0, s0);
            s0 = __hfma2(wl1, a1, s0);
            sx1 = __hadd2(sx1, __hadd2(b0, b1));
            s1 = __hfma2(wh0, b0, s1);
            s1 = __hfma2(wh1, b1, s1);
        };
        {
            const uint4 x0a = load_ro_u4(act_row + col0);
            const uint4 x1a = load_ro_u4(act_row + col1);
            accum_pair(static_cast<uint32_t>(dec.w0[0]), static_cast<uint32_t>(dec.w1[0]), x0a.x,
                       x0a.y, x1a.x, x1a.y);
            accum_pair(static_cast<uint32_t>(dec.w0[1]), static_cast<uint32_t>(dec.w1[1]), x0a.z,
                       x0a.w, x1a.z, x1a.w);
        }
        {
            const uint4 x0b = load_ro_u4(act_row + col0 + 8);
            const uint4 x1b = load_ro_u4(act_row + col1 + 8);
            accum_pair(static_cast<uint32_t>(dec.w0[2]), static_cast<uint32_t>(dec.w1[2]), x0b.x,
                       x0b.y, x1b.x, x1b.y);
            accum_pair(static_cast<uint32_t>(dec.w0[3]), static_cast<uint32_t>(dec.w1[3]), x0b.z,
                       x0b.w, x1b.z, x1b.w);
        }
        const float2 fs0 = __bfloat1622float2(s0);
        const float2 fs1 = __bfloat1622float2(s1);
        const float2 fx0 = __bfloat1622float2(sx0);
        const float2 fx1 = __bfloat1622float2(sx1);
        return fmaf(dec.d0, fs0.x + fs0.y, -dec.mn0 * (fx0.x + fx0.y)) +
               fmaf(dec.d1, fs1.x + fs1.y, -dec.mn1 * (fx1.x + fx1.y));
    } else {
        const __nv_bfloat162 k160 = __float2bfloat162_rn(160.0f);
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const uint2 x = __ldg(reinterpret_cast<const uint2*>(act_row + sb * 256 + sub * 32 +
                                                                 l8 * 4));
            const uint32_t u_raw = (static_cast<uint32_t>(dec.w[sub]) ^ 0x80808080u) - 0x60606060u;
            const uint32_t w0_u = prmt(u_raw, 0x00000043u, 0x4140u);
            const uint32_t w1_u = prmt(u_raw, 0x00000043u, 0x4342u);
            const __nv_bfloat162 w0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w0_u), k160);
            const __nv_bfloat162 w1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&w1_u), k160);
            const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
            const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
            const float2 f = __bfloat1622float2(__hfma2(w1, x1, __hmul2(w0, x0)));
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const float sc =
                static_cast<float>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            acc = fmaf(dec.d * sc, f.x + f.y, acc);
        }
        return acc;
    }
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E, int kWarpsPerRow = 1>
__global__ void __launch_bounds__(64 * kWarpsPerRow,
                                  ((k_fmt == ExpertFormat::q4_k) ? 16 : 12) / kWarpsPerRow)
moe_down_kquant_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    static_assert(k_topk == 8);
    static_assert(kWarpsPerRow == 1 || kWarpsPerRow == 2);
    constexpr int k_rows = 2;
    constexpr int k_steps = 4 / kWarpsPerRow;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_local = (kWarpsPerRow == 1) ? warp : (warp & 1);
    const int slot_grp = (kWarpsPerRow == 1) ? 0 : (warp >> 1);
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int row_i = static_cast<int>(blockIdx.x) * k_rows + row_local;
    const std::size_t row_off = static_cast<std::size_t>(row_i);
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    Sb256Raw8L<k_fmt> nxt = load_slot(slot_grp * (2 * k_steps) + hw);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < k_steps; ++step) {
        const int slot = slot_grp * (2 * k_steps) + 2 * step + hw;
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (step + 1 < k_steps) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot =
            dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(load_ro_f32(wts + slot), round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    if constexpr (kWarpsPerRow == 1) {
        if (lane == 0) {
            apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
        }
    } else {
        __shared__ float s_row[k_rows];
        if (slot_grp == 1 && lane == 0) s_row[row_local] = acc;
        __syncthreads();
        if (slot_grp == 0 && lane == 0) {
            acc = __fadd_rn(acc, s_row[row_local]);
            apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
        }
    }
    pdl_trigger();
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_q8_m1_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_topk, k_blocks> q_sum;
    __shared__ float s_wts[k_topk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t pol = l2::policy<E>();

    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    Sb256Raw8L<k_fmt> pref[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int e = load_ro_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        pref[step] = load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    }

    pdl_wait();
    if (tid < k_topk) {
        s_wts[tid] = load_ro_f32(wts + tid);
    }
    quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(pref[step], l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(
            dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(s_wts[slot], round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_multi_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_in_blk = warp & 3;
    const int wgrp = warp >> 2;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + r_in_blk;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int u0 = wgrp * 2 + hw;
    Sb256Raw8L<k_fmt> nxt{};
    if (u0 < u_count) nxt = load_u(u0);

#pragma unroll 1
    for (int u = u0; u < u_count; u += 4) {
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (u + 4 < u_count) nxt = load_u(u + 4);
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_8l_global<k_fmt>(
                    dec, sb, l8, q_act + static_cast<std::size_t>(sl) * k_blocks);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0) wred[wgrp][mi][r_in_blk] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (threadIdx.x < k_rows * m) {
            const int r = static_cast<int>(threadIdx.x) & 3;
            const int mi = static_cast<int>(threadIdx.x) >> 2;
            out[static_cast<std::size_t>(mi) * kH + static_cast<std::size_t>(tile) * k_rows + r] =
                round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
        }
        return;
    }
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & 3;
        const int mi = static_cast<int>(threadIdx.x) >> 2;
        sbuf[mi][r] = round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 1)
moe_down_q8_multi_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_max_slots][k_blocks][8];
    __shared__ float q_d[k_max_slots][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_slots, k_blocks> q_sum;
    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float pbuf[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_grp = warp & 1;
    const int p = warp >> 1;
    const int r_in_w = lane >> 3;
    const int sb = (lane >> 2) & 1;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int b0 = sb * 8 + 2 * g;
    const int b1 = b0 + 1;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, q_qs, q_d, q_sum);
    __syncthreads();

    const int u_count = nuniq;
    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

#pragma unroll 1
    for (int u = p; u < u_count; u += 2) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row = static_cast<std::size_t>(e) * kH +
                                static_cast<std::size_t>(tile) * k_rows + r_grp * 4 + r_in_w;
        const Sb256Lane<k_fmt> wl = load_sb256_lane<k_fmt, E>(w + row * k_rb, sb, g, sb_base, pol);
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(
                    wl, b0, b1, q_qs[sl], q_d[sl], q_sum.v[k_need_sum ? sl : 0]);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    if ((lane & 7) == 0) {
        const int r = r_grp * 4 + r_in_w;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) pbuf[p][mi][r] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & (k_rows - 1);
        const int mi = static_cast<int>(threadIdx.x) >> 3;
        sbuf[mi][r] = round_bf16(__fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_softcap>
inline void launch_up_fast_impl(const uint16_t* x, int m, const int32_t* idx, const Expert& expert,
                                uint16_t* out, const LaunchPolicy& policy, bool split,
                                bool evict_first, bool enable_pdl, cudaStream_t stream,
                                const float2* delta_gu) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int gy =
        m == 1 ? k_topk
               : std::min(m * k_topk,
                          (k_fmt == 0 || k_fmt == 2) ? (policy.sms >= 100 ? 48 : 24) : 16);
    const dim3 grid(2 * kI / k_tile, gy);
    dispatch_bool(split, [&](auto split_c) {
        dispatch_evict(evict_first, [&](auto evict_c) {
            if constexpr (k_fmt == 0 && (kH % 256) == 0 && kH >= 512 && (kH / 256) <= 32) {
                if (m == 1 && !std::decay_t<decltype(split_c)>::value) {
                    const int grid_x = pick_persistent_grid(k_topk * kI, k_topk, sms, 4);
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_stream_nvfp4_interleaved_kernel<
                            kH, kI, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, wf, out,
                        delta_gu));
                    return;
                }
                if (m > 1) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_compact_w9_kernel<kH, kI, kExperts, 0,
                                                 std::decay_t<decltype(split_c)>::value, k_softcap,
                                                 std::decay_t<decltype(evict_c)>::value>,
                        grid, dim3((kH / 256) * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                        out, delta_gu));
                    return;
                }
            }
            if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1 &&
                          !std::decay_t<decltype(split_c)>::value) {
                if (m == 1) {
                    const int grid_x = pick_persistent_grid(k_topk * kI, k_topk, sms, 4);
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_stream_mxfp8_interleaved_kernel<
                            2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, out,
                        delta_gu));
                    return;
                }
                if (m > 1 && m <= 6) {
                    const int grid_x = sms * 8;
                    CUDA_CHECK(pdl_launch(
                        moe_up_multi_stream_mxfp8_interleaved_kernel<
                            2304, 1152, 128, k_softcap,
                            std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, m, out,
                        delta_gu));
                    return;
                }
            }
            if constexpr (k_fmt == 2 && (kH % 512) == 0 && (kI % 4) == 0) {
                if (m == 1) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_fp8_block_kernel<kH, kI, std::decay_t<decltype(split_c)>::value,
                                                   k_softcap,
                                                   std::decay_t<decltype(evict_c)>::value>,
                        dim3((k_topk * kI) / 4), dim3(128), 0, stream, enable_pdl, x, idx, w, ws,
                        out, delta_gu));
                    return;
                }
            }
            dispatch_bool(m == 1, [&](auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(m1_c)>::value, k_softcap,
                                          std::decay_t<decltype(evict_c)>::value>,
                    grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                    out, delta_gu));
            });
        });
    });
}

template <int kH, int kI, int kExperts, int k_fmt, bool Tree>
inline void launch_down_fast_impl(const uint16_t* act, int m, const int32_t* idx, const float* wts,
                                  const Expert& expert, const float* conv_w, float* conv_state,
                                  float* out, float* conv_hist, const uint8_t* tree_mask,
                                  const Workspace& ws, const LaunchPolicy& policy, bool evict_first,
                                  bool enable_pdl, cudaStream_t stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const auto* sc = static_cast<const uint8_t*>(expert.w2_scale);
    const float* wf = k_fmt == 0 ? expert.w2_factor : nullptr;

    dispatch_evict(evict_first, [&](auto evict_c) {
        if (m == 1) {
            if constexpr (k_fmt == 0) {
                const bool use_pipe = (policy.sms > 0 && policy.sms < 100);
                dispatch_bool(use_pipe, [&](auto pipe_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_stream_nvfp4_kernel<kH, kI, 4,
                                                        std::decay_t<decltype(evict_c)>::value,
                                                        std::decay_t<decltype(pipe_c)>::value>,
                        dim3(kH / 4), dim3(128), 0, stream, enable_pdl,
                        act, idx, wts, w, sc, wf, conv_w, conv_state, out, conv_hist));
                });
            } else if constexpr (k_fmt == 1 && kI == 1152) {
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_stream2_mxfp8_kernel<std::decay_t<decltype(evict_c)>::value>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, conv_w,
                    conv_state, out, conv_hist));
            } else {
                if constexpr (k_fmt == 2 && (kI % 512) == 0 && (kH % 4) == 0) {
                    CUDA_CHECK(pdl_launch(
                        moe_down_m1_fp8_block_kernel<kH, kI, std::decay_t<decltype(evict_c)>::value,
                                                     4>,
                        dim3(kH / 4), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w,
                        sc, conv_w, conv_state, out, conv_hist));
                    return;
                }
                if constexpr ((kI % 256) == 0) {
                    if (policy.sms > 0 && (kH / 8) < 2 * policy.sms) {
                        CUDA_CHECK(pdl_launch(
                            moe_down_m1_warp_kernel<kH, kI, k_fmt,
                                                    std::decay_t<decltype(evict_c)>::value, 4>,
                            dim3(kH / 4), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts,
                            w, sc, conv_w, conv_state, out, conv_hist));
                        return;
                    }
                }
                CUDA_CHECK(pdl_launch(
                    moe_down_m1_warp_kernel<kH, kI, k_fmt, std::decay_t<decltype(evict_c)>::value,
                                            8>,
                    dim3(kH / 8), dim3(k_topk * 32), 0, stream, enable_pdl, act, idx, wts, w, sc,
                    conv_w, conv_state, out, conv_hist));
            }
            return;
        }

        if constexpr (k_fmt == 2 && (kI % 512) == 0 && (kH % 128) == 0) {
            if (policy.has_fp8 || m <= 4) {
                constexpr int k_rows = 2;
                constexpr int k_warps = 4;
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_fp8_block_kernel<kH, kI, kExperts, k_rows, k_warps,
                                                    std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(kH / k_rows), dim3(k_warps * 32), 0, stream, enable_pdl, act, idx, wts, w,
                    sc, m, conv_w, conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1) {
            if (m <= 2) {
                CUDA_CHECK(pdl_launch(
                    moe_down_multi_stream_mxfp8_kernel<2304, 1152, 128,
                                                       std::decay_t<decltype(evict_c)>::value,
                                                       Tree>,
                    dim3(kH / 2), dim3(128), 0, stream, enable_pdl, act, idx, wts, w, sc, m, conv_w,
                    conv_state, out, conv_hist, tree_mask));
                return;
            }
        }

        auto launch_16 = [&](auto streamk_c, int grid_n, float* scr, uint32_t* cnt, int max_sh) {
            const bool pdl = std::decay_t<decltype(streamk_c)>::value ? false : enable_pdl;
            CUDA_CHECK(pdl_launch(
                moe_down_16_4wred_kernel<kH, kI, kExperts, k_fmt,
                                         std::decay_t<decltype(streamk_c)>::value,
                                         std::decay_t<decltype(evict_c)>::value, Tree>,
                dim3(grid_n), dim3(D::k_split_warps * 32), 0, stream, pdl, act, idx, wts, w, sc, wf,
                m, conv_w, conv_state, out, conv_hist, scr, cnt, max_sh, tree_mask));
        };

        if (policy.sms > 0) {
            const bool want_streamk = (policy.sms >= 100) || (m >= 5);
            if (want_streamk) {
                const int grid_n = std::max(D::k_down_tiles + 1, 2 * policy.sms);
                const int max_sharers = (grid_n + D::k_down_tiles - 1) / D::k_down_tiles + 1;
                const std::size_t need_scratch_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) *
                    static_cast<std::size_t>(max_sharers) * static_cast<std::size_t>(m) *
                    static_cast<std::size_t>(k_tile) * sizeof(float);
                const std::size_t need_counter_bytes =
                    static_cast<std::size_t>(D::k_down_tiles) * sizeof(uint32_t);
                if (ws.scratch != nullptr && ws.counters != nullptr &&
                    ws.scratch_bytes >= need_scratch_bytes &&
                    ws.counter_bytes >= need_counter_bytes) {
                    launch_16(std::true_type{}, grid_n, static_cast<float*>(ws.scratch),
                              ws.counters, max_sharers);
                    return;
                }
            }
            if constexpr (k_fmt == 0) {
                CUDA_CHECK(pdl_launch(
                    moe_down_fused16_direct_kernel<kH, kI, kExperts, 0,
                                                   std::decay_t<decltype(evict_c)>::value, Tree>,
                    dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act,
                    idx, wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
            } else {
                launch_16(std::false_type{}, D::k_down_tiles, nullptr, nullptr, 1);
            }
            return;
        }
        CUDA_CHECK(pdl_launch(
            moe_down_fused_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(evict_c)>::value, Tree>,
            dim3(D::k_down_tiles), dim3(D::k_split_warps * 32), 0, stream, enable_pdl, act, idx,
            wts, w, sc, wf, m, conv_w, conv_state, out, conv_hist, tree_mask));
    });
}

}  // namespace SEPPIA_MOE_KERNEL_NS
using namespace SEPPIA_MOE_KERNEL_NS;

void launch_quantize_q8_mma_u4(const uint16_t* act, int nslots, int inter, uint32_t* q8_qs,
                               float2* q8_ds, bool enable_pdl, cudaStream_t stream);

void up_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const Shape& shape, const float2* delta_gu = nullptr,
             const Workspace* ws = nullptr);

void down_s8tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape);

#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream,
             const float2* delta_gu = nullptr);

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, bool evict_first, bool enable_pdl, const Shape& shape,
               cudaStream_t stream);
#endif

}  // namespace seppia::kernels::moe::detail
