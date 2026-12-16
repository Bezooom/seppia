#pragma once

#include "core/convert.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#define SEPPIA_HD __host__ __device__ __forceinline__
#else
#define SEPPIA_HD inline
#endif

namespace seppia::kernels {

inline constexpr int k_qk_q4_0 = 32;
inline constexpr int k_qk_q4_1 = 32;
inline constexpr int k_qk_q5_0 = 32;
inline constexpr int k_qk_q5_1 = 32;
inline constexpr int k_qk_q8_0 = 32;
inline constexpr int k_qk_q2_0 = 64;
inline constexpr int k_qk_q2_k = 256;
inline constexpr int k_qk_q3_k = 256;
inline constexpr int k_qk_q4_k = 256;
inline constexpr int k_qk_q5_k = 256;
inline constexpr int k_qk_q6_k = 256;
inline constexpr int k_qk_iq1_s = 256;
inline constexpr int k_qk_iq1_m = 256;
inline constexpr int k_qk_iq2_xxs = 256;
inline constexpr int k_qk_iq2_xs = 256;
inline constexpr int k_qk_iq2_s = 256;
inline constexpr int k_qk_iq3_xxs = 256;
inline constexpr int k_qk_iq3_s = 256;
inline constexpr int k_qk_iq4_nl = 32;
inline constexpr int k_qk_iq4_xs = 256;
inline constexpr int k_qk_mxfp4 = 32;
inline constexpr int k_qk_mxfp8_ggml = 128;

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ4_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_1) == 20);

struct BlockQ5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_0) == 22);

struct BlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24);

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ2_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ2_0) == 18);

struct BlockQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(BlockQ2_K) == 84);

struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct BlockIQ4_NL {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockIQ4_XS) == 136);

struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17);

struct BlockIQ1_S {
    uint16_t d;
    uint8_t qs[32];
    uint16_t qh[8];
};
static_assert(sizeof(BlockIQ1_S) == 50);

struct BlockIQ1_M {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ1_M) == 56);

struct BlockIQ2_XXS {
    uint16_t d;
    uint16_t qs[32];
};
static_assert(sizeof(BlockIQ2_XXS) == 66);

struct BlockIQ2_XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_XS) == 74);

struct BlockIQ2_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};
static_assert(sizeof(BlockIQ2_S) == 82);

struct BlockIQ3_XXS {
    uint16_t d;
    uint8_t qs[96];
};
static_assert(sizeof(BlockIQ3_XXS) == 98);

struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(BlockIQ3_S) == 110);

struct BlockMXFP8 {
    uint8_t e[4];
    uint8_t qs[128];
};
static_assert(sizeof(BlockMXFP8) == 132);

SEPPIA_HD uint16_t load_u16_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

SEPPIA_HD uint32_t load_u32_unaligned(const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

template <class BlockT>
SEPPIA_HD BlockT load_block_unaligned(const void* base, std::size_t block_idx) {
    BlockT blk{};
    std::memcpy(&blk, static_cast<const uint8_t*>(base) + block_idx * sizeof(BlockT), sizeof(BlockT));
    return blk;
}

SEPPIA_HD float bits_to_f32(uint32_t bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

SEPPIA_HD float quant_f16_to_f32(uint16_t bits) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return bits_to_f32(sign);
        const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31) return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

SEPPIA_HD float quant_e8m0_to_f32_half(uint8_t bits) {
    return seppia::ue8m0_to_f32_half(bits);
}

SEPPIA_HD int8_t iq4nl_value(uint8_t idx) {
    constexpr uint64_t k_lo = 0xF6EADDCFBFAD9881ULL;
    constexpr uint64_t k_hi = 0x7159453526190D01ULL;
    const uint8_t u = idx & 0x0Fu;
    const uint64_t w = (u & 8u) ? k_hi : k_lo;
    return static_cast<int8_t>((w >> (8u * (u & 7u))) & 0xFFu);
}

#ifdef __CUDACC__
// 4 packed 4-bit selectors -> 4 signed int8 kvalues_iq4nl via two prmt LUTs + high-bit blend.
__device__ __forceinline__ uint32_t iq4nl_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_lut0 = 0xBFAD9881u;
    constexpr uint32_t k_lut1 = 0xF6EADDCFu;
    constexpr uint32_t k_lut2 = 0x26190D01u;
    constexpr uint32_t k_lut3 = 0x71594535u;
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t lo8 = __byte_perm(k_lut0, k_lut1, sel7);
    const uint32_t hi8 = __byte_perm(k_lut2, k_lut3, sel7);
    const uint32_t hi_mask = __byte_perm(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (lo8 & ~hi_mask) | (hi8 & hi_mask);
}

__device__ __forceinline__ int32_t iq4nl_decode4_nibbles(uint32_t nibs) {
    const uint32_t sel = __byte_perm(nibs | (nibs >> 4), 0u, 0x4420u);
    return static_cast<int32_t>(iq4nl_sel_to_s8x4(sel));
}

// Branchless 4-way (u-32) for [0..63]: +0x60 never carries across bytes, ^0x80 sign-extends.
__device__ __forceinline__ uint32_t q6_sub32_u32(uint32_t u) {
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ uint16_t ld16_b2(const uint16_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t ld32_b2(const uint16_t* p) {
    return static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 1)) << 16);
}

// 4 sign bits in nib[0..3] negate matching bytes of packed unsigned magnitudes (< 128).
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t mag4, uint32_t nib4) {
    const uint32_t mask = static_cast<uint32_t>(
        __vcmpne4(static_cast<int32_t>((nib4 * 0x01010101u) & 0x08040201u), 0));
    return static_cast<uint32_t>(__vsub4(static_cast<int32_t>(mag4 ^ mask), static_cast<int32_t>(mask)));
}

// 7-bit IQ sign code -> 8-bit even-parity sign mask in bits [7:0].
__device__ __forceinline__ uint32_t unpack_iq_ksigns(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

// 4 packed E2M1 nibbles -> 4 signed doubled int8 values in [-12, +12] via prmt LUT.
__device__ __forceinline__ uint32_t e2m1x4_lut(uint32_t nib4) {
    constexpr uint32_t k_lo = 0x03020100u;
    constexpr uint32_t k_hi = 0x0C080604u;
    const uint32_t mag = __byte_perm(k_lo, k_hi, nib4 & 0x7777u);
    const uint32_t smask = __byte_perm(0x0000FF00u, 0u, (nib4 >> 3) & 0x1111u);
    return static_cast<uint32_t>(__vsub4(static_cast<int32_t>(mag ^ smask), static_cast<int32_t>(smask)));
}

__device__ __forceinline__ uint32_t load_u32_tail_safe(const uint8_t* p, const uint8_t* row_end) {
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t end_a = reinterpret_cast<std::uintptr_t>(row_end);
    const unsigned rem = static_cast<unsigned>(ua & 3u);
    if (rem == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
    const std::uintptr_t aligned = ua & ~std::uintptr_t{3};
    const auto* a = reinterpret_cast<const uint32_t*>(aligned);
    const uint32_t w0 = __ldg(a);
    if (aligned + 7u < end_a) {
        const uint32_t w1 = __ldg(a + 1);
        return __funnelshift_r(w0, w1, rem * 8u);
    }
    uint32_t w1 = 0u;
    const auto* tail = reinterpret_cast<const uint8_t*>(aligned + 4u);
    for (unsigned i = 0u; i < rem; ++i) {
        w1 |= static_cast<uint32_t>(__ldg(tail + i)) << (i * 8u);
    }
    return (w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u));
}

__device__ __forceinline__ uint4 mxfp4_load_qs_u4_safe(const uint8_t* qs, const uint8_t* row_end) {
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(qs);
    const unsigned rem = static_cast<unsigned>(ua & 3u);
    if (rem == 0u) {
        const auto* p = reinterpret_cast<const uint32_t*>(qs);
        return make_uint4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
    }
    const std::uintptr_t aligned = ua & ~std::uintptr_t{3};
    const auto* a = reinterpret_cast<const uint32_t*>(aligned);
    const uint32_t w0 = __ldg(a);
    const uint32_t w1 = __ldg(a + 1);
    const uint32_t w2 = __ldg(a + 2);
    const uint32_t w3 = __ldg(a + 3);
    uint32_t w4 = 0u;
    if (aligned + 19u < reinterpret_cast<std::uintptr_t>(row_end)) {
        w4 = __ldg(a + 4);
    } else {
        const auto* tail = reinterpret_cast<const uint8_t*>(aligned + 16u);
        if (rem >= 1u) w4 |= static_cast<uint32_t>(__ldg(tail));
        if (rem >= 2u) w4 |= static_cast<uint32_t>(__ldg(tail + 1)) << 8;
        if (rem >= 3u) w4 |= static_cast<uint32_t>(__ldg(tail + 2)) << 16;
    }
    const unsigned bits = rem * 8u;
    return make_uint4(__funnelshift_r(w0, w1, bits), __funnelshift_r(w1, w2, bits),
                      __funnelshift_r(w2, w3, bits), __funnelshift_r(w3, w4, bits));
}

__device__ __forceinline__ void mxfp4_load_qs_safe(const uint8_t* qs, const uint8_t* row_end,
                                                   uint32_t (&w)[4]) {
    const uint4 q = mxfp4_load_qs_u4_safe(qs, row_end);
    w[0] = q.x;
    w[1] = q.y;
    w[2] = q.z;
    w[3] = q.w;
}
#endif

SEPPIA_HD int8_t mxfp4_value(uint8_t idx) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint8_t u = idx & 0x0Fu;
    const int8_t m = static_cast<int8_t>((k_mag >> (8u * (u & 7u))) & 0xFFu);
    return (u & 8u) ? static_cast<int8_t>(-m) : m;
}

SEPPIA_HD void decode_k4_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        m = static_cast<uint8_t>(scales[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

SEPPIA_HD int q3_k_scale_at(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0x0F) | (((scales[is + 8] >> 0) & 3) << 4))
                 : is < 8  ? ((scales[is] & 0x0F) | (((scales[is + 4] >> 2) & 3) << 4))
                 : is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4))
                           : ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

SEPPIA_HD void dequant_block(const BlockQ2_K& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float dmin = quant_f16_to_f32(blk.dmin);
    int is = 0;
    float* y = out;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* q = blk.qs + n * 32;
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            const uint8_t sc0 = blk.scales[is++];
            const float dl0 = d * static_cast<float>(sc0 & 0x0Fu);
            const float ml0 = dmin * static_cast<float>(sc0 >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl0 * static_cast<float>((q[l] >> shift) & 3u) - ml0;
            }
            const uint8_t sc1 = blk.scales[is++];
            const float dl1 = d * static_cast<float>(sc1 & 0x0Fu);
            const float ml1 = dmin * static_cast<float>(sc1 >> 4);
            for (int l = 0; l < 16; ++l) {
                *y++ = dl1 * static_cast<float>((q[l + 16] >> shift) & 3u) - ml1;
            }
        }
    }
}

SEPPIA_HD void dequant_block(const BlockQ3_K& blk, float* out) {
    const float d_all = quant_f16_to_f32(blk.d);
    int is = 0;
    uint8_t m = 1u;
    float* y = out;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* q = blk.qs + n * 32;
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            const float dl0 = d_all * static_cast<float>(q3_k_scale_at(blk.scales, is++));
            for (int l = 0; l < 16; ++l) {
                const int v = static_cast<int>((q[l] >> shift) & 3u) - ((blk.hmask[l] & m) ? 0 : 4);
                *y++ = dl0 * static_cast<float>(v);
            }
            const float dl1 = d_all * static_cast<float>(q3_k_scale_at(blk.scales, is++));
            for (int l = 0; l < 16; ++l) {
                const int v =
                    static_cast<int>((q[l + 16] >> shift) & 3u) - ((blk.hmask[l + 16] & m) ? 0 : 4);
                *y++ = dl1 * static_cast<float>(v);
            }
            m = static_cast<uint8_t>(m << 1);
        }
    }
}

SEPPIA_HD void dequant_block(const BlockQ4_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8) * d;
        out[j + 16] = static_cast<float>(static_cast<int>(blk.qs[j] >> 4) - 8) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ4_1& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float m = quant_f16_to_f32(blk.m);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(blk.qs[j] & 0x0Fu) * d + m;
        out[j + 16] = static_cast<float>(blk.qs[j] >> 4) * d + m;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const uint32_t qh = load_u32_unaligned(blk.qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        out[j] = static_cast<float>(static_cast<int>((blk.qs[j] & 0x0Fu) | xh0) - 16) * d;
        out[j + 16] = static_cast<float>(static_cast<int>((blk.qs[j] >> 4) | xh1) - 16) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockQ5_1& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    const float m = quant_f16_to_f32(blk.m);
    const uint32_t qh = load_u32_unaligned(blk.qh);
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
        const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
        out[j] = static_cast<float>((blk.qs[j] & 0x0Fu) | xh0) * d + m;
        out[j + 16] = static_cast<float>((blk.qs[j] >> 4) | xh1) * d + m;
    }
}

SEPPIA_HD void dequant_block(const BlockQ8_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 32; ++j) out[j] = static_cast<float>(blk.qs[j]) * d;
}

SEPPIA_HD void dequant_block(const BlockQ2_0& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 64; ++j) {
        const int q = static_cast<int>((blk.qs[j >> 2] >> ((j & 3) * 2)) & 3u);
        out[j] = static_cast<float>(q - 1) * d;
    }
}

SEPPIA_HD void dequant_block(const BlockIQ4_NL& blk, float* out) {
    const float d = quant_f16_to_f32(blk.d);
    for (int j = 0; j < 16; ++j) {
        out[j] = d * static_cast<float>(iq4nl_value(static_cast<uint8_t>(blk.qs[j] & 0x0Fu)));
        out[j + 16] = d * static_cast<float>(iq4nl_value(static_cast<uint8_t>(blk.qs[j] >> 4)));
    }
}

SEPPIA_HD void dequant_block(const BlockMXFP4& blk, float* out) {
    const float d = quant_e8m0_to_f32_half(blk.e);
    for (int j = 0; j < 16; ++j) {
        out[j] = static_cast<float>(mxfp4_value(static_cast<uint8_t>(blk.qs[j] & 0x0Fu))) * d;
        out[j + 16] = static_cast<float>(mxfp4_value(static_cast<uint8_t>(blk.qs[j] >> 4))) * d;
    }
}

}  // namespace seppia::kernels

#undef SEPPIA_HD
