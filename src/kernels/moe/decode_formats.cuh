#pragma once

#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_decode.cuh"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe/common.cuh"

namespace seppia::kernels::moe::detail {

__device__ __forceinline__ uint32_t q5k_hi_bit(uint32_t vh, int sub) {
    return ((sub <= 4) ? (vh << (4 - sub)) : (vh >> (sub - 4))) & 0x10101010u;
}

__device__ __forceinline__ uint32_t q6k_hi2_bits(uint32_t qh, int q_idx) {
    return ((q_idx <= 2) ? (qh << (4 - 2 * q_idx)) : (qh >> 2)) & 0x30303030u;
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

__device__ __forceinline__ float e4m3_pos_to_f32(uint32_t u) {
    return fp8x::e4m3_pos_to_f32(u);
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
    return seppia::ue8m0_to_f32(s);
}

__device__ __forceinline__ __nv_bfloat162 mxfp8_scale_bf16x2(uint8_t s) {
    const uint16_t bits = (s == 0xFFu)
                              ? static_cast<uint16_t>(0x7FC0u)
                              : (s ? static_cast<uint16_t>(static_cast<uint32_t>(s) << 7)
                                   : static_cast<uint16_t>(0x0040u));
    return __bfloat162bfloat162(__ushort_as_bfloat16(bits));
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

template <class Block, int BlockK, void (*DecodeFn)(const uint8_t*, int, float (&)[8])>
__device__ __forceinline__ void decode_qdec_chunk32(const uint8_t* row_data, int chunk32,
                                                    uint32_t (&out_bf16x2)[16]) {
    const int elem0 = chunk32 * 32;
    const uint8_t* blk = row_data + static_cast<std::size_t>(elem0 / BlockK) * sizeof(Block);
    const int sub0 = elem0 % BlockK;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[8];
        DecodeFn(blk, sub0 + g * 8, v);
        out_bf16x2[4 * g + 0] = pack_bf16x2(v[0], v[1]);
        out_bf16x2[4 * g + 1] = pack_bf16x2(v[2], v[3]);
        out_bf16x2[4 * g + 2] = pack_bf16x2(v[4], v[5]);
        out_bf16x2[4 * g + 3] = pack_bf16x2(v[6], v[7]);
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
    } else if constexpr (k_fmt == ExpertFormat::mxfp8 || k_fmt == ExpertFormat::mxfp8_block32) {
        const std::size_t sc_row_idx =
            (k_fmt == ExpertFormat::mxfp8_block32) ? (global_row >> 5) : global_row;
        const auto* sc_row = static_cast<const uint8_t*>(scales) +
                             sc_row_idx * static_cast<std::size_t>(k_cols / 32);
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
    } else if constexpr (k_fmt == ExpertFormat::mxfp4) {
        const uint8_t* row_end =
            row_data + static_cast<std::size_t>(k_cols / 32) * sizeof(BlockMXFP4);
        const uint8_t* blk = row_data + static_cast<std::size_t>(chunk32) * sizeof(BlockMXFP4);
        const float sc = seppia::ue8m0_to_f32(__ldg(blk)) * 0.5f;
        const uint4 q4 = mxfp4_load_qs_u4_safe(blk + 1, row_end);
        auto emit_word = [&](uint32_t w, int lo_idx, int hi_idx) {
            const uint32_t lo_nib =
                (w & 0x0Fu) | (((w >> 8) & 0x0Fu) << 4) | (((w >> 16) & 0x0Fu) << 8) |
                (((w >> 24) & 0x0Fu) << 12);
            const uint32_t hi_nib =
                ((w >> 4) & 0x0Fu) | (((w >> 12) & 0x0Fu) << 4) | (((w >> 20) & 0x0Fu) << 8) |
                (((w >> 28) & 0x0Fu) << 12);
            const uint32_t lo = e2m1x4_lut(lo_nib);
            const uint32_t hi = e2m1x4_lut(hi_nib);
            out_bf16x2[lo_idx] = pack_bf16x2(sc * static_cast<float>(static_cast<int8_t>(lo)),
                                             sc * static_cast<float>(static_cast<int8_t>(lo >> 8)));
            out_bf16x2[lo_idx + 1] =
                pack_bf16x2(sc * static_cast<float>(static_cast<int8_t>(lo >> 16)),
                            sc * static_cast<float>(static_cast<int8_t>(lo >> 24)));
            out_bf16x2[hi_idx] = pack_bf16x2(sc * static_cast<float>(static_cast<int8_t>(hi)),
                                             sc * static_cast<float>(static_cast<int8_t>(hi >> 8)));
            out_bf16x2[hi_idx + 1] =
                pack_bf16x2(sc * static_cast<float>(static_cast<int8_t>(hi >> 16)),
                            sc * static_cast<float>(static_cast<int8_t>(hi >> 24)));
        };
        emit_word(q4.x, 0, 8);
        emit_word(q4.y, 2, 10);
        emit_word(q4.z, 4, 12);
        emit_word(q4.w, 6, 14);
    } else if constexpr (k_fmt == ExpertFormat::q4_1) {
        decode_qdec_chunk32<BlockQ4_1, k_qk_q4_1, qdec::decode8_q4_1>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::q5_1) {
        decode_qdec_chunk32<BlockQ5_1, k_qk_q5_1, qdec::decode8_q5_1>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::q2_0) {
        decode_qdec_chunk32<BlockQ2_0, k_qk_q2_0, qdec::decode8_q2_0>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq1_s) {
        decode_qdec_chunk32<BlockIQ1_S, k_qk_iq1_s, qdec::decode8_iq1_s>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq1_m) {
        decode_qdec_chunk32<BlockIQ1_M, k_qk_iq1_m, qdec::decode8_iq1_m>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq2_xxs) {
        decode_qdec_chunk32<BlockIQ2_XXS, k_qk_iq2_xxs, qdec::decode8_iq2_xxs>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq2_xs) {
        decode_qdec_chunk32<BlockIQ2_XS, k_qk_iq2_xs, qdec::decode8_iq2_xs>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq2_s) {
        decode_qdec_chunk32<BlockIQ2_S, k_qk_iq2_s, qdec::decode8_iq2_s>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq3_xxs) {
        decode_qdec_chunk32<BlockIQ3_XXS, k_qk_iq3_xxs, qdec::decode8_iq3_xxs>(row_data, chunk32, out_bf16x2);
    } else if constexpr (k_fmt == ExpertFormat::iq3_s) {
        decode_qdec_chunk32<BlockIQ3_S, k_qk_iq3_s, qdec::decode8_iq3_s>(row_data, chunk32, out_bf16x2);
    } else {
        float vals[32];
        auto dq32 = [&](auto tag) {
            using B = decltype(tag);
            dequant_block(load_block_unaligned<B>(row_data, static_cast<std::size_t>(chunk32)), vals);
        };
        if constexpr (k_fmt == ExpertFormat::q4_0) dq32(BlockQ4_0{});
        else if constexpr (k_fmt == ExpertFormat::q5_0) dq32(BlockQ5_0{});
        else if constexpr (k_fmt == ExpertFormat::q8_0) dq32(BlockQ8_0{});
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

__device__ __forceinline__ void decode_q3k_subblock_scales(uint32_t s0, uint32_t s1, uint32_t s2,
                                                           float d_all, int sub, float& dl0,
                                                           float& dl1) {
    const uint32_t lo_src = (sub < 2 || (sub >= 4 && sub < 6)) ? s0 : s1;
    const uint32_t lo_w = ((sub >= 4) ? (lo_src >> 4) : lo_src) & 0x0F0F0F0Fu;
    const int hi_sh = (sub >> 1) * 2;
    const uint32_t packed = lo_w | (((s2 >> hi_sh) & 0x03030303u) << 4);
    const int bsh = (sub & 1) * 16;
    dl0 = d_all * static_cast<float>(static_cast<int>((packed >> bsh) & 0xFFu) - 32);
    dl1 = d_all * static_cast<float>(static_cast<int>((packed >> (bsh + 8)) & 0xFFu) - 32);
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_s8tc_row_chunk32(const uint8_t* codes, int expert_idx,
                                                        int local_row, int rows_per_expert,
                                                        int k_cols, int chunk32,
                                                        uint32_t (&out_bf16x2)[16]) {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k ||
                  k_fmt == ExpertFormat::q2_k || k_fmt == ExpertFormat::q3_k);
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
    if constexpr (k_fmt == ExpertFormat::q2_k) {
        const S8tcU32x4 sc = tile->sc[r_in_tile];
        const uint32_t dm_raw = tile->dm[r_in_tile];
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&dm_raw));
        const uint32_t w = (sub < 2) ? sc.x : (sub < 4) ? sc.y : (sub < 6) ? sc.z : sc.w;
        const int bsh = (sub & 1) * 16;
        const uint32_t b_lo = (w >> bsh) & 0xFFu;
        const uint32_t b_hi = (w >> (bsh + 8)) & 0xFFu;
        const float dl0 = dm.x * static_cast<float>(b_lo & 0x0Fu);
        const float ml0 = -dm.y * static_cast<float>(b_lo >> 4);
        const float dl1 = dm.x * static_cast<float>(b_hi & 0x0Fu);
        const float ml1 = -dm.y * static_cast<float>(b_hi >> 4);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
#pragma unroll
        for (int gth = 0; gth < 4; ++gth) {
            const S8tcU32x4 qp = tile->qs[half][gid * 4 + gth];
            const uint32_t qlo = ((hi_row ? qp.y : qp.x) >> shift) & 0x03030303u;
            const uint32_t qhi = ((hi_row ? qp.w : qp.z) >> shift) & 0x03030303u;
            out_bf16x2[2 * gth + 0] = pack_bf16x2(
                fmaf(dl0, static_cast<float>(qlo & 0xFFu), ml0),
                fmaf(dl0, static_cast<float>((qlo >> 8) & 0xFFu), ml0));
            out_bf16x2[2 * gth + 1] = pack_bf16x2(
                fmaf(dl0, static_cast<float>((qlo >> 16) & 0xFFu), ml0),
                fmaf(dl0, static_cast<float>((qlo >> 24) & 0xFFu), ml0));
            out_bf16x2[8 + 2 * gth + 0] = pack_bf16x2(
                fmaf(dl1, static_cast<float>(qhi & 0xFFu), ml1),
                fmaf(dl1, static_cast<float>((qhi >> 8) & 0xFFu), ml1));
            out_bf16x2[8 + 2 * gth + 1] = pack_bf16x2(
                fmaf(dl1, static_cast<float>((qhi >> 16) & 0xFFu), ml1),
                fmaf(dl1, static_cast<float>((qhi >> 24) & 0xFFu), ml1));
        }
        return;
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const float d_all = quant_f16_to_f32(tile->d[r_in_tile]);
        float dl0 = 0.0f;
        float dl1 = 0.0f;
        decode_q3k_subblock_scales(tile->sc[r_in_tile][0], tile->sc[r_in_tile][1],
                                   tile->sc[r_in_tile][2], d_all, sub, dl0, dl1);
        const int half = sub >> 2;
        const int shift = 2 * (sub & 3);
        auto dec4 = [&](uint32_t qw, uint32_t hw) -> uint32_t {
            const uint32_t lo = (qw >> shift) & 0x03030303u;
            const uint32_t hi =
                ((sub <= 2) ? (hw << (2 - sub)) : (hw >> (sub - 2))) & 0x04040404u;
            return ((lo | hi) + 0x7C7C7C7Cu) ^ 0x80808080u;
        };
#pragma unroll
        for (int gth = 0; gth < 4; ++gth) {
            const int l = gid * 4 + gth;
            const S8tcU32x4 qp = tile->qs[half][l];
            const S8tcU32x4 hp = tile->hm[l];
            const uint32_t qlo = dec4(hi_row ? qp.y : qp.x, hi_row ? hp.y : hp.x);
            const uint32_t qhi = dec4(hi_row ? qp.w : qp.z, hi_row ? hp.w : hp.z);
            out_bf16x2[2 * gth + 0] = pack_bf16x2(
                dl0 * static_cast<float>(static_cast<int8_t>(qlo & 0xFFu)),
                dl0 * static_cast<float>(static_cast<int8_t>((qlo >> 8) & 0xFFu)));
            out_bf16x2[2 * gth + 1] = pack_bf16x2(
                dl0 * static_cast<float>(static_cast<int8_t>((qlo >> 16) & 0xFFu)),
                dl0 * static_cast<float>(static_cast<int8_t>((qlo >> 24) & 0xFFu)));
            out_bf16x2[8 + 2 * gth + 0] = pack_bf16x2(
                dl1 * static_cast<float>(static_cast<int8_t>(qhi & 0xFFu)),
                dl1 * static_cast<float>(static_cast<int8_t>((qhi >> 8) & 0xFFu)));
            out_bf16x2[8 + 2 * gth + 1] = pack_bf16x2(
                dl1 * static_cast<float>(static_cast<int8_t>((qhi >> 16) & 0xFFu)),
                dl1 * static_cast<float>(static_cast<int8_t>((qhi >> 24) & 0xFFu)));
        }
        return;
    } else {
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


}  // namespace seppia::kernels::moe::detail
