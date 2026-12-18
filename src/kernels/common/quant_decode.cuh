#pragma once

#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__

namespace seppia::kernels::qdec {

__device__ __forceinline__ uint32_t expand_4bits_to_b4(uint32_t nib4) {
    return ((nib4 & 0xFu) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ void unpack_i8x4_f32(uint32_t packed, float scale, float* out) {
    out[0] = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * scale;
    out[1] = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * scale;
    out[2] = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * scale;
    out[3] = static_cast<float>(static_cast<int8_t>(packed >> 24)) * scale;
}

__device__ __forceinline__ void decode8_q4_1(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const float m = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2)));
    const bool hi = sub_k >= 16;
    const uint8_t* q = blk + 4 + (hi ? (sub_k - 16) : sub_k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = __ldg(q + i);
        const uint8_t nib = hi ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
        out[i] = fmaf(static_cast<float>(nib), d, m);
    }
}

__device__ __forceinline__ void decode8_q5_1(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const float m = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2)));
    const uint32_t qh = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 4));
    const bool hi = sub_k >= 16;
    const int base = hi ? (sub_k - 16) : sub_k;
    const uint8_t* qs = blk + 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = base + i;
        const uint8_t b = __ldg(qs + j);
        const uint32_t nib = hi ? static_cast<uint32_t>(b >> 4) : static_cast<uint32_t>(b & 0x0Fu);
        const uint32_t xh = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        out[i] = fmaf(static_cast<float>(nib | xh), d, m);
    }
}

__device__ __forceinline__ void decode8_q2_0(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t q16 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sub_k >> 2))));
    const uint32_t qe = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
    const uint32_t qo = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
    const uint32_t q0 = __byte_perm(qe, qo, 0x5140u);
    const uint32_t q1 = __byte_perm(qe, qo, 0x7362u);
    unpack_i8x4_f32(q0, d, out + 0);
    unpack_i8x4_f32(q1, d, out + 4);
}

__device__ __forceinline__ void decode8_iq1_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t qh = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 34 + ib * 2));
    const float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + ib * 4 + l));
    const uint32_t idx = qs_b | ((static_cast<uint32_t>(qh >> (3 * l)) & 7u) << 8);
    const uint32_t g32 = __ldg(iq_dev::k_iq1s_grid + idx);
    const uint32_t g0 = g32 & 0x0F0F0F0Fu;
    const uint32_t g1 = (g32 >> 4) & 0x0F0F0F0Fu;
    const float bias = delta - 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = dl * (static_cast<float>((g0 >> (8 * i)) & 0x0Fu) + bias);
        out[i + 4] = dl * (static_cast<float>((g1 >> (8 * i)) & 0x0Fu) + bias);
    }
}

__device__ __forceinline__ void decode8_iq1_m(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const auto* sc16 = reinterpret_cast<const uint16_t*>(blk + 48);
    const uint16_t s0 = ld16_b2(sc16 + 0);
    const uint16_t s1 = ld16_b2(sc16 + 1);
    const uint16_t s2 = ld16_b2(sc16 + 2);
    const uint16_t s3 = ld16_b2(sc16 + 3);
    const uint16_t d_bits = static_cast<uint16_t>(
        (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = quant_f16_to_f32(d_bits);
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t sc_w = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
    const int sc_shift = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
    const float dl = d * static_cast<float>(2u * ((sc_w >> sc_shift) & 7u) + 1u);
    const uint8_t qhb = __ldg(blk + 32 + 2 * ib + (l >> 1));
    const uint32_t qhl = (l & 1) ? static_cast<uint32_t>(qhb >> 4)
                                 : static_cast<uint32_t>(qhb & 0x0Fu);
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + ib * 4 + l)) | ((qhl & 7u) << 8);
    const float delta = (qhl & 8u) ? -0.125f : 0.125f;
    const uint32_t g32 = __ldg(iq_dev::k_iq1s_grid + idx);
    const uint32_t g0 = g32 & 0x0F0F0F0Fu;
    const uint32_t g1 = (g32 >> 4) & 0x0F0F0F0Fu;
    const float bias = delta - 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = dl * (static_cast<float>((g0 >> (8 * i)) & 0x0Fu) + bias);
        out[i + 4] = dl * (static_cast<float>((g1 >> (8 * i)) & 0x0Fu) + bias);
    }
}

__device__ __forceinline__ void decode8_iq2_xxs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t a0 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 2 + ib * 8));
    const uint32_t a1 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 6 + ib * 8));
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    const uint64_t g64 = __ldg(iq_dev::k_iq2xxs_grid + ((a0 >> (8 * l)) & 0xFFu));
    const uint32_t signs = unpack_iq_ksigns(a1 >> (7 * l));
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq2_xs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint16_t q16 = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2));
    const uint8_t sc_b = __ldg(blk + 66 + ib);
    const uint32_t ls = (l < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu)
                                : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint64_t g64 = __ldg(iq_dev::k_iq2xs_grid + (q16 & 511u));
    const uint32_t signs = unpack_iq_ksigns(static_cast<uint32_t>(q16 >> 9));
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq2_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + ib * 4 + l));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 34 + ib * 4 + l));
    const uint8_t sc_b = __ldg(blk + 74 + ib);
    const uint32_t ls = (l < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu)
                                : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t idx = qs_b | ((qh_b << (8 - 2 * l)) & 0x300u);
    const uint64_t g64 = __ldg(iq_dev::k_iq2s_grid + idx);
    const uint32_t q0 = apply_sign_nib4(static_cast<uint32_t>(g64), s_b & 0x0Fu);
    const uint32_t q1 = apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (s_b >> 4) & 0x0Fu);
    unpack_i8x4_f32(q0, db, out + 0);
    unpack_i8x4_f32(q1, db, out + 4);
}

__device__ __forceinline__ void decode8_iq3_xxs(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint32_t a = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 66 + ib * 4));
    const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2)));
    const uint32_t g0 = __ldg(iq_dev::k_iq3xxs_grid + (q2 & 0xFFu));
    const uint32_t g1 = __ldg(iq_dev::k_iq3xxs_grid + (q2 >> 8));
    const uint32_t signs = unpack_iq_ksigns(a >> (7 * l));
    unpack_i8x4_f32(apply_sign_nib4(g0, signs & 0x0Fu), db, out + 0);
    unpack_i8x4_f32(apply_sign_nib4(g1, (signs >> 4) & 0x0Fu), db, out + 4);
}

__device__ __forceinline__ void decode8_iq3_s(const uint8_t* blk, int sub_k, float (&out)[8]) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const int ib = sub_k >> 5;
    const int l = (sub_k >> 3) & 3;
    const uint8_t sc_b = __ldg(blk + 106 + (ib >> 1));
    const uint32_t ls = (ib & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                 : static_cast<uint32_t>(sc_b & 0x0Fu);
    const float db = d * static_cast<float>(1u + 2u * ls);
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (ib * 4 + l) * 2)));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + ib));
    const uint32_t i0 = (q2 & 0xFFu) | ((qh_b << (8 - 2 * l)) & 0x100u);
    const uint32_t i1 = (q2 >> 8) | ((qh_b << (7 - 2 * l)) & 0x100u);
    const uint32_t g0 = __ldg(iq_dev::k_iq3s_grid + i0);
    const uint32_t g1 = __ldg(iq_dev::k_iq3s_grid + i1);
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 74 + ib * 4 + l));
    unpack_i8x4_f32(apply_sign_nib4(g0, s_b & 0x0Fu), db, out + 0);
    unpack_i8x4_f32(apply_sign_nib4(g1, (s_b >> 4) & 0x0Fu), db, out + 4);
}

__device__ __forceinline__ void decode8_mxfp4_safe(const uint8_t* blk, const uint8_t* row_end,
                                                   int sub_k, float (&out)[8]) {
    const float d = quant_e8m0_to_f32_half(__ldg(blk));
    const bool hi = sub_k >= 16;
    const uint8_t* q = blk + 1 + (hi ? (sub_k - 16) : sub_k);
    const uint32_t w0 = load_u32_tail_safe(q, row_end);
    const uint32_t w1 = load_u32_tail_safe(q + 4, row_end);
    const uint32_t p0 = hi ? ((w0 >> 4) & 0x0F0F0F0Fu) : (w0 & 0x0F0F0F0Fu);
    const uint32_t p1 = hi ? ((w1 >> 4) & 0x0F0F0F0Fu) : (w1 & 0x0F0F0F0Fu);
    const uint32_t nib0 = __byte_perm(p0 | (p0 >> 4), 0u, 0x4420u);
    const uint32_t nib1 = __byte_perm(p1 | (p1 >> 4), 0u, 0x4420u);
    unpack_i8x4_f32(e2m1x4_lut(nib0), d, out + 0);
    unpack_i8x4_f32(e2m1x4_lut(nib1), d, out + 4);
}

template <int M>
__device__ __forceinline__ void dp4a_256_q4_1(const uint8_t* row_ptr, int chunk_idx,
                                              const int32_t* __restrict__ q8_qs,
                                              const float2* __restrict__ q8_ds, int nblocks,
                                              int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int blk_base = chunk_idx << 3;
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(blk_base + sb) * sizeof(BlockQ4_1);
    const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
    const float d = quant_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
    const float mn = quant_f16_to_f32(static_cast<uint16_t>(dm >> 16));
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 4) + g);
    const int32_t q0 = static_cast<int32_t>(qw & 0x0F0F0F0Fu);
    const int32_t q1 = static_cast<int32_t>((qw >> 4) & 0x0F0F0F0Fu);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + g + 4),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + g), 0));
        const float2 xd = __ldg(q8_ds + b);
        acc[m] = fmaf(d * xd.x, static_cast<float>(dp), acc[m]);
        if (g == 0) acc[m] = fmaf(mn, xd.y, acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_q5_1(const uint8_t* row_ptr, int chunk_idx,
                                              const int32_t* __restrict__ q8_qs,
                                              const float2* __restrict__ q8_ds, int nblocks,
                                              int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int blk_base = chunk_idx << 3;
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(blk_base + sb) * sizeof(BlockQ5_1);
    const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
    const float d = quant_f16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
    const float mn = quant_f16_to_f32(static_cast<uint16_t>(dm >> 16));
    const uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(blk + 8) + g);
    const uint32_t h0 = expand_4bits_to_b4(qh >> (4 * g)) << 4;
    const uint32_t h1 = expand_4bits_to_b4(qh >> (16 + 4 * g)) << 4;
    const int32_t q0 = static_cast<int32_t>((qw & 0x0F0F0F0Fu) | h0);
    const int32_t q1 = static_cast<int32_t>(((qw >> 4) & 0x0F0F0F0Fu) | h1);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + g + 4),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + g), 0));
        const float2 xd = __ldg(q8_ds + b);
        acc[m] = fmaf(d * xd.x, static_cast<float>(dp), acc[m]);
        if (g == 0) acc[m] = fmaf(mn, xd.y, acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_q2_0(const uint8_t* row_ptr, int chunk_idx,
                                              const int32_t* __restrict__ q8_qs,
                                              const float2* __restrict__ q8_ds, int nblocks,
                                              int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const int blk_base = chunk_idx << 3;
    const std::size_t blk64 = static_cast<std::size_t>(chunk_idx) * 4u + static_cast<std::size_t>(sb >> 1);
    const uint8_t* blk = row_ptr + blk64 * sizeof(BlockQ2_0);
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t q16 = static_cast<uint32_t>(
        ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb & 1) * 8 + g * 2)));
    const uint32_t qe = __byte_perm(0x020100FFu, 0u, q16 & 0x3333u);
    const uint32_t qo = __byte_perm(0x020100FFu, 0u, (q16 >> 2) & 0x3333u);
    const int32_t q0 = static_cast<int32_t>(__byte_perm(qe, qo, 0x5140u));
    const int32_t q1 = static_cast<int32_t>(__byte_perm(qe, qo, 0x7362u));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(d * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq1_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint16_t qh = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 34 + sb * 2));
    const float dl = d * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + 2 + sb * 4 + g)) |
                         ((static_cast<uint32_t>(qh >> (3 * g)) & 7u) << 8);
    const uint32_t g32 = __ldg(iq_dev::k_iq1s_grid + idx);
    const int32_t q0 = __vsub4(static_cast<int32_t>(g32 & 0x0F0F0F0Fu), 0x01010101);
    const int32_t q1 = __vsub4(static_cast<int32_t>((g32 >> 4) & 0x0F0F0F0Fu), 0x01010101);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        const float2 xd = __ldg(q8_ds + b);
        acc[m] = fmaf(dl * xd.x, static_cast<float>(dp), acc[m]);
        if (g == 0) acc[m] = fmaf(dl * delta, xd.y, acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq1_m(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const auto* sc16 = reinterpret_cast<const uint16_t*>(blk + 48);
    const uint16_t s0 = ld16_b2(sc16 + 0);
    const uint16_t s1 = ld16_b2(sc16 + 1);
    const uint16_t s2 = ld16_b2(sc16 + 2);
    const uint16_t s3 = ld16_b2(sc16 + 3);
    const uint16_t d_bits = static_cast<uint16_t>(
        (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const float d = quant_f16_to_f32(d_bits);
    const uint16_t sc_w = (sb < 2) ? s0 : (sb < 4) ? s1 : (sb < 6) ? s2 : s3;
    const int sc_shift = 6 * (sb & 1) + (g >= 2 ? 3 : 0);
    const float dl = d * static_cast<float>(2u * ((sc_w >> sc_shift) & 7u) + 1u);
    const uint8_t qhb = __ldg(blk + 32 + 2 * sb + (g >> 1));
    const uint32_t qhl = (g & 1) ? static_cast<uint32_t>(qhb >> 4)
                                 : static_cast<uint32_t>(qhb & 0x0Fu);
    const uint32_t idx = static_cast<uint32_t>(__ldg(blk + sb * 4 + g)) | ((qhl & 7u) << 8);
    const float delta = (qhl & 8u) ? -0.125f : 0.125f;
    const uint32_t g32 = __ldg(iq_dev::k_iq1s_grid + idx);
    const int32_t q0 = __vsub4(static_cast<int32_t>(g32 & 0x0F0F0F0Fu), 0x01010101);
    const int32_t q1 = __vsub4(static_cast<int32_t>((g32 >> 4) & 0x0F0F0F0Fu), 0x01010101);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t x0 = __ldg(q8_qs + b * 8 + 2 * g);
        const int32_t x1 = __ldg(q8_qs + b * 8 + 2 * g + 1);
        const int32_t dp = __dp4a(q1, x1, __dp4a(q0, x0, 0));
        const int32_t sum_x8 = __dp4a(0x01010101, x1, __dp4a(0x01010101, x0, 0));
        acc[m] = fmaf(dl * __ldg(q8_ds + b).x,
                      fmaf(delta, static_cast<float>(sum_x8), static_cast<float>(dp)), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_xxs(const uint8_t* blk, int blk_base,
                                                 const int32_t* __restrict__ q8_qs,
                                                 const float2* __restrict__ q8_ds, int nblocks,
                                                 int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t a0 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 2 + sb * 8));
    const uint32_t a1 = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 6 + sb * 8));
    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    const uint64_t g64 = __ldg(iq_dev::k_iq2xxs_grid + ((a0 >> (8 * g)) & 0xFFu));
    const uint32_t signs = unpack_iq_ksigns(a1 >> (7 * g));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu));
    const int32_t q1 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(db * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_xs(const uint8_t* blk, int blk_base,
                                                const int32_t* __restrict__ q8_qs,
                                                const float2* __restrict__ q8_ds, int nblocks,
                                                int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint16_t q16 = ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2));
    const uint8_t sc_b = __ldg(blk + 66 + sb);
    const uint32_t ls = (g < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu)
                                : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint64_t g64 = __ldg(iq_dev::k_iq2xs_grid + (q16 & 511u));
    const uint32_t signs = unpack_iq_ksigns(static_cast<uint32_t>(q16 >> 9));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), signs & 0x0Fu));
    const int32_t q1 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(db * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq2_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t qs_b = static_cast<uint32_t>(__ldg(blk + 2 + sb * 4 + g));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + sb));
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 34 + sb * 4 + g));
    const uint8_t sc_b = __ldg(blk + 74 + sb);
    const uint32_t ls = (g < 2) ? static_cast<uint32_t>(sc_b & 0x0Fu)
                                : static_cast<uint32_t>(sc_b >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;
    const uint32_t idx = qs_b | ((qh_b << (8 - 2 * g)) & 0x300u);
    const uint64_t g64 = __ldg(iq_dev::k_iq2s_grid + idx);
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64), s_b & 0x0Fu));
    const int32_t q1 =
        static_cast<int32_t>(apply_sign_nib4(static_cast<uint32_t>(g64 >> 32), (s_b >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(db * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq3_xxs(const uint8_t* blk, int blk_base,
                                                 const int32_t* __restrict__ q8_qs,
                                                 const float2* __restrict__ q8_ds, int nblocks,
                                                 int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t a = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 66 + sb * 4));
    const float db = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2)));
    const uint32_t g0 = __ldg(iq_dev::k_iq3xxs_grid + (q2 & 0xFFu));
    const uint32_t g1 = __ldg(iq_dev::k_iq3xxs_grid + (q2 >> 8));
    const uint32_t signs = unpack_iq_ksigns(a >> (7 * g));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(g0, signs & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(apply_sign_nib4(g1, (signs >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(db * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M>
__device__ __forceinline__ void dp4a_256_iq3_s(const uint8_t* blk, int blk_base,
                                               const int32_t* __restrict__ q8_qs,
                                               const float2* __restrict__ q8_ds, int nblocks,
                                               int lane, float (&acc)[M]) {
    const int sb = lane >> 2;
    const int g = lane & 3;
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint8_t sc_b = __ldg(blk + 106 + (sb >> 1));
    const uint32_t ls = (sb & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                 : static_cast<uint32_t>(sc_b & 0x0Fu);
    const float db = d * static_cast<float>(1u + 2u * ls);
    const uint32_t q2 =
        static_cast<uint32_t>(ld16_b2(reinterpret_cast<const uint16_t*>(blk + 2 + (sb * 4 + g) * 2)));
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + sb));
    const uint32_t i0 = (q2 & 0xFFu) | ((qh_b << (8 - 2 * g)) & 0x100u);
    const uint32_t i1 = (q2 >> 8) | ((qh_b << (7 - 2 * g)) & 0x100u);
    const uint32_t g0 = __ldg(iq_dev::k_iq3s_grid + i0);
    const uint32_t g1 = __ldg(iq_dev::k_iq3s_grid + i1);
    const uint32_t s_b = static_cast<uint32_t>(__ldg(blk + 74 + sb * 4 + g));
    const int32_t q0 = static_cast<int32_t>(apply_sign_nib4(g0, s_b & 0x0Fu));
    const int32_t q1 = static_cast<int32_t>(apply_sign_nib4(g1, (s_b >> 4) & 0x0Fu));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * nblocks + blk_base + sb;
        const int32_t dp = __dp4a(q1, __ldg(q8_qs + b * 8 + 2 * g + 1),
                                  __dp4a(q0, __ldg(q8_qs + b * 8 + 2 * g), 0));
        acc[m] = fmaf(db * __ldg(q8_ds + b).x, static_cast<float>(dp), acc[m]);
    }
}

template <int M, l2::Evict Evict = l2::Evict::none>
__device__ __forceinline__ void dp4a_256_q2_k(const uint8_t* blk, int blk_base,
                                              const int32_t* __restrict__ q8_qs,
                                              const float2* __restrict__ q8_ds, int nblocks,
                                              uint64_t wpol, int lane, float (&acc)[M]) {
    const auto* ptr_u32 = reinterpret_cast<const uint32_t*>(blk);
    const uint32_t raw =
        (lane < 21) ? l2::ld_stream_u32<Evict>(ptr_u32 + lane, wpol) : 0u;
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
        const int32_t x0 = __ldg(q8_qs + b0 * 8 + g);
        const int32_t x1 = __ldg(q8_qs + b1 * 8 + g);
        const int32_t dp0 = __dp4a(q0, x0, 0);
        const int32_t su0 = __dp4a(0x01010101, x0, 0);
        const int32_t dp1 = __dp4a(q1, x1, 0);
        const int32_t su1 = __dp4a(0x01010101, x1, 0);
        acc[m] = fmaf(__ldg(q8_ds + b0).x,
                      fmaf(ds0, static_cast<float>(dp0), -dm0 * static_cast<float>(su0)), acc[m]);
        acc[m] = fmaf(__ldg(q8_ds + b1).x,
                      fmaf(ds1, static_cast<float>(dp1), -dm1 * static_cast<float>(su1)), acc[m]);
    }
}

__device__ __forceinline__ void load_iq3_xxs_s8tc_elem(const uint8_t* blk, int sub8, int gth,
                                                       uint32_t& idx_lo, uint32_t& idx_hi,
                                                       uint32_t& s_lo, uint32_t& s_hi, float& dw) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint32_t a = ld32_b2(reinterpret_cast<const uint16_t*>(blk + 66 + sub8 * 4));
    dw = d * (0.5f + static_cast<float>(a >> 28)) * 0.5f;
    const int l_lo = gth >> 1;
    const int half_lo = gth & 1;
    const int l_hi = 2 + l_lo;
    idx_lo = static_cast<uint32_t>(__ldg(blk + 2 + sub8 * 8 + l_lo * 2 + half_lo));
    idx_hi = static_cast<uint32_t>(__ldg(blk + 2 + sub8 * 8 + l_hi * 2 + half_lo));
    const uint32_t sg_lo = unpack_iq_ksigns(a >> (7 * l_lo));
    const uint32_t sg_hi = unpack_iq_ksigns(a >> (7 * l_hi));
    s_lo = (half_lo ? (sg_lo >> 4) : sg_lo) & 0x0Fu;
    s_hi = (half_lo ? (sg_hi >> 4) : sg_hi) & 0x0Fu;
}

__device__ __forceinline__ void load_iq3_s_s8tc_elem(const uint8_t* blk, int sub8, int gth,
                                                     uint32_t& idx_lo, uint32_t& idx_hi,
                                                     uint32_t& s_lo, uint32_t& s_hi, float& dw) {
    const float d = quant_f16_to_f32(ld16_b2(reinterpret_cast<const uint16_t*>(blk)));
    const uint8_t sc_b = __ldg(blk + 106 + (sub8 >> 1));
    const uint32_t ls = (sub8 & 1) ? static_cast<uint32_t>(sc_b >> 4)
                                   : static_cast<uint32_t>(sc_b & 0x0Fu);
    dw = d * static_cast<float>(1u + 2u * ls);
    const int l_lo = gth >> 1;
    const int half_lo = gth & 1;
    const int l_hi = 2 + l_lo;
    const uint32_t qh_b = static_cast<uint32_t>(__ldg(blk + 66 + sub8));
    idx_lo = static_cast<uint32_t>(__ldg(blk + 2 + sub8 * 8 + l_lo * 2 + half_lo)) |
             ((qh_b << (8 - 2 * l_lo - half_lo)) & 0x100u);
    idx_hi = static_cast<uint32_t>(__ldg(blk + 2 + sub8 * 8 + l_hi * 2 + half_lo)) |
             ((qh_b << (8 - 2 * l_hi - half_lo)) & 0x100u);
    const uint32_t sg_lo = static_cast<uint32_t>(__ldg(blk + 74 + sub8 * 4 + l_lo));
    const uint32_t sg_hi = static_cast<uint32_t>(__ldg(blk + 74 + sub8 * 4 + l_hi));
    s_lo = (half_lo ? (sg_lo >> 4) : sg_lo) & 0x0Fu;
    s_hi = (half_lo ? (sg_hi >> 4) : sg_hi) & 0x0Fu;
}

}  // namespace seppia::kernels::qdec

#endif
