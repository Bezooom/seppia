#include "kernels/dense/s8tc_device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/quant_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void load_raw_row_32(const uint8_t* row_ptr, int blk, int gth,
                                                uint32_t& a_lo, uint32_t& a_hi, float& dw,
                                                float& dm) {
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ4_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ5_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t qh = load_u32_unaligned(bp + 2);
        const uint32_t w4 = load_u32_unaligned(bp + 6 + gth * 4);
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const uint32_t b = (w4 >> (j * 8)) & 0xFFu;
            const uint32_t v0 = (b & 0x0Fu) | (((qh >> o0) & 1u) << 4);
            const uint32_t v1 = (b >> 4) | (((qh >> (o0 + 16)) & 1u) << 4);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockQ8_0);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        a_lo = load_u32_unaligned(bp + 2 + gth * 4);
        a_hi = load_u32_unaligned(bp + 2 + 16 + gth * 4);
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int half128 = sub8 >> 2;
        const int shift = 2 * (sub8 & 3);
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ3_K);
        const float d_all = quant_f16_to_f32(load_u16_unaligned(bp + 108));
        dw = d_all * static_cast<float>(q3_k_scale_at(bp + 96, 2 * sub8 + 0));
        dm = d_all * static_cast<float>(q3_k_scale_at(bp + 96, 2 * sub8 + 1));
        const uint8_t* hm = bp;
        const uint8_t* qs = bp + 32 + half128 * 32;
        const uint32_t q0 = load_u32_unaligned(qs + gth * 4);
        const uint32_t q1 = load_u32_unaligned(qs + 16 + gth * 4);
        const uint32_t h0 = load_u32_unaligned(hm + gth * 4);
        const uint32_t h1 = load_u32_unaligned(hm + 16 + gth * 4);
        const uint32_t hi0 = ((sub8 <= 2) ? (h0 << (2 - sub8)) : (h0 >> (sub8 - 2))) & 0x04040404u;
        const uint32_t hi1 = ((sub8 <= 2) ? (h1 << (2 - sub8)) : (h1 >> (sub8 - 2))) & 0x04040404u;
        a_lo = ((q0 >> shift) & 0x03030303u) | hi0;
        a_hi = ((q1 >> shift) & 0x03030303u) | hi1;
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ4_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t* qs = bp + 16 + chunk64 * 32;
        const uint32_t w0 = load_u32_unaligned(qs + gth * 4);
        const uint32_t w1 = load_u32_unaligned(qs + 16 + gth * 4);
        a_lo = (half32 ? (w0 >> 4) : w0) & 0x0F0F0F0Fu;
        a_hi = (half32 ? (w1 >> 4) : w1) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int chunk64 = sub8 >> 1;
        const int half32 = sub8 & 1;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ5_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const float dmin = quant_f16_to_f32(load_u16_unaligned(bp + 2));
        uint8_t sc = 0, mn = 0;
        decode_k4_scale_min(sub8, bp + 4, sc, mn);
        dw = d * static_cast<float>(sc);
        dm = dmin * static_cast<float>(mn);
        const uint8_t ubit = static_cast<uint8_t>(1u << sub8);
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48 + chunk64 * 32;
        uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint8_t b0 = qs[o0];
            const uint8_t b1 = qs[o1];
            const uint32_t v0 =
                (half32 ? static_cast<uint32_t>(b0 >> 4) : static_cast<uint32_t>(b0 & 0x0Fu)) |
                ((qh[o0] & ubit) ? 16u : 0u);
            const uint32_t v1 =
                (half32 ? static_cast<uint32_t>(b1 >> 4) : static_cast<uint32_t>(b1 & 0x0Fu)) |
                ((qh[o1] & ubit) ? 16u : 0u);
            w_lo |= v0 << (j * 8);
            w_hi |= v1 << (j * 8);
        }
        a_lo = w_lo;
        a_hi = w_hi;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        const int half128 = sub8 >> 2;
        const int quad32 = sub8 & 3;
        const bool hi_nib = quad32 >= 2;
        const int qh_shift = 2 * quad32;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockQ6_K);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp + 208));
        const auto* sc_ptr = reinterpret_cast<const int8_t*>(bp + 192) + half128 * 8;
        dw = d * static_cast<float>(sc_ptr[2 * quad32 + 0]);
        dm = d * static_cast<float>(sc_ptr[2 * quad32 + 1]);
        const uint8_t* ql = bp + half128 * 64 + ((quad32 & 1) ? 32 : 0);
        const uint8_t* qh = bp + 128 + half128 * 32;
        uint32_t u_lo = 0u, u_hi = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o0 = gth * 4 + j;
            const int o1 = 16 + o0;
            const uint32_t low0 =
                hi_nib ? static_cast<uint32_t>(ql[o0] >> 4) : static_cast<uint32_t>(ql[o0] & 0x0Fu);
            const uint32_t hi0 = static_cast<uint32_t>((qh[o0] >> qh_shift) & 3u);
            const uint32_t low1 =
                hi_nib ? static_cast<uint32_t>(ql[o1] >> 4) : static_cast<uint32_t>(ql[o1] & 0x0Fu);
            const uint32_t hi1 = static_cast<uint32_t>((qh[o1] >> qh_shift) & 3u);
            u_lo |= (low0 | (hi0 << 4)) << (j * 8);
            u_hi |= (low1 | (hi1 << 4)) << (j * 8);
        }
        a_lo = u_lo;
        a_hi = u_hi;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(blk) * sizeof(BlockIQ4_NL);
        dw = quant_f16_to_f32(load_u16_unaligned(bp));
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 2 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const int kbx = blk >> 3;
        const int ib = blk & 7;
        const uint8_t* bp = row_ptr + static_cast<std::size_t>(kbx) * sizeof(BlockIQ4_XS);
        const float d = quant_f16_to_f32(load_u16_unaligned(bp));
        const uint16_t scales_h = load_u16_unaligned(bp + 2);
        const uint32_t scales_l = load_u32_unaligned(bp + 4);
        const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        dw = d * static_cast<float>(ls - 32);
        dm = 0.0f;
        const uint32_t w4 = load_u32_unaligned(bp + 8 + ib * 16 + gth * 4);
        a_lo = w4 & 0x0F0F0F0Fu;
        a_hi = (w4 >> 4) & 0x0F0F0F0Fu;
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_s8tc_kernel(const uint8_t* __restrict__ src_raw, void* __restrict__ dst_tiles, int rows,
                   int cols, std::size_t row_bytes) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::iq3_xxs || Fmt == weights::DenseFormat::iq3_s) {
        const int kbx = blk >> 3;
        const int sub8 = blk & 7;
        uint32_t i0 = 0u, i2 = 0u, s0 = 0u, s2 = 0u;
        uint32_t i1 = 0u, i3 = 0u, s1 = 0u, s3 = 0u;
        if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
            if (r0 < rows) {
                const uint8_t* bp = src_raw + static_cast<std::size_t>(r0) * row_bytes +
                                    static_cast<std::size_t>(kbx) * sizeof(BlockIQ3_XXS);
                qdec::load_iq3_xxs_s8tc_elem(bp, sub8, gth, i0, i2, s0, s2, dw0);
            }
            if (r1 < rows) {
                const uint8_t* bp = src_raw + static_cast<std::size_t>(r1) * row_bytes +
                                    static_cast<std::size_t>(kbx) * sizeof(BlockIQ3_XXS);
                qdec::load_iq3_xxs_s8tc_elem(bp, sub8, gth, i1, i3, s1, s3, dw1);
            }
            auto* t = static_cast<S8tcTileIQ3_XXS*>(dst_tiles) + wid;
            t->ql[lane] = (i0 & 0xFFu) | ((i2 & 0xFFu) << 8) | ((i1 & 0xFFu) << 16) |
                          ((i3 & 0xFFu) << 24);
            t->signs[lane] = static_cast<uint16_t>((s0 & 0x0Fu) | ((s2 & 0x0Fu) << 4) |
                                                   ((s1 & 0x0Fu) << 8) | ((s3 & 0x0Fu) << 12));
            if (gth == 0) {
                t->d[gid] = dw0;
                t->d[gid + 8] = dw1;
            }
        } else {
            if (r0 < rows) {
                const uint8_t* bp = src_raw + static_cast<std::size_t>(r0) * row_bytes +
                                    static_cast<std::size_t>(kbx) * sizeof(BlockIQ3_S);
                qdec::load_iq3_s_s8tc_elem(bp, sub8, gth, i0, i2, s0, s2, dw0);
            }
            if (r1 < rows) {
                const uint8_t* bp = src_raw + static_cast<std::size_t>(r1) * row_bytes +
                                    static_cast<std::size_t>(kbx) * sizeof(BlockIQ3_S);
                qdec::load_iq3_s_s8tc_elem(bp, sub8, gth, i1, i3, s1, s3, dw1);
            }
            auto* t = static_cast<S8tcTileIQ3_S*>(dst_tiles) + wid;
            t->ql[lane] = (i0 & 0xFFu) | ((i2 & 0xFFu) << 8) | ((i1 & 0xFFu) << 16) |
                          ((i3 & 0xFFu) << 24);
            t->signs[lane] = static_cast<uint16_t>((s0 & 0x0Fu) | ((s2 & 0x0Fu) << 4) |
                                                   ((s1 & 0x0Fu) << 8) | ((s3 & 0x0Fu) << 12));
            t->qh[lane] = static_cast<uint8_t>(((i0 >> 8) & 1u) | (((i2 >> 8) & 1u) << 1) |
                                               (((i1 >> 8) & 1u) << 2) | (((i3 >> 8) & 1u) << 3));
            if (gth == 0) {
                t->d[gid] = dw0;
                t->d[gid + 8] = dw1;
            }
        }
        return;
    }
    if (r0 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r0) * row_bytes, blk, gth, a0, a2,
                             dw0, dm0);
    }
    if (r1 < rows) {
        load_raw_row_32<Fmt>(src_raw + static_cast<std::size_t>(r1) * row_bytes, blk, gth, a1, a3,
                             dw1, dm1);
    }

    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        auto* t = static_cast<S8tcTileQ4_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        auto* t = static_cast<S8tcTileQ5_0*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        auto* t = static_cast<S8tcTileQ8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        auto* t = static_cast<S8tcTileQ3_K*>(dst_tiles) + wid;
        if (r0 >= rows) {
            a0 = 0x04040404u;
            a2 = 0x04040404u;
        }
        if (r1 >= rows) {
            a1 = 0x04040404u;
            a3 = 0x04040404u;
        }
        t->ql[lane] = ((a0 & 0x03030303u) << 0) | ((a2 & 0x03030303u) << 2) |
                      ((a1 & 0x03030303u) << 4) | ((a3 & 0x03030303u) << 6);
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 2)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 2)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 2)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 2)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->sc[gid] = __floats2half2_rn(dw0, dm0);
            t->sc[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        auto* t = static_cast<S8tcTileQ4_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        auto* t = static_cast<S8tcTileQ5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t nib = (((a0 >> (j * 8 + 4)) & 1u) << 0) |
                                 (((a2 >> (j * 8 + 4)) & 1u) << 1) |
                                 (((a1 >> (j * 8 + 4)) & 1u) << 2) |
                                 (((a3 >> (j * 8 + 4)) & 1u) << 3);
            qh |= static_cast<uint16_t>(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) {
            t->dm[gid] = __floats2half2_rn(dw0, dm0);
            t->dm[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        auto* t = static_cast<S8tcTileQ6_K*>(dst_tiles) + wid;
        if (r0 >= rows) {
            a0 = 0x20202020u;
            a2 = 0x20202020u;
        }
        if (r1 >= rows) {
            a1 = 0x20202020u;
            a3 = 0x20202020u;
        }
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        t->qh[lane] = (((a0 >> 4) & 0x03030303u) << 0) | (((a2 >> 4) & 0x03030303u) << 2) |
                      (((a1 >> 4) & 0x03030303u) << 4) | (((a3 >> 4) & 0x03030303u) << 6);
        if (gth == 0) {
            t->sc[gid] = __floats2half2_rn(dw0, dm0);
            t->sc[gid + 8] = __floats2half2_rn(dw1, dm1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        auto* t = static_cast<S8tcTileIQ4_NL*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = __float2half_rn(dw0);
            t->d[gid + 8] = __float2half_rn(dw1);
        }
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        auto* t = static_cast<S8tcTileIQ4_XS*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) {
            t->d[gid] = dw0;
            t->d[gid + 8] = dw1;
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
dequant_s8tc_bf16_kernel(const uint8_t* __restrict__ w_tiles, __nv_bfloat16* __restrict__ dst_bf16,
                         int rows, int cols) {
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    unpack_s8tc_tile<Fmt, l2::Evict::none>(w_tiles + static_cast<std::size_t>(wid) * k_tb, lane,
                                           gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool hi_q6) {
        if (r >= rows) return;
        float f[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Fmt == weights::DenseFormat::q6_k || Fmt == weights::DenseFormat::q3_k) {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
            } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                                 Fmt == weights::DenseFormat::q5_k) {
                const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
                f[j] = fmaf(dw, static_cast<float>(b), -dm);
            } else {
                const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
                f[j] = dw * static_cast<float>(b);
            }
        }
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = __floats2bfloat162_rn(f[0], f[1]);
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = __floats2bfloat162_rn(f[2], f[3]);
        *reinterpret_cast<uint2*>(dst_bf16 + static_cast<std::size_t>(r) * cols + k_off) = out;
    };

    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int k0 = blk * 32 + gth * 4;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k0 + 16, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k0 + 16, a3, dw1, dm1, true);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void decode_s8tc_4(uint32_t word, float dw, float dm, bool hi_q6,
                                              float (&f)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Fmt == weights::DenseFormat::q6_k || Fmt == weights::DenseFormat::q3_k) {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            f[j] = (hi_q6 ? dm : dw) * static_cast<float>(b);
        } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                             Fmt == weights::DenseFormat::q5_k) {
            const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
            f[j] = fmaf(dw, static_cast<float>(b), -dm);
        } else {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            f[j] = dw * static_cast<float>(b);
        }
    }
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void reduce_fp8_amax_range(const uint8_t* __restrict__ tp,
                                                      int blk_begin, int blk_end, int wid, int lane,
                                                      int gid, int gth, float (&sm_amax)[4][16],
                                                      float& amax0, float& amax1) {
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    float local0 = 0.0f;
    float local1 = 0.0f;
    for (int blk = blk_begin + wid; blk < blk_end; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                               gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
        float f[4];
        decode_s8tc_4<Fmt>(a0, dw0, dm0, false, f);
        local0 = fmaxf(local0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode_s8tc_4<Fmt>(a2, dw0, dm0, true, f);
        local0 = fmaxf(local0, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode_s8tc_4<Fmt>(a1, dw1, dm1, false, f);
        local1 = fmaxf(local1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        decode_s8tc_4<Fmt>(a3, dw1, dm1, true, f);
        local1 = fmaxf(local1, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    local0 = fmaxf(local0, __shfl_xor_sync(0xFFFFFFFFu, local0, 1));
    local0 = fmaxf(local0, __shfl_xor_sync(0xFFFFFFFFu, local0, 2));
    local1 = fmaxf(local1, __shfl_xor_sync(0xFFFFFFFFu, local1, 1));
    local1 = fmaxf(local1, __shfl_xor_sync(0xFFFFFFFFu, local1, 2));
    if (gth == 0) {
        sm_amax[wid][gid] = local0;
        sm_amax[wid][gid + 8] = local1;
    }
    __syncthreads();
    amax0 = fmaxf(fmaxf(sm_amax[0][gid], sm_amax[1][gid]),
                  fmaxf(sm_amax[2][gid], sm_amax[3][gid]));
    amax1 = fmaxf(fmaxf(sm_amax[0][gid + 8], sm_amax[1][gid + 8]),
                  fmaxf(sm_amax[2][gid + 8], sm_amax[3][gid + 8]));
}

template <weights::DenseFormat Fmt, bool k_to_int8>
__device__ __forceinline__ void write_8bit_range(const uint8_t* __restrict__ tp,
                                                 uint8_t* __restrict__ dst_q, int rows, int cols,
                                                 int blk_begin, int blk_end, int wid, int lane,
                                                 int gid, int gth, int r0, int r1, float inv0,
                                                 float inv1) {
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    auto pack4 = [](const float (&f)[4], float inv) -> uint32_t {
        if constexpr (k_to_int8) {
            return f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv);
        } else {
            return fp8x::f32x4_to_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
        }
    };
    for (int blk = blk_begin + wid; blk < blk_end; blk += 4) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
        unpack_s8tc_tile<Fmt, l2::Evict::none>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                               gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
        const int k0 = blk * 32 + gth * 4;
        float f[4];
        if (r0 < rows) {
            decode_s8tc_4<Fmt>(a0, dw0, dm0, false, f);
            *reinterpret_cast<uint32_t*>(dst_q + static_cast<std::size_t>(r0) * cols + k0) =
                pack4(f, inv0);
            decode_s8tc_4<Fmt>(a2, dw0, dm0, true, f);
            *reinterpret_cast<uint32_t*>(dst_q + static_cast<std::size_t>(r0) * cols + k0 + 16) =
                pack4(f, inv0);
        }
        if (r1 < rows) {
            decode_s8tc_4<Fmt>(a1, dw1, dm1, false, f);
            *reinterpret_cast<uint32_t*>(dst_q + static_cast<std::size_t>(r1) * cols + k0) =
                pack4(f, inv1);
            decode_s8tc_4<Fmt>(a3, dw1, dm1, true, f);
            *reinterpret_cast<uint32_t*>(dst_q + static_cast<std::size_t>(r1) * cols + k0 + 16) =
                pack4(f, inv1);
        }
    }
}

template <weights::DenseFormat Fmt, bool k_to_int8>
__global__ void __launch_bounds__(128)
dequant_s8tc_8bit_kernel(const uint8_t* __restrict__ w_tiles, uint8_t* __restrict__ dst_q,
                         float* __restrict__ out_scales, int rows, int cols) {
    constexpr float k_qmax = k_to_int8 ? 127.0f : 448.0f;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    __shared__ float sm_amax[4][16];
    float amax0 = 0.0f;
    float amax1 = 0.0f;
    reduce_fp8_amax_range<Fmt>(tp, 0, n_blks, wid, lane, gid, gth, sm_amax, amax0, amax1);

    const float inv0 = (amax0 > 0.0f) ? (k_qmax / amax0) : 0.0f;
    const float inv1 = (amax1 > 0.0f) ? (k_qmax / amax1) : 0.0f;
    if (wid == 0 && gth == 0) {
        if (r0 < rows) out_scales[r0] = amax0 * (1.0f / k_qmax);
        if (r1 < rows) out_scales[r1] = amax1 * (1.0f / k_qmax);
    }

    write_8bit_range<Fmt, k_to_int8>(tp, dst_q, rows, cols, 0, n_blks, wid, lane, gid, gth, r0, r1,
                                     inv0, inv1);
}

template <weights::DenseFormat Fmt, bool k_to_int8>
__global__ void __launch_bounds__(128)
dequant_s8tc_8bit_amax_kernel(const uint8_t* __restrict__ w_tiles, float* __restrict__ out_scales,
                              int rows, int cols, int blks_per_part) {
    constexpr float k_qmax = k_to_int8 ? 127.0f : 448.0f;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int n_blks = cols >> 5;
    const int blk_begin = static_cast<int>(blockIdx.y) * blks_per_part;
    const int blk_end = min(n_blks, blk_begin + blks_per_part);
    if (blk_begin >= blk_end) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    __shared__ float sm_amax[4][16];
    float m0 = 0.0f;
    float m1 = 0.0f;
    reduce_fp8_amax_range<Fmt>(tp, blk_begin, blk_end, wid, lane, gid, gth, sm_amax, m0, m1);

    if (wid == 0 && gth == 0) {
        const float sf0 = m0 * (1.0f / k_qmax);
        const float sf1 = m1 * (1.0f / k_qmax);
        if (r0 < rows && sf0 > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(out_scales + r0), __float_as_uint(sf0));
        }
        if (r1 < rows && sf1 > 0.0f) {
            atomicMax(reinterpret_cast<unsigned int*>(out_scales + r1), __float_as_uint(sf1));
        }
    }
}

template <weights::DenseFormat Fmt, bool k_to_int8>
__global__ void __launch_bounds__(128)
dequant_s8tc_8bit_write_kernel(const uint8_t* __restrict__ w_tiles, uint8_t* __restrict__ dst_q,
                               const float* __restrict__ scales, int rows, int cols,
                               int blks_per_part) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int n_blks = cols >> 5;
    const int blk_begin = static_cast<int>(blockIdx.y) * blks_per_part;
    const int blk_end = min(n_blks, blk_begin + blks_per_part);
    if (blk_begin >= blk_end) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    const float s0 = (r0 < rows) ? __ldg(scales + r0) : 0.0f;
    const float s1 = (r1 < rows) ? __ldg(scales + r1) : 0.0f;
    const float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    const float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;

    write_8bit_range<Fmt, k_to_int8>(tp, dst_q, rows, cols, blk_begin, blk_end, wid, lane, gid, gth,
                                     r0, r1, inv0, inv1);
}

template <bool k_to_int8>
__global__ void __launch_bounds__(128)
dequant_s8tc_8bit_q8_0_kernel(const uint8_t* __restrict__ w_tiles, uint8_t* __restrict__ dst_q,
                              float* __restrict__ out_scales, int rows, int cols,
                              int blks_per_part) {
    constexpr float k_qmax = k_to_int8 ? 127.0f : 448.0f;
    constexpr float k_q8_0_qmax = 127.0f;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int n_tiles = (rows + 15) >> 4;
    if (tile_idx >= n_tiles) return;
    const int n_blks = cols >> 5;
    const int blk_begin = static_cast<int>(blockIdx.y) * blks_per_part;
    const int blk_end = min(n_blks, blk_begin + blks_per_part);
    if (blk_begin >= blk_end) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int r0 = tile_idx * 16 + gid;
    const int r1 = r0 + 8;
    constexpr std::size_t k_tb = sizeof(S8tcTileQ8_0);
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    float dmax0 = 0.0f;
    float dmax1 = 0.0f;
    const int worker = wid * 4 + gth;
    for (int blk = worker; blk < n_blks; blk += 16) {
        const auto* t = reinterpret_cast<const S8tcTileQ8_0*>(tp + static_cast<std::size_t>(blk) * k_tb);
        dmax0 = fmaxf(dmax0, fabsf(__half2float(__ldg(&t->d[gid]))));
        dmax1 = fmaxf(dmax1, fabsf(__half2float(__ldg(&t->d[gid + 8]))));
    }
    dmax0 = fmaxf(dmax0, __shfl_xor_sync(0xFFFFFFFFu, dmax0, 1));
    dmax0 = fmaxf(dmax0, __shfl_xor_sync(0xFFFFFFFFu, dmax0, 2));
    dmax1 = fmaxf(dmax1, __shfl_xor_sync(0xFFFFFFFFu, dmax1, 1));
    dmax1 = fmaxf(dmax1, __shfl_xor_sync(0xFFFFFFFFu, dmax1, 2));

    __shared__ float sm_dmax[4][16];
    if (gth == 0) {
        sm_dmax[wid][gid] = dmax0;
        sm_dmax[wid][gid + 8] = dmax1;
    }
    __syncthreads();
    const float amax0 =
        fmaxf(fmaxf(sm_dmax[0][gid], sm_dmax[1][gid]), fmaxf(sm_dmax[2][gid], sm_dmax[3][gid])) *
        k_q8_0_qmax;
    const float amax1 = fmaxf(fmaxf(sm_dmax[0][gid + 8], sm_dmax[1][gid + 8]),
                              fmaxf(sm_dmax[2][gid + 8], sm_dmax[3][gid + 8])) *
                        k_q8_0_qmax;

    const float s0 = amax0 * (1.0f / k_qmax);
    const float s1 = amax1 * (1.0f / k_qmax);
    const float inv0 = (blks_per_part >= n_blks)
                           ? ((amax0 > 0.0f) ? (k_qmax / amax0) : 0.0f)
                           : ((s0 > 0.0f) ? (1.0f / s0) : 0.0f);
    const float inv1 = (blks_per_part >= n_blks)
                           ? ((amax1 > 0.0f) ? (k_qmax / amax1) : 0.0f)
                           : ((s1 > 0.0f) ? (1.0f / s1) : 0.0f);
    if (blockIdx.y == 0 && wid == 0 && gth == 0) {
        if (r0 < rows) out_scales[r0] = s0;
        if (r1 < rows) out_scales[r1] = s1;
    }

    write_8bit_range<weights::DenseFormat::q8_0, k_to_int8>(tp, dst_q, rows, cols, blk_begin,
                                                            blk_end, wid, lane, gid, gth, r0, r1,
                                                            inv0, inv1);
}

int device_sms() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    thread_local int cache[16] = {};
    if (dev >= 0 && dev < 16 && cache[dev] != 0) return cache[dev];
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (dev >= 0 && dev < 16) cache[dev] = sms;
    return sms;
}

template <bool k_to_int8>
void launch_s8tc_dequant_8bit_rows(const weights::Dense& w, void* out_q, float* out_scales,
                                   const char* err_desc, const char* err_fmt, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 err_desc);
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const int target_ctas = std::max(1, device_sms() * 2);
    int k_splits = 1;
    if (n_tiles < target_ctas && n_blks >= 8) {
        const int want = (target_ctas + n_tiles - 1) / n_tiles;
        const int max_by_k = n_blks / 4;
        k_splits = std::clamp(want, 1, std::min(max_by_k, 32));
    }
    dispatch_s8tc_fmt(w.format, err_fmt, [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        if constexpr (k_fmt == weights::DenseFormat::q8_0) {
            const int blks_per_part = (n_blks + k_splits - 1) / k_splits;
            const int active_splits = (n_blks + blks_per_part - 1) / blks_per_part;
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(active_splits));
            dequant_s8tc_8bit_q8_0_kernel<k_to_int8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<uint8_t*>(out_q), out_scales,
                w.rows, w.cols, blks_per_part);
        } else if (k_splits == 1) {
            const dim3 grid(static_cast<unsigned>(n_tiles));
            dequant_s8tc_8bit_kernel<k_fmt, k_to_int8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<uint8_t*>(out_q), out_scales,
                w.rows, w.cols);
        } else {
            const int blks_per_part = (n_blks + k_splits - 1) / k_splits;
            const int active_splits = (n_blks + blks_per_part - 1) / blks_per_part;
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(active_splits));
            CUDA_CHECK(cudaMemsetAsync(
                out_scales, 0, static_cast<std::size_t>(w.rows) * sizeof(float), stream));
            dequant_s8tc_8bit_amax_kernel<k_fmt, k_to_int8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), out_scales, w.rows, w.cols, blks_per_part);
            CUDA_CHECK(cudaGetLastError());
            dequant_s8tc_8bit_write_kernel<k_fmt, k_to_int8><<<grid, 128, 0, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<uint8_t*>(out_q), out_scales,
                w.rows, w.cols, blks_per_part);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void repack_to_s8tc(const void* src_raw, weights::DenseFormat fmt, int rows, int cols,
                    void* dst_tiles, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(src_raw != nullptr && dst_tiles != nullptr, "dense::repack_to_s8tc: null pointer");
    SEPPIA_CHECK(s8tc_matrix_bytes(fmt, rows, cols) > 0,
                 "dense::repack_to_s8tc: unsupported format or alignment");
    const int n_blks = cols >> 5;
    const int n_tiles = (rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    const auto* raw = static_cast<const uint8_t*>(src_raw);
    detail::dispatch_s8tc_fmt(fmt, "dense::repack_to_s8tc: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        std::size_t row_bytes = 0;
        if constexpr (k_fmt == weights::DenseFormat::q4_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ4_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ5_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q8_0) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockQ8_0);
        } else if constexpr (k_fmt == weights::DenseFormat::q3_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ3_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q4_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ4_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q5_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ5_K);
        } else if constexpr (k_fmt == weights::DenseFormat::q6_k) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockQ6_K);
        } else if constexpr (k_fmt == weights::DenseFormat::iq4_nl) {
            row_bytes = static_cast<std::size_t>(cols / 32) * sizeof(BlockIQ4_NL);
        } else if constexpr (k_fmt == weights::DenseFormat::iq4_xs) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockIQ4_XS);
        } else if constexpr (k_fmt == weights::DenseFormat::iq3_xxs) {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockIQ3_XXS);
        } else {
            row_bytes = static_cast<std::size_t>(cols / 256) * sizeof(BlockIQ3_S);
        }
        repack_s8tc_kernel<k_fmt><<<grid, 128, 0, stream>>>(raw, dst_tiles, rows, cols, row_bytes);
    });
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void s8tc_dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_dequant_rows: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (w.rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    dispatch_s8tc_fmt(w.format, "dense::s8tc_dequant_rows: unsupported format", [&](auto fmt_c) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_c)>::value;
        dequant_s8tc_bf16_kernel<k_fmt><<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(w.data), static_cast<__nv_bfloat16*>(out_bf16), w.rows,
            w.cols);
    });
    CUDA_CHECK(cudaGetLastError());
}

void s8tc_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           Stream stream) {
    launch_s8tc_dequant_8bit_rows<false>(w, out_fp8, out_scales,
                                         "dense::s8tc_dequant_fp8_rows: invalid descriptor",
                                         "dense::s8tc_dequant_fp8_rows: unsupported format",
                                         stream);
}

void s8tc_dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales,
                            Stream stream) {
    launch_s8tc_dequant_8bit_rows<true>(w, out_i8, out_scales,
                                        "dense::s8tc_dequant_int8_rows: invalid descriptor",
                                        "dense::s8tc_dequant_int8_rows: unsupported format",
                                        stream);
}

}  // namespace detail
}  // namespace seppia::kernels::dense
