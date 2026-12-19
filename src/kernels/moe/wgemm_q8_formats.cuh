#pragma once

#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {

template <int k_tm, ExpertFormat k_fmt>
struct WgemmQ8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr bool k_has_min =
        (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k);
    static constexpr bool k_sub16 =
        (k_fmt == ExpertFormat::q6_k || k_fmt == ExpertFormat::q3_k);
    static constexpr bool k_blk32 =
        (k_fmt == ExpertFormat::q8_0 || k_fmt == ExpertFormat::iq4_nl ||
         k_fmt == ExpertFormat::mxfp4);
    static constexpr int k_wstride_bytes =
        (k_fmt == ExpertFormat::q8_0)
            ? 144
            : ((k_fmt == ExpertFormat::q5_k || k_fmt == ExpertFormat::q6_k) ? 112 : 80);
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 64);
    static_assert(k_fmt != ExpertFormat::q8_0 || k_tm == 32);
    static_assert(k_smem_bytes <= 49152);
    static_assert(k_smem_bytes >= k_tm * 136 * static_cast<int>(sizeof(uint16_t)));
};

__device__ __forceinline__ uint32_t dec_q3k_word(uint32_t qw, uint32_t hw, int sub, int shift) {
    const uint32_t lo = (qw >> shift) & 0x03030303u;
    const uint32_t hi = ((sub <= 2) ? (hw << (2 - sub)) : (hw >> (sub - 2))) & 0x04040404u;
    return ((lo | hi) + 0x7C7C7C7Cu) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t mxfp4_sel_to_s8x4(uint32_t sel) {
    constexpr uint32_t k_pos_lo = 0x03020100u;
    constexpr uint32_t k_pos_hi = 0x0C080604u;
    constexpr uint32_t k_neg_lo = 0xFDFEFF00u;
    constexpr uint32_t k_neg_hi = 0xF4F8FAFCu;
    const uint32_t sel7 = sel & 0x7777u;
    const uint32_t pos = __byte_perm(k_pos_lo, k_pos_hi, sel7);
    const uint32_t neg = __byte_perm(k_neg_lo, k_neg_hi, sel7);
    const uint32_t smask = __byte_perm(0x0000FF00u, 0u, (sel >> 3) & 0x1111u);
    return (pos & ~smask) | (neg & smask);
}

__device__ __forceinline__ void mxfp4_u32_to_s8x4_pair(uint32_t q32, uint32_t& lo_out,
                                                       uint32_t& hi_out) {
    const uint32_t q4 = q32 >> 4;
    const uint32_t p_lo = (q32 & 0x000F000Fu) | (q4 & 0x00F000F0u);
    const uint32_t p_hi = (q4 & 0x000F000Fu) | ((q32 >> 8) & 0x00F000F0u);
    lo_out = mxfp4_sel_to_s8x4(__byte_perm(p_lo, 0u, 0x4420u));
    hi_out = mxfp4_sel_to_s8x4(__byte_perm(p_hi, 0u, 0x4420u));
}

__device__ __forceinline__ void load_w_mxfp4_half(unsigned char* ws, int tid, const uint8_t* wbase0,
                                                  const uint8_t* wbase1, int row_bytes, int ks) {
    constexpr int k_wstride = 80;
    const int ks_off = ks * 68;
    const int grp = tid >> 4;
    const int col_off = (tid & 15) * 4;
    const std::size_t base_off = static_cast<std::size_t>(grp) * row_bytes + ks_off + col_off;
    const std::size_t step16 = static_cast<std::size_t>(16) * row_bytes;
    const uint8_t* p0 = wbase0 + base_off;
    const uint8_t* p1 = wbase1 + base_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = grp + i * 16;
        cp_async4(ws + r * k_wstride + col_off, p0);
        cp_async4(ws + (64 + r) * k_wstride + col_off, p1);
        p0 += step16;
        p1 += step16;
    }
    if (tid < 128) {
        const uint8_t* tb = (tid < 64) ? wbase0 : wbase1;
        cp_async4(ws + tid * k_wstride + 64,
                  tb + static_cast<std::size_t>(tid & 63) * row_bytes + ks_off + 64);
    }
}

template <ExpertFormat k_fmt, bool k_s8tc = false>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, int w_half_bytes,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    unsigned char* ws = w_smem + slot;
    const int sb = ks >> 1;
    const int half = ks & 1;

    if constexpr (k_s8tc) {
        static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k ||
                      k_fmt == ExpertFormat::q3_k);
        constexpr int k_tile_bytes = static_cast<int>(moe_s8tc_tile_bytes(k_fmt));
        const int strip_bytes = 16 * row_bytes;
        if constexpr (k_fmt == ExpertFormat::q3_k) {
            static_assert(sizeof(MoeS8tcTileQ3_K) == 1760);
            static_assert(8 * (512 + 512 + 224) <= k_tn * k_wstride);
            const int st = tid >> 5;
            const int lane = tid & 31;
            const int off16 = lane * 16;
            const uint8_t* src_strip = wbase0 + (st >= 4 ? w_half_bytes : 0) +
                                       (st & 3) * strip_bytes + sb * k_tile_bytes;
            cp_async16_256b(smem_addr(ws + st * 512 + off16), src_strip + half * 512 + off16);
            cp_async16_256b(smem_addr(ws + 4096 + st * 512 + off16), src_strip + 1024 + off16);
            if (lane < 14) {
                cp_async16(ws + 8192 + st * 224 + off16, src_strip + 1536 + off16);
            }
            return;
        } else {
            const uint8_t* wbase1 = wbase0 + w_half_bytes;
            const int st = tid >> 6;
            const int off16 = (tid & 63) * 16;
            const int ql_src_off = st * strip_bytes + sb * k_tile_bytes + half * 1024 + off16;
            cp_async16_256b(smem_addr(ws + st * 1024 + off16), wbase0 + ql_src_off);
            cp_async16_256b(smem_addr(ws + (4 + st) * 1024 + off16), wbase1 + ql_src_off);
            constexpr int k_hdr_threads = (k_fmt == ExpertFormat::iq4_xs) ? 32 : 64;
            constexpr int k_hdr_shift = (k_fmt == ExpertFormat::iq4_xs) ? 3 : 4;
            constexpr int k_hdr_mask = (k_fmt == ExpertFormat::iq4_xs) ? 7 : 15;
            constexpr int k_hdr_strip_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 128 : 256;
            if (tid < k_hdr_threads) {
                const int hst = tid >> k_hdr_shift;
                const int hoff = (tid & k_hdr_mask) * 16;
                const int src_off = hst * strip_bytes + sb * k_tile_bytes + 2048 + hoff;
                cp_async16(ws + 8192 + hst * k_hdr_strip_bytes + hoff, wbase0 + src_off);
                cp_async16(ws + 8192 + (4 + hst) * k_hdr_strip_bytes + hoff, wbase1 + src_off);
            }
            return;
        }
    }

    const uint8_t* wbase1 = wbase0 + w_half_bytes;

    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int sb_off = sb * 136;
        const int qs_off = sb_off + 8 + half * 64;
        const int r0 = tid >> 3;
        const int c8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32;
            cp_async8(ws + r * k_wstride + 16 + c8, wbase0 + r * row_bytes + qs_off + c8);
            cp_async8(ws + (64 + r) * k_wstride + 16 + c8, wbase1 + r * row_bytes + qs_off + c8);
        }
        if (tid < 64) {
            cp_async8(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async8(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int sb_off = sb * 144;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 16 + c16), p0 + 16 + half * 64 + c16);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 16 + c16), p1 + 16 + half * 64 + c16);
        if (c16 == 0) {
            cp_async16(ws + r * k_wstride, p0);
            cp_async16(ws + (64 + r) * k_wstride, p1);
        }
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int sb_off = sb * 176;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off + c16;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off + c16;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 48 + c16), p0 + 48 + half * 64);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 48 + c16), p1 + 48 + half * 64);
        if (c16 < 48) {
            cp_async16(ws + r * k_wstride + c16, p0);
            cp_async16(ws + (64 + r) * k_wstride + c16, p1);
        }
    } else if constexpr (k_fmt == ExpertFormat::mxfp4) {
        load_w_mxfp4_half(ws, tid, wbase0, wbase1, row_bytes, ks);
    } else if constexpr (k_fmt == ExpertFormat::iq4_nl) {
        const int r = tid >> 2;
        const int b = tid & 3;
        const int blk_off = (ks * 4 + b) * static_cast<int>(sizeof(BlockIQ4_NL));
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + blk_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            *reinterpret_cast<uint16_t*>(dst + b * 2) =
                ld16_b2(reinterpret_cast<const uint16_t*>(bp));
            auto* qd = reinterpret_cast<uint32_t*>(dst + 16 + b * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) qd[j] = load_u32_b2_perm(bp + 2 + j * 4);
        }
    } else if constexpr (k_fmt == ExpertFormat::q8_0) {
        const int r = tid >> 2;
        const int b = tid & 3;
        const int blk_off = (ks * 4 + b) * static_cast<int>(sizeof(BlockQ8_0));
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + blk_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            *reinterpret_cast<uint16_t*>(dst + b * 2) =
                ld16_b2(reinterpret_cast<const uint16_t*>(bp));
            auto* qd = reinterpret_cast<uint32_t*>(dst + 16 + b * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) qd[j] = load_u32_b2_perm(bp + 2 + j * 4);
        }
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sb_off = sb * static_cast<int>(sizeof(BlockQ3_K));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + sb_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* hm_dst = reinterpret_cast<uint32_t*>(dst + 16);
            auto* qs_dst = reinterpret_cast<uint32_t*>(dst + 48);
            hm_dst[c * 2 + 0] = load_u32_b2_perm(bp + c * 8);
            hm_dst[c * 2 + 1] = load_u32_b2_perm(bp + c * 8 + 4);
            qs_dst[c * 2 + 0] = load_u32_b2_perm(bp + 32 + half * 32 + c * 8);
            qs_dst[c * 2 + 1] = load_u32_b2_perm(bp + 32 + half * 32 + c * 8 + 4);
            if (c < 3) {
                reinterpret_cast<uint32_t*>(dst)[c] = load_u32_b2_perm(bp + 96 + c * 4);
            } else {
                *reinterpret_cast<uint16_t*>(dst + 12) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp + 108));
            }
        }
    } else {
        static_assert(k_fmt == ExpertFormat::q6_k);
        const int r = tid >> 2;
        const int c = tid & 3;
        const int sb_off = sb * static_cast<int>(sizeof(BlockQ6_K));
#pragma unroll 1
        for (int hn = 0; hn < 2; ++hn) {
            const uint8_t* bp = (hn ? wbase1 : wbase0) + r * row_bytes + sb_off;
            unsigned char* dst = ws + (hn * 64 + r) * k_wstride;
            auto* ql_dst = reinterpret_cast<uint32_t*>(dst + 48);
            auto* qh_dst = reinterpret_cast<uint32_t*>(dst + 16);
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                ql_dst[c * 4 + j] = load_u32_b2_perm(bp + half * 64 + (c * 4 + j) * 4);
            }
            qh_dst[c * 2 + 0] = load_u32_b2_perm(bp + 128 + half * 32 + c * 8);
            qh_dst[c * 2 + 1] = load_u32_b2_perm(bp + 128 + half * 32 + c * 8 + 4);
            if (c < 2) {
                reinterpret_cast<uint32_t*>(dst)[c] =
                    load_u32_b2_perm(bp + 192 + half * 8 + c * 4);
            } else if (c == 2) {
                *reinterpret_cast<uint16_t*>(dst + 8) =
                    ld16_b2(reinterpret_cast<const uint16_t*>(bp + 208));
            }
        }
    }
}

template <ExpertFormat k_fmt, bool k_s8tc = false>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* ws, int col, int ib,
                                                int kk_g, float& s_a, float& s_b) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    if constexpr (k_s8tc && k_fmt == ExpertFormat::q3_k) {
        const int strip = col >> 4;
        const int r = col & 15;
        const unsigned char* hstrip = ws + 8192 + strip * 224;
        const auto* sc = reinterpret_cast<const uint32_t*>(hstrip + r * 12);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(hstrip + 192 + r * 2));
        decode_q3k_subblock_scales(sc[0], sc[1], sc[2], d, ib, s_a, s_b);
        return;
    }
    const unsigned char* row_blk = nullptr;
    if constexpr (k_s8tc) {
        constexpr int k_hdr_row_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 8 : 16;
        row_blk = ws + 8192 + col * k_hdr_row_bytes;
    } else {
        row_blk = ws + col * k_wstride;
    }

    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        s_a = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
              static_cast<float>(ls - 32);
        s_b = 0.0f;
    } else if constexpr (k_fmt == ExpertFormat::q4_k || k_fmt == ExpertFormat::q5_k) {
        const uint4 hdr = *reinterpret_cast<const uint4*>(row_blk);
        const int kk = ib & 3;
        const uint32_t sc =
            ib < 4 ? ((hdr.y >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk)) & 0x0Fu) | ((hdr.y >> (8 * kk + 2)) & 0x30u));
        const uint32_t mv =
            ib < 4 ? ((hdr.z >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk + 4)) & 0x0Fu) | ((hdr.z >> (8 * kk + 2)) & 0x30u));
        s_a = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
              static_cast<float>(sc);
        s_b = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) *
              static_cast<float>(mv);
    } else if constexpr (k_fmt == ExpertFormat::mxfp4) {
        s_a = quant_e8m0_to_f32_half(row_blk[kk_g * 17]);
        s_b = 0.0f;
    } else if constexpr (k_fmt == ExpertFormat::iq4_nl || k_fmt == ExpertFormat::q8_0) {
        s_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + kk_g * 2));
        s_b = 0.0f;
    } else if constexpr (k_fmt == ExpertFormat::q3_k) {
        const auto* sc = reinterpret_cast<const uint32_t*>(row_blk);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + 12));
        decode_q3k_subblock_scales(sc[0], sc[1], sc[2], d, ib, s_a, s_b);
    } else {
        static_assert(k_fmt == ExpertFormat::q6_k);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(row_blk + 8));
        const int sc0 = static_cast<int>(static_cast<int8_t>(row_blk[kk_g * 2]));
        const int sc1 = static_cast<int>(static_cast<int8_t>(row_blk[kk_g * 2 + 1]));
        s_a = d * static_cast<float>(sc0);
        s_b = d * static_cast<float>(sc1);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_s8tc = false>
__device__ __forceinline__ void decode_w_half_q8(const unsigned char* ws, int warp, int lane,
                                                 int g, int c, int kk, int ib, uint32_t (&b0)[2],
                                                 uint32_t (&b1)[2]) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    if constexpr (k_s8tc) {
        if constexpr (k_fmt == ExpertFormat::q3_k) {
            const auto* qs_u32 = reinterpret_cast<const uint32_t*>(ws);
            const auto* hm_u32 = reinterpret_cast<const uint32_t*>(ws + 4096);
            const int shift = 2 * kk;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const int h = warp & 1;
                const int idx0 = (strip0 * 32 + lane) * 4 + h;
                b0[0] = dec_q3k_word(qs_u32[idx0], hm_u32[idx0], ib, shift);
                b1[0] = dec_q3k_word(qs_u32[idx0 + 2], hm_u32[idx0 + 2], ib, shift);
                const int idx1 = ((4 + strip0) * 32 + lane) * 4 + h;
                b0[1] = dec_q3k_word(qs_u32[idx1], hm_u32[idx1], ib, shift);
                b1[1] = dec_q3k_word(qs_u32[idx1 + 2], hm_u32[idx1 + 2], ib, shift);
            } else {
                const int idx = (warp * 32 + lane) * 4;
                b0[0] = dec_q3k_word(qs_u32[idx], hm_u32[idx], ib, shift);
                b1[0] = dec_q3k_word(qs_u32[idx + 2], hm_u32[idx + 2], ib, shift);
                asm volatile("" : "+r"(b0[0]), "+r"(b1[0]));
                b0[1] = dec_q3k_word(qs_u32[idx + 1], hm_u32[idx + 1], ib, shift);
                b1[1] = dec_q3k_word(qs_u32[idx + 3], hm_u32[idx + 3], ib, shift);
            }
            return;
        } else {
            const auto* ql_base = reinterpret_cast<const uint4*>(ws);
            const int qg = kk >> 1;
            const bool q_odd = (kk & 1) != 0;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const bool hi_half = (warp & 1) != 0;
                const uint4 p0 = ql_base[(strip0 * 2 + qg) * 32 + lane];
                const uint4 p1 = ql_base[((4 + strip0) * 2 + qg) * 32 + lane];
                w0 = q_odd ? (hi_half ? p0.w : p0.z) : (hi_half ? p0.y : p0.x);
                w1 = q_odd ? (hi_half ? p1.w : p1.z) : (hi_half ? p1.y : p1.x);
            } else {
                const uint4 p = ql_base[(warp * 2 + qg) * 32 + lane];
                w0 = q_odd ? p.z : p.x;
                w1 = q_odd ? p.w : p.y;
            }
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                b0[0] = iq4_lo_to_s8x4(w0);
                b1[0] = iq4_hi_to_s8x4(w0);
                b0[1] = iq4_lo_to_s8x4(w1);
                b1[1] = iq4_hi_to_s8x4(w1);
            } else {
                b0[0] = w0 & 0x0F0F0F0Fu;
                b1[0] = (w0 >> 4) & 0x0F0F0F0Fu;
                b0[1] = w1 & 0x0F0F0F0Fu;
                b1[1] = (w1 >> 4) & 0x0F0F0F0Fu;
            }
            return;
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                    : (warp * 16 + nt * 8);
            const unsigned char* rb = ws + (base_n + g) * k_wstride;
            if constexpr (k_fmt == ExpertFormat::mxfp4) {
                const int off = kk * 17 + 1 + c * 4;
                const int w_idx = off >> 2;
                const unsigned rem = static_cast<unsigned>((kk + 1) & 3);
                const auto* rw = reinterpret_cast<const uint32_t*>(rb);
                const uint32_t w0 = rw[w_idx];
                const uint32_t q32 =
                    (rem == 0u) ? w0 : __funnelshift_r(w0, rw[w_idx + 1], rem * 8u);
                mxfp4_u32_to_s8x4_pair(q32, b0[nt], b1[nt]);
                asm volatile("" : "+r"(b0[nt]), "+r"(b1[nt]));
            } else if constexpr (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::iq4_nl) {
                const uint32_t q32 = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                b0[nt] = iq4_lo_to_s8x4(q32);
                b1[nt] = iq4_hi_to_s8x4(q32);
            } else if constexpr (k_fmt == ExpertFormat::q8_0) {
                b0[nt] = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 32 + c * 4);
                b1[nt] = *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 32 + 16 + c * 4);
            } else if constexpr (k_fmt == ExpertFormat::q4_k) {
                const unsigned char* ql = rb + 16 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                if (kk & 1) {
                    b0[nt] = (u0 >> 4) & 0x0F0F0F0Fu;
                    b1[nt] = (u1 >> 4) & 0x0F0F0F0Fu;
                } else {
                    b0[nt] = u0 & 0x0F0F0F0Fu;
                    b1[nt] = u1 & 0x0F0F0F0Fu;
                }
            } else if constexpr (k_fmt == ExpertFormat::q5_k) {
                const unsigned char* ql = rb + 48 + (kk >> 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                const uint32_t lo0 = (kk & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                b0[nt] = lo0 | q5k_hi_bit(h0, ib);
                b1[nt] = lo1 | q5k_hi_bit(h1, ib);
            } else if constexpr (k_fmt == ExpertFormat::q3_k) {
                const int shift = 2 * kk;
                const uint32_t q0 = *reinterpret_cast<const uint32_t*>(rb + 48 + c * 4);
                const uint32_t q1 = *reinterpret_cast<const uint32_t*>(rb + 64 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                b0[nt] = dec_q3k_word(q0, h0, ib, shift);
                b1[nt] = dec_q3k_word(q1, h1, ib, shift);
            } else {
                static_assert(k_fmt == ExpertFormat::q6_k);
                const unsigned char* ql = rb + 48 + (kk & 1) * 32;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                const uint32_t lo0 = (kk >= 2) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                const uint32_t lo1 = (kk >= 2) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                b0[nt] = q6_sub32_u32(lo0 | q6k_hi2_bits(h0, kk));
                b1[nt] = q6_sub32_u32(lo1 | q6k_hi2_bits(h1, kk));
                asm volatile("" : "+r"(b0[nt]), "+r"(b1[nt]));
            }
        }
    }
}

}  // namespace seppia::kernels::moe::detail
