#pragma once

#include "kernels/moe/decode_formats.cuh"

namespace seppia::kernels::moe::detail {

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


struct alignas(16) Q8Block {
    int32_t qs[8];
    float d;
    int32_t sum;
    int32_t pad[2];
};
static_assert(sizeof(Q8Block) == 48 && alignof(Q8Block) == 16);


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
        const uint4 x0 = pdl_load_gpu_relaxed_u4(qb0->qs + h * 4);
        const uint4 x1 = pdl_load_gpu_relaxed_u4(qb1->qs + h * 4);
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
        const float xd0 = pdl_load_gpu_relaxed_f32(&qb0->d);
        const float xd1 = pdl_load_gpu_relaxed_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(pdl_load_gpu_relaxed_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(pdl_load_gpu_relaxed_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int b0 = sb * 8 + (l8 >> 1);
        const int b1 = b0 + 4;
        const int h = (l8 & 1) * 2;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0a = pdl_load_gpu_relaxed_u4(qb0->qs + 0);
        const uint4 x0b = pdl_load_gpu_relaxed_u4(qb0->qs + 4);
        const uint4 x1a = pdl_load_gpu_relaxed_u4(qb1->qs + 0);
        const uint4 x1b = pdl_load_gpu_relaxed_u4(qb1->qs + 4);
        int s0 = __dp4a(dec.w0[0], static_cast<int32_t>(h == 0 ? x0a.x : x0a.z), 0);
        s0 = __dp4a(dec.w0[1], static_cast<int32_t>(h == 0 ? x0a.y : x0a.w), s0);
        s0 = __dp4a(dec.w0[2], static_cast<int32_t>(h == 0 ? x0b.x : x0b.z), s0);
        s0 = __dp4a(dec.w0[3], static_cast<int32_t>(h == 0 ? x0b.y : x0b.w), s0);
        int s1 = __dp4a(dec.w1[0], static_cast<int32_t>(h == 0 ? x1a.x : x1a.z), 0);
        s1 = __dp4a(dec.w1[1], static_cast<int32_t>(h == 0 ? x1a.y : x1a.w), s1);
        s1 = __dp4a(dec.w1[2], static_cast<int32_t>(h == 0 ? x1b.x : x1b.z), s1);
        s1 = __dp4a(dec.w1[3], static_cast<int32_t>(h == 0 ? x1b.y : x1b.w), s1);
        return fmaf(dec.dl0 * pdl_load_gpu_relaxed_f32(&qb0->d), static_cast<float>(s0),
                    (dec.dl1 * pdl_load_gpu_relaxed_f32(&qb1->d)) * static_cast<float>(s1));
    } else if constexpr (k_fmt == ExpertFormat::q5_k) {
        const int g = l8 >> 1;
        const int h = l8 & 1;
        const int b0 = sb * 8 + 2 * g;
        const int b1 = b0 + 1;
        const Q8Block* qb0 = qrow + b0;
        const Q8Block* qb1 = qrow + b1;
        const uint4 x0 = pdl_load_gpu_relaxed_u4(qb0->qs + h * 4);
        const uint4 x1 = pdl_load_gpu_relaxed_u4(qb1->qs + h * 4);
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
        const float xd0 = pdl_load_gpu_relaxed_f32(&qb0->d);
        const float xd1 = pdl_load_gpu_relaxed_f32(&qb1->d);
        const float t0 = xd0 * (h == 0 ? fmaf(dec.d0, static_cast<float>(s0),
                                              -dec.mn0 * static_cast<float>(pdl_load_gpu_relaxed_i32(&qb0->sum)))
                                       : (dec.d0 * static_cast<float>(s0)));
        const float t1 = xd1 * (h == 0 ? fmaf(dec.d1, static_cast<float>(s1),
                                              -dec.mn1 * static_cast<float>(pdl_load_gpu_relaxed_i32(&qb1->sum)))
                                       : (dec.d1 * static_cast<float>(s1)));
        return t0 + t1;
    } else {
        float acc = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const Q8Block* qb = qrow + sb * 8 + sub;
            const uint32_t scp = (sub < 4) ? dec.sc0 : dec.sc1;
            const int sc_i = static_cast<int>(static_cast<int8_t>((scp >> (8 * (sub & 3))) & 0xFFu));
            const int dp = __dp4a(dec.w[sub], pdl_load_gpu_relaxed_i32(qb->qs + l8), 0);
            acc = fmaf(dec.d * pdl_load_gpu_relaxed_f32(&qb->d), static_cast<float>(sc_i * dp), acc);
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
        const uint4 x0a = pdl_load_gpu_relaxed_u4(act_row + col0);
        const uint4 x1a = pdl_load_gpu_relaxed_u4(act_row + col1);
        accum_pair(qv[0], x0a.x, x0a.y, x1a.x, x1a.y);
        accum_pair(qv[1], x0a.z, x0a.w, x1a.z, x1a.w);
    }
    {
        const uint4 x0b = pdl_load_gpu_relaxed_u4(act_row + col0 + 8);
        const uint4 x1b = pdl_load_gpu_relaxed_u4(act_row + col1 + 8);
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
            const uint2 x = pdl_load_gpu_relaxed_u2(act_row + sb * 256 + sub * 32 + l8 * 4);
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


}  // namespace seppia::kernels::moe::detail
