#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/decode_formats.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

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


template <ExpertFormat k_fmt>
struct DecodedHalfRow {
    int32_t w[8];
    float d;
    float mn;
};

template <ExpertFormat k_fmt>
__device__ __forceinline__ DecodedHalfRow<k_fmt> decode_sb_lane(const uint32_t* sw, int sb, int l8) {
    DecodedHalfRow<k_fmt> dec{};
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint32_t* blk = sw + sb * 34;
        const uint32_t hx = blk[0];
        const uint32_t hy = blk[1];
        const float d = quant_f16_to_f32(static_cast<uint16_t>(hx & 0xFFFFu));
        const uint32_t sh = hx >> 16;
        const int ls =
            static_cast<int>(((hy >> (4 * l8)) & 0x0Fu) | (((sh >> (2 * l8)) & 3u) << 4));
        dec.d = d * static_cast<float>(ls - 32);
        const uint2 q01 = *reinterpret_cast<const uint2*>(blk + 2 + 4 * l8);
        const uint2 q23 = *reinterpret_cast<const uint2*>(blk + 2 + 4 * l8 + 2);
        dec.w[0] = iq4nl_decode4_nibbles(q01.x & 0x0F0F0F0Fu);
        dec.w[1] = iq4nl_decode4_nibbles(q01.y & 0x0F0F0F0Fu);
        dec.w[2] = iq4nl_decode4_nibbles(q23.x & 0x0F0F0F0Fu);
        dec.w[3] = iq4nl_decode4_nibbles(q23.y & 0x0F0F0F0Fu);
        dec.w[4] = iq4nl_decode4_nibbles((q01.x >> 4) & 0x0F0F0F0Fu);
        dec.w[5] = iq4nl_decode4_nibbles((q01.y >> 4) & 0x0F0F0F0Fu);
        dec.w[6] = iq4nl_decode4_nibbles((q23.x >> 4) & 0x0F0F0F0Fu);
        dec.w[7] = iq4nl_decode4_nibbles((q23.y >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (k_fmt == ExpertFormat::q4_k ||
                         k_fmt == ExpertFormat::q5_k) {
        constexpr int k_blk_words = (k_fmt == ExpertFormat::q5_k) ? 44 : 36;
        constexpr int k_qs_off = (k_fmt == ExpertFormat::q5_k) ? 12 : 4;
        const uint32_t* blk = sw + sb * k_blk_words;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        const int s = l8 >> 1;
        const int p = l8 & 1;
        uint32_t sc = 0u;
        uint32_t mn = 0u;
        if (s < 2) {
            const int sh = 16 * s + 8 * p;
            sc = (hdr.y >> sh) & 63u;
            mn = (hdr.z >> sh) & 63u;
        } else {
            const int sh = 16 * (s - 2) + 8 * p;
            sc = ((hdr.w >> sh) & 0x0Fu) | (((hdr.y >> (sh + 6)) & 3u) << 4);
            mn = ((hdr.w >> (sh + 4)) & 0x0Fu) | (((hdr.z >> (sh + 6)) & 3u) << 4);
        }
        dec.d = dm.x * static_cast<float>(sc);
        dec.mn = dm.y * static_cast<float>(mn);
        const uint4 qa = *reinterpret_cast<const uint4*>(blk + k_qs_off + 8 * s);
        const uint4 qb = *reinterpret_cast<const uint4*>(blk + k_qs_off + 8 * s + 4);
        const int shn = 4 * p;
        uint32_t w0 = (qa.x >> shn) & 0x0F0F0F0Fu;
        uint32_t w1 = (qa.y >> shn) & 0x0F0F0F0Fu;
        uint32_t w2 = (qa.z >> shn) & 0x0F0F0F0Fu;
        uint32_t w3 = (qa.w >> shn) & 0x0F0F0F0Fu;
        uint32_t w4 = (qb.x >> shn) & 0x0F0F0F0Fu;
        uint32_t w5 = (qb.y >> shn) & 0x0F0F0F0Fu;
        uint32_t w6 = (qb.z >> shn) & 0x0F0F0F0Fu;
        uint32_t w7 = (qb.w >> shn) & 0x0F0F0F0Fu;
        if constexpr (k_fmt == ExpertFormat::q5_k) {
            const uint4 qh_a = *reinterpret_cast<const uint4*>(blk + 4);
            const uint4 qh_b = *reinterpret_cast<const uint4*>(blk + 8);
            w0 |= q5k_hi_bit(qh_a.x, l8);
            w1 |= q5k_hi_bit(qh_a.y, l8);
            w2 |= q5k_hi_bit(qh_a.z, l8);
            w3 |= q5k_hi_bit(qh_a.w, l8);
            w4 |= q5k_hi_bit(qh_b.x, l8);
            w5 |= q5k_hi_bit(qh_b.y, l8);
            w6 |= q5k_hi_bit(qh_b.z, l8);
            w7 |= q5k_hi_bit(qh_b.w, l8);
        }
        dec.w[0] = static_cast<int32_t>(w0);
        dec.w[1] = static_cast<int32_t>(w1);
        dec.w[2] = static_cast<int32_t>(w2);
        dec.w[3] = static_cast<int32_t>(w3);
        dec.w[4] = static_cast<int32_t>(w4);
        dec.w[5] = static_cast<int32_t>(w5);
        dec.w[6] = static_cast<int32_t>(w6);
        dec.w[7] = static_cast<int32_t>(w7);
    } else {
        const auto* blk_bytes = reinterpret_cast<const uint8_t*>(sw) + sb * sizeof(BlockQ6_K);
        const bool odd = (sb & 1) != 0;
        const auto* b32 = reinterpret_cast<const uint32_t*>(odd ? (blk_bytes - 2) : blk_bytes);
        auto read_u32 = [&](int word_idx) -> uint32_t {
            if (!odd) return b32[word_idx];
            return prmt(b32[word_idx], b32[word_idx + 1], 0x5432u);
        };
        const int half = l8 >> 2;
        const int q_idx = l8 & 3;
        const int ql_base = half * 16 + ((q_idx & 1) ? 8 : 0);
        const int qh_base = 32 + half * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t ql = read_u32(ql_base + j);
            const uint32_t qh = read_u32(qh_base + j);
            const uint32_t lo = (q_idx >= 2) ? ((ql >> 4) & 0x0F0F0F0Fu) : (ql & 0x0F0F0F0Fu);
            dec.w[j] = static_cast<int32_t>(q6_sub32_u32(lo | q6k_hi2_bits(qh, q_idx)));
        }
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(blk_bytes + 208));
        dec.d = d * static_cast<float>(static_cast<int8_t>(blk_bytes[192 + 2 * l8]));
        dec.mn = d * static_cast<float>(static_cast<int8_t>(blk_bytes[192 + 2 * l8 + 1]));
    }
    return dec;
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ float dot_half_lane(const DecodedHalfRow<k_fmt>& dec, int4 xlo,
                                               int4 xhi, float xd, int16_t xsum) {
    if constexpr (k_fmt == ExpertFormat::q6_k) {
        (void)xsum;
        int dp0 = __dp4a(dec.w[0], xlo.x, 0);
        dp0 = __dp4a(dec.w[1], xlo.y, dp0);
        dp0 = __dp4a(dec.w[2], xlo.z, dp0);
        dp0 = __dp4a(dec.w[3], xlo.w, dp0);
        int dp1 = __dp4a(dec.w[4], xhi.x, 0);
        dp1 = __dp4a(dec.w[5], xhi.y, dp1);
        dp1 = __dp4a(dec.w[6], xhi.z, dp1);
        dp1 = __dp4a(dec.w[7], xhi.w, dp1);
        return xd * fmaf(dec.d, static_cast<float>(dp0), dec.mn * static_cast<float>(dp1));
    } else {
        int dp = __dp4a(dec.w[0], xlo.x, 0);
        dp = __dp4a(dec.w[1], xlo.y, dp);
        dp = __dp4a(dec.w[2], xlo.z, dp);
        dp = __dp4a(dec.w[3], xlo.w, dp);
        dp = __dp4a(dec.w[4], xhi.x, dp);
        dp = __dp4a(dec.w[5], xhi.y, dp);
        dp = __dp4a(dec.w[6], xhi.z, dp);
        dp = __dp4a(dec.w[7], xhi.w, dp);
        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            (void)xsum;
            return (dec.d * xd) * static_cast<float>(dp);
        } else {
            return xd * fmaf(dec.d, static_cast<float>(dp), -dec.mn * static_cast<float>(xsum));
        }
    }
}

template <ExpertFormat k_fmt>
inline constexpr int k_up_cpasync_warps =
    (k_fmt == ExpertFormat::q5_k || k_fmt == ExpertFormat::q6_k) ? 16 : 20;

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__(k_up_cpasync_warps<k_fmt> * 32, 2)
moe_up_q8_multi_cpasync_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                               const uint8_t* __restrict__ w, int m, uint16_t* __restrict__ out) {
    static_assert(kH == 2048);
    constexpr int k_warps = k_up_cpasync_warps<k_fmt>;
    constexpr int k_blocks = kH / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kH);
    constexpr int k_sw_words = static_cast<int>(k_rb / 4);
    constexpr int k_full_passes = static_cast<int>(k_rb / 512);
    constexpr int k_tail = static_cast<int>((k_rb % 512) / 16);

    __shared__ int4 q_qs[k_max_m][132];
    __shared__ float q_d[k_max_m][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_m, k_blocks> q_sum;
    alignas(16) __shared__ uint32_t s_w[k_warps][k_sw_words];
    __shared__ float s_gate[k_warps][k_max_m];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ int nuniq;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sb_a = lane >> 3;
    const int sb_b = 4 + sb_a;
    const int l8 = lane & 7;

    pdl_wait();
    if (warp == 0) {
        auto* first_lo_slot = reinterpret_cast<uint8_t*>(s_w[0]);
        auto* hi_for_lo = reinterpret_cast<uint32_t*>(s_w[1]);
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
    }
    __syncthreads();

    const int total_tasks = nuniq * kI;
    const int ncta = static_cast<int>(gridDim.x);
    const int cid = static_cast<int>(blockIdx.x);
    const int stride = ncta * k_warps;

    auto task_for_round = [&](int base) -> int {
        const int rem = total_tasks - base;
        if (rem >= stride) return base + cid * k_warps + warp;
        const int per_cta = rem / ncta;
        const int extra = rem - per_cta * ncta;
        const int cta_cnt = per_cta + (cid < extra ? 1 : 0);
        if (warp >= cta_cnt) return total_tasks;
        return base + cid * per_cta + (cid < extra ? cid : extra) + warp;
    };

    auto cp_async_row = [&](std::size_t row_idx) {
        // Compute policy on demand so it is not held live across the 48-reg dot loops on sm_120.
        const uint64_t pol = l2::policy<E>();
        const uint8_t* src_ptr = w + row_idx * k_rb;
        uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(s_w[warp]);
#pragma unroll
        for (int pass = 0; pass < k_full_passes; ++pass) {
            const int off = pass * 512 + lane * 16;
            l2::cp_async16<E>(dst_ptr + off, src_ptr + off, pol);
        }
        if constexpr (k_tail > 0) {
            if (lane < k_tail) {
                const int off = k_full_passes * 512 + lane * 16;
                l2::cp_async16<E>(dst_ptr + off, src_ptr + off, pol);
            }
        }
        cp_async_commit();
    };
    auto gate_row = [&](int task) -> std::size_t {
        const int u = task / kI;
        const int col = task - u * kI;
        const std::size_t ebase = static_cast<std::size_t>(uexp[u]) * (2 * kI);
        return k_split ? (ebase + col) : (ebase + 2 * col);
    };

    int task = task_for_round(0);
    if (task < total_tasks) {
        cp_async_row(gate_row(task));
    }

    {
        const int grp = tid >> 2;
        const int t = tid & 3;
        const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
        const int total = m * k_blocks;
        for (int bi = grp; bi < total; bi += k_warps * 8) {
            const int mi = bi / k_blocks;
            const int b = bi - mi * k_blocks;
            const uint4 v =
                pdl_load_gpu_relaxed_u4(x + static_cast<std::size_t>(mi) * kH + b * 32 + t * 8);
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
            const int32_t peer0 = __shfl_xor_sync(gmask, q0, 1);
            const int32_t peer1 = __shfl_xor_sync(gmask, q1, 1);
            if ((t & 1) == 0) {
                q_qs[mi][(t >> 1) * 68 + b] = make_int4(q0, q1, peer0, peer1);
            }
            if constexpr (k_need_sum) {
                int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
                sq += __shfl_xor_sync(gmask, sq, 2);
                sq += __shfl_xor_sync(gmask, sq, 1);
                if (t == 0) q_sum.v[mi][b] = static_cast<int16_t>(sq);
            }
            if (t == 0) q_d[mi][b] = d;
        }
    }
    __syncthreads();

    auto warp_sum = [](float v) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        return v;
    };

    for (int base = 0; task < total_tasks; base += stride) {
        const int u = task / kI;
        const int col = task - u * kI;
        const std::size_t ebase = static_cast<std::size_t>(uexp[u]) * (2 * kI);
        const std::size_t ur = k_split ? (ebase + kI + col) : (ebase + 2 * col + 1);
        const uint64_t mask = umask[u];

        cp_async_wait<0>();
        __syncwarp();
        const DecodedHalfRow<k_fmt> ga = decode_sb_lane<k_fmt>(s_w[warp], sb_a, l8);
        const DecodedHalfRow<k_fmt> gb = decode_sb_lane<k_fmt>(s_w[warp], sb_b, l8);
        __syncwarp();
        cp_async_row(ur);

        uint64_t m_rem = mask;
        while (m_rem != 0ull) {
            const int mi = (__ffsll(static_cast<long long>(m_rem)) - 1) >> 3;
            m_rem &= ~(0xFFull << (8 * mi));
            float acc = dot_half_lane<k_fmt>(ga, q_qs[mi][lane], q_qs[mi][68 + lane],
                                             q_d[mi][lane], q_sum.v[k_need_sum ? mi : 0][lane]);
            acc += dot_half_lane<k_fmt>(gb, q_qs[mi][32 + lane], q_qs[mi][100 + lane],
                                        q_d[mi][32 + lane],
                                        q_sum.v[k_need_sum ? mi : 0][32 + lane]);
            const float dg = warp_sum(acc);
            if (lane == 0) s_gate[warp][mi] = dg;
        }

        cp_async_wait<0>();
        __syncwarp();
        const DecodedHalfRow<k_fmt> ua = decode_sb_lane<k_fmt>(s_w[warp], sb_a, l8);
        const DecodedHalfRow<k_fmt> ub = decode_sb_lane<k_fmt>(s_w[warp], sb_b, l8);
        __syncwarp();
        const int next_base = base + stride;
        const int next_task = (next_base < total_tasks) ? task_for_round(next_base) : total_tasks;
        if (next_task < total_tasks) {
            cp_async_row(gate_row(next_task));
        }

        m_rem = mask;
        while (m_rem != 0ull) {
            const int mi = (__ffsll(static_cast<long long>(m_rem)) - 1) >> 3;
            m_rem &= ~(0xFFull << (8 * mi));
            float acc = dot_half_lane<k_fmt>(ua, q_qs[mi][lane], q_qs[mi][68 + lane],
                                             q_d[mi][lane], q_sum.v[k_need_sum ? mi : 0][lane]);
            acc += dot_half_lane<k_fmt>(ub, q_qs[mi][32 + lane], q_qs[mi][100 + lane],
                                        q_d[mi][32 + lane],
                                        q_sum.v[k_need_sum ? mi : 0][32 + lane]);
            const float du = warp_sum(acc);
            if (lane == 0) {
                const uint16_t bits =
                    f32_to_bf16_bits(swiglu_act<k_softcap>(s_gate[warp][mi], du));
                uint32_t km = static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu);
                while (km != 0u) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1u;
                    out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = bits;
                }
            }
        }
        task = next_task;
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
void launch_up_q8_multi_cpasync(const uint16_t* x_bf16, const int32_t* idx, const uint8_t* w,
                                int m, const LaunchPolicy& policy, bool enable_pdl, uint16_t* out_bf16,
                                cudaStream_t stream) {
    constexpr auto k_fn =
        moe_up_q8_multi_cpasync_kernel<kH, kI, kExperts, k_fmt, k_split, k_softcap, E>;
    set_smem_carveout_once(k_fn, 100);
    constexpr int k_warps = k_up_cpasync_warps<k_fmt>;
    const int sms = policy.sms > 0 ? policy.sms : 128;
    const int max_tasks = m * k_topk * kI;
    const int grid_x = std::min(sms * 2, (max_tasks + k_warps - 1) / k_warps);
    CUDA_CHECK(pdl_launch(k_fn, dim3(grid_x), dim3(k_warps * 32), 0, stream, enable_pdl, x_bf16,
                          idx, w, m, out_bf16));
}

}  // namespace

void up_kquant(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
               uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool softcap,
               bool evict_first, bool enable_pdl, cudaStream_t stream) {
    constexpr int k_h = 2048;
    constexpr int k_i = 512;
    constexpr int k_experts = 256;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    auto dispatch_fmt = [&](auto fn) {
        switch (expert.w13_format) {
            case ExpertFormat::iq4_xs:
                fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{});
                return;
            case ExpertFormat::q4_k:
                fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
                return;
            case ExpertFormat::q5_k:
                fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{});
                return;
            case ExpertFormat::q6_k:
                fn(std::integral_constant<ExpertFormat, ExpertFormat::q6_k>{});
                return;
            default:
                SEPPIA_UNREACHABLE();
        }
    };
    dispatch_fmt([&](auto fmt_tag) {
        for_bools(
            [&](auto split_c, auto soft_c, auto evict_c) {
                constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
                constexpr l2::Evict k_e =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                if (m == 1) {
                    const int grid_x = pick_persistent_grid(
                        k_topk * k_i, 8, policy.sms, k_f == ExpertFormat::q6_k ? 2 : 3);
                    CUDA_CHECK(pdl_launch(moe_up_q8_m1_fast_kernel<k_h, k_i, k_f, k_sp, k_sc, k_e>,
                                          dim3(grid_x), dim3(256), 0, stream, enable_pdl, x_bf16,
                                          idx, w, out_bf16));
                } else {
                    launch_up_q8_multi_cpasync<k_h, k_i, k_experts, k_f, k_sp, k_sc, k_e>(
                        x_bf16, idx, w, m, policy, enable_pdl, out_bf16, stream);
                }
            },
            split, softcap, evict_first);
    });
}

}  // namespace seppia::kernels::moe::detail
