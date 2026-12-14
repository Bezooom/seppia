#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool k_split,
          bool k_loop, bool k_softcap>
__global__ void __launch_bounds__((kH / 128) * 32, 1)
moe_up_generic_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int chunk = 4 * warp + t;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int, int e, uint64_t mask) {
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);

        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, chunk, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, chunk, a1);

        uint32_t xv[16];
        load_x_chunk_or_zero(on ? x + static_cast<std::size_t>(g) * k_k : nullptr, chunk, xv);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out, delta_gu);
        if constexpr (k_loop) __syncthreads();
    });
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

void validate_up_args(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                      const uint16_t* out_bf16, const Shape& shape) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::up: m must be in 1..8");
    SEPPIA_CHECK(shape.hidden > 0 && shape.inter > 0 && shape.experts > 0 && shape.top_k > 0,
                 "moe::up: invalid MoE shape");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && expert.w13 != nullptr &&
                     out_bf16 != nullptr,
                 "moe::up: null argument");
    const ExpertFormat fmt = expert.w13_format;
    SEPPIA_CHECK(fmt != ExpertFormat::exl3, "moe::up: exl3 requires exl3_up_down_slots");
    if (fmt == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w13_scale != nullptr && expert.w13_factor != nullptr,
                     "moe::up: nvfp4 requires w13_scale and w13_factor");
    } else if (fmt == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: mxfp8 requires w13_scale");
    } else if (fmt == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: fp8_block requires w13_scale");
        SEPPIA_CHECK((shape.hidden % 128) == 0 && (shape.inter % 128) == 0,
                     "moe::up: fp8_block requires hidden and inter divisible by 128");
        SEPPIA_CHECK(expert.gate_up == GateUpLayout::split,
                     "moe::up: fp8_block requires GateUpLayout::split");
    }
    SEPPIA_CHECK((shape.hidden % 32) == 0 && (shape.hidden % expert_block_qk(fmt)) == 0,
                 "moe::up: hidden dim must be divisible by 32 and expert block size");
}

template <int kH, int kI, int kExperts, bool k_softcap>
void up_impl(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const float2* delta_gu) {
    using D = MoeDims<kH, kI, kExperts>;
    const ExpertFormat fmt = expert.w13_format;

    const bool split = expert.gate_up == GateUpLayout::split;
    const bool enable_pdl = policy.pdl;
    const bool evict_first = policy.l2_evict_first;
    const int gy = policy.has_clusters ? m * k_topk : std::max(k_topk, m * k_topk / k_up_slot_div);
    const dim3 grid(2 * kI / k_tile, gy);
    const bool loop = gy < m * k_topk;

#ifdef SEPPIA_HAS_SM120A
    if (policy.block_scaled_mma && is_fast_expert_format(fmt)) {
        detail::up_120a(x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl,
                        Shape{kH, kI, kExperts, k_topk, k_softcap}, stream, delta_gu);
        return;
    }
#endif
    if (is_fast_expert_format(fmt)) {
        dispatch_fast_fmt(fmt, [&](auto fmt_c) {
            launch_up_fast_impl<kH, kI, kExperts, std::decay_t<decltype(fmt_c)>::value, k_softcap>(
                x_bf16, m, idx, expert, out_bf16, policy, split, evict_first, enable_pdl, stream,
                delta_gu);
        });
        return;
    }
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (is_fast_expert_format(std::decay_t<decltype(fmt_tag)>::value)) {
            SEPPIA_UNREACHABLE();
        } else if constexpr (kH == 2048 && kI == 512 && kExperts == 256 &&
                             is_kquant_fast_format(std::decay_t<decltype(fmt_tag)>::value)) {
            const auto* w = static_cast<const uint8_t*>(expert.w13);
            dispatch_bool(split, [&](auto split_c) {
                if (delta_gu != nullptr) {
                    dispatch_bool(loop, [&](auto loop_c) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_generic_kernel<kH, kI, kExperts,
                                                  std::decay_t<decltype(fmt_tag)>::value,
                                                  std::decay_t<decltype(split_c)>::value,
                                                  std::decay_t<decltype(loop_c)>::value, k_softcap>,
                            grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x_bf16, idx, w,
                            expert.w13_scale, expert.w13_factor, m, out_bf16, delta_gu));
                    });
                    return;
                }
                dispatch_evict(evict_first, [&](auto evict_c) {
                    constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
                    constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                    constexpr l2::Evict k_e = std::decay_t<decltype(evict_c)>::value;
                    if (m == 1) {
                        const int grid_x =
                            pick_persistent_grid(k_topk * kI, 8, policy.sms, 3);
                        CUDA_CHECK(pdl_launch(
                            moe_up_q8_m1_fast_kernel<kH, kI, k_f, k_sp, k_softcap, k_e>,
                            dim3(grid_x), dim3(256), 0, stream, enable_pdl, x_bf16, idx, w,
                            out_bf16));
                    } else {
                        launch_up_q8_multi_cpasync<kH, kI, kExperts, k_f, k_sp, k_softcap, k_e>(
                            x_bf16, idx, w, m, policy, enable_pdl, out_bf16, stream);
                    }
                });
            });
        } else if constexpr (kH % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            const auto* w = static_cast<const uint8_t*>(expert.w13);
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(loop, [&](auto loop_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_generic_kernel<kH, kI, kExperts,
                                              std::decay_t<decltype(fmt_tag)>::value,
                                              std::decay_t<decltype(split_c)>::value,
                                              std::decay_t<decltype(loop_c)>::value, k_softcap>,
                        grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x_bf16, idx, w,
                        expert.w13_scale, expert.w13_factor, m, out_bf16, delta_gu));
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

__constant__ float k_e2m1_const[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ codes,
                                     const __nv_fp8_e4m3* __restrict__ scales,
                                     const float* __restrict__ factor,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t e = experts[slot];
    const int64_t src = e * blocks_per_expert + within;
    const float scale = static_cast<float>(scales[src]);
    const float f = factor[e];
    const uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    const uint32_t w[2] = {c.x, c.y};
    alignas(16) uint16_t v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
        v[2 * i] = f32_to_bf16_bits((k_e2m1_const[byte & 0xFu] * scale) * f);
        v[2 * i + 1] = f32_to_bf16_bits((k_e2m1_const[byte >> 4] * scale) * f);
    }
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<const uint4*>(v)[0];
    dst[1] = reinterpret_cast<const uint4*>(v)[1];
}

__global__ void dequant_mxfp8_kernel(const __nv_fp8_e4m3* __restrict__ codes,
                                     const uint8_t* __restrict__ scales,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t src = static_cast<int64_t>(experts[slot]) * blocks_per_expert + within;
    const float s = exp2f(static_cast<float>(scales[src]) - 127.0f);
    const auto* c = reinterpret_cast<const uint4*>(codes + src * 32);
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 raw = c[q];
        const auto* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        alignas(16) uint16_t v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = f32_to_bf16_bits(static_cast<float>(f[i]) * s);
        dst[2 * q] = reinterpret_cast<const uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<const uint4*>(v)[1];
    }
}

template <ExpertFormat k_fmt>
__global__ void dequant_chunk32_kernel(const uint8_t* __restrict__ codes,
                                       const void* __restrict__ scales,
                                       const float* __restrict__ factor,
                                       const int32_t* __restrict__ experts, int rows, int cols,
                                       uint16_t* __restrict__ out, int64_t total_chunks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;
    const int chunks_per_row = cols / 32;
    const int64_t chunks_per_expert = static_cast<int64_t>(rows) * chunks_per_row;
    const int64_t slot = idx / chunks_per_expert;
    const int64_t rem = idx % chunks_per_expert;
    const int row = static_cast<int>(rem / chunks_per_row);
    const int chunk = static_cast<int>(rem % chunks_per_row);
    const int e = experts[slot];
    const std::size_t global_row = static_cast<std::size_t>(e) * rows + row;
    const std::size_t rb = expert_row_bytes(k_fmt, cols);

    uint32_t packed[16];
    decode_row_chunk32<k_fmt>(codes + global_row * rb, scales, factor, e, global_row, cols, chunk,
                              packed);
    auto* dst = reinterpret_cast<uint4*>(out + idx * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
    }
}

template <ExpertFormat k_fmt, bool k_split, bool k_softcap>
__global__ void __launch_bounds__(256, 1)
moe_up_runtime_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int hidden, int inter, int top_k,
                      uint16_t* __restrict__ out, const float2* __restrict__ delta_gu = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = static_cast<int>(blockIdx.x) * 8 + warp;
    if (col >= inter) return;

    pdl_wait();
    const int slot = static_cast<int>(blockIdx.y);
    const int tok = slot / top_k;
    const int e = pdl_load_dep_i32(idx + slot);
    const std::size_t rb = expert_row_bytes(k_fmt, hidden);
    const std::size_t ebase = static_cast<std::size_t>(e) * (2 * static_cast<std::size_t>(inter));
    const std::size_t row_g = k_split ? (ebase + col) : (ebase + 2 * static_cast<std::size_t>(col));
    const std::size_t row_u =
        k_split ? (ebase + inter + col) : (ebase + 2 * static_cast<std::size_t>(col) + 1);
    const uint16_t* x_row = x + static_cast<std::size_t>(tok) * hidden;
    const int n_chunks = hidden >> 5;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int chunk = lane; chunk < n_chunks; chunk += 32) {
        uint32_t xv[16];
        uint32_t wv[16];
        load_x_chunk<true>(x_row + chunk * 32, xv);
        decode_row_chunk32<k_fmt>(w + row_g * rb, ws, wfactor, e, row_g, hidden, chunk, wv);
        acc_g += dot_bf16x2_16(wv, xv);
        decode_row_chunk32<k_fmt>(w + row_u * rb, ws, wfactor, e, row_u, hidden, chunk, wv);
        acc_u += dot_bf16x2_16(wv, xv);
    }
    float gate = warp_reduce_sum(acc_g);
    float up = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const std::size_t oi = static_cast<std::size_t>(slot) * inter + col;
        if (delta_gu != nullptr) {
            const float2 dg = delta_gu[oi];
            gate += dg.x;
            up += dg.y;
        }
        out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up));
    }
    pdl_trigger();
}

void up_runtime(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                uint16_t* out_bf16, const LaunchPolicy& policy, const Shape& shape,
                cudaStream_t stream, const float2* delta_gu) {
    const ExpertFormat fmt = expert.w13_format;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.inter, 8)),
                    static_cast<unsigned>(m * shape.top_k));
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        dispatch_bool(split, [&](auto split_c) {
            dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_runtime_kernel<std::decay_t<decltype(fmt_tag)>::value,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(soft_c)>::value>,
                    grid, dim3(256), 0, stream, policy.pdl, x_bf16, idx, w, expert.w13_scale,
                    expert.w13_factor, shape.hidden, shape.inter, shape.top_k, out_bf16, delta_gu));
            });
        });
    });
}

}  // namespace

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
        uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
        const Shape& shape, const float2* delta_gu) {
    validate_up_args(x_bf16, m, idx, expert, out_bf16, shape);
    if (shape.has_fast_tile()) {
        dispatch_tile_spec(shape, "moe::up: unsupported MoE shape", [&](auto dims) {
            using D = decltype(dims);
            dispatch_bool(shape.softcap_act, [&](auto soft_c) {
                up_impl<D::k_h, D::k_i, D::k_experts, decltype(soft_c)::value>(
                    x_bf16, m, idx, expert, out_bf16, policy, stream, delta_gu);
            });
        });
        return;
    }
    up_runtime(x_bf16, m, idx, expert, out_bf16, policy, shape, stream, delta_gu);
}

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols,
                     ExpertFormat format, uint16_t* out_bf16, cudaStream_t stream) {
    SEPPIA_CHECK(n >= 0 && rows > 0 && cols > 0, "moe::dequant_experts: invalid dimensions");
    if (n == 0) return;
    SEPPIA_CHECK(codes != nullptr && experts != nullptr && out_bf16 != nullptr,
                 "moe::dequant_experts: null pointer");
    SEPPIA_CHECK(cols % expert_block_qk(format) == 0,
                 "moe::dequant_experts: cols not divisible by block size");
    constexpr int k_threads = 256;

    if (format == ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factor != nullptr,
                     "moe::dequant_experts: nvfp4 requires scales and factor");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 16);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_nvfp4_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor,
            experts, out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (format == ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: mxfp8 requires scales");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 32);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_mxfp8_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts,
            out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (format == ExpertFormat::fp8_block) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: fp8_block requires scales");
        SEPPIA_CHECK((rows % 128) == 0 && (cols % 128) == 0,
                     "moe::dequant_experts: fp8_block requires rows and cols divisible by 128");
    }
    SEPPIA_CHECK(cols % 32 == 0, "moe::dequant_experts: cols must be divisible by 32");
    const int64_t total_chunks = static_cast<int64_t>(n) * rows * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_chunks + k_threads - 1) / k_threads);
    const auto* c = static_cast<const uint8_t*>(codes);
    dispatch_expert_format(format, [&](auto fmt_tag) {
        constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
        if constexpr (k_f != ExpertFormat::nvfp4 && k_f != ExpertFormat::mxfp8) {
            dequant_chunk32_kernel<k_f><<<grid, k_threads, 0, stream>>>(
                c, scales, factor, experts, rows, cols, out_bf16, total_chunks);
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
