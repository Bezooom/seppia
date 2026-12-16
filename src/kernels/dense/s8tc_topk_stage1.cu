#include "kernels/dense/s8tc_device.cuh"

#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <int BT, l2::Evict Evict>
__global__ void __launch_bounds__(128, (BT >= 8) ? 3 : 4)
s8tc_q6k_argmax_stage1_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                              int m_total, const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                              int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_m_tile = BT * 8;
    __shared__ float sm_best_v[k_warps][k_m_tile];
    __shared__ int32_t sm_best_i[k_warps][k_m_tile];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_m_tile;
    if (m_base >= m_total) return;
    const int m_rem = min(k_m_tile, m_total - m_base);

    for (int i = tid; i < k_warps * k_m_tile; i += 128) {
        const int w = i / k_m_tile;
        const int pm = i - w * k_m_tile;
        sm_best_v[w][pm] = -INFINITY;
        sm_best_i[w][pm] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x) * k_warps;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

    const int32_t* qs_m = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8u;
    const float2* ds_m = q8_ds + static_cast<std::size_t>(m_base) * nblocks;

    for (int tile_idx = static_cast<int>(blockIdx.x) * k_warps + warp; tile_idx < n_tiles;
         tile_idx += tile_stride) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc[BT][4];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }

        RawTile<weights::DenseFormat::q6_k> cur =
            fetch_q6k_stream_tile<Evict>(tile_row, lane, gid, wpol);
        for (int blk = 0; blk < nblocks; ++blk) {
            RawTile<weights::DenseFormat::q6_k> nxt{};
            if (blk + 1 < nblocks) {
                nxt = fetch_q6k_stream_tile<Evict>(
                    tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
            }
            mma_raw_tile_step<weights::DenseFormat::q6_k, BT>(cur, qs_m, ds_m, nblocks, blk, m_rem,
                                                              gid, gth, acc);
            cur = nxt;
        }

        const int r0 = tile_idx * 16 + gid;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < valid_vocab);
        const bool ok1 = (r1 < valid_vocab);

#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int c0 = bt * 8 + 2 * gth;
            const int c1 = c0 + 1;
            {
                float bv = (c0 < m_rem && ok0) ? acc[bt][0] : -INFINITY;
                int32_t bi = (c0 < m_rem && ok0) ? r0 : 0x7FFFFFFF;
                const float v1 = (c0 < m_rem && ok1) ? acc[bt][2] : -INFINITY;
                const int32_t i1 = (c0 < m_rem && ok1) ? r1 : 0x7FFFFFFF;
                if (common::topk_better(v1, i1, bv, bi)) {
                    bv = v1;
                    bi = i1;
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (common::topk_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (gid == 0 && c0 < m_rem &&
                    common::topk_better(bv, bi, sm_best_v[warp][c0], sm_best_i[warp][c0])) {
                    sm_best_v[warp][c0] = bv;
                    sm_best_i[warp][c0] = bi;
                }
            }
            {
                float bv = (c1 < m_rem && ok0) ? acc[bt][1] : -INFINITY;
                int32_t bi = (c1 < m_rem && ok0) ? r0 : 0x7FFFFFFF;
                const float v1 = (c1 < m_rem && ok1) ? acc[bt][3] : -INFINITY;
                const int32_t i1 = (c1 < m_rem && ok1) ? r1 : 0x7FFFFFFF;
                if (common::topk_better(v1, i1, bv, bi)) {
                    bv = v1;
                    bi = i1;
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (common::topk_better(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (gid == 0 && c1 < m_rem &&
                    common::topk_better(bv, bi, sm_best_v[warp][c1], sm_best_i[warp][c1])) {
                    sm_best_v[warp][c1] = bv;
                    sm_best_i[warp][c1] = bi;
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    if (tid < m_rem) {
        float bv = sm_best_v[0][tid];
        int32_t bi = sm_best_i[0][tid];
#pragma unroll
        for (int w = 1; w < k_warps; ++w) {
            if (common::topk_better(sm_best_v[w][tid], sm_best_i[w][tid], bv, bi)) {
                bv = sm_best_v[w][tid];
                bi = sm_best_i[w][tid];
            }
        }
        const std::size_t off =
            static_cast<std::size_t>(m_base + tid) * static_cast<std::size_t>(n_blocks) +
            static_cast<std::size_t>(blk);
        stage_vals[off] = bv;
        stage_ids[off] = bi;
    }
}

template <int MaxK, l2::Evict Evict>
__global__ void __launch_bounds__(256, 3)
s8tc_q6k_topk_b8_8w_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                           int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                           int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 8;
    constexpr int k_threads = 256;
    __shared__ int32_t sm_qs[64][8][9];
    __shared__ float sm_d[64][8];
    __shared__ float sm_red[2][k_warps][8][17];
    __shared__ float sm_vals[8][MaxK];
    __shared__ int32_t sm_ids[8][MaxK];
    __shared__ float sm_kth_v[8];
    __shared__ int32_t sm_kth_i[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    for (int i = tid; i < m_total * nblocks * 8; i += k_threads) {
        const int pm = i / (nblocks * 8);
        const int rem = i - pm * (nblocks * 8);
        sm_qs[rem >> 3][pm][rem & 7] = __ldg(q8_qs + i);
    }
    for (int i = tid; i < m_total * nblocks; i += k_threads) {
        const int pm = i / nblocks;
        const int pb = i - pm * nblocks;
        sm_d[pb][pm] = __ldg(&q8_ds[i].x);
    }
    for (int i = tid; i < m_total * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < m_total) {
        sm_kth_v[tid] = -INFINITY;
        sm_kth_i[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m0 = 2 * gth;
    const int m1 = m0 + 1;
    const int blk0 = (warp * nblocks) >> 3;
    const int blk1 = ((warp + 1) * nblocks) >> 3;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();
    const int mi = tid >> 4;
    const int ri = tid & 15;
    const int half_w = (tid >> 4) & 1;

    int iter = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles;
         tile_idx += tile_stride, ++iter) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (blk0 < blk1) {
            RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                tile_row + static_cast<std::size_t>(blk0) * k_tb, lane, gid, wpol);
            for (int blk = blk0; blk < blk1; ++blk) {
                RawTile<weights::DenseFormat::q6_k> nxt{};
                if (blk + 1 < blk1) {
                    nxt = fetch_q6k_stream_tile<Evict>(
                        tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
                }
                const uint32_t a0 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 0) & 0x0F0F0F0Fu) | ((cur.qh << 4) & 0x30303030u)),
                    0x20202020));
                const uint32_t a2 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.x >> 4) & 0x0F0F0F0Fu) | ((cur.qh << 2) & 0x30303030u)),
                    0x20202020));
                const uint32_t a1 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 0) & 0x0F0F0F0Fu) | ((cur.qh >> 0) & 0x30303030u)),
                    0x20202020));
                const uint32_t a3 = static_cast<uint32_t>(__vsub4(
                    static_cast<int>(((cur.ql.y >> 4) & 0x0F0F0F0Fu) | ((cur.qh >> 2) & 0x30303030u)),
                    0x20202020));
                const float2 f0 = __half22float2(cur.sc0);
                const float2 f1 = __half22float2(cur.sc1);

                const uint32_t b0 =
                    (gid < m_total) ? static_cast<uint32_t>(sm_qs[blk][gid][gth]) : 0u;
                const uint32_t b1 =
                    (gid < m_total) ? static_cast<uint32_t>(sm_qs[blk][gid][gth + 4]) : 0u;
                int32_t s[4] = {0, 0, 0, 0};
                const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
                mma_m16n8k32_s8(s, a_lo, b0, 0u);
                int32_t h[4] = {0, 0, 0, 0};
                const uint32_t a_hi[4] = {0u, 0u, a2, a3};
                mma_m16n8k32_s8(h, a_hi, 0u, b1);

                const float d0 = (m0 < m_total) ? sm_d[blk][m0] : 0.0f;
                const float d1 = (m1 < m_total) ? sm_d[blk][m1] : 0.0f;
                acc0 = fmaf(d0, fmaf(f0.x, static_cast<float>(s[0]), f0.y * static_cast<float>(h[0])), acc0);
                acc1 = fmaf(d1, fmaf(f0.x, static_cast<float>(s[1]), f0.y * static_cast<float>(h[1])), acc1);
                acc2 = fmaf(d0, fmaf(f1.x, static_cast<float>(s[2]), f1.y * static_cast<float>(h[2])), acc2);
                acc3 = fmaf(d1, fmaf(f1.x, static_cast<float>(s[3]), f1.y * static_cast<float>(h[3])), acc3);
                cur = nxt;
            }
        }

        const int st = iter & 1;
        if (m0 < m_total) {
            sm_red[st][warp][m0][gid] = acc0;
            sm_red[st][warp][m0][gid + 8] = acc2;
        }
        if (m1 < m_total) {
            sm_red[st][warp][m1][gid] = acc1;
            sm_red[st][warp][m1][gid + 8] = acc3;
        }
        __syncthreads();

        if (tid < 128) {
            const int r0 = tile_idx * 16;
            const int row_id = r0 + ri;
            const bool active = (mi < m_total) && (row_id < valid_vocab);
            const float sum =
                active ? round_bf16(((sm_red[st][0][mi][ri] + sm_red[st][1][mi][ri]) +
                                     (sm_red[st][2][mi][ri] + sm_red[st][3][mi][ri])) +
                                    ((sm_red[st][4][mi][ri] + sm_red[st][5][mi][ri]) +
                                     (sm_red[st][6][mi][ri] + sm_red[st][7][mi][ri])))
                       : -INFINITY;
            const bool beat =
                active && common::topk_better(sum, row_id, sm_kth_v[mi], sm_kth_i[mi]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        common::insert_topk_smem(sm_vals[mi], sm_ids[mi], top_k,
                                                 sm_red[st][0][mi][k], r0 + k);
                    }
                    sm_kth_v[mi] = sm_vals[mi][top_k - 1];
                    sm_kth_i[mi] = sm_ids[mi][top_k - 1];
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m_total * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
}

template <int BT, int MaxK, l2::Evict Evict>
__global__ void __launch_bounds__(128, (BT >= 8) ? 2 : 4)
s8tc_q6k_topk_stage1_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                            int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                            int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_threads = 128;
    constexpr int k_m_tile = BT * 8;
    __shared__ float sm_red[2][k_warps][8][17];
    __shared__ float sm_vals[k_m_tile][MaxK];
    __shared__ int32_t sm_ids[k_m_tile][MaxK];
    __shared__ float sm_kth_v[k_m_tile];
    __shared__ int32_t sm_kth_i[k_m_tile];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_m_tile;
    if (m_base >= m_total) return;
    const int m_rem = min(k_m_tile, m_total - m_base);

    for (int i = tid; i < m_rem * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < m_rem; i += k_threads) {
        sm_kth_v[i] = -INFINITY;
        sm_kth_i[i] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int blk0 = (warp * nblocks) >> 2;
    const int blk1 = ((warp + 1) * nblocks) >> 2;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

    const int32_t* qs_m = q8_qs + static_cast<std::size_t>(m_base) * nblocks * 8u;
    const float2* ds_m = q8_ds + static_cast<std::size_t>(m_base) * nblocks;

    const int m0 = 2 * gth;
    const int m1 = m0 + 1;
    const int mi = tid >> 4;
    const int ri = tid & 15;
    const int half_w = (tid >> 4) & 1;

    int step_idx = 0;
    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += tile_stride) {
        const uint8_t* tile_row =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) * k_tb;
        float acc[BT][4];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }

        if (blk0 < blk1) {
            RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                tile_row + static_cast<std::size_t>(blk0) * k_tb, lane, gid, wpol);
            for (int blk = blk0; blk < blk1; ++blk) {
                RawTile<weights::DenseFormat::q6_k> nxt{};
                if (blk + 1 < blk1) {
                    nxt = fetch_q6k_stream_tile<Evict>(
                        tile_row + static_cast<std::size_t>(blk + 1) * k_tb, lane, gid, wpol);
                }
                mma_raw_tile_step<weights::DenseFormat::q6_k, BT>(cur, qs_m, ds_m, nblocks, blk,
                                                                  m_rem, gid, gth, acc);
                cur = nxt;
            }
        }

        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int m_off = bt * 8;
            if (m_off >= m_rem) break;
            const int rem = m_rem - m_off;
            const int st = step_idx & 1;
            ++step_idx;
            if (m0 < rem) {
                sm_red[st][warp][m0][gid] = acc[bt][0];
                sm_red[st][warp][m0][gid + 8] = acc[bt][2];
            }
            if (m1 < rem) {
                sm_red[st][warp][m1][gid] = acc[bt][1];
                sm_red[st][warp][m1][gid + 8] = acc[bt][3];
            }
            __syncthreads();

            const int slot = m_off + mi;
            const bool active = (mi < rem) && (row_id < valid_vocab);
            const float sum =
                active ? round_bf16((sm_red[st][0][mi][ri] + sm_red[st][1][mi][ri]) +
                                    (sm_red[st][2][mi][ri] + sm_red[st][3][mi][ri]))
                       : -INFINITY;
            const bool beat =
                active && common::topk_better(sum, row_id, sm_kth_v[slot], sm_kth_i[slot]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        common::insert_topk_smem(sm_vals[slot], sm_ids[slot], top_k,
                                                 sm_red[st][0][mi][k], r0 + k);
                    }
                    sm_kth_v[slot] = sm_vals[slot][top_k - 1];
                    sm_kth_i[slot] = sm_ids[slot][top_k - 1];
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < m_rem * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(m_base + pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[pm][pk];
        stage_ids[off] = sm_ids[pm][pk];
    }
}

template <int BT>
void launch_s8tc_argmax_bt(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int n_blocks,
                           const int32_t* q8_qs, const float2* q8_ds, float* stage_vals,
                           int32_t* stage_ids, bool use_l2, Stream stream) {
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8)));
    if (use_l2) {
        s8tc_q6k_argmax_stage1_kernel<BT, l2::Evict::first><<<grid, 128, 0, stream>>>(
            w_tiles, cols, valid_vocab, m, q8_qs, q8_ds, stage_vals, stage_ids);
    } else {
        s8tc_q6k_argmax_stage1_kernel<BT, l2::Evict::none><<<grid, 128, 0, stream>>>(
            w_tiles, cols, valid_vocab, m, q8_qs, q8_ds, stage_vals, stage_ids);
    }
}

template <int BT, int MaxK>
void launch_s8tc_topk_cfg(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int top_k,
                          int n_blocks, const int32_t* q8_qs, const float2* q8_ds,
                          float* stage_vals, int32_t* stage_ids, bool use_l2, Stream stream) {
    if constexpr (BT == 1) {
        if ((cols >> 5) <= 64) {
            const dim3 grid(static_cast<unsigned>(n_blocks));
            if (use_l2) {
                auto fn = s8tc_q6k_topk_b8_8w_kernel<MaxK, l2::Evict::first>;
                set_smem_carveout_once(fn, 100);
                fn<<<grid, 256, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                             stage_vals, stage_ids);
            } else {
                auto fn = s8tc_q6k_topk_b8_8w_kernel<MaxK, l2::Evict::none>;
                set_smem_carveout_once(fn, 100);
                fn<<<grid, 256, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                             stage_vals, stage_ids);
            }
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8)));
    if (use_l2) {
        auto fn = s8tc_q6k_topk_stage1_kernel<BT, MaxK, l2::Evict::first>;
        set_smem_carveout_once(fn, 100);
        fn<<<grid, 128, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds, stage_vals,
                                     stage_ids);
    } else {
        auto fn = s8tc_q6k_topk_stage1_kernel<BT, MaxK, l2::Evict::none>;
        set_smem_carveout_once(fn, 100);
        fn<<<grid, 128, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds, stage_vals,
                                     stage_ids);
    }
}

}  // namespace

namespace detail {

void launch_s8tc_q6k_topk_stage1(const uint8_t* w_tiles, int cols, int valid_vocab, int m,
                                 int top_k, int n_blocks, const int32_t* q8_qs,
                                 const float2* q8_ds, float* stage_vals, int32_t* stage_ids,
                                 bool use_l2, Stream stream) {
    if (top_k == 1) {
        launch_s8tc_argmax_bt<1>(w_tiles, cols, valid_vocab, m, n_blocks, q8_qs, q8_ds, stage_vals,
                                 stage_ids, use_l2, stream);
    } else if (top_k <= 32) {
        launch_s8tc_topk_cfg<1, 32>(w_tiles, cols, valid_vocab, m, top_k, n_blocks, q8_qs, q8_ds,
                                    stage_vals, stage_ids, use_l2, stream);
    } else {
        launch_s8tc_topk_cfg<1, 64>(w_tiles, cols, valid_vocab, m, top_k, n_blocks, q8_qs, q8_ds,
                                    stage_vals, stage_ids, use_l2, stream);
    }
}

}  // namespace detail
}  // namespace seppia::kernels::dense
