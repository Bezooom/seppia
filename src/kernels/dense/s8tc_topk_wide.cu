#include "kernels/dense/s8tc_device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/topk.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

constexpr int k_s8tc_topk_max_m = 128;
constexpr int k_s8tc_topk_max_k = 64;
constexpr int k_s8tc_topk_max_blocks = 256;

template <bool KBlockMajor>
__global__ void __launch_bounds__(128)
quantize_x_q8_topk_s8tc_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    if (idx >= m * nblocks) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    const float xf = __bfloat162float(
        x[static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
          static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)]);
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    const std::size_t dst_idx =
        KBlockMajor ? (static_cast<std::size_t>(b) * static_cast<std::size_t>(m) +
                       static_cast<std::size_t>(mi))
                    : static_cast<std::size_t>(idx);
    if ((lane & 3) == 0) {
        q8_qs[dst_idx * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) q8_ds[dst_idx] = make_float2(d, 0.0f);
}

template <int Warps>
struct Q6kPackSmem {
    uint4 a[Warps][32];
    float2 sc[Warps][16];
};

template <int Warps, int BT, int MaxK, bool IsArgmax>
struct TopkWideSmem {
    float vals[Warps][BT * 8][MaxK];
    int32_t ids[Warps][BT * 8][MaxK];
    float kth_v[Warps][BT * 8];
    int32_t kth_i[Warps][BT * 8];
    union {
        Q6kPackSmem<Warps> pack;
        float cand[Warps][8][17];
    } u;
};

template <int Warps, int BT, int MaxK>
struct TopkWideSmem<Warps, BT, MaxK, true> {
    struct {
        Q6kPackSmem<Warps> pack;
    } u;
};

template <int Warps, int BT, int MaxK, bool IsArgmax, l2::Evict Evict>
__global__ void __launch_bounds__(Warps * 32, (Warps == 8 && ((!IsArgmax && (BT * MaxK >= 64)) || (IsArgmax && BT >= 2))) ? 2 : 4)
s8tc_q6k_topk_wide_kernel(const uint8_t* __restrict__ w_tiles, int cols, int valid_vocab,
                          int m_total, int top_k, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids) {
    constexpr int k_warp_m = BT * 8;
    constexpr int k_cta_m = Warps * k_warp_m;
    __shared__ __align__(16) TopkWideSmem<Warps, BT, MaxK, IsArgmax> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int m_base = static_cast<int>(blockIdx.y) * k_cta_m;
    if (m_base >= m_total) return;
    const int m_w = m_base + warp * k_warp_m;
    const bool warp_active = (m_w < m_total);
    const int loc_m = warp_active ? min(k_warp_m, m_total - m_w) : 0;

    float best_v[BT][2];
    int32_t best_i[BT][2];
    if constexpr (IsArgmax) {
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            best_v[bt][0] = -INFINITY;
            best_v[bt][1] = -INFINITY;
            best_i[bt][0] = 0x7FFFFFFF;
            best_i[bt][1] = 0x7FFFFFFF;
        }
    } else if (warp_active) {
        for (int i = lane; i < loc_m * top_k; i += 32) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            sm.vals[warp][pm][pk] = -INFINITY;
            sm.ids[warp][pm][pk] = 0x7FFFFFFF;
        }
        if (lane < loc_m) {
            sm.kth_v[warp][lane] = -INFINITY;
            sm.kth_i[warp][lane] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const int nblocks = cols >> 5;
    const int n_tiles = (valid_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x);
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<weights::DenseFormat::q6_k>();
    const uint64_t wpol = l2::policy<Evict>();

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

        for (int blk_base = 0; blk_base < nblocks; blk_base += Warps) {
            const int my_blk = blk_base + warp;
            if (my_blk < nblocks) {
                const RawTile<weights::DenseFormat::q6_k> cur = fetch_q6k_stream_tile<Evict>(
                    tile_row + static_cast<std::size_t>(my_blk) * k_tb, lane, gid, wpol);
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
                sm.u.pack.a[warp][lane] = make_uint4(a0, a1, a2, a3);
                if (gth == 0) {
                    sm.u.pack.sc[warp][gid] = __half22float2(cur.sc0);
                    sm.u.pack.sc[warp][gid + 8] = __half22float2(cur.sc1);
                }
            }
            __syncthreads();

            if (warp_active) {
                const int k_lim = min(Warps, nblocks - blk_base);
#pragma unroll
                for (int ks = 0; ks < Warps; ++ks) {
                    if (ks >= k_lim) break;
                    const uint4 av = sm.u.pack.a[ks][lane];
                    const float2 f0 = sm.u.pack.sc[ks][gid];
                    const float2 f1 = sm.u.pack.sc[ks][gid + 8];
                    const std::size_t bm_off =
                        static_cast<std::size_t>(blk_base + ks) * static_cast<std::size_t>(m_total) +
                        static_cast<std::size_t>(m_w);
                    const int32_t* qs_b = q8_qs + bm_off * 8u;
                    const float2* ds_b = q8_ds + bm_off;
#pragma unroll
                    for (int bt = 0; bt < BT; ++bt) {
                        const int mg = bt * 8 + gid;
                        uint32_t b0 = 0u;
                        uint32_t b1 = 0u;
                        if (mg < loc_m) {
                            b0 = static_cast<uint32_t>(__ldg(qs_b + static_cast<std::size_t>(mg) * 8u +
                                                             static_cast<std::size_t>(gth)));
                            b1 = static_cast<uint32_t>(
                                __ldg(qs_b + static_cast<std::size_t>(mg) * 8u +
                                      static_cast<std::size_t>(gth + 4)));
                        }
                        int32_t s[4] = {0, 0, 0, 0};
                        const uint32_t a_lo[4] = {av.x, av.y, 0u, 0u};
                        mma_m16n8k32_s8(s, a_lo, b0, 0u);
                        int32_t h[4] = {0, 0, 0, 0};
                        const uint32_t a_hi[4] = {0u, 0u, av.z, av.w};
                        mma_m16n8k32_s8(h, a_hi, 0u, b1);

                        const int c0 = bt * 8 + 2 * gth;
                        const int c1 = c0 + 1;
                        const float d0 = (c0 < loc_m) ? __ldg(&ds_b[c0].x) : 0.0f;
                        const float d1 = (c1 < loc_m) ? __ldg(&ds_b[c1].x) : 0.0f;
                        acc[bt][0] = fmaf(
                            d0, fmaf(f0.x, static_cast<float>(s[0]), f0.y * static_cast<float>(h[0])),
                            acc[bt][0]);
                        acc[bt][1] = fmaf(
                            d1, fmaf(f0.x, static_cast<float>(s[1]), f0.y * static_cast<float>(h[1])),
                            acc[bt][1]);
                        acc[bt][2] = fmaf(
                            d0, fmaf(f1.x, static_cast<float>(s[2]), f1.y * static_cast<float>(h[2])),
                            acc[bt][2]);
                        acc[bt][3] = fmaf(
                            d1, fmaf(f1.x, static_cast<float>(s[3]), f1.y * static_cast<float>(h[3])),
                            acc[bt][3]);
                    }
                }
            }
            __syncthreads();
        }

        const int r0 = tile_idx * 16 + gid;
        const int r1 = r0 + 8;
        const bool ok0 = (r0 < valid_vocab);
        const bool ok1 = (r1 < valid_vocab);

        if constexpr (IsArgmax) {
            if (warp_active) {
#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    const int c0 = bt * 8 + 2 * gth;
                    const int c1 = c0 + 1;
                    {
                        float bv = (c0 < loc_m && ok0) ? acc[bt][0] : -INFINITY;
                        int32_t bi = (c0 < loc_m && ok0) ? r0 : 0x7FFFFFFF;
                        const float v1 = (c0 < loc_m && ok1) ? acc[bt][2] : -INFINITY;
                        const int32_t i1 = (c0 < loc_m && ok1) ? r1 : 0x7FFFFFFF;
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
                        if (gid == 0 && c0 < loc_m &&
                            common::topk_better(bv, bi, best_v[bt][0], best_i[bt][0])) {
                            best_v[bt][0] = bv;
                            best_i[bt][0] = bi;
                        }
                    }
                    {
                        float bv = (c1 < loc_m && ok0) ? acc[bt][1] : -INFINITY;
                        int32_t bi = (c1 < loc_m && ok0) ? r0 : 0x7FFFFFFF;
                        const float v1 = (c1 < loc_m && ok1) ? acc[bt][3] : -INFINITY;
                        const int32_t i1 = (c1 < loc_m && ok1) ? r1 : 0x7FFFFFFF;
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
                        if (gid == 0 && c1 < loc_m &&
                            common::topk_better(bv, bi, best_v[bt][1], best_i[bt][1])) {
                            best_v[bt][1] = bv;
                            best_i[bt][1] = bi;
                        }
                    }
                }
            }
        } else {
            if (warp_active) {
#pragma unroll
                for (int bt = 0; bt < BT; ++bt) {
                    const int c0 = bt * 8 + 2 * gth;
                    const int c1 = c0 + 1;
                    const bool a0_ok = (c0 < loc_m);
                    const bool a1_ok = (c1 < loc_m);
                    const float v0 = (a0_ok && ok0) ? round_bf16(acc[bt][0]) : -INFINITY;
                    const float v2 = (a0_ok && ok1) ? round_bf16(acc[bt][2]) : -INFINITY;
                    const float v1 = (a1_ok && ok0) ? round_bf16(acc[bt][1]) : -INFINITY;
                    const float v3 = (a1_ok && ok1) ? round_bf16(acc[bt][3]) : -INFINITY;
                    bool beat = false;
                    if (a0_ok) {
                        const float kv = sm.kth_v[warp][c0];
                        const int32_t ki = sm.kth_i[warp][c0];
                        if ((ok0 && common::topk_better(v0, r0, kv, ki)) ||
                            (ok1 && common::topk_better(v2, r1, kv, ki))) {
                            beat = true;
                        }
                    }
                    if (a1_ok) {
                        const float kv = sm.kth_v[warp][c1];
                        const int32_t ki = sm.kth_i[warp][c1];
                        if ((ok0 && common::topk_better(v1, r0, kv, ki)) ||
                            (ok1 && common::topk_better(v3, r1, kv, ki))) {
                            beat = true;
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, beat)) {
                        const int t0 = 2 * gth;
                        const int t1 = t0 + 1;
                        sm.u.cand[warp][t0][gid] = v0;
                        sm.u.cand[warp][t0][gid + 8] = v2;
                        sm.u.cand[warp][t1][gid] = v1;
                        sm.u.cand[warp][t1][gid + 8] = v3;
                        __syncwarp();
                        if (lane < 8) {
                            const int cm = bt * 8 + lane;
                            if (cm < loc_m) {
                                const int row_base = tile_idx * 16;
                                float kv = sm.kth_v[warp][cm];
                                int32_t ki = sm.kth_i[warp][cm];
                                for (int k = 0; k < 16; ++k) {
                                    const int row_id = row_base + k;
                                    if (row_id >= valid_vocab) break;
                                    const float sv = sm.u.cand[warp][lane][k];
                                    if (common::topk_better(sv, row_id, kv, ki)) {
                                        common::insert_topk_smem(sm.vals[warp][cm],
                                                                 sm.ids[warp][cm], top_k, sv,
                                                                 row_id);
                                        kv = sm.vals[warp][cm][top_k - 1];
                                        ki = sm.ids[warp][cm][top_k - 1];
                                    }
                                }
                                sm.kth_v[warp][cm] = kv;
                                sm.kth_i[warp][cm] = ki;
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!warp_active) return;
    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    if constexpr (IsArgmax) {
        if (gid == 0) {
#pragma unroll
            for (int bt = 0; bt < BT; ++bt) {
                const int c0 = bt * 8 + 2 * gth;
                const int c1 = c0 + 1;
                if (c0 < loc_m) {
                    const std::size_t off =
                        static_cast<std::size_t>(m_w + c0) * static_cast<std::size_t>(n_blocks) +
                        static_cast<std::size_t>(blk);
                    stage_vals[off] = best_v[bt][0];
                    stage_ids[off] = best_i[bt][0];
                }
                if (c1 < loc_m) {
                    const std::size_t off =
                        static_cast<std::size_t>(m_w + c1) * static_cast<std::size_t>(n_blocks) +
                        static_cast<std::size_t>(blk);
                    stage_vals[off] = best_v[bt][1];
                    stage_ids[off] = best_i[bt][1];
                }
            }
        }
    } else {
        for (int i = lane; i < loc_m * top_k; i += 32) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(m_w + pm) * static_cast<std::size_t>(n_blocks) +
                 static_cast<std::size_t>(blk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = sm.vals[warp][pm][pk];
            stage_ids[off] = sm.ids[warp][pm][pk];
        }
    }
}

template <int Warps, int BT, int MaxK, bool IsArgmax>
void launch_s8tc_topk_wide(const uint8_t* w_tiles, int cols, int valid_vocab, int m, int top_k,
                           int n_blocks, const int32_t* q8_qs, const float2* q8_ds,
                           float* stage_vals, int32_t* stage_ids, bool use_l2, Stream stream) {
    constexpr int k_cta_m = Warps * BT * 8;
    const dim3 grid(static_cast<unsigned>(n_blocks),
                    static_cast<unsigned>((m + k_cta_m - 1) / k_cta_m));
    if (use_l2) {
        auto fn = s8tc_q6k_topk_wide_kernel<Warps, BT, MaxK, IsArgmax, l2::Evict::first>;
        if constexpr (!IsArgmax) {
            set_smem_carveout_once(fn, 100);
        }
        fn<<<grid, Warps * 32, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                            stage_vals, stage_ids);
    } else {
        auto fn = s8tc_q6k_topk_wide_kernel<Warps, BT, MaxK, IsArgmax, l2::Evict::none>;
        if constexpr (!IsArgmax) {
            set_smem_carveout_once(fn, 100);
        }
        fn<<<grid, Warps * 32, 0, stream>>>(w_tiles, cols, valid_vocab, m, top_k, q8_qs, q8_ds,
                                            stage_vals, stage_ids);
    }
}

__global__ void __launch_bounds__(256)
s8tc_argmax_merge_kernel(const float* __restrict__ stage_vals,
                         const int32_t* __restrict__ stage_ids, int num_chunks,
                         int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(num_chunks);

    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (int i = tid; i < num_chunks; i += 256) {
        const float v = __ldg(stage_vals + base + i);
        const int32_t id = __ldg(stage_ids + base + i);
        if (common::topk_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (common::topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sm_v[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (common::topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            ids_out[m] = (wi == 0x7FFFFFFF) ? -1 : wi;
            if (vals_out != nullptr) vals_out[m] = wv;
        }
    }
}

__global__ void __launch_bounds__(256)
s8tc_topk32_merge_bitonic_kernel(const float* __restrict__ stage_vals,
                                 const int32_t* __restrict__ stage_ids, int num_chunks, int top_k,
                                 int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_v[8][32];
    __shared__ int32_t sm_i[8][32];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_base = static_cast<std::size_t>(m) * static_cast<std::size_t>(total);

    float cur_v = -INFINITY;
    int32_t cur_i = 0x7FFFFFFF;
    for (int base = warp * 32; base < total; base += 256) {
        const int idx = base + lane;
        const bool in_b = idx < total;
        const float in_v = in_b ? __ldg(stage_vals + row_base + idx) : -INFINITY;
        const int32_t in_i = in_b ? __ldg(stage_ids + row_base + idx) : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, cur_v, top_k - 1);
        const int32_t kth_i = __shfl_sync(0xFFFFFFFFu, cur_i, top_k - 1);
        const bool pass =
            in_b && (in_i != 0x7FFFFFFF) && common::topk_better(in_v, in_i, kth_v, kth_i);
        if (__ballot_sync(0xFFFFFFFFu, pass) == 0u) continue;
        float cand_v = pass ? in_v : -INFINITY;
        int32_t cand_i = pass ? in_i : 0x7FFFFFFF;
        common::warp_bitonic_sort32_asc(cand_v, cand_i, lane);
        if (common::topk_better(cand_v, cand_i, cur_v, cur_i)) {
            cur_v = cand_v;
            cur_i = cand_i;
        }
        common::warp_bitonic_merge32_desc(cur_v, cur_i, lane);
        if (lane >= top_k) {
            cur_v = -INFINITY;
            cur_i = 0x7FFFFFFF;
        }
    }
    sm_v[warp][lane] = cur_v;
    sm_i[warp][lane] = cur_i;
    __syncthreads();

    for (int stride = 4; stride >= 1; stride >>= 1) {
        if (warp < stride) {
            const float cand_v = sm_v[warp + stride][31 - lane];
            const int32_t cand_i = sm_i[warp + stride][31 - lane];
            if (common::topk_better(cand_v, cand_i, cur_v, cur_i)) {
                cur_v = cand_v;
                cur_i = cand_i;
            }
            common::warp_bitonic_merge32_desc(cur_v, cur_i, lane);
            if (lane >= top_k) {
                cur_v = -INFINITY;
                cur_i = 0x7FFFFFFF;
            }
            sm_v[warp][lane] = cur_v;
            sm_i[warp][lane] = cur_i;
        }
        __syncthreads();
    }

    if (warp == 0 && lane < top_k) {
        const std::size_t dst =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(lane);
        ids_out[dst] = (cur_i == 0x7FFFFFFF) ? -1 : cur_i;
        vals_out[dst] = cur_v;
    }
}

__global__ void __launch_bounds__(256)
s8tc_topk64_merge_kernel(const float* __restrict__ stage_vals,
                         const int32_t* __restrict__ stage_ids, int num_chunks, int top_k,
                         int32_t* __restrict__ ids_out, float* __restrict__ vals_out) {
    __shared__ float sm_vals[8][k_s8tc_topk_max_k];
    __shared__ int32_t sm_ids[8][k_s8tc_topk_max_k];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_base = static_cast<std::size_t>(m) * static_cast<std::size_t>(total);

    for (int k = lane; k < top_k; k += 32) {
        sm_vals[warp][k] = -INFINITY;
        sm_ids[warp][k] = 0x7FFFFFFF;
    }
    __syncwarp();

    for (int base = warp * 32; base < total; base += 256) {
        const int idx = base + lane;
        const bool in_b = idx < total;
        const float v = in_b ? __ldg(stage_vals + row_base + idx) : -INFINITY;
        const int32_t id = in_b ? __ldg(stage_ids + row_base + idx) : 0x7FFFFFFF;
        const bool pass = in_b && (id != 0x7FFFFFFF) &&
                          common::topk_better(v, id, sm_vals[warp][top_k - 1],
                                              sm_ids[warp][top_k - 1]);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
        while (mask != 0u) {
            const int src = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float sv = __shfl_sync(0xFFFFFFFFu, v, src);
            const int32_t si = __shfl_sync(0xFFFFFFFFu, id, src);
            if (lane == 0) {
                common::insert_topk_smem(sm_vals[warp], sm_ids[warp], top_k, sv, si);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int w = 1; w < 8; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][k];
                if (id != 0x7FFFFFFF) {
                    common::insert_topk_smem(sm_vals[0], sm_ids[0], top_k, sm_vals[w][k], id);
                }
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < top_k; k += 256) {
        const std::size_t dst =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(k);
        const int32_t out_i = sm_ids[0][k];
        ids_out[dst] = (out_i == 0x7FFFFFFF) ? -1 : out_i;
        vals_out[dst] = sm_vals[0][k];
    }
}

int choose_s8tc_topk_blocks(int valid_vocab, int sms, int mult_cap) noexcept {
    const int max_tiles = (valid_vocab + 15) / 16;
    if (sms <= 0) return std::min(k_s8tc_topk_max_blocks, max_tiles);
    const int mult = std::max(1, std::min(mult_cap, k_s8tc_topk_max_blocks / sms));
    const int wave_cap = std::min(k_s8tc_topk_max_blocks, mult * sms);
    return std::min(wave_cap, max_tiles);
}

}  // namespace

bool supports_s8tc_q6k_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_s8tc_topk_max_m && top_k >= 1 && top_k <= k_s8tc_topk_max_k &&
           w.format == weights::DenseFormat::q6_k && w.layout == weights::DenseLayout::s8tc_16x32 &&
           w.rows > 0 && w.cols > 0 && (w.cols % 256) == 0 && w.row_map == nullptr;
}

std::size_t s8tc_q6k_topk_scratch_bytes(int m, int cols, int valid_vocab, int top_k) noexcept {
    if (m <= 0 || cols <= 0 || valid_vocab <= 0 || top_k <= 0) return 0;
    const int nblocks = cols >> 5;
    const int chunks = std::min(k_s8tc_topk_max_blocks, (valid_vocab + 15) / 16);
    const std::size_t qs_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t), 256u);
    const std::size_t ds_b =
        math::align_up(static_cast<std::size_t>(m) * nblocks * sizeof(float2), 256u);
    const std::size_t sv_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(float), 256u);
    const std::size_t si_b =
        math::align_up(static_cast<std::size_t>(m) * chunks * top_k * sizeof(int32_t), 256u);
    return qs_b + ds_b + sv_b + si_b;
}

void s8tc_q6k_topk(const void* x_bf16, int m, const weights::Dense& w, int valid_vocab, int top_k,
                   int32_t* ids_out, float* vals_out, void* scratch, std::size_t scratch_bytes,
                   const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 && w.data && ids_out && scratch && (top_k == 1 || vals_out != nullptr),
                 "dense::s8tc_q6k_topk: null pointer");
    SEPPIA_CHECK(supports_s8tc_q6k_topk(w, m, top_k) && valid_vocab >= top_k &&
                     valid_vocab <= w.rows,
                 "dense::s8tc_q6k_topk: invalid shape or format");
    const std::size_t need = s8tc_q6k_topk_scratch_bytes(m, w.cols, valid_vocab, top_k);
    SEPPIA_CHECK(scratch_bytes >= need, "dense::s8tc_q6k_topk: scratch too small");

    const int nblocks = w.cols >> 5;
    const int sms = facts.sms;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const bool use_wide = (m > 8);
    const int mult_cap = (top_k == 1 || (top_k <= 32 && m <= 64)) ? 4 : 2;
    const int n_blocks = choose_s8tc_topk_blocks(valid_vocab, sms, mult_cap);

    auto* base = static_cast<uint8_t*>(scratch);
    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += math::align_up(bytes, std::size_t{256});
        return p;
    };
    auto* q8_qs = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * nblocks * 8u * sizeof(int32_t)));
    auto* q8_ds = static_cast<float2*>(take(static_cast<std::size_t>(m) * nblocks * sizeof(float2)));
    auto* stage_vals = static_cast<float*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(float)));
    auto* stage_ids = static_cast<int32_t*>(
        take(static_cast<std::size_t>(m) * n_blocks * top_k * sizeof(int32_t)));

    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    if (use_wide) {
        quantize_x_q8_topk_s8tc_kernel<true><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    } else {
        quantize_x_q8_topk_s8tc_kernel<false><<<qgrid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), m, w.cols, nblocks, q8_qs, q8_ds);
    }
    CUDA_CHECK(cudaGetLastError());

    const auto* w_tiles = static_cast<const uint8_t*>(w.data);
    if (!use_wide) {
        detail::launch_s8tc_q6k_topk_stage1(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks, q8_qs,
                                            q8_ds, stage_vals, stage_ids, use_l2, stream);
    } else if (top_k == 1) {
        if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 1, true>(w_tiles, w.cols, valid_vocab, m, 1, n_blocks,
                                                 q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                 stream);
        }
    } else if (top_k <= 32) {
        if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 64) {
            launch_s8tc_topk_wide<8, 1, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 2, 32, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    } else {
        if (m <= 16) {
            launch_s8tc_topk_wide<2, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else if (m <= 32) {
            launch_s8tc_topk_wide<4, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        } else {
            launch_s8tc_topk_wide<8, 1, 64, false>(w_tiles, w.cols, valid_vocab, m, top_k, n_blocks,
                                                   q8_qs, q8_ds, stage_vals, stage_ids, use_l2,
                                                   stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (top_k == 1) {
        s8tc_argmax_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, ids_out, vals_out);
    } else if (top_k <= 32) {
        s8tc_topk32_merge_bitonic_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    } else {
        s8tc_topk64_merge_kernel<<<static_cast<unsigned>(m), 256, 0, stream>>>(
            stage_vals, stage_ids, n_blocks, top_k, ids_out, vals_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
