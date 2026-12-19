#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/format_predicates.h"
#include "kernels/moe/s8tc_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

__global__ void __launch_bounds__(128)
quantize_q8_mma_u4_rt_kernel(const uint16_t* __restrict__ act, int nslots, int inter,
                             uint32_t* __restrict__ qs, float2* __restrict__ ds) {
    const int blks_per_slot = inter >> 5;
    const int tid = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int blk = tid >> 2;
    const int t = tid & 3;
    if (blk >= nslots * blks_per_slot) return;
    pdl_wait();
    const uint32_t gmask = 0xFu << ((static_cast<int>(threadIdx.x) & 31) & ~3);
    quantize_block32_q8<true>(act + static_cast<std::size_t>(blk) * 32u, t, gmask,
                              qs + static_cast<std::size_t>(blk) * 8u, ds + blk);
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
s8tc_prep_down_kernel(const uint16_t* __restrict__ act_bf16, const int32_t* __restrict__ idx, int m,
                      int inter, int top_k, uint32_t* __restrict__ inter_qs,
                      float2* __restrict__ inter_ds, S8tcWorklist* __restrict__ wl) {
    __shared__ int s_uexp[k_s8tc_m1_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
    __shared__ int s_sorted_slot[k_s8tc_m1_max_slots];
    __shared__ int s_nuniq;
    __shared__ int s_nvalid;

    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int nslots = m * top_k;
    const int n_blks = inter >> 5;
    const int blk = (bid * 256 + tid) >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);

    pdl_wait();
    if ((tid >> 5) == 0) {
        build_s8tc_worklist_warp0(idx, nslots, top_k, s_uexp, s_umask, &s_nuniq,
                                  bid == 0 ? wl : nullptr, s_sorted_slot, &s_nvalid);
    }
    __syncthreads();

    const int total_blks = s_nvalid * n_blks;
    if (blk < total_blks) {
        const int pos = blk / n_blks;
        const int b = blk - pos * n_blks;
        const int sl = s_sorted_slot[pos];
        quantize_block32_q8(act_bf16 + static_cast<std::size_t>(sl) * inter + b * 32, t, gmask,
                            inter_qs + static_cast<std::size_t>(blk) * 8u, inter_ds + blk);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, int BT, l2::Evict E>
__device__ __forceinline__ void moe_down_run_sb(const uint8_t* __restrict__ w_strip,
                                                const uint32_t* __restrict__ inter_qs,
                                                const float2* __restrict__ inter_ds, int start_chunk,
                                                int m_chunk, int n_sb, int n_blks, int lane,
                                                int gid, int gth, float (&acc)[BT][4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    const int t0 = 2 * gth;
    const int n_q = n_blks * 8;
    if constexpr (BT == 1) {
        const int off_g0 = (gid < m_chunk) ? ((start_chunk + gid) * n_q + gth) : -1;
        const int off_00 = (t0 < m_chunk) ? ((start_chunk + t0) * n_blks) : -1;
        const int off_10 = (t0 + 1 < m_chunk) ? ((start_chunk + t0 + 1) * n_blks) : -1;
        auto load_b = [&](int, int blk, uint32_t& b0, uint32_t& b1) {
            if (off_g0 >= 0) {
                const int idx_q = off_g0 + blk * 8;
                b0 = inter_qs[idx_q];
                b1 = inter_qs[idx_q + 4];
            }
        };
        auto load_ds = [&](int, int blk, float2& xd0, float2& xd1) {
            xd0 = (off_00 >= 0) ? inter_ds[off_00 + blk] : make_float2(0.0f, 0.0f);
            xd1 = (off_10 >= 0) ? inter_ds[off_10 + blk] : make_float2(0.0f, 0.0f);
        };
#pragma unroll 1
        for (int sb = 0; sb < n_sb; ++sb) {
            s8tc_mma_tile_sb_bt<k_fmt, false, 1, E>(
                w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                load_ds, acc);
        }
    } else {
        auto load_b = [&](int bt, int blk, uint32_t& b0, uint32_t& b1) {
            const int mi = bt * 8 + gid;
            if (mi < m_chunk) {
                const int idx_q = (start_chunk + mi) * n_q + blk * 8 + gth;
                b0 = inter_qs[idx_q];
                b1 = inter_qs[idx_q + 4];
            }
        };
        auto load_ds = [&](int bt, int blk, float2& xd0, float2& xd1) {
            const int m0 = bt * 8 + t0;
            xd0 = (m0 < m_chunk) ? inter_ds[(start_chunk + m0) * n_blks + blk]
                                 : make_float2(0.0f, 0.0f);
            xd1 = (m0 + 1 < m_chunk) ? inter_ds[(start_chunk + m0 + 1) * n_blks + blk]
                                     : make_float2(0.0f, 0.0f);
        };
#pragma unroll 1
        for (int sb = 0; sb < n_sb; ++sb) {
            s8tc_mma_tile_sb_bt<k_fmt, false, BT, E>(
                w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                load_ds, acc);
        }
    }
}

template <ExpertFormat k_fmt, int MaxBT, int Warps, l2::Evict E>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(
    Warps * 32, (Warps == 8) ? ((MaxBT == 2) ? 2 : 3) : ((MaxBT == 1) ? 8 : 4))
#else
__global__ void __launch_bounds__(
    Warps * 32, (Warps == 8) ? ((MaxBT == 2 && k_fmt == ExpertFormat::iq4_xs) ? 2 : 3)
                             : ((MaxBT == 1) ? 8
                                             : ((k_fmt == ExpertFormat::iq4_xs) ? 4 : 6)))
#endif
moe_down_s8tc_persistent_kernel(const S8tcWorklist* __restrict__ wl,
                                const uint32_t* __restrict__ inter_qs,
                                const float2* __restrict__ inter_ds, const float* __restrict__ wts,
                                const uint8_t* __restrict__ w, int hidden, int inter,
                                float* __restrict__ part_f32) {
    static_assert(MaxBT == 1 || MaxBT == 2);
    static_assert(Warps == 4 || Warps == 8);
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    constexpr int k_rows_per_cta = Warps * 16;

    __shared__ int s_slot[MaxBT * 8];
    __shared__ float s_tw[MaxBT * 8];

    const int tile_cta = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    pdl_wait();
    if (u >= pdl_load_gpu_relaxed_i32(&wl->n_active)) {
        pdl_trigger();
        return;
    }

    const int cnt = pdl_load_gpu_relaxed_i32(&wl->exp_cnt[u]);
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = pdl_load_gpu_relaxed_i32(&wl->uexp[u]);
    const int start = pdl_load_gpu_relaxed_i32(&wl->exp_start[u]);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;
    const int row_base = tile_cta * k_rows_per_cta + wid * 16;

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const uint8_t* w_strip =
        w + (static_cast<std::size_t>(e) * (static_cast<std::size_t>(hidden) >> 4) +
             tile_cta * Warps + wid) *
                strip_bytes;

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += MaxBT * 8) {
        const int m_chunk = min(MaxBT * 8, cnt - chunk);
        const bool has_bt1 = (MaxBT == 2) && (m_chunk > 8);
        if (tid < m_chunk) {
            const int sl = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[start + chunk + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = pdl_load_gpu_relaxed_f32(wts + sl);
        }
        __syncthreads();

        if (row_base < hidden) {
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            float acc[MaxBT][4];
#pragma unroll
            for (int bt = 0; bt < MaxBT; ++bt) {
                acc[bt][0] = 0.0f;
                acc[bt][1] = 0.0f;
                acc[bt][2] = 0.0f;
                acc[bt][3] = 0.0f;
            }
            if constexpr (MaxBT == 2) {
                if (has_bt1) {
                    moe_down_run_sb<k_fmt, 2, E>(w_strip, inter_qs, inter_ds, start + chunk,
                                                 m_chunk, n_sb, n_blks, lane, gid, gth, acc);
                } else {
                    float acc1[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                    moe_down_run_sb<k_fmt, 1, E>(w_strip, inter_qs, inter_ds, start + chunk,
                                                 m_chunk, n_sb, n_blks, lane, gid, gth, acc1);
                    acc[0][0] = acc1[0][0];
                    acc[0][1] = acc1[0][1];
                    acc[0][2] = acc1[0][2];
                    acc[0][3] = acc1[0][3];
                }
            } else {
                moe_down_run_sb<k_fmt, 1, E>(w_strip, inter_qs, inter_ds, start + chunk, m_chunk,
                                             n_sb, n_blks, lane, gid, gth, acc);
            }
            const int r0 = row_base + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int bt = 0; bt < MaxBT; ++bt) {
                if constexpr (MaxBT > 1) {
                    if (bt > 0 && !has_bt1) break;
                }
                const int m_base = bt * 8;
                if (m_base + t0 < m_chunk) {
                    const std::size_t base = static_cast<std::size_t>(s_slot[m_base + t0]) * hidden;
                    const float tw = s_tw[m_base + t0];
                    part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[bt][0]));
                    part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[bt][2]));
                }
                if (m_base + t1 < m_chunk) {
                    const std::size_t base = static_cast<std::size_t>(s_slot[m_base + t1]) * hidden;
                    const float tw = s_tw[m_base + t1];
                    part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[bt][1]));
                    part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[bt][3]));
                }
            }
        }
        if (chunk + MaxBT * 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

template <bool Tree>
__global__ void __launch_bounds__(128)
s8tc_down_reduce_kernel(const float* __restrict__ part_f32, const int32_t* __restrict__ idx, int m,
                        int hidden, int top_k, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, const uint8_t* __restrict__ tree_mask) {
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x);
    const int mi = static_cast<int>(blockIdx.y) * k_max_m + (tid >> 4);
    const int r = tid & 15;
    const int ch = tile * 16 + r;

    pdl_wait();
    if (mi < m && ch < hidden) {
        float acc = 0.0f;
        const int slot_base = mi * top_k;
#pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            if (idx != nullptr && pdl_load_gpu_relaxed_i32(idx + slot_base + k) < 0) continue;
            acc = __fadd_rn(
                acc, pdl_load_gpu_relaxed_f32(part_f32 +
                                              static_cast<std::size_t>(slot_base + k) * hidden +
                                              ch));
        }
        const float rounded = round_bf16(acc);
        if (conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * hidden + ch] = rounded;
        } else {
            sbuf[tid >> 4][r] = rounded;
        }
    }
    if (conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<16, Tree, 0>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                         tree_mask, hidden);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool SplitU, bool SplitK, l2::Evict E>
__global__ void __launch_bounds__(SplitK ? 512 : 256, SplitK ? 1 : 2)
moe_down_s8tc_m1_kernel(const uint16_t* __restrict__ act_bf16, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w, int hidden,
                        int inter, int top_k, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, float* __restrict__ split_partial,
                        uint32_t* __restrict__ split_counters) {
    static_assert(!(SplitK && SplitU));
    constexpr int k_warps = SplitK ? 16 : 8;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_m1_max_slots];
    __shared__ float swts[k_s8tc_m1_max_slots];
    __shared__ float wred[k_warps][SplitK ? 1 : k_max_m][16];
    __shared__ float wred_sp[1][SplitK ? k_max_m : 1][SplitK ? 16 : 1];
    __shared__ float sbuf[k_max_m][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = SplitU ? static_cast<int>(blockIdx.y) : 0;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;

    pdl_wait();
    if (warp == 0) {
        if (lane < top_k) {
            uexp[lane] = pdl_load_dep_i32(idx + lane);
            swts[lane] = pdl_load_dep_f32(wts + lane);
        }
        if (lane + 32 < top_k) {
            uexp[lane + 32] = pdl_load_dep_i32(idx + lane + 32);
            swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
        }
    }
    __syncthreads();

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(hidden) >> 4;
    const uint32_t gmask = 0xFu << (lane & ~3);

    if constexpr (SplitK) {
        const int eu = warp >> 1;
        const int kw = warp & 1;
        const int sb_mid = (n_sb + 1) >> 1;
        const int sb_begin = (kw == 0) ? 0 : sb_mid;
        const int sb_end = (kw == 0) ? sb_mid : n_sb;
        const int blk_begin = sb_begin * 8;
        const int blk_cnt = (sb_end - sb_begin) * 8;
        const std::size_t warp_blks = static_cast<std::size_t>(sb_mid) * 8u;
        const std::size_t warp_q_bytes = warp_blks * 40u;
        uint8_t* w_smem = dyn_smem + static_cast<std::size_t>(warp) * warp_q_bytes;
        auto* w_qs = reinterpret_cast<uint32_t*>(w_smem);
        auto* w_ds = reinterpret_cast<float2*>(w_smem + warp_blks * 32u);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (eu < top_k && sb_begin < sb_end) {
            const int exp_id = uexp[eu];
            if (exp_id >= 0) {
                const uint16_t* a_row = act_bf16 + static_cast<std::size_t>(eu) * inter;
                for (int lb = gid; lb < blk_cnt; lb += 8) {
                    quantize_block32_q8(a_row + (blk_begin + lb) * 32, gth, gmask,
                                        w_qs + static_cast<std::size_t>(lb) * 8u, w_ds + lb);
                }
                __syncwarp();

                auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
                    if (gid == 0) {
                        const std::size_t off = static_cast<std::size_t>(blk - blk_begin) * 8u;
                        b0 = w_qs[off + gth];
                        b1 = w_qs[off + 4 + gth];
                    }
                };
                auto load_ds = [&](int blk, float2& xd0, float2&) { xd0 = w_ds[blk - blk_begin]; };

                const uint8_t* w_e =
                    w + (static_cast<std::size_t>(exp_id) * exp_strips + tile) * strip_bytes;
#pragma unroll 1
                for (int sb = sb_begin; sb < sb_end; ++sb) {
                    s8tc_mma_tile_sb<k_fmt, true, E>(
                        w_e + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                        load_ds, acc);
                }
            }
        }
        if (gth == 0) {
            wred[warp][0][gid] = acc[0];
            wred[warp][0][gid + 8] = acc[2];
        }
        __syncthreads();
        if (tid < 16) {
            float s = 0.0f;
#pragma unroll
            for (int e_idx = 0; e_idx < 8; ++e_idx) {
                if (e_idx < top_k && uexp[e_idx] >= 0) {
                    const float dot =
                        __fadd_rn(wred[2 * e_idx][0][tid], wred[2 * e_idx + 1][0][tid]);
                    s = __fadd_rn(s, __fmul_rn(swts[e_idx], round_bf16(dot)));
                }
            }
            wred_sp[0][0][tid] = s;
        }
        finish_down_16r_tile<0, 1, false, false>(tile, 0, tid, 1, wred_sp, sbuf, split_partial,
                                                 split_counters, conv_w, conv_state, out, conv_hist,
                                                 nullptr, hidden);
        return;
    }

    const int u_start = warp + sp * k_warps;
    const int u_step = SplitU ? (2 * k_warps) : k_warps;
    const std::size_t warp_q_bytes = static_cast<std::size_t>(n_blks) * 40u;
    uint8_t* w_smem = dyn_smem + static_cast<std::size_t>(warp) * warp_q_bytes;
    auto* w_qs = reinterpret_cast<uint32_t*>(w_smem);
    auto* w_ds = reinterpret_cast<float2*>(w_smem + static_cast<std::size_t>(n_blks) * 32u);

    float out_r0 = 0.0f;
    float out_r1 = 0.0f;
#pragma unroll 1
    for (int u = u_start; u < top_k; u += u_step) {
        const int exp_id = uexp[u];
        if (exp_id < 0) continue;
        const uint16_t* a_row = act_bf16 + static_cast<std::size_t>(u) * inter;
        for (int b = gid; b < n_blks; b += 8) {
            quantize_block32_q8(a_row + b * 32, gth, gmask,
                                w_qs + static_cast<std::size_t>(b) * 8u, w_ds + b);
        }
        __syncwarp();

        auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
            if (gid == 0) {
                const std::size_t off = static_cast<std::size_t>(blk) * 8u;
                b0 = w_qs[off + gth];
                b1 = w_qs[off + 4 + gth];
            }
        };
        auto load_ds = [&](int blk, float2& xd0, float2&) { xd0 = w_ds[blk]; };

        const uint8_t* w_e =
            w + (static_cast<std::size_t>(exp_id) * exp_strips + tile) * strip_bytes;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        s8tc_mma_strip<k_fmt, true, E>(w_e, 0, 1, n_sb, lane, gid, load_b, load_ds, acc);
        if (gth == 0) {
            const float wt = swts[u];
            out_r0 = __fadd_rn(out_r0, __fmul_rn(wt, round_bf16(acc[0])));
            out_r1 = __fadd_rn(out_r1, __fmul_rn(wt, round_bf16(acc[2])));
        }
        __syncwarp();
    }
    if (gth == 0) {
        wred[warp][0][gid] = out_r0;
        wred[warp][0][gid + 8] = out_r1;
    }

    __syncthreads();
    if constexpr (!SplitK) {
        finish_down_16r_tile<0, k_warps, false, SplitU>(tile, sp, tid, 1, wred, sbuf, split_partial,
                                                        split_counters, conv_w, conv_state, out,
                                                        conv_hist, nullptr, hidden);
    }
}

template <ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_shared_s8tc_kernel(const S8tcWorklist* __restrict__ wl,
                            const uint32_t* __restrict__ inter_qs,
                            const float2* __restrict__ inter_ds, const float* __restrict__ wts,
                            const uint8_t* __restrict__ w, int m, int hidden, int inter,
                            float* __restrict__ part_f32, const uint32_t* __restrict__ sh_inter_qs,
                            const float2* __restrict__ sh_inter_ds,
                            const uint8_t* __restrict__ sh_down_qs,
                            const uint16_t* __restrict__ sh_down_ds, int shared_inter,
                            uint16_t* __restrict__ sh_out_bf16) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    constexpr int k_warps = 4;
    constexpr int k_rows_per_cta = k_warps * 16;

    const int tile_cta = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = tile_cta * k_rows_per_cta + wid * 16;

    pdl_wait();
    if (by == 0) {
        if (row_base >= hidden) {
            pdl_trigger();
            return;
        }
        const int half_w = lane >> 4;
        const int k_lane = lane & 15;
        const int sh_blks = shared_inter >> 5;
        const uint64_t pol = l2::policy<E>();
#pragma unroll 1
        for (int rp = 0; rp < 8; ++rp) {
            const int row = row_base + rp * 2 + half_w;
            if (row >= hidden) break;
            const std::size_t row_q_off = static_cast<std::size_t>(row) * shared_inter;
            const std::size_t row_d_off = static_cast<std::size_t>(row) * sh_blks;
#pragma unroll 1
            for (int m0 = 0; m0 < m; m0 += 2) {
                const bool has1 = (m0 + 1) < m;
                float a0 = 0.0f;
                float a1 = 0.0f;
#pragma unroll 1
                for (int kb = k_lane; kb < sh_blks; kb += 16) {
                    const uint4 wq0 = l2::ld_stream<E>(sh_down_qs + row_q_off + kb * 32, pol);
                    const uint4 wq1 = l2::ld_stream<E>(sh_down_qs + row_q_off + kb * 32 + 16, pol);
                    const float wd = quant_f16_to_f32(ld_ro_weight_u16(sh_down_ds + row_d_off + kb));
                    const std::size_t xb0 = static_cast<std::size_t>(m0) * sh_blks + kb;
                    const uint4 xq00 = pdl_load_gpu_relaxed_u4(sh_inter_qs + xb0 * 8u);
                    const uint4 xq01 = pdl_load_gpu_relaxed_u4(sh_inter_qs + xb0 * 8u + 4u);
                    const float xd0 = pdl_load_gpu_relaxed_f32(&sh_inter_ds[xb0].x);
                    const int dp0 = dp4a_u4(wq0, xq00) + dp4a_u4(wq1, xq01);
                    a0 = fmaf(wd * xd0, static_cast<float>(dp0), a0);
                    if (has1) {
                        const std::size_t xb1 = static_cast<std::size_t>(m0 + 1) * sh_blks + kb;
                        const uint4 xq10 = pdl_load_gpu_relaxed_u4(sh_inter_qs + xb1 * 8u);
                        const uint4 xq11 = pdl_load_gpu_relaxed_u4(sh_inter_qs + xb1 * 8u + 4u);
                        const float xd1 = pdl_load_gpu_relaxed_f32(&sh_inter_ds[xb1].x);
                        const int dp1 = dp4a_u4(wq0, xq10) + dp4a_u4(wq1, xq11);
                        a1 = fmaf(wd * xd1, static_cast<float>(dp1), a1);
                    }
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 8);
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 4);
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2);
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
                if (k_lane == 0) {
                    sh_out_bf16[static_cast<std::size_t>(m0) * hidden + row] = f32_to_bf16_bits(a0);
                }
                if (has1) {
                    a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 8);
                    a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 4);
                    a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 2);
                    a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
                    if (k_lane == 0) {
                        sh_out_bf16[static_cast<std::size_t>(m0 + 1) * hidden + row] =
                            f32_to_bf16_bits(a1);
                    }
                }
            }
        }
        pdl_trigger();
        return;
    }

    __shared__ int s_slot[8];
    __shared__ float s_tw[8];

    const int u = by - 1;
    if (u >= pdl_load_gpu_relaxed_i32(&wl->n_active)) {
        pdl_trigger();
        return;
    }
    const int cnt = pdl_load_gpu_relaxed_i32(&wl->exp_cnt[u]);
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    const int e = pdl_load_gpu_relaxed_i32(&wl->uexp[u]);
    const int start = pdl_load_gpu_relaxed_i32(&wl->exp_start[u]);

    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = inter >> 8;
    const int n_blks = inter >> 5;
    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const uint8_t* w_strip =
        w + (static_cast<std::size_t>(e) * (static_cast<std::size_t>(hidden) >> 4) +
             tile_cta * k_warps + wid) *
                strip_bytes;

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < m_chunk) {
            const int sl = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[start + chunk + tid]);
            s_slot[tid] = sl;
            s_tw[tid] = pdl_load_gpu_relaxed_f32(wts + sl);
        }
        __syncthreads();

        if (row_base < hidden) {
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            moe_down_run_sb<k_fmt, 1, E>(w_strip, inter_qs, inter_ds, start + chunk, m_chunk, n_sb,
                                         n_blks, lane, gid, gth, acc);
            const int r0 = row_base + gid;
            const int r1 = r0 + 8;
            if (t0 < m_chunk) {
                const std::size_t base = static_cast<std::size_t>(s_slot[t0]) * hidden;
                const float tw = s_tw[t0];
                part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0][0]));
                part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[0][2]));
            }
            if (t1 < m_chunk) {
                const std::size_t base = static_cast<std::size_t>(s_slot[t1]) * hidden;
                const float tw = s_tw[t1];
                part_f32[base + r0] = __fmul_rn(tw, round_bf16(acc[0][1]));
                part_f32[base + r1] = __fmul_rn(tw, round_bf16(acc[0][3]));
            }
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_shared_fmt(const S8tcScratch& s, int m, const float* wts, const uint8_t* w,
                                 const SharedExpert& shared, const LaunchPolicy& policy,
                                 const Shape& shape, cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    constexpr int k_warps = 4;
    constexpr int k_rows_per_cta = k_warps * 16;
    const int n_tiles = (shape.hidden + k_rows_per_cta - 1) / k_rows_per_cta;
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(1 + max_active));
    const auto* sh_down_qs = static_cast<const uint8_t*>(shared.down.data);
    const auto* sh_down_ds = static_cast<const uint16_t*>(shared.down.scales);
    auto* sh_out_bf16 = static_cast<uint16_t*>(shared.out_bf16);
    dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
        CUDA_CHECK(pdl_launch(moe_down_shared_s8tc_kernel<k_fmt, k_ev>, grid, dim3(k_warps * 32), 0,
                              stream, policy.pdl, s.wl, s.inter_qs, s.inter_ds, wts, w, m,
                              shape.hidden, shape.inter, s.part_f32, s.sh_inter_qs, s.sh_inter_ds,
                              sh_down_qs, sh_down_ds, shared.inter(), sh_out_bf16));
    });
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_slots_fmt(const S8tcScratch& s, int m, const float* wts, const uint8_t* w,
                                const LaunchPolicy& policy, const Shape& shape,
                                cudaStream_t stream) {
    const int max_active = std::min(m * shape.top_k, shape.experts);
    constexpr int k_warps = 4;
    constexpr int k_rows_per_cta = k_warps * 16;
    const int n_tiles = (shape.hidden + k_rows_per_cta - 1) / k_rows_per_cta;
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(max_active));
    dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
        if (m > 8) {
            CUDA_CHECK(pdl_launch(moe_down_s8tc_persistent_kernel<k_fmt, 2, k_warps, k_ev>, grid,
                                  dim3(k_warps * 32), 0, stream, policy.pdl, s.wl, s.inter_qs,
                                  s.inter_ds, wts, w, shape.hidden, shape.inter, s.part_f32));
        } else {
            CUDA_CHECK(pdl_launch(moe_down_s8tc_persistent_kernel<k_fmt, 1, k_warps, k_ev>, grid,
                                  dim3(k_warps * 32), 0, stream, policy.pdl, s.wl, s.inter_qs,
                                  s.inter_ds, wts, w, shape.hidden, shape.inter, s.part_f32));
        }
    });
}

void launch_down_reduce(const float* part_f32, const int32_t* idx, int m, const float* conv_w,
                        float* conv_state, float* out_f32, float* conv_hist_f32,
                        const uint8_t* active_tree_mask, const LaunchPolicy& policy, bool use_tree,
                        const Shape& shape, cudaStream_t stream) {
    const int n_tiles = down_tiles(shape.hidden);
    const unsigned gy = static_cast<unsigned>(conv_w == nullptr ? ((m + k_max_m - 1) / k_max_m) : 1);
    dispatch_bool(use_tree, [&](auto tree_c) {
        constexpr bool k_tr = std::decay_t<decltype(tree_c)>::value;
        CUDA_CHECK(pdl_launch(s8tc_down_reduce_kernel<k_tr>,
                              dim3(static_cast<unsigned>(n_tiles), gy), dim3(128), 0, stream,
                              policy.pdl, part_f32, idx, m, shape.hidden, shape.top_k, conv_w,
                              conv_state, out_f32, conv_hist_f32, active_tree_mask));
    });
}

template <ExpertFormat k_fmt>
void launch_down_s8tc_fmt(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                          const uint8_t* w, const float* conv_w, float* conv_state, float* out_f32,
                          float* conv_hist_f32, const uint8_t* active_tree_mask,
                          const Workspace& ws, const LaunchPolicy& policy, bool use_tree,
                          const Shape& shape, cudaStream_t stream) {
    if (m == 1) {
        const int n_tiles = down_tiles(shape.hidden);
        const std::size_t split_u_bytes = decode_split_u_bytes(shape.hidden);
        const std::size_t cnt_need = static_cast<std::size_t>(n_tiles) * sizeof(uint32_t);
        const bool has_cnt = (ws.counters != nullptr) && (ws.counter_bytes >= cnt_need);
        const int eff_sms = policy.sms > 0 ? policy.sms : 128;
        const int n_sb = shape.inter >> 8;
        const bool split_k = (shape.top_k >= 2) && (shape.top_k <= 8) && (n_sb >= 2) &&
                             (n_tiles < eff_sms * 2);
        const bool split_u = !split_k && (shape.top_k > 8) && (n_tiles < eff_sms * 2) && has_cnt &&
                             (ws.scratch != nullptr) && (ws.scratch_bytes >= split_u_bytes);
        const std::size_t dyn_smem =
            split_k ? (16u * static_cast<std::size_t>((n_sb + 1) >> 1) * 8u * 40u)
                    : (8u * static_cast<std::size_t>(shape.inter >> 5) * 40u);
        float* split_p = split_u ? static_cast<float*>(ws.scratch) : nullptr;
        dispatch_evict(policy.l2_evict_first, [&](auto evict_c) {
            constexpr l2::Evict k_ev = std::decay_t<decltype(evict_c)>::value;
            if (split_k) {
                constexpr auto k_fn = moe_down_s8tc_m1_kernel<k_fmt, false, true, k_ev>;
                if (dyn_smem > 0) set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(n_tiles), 1u), dim3(512),
                                      dyn_smem, stream, policy.pdl, act_bf16, idx, wts, w,
                                      shape.hidden, shape.inter, shape.top_k, conv_w, conv_state,
                                      out_f32, conv_hist_f32, nullptr, nullptr));
            } else if (split_u) {
                constexpr auto k_fn = moe_down_s8tc_m1_kernel<k_fmt, true, false, k_ev>;
                if (dyn_smem > 0) set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(n_tiles), 2u), dim3(256),
                                      dyn_smem, stream, policy.pdl, act_bf16, idx, wts, w,
                                      shape.hidden, shape.inter, shape.top_k, conv_w, conv_state,
                                      out_f32, conv_hist_f32, split_p, ws.counters));
            } else {
                constexpr auto k_fn = moe_down_s8tc_m1_kernel<k_fmt, false, false, k_ev>;
                if (dyn_smem > 0) set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(n_tiles), 1u), dim3(256),
                                      dyn_smem, stream, policy.pdl, act_bf16, idx, wts, w,
                                      shape.hidden, shape.inter, shape.top_k, conv_w, conv_state,
                                      out_f32, conv_hist_f32, split_p, ws.counters));
            }
        });
        return;
    }

    const S8tcScratch s = bind_s8tc_scratch(ws, m, shape);
    const int total_blks = m * shape.top_k * (shape.inter >> 5);
    const unsigned qgrid = static_cast<unsigned>(std::max(1, (total_blks + 63) / 64));
    CUDA_CHECK(pdl_launch(s8tc_prep_down_kernel, dim3(qgrid), dim3(256), 0, stream, policy.pdl,
                          act_bf16, idx, m, shape.inter, shape.top_k, s.inter_qs, s.inter_ds,
                          s.wl));
    launch_down_s8tc_slots_fmt<k_fmt>(s, m, wts, w, policy, shape, stream);
    launch_down_reduce(s.part_f32, idx, m, conv_w, conv_state, out_f32, conv_hist_f32,
                       active_tree_mask, policy, use_tree, shape, stream);
}

}  // namespace

bool supports_fused_s8tc_decode(const Expert& expert, int m, const Shape& shape) noexcept {
    if (expert.w13 == nullptr || expert.w2 == nullptr) return false;
    if (expert.w13_layout != ExpertLayout::s8tc_16x256 ||
        expert.w2_layout != ExpertLayout::s8tc_16x256) {
        return false;
    }
    return supports_s8tc_decode_shape(expert.w13_format, expert.w2_format, expert.gate_up, m,
                                      shape.hidden, shape.inter, shape.experts, shape.top_k,
                                      shape.act == MoeAct::swiglu);
}

bool supports_fused_s8tc_shared_decode(const Expert& expert, const SharedExpert& shared, int m,
                                       const Shape& shape) noexcept {
    if (m < 1 || m > k_max_decode_m) return false;
    if (expert.gate_up == GateUpLayout::nongated || shape.act != MoeAct::swiglu) return false;
    if (shape.hidden <= 0 || shape.inter <= 0 || shape.experts <= 0 || shape.top_k <= 0) {
        return false;
    }
    if ((shape.hidden % 256) != 0 || (shape.inter % 32) != 0 ||
        m * shape.top_k > k_s8tc_m1_max_slots) {
        return false;
    }
    if (expert.w13 == nullptr || expert.w2 == nullptr) return false;
    if (expert.w13_layout != ExpertLayout::s8tc_16x256 ||
        expert.w2_layout != ExpertLayout::s8tc_16x256) {
        return false;
    }
    if (!supports_moe_s8tc_gate_up(expert.w13_format, expert.gate_up, shape.inter, shape.hidden) ||
        !supports_moe_s8tc(expert.w2_format, shape.hidden, shape.inter)) {
        return false;
    }
    const int shared_inter = shared.inter();
    if (shared_inter <= 0 || (shared_inter % 32) != 0) return false;
    if (shared.gate.rows != shared_inter || shared.gate.cols != shape.hidden) return false;
    if (shared.up.rows != shared_inter || shared.up.cols != shape.hidden) return false;
    if (shared.down.rows != shape.hidden || shared.down.cols != shared_inter) return false;
    return is_split_q8_0_weight(shared.gate) && is_split_q8_0_weight(shared.up) &&
           is_split_q8_0_weight(shared.down);
}

const float* up_down_s8tc_slots(const uint16_t* x_bf16, int m, const int32_t* idx,
                                const float* wts, const Expert& expert, const Workspace& ws,
                                const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                                const float2* delta_gu, const int32_t* x_q8_qs,
                                const float* x_q8_ds, const SharedExpert* shared) {
    SEPPIA_CHECK(shared != nullptr ? supports_fused_s8tc_shared_decode(expert, *shared, m, shape)
                                   : supports_fused_s8tc_decode(expert, m, shape),
                 "moe::up_down_s8tc_slots: unsupported format, layout, or shape");
    const bool has_x_q8 = (x_q8_qs != nullptr && x_q8_ds != nullptr);
    SEPPIA_CHECK((has_x_q8 || x_bf16 != nullptr) && idx != nullptr && wts != nullptr,
                 "moe::up_down_s8tc_slots: null argument");
    SEPPIA_CHECK(shared == nullptr || shared->out_bf16 != nullptr,
                 "moe::up_down_s8tc_slots: null shared output");

    const S8tcScratch s = bind_s8tc_scratch(ws, m, shape, shared ? shared->inter() : 0);
    const auto* w2 = static_cast<const uint8_t*>(expert.w2);
    const uint32_t* x_qs = has_x_q8 ? reinterpret_cast<const uint32_t*>(x_q8_qs) : s.x_qs;
    const float2* x_ds = has_x_q8 ? reinterpret_cast<const float2*>(x_q8_ds) : s.x_ds;

    if (shared != nullptr) {
        detail::up_s8tc_shared_emit_q8(s, x_bf16, idx, m, expert, *shared, policy, shape, delta_gu,
                                       x_qs, x_ds, has_x_q8, stream);
        dispatch_moe_s8tc_fmt(expert.w2_format, [&](auto fmt_tag) {
            launch_down_s8tc_shared_fmt<std::decay_t<decltype(fmt_tag)>::value>(
                s, m, wts, w2, *shared, policy, shape, stream);
        });
        return s.part_f32;
    }

    detail::up_s8tc_fused_emit_q8(s, x_bf16, idx, m, expert, policy, shape, delta_gu, x_qs, x_ds,
                                  has_x_q8, stream);
    dispatch_moe_s8tc_fmt(expert.w2_format, [&](auto fmt_tag) {
        launch_down_s8tc_slots_fmt<std::decay_t<decltype(fmt_tag)>::value>(s, m, wts, w2, policy,
                                                                           shape, stream);
    });
    return s.part_f32;
}

void up_down_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                  float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
                  const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape,
                  const float2* delta_gu, const int32_t* x_q8_qs, const float* x_q8_ds) {
    SEPPIA_CHECK(out_f32 != nullptr, "moe::up_down_s8tc: null output");
    SEPPIA_CHECK(conv_w == nullptr || m <= k_max_decode_m, "moe::up_down_s8tc: conv_w requires m <= 8");
    SEPPIA_CHECK((conv_w == nullptr) == (conv_state == nullptr),
                 "moe::up_down_s8tc: conv_w and conv_state must both be null or both non-null");
    SEPPIA_CHECK(conv_w != nullptr || conv_hist_f32 == nullptr,
                 "moe::up_down_s8tc: conv_hist_f32 requires conv_w");
    const float* part_f32 = up_down_s8tc_slots(x_bf16, m, idx, wts, expert, ws, policy, stream,
                                               shape, delta_gu, x_q8_qs, x_q8_ds);
    const bool use_tree = tree_mask != nullptr && m > 1;
    launch_down_reduce(part_f32, idx, m, conv_w, conv_state, out_f32, conv_hist_f32,
                       use_tree ? tree_mask : nullptr, policy, use_tree, shape, stream);
}

namespace detail {

void launch_quantize_q8_mma_u4(const uint16_t* act, int nslots, int inter, uint32_t* q8_qs,
                               float2* q8_ds, bool enable_pdl, cudaStream_t stream) {
    const std::size_t total_blks = static_cast<std::size_t>(nslots) * (inter >> 5);
    const unsigned qgrid = static_cast<unsigned>((total_blks + 31u) / 32u);
    CUDA_CHECK(pdl_launch(quantize_q8_mma_u4_rt_kernel, dim3(qgrid), dim3(128), 0, stream,
                          enable_pdl, act, nslots, inter, q8_qs, q8_ds));
}

void down_s8tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    SEPPIA_CHECK(supports_moe_s8tc(expert.w2_format, shape.hidden, shape.inter),
                 "moe::down(s8tc): unsupported format or shape");
    SEPPIA_CHECK(m * shape.top_k <= k_s8tc_m1_max_slots, "moe::down(s8tc): m * top_k exceeds 64");
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    const bool use_tree = tree_mask != nullptr && m > 1;
    const uint8_t* active_tree = use_tree ? tree_mask : nullptr;
    dispatch_moe_s8tc_fmt(expert.w2_format, [&](auto fmt_tag) {
        launch_down_s8tc_fmt<std::decay_t<decltype(fmt_tag)>::value>(
            act_bf16, m, idx, wts, w, conv_w, conv_state, out_f32, conv_hist_f32, active_tree, ws,
            policy, use_tree, shape, stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::moe
