#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/moe/s8tc_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <bool Wide>
__global__ void __launch_bounds__(256)
s8tc_prep_up_kernel(const uint16_t* __restrict__ x_bf16, const int32_t* __restrict__ idx, int m,
                    int hidden, int top_k, uint32_t* __restrict__ x_qs, float2* __restrict__ x_ds,
                    S8tcWorklist* __restrict__ wl) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int total_blks = m * (hidden >> 5);
    const int gtid = bid * 256 + tid;
    const int blk = gtid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);

    pdl_wait();
    if constexpr (Wide) {
        __shared__ int s_e[k_s8tc_max_slots];
        __shared__ int s_rep_cnt[k_s8tc_max_slots];
        __shared__ int s_start[k_s8tc_max_slots];
        if (bid == 0) {
            build_s8tc_worklist_cta256(idx, m * top_k, top_k, s_e, s_rep_cnt, s_start, wl);
        }
    } else {
        __shared__ int s_uexp[k_s8tc_m1_max_slots];
        __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
        __shared__ int s_nuniq;
        if (bid == 0 && (tid >> 5) == 0) {
            build_s8tc_worklist_warp0(idx, m * top_k, top_k, s_uexp, s_umask, &s_nuniq, wl,
                                      nullptr);
        }
    }
    if (blk < total_blks) {
        quantize_block32_q8(x_bf16 + static_cast<std::size_t>(blk) * 32u, t, gmask,
                            x_qs + static_cast<std::size_t>(blk) * 8u, x_ds + blk);
    }
    pdl_trigger();
}

template <bool k_softcap>
__device__ __forceinline__ void store_up_slot_val(uint64_t mask, int mi, int top_k, int inter,
                                                  int out_col, float g_val, float u_val,
                                                  uint16_t* __restrict__ out,
                                                  const float2* __restrict__ delta_gu,
                                                  float swiglu_limit) {
    const int sl_lo = mi * top_k;
    const uint64_t tok_mask = (top_k >= 64) ? mask : ((mask >> sl_lo) & ((1ull << top_k) - 1ull));
    if (tok_mask == 0ull) return;
    if (delta_gu == nullptr) {
        const uint16_t bits =
            f32_to_bf16_bits(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit));
        uint64_t rem = tok_mask;
        while (rem != 0ull) {
            const int k = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            out[static_cast<std::size_t>(sl_lo + k) * inter + out_col] = bits;
        }
    } else {
        uint64_t rem = tok_mask;
        while (rem != 0ull) {
            const int k = __ffsll(static_cast<long long>(rem)) - 1;
            rem &= rem - 1ull;
            const std::size_t oi = static_cast<std::size_t>(sl_lo + k) * inter + out_col;
            const float2 dg = delta_gu[oi];
            out[oi] = f32_to_bf16_bits(
                swiglu_act<k_softcap>(g_val + dg.x, u_val + dg.y, swiglu_limit));
        }
    }
}

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_up_s8tc_m1_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, int hidden, int inter, int top_k,
                      uint16_t* __restrict__ out, const float2* __restrict__ delta_gu,
                      float swiglu_limit) {
    constexpr int k_warps = 8;
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    static_assert(k_max_decode_m <= 8);

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    __shared__ int uexp[k_s8tc_m1_max_slots];
    __shared__ uint64_t umask[k_s8tc_m1_max_slots];
    __shared__ int nuniq;
    __shared__ float s_red_g[k_split ? 4 : 8][16];
    __shared__ float s_red_u[k_split ? 4 : 1][k_split ? 16 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_blks = hidden >> 5;

    auto* q_qs = reinterpret_cast<uint32_t*>(dyn_smem);
    auto* q_ds = reinterpret_cast<float2*>(dyn_smem + static_cast<std::size_t>(n_blks) * 32u);

    pdl_wait();
    if (warp == 0) {
        compact_unique_any_experts_warp0(idx, nullptr, top_k, uexp, umask, nullptr, &nuniq);
    }
    {
        const int grp = tid >> 2;
        const uint32_t gmask = 0xFu << (lane & ~3);
        for (int b = grp; b < n_blks; b += k_warps * 8) {
            quantize_block32_q8(x + b * 32, gth, gmask, q_qs + static_cast<std::size_t>(b) * 8u,
                                q_ds + b);
        }
    }
    __syncthreads();

    const int u_count = nuniq;
    const int n_row_tiles = k_split ? (inter >> 4) : (inter >> 3);
    const int total_tasks = u_count * n_row_tiles;
    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(2 * inter) >> 4;

    auto load_b = [&](int blk, uint32_t& b0, uint32_t& b1) {
        if (gid == 0) {
            const std::size_t off = static_cast<std::size_t>(blk) * 8u;
            b0 = q_qs[off + gth];
            b1 = q_qs[off + 4 + gth];
        }
    };
    auto load_ds = [&](int blk, float2& xd0, float2&) { xd0 = q_ds[blk]; };

#pragma unroll 1
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int t_row = task - u * n_row_tiles;
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t base_strip = static_cast<std::size_t>(e) * exp_strips + t_row;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (k_split) {
            const bool is_up = (warp >= 4);
            const int kw = warp & 3;
            const std::size_t strip_idx =
                base_strip + (is_up ? static_cast<std::size_t>(n_row_tiles) : 0u);
            const uint8_t* w_p = w + strip_idx * strip_bytes;
            s8tc_mma_strip<k_fmt, true, E>(w_p, kw, 4, n_sb, lane, gid, load_b, load_ds, acc);
            if (gth == 0) {
                if (!is_up) {
                    s_red_g[kw][gid] = acc[0];
                    s_red_g[kw][gid + 8] = acc[2];
                } else {
                    s_red_u[kw][gid] = acc[0];
                    s_red_u[kw][gid + 8] = acc[2];
                }
            }
        } else {
            const uint8_t* w_g = w + base_strip * strip_bytes;
            s8tc_mma_strip<k_fmt, true, E>(w_g, warp, k_warps, n_sb, lane, gid, load_b, load_ds,
                                           acc);
            if (gth == 0) {
                s_red_g[warp][gid] = acc[0];
                s_red_g[warp][gid + 8] = acc[2];
            }
        }
        __syncthreads();

        constexpr int k_out_ch = k_split ? 16 : 8;
        if (tid < k_out_ch) {
            float g_val = 0.0f;
            float u_val = 0.0f;
            if constexpr (k_split) {
#pragma unroll
                for (int wp = 0; wp < 4; ++wp) {
                    g_val += s_red_g[wp][tid];
                    u_val += s_red_u[wp][tid];
                }
            } else {
#pragma unroll
                for (int wp = 0; wp < k_warps; ++wp) {
                    g_val += s_red_g[wp][2 * tid];
                    u_val += s_red_g[wp][2 * tid + 1];
                }
            }
            store_up_slot_val<k_softcap>(mask, 0, top_k, inter, t_row * k_out_ch + tid, g_val,
                                         u_val, out, delta_gu, swiglu_limit);
        }
        if (task + static_cast<int>(gridDim.x) < total_tasks) __syncthreads();
    }
    pdl_trigger();
}

__device__ __forceinline__ void build_s8tc_wl_warp0_fused(
    const int32_t* __restrict__ idx, int nslots, int top_k, int* s_uexp, uint64_t* s_umask,
    int* s_exp_start, int* s_nuniq, S8tcWorklist* wl_global) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lo = lane < nslots ? pdl_load_gpu_relaxed_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_gpu_relaxed_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        s_uexp[u] = lo;
        s_umask[u] = static_cast<uint64_t>(m_lo);
    }
    int uc = n_lo;
    if (nslots > 32) {
        __syncwarp();
        const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
        const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
        int matched_u = -1;
        if (first_hi_local) {
            for (int u = 0; u < n_lo; ++u) {
                if (s_uexp[u] == hi) {
                    matched_u = u;
                    break;
                }
            }
            if (matched_u >= 0) s_umask[matched_u] |= (static_cast<uint64_t>(m_hi) << 32);
        }
        const bool first_hi = first_hi_local && (matched_u < 0);
        const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
        if (first_hi) {
            const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
            s_uexp[u] = hi;
            s_umask[u] = static_cast<uint64_t>(m_hi) << 32;
        }
        uc = n_lo + __popc(b_hi);
    }
    if (lane == 0) *s_nuniq = uc;
    __syncwarp();

    const int cnt_lo = (lane < uc) ? __popcll(s_umask[lane]) : 0;
    const int cnt_hi = (lane + 32 < uc) ? __popcll(s_umask[lane + 32]) : 0;
    int scan_lo = cnt_lo;
    int scan_hi = cnt_hi;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xFFFFFFFFu, scan_lo, off);
        if (lane >= off) scan_lo += a;
        if (uc > 32) {
            const int b = __shfl_up_sync(0xFFFFFFFFu, scan_hi, off);
            if (lane >= off) scan_hi += b;
        }
    }
    const int total_lo = __shfl_sync(0xFFFFFFFFu, scan_lo, 31);
    const int start_lo = scan_lo - cnt_lo;
    const int start_hi = total_lo + scan_hi - cnt_hi;
    if (lane < uc) s_exp_start[lane] = start_lo;
    if (lane + 32 < uc) s_exp_start[lane + 32] = start_hi;

    if (wl_global != nullptr) {
        auto scatter_u = [&](int u, int start, int cnt) {
            if (u >= uc) return;
            wl_global->uexp[u] = s_uexp[u];
            wl_global->exp_start[u] = start;
            wl_global->exp_cnt[u] = cnt;
            uint64_t rem = s_umask[u];
            int p = start;
            while (rem != 0ull) {
                const int sl = __ffsll(static_cast<long long>(rem)) - 1;
                rem &= rem - 1ull;
                wl_global->sorted_tok[p] = sl / top_k;
                wl_global->sorted_slot[p] = sl;
                ++p;
            }
        };
        scatter_u(lane, start_lo, cnt_lo);
        if (uc > 32) scatter_u(lane + 32, start_hi, cnt_hi);
        if (lane == 0) wl_global->n_active = uc;
    }
}

__global__ void __launch_bounds__(256)
s8tc_build_worklist_wide_kernel(const int32_t* __restrict__ idx, int nslots, int top_k,
                                S8tcWorklist* __restrict__ wl) {
    __shared__ int s_e[k_s8tc_max_slots];
    __shared__ int s_rep_cnt[k_s8tc_max_slots];
    __shared__ int s_start[k_s8tc_max_slots];
    pdl_wait();
    build_s8tc_worklist_cta256(idx, nslots, top_k, s_e, s_rep_cnt, s_start, wl);
    pdl_trigger();
}

template <ExpertFormat k_fmt, int BT, bool k_precompute_off, l2::Evict E>
__device__ __forceinline__ void moe_up_run_sb(const uint8_t* __restrict__ w_strip,
                                              const uint32_t* __restrict__ x_qs,
                                              const float2* __restrict__ x_ds, const int* s_tok,
                                              int m_chunk, int n_x_blks, int sb_begin, int sb_end,
                                              int lane, int gid, int gth, float (&acc)[BT][4]) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    static_assert(k_max_decode_m <= 8);
    const int t0 = 2 * gth;
    const int n_x_q = n_x_blks * 8;
    if constexpr (k_precompute_off) {
        static_assert(BT == 1);
        const int off_g0 = (gid < m_chunk) ? (s_tok[gid] * n_x_q + gth) : -1;
        const int off_00 = (t0 < m_chunk) ? (s_tok[t0] * n_x_blks) : -1;
        const int off_10 = (t0 + 1 < m_chunk) ? (s_tok[t0 + 1] * n_x_blks) : -1;
        auto load_b = [&](int, int xb, uint32_t& b0, uint32_t& b1) {
            if (off_g0 >= 0) {
                const int idx_q = off_g0 + xb * 8;
                b0 = x_qs[idx_q];
                b1 = x_qs[idx_q + 4];
            }
        };
        auto load_ds = [&](int, int xb, float2& xd0, float2& xd1) {
            xd0 = (off_00 >= 0) ? x_ds[off_00 + xb] : make_float2(0.0f, 0.0f);
            xd1 = (off_10 >= 0) ? x_ds[off_10 + xb] : make_float2(0.0f, 0.0f);
        };
#pragma unroll 1
        for (int sb = sb_begin; sb < sb_end; ++sb) {
            s8tc_mma_tile_sb_bt<k_fmt, false, 1, E>(
                w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                load_ds, acc);
        }
    } else {
        auto load_b = [&](int bt, int xb, uint32_t& b0, uint32_t& b1) {
            const int mi = bt * 8 + gid;
            if (mi < m_chunk) {
                const int idx_q = s_tok[mi] * n_x_q + xb * 8 + gth;
                b0 = x_qs[idx_q];
                b1 = x_qs[idx_q + 4];
            }
        };
        auto load_ds = [&](int bt, int xb, float2& xd0, float2& xd1) {
            const int m0 = bt * 8 + t0;
            xd0 = (m0 < m_chunk) ? x_ds[s_tok[m0] * n_x_blks + xb] : make_float2(0.0f, 0.0f);
            xd1 =
                (m0 + 1 < m_chunk) ? x_ds[s_tok[m0 + 1] * n_x_blks + xb] : make_float2(0.0f, 0.0f);
        };
#pragma unroll 1
        for (int sb = sb_begin; sb < sb_end; ++sb) {
            s8tc_mma_tile_sb_bt<k_fmt, false, BT, E>(
                w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                load_ds, acc);
        }
    }
}

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, bool k_emit_q8, bool k_fuse_wl,
          int MaxBT, int KWarps, l2::Evict E>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(KWarps * 128, (KWarps == 4) ? 1 : ((MaxBT == 2) ? 2 : 3))
#else
__global__ void __launch_bounds__(KWarps * 128, (KWarps == 4) ? 2 : 3)
#endif
moe_up_s8tc_persistent_kernel(S8tcWorklist* __restrict__ wl, const int32_t* __restrict__ idx,
                              int nslots, int top_k, const uint32_t* __restrict__ x_qs,
                              const float2* __restrict__ x_ds, const uint8_t* __restrict__ w,
                              int hidden, int inter, uint16_t* __restrict__ out_bf16,
                              uint32_t* __restrict__ inter_qs, float2* __restrict__ inter_ds,
                              const float2* __restrict__ delta_gu, float swiglu_limit) {
    static_assert(MaxBT == 1 || MaxBT == 2);
    static_assert(KWarps == 2 || (KWarps == 4 && MaxBT == 1));
    static_assert(!k_fuse_wl || MaxBT == 1);
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    static_assert(k_max_decode_m <= 8);

    __shared__ int s_tok[MaxBT * 8];
    __shared__ int s_slot[MaxBT * 8];
    __shared__ float s_g[KWarps][8][32];
    __shared__ float s_u[KWarps][8][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    int cnt = 0;
    int e = 0;
    int start = 0;
    uint64_t fused_mask = 0ull;

    if constexpr (!k_fuse_wl) {
        (void)idx;
        (void)nslots;
        (void)top_k;
        if (u >= pdl_load_gpu_relaxed_i32(&wl->n_active)) {
            pdl_trigger();
            return;
        }
        cnt = pdl_load_gpu_relaxed_i32(&wl->exp_cnt[u]);
        if (cnt <= 0) {
            pdl_trigger();
            return;
        }
        e = pdl_load_gpu_relaxed_i32(&wl->uexp[u]);
        start = pdl_load_gpu_relaxed_i32(&wl->exp_start[u]);
    } else {
        __shared__ int s_uexp[k_s8tc_m1_max_slots];
        __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
        __shared__ int s_exp_start[k_s8tc_m1_max_slots];
        __shared__ int s_nuniq;
        if (wid == 0) {
            build_s8tc_wl_warp0_fused(idx, nslots, top_k, s_uexp, s_umask, s_exp_start, &s_nuniq,
                                      (blk == 0 && u == 0) ? wl : nullptr);
        }
        __syncthreads();
        if (u >= s_nuniq) {
            pdl_trigger();
            return;
        }
        e = s_uexp[u];
        start = s_exp_start[u];
        fused_mask = s_umask[u];
        cnt = __popcll(fused_mask);
        if (cnt <= 0) {
            pdl_trigger();
            return;
        }
    }

    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int n_x_blks = hidden >> 5;
    const int wid_k = wid >> 2;
    const int wid_r = k_split ? (wid & 1) : (wid & 3);
    const int wid_gu = k_split ? ((wid >> 1) & 1) : 0;

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(2 * inter) >> 4;
    const std::size_t base_strip =
        static_cast<std::size_t>(e) * exp_strips +
        (k_split ? (static_cast<std::size_t>(blk * 2 + wid_r) +
                    (wid_gu ? static_cast<std::size_t>(inter >> 4) : std::size_t{0}))
                 : static_cast<std::size_t>(blk * 4 + wid_r));
    const uint8_t* w_strip = w + base_strip * strip_bytes;

    int sb_begin = 0;
    int sb_end = 0;
    if constexpr (KWarps == 4) {
        sb_begin = (wid_k * n_sb) >> 2;
        sb_end = ((wid_k + 1) * n_sb) >> 2;
    } else {
        const int sb_mid = (n_sb + 1) >> 1;
        sb_begin = (wid_k == 0) ? 0 : sb_mid;
        sb_end = (wid_k == 0) ? sb_mid : n_sb;
    }
    const bool warp_valid =
        (k_emit_q8 || (blk * 32 + (k_split ? wid_r * 16 : wid_r * 8) < inter)) &&
        (sb_begin < sb_end);

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += MaxBT * 8) {
        const int m_chunk = min(MaxBT * 8, cnt - chunk);
        const bool has_bt1 = (MaxBT == 2) && (m_chunk > 8);
        if constexpr (!k_fuse_wl) {
            if (tid < m_chunk) {
                const int pos = start + chunk + tid;
                s_tok[tid] = pdl_load_gpu_relaxed_i32(&wl->sorted_tok[pos]);
                if (!k_emit_q8 || delta_gu != nullptr) {
                    s_slot[tid] = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[pos]);
                }
            }
        } else {
            if (tid < 64) {
                if (((fused_mask >> tid) & 1ull) != 0ull) {
                    const int rank = __popcll(fused_mask & ((1ull << tid) - 1ull));
                    if (rank >= chunk && rank < chunk + 8) {
                        s_tok[rank - chunk] = tid / top_k;
                        if (!k_emit_q8 || delta_gu != nullptr) s_slot[rank - chunk] = tid;
                    }
                }
            }
        }
        __syncthreads();

        float acc[MaxBT][4];
#pragma unroll
        for (int bt = 0; bt < MaxBT; ++bt) {
            acc[bt][0] = 0.0f;
            acc[bt][1] = 0.0f;
            acc[bt][2] = 0.0f;
            acc[bt][3] = 0.0f;
        }
        if (warp_valid) {
            if constexpr (MaxBT == 2) {
                if (has_bt1) {
                    moe_up_run_sb<k_fmt, 2, false, E>(w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks,
                                                      sb_begin, sb_end, lane, gid, gth, acc);
                } else {
                    constexpr bool k_bt1_pre = (k_fmt != ExpertFormat::q4_k);
                    moe_up_run_sb<k_fmt, 1, k_bt1_pre, E>(
                        w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks, sb_begin, sb_end, lane, gid,
                        gth, reinterpret_cast<float (&)[1][4]>(acc[0]));
                }
            } else {
                constexpr bool k_bt1_pre = (k_fmt != ExpertFormat::q4_k || KWarps == 2);
                moe_up_run_sb<k_fmt, 1, k_bt1_pre, E>(w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks,
                                                      sb_begin, sb_end, lane, gid, gth, acc);
            }
        }

        const int col = blk * 32 + lane;
#pragma unroll
        for (int bt = 0; bt < MaxBT; ++bt) {
            if constexpr (MaxBT > 1) {
                if (bt > 0 && !has_bt1) break;
                if (bt > 0) __syncthreads();
            }
            const int m_base = bt * 8;
            const int m_bt = min(8, m_chunk - m_base);
            {
                const int t0 = 2 * gth;
                const int t1 = t0 + 1;
                if constexpr (k_split) {
                    float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
                    const int lr0 = wid_r * 16 + gid;
                    const int lr1 = lr0 + 8;
                    if (t0 < m_bt) {
                        dst_sm[t0][lr0] = acc[bt][0];
                        dst_sm[t0][lr1] = acc[bt][2];
                    }
                    if (t1 < m_bt) {
                        dst_sm[t1][lr0] = acc[bt][1];
                        dst_sm[t1][lr1] = acc[bt][3];
                    }
                } else {
                    float (*dst_sm)[32] = ((gid & 1) != 0) ? s_u[wid_k] : s_g[wid_k];
                    const int lr0 = wid_r * 8 + (gid >> 1);
                    const int lr1 = lr0 + 4;
                    if (t0 < m_bt) {
                        dst_sm[t0][lr0] = acc[bt][0];
                        dst_sm[t0][lr1] = acc[bt][2];
                    }
                    if (t1 < m_bt) {
                        dst_sm[t1][lr0] = acc[bt][1];
                        dst_sm[t1][lr1] = acc[bt][3];
                    }
                }
            }
            __syncthreads();

            if (wid < m_bt && (k_emit_q8 || col < inter)) {
                float g_val = s_g[0][wid][lane] + s_g[1][wid][lane];
                float u_val = s_u[0][wid][lane] + s_u[1][wid][lane];
                if constexpr (KWarps == 4) {
                    g_val += s_g[2][wid][lane] + s_g[3][wid][lane];
                    u_val += s_u[2][wid][lane] + s_u[3][wid][lane];
                }
                if (delta_gu != nullptr) {
                    const std::size_t oi =
                        static_cast<std::size_t>(s_slot[m_base + wid]) * inter + col;
                    const float2 dg = delta_gu[oi];
                    g_val += dg.x;
                    u_val += dg.y;
                }
                const float v = round_bf16(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit));
                if constexpr (k_emit_q8) {
                    (void)out_bf16;
                    const float amax = warp_reduce_max(fabsf(v));
                    const float d = amax * (1.0f / 127.0f);
                    const float inv_d = (amax >= 1e-30f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
                    const int q =
                        (amax >= 1e-30f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
                    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
                    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
                    const std::size_t pos_blk =
                        static_cast<std::size_t>(start + chunk + m_base + wid) * (inter >> 5) + blk;
                    if ((lane & 3) == 0) {
                        inter_qs[pos_blk * 8u + (lane >> 2)] =
                            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    }
                    int sum_q = q;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
                    }
                    if (lane == 0) {
                        inter_ds[pos_blk] = make_float2(d, d * static_cast<float>(sum_q));
                    }
                } else {
                    (void)inter_qs;
                    (void)inter_ds;
                    const std::size_t oi =
                        static_cast<std::size_t>(s_slot[m_base + wid]) * inter + col;
                    out_bf16[oi] = f32_to_bf16_bits(v);
                }
            }
        }
        if (chunk + MaxBT * 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
s8tc_quantize_x_q8_kernel(const uint16_t* __restrict__ x_bf16, int m, int hidden,
                          uint32_t* __restrict__ x_qs, float2* __restrict__ x_ds) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total_blks = m * (hidden >> 5);
    const int blk = (static_cast<int>(blockIdx.x) * 256 + tid) >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    if (blk < total_blks) {
        quantize_block32_q8(x_bf16 + static_cast<std::size_t>(blk) * 32u, t, gmask,
                            x_qs + static_cast<std::size_t>(blk) * 8u, x_ds + blk);
    }
    pdl_trigger();
}

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, int KWarps, l2::Evict E>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(KWarps * 128, (KWarps == 4) ? 1 : 3)
#else
__global__ void __launch_bounds__(KWarps * 128, (KWarps == 4) ? 2 : 3)
#endif
moe_up_shared_s8tc_kernel(S8tcWorklist* __restrict__ wl, const int32_t* __restrict__ idx, int m,
                          int nslots, int top_k, const uint32_t* __restrict__ x_qs,
                          const float2* __restrict__ x_ds, const uint8_t* __restrict__ w,
                          int hidden, int inter, uint32_t* __restrict__ inter_qs,
                          float2* __restrict__ inter_ds, const float2* __restrict__ delta_gu,
                          float swiglu_limit, const uint8_t* __restrict__ sh_gate_qs,
                          const uint16_t* __restrict__ sh_gate_ds,
                          const uint8_t* __restrict__ sh_up_qs,
                          const uint16_t* __restrict__ sh_up_ds, int shared_inter,
                          uint32_t* __restrict__ sh_inter_qs, float2* __restrict__ sh_inter_ds) {
    static_assert(KWarps == 2 || KWarps == 4);
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);
    static_assert(k_max_decode_m <= 8);

    __shared__ int s_tok[8];
    __shared__ int s_slot[8];
    __shared__ float s_g[KWarps][8][32];
    __shared__ float s_u[KWarps][8][32];

    const int blk = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_x_blks = hidden >> 5;

    pdl_wait();
    if (by == 0) {
        const int sh_blks = shared_inter >> 5;
        if (blk >= sh_blks) {
            pdl_trigger();
            return;
        }
        const uint64_t pol = l2::policy<E>();
        constexpr int k_ch_per_warp = (KWarps == 4) ? 2 : 4;
#pragma unroll 1
        for (int cl = 0; cl < k_ch_per_warp; ++cl) {
            const int ch = wid * k_ch_per_warp + cl;
            const int row = blk * 32 + ch;
            const std::size_t row_q_off = static_cast<std::size_t>(row) * hidden;
            const std::size_t row_d_off = static_cast<std::size_t>(row) * n_x_blks;
#pragma unroll 1
            for (int m0 = 0; m0 < m; m0 += 2) {
                const bool has1 = (m0 + 1) < m;
                float g0 = 0.0f;
                float g1 = 0.0f;
                float u0 = 0.0f;
                float u1 = 0.0f;
#pragma unroll 1
                for (int kb = lane; kb < n_x_blks; kb += 32) {
                    const uint4 gq0 = l2::ld_stream<E>(sh_gate_qs + row_q_off + kb * 32, pol);
                    const uint4 gq1 = l2::ld_stream<E>(sh_gate_qs + row_q_off + kb * 32 + 16, pol);
                    const float gd = quant_f16_to_f32(ld_ro_weight_u16(sh_gate_ds + row_d_off + kb));
                    const std::size_t xb0 = static_cast<std::size_t>(m0) * n_x_blks + kb;
                    const uint4 xq00 = pdl_load_gpu_relaxed_u4(x_qs + xb0 * 8u);
                    const uint4 xq01 = pdl_load_gpu_relaxed_u4(x_qs + xb0 * 8u + 4u);
                    const float xd0 = pdl_load_gpu_relaxed_f32(&x_ds[xb0].x);
                    g0 = fmaf(gd * xd0, static_cast<float>(dp4a_u4(gq0, xq00) + dp4a_u4(gq1, xq01)),
                              g0);
                    const uint4 uq0 = l2::ld_stream<E>(sh_up_qs + row_q_off + kb * 32, pol);
                    const uint4 uq1 = l2::ld_stream<E>(sh_up_qs + row_q_off + kb * 32 + 16, pol);
                    const float ud = quant_f16_to_f32(ld_ro_weight_u16(sh_up_ds + row_d_off + kb));
                    u0 = fmaf(ud * xd0, static_cast<float>(dp4a_u4(uq0, xq00) + dp4a_u4(uq1, xq01)),
                              u0);
                    if (has1) {
                        const std::size_t xb1 = static_cast<std::size_t>(m0 + 1) * n_x_blks + kb;
                        const uint4 xq10 = pdl_load_gpu_relaxed_u4(x_qs + xb1 * 8u);
                        const uint4 xq11 = pdl_load_gpu_relaxed_u4(x_qs + xb1 * 8u + 4u);
                        const float xd1 = pdl_load_gpu_relaxed_f32(&x_ds[xb1].x);
                        g1 = fmaf(gd * xd1,
                                  static_cast<float>(dp4a_u4(gq0, xq10) + dp4a_u4(gq1, xq11)), g1);
                        u1 = fmaf(ud * xd1,
                                  static_cast<float>(dp4a_u4(uq0, xq10) + dp4a_u4(uq1, xq11)), u1);
                    }
                }
                {
                    const float gv0 = warp_reduce_sum(g0);
                    const float uv0 = warp_reduce_sum(u0);
                    if (lane == 0) {
                        const float sig = 1.0f / (1.0f + expf(-gv0));
                        s_g[0][m0][ch] = round_bf16((gv0 * sig) * uv0);
                    }
                }
                if (has1) {
                    const float gv1 = warp_reduce_sum(g1);
                    const float uv1 = warp_reduce_sum(u1);
                    if (lane == 0) {
                        const float sig = 1.0f / (1.0f + expf(-gv1));
                        s_g[0][m0 + 1][ch] = round_bf16((gv1 * sig) * uv1);
                    }
                }
            }
        }
        __syncthreads();
        if (wid < m) {
            const float v = s_g[0][wid][lane];
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax >= 1e-30f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const int q = (amax >= 1e-30f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
            const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
            const std::size_t dst_blk = static_cast<std::size_t>(wid) * sh_blks + blk;
            if ((lane & 3) == 0) {
                sh_inter_qs[dst_blk * 8u + (lane >> 2)] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            int sum_q = q;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            }
            if (lane == 0) {
                sh_inter_ds[dst_blk] = make_float2(d, d * static_cast<float>(sum_q));
            }
        }
        pdl_trigger();
        return;
    }

    const int u = by - 1;
    if (blk >= (inter >> 5)) {
        pdl_trigger();
        return;
    }

    __shared__ int s_uexp[k_s8tc_m1_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
    __shared__ int s_exp_start[k_s8tc_m1_max_slots];
    __shared__ int s_nuniq;
    __shared__ uint64_t s_fused_mask;

    if (wid == 0) {
        build_s8tc_wl_warp0_fused(idx, nslots, top_k, s_uexp, s_umask, s_exp_start, &s_nuniq,
                                  (blk == 0 && u == 0) ? wl : nullptr);
    }
    __syncthreads();
    if (u >= s_nuniq) {
        pdl_trigger();
        return;
    }
    const int e = s_uexp[u];
    const int start = s_exp_start[u];
    const uint64_t m_u = s_umask[u];
    if (tid == 0) s_fused_mask = m_u;
    const int cnt = __popcll(m_u);
    if (cnt <= 0) {
        pdl_trigger();
        return;
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_sb = hidden >> 8;
    const int wid_k = wid >> 2;
    const int wid_r = k_split ? (wid & 1) : (wid & 3);
    const int wid_gu = k_split ? ((wid >> 1) & 1) : 0;

    const std::size_t strip_bytes = static_cast<std::size_t>(n_sb) * k_tile_bytes;
    const std::size_t exp_strips = static_cast<std::size_t>(2 * inter) >> 4;
    const std::size_t base_strip =
        static_cast<std::size_t>(e) * exp_strips +
        (k_split ? (static_cast<std::size_t>(blk * 2 + wid_r) +
                    (wid_gu ? static_cast<std::size_t>(inter >> 4) : std::size_t{0}))
                 : static_cast<std::size_t>(blk * 4 + wid_r));
    const uint8_t* w_strip = w + base_strip * strip_bytes;

    int sb_begin = 0;
    int sb_end = 0;
    if constexpr (KWarps == 4) {
        sb_begin = (wid_k * n_sb) >> 2;
        sb_end = ((wid_k + 1) * n_sb) >> 2;
    } else {
        const int sb_mid = (n_sb + 1) >> 1;
        sb_begin = (wid_k == 0) ? 0 : sb_mid;
        sb_end = (wid_k == 0) ? sb_mid : n_sb;
    }

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < 64) {
            const uint64_t mask = s_fused_mask;
            if (((mask >> tid) & 1ull) != 0ull) {
                const int rank = __popcll(mask & ((1ull << tid) - 1ull));
                if (rank >= chunk && rank < chunk + 8) {
                    s_tok[rank - chunk] = tid / top_k;
                    if (delta_gu != nullptr) s_slot[rank - chunk] = tid;
                }
            }
        }
        __syncthreads();

        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (sb_begin < sb_end) {
            moe_up_run_sb<k_fmt, 1, false, E>(w_strip, x_qs, x_ds, s_tok, m_chunk, n_x_blks,
                                              sb_begin, sb_end, lane, gid, gth, acc);
        }

        const int t0 = 2 * gth;
        const int t1 = t0 + 1;
        if constexpr (k_split) {
            float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
            const int lr0 = wid_r * 16 + gid;
            const int lr1 = lr0 + 8;
            if (t0 < m_chunk) {
                dst_sm[t0][lr0] = acc[0][0];
                dst_sm[t0][lr1] = acc[0][2];
            }
            if (t1 < m_chunk) {
                dst_sm[t1][lr0] = acc[0][1];
                dst_sm[t1][lr1] = acc[0][3];
            }
        } else {
            float (*dst_sm)[32] = ((gid & 1) != 0) ? s_u[wid_k] : s_g[wid_k];
            const int lr0 = wid_r * 8 + (gid >> 1);
            const int lr1 = lr0 + 4;
            if (t0 < m_chunk) {
                dst_sm[t0][lr0] = acc[0][0];
                dst_sm[t0][lr1] = acc[0][2];
            }
            if (t1 < m_chunk) {
                dst_sm[t1][lr0] = acc[0][1];
                dst_sm[t1][lr1] = acc[0][3];
            }
        }
        __syncthreads();

        const int col = blk * 32 + lane;
        if (wid < m_chunk) {
            float g_val = s_g[0][wid][lane] + s_g[1][wid][lane];
            float u_val = s_u[0][wid][lane] + s_u[1][wid][lane];
            if constexpr (KWarps == 4) {
                g_val += s_g[2][wid][lane] + s_g[3][wid][lane];
                u_val += s_u[2][wid][lane] + s_u[3][wid][lane];
            }
            if (delta_gu != nullptr) {
                const std::size_t oi = static_cast<std::size_t>(s_slot[wid]) * inter + col;
                const float2 dg = delta_gu[oi];
                g_val += dg.x;
                u_val += dg.y;
            }
            const float v = round_bf16(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit));
            const float amax = warp_reduce_max(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = (amax >= 1e-30f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
            const int q = (amax >= 1e-30f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
            const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
            const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
            const std::size_t pos_blk =
                static_cast<std::size_t>(start + chunk + wid) * (inter >> 5) + blk;
            if ((lane & 3) == 0) {
                inter_qs[pos_blk * 8u + (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            int sum_q = q;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            }
            if (lane == 0) {
                inter_ds[pos_blk] = make_float2(d, d * static_cast<float>(sum_q));
            }
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

void launch_prep_up(const uint16_t* x_bf16, const int32_t* idx, int m, int hidden, int top_k,
                    const S8tcScratch& s, bool enable_pdl, cudaStream_t stream) {
    const bool wide = (m * top_k > k_s8tc_m1_max_slots);
    const int total_blks = m * (hidden >> 5);
    const unsigned grid = static_cast<unsigned>(std::max(1, (total_blks + 63) / 64));
    if (wide) {
        CUDA_CHECK(pdl_launch(s8tc_prep_up_kernel<true>, dim3(grid), dim3(256), 0, stream,
                              enable_pdl, x_bf16, idx, m, hidden, top_k, s.x_qs, s.x_ds, s.wl));
    } else {
        CUDA_CHECK(pdl_launch(s8tc_prep_up_kernel<false>, dim3(grid), dim3(256), 0, stream,
                              enable_pdl, x_bf16, idx, m, hidden, top_k, s.x_qs, s.x_ds, s.wl));
    }
}

template <ExpertFormat k_fmt, bool k_emit_q8, bool k_fuse_wl, int MaxBT, int KWarps = 2>
void launch_up_s8tc_persistent_bt(const S8tcScratch& s, const int32_t* idx, const uint32_t* x_qs,
                                  const float2* x_ds, int m, const uint8_t* w, bool split,
                                  bool softcap, bool evict_first, bool enable_pdl,
                                  const Shape& shape, uint16_t* out_bf16, const float2* delta_gu,
                                  cudaStream_t stream) {
    const int nslots = m * shape.top_k;
    const int max_active = std::min(nslots, shape.experts);
    const unsigned n_blk = static_cast<unsigned>((shape.inter + 31) >> 5);
    const dim3 grid(n_blk, static_cast<unsigned>(max_active));
    for_bools(
        [&](auto split_c, auto soft_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            constexpr auto k_fn =
                moe_up_s8tc_persistent_kernel<k_fmt, k_sp, k_sc, k_emit_q8, k_fuse_wl, MaxBT,
                                              KWarps, k_ev>;
            CUDA_CHECK(pdl_launch(k_fn, grid, dim3(KWarps * 128), 0, stream, enable_pdl, s.wl, idx,
                                  nslots, shape.top_k, x_qs, x_ds, w, shape.hidden, shape.inter,
                                  out_bf16, s.inter_qs, s.inter_ds, delta_gu, shape.swiglu_limit));
        },
        split, softcap, evict_first);
}

template <ExpertFormat k_fmt, bool k_emit_q8, bool k_fuse_wl>
void launch_up_s8tc_persistent_fmt(const S8tcScratch& s, const int32_t* idx, const uint32_t* x_qs,
                                   const float2* x_ds, int m, const uint8_t* w, bool split,
                                   bool softcap, bool evict_first, bool enable_pdl, int sms,
                                   const Shape& shape, uint16_t* out_bf16, const float2* delta_gu,
                                   cudaStream_t stream) {
    const int eff_sms = sms > 0 ? sms : 128;
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const int n_blk = (shape.inter + 31) >> 5;
    const int n_sb = shape.hidden >> 8;
    if constexpr (!k_fuse_wl) {
        if (m > 8) {
            launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, false, 2, 2>(
                s, idx, x_qs, x_ds, m, w, split, softcap, evict_first, enable_pdl, shape, out_bf16,
                delta_gu, stream);
            return;
        }
    }
    const bool use_k4 = (m <= 8) && (n_sb >= 4) && (n_blk * max_active <= eff_sms * 4);
    if (use_k4) {
        launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, k_fuse_wl, 1, 4>(
            s, idx, x_qs, x_ds, m, w, split, softcap, evict_first, enable_pdl, shape, out_bf16,
            delta_gu, stream);
        return;
    }
    launch_up_s8tc_persistent_bt<k_fmt, k_emit_q8, k_fuse_wl, 1, 2>(
        s, idx, x_qs, x_ds, m, w, split, softcap, evict_first, enable_pdl, shape, out_bf16, delta_gu,
        stream);
}

template <ExpertFormat k_fmt>
void launch_up_s8tc_fmt(const uint16_t* x_bf16, int m, const int32_t* idx, const uint8_t* w,
                        bool split, bool softcap, bool evict_first, bool enable_pdl, int sms,
                        const Shape& shape, uint16_t* out_bf16, const float2* delta_gu,
                        const Workspace* ws, cudaStream_t stream) {
    if (m == 1) {
        const int n_row_tiles = split ? (shape.inter >> 4) : (shape.inter >> 3);
        const int max_tasks = shape.top_k * n_row_tiles;
        const int eff_sms = sms > 0 ? sms : 128;
        const std::size_t dyn_smem = static_cast<std::size_t>(shape.hidden >> 5) * 40u;
        const int grid_x = std::min(max_tasks, eff_sms * 4);
        for_bools(
            [&](auto split_c, auto soft_c, auto evict_c) {
                constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
                constexpr l2::Evict k_ev =
                    std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
                constexpr auto k_fn = moe_up_s8tc_m1_kernel<k_fmt, k_sp, k_sc, k_ev>;
                set_dynamic_smem_once(k_fn, dyn_smem, true);
                CUDA_CHECK(pdl_launch(k_fn, dim3(static_cast<unsigned>(grid_x)), dim3(256),
                                      dyn_smem, stream, enable_pdl, x_bf16, idx, w, shape.hidden,
                                      shape.inter, shape.top_k, out_bf16, delta_gu,
                                      shape.swiglu_limit));
            },
            split, softcap, evict_first);
        return;
    }

    SEPPIA_CHECK(ws != nullptr, "moe::up(s8tc): m > 1 requires workspace scratch");
    const S8tcScratch s = bind_s8tc_scratch(*ws, m, shape);
    launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, enable_pdl, stream);
    launch_up_s8tc_persistent_fmt<k_fmt, false, false>(s, nullptr, s.x_qs, s.x_ds, m, w, split,
                                                       softcap, evict_first, enable_pdl, sms, shape,
                                                       out_bf16, delta_gu, stream);
}

}  // namespace

namespace detail {

void up_s8tc_fused_emit_q8(const S8tcScratch& s, const uint16_t* x_bf16, const int32_t* idx, int m,
                           const Expert& expert, const LaunchPolicy& policy, const Shape& shape,
                           const float2* delta_gu, const uint32_t* x_qs, const float2* x_ds,
                           bool has_x_q8, cudaStream_t stream) {
    const auto* w13 = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    if (!has_x_q8) {
        launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, policy.pdl, stream);
        dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
            launch_up_s8tc_persistent_fmt<std::decay_t<decltype(fmt_tag)>::value, true, false>(
                s, nullptr, x_qs, x_ds, m, w13, split, shape.softcap_act, policy.l2_evict_first,
                policy.pdl, policy.sms, shape, nullptr, delta_gu, stream);
        });
        return;
    }
    const int nslots = m * shape.top_k;
    const bool wide = (nslots > k_s8tc_m1_max_slots);
    if (wide) {
        CUDA_CHECK(pdl_launch(s8tc_build_worklist_wide_kernel, dim3(1), dim3(256), 0, stream,
                              policy.pdl, idx, nslots, shape.top_k, s.wl));
    }
    dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
        constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
        if (wide) {
            launch_up_s8tc_persistent_fmt<k_f, true, false>(
                s, nullptr, x_qs, x_ds, m, w13, split, shape.softcap_act, policy.l2_evict_first,
                policy.pdl, policy.sms, shape, nullptr, delta_gu, stream);
        } else {
            launch_up_s8tc_persistent_fmt<k_f, true, true>(
                s, idx, x_qs, x_ds, m, w13, split, shape.softcap_act, policy.l2_evict_first,
                policy.pdl, policy.sms, shape, nullptr, delta_gu, stream);
        }
    });
}

template <ExpertFormat k_fmt, int KWarps>
void launch_up_shared_fmt(dim3 grid, cudaStream_t stream, bool pdl, bool split, bool softcap,
                          bool evict_first, S8tcWorklist* wl, const int32_t* idx, int m, int nslots,
                          int top_k, const uint32_t* x_qs, const float2* x_ds, const uint8_t* w13,
                          int hidden, int inter, uint32_t* inter_qs, float2* inter_ds,
                          const float2* delta_gu, float swiglu_limit, const uint8_t* sh_gate_qs,
                          const uint16_t* sh_gate_ds, const uint8_t* sh_up_qs,
                          const uint16_t* sh_up_ds, int shared_inter, uint32_t* sh_inter_qs,
                          float2* sh_inter_ds) {
    for_bools(
        [&](auto split_c, auto soft_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            constexpr auto k_fn = moe_up_shared_s8tc_kernel<k_fmt, k_sp, k_sc, KWarps, k_ev>;
            CUDA_CHECK(pdl_launch(k_fn, grid, dim3(KWarps * 128), 0, stream, pdl, wl, idx, m,
                                  nslots, top_k, x_qs, x_ds, w13, hidden, inter, inter_qs, inter_ds,
                                  delta_gu, swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs,
                                  sh_up_ds, shared_inter, sh_inter_qs, sh_inter_ds));
        },
        split, softcap, evict_first);
}

void up_s8tc_shared_emit_q8(const S8tcScratch& s, const uint16_t* x_bf16, const int32_t* idx, int m,
                            const Expert& expert, const SharedExpert& shared,
                            const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu,
                            const uint32_t* x_qs, const float2* x_ds, bool has_x_q8,
                            cudaStream_t stream) {
    if (!has_x_q8) {
        const int total_blks = m * (shape.hidden >> 5);
        const unsigned qgrid = static_cast<unsigned>(std::max(1, (total_blks + 63) / 64));
        CUDA_CHECK(pdl_launch(s8tc_quantize_x_q8_kernel, dim3(qgrid), dim3(256), 0, stream,
                              policy.pdl, x_bf16, m, shape.hidden, s.x_qs, s.x_ds));
    }
    const auto* w13 = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    const int nslots = m * shape.top_k;
    const int max_active = std::min(nslots, shape.experts);
    const int shared_inter = shared.inter();
    const unsigned n_blk =
        static_cast<unsigned>(std::max(shape.inter >> 5, shared_inter >> 5));
    const dim3 grid(n_blk, static_cast<unsigned>(1 + max_active));
    const int eff_sms = policy.sms > 0 ? policy.sms : 128;
    const bool use_k4 = (m <= 8) && ((shape.hidden >> 8) >= 4) &&
                        (((shape.inter + 31) >> 5) * max_active <= eff_sms * 4);
    const auto* sh_gate_qs = static_cast<const uint8_t*>(shared.gate.data);
    const auto* sh_gate_ds = static_cast<const uint16_t*>(shared.gate.scales);
    const auto* sh_up_qs = static_cast<const uint8_t*>(shared.up.data);
    const auto* sh_up_ds = static_cast<const uint16_t*>(shared.up.scales);
    dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
        constexpr ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
        if (use_k4) {
            launch_up_shared_fmt<k_f, 4>(
                grid, stream, policy.pdl, split, shape.softcap_act, policy.l2_evict_first, s.wl,
                idx, m, nslots, shape.top_k, x_qs, x_ds, w13, shape.hidden, shape.inter, s.inter_qs,
                s.inter_ds, delta_gu, shape.swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs,
                sh_up_ds, shared_inter, s.sh_inter_qs, s.sh_inter_ds);
        } else {
            launch_up_shared_fmt<k_f, 2>(
                grid, stream, policy.pdl, split, shape.softcap_act, policy.l2_evict_first, s.wl,
                idx, m, nslots, shape.top_k, x_qs, x_ds, w13, shape.hidden, shape.inter, s.inter_qs,
                s.inter_ds, delta_gu, shape.swiglu_limit, sh_gate_qs, sh_gate_ds, sh_up_qs,
                sh_up_ds, shared_inter, s.sh_inter_qs, s.sh_inter_ds);
        }
    });
}

void up_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const Shape& shape, const float2* delta_gu, const Workspace* ws) {
    SEPPIA_CHECK(
        supports_moe_s8tc_gate_up(expert.w13_format, expert.gate_up, shape.inter, shape.hidden),
        "moe::up(s8tc): unsupported format or shape");
    SEPPIA_CHECK(shape.top_k <= k_s8tc_m1_max_slots, "moe::up(s8tc): top_k exceeds 64");
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    const int max_m_chunk = std::max(1, k_s8tc_m1_max_slots / shape.top_k);
    for (int m0 = 0; m0 < m; m0 += max_m_chunk) {
        const int mc = std::min(max_m_chunk, m - m0);
        const std::size_t x_off = static_cast<std::size_t>(m0) * shape.hidden;
        const std::size_t slot_off = static_cast<std::size_t>(m0) * shape.top_k;
        const uint16_t* x_c = x_bf16 + x_off;
        const int32_t* idx_c = idx + slot_off;
        uint16_t* out_c = out_bf16 + slot_off * shape.inter;
        const float2* dg_c = delta_gu != nullptr ? (delta_gu + slot_off * shape.inter) : nullptr;
        dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
            launch_up_s8tc_fmt<std::decay_t<decltype(fmt_tag)>::value>(
                x_c, mc, idx_c, w, split, shape.softcap_act, policy.l2_evict_first, policy.pdl,
                policy.sms, shape, out_c, dg_c, ws, stream);
        });
    }
}

}  // namespace detail
}  // namespace seppia::kernels::moe
