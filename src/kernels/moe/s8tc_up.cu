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

__global__ void __launch_bounds__(32)
s8tc_build_worklist_kernel(const int32_t* __restrict__ idx, int m, int top_k,
                           S8tcWorklist* __restrict__ wl) {
    __shared__ int s_uexp[k_s8tc_m1_max_slots];
    __shared__ uint64_t s_umask[k_s8tc_m1_max_slots];
    __shared__ int s_nuniq;
    pdl_wait();
    build_s8tc_worklist_warp0(idx, m * top_k, top_k, s_uexp, s_umask, &s_nuniq, wl, nullptr);
    pdl_trigger();
}

__global__ void __launch_bounds__(256)
s8tc_build_worklist_wide_kernel(const int32_t* __restrict__ idx, int m, int top_k,
                                S8tcWorklist* __restrict__ wl) {
    __shared__ int s_e[k_s8tc_max_slots];
    __shared__ int s_rep_cnt[k_s8tc_max_slots];
    __shared__ int s_start[k_s8tc_max_slots];
    pdl_wait();
    build_s8tc_worklist_cta256(idx, m * top_k, top_k, s_e, s_rep_cnt, s_start, wl);
    pdl_trigger();
}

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
            s8tc_mma_strip<k_fmt, true, E>(w_g, warp, k_warps, n_sb, lane, gid, load_b,
                                           load_ds, acc);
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

template <ExpertFormat k_fmt, bool k_split, bool k_softcap, bool k_emit_q8, l2::Evict E>
__global__ void __launch_bounds__(256, 3)
moe_up_s8tc_persistent_kernel(const S8tcWorklist* __restrict__ wl,
                              const uint32_t* __restrict__ x_qs, const float2* __restrict__ x_ds,
                              const uint8_t* __restrict__ w, int hidden, int inter,
                              uint16_t* __restrict__ out_bf16, uint32_t* __restrict__ inter_qs,
                              float2* __restrict__ inter_ds, const float2* __restrict__ delta_gu,
                              float swiglu_limit) {
    constexpr std::size_t k_tile_bytes = moe_s8tc_tile_bytes(k_fmt);

    __shared__ int s_tok[8];
    __shared__ int s_slot[8];
    __shared__ float s_g[2][8][32];
    __shared__ float s_u[2][8][32];

    const int blk = static_cast<int>(blockIdx.x);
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

    const int sb_mid = (n_sb + 1) >> 1;
    const int sb_begin = (wid_k == 0) ? 0 : sb_mid;
    const int sb_end = (wid_k == 0) ? sb_mid : n_sb;
    const bool warp_valid =
        k_emit_q8 || (blk * 32 + (k_split ? wid_r * 16 : wid_r * 8) < inter);

#pragma unroll 1
    for (int chunk = 0; chunk < cnt; chunk += 8) {
        const int m_chunk = min(8, cnt - chunk);
        if (tid < m_chunk) {
            const int pos = start + chunk + tid;
            s_tok[tid] = pdl_load_gpu_relaxed_i32(&wl->sorted_tok[pos]);
            if (!k_emit_q8 || delta_gu != nullptr) {
                s_slot[tid] = pdl_load_gpu_relaxed_i32(&wl->sorted_slot[pos]);
            }
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (warp_valid) {
            const int t0 = 2 * gth;
            const int off_g = (gid < m_chunk) ? (s_tok[gid] * n_x_blks * 8 + gth) : -1;
            const int off_0 = (t0 < m_chunk) ? (s_tok[t0] * n_x_blks) : -1;
            const int off_1 = (t0 + 1 < m_chunk) ? (s_tok[t0 + 1] * n_x_blks) : -1;

            auto load_b = [&](int xb, uint32_t& b0, uint32_t& b1) {
                if (off_g >= 0) {
                    const int idx_q = off_g + xb * 8;
                    b0 = pdl_load_gpu_relaxed_u32(x_qs + idx_q);
                    b1 = pdl_load_gpu_relaxed_u32(x_qs + idx_q + 4);
                }
            };
            auto load_ds = [&](int xb, float2& xd0, float2& xd1) {
                xd0 = (off_0 >= 0) ? pdl_load_gpu_relaxed_f32x2(x_ds + off_0 + xb)
                                   : make_float2(0.0f, 0.0f);
                xd1 = (off_1 >= 0) ? pdl_load_gpu_relaxed_f32x2(x_ds + off_1 + xb)
                                   : make_float2(0.0f, 0.0f);
            };

#pragma unroll 1
            for (int sb = sb_begin; sb < sb_end; ++sb) {
                s8tc_mma_tile_sb<k_fmt, false, E>(
                    w_strip + static_cast<std::size_t>(sb) * k_tile_bytes, sb, lane, gid, load_b,
                    load_ds, acc);
            }
        }

        {
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            if constexpr (k_split) {
                float (*dst_sm)[32] = wid_gu ? s_u[wid_k] : s_g[wid_k];
                const int lr0 = wid_r * 16 + gid;
                const int lr1 = lr0 + 8;
                if (t0 < m_chunk) {
                    dst_sm[t0][lr0] = acc[0];
                    dst_sm[t0][lr1] = acc[2];
                }
                if (t1 < m_chunk) {
                    dst_sm[t1][lr0] = acc[1];
                    dst_sm[t1][lr1] = acc[3];
                }
            } else {
                float (*dst_sm)[32] = ((gid & 1) != 0) ? s_u[wid_k] : s_g[wid_k];
                const int lr0 = wid_r * 8 + (gid >> 1);
                const int lr1 = lr0 + 4;
                if (t0 < m_chunk) {
                    dst_sm[t0][lr0] = acc[0];
                    dst_sm[t0][lr1] = acc[2];
                }
                if (t1 < m_chunk) {
                    dst_sm[t1][lr0] = acc[1];
                    dst_sm[t1][lr1] = acc[3];
                }
            }
        }
        __syncthreads();

        const int col = blk * 32 + lane;
        if (wid < m_chunk && (k_emit_q8 || col < inter)) {
            float g_val = s_g[0][wid][lane] + s_g[1][wid][lane];
            float u_val = s_u[0][wid][lane] + s_u[1][wid][lane];
            if (delta_gu != nullptr) {
                const std::size_t oi = static_cast<std::size_t>(s_slot[wid]) * inter + col;
                const float2 dg = delta_gu[oi];
                g_val += dg.x;
                u_val += dg.y;
            }
            const float v = round_bf16(swiglu_act<k_softcap>(g_val, u_val, swiglu_limit));
            if constexpr (k_emit_q8) {
                (void)out_bf16;
                const float amax = warp_reduce_max(fabsf(v));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f * __frcp_rn(amax)) : 0.0f;
                const int q =
                    (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_d))) : 0;
                const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
                const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
                const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
                const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
                const std::size_t pos_blk =
                    static_cast<std::size_t>(start + chunk + wid) * (inter >> 5) + blk;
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
                const std::size_t oi = static_cast<std::size_t>(s_slot[wid]) * inter + col;
                out_bf16[oi] = f32_to_bf16_bits(v);
            }
        }
        if (chunk + 8 < cnt) __syncthreads();
    }
    pdl_trigger();
}

void launch_prep_up(const uint16_t* x_bf16, const int32_t* idx, int m, int hidden, int top_k,
                    const S8tcScratch& s, bool has_x_q8, bool enable_pdl, cudaStream_t stream) {
    const bool wide = (m * top_k > k_s8tc_m1_max_slots);
    if (has_x_q8) {
        if (wide) {
            CUDA_CHECK(pdl_launch(s8tc_build_worklist_wide_kernel, dim3(1), dim3(256), 0, stream,
                                  enable_pdl, idx, m, top_k, s.wl));
        } else {
            CUDA_CHECK(pdl_launch(s8tc_build_worklist_kernel, dim3(1), dim3(32), 0, stream,
                                  enable_pdl, idx, m, top_k, s.wl));
        }
        return;
    }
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

template <ExpertFormat k_fmt, bool k_emit_q8>
void launch_up_s8tc_persistent_fmt(const S8tcScratch& s, const uint32_t* x_qs, const float2* x_ds,
                                   int m, const uint8_t* w, bool split, bool softcap,
                                   bool evict_first, bool enable_pdl, int sms, const Shape& shape,
                                   uint16_t* out_bf16, const float2* delta_gu,
                                   cudaStream_t stream) {
    (void)sms;
    const int max_active = std::min(m * shape.top_k, shape.experts);
    const unsigned n_blk = static_cast<unsigned>((shape.inter + 31) >> 5);
    const dim3 grid(n_blk, static_cast<unsigned>(max_active));
    for_bools(
        [&](auto split_c, auto soft_c, auto evict_c) {
            constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
            constexpr bool k_sc = std::decay_t<decltype(soft_c)>::value;
            constexpr l2::Evict k_ev =
                std::decay_t<decltype(evict_c)>::value ? l2::Evict::first : l2::Evict::none;
            constexpr auto k_fn = moe_up_s8tc_persistent_kernel<k_fmt, k_sp, k_sc, k_emit_q8, k_ev>;
            CUDA_CHECK(pdl_launch(k_fn, grid, dim3(256), 0, stream, enable_pdl, s.wl, x_qs, x_ds, w,
                                  shape.hidden, shape.inter, out_bf16, s.inter_qs, s.inter_ds,
                                  delta_gu, shape.swiglu_limit));
        },
        split, softcap, evict_first);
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
    launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, false, enable_pdl, stream);
    launch_up_s8tc_persistent_fmt<k_fmt, false>(s, s.x_qs, s.x_ds, m, w, split, softcap,
                                                evict_first, enable_pdl, sms, shape, out_bf16,
                                                delta_gu, stream);
}

}  // namespace

namespace detail {

void up_s8tc_fused_emit_q8(const S8tcScratch& s, const uint16_t* x_bf16, const int32_t* idx, int m,
                           const Expert& expert, const LaunchPolicy& policy, const Shape& shape,
                           const float2* delta_gu, const uint32_t* x_qs, const float2* x_ds,
                           bool has_x_q8, cudaStream_t stream) {
    const auto* w13 = static_cast<const uint8_t*>(expert.w13);
    const bool split = expert.gate_up == GateUpLayout::split;
    launch_prep_up(x_bf16, idx, m, shape.hidden, shape.top_k, s, has_x_q8, policy.pdl, stream);
    dispatch_moe_s8tc_fmt(expert.w13_format, [&](auto fmt_tag) {
        launch_up_s8tc_persistent_fmt<std::decay_t<decltype(fmt_tag)>::value, true>(
            s, x_qs, x_ds, m, w13, split, shape.softcap_act, policy.l2_evict_first, policy.pdl,
            policy.sms, shape, nullptr, delta_gu, stream);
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
