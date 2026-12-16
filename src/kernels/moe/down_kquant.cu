#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/kquant_down_codec.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

template <int kCols, bool kNeedSum>
__global__ void __launch_bounds__(64, 8)
quantize_q8_1_global_kernel(const uint16_t* __restrict__ src, int rows, Q8Block* __restrict__ dst) {
    constexpr int k_blocks = kCols / 32;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    pdl_wait();
    for (int b = grp; b < k_blocks; b += 16) {
        const uint4 v =
            pdl_load_gpu_relaxed_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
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
        Q8Block* blk = dst + static_cast<std::size_t>(r) * k_blocks + b;
        blk->qs[2 * t + 0] = q0;
        blk->qs[2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) blk->sum = sq;
        }
        if (t == 0) blk->d = d;
    }
    pdl_trigger();
}


template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E, int kWarpsPerRow = 1>
__global__ void __launch_bounds__(64 * kWarpsPerRow,
                                  ((k_fmt == ExpertFormat::q4_k) ? 16 : 12) / kWarpsPerRow)
moe_down_kquant_m1_direct_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                 float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    static_assert(k_topk == 8);
    static_assert(kWarpsPerRow == 1 || kWarpsPerRow == 2);
    constexpr int k_rows = 2;
    constexpr int k_steps = 4 / kWarpsPerRow;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_local = (kWarpsPerRow == 1) ? warp : (warp & 1);
    const int slot_grp = (kWarpsPerRow == 1) ? 0 : (warp >> 1);
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int row_i = static_cast<int>(blockIdx.x) * k_rows + row_local;
    const std::size_t row_off = static_cast<std::size_t>(row_i);
    const uint64_t pol = l2::policy<E>();

    auto load_slot = [&](int slot) {
        const int e = pdl_load_gpu_relaxed_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    Sb256Raw8L<k_fmt> nxt = load_slot(slot_grp * (2 * k_steps) + hw);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < k_steps; ++step) {
        const int slot = slot_grp * (2 * k_steps) + 2 * step + hw;
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (step + 1 < k_steps) nxt = load_slot(slot + 2);
        const auto dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, 0xFFFFFFFFu);
        float dot =
            dot_kquant_8l_bf16<k_fmt>(dec, sb, l8, act + static_cast<std::size_t>(slot) * kI);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) {
            acc = __fadd_rn(acc, __fmul_rn(pdl_load_gpu_relaxed_f32(wts + slot), round_bf16(dot)));
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    if constexpr (kWarpsPerRow == 1) {
        if (lane == 0) {
            apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
        }
    } else {
        __shared__ float s_row[k_rows];
        if (slot_grp == 1 && lane == 0) s_row[row_local] = acc;
        __syncthreads();
        if (slot_grp == 0 && lane == 0) {
            acc = __fadd_rn(acc, s_row[row_local]);
            apply_down_epilogue_m1<kH>(row_i, round_bf16(acc), conv_w, conv_state, out, conv_hist);
        }
    }
    pdl_trigger();
}

template <int kH, int kI, ExpertFormat k_fmt, l2::Evict E>
__global__ void __launch_bounds__(256, 2)
moe_down_q8_m1_fast_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                           const float* __restrict__ wts, const uint8_t* __restrict__ w,
                           const float* __restrict__ conv_w, float* __restrict__ conv_state,
                           float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_topk][k_blocks][8];
    __shared__ float q_d[k_topk][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_topk, k_blocks> q_sum;
    __shared__ float s_wts[k_topk];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t pol = l2::policy<E>();

    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + warp;
    Sb256Raw8L<k_fmt> pref[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const int e = pdl_load_gpu_relaxed_i32(idx + slot);
        const std::size_t row = static_cast<std::size_t>(e) * kH + row_off;
        pref[step] = load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    }

    pdl_wait();
    if (tid < k_topk) {
        s_wts[tid] = pdl_load_gpu_relaxed_f32(wts + tid);
    }
    quantize_q8_1_coop<256, k_topk, kI, k_need_sum>(act, k_topk, q_qs, q_d, q_sum);
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int slot = 2 * step + hw;
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(pref[step], l8, sb_base, 0xFFFFFFFFu);
        float dot = dot_sb256_8l_smem<k_fmt, k_blocks, k_need_sum>(
            dec, sb, l8, q_qs[slot], q_d[slot], q_sum.v[k_need_sum ? slot : 0]);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (l16 == 0) acc = __fadd_rn(acc, __fmul_rn(s_wts[slot], round_bf16(dot)));
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, 16));
    pdl_trigger();
    if (lane == 0) {
        apply_down_epilogue_m1<kH>(static_cast<int>(row_off), round_bf16(acc), conv_w, conv_state,
                                   out, conv_hist);
    }
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(256, 4)
moe_down_q8_multi_preq_kernel(const Q8Block* __restrict__ q_act, const int32_t* __restrict__ idx,
                              const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                              const float* __restrict__ conv_w, float* __restrict__ conv_state,
                              float* __restrict__ out, float* __restrict__ conv_hist,
                              const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 4;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wred[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_in_blk = warp & 3;
    const int wgrp = warp >> 2;
    const int hw = lane >> 4;
    const int l16 = lane & 15;
    const int sb = l16 >> 3;
    const int l8 = l16 & 7;
    const int sb_base = lane & ~7;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * k_rows + r_in_blk;
    auto load_u = [&](int u) {
        const std::size_t row = static_cast<std::size_t>(uexp[u]) * kH + row_off;
        return load_sb256_raw_8l<k_fmt, E>(w + row * k_rb, sb, l8, pol);
    };

    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

    const uint32_t hmask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int u0 = wgrp * 2 + hw;
    Sb256Raw8L<k_fmt> nxt{};
    if (u0 < u_count) nxt = load_u(u0);

#pragma unroll 1
    for (int u = u0; u < u_count; u += 4) {
        const Sb256Raw8L<k_fmt> cur = nxt;
        if (u + 4 < u_count) nxt = load_u(u + 4);
        const Sb256Dec8L<k_fmt> dec = decode_sb256_8l<k_fmt>(cur, l8, sb_base, hmask);
        const uint64_t mask = umask[u];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_8l_global<k_fmt>(
                    dec, sb, l8, q_act + static_cast<std::size_t>(sl) * k_blocks);
                dot += __shfl_xor_sync(hmask, dot, 8);
                dot += __shfl_xor_sync(hmask, dot, 4);
                dot += __shfl_xor_sync(hmask, dot, 2);
                dot += __shfl_xor_sync(hmask, dot, 1);
                if (l16 == 0) acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) {
        acc[mi] = __fadd_rn(acc[mi], __shfl_xor_sync(0xFFFFFFFFu, acc[mi], 16));
        if (lane == 0) wred[wgrp][mi][r_in_blk] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (!Tree && conv_w == nullptr) {
        if (threadIdx.x < k_rows * m) {
            const int r = static_cast<int>(threadIdx.x) & 3;
            const int mi = static_cast<int>(threadIdx.x) >> 2;
            out[static_cast<std::size_t>(mi) * kH + static_cast<std::size_t>(tile) * k_rows + r] =
                round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
        }
        return;
    }
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & 3;
        const int mi = static_cast<int>(threadIdx.x) >> 2;
        sbuf[mi][r] = round_bf16(__fadd_rn(wred[0][mi][r], wred[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat k_fmt, bool Tree, l2::Evict E>
__global__ void __launch_bounds__(128, 1)
moe_down_q8_multi_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         const float* __restrict__ conv_w, float* __restrict__ conv_state,
                         float* __restrict__ out, float* __restrict__ conv_hist,
                         const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kI == 512);
    constexpr int k_rows = 8;
    constexpr int k_blocks = kI / 32;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr bool k_need_sum = k_q8_needs_sum<k_fmt>;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, kI);

    __shared__ int32_t q_qs[k_max_slots][k_blocks][8];
    __shared__ float q_d[k_max_slots][k_blocks];
    __shared__ Q8SumBuf<k_need_sum, k_max_slots, k_blocks> q_sum;
    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float pbuf[2][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_grp = warp & 1;
    const int p = warp >> 1;
    const int r_in_w = lane >> 3;
    const int sb = (lane >> 2) & 1;
    const int g = lane & 3;
    const int sb_base = lane & ~3;
    const int b0 = sb * 8 + 2 * g;
    const int b1 = b0 + 1;
    const int tile = static_cast<int>(blockIdx.x);
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    quantize_q8_1_coop<128, k_max_slots, kI, k_need_sum>(act, nslots, q_qs, q_d, q_sum);
    __syncthreads();

    const int u_count = nuniq;
    float acc[k_max_m];
#pragma unroll
    for (int mi = 0; mi < k_max_m; ++mi) acc[mi] = 0.0f;

#pragma unroll 1
    for (int u = p; u < u_count; u += 2) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const std::size_t row = static_cast<std::size_t>(e) * kH +
                                static_cast<std::size_t>(tile) * k_rows + r_grp * 4 + r_in_w;
        const Sb256Lane<k_fmt> wl = load_sb256_lane<k_fmt, E>(w + row * k_rb, sb, g, sb_base, pol);
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            uint32_t km = mi < m ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
            while (km != 0u) {
                const int k = __ffs(km) - 1;
                km &= km - 1u;
                const int sl = mi * k_topk + k;
                float dot = dot_sb256_q8<k_fmt, k_blocks, k_need_sum>(
                    wl, b0, b1, q_qs[sl], q_d[sl], q_sum.v[k_need_sum ? sl : 0]);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                acc[mi] = __fadd_rn(acc[mi], __fmul_rn(swts[sl], round_bf16(dot)));
            }
        }
    }

    if ((lane & 7) == 0) {
        const int r = r_grp * 4 + r_in_w;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) pbuf[p][mi][r] = acc[mi];
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows * m) {
        const int r = static_cast<int>(threadIdx.x) & (k_rows - 1);
        const int mi = static_cast<int>(threadIdx.x) >> 3;
        sbuf[mi][r] = round_bf16(__fadd_rn(pbuf[0][mi][r], pbuf[1][mi][r]));
    }
    __syncthreads();
    apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                          tree_mask);
}


__device__ __forceinline__ uint32_t read_smem_u32_even(const uint8_t* base, int off) {
    const auto* u32p = reinterpret_cast<const uint32_t*>(base + (off & ~3));
    return (off & 2) ? __byte_perm(u32p[0], u32p[1], 0x5432u) : u32p[0];
}

template <ExpertFormat kF>
inline constexpr int k_s8_sb_u4 = (kF == ExpertFormat::q5_k)     ? 11
                                  : (kF == ExpertFormat::q6_k)   ? 14
                                                                  : 9;

template <int kH, int kI, int kExperts, ExpertFormat kF, bool Tree, bool SplitU, l2::Evict E>
__global__ void __launch_bounds__(128, (kF == ExpertFormat::q6_k) ? 3 : 4)
moe_down_kquant_s8_sb_db_kernel(const uint32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist,
                                const uint8_t* __restrict__ tree_mask = nullptr,
                                float* __restrict__ split_partial = nullptr,
                                uint32_t* __restrict__ split_counters = nullptr) {
    static_assert(kI == 512);
    static_assert(kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k ||
                  kF == ExpertFormat::q6_k || kF == ExpertFormat::iq4_xs);
    constexpr int k_warps = 4;
    constexpr int k_rows = 16;
    constexpr int k_max_slots = k_topk * k_max_m;
    constexpr std::size_t k_rb = expert_row_bytes(kF, kI);
    constexpr int k_u4_sb = k_s8_sb_u4<kF>;
    constexpr int k_sb_u4 = k_rows * k_u4_sb;
    constexpr int k_full_cp = k_sb_u4 / 32;
    constexpr int k_rem_cp = k_sb_u4 - k_full_cp * 32;
    constexpr int k_n_cp = k_full_cp + (k_rem_cp > 0 ? 1 : 0);

    __shared__ int uexp[k_max_slots];
    __shared__ uint64_t umask[k_max_slots];
    __shared__ float swts[k_max_slots];
    __shared__ int nuniq;
    __shared__ float wred[k_warps][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];
    alignas(16) __shared__ uint4 s_w[k_warps][2][k_sb_u4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int sp = SplitU ? static_cast<int>(blockIdx.y) : 0;
    const int nslots = m * k_topk;
    const uint64_t pol = l2::policy<E>();

    if (warp == 0) {
        auto* first_lo_slot = reinterpret_cast<uint8_t*>(s_w[0][0]);
        auto* hi_for_lo = reinterpret_cast<uint32_t*>(s_w[0][0]) + (kExperts / 4);
        load_wts_and_compact_warp0<kExperts>(idx, wts, nslots, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    pdl_wait();
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

    int r_cp[k_n_cp];
    int o_cp[k_n_cp];
#pragma unroll
    for (int i = 0; i < k_n_cp; ++i) {
        const int lin = i * 32 + lane;
        r_cp[i] = lin / k_u4_sb;
        o_cp[i] = lin - r_cp[i] * k_u4_sb;
    }

    auto issue_sb = [&](int u, int sb, int st) {
        const std::size_t row_base = static_cast<std::size_t>(uexp[u]) * kH + tile_row;
        if constexpr (kF == ExpertFormat::q6_k) {
            const std::size_t sb_off = static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
#pragma unroll
            for (int i = 0; i < k_full_cp; ++i) {
                const int lin = i * 32 + lane;
                const std::size_t roff = (row_base + r_cp[i]) * k_rb + sb_off;
                const std::size_t aligned = roff & ~std::size_t{15};
                l2::cp_async16<E>(&s_w[warp][st][lin], w + aligned + o_cp[i] * 16, pol);
            }
        } else {
            const std::size_t sb_off =
                (kF == ExpertFormat::iq4_xs)
                    ? static_cast<std::size_t>(sb) * 128u
                    : static_cast<std::size_t>(sb) * (k_rb / 2u);
            const uint8_t* rp = w + row_base * k_rb + sb_off;
#pragma unroll
            for (int i = 0; i < k_full_cp; ++i) {
                const int lin = i * 32 + lane;
                l2::cp_async16<E>(&s_w[warp][st][lin], rp + r_cp[i] * k_rb + o_cp[i] * 16, pol);
            }
            if constexpr (k_rem_cp > 0) {
                if (lane < k_rem_cp) {
                    const int lin = k_full_cp * 32 + lane;
                    l2::cp_async16<E>(&s_w[warp][st][lin],
                                      rp + r_cp[k_full_cp] * k_rb + o_cp[k_full_cp] * 16, pol);
                }
            }
        }
        cp_async_commit();
    };

    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    float out_r0[2] = {0.0f, 0.0f};
    float out_r1[2] = {0.0f, 0.0f};

    const int u_start = warp + sp * k_warps;
    const int u_step = SplitU ? (2 * k_warps) : k_warps;
    if (u_start < u_count) issue_sb(u_start, 0, 0);

#pragma unroll 1
    for (int u = u_start; u < u_count; u += u_step) {
        issue_sb(u, 1, 1);
        cp_async_wait<1>();
        __syncwarp();

        const uint64_t mask = umask[u];
        const uint32_t m_g = static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu);
        const int sl_g = (g < m && m_g != 0u) ? (g * k_topk + (__ffs(m_g) - 1)) : -1;
        const uint32_t m_c0 = static_cast<uint32_t>((mask >> (8 * col0)) & 0xFFu);
        const int sl_c0 = (col0 < m && m_c0 != 0u) ? (col0 * k_topk + (__ffs(m_c0) - 1)) : -1;
        const uint32_t m_c1 = static_cast<uint32_t>((mask >> (8 * col1)) & 0xFFu);
        const int sl_c1 = (col1 < m && m_c1 != 0u) ? (col1 * k_topk + (__ffs(m_c1) - 1)) : -1;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        auto run_sb = [&](int sb, int st) {
            const uint4* b0 = &s_w[warp][st][g * k_u4_sb];
            const uint4* b1 = &s_w[warp][st][(g + 8) * k_u4_sb];
            if constexpr (kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k) {
                const uint4 h0 = b0[0];
                const uint4 h1 = b1[0];
                const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&h0.x));
                const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&h1.x));
                const uint32_t* qh0_u32 = reinterpret_cast<const uint32_t*>(b0 + 1);
                const uint32_t* qh1_u32 = reinterpret_cast<const uint32_t*>(b1 + 1);
                const uint32_t* q0_u32 =
                    reinterpret_cast<const uint32_t*>(b0 + ((kF == ExpertFormat::q5_k) ? 3 : 1));
                const uint32_t* q1_u32 =
                    reinterpret_cast<const uint32_t*>(b1 + ((kF == ExpertFormat::q5_k) ? 3 : 1));
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const uint32_t w0_lo = q0_u32[grp * 8 + t];
                    const uint32_t w0_hi = q0_u32[grp * 8 + 4 + t];
                    const uint32_t w1_lo = q1_u32[grp * 8 + t];
                    const uint32_t w1_hi = q1_u32[grp * 8 + 4 + t];
                    auto do_sub = [&](int sidx, int shift) {
                        const int sub_global = sb * 8 + sidx;
                        uint32_t a_op[4] = {
                            (w0_lo >> shift) & 0x0F0F0F0Fu,
                            (w1_lo >> shift) & 0x0F0F0F0Fu,
                            (w0_hi >> shift) & 0x0F0F0F0Fu,
                            (w1_hi >> shift) & 0x0F0F0F0Fu,
                        };
                        if constexpr (kF == ExpertFormat::q5_k) {
                            a_op[0] |= q5k_hi_bit(qh0_u32[t], sidx);
                            a_op[1] |= q5k_hi_bit(qh1_u32[t], sidx);
                            a_op[2] |= q5k_hi_bit(qh0_u32[4 + t], sidx);
                            a_op[3] |= q5k_hi_bit(qh1_u32[4 + t], sidx);
                        }
                        const uint32_t x0 =
                            (sl_g >= 0) ? pdl_load_gpu_relaxed_u32(
                                              q8_qs + (sl_g * 16 + sub_global) * 8 + t)
                                        : 0u;
                        const uint32_t x1 =
                            (sl_g >= 0) ? pdl_load_gpu_relaxed_u32(
                                              q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t)
                                        : 0u;
                        int32_t d_int[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d_int, a_op, x0, x1);
                        float d0, mn0, d1, mn1;
                        decode_q4k_subblock(h0, sidx, dm0, d0, mn0);
                        decode_q4k_subblock(h1, sidx, dm1, d1, mn1);
                        const float2 xd0 =
                            (sl_c0 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c0 * 16 + sub_global)
                                         : make_float2(0, 0);
                        const float2 xd1 =
                            (sl_c1 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c1 * 16 + sub_global)
                                         : make_float2(0, 0);
                        acc[0] =
                            fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), fmaf(mn0, xd0.y, acc[0]));
                        acc[1] =
                            fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), fmaf(mn0, xd1.y, acc[1]));
                        acc[2] =
                            fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), fmaf(mn1, xd0.y, acc[2]));
                        acc[3] =
                            fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), fmaf(mn1, xd1.y, acc[3]));
                    };
                    do_sub(2 * grp, 0);
                    do_sub(2 * grp + 1, 4);
                }
            } else if constexpr (kF == ExpertFormat::iq4_xs) {
                const int w_off = sb * 2;
                const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(b0) + w_off;
                const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(b1) + w_off;
                const uint32_t hx0 = blk0[0];
                const uint32_t hy0 = blk0[1];
                const uint32_t hx1 = blk1[0];
                const uint32_t hy1 = blk1[1];
                const float d0_sup = quant_f16_to_f32(static_cast<uint16_t>(hx0 & 0xFFFFu));
                const float d1_sup = quant_f16_to_f32(static_cast<uint16_t>(hx1 & 0xFFFFu));
                const uint32_t sh0 = hx0 >> 16;
                const uint32_t sh1 = hx1 >> 16;
#pragma unroll
                for (int sidx = 0; sidx < 8; ++sidx) {
                    const int sub_global = sb * 8 + sidx;
                    const uint32_t w0 = blk0[2 + sidx * 4 + t];
                    const uint32_t w1 = blk1[2 + sidx * 4 + t];
                    const uint32_t a_op[4] = {
                        static_cast<uint32_t>(iq4nl_decode4_nibbles(w0 & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles(w1 & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles((w0 >> 4) & 0x0F0F0F0Fu)),
                        static_cast<uint32_t>(iq4nl_decode4_nibbles((w1 >> 4) & 0x0F0F0F0Fu)),
                    };
                    const uint32_t x0 =
                        (sl_g >= 0)
                            ? pdl_load_gpu_relaxed_u32(q8_qs + (sl_g * 16 + sub_global) * 8 + t)
                            : 0u;
                    const uint32_t x1 =
                        (sl_g >= 0)
                            ? pdl_load_gpu_relaxed_u32(q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t)
                            : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d_int, a_op, x0, x1);
                    const int ls0 = static_cast<int>(((hy0 >> (4 * sidx)) & 0x0Fu) |
                                                     (((sh0 >> (2 * sidx)) & 3u) << 4));
                    const int ls1 = static_cast<int>(((hy1 >> (4 * sidx)) & 0x0Fu) |
                                                     (((sh1 >> (2 * sidx)) & 3u) << 4));
                    const float d0 = d0_sup * static_cast<float>(ls0 - 32);
                    const float d1 = d1_sup * static_cast<float>(ls1 - 32);
                    const float2 xd0 =
                        (sl_c0 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c0 * 16 + sub_global)
                                     : make_float2(0, 0);
                    const float2 xd1 =
                        (sl_c1 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c1 * 16 + sub_global)
                                     : make_float2(0, 0);
                    acc[0] = fmaf(d0 * xd0.x, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(d0 * xd1.x, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(d1 * xd0.x, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(d1 * xd1.x, static_cast<float>(d_int[3]), acc[3]);
                }
            } else {
                const std::size_t row_base = static_cast<std::size_t>(uexp[u]) * kH + tile_row;
                const std::size_t sb_off = static_cast<std::size_t>(sb) * sizeof(BlockQ6_K);
                const int lead0 = static_cast<int>(((row_base + g) * k_rb + sb_off) & 15u);
                const int lead1 = static_cast<int>(((row_base + g + 8) * k_rb + sb_off) & 15u);
                const auto* p0_base = reinterpret_cast<const uint8_t*>(b0);
                const auto* p1_base = reinterpret_cast<const uint8_t*>(b1);
                const float d0 = quant_f16_to_f32(
                    *reinterpret_cast<const uint16_t*>(p0_base + lead0 + 208));
                const float d1 = quant_f16_to_f32(
                    *reinterpret_cast<const uint16_t*>(p1_base + lead1 + 208));
                const auto* sc0_p = reinterpret_cast<const int8_t*>(p0_base + lead0 + 192);
                const auto* sc1_p = reinterpret_cast<const int8_t*>(p1_base + lead1 + 192);
#pragma unroll
                for (int sidx = 0; sidx < 8; ++sidx) {
                    const int sub_global = sb * 8 + sidx;
                    const int half = sidx >> 2;
                    const int q_idx = sidx & 3;
                    const int ql_off = half * 64 + ((q_idx & 1) ? 32 : 0);
                    const int qh_off = 128 + half * 32;
                    const int sh = (q_idx >= 2) ? 4 : 0;
                    const uint32_t ql0_lo = read_smem_u32_even(p0_base, lead0 + ql_off + t * 4);
                    const uint32_t ql0_hi =
                        read_smem_u32_even(p0_base, lead0 + ql_off + 16 + t * 4);
                    const uint32_t qh0_lo = read_smem_u32_even(p0_base, lead0 + qh_off + t * 4);
                    const uint32_t qh0_hi =
                        read_smem_u32_even(p0_base, lead0 + qh_off + 16 + t * 4);
                    const uint32_t ql1_lo = read_smem_u32_even(p1_base, lead1 + ql_off + t * 4);
                    const uint32_t ql1_hi =
                        read_smem_u32_even(p1_base, lead1 + ql_off + 16 + t * 4);
                    const uint32_t qh1_lo = read_smem_u32_even(p1_base, lead1 + qh_off + t * 4);
                    const uint32_t qh1_hi =
                        read_smem_u32_even(p1_base, lead1 + qh_off + 16 + t * 4);
                    const uint32_t a0 =
                        q6_sub32_u32(((ql0_lo >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh0_lo, q_idx));
                    const uint32_t a1 =
                        q6_sub32_u32(((ql1_lo >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh1_lo, q_idx));
                    const uint32_t a2 =
                        q6_sub32_u32(((ql0_hi >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh0_hi, q_idx));
                    const uint32_t a3 =
                        q6_sub32_u32(((ql1_hi >> sh) & 0x0F0F0F0Fu) | q6k_hi2_bits(qh1_hi, q_idx));
                    const uint32_t x0 =
                        (sl_g >= 0)
                            ? pdl_load_gpu_relaxed_u32(q8_qs + (sl_g * 16 + sub_global) * 8 + t)
                            : 0u;
                    const uint32_t x1 =
                        (sl_g >= 0)
                            ? pdl_load_gpu_relaxed_u32(q8_qs + (sl_g * 16 + sub_global) * 8 + 4 + t)
                            : 0u;
                    int32_t s_lo[4] = {0, 0, 0, 0};
                    const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
                    mma_m16n8k32_s8(s_lo, a_lo, x0, 0u);
                    int32_t s_hi[4] = {0, 0, 0, 0};
                    const uint32_t a_hi[4] = {0u, 0u, a2, a3};
                    mma_m16n8k32_s8(s_hi, a_hi, 0u, x1);
                    const float sc0_lo = d0 * static_cast<float>(sc0_p[2 * sidx]);
                    const float sc0_hi = d0 * static_cast<float>(sc0_p[2 * sidx + 1]);
                    const float sc1_lo = d1 * static_cast<float>(sc1_p[2 * sidx]);
                    const float sc1_hi = d1 * static_cast<float>(sc1_p[2 * sidx + 1]);
                    const float2 xd0 =
                        (sl_c0 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c0 * 16 + sub_global)
                                     : make_float2(0, 0);
                    const float2 xd1 =
                        (sl_c1 >= 0) ? pdl_load_gpu_relaxed_f32x2(q8_ds + sl_c1 * 16 + sub_global)
                                     : make_float2(0, 0);
                    acc[0] = fmaf(xd0.x,
                                  fmaf(sc0_lo, static_cast<float>(s_lo[0]),
                                       sc0_hi * static_cast<float>(s_hi[0])),
                                  acc[0]);
                    acc[1] = fmaf(xd1.x,
                                  fmaf(sc0_lo, static_cast<float>(s_lo[1]),
                                       sc0_hi * static_cast<float>(s_hi[1])),
                                  acc[1]);
                    acc[2] = fmaf(xd0.x,
                                  fmaf(sc1_lo, static_cast<float>(s_lo[2]),
                                       sc1_hi * static_cast<float>(s_hi[2])),
                                  acc[2]);
                    acc[3] = fmaf(xd1.x,
                                  fmaf(sc1_lo, static_cast<float>(s_lo[3]),
                                       sc1_hi * static_cast<float>(s_hi[3])),
                                  acc[3]);
                }
            }
        };

        run_sb(0, 0);
        __syncwarp();
        const int next_u = u + u_step;
        if (next_u < u_count) {
            issue_sb(next_u, 0, 0);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        run_sb(1, 1);
        __syncwarp();

        if (sl_c0 >= 0) {
            const float w0 = swts[sl_c0];
            out_r0[0] = __fadd_rn(out_r0[0], __fmul_rn(w0, round_bf16(acc[0])));
            out_r1[0] = __fadd_rn(out_r1[0], __fmul_rn(w0, round_bf16(acc[2])));
        }
        if (sl_c1 >= 0) {
            const float w1 = swts[sl_c1];
            out_r0[1] = __fadd_rn(out_r0[1], __fmul_rn(w1, round_bf16(acc[1])));
            out_r1[1] = __fadd_rn(out_r1[1], __fmul_rn(w1, round_bf16(acc[3])));
        }
    }

    wred[warp][col0][g] = out_r0[0];
    wred[warp][col1][g] = out_r0[1];
    wred[warp][col0][g + 8] = out_r1[0];
    wred[warp][col1][g + 8] = out_r1[1];
    __syncthreads();
    finish_down_16r_tile<kH, k_warps, Tree, SplitU>(tile, sp, tid, m, wred, sbuf, split_partial,
                                                    split_counters, conv_w, conv_state, out,
                                                    conv_hist, tree_mask);
}

template <int kH, int kI, int kExperts, ExpertFormat kF, l2::Evict kE>
void launch_down_q4_fast(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                         const Expert& expert, const float* conv_w, float* conv_state,
                         float* out_f32, float* conv_hist_f32, const uint8_t* active_tree_mask,
                         const Workspace& ws, const LaunchPolicy& policy, bool use_tree,
                         bool enable_pdl, cudaStream_t stream) {
    const auto* w = static_cast<const uint8_t*>(expert.w2);
    if (m == 1) {
        if constexpr (kF == ExpertFormat::q4_k || kF == ExpertFormat::q5_k ||
                      kF == ExpertFormat::q6_k) {
            const bool use_2w = (kH / 2) < (policy.sms * 8);
            dispatch_bool(use_2w, [&](auto w2_c) {
                constexpr int k_wpr = std::decay_t<decltype(w2_c)>::value ? 2 : 1;
                CUDA_CHECK(pdl_launch(moe_down_kquant_m1_direct_kernel<kH, kI, kF, kE, k_wpr>,
                                      dim3(kH / 2), dim3(64 * k_wpr), 0, stream, enable_pdl,
                                      act_bf16, idx, wts, w, conv_w, conv_state, out_f32,
                                      conv_hist_f32));
            });
        } else {
            CUDA_CHECK(pdl_launch(moe_down_q8_m1_fast_kernel<kH, kI, kF, kE>, dim3(kH / 8),
                                  dim3(256), 0, stream, enable_pdl, act_bf16, idx, wts, w, conv_w,
                                  conv_state, out_f32, conv_hist_f32));
        }
    } else if (m >= 4 && policy.cc >= 80 && is_kquant_fast_format(kF)) {
        const int nslots = m * k_topk;
        const std::size_t total_blks = static_cast<std::size_t>(nslots) * (kI / 32);
        const std::size_t qs_bytes = math::align_up(total_blks * 8 * sizeof(uint32_t), 256u);
        const std::size_t ds_bytes = total_blks * sizeof(float2);
        const std::size_t q8_total = math::align_up(qs_bytes + ds_bytes, 256u);
        const std::size_t split_u_bytes = decode_split_u_bytes(kH);
        const std::size_t cnt_need = static_cast<std::size_t>(down_tiles(kH)) * sizeof(uint32_t);
        const bool want_split_u = (policy.sms > down_tiles(kH)) && (ws.counters != nullptr) &&
                                  (ws.counter_bytes >= cnt_need);
        const bool use_s8_sb = (ws.scratch != nullptr && ws.scratch_bytes >= qs_bytes + ds_bytes);
        if (use_s8_sb) {
            auto* q8_qs = static_cast<uint32_t*>(ws.scratch);
            auto* q8_ds =
                reinterpret_cast<float2*>(static_cast<uint8_t*>(ws.scratch) + qs_bytes);
            const bool split_u = want_split_u && (ws.scratch_bytes >= q8_total + split_u_bytes);
            auto* split_p = split_u
                                ? reinterpret_cast<float*>(static_cast<uint8_t*>(ws.scratch) +
                                                           q8_total)
                                : nullptr;
            detail::launch_quantize_q8_mma_u4(act_bf16, nslots, kI, q8_qs, q8_ds, enable_pdl,
                                              stream);
            for_bools(
                [&](auto tree_c, auto split_c) {
                    constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                    constexpr auto k_fn =
                        moe_down_kquant_s8_sb_db_kernel<kH, kI, kExperts, kF,
                                                        std::decay_t<decltype(tree_c)>::value,
                                                        k_sp, kE>;
                    set_smem_carveout_once(k_fn, 100);
                    CUDA_CHECK(pdl_launch(k_fn, dim3(kH / 16, k_sp ? 2u : 1u), dim3(128), 0,
                                          stream, enable_pdl, q8_qs, q8_ds, idx, wts, w, m, conv_w,
                                          conv_state, out_f32, conv_hist_f32, active_tree_mask,
                                          split_p, ws.counters));
                },
                use_tree, split_u);
            return;
        }
        dispatch_bool(use_tree, [&](auto tree_c) {
            CUDA_CHECK(pdl_launch(
                moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                         std::decay_t<decltype(tree_c)>::value, kE>,
                dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m, conv_w,
                conv_state, out_f32, conv_hist_f32, active_tree_mask));
        });
    } else {
        const int nslots = m * k_topk;
        const std::size_t q8_bytes =
            static_cast<std::size_t>(nslots) * (kI / 32) * sizeof(Q8Block);
        if (ws.scratch != nullptr && ws.scratch_bytes >= q8_bytes) {
            auto* q_act = static_cast<Q8Block*>(ws.scratch);
            CUDA_CHECK(pdl_launch(
                quantize_q8_1_global_kernel<kI, k_q8_needs_sum<kF>>, dim3(nslots),
                dim3(64), 0, stream, enable_pdl, act_bf16, nslots, q_act));
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_preq_kernel<kH, kI, kExperts, kF,
                                                  std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 4), dim3(256), 0, stream, enable_pdl, q_act, idx, wts, w, m, conv_w,
                    conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        } else {
            dispatch_bool(use_tree, [&](auto tree_c) {
                CUDA_CHECK(pdl_launch(
                    moe_down_q8_multi_kernel<kH, kI, kExperts, kF,
                                             std::decay_t<decltype(tree_c)>::value, kE>,
                    dim3(kH / 8), dim3(128), 0, stream, enable_pdl, act_bf16, idx, wts, w, m,
                    conv_w, conv_state, out_f32, conv_hist_f32, active_tree_mask));
            });
        }
    }
}

}  // namespace

void down_kquant(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                 const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                 float* conv_hist_f32, const uint8_t* active_tree_mask, const Workspace& ws,
                 const LaunchPolicy& policy, bool use_tree, bool evict_first, bool enable_pdl,
                 cudaStream_t stream) {
    constexpr int k_h = 2048;
    constexpr int k_i = 512;
    constexpr int k_experts = 256;
    auto dispatch_fmt = [&](auto fn) {
        switch (expert.w2_format) {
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
        dispatch_evict(evict_first, [&](auto evict_c) {
            launch_down_q4_fast<k_h, k_i, k_experts, std::decay_t<decltype(fmt_tag)>::value,
                                std::decay_t<decltype(evict_c)>::value>(
                act_bf16, m, idx, wts, expert, conv_w, conv_state, out_f32, conv_hist_f32,
                active_tree_mask, ws, policy, use_tree, enable_pdl, stream);
        });
    });
}

}  // namespace seppia::kernels::moe::detail
