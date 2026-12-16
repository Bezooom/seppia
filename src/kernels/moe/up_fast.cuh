#pragma once

#include "kernels/moe/decode_formats.cuh"

#ifndef SEPPIA_MOE_KERNEL_NS
#define SEPPIA_MOE_KERNEL_NS portable
#endif

namespace seppia::kernels::moe::detail {
namespace SEPPIA_MOE_KERNEL_NS {

template <bool k_softcap>
__device__ __forceinline__ void store_swiglu_slot(std::size_t oi, float ag, float au,
                                                  const float2* __restrict__ delta_gu,
                                                  uint16_t* __restrict__ out,
                                                  float swiglu_limit = 0.0f) {
    if (delta_gu != nullptr) {
        const float2 dg = delta_gu[oi];
        ag += dg.x;
        au += dg.y;
    }
    out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au, swiglu_limit));
}


template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_m1,
          bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__((kH / 128) * 32, 1)
moe_up_compact_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                      const float2* __restrict__ delta_gu = nullptr, float swiglu_limit = 0.0f) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c = 4 * warp + t;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    if constexpr (k_m1) {
        const int u = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + u);
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k), c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k), c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, g == 0 ? x : nullptr, c, d);
        if (t == 0) {
            red[warp][g][0] = d[0];
            red[warp][g][2] = d[2];
        }
        __syncthreads();
        if (warp != 0) return;
        if (lane < k_tile) {
            const int r = lane & 7;
            const int hi = lane >> 3;
            float s = 0.0f;
#pragma unroll
            for (int ww = 0; ww < D::k_up_warps; ++ww) s += red[ww][r][hi ? 2 : 0];
            tile_out[lane][0] = s;
        }
        __syncwarp();
        if (lane < 8) {
            float gate = k_split ? tile_out[lane][0] : tile_out[2 * lane][0];
            float up = k_split ? tile_out[lane + 8][0] : tile_out[2 * lane + 1][0];
            const std::size_t oi = static_cast<std::size_t>(u) * kI + tile * 8 + lane;
            if (delta_gu != nullptr) {
                const float2 dg = delta_gu[oi];
                gate += dg.x;
                up += dg.y;
            }
            out[oi] = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up, swiglu_limit));
        }
        return;
    }

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const FastWeights<k_fmt> fw{
            load_fast_chunk<k_fmt, E>(w + row0 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k), c, pol),
            load_fast_chunk<k_fmt, E>(w + row1 * k_cb,
                                      FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k), c, pol),
            k_fmt == 0 ? wfactor[e] : 1.0f};
        const bool on = g < m && (((umask[u] >> (8 * g)) & 0xFFu) != 0);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_fast_weights<k_fmt>(fw, on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr, c, d);
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, umask[u], d,
                                                             red, tile_out, out, delta_gu,
                                                             swiglu_limit);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_split, bool k_softcap,
          l2::Evict E>
__global__ void __launch_bounds__((kH / 256) * 32, 3)
moe_up_compact_w9_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                         const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                         const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out,
                         const float2* __restrict__ delta_gu = nullptr, float swiglu_limit = 0.0f) {
    constexpr int k_k = kH;
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);
    constexpr int k_warps = kH / 256;
    constexpr int k_half_chunks = kH / 64;

    __shared__ float red[k_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];
    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int c0 = 4 * warp + t;
    const int c1 = c0 + k_half_chunks;
    const uint64_t pol = l2::policy<E>();

    pdl_wait();
    pdl_trigger();

    const int nslots = m * k_topk;
    if (warp == 0) {
        compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, &nuniq, first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    const int u_count = nuniq;
    if (blockIdx.y >= u_count) return;

#pragma unroll 1
    for (int u = blockIdx.y; u < u_count; u += gridDim.y) {
        const int e = uexp[u];
        const uint64_t mask = umask[u];
        const float fac = k_fmt == 0 ? load_ro_f32(wfactor + e) : 1.0f;
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const uint8_t* w0 = w + row0 * k_cb;
        const uint8_t* s0 = FastLayout<k_fmt>::scale_row_ptr(ws, row0, k_k);
        const uint8_t* w1 = w + row1 * k_cb;
        const uint8_t* s1 = FastLayout<k_fmt>::scale_row_ptr(ws, row1, k_k);

        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);
        const uint16_t* xrow = on ? (x + static_cast<std::size_t>(g) * k_k) : nullptr;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const FastWeights<k_fmt> fa{load_fast_chunk<k_fmt, E>(w0, s0, c0, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c0, pol), fac};
        const FastWeights<k_fmt> fb{load_fast_chunk<k_fmt, E>(w0, s0, c1, pol),
                                    load_fast_chunk<k_fmt, E>(w1, s1, c1, pol), fac};
        mma_fast_weights<k_fmt>(fa, xrow, c0, d);
        mma_fast_weights<k_fmt>(fb, xrow, c1, d);
        store_up_tile<k_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d, red,
                                                       tile_out, out, delta_gu, swiglu_limit);
        if (u + gridDim.y < u_count) __syncthreads();
    }
}


template <int kH, int kI, bool k_split, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_fp8_block_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                           const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                           uint16_t* __restrict__ out,
                           const float2* __restrict__ delta_gu = nullptr,
                           float swiglu_limit = 0.0f) {
    static_assert((kH % 512) == 0 && (kI % 4) == 0);
    constexpr int k_steps = kH / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kH);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int task = static_cast<int>(blockIdx.x) * 4 + warp;
    const int exp_slot = task & (k_topk - 1);
    const int col = task >> 3;
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const std::size_t g_row = k_split ? (static_cast<std::size_t>(e) * (2 * kI) + col)
                                      : (static_cast<std::size_t>(e) * (2 * kI) + 2 * col);
    const std::size_t u_row = k_split ? (g_row + kI) : (g_row + 1);
    const uint8_t* wg_row = w + g_row * k_cb;
    const uint8_t* wu_row = w + u_row * k_cb;
    const auto* sg_row = reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, g_row, kH));
    const auto* su_row = reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, u_row, kH));

    uint4 ng = l2::ld_stream_256b<E>(wg_row + static_cast<std::size_t>(lane) * 16, wpol);
    uint4 nu = l2::ld_stream_256b<E>(wu_row + static_cast<std::size_t>(lane) * 16, wpol);

    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll
    for (int s = 0; s < k_steps; ++s) {
        const uint4 cg = ng;
        const uint4 cu = nu;
        if (s + 1 < k_steps) {
            const std::size_t noff = static_cast<std::size_t>(s + 1) * 512 + lane * 16;
            ng = l2::ld_stream_256b<E>(wg_row + noff, wpol);
            nu = l2::ld_stream_256b<E>(wu_row + noff, wpol);
        }
        const int xoff = s * 512 + lane * 16;
        const uint4 x0 = pdl_ldg_dep_u4(x + xoff);
        const uint4 x1 = pdl_ldg_dep_u4(x + xoff + 8);
        const int sb = s * 4 + (lane >> 3);
        const float scg = load_ro_f32(sg_row + sb);
        const float scu = load_ro_f32(su_row + sb);
        ag = fmaf(dot_fp8_u4_bf16(cg, x0, x1), scg, ag);
        au = fmaf(dot_fp8_u4_bf16(cu, x0, x1), scu, au);
    }

    ag = warp_reduce_sum(ag);
    au = warp_reduce_sum(au);
    pdl_trigger();
    if (lane == 0) {
        store_swiglu_slot<k_softcap>(static_cast<std::size_t>(exp_slot) * kI + col, ag, au,
                                     delta_gu, out, swiglu_limit);
    }
}


template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_nvfp4_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          const float* __restrict__ wfactor,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr,
                                          float swiglu_limit = 0.0f) {
    static_assert((kH % 256) == 0 && kH >= 512 && kI > 0 && k_topk == 8);
    constexpr int k_cb = FastLayout<0>::code_bytes(kH);
    constexpr int k_sb = FastLayout<0>::scale_bytes(kH);
    constexpr int k_chunks = kH / 32;
    constexpr int k_steps = (2 * k_chunks) / 16;
    constexpr int k_sc_u4 = (2 * k_sb) / 16;
    constexpr int k_total_tasks = k_topk * kI;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const int stride = k_topk * grid_x;
    const int task0 = hw * grid_x + static_cast<int>(blockIdx.x);
    const int exp_slot = task0 & (k_topk - 1);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[hw]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const float factor = load_ro_f32(wfactor + e);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int task = task0; task < k_total_tasks; task += stride) {
        const int col = task >> 3;
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        {
            const uint8_t* sbase = ws + row * k_sb;
#pragma unroll
            for (int b = 0; b + 16 <= k_sc_u4; b += 16) {
                sc_sh[hw][b + hl] = l2::ld_stream_256b<E>(sbase + 16 * (b + hl), wpol);
            }
            constexpr int k_sc_rem = k_sc_u4 % 16;
            if constexpr (k_sc_rem > 0) {
                if (hl < k_sc_rem) {
                    sc_sh[hw][(k_sc_u4 - k_sc_rem) + hl] =
                        l2::ld_stream<E>(sbase + 16 * ((k_sc_u4 - k_sc_rem) + hl), wpol);
                }
            }
        }

        float ag = 0.0f;
        float au = 0.0f;
#if SEPPIA_HAS_BLACKWELL_CVT
        uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
        uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 + hl), wpol);
        __syncwarp(hmask);
#pragma unroll 1
        for (int s = 0; s < k_steps; ++s) {
            const uint4 q = q0;
            q0 = q1;
            if (s + 2 < k_steps) {
                q1 = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 2) + hl), wpol);
            }
            const int ic = 16 * s + hl;
            const bool is_up = (k_chunks % 16 == 0) ? (s >= (k_chunks / 16)) : (ic >= k_chunks);
            const int c_idx = is_up ? (ic - k_chunks) : ic;
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
            if (!is_up) ag += d;
            else au += d;
        }
#else
        constexpr int k_batch = (k_steps % 3 == 0) ? 3 : ((k_steps % 2 == 0) ? 2 : 1);
        uint4 ring[k_batch];
#pragma unroll
        for (int s = 0; s < k_batch; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);
#pragma unroll 1
        for (int base = 0; base < k_steps; base += k_batch) {
#pragma unroll
            for (int b = 0; b < k_batch; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + k_batch < k_steps) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + k_batch) + hl), wpol);
                }
                const int ic = 16 * s + hl;
                const bool is_up = (k_chunks % 16 == 0) ? (s >= (k_chunks / 16)) : (ic >= k_chunks);
                const int c_idx = is_up ? (ic - k_chunks) : ic;
                const float d = dot_nvfp4_chunk_const(q, sc16[ic], x + 32 * c_idx);
                if (!is_up) ag += d;
                else au += d;
            }
        }
#endif
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag * factor, au * factor, delta_gu,
                                         out, swiglu_limit);
        }
        if (task + stride < k_total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_up_m1_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                          const int32_t* __restrict__ idx,
                                          const uint8_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws,
                                          uint16_t* __restrict__ out,
                                          const float2* __restrict__ delta_gu = nullptr,
                                          float swiglu_limit = 0.0f) {
    static_assert(kH == 2304 && kI == 1152 && k_topk == 8);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_total_tasks = k_topk * kI;

    __shared__ uint8_t sc_sh[k_topk][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int grid_x = static_cast<int>(gridDim.x);
    const int stride = k_topk * grid_x;
    const int task0 = hw * grid_x + static_cast<int>(blockIdx.x);
    const int exp_slot = task0 & (k_topk - 1);
    const uint64_t wpol = l2::policy<E>();
    const uint32_t hmask = lane_group_mask<16>();
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

    pdl_wait();
    const int e = pdl_load_dep_i32(idx + exp_slot);
    const std::size_t exp_row_base = static_cast<std::size_t>(e) * (2 * kI);
    const std::size_t out_exp_base = static_cast<std::size_t>(exp_slot) * kI;

#pragma unroll 1
    for (int task = task0; task < k_total_tasks; task += stride) {
        const int col = task >> 3;
        const std::size_t row = exp_row_base + static_cast<std::size_t>(2 * col);
        const uint8_t* wbase = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        uint4 ring[3];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
        }
        __syncwarp(hmask);

        float ag = 0.0f;
        float au = 0.0f;
#pragma unroll 1
        for (int base = 0; base < 18; base += 3) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const int s = base + b;
                const uint4 q = ring[b];
                if (s + 3 < 18) {
                    ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
                }
                const int iu = 16 * s + hl;
                const bool is_up = (s >= 9);
                const int u_in_row = is_up ? (iu - k_u4_row) : iu;
                const float d = dot_mxfp8_u4_bf16(q, sc_sh[hw][iu >> 1], x + 16 * u_in_row);
                if (!is_up) ag += d;
                else au += d;
            }
        }
        ag = half_warp_reduce_sum(ag);
        au = half_warp_reduce_sum(au);
        if (hl == 0) {
            store_swiglu_slot<k_softcap>(out_exp_base + col, ag, au, delta_gu, out, swiglu_limit);
        }
        if (task + stride < k_total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}

template <int kH, int kI, int kExperts, bool k_softcap, l2::Evict E>
__global__ void __launch_bounds__(128, 6)
moe_up_multi_stream_mxfp8_interleaved_kernel(const uint16_t* __restrict__ x,
                                             const int32_t* __restrict__ idx,
                                             const uint8_t* __restrict__ w,
                                             const uint8_t* __restrict__ ws, int m,
                                             uint16_t* __restrict__ out,
                                             const float2* __restrict__ delta_gu = nullptr,
                                             float swiglu_limit = 0.0f) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kH);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kH);
    constexpr int k_steps = 18;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][2 * k_sb];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const uint64_t wpol = l2::policy<E>();

    pdl_wait();
    if (tid < 32) {
        compact_unique_warp0<kExperts>(idx, m * k_topk, uexp, umask, &nuniq, first_lo_slot,
                                       hi_for_lo);
    }
    __syncthreads();

    const int total_tasks = nuniq * kI;
    const int stride = static_cast<int>(gridDim.x) * 8;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

#pragma unroll 1
    for (int task = static_cast<int>(blockIdx.x) * 8 + hw; task < total_tasks; task += stride) {
        const int u = task / kI;
        const int col = task - u * kI;
        const int e = uexp[u];
        const uint64_t mask = umask[u];

        uint32_t tok_mask = 0u;
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) {
            if (mi < m && ((mask >> (8 * mi)) & 0xFFu) != 0u) tok_mask |= (1u << mi);
        }
        if (tok_mask == 0u) continue;

        const std::size_t row =
            static_cast<std::size_t>(e) * (2 * kI) + static_cast<std::size_t>(2 * col);
        const uint8_t* wg = w + row * k_cb;
        load_stream_u32_16<(2 * k_sb) / 4, E>(sc_u32, ws + row * k_sb, hl, wpol);

        auto load_w_step = [&](int s) -> uint4 {
            return l2::ld_stream_256b<E>(wg + 16 * (16 * s + hl), wpol);
        };
        auto finish_tok = [&](int mi, float ag, float au) {
            ag = half_warp_reduce_sum(ag);
            au = half_warp_reduce_sum(au);
            if (hl == 0) {
                uint32_t km = static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu);
                if (delta_gu == nullptr) {
                    const uint16_t ab =
                        f32_to_bf16_bits(swiglu_act<k_softcap>(ag, au, swiglu_limit));
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        out[(static_cast<std::size_t>(mi) * k_topk + k) * kI + col] = ab;
                    }
                } else {
                    while (km != 0u) {
                        const int k = __ffs(km) - 1;
                        km &= km - 1u;
                        store_swiglu_slot<k_softcap>(
                            (static_cast<std::size_t>(mi) * k_topk + k) * kI + col, ag, au,
                            delta_gu, out, swiglu_limit);
                    }
                }
            }
        };

        uint4 q0 = load_w_step(0);
        uint4 q1 = load_w_step(1);
        __syncwarp(hmask);
#pragma unroll 1
        while (tok_mask != 0u) {
            const int mi0 = __ffs(tok_mask) - 1;
            tok_mask &= tok_mask - 1u;
            const uint16_t* x0 = x + static_cast<std::size_t>(mi0) * kH;
            if (tok_mask == 0u) {
                float ag = 0.0f;
                float au = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float d = dot_mxfp8_u4_bf16(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx);
                    if (!is_up) ag += d;
                    else au += d;
                }
                finish_tok(mi0, ag, au);
            } else {
                const int mi1 = __ffs(tok_mask) - 1;
                tok_mask &= tok_mask - 1u;
                const uint16_t* x1 = x + static_cast<std::size_t>(mi1) * kH;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                float ag1 = 0.0f;
                float au1 = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const uint4 q = q0;
                    q0 = q1;
                    if (s + 2 < k_steps) q1 = load_w_step(s + 2);
                    const int ic = 16 * s + hl;
                    const bool is_up = (s >= 9);
                    const int u_idx = is_up ? (ic - k_row_units) : ic;
                    const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][ic >> 1], x0 + 16 * u_idx,
                                                         x1 + 16 * u_idx);
                    if (!is_up) {
                        ag0 += d.x;
                        ag1 += d.y;
                    } else {
                        au0 += d.x;
                        au1 += d.y;
                    }
                }
                finish_tok(mi0, ag0, au0);
                finish_tok(mi1, ag1, au1);
                if (tok_mask != 0u) {
                    q0 = load_w_step(0);
                    q1 = load_w_step(1);
                }
            }
        }
        if (task + stride < total_tasks) __syncwarp(hmask);
    }
    pdl_trigger();
}


template <int kH, int kI, int kExperts, int k_fmt, bool k_softcap>
inline void launch_up_fast_impl(const uint16_t* x, int m, const int32_t* idx, const Expert& expert,
                                uint16_t* out, const LaunchPolicy& policy, bool split,
                                bool evict_first, bool enable_pdl, cudaStream_t stream,
                                const float2* delta_gu, float swiglu_limit = 0.0f) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    const int sms = policy.sms > 0 ? policy.sms : 82;
    const int gy =
        m == 1 ? k_topk
               : std::min(m * k_topk,
                          (k_fmt == 0 || k_fmt == 2) ? (policy.sms >= 100 ? 48 : 24) : 16);
    const dim3 grid(2 * kI / k_tile, gy);
    dispatch_bool(split, [&](auto split_c) {
        dispatch_evict(evict_first, [&](auto evict_c) {
            if constexpr (k_fmt == 0 && (kH % 256) == 0 && kH >= 512 && (kH / 256) <= 32) {
                if (m == 1 && !std::decay_t<decltype(split_c)>::value) {
                    const int grid_x = pick_persistent_grid(k_topk * kI, k_topk, sms, 4);
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_stream_nvfp4_interleaved_kernel<
                            kH, kI, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, wf, out,
                        delta_gu, swiglu_limit));
                    return;
                }
                if (m > 1) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_compact_w9_kernel<kH, kI, kExperts, 0,
                                                 std::decay_t<decltype(split_c)>::value, k_softcap,
                                                 std::decay_t<decltype(evict_c)>::value>,
                        grid, dim3((kH / 256) * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                        out, delta_gu, swiglu_limit));
                    return;
                }
            }
            if constexpr (kH == 2304 && kI == 1152 && kExperts == 128 && k_fmt == 1 &&
                          !std::decay_t<decltype(split_c)>::value) {
                if (m == 1) {
                    const int grid_x = pick_persistent_grid(k_topk * kI, k_topk, sms, 4);
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_stream_mxfp8_interleaved_kernel<
                            2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, out,
                        delta_gu, swiglu_limit));
                    return;
                }
                if (m > 1 && m <= 6) {
                    const int grid_x = sms * 8;
                    CUDA_CHECK(pdl_launch(
                        moe_up_multi_stream_mxfp8_interleaved_kernel<
                            2304, 1152, 128, k_softcap,
                            std::decay_t<decltype(evict_c)>::value>,
                        dim3(grid_x), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, m, out,
                        delta_gu, swiglu_limit));
                    return;
                }
            }
            if constexpr (k_fmt == 2 && (kH % 512) == 0 && (kI % 4) == 0) {
                if (m == 1) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_fp8_block_kernel<kH, kI, std::decay_t<decltype(split_c)>::value,
                                                   k_softcap,
                                                   std::decay_t<decltype(evict_c)>::value>,
                        dim3((k_topk * kI) / 4), dim3(128), 0, stream, enable_pdl, x, idx, w, ws,
                        out, delta_gu, swiglu_limit));
                    return;
                }
            }
            dispatch_bool(m == 1, [&](auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(m1_c)>::value, k_softcap,
                                          std::decay_t<decltype(evict_c)>::value>,
                    grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                    out, delta_gu, swiglu_limit));
            });
        });
    });
}


}  // namespace SEPPIA_MOE_KERNEL_NS
using namespace SEPPIA_MOE_KERNEL_NS;
}  // namespace seppia::kernels::moe::detail
