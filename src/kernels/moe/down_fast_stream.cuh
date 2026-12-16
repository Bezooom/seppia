#pragma once

#include "kernels/moe/decode_formats.cuh"

#ifndef SEPPIA_MOE_KERNEL_NS
#define SEPPIA_MOE_KERNEL_NS portable
#endif

namespace seppia::kernels::moe::detail {
namespace SEPPIA_MOE_KERNEL_NS {

template <int k_rows, int k_stride = k_rows, int kH = k_h>
__device__ __forceinline__ void finish_down_m1_ybuf(int tile, const float (&ybuf)[k_topk][k_stride],
                                                    const float* wts, const float* conv_w,
                                                    float* conv_state, float* out,
                                                    float* conv_hist) {
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x < k_rows) {
        const int r = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (int u = 0; u < k_topk; ++u) {
            s = __fadd_rn(s, __fmul_rn(pdl_load_gpu_relaxed_f32(wts + u), ybuf[u][r]));
        }
        apply_down_epilogue_m1<kH>(tile * k_rows + r, round_bf16(s), conv_w, conv_state, out,
                                   conv_hist);
    }
}

template <int kH, int kI, int kRows, l2::Evict E, bool Pipe>
__global__ void __launch_bounds__((kRows == 4) ? 128 : 64, (kRows == 4) ? 8 : 16)
moe_down_m1_stream_nvfp4_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                const uint8_t* __restrict__ ws, const float* __restrict__ wfactor,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist) {
    static_assert((kRows == 2 || kRows == 4) && k_topk == 8);
    constexpr int k_lanes = (kRows == 4) ? 16 : 8;
    constexpr int k_lane_shift = (kRows == 4) ? 4 : 3;
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_cb = FastLayout<0>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<0>::scale_bytes(k_k);
    constexpr int k_chunks = k_k / 32;
    constexpr int k_steps = (kRows * k_chunks) / k_lanes;
    constexpr int k_sc_u4 = (kRows * k_sb) / 16;
    static_assert((kRows * k_chunks) % k_lanes == 0 && (kRows * k_sb) % 16 == 0 &&
                  k_sc_u4 <= 2 * k_lanes);
    constexpr int k_batch = (k_steps % 3 == 0) ? 3 : 2;

    __shared__ uint4 sc_sh[k_topk][k_sc_u4];
    __shared__ float ybuf[k_topk][kRows];

    const int exp_slot = static_cast<int>(threadIdx.x) >> k_lane_shift;
    const int hl = static_cast<int>(threadIdx.x) & (k_lanes - 1);
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    // idx is read before pdl_wait because router completed before moe_up triggered dependents.
    const int e = pdl_load_gpu_relaxed_i32(idx + exp_slot);
    const float factor = ld_ro_weight_f32(wfactor + e);
    const std::size_t row_base =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * kRows;
    const uint8_t* wbase = w + row_base * k_cb;
    const uint8_t* sbase = ws + row_base * k_sb;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(sc_sh[exp_slot]);

    if (hl < k_sc_u4) {
        sc_sh[exp_slot][hl] = l2::ld_stream_256b<E>(sbase + 16 * hl, wpol);
    }
    if constexpr (k_sc_u4 > k_lanes) {
        if (hl < k_sc_u4 - k_lanes) {
            sc_sh[exp_slot][k_lanes + hl] = l2::ld_stream<E>(sbase + 16 * (k_lanes + hl), wpol);
        }
    }

    auto reduce_exp = [](float v) {
        if constexpr (k_lanes == 16) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return v;
    };

    if constexpr (k_chunks == 16 && k_lanes == 16) {
        uint4 q_nxt = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
        __syncwarp();
        pdl_wait();
#pragma unroll 1
        for (int r = 0; r < kRows; ++r) {
            const uint4 q = q_nxt;
            if (r + 1 < kRows) {
                q_nxt = l2::ld_stream_256b<E>(wbase + 16 * (16 * (r + 1) + hl), wpol);
            }
            const float a = reduce_exp(dot_nvfp4_chunk_const(q, sc16[16 * r + hl], xrow + 32 * hl));
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(a * factor);
        }
    } else if constexpr (k_chunks == 16) {
        __syncwarp();
        pdl_wait();
#pragma unroll 1
        for (int r = 0; r < kRows; ++r) {
            float a = 0.0f;
            for (int c = hl; c < 16; c += k_lanes) {
                const uint4 q = l2::ld_stream_256b<E>(wbase + 16 * (16 * r + c), wpol);
                a += dot_nvfp4_chunk_const(q, sc16[16 * r + c], xrow + 32 * c);
            }
            a = reduce_exp(a);
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(a * factor);
        }
    } else {
        float acc[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
        auto accum_chunk = [&](int s, uint4 q) {
            const int ic = k_lanes * s + hl;
            const int r_lo = (k_lanes * s) / k_chunks;
            const int split_lane = (r_lo + 1) * k_chunks - k_lanes * s;
            const int c_idx = (split_lane >= k_lanes)
                                  ? (ic - r_lo * k_chunks)
                                  : (hl < split_lane ? (ic - r_lo * k_chunks) : (hl - split_lane));
            const float d = dot_nvfp4_chunk_const(q, sc16[ic], xrow + 32 * c_idx);
            const int r = (split_lane >= k_lanes || hl < split_lane) ? r_lo : (r_lo + 1);
#pragma unroll
            for (int k = 0; k < kRows; ++k) {
                if (r == k) acc[k] += d;
            }
        };

        if constexpr (Pipe) {
#if SEPPIA_HAS_BLACKWELL_CVT
            uint4 q0 = l2::ld_stream_256b<E>(wbase + 16 * hl, wpol);
            uint4 q1 = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes + hl), wpol);
            __syncwarp();
            pdl_wait();
#pragma unroll 1
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = q0;
                q0 = q1;
                if (s + 2 < k_steps) {
                    q1 = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (s + 2) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#else
            uint4 ring[k_batch];
#pragma unroll
            for (int s = 0; s < k_batch; ++s) {
                ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * s + hl), wpol);
            }
            __syncwarp();
            pdl_wait();
#pragma unroll
            for (int s = 0; s < k_steps; ++s) {
                const uint4 q = ring[s % k_batch];
                if (s + k_batch < k_steps) {
                    ring[s % k_batch] =
                        l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (s + k_batch) + hl), wpol);
                }
                accum_chunk(s, q);
            }
#endif
        } else {
            __syncwarp();
#pragma unroll
            for (int base = 0; base < k_steps; base += k_batch) {
                uint4 qv[k_batch];
#pragma unroll
                for (int b = 0; b < k_batch; ++b) {
                    qv[b] = l2::ld_stream_256b<E>(wbase + 16 * (k_lanes * (base + b) + hl), wpol);
                }
                if (base == 0) pdl_wait();
#pragma unroll
                for (int b = 0; b < k_batch; ++b) accum_chunk(base + b, qv[b]);
            }
        }

#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float v = reduce_exp(acc[r]);
            if (hl == 0) ybuf[exp_slot][r] = round_bf16(v * factor);
        }
    }
    finish_down_m1_ybuf<kRows, kRows, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, l2::Evict E, int kRows = 4>
__global__ void __launch_bounds__(k_topk * 32, 4)
moe_down_m1_fp8_block_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                             const float* __restrict__ wts, const uint8_t* __restrict__ w,
                             const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                             float* __restrict__ conv_state, float* __restrict__ out,
                             float* __restrict__ conv_hist) {
    static_assert((kI % 512) == 0 && (kH % kRows) == 0);
    constexpr int k_steps = kI / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kI);
    __shared__ float ybuf[k_topk][kRows + 1];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    const std::size_t row0 =
        static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(tile) * kRows;
    const uint16_t* xrow = act + static_cast<std::size_t>(warp) * kI;

    float acc[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;

    uint4 nxt[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        nxt[r] = l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + static_cast<std::size_t>(lane) * 16,
                                       wpol);
    }
    pdl_wait();

    auto accum_step = [&](const uint4 (&cur)[kRows], int s) {
        const int xoff = s * 512 + lane * 16;
        const uint4 x0 = pdl_ldg_dep_u4(xrow + xoff);
        const uint4 x1 = pdl_ldg_dep_u4(xrow + xoff + 8);
        const int sb = s * 4 + (lane >> 3);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const auto* sr =
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0 + r, kI));
            acc[r] = fmaf(dot_fp8_u4_bf16(cur[r], x0, x1), ld_ro_weight_f32(sr + sb), acc[r]);
        }
    };

    if constexpr (k_steps == 1) {
        accum_step(nxt, 0);
    } else {
#pragma unroll 1
        for (int s = 0; s < k_steps; ++s) {
            uint4 cur[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) cur[r] = nxt[r];
            if (s + 1 < k_steps) {
                const std::size_t noff = static_cast<std::size_t>(s + 1) * 512 + lane * 16;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    nxt[r] = l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + noff, wpol);
                }
            }
            accum_step(cur, s);
        }
    }

#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float v = warp_reduce_sum(acc[r]);
        if (lane == 0) ybuf[warp][r] = round_bf16(v);
    }
    finish_down_m1_ybuf<kRows, kRows + 1, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, int kRows, int kWarps, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__(kWarps * 32, (kWarps <= 4) ? 8 : 4)
moe_down_multi_fp8_block_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                const uint8_t* __restrict__ ws, int m,
                                const float* __restrict__ conv_w, float* __restrict__ conv_state,
                                float* __restrict__ out, float* __restrict__ conv_hist,
                                const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert((kI % 512) == 0 && (kH % 128) == 0 && (128 % kRows) == 0);
    static_assert(kRows == 2 || kRows == 4);
    constexpr int k_steps = kI / 512;
    constexpr int k_cb = FastLayout<2>::code_bytes(kI);
    constexpr int k_row_shift = (kRows == 4) ? 2 : 1;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    __shared__ float wacc[kWarps][k_max_m][kRows];
    __shared__ float sbuf[k_max_m][kRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    if (warp == 0) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, m * k_topk, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    if (lane < m * kRows) {
        wacc[warp][lane >> k_row_shift][lane & (kRows - 1)] = 0.0f;
    }
    __syncthreads();

    const int u_count = nuniq;
    const std::size_t row_off = static_cast<std::size_t>(tile) * kRows;

    if constexpr (k_steps == 1) {
        uint4 nxt[kRows];
        if (warp < u_count) {
            const std::size_t row0 = static_cast<std::size_t>(uexp[warp]) * kH + row_off;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                nxt[r] = l2::ld_stream_256b<E>(
                    w + (row0 + r) * k_cb + static_cast<std::size_t>(lane) * 16, wpol);
            }
        }
        pdl_wait();

#pragma unroll 1
        for (int u = warp; u < u_count; u += kWarps) {
            uint4 cur[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) cur[r] = nxt[r];
            const std::size_t row0 = static_cast<std::size_t>(uexp[u]) * kH + row_off;
            const float sc = ld_ro_weight_f32(
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0, kI)) +
                (lane >> 3));
            if (u + kWarps < u_count) {
                const std::size_t nrow0 =
                    static_cast<std::size_t>(uexp[u + kWarps]) * kH + row_off;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    nxt[r] = l2::ld_stream_256b<E>(
                        w + (nrow0 + r) * k_cb + static_cast<std::size_t>(lane) * 16, wpol);
                }
            }
            uint64_t mask = umask[u];
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                const uint16_t* xrow = act + static_cast<std::size_t>(sl) * kI + lane * 16;
                const uint4 x0 = pdl_ldg_dep_u4(xrow);
                const uint4 x1 = pdl_ldg_dep_u4(xrow + 8);
                const int mi = sl >> 3;
                const float wt = swts[sl];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float v = warp_reduce_sum(dot_fp8_u4_bf16(cur[r], x0, x1) * sc);
                    if (lane == 0) {
                        wacc[warp][mi][r] =
                            __fadd_rn(wacc[warp][mi][r], __fmul_rn(wt, round_bf16(v)));
                    }
                }
            }
        }
    } else {
        pdl_wait();
#pragma unroll 1
        for (int u = warp; u < u_count; u += kWarps) {
            const std::size_t row0 = static_cast<std::size_t>(uexp[u]) * kH + row_off;
            const auto* sr =
                reinterpret_cast<const float*>(FastLayout<2>::scale_row_ptr(ws, row0, kI));
            uint64_t mask = umask[u];
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                float acc[kRows];
#pragma unroll
                for (int r = 0; r < kRows; ++r) acc[r] = 0.0f;
#pragma unroll 1
                for (int s = 0; s < k_steps; ++s) {
                    const int xoff = s * 512 + lane * 16;
                    const uint4 x0 = pdl_ldg_dep_u4(act + static_cast<std::size_t>(sl) * kI + xoff);
                    const uint4 x1 =
                        pdl_ldg_dep_u4(act + static_cast<std::size_t>(sl) * kI + xoff + 8);
                    const float sc = ld_ro_weight_f32(sr + s * 4 + (lane >> 3));
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        const uint4 cw =
                            l2::ld_stream_256b<E>(w + (row0 + r) * k_cb + xoff, wpol);
                        acc[r] = fmaf(dot_fp8_u4_bf16(cw, x0, x1), sc, acc[r]);
                    }
                }
                const int mi = sl >> 3;
                const float wt = swts[sl];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const float v = warp_reduce_sum(acc[r]);
                    if (lane == 0) {
                        wacc[warp][mi][r] = __fadd_rn(wacc[warp][mi][r], __fmul_rn(wt, round_bf16(v)));
                    }
                }
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < m * kRows) {
        const int r = tid & (kRows - 1);
        const int mi = tid >> k_row_shift;
        float s = 0.0f;
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) s = __fadd_rn(s, wacc[wp][mi][r]);
        const float rounded = round_bf16(s);
        if (!Tree && conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * kH + row_off + r] = rounded;
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if (Tree || conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<kRows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                             tree_mask);
    }
}

template <int kH, int kI, int k_fmt, l2::Evict E, int kRows = 8>
__global__ void __launch_bounds__(k_topk * 32, (kRows <= 2) ? 6 : 4)
moe_down_m1_warp_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w,
                        const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                        float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist) {
    static_assert(k_fmt == 1 || k_fmt == 2);
    static_assert(kRows == 2 || kRows == 4 || kRows == 8);
    constexpr int k_k = kI;
    constexpr int k_r = kH;
    constexpr int k_lpr = 32 / kRows;
    constexpr int k_lpr_shift = (kRows == 8) ? 2 : ((kRows == 4) ? 3 : 4);
    constexpr int k_steps = kI / (k_lpr * 32);
    static_assert(kI % (k_lpr * 32) == 0);
    constexpr int k_cb = FastLayout<k_fmt>::code_bytes(k_k);

    __shared__ float ybuf[k_topk][kRows + 1];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> k_lpr_shift;
    const int t = lane & (k_lpr - 1);
    const int tile = blockIdx.x;
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_dep_i32(idx + warp);
    const std::size_t row =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * kRows + g;
    const uint8_t* wrow = w + row * k_cb;
    const uint8_t* srow = FastLayout<k_fmt>::scale_row_ptr(ws, row, k_k);
    const uint16_t* xrow = act + static_cast<std::size_t>(warp) * k_k;

    FastChunk<k_fmt> nxt = load_fast_chunk<k_fmt, E>(wrow, srow, t, wpol);
    pdl_wait();

    float acc = 0.0f;
    auto accum_chunk = [&](const FastChunk<k_fmt>& cur, int c) {
        uint32_t xv[16];
        load_x_chunk(xrow + 32 * c, xv);
        acc += dot_fp8_chunk<k_fmt>(cur, xv);
    };
    if constexpr (k_steps == 1) {
        accum_chunk(nxt, t);
    } else {
#pragma unroll 1
        for (int step = 0; step < k_steps; ++step) {
            const FastChunk<k_fmt> cur = nxt;
            const int c = k_lpr * step + t;
            if (step + 1 < k_steps) {
                nxt = load_fast_chunk<k_fmt, E>(wrow, srow, c + k_lpr, wpol);
            }
            accum_chunk(cur, c);
        }
    }

#pragma unroll
    for (int off = k_lpr / 2; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (t == 0) ybuf[warp][g] = round_bf16(acc);
    finish_down_m1_ybuf<kRows, kRows + 1, kH>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <l2::Evict E>
__global__ void __launch_bounds__(128, 8)
moe_down_m1_stream2_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                 const uint8_t* __restrict__ ws, const float* __restrict__ conv_w,
                                 float* __restrict__ conv_state, float* __restrict__ out,
                                 float* __restrict__ conv_hist) {
    constexpr int k_k = k_i;
    constexpr int k_r = k_h;
    constexpr int k_cb = FastLayout<1>::code_bytes(k_k);
    constexpr int k_sb = FastLayout<1>::scale_bytes(k_k);
    constexpr int k_u4_row = k_cb / 16;
    constexpr int k_rows = 2;

    __shared__ uint8_t sc_sh[k_topk][k_rows * k_sb];
    __shared__ float ybuf[k_topk][k_rows];

    const int exp_slot = threadIdx.x >> 4;
    const int hl = threadIdx.x & 15;
    const int tile = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<E>();

    const int e = pdl_load_gpu_relaxed_i32(idx + exp_slot);
    const std::size_t row_base =
        static_cast<std::size_t>(e) * k_r + static_cast<std::size_t>(tile) * k_rows;
    const uint8_t* wbase = w + row_base * k_cb;
    const uint16_t* xrow = act + static_cast<std::size_t>(exp_slot) * k_k;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[exp_slot]);
    load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

    uint4 ring[3];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        ring[s] = l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
    }
    __syncwarp();
    pdl_wait();

    float a0 = 0.0f;
    float a1 = 0.0f;
#pragma unroll 1
    for (int base = 0; base < 9; base += 3) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int s = base + b;
            const uint4 q = ring[b];
            if (s + 3 < 9) {
                ring[b] = l2::ld_stream_256b<E>(wbase + 16 * (16 * (s + 3) + hl), wpol);
            }
            const int iu = 16 * s + hl;
            const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
            const int u_in_row = is_r1 ? (iu - k_u4_row) : iu;
            const float d =
                dot_mxfp8_u4_bf16(q, sc_sh[exp_slot][iu >> 1], xrow + 16 * u_in_row);
            if (!is_r1) a0 += d;
            else a1 += d;
        }
    }
    a0 = half_warp_reduce_sum(a0);
    a1 = half_warp_reduce_sum(a1);
    if (hl == 0) {
        ybuf[exp_slot][0] = round_bf16(a0);
        ybuf[exp_slot][1] = round_bf16(a1);
    }
    finish_down_m1_ybuf<k_rows>(tile, ybuf, wts, conv_w, conv_state, out, conv_hist);
}

template <int kH, int kI, int kExperts, l2::Evict E, bool Tree = false>
__global__ void __launch_bounds__(128, 8)
moe_down_multi_stream_mxfp8_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                                   const float* __restrict__ wts, const uint8_t* __restrict__ w,
                                   const uint8_t* __restrict__ ws, int m,
                                   const float* __restrict__ conv_w,
                                   float* __restrict__ conv_state, float* __restrict__ out,
                                   float* __restrict__ conv_hist,
                                   const uint8_t* __restrict__ tree_mask = nullptr) {
    static_assert(kH == 2304 && kI == 1152);
    constexpr int k_cb = FastLayout<1>::code_bytes(kI);
    constexpr int k_sb = FastLayout<1>::scale_bytes(kI);
    constexpr int k_rows = 2;
    constexpr int k_tiles = kH / k_rows;
    constexpr int k_row_units = k_cb / 16;

    __shared__ int uexp[k_topk * k_max_m];
    __shared__ uint64_t umask[k_topk * k_max_m];
    __shared__ float swts[k_topk * k_max_m];
    __shared__ uint8_t first_lo_slot[kExperts];
    __shared__ uint32_t hi_for_lo[32];
    __shared__ int nuniq;
    alignas(16) __shared__ uint8_t sc_sh[8][k_rows * k_sb];
    __shared__ float wacc[8][k_max_m][k_rows];
    __shared__ float sbuf[k_max_m][k_rows];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const uint32_t hmask = lane_group_mask<16>();
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<E>();

    if (tid < 32) {
        load_wts_and_compact_warp0<kExperts>(idx, wts, m * k_topk, uexp, umask, swts, &nuniq,
                                             first_lo_slot, hi_for_lo);
    }
    __syncthreads();
    pdl_wait();

    const int u_count = nuniq;
    auto* sc_u32 = reinterpret_cast<uint32_t*>(sc_sh[hw]);

    auto accum_slot = [&](int sl, float a0, float a1) {
        a0 = half_warp_reduce_sum(a0);
        a1 = half_warp_reduce_sum(a1);
        if (hl == 0) {
            const int mi = sl >> 3;
            const float wt = swts[sl];
            wacc[hw][mi][0] = __fadd_rn(wacc[hw][mi][0], __fmul_rn(wt, round_bf16(a0)));
            wacc[hw][mi][1] = __fadd_rn(wacc[hw][mi][1], __fmul_rn(wt, round_bf16(a1)));
        }
    };

#pragma unroll 1
    for (int tile = static_cast<int>(blockIdx.x); tile < k_tiles; tile += grid_x) {
        if (hl == 0) {
#pragma unroll
            for (int mi = 0; mi < k_max_m; ++mi) {
                if (mi < m) {
                    wacc[hw][mi][0] = 0.0f;
                    wacc[hw][mi][1] = 0.0f;
                }
            }
        }
        const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;

#pragma unroll 1
        for (int u = hw; u < u_count; u += 8) {
            const int e = uexp[u];
            uint64_t mask = umask[u];
            if (mask == 0ULL) continue;
            const std::size_t row_base = static_cast<std::size_t>(e) * kH + tile_row;
            const uint8_t* wbase = w + row_base * k_cb;
            load_stream_u32_16<(k_rows * k_sb) / 4, E>(sc_u32, ws + row_base * k_sb, hl, wpol);

            auto load_step = [&](int s) -> uint4 {
                return l2::ld_stream_256b<E>(wbase + 16 * (16 * s + hl), wpol);
            };

            uint4 q0 = load_step(0);
            uint4 q1 = load_step(1);
            __syncwarp(hmask);
#pragma unroll 1
            while (mask != 0ULL) {
                const int sl0 = __ffsll(static_cast<long long>(mask)) - 1;
                mask &= mask - 1ULL;
                const uint16_t* x0 = act + static_cast<std::size_t>(sl0) * kI;
                if (mask == 0ULL) {
                    float a0 = 0.0f;
                    float a1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float d =
                            dot_mxfp8_u4_bf16(q, sc_sh[hw][iu >> 1], x0 + 16 * u_idx);
                        if (!is_r1) a0 += d;
                        else a1 += d;
                    }
                    accum_slot(sl0, a0, a1);
                } else {
                    const int sl1 = __ffsll(static_cast<long long>(mask)) - 1;
                    mask &= mask - 1ULL;
                    const uint16_t* x1 = act + static_cast<std::size_t>(sl1) * kI;
                    float a0_0 = 0.0f;
                    float a1_0 = 0.0f;
                    float a0_1 = 0.0f;
                    float a1_1 = 0.0f;
#pragma unroll 1
                    for (int s = 0; s < 9; ++s) {
                        const uint4 q = q0;
                        q0 = q1;
                        if (s + 2 < 9) q1 = load_step(s + 2);
                        const int iu = 16 * s + hl;
                        const bool is_r1 = (s > 4) || (s == 4 && hl >= 8);
                        const int u_idx = is_r1 ? (iu - k_row_units) : iu;
                        const float2 d = dot_mxfp8_u4_bf16_2(q, sc_sh[hw][iu >> 1],
                                                             x0 + 16 * u_idx, x1 + 16 * u_idx);
                        if (!is_r1) {
                            a0_0 += d.x;
                            a0_1 += d.y;
                        } else {
                            a1_0 += d.x;
                            a1_1 += d.y;
                        }
                    }
                    accum_slot(sl0, a0_0, a1_0);
                    accum_slot(sl1, a0_1, a1_1);
                    if (mask != 0ULL) {
                        q0 = load_step(0);
                        q1 = load_step(1);
                    }
                }
            }
            if (u + 8 < u_count) __syncwarp(hmask);
        }

        __syncthreads();
        if (tid < m * k_rows) {
            const int r = tid & 1;
            const int mi = tid >> 1;
            float s = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < 8; ++g_idx) s = __fadd_rn(s, wacc[g_idx][mi][r]);
            sbuf[mi][r] = round_bf16(s);
        }
        __syncthreads();
        const bool last_tile = (tile + grid_x >= k_tiles);
        if (last_tile) pdl_trigger();
        apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                              tree_mask);
        if (!last_tile) __syncthreads();
    }
}


}  // namespace SEPPIA_MOE_KERNEL_NS
using namespace SEPPIA_MOE_KERNEL_NS;
}  // namespace seppia::kernels::moe::detail
