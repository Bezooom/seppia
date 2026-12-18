#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/nvfp4_quant.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/common.cuh"
#include "kernels/moe/decode_formats.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_mxfp4_max_slots = 128;

__device__ __forceinline__ uint32_t mxfp4_pack_lo(uint32_t a, uint32_t b) {
    const uint32_t t0 = (a & 0x000F000Fu) | ((a >> 4) & 0x00F000F0u);
    const uint32_t t1 = (b & 0x000F000Fu) | ((b >> 4) & 0x00F000F0u);
    return __byte_perm(t0, t1, 0x6420u);
}

__device__ __forceinline__ uint32_t mxfp4_pack_hi(uint32_t a, uint32_t b) {
    const uint32_t t0 = ((a >> 4) & 0x000F000Fu) | ((a >> 8) & 0x00F000F0u);
    const uint32_t t1 = ((b >> 4) & 0x000F000Fu) | ((b >> 8) & 0x00F000F0u);
    return __byte_perm(t0, t1, 0x6420u);
}

__device__ __forceinline__ void load_mxfp4_block_words(const uint8_t* blk, const uint8_t* row_end,
                                                       uint32_t (&w4)[4], float& scale) {
    scale = seppia::ue8m0_to_f32(ld_ro_weight_u8(blk));
    const uint4 q = mxfp4_load_qs_u4_safe(blk + 1, row_end);
    w4[0] = mxfp4_pack_lo(q.x, q.y);
    w4[1] = mxfp4_pack_lo(q.z, q.w);
    w4[2] = mxfp4_pack_hi(q.x, q.y);
    w4[3] = mxfp4_pack_hi(q.z, q.w);
}

__device__ __forceinline__ float dot_mxfp4_words_x(const uint32_t (&w4)[4], float scale,
                                                   const uint16_t* x_blk) {
    const uint4 x0 = pdl_load_gpu_relaxed_u4(x_blk + 0);
    const uint4 x1 = pdl_load_gpu_relaxed_u4(x_blk + 8);
    const uint4 x2 = pdl_load_gpu_relaxed_u4(x_blk + 16);
    const uint4 x3 = pdl_load_gpu_relaxed_u4(x_blk + 24);
    float d = dot_e2m1x8_bf16u4(w4[0], x0, 0.0f);
    d = dot_e2m1x8_bf16u4(w4[1], x1, d);
    d = dot_e2m1x8_bf16u4(w4[2], x2, d);
    d = dot_e2m1x8_bf16u4(w4[3], x3, d);
    return d * scale;
}

template <class T>
__device__ __forceinline__ void set4_at(T (&arr)[4], int idx, T val) {
    if (idx == 0) arr[0] = val;
    else if (idx == 1) arr[1] = val;
    else if (idx == 2) arr[2] = val;
    else arr[3] = val;
}

__device__ __forceinline__ bool mask128_test(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3,
                                             int bit) {
    const uint32_t w = (bit < 32) ? m0 : ((bit < 64) ? m1 : ((bit < 96) ? m2 : m3));
    return (w & (1u << (bit & 31))) != 0u;
}

__device__ __forceinline__ void mask128_set(uint32_t& m0, uint32_t& m1, uint32_t& m2, uint32_t& m3,
                                            int bit) {
    const uint32_t b = 1u << (bit & 31);
    if (bit < 32) m0 |= b;
    else if (bit < 64) m1 |= b;
    else if (bit < 96) m2 |= b;
    else m3 |= b;
}

template <int k_n>
__device__ __forceinline__ void dot_mxfp4_words_multi(const uint32_t (&w4)[4], float scale,
                                                      const uint16_t* x_base, int k_cols, int blk_k,
                                                      const int (&toks)[k_n], int cnt,
                                                      float (&acc)[k_n]) {
    if (cnt == 1) {
        acc[0] += dot_mxfp4_words_x(w4, scale,
                                    x_base + static_cast<std::size_t>(toks[0]) * k_cols + blk_k * 32);
        return;
    }
    const int off = blk_k * 32;
#pragma unroll
    for (int i = 0; i < k_n; ++i) {
        if (i < cnt) {
            acc[i] += dot_mxfp4_words_x(w4, scale,
                                        x_base + static_cast<std::size_t>(toks[i]) * k_cols + off);
        }
    }
}

template <UpActMode ActMode>
__device__ __forceinline__ uint16_t eval_up_act_bf16(float a, float b, float swiglu_limit,
                                                     float act_clamp) {
    if constexpr (ActMode == UpActMode::nongated_sqrelu_tanh) {
        (void)b;
        (void)swiglu_limit;
        return f32_to_bf16_bits(squared_relu_tanh_act(a, act_clamp));
    } else if constexpr (ActMode == UpActMode::gated_interleaved_softcap ||
                         ActMode == UpActMode::gated_split_softcap) {
        (void)act_clamp;
        return f32_to_bf16_bits(swiglu_act<true>(a, b, swiglu_limit));
    } else {
        (void)act_clamp;
        return f32_to_bf16_bits(swiglu_act<false>(a, b, swiglu_limit));
    }
}

template <UpActMode ActMode, int Lanes, bool k_m1, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
mxfp4_up_decode_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                       const uint8_t* __restrict__ w, int m, int hidden, int inter, int top_k,
                       uint16_t* __restrict__ out, float swiglu_limit, float act_clamp) {
    static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32);
    constexpr int k_rows_per_cta = 256 / Lanes;
    constexpr bool k_nongated = (ActMode == UpActMode::nongated_sqrelu_tanh);
    constexpr bool k_split =
        (ActMode == UpActMode::gated_split || ActMode == UpActMode::gated_split_softcap);
    (void)l2::policy<Evict>();

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int gl = tid & (Lanes - 1);
    const int local_row = tid / Lanes;
    const int col = static_cast<int>(blockIdx.x) * k_rows_per_cta + local_row;
    const int slot = static_cast<int>(blockIdx.y);
    const int nslots = k_m1 ? top_k : (m * top_k);
    const int e = pdl_load_dep_i32(idx + slot);

    uint32_t match_bits[4] = {0u, 0u, 0u, 0u};
    if constexpr (!k_m1) {
#pragma unroll
        for (int w_i = 0; w_i < 4; ++w_i) {
            const int s = w_i * 32 + lane;
            const bool eq = (s < nslots) && (pdl_load_dep_i32(idx + s) == e);
            match_bits[w_i] = __ballot_sync(0xFFFFFFFFu, eq);
        }
        int first_slot = -1;
#pragma unroll
        for (int w_i = 0; w_i < 4; ++w_i) {
            if (first_slot < 0 && match_bits[w_i] != 0u) {
                first_slot = w_i * 32 + (__ffs(static_cast<int>(match_bits[w_i])) - 1);
            }
        }
        if (first_slot != slot) {
            pdl_trigger();
            return;
        }
    }

    const int nblocks = hidden >> 5;
    const std::size_t rb = static_cast<std::size_t>(nblocks) * sizeof(BlockMXFP4);
    const std::size_t rows_per_e =
        static_cast<std::size_t>(k_nongated ? inter : (2 * inter));
    const std::size_t ebase = static_cast<std::size_t>(e) * rows_per_e;
    const int row_g_local = k_nongated ? col : (k_split ? col : (2 * col));
    const int row_u_local = k_split ? (inter + col) : (2 * col + 1);
    const bool valid = col < inter;
    const uint8_t* wg_row = w + (ebase + static_cast<std::size_t>(valid ? row_g_local : 0)) * rb;
    const uint8_t* wg_end = wg_row + rb;
    const uint8_t* wu_row =
        k_nongated ? nullptr
                   : (w + (ebase + static_cast<std::size_t>(valid ? row_u_local : 0)) * rb);
    const uint8_t* wu_end = k_nongated ? nullptr : (wu_row + rb);

    if constexpr (k_m1) {
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        if (valid) {
            for (int b = gl; b < nblocks; b += Lanes) {
                const uint16_t* xb = x + b * 32;
                const uint4 x0 = pdl_load_gpu_relaxed_u4(xb + 0);
                const uint4 x1 = pdl_load_gpu_relaxed_u4(xb + 8);
                const uint4 x2 = pdl_load_gpu_relaxed_u4(xb + 16);
                const uint4 x3 = pdl_load_gpu_relaxed_u4(xb + 24);
                uint32_t wg4[4];
                float sg = 0.0f;
                load_mxfp4_block_words(wg_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4),
                                       wg_end, wg4, sg);
                float dg = dot_e2m1x8_bf16u4(wg4[0], x0, 0.0f);
                dg = dot_e2m1x8_bf16u4(wg4[1], x1, dg);
                dg = dot_e2m1x8_bf16u4(wg4[2], x2, dg);
                dg = dot_e2m1x8_bf16u4(wg4[3], x3, dg);
                acc_g = fmaf(sg, dg, acc_g);
                if constexpr (!k_nongated) {
                    uint32_t wu4[4];
                    float su = 0.0f;
                    load_mxfp4_block_words(wu_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4),
                                           wu_end, wu4, su);
                    float du = dot_e2m1x8_bf16u4(wu4[0], x0, 0.0f);
                    du = dot_e2m1x8_bf16u4(wu4[1], x1, du);
                    du = dot_e2m1x8_bf16u4(wu4[2], x2, du);
                    du = dot_e2m1x8_bf16u4(wu4[3], x3, du);
                    acc_u = fmaf(su, du, acc_u);
                }
            }
        }
        acc_g = group_reduce_sum<Lanes>(acc_g);
        if constexpr (!k_nongated) acc_u = group_reduce_sum<Lanes>(acc_u);
        if (valid && gl == 0) {
            out[static_cast<std::size_t>(slot) * inter + col] =
                eval_up_act_bf16<ActMode>(acc_g, acc_u, swiglu_limit, act_clamp);
        }
    } else {
        uint32_t rem[4] = {match_bits[0], match_bits[1], match_bits[2], match_bits[3]};
        while ((rem[0] | rem[1] | rem[2] | rem[3]) != 0u) {
            int b_slots[4] = {0, 0, 0, 0};
            int b_toks[4] = {0, 0, 0, 0};
            int cnt = 0;
#pragma unroll
            for (int w_i = 0; w_i < 4; ++w_i) {
                while (rem[w_i] != 0u && cnt < 4) {
                    const int bit = __ffs(static_cast<int>(rem[w_i])) - 1;
                    rem[w_i] &= (rem[w_i] - 1u);
                    const int s = w_i * 32 + bit;
                    set4_at(b_slots, cnt, s);
                    set4_at(b_toks, cnt, s / top_k);
                    ++cnt;
                }
            }
            float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (valid) {
                for (int b = gl; b < nblocks; b += Lanes) {
                    uint32_t wg4[4];
                    float sg = 0.0f;
                    load_mxfp4_block_words(
                        wg_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), wg_end, wg4, sg);
                    dot_mxfp4_words_multi<4>(wg4, sg, x, hidden, b, b_toks, cnt, acc_g);
                    if constexpr (!k_nongated) {
                        uint32_t wu4[4];
                        float su = 0.0f;
                        load_mxfp4_block_words(
                            wu_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), wu_end, wu4,
                            su);
                        dot_mxfp4_words_multi<4>(wu4, su, x, hidden, b, b_toks, cnt, acc_u);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < cnt) {
                    const float g_sum = group_reduce_sum<Lanes>(acc_g[i]);
                    const float u_sum = k_nongated ? 0.0f : group_reduce_sum<Lanes>(acc_u[i]);
                    if (valid && gl == 0) {
                        out[static_cast<std::size_t>(b_slots[i]) * inter + col] =
                            eval_up_act_bf16<ActMode>(g_sum, u_sum, swiglu_limit, act_clamp);
                    }
                }
            }
        }
    }
    pdl_trigger();
}

template <int Lanes, int SplitU, bool k_m1, l2::Evict Evict>
__global__ void __launch_bounds__(Lanes * 16, (Lanes == 32 && !k_m1) ? 1 : 2)
mxfp4_down_decode_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         int hidden, int inter, int top_k, float* __restrict__ out_f32,
                         float* __restrict__ split_partials, uint32_t* __restrict__ split_counters) {
    static_assert(Lanes == 16 || Lanes == 32);
    static_assert(SplitU == 1 || SplitU == 4);
    static_assert(SplitU == 1 || k_m1);
    constexpr int k_rows_per_cta = 16;
    (void)l2::policy<Evict>();

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & (Lanes - 1);
    const int local_row = tid / Lanes;
    const int tile = static_cast<int>(blockIdx.x);
    const int ch = tile * k_rows_per_cta + local_row;
    const bool valid = ch < hidden;
    const int nblocks = inter >> 5;
    const std::size_t rb = static_cast<std::size_t>(nblocks) * sizeof(BlockMXFP4);

    if constexpr (k_m1) {
        const int split = (SplitU == 4) ? static_cast<int>(blockIdx.y) : 0;
        float acc = 0.0f;
        for (int k = split; k < top_k; k += SplitU) {
            const int e = pdl_load_dep_i32(idx + k);
            const float wk = pdl_load_dep_f32(wts + k);
            float partial = 0.0f;
            if (valid) {
                const uint8_t* w_row =
                    w + (static_cast<std::size_t>(e) * hidden + static_cast<std::size_t>(ch)) * rb;
                const uint8_t* w_end = w_row + rb;
                const uint16_t* a_row = act + static_cast<std::size_t>(k) * inter;
                for (int b = gl; b < nblocks; b += Lanes) {
                    uint32_t w4[4];
                    float sc = 0.0f;
                    load_mxfp4_block_words(
                        w_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), w_end, w4, sc);
                    partial += dot_mxfp4_words_x(w4, sc, a_row + b * 32);
                }
            }
            const float dot = group_reduce_sum<Lanes>(partial);
            if (valid && gl == 0) acc = fmaf(wk, dot, acc);
        }
        if constexpr (SplitU == 1) {
            if (valid && gl == 0) out_f32[ch] = acc;
            pdl_trigger();
            return;
        } else {
            __shared__ uint32_t s_last;
            const std::size_t p_off =
                (static_cast<std::size_t>(tile) * 4u + static_cast<std::size_t>(split)) *
                    k_rows_per_cta +
                static_cast<std::size_t>(local_row);
            if (gl == 0) __stcg(split_partials + p_off, valid ? acc : 0.0f);
            __syncthreads();
            if (tid == 0) {
                uint32_t ticket;
                // Acquire-release modulo-4 ticket orders all 4 split stores without counter reset.
                asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                             : "=r"(ticket)
                             : "l"(split_counters + tile)
                             : "memory");
                s_last = ((ticket & 3u) == 3u) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last != 0u && tid < k_rows_per_cta) {
                const int out_ch = tile * k_rows_per_cta + tid;
                if (out_ch < hidden) {
                    const std::size_t base = static_cast<std::size_t>(tile) * 4u * k_rows_per_cta +
                                             static_cast<std::size_t>(tid);
                    const float s0 = __ldcg(split_partials + base + 0 * k_rows_per_cta);
                    const float s1 = __ldcg(split_partials + base + 1 * k_rows_per_cta);
                    const float s2 = __ldcg(split_partials + base + 2 * k_rows_per_cta);
                    const float s3 = __ldcg(split_partials + base + 3 * k_rows_per_cta);
                    out_f32[out_ch] = (s0 + s1) + (s2 + s3);
                }
            }
            pdl_trigger();
            return;
        }
    } else {
        const int nslots = m * top_k;
        float tok_acc[k_max_m];
#pragma unroll
        for (int mi = 0; mi < k_max_m; ++mi) tok_acc[mi] = 0.0f;

        uint32_t done0 = 0u, done1 = 0u, done2 = 0u, done3 = 0u;
        for (int s0 = 0; s0 < nslots; ++s0) {
            if (mask128_test(done0, done1, done2, done3, s0)) continue;
            const int e = pdl_load_dep_i32(idx + s0);
            int dup_slots[4] = {0, 0, 0, 0};
            float dup_wts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int s_scan = s0;
            while (s_scan < nslots) {
                int cnt = 0;
                for (; s_scan < nslots && cnt < 4; ++s_scan) {
                    if (mask128_test(done0, done1, done2, done3, s_scan)) continue;
                    if (pdl_load_dep_i32(idx + s_scan) == e) {
                        mask128_set(done0, done1, done2, done3, s_scan);
                        set4_at(dup_slots, cnt, s_scan);
                        set4_at(dup_wts, cnt, pdl_load_dep_f32(wts + s_scan));
                        ++cnt;
                    }
                }
                if (cnt == 0) break;
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (valid) {
                    const uint8_t* w_row =
                        w + (static_cast<std::size_t>(e) * hidden + static_cast<std::size_t>(ch)) *
                                rb;
                    const uint8_t* w_end = w_row + rb;
                    for (int b = gl; b < nblocks; b += Lanes) {
                        uint32_t w4[4];
                        float sc = 0.0f;
                        load_mxfp4_block_words(
                            w_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), w_end, w4,
                            sc);
                        dot_mxfp4_words_multi<4>(w4, sc, act, inter, b, dup_slots, cnt, part);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        const float dot = group_reduce_sum<Lanes>(part[i]);
                        if (valid && gl == 0) {
                            const int mi = dup_slots[i] / top_k;
                            const float contrib = dup_wts[i] * dot;
#pragma unroll
                            for (int tm = 0; tm < k_max_m; ++tm) {
                                if (tm == mi) tok_acc[tm] += contrib;
                            }
                        }
                    }
                }
            }
        }
        if (valid && gl == 0) {
#pragma unroll
            for (int mi = 0; mi < k_max_m; ++mi) {
                if (mi < m) out_f32[static_cast<std::size_t>(mi) * hidden + ch] = tok_acc[mi];
            }
        }
        pdl_trigger();
    }
}

template <UpActMode ActMode, int Lanes>
void launch_mxfp4_up_lanes(const uint16_t* x_bf16, int m, const int32_t* idx,
                           const uint8_t* w_ptr, uint16_t* out_bf16, const LaunchPolicy& policy,
                           cudaStream_t stream, const Shape& shape) {
    constexpr int k_rpc = 256 / Lanes;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.inter, k_rpc)),
                    static_cast<unsigned>(m * shape.top_k));
    l2::dispatch_evict(policy.l2_evict_first, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1) {
            CUDA_CHECK(pdl_launch(mxfp4_up_decode_kernel<ActMode, Lanes, true, k_ev>, grid,
                                  dim3(256), 0, stream, policy.pdl, x_bf16, idx, w_ptr, 1,
                                  shape.hidden, shape.inter, shape.top_k, out_bf16,
                                  shape.swiglu_limit, shape.act_clamp));
        } else {
            CUDA_CHECK(pdl_launch(mxfp4_up_decode_kernel<ActMode, Lanes, false, k_ev>, grid,
                                  dim3(256), 0, stream, policy.pdl, x_bf16, idx, w_ptr, m,
                                  shape.hidden, shape.inter, shape.top_k, out_bf16,
                                  shape.swiglu_limit, shape.act_clamp));
        }
    });
}

template <int Lanes>
void launch_mxfp4_down_lanes(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                             const uint8_t* w_ptr, float* out_f32, const Workspace& ws,
                             bool use_split_u, const LaunchPolicy& policy, cudaStream_t stream,
                             const Shape& shape) {
    const int n_tiles = down_tiles(shape.hidden);
    const dim3 block(static_cast<unsigned>(Lanes * 16));
    l2::dispatch_evict(policy.l2_evict_first, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1 && use_split_u) {
            const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 4, true, k_ev>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, 1, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, static_cast<float*>(ws.scratch),
                                  ws.counters));
        } else if (m == 1) {
            const dim3 grid(static_cast<unsigned>(n_tiles));
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, true, k_ev>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, 1, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, nullptr, nullptr));
        } else {
            const dim3 grid(static_cast<unsigned>(n_tiles));
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, false, k_ev>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, nullptr, nullptr));
        }
    });
}

}  // namespace

bool supports_mxfp4_up_decode(const Expert& expert, int m, const Shape& shape,
                              const float2* delta_gu) noexcept {
    if (expert.w13_format != ExpertFormat::mxfp4 || expert.w13_layout != ExpertLayout::row_major) {
        return false;
    }
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (delta_gu != nullptr) return false;
    if (m < 1 || m > k_max_decode_m || shape.top_k < 1 || m * shape.top_k > k_mxfp4_max_slots) {
        return false;
    }
    return shape.hidden > 0 && shape.inter > 0 && (shape.hidden % 32) == 0 &&
           (shape.inter % 32) == 0;
}

bool supports_mxfp4_down_decode(const Expert& expert, int m, const Shape& shape,
                                const float* conv_w) noexcept {
    if (expert.w2_format != ExpertFormat::mxfp4 || expert.w2_layout != ExpertLayout::row_major) {
        return false;
    }
    if (conv_w != nullptr) return false;
    if (m < 1 || m > k_max_decode_m || shape.top_k < 1 || m * shape.top_k > k_mxfp4_max_slots) {
        return false;
    }
    return shape.hidden > 0 && shape.inter > 0 && (shape.hidden % 32) == 0 &&
           (shape.inter % 32) == 0;
}

void up_mxfp4_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                     uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
                     const Shape& shape) {
    SEPPIA_CHECK(supports_mxfp4_up_decode(expert, m, shape, nullptr),
                 "moe::up_mxfp4_decode: unsupported shape or expert");
    const auto* w_ptr = static_cast<const uint8_t*>(expert.w13);
    const UpActMode mode = resolve_up_act_mode(expert.gate_up, shape);
    const int nblocks = shape.hidden >> 5;
    dispatch_up_act_mode(mode, [&](auto mode_c) {
        constexpr UpActMode k_mode = std::decay_t<decltype(mode_c)>::value;
        if (nblocks <= 24) {
            launch_mxfp4_up_lanes<k_mode, 8>(x_bf16, m, idx, w_ptr, out_bf16, policy, stream,
                                             shape);
        } else if (nblocks <= 48) {
            launch_mxfp4_up_lanes<k_mode, 16>(x_bf16, m, idx, w_ptr, out_bf16, policy, stream,
                                              shape);
        } else {
            launch_mxfp4_up_lanes<k_mode, 32>(x_bf16, m, idx, w_ptr, out_bf16, policy, stream,
                                              shape);
        }
    });
}

void down_mxfp4_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                       const Expert& expert, float* out_f32, const Workspace& ws,
                       const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    SEPPIA_CHECK(supports_mxfp4_down_decode(expert, m, shape, nullptr),
                 "moe::down_mxfp4_decode: unsupported shape or expert");
    const auto* w_ptr = static_cast<const uint8_t*>(expert.w2);
    const int n_tiles = down_tiles(shape.hidden);
    const bool ws_ready = ws.scratch != nullptr &&
                          ws.scratch_bytes >= decode_split_u_bytes(shape.hidden) &&
                          ws.counters != nullptr &&
                          ws.counter_bytes >= decode_counter_bytes(m, shape);
    const bool use_split_u =
        (m == 1) && (shape.top_k >= 4) && ws_ready && (policy.sms > 0 && n_tiles < policy.sms / 2);
    const int nblocks = shape.inter >> 5;
    if (nblocks <= 32 || m > 1) {
        launch_mxfp4_down_lanes<16>(act_bf16, m, idx, wts, w_ptr, out_f32, ws, use_split_u, policy,
                                    stream, shape);
    } else {
        launch_mxfp4_down_lanes<32>(act_bf16, m, idx, wts, w_ptr, out_f32, ws, use_split_u, policy,
                                    stream, shape);
    }
}

}  // namespace seppia::kernels::moe::detail
