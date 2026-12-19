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

constexpr int k_mask_words = 5;
static_assert(k_mask_words * 32 >= k_mxfp4_max_slots);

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

__device__ __forceinline__ void st_gpu_relaxed_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void load_mxfp4_block_smem(const uint8_t* blk, uint32_t (&w4)[4],
                                                      float& scale) {
    scale = seppia::ue8m0_to_f32(blk[0]);
    const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(blk + 1);
    const unsigned rem = static_cast<unsigned>(ua & 3u);
    const auto* const a = reinterpret_cast<const uint32_t*>(ua & ~std::uintptr_t{3});
    const uint32_t w0 = a[0];
    const uint32_t w1 = a[1];
    const uint32_t w2 = a[2];
    const uint32_t w3 = a[3];
    uint32_t qx = w0;
    uint32_t qy = w1;
    uint32_t qz = w2;
    uint32_t qw = w3;
    if (rem != 0u) {
        const uint32_t w4_tail = a[4];
        const unsigned bits = rem * 8u;
        qx = __funnelshift_r(w0, w1, bits);
        qy = __funnelshift_r(w1, w2, bits);
        qz = __funnelshift_r(w2, w3, bits);
        qw = __funnelshift_r(w3, w4_tail, bits);
    }
    w4[0] = mxfp4_pack_lo(qx, qy);
    w4[1] = mxfp4_pack_lo(qz, qw);
    w4[2] = mxfp4_pack_hi(qx, qy);
    w4[3] = mxfp4_pack_hi(qz, qw);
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

__device__ __forceinline__ float dot_mxfp4_words_smem(const uint32_t (&w4)[4], float scale,
                                                      const uint16_t* s_blk) {
    const auto* const sx = reinterpret_cast<const uint4*>(s_blk);
    float d = dot_e2m1x8_bf16u4(w4[0], sx[0], 0.0f);
    d = dot_e2m1x8_bf16u4(w4[1], sx[1], d);
    d = dot_e2m1x8_bf16u4(w4[2], sx[2], d);
    d = dot_e2m1x8_bf16u4(w4[3], sx[3], d);
    return d * scale;
}

template <class T>
__device__ __forceinline__ void set4_at(T (&arr)[4], int idx, T val) {
    if (idx == 0) arr[0] = val;
    else if (idx == 1) arr[1] = val;
    else if (idx == 2) arr[2] = val;
    else arr[3] = val;
}

__device__ __forceinline__ bool mask160_test(const uint32_t (&m)[k_mask_words], int bit) {
    const int wi = bit >> 5;
    const uint32_t w = (wi == 0) ? m[0] : ((wi == 1) ? m[1] : ((wi == 2) ? m[2] : ((wi == 3) ? m[3] : m[4])));
    return (w & (1u << (bit & 31))) != 0u;
}

__device__ __forceinline__ void mask160_set(uint32_t (&m)[k_mask_words], int bit) {
    const uint32_t b = 1u << (bit & 31);
    const int wi = bit >> 5;
    if (wi == 0) m[0] |= b;
    else if (wi == 1) m[1] |= b;
    else if (wi == 2) m[2] |= b;
    else if (wi == 3) m[3] |= b;
    else m[4] |= b;
}

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem_src) : "memory");
#else
    *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

template <int k_n>
__device__ __forceinline__ void dot_mxfp4_words_smem_multi(
    const uint32_t (&w4)[4], float scale, const uint16_t* s_base, int tok_stride_elems, int b_local,
    int cnt, float (&acc)[k_n]) {
    if (cnt == 1) {
        acc[0] += dot_mxfp4_words_smem(w4, scale, s_base + b_local * 32);
        return;
    }
    float d[k_n];
#pragma unroll
    for (int i = 0; i < k_n; ++i) d[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float wf[8];
        unpack_e2m1x8_f32(w4[j], wf);
#pragma unroll
        for (int i = 0; i < k_n; ++i) {
            if (i < cnt) {
                const auto* const sx = reinterpret_cast<const uint4*>(
                    s_base + i * tok_stride_elems + b_local * 32);
                d[i] = dot_f32x8_bf16u4(wf, sx[j], d[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < k_n; ++i) {
        if (i < cnt) acc[i] = fmaf(d[i], scale, acc[i]);
    }
}

template <bool k_m1>
__global__ void __launch_bounds__(256, 2)
mxfp4_up_staged_768_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                           const uint8_t* __restrict__ w, int m, int inter, int top_k,
                           uint16_t* __restrict__ out, float act_clamp) {
    constexpr int k_hidden = 768;
    constexpr int k_nblocks = k_hidden / 32;
    constexpr int k_row_bytes = k_nblocks * static_cast<int>(sizeof(BlockMXFP4));
    constexpr int k_pair_bytes = 2 * k_row_bytes;
    constexpr int k_pair_vecs = k_pair_bytes / 16;
    static_assert(k_pair_bytes == 816 && (k_pair_bytes % 16) == 0);

    // Pad 16B past k_pair_bytes so aligned 4B SMEM loads in load_mxfp4_block_smem never OOB.
    __shared__ alignas(16) uint8_t s_w[8][k_pair_bytes + 16];
    __shared__ alignas(16) uint16_t s_x[k_m1 ? 1 : 4][k_hidden];

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(blockIdx.y);
    const int nslots = k_m1 ? top_k : (m * top_k);
    const int e = pdl_load_dep_i32(idx + slot);
    if (e < 0) {
        pdl_trigger();
        return;
    }

    uint32_t match_bits[k_mask_words] = {0u, 0u, 0u, 0u, 0u};
    if constexpr (!k_m1) {
#pragma unroll
        for (int w_i = 0; w_i < k_mask_words; ++w_i) {
            const int s = w_i * 32 + lane;
            const bool eq = (s < nslots) && (pdl_load_dep_i32(idx + s) == e);
            match_bits[w_i] = __ballot_sync(0xFFFFFFFFu, eq);
        }
        int first_slot = -1;
#pragma unroll
        for (int w_i = 0; w_i < k_mask_words; ++w_i) {
            if (first_slot < 0 && match_bits[w_i] != 0u) {
                first_slot = w_i * 32 + (__ffs(static_cast<int>(match_bits[w_i])) - 1);
            }
        }
        if (first_slot != slot) {
            pdl_trigger();
            return;
        }
    }

    const int col_pair0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const bool valid_pair = (col_pair0 + 1) < inter;
    if (valid_pair) {
        const uint8_t* const w_pair_src =
            w + (static_cast<std::size_t>(e) * static_cast<std::size_t>(inter) +
                 static_cast<std::size_t>(col_pair0)) *
                    k_row_bytes;
        for (int v = lane; v < k_pair_vecs; v += 32) {
            cp_async16_cg(&s_w[warp][v * 16], w_pair_src + static_cast<std::size_t>(v) * 16u);
        }
    }

    if constexpr (k_m1) {
        if (tid < k_hidden / 8) {
            reinterpret_cast<uint4*>(&s_x[0][0])[tid] =
                pdl_load_gpu_relaxed_u4(x + static_cast<std::size_t>(tid) * 8u);
        }
        cp_async_commit_wait0();
        __syncthreads();

        if (valid_pair) {
            const int half = lane >> 4;
            const int gl = lane & 15;
            const uint8_t* const rptr = &s_w[warp][half * k_row_bytes];
            float acc = 0.0f;
            for (int b = gl; b < k_nblocks; b += 16) {
                uint32_t w4[4];
                float sc = 0.0f;
                load_mxfp4_block_smem(rptr + b * sizeof(BlockMXFP4), w4, sc);
                acc += dot_mxfp4_words_smem(w4, sc, &s_x[0][b * 32]);
            }
            acc = group_reduce_sum<16>(acc);
            if (gl == 0) {
                out[static_cast<std::size_t>(slot) * inter + col_pair0 + half] =
                    eval_up_act_bf16<UpActMode::nongated_sqrelu_tanh>(acc, 0.0f, 0.0f, act_clamp);
            }
        }
        pdl_trigger();
        return;
    }

    cp_async_commit_wait0();
    __syncthreads();

    uint32_t rem[k_mask_words];
#pragma unroll
    for (int i = 0; i < k_mask_words; ++i) rem[i] = match_bits[i];

    while ((rem[0] | rem[1] | rem[2] | rem[3] | rem[4]) != 0u) {
        int b_slots[4] = {0, 0, 0, 0};
        int b_toks[4] = {0, 0, 0, 0};
        int cnt = 0;
#pragma unroll
        for (int w_i = 0; w_i < k_mask_words; ++w_i) {
            while (rem[w_i] != 0u && cnt < 4) {
                const int bit = __ffs(static_cast<int>(rem[w_i])) - 1;
                rem[w_i] &= (rem[w_i] - 1u);
                const int s = w_i * 32 + bit;
                set4_at(b_slots, cnt, s);
                set4_at(b_toks, cnt, s / top_k);
                ++cnt;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < cnt && tid < k_hidden / 8) {
                reinterpret_cast<uint4*>(&s_x[i][0])[tid] = pdl_load_gpu_relaxed_u4(
                    x + static_cast<std::size_t>(b_toks[i]) * k_hidden +
                    static_cast<std::size_t>(tid) * 8u);
            }
        }
        __syncthreads();

        if (valid_pair) {
            const int half = lane >> 4;
            const int gl = lane & 15;
            const uint8_t* const rptr = &s_w[warp][half * k_row_bytes];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = gl; b < k_nblocks; b += 16) {
                uint32_t w4[4];
                float sc = 0.0f;
                load_mxfp4_block_smem(rptr + b * sizeof(BlockMXFP4), w4, sc);
                dot_mxfp4_words_smem_multi<4>(w4, sc, &s_x[0][0], k_hidden, b, cnt, acc);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < cnt) {
                    const float sum = group_reduce_sum<16>(acc[i]);
                    if (gl == 0) {
                        out[static_cast<std::size_t>(b_slots[i]) * inter + col_pair0 + half] =
                            eval_up_act_bf16<UpActMode::nongated_sqrelu_tanh>(sum, 0.0f, 0.0f,
                                                                              act_clamp);
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

template <UpActMode ActMode, int Lanes, bool k_m1>
__global__ void __launch_bounds__(256, 2)
mxfp4_up_decode_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                       const uint8_t* __restrict__ w, int m, int hidden, int inter, int top_k,
                       uint16_t* __restrict__ out, float swiglu_limit, float act_clamp) {
    static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32);
    constexpr int k_rows_per_cta = 256 / Lanes;
    constexpr bool k_nongated = (ActMode == UpActMode::nongated_sqrelu_tanh);
    constexpr bool k_split =
        (ActMode == UpActMode::gated_split || ActMode == UpActMode::gated_split_softcap);

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int gl = tid & (Lanes - 1);
    const int local_row = tid / Lanes;
    const int col = static_cast<int>(blockIdx.x) * k_rows_per_cta + local_row;
    const int slot = static_cast<int>(blockIdx.y);
    const int nslots = k_m1 ? top_k : (m * top_k);
    const int e = pdl_load_dep_i32(idx + slot);
    if (e < 0) {
        pdl_trigger();
        return;
    }

    uint32_t match_bits[k_mask_words] = {0u, 0u, 0u, 0u, 0u};
    if constexpr (!k_m1) {
#pragma unroll
        for (int w_i = 0; w_i < k_mask_words; ++w_i) {
            const int s = w_i * 32 + lane;
            const bool eq = (s < nslots) && (pdl_load_dep_i32(idx + s) == e);
            match_bits[w_i] = __ballot_sync(0xFFFFFFFFu, eq);
        }
        int first_slot = -1;
#pragma unroll
        for (int w_i = 0; w_i < k_mask_words; ++w_i) {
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
        uint32_t rem[k_mask_words];
#pragma unroll
        for (int i = 0; i < k_mask_words; ++i) rem[i] = match_bits[i];
        while ((rem[0] | rem[1] | rem[2] | rem[3] | rem[4]) != 0u) {
            int b_slots[4] = {0, 0, 0, 0};
            int b_toks[4] = {0, 0, 0, 0};
            int cnt = 0;
#pragma unroll
            for (int w_i = 0; w_i < k_mask_words; ++w_i) {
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
                    uint32_t wu4[4];
                    float su = 0.0f;
                    if constexpr (!k_nongated) {
                        load_mxfp4_block_words(
                            wu_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), wu_end, wu4,
                            su);
                    }
                    const int off = b * 32;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            const uint16_t* const xb =
                                x + static_cast<std::size_t>(b_toks[i]) * hidden + off;
                            const uint4 x0 = pdl_load_gpu_relaxed_u4(xb + 0);
                            const uint4 x1 = pdl_load_gpu_relaxed_u4(xb + 8);
                            const uint4 x2 = pdl_load_gpu_relaxed_u4(xb + 16);
                            const uint4 x3 = pdl_load_gpu_relaxed_u4(xb + 24);
                            float dg = dot_e2m1x8_bf16u4(wg4[0], x0, 0.0f);
                            dg = dot_e2m1x8_bf16u4(wg4[1], x1, dg);
                            dg = dot_e2m1x8_bf16u4(wg4[2], x2, dg);
                            dg = dot_e2m1x8_bf16u4(wg4[3], x3, dg);
                            acc_g[i] = fmaf(sg, dg, acc_g[i]);
                            if constexpr (!k_nongated) {
                                float du = dot_e2m1x8_bf16u4(wu4[0], x0, 0.0f);
                                du = dot_e2m1x8_bf16u4(wu4[1], x1, du);
                                du = dot_e2m1x8_bf16u4(wu4[2], x2, du);
                                du = dot_e2m1x8_bf16u4(wu4[3], x3, du);
                                acc_u[i] = fmaf(su, du, acc_u[i]);
                            }
                        }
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

template <int Lanes, int SplitU, bool k_m1, int kMaxM>
__global__ void __launch_bounds__(Lanes * 16, (Lanes == 32) ? ((SplitU == 1 && !k_m1) ? 1 : 2) : 3)
mxfp4_down_decode_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx,
                         const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                         int hidden, int inter, int top_k, float* __restrict__ out_f32,
                         float* __restrict__ split_partials, uint32_t* __restrict__ split_counters) {
    static_assert(Lanes == 16 || Lanes == 32);
    static_assert(SplitU == 1 || SplitU == 2 || SplitU == 4 || SplitU == 8);
    static_assert(kMaxM == 4 || kMaxM == 8 || kMaxM == 16);
    static_assert(SplitU == 1 || SplitU * (k_m1 ? 1 : kMaxM) <= 4 * k_max_decode_m);
    constexpr int k_rows_per_cta = 16;
    constexpr int k_nt = Lanes * k_rows_per_cta;
    constexpr int k_smem_act_max = k_m1 ? 4096 : 8192;

    __shared__ alignas(16) uint16_t s_act[k_smem_act_max];
    static_assert(sizeof(s_act) <= 32768u);

    pdl_wait();

    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & (Lanes - 1);
    const int local_row = tid / Lanes;
    const int tile = static_cast<int>(blockIdx.x);
    const int ch = tile * k_rows_per_cta + local_row;
    const bool valid = ch < hidden;
    const int nblocks = inter >> 5;
    const std::size_t rb = static_cast<std::size_t>(nblocks) * sizeof(BlockMXFP4);
    const int split = (SplitU > 1) ? static_cast<int>(blockIdx.y) : 0;

    if constexpr (k_m1) {
        const bool stage_act = (inter <= k_smem_act_max);
        float acc = 0.0f;
        for (int k = split; k < top_k; k += SplitU) {
            const int e = pdl_load_dep_i32(idx + k);
            if (e < 0) continue;
            const float wk = pdl_load_dep_f32(wts + k);
            const uint16_t* const a_row = act + static_cast<std::size_t>(k) * inter;
            if (stage_act) {
                for (int v = tid; v < (inter >> 3); v += k_nt) {
                    reinterpret_cast<uint4*>(s_act)[v] =
                        pdl_load_gpu_relaxed_u4(a_row + static_cast<std::size_t>(v) * 8u);
                }
                __syncthreads();
            }
            float partial = 0.0f;
            if (valid) {
                const uint8_t* w_row =
                    w + (static_cast<std::size_t>(e) * hidden + static_cast<std::size_t>(ch)) * rb;
                const uint8_t* w_end = w_row + rb;
                for (int b = gl; b < nblocks; b += Lanes) {
                    uint32_t w4[4];
                    float sc = 0.0f;
                    load_mxfp4_block_words(
                        w_row + static_cast<std::size_t>(b) * sizeof(BlockMXFP4), w_end, w4, sc);
                    partial += stage_act ? dot_mxfp4_words_smem(w4, sc, s_act + b * 32)
                                         : dot_mxfp4_words_x(w4, sc, a_row + b * 32);
                }
            }
            if (stage_act) __syncthreads();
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
                (static_cast<std::size_t>(tile) * SplitU + static_cast<std::size_t>(split)) *
                    k_rows_per_cta +
                static_cast<std::size_t>(local_row);
            if (gl == 0) __stcg(split_partials + p_off, valid ? acc : 0.0f);
            __syncthreads();
            if (tid == 0) {
                uint32_t ticket = 0u;
                // Acquire-release atomic orders split_partials before last-CTA reduction & reset.
                asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                             : "=r"(ticket)
                             : "l"(split_counters + tile)
                             : "memory");
                s_last = (ticket == static_cast<uint32_t>(SplitU - 1)) ? 1u : 0u;
                if (s_last != 0u) st_gpu_relaxed_u32(split_counters + tile, 0u);
            }
            __syncthreads();
            if (s_last != 0u && tid < k_rows_per_cta) {
                const int out_ch = tile * k_rows_per_cta + tid;
                if (out_ch < hidden) {
                    const std::size_t base =
                        static_cast<std::size_t>(tile) * SplitU * k_rows_per_cta +
                        static_cast<std::size_t>(tid);
                    float sum = 0.0f;
#pragma unroll
                    for (int sp = 0; sp < SplitU; ++sp) {
                        sum += __ldcg(split_partials + base +
                                      static_cast<std::size_t>(sp) * k_rows_per_cta);
                    }
                    out_f32[out_ch] = sum;
                }
            }
            pdl_trigger();
            return;
        }
    } else {
        __shared__ int32_t s_idx[k_mxfp4_max_slots];
        __shared__ float s_wts[k_mxfp4_max_slots];
        __shared__ int32_t s_uexp[k_mxfp4_max_slots];
        __shared__ uint8_t s_uoff[k_mxfp4_max_slots + 1];
        __shared__ uint8_t s_uslot[k_mxfp4_max_slots];
        __shared__ float s_tok_acc[kMaxM][k_rows_per_cta];
        __shared__ int s_nuniq;

        const int nslots = m * top_k;
        for (int s = tid; s < nslots; s += k_nt) {
            s_idx[s] = pdl_load_dep_i32(idx + s);
            s_wts[s] = pdl_load_dep_f32(wts + s);
        }
        for (int i = tid; i < m * k_rows_per_cta; i += k_nt) {
            s_tok_acc[i >> 4][i & 15] = 0.0f;
        }
        __syncthreads();

        if (tid < 32) {
            uint32_t seen[k_mask_words] = {0u, 0u, 0u, 0u, 0u};
            int nuniq = 0;
            int out_pos = 0;
            for (int s0 = 0; s0 < nslots; ++s0) {
                if (mask160_test(seen, s0)) continue;
                const int e = s_idx[s0];
                if (e < 0) {
                    mask160_set(seen, s0);
                    continue;
                }
                if (tid == 0) {
                    s_uexp[nuniq] = e;
                    s_uoff[nuniq] = static_cast<uint8_t>(out_pos);
                }
                for (int base = s0 & ~31; base < nslots; base += 32) {
                    const int s = base + tid;
                    const bool match = (s >= s0) && (s < nslots) && (s_idx[s] == e);
                    const uint32_t m_bits = __ballot_sync(0xFFFFFFFFu, match);
                    if (match) {
                        const int rank = __popc(m_bits & ((1u << tid) - 1u));
                        s_uslot[out_pos + rank] = static_cast<uint8_t>(s);
                    }
                    out_pos += __popc(m_bits);
                    const int wi = base >> 5;
                    if (wi == 0) seen[0] |= m_bits;
                    else if (wi == 1) seen[1] |= m_bits;
                    else if (wi == 2) seen[2] |= m_bits;
                    else if (wi == 3) seen[3] |= m_bits;
                    else seen[4] |= m_bits;
                }
                ++nuniq;
            }
            if (tid == 0) {
                s_uoff[nuniq] = static_cast<uint8_t>(out_pos);
                s_nuniq = nuniq;
            }
        }
        __syncthreads();

        const int nuniq = s_nuniq;
        for (int wave = 0; wave * SplitU < nuniq; ++wave) {
            const int u = wave * SplitU + ((wave & 1) ? (SplitU - 1 - split) : split);
            if (u >= nuniq) continue;
            const int e = s_uexp[u];
            const int beg = static_cast<int>(s_uoff[u]);
            const int end = static_cast<int>(s_uoff[u + 1]);
            const uint8_t* const w_row =
                valid ? (w + (static_cast<std::size_t>(e) * hidden + static_cast<std::size_t>(ch)) *
                                 rb)
                      : nullptr;
            const uint8_t* const w_end = valid ? (w_row + rb) : nullptr;

            for (int pos = beg; pos < end; pos += 4) {
                const int cnt = (pos + 4 <= end) ? 4 : (end - pos);
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int chunk_blks = (cnt == 1) ? 256 : ((cnt == 2) ? 128 : 64);
                const int chunk_stride = chunk_blks * 32;
                for (int b0 = 0; b0 < nblocks; b0 += chunk_blks) {
                    const int cur_blks =
                        (b0 + chunk_blks < nblocks) ? chunk_blks : (nblocks - b0);
                    const int cur_u4 = cur_blks * 4;
                    const std::size_t elem_off = static_cast<std::size_t>(b0) * 32u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            const int sl = static_cast<int>(s_uslot[pos + i]);
                            const uint16_t* const a_src =
                                act + static_cast<std::size_t>(sl) * inter + elem_off;
                            uint4* const s_dst =
                                reinterpret_cast<uint4*>(s_act + i * chunk_stride);
                            for (int v = tid; v < cur_u4; v += k_nt) {
                                s_dst[v] = pdl_load_gpu_relaxed_u4(
                                    a_src + static_cast<std::size_t>(v) * 8u);
                            }
                        }
                    }
                    __syncthreads();
                    if (valid) {
                        for (int bl = gl; bl < cur_blks; bl += Lanes) {
                            uint32_t w4[4];
                            float sc = 0.0f;
                            load_mxfp4_block_words(
                                w_row + static_cast<std::size_t>(b0 + bl) * sizeof(BlockMXFP4),
                                w_end, w4, sc);
                            dot_mxfp4_words_smem_multi<4>(w4, sc, s_act, chunk_stride, bl, cnt,
                                                          part);
                        }
                    }
                    __syncthreads();
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        const float dot = group_reduce_sum<Lanes>(part[i]);
                        if (valid && gl == 0) {
                            const int sl = static_cast<int>(s_uslot[pos + i]);
                            const int mi = sl / top_k;
                            s_tok_acc[mi][local_row] =
                                fmaf(s_wts[sl], dot, s_tok_acc[mi][local_row]);
                        }
                    }
                }
            }
        }

        __syncthreads();
        if constexpr (SplitU == 1) {
            for (int idx_out = tid; idx_out < m * k_rows_per_cta; idx_out += k_nt) {
                const int mi = idx_out >> 4;
                const int r = idx_out & 15;
                const int out_ch = tile * k_rows_per_cta + r;
                if (out_ch < hidden) {
                    out_f32[static_cast<std::size_t>(mi) * hidden + out_ch] = s_tok_acc[mi][r];
                }
            }
            pdl_trigger();
        } else {
            __shared__ uint32_t s_last;
            float* const tile_base =
                split_partials +
                static_cast<std::size_t>(tile) * SplitU * kMaxM * k_rows_per_cta;
            for (int idx_out = tid; idx_out < m * k_rows_per_cta; idx_out += k_nt) {
                const int mi = idx_out >> 4;
                const int r = idx_out & 15;
                const int out_ch = tile * k_rows_per_cta + r;
                __stcg(tile_base +
                           (static_cast<std::size_t>(split) * kMaxM + mi) * k_rows_per_cta +
                           static_cast<std::size_t>(r),
                       (out_ch < hidden) ? s_tok_acc[mi][r] : 0.0f);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t ticket = 0u;
                // Acquire-release atomic orders split_partials before last-CTA reduction & reset.
                asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                             : "=r"(ticket)
                             : "l"(split_counters + tile)
                             : "memory");
                s_last = (ticket == static_cast<uint32_t>(SplitU - 1)) ? 1u : 0u;
                if (s_last != 0u) st_gpu_relaxed_u32(split_counters + tile, 0u);
            }
            __syncthreads();
            if (s_last != 0u) {
                for (int idx_out = tid; idx_out < m * k_rows_per_cta; idx_out += k_nt) {
                    const int mi = idx_out >> 4;
                    const int r = idx_out & 15;
                    const int out_ch = tile * k_rows_per_cta + r;
                    if (out_ch < hidden) {
                        float sum = 0.0f;
#pragma unroll
                        for (int sp = 0; sp < SplitU; ++sp) {
                            sum += __ldcg(tile_base +
                                          (static_cast<std::size_t>(sp) * kMaxM + mi) *
                                              k_rows_per_cta +
                                          static_cast<std::size_t>(r));
                        }
                        out_f32[static_cast<std::size_t>(mi) * hidden + out_ch] = sum;
                    }
                }
            }
            pdl_trigger();
        }
    }
}

template <UpActMode ActMode, int Lanes>
void launch_mxfp4_up_lanes(const uint16_t* x_bf16, int m, const int32_t* idx,
                           const uint8_t* w_ptr, uint16_t* out_bf16, const LaunchPolicy& policy,
                           cudaStream_t stream, const Shape& shape) {
    constexpr int k_rpc = 256 / Lanes;
    const dim3 grid(static_cast<unsigned>(math::ceil_div(shape.inter, k_rpc)),
                    static_cast<unsigned>(m * shape.top_k));
    if (m == 1) {
        CUDA_CHECK(pdl_launch(mxfp4_up_decode_kernel<ActMode, Lanes, true>, grid, dim3(256), 0,
                              stream, policy.pdl, x_bf16, idx, w_ptr, 1, shape.hidden, shape.inter,
                              shape.top_k, out_bf16, shape.swiglu_limit, shape.act_clamp));
    } else {
        CUDA_CHECK(pdl_launch(mxfp4_up_decode_kernel<ActMode, Lanes, false>, grid, dim3(256), 0,
                              stream, policy.pdl, x_bf16, idx, w_ptr, m, shape.hidden, shape.inter,
                              shape.top_k, out_bf16, shape.swiglu_limit, shape.act_clamp));
    }
}

template <int Lanes>
void launch_mxfp4_down_lanes(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                             const uint8_t* w_ptr, float* out_f32, const Workspace& ws, int split_u,
                             const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    const int n_tiles = down_tiles(shape.hidden);
    const dim3 block(static_cast<unsigned>(Lanes * 16));
    auto* const sp_buf = (split_u > 1) ? static_cast<float*>(ws.scratch) : nullptr;
    uint32_t* const sp_cnt = (split_u > 1) ? ws.counters : nullptr;
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_u));
    if (m == 1) {
        if (split_u == 4) {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 4, true, 4>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, 1, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, sp_buf, sp_cnt));
        } else {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, true, 4>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, 1, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, nullptr, nullptr));
        }
        return;
    }
    if (m <= 4) {
        if (split_u == 8) {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 8, false, 4>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, sp_buf, sp_cnt));
        } else if (split_u == 4) {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 4, false, 4>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, sp_buf, sp_cnt));
        } else {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, false, 4>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, nullptr, nullptr));
        }
        return;
    }
    if (m <= 8) {
        if (split_u == 4) {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 4, false, 8>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, sp_buf, sp_cnt));
        } else {
            CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, false, 8>, grid, block, 0,
                                  stream, policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden,
                                  shape.inter, shape.top_k, out_f32, nullptr, nullptr));
        }
        return;
    }
    if (split_u == 2) {
        CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 2, false, 16>, grid, block, 0, stream,
                              policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden, shape.inter,
                              shape.top_k, out_f32, sp_buf, sp_cnt));
    } else {
        CUDA_CHECK(pdl_launch(mxfp4_down_decode_kernel<Lanes, 1, false, 16>, grid, block, 0, stream,
                              policy.pdl, act_bf16, idx, wts, w_ptr, m, shape.hidden, shape.inter,
                              shape.top_k, out_f32, nullptr, nullptr));
    }
}

int pick_mxfp4_down_split_u(int m, int n_tiles, int top_k, int sms, bool ws_ready) noexcept {
    if (!ws_ready || sms <= 0) return 1;
    const int nslots = m * top_k;
    if (m == 1) {
        return (top_k >= 4 && n_tiles < sms) ? 4 : 1;
    }
    const int target_ctas = sms * 2;
    if (m <= 4) {
        if (nslots >= 8 && n_tiles * 4 < sms) return 8;
        if (nslots >= 4 && n_tiles < target_ctas) return 4;
        return 1;
    }
    if (m <= 8) {
        return (nslots >= 4 && n_tiles < target_ctas) ? 4 : 1;
    }
    return (nslots >= 2 && n_tiles < target_ctas) ? 2 : 1;
}

}  // namespace

bool supports_mxfp4_up_decode(const Expert& expert, int m, const Shape& shape,
                              const float2* delta_gu) noexcept {
    if (expert.w13_format != ExpertFormat::mxfp4 || expert.w13_layout != ExpertLayout::row_major) {
        return false;
    }
    if (!is_supported_moe_act_layout(expert.gate_up, shape.act)) return false;
    if (delta_gu != nullptr) return false;
    if (m < 1 || m > k_mxfp4_max_decode_m || shape.top_k < 1 ||
        m * shape.top_k > k_mxfp4_max_slots) {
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
    if (m < 1 || m > k_mxfp4_max_decode_m || shape.top_k < 1 ||
        m * shape.top_k > k_mxfp4_max_slots) {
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
    if (mode == UpActMode::nongated_sqrelu_tanh && shape.hidden == 768 && (shape.inter % 16) == 0) {
        const dim3 grid(static_cast<unsigned>(shape.inter / 16),
                        static_cast<unsigned>(m * shape.top_k));
        if (m == 1) {
            CUDA_CHECK(pdl_launch(mxfp4_up_staged_768_kernel<true>, grid, dim3(256), 0, stream,
                                  policy.pdl, x_bf16, idx, w_ptr, 1, shape.inter, shape.top_k,
                                  out_bf16, shape.act_clamp));
        } else {
            CUDA_CHECK(pdl_launch(mxfp4_up_staged_768_kernel<false>, grid, dim3(256), 0, stream,
                                  policy.pdl, x_bf16, idx, w_ptr, m, shape.inter, shape.top_k,
                                  out_bf16, shape.act_clamp));
        }
        return;
    }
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
    const int split_u = pick_mxfp4_down_split_u(m, n_tiles, shape.top_k, policy.sms, ws_ready);
    const int nblocks = shape.inter >> 5;
    if (nblocks <= 32) {
        launch_mxfp4_down_lanes<16>(act_bf16, m, idx, wts, w_ptr, out_f32, ws, split_u, policy,
                                    stream, shape);
    } else {
        launch_mxfp4_down_lanes<32>(act_bf16, m, idx, wts, w_ptr, out_f32, ws, split_u, policy,
                                    stream, shape);
    }
}

}  // namespace seppia::kernels::moe::detail
