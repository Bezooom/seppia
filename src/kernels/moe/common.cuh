#pragma once

#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe::detail {

inline constexpr int k_h = 2304;
inline constexpr int k_i = 1152;
inline constexpr int k_experts = 128;
inline constexpr int k_topk = 8;
inline constexpr int k_max_m = k_max_decode_m;
inline constexpr int k_tile = k_tile_rows_decode;
inline constexpr int k_up_warps = k_h / 128;
inline constexpr int k_up_slot_div = 4;
inline constexpr int k_down_groups = k_i / 128;
inline constexpr int k_down_par = 2;
inline constexpr int k_down_warps = k_down_groups * k_down_par;
inline constexpr int k_split_warps = k_down_groups;
inline constexpr int k_split_slot_div = 4;

template <int kH, int kI, int kExperts>
struct MoeDims {
    static constexpr int k_h = kH;
    static constexpr int k_i = kI;
    static constexpr int k_experts = kExperts;
    static constexpr int k_up_warps = kH / 128;
    static constexpr int k_down_groups = kI / 128;
    static constexpr int k_down_warps = k_down_groups * k_down_par;
    static constexpr int k_split_warps = k_down_groups;
    static constexpr int k_down_tiles = kH / k_tile;
};

// On sm_90+ PDL, memory-clobber loads keep dependent reads after griddepcontrol.wait.
__device__ __forceinline__ uint4 load_ro_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_u4(ptr);
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ int load_ro_i32(const int* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_i32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_ro_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float load_rw_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return pdl_load_dep_f32(ptr);
#else
    return *ptr;
#endif
}


constexpr bool is_kquant_fast_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::iq4_xs || fmt == ExpertFormat::q4_k ||
           fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k;
}

template <ExpertFormat k_fmt>
inline constexpr bool k_q8_needs_sum = weights::expert_spec(k_fmt).needs_q8_sum;


inline constexpr int k_fast_nvfp4 = 0;
inline constexpr int k_fast_mxfp8 = 1;
inline constexpr int k_fast_fp8_block = 2;

constexpr bool is_fast_expert_format(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::nvfp4 || fmt == ExpertFormat::mxfp8 ||
           fmt == ExpertFormat::fp8_block;
}

template <class Fn>
inline void dispatch_fast_fmt(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::nvfp4:
            fn(std::integral_constant<int, k_fast_nvfp4>{});
            return;
        case ExpertFormat::mxfp8:
            fn(std::integral_constant<int, k_fast_mxfp8>{});
            return;
        case ExpertFormat::fp8_block:
            fn(std::integral_constant<int, k_fast_fp8_block>{});
            return;
        default:
            SEPPIA_UNREACHABLE();
    }
}


template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk(const uint16_t* xptr, uint32_t (&x)[16]) {
    const auto* xp = reinterpret_cast<const uint8_t*>(xptr);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 q = pdl_load_gpu_relaxed_u4(xp + 16 * v);
        x[4 * v + 0] = q.x;
        x[4 * v + 1] = q.y;
        x[4 * v + 2] = q.z;
        x[4 * v + 3] = q.w;
    }
}

template <bool k_dep = false>
__device__ __forceinline__ void load_x_chunk_or_zero(const uint16_t* xrow, int c, uint32_t (&x)[16]) {
    if (xrow != nullptr) {
        load_x_chunk<k_dep>(xrow + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}


__device__ __forceinline__ uint64_t slot_mask(int e, int lo, int hi) {
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lo == e);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, hi == e);
    return static_cast<uint64_t>(m0) | (static_cast<uint64_t>(m1) << 32);
}

__device__ __forceinline__ float squared_relu_tanh_act(float x_f32, float clamp) {
    const float x = round_bf16(x_f32);
    if (x <= 0.0f) return 0.0f;
    const float t = clamp > 0.0f ? (clamp * tanhf(x / clamp)) : x;
    const float r = t > 0.0f ? t : 0.0f;
    return isnan(x_f32) ? x_f32 : (r * r);
}

template <bool k_softcap = true>
__device__ __forceinline__ float swiglu_act(float gate_f32, float up_f32,
                                            float swiglu_limit = 0.0f) {
    const float gate = round_bf16(gate_f32);
    const float up = round_bf16(up_f32);
    if constexpr (k_softcap) {
        const float sig = 1.0f / (1.0f + expf(-gate));
        return __fmul_rn(__fmul_rn(tanhf(gate * 0.25f) * 4.0f, sig), tanhf(up * 0.04f) * 25.0f);
    } else {
        const float g = swiglu_limit > 0.0f ? fminf(gate, swiglu_limit) : gate;
        const float u =
            swiglu_limit > 0.0f ? fmaxf(-swiglu_limit, fminf(up, swiglu_limit)) : up;
        const float sig = 1.0f / (1.0f + expf(-g));
        return __fmul_rn(__fmul_rn(g, sig), u);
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

__host__ __device__ constexpr int expert_block_qk(ExpertFormat fmt) noexcept {
    switch (fmt) {
        case ExpertFormat::nvfp4:         return 16;
        case ExpertFormat::mxfp8:         return 32;
        case ExpertFormat::mxfp8_block32: return 32;
        case ExpertFormat::bf16:          return 1;
        case ExpertFormat::fp8:           return 1;
        case ExpertFormat::fp8_block:     return 128;
        case ExpertFormat::int8:          return 1;
        case ExpertFormat::q4_0:          return 32;
        case ExpertFormat::q5_0:          return 32;
        case ExpertFormat::q8_0:          return 32;
        case ExpertFormat::q2_k:          return 256;
        case ExpertFormat::q3_k:          return 256;
        case ExpertFormat::q4_k:          return 256;
        case ExpertFormat::q5_k:          return 256;
        case ExpertFormat::q6_k:          return 256;
        case ExpertFormat::iq4_nl:        return 32;
        case ExpertFormat::iq4_xs:        return 256;
        case ExpertFormat::mxfp4:         return 32;
        case ExpertFormat::q4_1:          return 32;
        case ExpertFormat::q5_1:          return 32;
        case ExpertFormat::q2_0:          return 64;
        case ExpertFormat::iq1_s:         return 256;
        case ExpertFormat::iq1_m:         return 256;
        case ExpertFormat::iq2_xxs:       return 256;
        case ExpertFormat::iq2_xs:        return 256;
        case ExpertFormat::iq2_s:         return 256;
        case ExpertFormat::iq3_xxs:       return 256;
        case ExpertFormat::iq3_s:         return 256;
        case ExpertFormat::exl3:          return 128;
    }
    return 1;
}

__host__ __device__ constexpr std::size_t expert_row_bytes(ExpertFormat fmt,
                                                           int cols) noexcept {
    const auto c = static_cast<std::size_t>(cols);
    switch (fmt) {
        case ExpertFormat::nvfp4:         return c / 2;
        case ExpertFormat::mxfp8:         return c;
        case ExpertFormat::mxfp8_block32: return c;
        case ExpertFormat::bf16:          return c * 2;
        case ExpertFormat::fp8:           return c;
        case ExpertFormat::fp8_block:     return c;
        case ExpertFormat::int8:          return c;
        case ExpertFormat::q4_0:          return (c / 32) * sizeof(BlockQ4_0);
        case ExpertFormat::q5_0:          return (c / 32) * sizeof(BlockQ5_0);
        case ExpertFormat::q8_0:          return (c / 32) * sizeof(BlockQ8_0);
        case ExpertFormat::q2_k:          return (c / 256) * sizeof(BlockQ2_K);
        case ExpertFormat::q3_k:          return (c / 256) * sizeof(BlockQ3_K);
        case ExpertFormat::q4_k:          return (c / 256) * sizeof(BlockQ4_K);
        case ExpertFormat::q5_k:          return (c / 256) * sizeof(BlockQ5_K);
        case ExpertFormat::q6_k:          return (c / 256) * sizeof(BlockQ6_K);
        case ExpertFormat::iq4_nl:        return (c / 32) * sizeof(BlockIQ4_NL);
        case ExpertFormat::iq4_xs:        return (c / 256) * sizeof(BlockIQ4_XS);
        case ExpertFormat::mxfp4:         return (c / 32) * sizeof(BlockMXFP4);
        case ExpertFormat::q4_1:          return (c / 32) * sizeof(BlockQ4_1);
        case ExpertFormat::q5_1:          return (c / 32) * sizeof(BlockQ5_1);
        case ExpertFormat::q2_0:          return (c / 64) * sizeof(BlockQ2_0);
        case ExpertFormat::iq1_s:         return (c / 256) * sizeof(BlockIQ1_S);
        case ExpertFormat::iq1_m:         return (c / 256) * sizeof(BlockIQ1_M);
        case ExpertFormat::iq2_xxs:       return (c / 256) * sizeof(BlockIQ2_XXS);
        case ExpertFormat::iq2_xs:        return (c / 256) * sizeof(BlockIQ2_XS);
        case ExpertFormat::iq2_s:         return (c / 256) * sizeof(BlockIQ2_S);
        case ExpertFormat::iq3_xxs:       return (c / 256) * sizeof(BlockIQ3_XXS);
        case ExpertFormat::iq3_s:         return (c / 256) * sizeof(BlockIQ3_S);
        case ExpertFormat::exl3:          return 0;
    }
    return 0;
}


template <bool Softcap>
__device__ __forceinline__ float exl3_swiglu(float g, float u) {
    if constexpr (Softcap) {
        constexpr float k_cap = 30.0f;
        const float gs = (k_cap * tanhf(g / k_cap)) / (1.0f + expf(-g));
        return gs * (k_cap * tanhf(u / k_cap));
    } else {
        return (g / (1.0f + expf(-g))) * u;
    }
}

__device__ __forceinline__ float conv4_residual(float4 cw, float v3, float v2, float v1, float v0) {
    constexpr float k_inv_sqrt5 = 1.0f / 2.2360679774997896f;
    float acc = __fmul_rn(cw.x, v3);
    acc = __fadd_rn(acc, __fmul_rn(cw.y, v2));
    acc = __fadd_rn(acc, __fmul_rn(cw.z, v1));
    acc = __fadd_rn(acc, __fmul_rn(cw.w, v0));
    return __fmul_rn(__fadd_rn(acc, v0), k_inv_sqrt5);
}

template <bool k_split, int kI = k_i>
__device__ __forceinline__ void up_row_pair(int e, int tile, int g, std::size_t& row0,
                                            std::size_t& row1) {
    constexpr int k_r = 2 * kI;
    row0 = k_split ? (static_cast<std::size_t>(e) * k_r + tile * 8 + g)
                   : (static_cast<std::size_t>(e) * k_r + tile * k_tile + g);
    row1 = k_split ? (row0 + kI) : (row0 + 8);
}

template <bool k_loop, class Fn>
__device__ __forceinline__ void for_each_unique_slot(const int32_t* __restrict__ idx, int nslots,
                                                     int lo, int hi, Fn&& fn) {
    if constexpr (!k_loop) {
        const int slot = blockIdx.y;
        const int e = pdl_load_dep_i32(idx + slot);
        const uint64_t mask = slot_mask(e, lo, hi);
        if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
    } else {
#pragma unroll 1
        for (int slot = blockIdx.y; slot < nslots; slot += gridDim.y) {
            const int e = __shfl_sync(0xFFFFFFFFu, slot < 32 ? lo : hi, slot & 31);
            const uint64_t mask = slot_mask(e, lo, hi);
            if (__ffsll(static_cast<long long>(mask)) - 1 == slot) fn(slot, e, mask);
        }
    }
}

template <int kI = k_i>
__device__ __forceinline__ const uint16_t* xrow_for_mask(
    const uint16_t* act, uint64_t mask, int g, int m) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    return kmask != 0u
               ? (act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI)
               : nullptr;
}

template <bool k_dep = false, int kI = k_i>
__device__ __forceinline__ void load_act_chunk_or_zero(const uint16_t* act, uint64_t mask, int g,
                                                       int m, int c, uint32_t (&x)[16]) {
    const uint32_t kmask = g < m ? static_cast<uint32_t>((mask >> (8 * g)) & 0xFFu) : 0u;
    if (kmask != 0u) {
        load_x_chunk<k_dep>(
            act + (static_cast<std::size_t>(g) * k_topk + (__ffs(kmask) - 1)) * kI + 32 * c, x);
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) x[v] = 0;
    }
}

template <int k_warps, bool k_split, int kI = k_i, bool k_softcap = true>
__device__ __forceinline__ void store_up_tile(int warp, int lane, int g, int t, int tile, int m,
                                              uint64_t mask, const float (&d)[4],
                                              float (&red)[k_warps][32][4],
                                              float (&tile_out)[k_tile][k_max_m + 1],
                                              uint16_t* __restrict__ out,
                                              const float2* __restrict__ delta_gu = nullptr,
                                              float swiglu_limit = 0.0f) {
#pragma unroll
    for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[v];
    __syncthreads();
    if (warp != 0) return;
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ww = 0; ww < k_warps; ++ww) {
#pragma unroll
        for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
    }
    tile_out[g][2 * t] = s[0];
    tile_out[g][2 * t + 1] = s[1];
    tile_out[g + 8][2 * t] = s[2];
    tile_out[g + 8][2 * t + 1] = s[3];
    __syncwarp();
    for (int idx2 = lane; idx2 < 8 * m; idx2 += 32) {
        const int p = idx2 & 7;
        const int n = idx2 >> 3;
        uint32_t kmask = static_cast<uint32_t>((mask >> (8 * n)) & 0xFFu);
        if (kmask != 0u) {
            const float gate = k_split ? tile_out[p][n] : tile_out[2 * p][n];
            const float up = k_split ? tile_out[p + 8][n] : tile_out[2 * p + 1][n];
            if (delta_gu == nullptr) {
                const uint16_t ab = f32_to_bf16_bits(swiglu_act<k_softcap>(gate, up, swiglu_limit));
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    out[(static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p] = ab;
                }
            } else {
                while (kmask != 0u) {
                    const int k = __ffs(kmask) - 1;
                    kmask &= kmask - 1u;
                    const std::size_t oi =
                        (static_cast<std::size_t>(n) * k_topk + k) * kI + tile * 8 + p;
                    const float2 dg = delta_gu[oi];
                    out[oi] = f32_to_bf16_bits(
                        swiglu_act<k_softcap>(gate + dg.x, up + dg.y, swiglu_limit));
                }
            }
        }
    }
}

__device__ __forceinline__ float dot_bf16x2_16(const uint32_t (&a)[16],
                                               const uint32_t (&b)[16]) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc = fmaf(bf16_lo_to_f32(a[i]), bf16_lo_to_f32(b[i]), acc);
        acc = fmaf(bf16_hi_to_f32(a[i]), bf16_hi_to_f32(b[i]), acc);
    }
    return acc;
}

__device__ __forceinline__ void decode_tree_ancestors(uint8_t mask, int mm, int& i1, int& i2,
                                                      int& i3) {
    uint32_t anc = static_cast<uint32_t>(mask) & ((1u << mm) - 1u);
    i1 = 2;
    i2 = 1;
    i3 = 0;
    if (anc != 0u) {
        const int p1 = 31 - __clz(anc);
        i1 = 3 + p1;
        anc ^= (1u << p1);
        if (anc != 0u) {
            const int p2 = 31 - __clz(anc);
            i2 = 3 + p2;
            anc ^= (1u << p2);
            i3 = (anc != 0u) ? (3 + (31 - __clz(anc))) : 2;
        } else {
            i2 = 2;
            i3 = 1;
        }
    }
}

template <int TileCols = k_tile, bool Tree = false, int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue(int tile, int m,
                                                    const float (&sbuf)[k_max_m][TileCols],
                                                    const float* __restrict__ conv_w,
                                                    float* __restrict__ conv_state,
                                                    float* __restrict__ out,
                                                    float* __restrict__ conv_hist,
                                                    const uint8_t* __restrict__ tree_mask = nullptr,
                                                    int hidden_rt = kH) {
    const int hidden = kH > 0 ? kH : hidden_rt;
    const int col = static_cast<int>(threadIdx.x);
    if (col >= TileCols) return;
    const int ch = tile * TileCols + col;
    if constexpr (kH == 0) {
        if (ch >= hidden) return;
    }
    if (conv_w == nullptr) {
#pragma unroll
        for (int mm = 0; mm < k_max_m; ++mm) {
            if (mm < m) out[static_cast<std::size_t>(mm) * hidden + ch] = sbuf[mm][col];
        }
        return;
    }

    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    if constexpr (Tree) {
        auto load_e = [&](int idx) -> float {
            return idx < 3 ? pdl_load_dep_f32(conv_state + static_cast<std::size_t>(idx) * hidden + ch)
                           : sbuf[idx - 3][col];
        };
#pragma unroll 1
        for (int mm = 0; mm < m; ++mm) {
            int i1 = 2;
            int i2 = 1;
            int i3 = 0;
            decode_tree_ancestors(pdl_load_gpu_relaxed_u8(tree_mask + mm), mm, i1, i2, i3);
            const float v0 = sbuf[mm][col];
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, load_e(i3), load_e(i2), load_e(i1), v0);
            if (conv_hist != nullptr) conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = v0;
        }
        return;
    }

    float ext[k_max_m + 3];
    ext[0] = pdl_load_dep_f32(conv_state + ch);
    ext[1] = pdl_load_dep_f32(conv_state + hidden + ch);
    ext[2] = pdl_load_dep_f32(conv_state + static_cast<std::size_t>(2) * hidden + ch);
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) ext[mm + 3] = mm < m ? sbuf[mm][col] : 0.0f;
#pragma unroll
    for (int mm = 0; mm < k_max_m; ++mm) {
        if (mm < m) {
            out[static_cast<std::size_t>(mm) * hidden + ch] =
                conv4_residual(cw, ext[mm], ext[mm + 1], ext[mm + 2], ext[mm + 3]);
            if (conv_hist != nullptr) {
                conv_hist[static_cast<std::size_t>(mm) * hidden + ch] = ext[mm + 3];
            }
        }
    }
    // Select chain keeps ext[] in registers (dynamic indexing spills ext[] to local memory).
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float v = ext[j];
#pragma unroll
        for (int mm = 1; mm <= k_max_m; ++mm) v = mm <= m ? ext[mm + j] : v;
        conv_state[static_cast<std::size_t>(j) * hidden + ch] = v;
    }
}


template <int kExperts = k_experts>
__device__ __forceinline__ void compact_unique_warp0(const int32_t* __restrict__ idx, int nslots,
                                                     int* uexp, uint64_t* umask, int* nuniq,
                                                     uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < kExperts / 4; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kExperts = k_experts>
__device__ __forceinline__ void load_wts_and_compact_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq, uint8_t* first_lo_slot, uint32_t* hi_for_lo) {
    const int lane = threadIdx.x & 31;
    if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
    if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    compact_unique_warp0<kExperts>(idx, nslots, uexp, umask, nuniq, first_lo_slot, hi_for_lo);
}


template <int kH, int kWarps, bool Tree, bool SplitU>
__device__ __forceinline__ void finish_down_16r_tile(
    int tile, int sp, int tid, int m, const float (&wred)[kWarps][k_max_m][16],
    float (&sbuf)[k_max_m][16], float* __restrict__ split_partial,
    uint32_t* __restrict__ split_counters, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ out, float* __restrict__ conv_hist,
    const uint8_t* __restrict__ tree_mask, int hidden_rt = kH) {
    constexpr int k_rows = 16;
    const int hidden = kH > 0 ? kH : hidden_rt;
    const std::size_t tile_row = static_cast<std::size_t>(tile) * k_rows;
    const bool active = tid < m * k_rows;
    const int r = tid & 15;
    const int mi = tid >> 4;
    float s = 0.0f;
    if (active) {
#pragma unroll
        for (int wp = 0; wp < kWarps; ++wp) s = __fadd_rn(s, wred[wp][mi][r]);
    }
    if constexpr (SplitU) {
        __shared__ uint32_t s_last;
        const std::size_t tile_stride = static_cast<std::size_t>(k_max_m) * k_rows;
        if (active) {
            __stcg(split_partial + static_cast<std::size_t>(tile * 2 + sp) * tile_stride + tid, s);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t ticket = 0u;
            // Acquire-release atomic orders split_partial stores before last-CTA reduction.
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(ticket)
                         : "l"(split_counters + tile)
                         : "memory");
            s_last = (ticket == 1u) ? 1u : 0u;
            if (s_last != 0u) split_counters[tile] = 0u;
        }
        __syncthreads();
        if (s_last == 0u) {
            pdl_trigger();
            return;
        }
        if (active) {
            const float* p0 =
                split_partial + static_cast<std::size_t>(tile * 2) * tile_stride + tid;
            s = __fadd_rn(__ldcg(p0), __ldcg(p0 + tile_stride));
        }
    } else {
        (void)sp;
        (void)split_partial;
        (void)split_counters;
        pdl_trigger();
    }
    if (active) {
        const float rounded = round_bf16(s);
        if (!Tree && conv_w == nullptr) {
            out[static_cast<std::size_t>(mi) * hidden + tile_row + r] = rounded;
        } else {
            sbuf[mi][r] = rounded;
        }
    }
    if (Tree || conv_w != nullptr) {
        __syncthreads();
        apply_down_epilogue<k_rows, Tree, kH>(tile, m, sbuf, conv_w, conv_state, out, conv_hist,
                                              tree_mask, hidden);
    }
    if constexpr (SplitU) pdl_trigger();
}

__device__ __forceinline__ void compact_unique_any_experts_warp0(
    const int32_t* __restrict__ idx, const float* __restrict__ wts, int nslots, int* uexp,
    uint64_t* umask, float* swts, int* nuniq) {
    const int lane = threadIdx.x & 31;
    if (swts != nullptr) {
        if (lane < nslots) swts[lane] = pdl_load_dep_f32(wts + lane);
        if (lane + 32 < nslots) swts[lane + 32] = pdl_load_dep_f32(wts + lane + 32);
    }
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo);
    }
    if (nslots <= 32) {
        if (lane == 0) *nuniq = n_lo;
        return;
    }
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    int matched_u = -1;
    if (first_hi_local) {
        for (int u = 0; u < n_lo; ++u) {
            if (uexp[u] == hi) {
                matched_u = u;
                break;
            }
        }
        if (matched_u >= 0) {
            umask[matched_u] |= (static_cast<uint64_t>(m_hi) << 32);
        }
    }
    const bool first_hi = first_hi_local && (matched_u < 0);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

template <int kH = k_h>
__device__ __forceinline__ void apply_down_epilogue_m1(int ch, float s0,
                                                       const float* __restrict__ conv_w,
                                                       float* __restrict__ conv_state,
                                                       float* __restrict__ out,
                                                       float* __restrict__ conv_hist,
                                                       int hidden_rt = kH) {
    if (conv_w == nullptr) {
        out[ch] = s0;
        return;
    }
    const std::size_t hidden = static_cast<std::size_t>(kH > 0 ? kH : hidden_rt);
    const float4 cw = *reinterpret_cast<const float4*>(conv_w + 4 * ch);
    const float e0 = load_rw_f32(conv_state + ch);
    const float e1 = load_rw_f32(conv_state + hidden + ch);
    const float e2 = load_rw_f32(conv_state + 2 * hidden + ch);
    out[ch] = conv4_residual(cw, e0, e1, e2, s0);
    if (conv_hist != nullptr) conv_hist[ch] = s0;
    conv_state[ch] = e1;
    conv_state[hidden + ch] = e2;
    conv_state[2 * hidden + ch] = s0;
}


using l2::dispatch_evict;

template <class Fn>
inline void dispatch_tile_spec(const Shape& shape, const char* err, Fn&& fn) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            fn(MoeDims<2304, 1152, 128>{});
            return;
        case TileSpec::h2048_i512_e256:
            fn(MoeDims<2048, 512, 256>{});
            return;
        case TileSpec::generic:
            SEPPIA_CHECK(false, err);
            return;
    }
}

template <class Fn>
inline void dispatch_expert_format(ExpertFormat fmt, Fn&& fn) {
    switch (fmt) {
        case ExpertFormat::nvfp4:  fn(std::integral_constant<ExpertFormat, ExpertFormat::nvfp4>{}); return;
        case ExpertFormat::mxfp8:  fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp8>{}); return;
        case ExpertFormat::bf16:      fn(std::integral_constant<ExpertFormat, ExpertFormat::bf16>{}); return;
        case ExpertFormat::fp8:       fn(std::integral_constant<ExpertFormat, ExpertFormat::fp8>{}); return;
        case ExpertFormat::fp8_block: fn(std::integral_constant<ExpertFormat, ExpertFormat::fp8_block>{}); return;
        case ExpertFormat::int8:      fn(std::integral_constant<ExpertFormat, ExpertFormat::int8>{}); return;
        case ExpertFormat::q4_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_0>{}); return;
        case ExpertFormat::q5_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_0>{}); return;
        case ExpertFormat::q8_0:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q8_0>{}); return;
        case ExpertFormat::q2_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_k>{}); return;
        case ExpertFormat::q3_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q3_k>{}); return;
        case ExpertFormat::q4_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{}); return;
        case ExpertFormat::q5_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{}); return;
        case ExpertFormat::q6_k:   fn(std::integral_constant<ExpertFormat, ExpertFormat::q6_k>{}); return;
        case ExpertFormat::iq4_nl: fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_nl>{}); return;
        case ExpertFormat::iq4_xs:        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq4_xs>{}); return;
        case ExpertFormat::mxfp4:         fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp4>{}); return;
        case ExpertFormat::q4_1:          fn(std::integral_constant<ExpertFormat, ExpertFormat::q4_1>{}); return;
        case ExpertFormat::q5_1:          fn(std::integral_constant<ExpertFormat, ExpertFormat::q5_1>{}); return;
        case ExpertFormat::q2_0:          fn(std::integral_constant<ExpertFormat, ExpertFormat::q2_0>{}); return;
        case ExpertFormat::iq1_s:         fn(std::integral_constant<ExpertFormat, ExpertFormat::iq1_s>{}); return;
        case ExpertFormat::iq1_m:         fn(std::integral_constant<ExpertFormat, ExpertFormat::iq1_m>{}); return;
        case ExpertFormat::iq2_xxs:       fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xxs>{}); return;
        case ExpertFormat::iq2_xs:        fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_xs>{}); return;
        case ExpertFormat::iq2_s:         fn(std::integral_constant<ExpertFormat, ExpertFormat::iq2_s>{}); return;
        case ExpertFormat::iq3_xxs:       fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_xxs>{}); return;
        case ExpertFormat::iq3_s:         fn(std::integral_constant<ExpertFormat, ExpertFormat::iq3_s>{}); return;
        case ExpertFormat::mxfp8_block32: fn(std::integral_constant<ExpertFormat, ExpertFormat::mxfp8_block32>{}); return;
        case ExpertFormat::exl3:          break;
    }
    SEPPIA_UNREACHABLE();
}

template <bool kNeed, int kRows, int kBlocks>
struct Q8SumBuf {
    int16_t v[kRows][kBlocks];
};

template <int kRows, int kBlocks>
struct Q8SumBuf<false, kRows, kBlocks> {
    int16_t v[1][1];
};

template <int kThreads, int kMaxRows, int kCols, bool kNeedSum>
__device__ __forceinline__ void quantize_q8_1_coop(
    const uint16_t* __restrict__ src, int rows, int32_t (&q_qs)[kMaxRows][kCols / 32][8],
    float (&q_d)[kMaxRows][kCols / 32], Q8SumBuf<kNeedSum, kMaxRows, kCols / 32>& q_sum) {
    constexpr int k_blocks = kCols / 32;
    constexpr int k_groups = kThreads >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int grp = tid >> 2;
    const int t = tid & 3;
    const uint32_t gmask = 0xFu << ((tid & 31) & ~3);
    const int total = rows * k_blocks;
    for (int bi = grp; bi < total; bi += k_groups) {
        const int r = bi / k_blocks;
        const int b = bi - r * k_blocks;
        const uint4 v = pdl_load_gpu_relaxed_u4(src + static_cast<std::size_t>(r) * kCols + b * 32 + t * 8);
        __nv_bfloat162 vm = __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)),
                                    __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vm = __hmax2(vm, __hmax2(__habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)),
                                 __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w))));
        const float2 fm = __bfloat1622float2(vm);
        float amax = fmaxf(fm.x, fm.y);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        const bool nonzero = amax >= 1e-30f;
        const float d = nonzero ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_d = nonzero ? (127.0f * __frcp_rn(amax)) : 0.0f;
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int32_t q0 = static_cast<int32_t>(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_d));
        const int32_t q1 = static_cast<int32_t>(f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_d));
        q_qs[r][b][2 * t + 0] = q0;
        q_qs[r][b][2 * t + 1] = q1;
        if constexpr (kNeedSum) {
            int sq = __dp4a(q0, 0x01010101, __dp4a(q1, 0x01010101, 0));
            sq += __shfl_xor_sync(gmask, sq, 2);
            sq += __shfl_xor_sync(gmask, sq, 1);
            if (t == 0) q_sum.v[r][b] = static_cast<int16_t>(sq);
        }
        if (t == 0) q_d[r][b] = d;
    }
}


void launch_quantize_q8_mma_u4(const uint16_t* act, int nslots, int inter, uint32_t* q8_qs,
                               float2* q8_ds, bool enable_pdl, cudaStream_t stream);

void up_s8tc(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
             const Shape& shape, const float2* delta_gu = nullptr,
             const Workspace* ws = nullptr);

void down_s8tc(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape);

bool supports_mxfp4_up_decode(const Expert& expert, int m, const Shape& shape,
                              const float2* delta_gu) noexcept;
bool supports_mxfp4_down_decode(const Expert& expert, int m, const Shape& shape,
                                const float* conv_w) noexcept;
void up_mxfp4_decode(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                     uint16_t* out_bf16, const LaunchPolicy& policy, cudaStream_t stream,
                     const Shape& shape);
void down_mxfp4_decode(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                       const Expert& expert, float* out_f32, const Workspace& ws,
                       const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape);

bool supports_iq_dp4a_up_decode(const Expert& expert, int m, const Shape& shape,
                                const float2* delta_gu, const Workspace* ws) noexcept;
bool supports_iq_dp4a_down_decode(const Expert& expert, int m, const Shape& shape,
                                  const float* conv_w, const Workspace& ws) noexcept;
void up_iq_dp4a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
                uint16_t* out_bf16, const Workspace& ws, const LaunchPolicy& policy,
                cudaStream_t stream, const Shape& shape);
void down_iq_dp4a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                  const Expert& expert, float* out_f32, const Workspace& ws,
                  const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape);

inline bool is_accelerated_decode_moe_fmt(ExpertFormat fmt) noexcept {
    return fmt == ExpertFormat::mxfp4 || fmt == ExpertFormat::iq1_s || fmt == ExpertFormat::iq1_m ||
           fmt == ExpertFormat::iq2_xxs || fmt == ExpertFormat::iq2_xs ||
           fmt == ExpertFormat::iq2_s || fmt == ExpertFormat::iq3_xxs ||
           fmt == ExpertFormat::iq3_s || fmt == ExpertFormat::q2_k;
}

template <class Fn>
inline void dispatch_up_act_mode(UpActMode mode, Fn&& fn) {
    switch (mode) {
        case UpActMode::nongated_sqrelu_tanh:
            fn(std::integral_constant<UpActMode, UpActMode::nongated_sqrelu_tanh>{});
            return;
        case UpActMode::gated_interleaved:
            fn(std::integral_constant<UpActMode, UpActMode::gated_interleaved>{});
            return;
        case UpActMode::gated_interleaved_softcap:
            fn(std::integral_constant<UpActMode, UpActMode::gated_interleaved_softcap>{});
            return;
        case UpActMode::gated_split:
            fn(std::integral_constant<UpActMode, UpActMode::gated_split>{});
            return;
        case UpActMode::gated_split_softcap:
            fn(std::integral_constant<UpActMode, UpActMode::gated_split_softcap>{});
            return;
    }
    SEPPIA_UNREACHABLE();
}

template <class Fn>
inline void dispatch_exl3_moe_bits(uint8_t bits, Fn&& fn) {
    switch (bits) {
        case 2: fn(std::integral_constant<int, 2>{}); return;
        case 3: fn(std::integral_constant<int, 3>{}); return;
        case 4: fn(std::integral_constant<int, 4>{}); return;
        default: SEPPIA_CHECK(false, "moe::exl3: unsupported bitrate (expected 2, 3, or 4)");
    }
}

void up_kquant(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
               uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool softcap,
               bool evict_first, bool enable_pdl, cudaStream_t stream);

void down_kquant(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
                 const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
                 float* conv_hist_f32, const uint8_t* active_tree_mask, const Workspace& ws,
                 const LaunchPolicy& policy, bool use_tree, bool evict_first, bool enable_pdl,
                 cudaStream_t stream);

#ifdef SEPPIA_HAS_SM120A

void up_120a(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert,
             uint16_t* out_bf16, const LaunchPolicy& policy, bool split, bool evict_first,
             bool enable_pdl, const Shape& shape, cudaStream_t stream,
             const float2* delta_gu = nullptr);

void down_120a(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts,
               const Expert& expert, const float* conv_w, float* conv_state, float* out_f32,
               float* conv_hist_f32, const uint8_t* tree_mask, const Workspace& ws,
               const LaunchPolicy& policy, bool evict_first, bool enable_pdl, const Shape& shape,
               cudaStream_t stream);

#endif

}  // namespace seppia::kernels::moe::detail
