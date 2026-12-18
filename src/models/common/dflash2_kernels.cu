#include "models/common/dflash2.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"
#include "kernels/dense/weight_tile_dp4a.cuh"
#include "kernels/head/head_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::dflash2::kernels {
namespace {

struct DraftTokenPack {
    int32_t tokens[k_max_block_size];
};

using seppia::kernels::i8_sm_word_to_i8x4;
using seppia::kernels::pdl_device_enabled;
using seppia::kernels::pdl_launch;
using seppia::kernels::pdl_launch_dependents;
using seppia::kernels::pdl_ldg_dep_bf16;
using seppia::kernels::pdl_ldg_dep_f32;
using seppia::kernels::pdl_ldg_dep_f32x2;
using seppia::kernels::pdl_ldg_dep_f32x4;
using seppia::kernels::pdl_ldg_dep_i32;
using seppia::kernels::pdl_ldg_dep_u4;
using seppia::kernels::pdl_wait_fenced;
using seppia::kernels::sincos_cody_waite;
using seppia::kernels::warp_reduce_max;
using seppia::kernels::warp_reduce_sum;
using seppia::kernels::common::warp_bitonic_merge32_desc;
using seppia::kernels::common::warp_bitonic_sort32_asc;

__device__ __forceinline__ uint4 load_dep_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return seppia::kernels::pdl_load_dep_u4(ptr);
#else
    return *static_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t load_dep_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ int64_t load_dep_i64(const int64_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return seppia::kernels::pdl_load_dep_i64(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float dot_wf8_bf16x8(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], seppia::kernels::bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], seppia::kernels::bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], seppia::kernels::bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], seppia::kernels::bf16_hi_to_f32(xv.y), acc);
    acc = fmaf(wf[4], seppia::kernels::bf16_lo_to_f32(xv.z), acc);
    acc = fmaf(wf[5], seppia::kernels::bf16_hi_to_f32(xv.z), acc);
    acc = fmaf(wf[6], seppia::kernels::bf16_lo_to_f32(xv.w), acc);
    acc = fmaf(wf[7], seppia::kernels::bf16_hi_to_f32(xv.w), acc);
    return acc;
}

// 0x4300|q encodes exact bf16 (128+q) for q in [0..15]; subtracting 136 (0x4308) yields exact (q-8).
__device__ __forceinline__ uint32_t i4_byte_to_bf16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x43004300u;
    const uint32_t bias_bits = 0x43084308u;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bias_bits);
    const __nv_bfloat162 r = __hsub2(v, b);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void apply_neox_rope_pair(float x0, float x1, int pair, int64_t pos,
                                                     float neg_2_log_theta_over_d,
                                                     __nv_bfloat16& out0, __nv_bfloat16& out1) {
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    float s = 0.0f;
    float c = 0.0f;
    sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
    out0 = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    out1 = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

__global__ void __launch_bounds__(32)
set_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                  const int32_t* __restrict__ anchor_dev, int32_t mask_token_id, int block_size,
                  int64_t commit_start_pos, bool write_commit_pos, int64_t prefix_len,
                  int64_t rope_pos_offset, float temperature, int32_t top_k, float top_p,
                  uint64_t seed, float tree_temp, float tree_depth_decay, int32_t tree_max_width,
                  SuffixHint suffix_hint, int32_t vocab_size) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        if (a < 0 || (vocab_size > 0 && a >= vocab_size)) a = mask_token_id;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        if (write_commit_pos) params->commit_start_pos = commit_start_pos;
        params->prefix_len = prefix_len;
        params->rope_pos_offset = rope_pos_offset;
        params->temperature = temperature;
        params->top_k = top_k;
        params->top_p = top_p;
        params->seed = seed;
        params->draft_count = block_size - 1;
        params->tree_temp = tree_temp;
        params->tree_depth_decay = tree_depth_decay;
        params->tree_max_width = tree_max_width;
        params->suffix_hint = suffix_hint;
    }
}

__global__ void __launch_bounds__(32)
set_commit_pos_kernel(DeviceParams* __restrict__ params, int64_t commit_start_pos) {
    if (threadIdx.x == 0) params->commit_start_pos = commit_start_pos;
}

__global__ void __launch_bounds__(32)
override_draft_tokens_kernel(DeviceParams* __restrict__ params, DraftTokenPack pack, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        params->draft_tokens[tid] = pack.tokens[tid];
        params->draft_confidences[tid] = 1.0f;
    }
    if (tid == 0) params->draft_count = count;
}

__global__ void __launch_bounds__(128)
quantize_int4_g128_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                          uint32_t* __restrict__ out_qwords,
                          uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_groups = cols >> 7;
    const int gidx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_groups = rows * num_groups;
    if (gidx >= total_groups) return;
    const int row = gidx / num_groups;
    const int grp = gidx - row * num_groups;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = warp_reduce_max(local_max);
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)));
    const uint32_t q2 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)));
    const uint32_t q3 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((lane & 1) == 0) {
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(lane >> 1);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        out_scales_f16[gidx] = __half_as_ushort(s_h);
    }
}

__global__ void __launch_bounds__(128)
quantize_int4_g32_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                         uint32_t* __restrict__ out_qwords,
                         uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_sg = cols >> 7;
    const int sg_idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_sg = rows * num_sg;
    if (sg_idx >= total_sg) return;
    const int row = sg_idx / num_sg;
    const int sg = sg_idx - row * num_sg;
    const int s = lane >> 3;
    const int sub = lane & 7;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(sg) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)));
    const uint32_t q2 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)));
    const uint32_t q3 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((sub & 1) == 0) {
        const int t = sub >> 1;
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u +
            static_cast<std::size_t>(s);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (sub == 0) {
        out_scales_f16[static_cast<std::size_t>(sg_idx) * 4u + static_cast<std::size_t>(s)] =
            __half_as_ushort(s_h);
    }
}

template <int SplitK, int MBlocks>
__device__ __forceinline__ void int4_g32_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, uint32_t zero_opaque,
    float (&acc)[MBlocks][4]) {
    const int num_sg = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const std::size_t row_scales = static_cast<std::size_t>(cols >> 5);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * row_scales;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * row_scales;
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    auto load_sg = [&](int sg, uint4& av, uint4& bv, uint2& sa_p, uint2& sb_p) {
        const std::size_t w_off =
            static_cast<std::size_t>(sg) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qa_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qb_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa_p = valid_a ? seppia::kernels::ld_ro_weight_u32x2(
                             reinterpret_cast<const uint2*>(sa_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
        sb_p = valid_b ? seppia::kernels::ld_ro_weight_u32x2(
                             reinterpret_cast<const uint2*>(sb_base + static_cast<std::size_t>(sg) * 4u))
                       : make_uint2(0u, 0u);
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (SplitK <= 4);
    uint4 av{}, bv{};
    uint2 sa_p{}, sb_p{};
    if constexpr (k_pipe) {
        if (sk < num_sg) load_sg(sk, av, bv, sa_p, sb_p);
    }
    pdl_wait_fenced(zero_opaque);

    if (sk < num_sg) {
        for (int sg = sk; sg < num_sg; sg += SplitK) {
            uint4 nav{}, nbv{};
            uint2 nsa_p = make_uint2(0u, 0u), nsb_p = make_uint2(0u, 0u);
            if constexpr (k_pipe) {
                const int nsg = sg + SplitK;
                if (nsg < num_sg) load_sg(nsg, nav, nbv, nsa_p, nsb_p);
            } else {
                load_sg(sg, av, bv, sa_p, sb_p);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t sg_col = static_cast<std::size_t>(sg) * 128u +
                                       static_cast<std::size_t>(t) * 8u;

#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t sa_w = (s < 2) ? sa_p.x : sa_p.y;
                const uint32_t sb_w = (s < 2) ? sb_p.x : sb_p.y;
                const float2 sa_pair = __half22float2(*reinterpret_cast<const __half2*>(&sa_w));
                const float2 sb_pair = __half22float2(*reinterpret_cast<const __half2*>(&sb_w));
                const float sa_s = (s & 1) ? sa_pair.y : sa_pair.x;
                const float sb_s = (s & 1) ? sb_pair.y : sb_pair.x;
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
#pragma unroll
                for (int mb = 0; mb < MBlocks; ++mb) {
                    const int row_x = mb * 8 + g;
                    const bool lx = row_x < m_tile;
                    const uint4 xv =
                        lx ? load_dep_u4(x + static_cast<std::size_t>(m_base + row_x) *
                                                 static_cast<std::size_t>(cols) +
                                         sg_col + s * 32)
                           : make_uint4(0u, 0u, 0u, 0u);
                    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
                    seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
                    if (valid_a) {
                        acc[mb][0] = fmaf(gacc[0], sa_s, acc[mb][0]);
                        acc[mb][1] = fmaf(gacc[1], sa_s, acc[mb][1]);
                    }
                    if (valid_b) {
                        acc[mb][2] = fmaf(gacc[2], sb_s, acc[mb][2]);
                        acc[mb][3] = fmaf(gacc[3], sb_s, acc[mb][3]);
                    }
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa_p = nsa_p;
                sb_p = nsb_p;
            }
        }
    }
}

template <int SplitK, int MBlocks>
__device__ __forceinline__ void int4_g128_mma_accum(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ qwords,
    const uint16_t* __restrict__ scales_f16, int cols, int m_base, int m_tile, int sk, int g,
    int t, int ra, int rb, bool valid_a, bool valid_b, uint32_t zero_opaque,
    float (&acc)[MBlocks][4]) {
    const int num_groups = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * num_groups;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * num_groups;
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    auto load_grp = [&](int grp, uint4& av, uint4& bv, float& sa, float& sb) {
        const std::size_t w_off =
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(t) * 4u;
        av = valid_a
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qa_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        bv = valid_b
                 ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(
                       qb_base + w_off, wpol)
                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        sa = valid_a ? __half2float(__ushort_as_half(seppia::kernels::ld_ro_weight_u16(sa_base + grp)))
                     : 0.0f;
        sb = valid_b ? __half2float(__ushort_as_half(seppia::kernels::ld_ro_weight_u16(sb_base + grp)))
                     : 0.0f;
    };

#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    constexpr bool k_pipe = (MBlocks == 1) || (MBlocks <= 3 && SplitK <= 4);
    uint4 av{}, bv{};
    float sa = 0.0f, sb = 0.0f;
    if constexpr (k_pipe) {
        if (sk < num_groups) load_grp(sk, av, bv, sa, sb);
    }
    pdl_wait_fenced(zero_opaque);

    if (sk < num_groups) {
        for (int grp = sk; grp < num_groups; grp += SplitK) {
            uint4 nav{}, nbv{};
            float nsa = 0.0f, nsb = 0.0f;
            if constexpr (k_pipe) {
                const int ngrp = grp + SplitK;
                if (ngrp < num_groups) load_grp(ngrp, nav, nbv, nsa, nsb);
            } else {
                load_grp(grp, av, bv, sa, sb);
            }

            const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            const std::size_t grp_col = static_cast<std::size_t>(grp) * 128u +
                                        static_cast<std::size_t>(t) * 32u;

            float gacc[MBlocks][4];
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                gacc[mb][0] = 0.0f;
                gacc[mb][1] = 0.0f;
                gacc[mb][2] = 0.0f;
                gacc[mb][3] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af0[4] = {
                    i4_byte_to_bf16x2(aw[s]), i4_byte_to_bf16x2(bw[s]),
                    i4_byte_to_bf16x2(aw[s] >> 8), i4_byte_to_bf16x2(bw[s] >> 8),
                };
                const uint32_t af1[4] = {
                    i4_byte_to_bf16x2(aw[s] >> 16), i4_byte_to_bf16x2(bw[s] >> 16),
                    i4_byte_to_bf16x2(aw[s] >> 24), i4_byte_to_bf16x2(bw[s] >> 24),
                };
#pragma unroll
                for (int mb = 0; mb < MBlocks; ++mb) {
                    const int row_x = mb * 8 + g;
                    const bool lx = row_x < m_tile;
                    const uint4 xv =
                        lx ? load_dep_u4(x + static_cast<std::size_t>(m_base + row_x) *
                                                 static_cast<std::size_t>(cols) +
                                         grp_col + s * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af0, xv.x, xv.y);
                    seppia::kernels::mma_m16n8k16_bf16(gacc[mb], af1, xv.z, xv.w);
                }
            }
#pragma unroll
            for (int mb = 0; mb < MBlocks; ++mb) {
                if (valid_a) {
                    acc[mb][0] = fmaf(gacc[mb][0], sa, acc[mb][0]);
                    acc[mb][1] = fmaf(gacc[mb][1], sa, acc[mb][1]);
                }
                if (valid_b) {
                    acc[mb][2] = fmaf(gacc[mb][2], sb, acc[mb][2]);
                    acc[mb][3] = fmaf(gacc[mb][3], sb, acc[mb][3]);
                }
            }
            if constexpr (k_pipe) {
                av = nav;
                bv = nbv;
                sa = nsa;
                sb = nsb;
            }
        }
    }
}

template <int SplitK, bool AddToOut, int MBlocks = 1>
__global__ void __launch_bounds__(SplitK * 32)
int4_g32_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                          const uint32_t* __restrict__ qwords,
                          const uint16_t* __restrict__ scales_f16, int rows, int cols,
                          __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;

    float acc[MBlocks][4];
    int4_g32_mma_accum<SplitK, MBlocks>(x, qwords, scales_f16, cols, m_base, m_tile, warp, g, t,
                                        ra, rb, valid_a, valid_b, zero_opaque, acc);
    pdl_launch_dependents();

    __shared__ float cs[SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[warp][2 * t][g] = acc[mb][0];
        cs[warp][2 * t + 1][g] = acc[mb][1];
        cs[warp][2 * t][g + 8] = acc[mb][2];
        cs[warp][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_row = r0 + ri;
            if (out_row < rows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
                __nv_bfloat16* dst =
                    out + static_cast<std::size_t>(m_base + mb * 8 + mi) *
                              static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(out_row);
                if constexpr (AddToOut) {
                    *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
                } else {
                    *dst = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int SplitK, bool AddToOut, int MBlocks = 1>
__global__ void __launch_bounds__(SplitK * 32, (SplitK == 4 && MBlocks == 1) ? 8 : 1)
int4_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                      const uint32_t* __restrict__ qwords,
                      const uint16_t* __restrict__ scales_f16, int rows, int cols,
                      __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;

    float acc[MBlocks][4];
    int4_g128_mma_accum<SplitK, MBlocks>(x, qwords, scales_f16, cols, m_base, m_tile, warp, g, t,
                                         ra, rb, valid_a, valid_b, zero_opaque, acc);
    pdl_launch_dependents();

    __shared__ float cs[SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[warp][2 * t][g] = acc[mb][0];
        cs[warp][2 * t + 1][g] = acc[mb][1];
        cs[warp][2 * t][g + 8] = acc[mb][2];
        cs[warp][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_row = r0 + ri;
            if (out_row < rows) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
                __nv_bfloat16* dst =
                    out + static_cast<std::size_t>(m_base + mb * 8 + mi) *
                              static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(out_row);
                if constexpr (AddToOut) {
                    *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
                } else {
                    *dst = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

template <int SplitK, int MBlocks, bool IsG32>
__global__ void __launch_bounds__(2 * SplitK * 32)
int4_gemv_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                             const uint32_t* __restrict__ qwords,
                             const uint16_t* __restrict__ scales_f16, int inter, int cols,
                             __nv_bfloat16* __restrict__ out, uint32_t zero_opaque) {
    const int tid = static_cast<int>(threadIdx.x);
    const int raw_warp = tid >> 5;
    const int is_up = (raw_warp >= SplitK) ? 1 : 0;
    const int sk = is_up ? (raw_warp - SplitK) : raw_warp;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int m_base = static_cast<int>(blockIdx.y) * (MBlocks * 8);
    const int m_rem = m - m_base;
    if (m_rem <= 0) return;
    const int m_tile = m_rem < (MBlocks * 8) ? m_rem : (MBlocks * 8);
    const int row_base = is_up ? (inter + r0) : r0;
    const int ra = row_base + g;
    const int rb = row_base + g + 8;
    const bool valid_a = (r0 + g) < inter;
    const bool valid_b = (r0 + g + 8) < inter;

    float acc[MBlocks][4];
    if constexpr (IsG32) {
        int4_g32_mma_accum<SplitK, MBlocks>(x, qwords, scales_f16, cols, m_base, m_tile, sk, g, t,
                                            ra, rb, valid_a, valid_b, zero_opaque, acc);
    } else {
        int4_g128_mma_accum<SplitK, MBlocks>(x, qwords, scales_f16, cols, m_base, m_tile, sk, g, t,
                                             ra, rb, valid_a, valid_b, zero_opaque, acc);
    }
    pdl_launch_dependents();

    __shared__ float cs[2][SplitK][8][16];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        if constexpr (MBlocks > 1) {
            if (mb > 0) __syncthreads();
        }
        cs[is_up][sk][2 * t][g] = acc[mb][0];
        cs[is_up][sk][2 * t + 1][g] = acc[mb][1];
        cs[is_up][sk][2 * t][g + 8] = acc[mb][2];
        cs[is_up][sk][2 * t + 1][g + 8] = acc[mb][3];
        __syncthreads();

        const int m_chunk = m_tile - mb * 8;
        const int valid_m = m_chunk > 8 ? 8 : m_chunk;
        if (valid_m > 0 && tid < valid_m * 16) {
            const int mi = tid >> 4;
            const int ri = tid & 15;
            const int out_col = r0 + ri;
            if (out_col < inter) {
                float g_sum = 0.0f;
                float u_sum = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) {
                    g_sum += cs[0][w][mi][ri];
                    u_sum += cs[1][w][mi][ri];
                }
                const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
                out[static_cast<std::size_t>(m_base + mb * 8 + mi) *
                        static_cast<std::size_t>(inter) +
                    static_cast<std::size_t>(out_col)] = __float2bfloat16_rn(y);
            }
        }
    }
}

template <bool BlockMajor = false>
__global__ void __launch_bounds__(128)
quantize_x_q8_1_dflash2_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float* __restrict__ q8_d,
                               uint32_t zero_opaque) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m * nblocks;
    if (idx >= total) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    pdl_wait_fenced(zero_opaque);
    const float xf = __bfloat162float(
        pdl_ldg_dep_bf16(x + static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
                         static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)));
    const float amax = warp_reduce_max(fabsf(xf));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    pdl_launch_dependents();
    if ((lane & 3) == 0) {
        const int32_t packed = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if constexpr (BlockMajor) {
            const std::size_t half = static_cast<std::size_t>(lane >> 4);
            const std::size_t word = static_cast<std::size_t>((lane >> 2) & 3);
            const std::size_t dst =
                ((static_cast<std::size_t>(b) * 2u + half) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)) *
                    4u +
                word;
            q8_qs[dst] = packed;
        } else {
            q8_qs[static_cast<std::size_t>(idx) * 8u + static_cast<std::size_t>(lane >> 2)] =
                packed;
        }
    }
    if (lane == 0) {
        if constexpr (BlockMajor) {
            q8_d[static_cast<std::size_t>(b) * static_cast<std::size_t>(m) +
                 static_cast<std::size_t>(mi)] = d;
        } else {
            q8_d[idx] = d;
        }
    }
}

template <int M, int Threads>
__device__ __forceinline__ void q6k_topk_write_stage(const float (&sm_vals)[M][k_max_top_k],
                                                     const int32_t (&sm_ids)[M][k_max_top_k],
                                                     int top_k, int tid,
                                                     float* __restrict__ stage_vals,
                                                     int32_t* __restrict__ stage_ids,
                                                     int chunk_offset = 0, int total_chunks = 0) {
    const int n_blocks = (total_chunks > 0) ? total_chunks : static_cast<int>(gridDim.x);
    const int blk = chunk_offset + static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += Threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

template <int M, int RedStride>
__device__ __forceinline__ void q6k_topk_ballot_insert(float (&red_row)[M][RedStride],
                                                       float (&sm_vals)[M][k_max_top_k],
                                                       int32_t (&sm_ids)[M][k_max_top_k],
                                                       float (&sm_kth_val)[M],
                                                       int32_t (&sm_kth_id)[M], float sum, int r0,
                                                       int valid_vocab, int top_k, int tid,
                                                       int lane) {
    const int pm = tid >> 4;
    const int pr = tid & 15;
    float v = -INFINITY;
    bool pass = false;
    if (pm < M && (r0 + pr) < valid_vocab) {
        v = __bfloat162float(__float2bfloat16_rn(sum));
        pass = seppia::kernels::common::topk_better(v, r0 + pr, sm_kth_val[pm], sm_kth_id[pm]);
    }
    const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, pass);
    if (warp_mask != 0u) {
        if (pm < M) red_row[pm][pr] = v;
        __syncwarp();
        if (pr == 0 && pm < M) {
            uint32_t mm = (lane == 0) ? (warp_mask & 0xFFFFu) : (warp_mask >> 16);
            while (mm != 0u) {
                const int ri = __ffs(static_cast<int>(mm)) - 1;
                mm &= (mm - 1u);
                const float cv = red_row[pm][ri];
                const int cid = r0 + ri;
                if (seppia::kernels::common::topk_better(cv, cid, sm_kth_val[pm], sm_kth_id[pm])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k, cv,
                                                              cid);
                    sm_kth_val[pm] = sm_vals[pm][top_k - 1];
                    sm_kth_id[pm] = sm_ids[pm][top_k - 1];
                }
            }
        }
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
q6k_topk_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                int32_t* __restrict__ stage_ids, uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    __shared__ float sm_vals[k_warps][M][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][M][k_max_top_k];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < k_warps * M * top_k; i += 256) {
        const int w_idx = i / (M * top_k);
        const int rem = i - w_idx * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w_idx][pm][pk] = -INFINITY;
        sm_ids[w_idx][pm][pk] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g = lane & 7;
    const int is = g >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int sc_shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float kth_val[M];
    int32_t kth_id[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        kth_val[mi] = -INFINITY;
        kth_id[mi] = 0x7FFFFFFF;
    }

    const int stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = static_cast<int>(blockIdx.x) * k_warps + warp; row < valid_vocab;
         row += stride) {
        float acc[M];
#pragma unroll
        for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;

        const int phys_row = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const std::size_t row_blk0 =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        for (int c = 0; c < nchunks; ++c) {
            const std::size_t global_blk = row_blk0 + static_cast<std::size_t>(c);
            uint32_t u0 = 0u, u1 = 0u;
            bool odd = false;
            seppia::kernels::dense::load_q6k_raw_warp<Evict>(w_data, global_blk, wpol, lane, u0,
                                                             u1, odd);
            const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
            const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
            const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
            const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
            const uint32_t vl =
                odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
            const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
            const float d = seppia::kernels::quant_f16_to_f32(
                static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
            const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
            const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
            const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
            const int32_t q_lo =
                static_cast<int32_t>(seppia::kernels::q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
            const int32_t q_hi =
                static_cast<int32_t>(seppia::kernels::q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
            const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
            const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
            const float ds_lo =
                d * static_cast<float>(static_cast<int8_t>((sc_lo_w >> sc_shift) & 0xFFu));
            const float ds_hi =
                d * static_cast<float>(static_cast<int8_t>((sc_hi_w >> sc_shift) & 0xFFu));
            const int blk_base = c << 3;
#pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_lo);
                const std::size_t b_hi =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_hi);
                const int32_t dp_lo = __dp4a(q_lo, pdl_ldg_dep_i32(q8_qs + b_lo * 8u + g), 0);
                const int32_t dp_hi = __dp4a(q_hi, pdl_ldg_dep_i32(q8_qs + b_hi * 8u + g), 0);
                acc[mi] =
                    fmaf(ds_lo * pdl_ldg_dep_f32(q8_d + b_lo), static_cast<float>(dp_lo), acc[mi]);
                acc[mi] =
                    fmaf(ds_hi * pdl_ldg_dep_f32(q8_d + b_hi), static_cast<float>(dp_hi), acc[mi]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const float v = __bfloat162float(__float2bfloat16_rn(warp_reduce_sum(acc[mi])));
            if (lane == 0 && seppia::kernels::common::topk_better(v, row, kth_val[mi], kth_id[mi])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi], sm_ids[warp][mi],
                                                          top_k, v, row);
                kth_val[mi] = sm_vals[warp][mi][top_k - 1];
                kth_id[mi] = sm_ids[warp][mi][top_k - 1];
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        for (int w_idx = 1; w_idx < k_warps; ++w_idx) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w_idx][tid][pk];
                const int32_t id = sm_ids[w_idx][tid][pk];
                if (seppia::kernels::common::topk_better(v, id, sm_vals[0][tid][top_k - 1],
                                                         sm_ids[0][tid][top_k - 1])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid],
                                                              top_k, v, id);
                }
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    q6k_topk_write_stage<M, 256>(sm_vals[0], sm_ids[0], top_k, tid, stage_vals, stage_ids);
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, M == 7 ? 7 : 8)
q6k_topk_mma_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                    int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                    const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                    int32_t* __restrict__ stage_ids, uint32_t zero_opaque) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;
    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            float ds[k_tile_rows][17];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_max_top_k];
    __shared__ int32_t sm_ids[M][k_max_top_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab; r0 += stride) {
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] = (row < valid_vocab)
                               ? ((row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row)
                               : 0;
        }

        uint32_t u0_r[4];
        uint32_t u1_r[4];
        bool odd_r[4];
        if (nchunks > 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t global_blk =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks);
                seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                    w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < nchunks; ++c) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                seppia::kernels::dense::unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane,
                                                           sm.q.w[r_local], sm.q.ds[r_local]);
            }
            __syncthreads();
            if (c + 1 < nchunks) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const std::size_t global_blk =
                        static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                        static_cast<std::size_t>(c + 1);
                    seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                        w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
                }
            }

            const int blk_base = c << 3;
#pragma unroll
            for (int ws = 0; ws < 2; ++ws) {
                const int sb = warp * 2 + ws;
                const float xd0 =
                    (2 * t < M) ? pdl_ldg_dep_f32(q8_d + (2 * t) * nblocks + blk_base + sb) : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? pdl_ldg_dep_f32(q8_d + (2 * t + 1) * nblocks + blk_base + sb)
                                    : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t qa = sm.q.w[rg][sb * 8 + p * 4 + t];
                    const uint32_t qb = sm.q.w[rg + 8][sb * 8 + p * 4 + t];
                    const uint32_t bx =
                        (rg < M)
                            ? static_cast<uint32_t>(pdl_ldg_dep_i32(
                                  q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                            : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    const uint32_t a_op[4] = {qa, qb, 0u, 0u};
                    seppia::kernels::mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds[rg][2 * sb + p];
                    const float ds_b = sm.q.ds[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
            __syncthreads();
        }

        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm.red[warp][m0][rg] = acc[0];
            sm.red[warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm.red[warp][m1][rg] = acc[1];
            sm.red[warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();

        const int pm = tid >> 4;
        const int pr = tid & 15;
        const float sum = (pm < M && (r0 + pr) < valid_vocab)
                              ? (sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                                 sm.red[3][pm][pr])
                              : 0.0f;
        q6k_topk_ballot_insert<M>(sm.red[0], sm_vals, sm_ids, sm_kth_val, sm_kth_id, sum, r0,
                                  valid_vocab, top_k, tid, lane);
        __syncthreads();
    }

    pdl_launch_dependents();
    q6k_topk_write_stage<M, 128>(sm_vals, sm_ids, top_k, tid, stage_vals, stage_ids);
}

template <int M, int ChunksPerStep, bool Gather, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)
q6k_topk_mma_cpasync_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                            int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                            const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                            int32_t* __restrict__ stage_ids, uint32_t zero_opaque,
                            int start_row = 0, int chunk_offset = 0, int total_chunks = 0) {
    static_assert(ChunksPerStep == 1 || ChunksPerStep == 2);
    constexpr int k_warps = ChunksPerStep * 4;
    constexpr int k_threads = k_warps * 32;
    constexpr int k_tile_rows = 16;
    constexpr int k_step_bytes =
        ChunksPerStep * static_cast<int>(sizeof(seppia::kernels::BlockQ6_K));
    constexpr int k_u4_row = (k_step_bytes + 14 + 15) / 16;
    // Stride 15 (60 u32 = 28 mod 32) or 29 (116 u32 = 20 mod 32) avoids bank conflicts across rg=0..7.
    constexpr int k_stride = k_u4_row + 1;

    union TileSmem {
        struct {
            uint4 raw[2][k_tile_rows][k_stride];
            uint8_t off[2][k_tile_rows];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_max_top_k];
    __shared__ int32_t sm_ids[M][k_max_top_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int cip = (ChunksPerStep == 2) ? (warp >> 2) : 0;
    const int lw = warp & 3;
    const int half = lw >> 1;
    const int q = lw & 1;

    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int nsteps = nchunks / ChunksPerStep;
    const std::size_t row_bytes =
        static_cast<std::size_t>(nchunks) * sizeof(seppia::kernels::BlockQ6_K);
    const std::uintptr_t w_base = reinterpret_cast<std::uintptr_t>(w_data);
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int r_a = tid / k_u4_row;
    const int o_a = tid - r_a * k_u4_row;
    const int idx_b = tid + k_threads;
    const bool has_b = idx_b < k_tile_rows * k_u4_row;
    const int r_b = has_b ? (idx_b / k_u4_row) : 0;
    const int o_b = has_b ? (idx_b - r_b * k_u4_row) : 0;

    auto load_xd = [&](int mi, int blk) { return __ldg(q8_d + mi * nblocks + blk); };

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = start_row + static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab;
         r0 += stride) {
        const int row_a = r0 + r_a;
        const int phys_a =
            (row_a < valid_vocab)
                ? (Gather ? seppia::kernels::ld_ro_weight_i32(row_map + row_a) : row_a)
                : 0;
        const int row_b = r0 + r_b;
        const int phys_b =
            (has_b && row_b < valid_vocab)
                ? (Gather ? seppia::kernels::ld_ro_weight_i32(row_map + row_b) : row_b)
                : 0;
        const std::uintptr_t base_a = w_base + static_cast<std::size_t>(phys_a) * row_bytes;
        const std::uintptr_t base_b = w_base + static_cast<std::size_t>(phys_b) * row_bytes;

        auto issue_stage = [&](int step, int st) {
            const std::size_t step_off = static_cast<std::size_t>(step) * k_step_bytes;
            seppia::kernels::l2::cp_async16_slice<Evict>(
                &sm.q.raw[st][r_a][o_a], &sm.q.off[st][r_a], base_a + step_off, k_step_bytes, o_a,
                wpol);
            if (has_b) {
                seppia::kernels::l2::cp_async16_slice<Evict>(
                    &sm.q.raw[st][r_b][o_b], &sm.q.off[st][r_b], base_b + step_off, k_step_bytes,
                    o_b, wpol);
            }
            seppia::kernels::cp_async_commit();
        };

        if (nsteps > 0) issue_stage(0, 0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int step = 0; step < nsteps; ++step) {
            const int st = step & 1;
            if (step + 1 < nsteps) {
                issue_stage(step + 1, st ^ 1);
                seppia::kernels::cp_async_wait<1>();
            } else {
                seppia::kernels::cp_async_wait<0>();
            }
            __syncthreads();

            const uint8_t* pa = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg]) +
                                sm.q.off[st][rg] + cip * sizeof(seppia::kernels::BlockQ6_K);
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(sm.q.raw[st][rg + 8]) +
                                sm.q.off[st][rg + 8] + cip * sizeof(seppia::kernels::BlockQ6_K);
            const int blk_base = (step * ChunksPerStep + cip) << 3;
            seppia::kernels::dense::mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base,
                                                          q8_qs, load_xd, acc);
            if (step + 2 < nsteps) __syncthreads();
        }

        const float sum = seppia::kernels::dense::mma_cpasync_reduce_row<M, k_warps>(
            sm.red, acc, tid, warp, rg, t, r0, valid_vocab);
        q6k_topk_ballot_insert<M>(sm.red[0], sm_vals, sm_ids, sm_kth_val, sm_kth_id, sum, r0,
                                  valid_vocab, top_k, tid, lane);
        __syncthreads();
    }

    pdl_launch_dependents();
    q6k_topk_write_stage<M, k_threads>(sm_vals, sm_ids, top_k, tid, stage_vals, stage_ids,
                                       chunk_offset, total_chunks);
}

struct alignas(16) Q4BlockTile {
    uint2 q[32];
    uint32_t d[8];
};
static_assert(sizeof(Q4BlockTile) == k_q4_tile_bytes);

struct alignas(16) Q4BlockTile2K {
    uint4 q[32];
    uint2 d[8];
};
static_assert(sizeof(Q4BlockTile2K) == 2u * k_q4_tile_bytes);

__device__ __forceinline__ void store_q4_block_paired(Q4BlockTile* __restrict__ dst_tiles,
                                                      int tile_idx, int n_blks, int blk, int lane,
                                                      int gid, int gth, uint32_t q0, uint32_t q1,
                                                      float d0, float d1) {
    auto* row_bytes =
        reinterpret_cast<uint8_t*>(dst_tiles + static_cast<std::size_t>(tile_idx) *
                                                   static_cast<std::size_t>(n_blks));
    const int paired_blks = n_blks & ~1;
    const __half2 dh = __floats2half2_rn(d0, d1);
    const uint32_t dh_bits = *reinterpret_cast<const uint32_t*>(&dh);
    if (blk < paired_blks) {
        auto* dst2 = reinterpret_cast<Q4BlockTile2K*>(row_bytes) + (blk >> 1);
        const int half = blk & 1;
        reinterpret_cast<uint2*>(&dst2->q[lane])[half] = make_uint2(q0, q1);
        if (gth == 0) reinterpret_cast<uint32_t*>(&dst2->d[gid])[half] = dh_bits;
    } else {
        auto* dst1 = reinterpret_cast<Q4BlockTile*>(
            row_bytes + static_cast<std::size_t>(paired_blks) * k_q4_tile_bytes);
        dst1->q[lane] = make_uint2(q0, q1);
        if (gth == 0) dst1->d[gid] = dh_bits;
    }
}

__device__ __forceinline__ uint2 load_dep_u2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
#else
    return *static_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ float dot_wf4_bf16x4(const float (&wf)[4], uint2 xv, float acc) {
    acc = fmaf(wf[0], seppia::kernels::bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], seppia::kernels::bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], seppia::kernels::bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], seppia::kernels::bf16_hi_to_f32(xv.y), acc);
    return acc;
}

__device__ __forceinline__ void quant_q4_lane_pair(const float (&v_lo)[4], const float (&v_hi)[4],
                                                   uint32_t& q_pack, float& d_out) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 7.0f);
    const float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
    d_out = d;
    uint32_t pack = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ql =
            static_cast<uint32_t>(max(1, min(15, __float2int_rn(v_lo[j] * inv_d) + 8)));
        const uint32_t qh =
            static_cast<uint32_t>(max(1, min(15, __float2int_rn(v_hi[j] * inv_d) + 8)));
        pack |= ((ql | (qh << 4)) << (j * 8));
    }
    q_pack = pack;
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void decode_s8tc_word4(uint32_t word, float dw, float dm, bool hi_half,
                                                  float (&out)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Fmt == weights::DenseFormat::q6_k || Fmt == weights::DenseFormat::q3_k) {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = (hi_half ? dm : dw) * static_cast<float>(b);
        } else if constexpr (Fmt == weights::DenseFormat::q4_k ||
                             Fmt == weights::DenseFormat::q5_k) {
            const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
            out[j] = fmaf(dw, static_cast<float>(b), -dm);
        } else {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = dw * static_cast<float>(b);
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_row_major_to_q4_tiles_kernel(weights::Dense w, int max_rows,
                                    Q4BlockTile* __restrict__ dst_tiles) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int col_lo = blk * 32 + ((gth >> 1) * 8);
    const int col_hi = col_lo + 16;
    const bool hi4 = (gth & 1) != 0;

    auto decode_row = [&](int r, uint32_t& q_pack, float& d_out) {
        float v_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r < max_rows) {
            const float rs = Tile::load_row_scale(w, r);
            float buf8[8];
            const typename Tile::BlockState st_lo =
                Tile::load_block(w, r, col_lo / Tile::k_block_k);
            Tile::decode8_f32(st_lo, col_lo % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_lo[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
            const typename Tile::BlockState st_hi =
                Tile::load_block(w, r, col_hi / Tile::k_block_k);
            Tile::decode8_f32(st_hi, col_hi % Tile::k_block_k, buf8);
#pragma unroll
            for (int j = 0; j < 4; ++j) v_hi[j] = (hi4 ? buf8[4 + j] : buf8[j]) * rs;
        }
        quant_q4_lane_pair(v_lo, v_hi, q_pack, d_out);
    };

    const int r0 = tile_idx * 16 + gid;
    uint32_t q0 = 0u, q1 = 0u;
    float d0 = 0.0f, d1 = 0.0f;
    decode_row(r0, q0, d0);
    decode_row(r0 + 8, q1, d1);
    store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128)
repack_s8tc_to_q4_tiles_kernel(const uint8_t* __restrict__ src_tiles, int max_rows, int cols,
                               Q4BlockTile* __restrict__ dst_tiles) {
    constexpr std::size_t k_tb = seppia::kernels::dense::detail::s8tc_tile_bytes_ct<Fmt>();
    const int n_blks = cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const int wid = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (wid >= n_tiles * n_blks) return;
    const int tile_idx = wid / n_blks;
    const int blk = wid - tile_idx * n_blks;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* tile_ptr =
        src_tiles + (static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) +
                     static_cast<std::size_t>(blk)) *
                        k_tb;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    seppia::kernels::dense::detail::unpack_s8tc_tile<Fmt, seppia::kernels::l2::Evict::none>(
        tile_ptr, lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    const int r0 = tile_idx * 16 + gid;
    float v0_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v0_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v1_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r0 < max_rows) {
        decode_s8tc_word4<Fmt>(a0, dw0, dm0, false, v0_lo);
        decode_s8tc_word4<Fmt>(a2, dw0, dm0, true, v0_hi);
    }
    if (r0 + 8 < max_rows) {
        decode_s8tc_word4<Fmt>(a1, dw1, dm1, false, v1_lo);
        decode_s8tc_word4<Fmt>(a3, dw1, dm1, true, v1_hi);
    }
    uint32_t q0 = 0u, q1 = 0u;
    float d0 = 0.0f, d1 = 0.0f;
    quant_q4_lane_pair(v0_lo, v0_hi, q0, d0);
    quant_q4_lane_pair(v1_lo, v1_hi, q1, d1);
    store_q4_block_paired(dst_tiles, tile_idx, n_blks, blk, lane, gid, gth, q0, q1, d0, d1);
}

__device__ __forceinline__ void q4_hot_tail_epilogue(
    bool fast_1row, int tid, int warp, int lane, int m, int top_k, int chunk, int total_chunks,
    float (&sm_vals)[4][8][k_q4_max_top_k], int32_t (&sm_ids)[4][8][k_q4_max_top_k],
    float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    if (fast_1row) {
        if (tid < m * k_q4_max_top_k) {
            const int pm = tid >> 4;
            const int pk = tid & 15;
            if (pk >= 4 && pk < top_k) {
                const std::size_t off =
                    (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                     static_cast<std::size_t>(chunk)) *
                        static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(pk);
                stage_vals[off] = -INFINITY;
                stage_ids[off] = 0x7FFFFFFF;
            }
        }
        return;
    }
    (void)warp;
    (void)lane;
    __syncthreads();
    if (tid < m) {
        for (int w = 1; w < 4; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][tid][k];
                if (id == 0x7FFFFFFF) break;
                const float val = sm_vals[w][tid][k];
                if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][tid][top_k - 1],
                                                          sm_ids[0][tid][top_k - 1])) {
                    break;
                }
                seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid], top_k,
                                                          val, id);
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();
    if (tid < m * k_q4_max_top_k) {
        const int pm = tid >> 4;
        const int pk = tid & 15;
        if (pk < top_k) {
            const std::size_t off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                 static_cast<std::size_t>(chunk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = sm_vals[0][pm][pk];
            stage_ids[off] = sm_ids[0][pm][pk];
        }
    }
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128, 4)
q4_hot_tail_row_major_kernel(weights::Dense w, const __nv_bfloat16* __restrict__ x, int m,
                             int total_vocab, int top_k, float* __restrict__ stage_vals,
                             int32_t* __restrict__ stage_ids, int start_row, int chunk_offset,
                             int total_chunks, uint32_t zero_opaque) {
    using Tile = seppia::kernels::dense::WeightTile<Fmt>;
    __shared__ float sm_vals[4][8][k_q4_max_top_k];
    __shared__ int32_t sm_ids[4][8][k_q4_max_top_k];

    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_chunk = min(8, m - m_off);
    if (m_chunk <= 0) return;
    x += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(w.cols);
    stage_vals += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                  static_cast<std::size_t>(top_k);
    stage_ids += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                 static_cast<std::size_t>(top_k);
    m = m_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    const int hot_count = total_vocab - start_row;
    const bool fast_1row = (hot_count <= static_cast<int>(gridDim.x) * 4) && (top_k >= 4);

    if (!fast_1row) {
        for (int pm = 0; pm < m; ++pm) {
            if (lane < top_k) {
                sm_vals[warp][pm][lane] = -INFINITY;
                sm_ids[warp][pm][lane] = 0x7FFFFFFF;
            }
        }
        __syncwarp();
    }

    pdl_wait_fenced(zero_opaque);

    const int h_u4 = w.cols >> 3;
    const auto* x4_base = reinterpret_cast<const uint4*>(x);
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const int first_row = start_row + static_cast<int>(blockIdx.x) * 4 + warp;

    if (fast_1row) {
        if (first_row < total_vocab) {
            const int phys = (w.row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(w.row_map + first_row) : first_row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, load_dep_u4(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8),
                            acc[mi]);
                    }
                }
            }
            pdl_launch_dependents();
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]) * rs;
                    if (lane == 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = s;
                        stage_ids[off] = first_row;
                    }
                }
            }
        } else {
            pdl_launch_dependents();
            if (lane == 0) {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = -INFINITY;
                        stage_ids[off] = 0x7FFFFFFF;
                    }
                }
            }
        }
    } else {
        for (int row = first_row; row < total_vocab; row += row_stride) {
            const int phys = (w.row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(w.row_map + row) : row;
            const float rs = Tile::load_row_scale(w, phys);
            float acc[8] = {};
            for (int q8 = lane; q8 < h_u4; q8 += 32) {
                const int col = q8 << 3;
                const typename Tile::BlockState st =
                    Tile::load_block(w, phys, col / Tile::k_block_k);
                float wf[8];
                Tile::decode8_f32(st, col % Tile::k_block_k, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        acc[mi] = dot_wf8_bf16x8(
                            wf, load_dep_u4(x4_base + static_cast<std::size_t>(mi) * h_u4 + q8),
                            acc[mi]);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]) * rs;
                    if (lane == 0 && seppia::kernels::common::topk_better(
                                         s, row, sm_vals[warp][mi][top_k - 1],
                                         sm_ids[warp][mi][top_k - 1])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi],
                                                                  sm_ids[warp][mi], top_k, s, row);
                    }
                }
            }
        }
    }

    q4_hot_tail_epilogue(fast_1row, tid, warp, lane, m, top_k, chunk, total_chunks, sm_vals, sm_ids,
                         stage_vals, stage_ids);
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(128, 4)
q4_hot_tail_s8tc_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ row_map,
                        int cols, const __nv_bfloat16* __restrict__ x, int m, int total_vocab,
                        int top_k, float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids,
                        int start_row, int chunk_offset, int total_chunks, uint32_t zero_opaque) {
    constexpr std::size_t k_tb = seppia::kernels::dense::detail::s8tc_tile_bytes_ct<Fmt>();
    __shared__ float sm_vals[4][8][k_q4_max_top_k];
    __shared__ int32_t sm_ids[4][8][k_q4_max_top_k];

    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int m_chunk = min(8, m - m_off);
    if (m_chunk <= 0) return;
    x += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(cols);
    stage_vals += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                  static_cast<std::size_t>(top_k);
    stage_ids += static_cast<std::size_t>(m_off) * static_cast<std::size_t>(total_chunks) *
                 static_cast<std::size_t>(top_k);
    m = m_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int gth = lane & 3;
    const int nblocks = cols >> 5;
    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    const int hot_count = total_vocab - start_row;
    const bool fast_1row = (hot_count <= static_cast<int>(gridDim.x) * 4) && (top_k >= 4);

    if (!fast_1row) {
        for (int pm = 0; pm < m; ++pm) {
            if (lane < top_k) {
                sm_vals[warp][pm][lane] = -INFINITY;
                sm_ids[warp][pm][lane] = 0x7FFFFFFF;
            }
        }
        __syncwarp();
    }

    pdl_wait_fenced(zero_opaque);

    auto score_row = [&](int row, float (&acc)[8]) {
        const int phys = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const int tile_idx = phys >> 4;
        const int r_in_tile = phys & 15;
        const int gid = r_in_tile & 7;
        const int is_hi_row = r_in_tile >> 3;
        const int t_lane = gid * 4 + gth;
        for (int b0 = 0; b0 < nblocks; b0 += 8) {
            const int blk = b0 + g;
            if (blk < nblocks) {
                const uint8_t* tile_ptr =
                    w_tiles +
                    (static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(nblocks) +
                     static_cast<std::size_t>(blk)) *
                        k_tb;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
                seppia::kernels::dense::detail::unpack_s8tc_tile<Fmt,
                                                                 seppia::kernels::l2::Evict::none>(
                    tile_ptr, t_lane, gid, 0ULL, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
                const uint32_t u_lo = is_hi_row ? a1 : a0;
                const uint32_t u_hi = is_hi_row ? a3 : a2;
                const float dw = is_hi_row ? dw1 : dw0;
                const float dm = is_hi_row ? dm1 : dm0;
                float v_lo[4], v_hi[4];
                decode_s8tc_word4<Fmt>(u_lo, dw, dm, false, v_lo);
                decode_s8tc_word4<Fmt>(u_hi, dw, dm, true, v_hi);
                const int col_lo = blk * 32 + gth * 4;
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const __nv_bfloat16* xm =
                            x + static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
                            col_lo;
                        acc[mi] = dot_wf4_bf16x4(v_lo, load_dep_u2(xm), acc[mi]);
                        acc[mi] = dot_wf4_bf16x4(v_hi, load_dep_u2(xm + 16), acc[mi]);
                    }
                }
            }
        }
    };

    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const int first_row = start_row + static_cast<int>(blockIdx.x) * 4 + warp;

    if (fast_1row) {
        if (first_row < total_vocab) {
            float acc[8] = {};
            score_row(first_row, acc);
            pdl_launch_dependents();
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]);
                    if (lane == 0) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = s;
                        stage_ids[off] = first_row;
                    }
                }
            }
        } else {
            pdl_launch_dependents();
            if (lane == 0) {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const std::size_t off =
                            (static_cast<std::size_t>(mi) * static_cast<std::size_t>(total_chunks) +
                             static_cast<std::size_t>(chunk)) *
                                static_cast<std::size_t>(top_k) +
                            static_cast<std::size_t>(warp);
                        stage_vals[off] = -INFINITY;
                        stage_ids[off] = 0x7FFFFFFF;
                    }
                }
            }
        }
    } else {
        for (int row = first_row; row < total_vocab; row += row_stride) {
            float acc[8] = {};
            score_row(row, acc);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < m) {
                    const float s = warp_reduce_sum(acc[mi]);
                    if (lane == 0 && seppia::kernels::common::topk_better(
                                         s, row, sm_vals[warp][mi][top_k - 1],
                                         sm_ids[warp][mi][top_k - 1])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi],
                                                                  sm_ids[warp][mi], top_k, s, row);
                    }
                }
            }
        }
    }

    q4_hot_tail_epilogue(fast_1row, tid, warp, lane, m, top_k, chunk, total_chunks, sm_vals, sm_ids,
                         stage_vals, stage_ids);
}

template <int M>
__global__ void __launch_bounds__(256, 3)
s8tc_q6k_hot_tail_topk_kernel(const seppia::kernels::dense::detail::S8tcTileQ6_K* __restrict__ w_tiles,
                              const int32_t* __restrict__ row_map, int cols, int total_vocab,
                              int top_k, const int32_t* __restrict__ q8_qs,
                              const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                              int32_t* __restrict__ stage_ids, int start_row, int chunk_offset,
                              int total_chunks, uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    constexpr int k_threads = k_warps * 32;
    __shared__ int32_t sm_qs[64][M][9];
    __shared__ float sm_d[64][M];
    __shared__ float sm_vals[k_warps][M][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][M][k_max_top_k];
    __shared__ float sm_kth_v[k_warps][M];
    __shared__ int32_t sm_kth_i[k_warps][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int gth = lane & 3;
    const int nblocks = cols >> 5;
    const bool use_smem_x = (nblocks <= 64);

    for (int i = tid; i < k_warps * M * top_k; i += k_threads) {
        const int w = i / (M * top_k);
        const int rem = i - w * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w][pm][pk] = -INFINITY;
        sm_ids[w][pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < k_warps * M; i += k_threads) {
        const int w = i / M;
        const int pm = i - w * M;
        sm_kth_v[w][pm] = -INFINITY;
        sm_kth_i[w][pm] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    if (use_smem_x) {
        for (int i = tid; i < M * nblocks * 8; i += k_threads) {
            const int m = i / (nblocks * 8);
            const int rem = i - m * (nblocks * 8);
            sm_qs[rem >> 3][m][rem & 7] = pdl_ldg_dep_i32(q8_qs + i);
        }
        for (int i = tid; i < M * nblocks; i += k_threads) {
            const int m = i / nblocks;
            const int b = i - m * nblocks;
            sm_d[b][m] = pdl_ldg_dep_f32(q8_d + i);
        }
    }
    __syncthreads();

    const int row_stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = start_row + static_cast<int>(blockIdx.x) * k_warps + warp; row < total_vocab;
         row += row_stride) {
        const int phys = (row_map != nullptr) ? seppia::kernels::ld_ro_weight_i32(row_map + row) : row;
        const int tile_idx = phys >> 4;
        const int r_in_tile = phys & 15;
        const int gid = r_in_tile & 7;
        const int is_hi_row = r_in_tile >> 3;
        const int t_lane = gid * 4 + gth;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int b0 = 0; b0 < nblocks; b0 += 8) {
            const int blk = b0 + g;
            if (blk < nblocks) {
                const auto* st = w_tiles + static_cast<std::size_t>(tile_idx) * nblocks + blk;
                const uint32_t ql = is_hi_row ? seppia::kernels::ld_ro_weight_u32(&st->ql[t_lane].y)
                                              : seppia::kernels::ld_ro_weight_u32(&st->ql[t_lane].x);
                const uint32_t qh =
                    seppia::kernels::ld_ro_weight_u32(&st->qh[t_lane]) >> (is_hi_row ? 4 : 0);
                const uint32_t sc_bits = seppia::kernels::ld_ro_weight_u32(
                    reinterpret_cast<const uint32_t*>(&st->sc[r_in_tile]));
                const float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&sc_bits));
                const int32_t w_lo = __vsub4(
                    static_cast<int>((ql & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
                const int32_t w_hi = __vsub4(
                    static_cast<int>(((ql >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)),
                    0x20202020);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int32_t x_lo, x_hi;
                    float xd;
                    if (use_smem_x) {
                        x_lo = sm_qs[blk][m][gth];
                        x_hi = sm_qs[blk][m][gth + 4];
                        xd = sm_d[blk][m];
                    } else {
                        const std::size_t qb = (static_cast<std::size_t>(m) * nblocks + blk) * 8u;
                        x_lo = pdl_ldg_dep_i32(q8_qs + qb + gth);
                        x_hi = pdl_ldg_dep_i32(q8_qs + qb + gth + 4);
                        xd = pdl_ldg_dep_f32(q8_d + static_cast<std::size_t>(m) * nblocks + blk);
                    }
                    const int32_t d_lo = __dp4a(w_lo, x_lo, 0);
                    const int32_t d_hi = __dp4a(w_hi, x_hi, 0);
                    acc[m] = fmaf(
                        xd, fmaf(sc.x, static_cast<float>(d_lo), sc.y * static_cast<float>(d_hi)),
                        acc[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0 &&
                seppia::kernels::common::topk_better(s, row, sm_kth_v[warp][m], sm_kth_i[warp][m])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][m], sm_ids[warp][m], top_k,
                                                          s, row);
                sm_kth_v[warp][m] = sm_vals[warp][m][top_k - 1];
                sm_kth_i[warp][m] = sm_ids[warp][m][top_k - 1];
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        for (int w = 1; w < k_warps; ++w) {
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][tid][k];
                if (id == 0x7FFFFFFF) break;
                const float val = sm_vals[w][tid][k];
                if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][tid][top_k - 1],
                                                          sm_ids[0][tid][top_k - 1])) {
                    break;
                }
                seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid], top_k,
                                                          val, id);
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const int chunk = chunk_offset + static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
}

__device__ __forceinline__ uint4 load_q4_tile2k_q(const uint4* ptr, uint64_t wpol) {
    uint4 q;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (seppia::kernels::l2::k_hinted<seppia::kernels::l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                     : "l"(ptr), "l"(wpol));
    } else {
        q = seppia::kernels::ld_ro_weight_u128(ptr);
    }
#else
    (void)wpol;
    q = seppia::kernels::ld_ro_weight_u128(ptr);
#endif
    return q;
}

__device__ __forceinline__ uint2 load_q4_tile1k_q(const uint2* ptr, uint64_t wpol) {
    uint2 q;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (seppia::kernels::l2::k_hinted<seppia::kernels::l2::Evict::first>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(q.x), "=r"(q.y)
                     : "l"(ptr), "l"(wpol));
    } else {
        q = seppia::kernels::ld_ro_weight_u32x2(ptr);
    }
#else
    (void)wpol;
    q = seppia::kernels::ld_ro_weight_u32x2(ptr);
#endif
    return q;
}

template <int MB>
__device__ __forceinline__ void q4_mma_block_step(uint32_t qx, uint32_t qy, uint32_t d_bits,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float* __restrict__ q8_d, int blk, int m,
                                                  int rg, int t, int col0, int col1,
                                                  float (&acc)[MB][4]) {
    const uint32_t a[4] = {
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 0) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qx >> 4) & 0x0F0F0F0Fu), 0x08080808)),
        static_cast<uint32_t>(__vsub4(static_cast<int>((qy >> 4) & 0x0F0F0F0Fu), 0x08080808)),
    };
    const float2 dw = __half22float2(*reinterpret_cast<const __half2*>(&d_bits));
    const std::size_t m_sz = static_cast<std::size_t>(m);
    const std::size_t q_base0 = static_cast<std::size_t>(blk) * 8u * m_sz;
    const std::size_t q_base1 = q_base0 + 4u * m_sz;
    const std::size_t d_base = static_cast<std::size_t>(blk) * m_sz;
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        const int row_x = mb * 8 + rg;
        uint32_t b0 = 0u, b1 = 0u;
        if (row_x < m) {
            const std::size_t lane_off =
                static_cast<std::size_t>(row_x) * 4u + static_cast<std::size_t>(t);
            b0 = static_cast<uint32_t>(pdl_ldg_dep_i32(q8_qs + q_base0 + lane_off));
            b1 = static_cast<uint32_t>(pdl_ldg_dep_i32(q8_qs + q_base1 + lane_off));
        }
        int32_t d_int[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int, a, b0, b1);

        const int c0 = mb * 8 + col0;
        const int c1 = mb * 8 + col1;
        const float xd0 = (c0 < m) ? pdl_ldg_dep_f32(q8_d + d_base + c0) : 0.0f;
        const float xd1 = (c1 < m) ? pdl_ldg_dep_f32(q8_d + d_base + c1) : 0.0f;
        acc[mb][0] = fmaf(dw.x * xd0, static_cast<float>(d_int[0]), acc[mb][0]);
        acc[mb][1] = fmaf(dw.x * xd1, static_cast<float>(d_int[1]), acc[mb][1]);
        acc[mb][2] = fmaf(dw.y * xd0, static_cast<float>(d_int[2]), acc[mb][2]);
        acc[mb][3] = fmaf(dw.y * xd1, static_cast<float>(d_int[3]), acc[mb][3]);
    }
}

template <int MB>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(256, MB >= 4 ? 1 : 2)
#else
__global__ void __launch_bounds__(256, 2)
#endif
q4_topk_mma_ksplit_kernel(const Q4BlockTile* __restrict__ q4_tiles, int cols, int prefix_vocab,
                          int m, int top_k, const int32_t* __restrict__ q8_qs,
                          const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids, int q4_blocks, int total_chunks,
                          uint32_t zero_opaque) {
    constexpr int k_groups = 2;
    constexpr int k_warps_per_grp = 4;
    constexpr int k_threads = k_groups * k_warps_per_grp * 32;
    constexpr int k_m_cap = MB * 8;
    __shared__ float sm_red[2][k_groups][k_warps_per_grp][8][17];
    __shared__ float sm_vals[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ int32_t sm_ids[k_groups][k_m_cap][k_q4_max_top_k];
    __shared__ float sm_kth_v[k_groups][k_m_cap];
    __shared__ int32_t sm_kth_i[k_groups][k_m_cap];

    const int tid = static_cast<int>(threadIdx.x);
    const int nblocks = cols >> 5;
    const int n_pairs = nblocks >> 1;
    for (int i = tid; i < k_groups * m * top_k; i += k_threads) {
        const int g_idx = i / (m * top_k);
        const int rem = i - g_idx * (m * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[g_idx][pm][pk] = -INFINITY;
        sm_ids[g_idx][pm][pk] = 0x7FFFFFFF;
    }
    for (int i = tid; i < k_groups * m; i += k_threads) {
        const int g_idx = i / m;
        const int pm = i - g_idx * m;
        sm_kth_v[g_idx][pm] = -INFINITY;
        sm_kth_i[g_idx][pm] = 0x7FFFFFFF;
    }
    pdl_wait_fenced(zero_opaque);
    __syncthreads();

    const int grp = tid >> 7;
    const int ltid = tid & 127;
    const int warp = ltid >> 5;
    const int lane = ltid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int col0 = 2 * t;
    const int col1 = col0 + 1;
    const int p0 = (warp * n_pairs) >> 2;
    const int p1 = ((warp + 1) * n_pairs) >> 2;
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int tile_stride = static_cast<int>(gridDim.x) * k_groups;
    const int n_tile_iters = (n_tiles + tile_stride - 1) / tile_stride;
    for (int it = 0; it < n_tile_iters; ++it) {
        const int tile_idx = it * tile_stride + static_cast<int>(blockIdx.x) * k_groups + grp;
        const bool tile_valid = (tile_idx < n_tiles);
        float acc[MB][4];
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            acc[mb][0] = 0.0f;
            acc[mb][1] = 0.0f;
            acc[mb][2] = 0.0f;
            acc[mb][3] = 0.0f;
        }

        if (tile_valid) {
            const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
            const uint8_t* row_base = reinterpret_cast<const uint8_t*>(q4_tiles) +
                                      static_cast<std::size_t>(tile_idx) *
                                          static_cast<std::size_t>(nblocks) * k_q4_tile_bytes;
            const auto* pairs = reinterpret_cast<const Q4BlockTile2K*>(row_base);
#pragma unroll 1
            for (int p = p0; p < p1; ++p) {
                const uint4 q_cur = load_q4_tile2k_q(&pairs[p].q[lane], wpol);
                const uint2 d_cur = seppia::kernels::ld_ro_weight_u32x2(&pairs[p].d[rg]);
                q4_mma_block_step<MB>(q_cur.x, q_cur.y, d_cur.x, q8_qs, q8_d, p * 2, m, rg, t,
                                      col0, col1, acc);
                q4_mma_block_step<MB>(q_cur.z, q_cur.w, d_cur.y, q8_qs, q8_d, p * 2 + 1, m, rg, t,
                                      col0, col1, acc);
            }
            if ((nblocks & 1) != 0 && warp == 0) {
                const auto* tail = reinterpret_cast<const Q4BlockTile*>(
                    row_base + static_cast<std::size_t>(n_pairs * 2) * k_q4_tile_bytes);
                const uint2 q_tail = load_q4_tile1k_q(&tail->q[lane], wpol);
                const uint32_t d_tail = seppia::kernels::ld_ro_weight_u32(&tail->d[rg]);
                q4_mma_block_step<MB>(q_tail.x, q_tail.y, d_tail, q8_qs, q8_d, nblocks - 1, m, rg,
                                      t, col0, col1, acc);
            }
        }

        const int mi = ltid >> 4;
        const int ri = ltid & 15;
        const int half_w = mi & 1;
        const int r0 = tile_idx * 16;
        const int row_id = r0 + ri;
#pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int st = (it * MB + mb) & 1;
            const int c0 = mb * 8 + col0;
            const int c1 = mb * 8 + col1;
            if (c0 < m) {
                sm_red[st][grp][warp][col0][rg] = acc[mb][0];
                sm_red[st][grp][warp][col0][rg + 8] = acc[mb][2];
            }
            if (c1 < m) {
                sm_red[st][grp][warp][col1][rg] = acc[mb][1];
                sm_red[st][grp][warp][col1][rg + 8] = acc[mb][3];
            }
            __syncthreads();

            const int row_m = mb * 8 + mi;
            const bool active = tile_valid && (row_m < m) && (row_id < prefix_vocab);
            const float sum =
                active ? ((sm_red[st][grp][0][mi][ri] + sm_red[st][grp][1][mi][ri]) +
                          (sm_red[st][grp][2][mi][ri] + sm_red[st][grp][3][mi][ri]))
                       : -INFINITY;
            const bool beat = active && seppia::kernels::common::topk_better(
                                            sum, row_id, sm_kth_v[grp][row_m],
                                            sm_kth_i[grp][row_m]);
            const uint32_t hit = __ballot_sync(0xFFFFFFFFu, beat);
            if (hit != 0u) {
                if (active) sm_red[st][grp][0][mi][ri] = sum;
                __syncwarp();
                const uint32_t m_bits = (hit >> (half_w * 16)) & 0xFFFFu;
                if (ri == 0 && m_bits != 0u) {
                    uint32_t bits = m_bits;
                    while (bits != 0u) {
                        const int k_idx = __ffs(static_cast<int>(bits)) - 1;
                        bits &= (bits - 1u);
                        seppia::kernels::common::insert_topk_smem(
                            sm_vals[grp][row_m], sm_ids[grp][row_m], top_k,
                            sm_red[st][grp][0][mi][k_idx], r0 + k_idx);
                    }
                    sm_kth_v[grp][row_m] = sm_vals[grp][row_m][top_k - 1];
                    sm_kth_i[grp][row_m] = sm_ids[grp][row_m][top_k - 1];
                }
            }
        }
    }

    __syncthreads();
    for (int pm = tid; pm < m; pm += k_threads) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t id = sm_ids[1][pm][k];
            if (id == 0x7FFFFFFF) break;
            const float val = sm_vals[1][pm][k];
            if (!seppia::kernels::common::topk_better(val, id, sm_vals[0][pm][top_k - 1],
                                                      sm_ids[0][pm][top_k - 1])) {
                break;
            }
            seppia::kernels::common::insert_topk_smem(sm_vals[0][pm], sm_ids[0][pm], top_k, val,
                                                      id);
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    const int active_blocks = static_cast<int>(gridDim.x);
    for (int i = tid; i < m * top_k; i += k_threads) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t off =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
             static_cast<std::size_t>(blockIdx.x)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[off] = sm_vals[0][pm][pk];
        stage_ids[off] = sm_ids[0][pm][pk];
    }
    for (int pad_chunk = active_blocks + static_cast<int>(blockIdx.x); pad_chunk < q4_blocks;
         pad_chunk += active_blocks) {
        for (int i = tid; i < m * top_k; i += k_threads) {
            const int pm = i / top_k;
            const int pk = i - pm * top_k;
            const std::size_t off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(total_chunks) +
                 static_cast<std::size_t>(pad_chunk)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            stage_vals[off] = -INFINITY;
            stage_ids[off] = 0x7FFFFFFF;
        }
    }
}

__global__ void __launch_bounds__(256)
grouped_conv_add_norm_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ delta,
                             const __nv_bfloat16* __restrict__ base,
                             const __nv_bfloat16* __restrict__ norm_w,
                             __nv_bfloat16* __restrict__ residual,
                             __nv_bfloat16* __restrict__ h_out, int hidden, int block_size,
                             int taps, int group_size, int num_groups, int delta_row_stride,
                             int delta_side_offset, float rms_norm_eps, uint32_t zero_opaque) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;

    __shared__ float sm_red[8];
    float ss = 0.0f;
    pdl_wait_fenced(zero_opaque);

    if ((hidden & 7) == 0 && (group_size & 7) == 0 && hidden <= 4096) {
        const int hidden8 = hidden >> 3;
        float up_reg[2][8];
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int col8 = tid + item * 256;
            if (col8 < hidden8) {
                const int col = col8 << 3;
                const int g = col / group_size;
                float xf[8], bf[8], rf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(x + row_off + col), xf);
                seppia::kernels::unpack_bf16x8(
                    seppia::kernels::ld_ro_weight_u128(base + col), bf);
                seppia::kernels::unpack_bf16x8(load_dep_u4(residual + row_off + col), rf);
                const float d0 = __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
                float acc[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = (bf[j] + d0) * xf[j];
                for (int tap = 1; tap < taps; ++tap) {
                    if (pos_in_block >= tap) {
                        float bt[8], pt[8];
                        seppia::kernels::unpack_bf16x8(
                            seppia::kernels::ld_ro_weight_u128(
                                base + static_cast<std::size_t>(tap) * hidden + col),
                            bt);
                        seppia::kernels::unpack_bf16x8(
                            load_dep_u4(x + static_cast<std::size_t>(row - tap) * hidden + col),
                            pt);
                        const float dt =
                            __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[j] = fmaf(bt[j] + dt, pt[j], acc[j]);
                    }
                }
                uint4 res_out;
                uint32_t rw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f0 = seppia::kernels::round_bf16(acc[2 * j]);
                    const float f1 = seppia::kernels::round_bf16(acc[2 * j + 1]);
                    const float u0 = seppia::kernels::round_bf16(rf[2 * j] + f0);
                    const float u1 = seppia::kernels::round_bf16(rf[2 * j + 1] + f1);
                    up_reg[item][2 * j] = u0;
                    up_reg[item][2 * j + 1] = u1;
                    ss = fmaf(u0, u0, fmaf(u1, u1, ss));
                    rw[j] = seppia::kernels::pack_bf16x2(u0, u1);
                }
                res_out = make_uint4(rw[0], rw[1], rw[2], rw[3]);
                *reinterpret_cast<uint4*>(residual + row_off + col) = res_out;
            }
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
        }
        __syncthreads();
        const float inv = sm_red[0];
        pdl_launch_dependents();
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int col8 = tid + item * 256;
            if (col8 < hidden8) {
                const int col = col8 << 3;
                float nwf[8];
                seppia::kernels::unpack_bf16x8(
                    seppia::kernels::ld_ro_weight_u128(norm_w + col), nwf);
                const uint4 out_v = make_uint4(
                    seppia::kernels::pack_bf16x2(up_reg[item][0] * inv * nwf[0],
                                                 up_reg[item][1] * inv * nwf[1]),
                    seppia::kernels::pack_bf16x2(up_reg[item][2] * inv * nwf[2],
                                                 up_reg[item][3] * inv * nwf[3]),
                    seppia::kernels::pack_bf16x2(up_reg[item][4] * inv * nwf[4],
                                                 up_reg[item][5] * inv * nwf[5]),
                    seppia::kernels::pack_bf16x2(up_reg[item][6] * inv * nwf[6],
                                                 up_reg[item][7] * inv * nwf[7]));
                *reinterpret_cast<uint4*>(h_out + row_off + col) = out_v;
            }
        }
        return;
    }

    for (int col = tid; col < hidden; col += 256) {
        const int g = col / group_size;
        const float coef = __bfloat162float(base[col]) + __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
        float acc = coef * __bfloat162float(pdl_ldg_dep_bf16(x + row_off + static_cast<std::size_t>(col)));
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                const float c_tap =
                    __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                          static_cast<std::size_t>(col)]) +
                    __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
                const std::size_t prev_off =
                    static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                acc = fmaf(c_tap, __bfloat162float(pdl_ldg_dep_bf16(x + prev_off + static_cast<std::size_t>(col))), acc);
            }
        }
        const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
        const float cur =
            __bfloat162float(pdl_ldg_dep_bf16(residual + row_off + static_cast<std::size_t>(col)));
        const __nv_bfloat16 updated = __float2bfloat16_rn(cur + __bfloat162float(fin));
        residual[row_off + static_cast<std::size_t>(col)] = updated;
        const float rf = __bfloat162float(updated);
        ss = fmaf(rf, rf, ss);
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];
    pdl_launch_dependents();

    for (int col = tid; col < hidden; col += 256) {
        const float rf = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const float nw = __bfloat162float(norm_w[col]);
        h_out[row_off + static_cast<std::size_t>(col)] = __float2bfloat16_rn(rf * inv * nw);
    }
}

template <int HeadDim, bool Batched = false>
__global__ void __launch_bounds__(32)
fused_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ q_norm_w,
                           const __nv_bfloat16* __restrict__ k_norm_w,
                           __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                           __nv_bfloat16* __restrict__ v, int q_heads, int kv_heads,
                           float rms_norm_eps, float neg_2_log_theta_over_d,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                           const int64_t* __restrict__ rope_offset_dev, int block_size,
                           uint32_t zero_opaque) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* src_row =
        qkv + static_cast<std::size_t>(token) * static_cast<std::size_t>(qkv_stride);
    pdl_wait_fenced(zero_opaque);

    if (h_idx >= q_heads + kv_heads) {
        const int vh = h_idx - q_heads - kv_heads;
        const __nv_bfloat16* v_src = src_row + q_dim + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            v + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + vh * HeadDim;
        pdl_launch_dependents();
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] =
                load_dep_u2(reinterpret_cast<const uint2*>(v_src) + lane);
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                load_dep_u32(reinterpret_cast<const uint32_t*>(v_src) + lane);
        }
        return;
    }

    const bool is_q = h_idx < q_heads;
    const int head = is_q ? h_idx : (h_idx - q_heads);
    const __nv_bfloat16* src = src_row + (is_q ? 0 : q_dim) + head * HeadDim;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_dim) + head * HeadDim)
        : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + head * HeadDim);
    int64_t pos = 0;
    if constexpr (Batched) {
        (void)rope_offset_dev;
        const int slot = token / block_size;
        const int local = token - slot * block_size;
        pos = load_dep_i64(prefix_len_dev + slot) + static_cast<int64_t>(local);
    } else {
        const int64_t rope_off =
            (rope_offset_dev != nullptr) ? load_dep_i64(rope_offset_dev) : int64_t{0};
        pos = (prefix_len_dev != nullptr ? load_dep_i64(prefix_len_dev) : prefix_len_scalar) +
              rope_off + static_cast<int64_t>(token);
    }

    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 64));
        const float b0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float b1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 96));
        const float ss = warp_reduce_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 64])));
        const float nb0 = __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(nw[lane + 32])));
        const float nb1 = __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(nw[lane + 96])));
        pdl_launch_dependents();
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float ss = warp_reduce_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 32])));
        pdl_launch_dependents();
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

template <int HeadDim, bool Segmented>
__global__ void __launch_bounds__(32)
fused_kv_norm_rope_store_kernel(const __nv_bfloat16* __restrict__ kv,
                                const __nv_bfloat16* __restrict__ k_norm_w,
                                __nv_bfloat16* __restrict__ k_ring,
                                __nv_bfloat16* __restrict__ v_ring, BatchCommitRings rings,
                                const BatchCommitRings* __restrict__ rings_dev,
                                int kv_heads, float rms_norm_eps, float neg_2_log_theta_over_d,
                                const int64_t* __restrict__ start_pos_dev,
                                int64_t start_pos_scalar, int ring_slots, uint32_t zero_opaque) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    int64_t pos = 0;
    __nv_bfloat16* dst_k_ring = k_ring;
    __nv_bfloat16* dst_v_ring = v_ring;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Segmented) {
        const BatchCommitRings& r = (rings_dev != nullptr) ? *rings_dev : rings;
        int seg_idx = -1;
        int step_in_seg = 0;
        for (int i = 0; i < r.segment_count; ++i) {
            const BatchCommitSegment& seg = r.segments[i];
            if (seg.has_tree_path != 0u) {
                for (int j = 0; j < seg.row_count; ++j) {
                    if (token == seg.row_offset + static_cast<int>(seg.tree_path[j])) {
                        seg_idx = i;
                        step_in_seg = j;
                        break;
                    }
                }
                if (seg_idx >= 0) break;
            } else {
                const int off = seg.row_offset;
                if (token >= off && token < off + seg.row_count) {
                    seg_idx = i;
                    step_in_seg = token - off;
                    break;
                }
            }
        }
        if (seg_idx < 0) return;
        pos = r.segments[seg_idx].start_pos + static_cast<int64_t>(step_in_seg);
        dst_k_ring = r.k_rings[seg_idx];
        dst_v_ring = r.v_rings[seg_idx];
    } else {
        (void)rings_dev;
        pos = (start_pos_dev != nullptr ? load_dep_i64(start_pos_dev) : start_pos_scalar) +
              static_cast<int64_t>(token);
    }
    const int kv_dim = kv_heads * HeadDim;
    const int64_t slot = pos % static_cast<int64_t>(ring_slots);
    const __nv_bfloat16* src_row =
        kv + static_cast<std::size_t>(token) * static_cast<std::size_t>(2 * kv_dim);

    if (h_idx >= kv_heads) {
        const int vh = h_idx - kv_heads;
        const __nv_bfloat16* v_src = src_row + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            dst_v_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
            vh * HeadDim;
        pdl_launch_dependents();
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] =
                load_dep_u2(reinterpret_cast<const uint2*>(v_src) + lane);
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                load_dep_u32(reinterpret_cast<const uint32_t*>(v_src) + lane);
        }
        return;
    }

    const __nv_bfloat16* src = src_row + h_idx * HeadDim;
    __nv_bfloat16* dst =
        dst_k_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        h_idx * HeadDim;
    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 64));
        const float b0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float b1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 96));
        const float ss = warp_reduce_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 =
            __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 =
            __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 64])));
        const float nb0 =
            __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(k_norm_w[lane + 32])));
        const float nb1 =
            __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(k_norm_w[lane + 96])));
        pdl_launch_dependents();
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(pdl_ldg_dep_bf16(src + lane));
        const float a1 = __bfloat162float(pdl_ldg_dep_bf16(src + lane + 32));
        const float ss = warp_reduce_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 =
            __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 =
            __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 32])));
        pdl_launch_dependents();
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

__global__ void __launch_bounds__(256)
gather_pred_rows_bf16_kernel(const __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ out,
                             int block_size, int hidden, bool shift_label, uint32_t zero_opaque) {
    const int dst_row = static_cast<int>(blockIdx.x);
    const int pred_per_slot = block_size - 1;
    const int slot = dst_row / pred_per_slot;
    const int pos = dst_row - slot * pred_per_slot;
    const int src_row = slot * block_size + (shift_label ? pos : (pos + 1));
    const __nv_bfloat16* src = h + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(hidden);
    __nv_bfloat16* dst = out + static_cast<std::size_t>(dst_row) * static_cast<std::size_t>(hidden);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();
    if ((hidden & 7) == 0) {
        const int vecs = hidden >> 3;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < vecs; i += 256) d4[i] = load_dep_u4(s4 + i);
    } else {
        for (int i = tid; i < hidden; i += 256) dst[i] = pdl_ldg_dep_bf16(src + i);
    }
}

__global__ void __launch_bounds__(256)
grouped_conv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out,
                    int hidden, int block_size, int taps, int group_size, int num_groups,
                    int delta_row_stride, int delta_side_offset, bool add_to_out,
                    uint32_t zero_opaque) {
    const int row = static_cast<int>(blockIdx.x);
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;
    pdl_wait_fenced(zero_opaque);

    if ((hidden & 7) == 0 && (group_size & 7) == 0) {
        const int col = (static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x)) << 3;
        if (col >= hidden) return;
        const int g = col / group_size;
        float xf[8], bf[8];
        seppia::kernels::unpack_bf16x8(load_dep_u4(x + row_off + col), xf);
        seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(base + col), bf);
        const float d0 = __bfloat162float(pdl_ldg_dep_bf16(d_row + g));
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = (bf[j] + d0) * xf[j];
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                float bt[8], pt[8];
                seppia::kernels::unpack_bf16x8(
                    seppia::kernels::ld_ro_weight_u128(
                        base + static_cast<std::size_t>(tap) * hidden + col),
                    bt);
                seppia::kernels::unpack_bf16x8(
                    load_dep_u4(x + static_cast<std::size_t>(row - tap) * hidden + col), pt);
                const float dt =
                    __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(bt[j] + dt, pt[j], acc[j]);
            }
        }
        if (add_to_out) {
            float rf[8];
            seppia::kernels::unpack_bf16x8(load_dep_u4(out + row_off + col), rf);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = rf[j] + seppia::kernels::round_bf16(acc[j]);
            }
        }
        pdl_launch_dependents();
        const uint4 out_v = make_uint4(
            seppia::kernels::pack_bf16x2(acc[0], acc[1]),
            seppia::kernels::pack_bf16x2(acc[2], acc[3]),
            seppia::kernels::pack_bf16x2(acc[4], acc[5]),
            seppia::kernels::pack_bf16x2(acc[6], acc[7]));
        *reinterpret_cast<uint4*>(out + row_off + col) = out_v;
        return;
    }

    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;
    const int g = col / group_size;
    float acc = (__bfloat162float(base[col]) + __bfloat162float(pdl_ldg_dep_bf16(d_row + g))) *
                __bfloat162float(pdl_ldg_dep_bf16(x + row_off + static_cast<std::size_t>(col)));
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                      static_cast<std::size_t>(col)]) +
                __bfloat162float(pdl_ldg_dep_bf16(d_row + tap * num_groups + g));
            const std::size_t prev_off =
                static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
            acc = fmaf(c_tap, __bfloat162float(pdl_ldg_dep_bf16(x + prev_off + static_cast<std::size_t>(col))), acc);
        }
    }
    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    pdl_launch_dependents();
    if (add_to_out) {
        const float cur = __bfloat162float(pdl_ldg_dep_bf16(out + row_off + static_cast<std::size_t>(col)));
        out[row_off + static_cast<std::size_t>(col)] =
            __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + static_cast<std::size_t>(col)] = fin;
    }
}

constexpr int k_attn_bc = 16;
constexpr int k_attn_q_warps = 2;
constexpr int k_attn_q_tile = k_attn_q_warps * 16;

inline int attn_split_count(int block_size, int q_heads, int kv_heads, int num_slots = 1) noexcept {
    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const int total = num_slots * kv_heads * q_tiles;
    const int s = 128 / (total > 0 ? total : 1);
    return (s < 1) ? 1 : ((s > 32) ? 32 : s);
}

template <int HeadDim, bool SplitK, bool Batched = false>
__global__ void __launch_bounds__(64)
block_attention_mma_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k_blk,
                           const __nv_bfloat16* __restrict__ v_blk,
                           const __nv_bfloat16* __restrict__ k_ring,
                           const __nv_bfloat16* __restrict__ v_ring,
                           __nv_bfloat16* __restrict__ out,
                           float* __restrict__ split_scratch, int block_size, int q_heads,
                           int kv_heads, const int64_t* __restrict__ prefix_len_dev,
                           int64_t prefix_len_scalar, int ring_slots, int sliding_window,
                           bool is_causal, int num_splits,
                           const __nv_bfloat16* const* __restrict__ k_rings_dev,
                           const __nv_bfloat16* const* __restrict__ v_rings_dev,
                           int q_tiles_per_slot, uint32_t zero_opaque) {
    constexpr int k_dch = HeadDim / 8;
    const int kvh = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int slot = Batched ? (by / q_tiles_per_slot) : 0;
    const int q_tile = Batched ? (by - slot * q_tiles_per_slot) : by;
    const int split = SplitK ? static_cast<int>(blockIdx.z) : 0;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = q_heads / kv_heads;
    const int q_per_kvh = gqa * block_size;
    const int q_local_base = q_tile * k_attn_q_tile;

    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Batched) {
        const std::size_t q_slot_off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
            static_cast<std::size_t>(q_dim);
        const std::size_t kv_slot_off =
            static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
            static_cast<std::size_t>(kv_dim);
        q += q_slot_off;
        k_blk += kv_slot_off;
        v_blk += kv_slot_off;
        out += q_slot_off;
        k_ring = k_rings_dev[slot];
        v_ring = v_rings_dev[slot];
        if constexpr (SplitK) {
            split_scratch += static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_heads) *
                             static_cast<std::size_t>(block_size) *
                             static_cast<std::size_t>(num_splits) * (HeadDim + 4);
        }
    }

    const int64_t prefix_len =
        Batched ? load_dep_i64(prefix_len_dev + slot)
                : (prefix_len_dev != nullptr ? load_dep_i64(prefix_len_dev) : prefix_len_scalar);
    const int64_t r_lo_all = (prefix_len > static_cast<int64_t>(ring_slots))
                                 ? (prefix_len - static_cast<int64_t>(ring_slots))
                                 : int64_t{0};
    int64_t k_min_all = r_lo_all;
    if (sliding_window > 0) {
        const int64_t w_lo0 = prefix_len - static_cast<int64_t>(sliding_window - 1);
        if (w_lo0 > k_min_all) k_min_all = w_lo0;
    }
    const int64_t ctx_count_all = (prefix_len > k_min_all) ? (prefix_len - k_min_all) : int64_t{0};
    const int64_t total_k_all = ctx_count_all + static_cast<int64_t>(block_size);

    int64_t t_begin = 0;
    int64_t t_end = total_k_all;
    if constexpr (SplitK) {
        const int64_t total_tiles = (total_k_all + k_attn_bc - 1) / k_attn_bc;
        const int64_t tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        t_begin = static_cast<int64_t>(split) * tiles_per_split * k_attn_bc;
        const int64_t t_cap = (static_cast<int64_t>(split) + 1) * tiles_per_split * k_attn_bc;
        t_end = (t_cap < total_k_all) ? t_cap : total_k_all;
        if (t_begin >= t_end) {
            pdl_launch_dependents();
            if (tid < k_attn_q_tile) {
                const int q_local = q_local_base + tid;
                if (q_local < q_per_kvh) {
                    const int qh_off = q_local / block_size;
                    const int qi = q_local - qh_off * block_size;
                    const int qh = kvh * gqa + qh_off;
                    const std::size_t vec_idx =
                        (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                         static_cast<std::size_t>(qi)) *
                            static_cast<std::size_t>(num_splits) +
                        static_cast<std::size_t>(split);
                    float* dst = split_scratch + vec_idx * (HeadDim + 4);
                    dst[HeadDim] = -INFINITY;
                    dst[HeadDim + 1] = 0.0f;
                }
            }
            return;
        }
    }

    __shared__ __align__(16) uint16_t sm_q[k_attn_q_tile * HeadDim];
    __shared__ __align__(16) uint16_t sm_k[k_attn_bc * HeadDim];
    __shared__ __align__(16) uint16_t sm_v[k_attn_bc * HeadDim];

    for (int i = tid; i < k_attn_q_tile * k_dch; i += 64) {
        const int r = i / k_dch;
        const int ch = i - r * k_dch;
        const int q_local = q_local_base + r;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (q_local < q_per_kvh) {
            const int qh_off = q_local / block_size;
            const int qi = q_local - qh_off * block_size;
            const int qh = kvh * gqa + qh_off;
            const std::size_t off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(ch * 8);
            qv = load_dep_u4(q + off);
        }
        *reinterpret_cast<uint4*>(sm_q + seppia::kernels::swizzle_chunk<k_dch>(r, ch)) = qv;
    }
    __syncthreads();

    int64_t k_lo[2] = {0, 0};
    int64_t k_hi[2] = {-1, -1};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local < q_per_kvh) {
            const int qi = q_local % block_size;
            const int64_t q_pos = prefix_len + static_cast<int64_t>(qi);
            int64_t lo = r_lo_all;
            if (sliding_window > 0) {
                const int64_t w_lo = q_pos - static_cast<int64_t>(sliding_window - 1);
                if (w_lo > lo) lo = w_lo;
            }
            k_lo[r] = lo;
            k_hi[r] = is_causal ? q_pos : (prefix_len + static_cast<int64_t>(block_size - 1));
        }
    }

    const float scale_log2e = rsqrtf(static_cast<float>(HeadDim)) * 1.44269504088896340736f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[k_dch][4];
#pragma unroll
    for (int dt = 0; dt < k_dch; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }

    int64_t tile_slot0 =
        (t_begin < ctx_count_all) ? ((k_min_all + t_begin) % static_cast<int64_t>(ring_slots)) : 0;

    constexpr int k_rows_per_step = 64 / k_dch;
    constexpr int k_load_steps = k_attn_bc / k_rows_per_step;
    const int row_in_step = tid / k_dch;
    const int ch = tid - row_in_step * k_dch;

    for (int64_t t0 = t_begin; t0 < t_end; t0 += k_attn_bc) {
#pragma unroll
        for (int s = 0; s < k_load_steps; ++s) {
            const int kr = s * k_rows_per_step + row_in_step;
            const int64_t t = t0 + static_cast<int64_t>(kr);
            const bool valid_row = (t < t_end);
            const __nv_bfloat16* k_src = k_blk;
            const __nv_bfloat16* v_src = v_blk;
            if (valid_row) {
                if (t < ctx_count_all) {
                    int64_t slot = tile_slot0 + static_cast<int64_t>(kr);
                    if (ring_slots >= k_attn_bc) {
                        if (slot >= ring_slots) slot -= ring_slots;
                    } else {
                        slot %= static_cast<int64_t>(ring_slots);
                    }
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_ring + off;
                    v_src = v_ring + off;
                } else {
                    const int64_t bi = t - ctx_count_all;
                    const std::size_t off =
                        static_cast<std::size_t>(bi) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim + static_cast<std::size_t>(ch * 8);
                    k_src = k_blk + off;
                    v_src = v_blk + off;
                }
            }
            const int nbytes = valid_row ? 16 : 0;
            seppia::kernels::cp_async16(
                sm_k + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), k_src, nbytes);
            seppia::kernels::cp_async16(
                sm_v + seppia::kernels::swizzle_chunk<k_dch>(kr, ch), v_src, nbytes);
        }
        seppia::kernels::cp_async_commit();
        if (t0 + k_attn_bc < ctx_count_all) {
            if (ring_slots >= k_attn_bc) {
                tile_slot0 += k_attn_bc;
                if (tile_slot0 >= ring_slots) tile_slot0 -= ring_slots;
            } else {
                tile_slot0 = (k_min_all + t0 + k_attn_bc) % static_cast<int64_t>(ring_slots);
            }
        }
        seppia::kernels::cp_async_wait<0>();
        __syncthreads();

        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t qa[4];
            seppia::kernels::ldmatrix_x4(
                qa, sm_q + seppia::kernels::swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                                 kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            seppia::kernels::ldmatrix_x4(
                kb, sm_k + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 4) << 3),
                                                                 kk * 2 + ((lane >> 3) & 1)));
            seppia::kernels::mma_m16n8k16_bf16(sc[0], qa, kb[0], kb[1]);
            seppia::kernels::mma_m16n8k16_bf16(sc[1], qa, kb[2], kb[3]);
        }

        float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int kr = nt * 8 + (lane & 3) * 2 + (e & 1);
                const int64_t t = t0 + static_cast<int64_t>(kr);
                const int64_t k_pos = k_min_all + t;
                const bool ok = (t < t_end) && (k_pos >= k_lo[r]) && (k_pos <= k_hi[r]);
                const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                sc[nt][e] = x;
                rmax[r] = fmaxf(rmax[r], x);
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            if (rmax[r] == -INFINITY) {
                alpha[r] = 1.0f;
                mref[r] = (m[r] == -INFINITY) ? 0.0f : m[r];
            } else {
                const float m_new = fmaxf(m[r], rmax[r]);
                alpha[r] = (m[r] == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m[r] - m_new);
                m[r] = m_new;
                mref[r] = m_new;
                l[r] *= alpha[r];
            }
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[4];
        {
            const float p00 = seppia::kernels::ex2_approx_ftz(sc[0][0] - mref[0]);
            const float p01 = seppia::kernels::ex2_approx_ftz(sc[0][1] - mref[0]);
            const float p02 = seppia::kernels::ex2_approx_ftz(sc[0][2] - mref[1]);
            const float p03 = seppia::kernels::ex2_approx_ftz(sc[0][3] - mref[1]);
            const float p10 = seppia::kernels::ex2_approx_ftz(sc[1][0] - mref[0]);
            const float p11 = seppia::kernels::ex2_approx_ftz(sc[1][1] - mref[0]);
            const float p12 = seppia::kernels::ex2_approx_ftz(sc[1][2] - mref[1]);
            const float p13 = seppia::kernels::ex2_approx_ftz(sc[1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[0] = seppia::kernels::pack_bf16x2(p00, p01);
            pa[1] = seppia::kernels::pack_bf16x2(p02, p03);
            pa[2] = seppia::kernels::pack_bf16x2(p10, p11);
            pa[3] = seppia::kernels::pack_bf16x2(p12, p13);
        }

#pragma unroll
        for (int dp = 0; dp < k_dch / 2; ++dp) {
            uint32_t vb[4];
            seppia::kernels::ldmatrix_x4_trans(
                vb, sm_v + seppia::kernels::swizzle_chunk<k_dch>((lane & 7) + ((lane >> 3) & 1) * 8,
                                                                 dp * 2 + (lane >> 4)));
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp], pa, vb[0], vb[1]);
            seppia::kernels::mma_m16n8k16_bf16(o[2 * dp + 1], pa, vb[2], vb[3]);
        }
        __syncthreads();
    }

    pdl_launch_dependents();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        const int q_local = q_local_base + warp * 16 + (lane >> 2) + r * 8;
        if (q_local >= q_per_kvh) continue;
        const int qh_off = q_local / block_size;
        const int qi = q_local - qh_off * block_size;
        const int qh = kvh * gqa + qh_off;
        if constexpr (SplitK) {
            const std::size_t vec_idx =
                (static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
                 static_cast<std::size_t>(qi)) *
                    static_cast<std::size_t>(num_splits) +
                static_cast<std::size_t>(split);
            float* dst = split_scratch + vec_idx * (HeadDim + 4);
            if ((lane & 3) == 0) {
                dst[HeadDim] = m[r];
                dst[HeadDim + 1] = l[r];
            }
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<float2*>(dst + dt * 8 + (lane & 3) * 2) =
                    make_float2(o[dt][r * 2], o[dt][r * 2 + 1]);
            }
        } else {
            const float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
            const std::size_t row_off =
                static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
                static_cast<std::size_t>(qh) * HeadDim;
#pragma unroll
            for (int dt = 0; dt < k_dch; ++dt) {
                *reinterpret_cast<uint32_t*>(out + row_off + dt * 8 + (lane & 3) * 2) =
                    seppia::kernels::pack_bf16x2(o[dt][r * 2] * inv, o[dt][r * 2 + 1] * inv);
            }
        }
    }
}

template <int HeadDim, bool Batched = false>
__global__ void __launch_bounds__(32)
block_attention_reduce_kernel(const float* __restrict__ split_scratch,
                              __nv_bfloat16* __restrict__ out, int block_size, int q_heads,
                              int num_splits, uint32_t zero_opaque) {
    constexpr int k_vec = (HeadDim == 128) ? 4 : 2;
    const int qh = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int slot = Batched ? (by / block_size) : 0;
    const int qi = Batched ? (by - slot * block_size) : by;
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    pdl_wait_fenced(zero_opaque);
    if constexpr (Batched) {
        split_scratch += static_cast<std::size_t>(slot) * static_cast<std::size_t>(q_heads) *
                         static_cast<std::size_t>(block_size) *
                         static_cast<std::size_t>(num_splits) * (HeadDim + 4);
        out += static_cast<std::size_t>(slot) * static_cast<std::size_t>(block_size) *
               static_cast<std::size_t>(q_dim);
    }
    const std::size_t q_vec_idx =
        static_cast<std::size_t>(qh) * static_cast<std::size_t>(block_size) +
        static_cast<std::size_t>(qi);
    const float* base =
        split_scratch + q_vec_idx * static_cast<std::size_t>(num_splits) * (HeadDim + 4);

    float m_all = -INFINITY;
    float l_all = 0.0f;
    float acc[k_vec] = {};
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + static_cast<std::size_t>(s) * (HeadDim + 4);
        const float ls = pdl_ldg_dep_f32(sp + HeadDim + 1);
        if (ls <= 0.0f) continue;
        const float ms = pdl_ldg_dep_f32(sp + HeadDim);
        const float m_new = fmaxf(m_all, ms);
        const float w_old =
            (m_all == -INFINITY) ? 0.0f : seppia::kernels::ex2_approx_ftz(m_all - m_new);
        const float w_new = seppia::kernels::ex2_approx_ftz(ms - m_new);
        m_all = m_new;
        l_all = fmaf(l_all, w_old, ls * w_new);
        if constexpr (HeadDim == 128) {
            const float4 v = pdl_ldg_dep_f32x4(reinterpret_cast<const float4*>(sp + lane * 4));
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
            acc[2] = fmaf(acc[2], w_old, v.z * w_new);
            acc[3] = fmaf(acc[3], w_old, v.w * w_new);
        } else {
            const float2 v = pdl_ldg_dep_f32x2(reinterpret_cast<const float2*>(sp + lane * 2));
            acc[0] = fmaf(acc[0], w_old, v.x * w_new);
            acc[1] = fmaf(acc[1], w_old, v.y * w_new);
        }
    }

    pdl_launch_dependents();
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    const std::size_t out_off =
        static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_dim) +
        static_cast<std::size_t>(qh) * HeadDim + static_cast<std::size_t>(lane * k_vec);
    if constexpr (HeadDim == 128) {
        uint2 raw;
        raw.x = seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
        raw.y = seppia::kernels::pack_bf16x2(acc[2] * inv, acc[3] * inv);
        *reinterpret_cast<uint2*>(out + out_off) = raw;
    } else {
        *reinterpret_cast<uint32_t*>(out + out_off) =
            seppia::kernels::pack_bf16x2(acc[0] * inv, acc[1] * inv);
    }
}

__device__ __forceinline__ void warp_topk_insert_ballot(bool pass, float v, int32_t id, int lane,
                                                        int top_k, float* warp_vals,
                                                        int32_t* warp_ids, float* cand_vals,
                                                        int32_t* cand_ids, float& kth_val,
                                                        int32_t& kth_id) {
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
    if (mask == 0u) return;
    if (pass) {
        cand_vals[lane] = v;
        cand_ids[lane] = id;
    }
    __syncwarp();
    if (lane == 0) {
        while (mask != 0u) {
            const int b = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float cv = cand_vals[b];
            const int32_t cid = cand_ids[b];
            if (seppia::kernels::common::topk_better(cv, cid, warp_vals[top_k - 1],
                                                     warp_ids[top_k - 1])) {
                seppia::kernels::common::insert_topk_smem(warp_vals, warp_ids, top_k, cv, cid);
            }
        }
    }
    __syncwarp();
    kth_val = warp_vals[top_k - 1];
    kth_id = warp_ids[top_k - 1];
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids,
                   uint32_t zero_opaque) {
    constexpr int k_warps = 8;
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_warps][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][k_max_top_k];
    __shared__ float sm_cvals[k_warps][32];
    __shared__ int32_t sm_cids[k_warps][32];

    if (lane < top_k) {
        sm_vals[warp][lane] = -INFINITY;
        sm_ids[warp][lane] = 0x7FFFFFFF;
    }
    __syncwarp();
    pdl_wait_fenced(zero_opaque);

    float kth_val = -INFINITY;
    int32_t kth_id = 0x7FFFFFFF;
    const float* row_ptr =
        logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    for (int base = begin + warp * 32; base < end; base += k_warps * 32) {
        const int idx = base + lane;
        const bool in_bounds = idx < end;
        const float v = in_bounds ? pdl_ldg_dep_f32(row_ptr + idx) : -INFINITY;
        const bool pass =
            in_bounds && seppia::kernels::common::topk_better(v, idx, kth_val, kth_id);
        warp_topk_insert_ballot(pass, v, idx, lane, top_k, sm_vals[warp], sm_ids[warp],
                                sm_cvals[warp], sm_cids[warp], kth_val, kth_id);
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
        float kv = sm_vals[0][top_k - 1];
        int32_t ki = sm_ids[0][top_k - 1];
        for (int w = 1; w < k_warps; ++w) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w][pk];
                const int32_t id = sm_ids[w][pk];
                if (!seppia::kernels::common::topk_better(v, id, kv, ki)) break;
                seppia::kernels::common::insert_topk_smem(sm_vals[0], sm_ids[0], top_k, v, id);
                kv = sm_vals[0][top_k - 1];
                ki = sm_ids[0][top_k - 1];
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[0][tid];
        stage_ids[out_idx] = sm_ids[0][tid];
    }
}

__global__ void __launch_bounds__(512)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   const int32_t* __restrict__ row_map, int num_chunks, int top_k,
                   float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out,
                   uint32_t zero_opaque) {
    static_assert(k_max_top_k == 32);
    constexpr int k_warps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);

    __shared__ float sm_vals[k_warps][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][k_max_top_k];
    pdl_wait_fenced(zero_opaque);

    float cur_v = -INFINITY;
    int32_t cur_id = 0x7FFFFFFF;
    for (int base = warp * 32; base < total; base += k_warps * 32) {
        const int i = base + lane;
        const bool in_bounds = i < total;
        const float in_v =
            in_bounds ? pdl_ldg_dep_f32(stage_vals + row_off + static_cast<std::size_t>(i))
                      : -INFINITY;
        const int32_t in_id =
            in_bounds ? pdl_ldg_dep_i32(stage_ids + row_off + static_cast<std::size_t>(i))
                      : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, cur_v, top_k - 1);
        const int32_t kth_id = __shfl_sync(0xFFFFFFFFu, cur_id, top_k - 1);
        const bool pass = in_bounds && (in_id != 0x7FFFFFFF) &&
                          seppia::kernels::common::topk_better(in_v, in_id, kth_v, kth_id);
        if (__ballot_sync(0xFFFFFFFFu, pass) == 0u) continue;
        float cand_v = pass ? in_v : -INFINITY;
        int32_t cand_id = pass ? in_id : 0x7FFFFFFF;
        warp_bitonic_sort32_asc(cand_v, cand_id, lane);
        if (seppia::kernels::common::topk_better(cand_v, cand_id, cur_v, cur_id)) {
            cur_v = cand_v;
            cur_id = cand_id;
        }
        warp_bitonic_merge32_desc(cur_v, cur_id, lane);
        if (lane >= top_k) {
            cur_v = -INFINITY;
            cur_id = 0x7FFFFFFF;
        }
    }
    sm_vals[warp][lane] = cur_v;
    sm_ids[warp][lane] = cur_id;
    __syncthreads();

#pragma unroll
    for (int step = 8; step >= 1; step >>= 1) {
        if (warp < step) {
            const int partner = warp + step;
            float v = sm_vals[warp][lane];
            int32_t id = sm_ids[warp][lane];
            const float pv = sm_vals[partner][31 - lane];
            const int32_t pi = sm_ids[partner][31 - lane];
            if (seppia::kernels::common::topk_better(pv, pi, v, id)) {
                v = pv;
                id = pi;
            }
            warp_bitonic_merge32_desc(v, id, lane);
            sm_vals[warp][lane] = (lane < top_k) ? v : -INFINITY;
            sm_ids[warp][lane] = (lane < top_k) ? id : 0x7FFFFFFF;
        }
        __syncthreads();
    }

    pdl_launch_dependents();
    if (tid < top_k) {
        float v = sm_vals[0][tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        int32_t tok_id = sm_ids[0][tid];
        if (tok_id == 0x7FFFFFFF || tok_id < 0) {
            tok_id = 0;
        } else if (row_map != nullptr) {
            tok_id = seppia::kernels::ld_ro_weight_i32(row_map + tok_id);
            if (tok_id < 0) tok_id = 0;
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = tok_id;
        unary_logits_out[out_idx] = v;
    }
}

enum class CodebookFmt : uint8_t { bf16, int8, int4 };

template <CodebookFmt Fmt>
__device__ __forceinline__ float read_codebook(const void* data, const void* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Fmt == CodebookFmt::int4) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const uint16_t*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 3) +
            static_cast<std::size_t>(col >> 3);
        const int q = static_cast<int>((qw[word_idx] >> ((col & 7) * 4)) & 0x0Fu) - 8;
        const std::size_t g_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 7) +
            static_cast<std::size_t>(col >> 7);
        return static_cast<float>(q) * __half2float(__ushort_as_half(sc[g_idx]));
    } else if constexpr (Fmt == CodebookFmt::int8) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const float*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * sc[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

__device__ __forceinline__ void bellman_step(float step_prob, int slot, float step_cost_ratio,
                                             float& cum_surv, float& exp_toks, float& best_rate,
                                             int& best_k, int& sm_stop) {
    cum_surv *= step_prob;
    exp_toks += cum_surv;
    const int k = slot + 1;
    const float rate = exp_toks / (1.0f + static_cast<float>(k - 1) * step_cost_ratio);
    if (rate > best_rate) {
        best_rate = rate;
        best_k = k;
    }
    if (cum_surv <= best_rate * step_cost_ratio) sm_stop = 1;
}

template <CodebookFmt Fmt>
__device__ __forceinline__ void load_pred_h_to_smem(const void* __restrict__ pred_data,
                                                    const void* __restrict__ pred_scales,
                                                    const __nv_bfloat16* __restrict__ h_sel,
                                                    int32_t pred_tok, int32_t pred_vocab,
                                                    std::size_t h_off, int rank, int tid,
                                                    float* __restrict__ sm_ph) {
    if (pred_tok < 0 || pred_tok >= pred_vocab) {
        for (int r = tid; r < rank; r += 512) sm_ph[r] = 0.0f;
        return;
    }
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ps =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(pred_scales) + pred_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(prow + (r >> 2)));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l0) * ps * hf[0],
                    seppia::kernels::bf16_hi_to_f32(l0) * ps * hf[1],
                    seppia::kernels::bf16_lo_to_f32(h0) * ps * hf[2],
                    seppia::kernels::bf16_hi_to_f32(h0) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    seppia::kernels::bf16_lo_to_f32(l1) * ps * hf[4],
                    seppia::kernels::bf16_hi_to_f32(l1) * ps * hf[5],
                    seppia::kernels::bf16_lo_to_f32(h1) * ps * hf[6],
                    seppia::kernels::bf16_hi_to_f32(h1) * ps * hf[7]);
            }
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* prow = static_cast<const __nv_bfloat16*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) * static_cast<std::size_t>(rank);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                float pf[8], hf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(prow + r), pf);
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) =
                    make_float4(pf[0] * hf[0], pf[1] * hf[1], pf[2] * hf[2], pf[3] * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) =
                    make_float4(pf[4] * hf[4], pf[5] * hf[5], pf[6] * hf[6], pf[7] * hf[7]);
            }
        } else {
            const auto* prow = static_cast<const uint32_t*>(pred_data) +
                               static_cast<std::size_t>(pred_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* psc = static_cast<const uint16_t*>(pred_scales) +
                              static_cast<std::size_t>(pred_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = tid * 8; r < rank; r += 512 * 8) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(prow + (r >> 3));
                const float ps = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(psc + (r >> 7))));
                float hf[8];
                seppia::kernels::unpack_bf16x8(load_dep_u4(h_sel + h_off + r), hf);
                *reinterpret_cast<float4*>(sm_ph + r) = make_float4(
                    static_cast<float>(static_cast<int>(w & 0xFu) - 8) * ps * hf[0],
                    static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8) * ps * hf[1],
                    static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8) * ps * hf[2],
                    static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8) * ps * hf[3]);
                *reinterpret_cast<float4*>(sm_ph + r + 4) = make_float4(
                    static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8) * ps * hf[4],
                    static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8) * ps * hf[5],
                    static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8) * ps * hf[6],
                    static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8) * ps * hf[7]);
            }
        }
    } else {
        for (int r = tid; r < rank; r += 512) {
            const float pv = read_codebook<Fmt>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv = __bfloat162float(pdl_ldg_dep_bf16(h_sel + h_off + static_cast<std::size_t>(r)));
            sm_ph[r] = pv * hv;
        }
    }
}

template <CodebookFmt Fmt>
__device__ __forceinline__ float dot_succ_warp(const void* __restrict__ succ_data,
                                               const void* __restrict__ succ_scales,
                                               const float* __restrict__ sm_ph, int32_t cand_tok,
                                               int32_t succ_vocab, int rank, int lane) {
    if (cand_tok < 0 || cand_tok >= succ_vocab) return 0.0f;
    float acc = 0.0f;
    if ((rank & 7) == 0) {
        if constexpr (Fmt == CodebookFmt::int8) {
            const float ss =
                seppia::kernels::ld_ro_weight_f32(static_cast<const float*>(succ_scales) + cand_tok) *
                seppia::kernels::k_int8_sm_unit;
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 2);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint2 qw = seppia::kernels::ld_ro_weight_u32x2(
                    reinterpret_cast<const uint2*>(srow + (r >> 2)));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                const uint32_t l0 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.x);
                const uint32_t h0 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.x);
                const uint32_t l1 = seppia::kernels::i8_sm_lo_to_bf16x2(qw.y);
                const uint32_t h1 = seppia::kernels::i8_sm_hi_to_bf16x2(qw.y);
                acc = fmaf(ph0.x, seppia::kernels::bf16_lo_to_f32(l0), acc);
                acc = fmaf(ph0.y, seppia::kernels::bf16_hi_to_f32(l0), acc);
                acc = fmaf(ph0.z, seppia::kernels::bf16_lo_to_f32(h0), acc);
                acc = fmaf(ph0.w, seppia::kernels::bf16_hi_to_f32(h0), acc);
                acc = fmaf(ph1.x, seppia::kernels::bf16_lo_to_f32(l1), acc);
                acc = fmaf(ph1.y, seppia::kernels::bf16_hi_to_f32(l1), acc);
                acc = fmaf(ph1.z, seppia::kernels::bf16_lo_to_f32(h1), acc);
                acc = fmaf(ph1.w, seppia::kernels::bf16_hi_to_f32(h1), acc);
            }
            acc *= ss;
        } else if constexpr (Fmt == CodebookFmt::bf16) {
            const auto* srow = static_cast<const __nv_bfloat16*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) * static_cast<std::size_t>(rank);
            for (int r = lane * 8; r < rank; r += 256) {
                float sf[8];
                seppia::kernels::unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(srow + r), sf);
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                acc = fmaf(ph0.x, sf[0], acc);
                acc = fmaf(ph0.y, sf[1], acc);
                acc = fmaf(ph0.z, sf[2], acc);
                acc = fmaf(ph0.w, sf[3], acc);
                acc = fmaf(ph1.x, sf[4], acc);
                acc = fmaf(ph1.y, sf[5], acc);
                acc = fmaf(ph1.z, sf[6], acc);
                acc = fmaf(ph1.w, sf[7], acc);
            }
        } else {
            const auto* srow = static_cast<const uint32_t*>(succ_data) +
                               static_cast<std::size_t>(cand_tok) *
                                   static_cast<std::size_t>(rank >> 3);
            const auto* ssc = static_cast<const uint16_t*>(succ_scales) +
                              static_cast<std::size_t>(cand_tok) *
                                  static_cast<std::size_t>(rank >> 7);
            for (int r = lane * 8; r < rank; r += 256) {
                const uint32_t w = seppia::kernels::ld_ro_weight_u32(srow + (r >> 3));
                const float ss = __half2float(
                    __ushort_as_half(seppia::kernels::ld_ro_weight_u16(ssc + (r >> 7))));
                const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + r);
                const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + r + 4);
                float gacc = ph0.x * static_cast<float>(static_cast<int>(w & 0xFu) - 8);
                gacc = fmaf(ph0.y, static_cast<float>(static_cast<int>((w >> 4) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.z, static_cast<float>(static_cast<int>((w >> 8) & 0xFu) - 8), gacc);
                gacc = fmaf(ph0.w, static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.x, static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.y, static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.z, static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8), gacc);
                gacc = fmaf(ph1.w, static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8), gacc);
                acc = fmaf(gacc, ss, acc);
            }
        }
    } else {
        for (int r = lane; r < rank; r += 32) {
            acc = fmaf(sm_ph[r], read_codebook<Fmt>(succ_data, succ_scales, cand_tok, r, rank), acc);
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ bool warp_argmax_scores(const float* sm_scores, int top_k, int lane,
                                                   float val, float& best_val, int& best_idx) {
    const bool any_nan = (__any_sync(0xFFFFFFFFu, (lane < top_k) && (val != val)) != 0);
    if (any_nan) {
        best_idx = 0;
        best_val = -INFINITY;
        if (lane == 0) {
            for (int c = 0; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) {
                    best_idx = c;
                    best_val = v;
                    break;
                }
            }
        }
        return true;
    }
    best_val = val;
    best_idx = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
    return false;
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_walk_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
                     const int32_t* __restrict__ anchor_dev, int32_t anchor_scalar,
                     const float* __restrict__ temp_dev, float temp_scalar, int slots, int top_k,
                     int rank, float post_softcap, int32_t* __restrict__ draft_tokens_out,
                     int32_t* __restrict__ draft_count_out, float* __restrict__ draft_confidences_out,
                     float conf_threshold, const int32_t* __restrict__ top_k_dev,
                     const float* __restrict__ top_p_dev, const uint64_t* __restrict__ seed_dev,
                     int32_t* __restrict__ sparse_ids_out, float* __restrict__ sparse_probs_out,
                     float step_cost_ratio, float c0_ratio, uint32_t zero_opaque) {
    constexpr int k_warps = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;
    __shared__ int sm_stop;

    float cum_surv = 1.0f;
    float exp_toks = 1.0f;
    const bool adaptive = (step_cost_ratio > 0.0f);
    int best_k = (adaptive && c0_ratio > 0.0f) ? 0 : slots;
    float best_rate = (adaptive && c0_ratio > 0.0f) ? (1.0f / c0_ratio) : 0.0f;
    pdl_wait_fenced(zero_opaque);

    if (tid == 0) {
        sm_pred_tok = anchor_dev != nullptr ? pdl_ldg_dep_i32(anchor_dev) : anchor_scalar;
        sm_stop = 0;
    }

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const std::size_t h_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank,
                                 tid, sm_ph);
        __syncthreads();

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += k_warps) {
            const int32_t cand_tok = pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float s = pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
                if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                sm_scores[c] = s;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const float temperature =
                temp_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_f32(temp_dev)
                                    : temp_scalar;
            const bool stochastic =
                (temperature > 0.0f) && (sparse_ids_out != nullptr) && (sparse_probs_out != nullptr);
            if (stochastic) {
                const int top_k_req =
                    top_k_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_i32(top_k_dev) : 0;
                const float top_p =
                    top_p_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_f32(top_p_dev)
                                         : 1.0f;
                const uint64_t seed =
                    seed_dev != nullptr ? seppia::kernels::pdl_load_gpu_relaxed_u64(seed_dev) : 0ULL;
                const float s_val = (lane < top_k) ? sm_scores[lane] : -INFINITY;
                const int32_t s_cid =
                    (lane < top_k) ? cand_ids[c_base + static_cast<std::size_t>(lane)] : INT_MAX;
                float u = 0.0f;
                if (lane == 0) {
                    uint64_t x = seed ^ (static_cast<uint64_t>(slot) * 0xD1B54A32D192ED03ULL);
                    x += 0x9E3779B97F4A7C15ULL;
                    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
                    x ^= (x >> 31);
                    u = static_cast<float>(static_cast<uint32_t>(x >> 40)) * (1.0f / 16777216.0f);
                }
                u = __shfl_sync(0xFFFFFFFFu, u, 0);

                const std::size_t slot_off =
                    static_cast<std::size_t>(slot) * static_cast<std::size_t>(k_max_top_k);
                float top_p0 = 0.0f;
                const int32_t chosen = seppia::kernels::head::detail::warp_sample_sparse_topk(
                    s_val, s_cid, top_k, temperature, top_k_req, top_p, u, lane,
                    sparse_ids_out + slot_off, sparse_probs_out + slot_off, &top_p0);
                if (lane == 0) {
                    if (draft_confidences_out != nullptr) {
                        draft_confidences_out[slot] =
                            (conf_threshold > 0.0f) ? ((top_p0 > conf_threshold) ? 1.0f : 0.0f)
                                                    : top_p0;
                    }
                    draft_tokens_out[slot] = chosen;
                    sm_pred_tok = chosen;
                    if (adaptive) {
                        bellman_step(0.90f * top_p0, slot, step_cost_ratio, cum_surv, exp_toks,
                                     best_rate, best_k, sm_stop);
                    }
                }
            } else {
                const float val = (lane < top_k) ? sm_scores[lane] : -INFINITY;
                int best_idx = 0;
                float best_val = -INFINITY;
                (void)warp_argmax_scores(sm_scores, top_k, lane, val, best_val, best_idx);
                float max_prob = 0.0f;
                if (draft_confidences_out != nullptr || adaptive) {
                    const float inv_t =
                        (temperature > 0.0f) ? (1.0f / fmaxf(temperature, 1e-6f)) : 1.0f;
                    const float p = (lane < top_k) ? expf((val - best_val) * inv_t) : 0.0f;
                    const float sum_p = warp_reduce_sum(p);
                    if (lane == 0) {
                        max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                        if (draft_confidences_out != nullptr) {
                            draft_confidences_out[slot] =
                                (conf_threshold > 0.0f)
                                    ? ((max_prob > conf_threshold) ? 1.0f : 0.0f)
                                    : max_prob;
                        }
                    }
                }
                if (lane == 0) {
                    const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
                    draft_tokens_out[slot] = chosen;
                    sm_pred_tok = chosen;
                    if (adaptive) {
                        bellman_step(max_prob, slot, step_cost_ratio, cum_surv, exp_toks, best_rate,
                                     best_k, sm_stop);
                    }
                }
            }
        }
        if (adaptive) {
            __syncthreads();
            if (sm_stop != 0) break;
        }
    }

    pdl_launch_dependents();
    if (tid == 0 && draft_count_out != nullptr) *draft_count_out = adaptive ? best_k : slots;
}

template <int k_nodes>
__device__ __forceinline__ void pack_dfs_tree_spec(
    int n_nodes, const int32_t (&sm_raw_tok)[k_nodes], const int8_t (&sm_raw_par)[k_nodes],
    const int8_t (&sm_raw_dep)[k_nodes], int8_t (&sm_ch)[k_nodes][k_nodes],
    int8_t (&sm_ch_cnt)[k_nodes], int8_t (&sm_stk)[k_nodes], int8_t (&sm_raw_to_dfs)[k_nodes],
    int8_t (&sm_dfs_to_raw)[k_nodes], int8_t (&sm_anc)[k_nodes][k_nodes],
    int8_t (&sm_node_slot)[k_nodes], int8_t (&sm_last_child_dfs)[k_nodes],
    seppia::kernels::TreeSpec& ts, int32_t* draft_tokens_out) {
#pragma unroll
    for (int i = 0; i < k_nodes; ++i) {
        sm_ch_cnt[i] = 0;
        ts.parent[i] = -1;
        ts.depth[i] = 0;
        ts.load_slot[i] = -1;
        ts.save_slot[i] = -1;
        ts.attn_mask[i] = 0u;
        ts.child_mask[i] = 0u;
        ts.tokens[i] = 0;
        ts.gdn_anc[i][0] = -3;
        ts.gdn_anc[i][1] = -2;
        ts.gdn_anc[i][2] = -1;
        ts.ple_anc[i][0] = -9;
        ts.ple_anc[i][1] = -6;
        ts.ple_anc[i][2] = -3;
    }
    for (int r = 1; r < n_nodes; ++r) {
        const int p = static_cast<int>(sm_raw_par[r]);
        const int cnt = static_cast<int>(sm_ch_cnt[p]);
        sm_ch[p][cnt] = static_cast<int8_t>(r);
        sm_ch_cnt[p] = static_cast<int8_t>(cnt + 1);
    }

    int top = 0;
    int n_dfs = 0;
    sm_stk[top++] = 0;
    while (top > 0) {
        const int r = static_cast<int>(sm_stk[--top]);
        sm_raw_to_dfs[r] = static_cast<int8_t>(n_dfs);
        sm_dfs_to_raw[n_dfs] = static_cast<int8_t>(r);
        ++n_dfs;
        for (int i = static_cast<int>(sm_ch_cnt[r]) - 1; i >= 0; --i) {
            sm_stk[top++] = sm_ch[r][i];
        }
    }

    ts.num_nodes = n_nodes;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        ts.tokens[b] = sm_raw_tok[r];
        if (b > 0 && draft_tokens_out != nullptr) draft_tokens_out[b - 1] = sm_raw_tok[r];
        const int par =
            (b == 0) ? -1 : static_cast<int>(sm_raw_to_dfs[static_cast<int>(sm_raw_par[r])]);
        const int dep = static_cast<int>(sm_raw_dep[r]);
        ts.parent[b] = static_cast<int8_t>(par);
        ts.depth[b] = static_cast<int8_t>(dep);
        if (b > 0) {
            ts.child_mask[par] |= static_cast<uint8_t>(1u << b);
            ts.attn_mask[b] = static_cast<uint8_t>(ts.attn_mask[par] | (1u << b));
            for (int k = 0; k < dep; ++k) sm_anc[b][k] = sm_anc[par][k];
            sm_anc[b][dep] = static_cast<int8_t>(b);
        } else {
            ts.attn_mask[0] = 1u;
            sm_anc[0][0] = 0;
        }
        ts.gdn_anc[b][0] = (dep >= 3) ? sm_anc[b][dep - 3] : static_cast<int8_t>(dep - 3);
        ts.gdn_anc[b][1] = (dep >= 2) ? sm_anc[b][dep - 2] : static_cast<int8_t>(dep - 2);
        ts.gdn_anc[b][2] = (dep >= 1) ? sm_anc[b][dep - 1] : static_cast<int8_t>(dep - 1);
        ts.ple_anc[b][0] = static_cast<int8_t>(dep - 9);
        ts.ple_anc[b][1] = (dep >= 6) ? sm_anc[b][dep - 6] : static_cast<int8_t>(dep - 6);
        ts.ple_anc[b][2] = (dep >= 3) ? sm_anc[b][dep - 3] : static_cast<int8_t>(dep - 3);
    }

    for (int b = 0; b < n_nodes; ++b) {
        sm_node_slot[b] = -1;
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        const int cnt = static_cast<int>(sm_ch_cnt[r]);
        sm_last_child_dfs[b] =
            (cnt > 0) ? sm_raw_to_dfs[static_cast<int>(sm_ch[r][cnt - 1])] : int8_t{-1};
    }
    int sp = 0;
    for (int b = 0; b < n_nodes; ++b) {
        const int r = static_cast<int>(sm_dfs_to_raw[b]);
        const int par = static_cast<int>(ts.parent[b]);
        if (b == 0 || par == b - 1) {
            ts.load_slot[b] = -1;
        } else {
            ts.load_slot[b] = sm_node_slot[par];
            if (b == static_cast<int>(sm_last_child_dfs[par])) --sp;
        }
        if (static_cast<int>(sm_ch_cnt[r]) >= 2) {
            ts.save_slot[b] = static_cast<int8_t>(sp);
            sm_node_slot[b] = static_cast<int8_t>(sp);
            ++sp;
        } else {
            ts.save_slot[b] = -1;
        }
    }
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_tree_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, int32_t pred_vocab, int32_t succ_vocab,
                     DeviceParams* __restrict__ params, int top_k, int rank, float post_softcap,
                     uint32_t zero_opaque) {
    constexpr int k_nodes = seppia::kernels::k_max_tree_nodes;
    constexpr int k_evict_nodes = 5;
    constexpr int k_slots = k_nodes - 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[16];
    __shared__ float sm_cand_prob[k_nodes][16];
    __shared__ float sm_cand_true_prob[k_nodes][16];
    __shared__ uint8_t sm_cand_used[k_nodes][16];
    __shared__ int32_t sm_raw_tok[k_nodes];
    __shared__ float sm_raw_prob[k_nodes];
    __shared__ float sm_true_prob[k_nodes];
    __shared__ int8_t sm_raw_par[k_nodes];
    __shared__ int8_t sm_raw_dep[k_nodes];
    __shared__ int8_t sm_raw_nch[k_nodes];
    __shared__ int8_t sm_raw_on_suf[k_nodes];
    __shared__ int8_t sm_suf_slot[k_nodes];
    __shared__ int8_t sm_suf_inj[k_nodes];
    __shared__ float sm_wbest_p[4];
    __shared__ int sm_wbest_i[4];
    __shared__ int sm_expand_u;
    __shared__ int8_t sm_ch[k_nodes][k_nodes];
    __shared__ int8_t sm_ch_cnt[k_nodes];
    __shared__ int8_t sm_stk[k_nodes];
    __shared__ int8_t sm_raw_to_dfs[k_nodes];
    __shared__ int8_t sm_dfs_to_raw[k_nodes];
    __shared__ int8_t sm_anc[k_nodes][k_nodes];
    __shared__ int8_t sm_node_slot[k_nodes];
    __shared__ int8_t sm_last_child_dfs[k_nodes];

    pdl_wait_fenced(zero_opaque);
    const float raw_temp = pdl_ldg_dep_f32(&params->temperature);
    const float tree_temp = pdl_ldg_dep_f32(&params->tree_temp);
    const float depth_decay = pdl_ldg_dep_f32(&params->tree_depth_decay);
    const int max_width = min(top_k, max(1, static_cast<int>(pdl_ldg_dep_i32(&params->tree_max_width))));
    const int suf_ml = pdl_ldg_dep_i32(&params->suffix_hint.match_len);
    const int suf_cnt = pdl_ldg_dep_i32(&params->suffix_hint.count);

    if (tree_temp <= 0.0f || max_width <= 1) {
        if (tid == 0) {
            const int32_t anchor = params->block_ids[0];
            sm_raw_tok[0] = anchor;
            seppia::kernels::TreeSpec& ts = params->tree_spec;
            seppia::kernels::TreeSpec& ts5 = params->tree_spec_5;
            ts.num_nodes = k_nodes;
            ts5.num_nodes = k_evict_nodes;
            ts.tokens[0] = anchor;
            ts5.tokens[0] = anchor;
#pragma unroll
            for (int b = 0; b < k_nodes; ++b) {
                ts.parent[b] = static_cast<int8_t>(b - 1);
                ts.depth[b] = static_cast<int8_t>(b);
                ts.load_slot[b] = -1;
                ts.save_slot[b] = -1;
                ts.gdn_anc[b][0] = static_cast<int8_t>(b - 3);
                ts.gdn_anc[b][1] = static_cast<int8_t>(b - 2);
                ts.gdn_anc[b][2] = static_cast<int8_t>(b - 1);
                ts.ple_anc[b][0] = static_cast<int8_t>(b - 9);
                ts.ple_anc[b][1] = static_cast<int8_t>(b - 6);
                ts.ple_anc[b][2] = static_cast<int8_t>(b - 3);
                ts.attn_mask[b] = static_cast<uint8_t>((1u << (b + 1)) - 1u);
                ts.child_mask[b] = (b + 1 < k_nodes) ? static_cast<uint8_t>(1u << (b + 1)) : uint8_t{0};

                ts5.parent[b] = (b < k_evict_nodes) ? static_cast<int8_t>(b - 1) : int8_t{-1};
                ts5.depth[b] = (b < k_evict_nodes) ? static_cast<int8_t>(b) : int8_t{0};
                ts5.load_slot[b] = -1;
                ts5.save_slot[b] = -1;
                ts5.gdn_anc[b][0] = static_cast<int8_t>(b - 3);
                ts5.gdn_anc[b][1] = static_cast<int8_t>(b - 2);
                ts5.gdn_anc[b][2] = static_cast<int8_t>(b - 1);
                ts5.ple_anc[b][0] = static_cast<int8_t>(b - 9);
                ts5.ple_anc[b][1] = static_cast<int8_t>(b - 6);
                ts5.ple_anc[b][2] = static_cast<int8_t>(b - 3);
                ts5.attn_mask[b] =
                    (b < k_evict_nodes) ? static_cast<uint8_t>((1u << (b + 1)) - 1u) : uint8_t{0};
                ts5.child_mask[b] =
                    (b + 1 < k_evict_nodes) ? static_cast<uint8_t>(1u << (b + 1)) : uint8_t{0};
            }
            params->tree_meta.exp_tokens_5 = static_cast<float>(k_evict_nodes);
            params->tree_meta.exp_tokens_8 = static_cast<float>(k_nodes);
            params->tree_meta.depth7_prob = 0.0f;
            params->tree_meta.spine_len = 0;
            params->draft_count = k_slots;
        }
        __syncthreads();
        for (int s = 0; s < k_slots; ++s) {
            const int32_t pred_tok = sm_raw_tok[s];
            const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                     rank, tid, sm_ph);
            __syncthreads();
            if (warp < top_k) {
                const std::size_t c_idx = static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                                          static_cast<std::size_t>(warp);
                const float dot = dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph,
                                                     pdl_ldg_dep_i32(cand_ids + c_idx), succ_vocab,
                                                     rank, lane);
                if (lane == 0) {
                    float sc = pdl_ldg_dep_f32(unary_logits + c_idx) + dot;
                    if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                    sm_scores[warp] = sc;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int best_c = 0;
                float best_v = sm_scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (sm_scores[k] > best_v) {
                        best_v = sm_scores[k];
                        best_c = k;
                    }
                }
                const int32_t chosen =
                    cand_ids[static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) + best_c];
                sm_raw_tok[s + 1] = chosen;
                params->tree_spec.tokens[s + 1] = chosen;
                if (s + 1 < k_evict_nodes) params->tree_spec_5.tokens[s + 1] = chosen;
                params->draft_tokens[s] = chosen;
            }
            __syncthreads();
        }
        return;
    }

    if (tid == 0) {
        sm_raw_tok[0] = params->block_ids[0];
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_raw_on_suf[0] = (suf_ml >= 6 && suf_cnt > 0) ? 1 : 0;
        sm_expand_u = 0;
#pragma unroll
        for (int i = 0; i < k_nodes; ++i) {
            sm_suf_slot[i] = -1;
            sm_suf_inj[i] = 0;
        }
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float inv_t_raw = (raw_temp > 0.0f) ? (1.0f / fmaxf(raw_temp, 1e-6f)) : 1.0f;

    for (int step = 0; step < k_slots; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off = static_cast<std::size_t>(s) * static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                     rank, tid, sm_ph);
            __syncthreads();

            if (warp < top_k) {
                const std::size_t c_idx = static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                                          static_cast<std::size_t>(warp);
                const float dot = dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph,
                                                     pdl_ldg_dep_i32(cand_ids + c_idx), succ_vocab,
                                                     rank, lane);
                if (lane == 0) {
                    float sc = pdl_ldg_dep_f32(unary_logits + c_idx) + dot;
                    if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                    sm_scores[warp] = sc;
                }
            }
            __syncthreads();

            const bool on_suf = (sm_raw_on_suf[u] != 0) && (suf_ml >= 6) && (s < suf_cnt);
            if (on_suf && tid == 0) {
                const int32_t st = params->suffix_hint.tokens[s];
                const std::size_t c_base =
                    static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k);
                int hit = -1;
                for (int k = 0; k < top_k; ++k) {
                    if (cand_ids[c_base + static_cast<std::size_t>(k)] == st) {
                        hit = k;
                        break;
                    }
                }
                if (hit >= 0) {
                    sm_scores[hit] += 0.35f * static_cast<float>(suf_ml - 5);
                    sm_suf_slot[u] = static_cast<int8_t>(hit);
                    sm_suf_inj[u] = 0;
                } else {
                    int kmin = 0;
                    float vmin = sm_scores[0];
                    for (int k = 1; k < top_k; ++k) {
                        if (sm_scores[k] < vmin) {
                            vmin = sm_scores[k];
                            kmin = k;
                        }
                    }
                    sm_suf_slot[u] = static_cast<int8_t>(kmin);
                    sm_suf_inj[u] = 1;
                }
            }
            __syncthreads();

            if (tid < 16) {
                const bool valid_k = tid < top_k;
                const float sc = valid_k ? sm_scores[tid] : -INFINITY;
                float mx = sc;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFu, mx, off));
                }
                const float e = valid_k ? __expf((sc - mx) * inv_t) : 0.0f;
                const float e_raw = valid_k ? __expf((sc - mx) * inv_t_raw) : 0.0f;
                float sum_e = e;
                float sum_e_raw = e_raw;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(0xFFFFu, sum_e, off);
                    sum_e_raw += __shfl_xor_sync(0xFFFFu, sum_e_raw, off);
                }
                float prob = e * ((sm_raw_prob[u] * depth_decay) / fmaxf(sum_e, 1e-30f));
                float true_prob = sm_true_prob[u] * (e_raw / fmaxf(sum_e_raw, 1e-30f));
                if (on_suf && sm_suf_inj[u] != 0 && tid == static_cast<int>(sm_suf_slot[u])) {
                    const float p_cond =
                        (u == 0) ? fminf(0.50f, 0.08f * static_cast<float>(suf_ml - 4)) : 0.80f;
                    prob = sm_raw_prob[u] * p_cond;
                    true_prob = sm_true_prob[u] * p_cond;
                }
                sm_cand_prob[u][tid] = prob;
                sm_cand_true_prob[u][tid] = true_prob;
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        if (tid < 128) {
            const int ui = tid >> 4;
            const int k = tid & 15;
            float p = (ui <= step && sm_raw_dep[ui] < k_slots && sm_raw_nch[ui] < max_width &&
                       sm_cand_used[ui][k] == 0)
                          ? sm_cand_prob[ui][k]
                          : -1.0f;
            int idx = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (op > p || (op == p && oi < idx)) {
                    p = op;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sm_wbest_p[warp] = p;
                sm_wbest_i[warp] = idx;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            const int best_u = best_idx >> 4;
            const int best_c = best_idx & 15;
            const int v = step + 1;
            const int s_par = static_cast<int>(sm_raw_dep[best_u]);
            sm_cand_used[best_u][best_c] = 1;
            sm_raw_nch[best_u]++;
            const bool picked_suf =
                (sm_raw_on_suf[best_u] != 0) && (best_c == static_cast<int>(sm_suf_slot[best_u]));
            sm_raw_tok[v] = (picked_suf && sm_suf_inj[best_u] != 0)
                                ? params->suffix_hint.tokens[s_par]
                                : cand_ids[static_cast<std::size_t>(s_par) *
                                               static_cast<std::size_t>(top_k) +
                                           static_cast<std::size_t>(best_c)];
            sm_raw_par[v] = static_cast<int8_t>(best_u);
            sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
            sm_raw_nch[v] = 0;
            sm_raw_prob[v] = best_p;
            sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
            sm_raw_on_suf[v] = picked_suf ? 1 : 0;
            sm_expand_u = (sm_raw_dep[v] < k_slots && step < k_slots - 1) ? v : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        pack_dfs_tree_spec<k_nodes>(k_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch, sm_ch_cnt,
                                    sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc, sm_node_slot,
                                    sm_last_child_dfs, params->tree_spec, params->draft_tokens);
        pack_dfs_tree_spec<k_nodes>(k_evict_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch,
                                    sm_ch_cnt, sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc,
                                    sm_node_slot, sm_last_child_dfs, params->tree_spec_5, nullptr);

        float e5 = 1.0f;
#pragma unroll
        for (int r = 1; r < k_evict_nodes; ++r) e5 += sm_true_prob[r];
        float e8 = e5;
#pragma unroll
        for (int r = k_evict_nodes; r < k_nodes; ++r) e8 += sm_true_prob[r];

        constexpr int k_min_cascade_depth = 5;
        int best_leaf = -1;
        int best_depth = 0;
        float best_leaf_prob = 0.0f;
        for (int r = 1; r < k_nodes; ++r) {
            const int dep = static_cast<int>(sm_raw_dep[r]);
            if (dep < k_min_cascade_depth) continue;
            const float p = sm_true_prob[r];
            const bool better_high = (p >= 0.35f && best_leaf_prob < 0.35f);
            const bool both_high = (p >= 0.35f && best_leaf_prob >= 0.35f);
            const bool deeper = (dep > best_depth);
            if (best_leaf < 0 || better_high ||
                (both_high && (deeper || (dep == best_depth && p > best_leaf_prob))) ||
                (!both_high && best_leaf_prob < 0.35f &&
                 (deeper || (dep == best_depth && p > best_leaf_prob)))) {
                best_leaf = r;
                best_depth = dep;
                best_leaf_prob = p;
            }
        }
        params->tree_meta.exp_tokens_5 = e5;
        params->tree_meta.exp_tokens_8 = e8;
        params->tree_meta.depth7_prob = best_leaf_prob;
        if (best_leaf >= 0) {
            params->tree_meta.spine_len = best_depth + 1;
            float spine_e = 0.0f;
            int cur = best_leaf;
            for (int d = best_depth; d >= 0; --d) {
                params->tree_meta.spine_tokens[d] = sm_raw_tok[cur];
                spine_e += sm_true_prob[cur];
                cur = static_cast<int>(sm_raw_par[cur]);
            }
            params->tree_meta.exp_spine = spine_e;
        } else {
            params->tree_meta.spine_len = 0;
            params->tree_meta.exp_spine = 0.0f;
        }
        params->draft_count = k_slots;
    }
    pdl_launch_dependents();
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_walk_segs_kernel(const int32_t* __restrict__ cand_ids,
                          const float* __restrict__ unary_logits,
                          const __nv_bfloat16* __restrict__ h_sel,
                          const void* __restrict__ pred_data,
                          const void* __restrict__ pred_scales,
                          const void* __restrict__ succ_data,
                          const void* __restrict__ succ_scales, int32_t pred_vocab,
                          int32_t succ_vocab, BatchDeviceParams* __restrict__ params,
                          int draft_slots_per_req, int top_k, int rank, float post_softcap,
                          uint32_t zero_opaque) {
    constexpr int k_warps = 16;
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;

    pdl_wait_fenced(zero_opaque);
    if (tid == 0) sm_pred_tok = pdl_ldg_dep_i32(&params->in.anchor_tokens[bi]);

    int32_t* tok_out = params->out.draft_tokens + bi * k_max_block_size;
    float* conf_out = params->out.draft_confidences + bi * k_max_block_size;
    const float temperature = pdl_ldg_dep_f32(&params->in.temperatures[bi]);
    const float inv_t = (temperature > 0.0f) ? (1.0f / fmaxf(temperature, 1e-6f)) : 1.0f;
    const bool use_gumbel = (params->in.has_gumbel[bi] != 0u) && (temperature > 0.0f);
    const unsigned long long seed = static_cast<unsigned long long>(params->in.rng_seeds[bi]);
    const unsigned long long counter0 = static_cast<unsigned long long>(params->in.rng_counters[bi]);
    const int eff_k = top_k;

    for (int s = 0; s < draft_slots_per_req; ++s) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const int global_row = bi * draft_slots_per_req + s;
        const std::size_t h_off = static_cast<std::size_t>(global_row) * static_cast<std::size_t>(rank);
        load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off, rank,
                                 tid, sm_ph);
        __syncthreads();

        const std::size_t c_base =
            static_cast<std::size_t>(global_row) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += k_warps) {
            const int32_t cand_tok = pdl_ldg_dep_i32(cand_ids + c_base + static_cast<std::size_t>(c));
            const float dot =
                dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph, cand_tok, succ_vocab, rank, lane);
            if (lane == 0) {
                float sc = pdl_ldg_dep_f32(unary_logits + c_base + static_cast<std::size_t>(c)) + dot;
                if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                sm_scores[c] = sc;
            }
        }
        __syncthreads();

        if (warp == 0) {
            const bool active_c = (lane < eff_k);
            const float val = active_c ? sm_scores[lane] : -INFINITY;
            const int32_t my_tok = active_c ? cand_ids[c_base + static_cast<std::size_t>(lane)] : 0;
            int best_idx = 0;
            float best_val = -INFINITY;
            const bool any_nan = warp_argmax_scores(sm_scores, eff_k, lane, val, best_val, best_idx);
            const float p = active_c ? expf((val - best_val) * inv_t) : 0.0f;
            const float sum_p = warp_reduce_sum(p);
            int chosen_idx = best_idx;
            if (use_gumbel && !any_nan) {
                const float g =
                    active_c ? seppia::kernels::head::detail::gumbel(
                                   seed, counter0 + static_cast<unsigned long long>(s), 0u,
                                   static_cast<uint32_t>(my_tok))
                             : -INFINITY;
                float g_val = active_c ? __fadd_rn(val * inv_t, g) : -INFINITY;
                int g_idx = lane;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, g_val, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, g_idx, off);
                    if (ov > g_val || (ov == g_val && oi < g_idx)) {
                        g_val = ov;
                        g_idx = oi;
                    }
                }
                chosen_idx = g_idx;
            }
            if (lane == 0) {
                const float max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(chosen_idx)];
                tok_out[s] = chosen;
                conf_out[s] = max_prob;
                sm_pred_tok = chosen;
            }
        }
    }

    pdl_launch_dependents();
    if (tid == 0) params->out.draft_counts[bi] = draft_slots_per_req;
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(512, 1)
selector_tree_slots_kernel(const int32_t* __restrict__ cand_ids,
                           const float* __restrict__ unary_logits,
                           const __nv_bfloat16* __restrict__ h_sel,
                           const void* __restrict__ pred_data,
                           const void* __restrict__ pred_scales,
                           const void* __restrict__ succ_data,
                           const void* __restrict__ succ_scales, int32_t pred_vocab,
                           int32_t succ_vocab, BatchDeviceParams* __restrict__ params,
                           int draft_slots_per_req, int top_k, int rank, float post_softcap,
                           uint32_t zero_opaque) {
    constexpr int k_nodes = seppia::kernels::k_max_tree_nodes;
    const int bi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_slots = draft_slots_per_req;
    const int num_nodes = k_slots + 1;

    __shared__ __align__(16) float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[16];
    __shared__ float sm_cand_prob[k_nodes][16];
    __shared__ float sm_cand_true_prob[k_nodes][16];
    __shared__ uint8_t sm_cand_used[k_nodes][16];
    __shared__ int32_t sm_raw_tok[k_nodes];
    __shared__ float sm_raw_prob[k_nodes];
    __shared__ float sm_true_prob[k_nodes];
    __shared__ int8_t sm_raw_par[k_nodes];
    __shared__ int8_t sm_raw_dep[k_nodes];
    __shared__ int8_t sm_raw_nch[k_nodes];
    __shared__ float sm_wbest_p[4];
    __shared__ int sm_wbest_i[4];
    __shared__ int sm_expand_u;
    __shared__ int8_t sm_ch[k_nodes][k_nodes];
    __shared__ int8_t sm_ch_cnt[k_nodes];
    __shared__ int8_t sm_stk[k_nodes];
    __shared__ int8_t sm_raw_to_dfs[k_nodes];
    __shared__ int8_t sm_dfs_to_raw[k_nodes];
    __shared__ int8_t sm_anc[k_nodes][k_nodes];
    __shared__ int8_t sm_node_slot[k_nodes];
    __shared__ int8_t sm_last_child_dfs[k_nodes];

    pdl_wait_fenced(zero_opaque);
    const float raw_temp = pdl_ldg_dep_f32(&params->in.temperatures[bi]);
    const float tree_temp = (raw_temp <= 0.0f) ? 1.25f : 1.60f;
    constexpr float k_depth_decay = 0.95f;
    const int max_width = min(top_k, 4);

    if (tid == 0) {
        sm_raw_tok[0] = pdl_ldg_dep_i32(&params->in.anchor_tokens[bi]);
        sm_raw_par[0] = -1;
        sm_raw_dep[0] = 0;
        sm_raw_nch[0] = 0;
        sm_raw_prob[0] = 1.0f;
        sm_true_prob[0] = 1.0f;
        sm_expand_u = 0;
    }
    __syncthreads();

    const float inv_t = 1.0f / tree_temp;
    const float inv_t_raw = (raw_temp > 0.0f) ? (1.0f / fmaxf(raw_temp, 1e-6f)) : 1.0f;
    const std::size_t slot_c_base =
        static_cast<std::size_t>(bi * k_slots) * static_cast<std::size_t>(top_k);
    const std::size_t slot_h_base =
        static_cast<std::size_t>(bi * k_slots) * static_cast<std::size_t>(rank);

    for (int step = 0; step < k_slots; ++step) {
        const int u = sm_expand_u;
        if (u >= 0) {
            const int s = static_cast<int>(sm_raw_dep[u]);
            const int32_t pred_tok = sm_raw_tok[u];
            const std::size_t h_off = slot_h_base + static_cast<std::size_t>(s) *
                                                        static_cast<std::size_t>(rank);
            load_pred_h_to_smem<Fmt>(pred_data, pred_scales, h_sel, pred_tok, pred_vocab, h_off,
                                     rank, tid, sm_ph);
            __syncthreads();

            if (warp < top_k) {
                const std::size_t c_idx =
                    slot_c_base + static_cast<std::size_t>(s) * static_cast<std::size_t>(top_k) +
                    static_cast<std::size_t>(warp);
                const float dot = dot_succ_warp<Fmt>(succ_data, succ_scales, sm_ph,
                                                     pdl_ldg_dep_i32(cand_ids + c_idx), succ_vocab,
                                                     rank, lane);
                if (lane == 0) {
                    float sc = pdl_ldg_dep_f32(unary_logits + c_idx) + dot;
                    if (post_softcap > 0.0f) sc = post_softcap * tanhf(sc / post_softcap);
                    sm_scores[warp] = sc;
                }
            }
            __syncthreads();

            if (tid < 16) {
                const bool valid_k = tid < top_k;
                const float sc = valid_k ? sm_scores[tid] : -INFINITY;
                float mx = sc;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFu, mx, off));
                }
                const float e = valid_k ? __expf((sc - mx) * inv_t) : 0.0f;
                const float e_raw = valid_k ? __expf((sc - mx) * inv_t_raw) : 0.0f;
                float sum_e = e;
                float sum_e_raw = e_raw;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sum_e += __shfl_xor_sync(0xFFFFu, sum_e, off);
                    sum_e_raw += __shfl_xor_sync(0xFFFFu, sum_e_raw, off);
                }
                sm_cand_prob[u][tid] =
                    e * ((sm_raw_prob[u] * k_depth_decay) / fmaxf(sum_e, 1e-30f));
                sm_cand_true_prob[u][tid] = sm_true_prob[u] * (e_raw / fmaxf(sum_e_raw, 1e-30f));
                sm_cand_used[u][tid] = valid_k ? uint8_t{0} : uint8_t{1};
            }
            __syncthreads();
        }

        if (tid < 128) {
            const int ui = tid >> 4;
            const int k = tid & 15;
            float p = (ui <= step && sm_raw_dep[ui] < k_slots && sm_raw_nch[ui] < max_width &&
                       sm_cand_used[ui][k] == 0)
                          ? sm_cand_prob[ui][k]
                          : -1.0f;
            int idx = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
                if (op > p || (op == p && oi < idx)) {
                    p = op;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sm_wbest_p[warp] = p;
                sm_wbest_i[warp] = idx;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_p = sm_wbest_p[0];
            int best_idx = sm_wbest_i[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (sm_wbest_p[w] > best_p ||
                    (sm_wbest_p[w] == best_p && sm_wbest_i[w] < best_idx)) {
                    best_p = sm_wbest_p[w];
                    best_idx = sm_wbest_i[w];
                }
            }
            const int best_u = best_idx >> 4;
            const int best_c = best_idx & 15;
            const int v = step + 1;
            const int s_par = static_cast<int>(sm_raw_dep[best_u]);
            sm_cand_used[best_u][best_c] = 1;
            sm_raw_nch[best_u]++;
            sm_raw_tok[v] = cand_ids[slot_c_base +
                                     static_cast<std::size_t>(s_par) *
                                         static_cast<std::size_t>(top_k) +
                                     static_cast<std::size_t>(best_c)];
            sm_raw_par[v] = static_cast<int8_t>(best_u);
            sm_raw_dep[v] = static_cast<int8_t>(s_par + 1);
            sm_raw_nch[v] = 0;
            sm_raw_prob[v] = best_p;
            sm_true_prob[v] = sm_cand_true_prob[best_u][best_c];
            sm_expand_u = (sm_raw_dep[v] < k_slots && step < k_slots - 1) ? v : -1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t* tok_out = params->out.draft_tokens + bi * k_max_block_size;
        float* conf_out = params->out.draft_confidences + bi * k_max_block_size;
        pack_dfs_tree_spec<k_nodes>(num_nodes, sm_raw_tok, sm_raw_par, sm_raw_dep, sm_ch, sm_ch_cnt,
                                    sm_stk, sm_raw_to_dfs, sm_dfs_to_raw, sm_anc, sm_node_slot,
                                    sm_last_child_dfs, params->out.slot_trees[bi], tok_out);
        for (int s = 0; s < k_slots; ++s) {
            conf_out[s] = sm_true_prob[static_cast<int>(sm_dfs_to_raw[s + 1])];
        }
        params->out.draft_counts[bi] = k_slots;
    }
    pdl_launch_dependents();
}

template <int SplitK, int MBlocks>
void launch_int4_gemv_split(dim3 grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                            const uint16_t* sc, int rows, int cols, __nv_bfloat16* out,
                            bool is_g32, bool add_to_out, Stream stream) {
    const bool pdl = pdl_device_enabled();
    const dim3 block(static_cast<unsigned>(SplitK * 32));
    if (is_g32) {
        if (add_to_out) {
            CUDA_CHECK(pdl_launch(int4_g32_gemv_bf16_kernel<SplitK, true, MBlocks>, grid, block, 0,
                                  stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
        } else {
            CUDA_CHECK(pdl_launch(int4_g32_gemv_bf16_kernel<SplitK, false, MBlocks>, grid, block, 0,
                                  stream, pdl, x, m, qw, sc, rows, cols, out, 0u));
        }
    } else if (add_to_out) {
        CUDA_CHECK(pdl_launch(int4_gemv_bf16_kernel<SplitK, true, MBlocks>, grid, block, 0, stream,
                              pdl, x, m, qw, sc, rows, cols, out, 0u));
    } else {
        CUDA_CHECK(pdl_launch(int4_gemv_bf16_kernel<SplitK, false, MBlocks>, grid, block, 0, stream,
                              pdl, x, m, qw, sc, rows, cols, out, 0u));
    }
}

template <int MBlocks>
void dispatch_int4_gemv_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, bool add_to_out, Stream stream) {
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if (w.rows <= 2560 && num_groups == 16) {
        launch_int4_gemv_split<16, MBlocks>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                            add_to_out, stream);
    } else if (w.rows <= 2560 && num_groups >= 8) {
        launch_int4_gemv_split<8, MBlocks>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                           add_to_out, stream);
    } else {
        launch_int4_gemv_split<4, MBlocks>(grid, x, m, qw, sc, w.rows, w.cols, out, is_g32,
                                           add_to_out, stream);
    }
}

template <int SplitK, int MBlocks>
void launch_int4_swiglu_split(dim3 grid, const __nv_bfloat16* x, int m, const uint32_t* qw,
                              const uint16_t* sc, int inter, int cols, __nv_bfloat16* out,
                              bool is_g32, Stream stream) {
    const bool pdl = pdl_device_enabled();
    const dim3 block(static_cast<unsigned>(2 * SplitK * 32));
    if (is_g32) {
        CUDA_CHECK(pdl_launch(int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, true>, grid, block, 0,
                              stream, pdl, x, m, qw, sc, inter, cols, out, 0u));
    } else {
        CUDA_CHECK(pdl_launch(int4_gemv_swiglu_bf16_kernel<SplitK, MBlocks, false>, grid, block, 0,
                              stream, pdl, x, m, qw, sc, inter, cols, out, 0u));
    }
}

template <int MBlocks>
void dispatch_int4_swiglu_mb(const __nv_bfloat16* x, int m, const weights::Dense& w,
                             __nv_bfloat16* out, Stream stream) {
    const int inter = w.rows >> 1;
    const unsigned gy = static_cast<unsigned>((m + MBlocks * 8 - 1) / (MBlocks * 8));
    const dim3 grid(static_cast<unsigned>((inter + 15) / 16), gy);
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const int num_groups = w.cols >> 7;
    const bool is_g32 = (w.group_elems == 32);
    if (inter <= 2560 && num_groups >= 8) {
        launch_int4_swiglu_split<8, MBlocks>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                             stream);
    } else {
        launch_int4_swiglu_split<4, MBlocks>(grid, x, m, qw, sc, inter, w.cols, out, is_g32,
                                             stream);
    }
}

bool supports_compact_q4_head_base(const weights::Dense& w) noexcept {
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 32) != 0) return false;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return seppia::kernels::dense::s8tc_supports_format(w.format);
    }
    if (w.layout != weights::DenseLayout::row_major) return false;
    using F = weights::DenseFormat;
    switch (w.format) {
        case F::bf16:
            return true;
        case F::fp8:
        case F::int8:
        case F::mxfp8:
        case F::mxfp8_block32:
        case F::fp8_block:
        case F::nvfp4:
            return w.scales != nullptr || w.data == nullptr;
        case F::int4:
            return w.group_elems == 128 && (w.cols % 128) == 0 &&
                   (w.scales != nullptr || w.data == nullptr);
        case F::q4_0:
        case F::q4_1:
        case F::q5_0:
        case F::q5_1:
        case F::q8_0:
        case F::iq4_nl:
        case F::mxfp4:
        case F::q2_0:
            return true;
        case F::q2_k:
        case F::q3_k:
        case F::q4_k:
        case F::q5_k:
        case F::q6_k:
        case F::iq4_xs:
        case F::iq1_s:
        case F::iq1_m:
        case F::iq2_xxs:
        case F::iq2_xs:
        case F::iq2_s:
        case F::iq3_xxs:
        case F::iq3_s:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

template <weights::DenseFormat Fmt>
void launch_repack_row_major_fmt(const weights::Dense& w, int max_rows, Q4BlockTile* dst,
                                 dim3 grid, Stream stream) {
    repack_row_major_to_q4_tiles_kernel<Fmt><<<grid, 128, 0, stream>>>(w, max_rows, dst);
}

template <weights::DenseFormat Fmt>
void launch_repack_s8tc_fmt(const weights::Dense& w, int max_rows, Q4BlockTile* dst, dim3 grid,
                            Stream stream) {
    repack_s8tc_to_q4_tiles_kernel<Fmt><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), max_rows, w.cols, dst);
}

template <weights::DenseFormat Fmt>
void launch_q4_hot_tail_row_major_fmt(const weights::Dense& hot_w, const __nv_bfloat16* x, int m,
                                      int total_vocab, int top_k, float* stage_vals,
                                      int32_t* stage_ids, int start_row, int chunk_offset,
                                      int total_chunks, dim3 grid, Stream stream) {
    CUDA_CHECK(pdl_launch(q4_hot_tail_row_major_kernel<Fmt>, grid, dim3(128), 0, stream,
                          pdl_device_enabled(), hot_w, x, m, total_vocab, top_k, stage_vals,
                          stage_ids, start_row, chunk_offset, total_chunks, 0u));
}

template <weights::DenseFormat Fmt>
void launch_q4_hot_tail_s8tc_fmt(const weights::Dense& hot_w, const __nv_bfloat16* x, int m,
                                 int total_vocab, int top_k, float* stage_vals,
                                 int32_t* stage_ids, int start_row, int chunk_offset,
                                 int total_chunks, dim3 grid, Stream stream) {
    CUDA_CHECK(pdl_launch(q4_hot_tail_s8tc_kernel<Fmt>, grid, dim3(128), 0, stream,
                          pdl_device_enabled(), static_cast<const uint8_t*>(hot_w.data),
                          hot_w.row_map, hot_w.cols, x, m, total_vocab, top_k, stage_vals,
                          stage_ids, start_row, chunk_offset, total_chunks, 0u));
}

void launch_q4_hot_tail(const __nv_bfloat16* x, int m, int prefix_vocab,
                        const weights::Dense& hot_w, int total_vocab, int top_k, int q4_blocks,
                        int hot_blocks, int total_chunks, float* stage_vals, int32_t* stage_ids,
                        Stream stream) {
    if (hot_blocks <= 0) return;
    const int m_chunks = (m + 7) >> 3;
    const dim3 grid(static_cast<unsigned>(hot_blocks), static_cast<unsigned>(m_chunks));
    using F = weights::DenseFormat;
    if (hot_w.layout == weights::DenseLayout::s8tc_16x32) {
        switch (hot_w.format) {
            case F::q4_0: launch_q4_hot_tail_s8tc_fmt<F::q4_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q5_0: launch_q4_hot_tail_s8tc_fmt<F::q5_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q8_0: launch_q4_hot_tail_s8tc_fmt<F::q8_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q3_k: launch_q4_hot_tail_s8tc_fmt<F::q3_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q4_k: launch_q4_hot_tail_s8tc_fmt<F::q4_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q5_k: launch_q4_hot_tail_s8tc_fmt<F::q5_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::q6_k: launch_q4_hot_tail_s8tc_fmt<F::q6_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq4_nl: launch_q4_hot_tail_s8tc_fmt<F::iq4_nl>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq4_xs: launch_q4_hot_tail_s8tc_fmt<F::iq4_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq3_xxs: launch_q4_hot_tail_s8tc_fmt<F::iq3_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            case F::iq3_s: launch_q4_hot_tail_s8tc_fmt<F::iq3_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::q4_lm_head_topk: unsupported s8tc hot format");
        }
        return;
    }
    switch (hot_w.format) {
        case F::bf16: launch_q4_hot_tail_row_major_fmt<F::bf16>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::fp8: launch_q4_hot_tail_row_major_fmt<F::fp8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int8: launch_q4_hot_tail_row_major_fmt<F::int8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::int4: launch_q4_hot_tail_row_major_fmt<F::int4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp8: launch_q4_hot_tail_row_major_fmt<F::mxfp8>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp8_block32: launch_q4_hot_tail_row_major_fmt<F::mxfp8_block32>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::fp8_block: launch_q4_hot_tail_row_major_fmt<F::fp8_block>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::nvfp4: launch_q4_hot_tail_row_major_fmt<F::nvfp4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_0: launch_q4_hot_tail_row_major_fmt<F::q4_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_1: launch_q4_hot_tail_row_major_fmt<F::q4_1>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_0: launch_q4_hot_tail_row_major_fmt<F::q5_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_1: launch_q4_hot_tail_row_major_fmt<F::q5_1>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q8_0: launch_q4_hot_tail_row_major_fmt<F::q8_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q2_k: launch_q4_hot_tail_row_major_fmt<F::q2_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q3_k: launch_q4_hot_tail_row_major_fmt<F::q3_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q4_k: launch_q4_hot_tail_row_major_fmt<F::q4_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q5_k: launch_q4_hot_tail_row_major_fmt<F::q5_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q6_k: launch_q4_hot_tail_row_major_fmt<F::q6_k>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_nl: launch_q4_hot_tail_row_major_fmt<F::iq4_nl>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq4_xs: launch_q4_hot_tail_row_major_fmt<F::iq4_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::mxfp4: launch_q4_hot_tail_row_major_fmt<F::mxfp4>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::q2_0: launch_q4_hot_tail_row_major_fmt<F::q2_0>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq1_s: launch_q4_hot_tail_row_major_fmt<F::iq1_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq1_m: launch_q4_hot_tail_row_major_fmt<F::iq1_m>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_xxs: launch_q4_hot_tail_row_major_fmt<F::iq2_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_xs: launch_q4_hot_tail_row_major_fmt<F::iq2_xs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq2_s: launch_q4_hot_tail_row_major_fmt<F::iq2_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq3_xxs: launch_q4_hot_tail_row_major_fmt<F::iq3_xxs>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        case F::iq3_s: launch_q4_hot_tail_row_major_fmt<F::iq3_s>(hot_w, x, m, total_vocab, top_k, stage_vals, stage_ids, prefix_vocab, q4_blocks, total_chunks, grid, stream); break;
        default: SEPPIA_CHECK(false, "dflash2::q4_lm_head_topk: unsupported row_major hot format");
    }
}

template <int HeadDim, bool Batched>
void launch_block_attention(dim3 grid, dim3 rgrid, int splits, const __nv_bfloat16* q,
                            const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
                            const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring,
                            const __nv_bfloat16* const* k_rings_dev,
                            const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out,
                            float* split_scratch, int block_size, int q_heads, int kv_heads,
                            const int64_t* prefix_lens_dev, int64_t prefix_len, int ring_slots,
                            int sliding_window, bool is_causal, int q_tiles, Stream stream) {
    const bool pdl = pdl_device_enabled();
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(block_attention_mma_kernel<HeadDim, true, Batched>, grid, dim3(64), 0,
                              stream, pdl, q, k_blk, v_blk, k_ring, v_ring, out, split_scratch,
                              block_size, q_heads, kv_heads, prefix_lens_dev, prefix_len,
                              ring_slots, sliding_window, is_causal, splits, k_rings_dev,
                              v_rings_dev, q_tiles, 0u));
        CUDA_CHECK(pdl_launch(block_attention_reduce_kernel<HeadDim, Batched>, rgrid, dim3(32), 0,
                              stream, pdl, split_scratch, out, block_size, q_heads, splits, 0u));
    } else {
        CUDA_CHECK(pdl_launch(block_attention_mma_kernel<HeadDim, false, Batched>, grid, dim3(64),
                              0, stream, pdl, q, k_blk, v_blk, k_ring, v_ring, out,
                              static_cast<float*>(nullptr), block_size, q_heads, kv_heads,
                              prefix_lens_dev, prefix_len, ring_slots, sliding_window, is_causal, 1,
                              k_rings_dev, v_rings_dev, q_tiles, 0u));
    }
}

template <bool Batched>
void launch_block_attention_checked(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                    const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                                    const __nv_bfloat16* v_ring,
                                    const __nv_bfloat16* const* k_rings_dev,
                                    const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out,
                                    int num_slots, int block_size, int q_heads, int kv_heads,
                                    int head_dim, const int64_t* prefix_lens_dev,
                                    int64_t prefix_len, int ring_slots, int sliding_window,
                                    bool is_causal, Stream stream, float* split_scratch,
                                    std::size_t split_scratch_bytes) {
    if constexpr (Batched) {
        if (num_slots <= 0 || block_size <= 0) return;
    }
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && out != nullptr &&
                     (Batched ? (k_rings_dev != nullptr && v_rings_dev != nullptr &&
                                 prefix_lens_dev != nullptr)
                              : (k_ring != nullptr && v_ring != nullptr)),
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128, "dflash2::block_attention: unsupported head_dim");

    const int gqa = q_heads / kv_heads;
    const int q_tiles = (gqa * block_size + k_attn_q_tile - 1) / k_attn_q_tile;
    const std::size_t need_ws =
        block_attention_scratch_bytes(block_size, q_heads, kv_heads, head_dim, num_slots);
    int splits = (split_scratch != nullptr && split_scratch_bytes >= need_ws && need_ws > 0)
                     ? attn_split_count(block_size, q_heads, kv_heads, num_slots)
                     : 1;
    if constexpr (!Batched) {
        if (splits > 1 && prefix_lens_dev == nullptr) {
            const int64_t ctx_max = (prefix_len > static_cast<int64_t>(ring_slots))
                                        ? static_cast<int64_t>(ring_slots)
                                        : (prefix_len > 0 ? prefix_len : 0);
            const int64_t total_max = ctx_max + static_cast<int64_t>(block_size);
            const int max_useful = static_cast<int>((total_max + k_attn_bc - 1) / k_attn_bc);
            if (max_useful < splits) splits = (max_useful > 1) ? max_useful : 1;
        }
    }
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_slots * q_tiles),
                    static_cast<unsigned>(splits));
    const dim3 rgrid(static_cast<unsigned>(q_heads), static_cast<unsigned>(num_slots * block_size));
    const int q_tiles_arg = Batched ? q_tiles : 1;
    if (head_dim == 128) {
        launch_block_attention<128, Batched>(grid, rgrid, splits, q, k_blk, v_blk, k_ring, v_ring,
                                             k_rings_dev, v_rings_dev, out, split_scratch,
                                             block_size, q_heads, kv_heads, prefix_lens_dev,
                                             prefix_len, ring_slots, sliding_window, is_causal,
                                             q_tiles_arg, stream);
    } else {
        launch_block_attention<64, Batched>(grid, rgrid, splits, q, k_blk, v_blk, k_ring, v_ring,
                                            k_rings_dev, v_rings_dev, out, split_scratch,
                                            block_size, q_heads, kv_heads, prefix_lens_dev,
                                            prefix_len, ring_slots, sliding_window, is_causal,
                                            q_tiles_arg, stream);
    }
}

template <bool Segmented>
void launch_fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                                __nv_bfloat16* v, int total_rows, int block_size, int q_heads,
                                int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                                const int64_t* prefix_lens_dev, int64_t prefix_len,
                                const int64_t* rope_offset_dev, Stream stream) {
    SEPPIA_CHECK(qkv != nullptr && q_norm_w != nullptr && k_norm_w != nullptr && q != nullptr &&
                     k != nullptr && v != nullptr && (!Segmented || prefix_lens_dev != nullptr),
                 "dflash2::fused_qkv_norm_rope: null pointer");
    SEPPIA_CHECK(q_heads > 0 && kv_heads > 0 && rope_theta > 1.0f,
                 "dflash2::fused_qkv_norm_rope: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(total_rows),
                    static_cast<unsigned>(q_heads + 2 * kv_heads));
    const bool pdl = pdl_device_enabled();
    if (head_dim == 128) {
        CUDA_CHECK(pdl_launch(fused_qkv_norm_rope_kernel<128, Segmented>, grid, dim3(32), 0, stream,
                              pdl, qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, prefix_lens_dev, prefix_len,
                              rope_offset_dev, block_size, 0u));
    } else if (head_dim == 64) {
        CUDA_CHECK(pdl_launch(fused_qkv_norm_rope_kernel<64, Segmented>, grid, dim3(32), 0, stream,
                              pdl, qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, prefix_lens_dev, prefix_len,
                              rope_offset_dev, block_size, 0u));
    } else {
        throw std::invalid_argument("dflash2::fused_qkv_norm_rope: unsupported head_dim");
    }
}

template <bool Segmented>
void launch_fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                     __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                                     const BatchCommitRings& rings,
                                     const BatchCommitRings* rings_dev, int total_rows,
                                     int kv_heads, int head_dim, float rms_norm_eps,
                                     float rope_theta, const int64_t* start_pos_dev,
                                     int64_t start_pos, int ring_slots, Stream stream) {
    SEPPIA_CHECK(kv != nullptr && k_norm_w != nullptr &&
                     (Segmented || (k_ring != nullptr && v_ring != nullptr)),
                 "dflash2::fused_kv_norm_rope_store: null pointer");
    SEPPIA_CHECK(kv_heads > 0 && ring_slots > 0 && rope_theta > 1.0f &&
                     (!Segmented || rings_dev != nullptr ||
                      rings.segment_count <= k_max_batch_draft_slots),
                 "dflash2::fused_kv_norm_rope_store: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(total_rows), static_cast<unsigned>(2 * kv_heads));
    const bool pdl = pdl_device_enabled();
    if (head_dim == 128) {
        CUDA_CHECK(pdl_launch(fused_kv_norm_rope_store_kernel<128, Segmented>, grid, dim3(32), 0,
                              stream, pdl, kv, k_norm_w, k_ring, v_ring, rings, rings_dev, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, start_pos_dev, start_pos,
                              ring_slots, 0u));
    } else if (head_dim == 64) {
        CUDA_CHECK(pdl_launch(fused_kv_norm_rope_store_kernel<64, Segmented>, grid, dim3(32), 0,
                              stream, pdl, kv, k_norm_w, k_ring, v_ring, rings, rings_dev, kv_heads,
                              rms_norm_eps, neg_2_log_theta_over_d, start_pos_dev, start_pos,
                              ring_slots, 0u));
    } else {
        throw std::invalid_argument("dflash2::fused_kv_norm_rope_store: unsupported head_dim");
    }
}

template <class Fn>
void dispatch_codebook_fmt(const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                           int rank, Fn&& launch) {
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector: int4 codebooks require group-128 scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int4>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector: int8 codebooks require scales");
        launch(std::integral_constant<CodebookFmt, CodebookFmt::int8>{}, pred_codebook.scales,
               succ_codebook.scales);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        launch(std::integral_constant<CodebookFmt, CodebookFmt::bf16>{}, nullptr, nullptr);
    } else {
        throw std::invalid_argument("dflash2::selector: unsupported codebook format");
    }
}

}

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                Stream stream, int32_t top_k, float top_p, uint64_t seed, float tree_temp,
                float tree_depth_decay, int32_t tree_max_width, SuffixHint suffix_hint,
                int64_t rope_pos_offset, int32_t vocab_size) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, 0, false, prefix_len, rope_pos_offset,
                                            temperature, top_k, top_p, seed, tree_temp,
                                            tree_depth_decay, tree_max_width, suffix_hint,
                                            vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && commit_start_pos >= 0,
                 "dflash2::set_commit_pos: invalid arguments");
    set_commit_pos_kernel<<<1, 32, 0, stream>>>(params_dev, commit_start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        Stream stream, int32_t top_k, float top_p, uint64_t seed, float tree_temp,
                        float tree_depth_decay, int32_t tree_max_width, SuffixHint suffix_hint,
                        int64_t rope_pos_offset, int32_t vocab_size) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size &&
                     commit_start_pos >= 0,
                 "dflash2::set_advance_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, commit_start_pos, true, prefix_len,
                                            rope_pos_offset, temperature, top_k, top_p, seed,
                                            tree_temp, tree_depth_decay, tree_max_width,
                                            suffix_hint, vocab_size);
    CUDA_CHECK(cudaGetLastError());
}

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= k_max_batch_draft_rows && w.format == weights::DenseFormat::int4 &&
           (w.group_elems == 128 || w.group_elems == 32) && w.zeros == nullptr &&
           w.row_map == nullptr && w.rows > 0 && w.cols > 0 && (w.cols % 128) == 0;
}

bool supports_int4_gemv_swiglu(const weights::Dense& w, int m) noexcept {
    return supports_int4_gemv(w, m) && (w.rows % 2) == 0;
}

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g128: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g128: cols must be positive multiple of 128");
    const int total_groups = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_groups + 3) / 4));
    quantize_int4_g128_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                        out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int4_g32(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                       uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g32: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g32: cols must be positive multiple of 128");
    const int total_sg = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_sg + 3) / 4));
    quantize_int4_g32_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                       out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv(w, m), "dflash2::int4_gemv_bf16: unsupported shape or format");
    if (m <= 8) dispatch_int4_gemv_mb<1>(x, m, w, out, add_to_out, stream);
    else if (m <= 16) dispatch_int4_gemv_mb<2>(x, m, w, out, add_to_out, stream);
    else if (m <= 24) dispatch_int4_gemv_mb<3>(x, m, w, out, add_to_out, stream);
    else dispatch_int4_gemv_mb<4>(x, m, w, out, add_to_out, stream);
}

void int4_gemv_swiglu_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w,
                           __nv_bfloat16* out, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_swiglu_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv_swiglu(w, m),
                 "dflash2::int4_gemv_swiglu_bf16: unsupported shape or format");
    if (m <= 8) dispatch_int4_swiglu_mb<1>(x, m, w, out, stream);
    else if (m <= 16) dispatch_int4_swiglu_mb<2>(x, m, w, out, stream);
    else if (m <= 24) dispatch_int4_swiglu_mb<3>(x, m, w, out, stream);
    else dispatch_int4_swiglu_mb<4>(x, m, w, out, stream);
}

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_max_batch_draft_rows && top_k >= 1 && top_k <= k_max_top_k &&
           w.format == weights::DenseFormat::q6_k &&
           (w.layout == weights::DenseLayout::row_major ||
            w.layout == weights::DenseLayout::s8tc_16x32) &&
           w.rows > 0 && w.cols > 0 && (w.cols % 256) == 0 &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u);
}

bool supports_compact_q4_head(const weights::Dense& w) noexcept {
    return w.row_map == nullptr && supports_compact_q4_head_base(w);
}

bool supports_q4_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= k_max_batch_draft_rows && top_k >= 1 && top_k <= k_q4_max_top_k &&
           supports_compact_q4_head_base(w);
}

template <int MM, int Chunks, bool Gather>
void launch_q6k_topk_cpasync_g(dim3 grid, cudaStream_t stream, const uint8_t* w_bytes,
                               const int32_t* row_map, int k, int valid_vocab, int top_k,
                               const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                               int32_t* stage_ids, int start_row = 0, int chunk_offset = 0,
                               int total_chunks = 0) {
    auto fn = q6k_topk_mma_cpasync_kernel<MM, Chunks, Gather, seppia::kernels::l2::Evict::first>;
    static const cudaError_t carve =
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    CUDA_CHECK(carve);
    CUDA_CHECK(pdl_launch(fn, grid, dim3(static_cast<unsigned>(Chunks * 128)), 0, stream,
                          false, w_bytes, row_map, k, valid_vocab, top_k, q8_qs_ws,
                          q8_d_ws, stage_vals, stage_ids, start_row, chunk_offset, total_chunks,
                          0u));
}

template <int MM, int Chunks>
void launch_q6k_topk_cpasync(dim3 grid, cudaStream_t stream, const uint8_t* w_bytes,
                             const int32_t* row_map, int k, int valid_vocab, int top_k,
                             const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                             int32_t* stage_ids, int start_row = 0, int chunk_offset = 0,
                             int total_chunks = 0) {
    if (row_map != nullptr) {
        launch_q6k_topk_cpasync_g<MM, Chunks, true>(grid, stream, w_bytes, row_map, k, valid_vocab,
                                                    top_k, q8_qs_ws, q8_d_ws, stage_vals, stage_ids,
                                                    start_row, chunk_offset, total_chunks);
    } else {
        launch_q6k_topk_cpasync_g<MM, Chunks, false>(grid, stream, w_bytes, nullptr, k, valid_vocab,
                                                     top_k, q8_qs_ws, q8_d_ws, stage_vals,
                                                     stage_ids, start_row, chunk_offset,
                                                     total_chunks);
    }
}

void repack_to_q4_tiles(const weights::Dense& w, int max_rows, void* dst_q4_tiles, Stream stream) {
    SEPPIA_CHECK(w.data != nullptr && dst_q4_tiles != nullptr && supports_compact_q4_head(w) &&
                     max_rows > 0 && max_rows <= w.rows,
                 "dflash2::repack_to_q4_tiles: invalid descriptor");
    const int n_blks = w.cols >> 5;
    const int n_tiles = (max_rows + 15) >> 4;
    const dim3 grid(static_cast<unsigned>((n_tiles * n_blks + 3) / 4));
    auto* dst = static_cast<Q4BlockTile*>(dst_q4_tiles);
    using F = weights::DenseFormat;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        switch (w.format) {
            case F::q4_0: launch_repack_s8tc_fmt<F::q4_0>(w, max_rows, dst, grid, stream); break;
            case F::q5_0: launch_repack_s8tc_fmt<F::q5_0>(w, max_rows, dst, grid, stream); break;
            case F::q8_0: launch_repack_s8tc_fmt<F::q8_0>(w, max_rows, dst, grid, stream); break;
            case F::q3_k: launch_repack_s8tc_fmt<F::q3_k>(w, max_rows, dst, grid, stream); break;
            case F::q4_k: launch_repack_s8tc_fmt<F::q4_k>(w, max_rows, dst, grid, stream); break;
            case F::q5_k: launch_repack_s8tc_fmt<F::q5_k>(w, max_rows, dst, grid, stream); break;
            case F::q6_k: launch_repack_s8tc_fmt<F::q6_k>(w, max_rows, dst, grid, stream); break;
            case F::iq4_nl: launch_repack_s8tc_fmt<F::iq4_nl>(w, max_rows, dst, grid, stream); break;
            case F::iq4_xs: launch_repack_s8tc_fmt<F::iq4_xs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_xxs: launch_repack_s8tc_fmt<F::iq3_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_s: launch_repack_s8tc_fmt<F::iq3_s>(w, max_rows, dst, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::repack_to_q4_tiles: unsupported s8tc format");
        }
    } else {
        switch (w.format) {
            case F::bf16: launch_repack_row_major_fmt<F::bf16>(w, max_rows, dst, grid, stream); break;
            case F::fp8: launch_repack_row_major_fmt<F::fp8>(w, max_rows, dst, grid, stream); break;
            case F::int8: launch_repack_row_major_fmt<F::int8>(w, max_rows, dst, grid, stream); break;
            case F::int4: launch_repack_row_major_fmt<F::int4>(w, max_rows, dst, grid, stream); break;
            case F::mxfp8: launch_repack_row_major_fmt<F::mxfp8>(w, max_rows, dst, grid, stream); break;
            case F::mxfp8_block32: launch_repack_row_major_fmt<F::mxfp8_block32>(w, max_rows, dst, grid, stream); break;
            case F::fp8_block: launch_repack_row_major_fmt<F::fp8_block>(w, max_rows, dst, grid, stream); break;
            case F::nvfp4: launch_repack_row_major_fmt<F::nvfp4>(w, max_rows, dst, grid, stream); break;
            case F::q4_0: launch_repack_row_major_fmt<F::q4_0>(w, max_rows, dst, grid, stream); break;
            case F::q4_1: launch_repack_row_major_fmt<F::q4_1>(w, max_rows, dst, grid, stream); break;
            case F::q5_0: launch_repack_row_major_fmt<F::q5_0>(w, max_rows, dst, grid, stream); break;
            case F::q5_1: launch_repack_row_major_fmt<F::q5_1>(w, max_rows, dst, grid, stream); break;
            case F::q8_0: launch_repack_row_major_fmt<F::q8_0>(w, max_rows, dst, grid, stream); break;
            case F::q2_k: launch_repack_row_major_fmt<F::q2_k>(w, max_rows, dst, grid, stream); break;
            case F::q3_k: launch_repack_row_major_fmt<F::q3_k>(w, max_rows, dst, grid, stream); break;
            case F::q4_k: launch_repack_row_major_fmt<F::q4_k>(w, max_rows, dst, grid, stream); break;
            case F::q5_k: launch_repack_row_major_fmt<F::q5_k>(w, max_rows, dst, grid, stream); break;
            case F::q6_k: launch_repack_row_major_fmt<F::q6_k>(w, max_rows, dst, grid, stream); break;
            case F::iq4_nl: launch_repack_row_major_fmt<F::iq4_nl>(w, max_rows, dst, grid, stream); break;
            case F::iq4_xs: launch_repack_row_major_fmt<F::iq4_xs>(w, max_rows, dst, grid, stream); break;
            case F::mxfp4: launch_repack_row_major_fmt<F::mxfp4>(w, max_rows, dst, grid, stream); break;
            case F::q2_0: launch_repack_row_major_fmt<F::q2_0>(w, max_rows, dst, grid, stream); break;
            case F::iq1_s: launch_repack_row_major_fmt<F::iq1_s>(w, max_rows, dst, grid, stream); break;
            case F::iq1_m: launch_repack_row_major_fmt<F::iq1_m>(w, max_rows, dst, grid, stream); break;
            case F::iq2_xxs: launch_repack_row_major_fmt<F::iq2_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq2_xs: launch_repack_row_major_fmt<F::iq2_xs>(w, max_rows, dst, grid, stream); break;
            case F::iq2_s: launch_repack_row_major_fmt<F::iq2_s>(w, max_rows, dst, grid, stream); break;
            case F::iq3_xxs: launch_repack_row_major_fmt<F::iq3_xxs>(w, max_rows, dst, grid, stream); break;
            case F::iq3_s: launch_repack_row_major_fmt<F::iq3_s>(w, max_rows, dst, grid, stream); break;
            default: SEPPIA_CHECK(false, "dflash2::repack_to_q4_tiles: unsupported row_major format");
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

int dflash2_device_sms() noexcept {
    static std::array<std::atomic<int>, 32> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 128;
    }
    int sms = cache[static_cast<std::size_t>(dev)].load(std::memory_order_relaxed);
    if (sms > 0) return sms;
    int queried = 0;
    if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        queried <= 0) {
        (void)cudaGetLastError();
        queried = 128;
    }
    cache[static_cast<std::size_t>(dev)].store(queried, std::memory_order_relaxed);
    return queried;
}

int pick_q4_wave_blocks(int prefix_vocab, int q4_blocks, int warps) noexcept {
    const int n_tiles = (prefix_vocab + 15) >> 4;
    const int max_useful = std::min(q4_blocks, std::max(1, (n_tiles + warps - 1) / warps));
    const int sms = dflash2_device_sms();
    if (max_useful < sms) return max_useful;
    return (max_useful / sms) * sms;
}

template <int MB>
void launch_q4_topk_ksplit(const Q4BlockTile* q4_tiles, int k, int prefix_vocab, int m, int top_k,
                           const int32_t* q8_qs_ws, const float* q8_d_ws, float* stage_vals,
                           int32_t* stage_ids, int q4_blocks, int total_chunks, Stream stream) {
    const int active_blocks = pick_q4_wave_blocks(prefix_vocab, q4_blocks, 2);
    CUDA_CHECK(pdl_launch(q4_topk_mma_ksplit_kernel<MB>,
                          dim3(static_cast<unsigned>(active_blocks)), dim3(256), 0, stream,
                          pdl_device_enabled(), q4_tiles, k, prefix_vocab, m, top_k, q8_qs_ws,
                          q8_d_ws, stage_vals, stage_ids, q4_blocks, total_chunks, 0u));
}

template <int MM>
void prewarm_topk_m() noexcept {
    (void)cudaFuncSetAttribute(reinterpret_cast<const void*>(s8tc_q6k_hot_tail_topk_kernel<MM>),
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (MM >= 2) {
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                q6k_topk_mma_cpasync_kernel<MM, 1, false, seppia::kernels::l2::Evict::first>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(
            reinterpret_cast<const void*>(
                q6k_topk_mma_cpasync_kernel<MM, 1, true, seppia::kernels::l2::Evict::first>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
}

void prewarm_topk_attributes() {
    static std::once_flag once;
    std::call_once(once, [] {
        prewarm_topk_m<1>();
        prewarm_topk_m<2>();
        prewarm_topk_m<3>();
        prewarm_topk_m<4>();
        prewarm_topk_m<5>();
        prewarm_topk_m<6>();
        prewarm_topk_m<7>();
        prewarm_topk_m<8>();
        (void)cudaGetLastError();
    });
}

void q4_lm_head_topk(const __nv_bfloat16* x, int m, int k, const void* q4_tiles, int prefix_vocab,
                     const weights::Dense& hot_w, int total_vocab, int top_k, int32_t* q8_qs_ws,
                     float* q8_d_ws, float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && q4_tiles != nullptr && hot_w.data != nullptr &&
                     q8_qs_ws != nullptr && q8_d_ws != nullptr && stage_vals != nullptr &&
                     stage_ids != nullptr,
                 "dflash2::q4_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q4_lm_head_topk(hot_w, m, top_k) && k == hot_w.cols &&
                     prefix_vocab > 0 && prefix_vocab <= total_vocab && total_vocab <= hot_w.rows,
                 "dflash2::q4_lm_head_topk: invalid shape");
    const int nblocks = k >> 5;
    const bool pdl = pdl_device_enabled();
    const auto* tiles = static_cast<const Q4BlockTile*>(q4_tiles);
    const int q4_blocks = q4_topk_blocks(prefix_vocab);
    const int hot_blocks = q4_hot_tail_blocks(total_vocab - prefix_vocab);
    const int total_chunks = q4_blocks + hot_blocks;
    for (int m_off = 0; m_off < m; m_off += 32) {
        const int chunk = std::min(32, m - m_off);
        const __nv_bfloat16* x_p = x + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(k);
        int32_t* qs_p = q8_qs_ws + static_cast<std::size_t>(m_off) * nblocks * 8u;
        float* d_p = q8_d_ws + static_cast<std::size_t>(m_off) * nblocks;
        float* sv_p = stage_vals + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        int32_t* si_p = stage_ids + static_cast<std::size_t>(m_off) * total_chunks * top_k;
        const dim3 qgrid(static_cast<unsigned>((chunk * nblocks + 3) / 4));
        CUDA_CHECK(pdl_launch(quantize_x_q8_1_dflash2_kernel<true>, qgrid, dim3(128), 0, stream,
                              pdl, x_p, chunk, k, nblocks, qs_p, d_p, 0u));
        if (chunk <= 8) {
            launch_q4_topk_ksplit<1>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, stream);
        } else if (chunk <= 16) {
            launch_q4_topk_ksplit<2>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, stream);
        } else if (chunk <= 24) {
            launch_q4_topk_ksplit<3>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, stream);
        } else {
            launch_q4_topk_ksplit<4>(tiles, k, prefix_vocab, chunk, top_k, qs_p, d_p, sv_p, si_p,
                                     q4_blocks, total_chunks, stream);
        }
        launch_q4_hot_tail(x_p, chunk, prefix_vocab, hot_w, total_vocab, top_k, q4_blocks,
                           hot_blocks, total_chunks, sv_p, si_p, stream);
    }
}

void q6k_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && q8_qs_ws != nullptr && q8_d_ws != nullptr &&
                     stage_vals != nullptr && stage_ids != nullptr,
                 "dflash2::q6k_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q6k_lm_head_topk(w, m, top_k) && k == w.cols &&
                     valid_vocab >= top_k && valid_vocab <= w.rows,
                 "dflash2::q6k_lm_head_topk: invalid shape or format");
    const int nblocks = k >> 5;
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    const bool pdl = pdl_device_enabled();
    CUDA_CHECK(pdl_launch(quantize_x_q8_1_dflash2_kernel<false>, qgrid, dim3(128), 0, stream, pdl,
                          x, m, k, nblocks, q8_qs_ws, q8_d_ws, 0u));

    const int n_blocks = q6k_topk_blocks(valid_vocab);
    const dim3 grid(static_cast<unsigned>(n_blocks));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(w_bytes) & 15u) == 0u;
    const bool is_s8tc = (w.layout == weights::DenseLayout::s8tc_16x32);
    for (int m_off = 0; m_off < m; m_off += 8) {
        const int chunk = std::min(8, m - m_off);
        const int32_t* qs_p = q8_qs_ws + static_cast<std::size_t>(m_off) * nblocks * 8u;
        const float* d_p = q8_d_ws + static_cast<std::size_t>(m_off) * nblocks;
        float* sv_p = stage_vals + static_cast<std::size_t>(m_off) * n_blocks * top_k;
        int32_t* si_p = stage_ids + static_cast<std::size_t>(m_off) * n_blocks * top_k;
        auto launch = [&](auto mc) {
            constexpr int k_m = std::decay_t<decltype(mc)>::value;
            if (is_s8tc) {
                auto hfn = s8tc_q6k_hot_tail_topk_kernel<k_m>;
                static const cudaError_t hcarve =
                    cudaFuncSetAttribute(hfn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                CUDA_CHECK(hcarve);
                CUDA_CHECK(pdl_launch(
                    hfn, grid, dim3(256), 0, stream, pdl,
                    reinterpret_cast<const seppia::kernels::dense::detail::S8tcTileQ6_K*>(w_bytes),
                    w.row_map, k, valid_vocab, top_k, qs_p, d_p, sv_p, si_p, 0, 0, n_blocks, 0u));
            } else if constexpr (k_m >= 2) {
                if (aligned16) {
                    launch_q6k_topk_cpasync<k_m, 1>(grid, stream, w_bytes, w.row_map, k, valid_vocab,
                                                   top_k, qs_p, d_p, sv_p, si_p);
                } else {
                    CUDA_CHECK(pdl_launch(q6k_topk_mma_kernel<k_m, seppia::kernels::l2::Evict::first>,
                                          grid, dim3(128), 0, stream, pdl, w_bytes, w.row_map, k,
                                          valid_vocab, top_k, qs_p, d_p, sv_p, si_p, 0u));
                }
            } else {
                CUDA_CHECK(pdl_launch(q6k_topk_kernel<k_m, seppia::kernels::l2::Evict::first>, grid,
                                      dim3(256), 0, stream, pdl, w_bytes, w.row_map, k, valid_vocab,
                                      top_k, qs_p, d_p, sv_p, si_p, 0u));
            }
        };
        switch (chunk) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
            default: SEPPIA_CHECK(false, "dflash2::q6k_lm_head_topk: chunk must be in 1..8");
        }
    }
}

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && norm_w != nullptr &&
                     residual != nullptr && h_out != nullptr,
                 "dflash2::grouped_conv_add_norm: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv_add_norm: invalid shape");
    const int num_groups = hidden / group_size;
    CUDA_CHECK(pdl_launch(grouped_conv_add_norm_kernel, dim3(static_cast<unsigned>(tokens)),
                          dim3(256), 0, stream, pdl_device_enabled(), x, delta, base, norm_w,
                          residual, h_out, hidden, block_size, taps, group_size, num_groups,
                          delta_row_stride, delta_side_offset, rms_norm_eps, 0u));
}

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int block_size, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_lens_dev,
                         int64_t prefix_len, Stream stream, int num_slots,
                         const int64_t* rope_offset_dev) {
    if (num_slots <= 0 || block_size <= 0) return;
    if (num_slots > 1) {
        launch_fused_qkv_norm_rope<true>(qkv, q_norm_w, k_norm_w, q, k, v, num_slots * block_size,
                                         block_size, q_heads, kv_heads, head_dim, rms_norm_eps,
                                         rope_theta, prefix_lens_dev, 0, nullptr, stream);
    } else {
        launch_fused_qkv_norm_rope<false>(qkv, q_norm_w, k_norm_w, q, k, v, block_size, 0, q_heads,
                                          kv_heads, head_dim, rms_norm_eps, rope_theta,
                                          prefix_lens_dev, prefix_len, rope_offset_dev, stream);
    }
}

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream) {
    if (tokens <= 0) return;
    const BatchCommitRings empty_rings{};
    launch_fused_kv_norm_rope_store<false>(kv, k_norm_w, k_ring, v_ring, empty_rings, nullptr,
                                           tokens, kv_heads, head_dim, rms_norm_eps, rope_theta,
                                           start_pos_dev, start_pos, ring_slots, stream);
}

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              const BatchCommitRings& rings, int total_rows, int kv_heads,
                              int head_dim, float rms_norm_eps, float rope_theta, int ring_slots,
                              Stream stream) {
    if (total_rows <= 0 || rings.segment_count <= 0) return;
    launch_fused_kv_norm_rope_store<true>(kv, k_norm_w, nullptr, nullptr, rings, nullptr,
                                          total_rows, kv_heads, head_dim, rms_norm_eps, rope_theta,
                                          nullptr, 0, ring_slots, stream);
}

void fused_kv_norm_rope_store_dev(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                                  const BatchCommitRings* rings_dev, int total_rows, int kv_heads,
                                  int head_dim, float rms_norm_eps, float rope_theta,
                                  int ring_slots, Stream stream) {
    if (total_rows <= 0 || rings_dev == nullptr) return;
    const BatchCommitRings empty_rings{};
    launch_fused_kv_norm_rope_store<true>(kv, k_norm_w, nullptr, nullptr, empty_rings, rings_dev,
                                          total_rows, kv_heads, head_dim, rms_norm_eps, rope_theta,
                                          nullptr, 0, ring_slots, stream);
}

void gather_pred_rows_bf16(const __nv_bfloat16* h, __nv_bfloat16* out, int num_slots,
                           int block_size, int hidden, bool shift_label, Stream stream) {
    if (num_slots <= 0 || block_size <= 1) return;
    SEPPIA_CHECK(h != nullptr && out != nullptr && hidden > 0,
                 "dflash2::gather_pred_rows_bf16: invalid arguments");
    const int dst_rows = num_slots * (block_size - 1);
    CUDA_CHECK(pdl_launch(gather_pred_rows_bf16_kernel, dim3(static_cast<unsigned>(dst_rows)),
                          dim3(256), 0, stream, pdl_device_enabled(), h, out, block_size, hidden,
                          shift_label, 0u));
}

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && count >= 0 && count <= k_max_block_size,
                 "dflash2::override_draft_tokens: invalid arguments");
    DraftTokenPack pack{};
    for (int i = 0; i < count; ++i) pack.tokens[i] = host_tokens[i];
    override_draft_tokens_kernel<<<1, 32, 0, stream>>>(params_dev, pack, count);
    CUDA_CHECK(cudaGetLastError());
}

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && out != nullptr,
                 "dflash2::grouped_conv: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv: invalid shape");
    const int num_groups = hidden / group_size;
    const int work = ((hidden & 7) == 0 && (group_size & 7) == 0) ? (hidden >> 3) : hidden;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((work + 255) / 256));
    CUDA_CHECK(pdl_launch(grouped_conv_kernel, grid, dim3(256), 0, stream, pdl_device_enabled(), x,
                          delta, base, out, hidden, block_size, taps, group_size, num_groups,
                          delta_row_stride, delta_side_offset, add_to_out, 0u));
}

std::size_t block_attention_scratch_bytes(int block_size, int q_heads, int kv_heads,
                                        int head_dim, int num_slots) noexcept {
    if (block_size <= 0 || q_heads <= 0 || kv_heads <= 0 || num_slots <= 0 ||
        (q_heads % kv_heads) != 0) {
        return 0;
    }
    const int splits = attn_split_count(block_size, q_heads, kv_heads, num_slots);
    if (splits <= 1) return 0;
    return static_cast<std::size_t>(num_slots) * static_cast<std::size_t>(splits) *
           static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(block_size) *
           static_cast<std::size_t>(head_dim + 4) * sizeof(float);
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream,
                     float* split_scratch, std::size_t split_scratch_bytes) {
    launch_block_attention_checked<false>(q, k_blk, v_blk, k_ring, v_ring, nullptr, nullptr, out, 1,
                                          block_size, q_heads, kv_heads, head_dim, prefix_len_dev,
                                          prefix_len, ring_slots, sliding_window, is_causal, stream,
                                          split_scratch, split_scratch_bytes);
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* const* k_rings_dev,
                     const __nv_bfloat16* const* v_rings_dev, __nv_bfloat16* out, int num_slots,
                     int block_size, int q_heads, int kv_heads, int head_dim,
                     const int64_t* prefix_lens_dev, int ring_slots, int sliding_window,
                     bool is_causal, Stream stream, float* split_scratch,
                     std::size_t split_scratch_bytes) {
    launch_block_attention_checked<true>(q, k_blk, v_blk, nullptr, nullptr, k_rings_dev,
                                         v_rings_dev, out, num_slots, block_size, q_heads, kv_heads,
                                         head_dim, prefix_lens_dev, 0, ring_slots, sliding_window,
                                         is_causal, stream, split_scratch, split_scratch_bytes);
}

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "dflash2::topk_merge: null pointer");
    SEPPIA_CHECK(num_chunks >= 1 && top_k >= 1 && top_k <= k_max_top_k,
                 "dflash2::topk_merge: invalid shape");
    CUDA_CHECK(pdl_launch(topk_stage2_kernel, dim3(static_cast<unsigned>(rows)), dim3(512), 0,
                          stream, pdl_device_enabled(), stage_vals, stage_ids, row_map, num_chunks,
                          top_k, output_multiplier, pre_softcap, cand_ids_out, unary_logits_out,
                          0u));
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "dflash2::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= top_k && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_max_top_k,
                 "dflash2::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    CUDA_CHECK(pdl_launch(topk_stage1_kernel, grid1, dim3(256), 0, stream, pdl_device_enabled(),
                          logits, valid_vocab, row_stride, top_k, stage_vals, stage_ids, 0u));
    topk_merge(stage_vals, stage_ids, rows, k_topk_chunks, top_k, output_multiplier, pre_softcap,
               cand_ids_out, unary_logits_out, stream, row_map);
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, int slots, int top_k, int rank, float post_softcap,
                   int32_t* draft_tokens_out, int32_t* draft_count_out,
                   float* draft_confidences_out, float conf_threshold, Stream stream,
                   const int32_t* top_k_dev, const float* top_p_dev, const uint64_t* seed_dev,
                   int32_t* sparse_ids_out, float* sparse_probs_out, float step_cost_ratio,
                   float c0_ratio) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_walk_kernel<k_fmt>, dim3(1), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k,
                              rank, post_softcap, draft_tokens_out, draft_count_out,
                              draft_confidences_out, conf_threshold, top_k_dev, top_p_dev, seed_dev,
                              sparse_ids_out, sparse_probs_out, step_cost_ratio, c0_ratio, 0u));
    });
}

void selector_tree(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   DeviceParams* params_dev, int slots, int top_k, int rank, float post_softcap,
                   Stream stream) {
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree: null pointer");
    SEPPIA_CHECK(slots == seppia::kernels::k_max_tree_nodes - 1 && top_k >= 1 && top_k <= 16 &&
                     rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_tree_kernel<k_fmt>, dim3(1), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, top_k, rank, post_softcap, 0u));
    });
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   BatchDeviceParams* params_dev, int num_slots, int draft_slots_per_req, int top_k,
                   int rank, float post_softcap, Stream stream) {
    if (num_slots <= 0 || draft_slots_per_req <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(num_slots <= k_max_batch_draft_slots && draft_slots_per_req <= k_max_block_size &&
                     top_k >= 1 && top_k <= k_max_top_k && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_walk_segs_kernel<k_fmt>,
                              dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, draft_slots_per_req, top_k, rank, post_softcap, 0u));
    });
}

void selector_tree_slots(const int32_t* cand_ids, const float* unary_logits,
                         const __nv_bfloat16* h_sel, const weights::Dense& pred_codebook,
                         const weights::Dense& succ_codebook, BatchDeviceParams* params_dev,
                         int num_slots, int draft_slots_per_req, int top_k, int rank,
                         float post_softcap, Stream stream) {
    if (num_slots <= 0 || draft_slots_per_req <= 0) return;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     params_dev != nullptr,
                 "dflash2::selector_tree_slots: null pointer");
    SEPPIA_CHECK(num_slots <= seppia::kernels::k_max_batch_tree_slots &&
                     draft_slots_per_req < seppia::kernels::k_max_tree_nodes && top_k >= 1 &&
                     top_k <= 16 && rank >= 1 && rank <= k_max_selector_rank,
                 "dflash2::selector_tree_slots: invalid shape");
    const bool pdl = pdl_device_enabled();
    dispatch_codebook_fmt(pred_codebook, succ_codebook, rank, [&](auto fmt_tag, const void* ps, const void* ss) {
        constexpr CodebookFmt k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        CUDA_CHECK(pdl_launch(selector_tree_slots_kernel<k_fmt>,
                              dim3(static_cast<unsigned>(num_slots)), dim3(512), 0, stream, pdl,
                              cand_ids, unary_logits, h_sel, pred_codebook.data, ps,
                              succ_codebook.data, ss, pred_codebook.rows, succ_codebook.rows,
                              params_dev, draft_slots_per_req, top_k, rank, post_softcap, 0u));
    });
}

}
