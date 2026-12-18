#pragma once

#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/slot_input.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace seppia::models::hybrid_ops::detail {

struct alignas(16) Bf16x8 {
    __nv_bfloat162 p0;
    __nv_bfloat162 p1;
    __nv_bfloat162 p2;
    __nv_bfloat162 p3;
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16);

__device__ __forceinline__ Bf16x8 u4_to_bf16x8(uint4 u) {
    Bf16x8 v{};
    *reinterpret_cast<uint4*>(&v) = u;
    return v;
}

__device__ __forceinline__ uint4 bf16x8_to_u4(Bf16x8 v) {
    return *reinterpret_cast<const uint4*>(&v);
}

__device__ __forceinline__ Bf16x8 ld_dep_bf16x8(const Bf16x8* p) {
    return u4_to_bf16x8(seppia::kernels::pdl_ldg_dep_u4(p));
}

inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ int32_t pack_q8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return static_cast<int32_t>((static_cast<uint32_t>(q0) & 0xFFu) |
                                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
}

__device__ __forceinline__ void emit_q8_1_lane4(Bf16x8 v, int32_t* dst_qs, float2* dst_ds,
                                                int sub4) {
    const float f0 = __low2float(v.p0), f1 = __high2float(v.p0);
    const float f2 = __low2float(v.p1), f3 = __high2float(v.p1);
    const float f4 = __low2float(v.p2), f5 = __high2float(v.p2);
    const float f6 = __low2float(v.p3), f7 = __high2float(v.p3);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
    const int32_t q4 = qv(f4), q5 = qv(f5), q6 = qv(f6), q7 = qv(f7);
    reinterpret_cast<int2*>(dst_qs)[sub4] =
        make_int2(pack_q8x4(q0, q1, q2, q3), pack_q8x4(q4, q5, q6, q7));
    int32_t qsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    if (sub4 == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ void emit_q8_1_warp32(float xf, int32_t* dst_qs, float2* dst_ds,
                                                 int lane) {
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    int32_t qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ void rope_sincos_cody_waite(int pair, int64_t pos,
                                                       float neg_2_log_theta_over_d, float& s,
                                                       float& c) {
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    seppia::kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
}

template <int k_n_threads>
__device__ __forceinline__ void rmsnorm_neox_rope_head(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst, int head_dim, int rotary_dim, float eps,
    float neg_2_log_theta_over_d, int64_t pos, bool apply_rope, float* smem, float* s_rot,
    uint8_t* __restrict__ dst_fp8 = nullptr, float* __restrict__ dst_fp8_scale = nullptr,
    int8_t* __restrict__ dst_i8 = nullptr, uint16_t* __restrict__ dst_i8_scales = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = (tid < head_dim) ? __bfloat162float(src[tid]) : 0.0f;
    const float inv_rms = rsqrtf(
        seppia::kernels::block_reduce_sum<k_n_threads>(v * v, smem) / static_cast<float>(head_dim) +
        eps);
    const float w = (tid < head_dim && norm_w != nullptr) ? norm_w[tid] : 1.0f;
    const __nv_bfloat16 normed =
        (tid < head_dim) ? __float2bfloat16_rn(v * inv_rms * w) : __nv_bfloat16{};

    if (!apply_rope || rotary_dim <= 0) {
        if (dst_fp8 != nullptr) {
            __syncthreads();
            seppia::kernels::attn::detail::gqa_fp8_store_block<k_n_threads>(
                tid < head_dim ? __bfloat162float(normed) : 0.0f, tid, head_dim, smem, dst_fp8,
                dst_fp8_scale);
        } else if (dst_i8 != nullptr) {
            seppia::kernels::attn::detail::gqa_i8_store_warp32(
                tid < head_dim ? __bfloat162float(normed) : 0.0f, tid, head_dim, dst_i8,
                dst_i8_scales);
        } else if (tid < head_dim) {
            dst[tid] = normed;
        }
        return;
    }

    if (dst_fp8 != nullptr || dst_i8 != nullptr) {
        if (tid < head_dim) s_rot[tid] = __bfloat162float(normed);
        __syncthreads();
        const int half_dim = rotary_dim >> 1;
        if (tid < half_dim) {
            float s = 0.0f;
            float c = 0.0f;
            rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
            const float x0 = s_rot[tid];
            const float x1 = s_rot[tid + half_dim];
            s_rot[tid] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, c, -x1 * s)));
            s_rot[tid + half_dim] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, s, x1 * c)));
        }
        __syncthreads();
        if (dst_fp8 != nullptr) {
            seppia::kernels::attn::detail::gqa_fp8_store_block<k_n_threads>(
                tid < head_dim ? s_rot[tid] : 0.0f, tid, head_dim, smem, dst_fp8, dst_fp8_scale);
        } else {
            seppia::kernels::attn::detail::gqa_i8_store_warp32(
                tid < head_dim ? s_rot[tid] : 0.0f, tid, head_dim, dst_i8, dst_i8_scales);
        }
        return;
    }

    if (tid < rotary_dim) s_rot[tid] = __bfloat162float(normed);
    __syncthreads();

    const int half_dim = rotary_dim >> 1;
    if (tid < half_dim) {
        float s = 0.0f;
        float c = 0.0f;
        rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
        const float x0 = s_rot[tid];
        const float x1 = s_rot[tid + half_dim];
        dst[tid] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
        dst[tid + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
    } else if (tid >= rotary_dim && tid < head_dim) {
        dst[tid] = normed;
    }
}

__device__ __forceinline__ int find_slot_row(const seppia::kernels::SlotInput* __restrict__ slots,
                                             int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const seppia::kernels::SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

template <int k_nt>
__device__ __forceinline__ void slot_rmsnorm_neox_rope(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst, int head_dim, int rotary_dim, float eps,
    float neg_2_log_theta_over_d, int64_t pos, bool apply_rope, float* smem, float* s_rot,
    uint8_t* __restrict__ dst_fp8 = nullptr, float* __restrict__ dst_fp8_scale = nullptr,
    int8_t* __restrict__ dst_i8 = nullptr, uint16_t* __restrict__ dst_i8_scales = nullptr) {
    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_nt) {
        const float v = __bfloat162float(src[d]);
        ss += v * v;
    }
    ss = seppia::kernels::warp_reduce_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float w = tid < (k_nt >> 5) ? smem[tid] : 0.0f;
        w = seppia::kernels::warp_reduce_sum(w);
        if (tid == 0) smem[0] = rsqrtf(w / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    for (int d = tid; d < head_dim; d += k_nt) {
        s_rot[d] = __bfloat162float(src[d]) * inv * (norm_w != nullptr ? norm_w[d] : 1.0f);
    }
    __syncthreads();

    if (dst_fp8 != nullptr || dst_i8 != nullptr) {
        if (apply_rope && rotary_dim > 0) {
            const int half_rot = rotary_dim >> 1;
            for (int p = tid; p < half_rot; p += k_nt) {
                const float inv_freq = expf(static_cast<float>(p) * neg_2_log_theta_over_d);
                float s = 0.0f;
                float c = 0.0f;
                seppia::kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
                const float x0 = s_rot[p];
                const float x1 = s_rot[p + half_rot];
                s_rot[p] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, c, -x1 * s)));
                s_rot[p + half_rot] = __bfloat162float(__float2bfloat16_rn(fmaf(x0, s, x1 * c)));
            }
            for (int d = rotary_dim + tid; d < head_dim; d += k_nt) {
                s_rot[d] = __bfloat162float(__float2bfloat16_rn(s_rot[d]));
            }
            __syncthreads();
            const float x = (tid < head_dim) ? s_rot[tid] : 0.0f;
            if (dst_fp8 != nullptr) {
                seppia::kernels::attn::detail::gqa_fp8_store_block<k_nt>(x, tid, head_dim, smem,
                                                                         dst_fp8, dst_fp8_scale);
            } else {
                seppia::kernels::attn::detail::gqa_i8_store_warp32(x, tid, head_dim, dst_i8,
                                                                   dst_i8_scales);
            }
        } else {
            const float x =
                (tid < head_dim) ? __bfloat162float(__float2bfloat16_rn(s_rot[tid])) : 0.0f;
            if (dst_fp8 != nullptr) {
                seppia::kernels::attn::detail::gqa_fp8_store_block<k_nt>(x, tid, head_dim, smem,
                                                                         dst_fp8, dst_fp8_scale);
            } else {
                seppia::kernels::attn::detail::gqa_i8_store_warp32(x, tid, head_dim, dst_i8,
                                                                   dst_i8_scales);
            }
        }
        return;
    }

    if (apply_rope && rotary_dim > 0) {
        const int half_rot = rotary_dim >> 1;
        for (int p = tid; p < half_rot; p += k_nt) {
            const float inv_freq = expf(static_cast<float>(p) * neg_2_log_theta_over_d);
            float s = 0.0f;
            float c = 0.0f;
            seppia::kernels::sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
            const float x0 = s_rot[p];
            const float x1 = s_rot[p + half_rot];
            dst[p] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
            dst[p + half_rot] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
        }
        for (int d = rotary_dim + tid; d < head_dim; d += k_nt) {
            dst[d] = __float2bfloat16_rn(s_rot[d]);
        }
    } else {
        for (int d = tid; d < head_dim; d += k_nt) {
            dst[d] = __float2bfloat16_rn(s_rot[d]);
        }
    }
}

}  // namespace seppia::models::hybrid_ops::detail
