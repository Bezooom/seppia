#pragma once

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/gdn/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn::detail {

template <class OutT>
__device__ __forceinline__ void store_out(OutT* dst, float v) {
    if constexpr (std::is_same_v<OutT, float>) {
        *dst = v;
    } else {
        *dst = __float2bfloat16_rn(v);
    }
}

template <class OutT>
__device__ __forceinline__ void store_out_pair(OutT* dst, float v0, float v1) {
    if constexpr (std::is_same_v<OutT, float>) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
    }
}

template <bool k_tiled_heads>
__device__ __forceinline__ int key_head_of(int v_head, int k_heads, int v_per_k) {
    if constexpr (k_tiled_heads) {
        return v_head % k_heads;
    } else {
        return v_head / v_per_k;
    }
}

template <bool k_tiled_heads>
__device__ __forceinline__ bool owns_key_head(int v_head, int k_heads, int v_per_k) {
    if constexpr (k_tiled_heads) {
        return v_head < k_heads;
    } else {
        return (v_head % v_per_k) == 0;
    }
}

__device__ __forceinline__ float4 load_conv_w4(const float* __restrict__ weight, int c) {
    return __ldg(reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4));
}

// ld.global.cg bypasses L1 for cross-CTA visibility after __threadfence.
__device__ __forceinline__ float4 load_bf16x4_cg(const __nv_bfloat16* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 u;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                 : "=r"(u.x), "=r"(u.y)
                 : "l"(p)
                 : "memory");
    return make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x), bf16_lo_to_f32(u.y),
                       bf16_hi_to_f32(u.y));
#else
    return load_bf16x4(p);
#endif
}

template <class T>
__device__ __forceinline__ float4 load4_f32(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        return *reinterpret_cast<const float4*>(p);
    } else {
        return load_bf16x4(p);
    }
}

__device__ __forceinline__ float apply_gate_f32(float z, bool gate_silu) {
    const float s = sigmoid_f32(z);
    return gate_silu ? (z * s) : s;
}

template <class ActT, class WeightT, bool k_emit_q8, bool k_cg_x = false>
__device__ __forceinline__ void rms_norm_gated_128_warp(
    const ActT* __restrict__ x_row, const __nv_bfloat16* __restrict__ z_row,
    const WeightT* __restrict__ weight, int row, float eps, __nv_bfloat16* __restrict__ out_row,
    int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds, int lane, bool gate_silu = false) {
    const std::size_t col = static_cast<std::size_t>(lane) * 4;
    float4 xv;
    if constexpr (k_cg_x && std::is_same_v<ActT, __nv_bfloat16>) {
        xv = load_bf16x4_cg(x_row + col);
    } else {
        xv = load4_f32(x_row + col);
    }
    const float ss = warp_reduce_sum(dot4(xv, xv));
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 zv = load_bf16x4(z_row + col);
    const float4 wv = load4_f32(weight + col);

    const float4 yv = make_float4(xv.x * inv * wv.x * apply_gate_f32(zv.x, gate_silu),
                                  xv.y * inv * wv.y * apply_gate_f32(zv.y, gate_silu),
                                  xv.z * inv * wv.z * apply_gate_f32(zv.z, gate_silu),
                                  xv.w * inv * wv.w * apply_gate_f32(zv.w, gate_silu));
    if constexpr (!k_emit_q8) {
        (void)row;
        (void)q8_qs;
        (void)q8_ds;
        store_bf16x4(out_row + col, yv);
    } else {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv.x, yv.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv.z, yv.w);
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&p0);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&p1);
        *reinterpret_cast<uint2*>(out_row + col) = make_uint2(u0, u1);
        const float f0 = __low2float(p0);
        const float f1 = __high2float(p0);
        const float f2 = __low2float(p1);
        const float f3 = __high2float(p1);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = max(-127, min(127, __float2int_rn(f0 * inv_d)));
        const int32_t q1 = max(-127, min(127, __float2int_rn(f1 * inv_d)));
        const int32_t q2 = max(-127, min(127, __float2int_rn(f2 * inv_d)));
        const int32_t q3 = max(-127, min(127, __float2int_rn(f3 * inv_d)));
        const int32_t packed = static_cast<int32_t>(
            (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
            ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
            ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
        const std::size_t blk =
            static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(lane >> 3);
        const int sub8 = lane & 7;
        q8_qs[blk * 8 + sub8] = packed;
        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        if (sub8 == 0) q8_ds[blk] = make_float2(d, d * static_cast<float>(qsum));
    }
}

inline void validate_delta_shape(const Shape& s, const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                                 const void* out, int tokens) {
    SEPPIA_CHECK(s.k_heads > 0 && s.v_heads > 0 && (s.v_heads % s.k_heads) == 0,
                 "gdn: invalid head counts");
    SEPPIA_CHECK(s.head_dim == 128 || s.head_dim == 64, "gdn: head_dim must be 64 or 128");
    SEPPIA_CHECK(tokens >= 0, "gdn: negative token count");
    if (tokens == 0) return;
    SEPPIA_CHECK(q && k && v && out, "gdn: null q, k, v, or out pointer");
    SEPPIA_CHECK(q_stride >= s.key_dim() && k_stride >= s.key_dim() && v_stride >= s.value_dim(),
                 "gdn: stride smaller than head projection dim");
    SEPPIA_CHECK((q_stride & 3) == 0 && (k_stride & 3) == 0 && (v_stride & 3) == 0,
                 "gdn: strides must be multiples of 4");
}

}  // namespace seppia::kernels::gdn::detail
