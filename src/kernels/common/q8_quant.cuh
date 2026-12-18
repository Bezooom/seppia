#pragma once

#include "kernels/common/convert.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace seppia::kernels::q8 {

inline constexpr float k_min_amax = 1e-30f;

template <bool NeedsSum>
__device__ __forceinline__ void quantize_f32_warp32(float xf, int32_t* dst_qs, float& dst_d,
                                                    float* dst_s, int lane) {
    const float amax = warp_reduce_max(fabsf(xf));
    const bool nonzero = amax >= k_min_amax;
    const float d = nonzero ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = nonzero ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if constexpr (NeedsSum) {
        const float qsum = warp_reduce_sum(static_cast<float>(q));
        if (lane == 0) *dst_s = d * qsum;
    } else {
        (void)dst_s;
    }
    if (lane == 0) dst_d = d;
}

}  // namespace seppia::kernels::q8
