#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::nvfp4 {

inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_e4m3_max = 448.0f;
inline constexpr float k_amax_floor = 1e-36f;

#if SEPPIA_HAS_SM120_FAMILY
// cvt.rn.satfinite.e2m1x2.f32 packs 2nd source into low nibble and 1st source into high nibble.
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(float f0, float f1, float f2, float f3,
                                                    float f4, float f5, float f6, float f7) {
    uint32_t out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
}
#endif

__device__ __forceinline__ float bf16x8_finite_amax(const uint4& v) {
    float f[8];
    unpack_bf16x8(v, f);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float af = fabsf(f[i]);
        amax = fmaxf(amax, isfinite(af) ? af : 0.0f);
    }
    return amax;
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float x) {
    if (!(x > 0.0f) || !isfinite(x)) return 0u;
    const float clamped = fminf(x, k_e4m3_max);
    const uint8_t u = static_cast<uint8_t>(fp8x::f32x2_to_e4m3x2(clamped, 0.0f) & 0x7Fu);
    return u == 0x7Fu ? 0x7Eu : u;
}

__device__ __forceinline__ uint32_t quantize_bf16x8_to_e2m1x8(const uint4& v, float inv_q) {
    float f[8];
    unpack_bf16x8(v, f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i] = isfinite(f[i]) ? (f[i] * inv_q) : 0.0f;
    }
#if SEPPIA_HAS_SM120_FAMILY
    return f32x8_to_e2m1x8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
#else
    (void)f;
    return 0u;
#endif
}

__device__ __forceinline__ void emit_block16(const uint4& v0, const uint4& v1, float blk_amax,
                                             float row_factor, float inv_row_factor,
                                             uint2* dst_code, uint8_t* dst_scale) {
    const float raw_sc = (blk_amax * inv_row_factor) * (1.0f / k_e2m1_max);
    const uint8_t sc = f32_to_ue4m3_rn(raw_sc);
    const float denom = fp8x::e4m3_pos_to_f32(sc) * row_factor;
    const float raw_inv_q = (sc > 0u && denom > 0.0f) ? __frcp_rn(denom) : 0.0f;
    const float inv_q = isfinite(raw_inv_q) ? raw_inv_q : 0.0f;
    *dst_code = make_uint2(quantize_bf16x8_to_e2m1x8(v0, inv_q),
                           quantize_bf16x8_to_e2m1x8(v1, inv_q));
    *dst_scale = sc;
}

__device__ __forceinline__ void compute_row_factors(float row_amax, float& row_factor,
                                                    float& inv_row_factor) {
    const bool valid = isfinite(row_amax) && row_amax > k_amax_floor;
    row_factor = valid ? fmaxf(row_amax * (1.0f / (k_e2m1_max * k_e4m3_max)), k_amax_floor)
                       : 0.0f;
    inv_row_factor = valid ? (1.0f / row_factor) : 0.0f;
}

template <int = 0>
__global__ void __launch_bounds__(256)
quantize_warp_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                     uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                     float* __restrict__ out_factors) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    float blk_amax = 0.0f;
    if (lane < n_blks) {
        v0 = pdl_load_gpu_relaxed_u4(xr + 2 * lane);
        v1 = pdl_load_gpu_relaxed_u4(xr + 2 * lane + 1);
        blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
    }
    const float row_amax = warp_reduce_max(blk_amax);
    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(row_amax, row_factor, inv_row_factor);
    if (lane == 0) out_factors[row] = row_factor;
    if (lane < n_blks) {
        auto* qr = reinterpret_cast<uint2*>(
            out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
        uint8_t* sr =
            out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + lane, sr + lane);
    }
}

template <int k_threads>
__global__ void __launch_bounds__(k_threads)
quantize_cta_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                    uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                    float* __restrict__ out_factors) {
    constexpr int k_warps = k_threads / 32;
    __shared__ float sm[k_warps];

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    float blk_amax = 0.0f;
    if (tid < n_blks) {
        v0 = pdl_load_gpu_relaxed_u4(xr + 2 * tid);
        v1 = pdl_load_gpu_relaxed_u4(xr + 2 * tid + 1);
        blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
    }

    const float wmax = warp_reduce_max(blk_amax);
    if (lane == 0) sm[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float best = lane < k_warps ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = k_warps / 2; off > 0; off >>= 1) {
            best = fmaxf(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
        }
        if (lane == 0) sm[0] = best;
    }
    __syncthreads();

    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(sm[0], row_factor, inv_row_factor);
    if (tid == 0) out_factors[row] = row_factor;
    if (tid < n_blks) {
        auto* qr = reinterpret_cast<uint2*>(
            out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
        uint8_t* sr =
            out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + tid, sr + tid);
    }
}

template <int = 0>
__global__ void __launch_bounds__(256)
quantize_large_kernel(const uint16_t* __restrict__ x, int rows, int n_blks,
                      uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                      float* __restrict__ out_factors) {
    __shared__ float sm[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);

    const auto* xr = reinterpret_cast<const uint4*>(
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 16));
    float local_amax = 0.0f;
    for (int blk = tid; blk < n_blks; blk += 256) {
        const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
        const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
        local_amax = fmaxf(local_amax, fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1)));
    }
    const float row_amax = block_reduce_max_256(local_amax, sm, 0.0f);
    float row_factor = 0.0f;
    float inv_row_factor = 0.0f;
    compute_row_factors(row_amax, row_factor, inv_row_factor);
    if (tid == 0) out_factors[row] = row_factor;

    auto* qr = reinterpret_cast<uint2*>(
        out_codes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks * 8));
    uint8_t* sr = out_scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks);
    for (int blk = tid; blk < n_blks; blk += 256) {
        const uint4 v0 = pdl_load_gpu_relaxed_u4(xr + 2 * blk);
        const uint4 v1 = pdl_load_gpu_relaxed_u4(xr + 2 * blk + 1);
        const float blk_amax = fmaxf(bf16x8_finite_amax(v0), bf16x8_finite_amax(v1));
        emit_block16(v0, v1, blk_amax, row_factor, inv_row_factor, qr + blk, sr + blk);
    }
}

inline void launch_quantize_bf16(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_codes,
                                 uint8_t* out_scales, float* out_factors, cudaStream_t stream,
                                 const char* tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16) == 0, tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_codes != nullptr && out_scales != nullptr &&
                     out_factors != nullptr,
                 tag);
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(x_bf16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(out_codes) & 7u) == 0u,
                 tag);

    const int n_blks = cols / 16;
    if (n_blks <= 32) {
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        quantize_warp_kernel<><<<grid, 256, 0, stream>>>(x_bf16, rows, n_blks, out_codes,
                                                         out_scales, out_factors);
    } else if (n_blks <= 128) {
        quantize_cta_kernel<128><<<static_cast<unsigned>(rows), 128, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else if (n_blks <= 256) {
        quantize_cta_kernel<256><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else if (n_blks <= 512) {
        quantize_cta_kernel<512><<<static_cast<unsigned>(rows), 512, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    } else {
        quantize_large_kernel<><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x_bf16, rows, n_blks, out_codes, out_scales, out_factors);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::nvfp4
