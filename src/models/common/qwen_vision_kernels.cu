#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/blas/blas.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/mma.cuh"
#include "models/common/vision_kernels.cuh"
#include "models/common/qwen_vision_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen_vk {
namespace {

using namespace seppia::kernels;

namespace vc = seppia::kernels::vision_common;

constexpr int k_row_threads = 288;
constexpr int k_row_warps = k_row_threads / 32;
constexpr int k_vec_threads = 256;
constexpr int k_vec_warps = k_vec_threads / 32;
constexpr int k_fa_stride = k_head_dim_pad + 8;
constexpr int k_merge_tile_chunk = k_token_chunk / 4;
constexpr float k_fp8_max = 448.0f;

static_assert(k_row_threads * 4 == k_hidden);
static_assert((vc::k_fa_bc * (k_head_dim_pad / 8)) % vc::k_fa_nt == 0);
static_assert((k_fa_stride * sizeof(uint16_t)) % 16 == 0);

struct QwenFaTraits {
    static constexpr int k_head_dim = seppia::models::qwen_vk::k_head_dim;
    static constexpr int k_head_dim_pad = seppia::models::qwen_vk::k_head_dim_pad;
    static constexpr int k_hidden = seppia::models::qwen_vk::k_hidden;
    static constexpr int k_fa_stride = seppia::models::qwen_vk::k_head_dim_pad + 8;
    static constexpr float k_scale_log2 = 0.11785113019775793f * 1.4426950408889634f;

    __device__ __forceinline__ static int smem_off(int row, int ch) {
        // 88 BF16 row stride (44 banks = 12 mod 32) keeps 8-row ldmatrix loads conflict-free.
        return row * k_fa_stride + (ch << 3);
    }
};

__device__ __forceinline__ float sample_bilinear(const uint8_t* rgb, int height_px, int width_px,
                                                 int dst_h, int dst_w, int y, int x, int c) {
    if (height_px == dst_h && width_px == dst_w) {
        return static_cast<float>(rgb[(static_cast<std::size_t>(y) * width_px + x) * 3 + c]);
    }
    const float sy =
        __fsub_rn(__fdiv_rn(__fmul_rn(static_cast<float>(y) + 0.5f, static_cast<float>(height_px)),
                            static_cast<float>(dst_h)),
                  0.5f);
    const float sx =
        __fsub_rn(__fdiv_rn(__fmul_rn(static_cast<float>(x) + 0.5f, static_cast<float>(width_px)),
                            static_cast<float>(dst_w)),
                  0.5f);
    const float ly = floorf(sy);
    const float lx = floorf(sx);
    const float wy = sy - ly;
    const float wx = sx - lx;
    const int iy = static_cast<int>(ly);
    const int ix = static_cast<int>(lx);
    const int y0 = min(max(iy, 0), height_px - 1);
    const int y1 = min(max(iy + 1, 0), height_px - 1);
    const int x0 = min(max(ix, 0), width_px - 1);
    const int x1 = min(max(ix + 1, 0), width_px - 1);
    const float p00 = static_cast<float>(rgb[(static_cast<std::size_t>(y0) * width_px + x0) * 3 + c]);
    const float p01 = static_cast<float>(rgb[(static_cast<std::size_t>(y0) * width_px + x1) * 3 + c]);
    const float p10 = static_cast<float>(rgb[(static_cast<std::size_t>(y1) * width_px + x0) * 3 + c]);
    const float p11 = static_cast<float>(rgb[(static_cast<std::size_t>(y1) * width_px + x1) * 3 + c]);
    const float top = fmaf(p01 - p00, wx, p00);
    const float bot = fmaf(p11 - p10, wx, p10);
    return fmaf(bot - top, wy, top);
}

__global__ void __launch_bounds__(k_vec_threads)
patchify_kernel(const uint8_t* __restrict__ rgb, int height_px, int width_px, int rows, int cols,
                int patches, uint16_t* __restrict__ out) {
    const int p = static_cast<int>(blockIdx.x);
    uint16_t* dst = out + static_cast<std::size_t>(p) * k_patch_dim;
    if (p >= patches) {
        for (int e = static_cast<int>(threadIdx.x); e < k_patch_dim; e += k_vec_threads) dst[e] = 0;
        return;
    }
    int row = 0;
    int col = 0;
    vc::patch_position(p, cols, row, col);
    const int y0 = row * k_patch_px;
    const int x0 = col * k_patch_px;
    const int dst_h = rows * k_tile_px;
    const int dst_w = cols * k_tile_px;
    for (int e = static_cast<int>(threadIdx.x); e < k_patch_dim; e += k_vec_threads) {
        const int c = e >> 8;
        const int rem = e & 255;
        const int py = rem >> 4;
        const int px = rem & 15;
        const float v =
            sample_bilinear(rgb, height_px, width_px, dst_h, dst_w, y0 + py, x0 + px, c);
        dst[e] = f32_to_bf16_bits(__fdiv_rn(__fsub_rn(v, 127.5f), 127.5f));
    }
}

__device__ __forceinline__ void axis_taps_align_corners(int index, int size, int& t0, int& t1,
                                                        float& w1) {
    if (size <= 1) {
        t0 = 0;
        t1 = 0;
        w1 = 0.0f;
        return;
    }
    const float src = __fdiv_rn(__fmul_rn(static_cast<float>(index), static_cast<float>(k_pos_grid - 1)),
                                static_cast<float>(size - 1));
    const float low = floorf(src);
    w1 = __fsub_rn(src, low);
    const int l = static_cast<int>(low);
    t0 = min(max(l, 0), k_pos_grid - 1);
    t1 = min(max(l + 1, 0), k_pos_grid - 1);
}

__global__ void __launch_bounds__(k_row_threads)
embed_kernel(const float* __restrict__ patches, const float* __restrict__ patch_bias,
             const float* __restrict__ pos_table, int rows, int cols, float* __restrict__ h) {
    const int p = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const int seq = 4 * rows * cols;
    auto* out = reinterpret_cast<float4*>(h + static_cast<std::size_t>(p) * k_hidden + c);
    if (p >= seq) {
        *out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    int row = 0;
    int col = 0;
    vc::patch_position(p, cols, row, col);
    int r0 = 0;
    int r1 = 0;
    int c0 = 0;
    int c1 = 0;
    float wr = 0.0f;
    float wc = 0.0f;
    axis_taps_align_corners(row, rows * 2, r0, r1, wr);
    axis_taps_align_corners(col, cols * 2, c0, c1, wc);
    const float w00 = __fmul_rn(1.0f - wr, 1.0f - wc);
    const float w01 = __fmul_rn(1.0f - wr, wc);
    const float w10 = __fmul_rn(wr, 1.0f - wc);
    const float w11 = __fmul_rn(wr, wc);
    auto entry = [&](int r, int cc) {
        return *reinterpret_cast<const float4*>(
            pos_table + static_cast<std::size_t>(r * k_pos_grid + cc) * k_hidden + c);
    };
    const float4 a = entry(r0, c0);
    const float4 b = entry(r0, c1);
    const float4 d = entry(r1, c0);
    const float4 e = entry(r1, c1);
    const float4 x = *reinterpret_cast<const float4*>(patches + static_cast<std::size_t>(p) * k_hidden + c);
    const float4 pb = *reinterpret_cast<const float4*>(patch_bias + c);
    auto blend = [&](float xa, float bias_v, float pa, float p_b, float pd, float pe) {
        return (xa + bias_v) + (((pa * w00 + p_b * w01) + pd * w10) + pe * w11);
    };
    *out = make_float4(blend(x.x, pb.x, a.x, b.x, d.x, e.x),
                       blend(x.y, pb.y, a.y, b.y, d.y, e.y),
                       blend(x.z, pb.z, a.z, b.z, d.z, e.z),
                       blend(x.w, pb.w, a.w, b.w, d.w, e.w));
}

__global__ void __launch_bounds__(k_row_threads)
layernorm_fp8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     const float* __restrict__ b, uint8_t* __restrict__ out_fp8,
                     float* __restrict__ out_scales) {
    __shared__ float2 smem_dd[k_row_warps];
    __shared__ float smem_max[k_row_warps];
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(row) * k_hidden + c;
    const float4 y = vc::layernorm_row4<k_hidden, k_row_threads>(x, w, b, k_ln_eps, smem_dd, off, c);
    const float local_max = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    const float amax = vc::block_max_f32<k_row_warps>(local_max, smem_max);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    *reinterpret_cast<uint32_t*>(out_fp8 + off) =
        fp8x::f32x4_to_e4m3x4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
}

__global__ void __launch_bounds__(k_vec_threads)
quantize_bf16_to_fp8_kernel(const uint16_t* __restrict__ x_bf16, int cols,
                            uint8_t* __restrict__ out_fp8, float* __restrict__ out_scales) {
    constexpr int k_cache = 5;
    constexpr int k_step = k_vec_threads * 4;
    __shared__ float smem[k_vec_warps];
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const int c0 = static_cast<int>(threadIdx.x) * 4;
    if (cols <= k_cache * k_step) {
        float4 cache[k_cache];
        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < k_cache; ++i) {
            const int c = c0 + i * k_step;
            if (c < cols) {
                const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + base + c);
                const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                cache[i] = make_float4(p0.x, p0.y, p1.x, p1.y);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                                   fmaxf(fabsf(p1.x), fabsf(p1.y))));
            }
        }
        const float amax = vc::block_max_f32<k_vec_warps>(local_max, smem);
        const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
        const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
        if (threadIdx.x == 0) out_scales[row] = scale;
#pragma unroll
        for (int i = 0; i < k_cache; ++i) {
            const int c = c0 + i * k_step;
            if (c < cols) {
                const float4 y = cache[i];
                *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
                    fp8x::f32x4_to_e4m3x4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
            }
        }
        return;
    }
    float local_max = 0.0f;
    for (int c = c0; c < cols; c += k_step) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + base + c);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                           fmaxf(fabsf(p1.x), fabsf(p1.y))));
    }
    const float amax = vc::block_max_f32<k_vec_warps>(local_max, smem);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    for (int c = c0; c < cols; c += k_step) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + base + c);
        const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
            fp8x::f32x4_to_e4m3x4(p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv);
    }
}

__device__ __forceinline__ float decode_e2m1_bits(uint32_t nib) {
    const uint32_t sign = (nib & 8u) << 28;
    const uint32_t mag = nib & 7u;
    const uint32_t e = mag >> 1;
    const uint32_t m = mag & 1u;
    const uint32_t bits =
        (e == 0u) ? (sign | (m ? 0x3F000000u : 0u)) : (sign | ((e + 126u) << 23) | (m << 22));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue8m0_bits(uint32_t code) {
    return (code >= 255u) ? 0.0f : __uint_as_float(code << 23);
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_fp8_row_to_bf16_kernel(const void* __restrict__ w_fp8, const float* __restrict__ row_scales,
                               int rows, int cols, uint16_t* __restrict__ out_bf16) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 4);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_fp8);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float s = row_scales[idx / vecs_per_row];
        float f[16];
        fp8x::unpack_e4m3x16(src[idx], f);
        dst[idx * 2 + 0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s),
                                      pack_bf16x2(f[2] * s, f[3] * s),
                                      pack_bf16x2(f[4] * s, f[5] * s),
                                      pack_bf16x2(f[6] * s, f[7] * s));
        dst[idx * 2 + 1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s),
                                      pack_bf16x2(f[10] * s, f[11] * s),
                                      pack_bf16x2(f[12] * s, f[13] * s),
                                      pack_bf16x2(f[14] * s, f[15] * s));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_mxfp8_to_bf16_kernel(const void* __restrict__ w_fp8, const uint8_t* __restrict__ scales,
                             int rows, int cols, uint16_t* __restrict__ out_bf16) {
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_fp8);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float s = decode_ue8m0_bits(scales[idx >> 1]);
        float f[16];
        fp8x::unpack_e4m3x16(src[idx], f);
        dst[idx * 2 + 0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s),
                                      pack_bf16x2(f[2] * s, f[3] * s),
                                      pack_bf16x2(f[4] * s, f[5] * s),
                                      pack_bf16x2(f[6] * s, f[7] * s));
        dst[idx * 2 + 1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s),
                                      pack_bf16x2(f[10] * s, f[11] * s),
                                      pack_bf16x2(f[12] * s, f[13] * s),
                                      pack_bf16x2(f[14] * s, f[15] * s));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_mxfp8_to_fp8_kernel(const void* __restrict__ w_fp8, const uint8_t* __restrict__ scales,
                            const float* __restrict__ inv_row_scales, int rows, int cols,
                            uint8_t* __restrict__ out_fp8) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 4);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_fp8);
    auto* dst = reinterpret_cast<uint4*>(out_fp8);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float s = decode_ue8m0_bits(scales[idx >> 1]) * inv_row_scales[idx / vecs_per_row];
        float f[16];
        fp8x::unpack_e4m3x16(src[idx], f);
        dst[idx] = make_uint4(fp8x::f32x4_to_e4m3x4(f[0] * s, f[1] * s, f[2] * s, f[3] * s),
                              fp8x::f32x4_to_e4m3x4(f[4] * s, f[5] * s, f[6] * s, f[7] * s),
                              fp8x::f32x4_to_e4m3x4(f[8] * s, f[9] * s, f[10] * s, f[11] * s),
                              fp8x::f32x4_to_e4m3x4(f[12] * s, f[13] * s, f[14] * s, f[15] * s));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_nvfp4_to_bf16_kernel(const void* __restrict__ w_q4, const uint8_t* __restrict__ scales,
                             const float* __restrict__ row_scales, int rows, int cols,
                             uint16_t* __restrict__ out_bf16) {
    const std::size_t groups_per_row = static_cast<std::size_t>(cols >> 4);
    const std::size_t total_groups = static_cast<std::size_t>(rows) * groups_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint2*>(w_q4);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_groups; idx += stride) {
        const float s = fp8x::e4m3_pos_to_f32(scales[idx]) *
                        (row_scales ? row_scales[idx / groups_per_row] : 1.0f);
        const uint2 raw = src[idx];
        const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t u = words[w];
            dst[idx * 2 + w] = make_uint4(
                pack_bf16x2(decode_e2m1_bits(u & 0xFu) * s, decode_e2m1_bits((u >> 4) & 0xFu) * s),
                pack_bf16x2(decode_e2m1_bits((u >> 8) & 0xFu) * s,
                            decode_e2m1_bits((u >> 12) & 0xFu) * s),
                pack_bf16x2(decode_e2m1_bits((u >> 16) & 0xFu) * s,
                            decode_e2m1_bits((u >> 20) & 0xFu) * s),
                pack_bf16x2(decode_e2m1_bits((u >> 24) & 0xFu) * s,
                            decode_e2m1_bits((u >> 28) & 0xFu) * s));
        }
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_nvfp4_to_fp8_kernel(const void* __restrict__ w_q4, const uint8_t* __restrict__ scales,
                            int rows, int cols, uint8_t* __restrict__ out_fp8) {
    const std::size_t total_groups = static_cast<std::size_t>(rows) * (cols >> 4);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint2*>(w_q4);
    auto* dst = reinterpret_cast<uint4*>(out_fp8);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_groups; idx += stride) {
        const float s = fp8x::e4m3_pos_to_f32(scales[idx]);
        const uint2 raw = src[idx];
        const uint32_t u0 = raw.x;
        const uint32_t u1 = raw.y;
        dst[idx] = make_uint4(
            fp8x::f32x4_to_e4m3x4(decode_e2m1_bits(u0 & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 4) & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 8) & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 12) & 0xFu) * s),
            fp8x::f32x4_to_e4m3x4(decode_e2m1_bits((u0 >> 16) & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 20) & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 24) & 0xFu) * s,
                                  decode_e2m1_bits((u0 >> 28) & 0xFu) * s),
            fp8x::f32x4_to_e4m3x4(decode_e2m1_bits(u1 & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 4) & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 8) & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 12) & 0xFu) * s),
            fp8x::f32x4_to_e4m3x4(decode_e2m1_bits((u1 >> 16) & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 20) & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 24) & 0xFu) * s,
                                  decode_e2m1_bits((u1 >> 28) & 0xFu) * s));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_int4_to_bf16_kernel(const void* __restrict__ w_q4, const float* __restrict__ group_scales,
                            int rows, int cols, uint16_t* __restrict__ out_bf16) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 5);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q4);
    const auto* sm_ptr = reinterpret_cast<const __half2*>(group_scales);
    auto* dst = reinterpret_cast<uint4*>(out_bf16);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const float2 sm = __half22float2(sm_ptr[idx]);
        const float s = sm.x;
        const float m = sm.y;
        const uint4 raw = src[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            uint4 o;
            o.x = pack_bf16x2(fmaf(static_cast<float>(u & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 4) & 0xFu), s, m));
            o.y = pack_bf16x2(fmaf(static_cast<float>((u >> 8) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 12) & 0xFu), s, m));
            o.z = pack_bf16x2(fmaf(static_cast<float>((u >> 16) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 20) & 0xFu), s, m));
            o.w = pack_bf16x2(fmaf(static_cast<float>((u >> 24) & 0xFu), s, m),
                              fmaf(static_cast<float>((u >> 28) & 0xFu), s, m));
            dst[idx * 4 + w] = o;
        }
    }
}

__global__ void __launch_bounds__(k_vec_threads)
dequant_int4_to_fp8_kernel(const void* __restrict__ w_q4, const float* __restrict__ group_scales,
                           const float* __restrict__ inv_row_scales, int rows, int cols,
                           uint8_t* __restrict__ out_fp8) {
    const std::size_t vecs_per_row = static_cast<std::size_t>(cols >> 5);
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * vecs_per_row;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const auto* src = static_cast<const uint4*>(w_q4);
    const auto* sm_ptr = reinterpret_cast<const __half2*>(group_scales);
    auto* dst = reinterpret_cast<uint4*>(out_fp8);
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += stride) {
        const std::size_t row = idx / vecs_per_row;
        const float irs = inv_row_scales[row];
        const float2 sm = __half22float2(sm_ptr[idx]);
        const float s = sm.x * irs;
        const float m = sm.y * irs;
        const uint4 raw = src[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t packed[8];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            packed[w * 2 + 0] = fp8x::f32x4_to_e4m3x4(
                fmaf(static_cast<float>(u & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 4) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 8) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 12) & 0xFu), s, m));
            packed[w * 2 + 1] = fp8x::f32x4_to_e4m3x4(
                fmaf(static_cast<float>((u >> 16) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 20) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 24) & 0xFu), s, m),
                fmaf(static_cast<float>((u >> 28) & 0xFu), s, m));
        }
        dst[idx * 2 + 0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        dst[idx * 2 + 1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

__global__ void __launch_bounds__(k_row_threads)
qkv_post_kernel(const float* __restrict__ qkv, const float* __restrict__ bias,
                const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                const float* __restrict__ inv_freq, int cols, int seq_valid, int token_base,
                int seq_padded, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                uint16_t* __restrict__ v) {
    constexpr int k_half_d = k_head_dim / 2;
    __shared__ float sh_sn[k_half_d];
    __shared__ float sh_cs[k_half_d];
    const int local_t = static_cast<int>(blockIdx.x);
    const int token = token_base + local_t;
    const bool valid = token < seq_valid;
    if (valid && static_cast<int>(threadIdx.x) < k_half_d) {
        int row = 0;
        int col = 0;
        vc::patch_position(token, cols, row, col);
        const int j = static_cast<int>(threadIdx.x);
        const float pos = j < k_rope_freqs ? static_cast<float>(row) : static_cast<float>(col);
        const float angle = __fmul_rn(pos, inv_freq[j < k_rope_freqs ? j : (j - k_rope_freqs)]);
        float sn = 0.0f;
        float cs = 0.0f;
        sincos_cody_waite(angle, sn, cs);
        sh_sn[j] = sn;
        sh_cs[j] = cs;
    }
    __syncthreads();

    const float xs = x_scale ? x_scale[local_t] : 1.0f;
    const float* x = qkv + static_cast<std::size_t>(local_t) * (3 * k_hidden);

    for (int pair = static_cast<int>(threadIdx.x); pair < k_hidden / 2; pair += k_row_threads) {
        const int head = pair / k_half_d;
        const int j = pair - head * k_half_d;
        const int c0 = head * k_head_dim + j;
        const int c1 = c0 + k_half_d;
        const std::size_t dst0 =
            (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim_pad + j;
        const std::size_t dst1 = dst0 + k_half_d;
        if (!valid) {
            q[dst0] = 0;
            q[dst1] = 0;
            k[dst0] = 0;
            k[dst1] = 0;
            v[dst0] = 0;
            v[dst1] = 0;
            continue;
        }
        const float sn = sh_sn[j];
        const float cs = sh_cs[j];

        const float sq0 = w_scale ? (xs * w_scale[c0]) : 1.0f;
        const float sq1 = w_scale ? (xs * w_scale[c1]) : 1.0f;
        const float sk0 = w_scale ? (xs * w_scale[k_hidden + c0]) : 1.0f;
        const float sk1 = w_scale ? (xs * w_scale[k_hidden + c1]) : 1.0f;
        const float sv0 = w_scale ? (xs * w_scale[2 * k_hidden + c0]) : 1.0f;
        const float sv1 = w_scale ? (xs * w_scale[2 * k_hidden + c1]) : 1.0f;

        const float qa = fmaf(x[c0], sq0, bias[c0]);
        const float qb = fmaf(x[c1], sq1, bias[c1]);
        const float ka = fmaf(x[k_hidden + c0], sk0, bias[k_hidden + c0]);
        const float kb = fmaf(x[k_hidden + c1], sk1, bias[k_hidden + c1]);
        const float va = fmaf(x[2 * k_hidden + c0], sv0, bias[2 * k_hidden + c0]);
        const float vb = fmaf(x[2 * k_hidden + c1], sv1, bias[2 * k_hidden + c1]);

        q[dst0] = f32_to_bf16_bits(fmaf(qa, cs, -qb * sn));
        q[dst1] = f32_to_bf16_bits(fmaf(qa, sn, qb * cs));
        k[dst0] = f32_to_bf16_bits(fmaf(ka, cs, -kb * sn));
        k[dst1] = f32_to_bf16_bits(fmaf(ka, sn, kb * cs));
        v[dst0] = f32_to_bf16_bits(va);
        v[dst1] = f32_to_bf16_bits(vb);
    }

    const int pad_elems = k_heads * (k_head_dim_pad - k_head_dim);
    if (static_cast<int>(threadIdx.x) < pad_elems) {
        const int head = static_cast<int>(threadIdx.x) >> 3;
        const int col_pad = k_head_dim + (static_cast<int>(threadIdx.x) & 7);
        const std::size_t dst =
            (static_cast<std::size_t>(head) * seq_padded + token) * k_head_dim_pad + col_pad;
        q[dst] = 0;
        k[dst] = 0;
        v[dst] = 0;
    }
}

__device__ __forceinline__ float apply_act(float v, ActKind act) {
    if (act == ActKind::gelu_tanh) return gelu_tanh_f32(v);
    if (act == ActKind::gelu_exact) return gelu_exact_f32(v);
    return v;
}

__device__ __forceinline__ float4 eval_bias_act4(const float* __restrict__ x_row,
                                                 const float* __restrict__ bias, float xs,
                                                 const float* __restrict__ w_scale, int c,
                                                 int valid_cols, ActKind act) {
    float4 v = *reinterpret_cast<const float4*>(x_row + c);
    if (w_scale != nullptr) {
        const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
        v.x *= xs * ws.x;
        v.y *= xs * ws.y;
        v.z *= xs * ws.z;
        v.w *= xs * ws.w;
    }
    if (bias != nullptr) {
        const float4 b = *reinterpret_cast<const float4*>(bias + c);
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    return make_float4(c + 0 < valid_cols ? apply_act(v.x, act) : 0.0f,
                       c + 1 < valid_cols ? apply_act(v.y, act) : 0.0f,
                       c + 2 < valid_cols ? apply_act(v.z, act) : 0.0f,
                       c + 3 < valid_cols ? apply_act(v.w, act) : 0.0f);
}

__global__ void __launch_bounds__(k_vec_threads)
bias_act_bf16_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                     const float* __restrict__ x_scale, const float* __restrict__ w_scale, int cols,
                     int valid_cols, ActKind act, uint16_t* __restrict__ out_bf16) {
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const float xs = x_scale ? x_scale[row] : 1.0f;
    for (int c = static_cast<int>(threadIdx.x) * 4; c < cols; c += k_vec_threads * 4) {
        if (c >= valid_cols) {
            *reinterpret_cast<uint2*>(out_bf16 + base + c) = make_uint2(0u, 0u);
            continue;
        }
        const float4 y = eval_bias_act4(x + base, bias, xs, w_scale, c, valid_cols, act);
        *reinterpret_cast<uint2*>(out_bf16 + base + c) =
            make_uint2(pack_bf16x2(y.x, y.y), pack_bf16x2(y.z, y.w));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
bias_act_fp8_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                    const float* x_scale, const float* __restrict__ w_scale, int cols,
                    int valid_cols, ActKind act, uint8_t* __restrict__ out_fp8,
                    float* out_scales) {
    constexpr int k_cache = 5;
    constexpr int k_step = k_vec_threads * 4;
    __shared__ float smem[k_vec_warps];
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t base = static_cast<std::size_t>(row) * cols;
    const float xs = x_scale ? x_scale[row] : 1.0f;
    const int c0 = static_cast<int>(threadIdx.x) * 4;
    if (cols <= k_cache * k_step) {
        float4 cache[k_cache];
        float local_max = 0.0f;
#pragma unroll
        for (int i = 0; i < k_cache; ++i) {
            const int c = c0 + i * k_step;
            if (c < cols && c < valid_cols) {
                const float4 y = eval_bias_act4(x + base, bias, xs, w_scale, c, valid_cols, act);
                cache[i] = y;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)),
                                                   fmaxf(fabsf(y.z), fabsf(y.w))));
            }
        }
        const float amax = vc::block_max_f32<k_vec_warps>(local_max, smem);
        const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
        const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
        if (threadIdx.x == 0) out_scales[row] = scale;
#pragma unroll
        for (int i = 0; i < k_cache; ++i) {
            const int c = c0 + i * k_step;
            if (c < cols) {
                if (c >= valid_cols) {
                    *reinterpret_cast<uint32_t*>(out_fp8 + base + c) = 0u;
                } else {
                    const float4 y = cache[i];
                    *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
                        fp8x::f32x4_to_e4m3x4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
                }
            }
        }
        return;
    }
    float local_max = 0.0f;
    for (int c = c0; c < cols; c += k_step) {
        if (c >= valid_cols) continue;
        const float4 y = eval_bias_act4(x + base, bias, xs, w_scale, c, valid_cols, act);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)),
                                           fmaxf(fabsf(y.z), fabsf(y.w))));
    }
    const float amax = vc::block_max_f32<k_vec_warps>(local_max, smem);
    const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
    const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = scale;
    for (int c = c0; c < cols; c += k_step) {
        if (c >= valid_cols) {
            *reinterpret_cast<uint32_t*>(out_fp8 + base + c) = 0u;
            continue;
        }
        const float4 y = eval_bias_act4(x + base, bias, xs, w_scale, c, valid_cols, act);
        *reinterpret_cast<uint32_t*>(out_fp8 + base + c) =
            fp8x::f32x4_to_e4m3x4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
    }
}

__global__ void __launch_bounds__(k_row_threads)
residual_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                float* __restrict__ h) {
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(row) * k_hidden + c;
    float4 v = *reinterpret_cast<const float4*>(y + off);
    if (w_scale != nullptr) {
        const float xs = x_scale[row];
        const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
        v.x *= xs * ws.x;
        v.y *= xs * ws.y;
        v.z *= xs * ws.z;
        v.w *= xs * ws.w;
    }
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    auto* out = reinterpret_cast<float4*>(h + off);
    const float4 r = *out;
    *out = make_float4(r.x + v.x + b.x, r.y + v.y + b.y, r.z + v.z + b.z, r.w + v.w + b.w);
}

template <bool k_out_fp8>
__global__ void __launch_bounds__(k_row_threads)
residual_layernorm_kernel(const float* __restrict__ y, const float* __restrict__ bias,
                          const float* __restrict__ x_scale, const float* __restrict__ w_scale,
                          const float* __restrict__ ln_w, const float* __restrict__ ln_b,
                          float* __restrict__ h, void* __restrict__ out_norm,
                          float* __restrict__ out_scales) {
    __shared__ float2 smem_dd[k_row_warps];
    __shared__ float smem_max[k_row_warps];
    const int row = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) * 4;
    const std::size_t off = static_cast<std::size_t>(row) * k_hidden + c;
    float4 v = *reinterpret_cast<const float4*>(y + off);
    if (w_scale != nullptr) {
        const float xs = x_scale[row];
        const float4 ws = *reinterpret_cast<const float4*>(w_scale + c);
        v.x *= xs * ws.x;
        v.y *= xs * ws.y;
        v.z *= xs * ws.z;
        v.w *= xs * ws.w;
    }
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    auto* hp = reinterpret_cast<float4*>(h + off);
    const float4 r = *hp;
    const float4 nv =
        make_float4(r.x + v.x + b.x, r.y + v.y + b.y, r.z + v.z + b.z, r.w + v.w + b.w);
    *hp = nv;

    const vc::FloatDD sum = vc::block_sum_dd<k_row_warps>(vc::dd_sum4(nv.x, nv.y, nv.z, nv.w), smem_dd);
    const float inv_n = 1.0f / static_cast<float>(k_hidden);
    const float mean_hi = __fmul_rn(sum.hi, inv_n);
    const float mean_lo = __fmul_rn(sum.lo, inv_n);
    const float d0 = __fsub_rn(__fsub_rn(nv.x, mean_hi), mean_lo);
    const float d1 = __fsub_rn(__fsub_rn(nv.y, mean_hi), mean_lo);
    const float d2 = __fsub_rn(__fsub_rn(nv.z, mean_hi), mean_lo);
    const float d3 = __fsub_rn(__fsub_rn(nv.w, mean_hi), mean_lo);
    const vc::FloatDD vsum =
        vc::block_sum_dd<k_row_warps>(vc::dd_sum4(d0 * d0, d1 * d1, d2 * d2, d3 * d3), smem_dd);
    const float var = __fadd_rn(__fmul_rn(vsum.hi, inv_n), __fmul_rn(vsum.lo, inv_n));
    const float inv_std = rsqrtf(var + k_ln_eps);
    const float4 lw = *reinterpret_cast<const float4*>(ln_w + c);
    const float4 lb = *reinterpret_cast<const float4*>(ln_b + c);
    const float4 ny = make_float4(fmaf(d0 * inv_std, lw.x, lb.x), fmaf(d1 * inv_std, lw.y, lb.y),
                                  fmaf(d2 * inv_std, lw.z, lb.z), fmaf(d3 * inv_std, lw.w, lb.w));
    if constexpr (k_out_fp8) {
        const float local_max =
            fmaxf(fmaxf(fabsf(ny.x), fabsf(ny.y)), fmaxf(fabsf(ny.z), fabsf(ny.w)));
        const float amax = vc::block_max_f32<k_row_warps>(local_max, smem_max);
        const float scale = amax > 0.0f ? (amax / k_fp8_max) : 1.0f;
        const float inv = amax > 0.0f ? (k_fp8_max / amax) : 0.0f;
        if (threadIdx.x == 0) out_scales[row] = scale;
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(out_norm) + off) =
            fp8x::f32x4_to_e4m3x4(ny.x * inv, ny.y * inv, ny.z * inv, ny.w * inv);
    } else {
        *reinterpret_cast<uint2*>(static_cast<uint16_t*>(out_norm) + off) =
            make_uint2(pack_bf16x2(ny.x, ny.y), pack_bf16x2(ny.z, ny.w));
    }
}

bool use_fp8_gemm(gpu::VisionFormat fmt, const BlasScratch& blas, const float* row_scale,
                  const float* inv_row_scale) noexcept {
    if (!blas.has_fp8 || row_scale == nullptr) return false;
    if (fmt == gpu::VisionFormat::fp8 || fmt == gpu::VisionFormat::nvfp4) return true;
    return (fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::mxfp8) &&
           inv_row_scale != nullptr;
}

const uint8_t* resolve_weight_fp8(const void* w, const float* group_scales,
                                  const float* inv_row_scales, int rows, int cols,
                                  gpu::VisionFormat fmt, uint16_t* scratch_buf, Stream stream) {
    if (fmt == gpu::VisionFormat::fp8) return static_cast<const uint8_t*>(w);
    auto* w_fp8 = reinterpret_cast<uint8_t*>(scratch_buf);
    if (fmt == gpu::VisionFormat::int4) {
        dequant_int4_to_fp8(w, group_scales, inv_row_scales, rows, cols, w_fp8, stream);
    } else if (fmt == gpu::VisionFormat::nvfp4) {
        dequant_nvfp4_to_fp8(w, reinterpret_cast<const uint8_t*>(group_scales), rows, cols, w_fp8,
                             stream);
    } else if (fmt == gpu::VisionFormat::mxfp8) {
        dequant_mxfp8_to_fp8(w, reinterpret_cast<const uint8_t*>(group_scales), inv_row_scales,
                             rows, cols, w_fp8, stream);
    }
    return w_fp8;
}

const uint16_t* resolve_weight_bf16(const void* w, const float* scales, const float* row_scales,
                                    int rows, int cols, gpu::VisionFormat fmt,
                                    uint16_t* scratch_bf16, Stream stream) {
    if (fmt == gpu::VisionFormat::bf16) return static_cast<const uint16_t*>(w);
    if (fmt == gpu::VisionFormat::fp8 && scales == nullptr && row_scales != nullptr) {
        const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
        dequant_fp8_row_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(w, row_scales, rows,
                                                                           cols, scratch_bf16);
        CUDA_CHECK(cudaGetLastError());
        return scratch_bf16;
    }
    if (fmt == gpu::VisionFormat::nvfp4) {
        const std::size_t total_groups = static_cast<std::size_t>(rows) * (cols >> 4);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_groups + k_vec_threads - 1) / k_vec_threads));
        dequant_nvfp4_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(
            w, reinterpret_cast<const uint8_t*>(scales), row_scales, rows, cols, scratch_bf16);
        CUDA_CHECK(cudaGetLastError());
        return scratch_bf16;
    }
    dequant_weights(w, scales, rows, cols, fmt, scratch_bf16, stream);
    return scratch_bf16;
}

void gemm_n_chunked(const uint16_t* x_bf16, const uint8_t* x_fp8, const void* w,
                    const float* group_scales, const float* row_scales, const float* inv_row_scales,
                    gpu::VisionFormat fmt, uint16_t* w_scratch, float* y_f32, int ldy, int m,
                    int n_total, int k, const BlasScratch& blas, Stream stream) {
    const bool fp8_path = use_fp8_gemm(fmt, blas, row_scales, inv_row_scales) && x_fp8 != nullptr;
    if (fp8_path && fmt == gpu::VisionFormat::fp8) {
        const bool ok = kernels::blas::fp8_gemm(
            x_fp8, k, static_cast<const uint8_t*>(w), k, y_f32, ldy, true, m, n_total, k, false,
            blas.workspace, blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
        SEPPIA_CHECK(ok, "qwen_vk::gemm_n_chunked: fp8_gemm failed");
        return;
    }
    if (!fp8_path && fmt == gpu::VisionFormat::bf16) {
        gemm_bf16(x_bf16, k, static_cast<const uint16_t*>(w), k, y_f32, ldy, true, m, n_total, k,
                  blas, stream);
        return;
    }
    const std::size_t row_bytes =
        fmt == gpu::VisionFormat::bf16
            ? static_cast<std::size_t>(k) * sizeof(uint16_t)
            : ((fmt == gpu::VisionFormat::int4 || fmt == gpu::VisionFormat::nvfp4)
                   ? static_cast<std::size_t>(k / 2)
                   : static_cast<std::size_t>(k));
    const std::size_t sc_row_bytes =
        fmt == gpu::VisionFormat::nvfp4
            ? static_cast<std::size_t>(k / k_nvfp4_group)
            : (fmt == gpu::VisionFormat::mxfp8
                   ? static_cast<std::size_t>(k / k_mxfp8_group)
                   : (fmt == gpu::VisionFormat::int4
                          ? static_cast<std::size_t>(k / k_int4_group) * sizeof(float)
                          : static_cast<std::size_t>(k / k_weight_group) * sizeof(float)));

    for (int n0 = 0; n0 < n_total; n0 += k_merge_n_chunk) {
        const int cn = std::min(k_merge_n_chunk, n_total - n0);
        const auto* w_ptr = static_cast<const std::byte*>(w) + static_cast<std::size_t>(n0) * row_bytes;
        const float* s_ptr =
            group_scales
                ? reinterpret_cast<const float*>(reinterpret_cast<const std::byte*>(group_scales) +
                                                 static_cast<std::size_t>(n0) * sc_row_bytes)
                : nullptr;
        const float* rs_ptr = row_scales ? (row_scales + n0) : nullptr;
        const float* irs_ptr = inv_row_scales ? (inv_row_scales + n0) : nullptr;
        float* y_ptr = y_f32 + n0;
        if (fp8_path) {
            const uint8_t* w_fp8 =
                resolve_weight_fp8(w_ptr, s_ptr, irs_ptr, cn, k, fmt, w_scratch, stream);
            const bool ok = kernels::blas::fp8_gemm(
                x_fp8, k, w_fp8, k, y_ptr, ldy, true, m, cn, k, false, blas.workspace,
                blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::gemm_n_chunked: fp8_gemm failed");
        } else {
            const uint16_t* w_bf16 =
                resolve_weight_bf16(w_ptr, s_ptr, rs_ptr, cn, k, fmt, w_scratch, stream);
            gemm_bf16(x_bf16, k, w_bf16, k, y_ptr, ldy, true, m, cn, k, blas, stream);
        }
    }
}

}  // namespace

void patchify(const uint8_t* rgb, int height_px, int width_px, int rows, int cols,
              uint16_t* out_bf16, int out_rows, Stream stream) {
    SEPPIA_CHECK(height_px > 0 && width_px > 0 && rows > 0 && cols > 0 &&
                     out_rows >= 4 * rows * cols,
                 "qwen_vk::patchify: invalid dimensions");
    SEPPIA_CHECK(rgb != nullptr && out_bf16 != nullptr, "qwen_vk::patchify: null pointer");
    patchify_kernel<<<static_cast<unsigned>(out_rows), k_vec_threads, 0, stream>>>(
        rgb, height_px, width_px, rows, cols, 4 * rows * cols, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void embed_assemble(const float* patches_f32, const float* patch_bias_f32,
                    const float* pos_table_f32, int rows, int cols, float* h_f32, int out_rows,
                    Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && out_rows >= 4 * rows * cols,
                 "qwen_vk::embed_assemble: invalid dimensions");
    SEPPIA_CHECK(patches_f32 != nullptr && patch_bias_f32 != nullptr && pos_table_f32 != nullptr &&
                     h_f32 != nullptr,
                 "qwen_vk::embed_assemble: null pointer");
    embed_kernel<<<static_cast<unsigned>(out_rows), k_row_threads, 0, stream>>>(
        patches_f32, patch_bias_f32, pos_table_f32, rows, cols, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm(const float* x_f32, const float* w_f32, const float* b_f32, int rows, void* out,
               bool out_fp32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen_vk::layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out != nullptr,
                 "qwen_vk::layernorm: null pointer");
    vc::layernorm_kernel<k_hidden, k_row_threads><<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, k_ln_eps, out, out_fp32);
    CUDA_CHECK(cudaGetLastError());
}

void layernorm_fp8(const float* x_f32, const float* w_f32, const float* b_f32, int rows,
                   uint8_t* out_fp8, float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen_vk::layernorm_fp8: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && w_f32 != nullptr && b_f32 != nullptr && out_fp8 != nullptr &&
                     out_scales != nullptr,
                 "qwen_vk::layernorm_fp8: null pointer");
    layernorm_fp8_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        x_f32, w_f32, b_f32, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_bf16_to_fp8(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_fp8,
                          float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0,
                 "qwen_vk::quantize_bf16_to_fp8: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_fp8 != nullptr && out_scales != nullptr,
                 "qwen_vk::quantize_bf16_to_fp8: null pointer");
    quantize_bf16_to_fp8_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_bf16, cols, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_weights(const void* w_q, const float* scales, int rows, int cols,
                     gpu::VisionFormat fmt, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "qwen_vk::dequant_weights: invalid dimensions");
    SEPPIA_CHECK(w_q != nullptr && scales != nullptr && out_bf16 != nullptr,
                 "qwen_vk::dequant_weights: null pointer");
    if (fmt == gpu::VisionFormat::int4) {
        SEPPIA_CHECK((cols % k_int4_group) == 0,
                     "qwen_vk::dequant_weights: cols not multiple of int4 group");
        const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 5);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
        dequant_int4_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (fmt == gpu::VisionFormat::mxfp8) {
        SEPPIA_CHECK((cols % k_mxfp8_group) == 0,
                     "qwen_vk::dequant_weights: cols not multiple of mxfp8 group");
        const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
        dequant_mxfp8_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(
            w_q, reinterpret_cast<const uint8_t*>(scales), rows, cols, out_bf16);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (fmt == gpu::VisionFormat::nvfp4) {
        SEPPIA_CHECK((cols % k_nvfp4_group) == 0,
                     "qwen_vk::dequant_weights: cols not multiple of nvfp4 group");
        const std::size_t total_groups = static_cast<std::size_t>(rows) * (cols >> 4);
        const unsigned grid = static_cast<unsigned>(
            std::min<std::size_t>(4096, (total_groups + k_vec_threads - 1) / k_vec_threads));
        dequant_nvfp4_to_bf16_kernel<<<grid, k_vec_threads, 0, stream>>>(
            w_q, reinterpret_cast<const uint8_t*>(scales), nullptr, rows, cols, out_bf16);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(fmt == gpu::VisionFormat::fp8 || fmt == gpu::VisionFormat::int8,
                 "qwen_vk::dequant_weights: unsupported format");
    SEPPIA_CHECK((cols % k_weight_group) == 0,
                 "qwen_vk::dequant_weights: cols not multiple of group");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
    if (fmt == gpu::VisionFormat::fp8) {
        vc::dequant_8bit_kernel<true, k_weight_group, k_vec_threads><<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
    } else {
        vc::dequant_8bit_kernel<false, k_weight_group, k_vec_threads><<<grid, k_vec_threads, 0, stream>>>(
            w_q, scales, rows, cols, out_bf16);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_int4_to_fp8(const void* w_q4, const float* group_scales, const float* inv_row_scales,
                         int rows, int cols, uint8_t* out_fp8, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_int4_group) == 0,
                 "qwen_vk::dequant_int4_to_fp8: invalid dimensions");
    SEPPIA_CHECK(w_q4 != nullptr && group_scales != nullptr && inv_row_scales != nullptr &&
                     out_fp8 != nullptr,
                 "qwen_vk::dequant_int4_to_fp8: null pointer");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 5);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
    dequant_int4_to_fp8_kernel<<<grid, k_vec_threads, 0, stream>>>(
        w_q4, group_scales, inv_row_scales, rows, cols, out_fp8);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_mxfp8_to_fp8(const void* w_fp8, const uint8_t* ue8m0_scales,
                          const float* inv_row_scales, int rows, int cols, uint8_t* out_fp8,
                          Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_mxfp8_group) == 0,
                 "qwen_vk::dequant_mxfp8_to_fp8: invalid dimensions");
    SEPPIA_CHECK(w_fp8 != nullptr && ue8m0_scales != nullptr && inv_row_scales != nullptr &&
                     out_fp8 != nullptr,
                 "qwen_vk::dequant_mxfp8_to_fp8: null pointer");
    const std::size_t total_vecs = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_vecs + k_vec_threads - 1) / k_vec_threads));
    dequant_mxfp8_to_fp8_kernel<<<grid, k_vec_threads, 0, stream>>>(
        w_fp8, ue8m0_scales, inv_row_scales, rows, cols, out_fp8);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_nvfp4_to_fp8(const void* w_q4, const uint8_t* e4m3_scales, int rows, int cols,
                          uint8_t* out_fp8, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (cols % k_nvfp4_group) == 0,
                 "qwen_vk::dequant_nvfp4_to_fp8: invalid dimensions");
    SEPPIA_CHECK(w_q4 != nullptr && e4m3_scales != nullptr && out_fp8 != nullptr,
                 "qwen_vk::dequant_nvfp4_to_fp8: null pointer");
    const std::size_t total_groups = static_cast<std::size_t>(rows) * (cols >> 4);
    const unsigned grid = static_cast<unsigned>(
        std::min<std::size_t>(4096, (total_groups + k_vec_threads - 1) / k_vec_threads));
    dequant_nvfp4_to_fp8_kernel<<<grid, k_vec_threads, 0, stream>>>(w_q4, e4m3_scales, rows, cols,
                                                                    out_fp8);
    CUDA_CHECK(cudaGetLastError());
}

void qkv_post(const float* qkv_f32, const float* bias_f32, const float* x_scale,
              const float* w_scale, const float* inv_freq_f32, int rows, int cols, int token_base,
              int token_count, int seq_padded, uint16_t* q_bf16, uint16_t* k_bf16,
              uint16_t* v_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && token_base >= 0 && token_count >= 0 &&
                     token_base + token_count <= seq_padded,
                 "qwen_vk::qkv_post: invalid dimensions");
    if (token_count == 0) return;
    SEPPIA_CHECK(qkv_f32 != nullptr && bias_f32 != nullptr && inv_freq_f32 != nullptr &&
                     q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr,
                 "qwen_vk::qkv_post: null pointer");
    qkv_post_kernel<<<static_cast<unsigned>(token_count), k_row_threads, 0, stream>>>(
        qkv_f32, bias_f32, x_scale, w_scale, inv_freq_f32, cols, 4 * rows * cols, token_base,
        seq_padded, q_bf16, k_bf16, v_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void flash_attention(const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
                     int seq_valid, int seq_padded, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(seq_valid > 0 && seq_padded >= seq_valid && (seq_padded % vc::k_fa_br) == 0,
                 "qwen_vk::flash_attention: invalid dimensions");
    SEPPIA_CHECK(q_bf16 != nullptr && k_bf16 != nullptr && v_bf16 != nullptr && out_bf16 != nullptr,
                 "qwen_vk::flash_attention: null pointer");
    constexpr int k_nw = 8;
    constexpr int k_br = k_nw * 16;
    const dim3 grid(static_cast<unsigned>((seq_padded + k_br - 1) / k_br),
                    static_cast<unsigned>(k_heads));
    vc::flash_attention_kernel<QwenFaTraits, k_nw><<<grid, k_nw * 32, 0, stream>>>(
        q_bf16, k_bf16, v_bf16, seq_valid, seq_padded, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_act(const float* x_f32, const float* bias_f32, const float* x_scale, const float* w_scale,
              int rows, int cols, int valid_cols, ActKind act, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0 && valid_cols >= 0 && valid_cols <= cols,
                 "qwen_vk::bias_act: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_bf16 != nullptr, "qwen_vk::bias_act: null pointer");
    bias_act_bf16_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_f32, bias_f32, x_scale, w_scale, cols, valid_cols, act, out_bf16);
    CUDA_CHECK(cudaGetLastError());
}

void bias_act_fp8(const float* x_f32, const float* bias_f32, const float* x_scale,
                  const float* w_scale, int rows, int cols, int valid_cols, ActKind act,
                  uint8_t* out_fp8, float* out_scales, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 4) == 0 && valid_cols >= 0 && valid_cols <= cols,
                 "qwen_vk::bias_act_fp8: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(x_f32 != nullptr && out_fp8 != nullptr && out_scales != nullptr,
                 "qwen_vk::bias_act_fp8: null pointer");
    bias_act_fp8_kernel<<<static_cast<unsigned>(rows), k_vec_threads, 0, stream>>>(
        x_f32, bias_f32, x_scale, w_scale, cols, valid_cols, act, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual(const float* y_f32, const float* bias_f32, const float* x_scale,
                   const float* w_scale, int rows, float* h_f32, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen_vk::bias_residual: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && h_f32 != nullptr,
                 "qwen_vk::bias_residual: null pointer");
    residual_kernel<<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, x_scale, w_scale, h_f32);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual_layernorm(const float* y_f32, const float* bias_f32, const float* x_scale,
                             const float* w_scale, const float* ln_w, const float* ln_b, int rows,
                             float* h_f32, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen_vk::bias_residual_layernorm: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && ln_w != nullptr && ln_b != nullptr &&
                     h_f32 != nullptr && out_bf16 != nullptr,
                 "qwen_vk::bias_residual_layernorm: null pointer");
    residual_layernorm_kernel<false><<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, x_scale, w_scale, ln_w, ln_b, h_f32, out_bf16, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void bias_residual_layernorm_fp8(const float* y_f32, const float* bias_f32, const float* x_scale,
                                 const float* w_scale, const float* ln_w, const float* ln_b,
                                 int rows, float* h_f32, uint8_t* out_fp8, float* out_scales,
                                 Stream stream) {
    SEPPIA_CHECK(rows >= 0, "qwen_vk::bias_residual_layernorm_fp8: negative rows");
    if (rows == 0) return;
    SEPPIA_CHECK(y_f32 != nullptr && bias_f32 != nullptr && ln_w != nullptr && ln_b != nullptr &&
                     h_f32 != nullptr && out_fp8 != nullptr && out_scales != nullptr,
                 "qwen_vk::bias_residual_layernorm_fp8: null pointer");
    residual_layernorm_kernel<true><<<static_cast<unsigned>(rows), k_row_threads, 0, stream>>>(
        y_f32, bias_f32, x_scale, w_scale, ln_w, ln_b, h_f32, out_fp8, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void gemm_bf16(const uint16_t* x_bf16, int ldx, const uint16_t* w_bf16, int ldw, void* y, int ldy,
               bool y_f32, int m, int n, int k, const BlasScratch& blas, Stream stream) {
    kernels::blas::bf16_gemm(x_bf16, ldx, w_bf16, ldw, y, ldy, y_f32, m, n, k, blas.workspace,
                             blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
}

void attention_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                     const AttentionWeights& weights, const AttentionScratch& scratch,
                     const BlasScratch& blas, Stream stream) {
    const int seq_valid = 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid && (seq_padded % vc::k_fa_br) == 0,
                 "qwen_vk::attention_block: invalid dimensions");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.wqkv != nullptr && weights.bqkv != nullptr && weights.wo != nullptr &&
                     weights.bo != nullptr && weights.inv_freq != nullptr &&
                     scratch.xb_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.q_bf16 != nullptr && scratch.k_bf16 != nullptr &&
                     scratch.v_bf16 != nullptr,
                 "qwen_vk::attention_block: null pointer");

    const bool fp8_qkv = use_fp8_gemm(fmt, blas, weights.wqkv_row_scale, weights.wqkv_inv_row_scale) &&
                         scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const uint16_t* wqkv_bf16 = nullptr;
    const uint8_t* wqkv_fp8 = nullptr;
    if (fp8_qkv) {
        wqkv_fp8 = resolve_weight_fp8(weights.wqkv, weights.wqkv_scale, weights.wqkv_inv_row_scale,
                                      3 * k_hidden, k_hidden, fmt, scratch.w_bf16, stream);
    } else {
        wqkv_bf16 = resolve_weight_bf16(weights.wqkv, weights.wqkv_scale, weights.wqkv_row_scale,
                                        3 * k_hidden, k_hidden, fmt, scratch.w_bf16, stream);
    }

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (fp8_qkv) {
            layernorm_fp8(h_slice, weights.ln_w, weights.ln_b, c, scratch.x_fp8, scratch.x_scale,
                          stream);
            const bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, wqkv_fp8, k_hidden, scratch.gemm_f32, 3 * k_hidden, true,
                c, 3 * k_hidden, k_hidden, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::attention_block: qkv fp8_gemm failed");
            qkv_post(scratch.gemm_f32, weights.bqkv, scratch.x_scale, weights.wqkv_row_scale,
                     weights.inv_freq, rows, cols, t0, c, seq_padded, scratch.q_bf16,
                     scratch.k_bf16, scratch.v_bf16, stream);
        } else {
            layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
            gemm_bf16(scratch.xb_bf16, k_hidden, wqkv_bf16, k_hidden, scratch.gemm_f32,
                      3 * k_hidden, true, c, 3 * k_hidden, k_hidden, blas, stream);
            qkv_post(scratch.gemm_f32, weights.bqkv, nullptr, nullptr, weights.inv_freq, rows, cols,
                     t0, c, seq_padded, scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, stream);
        }
    }

    auto* attn_bf16 = reinterpret_cast<uint16_t*>(scratch.gemm_f32);
    flash_attention(scratch.q_bf16, scratch.k_bf16, scratch.v_bf16, seq_valid, seq_padded,
                    attn_bf16, stream);

    const bool fp8_o = use_fp8_gemm(fmt, blas, weights.wo_row_scale, weights.wo_inv_row_scale) &&
                       scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const uint16_t* wo_bf16 = nullptr;
    const uint8_t* wo_fp8 = nullptr;
    if (fp8_o) {
        wo_fp8 = resolve_weight_fp8(weights.wo, weights.wo_scale, weights.wo_inv_row_scale,
                                    k_hidden, k_hidden, fmt, scratch.w_bf16, stream);
    } else {
        wo_bf16 = resolve_weight_bf16(weights.wo, weights.wo_scale, weights.wo_row_scale, k_hidden,
                                      k_hidden, fmt, scratch.w_bf16, stream);
    }

    auto* y_f32 = reinterpret_cast<float*>(scratch.q_bf16);
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const uint16_t* attn_slice = attn_bf16 + static_cast<std::size_t>(t0) * k_hidden;
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (fp8_o) {
            quantize_bf16_to_fp8(attn_slice, c, k_hidden, scratch.x_fp8, scratch.x_scale, stream);
            const bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, wo_fp8, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                k_hidden, false, blas.workspace, blas.workspace_bytes, stream, blas.gemm_path,
                blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::attention_block: out fp8_gemm failed");
            bias_residual(y_f32, weights.bo, scratch.x_scale, weights.wo_row_scale, c, h_slice,
                          stream);
        } else {
            gemm_bf16(attn_slice, k_hidden, wo_bf16, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                      k_hidden, blas, stream);
            bias_residual(y_f32, weights.bo, nullptr, nullptr, c, h_slice, stream);
        }
    }
}

void mlp_block(float* h_f32, int seq_padded, gpu::VisionFormat fmt, const MlpWeights& weights,
               const MlpScratch& scratch, const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(seq_padded > 0 && (seq_padded % vc::k_fa_br) == 0,
                 "qwen_vk::mlp_block: invalid seq_padded");
    SEPPIA_CHECK(h_f32 != nullptr && weights.ln_w != nullptr && weights.ln_b != nullptr &&
                     weights.fc != nullptr && weights.bfc != nullptr && weights.proj != nullptr &&
                     weights.bproj != nullptr && scratch.xb_bf16 != nullptr &&
                     scratch.gemm_f32 != nullptr && scratch.act_bf16 != nullptr,
                 "qwen_vk::mlp_block: null pointer");

    const bool fp8_mlp =
        use_fp8_gemm(fmt, blas, weights.fc_row_scale, weights.fc_inv_row_scale) &&
        use_fp8_gemm(fmt, blas, weights.proj_row_scale, weights.proj_inv_row_scale) &&
        scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (fp8_mlp) {
            layernorm_fp8(h_slice, weights.ln_w, weights.ln_b, c, scratch.x_fp8, scratch.x_scale,
                          stream);
            const uint8_t* fc_fp8 = resolve_weight_fp8(
                weights.fc, weights.fc_scale, weights.fc_inv_row_scale, k_mlp_dim_pad, k_hidden,
                fmt, scratch.w_bf16, stream);
            bool ok = kernels::blas::fp8_gemm(
                scratch.x_fp8, k_hidden, fc_fp8, k_hidden, scratch.gemm_f32, k_mlp_dim_pad, true, c,
                k_mlp_dim_pad, k_hidden, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::mlp_block: fc fp8_gemm failed");
            auto* act_fp8 = reinterpret_cast<uint8_t*>(scratch.act_bf16);
            bias_act_fp8(scratch.gemm_f32, weights.bfc, scratch.x_scale, weights.fc_row_scale, c,
                         k_mlp_dim_pad, k_mlp_dim, ActKind::gelu_tanh, act_fp8, scratch.x_scale,
                         stream);
            const uint8_t* proj_fp8 = resolve_weight_fp8(
                weights.proj, weights.proj_scale, weights.proj_inv_row_scale, k_hidden,
                k_mlp_dim_pad, fmt, scratch.w_bf16, stream);
            ok = kernels::blas::fp8_gemm(
                act_fp8, k_mlp_dim_pad, proj_fp8, k_mlp_dim_pad, scratch.gemm_f32, k_hidden, true, c,
                k_hidden, k_mlp_dim_pad, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::mlp_block: proj fp8_gemm failed");
            bias_residual(scratch.gemm_f32, weights.bproj, scratch.x_scale, weights.proj_row_scale,
                          c, h_slice, stream);
        } else {
            layernorm(h_slice, weights.ln_w, weights.ln_b, c, scratch.xb_bf16, false, stream);
            const uint16_t* fc_bf16 = resolve_weight_bf16(
                weights.fc, weights.fc_scale, weights.fc_row_scale, k_mlp_dim_pad, k_hidden, fmt,
                scratch.w_bf16, stream);
            gemm_bf16(scratch.xb_bf16, k_hidden, fc_bf16, k_hidden, scratch.gemm_f32, k_mlp_dim_pad,
                      true, c, k_mlp_dim_pad, k_hidden, blas, stream);
            bias_act(scratch.gemm_f32, weights.bfc, nullptr, nullptr, c, k_mlp_dim_pad, k_mlp_dim,
                     ActKind::gelu_tanh, scratch.act_bf16, stream);
            const uint16_t* proj_bf16 = resolve_weight_bf16(
                weights.proj, weights.proj_scale, weights.proj_row_scale, k_hidden, k_mlp_dim_pad,
                fmt, scratch.w_bf16, stream);
            gemm_bf16(scratch.act_bf16, k_mlp_dim_pad, proj_bf16, k_mlp_dim_pad, scratch.gemm_f32,
                      k_hidden, true, c, k_hidden, k_mlp_dim_pad, blas, stream);
            bias_residual(scratch.gemm_f32, weights.bproj, nullptr, nullptr, c, h_slice, stream);
        }
    }
}

void layer_block(float* h_f32, int rows, int cols, int seq_padded, gpu::VisionFormat fmt,
                 const AttentionWeights& aw, const MlpWeights& mw, const AttentionScratch& as,
                 const MlpScratch& ms, uint16_t* attn_bf16, const BlasScratch& blas,
                 Stream stream) {
    const int seq_valid = 4 * rows * cols;
    SEPPIA_CHECK(rows > 0 && cols > 0 && seq_padded >= seq_valid && (seq_padded % vc::k_fa_br) == 0,
                 "qwen_vk::layer_block: invalid dimensions");
    SEPPIA_CHECK(attn_bf16 != nullptr, "qwen_vk::layer_block: null attn_bf16");

    const bool fp8_qkv = use_fp8_gemm(fmt, blas, aw.wqkv_row_scale, aw.wqkv_inv_row_scale) &&
                         as.x_fp8 != nullptr && as.x_scale != nullptr;
    const uint16_t* wqkv_bf16 = nullptr;
    const uint8_t* wqkv_fp8 = nullptr;
    if (fp8_qkv) {
        wqkv_fp8 = resolve_weight_fp8(aw.wqkv, aw.wqkv_scale, aw.wqkv_inv_row_scale, 3 * k_hidden,
                                      k_hidden, fmt, as.w_bf16, stream);
    } else {
        wqkv_bf16 = resolve_weight_bf16(aw.wqkv, aw.wqkv_scale, aw.wqkv_row_scale, 3 * k_hidden,
                                        k_hidden, fmt, as.w_bf16, stream);
    }

    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (fp8_qkv) {
            layernorm_fp8(h_slice, aw.ln_w, aw.ln_b, c, as.x_fp8, as.x_scale, stream);
            const bool ok = kernels::blas::fp8_gemm(
                as.x_fp8, k_hidden, wqkv_fp8, k_hidden, as.gemm_f32, 3 * k_hidden, true, c,
                3 * k_hidden, k_hidden, false, blas.workspace, blas.workspace_bytes, stream,
                blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::layer_block: qkv fp8_gemm failed");
            qkv_post(as.gemm_f32, aw.bqkv, as.x_scale, aw.wqkv_row_scale, aw.inv_freq, rows, cols,
                     t0, c, seq_padded, as.q_bf16, as.k_bf16, as.v_bf16, stream);
        } else {
            layernorm(h_slice, aw.ln_w, aw.ln_b, c, as.xb_bf16, false, stream);
            gemm_bf16(as.xb_bf16, k_hidden, wqkv_bf16, k_hidden, as.gemm_f32, 3 * k_hidden, true, c,
                      3 * k_hidden, k_hidden, blas, stream);
            qkv_post(as.gemm_f32, aw.bqkv, nullptr, nullptr, aw.inv_freq, rows, cols, t0, c,
                     seq_padded, as.q_bf16, as.k_bf16, as.v_bf16, stream);
        }
    }

    flash_attention(as.q_bf16, as.k_bf16, as.v_bf16, seq_valid, seq_padded, attn_bf16, stream);

    const bool fp8_o = use_fp8_gemm(fmt, blas, aw.wo_row_scale, aw.wo_inv_row_scale) &&
                       as.x_fp8 != nullptr && as.x_scale != nullptr;
    const bool fp8_mlp = use_fp8_gemm(fmt, blas, mw.fc_row_scale, mw.fc_inv_row_scale) &&
                         use_fp8_gemm(fmt, blas, mw.proj_row_scale, mw.proj_inv_row_scale) &&
                         ms.x_fp8 != nullptr && ms.x_scale != nullptr;

    uint16_t* wo_scratch = as.w_bf16;
    uint16_t* fc_scratch =
        as.w_bf16 ? (as.w_bf16 + static_cast<std::size_t>(k_hidden) * k_hidden) : nullptr;
    uint16_t* proj_scratch =
        fc_scratch ? (fc_scratch + static_cast<std::size_t>(k_mlp_dim_pad) * k_hidden) : nullptr;

    const uint8_t* wo_fp8 =
        fp8_o ? resolve_weight_fp8(aw.wo, aw.wo_scale, aw.wo_inv_row_scale, k_hidden, k_hidden,
                                   fmt, wo_scratch, stream)
              : nullptr;
    const uint16_t* wo_bf16 =
        !fp8_o ? resolve_weight_bf16(aw.wo, aw.wo_scale, aw.wo_row_scale, k_hidden, k_hidden, fmt,
                                     wo_scratch, stream)
               : nullptr;
    const uint8_t* fc_fp8 =
        fp8_mlp ? resolve_weight_fp8(mw.fc, mw.fc_scale, mw.fc_inv_row_scale, k_mlp_dim_pad,
                                     k_hidden, fmt, fc_scratch, stream)
                : nullptr;
    const uint16_t* fc_bf16 =
        !fp8_mlp ? resolve_weight_bf16(mw.fc, mw.fc_scale, mw.fc_row_scale, k_mlp_dim_pad, k_hidden,
                                       fmt, fc_scratch, stream)
                 : nullptr;
    const uint8_t* proj_fp8 =
        fp8_mlp ? resolve_weight_fp8(mw.proj, mw.proj_scale, mw.proj_inv_row_scale, k_hidden,
                                     k_mlp_dim_pad, fmt, proj_scratch, stream)
                : nullptr;
    const uint16_t* proj_bf16 =
        !fp8_mlp ? resolve_weight_bf16(mw.proj, mw.proj_scale, mw.proj_row_scale, k_hidden,
                                       k_mlp_dim_pad, fmt, proj_scratch, stream)
                 : nullptr;

    float* y_f32 = ms.gemm_f32;
    for (int t0 = 0; t0 < seq_padded; t0 += k_token_chunk) {
        const int c = std::min(k_token_chunk, seq_padded - t0);
        const uint16_t* attn_slice = attn_bf16 + static_cast<std::size_t>(t0) * k_hidden;
        float* h_slice = h_f32 + static_cast<std::size_t>(t0) * k_hidden;
        if (fp8_o) {
            quantize_bf16_to_fp8(attn_slice, c, k_hidden, as.x_fp8, as.x_scale, stream);
            const bool ok = kernels::blas::fp8_gemm(
                as.x_fp8, k_hidden, wo_fp8, k_hidden, y_f32, k_hidden, true, c, k_hidden, k_hidden,
                false, blas.workspace, blas.workspace_bytes, stream, blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::layer_block: out fp8_gemm failed");
        } else {
            gemm_bf16(attn_slice, k_hidden, wo_bf16, k_hidden, y_f32, k_hidden, true, c, k_hidden,
                      k_hidden, blas, stream);
        }

        const float* o_xs = fp8_o ? as.x_scale : nullptr;
        const float* o_ws = fp8_o ? aw.wo_row_scale : nullptr;
        if (fp8_mlp) {
            bias_residual_layernorm_fp8(y_f32, aw.bo, o_xs, o_ws, mw.ln_w, mw.ln_b, c, h_slice,
                                        ms.x_fp8, ms.x_scale, stream);
            bool ok = kernels::blas::fp8_gemm(
                ms.x_fp8, k_hidden, fc_fp8, k_hidden, y_f32, k_mlp_dim_pad, true, c, k_mlp_dim_pad,
                k_hidden, false, blas.workspace, blas.workspace_bytes, stream, blas.gemm_path,
                blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::layer_block: fc fp8_gemm failed");
            auto* act_fp8 = reinterpret_cast<uint8_t*>(ms.act_bf16);
            bias_act_fp8(y_f32, mw.bfc, ms.x_scale, mw.fc_row_scale, c, k_mlp_dim_pad, k_mlp_dim,
                         ActKind::gelu_tanh, act_fp8, ms.x_scale, stream);
            ok = kernels::blas::fp8_gemm(act_fp8, k_mlp_dim_pad, proj_fp8, k_mlp_dim_pad, y_f32,
                                         k_hidden, true, c, k_hidden, k_mlp_dim_pad, false,
                                         blas.workspace, blas.workspace_bytes, stream,
                                         blas.gemm_path, blas.sms);
            SEPPIA_CHECK(ok, "qwen_vk::layer_block: proj fp8_gemm failed");
            bias_residual(y_f32, mw.bproj, ms.x_scale, mw.proj_row_scale, c, h_slice, stream);
        } else {
            bias_residual_layernorm(y_f32, aw.bo, o_xs, o_ws, mw.ln_w, mw.ln_b, c, h_slice,
                                    ms.xb_bf16, stream);
            gemm_bf16(ms.xb_bf16, k_hidden, fc_bf16, k_hidden, y_f32, k_mlp_dim_pad, true, c,
                      k_mlp_dim_pad, k_hidden, blas, stream);
            bias_act(y_f32, mw.bfc, nullptr, nullptr, c, k_mlp_dim_pad, k_mlp_dim,
                     ActKind::gelu_tanh, ms.act_bf16, stream);
            gemm_bf16(ms.act_bf16, k_mlp_dim_pad, proj_bf16, k_mlp_dim_pad, y_f32, k_hidden, true,
                      c, k_hidden, k_mlp_dim_pad, blas, stream);
            bias_residual(y_f32, mw.bproj, nullptr, nullptr, c, h_slice, stream);
        }
    }
}

void merge_project(const float* h_f32, int tiles, int tiles_padded, gpu::VisionFormat fmt,
                   const MergeWeights& weights, const MergeScratch& scratch, uint16_t* out_bf16,
                   const BlasScratch& blas, Stream stream) {
    SEPPIA_CHECK(tiles > 0 && tiles_padded >= tiles && (tiles_padded % 16) == 0,
                 "qwen_vk::merge_project: invalid tile counts");
    SEPPIA_CHECK(h_f32 != nullptr && weights.post_ln_w != nullptr && weights.post_ln_b != nullptr &&
                     weights.proj_in != nullptr && weights.proj_in_bias != nullptr &&
                     weights.proj_out != nullptr && weights.proj_out_bias != nullptr &&
                     scratch.in_bf16 != nullptr && scratch.gemm_f32 != nullptr &&
                     scratch.mid_bf16 != nullptr && out_bf16 != nullptr,
                 "qwen_vk::merge_project: null pointer");

    const bool fp8_in =
        use_fp8_gemm(fmt, blas, weights.proj_in_row_scale, weights.proj_in_inv_row_scale) &&
        scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;
    const bool fp8_out =
        use_fp8_gemm(fmt, blas, weights.proj_out_row_scale, weights.proj_out_inv_row_scale) &&
        scratch.x_fp8 != nullptr && scratch.x_scale != nullptr;

    for (int t0 = 0; t0 < tiles_padded; t0 += k_merge_tile_chunk) {
        const int c = std::min(k_merge_tile_chunk, tiles_padded - t0);
        const float* h_slice = h_f32 + static_cast<std::size_t>(t0) * 4 * k_hidden;
        layernorm(h_slice, weights.post_ln_w, weights.post_ln_b, 4 * c, scratch.in_bf16, false,
                  stream);

        if (fp8_in) {
            quantize_bf16_to_fp8(scratch.in_bf16, c, k_merged, scratch.x_fp8, scratch.x_scale,
                                 stream);
        }
        gemm_n_chunked(scratch.in_bf16, fp8_in ? scratch.x_fp8 : nullptr, weights.proj_in,
                       weights.proj_in_scale, weights.proj_in_row_scale,
                       weights.proj_in_inv_row_scale, fmt, scratch.w_bf16, scratch.gemm_f32,
                       k_merged, c, k_merged, k_merged, blas, stream);

        if (fp8_out) {
            auto* mid_fp8 = reinterpret_cast<uint8_t*>(scratch.mid_bf16);
            bias_act_fp8(scratch.gemm_f32, weights.proj_in_bias, fp8_in ? scratch.x_scale : nullptr,
                         fp8_in ? weights.proj_in_row_scale : nullptr, c, k_merged, k_merged,
                         ActKind::gelu_exact, mid_fp8, scratch.x_scale, stream);
            gemm_n_chunked(nullptr, mid_fp8, weights.proj_out, weights.proj_out_scale,
                           weights.proj_out_row_scale, weights.proj_out_inv_row_scale, fmt,
                           scratch.w_bf16, scratch.gemm_f32, k_llm_hidden, c, k_llm_hidden,
                           k_merged, blas, stream);
        } else {
            bias_act(scratch.gemm_f32, weights.proj_in_bias, fp8_in ? scratch.x_scale : nullptr,
                     fp8_in ? weights.proj_in_row_scale : nullptr, c, k_merged, k_merged,
                     ActKind::gelu_exact, scratch.mid_bf16, stream);
            gemm_n_chunked(scratch.mid_bf16, nullptr, weights.proj_out, weights.proj_out_scale,
                           weights.proj_out_row_scale, nullptr, fmt, scratch.w_bf16,
                           scratch.gemm_f32, k_llm_hidden, c, k_llm_hidden, k_merged, blas, stream);
        }

        uint16_t* out_slice = out_bf16 + static_cast<std::size_t>(t0) * k_llm_hidden;
        bias_act(scratch.gemm_f32, weights.proj_out_bias, fp8_out ? scratch.x_scale : nullptr,
                 fp8_out ? weights.proj_out_row_scale : nullptr, c, k_llm_hidden, k_llm_hidden,
                 ActKind::none, out_slice, stream);
    }
}

}  // namespace seppia::models::qwen_vk
