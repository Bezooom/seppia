#include "kernels/dense/grouped_proj.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {
namespace {

constexpr int k_threads = 256;
constexpr int k_warps = k_threads / 32;

__device__ __forceinline__ float decode_e2m1_nib(uint8_t n) {
    constexpr uint64_t k_mag = 0x0C08060403020100ULL;
    const uint32_t u = static_cast<uint32_t>(n & 0xFu);
    const float m = static_cast<float>((k_mag >> (8u * (u & 7u))) & 0xFFu) * 0.5f;
    return (u & 8u) ? -m : m;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __int_as_float(static_cast<int>(e) << 23);
}

__global__ void __launch_bounds__(k_threads)
grouped_proj_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                         __nv_bfloat16* __restrict__ out, int tokens, int groups, int group_out,
                         int group_in) {
    const int tok = static_cast<int>(blockIdx.z);
    const int grp = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * k_warps + warp;
    if (tok >= tokens || grp >= groups || r >= group_out) return;

    const std::size_t x_off =
        (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_in);
    const std::size_t w_off =
        (static_cast<std::size_t>(grp) * group_out + r) * static_cast<std::size_t>(group_in);
    const auto* xv = reinterpret_cast<const uint4*>(x + x_off);
    const auto* wv = reinterpret_cast<const uint4*>(w + w_off);
    const int n_vec = group_in >> 3;

    float acc = 0.0f;
    for (int i = lane; i < n_vec; i += 32) {
        float xf[8];
        float wf[8];
        unpack_bf16x8(xv[i], xf);
        unpack_bf16x8(wv[i], wf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(xf[j], wf[j], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const std::size_t o_off =
            (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_out) + r;
        out[o_off] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_proj_fp8_block32_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
                                const uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                                int tokens, int groups, int group_out, int group_in,
                                bool is_2d_block) {
    const int tok = static_cast<int>(blockIdx.z);
    const int grp = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * k_warps + warp;
    if (tok >= tokens || grp >= groups || r >= group_out) return;

    const std::size_t x_off =
        (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_in);
    const std::size_t row_global = static_cast<std::size_t>(grp) * group_out + r;
    const uint8_t* w_row = w + row_global * static_cast<std::size_t>(group_in);
    const int n_blk = group_in >> 5;
    const int s_rows_per_grp = is_2d_block ? ((group_out + 31) >> 5) : group_out;
    const int s_row_in_grp = is_2d_block ? (r >> 5) : r;
    const uint8_t* s_row = scales + (static_cast<std::size_t>(grp) * s_rows_per_grp + s_row_in_grp) *
                                        static_cast<std::size_t>(n_blk);
    const __nv_bfloat16* x_row = x + x_off;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const float sc = ue8m0_to_f32(s_row[blk]);
        const uint8_t* wb = w_row + static_cast<std::size_t>(blk) * 32u;
        const __nv_bfloat16* xb = x_row + static_cast<std::size_t>(blk) * 32u;
        float bsum = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const float wv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&wb[j]));
            bsum = fmaf(__bfloat162float(xb[j]), wv, bsum);
        }
        acc = fmaf(bsum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const std::size_t o_off =
            (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_out) + r;
        out[o_off] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_proj_nvfp4_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
                          const __nv_fp8_e4m3* __restrict__ scales, float global_scale,
                          __nv_bfloat16* __restrict__ out, int tokens, int groups, int group_out,
                          int group_in) {
    const int tok = static_cast<int>(blockIdx.z);
    const int grp = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * k_warps + warp;
    if (tok >= tokens || grp >= groups || r >= group_out) return;

    const std::size_t x_off =
        (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_in);
    const std::size_t row_global = static_cast<std::size_t>(grp) * group_out + r;
    const int n_blk = group_in >> 4;
    const uint8_t* w_row = w + row_global * static_cast<std::size_t>(group_in >> 1);
    const __nv_fp8_e4m3* s_row = scales + row_global * static_cast<std::size_t>(n_blk);
    const __nv_bfloat16* x_row = x + x_off;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const float sc = static_cast<float>(s_row[blk]) * global_scale;
        const uint8_t* wb = w_row + static_cast<std::size_t>(blk) * 8u;
        const __nv_bfloat16* xb = x_row + static_cast<std::size_t>(blk) * 16u;
        float bsum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = wb[i];
            bsum = fmaf(__bfloat162float(xb[2 * i]), decode_e2m1_nib(byte & 0xFu), bsum);
            bsum = fmaf(__bfloat162float(xb[2 * i + 1]), decode_e2m1_nib(byte >> 4), bsum);
        }
        acc = fmaf(bsum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const std::size_t o_off =
            (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_out) + r;
        out[o_off] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_proj_mxfp4_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
                          __nv_bfloat16* __restrict__ out, int tokens, int groups, int group_out,
                          int group_in) {
    const int tok = static_cast<int>(blockIdx.z);
    const int grp = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * k_warps + warp;
    if (tok >= tokens || grp >= groups || r >= group_out) return;

    const std::size_t x_off =
        (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_in);
    const std::size_t row_global = static_cast<std::size_t>(grp) * group_out + r;
    const int n_blk = group_in >> 5;
    const uint8_t* w_row = w + row_global * static_cast<std::size_t>(n_blk) * 17u;
    const __nv_bfloat16* x_row = x + x_off;

    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const uint8_t* b = w_row + static_cast<std::size_t>(blk) * 17u;
        const float sc = ue8m0_to_f32(b[0]);
        const __nv_bfloat16* xb = x_row + static_cast<std::size_t>(blk) * 32u;
        float bsum = 0.0f;
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = b[1 + i];
            bsum = fmaf(__bfloat162float(xb[i]), decode_e2m1_nib(byte & 0xFu), bsum);
            bsum = fmaf(__bfloat162float(xb[i + 16]), decode_e2m1_nib(byte >> 4), bsum);
        }
        acc = fmaf(bsum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const std::size_t o_off =
            (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_out) + r;
        out[o_off] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_proj_fp8_row_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w,
                            const float* __restrict__ scales, __nv_bfloat16* __restrict__ out,
                            int tokens, int groups, int group_out, int group_in) {
    const int tok = static_cast<int>(blockIdx.z);
    const int grp = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * k_warps + warp;
    if (tok >= tokens || grp >= groups || r >= group_out) return;

    const std::size_t x_off =
        (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_in);
    const std::size_t row_global = static_cast<std::size_t>(grp) * group_out + r;
    const uint8_t* w_row = w + row_global * static_cast<std::size_t>(group_in);
    const __nv_bfloat16* x_row = x + x_off;
    float acc = 0.0f;
    for (int i = lane; i < group_in; i += 32) {
        const float wv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&w_row[i]));
        acc = fmaf(__bfloat162float(x_row[i]), wv, acc);
    }
    acc = warp_reduce_sum(acc) * scales[row_global];
    if (lane == 0) {
        const std::size_t o_off =
            (static_cast<std::size_t>(tok) * groups + grp) * static_cast<std::size_t>(group_out) + r;
        out[o_off] = __float2bfloat16_rn(acc);
    }
}

}  // namespace

void grouped_proj(const GroupedProjArgs& args, Stream stream) {
    SEPPIA_CHECK(args.tokens >= 0, "dense::grouped_proj: negative tokens");
    if (args.tokens == 0) return;
    SEPPIA_CHECK(args.groups > 0 && args.group_out > 0 && args.group_in > 0,
                 "dense::grouped_proj: invalid dimensions");
    SEPPIA_CHECK(args.x_bf16 && args.out_bf16 && args.weight, "dense::grouped_proj: null pointer");

    const dim3 grid(static_cast<unsigned>(math::ceil_div(args.group_out, k_warps)),
                    static_cast<unsigned>(args.groups), static_cast<unsigned>(args.tokens));
    const auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* out = static_cast<__nv_bfloat16*>(args.out_bf16);

    switch (args.format) {
        case weights::DenseFormat::bf16:
            SEPPIA_CHECK((args.group_in % 8) == 0, "dense::grouped_proj: bf16 group_in % 8");
            grouped_proj_bf16_kernel<<<grid, k_threads, 0, stream>>>(
                x, static_cast<const __nv_bfloat16*>(args.weight), out, args.tokens, args.groups,
                args.group_out, args.group_in);
            break;
        case weights::DenseFormat::mxfp8:
        case weights::DenseFormat::mxfp8_block32:
            SEPPIA_CHECK((args.group_in % 32) == 0 && args.scales != nullptr,
                         "dense::grouped_proj: mxfp8 requires group_in % 32 and scales");
            grouped_proj_fp8_block32_kernel<<<grid, k_threads, 0, stream>>>(
                x, static_cast<const uint8_t*>(args.weight),
                static_cast<const uint8_t*>(args.scales), out, args.tokens, args.groups,
                args.group_out, args.group_in, args.format == weights::DenseFormat::mxfp8_block32);
            break;
        case weights::DenseFormat::nvfp4:
            SEPPIA_CHECK((args.group_in % 16) == 0 && args.scales != nullptr,
                         "dense::grouped_proj: nvfp4 requires group_in % 16 and scales");
            grouped_proj_nvfp4_kernel<<<grid, k_threads, 0, stream>>>(
                x, static_cast<const uint8_t*>(args.weight),
                static_cast<const __nv_fp8_e4m3*>(args.scales), args.global_scale, out, args.tokens,
                args.groups, args.group_out, args.group_in);
            break;
        case weights::DenseFormat::mxfp4:
            SEPPIA_CHECK((args.group_in % 32) == 0, "dense::grouped_proj: mxfp4 group_in % 32");
            grouped_proj_mxfp4_kernel<<<grid, k_threads, 0, stream>>>(
                x, static_cast<const uint8_t*>(args.weight), out, args.tokens, args.groups,
                args.group_out, args.group_in);
            break;
        case weights::DenseFormat::fp8:
            SEPPIA_CHECK(args.scales != nullptr, "dense::grouped_proj: fp8 requires scales");
            grouped_proj_fp8_row_kernel<<<grid, k_threads, 0, stream>>>(
                x, static_cast<const uint8_t*>(args.weight), static_cast<const float*>(args.scales),
                out, args.tokens, args.groups, args.group_out, args.group_in);
            break;
        default:
            SEPPIA_CHECK(false, "dense::grouped_proj: unsupported weight format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
