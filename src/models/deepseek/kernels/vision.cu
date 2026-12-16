#include "models/deepseek/vision.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::deepseek::vk {
namespace {

__global__ void __launch_bounds__(256)
patchify_rgb_gray_pad_kernel(const uint8_t* __restrict__ rgb, int src_h, int src_w, int patch_size,
                             int grid_h, int grid_w, __nv_bfloat16* __restrict__ out,
                             int32_t* __restrict__ hpos, int32_t* __restrict__ wpos) {
    const int patch = static_cast<int>(blockIdx.x);
    const int n_patches = grid_h * grid_w;
    if (patch >= n_patches) return;
    const int py = patch / grid_w;
    const int px = patch - py * grid_w;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        hpos[patch] = py;
        wpos[patch] = px;
    }
    const int patch_elems = 3 * patch_size * patch_size;
    const int area = patch_size * patch_size;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(patch) * patch_elems;
    for (int idx = tid; idx < patch_elems; idx += 256) {
        const int c = idx / area;
        const int rem = idx - c * area;
        const int dy = rem / patch_size;
        const int dx = rem - dy * patch_size;
        const int y = py * patch_size + dy;
        const int x = px * patch_size + dx;
        const uint8_t pix =
            (y < src_h && x < src_w)
                ? rgb[(static_cast<std::size_t>(y) * src_w + x) * 3u + c]
                : static_cast<uint8_t>(127u);
        const float norm = (static_cast<float>(pix) * (1.0f / 255.0f) - 0.5f) * 2.0f;
        dst[idx] = __float2bfloat16_rn(norm);
    }
}

__global__ void __launch_bounds__(64)
vit_attention_bf16_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                          const __nv_bfloat16* __restrict__ v, int tokens, int heads, int head_dim,
                          int qkv_stride, float scale, __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    if (tok >= tokens || h >= heads) return;
    const int d = static_cast<int>(threadIdx.x);
    if (d >= head_dim) return;

    __shared__ float s_dot[2];
    const __nv_bfloat16* qh = q + static_cast<std::size_t>(tok) * qkv_stride +
                              static_cast<std::size_t>(h) * head_dim;
    const float qv = __bfloat162float(qh[d]);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_run = 0.0f;
    const int warp = d >> 5;
    const int lane = d & 31;

    for (int j = 0; j < tokens; ++j) {
        const __nv_bfloat16* kh = k + static_cast<std::size_t>(j) * qkv_stride +
                                  static_cast<std::size_t>(h) * head_dim;
        const __nv_bfloat16* vh = v + static_cast<std::size_t>(j) * qkv_stride +
                                  static_cast<std::size_t>(h) * head_dim;
        float partial = qv * __bfloat162float(kh[d]);
        partial = kernels::warp_reduce_sum(partial);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        const float s = (s_dot[0] + s_dot[1]) * scale;
        const float m_new = fmaxf(m_run, s);
        const float alpha = expf(m_run - m_new);
        const float p = expf(s - m_new);
        o_run = o_run * alpha + p * __bfloat162float(vh[d]);
        l_run = l_run * alpha + p;
        m_run = m_new;
        __syncthreads();
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(tok) * (heads * head_dim) +
                         static_cast<std::size_t>(h) * head_dim;
    dst[d] = __float2bfloat16_rn(o_run * inv_l);
}

__global__ void __launch_bounds__(256)
vit_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gu, int tokens, int inter,
                       __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gptr = gu + static_cast<std::size_t>(tok) * (2 * inter);
    const __nv_bfloat16* uptr = gptr + inter;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(tok) * inter;
    for (int i = tid; i < inter; i += 256) {
        const float g = __bfloat162float(gptr[i]);
        const float u = __bfloat162float(uptr[i]);
        dst[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void __launch_bounds__(256)
vit_spatial_merge_3x3_kernel(const __nv_bfloat16* __restrict__ in, int grid_h, int grid_w,
                             int hidden, int llm_h, int llm_w, __nv_bfloat16* __restrict__ out) {
    const int out_tok = static_cast<int>(blockIdx.x);
    if (out_tok >= llm_h * llm_w) return;
    const int oy = out_tok / llm_w;
    const int ox = out_tok - oy * llm_w;
    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* dst = out + static_cast<std::size_t>(out_tok) * (9 * hidden);
    for (int sub = 0; sub < 9; ++sub) {
        const int dy = sub / 3;
        const int dx = sub - dy * 3;
        const int iy = oy * 3 + dy;
        const int ix = ox * 3 + dx;
        const bool valid = (iy < grid_h && ix < grid_w);
        const __nv_bfloat16* src =
            valid ? (in + static_cast<std::size_t>(iy * grid_w + ix) * hidden) : nullptr;
        __nv_bfloat16* sdst = dst + static_cast<std::size_t>(sub) * hidden;
        for (int d = tid; d < hidden; d += 256) {
            sdst[d] = valid ? src[d] : __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void __launch_bounds__(256)
vit_gelu_bf16_kernel(const __nv_bfloat16* __restrict__ in, int count,
                     __nv_bfloat16* __restrict__ out) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= count) return;
    const float x = __bfloat162float(in[idx]);
    const float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    out[idx] = __float2bfloat16_rn(y);
}

__global__ void __launch_bounds__(256)
vit_pack_image_tokens_kernel(const __nv_bfloat16* __restrict__ merged, int llm_h, int llm_w,
                             int llm_hidden, const __nv_bfloat16* __restrict__ img_start,
                             const __nv_bfloat16* __restrict__ img_newline,
                             const __nv_bfloat16* __restrict__ img_end,
                             __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    const int total = llm_h * (llm_w + 1) + 2;
    if (tok >= total) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = nullptr;
    if (tok == 0) {
        src = img_start;
    } else if (tok == total - 1) {
        src = img_end;
    } else {
        const int inner = tok - 1;
        const int row_len = llm_w + 1;
        const int r = inner / row_len;
        const int c = inner - r * row_len;
        src = (c == llm_w) ? img_newline
                           : (merged + static_cast<std::size_t>(r * llm_w + c) * llm_hidden);
    }
    __nv_bfloat16* dst = out + static_cast<std::size_t>(tok) * llm_hidden;
    for (int d = tid; d < llm_hidden; d += 256) {
        dst[d] = src != nullptr ? src[d] : __float2bfloat16_rn(0.0f);
    }
}

}  // namespace

void patchify_rgb_gray_pad(const uint8_t* rgb_dev, int src_h, int src_w, int patch_size,
                           int grid_h, int grid_w, void* patches_bf16, int32_t* hpos_out,
                           int32_t* wpos_out, Stream stream) {
    const int n_patches = grid_h * grid_w;
    SEPPIA_CHECK(n_patches > 0 && patch_size > 0, "deepseek::vk::patchify: invalid grid");
    patchify_rgb_gray_pad_kernel<<<static_cast<unsigned>(n_patches), 256, 0, stream>>>(
        rgb_dev, src_h, src_w, patch_size, grid_h, grid_w, static_cast<__nv_bfloat16*>(patches_bf16),
        hpos_out, wpos_out);
    CUDA_CHECK(cudaGetLastError());
}

void vit_attention_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, int tokens,
                        int heads, int head_dim, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens > 0 && heads > 0 && head_dim == 64,
                 "deepseek::vk::vit_attention: invalid shape");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    vit_attention_bf16_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16), tokens, heads, head_dim, 3 * heads * head_dim,
        1.0f / std::sqrt(static_cast<float>(head_dim)), static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_swiglu_bf16(const void* gate_up_bf16, int tokens, int inter, void* out_bf16,
                     Stream stream) {
    SEPPIA_CHECK(tokens > 0 && inter > 0, "deepseek::vk::vit_swiglu: invalid shape");
    vit_swiglu_bf16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16), tokens, inter,
        static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_spatial_merge_3x3(const void* in_bf16, int grid_h, int grid_w, int hidden,
                           void* out_bf16, Stream stream) {
    SEPPIA_CHECK(grid_h > 0 && grid_w > 0 && hidden > 0,
                 "deepseek::vk::vit_spatial_merge_3x3: invalid shape");
    const int llm_h = (grid_h + 2) / 3;
    const int llm_w = (grid_w + 2) / 3;
    vit_spatial_merge_3x3_kernel<<<static_cast<unsigned>(llm_h * llm_w), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16), grid_h, grid_w, hidden, llm_h, llm_w,
        static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_gelu_bf16(const void* in_bf16, int count, void* out_bf16, Stream stream) {
    if (count <= 0) return;
    vit_gelu_bf16_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16), count, static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_pack_image_tokens(const void* merged_bf16, int llm_h, int llm_w, int llm_hidden,
                           const void* img_start_bf16, const void* img_newline_bf16,
                           const void* img_end_bf16, void* out_bf16, Stream stream) {
    const int total = llm_h * (llm_w + 1) + 2;
    vit_pack_image_tokens_kernel<<<static_cast<unsigned>(total), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(merged_bf16), llm_h, llm_w, llm_hidden,
        static_cast<const __nv_bfloat16*>(img_start_bf16),
        static_cast<const __nv_bfloat16*>(img_newline_bf16),
        static_cast<const __nv_bfloat16*>(img_end_bf16), static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::deepseek::vk
