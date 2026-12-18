#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "models/nemochonk/arch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

__global__ void __launch_bounds__(256, 2)
pixtral_patch_conv_kernel(const float* __restrict__ rgb_f32,
                          const __nv_bfloat16* __restrict__ conv_w,
                          __nv_bfloat16* __restrict__ out, int height, int width, int patch_size,
                          int grid_w, int hidden, bool apply_clip_norm) {
    const int patch_idx = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (d >= hidden) return;

    const int py = patch_idx / grid_w;
    const int px = patch_idx - py * grid_w;
    const int y0 = py * patch_size;
    const int x0 = px * patch_size;
    const int pp = patch_size * patch_size;

    const __nv_bfloat16* const w_row =
        conv_w + static_cast<std::size_t>(d) * 3u * static_cast<std::size_t>(pp);

    constexpr float k_m0 = 0.48145466f;
    constexpr float k_m1 = 0.4578275f;
    constexpr float k_m2 = 0.40821073f;
    constexpr float k_is0 = 1.0f / 0.26862954f;
    constexpr float k_is1 = 1.0f / 0.26130258f;
    constexpr float k_is2 = 1.0f / 0.27577711f;

    float acc = 0.0f;
    for (int dy = 0; dy < patch_size; ++dy) {
        const int y = y0 + dy;
        for (int dx = 0; dx < patch_size; ++dx) {
            const int x = x0 + dx;
            const std::size_t pix = (static_cast<std::size_t>(y) * width + x) * 3u;
            float r = __ldg(rgb_f32 + pix);
            float g = __ldg(rgb_f32 + pix + 1);
            float b = __ldg(rgb_f32 + pix + 2);
            if (apply_clip_norm) {
                r = (r - k_m0) * k_is0;
                g = (g - k_m1) * k_is1;
                b = (b - k_m2) * k_is2;
            }
            const int k_off = dy * patch_size + dx;
            acc = fmaf(r, __bfloat162float(__ldg(w_row + k_off)), acc);
            acc = fmaf(g, __bfloat162float(__ldg(w_row + pp + k_off)), acc);
            acc = fmaf(b, __bfloat162float(__ldg(w_row + 2 * pp + k_off)), acc);
        }
    }
    out[static_cast<std::size_t>(patch_idx) * hidden + d] = __float2bfloat16(acc);
}

__global__ void __launch_bounds__(256, 4)
pixtral_rope_2d_interleaved_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                   int grid_h, int grid_w, int heads, int head_dim,
                                   float log_theta_neg2_over_d) {
    const int n_tokens = grid_h * grid_w;
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    const std::size_t total_pairs =
        static_cast<std::size_t>(n_tokens) * static_cast<std::size_t>(heads) * half;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_pairs) return;

    const int pair = static_cast<int>(idx % static_cast<std::size_t>(half));
    const std::size_t th = idx / static_cast<std::size_t>(half);
    const int tok = static_cast<int>(th / static_cast<std::size_t>(heads));
    const int row = tok / grid_w;
    const int col = tok - row * grid_w;

    const bool is_h = pair < quarter;
    const int freq_idx = is_h ? (2 * pair) : (2 * (pair - quarter) + 1);
    const float freq = __expf(static_cast<float>(freq_idx) * log_theta_neg2_over_d);
    const float angle = static_cast<float>(is_h ? row : col) * freq;
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(angle, &s, &c);

    const std::size_t off = th * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(2 * pair);
    {
        const float x0 = __bfloat162float(q[off]);
        const float x1 = __bfloat162float(q[off + 1]);
        q[off] = __float2bfloat16(fmaf(x0, c, -x1 * s));
        q[off + 1] = __float2bfloat16(fmaf(x0, s, x1 * c));
    }
    if (k != nullptr) {
        const float x0 = __bfloat162float(k[off]);
        const float x1 = __bfloat162float(k[off + 1]);
        k[off] = __float2bfloat16(fmaf(x0, c, -x1 * s));
        k[off + 1] = __float2bfloat16(fmaf(x0, s, x1 * c));
    }
}

__global__ void __launch_bounds__(128, 2)
pixtral_vit_attn_bf16_kernel(const __nv_bfloat16* __restrict__ q,
                             const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v,
                             __nv_bfloat16* __restrict__ out, int tokens, int heads, int head_dim,
                             float scale) {
    const int qi = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (qi >= tokens || h >= heads) return;

    __shared__ float s_w[4];
    const int stride = heads * head_dim;
    const std::size_t q_base = static_cast<std::size_t>(qi) * stride + static_cast<std::size_t>(h) * head_dim;
    const float qv = (tid < head_dim) ? __bfloat162float(__ldg(q + q_base + tid)) : 0.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int ki = 0; ki < tokens; ++ki) {
        const std::size_t kv_base =
            static_cast<std::size_t>(ki) * stride + static_cast<std::size_t>(h) * head_dim;
        const float kv = (tid < head_dim) ? __bfloat162float(__ldg(k + kv_base + tid)) : 0.0f;
        float dot = qv * kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) s_w[warp] = dot;
        __syncthreads();
        const float score = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        __syncthreads();

        const float new_m = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float vv = (tid < head_dim) ? __bfloat162float(__ldg(v + kv_base + tid)) : 0.0f;
        acc = fmaf(acc, alpha, p * vv);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_m;
    }

    if (tid < head_dim) {
        out[q_base + tid] = __float2bfloat16(acc / fmaxf(l_sum, 1e-20f));
    }
}

__global__ void __launch_bounds__(256, 4)
pixtral_patch_merge_channel_major_kernel(const uint16_t* __restrict__ in,
                                         uint16_t* __restrict__ out, int grid_h, int grid_w,
                                         int hidden, int merge_size) {
    const int mh = grid_h / merge_size;
    const int mw = grid_w / merge_size;
    const int m2 = merge_size * merge_size;
    const int out_dim = hidden * m2;
    const std::size_t total =
        static_cast<std::size_t>(mh) * static_cast<std::size_t>(mw) * static_cast<std::size_t>(out_dim);
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (idx >= total) return;

    const int col = static_cast<int>(idx % static_cast<std::size_t>(out_dim));
    const int tile = static_cast<int>(idx / static_cast<std::size_t>(out_dim));
    const int ry = tile / mw;
    const int rx = tile - ry * mw;

    const int d = col / m2;
    const int sub = col - d * m2;
    const int dy = sub / merge_size;
    const int dx = sub - dy * merge_size;
    const int sy = ry * merge_size + dy;
    const int sx = rx * merge_size + dx;
    const std::size_t src_idx =
        (static_cast<std::size_t>(sy) * grid_w + static_cast<std::size_t>(sx)) * hidden + d;
    out[idx] = __ldg(in + src_idx);
}

__global__ void __launch_bounds__(256, 4)
pixtral_scatter_image_tokens_kernel(uint16_t* __restrict__ hidden_buf,
                                    const uint16_t* __restrict__ patches,
                                    const uint16_t* __restrict__ break_emb,
                                    const uint16_t* __restrict__ end_emb, int dst_offset_rows,
                                    int img_tok_start, int img_tok_count, int grid_h, int grid_w,
                                    int hidden) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(img_tok_count) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;

    const int local_tok = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(local_tok) * hidden);
    const int img_tok = img_tok_start + local_tok;
    const int row_stride = grid_w + 1;
    const int ry = img_tok / row_stride;
    const int rx = img_tok - ry * row_stride;
    if (ry < 0 || ry >= grid_h) return;

    uint16_t val = 0;
    if (rx < grid_w) {
        const std::size_t p_idx =
            (static_cast<std::size_t>(ry) * grid_w + static_cast<std::size_t>(rx)) * hidden + d;
        val = __ldg(patches + p_idx);
    } else if (ry + 1 < grid_h) {
        val = __ldg(break_emb + d);
    } else {
        val = __ldg(end_emb + d);
    }
    const std::size_t dst_idx =
        static_cast<std::size_t>(dst_offset_rows + local_tok) * hidden + d;
    hidden_buf[dst_idx] = val;
}

}  // namespace

void pixtral_patch_conv(const float* rgb_f32, const void* conv_w_bf16, void* out_bf16, int height,
                        int width, int patch_size, int hidden, bool apply_clip_norm,
                        Stream stream) {
    if (height <= 0 || width <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(patch_size > 0 && (height % patch_size) == 0 && (width % patch_size) == 0,
                 "pixtral_patch_conv: height/width must be multiples of patch_size");
    SEPPIA_CHECK(rgb_f32 && conv_w_bf16 && out_bf16, "pixtral_patch_conv: null pointer");
    const int gh = height / patch_size;
    const int gw = width / patch_size;
    const dim3 grid(static_cast<unsigned>(gh * gw), static_cast<unsigned>((hidden + 255) / 256));
    pixtral_patch_conv_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        rgb_f32, static_cast<const __nv_bfloat16*>(conv_w_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), height, width, patch_size, gw, hidden,
        apply_clip_norm);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_rope_2d_interleaved(void* q_bf16, void* k_bf16, int grid_h, int grid_w, int heads,
                                 int head_dim, float rope_theta, Stream stream) {
    if (grid_h <= 0 || grid_w <= 0 || heads <= 0) return;
    SEPPIA_CHECK(q_bf16 != nullptr && head_dim > 0 && (head_dim % 4) == 0 && rope_theta > 1.0f,
                 "pixtral_rope_2d_interleaved: invalid arguments");
    const float log_theta =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const std::size_t total_pairs = static_cast<std::size_t>(grid_h) *
                                    static_cast<std::size_t>(grid_w) *
                                    static_cast<std::size_t>(heads) *
                                    static_cast<std::size_t>(head_dim / 2);
    const unsigned grid = static_cast<unsigned>((total_pairs + 255u) / 256u);
    pixtral_rope_2d_interleaved_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(q_bf16), static_cast<__nv_bfloat16*>(k_bf16), grid_h, grid_w,
        heads, head_dim, log_theta);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_vit_attn_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                           void* out_bf16, int tokens, int heads, int head_dim, Stream stream) {
    if (tokens <= 0 || heads <= 0) return;
    SEPPIA_CHECK(q_bf16 && k_bf16 && v_bf16 && out_bf16 && head_dim > 0 && head_dim <= 128,
                 "pixtral_vit_attn_bf16: invalid arguments");
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    pixtral_vit_attn_bf16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16), static_cast<__nv_bfloat16*>(out_bf16), tokens,
        heads, head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_patch_merge_channel_major(const void* in_bf16, void* out_bf16, int grid_h, int grid_w,
                                       int hidden, int merge_size, Stream stream) {
    if (grid_h <= 0 || grid_w <= 0 || hidden <= 0) return;
    SEPPIA_CHECK(in_bf16 && out_bf16 && merge_size > 0 && (grid_h % merge_size) == 0 &&
                     (grid_w % merge_size) == 0,
                 "pixtral_patch_merge_channel_major: invalid arguments");
    const int mh = grid_h / merge_size;
    const int mw = grid_w / merge_size;
    const std::size_t total = static_cast<std::size_t>(mh) * static_cast<std::size_t>(mw) *
                              static_cast<std::size_t>(hidden) *
                              static_cast<std::size_t>(merge_size * merge_size);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    pixtral_patch_merge_channel_major_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(in_bf16), static_cast<uint16_t*>(out_bf16), grid_h, grid_w,
        hidden, merge_size);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_scatter_image_tokens(void* hidden_bf16, const void* patch_bf16,
                                  const void* break_emb_bf16, const void* end_emb_bf16,
                                  int dst_offset_rows, int img_tok_start, int img_tok_count,
                                  int grid_h, int grid_w, int hidden, Stream stream) {
    if (img_tok_count <= 0) return;
    SEPPIA_CHECK(hidden_bf16 && patch_bf16 && break_emb_bf16 && end_emb_bf16 &&
                     dst_offset_rows >= 0 && img_tok_start >= 0 && grid_h > 0 && grid_w > 0 &&
                     hidden > 0,
                 "pixtral_scatter_image_tokens: invalid arguments");
    const std::size_t total =
        static_cast<std::size_t>(img_tok_count) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>((total + 255u) / 256u);
    pixtral_scatter_image_tokens_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint16_t*>(hidden_bf16), static_cast<const uint16_t*>(patch_bf16),
        static_cast<const uint16_t*>(break_emb_bf16), static_cast<const uint16_t*>(end_emb_bf16),
        dst_offset_rows, img_tok_start, img_tok_count, grid_h, grid_w, hidden);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemochonk::kernels_nc
