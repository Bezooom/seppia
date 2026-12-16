#include "kernels/norm/mhc.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::norm::mhc {
namespace {

constexpr int k_max_hc = 4;
constexpr int k_mix_threads = 256;
constexpr int k_vec_threads = 256;

__global__ void __launch_bounds__(k_mix_threads)
mhc_compute_mixes_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ fn,
                         const float* __restrict__ alpha, const float* __restrict__ bias,
                         float* __restrict__ pre_out, float* __restrict__ post_out,
                         float* __restrict__ comb_out, int tokens, int flat_dim, int hc_count,
                         int sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_out = hc_count + hc_count + hc_count * hc_count;

    __shared__ float sm_red[8];
    __shared__ float sm_proj[24];

    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(tok) * static_cast<std::size_t>(flat_dim);
    float sum_sq = 0.0f;
    const int vec_n = flat_dim >> 3;
    const auto* x4 = reinterpret_cast<const uint4*>(x_row);
    for (int i = tid; i < vec_n; i += k_mix_threads) {
        const uint4 v = x4[i];
        float xf[8];
        unpack_bf16x8(v, xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) sum_sq = fmaf(xf[j], xf[j], sum_sq);
    }
    const float tot_sq = block_reduce_sum_256(sum_sq, sm_red);
    const float rsqrt_rms = rsqrtf(tot_sq / static_cast<float>(flat_dim) + rms_eps);

    for (int o = 0; o < n_out; ++o) {
        const auto* w4 = reinterpret_cast<const uint4*>(
            fn + static_cast<std::size_t>(o) * static_cast<std::size_t>(flat_dim));
        float dot = 0.0f;
        for (int i = tid; i < vec_n; i += k_mix_threads) {
            const uint4 xv = x4[i];
            const uint4 wv = w4[i];
            float xf[8];
            float wf[8];
            unpack_bf16x8(xv, xf);
            unpack_bf16x8(wv, wf);
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(xf[j], wf[j], dot);
        }
        const float sum = block_reduce_sum_256(dot, sm_red);
        if (tid == 0) {
            const float a = alpha != nullptr ? alpha[o] : 1.0f;
            const float b = bias != nullptr ? bias[o] : 0.0f;
            sm_proj[o] = fmaf(sum * rsqrt_rms, a, b);
        }
        __syncthreads();
    }

    if (warp == 0) {
        if (lane < hc_count) {
            const float pre_v = sigmoid_f32(sm_proj[lane]) + sinkhorn_eps;
            const float post_v = 2.0f * sigmoid_f32(sm_proj[hc_count + lane]);
            pre_out[static_cast<std::size_t>(tok) * hc_count + lane] = pre_v;
            post_out[static_cast<std::size_t>(tok) * hc_count + lane] = post_v;
        }

        const int mat_n = hc_count * hc_count;
        const int r = lane / hc_count;
        const int c = lane - r * hc_count;
        float val = (lane < mat_n) ? sm_proj[2 * hc_count + lane] : 0.0f;

        if (lane < mat_n) {
            const unsigned active = (mat_n >= 32) ? 0xFFFFFFFFu : ((1u << mat_n) - 1u);
            float rmax = val;
            for (int j = 0; j < hc_count; ++j) {
                const float peer = __shfl_sync(active, val, r * hc_count + j);
                rmax = fmaxf(rmax, peer);
            }
            val = expf(val - rmax);
            float rsum = 0.0f;
            for (int j = 0; j < hc_count; ++j) {
                rsum += __shfl_sync(active, val, r * hc_count + j);
            }
            val = (rsum > 0.0f ? (val / rsum) : 0.0f) + sinkhorn_eps;
            float csum = 0.0f;
            for (int i = 0; i < hc_count; ++i) {
                csum += __shfl_sync(active, val, i * hc_count + c);
            }
            val = val / (csum + sinkhorn_eps);
            for (int it = 1; it < sinkhorn_iters; ++it) {
                float rs = 0.0f;
                for (int j = 0; j < hc_count; ++j) {
                    rs += __shfl_sync(active, val, r * hc_count + j);
                }
                val = val / (rs + sinkhorn_eps);
                float cs = 0.0f;
                for (int i = 0; i < hc_count; ++i) {
                    cs += __shfl_sync(active, val, i * hc_count + c);
                }
                val = val / (cs + sinkhorn_eps);
            }
            comb_out[static_cast<std::size_t>(tok) * mat_n + lane] = val;
        }
    }
}

__global__ void __launch_bounds__(k_vec_threads)
mhc_pre_collapse_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ pre,
                        __nv_bfloat16* __restrict__ out, int tokens, int hidden, int hc_count) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const float* pm = pre + static_cast<std::size_t>(tok) * hc_count;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(hc_count) * vec_n;
    const auto* x4 = reinterpret_cast<const uint4*>(x);
    for (int s = 0; s < hc_count; ++s) {
        const float w = pm[s];
        float xf[8];
        unpack_bf16x8(x4[base_vec + static_cast<std::size_t>(s) * vec_n + vec_col], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, xf[j], acc[j]);
    }
    auto* o4 = reinterpret_cast<uint4*>(out);
    o4[static_cast<std::size_t>(tok) * vec_n + vec_col] =
        make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                   pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

template <int Hc>
__global__ void __launch_bounds__(k_vec_threads)
mhc_post_expand_kernel(const __nv_bfloat16* __restrict__ sub, const __nv_bfloat16* __restrict__ res,
                       const float* __restrict__ post, const float* __restrict__ comb,
                       __nv_bfloat16* __restrict__ out, int tokens, int hidden) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const auto* sub4 = reinterpret_cast<const uint4*>(sub);
    const auto* res4 = reinterpret_cast<const uint4*>(res);
    auto* out4 = reinterpret_cast<uint4*>(out);

    float sf[8];
    unpack_bf16x8(sub4[static_cast<std::size_t>(tok) * vec_n + vec_col], sf);

    float rf[Hc][8];
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hc) * vec_n;
#pragma unroll
    for (int r = 0; r < Hc; ++r) {
        unpack_bf16x8(res4[base_vec + static_cast<std::size_t>(r) * vec_n + vec_col], rf[r]);
    }

    const float* pm = post + static_cast<std::size_t>(tok) * Hc;
    const float* cm = comb + static_cast<std::size_t>(tok) * (Hc * Hc);
#pragma unroll
    for (int c = 0; c < Hc; ++c) {
        const float pw = pm[c];
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = pw * sf[j];
#pragma unroll
        for (int r = 0; r < Hc; ++r) {
            const float cw = cm[r * Hc + c];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(cw, rf[r][j], acc[j]);
        }
        out4[base_vec + static_cast<std::size_t>(c) * vec_n + vec_col] =
            make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                       pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
mhc_mean_streams_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                        int tokens, int hidden, int hc_count) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const auto* x4 = reinterpret_cast<const uint4*>(x);
    auto* o4 = reinterpret_cast<uint4*>(out);
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(hc_count) * vec_n;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < hc_count; ++s) {
        float xf[8];
        unpack_bf16x8(x4[base_vec + static_cast<std::size_t>(s) * vec_n + vec_col], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += xf[j];
    }
    const float inv = 1.0f / static_cast<float>(hc_count);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv;
    o4[static_cast<std::size_t>(tok) * vec_n + vec_col] =
        make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                   pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

}  // namespace

void compute_mixes(const void* x_bf16, int tokens, const void* hc_fn_bf16,
                   const float* hc_alpha_f32, const float* hc_bias_f32, float* pre_out_f32,
                   float* post_out_f32, float* comb_out_f32, const Params& params, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::compute_mixes: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(params.hc_count >= 1 && params.hc_count <= k_max_hc,
                 "mhc::compute_mixes: hc_count must be in 1..4");
    SEPPIA_CHECK(params.hidden > 0 && (params.hidden % 8 == 0),
                 "mhc::compute_mixes: hidden must be a positive multiple of 8");
    SEPPIA_CHECK(params.sinkhorn_iters >= 1, "mhc::compute_mixes: sinkhorn_iters must be >= 1");
    SEPPIA_CHECK(x_bf16 && hc_fn_bf16 && pre_out_f32 && post_out_f32 && comb_out_f32,
                 "mhc::compute_mixes: null pointer");

    const int flat_dim = params.hc_count * params.hidden;
    mhc_compute_mixes_kernel<<<static_cast<unsigned>(tokens), k_mix_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<const __nv_bfloat16*>(hc_fn_bf16),
        hc_alpha_f32, hc_bias_f32, pre_out_f32, post_out_f32, comb_out_f32, tokens, flat_dim,
        params.hc_count, params.sinkhorn_iters, params.rms_eps, params.sinkhorn_eps);
    CUDA_CHECK(cudaGetLastError());
}

void pre_collapse(const void* x_bf16, const float* pre_mix_f32, int tokens, int hidden,
                  int hc_count, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::pre_collapse: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::pre_collapse: invalid dims");
    SEPPIA_CHECK(x_bf16 && pre_mix_f32 && out_bf16, "mhc::pre_collapse: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    mhc_pre_collapse_kernel<<<grid, k_vec_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), pre_mix_f32,
        static_cast<__nv_bfloat16*>(out_bf16), tokens, hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void post_expand(const void* sub_bf16, const void* res_bf16, const float* post_mix_f32,
                 const float* comb_f32, int tokens, int hidden, int hc_count, void* out_bf16,
                 Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::post_expand: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::post_expand: invalid dims");
    SEPPIA_CHECK(sub_bf16 && res_bf16 && post_mix_f32 && comb_f32 && out_bf16,
                 "mhc::post_expand: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    auto launch = [&](auto hc_tag) {
        constexpr int k_hc = decltype(hc_tag)::value;
        mhc_post_expand_kernel<k_hc><<<grid, k_vec_threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(sub_bf16),
            static_cast<const __nv_bfloat16*>(res_bf16), post_mix_f32, comb_f32,
            static_cast<__nv_bfloat16*>(out_bf16), tokens, hidden);
    };
    switch (hc_count) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: SEPPIA_CHECK(false, "mhc::post_expand: unsupported hc_count");
    }
    CUDA_CHECK(cudaGetLastError());
}

void mean_streams(const void* x_bf16, int tokens, int hidden, int hc_count, void* out_bf16,
                  Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::mean_streams: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::mean_streams: invalid dims");
    SEPPIA_CHECK(x_bf16 && out_bf16, "mhc::mean_streams: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    mhc_mean_streams_kernel<<<grid, k_vec_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<__nv_bfloat16*>(out_bf16), tokens,
        hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::norm::mhc
