#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_wr_nt = 256;
constexpr int k_wr_nw = k_wr_nt / 32;
constexpr int k_wr_max_vecs_per_thr = 6;

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 v) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 f4_to_bf16x4(float4 v) {
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                      *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ float warp_sum_wr(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

__global__ void __launch_bounds__(k_wr_nt, 4)
wide_res_init_kernel(const uint2* __restrict__ emb, float4* __restrict__ streams, int n_vec) {
    const int tok = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * k_wr_nt + static_cast<int>(threadIdx.x);
    if (v >= n_vec) return;
    const float4 x = bf16x4_to_f4(__ldg(emb + static_cast<std::size_t>(tok) * n_vec + v));
    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    streams[base + static_cast<std::size_t>(v)] = x;
    streams[base + static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] = x;
    streams[base + 2u * static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] = x;
}

__global__ void __launch_bounds__(k_wr_nt, 2)
wide_res_read_norm_fast_kernel(const float4* __restrict__ streams,
                               const float* __restrict__ read_w3,
                               const float4* __restrict__ norm_w, uint2* __restrict__ out,
                               int n_vec, float inv_dim, float eps) {
    __shared__ float s_w[k_wr_nw];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float r0 = __ldg(read_w3);
    const float r1 = __ldg(read_w3 + 1);
    const float r2 = __ldg(read_w3 + 2);

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    const float4* const s0 = streams + base;
    const float4* const s1 = s0 + n_vec;
    const float4* const s2 = s1 + n_vec;

    float4 xr[k_wr_max_vecs_per_thr];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < k_wr_max_vecs_per_thr; ++i) {
        const int v = tid + i * k_wr_nt;
        if (v < n_vec) {
            const float4 h0 = s0[v];
            const float4 h1 = s1[v];
            const float4 h2 = s2[v];
            float4 a;
            a.x = fmaf(r2, h2.x, fmaf(r1, h1.x, r0 * h0.x));
            a.y = fmaf(r2, h2.y, fmaf(r1, h1.y, r0 * h0.y));
            a.z = fmaf(r2, h2.z, fmaf(r1, h1.z, r0 * h0.z));
            a.w = fmaf(r2, h2.w, fmaf(r1, h1.w, r0 * h0.w));
            xr[i] = a;
            ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss))));
        }
    }

    ss = warp_sum_wr(ss);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < k_wr_nw) ? s_w[lane] : 0.0f;
        tot = warp_sum_wr(tot);
        if (lane == 0) s_w[0] = rsqrtf(fmaf(tot, inv_dim, eps));
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    uint2* const out_row = out + static_cast<std::size_t>(tok) * n_vec;
#pragma unroll
    for (int i = 0; i < k_wr_max_vecs_per_thr; ++i) {
        const int v = tid + i * k_wr_nt;
        if (v < n_vec) {
            const float4 w = __ldg(norm_w + v);
            const float4 a = xr[i];
            out_row[v] = f4_to_bf16x4(make_float4(a.x * inv_rms * w.x, a.y * inv_rms * w.y,
                                                 a.z * inv_rms * w.z, a.w * inv_rms * w.w));
        }
    }
}

__global__ void __launch_bounds__(k_wr_nt, 2)
wide_res_read_norm_2pass_kernel(const float4* __restrict__ streams,
                                const float* __restrict__ read_w3,
                                const float4* __restrict__ norm_w, uint2* __restrict__ out,
                                int n_vec, float inv_dim, float eps) {
    __shared__ float s_w[k_wr_nw];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float r0 = __ldg(read_w3);
    const float r1 = __ldg(read_w3 + 1);
    const float r2 = __ldg(read_w3 + 2);

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    const float4* const s0 = streams + base;
    const float4* const s1 = s0 + n_vec;
    const float4* const s2 = s1 + n_vec;

    float ss = 0.0f;
    for (int v = tid; v < n_vec; v += k_wr_nt) {
        const float4 h0 = s0[v];
        const float4 h1 = s1[v];
        const float4 h2 = s2[v];
        const float ax = fmaf(r2, h2.x, fmaf(r1, h1.x, r0 * h0.x));
        const float ay = fmaf(r2, h2.y, fmaf(r1, h1.y, r0 * h0.y));
        const float az = fmaf(r2, h2.z, fmaf(r1, h1.z, r0 * h0.z));
        const float aw = fmaf(r2, h2.w, fmaf(r1, h1.w, r0 * h0.w));
        ss = fmaf(ax, ax, fmaf(ay, ay, fmaf(az, az, fmaf(aw, aw, ss))));
    }

    ss = warp_sum_wr(ss);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < k_wr_nw) ? s_w[lane] : 0.0f;
        tot = warp_sum_wr(tot);
        if (lane == 0) s_w[0] = rsqrtf(fmaf(tot, inv_dim, eps));
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    uint2* const out_row = out + static_cast<std::size_t>(tok) * n_vec;
    for (int v = tid; v < n_vec; v += k_wr_nt) {
        const float4 h0 = s0[v];
        const float4 h1 = s1[v];
        const float4 h2 = s2[v];
        const float4 w = __ldg(norm_w + v);
        const float ax = fmaf(r2, h2.x, fmaf(r1, h1.x, r0 * h0.x));
        const float ay = fmaf(r2, h2.y, fmaf(r1, h1.y, r0 * h0.y));
        const float az = fmaf(r2, h2.z, fmaf(r1, h1.z, r0 * h0.z));
        const float aw = fmaf(r2, h2.w, fmaf(r1, h1.w, r0 * h0.w));
        out_row[v] = f4_to_bf16x4(make_float4(ax * inv_rms * w.x, ay * inv_rms * w.y,
                                             az * inv_rms * w.z, aw * inv_rms * w.w));
    }
}

__global__ void __launch_bounds__(k_wr_nt, 4)
wide_res_write_mix_kernel(float4* __restrict__ streams, const float* __restrict__ mix_w3,
                          const float* __restrict__ write_w3, const uint2* __restrict__ update,
                          const uint2* __restrict__ extra_update,
                          const float4* __restrict__ steer_f32, int n_vec) {
    const int tok = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * k_wr_nt + static_cast<int>(threadIdx.x);
    if (v >= n_vec) return;

    const std::size_t off = static_cast<std::size_t>(tok) * n_vec + v;
    float4 u = bf16x4_to_f4(__ldg(update + off));
    if (extra_update != nullptr) {
        const float4 e = bf16x4_to_f4(__ldg(extra_update + off));
        u.x += e.x;
        u.y += e.y;
        u.z += e.z;
        u.w += e.w;
    }
    if (steer_f32 != nullptr) {
        const float4 sv = __ldg(steer_f32 + v);
        u.x += sv.x;
        u.y += sv.y;
        u.z += sv.z;
        u.w += sv.w;
    }

    const float m0 = __ldg(mix_w3);
    const float m1 = __ldg(mix_w3 + 1);
    const float m2 = __ldg(mix_w3 + 2);
    const float w0 = __ldg(write_w3);
    const float w1 = __ldg(write_w3 + 1);
    const float w2 = __ldg(write_w3 + 2);

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    float4* const s0 = streams + base + v;
    float4* const s1 = s0 + n_vec;
    float4* const s2 = s1 + n_vec;

    const float4 h0 = *s0;
    const float4 h1 = *s1;
    const float4 h2 = *s2;

    *s0 = make_float4(fmaf(m0, h0.x, w0 * u.x), fmaf(m0, h0.y, w0 * u.y),
                      fmaf(m0, h0.z, w0 * u.z), fmaf(m0, h0.w, w0 * u.w));
    *s1 = make_float4(fmaf(m1, h1.x, w1 * u.x), fmaf(m1, h1.y, w1 * u.y),
                      fmaf(m1, h1.z, w1 * u.z), fmaf(m1, h1.w, w1 * u.w));
    *s2 = make_float4(fmaf(m2, h2.x, w2 * u.x), fmaf(m2, h2.y, w2 * u.y),
                      fmaf(m2, h2.z, w2 * u.z), fmaf(m2, h2.w, w2 * u.w));
}

__global__ void __launch_bounds__(k_wr_nt, 4)
concat_bf16_rows_kernel(const uint2* __restrict__ a, const uint2* __restrict__ b,
                        uint2* __restrict__ dst, int n_vec) {
    const int row = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * k_wr_nt + static_cast<int>(threadIdx.x);
    if (v >= n_vec) return;
    const std::size_t src_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(n_vec) +
                                static_cast<std::size_t>(v);
    const std::size_t dst_row = static_cast<std::size_t>(row) * 2u * static_cast<std::size_t>(n_vec);
    dst[dst_row + static_cast<std::size_t>(v)] = __ldg(a + src_off);
    dst[dst_row + static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] = __ldg(b + src_off);
}

__global__ void __launch_bounds__(k_wr_nt, 4)
apply_logit_softcap_kernel(float* __restrict__ logits, std::size_t elems, float cap,
                           float inv_cap) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_wr_nt + static_cast<std::size_t>(threadIdx.x);
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * k_wr_nt;
    for (std::size_t i = idx; i < elems; i += stride) {
        logits[i] = cap * tanhf(logits[i] * inv_cap);
    }
}

__global__ void __launch_bounds__(k_wr_nt, 2)
argmax_and_max_prob_kernel(const float* __restrict__ logits, int vocab, int32_t* __restrict__ out_id,
                           float* __restrict__ out_prob) {
    __shared__ float s_max[k_wr_nw];
    __shared__ int32_t s_id[k_wr_nw];
    __shared__ float s_sum[k_wr_nw];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += k_wr_nt) {
        const float v = __ldg(logits + i);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_max[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < k_wr_nw) ? s_max[lane] : -3.402823466e+38f;
        int32_t wi = (lane < k_wr_nw) ? s_id[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            s_max[0] = wv;
            s_id[0] = wi;
        }
    }
    __syncthreads();

    const float gmax = s_max[0];
    float sum_exp = 0.0f;
    for (int i = tid; i < vocab; i += k_wr_nt) {
        sum_exp += expf(__ldg(logits + i) - gmax);
    }
    sum_exp = warp_sum_wr(sum_exp);
    if (lane == 0) s_sum[warp] = sum_exp;
    __syncthreads();

    if (warp == 0) {
        float ws = (lane < k_wr_nw) ? s_sum[lane] : 0.0f;
        ws = warp_sum_wr(ws);
        if (lane == 0) {
            *out_id = s_id[0];
            *out_prob = ws > 0.0f ? (1.0f / ws) : 0.0f;
        }
    }
}

}  // namespace

void wide_res_init(const void* emb_bf16, float* streams_f32, int tokens, int dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0, "wide_res_init: dim must be positive multiple of 4");
    SEPPIA_CHECK(emb_bf16 != nullptr && streams_f32 != nullptr, "wide_res_init: null pointer");
    const int n_vec = dim / 4;
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((n_vec + k_wr_nt - 1) / k_wr_nt));
    wide_res_init_kernel<<<grid, k_wr_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint2*>(emb_bf16), reinterpret_cast<float4*>(streams_f32), n_vec);
    CUDA_CHECK(cudaGetLastError());
}

void wide_res_read_norm(const float* streams_f32, const float* read_w3, const float* norm_w,
                        void* out_bf16, int tokens, int dim, float eps, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_read_norm: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && read_w3 != nullptr && norm_w != nullptr &&
                     out_bf16 != nullptr,
                 "wide_res_read_norm: null pointer");
    const int n_vec = dim / 4;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    auto s = static_cast<cudaStream_t>(stream);
    if (n_vec <= k_wr_max_vecs_per_thr * k_wr_nt) {
        wide_res_read_norm_fast_kernel<<<static_cast<unsigned>(tokens), k_wr_nt, 0, s>>>(
            reinterpret_cast<const float4*>(streams_f32), read_w3,
            reinterpret_cast<const float4*>(norm_w), static_cast<uint2*>(out_bf16), n_vec, inv_dim,
            eps);
    } else {
        wide_res_read_norm_2pass_kernel<<<static_cast<unsigned>(tokens), k_wr_nt, 0, s>>>(
            reinterpret_cast<const float4*>(streams_f32), read_w3,
            reinterpret_cast<const float4*>(norm_w), static_cast<uint2*>(out_bf16), n_vec, inv_dim,
            eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

void wide_res_write_mix(float* streams_f32, const float* mix_w3, const float* write_w3,
                        const void* update_bf16, const void* extra_update_bf16, int tokens,
                        int dim, Stream stream, const float* steer_f32) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_write_mix: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && mix_w3 != nullptr && write_w3 != nullptr &&
                     update_bf16 != nullptr,
                 "wide_res_write_mix: null pointer");
    const int n_vec = dim / 4;
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((n_vec + k_wr_nt - 1) / k_wr_nt));
    wide_res_write_mix_kernel<<<grid, k_wr_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<float4*>(streams_f32), mix_w3, write_w3,
        static_cast<const uint2*>(update_bf16), static_cast<const uint2*>(extra_update_bf16),
        reinterpret_cast<const float4*>(steer_f32), n_vec);
    CUDA_CHECK(cudaGetLastError());
}

void concat_bf16_rows(const void* a_bf16, const void* b_bf16, void* dst_bf16, int rows, int dim,
                      Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0, "concat_bf16_rows: dim must be positive multiple of 4");
    SEPPIA_CHECK(a_bf16 != nullptr && b_bf16 != nullptr && dst_bf16 != nullptr,
                 "concat_bf16_rows: null pointer");
    const int n_vec = dim / 4;
    const dim3 grid(static_cast<unsigned>(rows),
                    static_cast<unsigned>((n_vec + k_wr_nt - 1) / k_wr_nt));
    concat_bf16_rows_kernel<<<grid, k_wr_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint2*>(a_bf16), static_cast<const uint2*>(b_bf16),
        static_cast<uint2*>(dst_bf16), n_vec);
    CUDA_CHECK(cudaGetLastError());
}

void apply_logit_softcap_f32(float* logits_f32, std::size_t elems, float cap, Stream stream) {
    if (elems == 0 || cap <= 0.0f) return;
    SEPPIA_CHECK(logits_f32 != nullptr, "apply_logit_softcap_f32: null pointer");
    const std::size_t blocks = std::min<std::size_t>((elems + k_wr_nt - 1) / k_wr_nt, 4096u);
    apply_logit_softcap_kernel<<<static_cast<unsigned>(blocks), k_wr_nt, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
        logits_f32, elems, cap, 1.0f / cap);
    CUDA_CHECK(cudaGetLastError());
}

void argmax_and_max_prob_f32(const float* logits_f32, int vocab, int32_t* out_id, float* out_prob,
                             Stream stream) {
    SEPPIA_CHECK(logits_f32 != nullptr && out_id != nullptr && out_prob != nullptr && vocab > 0,
                 "argmax_and_max_prob_f32: invalid arguments");
    argmax_and_max_prob_kernel<<<1, k_wr_nt, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_f32, vocab, out_id, out_prob);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::nemochonk::kernels_nc
