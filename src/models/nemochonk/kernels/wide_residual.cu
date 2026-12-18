#include "models/nemochonk/kernels.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/q8_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_wr_nt = 256;
constexpr int k_wr_nw = k_wr_nt / 32;
constexpr int k_wr_fused_max_dim = 6144;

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

__device__ __forceinline__ float wr_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    }
    return x;
}

template <bool EmitQ8, bool NeedsSum>
__device__ __forceinline__ void emit_norm_from_smem(const float* s_mix,
                                                    const float* __restrict__ norm_w,
                                                    __nv_bfloat16* __restrict__ out_row,
                                                    int32_t* __restrict__ q8_qs,
                                                    float2* __restrict__ q8_ds, int tok, int dim,
                                                    float inv_rms, int warp, int lane) {
    const int nblocks = dim >> 5;
    const std::size_t tok_blk_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(nblocks);
    for (int blk = warp; blk < nblocks; blk += k_wr_nw) {
        const int c = (blk << 5) + lane;
        const float w = kernels::ld_ro_weight_f32(norm_w + c);
        const __nv_bfloat16 bf = __float2bfloat16_rn(s_mix[c] * inv_rms * w);
        out_row[c] = bf;
        if constexpr (EmitQ8) {
            const float qv = __bfloat162float(bf);
            const std::size_t gblk = tok_blk_base + static_cast<std::size_t>(blk);
            float d = 0.0f;
            float s = 0.0f;
            kernels::q8::quantize_f32_warp32<NeedsSum>(qv, q8_qs + gblk * 8u, d, &s, lane);
            if (lane == 0) q8_ds[gblk] = make_float2(d, s);
        }
    }
}

__global__ void __launch_bounds__(k_wr_nt, 4)
wide_res_init_kernel(const uint2* __restrict__ emb, float4* __restrict__ streams, int n_vec) {
    const int tok = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * k_wr_nt + static_cast<int>(threadIdx.x);
    if (v >= n_vec) return;
    const float4 x =
        bf16x4_to_f4(kernels::pdl_load_gpu_relaxed_u2(emb + static_cast<std::size_t>(tok) * n_vec + v));
    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    streams[base + static_cast<std::size_t>(v)] = x;
    streams[base + static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] = x;
    streams[base + 2u * static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] = x;
}

template <bool HasWrite, bool DualOut, bool EmitQ8, bool NeedsSum>
__global__ void __launch_bounds__(k_wr_nt, 2)
wide_res_fused_kernel(float4* __restrict__ streams, const float* __restrict__ mix_w3,
                      const float* __restrict__ write_w3, const uint2* __restrict__ update,
                      const uint2* __restrict__ extra_update, const float4* __restrict__ steer_f32,
                      const float* __restrict__ read0_w3, const float* __restrict__ norm0_w,
                      __nv_bfloat16* __restrict__ out0, int32_t* __restrict__ q8_qs,
                      float2* __restrict__ q8_ds, const float* __restrict__ read1_w3,
                      const float* __restrict__ norm1_w, __nv_bfloat16* __restrict__ out1, int dim,
                      float inv_dim, float eps) {
    extern __shared__ float s_mix[];
    __shared__ float s_w[2][k_wr_nw];

    kernels::pdl_wait();

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_vec = dim >> 2;

    const float r00 = kernels::ld_ro_weight_f32(read0_w3);
    const float r01 = kernels::ld_ro_weight_f32(read0_w3 + 1);
    const float r02 = kernels::ld_ro_weight_f32(read0_w3 + 2);

    float r10 = 0.0f;
    float r11 = 0.0f;
    float r12 = 0.0f;
    if constexpr (DualOut) {
        r10 = kernels::ld_ro_weight_f32(read1_w3);
        r11 = kernels::ld_ro_weight_f32(read1_w3 + 1);
        r12 = kernels::ld_ro_weight_f32(read1_w3 + 2);
    }

    float m0 = 0.0f;
    float m1 = 0.0f;
    float m2 = 0.0f;
    float w0 = 0.0f;
    float w1 = 0.0f;
    float w2 = 0.0f;
    if constexpr (HasWrite) {
        m0 = kernels::ld_ro_weight_f32(mix_w3);
        m1 = kernels::ld_ro_weight_f32(mix_w3 + 1);
        m2 = kernels::ld_ro_weight_f32(mix_w3 + 2);
        w0 = kernels::ld_ro_weight_f32(write_w3);
        w1 = kernels::ld_ro_weight_f32(write_w3 + 1);
        w2 = kernels::ld_ro_weight_f32(write_w3 + 2);
    }

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    float4* const s0 = streams + base;
    float4* const s1 = s0 + n_vec;
    float4* const s2 = s1 + n_vec;

    float* const smix0 = s_mix;
    float* const smix1 = DualOut ? (s_mix + dim) : nullptr;

    float ss0 = 0.0f;
    float ss1 = 0.0f;
    for (int v = tid; v < n_vec; v += k_wr_nt) {
        float4 h0 = kernels::pdl_load_gpu_relaxed_f32x4(s0 + v);
        float4 h1 = kernels::pdl_load_gpu_relaxed_f32x4(s1 + v);
        float4 h2 = kernels::pdl_load_gpu_relaxed_f32x4(s2 + v);

        if constexpr (HasWrite) {
            const std::size_t off = static_cast<std::size_t>(tok) * n_vec + v;
            float4 u = bf16x4_to_f4(kernels::pdl_load_gpu_relaxed_u2(update + off));
            if (extra_update != nullptr) {
                const float4 e = bf16x4_to_f4(kernels::pdl_load_gpu_relaxed_u2(extra_update + off));
                u.x += e.x;
                u.y += e.y;
                u.z += e.z;
                u.w += e.w;
            }
            if (steer_f32 != nullptr) {
                const float4 sv = kernels::ld_ro_weight_f32x4(steer_f32 + v);
                u.x += sv.x;
                u.y += sv.y;
                u.z += sv.z;
                u.w += sv.w;
            }
            h0 = make_float4(fmaf(m0, h0.x, w0 * u.x), fmaf(m0, h0.y, w0 * u.y),
                             fmaf(m0, h0.z, w0 * u.z), fmaf(m0, h0.w, w0 * u.w));
            h1 = make_float4(fmaf(m1, h1.x, w1 * u.x), fmaf(m1, h1.y, w1 * u.y),
                             fmaf(m1, h1.z, w1 * u.z), fmaf(m1, h1.w, w1 * u.w));
            h2 = make_float4(fmaf(m2, h2.x, w2 * u.x), fmaf(m2, h2.y, w2 * u.y),
                             fmaf(m2, h2.z, w2 * u.z), fmaf(m2, h2.w, w2 * u.w));
            s0[v] = h0;
            s1[v] = h1;
            s2[v] = h2;
        }

        const float4 a0 = make_float4(fmaf(r02, h2.x, fmaf(r01, h1.x, r00 * h0.x)),
                                      fmaf(r02, h2.y, fmaf(r01, h1.y, r00 * h0.y)),
                                      fmaf(r02, h2.z, fmaf(r01, h1.z, r00 * h0.z)),
                                      fmaf(r02, h2.w, fmaf(r01, h1.w, r00 * h0.w)));
        *reinterpret_cast<float4*>(smix0 + (v << 2)) = a0;
        ss0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss0))));

        if constexpr (DualOut) {
            const float4 a1 = make_float4(fmaf(r12, h2.x, fmaf(r11, h1.x, r10 * h0.x)),
                                          fmaf(r12, h2.y, fmaf(r11, h1.y, r10 * h0.y)),
                                          fmaf(r12, h2.z, fmaf(r11, h1.z, r10 * h0.z)),
                                          fmaf(r12, h2.w, fmaf(r11, h1.w, r10 * h0.w)));
            *reinterpret_cast<float4*>(smix1 + (v << 2)) = a1;
            ss1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss1))));
        }
    }

    ss0 = wr_warp_sum(ss0);
    if (lane == 0) s_w[0][warp] = ss0;
    if constexpr (DualOut) {
        ss1 = wr_warp_sum(ss1);
        if (lane == 0) s_w[1][warp] = ss1;
    }
    __syncthreads();

    if (warp == 0) {
        float tot0 = (lane < k_wr_nw) ? s_w[0][lane] : 0.0f;
        tot0 = wr_warp_sum(tot0);
        if (lane == 0) s_w[0][0] = rsqrtf(fmaf(tot0, inv_dim, eps));
    }
    if constexpr (DualOut) {
        if (warp == 1) {
            float tot1 = (lane < k_wr_nw) ? s_w[1][lane] : 0.0f;
            tot1 = wr_warp_sum(tot1);
            if (lane == 0) s_w[1][0] = rsqrtf(fmaf(tot1, inv_dim, eps));
        }
    }
    __syncthreads();

    const float inv_rms0 = s_w[0][0];
    __nv_bfloat16* const out0_row = out0 + static_cast<std::size_t>(tok) * dim;
    emit_norm_from_smem<EmitQ8, NeedsSum>(smix0, norm0_w, out0_row, q8_qs, q8_ds, tok, dim,
                                          inv_rms0, warp, lane);

    if constexpr (DualOut) {
        const float inv_rms1 = s_w[1][0];
        __nv_bfloat16* const out1_row = out1 + static_cast<std::size_t>(tok) * dim;
        emit_norm_from_smem<false, false>(smix1, norm1_w, out1_row, nullptr, nullptr, tok, dim,
                                          inv_rms1, warp, lane);
    }

    kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_wr_nt, 2)
wide_res_read_norm_2pass_kernel(const float4* __restrict__ streams,
                                const float* __restrict__ read_w3,
                                const float4* __restrict__ norm_w, uint2* __restrict__ out,
                                int n_vec, float inv_dim, float eps) {
    __shared__ float s_w[k_wr_nw];
    kernels::pdl_wait();

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float r0 = kernels::ld_ro_weight_f32(read_w3);
    const float r1 = kernels::ld_ro_weight_f32(read_w3 + 1);
    const float r2 = kernels::ld_ro_weight_f32(read_w3 + 2);

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    const float4* const s0 = streams + base;
    const float4* const s1 = s0 + n_vec;
    const float4* const s2 = s1 + n_vec;

    float ss = 0.0f;
    for (int v = tid; v < n_vec; v += k_wr_nt) {
        const float4 h0 = kernels::pdl_load_gpu_relaxed_f32x4(s0 + v);
        const float4 h1 = kernels::pdl_load_gpu_relaxed_f32x4(s1 + v);
        const float4 h2 = kernels::pdl_load_gpu_relaxed_f32x4(s2 + v);
        const float ax = fmaf(r2, h2.x, fmaf(r1, h1.x, r0 * h0.x));
        const float ay = fmaf(r2, h2.y, fmaf(r1, h1.y, r0 * h0.y));
        const float az = fmaf(r2, h2.z, fmaf(r1, h1.z, r0 * h0.z));
        const float aw = fmaf(r2, h2.w, fmaf(r1, h1.w, r0 * h0.w));
        ss = fmaf(ax, ax, fmaf(ay, ay, fmaf(az, az, fmaf(aw, aw, ss))));
    }

    ss = wr_warp_sum(ss);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < k_wr_nw) ? s_w[lane] : 0.0f;
        tot = wr_warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(fmaf(tot, inv_dim, eps));
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    uint2* const out_row = out + static_cast<std::size_t>(tok) * n_vec;
    for (int v = tid; v < n_vec; v += k_wr_nt) {
        const float4 h0 = kernels::pdl_load_gpu_relaxed_f32x4(s0 + v);
        const float4 h1 = kernels::pdl_load_gpu_relaxed_f32x4(s1 + v);
        const float4 h2 = kernels::pdl_load_gpu_relaxed_f32x4(s2 + v);
        const float4 w = kernels::ld_ro_weight_f32x4(norm_w + v);
        const float ax = fmaf(r2, h2.x, fmaf(r1, h1.x, r0 * h0.x));
        const float ay = fmaf(r2, h2.y, fmaf(r1, h1.y, r0 * h0.y));
        const float az = fmaf(r2, h2.z, fmaf(r1, h1.z, r0 * h0.z));
        const float aw = fmaf(r2, h2.w, fmaf(r1, h1.w, r0 * h0.w));
        out_row[v] = f4_to_bf16x4(make_float4(ax * inv_rms * w.x, ay * inv_rms * w.y,
                                             az * inv_rms * w.z, aw * inv_rms * w.w));
    }
    kernels::pdl_trigger();
}

__global__ void __launch_bounds__(k_wr_nt, 4)
wide_res_write_mix_kernel(float4* __restrict__ streams, const float* __restrict__ mix_w3,
                          const float* __restrict__ write_w3, const uint2* __restrict__ update,
                          const uint2* __restrict__ extra_update,
                          const float4* __restrict__ steer_f32, int n_vec) {
    kernels::pdl_wait();
    const int tok = static_cast<int>(blockIdx.x);
    const int v = static_cast<int>(blockIdx.y) * k_wr_nt + static_cast<int>(threadIdx.x);
    if (v >= n_vec) return;

    const std::size_t off = static_cast<std::size_t>(tok) * n_vec + v;
    float4 u = bf16x4_to_f4(kernels::pdl_load_gpu_relaxed_u2(update + off));
    if (extra_update != nullptr) {
        const float4 e = bf16x4_to_f4(kernels::pdl_load_gpu_relaxed_u2(extra_update + off));
        u.x += e.x;
        u.y += e.y;
        u.z += e.z;
        u.w += e.w;
    }
    if (steer_f32 != nullptr) {
        const float4 sv = kernels::ld_ro_weight_f32x4(steer_f32 + v);
        u.x += sv.x;
        u.y += sv.y;
        u.z += sv.z;
        u.w += sv.w;
    }

    const float m0 = kernels::ld_ro_weight_f32(mix_w3);
    const float m1 = kernels::ld_ro_weight_f32(mix_w3 + 1);
    const float m2 = kernels::ld_ro_weight_f32(mix_w3 + 2);
    const float w0 = kernels::ld_ro_weight_f32(write_w3);
    const float w1 = kernels::ld_ro_weight_f32(write_w3 + 1);
    const float w2 = kernels::ld_ro_weight_f32(write_w3 + 2);

    const std::size_t base = static_cast<std::size_t>(tok) * 3u * static_cast<std::size_t>(n_vec);
    float4* const s0 = streams + base + v;
    float4* const s1 = s0 + n_vec;
    float4* const s2 = s1 + n_vec;

    const float4 h0 = kernels::pdl_load_gpu_relaxed_f32x4(s0);
    const float4 h1 = kernels::pdl_load_gpu_relaxed_f32x4(s1);
    const float4 h2 = kernels::pdl_load_gpu_relaxed_f32x4(s2);

    *s0 = make_float4(fmaf(m0, h0.x, w0 * u.x), fmaf(m0, h0.y, w0 * u.y),
                      fmaf(m0, h0.z, w0 * u.z), fmaf(m0, h0.w, w0 * u.w));
    *s1 = make_float4(fmaf(m1, h1.x, w1 * u.x), fmaf(m1, h1.y, w1 * u.y),
                      fmaf(m1, h1.z, w1 * u.z), fmaf(m1, h1.w, w1 * u.w));
    *s2 = make_float4(fmaf(m2, h2.x, w2 * u.x), fmaf(m2, h2.y, w2 * u.y),
                      fmaf(m2, h2.z, w2 * u.z), fmaf(m2, h2.w, w2 * u.w));
    kernels::pdl_trigger();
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
    dst[dst_row + static_cast<std::size_t>(v)] = kernels::pdl_load_gpu_relaxed_u2(a + src_off);
    dst[dst_row + static_cast<std::size_t>(n_vec) + static_cast<std::size_t>(v)] =
        kernels::pdl_load_gpu_relaxed_u2(b + src_off);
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
        const float v = kernels::pdl_load_gpu_relaxed_f32(logits + i);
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
        sum_exp += expf(kernels::pdl_load_gpu_relaxed_f32(logits + i) - gmax);
    }
    sum_exp = wr_warp_sum(sum_exp);
    if (lane == 0) s_sum[warp] = sum_exp;
    __syncthreads();

    if (warp == 0) {
        float ws = (lane < k_wr_nw) ? s_sum[lane] : 0.0f;
        ws = wr_warp_sum(ws);
        if (lane == 0) {
            *out_id = s_id[0];
            *out_prob = ws > 0.0f ? (1.0f / ws) : 0.0f;
        }
    }
}

template <bool HasWrite, bool DualOut, bool EmitQ8, bool NeedsSum>
void dispatch_wide_res_fused_one(dim3 grid, dim3 block, std::size_t dyn_smem, cudaStream_t s,
                                 bool enable_pdl, float4* streams4, const float* mix_w3,
                                 const float* write_w3, const uint2* upd2, const uint2* ext2,
                                 const float4* steer4, const float* r0, const float* n0,
                                 __nv_bfloat16* o0, int32_t* q8_qs, float2* ds2, const float* r1,
                                 const float* n1, __nv_bfloat16* o1, int dim, float inv_dim,
                                 float eps) {
    if (dyn_smem + 64u > 49152u) {
        kernels::set_dynamic_smem_once(wide_res_fused_kernel<HasWrite, DualOut, EmitQ8, NeedsSum>,
                                       dyn_smem);
    }
    CUDA_CHECK(kernels::pdl_launch(wide_res_fused_kernel<HasWrite, DualOut, EmitQ8, NeedsSum>, grid,
                                   block, dyn_smem, s, enable_pdl, streams4, mix_w3, write_w3, upd2,
                                   ext2, steer4, r0, n0, o0, q8_qs, ds2, r1, n1, o1, dim, inv_dim,
                                   eps));
}

template <bool HasWrite, bool DualOut>
void launch_wide_res_fused(float* streams_f32, const float* mix_w3, const float* write_w3,
                           const void* update_bf16, const void* extra_update_bf16,
                           const float* steer_f32, const WideResOutSpec& out0,
                           const WideResOutSpec* out1, int tokens, int dim, float eps,
                           Stream stream, bool enable_pdl) {
    const std::size_t dyn_smem =
        static_cast<std::size_t>(DualOut ? 2 : 1) * static_cast<std::size_t>(dim) * sizeof(float);
    const float inv_dim = 1.0f / static_cast<float>(dim);
    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(tokens));
    const dim3 block(k_wr_nt);
    const bool emit_q8 = (out0.q8_qs != nullptr && out0.q8_ds != nullptr);
    const bool needs_sum = emit_q8 && out0.q8_needs_sum;
    auto* const streams4 = reinterpret_cast<float4*>(streams_f32);
    auto* const upd2 = static_cast<const uint2*>(update_bf16);
    auto* const ext2 = static_cast<const uint2*>(extra_update_bf16);
    auto* const steer4 = reinterpret_cast<const float4*>(steer_f32);
    auto* const o0 = static_cast<__nv_bfloat16*>(out0.out_bf16);
    auto* const ds2 = reinterpret_cast<float2*>(out0.q8_ds);
    const float* const r1 = DualOut ? out1->read_w3 : nullptr;
    const float* const n1 = DualOut ? out1->norm_w : nullptr;
    auto* const o1 = DualOut ? static_cast<__nv_bfloat16*>(out1->out_bf16) : nullptr;

    if (!emit_q8) {
        dispatch_wide_res_fused_one<HasWrite, DualOut, false, false>(
            grid, block, dyn_smem, s, enable_pdl, streams4, mix_w3, write_w3, upd2, ext2, steer4,
            out0.read_w3, out0.norm_w, o0, out0.q8_qs, ds2, r1, n1, o1, dim, inv_dim, eps);
    } else if (needs_sum) {
        dispatch_wide_res_fused_one<HasWrite, DualOut, true, true>(
            grid, block, dyn_smem, s, enable_pdl, streams4, mix_w3, write_w3, upd2, ext2, steer4,
            out0.read_w3, out0.norm_w, o0, out0.q8_qs, ds2, r1, n1, o1, dim, inv_dim, eps);
    } else {
        dispatch_wide_res_fused_one<HasWrite, DualOut, true, false>(
            grid, block, dyn_smem, s, enable_pdl, streams4, mix_w3, write_w3, upd2, ext2, steer4,
            out0.read_w3, out0.norm_w, o0, out0.q8_qs, ds2, r1, n1, o1, dim, inv_dim, eps);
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
                        void* out_bf16, int tokens, int dim, float eps, Stream stream,
                        int32_t* q8_qs, float* q8_ds, bool q8_needs_sum, bool enable_pdl) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_read_norm: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && read_w3 != nullptr && norm_w != nullptr &&
                     out_bf16 != nullptr,
                 "wide_res_read_norm: null pointer");
    const bool can_fused = (dim <= k_wr_fused_max_dim) && ((dim & 31) == 0);
    if (can_fused) {
        const WideResOutSpec o0{read_w3, norm_w, out_bf16, q8_qs, q8_ds, q8_needs_sum};
        launch_wide_res_fused<false, false>(const_cast<float*>(streams_f32), nullptr, nullptr,
                                            nullptr, nullptr, nullptr, o0, nullptr, tokens, dim,
                                            eps, stream, enable_pdl);
        return;
    }
    SEPPIA_CHECK(q8_qs == nullptr && q8_ds == nullptr,
                 "wide_res_read_norm: Q8 emit requires dim <= 6144 and dim % 32 == 0");
    const int n_vec = dim / 4;
    const float inv_dim = 1.0f / static_cast<float>(dim);
    CUDA_CHECK(kernels::pdl_launch(
        wide_res_read_norm_2pass_kernel, dim3(static_cast<unsigned>(tokens)), dim3(k_wr_nt), 0,
        static_cast<cudaStream_t>(stream), enable_pdl,
        reinterpret_cast<const float4*>(streams_f32), read_w3,
        reinterpret_cast<const float4*>(norm_w), static_cast<uint2*>(out_bf16), n_vec, inv_dim,
        eps));
}

void wide_res_read_norm_dual(const float* streams_f32, const WideResOutSpec& out0,
                             const WideResOutSpec& out1, int tokens, int dim, float eps,
                             Stream stream, bool enable_pdl) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_read_norm_dual: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && out0.read_w3 != nullptr && out0.norm_w != nullptr &&
                     out0.out_bf16 != nullptr && out1.read_w3 != nullptr &&
                     out1.norm_w != nullptr && out1.out_bf16 != nullptr,
                 "wide_res_read_norm_dual: null pointer");
    if (dim <= k_wr_fused_max_dim && (dim & 31) == 0) {
        launch_wide_res_fused<false, true>(const_cast<float*>(streams_f32), nullptr, nullptr,
                                           nullptr, nullptr, nullptr, out0, &out1, tokens, dim, eps,
                                           stream, enable_pdl);
        return;
    }
    wide_res_read_norm(streams_f32, out0.read_w3, out0.norm_w, out0.out_bf16, tokens, dim, eps,
                       stream, out0.q8_qs, out0.q8_ds, out0.q8_needs_sum, enable_pdl);
    wide_res_read_norm(streams_f32, out1.read_w3, out1.norm_w, out1.out_bf16, tokens, dim, eps,
                       stream, nullptr, nullptr, false, enable_pdl);
}

void wide_res_write_mix(float* streams_f32, const float* mix_w3, const float* write_w3,
                        const void* update_bf16, const void* extra_update_bf16, int tokens,
                        int dim, Stream stream, const float* steer_f32, bool enable_pdl) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_write_mix: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && mix_w3 != nullptr && write_w3 != nullptr &&
                     update_bf16 != nullptr,
                 "wide_res_write_mix: null pointer");
    const int n_vec = dim / 4;
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((n_vec + k_wr_nt - 1) / k_wr_nt));
    CUDA_CHECK(kernels::pdl_launch(
        wide_res_write_mix_kernel, grid, dim3(k_wr_nt), 0, static_cast<cudaStream_t>(stream),
        enable_pdl, reinterpret_cast<float4*>(streams_f32), mix_w3, write_w3,
        static_cast<const uint2*>(update_bf16), static_cast<const uint2*>(extra_update_bf16),
        reinterpret_cast<const float4*>(steer_f32), n_vec));
}

void wide_res_write_mix_read_norm(float* streams_f32, const float* mix_w3, const float* write_w3,
                                  const void* update_bf16, const void* extra_update_bf16,
                                  const float* steer_f32, const WideResOutSpec& out0,
                                  const WideResOutSpec* out1, int tokens, int dim, float eps,
                                  Stream stream, bool enable_pdl) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(dim > 0 && (dim % 4) == 0,
                 "wide_res_write_mix_read_norm: dim must be positive multiple of 4");
    SEPPIA_CHECK(streams_f32 != nullptr && mix_w3 != nullptr && write_w3 != nullptr &&
                     update_bf16 != nullptr && out0.read_w3 != nullptr && out0.norm_w != nullptr &&
                     out0.out_bf16 != nullptr,
                 "wide_res_write_mix_read_norm: null pointer");
    const bool dual = (out1 != nullptr && out1->out_bf16 != nullptr);
    if (dual) {
        SEPPIA_CHECK(out1->read_w3 != nullptr && out1->norm_w != nullptr,
                     "wide_res_write_mix_read_norm: null out1 weights");
    }
    if (dim <= k_wr_fused_max_dim && (dim & 31) == 0) {
        if (dual) {
            launch_wide_res_fused<true, true>(streams_f32, mix_w3, write_w3, update_bf16,
                                              extra_update_bf16, steer_f32, out0, out1, tokens, dim,
                                              eps, stream, enable_pdl);
        } else {
            launch_wide_res_fused<true, false>(streams_f32, mix_w3, write_w3, update_bf16,
                                               extra_update_bf16, steer_f32, out0, nullptr, tokens,
                                               dim, eps, stream, enable_pdl);
        }
        return;
    }
    wide_res_write_mix(streams_f32, mix_w3, write_w3, update_bf16, extra_update_bf16, tokens, dim,
                       stream, steer_f32, enable_pdl);
    wide_res_read_norm(streams_f32, out0.read_w3, out0.norm_w, out0.out_bf16, tokens, dim, eps,
                       stream, out0.q8_qs, out0.q8_ds, out0.q8_needs_sum, enable_pdl);
    if (dual) {
        wide_res_read_norm(streams_f32, out1->read_w3, out1->norm_w, out1->out_bf16, tokens, dim,
                           eps, stream, nullptr, nullptr, false, enable_pdl);
    }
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
