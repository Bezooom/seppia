#include "kernels/attn/mla.h"
#include "kernels/attn/mla_common.cuh"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::mla {
namespace {

using namespace detail;

__device__ __forceinline__ void pack_one_row_fp4_cta256(const float* __restrict__ row_f32,
                                                        uint8_t* __restrict__ dst_row) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blk = tid >> 3;
    const int sub = tid & 7;
    const uint32_t gmask = 0xFFu << ((tid & 31) & ~7);

    const float v0 = row_f32[blk * 16 + sub * 2];
    const float v1 = row_f32[blk * 16 + sub * 2 + 1];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    amax = fmaxf(amax, k_fp4_amax_floor);

    const uint8_t sc_raw = f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
    const float sc_eff = fp8_e4m3_to_f32(sc_raw);
    const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;

    const uint8_t q0 = quant_e2m1_nibble(v0 * inv_sc);
    const uint8_t q1 = quant_e2m1_nibble(v1 * inv_sc);
    dst_row[blk * 8 + sub] = static_cast<uint8_t>(q0 | (q1 << 4));
    if (sub == 0) {
        dst_row[(k_latent_dim / 2) + blk] = sc_raw;
    }
}

__device__ __forceinline__ void pack_one_row_fp16_cta256(const float* __restrict__ row_f32,
                                                         uint8_t* __restrict__ dst_row) {
    const int tid = static_cast<int>(threadIdx.x);
    auto* dst = reinterpret_cast<__half2*>(dst_row);
    dst[tid] = __floats2half2_rn(row_f32[tid * 2], row_f32[tid * 2 + 1]);
}

__global__ void __launch_bounds__(256)
pack_window_fp8_kernel(const __nv_bfloat16* __restrict__ src, int count, int start_pos,
                       const int32_t* __restrict__ pos_dev, int ring_slots,
                       uint8_t* __restrict__ ring_out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int blk = tid >> 4;
    const int sub = tid & 15;
    const uint32_t gmask = 0xFFFFu << ((tid & 31) & ~15);

    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + row) : (start_pos + row);
    const int slot = ((pos % ring_slots) + ring_slots) % ring_slots;

    const __nv_bfloat16* xrow = src + static_cast<std::size_t>(row) * k_latent_dim;
    const float v0 = __bfloat162float(xrow[blk * 32 + sub * 2]);
    const float v1 = __bfloat162float(xrow[blk * 32 + sub * 2 + 1]);

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    amax = fmaxf(amax, k_fp8_amax_floor);

    const uint8_t exp_b = ceil_ue8m0_exp(amax * (1.0f / 448.0f));
    const float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254u - exp_b));

    uint8_t* dst = ring_out + static_cast<std::size_t>(slot) * k_window_row_fp8_bytes;
    dst[blk * 32 + sub * 2] = f32_to_fp8_e4m3(v0 * inv_sc);
    dst[blk * 32 + sub * 2 + 1] = f32_to_fp8_e4m3(v1 * inv_sc);
    if (sub == 0) {
        dst[k_latent_dim + blk] = exp_b;
    }
}

__global__ void __launch_bounds__(256)
pack_window_fp16_kernel(const __nv_bfloat16* __restrict__ src, int count, int start_pos,
                        const int32_t* __restrict__ pos_dev, int ring_slots,
                        uint8_t* __restrict__ ring_out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + row) : (start_pos + row);
    const int slot = ((pos % ring_slots) + ring_slots) % ring_slots;
    const __nv_bfloat16* xrow = src + static_cast<std::size_t>(row) * k_latent_dim;
    auto* dst = reinterpret_cast<__half2*>(
        ring_out + static_cast<std::size_t>(slot) * k_latent_row_fp16_bytes);
    dst[tid] = __floats2half2_rn(__bfloat162float(xrow[tid * 2]),
                                 __bfloat162float(xrow[tid * 2 + 1]));
}

__global__ void __launch_bounds__(256)
pack_compressed_fp4_kernel(const __nv_bfloat16* __restrict__ src, int count, int dst_offset,
                           const int32_t* __restrict__ dst_offset_dev,
                           uint8_t* __restrict__ cache_out, const int32_t* __restrict__ block_table,
                           int page_tokens) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    __shared__ float row_f32[k_latent_dim];
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xrow = src + static_cast<std::size_t>(row) * k_latent_dim;
    row_f32[tid * 2] = __bfloat162float(xrow[tid * 2]);
    row_f32[tid * 2 + 1] = __bfloat162float(xrow[tid * 2 + 1]);
    __syncthreads();

    const int base = (dst_offset_dev != nullptr) ? __ldg(dst_offset_dev) : dst_offset;
    const std::size_t off =
        paged_row_offset(base + row, k_compressed_row_fp4_bytes, block_table, page_tokens);
    pack_one_row_fp4_cta256(row_f32, cache_out + off);
}

__global__ void __launch_bounds__(256)
pack_compressed_fp16_kernel(const __nv_bfloat16* __restrict__ src, int count, int dst_offset,
                            const int32_t* __restrict__ dst_offset_dev,
                            uint8_t* __restrict__ cache_out,
                            const int32_t* __restrict__ block_table, int page_tokens) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xrow = src + static_cast<std::size_t>(row) * k_latent_dim;
    const int base = (dst_offset_dev != nullptr) ? __ldg(dst_offset_dev) : dst_offset;
    const std::size_t off =
        paged_row_offset(base + row, k_latent_row_fp16_bytes, block_table, page_tokens);
    auto* dst = reinterpret_cast<__half2*>(cache_out + off);
    dst[tid] = __floats2half2_rn(__bfloat162float(xrow[tid * 2]),
                                 __bfloat162float(xrow[tid * 2 + 1]));
}

__device__ __forceinline__ float block_sum_256(float val, float (&sm)[8]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    val = warp_reduce_sum(val);
    if (lane == 0) sm[warp] = val;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 4);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
    tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
    return __shfl_sync(0xFFFFFFFFu, tot, 0);
}

__device__ __forceinline__ void apply_rms_norm_256(float* row_f32, const float* norm_w,
                                                   float rms_eps, float (&sm)[8]) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v0 = row_f32[tid * 2];
    const float v1 = row_f32[tid * 2 + 1];
    const float ss = block_sum_256(v0 * v0 + v1 * v1, sm);
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(k_latent_dim)) + rms_eps);
    const float w0 = norm_w ? __ldg(norm_w + tid * 2) : 1.0f;
    const float w1 = norm_w ? __ldg(norm_w + tid * 2 + 1) : 1.0f;
    row_f32[tid * 2] = v0 * inv * w0;
    row_f32[tid * 2 + 1] = v1 * inv * w1;
    __syncthreads();
}

__global__ void __launch_bounds__(256)
compress_ratio1_kernel(const __nv_bfloat16* __restrict__ src, int count,
                       const float* __restrict__ norm_w, float rms_eps,
                       __nv_bfloat16* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= count) return;
    __shared__ float row_f32[k_latent_dim];
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xr = src + static_cast<std::size_t>(row) * k_latent_dim;
    row_f32[tid * 2] = __bfloat162float(xr[tid * 2]);
    row_f32[tid * 2 + 1] = __bfloat162float(xr[tid * 2 + 1]);
    __syncthreads();
    if (norm_w != nullptr) {
        apply_rms_norm_256(row_f32, norm_w, rms_eps, sm);
    }
    __nv_bfloat16* dst = out + static_cast<std::size_t>(row) * k_latent_dim;
    dst[tid * 2] = __float2bfloat16_rn(row_f32[tid * 2]);
    dst[tid * 2 + 1] = __float2bfloat16_rn(row_f32[tid * 2 + 1]);
}

__global__ void __launch_bounds__(256)
compress_ratio2_pool_kernel(const __nv_bfloat16* __restrict__ src, int count,
                            const float* __restrict__ gate_w, const float* __restrict__ norm_w,
                            float rms_eps, CompressState state, __nv_bfloat16* __restrict__ out,
                            int32_t* __restrict__ out_count_dev) {
    __shared__ float sm[8];
    __shared__ float row_f32[k_latent_dim];
    const int tid = static_cast<int>(threadIdx.x);
    const int prev_valid = (state.state_valid != nullptr) ? __ldg(state.state_valid) : 0;
    const int total = prev_valid + count;
    const int n_pairs = total >> 1;
    const int pair = static_cast<int>(blockIdx.x);

    if (pair < n_pairs) {
        const int idx0 = pair * 2;
        const int idx1 = idx0 + 1;
        float a0, a1, b0, b1;
        float s0 = 0.0f;
        if (idx0 == 0 && prev_valid != 0) {
            a0 = state.state_kv[tid * 2];
            a1 = state.state_kv[tid * 2 + 1];
            s0 = *state.state_score;
        } else {
            const int src_i = idx0 - prev_valid;
            const __nv_bfloat16* xr = src + static_cast<std::size_t>(src_i) * k_latent_dim;
            a0 = __bfloat162float(xr[tid * 2]);
            a1 = __bfloat162float(xr[tid * 2 + 1]);
            const float g0 = gate_w ? __ldg(gate_w + tid * 2) : 0.0f;
            const float g1 = gate_w ? __ldg(gate_w + tid * 2 + 1) : 0.0f;
            s0 = block_sum_256(a0 * g0 + a1 * g1, sm);
        }
        const int src_j = idx1 - prev_valid;
        const __nv_bfloat16* xr1 = src + static_cast<std::size_t>(src_j) * k_latent_dim;
        b0 = __bfloat162float(xr1[tid * 2]);
        b1 = __bfloat162float(xr1[tid * 2 + 1]);
        const float g0 = gate_w ? __ldg(gate_w + tid * 2) : 0.0f;
        const float g1 = gate_w ? __ldg(gate_w + tid * 2 + 1) : 0.0f;
        const float s1 = block_sum_256(b0 * g0 + b1 * g1, sm);

        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx);
        const float e1 = expf(s1 - mx);
        const float inv_e = 1.0f / (e0 + e1);
        const float w0 = e0 * inv_e;
        const float w1 = e1 * inv_e;

        row_f32[tid * 2] = w0 * a0 + w1 * b0;
        row_f32[tid * 2 + 1] = w0 * a1 + w1 * b1;
        __syncthreads();
        if (norm_w != nullptr) {
            apply_rms_norm_256(row_f32, norm_w, rms_eps, sm);
        }
        __nv_bfloat16* dst = out + static_cast<std::size_t>(pair) * k_latent_dim;
        dst[tid * 2] = __float2bfloat16_rn(row_f32[tid * 2]);
        dst[tid * 2 + 1] = __float2bfloat16_rn(row_f32[tid * 2 + 1]);
    }
    if (pair == 0 && tid == 0 && out_count_dev != nullptr) {
        *out_count_dev = n_pairs;
    }
}

__global__ void __launch_bounds__(256)
compress_ratio2_update_tail_kernel(const __nv_bfloat16* __restrict__ src, int count,
                                   const float* __restrict__ gate_w, CompressState state) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    if (state.verify_hist_kv != nullptr && state.verify_hist_score != nullptr &&
        count <= state.verify_hist_cap) {
        const float g0 = gate_w ? __ldg(gate_w + tid * 2) : 0.0f;
        const float g1 = gate_w ? __ldg(gate_w + tid * 2 + 1) : 0.0f;
        for (int i = 0; i < count; ++i) {
            const __nv_bfloat16* xr = src + static_cast<std::size_t>(i) * k_latent_dim;
            const float a0 = __bfloat162float(xr[tid * 2]);
            const float a1 = __bfloat162float(xr[tid * 2 + 1]);
            const float sc = block_sum_256(a0 * g0 + a1 * g1, sm);
            float* hk = state.verify_hist_kv + static_cast<std::size_t>(i) * k_latent_dim;
            hk[tid * 2] = a0;
            hk[tid * 2 + 1] = a1;
            if (tid == 0) {
                state.verify_hist_score[static_cast<std::size_t>(i) * k_latent_dim] = sc;
            }
        }
    }
    const int prev_valid = (state.state_valid != nullptr) ? __ldg(state.state_valid) : 0;
    const int total = prev_valid + count;
    const int has_tail = total & 1;
    if (has_tail != 0) {
        const __nv_bfloat16* xr = src + static_cast<std::size_t>(count - 1) * k_latent_dim;
        const float a0 = __bfloat162float(xr[tid * 2]);
        const float a1 = __bfloat162float(xr[tid * 2 + 1]);
        const float g0 = gate_w ? __ldg(gate_w + tid * 2) : 0.0f;
        const float g1 = gate_w ? __ldg(gate_w + tid * 2 + 1) : 0.0f;
        const float sc = block_sum_256(a0 * g0 + a1 * g1, sm);
        state.state_kv[tid * 2] = a0;
        state.state_kv[tid * 2 + 1] = a1;
        if (tid == 0) {
            *state.state_score = sc;
            *state.state_valid = 1;
        }
    } else if (tid == 0 && state.state_valid != nullptr) {
        *state.state_valid = 0;
    }
}

__global__ void __launch_bounds__(256)
compress_ratio2_scored_pool_kernel(const __nv_bfloat16* __restrict__ kv_src,
                                   const __nv_bfloat16* __restrict__ sc_src, int count,
                                   const float* __restrict__ norm_w, float rms_eps,
                                   CompressState state, __nv_bfloat16* __restrict__ out,
                                   int32_t* __restrict__ out_count_dev) {
    __shared__ float sm[8];
    __shared__ float row_f32[k_latent_dim];
    const int tid = static_cast<int>(threadIdx.x);
    const int prev_valid = (state.state_valid != nullptr) ? __ldg(state.state_valid) : 0;
    const int total = prev_valid + count;
    const int n_pairs = total >> 1;
    const int pair = static_cast<int>(blockIdx.x);

    if (pair < n_pairs) {
        const int idx0 = pair * 2;
        const int idx1 = idx0 + 1;
        float a0, a1, sa0, sa1;
        if (idx0 == 0 && prev_valid != 0) {
            a0 = state.state_kv[tid * 2];
            a1 = state.state_kv[tid * 2 + 1];
            sa0 = state.state_score[tid * 2];
            sa1 = state.state_score[tid * 2 + 1];
        } else {
            const int src_i = idx0 - prev_valid;
            const __nv_bfloat16* kr = kv_src + static_cast<std::size_t>(src_i) * k_latent_dim;
            const __nv_bfloat16* sr = sc_src + static_cast<std::size_t>(src_i) * k_latent_dim;
            a0 = __bfloat162float(kr[tid * 2]);
            a1 = __bfloat162float(kr[tid * 2 + 1]);
            sa0 = __bfloat162float(sr[tid * 2]);
            sa1 = __bfloat162float(sr[tid * 2 + 1]);
        }
        const int src_j = idx1 - prev_valid;
        const __nv_bfloat16* kr1 = kv_src + static_cast<std::size_t>(src_j) * k_latent_dim;
        const __nv_bfloat16* sr1 = sc_src + static_cast<std::size_t>(src_j) * k_latent_dim;
        const float b0 = __bfloat162float(kr1[tid * 2]);
        const float b1 = __bfloat162float(kr1[tid * 2 + 1]);
        const float sb0 = __bfloat162float(sr1[tid * 2]);
        const float sb1 = __bfloat162float(sr1[tid * 2 + 1]);

        const float m0 = fmaxf(sa0, sb0);
        const float ea0 = expf(sa0 - m0);
        const float eb0 = expf(sb0 - m0);
        row_f32[tid * 2] = (ea0 * a0 + eb0 * b0) / (ea0 + eb0);

        const float m1 = fmaxf(sa1, sb1);
        const float ea1 = expf(sa1 - m1);
        const float eb1 = expf(sb1 - m1);
        row_f32[tid * 2 + 1] = (ea1 * a1 + eb1 * b1) / (ea1 + eb1);
        __syncthreads();

        if (norm_w != nullptr) {
            apply_rms_norm_256(row_f32, norm_w, rms_eps, sm);
        }
        __nv_bfloat16* dst = out + static_cast<std::size_t>(pair) * k_latent_dim;
        dst[tid * 2] = __float2bfloat16_rn(row_f32[tid * 2]);
        dst[tid * 2 + 1] = __float2bfloat16_rn(row_f32[tid * 2 + 1]);
    }
    if (pair == 0 && tid == 0 && out_count_dev != nullptr) {
        *out_count_dev = n_pairs;
    }
}

__global__ void __launch_bounds__(256)
compress_ratio2_scored_tail_kernel(const __nv_bfloat16* __restrict__ kv_src,
                                   const __nv_bfloat16* __restrict__ sc_src, int count,
                                   CompressState state) {
    const int tid = static_cast<int>(threadIdx.x);
    if (state.verify_hist_kv != nullptr && state.verify_hist_score != nullptr &&
        count <= state.verify_hist_cap) {
        for (int i = 0; i < count; ++i) {
            const __nv_bfloat16* kr = kv_src + static_cast<std::size_t>(i) * k_latent_dim;
            const __nv_bfloat16* sr = sc_src + static_cast<std::size_t>(i) * k_latent_dim;
            float* hk = state.verify_hist_kv + static_cast<std::size_t>(i) * k_latent_dim;
            float* hs = state.verify_hist_score + static_cast<std::size_t>(i) * k_latent_dim;
            hk[tid * 2] = __bfloat162float(kr[tid * 2]);
            hk[tid * 2 + 1] = __bfloat162float(kr[tid * 2 + 1]);
            hs[tid * 2] = __bfloat162float(sr[tid * 2]);
            hs[tid * 2 + 1] = __bfloat162float(sr[tid * 2 + 1]);
        }
    }
    const int prev_valid = (state.state_valid != nullptr) ? __ldg(state.state_valid) : 0;
    const int total = prev_valid + count;
    if ((total & 1) != 0) {
        const __nv_bfloat16* kr = kv_src + static_cast<std::size_t>(count - 1) * k_latent_dim;
        const __nv_bfloat16* sr = sc_src + static_cast<std::size_t>(count - 1) * k_latent_dim;
        state.state_kv[tid * 2] = __bfloat162float(kr[tid * 2]);
        state.state_kv[tid * 2 + 1] = __bfloat162float(kr[tid * 2 + 1]);
        state.state_score[tid * 2] = __bfloat162float(sr[tid * 2]);
        state.state_score[tid * 2 + 1] = __bfloat162float(sr[tid * 2 + 1]);
        if (tid == 0) *state.state_valid = 1;
    } else if (tid == 0 && state.state_valid != nullptr) {
        *state.state_valid = 0;
    }
}

#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256)
#endif
compress_window_seq_kernel(const __nv_bfloat16* __restrict__ src, int n_tokens,
                           const int32_t* __restrict__ n_tokens_dev, int ratio,
                           const float* __restrict__ gate_w, const float* __restrict__ norm_w,
                           float rms_eps, CompressState in_state, float* __restrict__ dst_kv,
                           float* __restrict__ dst_score, int32_t* __restrict__ dst_valid,
                           __nv_bfloat16* __restrict__ out_bf16, int dst_offset,
                           const int32_t* __restrict__ dst_offset_dev,
                           uint8_t* __restrict__ cache_out, const int32_t* __restrict__ block_table,
                           int page_tokens, LatentKvFormat kv_format) {
    __shared__ float sm[8];
    __shared__ float buf_prev[k_latent_dim];
    __shared__ float row_f32[k_latent_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int count = (n_tokens_dev != nullptr) ? __ldg(n_tokens_dev) : n_tokens;
    const int base_off = (dst_offset_dev != nullptr) ? __ldg(dst_offset_dev) : dst_offset;

    int cur_valid = (ratio == 2 && in_state.state_valid != nullptr) ? __ldg(in_state.state_valid) : 0;
    float cur_score = (cur_valid != 0 && in_state.state_score != nullptr)
                          ? __ldg(in_state.state_score)
                          : 0.0f;
    if (cur_valid != 0) {
        buf_prev[tid * 2] = in_state.state_kv[tid * 2];
        buf_prev[tid * 2 + 1] = in_state.state_kv[tid * 2 + 1];
    }
    __syncthreads();

    int emitted = 0;
    for (int i = 0; i < count; ++i) {
        const __nv_bfloat16* xr = src + static_cast<std::size_t>(i) * k_latent_dim;
        const float b0 = __bfloat162float(xr[tid * 2]);
        const float b1 = __bfloat162float(xr[tid * 2 + 1]);
        if (ratio == 1) {
            row_f32[tid * 2] = b0;
            row_f32[tid * 2 + 1] = b1;
            __syncthreads();
            if (norm_w != nullptr) {
                apply_rms_norm_256(row_f32, norm_w, rms_eps, sm);
            }
            if (out_bf16 != nullptr) {
                __nv_bfloat16* o = out_bf16 + static_cast<std::size_t>(emitted) * k_latent_dim;
                o[tid * 2] = __float2bfloat16_rn(row_f32[tid * 2]);
                o[tid * 2 + 1] = __float2bfloat16_rn(row_f32[tid * 2 + 1]);
            }
            if (cache_out != nullptr) {
                const std::size_t rbytes =
                    (kv_format == LatentKvFormat::fp16)
                        ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                        : static_cast<std::size_t>(k_compressed_row_fp4_bytes);
                const std::size_t off =
                    paged_row_offset(base_off + emitted, rbytes, block_table, page_tokens);
                if (kv_format == LatentKvFormat::fp16) {
                    pack_one_row_fp16_cta256(row_f32, cache_out + off);
                } else {
                    pack_one_row_fp4_cta256(row_f32, cache_out + off);
                }
            }
            __syncthreads();
            ++emitted;
            continue;
        }

        const float g0 = gate_w ? __ldg(gate_w + tid * 2) : 0.0f;
        const float g1 = gate_w ? __ldg(gate_w + tid * 2 + 1) : 0.0f;
        const float sc = block_sum_256(b0 * g0 + b1 * g1, sm);
        if (cur_valid == 0) {
            buf_prev[tid * 2] = b0;
            buf_prev[tid * 2 + 1] = b1;
            cur_score = sc;
            cur_valid = 1;
            __syncthreads();
        } else {
            const float mx = fmaxf(cur_score, sc);
            const float e0 = expf(cur_score - mx);
            const float e1 = expf(sc - mx);
            const float inv_e = 1.0f / (e0 + e1);
            const float w0 = e0 * inv_e;
            const float w1 = e1 * inv_e;
            row_f32[tid * 2] = w0 * buf_prev[tid * 2] + w1 * b0;
            row_f32[tid * 2 + 1] = w0 * buf_prev[tid * 2 + 1] + w1 * b1;
            __syncthreads();
            if (norm_w != nullptr) {
                apply_rms_norm_256(row_f32, norm_w, rms_eps, sm);
            }
            if (out_bf16 != nullptr) {
                __nv_bfloat16* o = out_bf16 + static_cast<std::size_t>(emitted) * k_latent_dim;
                o[tid * 2] = __float2bfloat16_rn(row_f32[tid * 2]);
                o[tid * 2 + 1] = __float2bfloat16_rn(row_f32[tid * 2 + 1]);
            }
            if (cache_out != nullptr) {
                const std::size_t rbytes =
                    (kv_format == LatentKvFormat::fp16)
                        ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                        : static_cast<std::size_t>(k_compressed_row_fp4_bytes);
                const std::size_t off =
                    paged_row_offset(base_off + emitted, rbytes, block_table, page_tokens);
                if (kv_format == LatentKvFormat::fp16) {
                    pack_one_row_fp16_cta256(row_f32, cache_out + off);
                } else {
                    pack_one_row_fp4_cta256(row_f32, cache_out + off);
                }
            }
            __syncthreads();
            cur_valid = 0;
            ++emitted;
        }
    }

    if (ratio == 2 && dst_valid != nullptr) {
        if (cur_valid != 0 && dst_kv != nullptr) {
            dst_kv[tid * 2] = buf_prev[tid * 2];
            dst_kv[tid * 2 + 1] = buf_prev[tid * 2 + 1];
        }
        if (tid == 0) {
            if (dst_score != nullptr) *dst_score = cur_score;
            *dst_valid = cur_valid;
        }
    }
}

}  // namespace

void pack_window_fp8(const void* latent_bf16, int count, int start_pos, int ring_slots,
                     void* ring_out, Stream stream, const int32_t* pos_dev) {
    SEPPIA_CHECK(count >= 0, "mla::pack_window_fp8: negative count");
    if (count == 0) return;
    SEPPIA_CHECK(latent_bf16 != nullptr && ring_out != nullptr && ring_slots > 0,
                 "mla::pack_window_fp8: invalid arguments");
    pack_window_fp8_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, start_pos, pos_dev, ring_slots,
        static_cast<uint8_t*>(ring_out));
    CUDA_CHECK(cudaGetLastError());
}

void pack_window_fp16(const void* latent_bf16, int count, int start_pos, int ring_slots,
                      void* ring_out, Stream stream, const int32_t* pos_dev) {
    SEPPIA_CHECK(count >= 0, "mla::pack_window_fp16: negative count");
    if (count == 0) return;
    SEPPIA_CHECK(latent_bf16 != nullptr && ring_out != nullptr && ring_slots > 0,
                 "mla::pack_window_fp16: invalid arguments");
    pack_window_fp16_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, start_pos, pos_dev, ring_slots,
        static_cast<uint8_t*>(ring_out));
    CUDA_CHECK(cudaGetLastError());
}

void pack_compressed_fp4(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                         const int32_t* block_table, int page_tokens, Stream stream,
                         const int32_t* dst_offset_dev) {
    SEPPIA_CHECK(count >= 0, "mla::pack_compressed_fp4: negative count");
    if (count == 0) return;
    SEPPIA_CHECK(latent_bf16 != nullptr && cache_out != nullptr,
                 "mla::pack_compressed_fp4: null pointer");
    SEPPIA_CHECK(block_table == nullptr || page_tokens > 0,
                 "mla::pack_compressed_fp4: invalid page_tokens");
    pack_compressed_fp4_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, dst_offset, dst_offset_dev,
        static_cast<uint8_t*>(cache_out), block_table, page_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void pack_compressed_fp16(const void* latent_bf16, int count, int dst_offset, void* cache_out,
                          const int32_t* block_table, int page_tokens, Stream stream,
                          const int32_t* dst_offset_dev) {
    SEPPIA_CHECK(count >= 0, "mla::pack_compressed_fp16: negative count");
    if (count == 0) return;
    SEPPIA_CHECK(latent_bf16 != nullptr && cache_out != nullptr,
                 "mla::pack_compressed_fp16: null pointer");
    SEPPIA_CHECK(block_table == nullptr || page_tokens > 0,
                 "mla::pack_compressed_fp16: invalid page_tokens");
    pack_compressed_fp16_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, dst_offset, dst_offset_dev,
        static_cast<uint8_t*>(cache_out), block_table, page_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void compress_pool(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                   const float* norm_w_f32, float rms_eps, CompressState state, void* out_bf16,
                   int32_t* out_count_dev, Stream stream) {
    SEPPIA_CHECK(count >= 0, "mla::compress_pool: negative count");
    SEPPIA_CHECK(ratio == 1 || ratio == 2, "mla::compress_pool: ratio must be 1 or 2");
    if (count == 0) {
        if (out_count_dev != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(out_count_dev, 0, sizeof(int32_t), stream));
        }
        return;
    }
    SEPPIA_CHECK(latent_bf16 != nullptr && out_bf16 != nullptr, "mla::compress_pool: null pointer");
    if (ratio == 1) {
        compress_ratio1_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(latent_bf16), count, norm_w_f32, rms_eps,
            static_cast<__nv_bfloat16*>(out_bf16));
        if (out_count_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(out_count_dev, &count, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(state.state_kv != nullptr && state.state_score != nullptr &&
                     state.state_valid != nullptr,
                 "mla::compress_pool: ratio=2 requires valid CompressState");
    const unsigned max_pairs = static_cast<unsigned>((count + 1) / 2);
    compress_ratio2_pool_kernel<<<max_pairs, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, gate_w_f32, norm_w_f32, rms_eps,
        state, static_cast<__nv_bfloat16*>(out_bf16), out_count_dev);
    compress_ratio2_update_tail_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, gate_w_f32, state);
    CUDA_CHECK(cudaGetLastError());
}

void compress_pool_scored(const void* kv_bf16, const void* scores_bf16, int count, int ratio,
                          const float* norm_w_f32, float rms_eps, CompressState state,
                          void* out_bf16, int32_t* out_count_dev, Stream stream) {
    SEPPIA_CHECK(count >= 0, "mla::compress_pool_scored: negative count");
    SEPPIA_CHECK(ratio == 1 || ratio == 2, "mla::compress_pool_scored: ratio must be 1 or 2");
    if (count == 0) {
        if (out_count_dev != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(out_count_dev, 0, sizeof(int32_t), stream));
        }
        return;
    }
    SEPPIA_CHECK(kv_bf16 != nullptr && out_bf16 != nullptr,
                 "mla::compress_pool_scored: null pointer");
    if (ratio == 1) {
        compress_ratio1_kernel<<<static_cast<unsigned>(count), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(kv_bf16), count, norm_w_f32, rms_eps,
            static_cast<__nv_bfloat16*>(out_bf16));
        if (out_count_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(out_count_dev, &count, sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    SEPPIA_CHECK(scores_bf16 != nullptr && state.state_kv != nullptr &&
                     state.state_score != nullptr && state.state_valid != nullptr,
                 "mla::compress_pool_scored: ratio=2 requires scores and CompressState");
    const unsigned max_pairs = static_cast<unsigned>((count + 1) / 2);
    compress_ratio2_scored_pool_kernel<<<max_pairs, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(kv_bf16), static_cast<const __nv_bfloat16*>(scores_bf16),
        count, norm_w_f32, rms_eps, state, static_cast<__nv_bfloat16*>(out_bf16), out_count_dev);
    compress_ratio2_scored_tail_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(kv_bf16), static_cast<const __nv_bfloat16*>(scores_bf16),
        count, state);
    CUDA_CHECK(cudaGetLastError());
}

void compress_window(const void* latent_bf16, int count, int ratio, const float* gate_w_f32,
                     const float* norm_w_f32, float rms_eps, CompressState state,
                     void* scratch_out_bf16, float* scratch_kv, float* scratch_score,
                     int32_t* scratch_valid, Stream stream) {
    SEPPIA_CHECK(count >= 0, "mla::compress_window: negative count");
    SEPPIA_CHECK(ratio == 1 || ratio == 2, "mla::compress_window: ratio must be 1 or 2");
    if (count == 0) return;
    SEPPIA_CHECK(latent_bf16 != nullptr && scratch_out_bf16 != nullptr,
                 "mla::compress_window: null pointer");
    compress_window_seq_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), count, nullptr, ratio, gate_w_f32,
        norm_w_f32, rms_eps, state, scratch_kv, scratch_score, scratch_valid,
        static_cast<__nv_bfloat16*>(scratch_out_bf16), 0, nullptr, nullptr, nullptr,
        k_default_page_tokens, LatentKvFormat::fp8_fp4);
    CUDA_CHECK(cudaGetLastError());
}

void compress_window_commit(const void* latent_bf16, int n_acc, const int32_t* n_acc_dev, int ratio,
                            const float* gate_w_f32, const float* norm_w_f32, float rms_eps,
                            CompressState state, int dst_offset, const int32_t* dst_offset_dev,
                            void* out_bf16_opt, void* cache_out, const int32_t* block_table,
                            int page_tokens, LatentKvFormat kv_format, Stream stream) {
    SEPPIA_CHECK(n_acc >= 0, "mla::compress_window_commit: negative n_acc");
    SEPPIA_CHECK(ratio == 1 || ratio == 2, "mla::compress_window_commit: ratio must be 1 or 2");
    if (n_acc == 0 && n_acc_dev == nullptr) return;
    SEPPIA_CHECK(latent_bf16 != nullptr, "mla::compress_window_commit: null latent_bf16");
    compress_window_seq_kernel<<<1, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(latent_bf16), n_acc, n_acc_dev, ratio, gate_w_f32,
        norm_w_f32, rms_eps, state, state.state_kv, state.state_score, state.state_valid,
        static_cast<__nv_bfloat16*>(out_bf16_opt), dst_offset, dst_offset_dev,
        static_cast<uint8_t*>(cache_out), block_table, page_tokens, kv_format);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::mla
