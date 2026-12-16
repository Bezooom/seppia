#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::deepseek::dk {
namespace {

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform_open01(uint64_t seed, uint64_t pos, uint64_t idx) {
    const uint64_t h = splitmix64(seed ^ (pos * 0x9E3779B97F4A7C15ULL) ^ idx);
    const uint32_t u24 = static_cast<uint32_t>((h >> 40) & 0xFFFFFFu);
    return (static_cast<float>(u24) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(32)
fill_block_tokens_kernel(const int32_t* __restrict__ anchor_dev, int32_t noise_token,
                         int block_size, int32_t* __restrict__ out_tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= block_size) return;
    out_tokens[tid] = (tid == 0) ? *anchor_dev : noise_token;
}

__global__ void __launch_bounds__(256)
add_main_hidden_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                            int count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= count) return;
    dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void __launch_bounds__(256)
copy_markov_feat_kernel(const int32_t* __restrict__ prev_tok_dev,
                        const __nv_bfloat16* __restrict__ w2_bf16, int vocab, int rank,
                        __nv_bfloat16* __restrict__ out_feat) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= rank) return;
    const int32_t tok = *prev_tok_dev;
    if (tok >= 0 && tok < vocab) {
        out_feat[d] = w2_bf16[static_cast<std::size_t>(tok) * rank + d];
    } else {
        out_feat[d] = __float2bfloat16_rn(0.0f);
    }
}

__global__ void __launch_bounds__(256)
markov_adjust_logits_kernel(float* __restrict__ logits, const __nv_bfloat16* __restrict__ feat,
                            const __nv_bfloat16* __restrict__ w1_bf16, int vocab, int rank) {
    __shared__ float s_feat[512];
    const int tid = static_cast<int>(threadIdx.x);
    for (int d = tid; d < rank; d += 256) {
        s_feat[d] = __bfloat162float(feat[d]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 256 + tid;
    if (row >= vocab) return;
    const __nv_bfloat16* w_row = w1_bf16 + static_cast<std::size_t>(row) * rank;
    float acc = 0.0f;
    for (int d = 0; d < rank; ++d) {
        acc = fmaf(__bfloat162float(w_row[d]), s_feat[d], acc);
    }
    logits[row] += acc;
}

__global__ void __launch_bounds__(256)
eval_conf_pre_norm_kernel(const __nv_bfloat16* __restrict__ hcout,
                          const __nv_bfloat16* __restrict__ markov_feat,
                          const __nv_bfloat16* __restrict__ conf_w, int hidden, int markov_dim,
                          int n_out, float* __restrict__ out_conf) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_out) return;
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* h_row = hcout + static_cast<std::size_t>(r) * hidden;
    const __nv_bfloat16* m_row =
        markov_feat != nullptr ? (markov_feat + static_cast<std::size_t>(r) * markov_dim)
                               : nullptr;

    float sum = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        sum = fmaf(__bfloat162float(h_row[d]), __bfloat162float(__ldg(conf_w + d)), sum);
    }
    if (m_row != nullptr) {
        for (int d = tid; d < markov_dim; d += 256) {
            sum = fmaf(__bfloat162float(m_row[d]), __bfloat162float(__ldg(conf_w + hidden + d)),
                       sum);
        }
    }
    sum = kernels::warp_reduce_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            out_conf[r] = 1.0f / (1.0f + expf(-tot));
        }
    }
}

__global__ void __launch_bounds__(256)
sample_sparse_gumbel_kernel(const float* __restrict__ logits, int vocab, int row_idx, int k_sparse,
                            float temperature, uint64_t seed, int pos, int32_t* __restrict__ out_tok,
                            int32_t* __restrict__ out_ids, float* __restrict__ out_probs) {
    __shared__ float sm_val[256];
    __shared__ int32_t sm_idx[256];
    __shared__ float top_val[64];
    __shared__ int32_t top_idx[64];
    __shared__ float s_max;
    __shared__ float s_sum;

    const int tid = static_cast<int>(threadIdx.x);
    const int k = (k_sparse <= 64) ? k_sparse : 64;
    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;

    float local_max = -CUDART_INF_F;
    for (int i = tid; i < vocab; i += 256) {
        const float v = logits[i];
        if (!isnan(v) && v > local_max) local_max = v;
    }
    sm_val[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_val[tid] = fmaxf(sm_val[tid], sm_val[tid + s]);
        __syncthreads();
    }
    if (tid == 0) s_max = sm_val[0];
    __syncthreads();

    const float gmax = s_max;
    float local_sum = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        const float v = logits[i];
        if (!isnan(v)) {
            local_sum += expf((v - gmax) * inv_t);
        }
    }
    sm_val[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm_val[tid] += sm_val[tid + s];
        __syncthreads();
    }
    if (tid == 0) s_sum = fmaxf(sm_val[0], 1e-30f);
    __syncthreads();
    const float inv_sum = 1.0f / s_sum;

    for (int rank = 0; rank < k; ++rank) {
        float best_v = -CUDART_INF_F;
        int32_t best_i = -1;
        for (int i = tid; i < vocab; i += 256) {
            bool used = false;
            for (int prev = 0; prev < rank; ++prev) {
                if (top_idx[prev] == i) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float v = logits[i];
            if (!isnan(v) && (v > best_v || (v == best_v && (best_i < 0 || i < best_i)))) {
                best_v = v;
                best_i = i;
            }
        }
        sm_val[tid] = best_v;
        sm_idx[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = sm_val[tid + s];
                const int32_t oi = sm_idx[tid + s];
                if (ov > sm_val[tid] || (ov == sm_val[tid] && oi >= 0 &&
                                         (sm_idx[tid] < 0 || oi < sm_idx[tid]))) {
                    sm_val[tid] = ov;
                    sm_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            top_val[rank] = sm_val[0];
            top_idx[rank] = sm_idx[0];
        }
        __syncthreads();
    }

    if (tid < k) {
        const int32_t idx = top_idx[tid];
        out_ids[static_cast<std::size_t>(row_idx) * k_sparse + tid] = idx;
        out_probs[static_cast<std::size_t>(row_idx) * k_sparse + tid] =
            (idx >= 0) ? (expf((top_val[tid] - gmax) * inv_t) * inv_sum) : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        if (temperature <= 1e-6f) {
            out_tok[row_idx] = top_idx[0] >= 0 ? top_idx[0] : 0;
        } else {
            float best_g = -CUDART_INF_F;
            int32_t best_t = top_idx[0] >= 0 ? top_idx[0] : 0;
            for (int i = 0; i < k; ++i) {
                if (top_idx[i] < 0) continue;
                const float u = uniform_open01(seed, static_cast<uint64_t>(pos + row_idx),
                                               static_cast<uint64_t>(top_idx[i]));
                const float g = (top_val[i] - gmax) * inv_t - logf(-logf(u));
                if (g > best_g) {
                    best_g = g;
                    best_t = top_idx[i];
                }
            }
            out_tok[row_idx] = best_t;
        }
    }
}

__global__ void __launch_bounds__(256)
copy_tap_rows_to_ring_kernel(const __nv_bfloat16* __restrict__ src,
                             __nv_bfloat16* __restrict__ ring, int start_slot, int n_rows,
                             int row_elems, int ring_slots) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int slot = (start_slot + r) % ring_slots;
    const __nv_bfloat16* s = src + static_cast<std::size_t>(r) * row_elems;
    __nv_bfloat16* d = ring + static_cast<std::size_t>(slot) * row_elems;
    for (int i = static_cast<int>(threadIdx.x); i < row_elems; i += 256) {
        d[i] = s[i];
    }
}

__global__ void __launch_bounds__(256)
copy_ring_to_linear_kernel(const __nv_bfloat16* __restrict__ ring,
                           __nv_bfloat16* __restrict__ dst, int start_slot, int n_rows,
                           int row_elems, int ring_slots) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_rows) return;
    const int slot = (start_slot + r) % ring_slots;
    const __nv_bfloat16* s = ring + static_cast<std::size_t>(slot) * row_elems;
    __nv_bfloat16* d = dst + static_cast<std::size_t>(r) * row_elems;
    for (int i = static_cast<int>(threadIdx.x); i < row_elems; i += 256) {
        d[i] = s[i];
    }
}

__global__ void __launch_bounds__(256)
remap_expert_indices_kernel(const int32_t* __restrict__ local_idx,
                            const int32_t* __restrict__ active_map, int count,
                            int32_t* __restrict__ global_idx) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int32_t li = local_idx[i];
    global_idx[i] = active_map[li];
}

}  // namespace

void fill_block_tokens(const int32_t* anchor_dev, int32_t noise_token, int block_size,
                       int32_t* out_tokens_dev, Stream stream) {
    SEPPIA_CHECK(block_size > 0 && block_size <= 32, "dspark::fill_block_tokens: bad block_size");
    fill_block_tokens_kernel<<<1, 32, 0, stream>>>(anchor_dev, noise_token, block_size,
                                                   out_tokens_dev);
    CUDA_CHECK(cudaGetLastError());
}

void add_main_hidden_bf16(__nv_bfloat16* embed_bf16, const __nv_bfloat16* main_h_bf16, int count,
                          Stream stream) {
    if (count <= 0) return;
    const unsigned grid = static_cast<unsigned>((count + 255) / 256);
    add_main_hidden_bf16_kernel<<<grid, 256, 0, stream>>>(embed_bf16, main_h_bf16, count);
    CUDA_CHECK(cudaGetLastError());
}

void markov_adjust_logits(float* logits_f32, const int32_t* prev_tok_dev,
                          const __nv_bfloat16* w1_bf16, const __nv_bfloat16* w2_bf16, int vocab,
                          int rank, __nv_bfloat16* out_feat_bf16, Stream stream) {
    SEPPIA_CHECK(vocab > 0 && rank > 0 && rank <= 512,
                 "dspark::markov_adjust_logits: invalid dims");
    const unsigned fgrid = static_cast<unsigned>((rank + 255) / 256);
    copy_markov_feat_kernel<<<fgrid, 256, 0, stream>>>(prev_tok_dev, w2_bf16, vocab, rank,
                                                       out_feat_bf16);
    const unsigned vgrid = static_cast<unsigned>((vocab + 255) / 256);
    markov_adjust_logits_kernel<<<vgrid, 256, 0, stream>>>(logits_f32, out_feat_bf16, w1_bf16,
                                                           vocab, rank);
    CUDA_CHECK(cudaGetLastError());
}

void eval_conf_pre_norm(const __nv_bfloat16* hcout_pre_norm_bf16,
                        const __nv_bfloat16* markov_feat_bf16, const __nv_bfloat16* conf_w_bf16,
                        int hidden, int markov_dim, int n_out, float* out_conf_f32, Stream stream) {
    if (n_out <= 0) return;
    eval_conf_pre_norm_kernel<<<static_cast<unsigned>(n_out), 256, 0, stream>>>(
        hcout_pre_norm_bf16, markov_feat_bf16, conf_w_bf16, hidden, markov_dim, n_out,
        out_conf_f32);
    CUDA_CHECK(cudaGetLastError());
}

void sample_sparse_gumbel(const float* logits_f32, int vocab, int row_idx, int k_sparse,
                          float temperature, uint64_t seed, int pos, int32_t* out_tok_dev,
                          int32_t* out_sparse_ids_dev, float* out_sparse_probs_dev, Stream stream) {
    SEPPIA_CHECK(vocab > 0 && k_sparse > 0 && k_sparse <= 64,
                 "dspark::sample_sparse_gumbel: invalid dims");
    sample_sparse_gumbel_kernel<<<1, 256, 0, stream>>>(logits_f32, vocab, row_idx, k_sparse,
                                                       temperature, seed, pos, out_tok_dev,
                                                       out_sparse_ids_dev, out_sparse_probs_dev);
    CUDA_CHECK(cudaGetLastError());
}

void copy_tap_rows_to_ring(const __nv_bfloat16* src_taps, __nv_bfloat16* ring_buf, int start_slot,
                           int n_rows, int row_elems, int ring_slots, Stream stream) {
    if (n_rows <= 0) return;
    copy_tap_rows_to_ring_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        src_taps, ring_buf, start_slot, n_rows, row_elems, ring_slots);
    CUDA_CHECK(cudaGetLastError());
}

void copy_ring_to_linear(const __nv_bfloat16* ring_buf, __nv_bfloat16* dst_buf, int start_slot,
                         int n_rows, int row_elems, int ring_slots, Stream stream) {
    if (n_rows <= 0) return;
    copy_ring_to_linear_kernel<<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
        ring_buf, dst_buf, start_slot, n_rows, row_elems, ring_slots);
    CUDA_CHECK(cudaGetLastError());
}

void remap_expert_indices(const int32_t* local_idx, const int32_t* active_map, int count,
                          int32_t* global_idx, Stream stream) {
    if (count <= 0) return;
    const unsigned grid = static_cast<unsigned>((count + 255) / 256);
    remap_expert_indices_kernel<<<grid, 256, 0, stream>>>(local_idx, active_map, count, global_idx);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::deepseek::dk
