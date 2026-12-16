#pragma once

#include "kernels/common/convert.cuh"
#include "seppia/model_config.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::common {

inline constexpr int k_max_generic_topk_experts = 65536;
inline constexpr int k_max_generic_topk = 32;

__device__ __forceinline__ bool topk_better(float v_a, int32_t id_a, float v_b, int32_t id_b) {
    if (v_a != v_b) return v_a > v_b;
    return id_a < id_b;
}

__device__ __forceinline__ void insert_topk_smem(float* sm_vals, int32_t* sm_ids, int top_k,
                                                 float v, int32_t id) {
    if (!topk_better(v, id, sm_vals[top_k - 1], sm_ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && topk_better(v, id, sm_vals[pos - 1], sm_ids[pos - 1])) {
        sm_vals[pos] = sm_vals[pos - 1];
        sm_ids[pos] = sm_ids[pos - 1];
        --pos;
    }
    sm_vals[pos] = v;
    sm_ids[pos] = id;
}

__device__ __forceinline__ void warp_bitonic_merge32_desc(float& v, int32_t& id, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
        const bool swap = ((lane & j) == 0) ? topk_better(ov, oi, v, id)
                                            : topk_better(v, id, ov, oi);
        if (swap) {
            v = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_asc(float& v, int32_t& id, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, j);
            const bool want_better = ((lane & k) == 0) != ((lane & j) == 0);
            const bool swap = want_better ? topk_better(ov, oi, v, id)
                                          : topk_better(v, id, ov, oi);
            if (swap) {
                v = ov;
                id = oi;
            }
        }
    }
}

__device__ __forceinline__ void warp_argmax_id(float& val, int32_t& id) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
        if (topk_better(ov, oi, val, id)) {
            val = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ float softplus_sqrt_f32(float z) {
    const float sp = (z > 20.0f) ? z : log1pf(expf(z));
    return sqrtf(fmaxf(sp, 0.0f));
}

template <RouterScore Score, bool CountExperts>
__device__ __forceinline__ void block_topk_256(const float* __restrict__ lrow,
                                               const float* __restrict__ bias, int experts,
                                               int top_k, int32_t* __restrict__ irow,
                                               float* __restrict__ wrow,
                                               int32_t* __restrict__ counts,
                                               float routed_scaling_factor = 1.0f) {
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (Score == RouterScore::sigmoid || Score == RouterScore::softplus_sqrt) {
        __shared__ uint64_t sh_key[256];
        __shared__ float sh_val[256];
        __shared__ int picked[k_max_generic_topk];
        __shared__ float picked_s[k_max_generic_topk];

        for (int r = 0; r < top_k; ++r) {
            uint64_t best_key = 0ULL;
            float best_val = 0.0f;
            for (int e = tid; e < experts; e += 256) {
                bool used = false;
                for (int p = 0; p < r; ++p) {
                    if (picked[p] == e) {
                        used = true;
                        break;
                    }
                }
                if (used) continue;
                const float raw_s = (Score == RouterScore::sigmoid) ? sigmoid_f32(lrow[e])
                                                                    : softplus_sqrt_f32(lrow[e]);
                const float s = isfinite(raw_s) ? raw_s : 0.0f;
                const float b = bias ? bias[e] : 0.0f;
                const float score = s + b + 0.0f;
                const uint32_t o = (isfinite(raw_s) && !isnan(score)) ? float_order_key(score) : 0u;
                const uint64_t key =
                    (static_cast<uint64_t>(o) << 16) | static_cast<uint64_t>(experts - 1 - e);
                if (key > best_key) {
                    best_key = key;
                    best_val = s;
                }
            }
            sh_key[tid] = best_key;
            sh_val[tid] = best_val;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && sh_key[tid + s] > sh_key[tid]) {
                    sh_key[tid] = sh_key[tid + s];
                    sh_val[tid] = sh_val[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0) {
                picked[r] = (experts - 1) - static_cast<int>(sh_key[0] & 0xFFFFu);
                picked_s[r] = sh_val[0];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float sum = 0.0f;
            for (int r = 0; r < top_k; ++r) sum += picked_s[r];
            const float denom = sum + 1e-20f;
            const float scale = (Score == RouterScore::sigmoid)
                                    ? ((static_cast<float>(top_k) * routed_scaling_factor) / denom)
                                    : (routed_scaling_factor / denom);
            for (int r = 0; r < top_k; ++r) {
                irow[r] = picked[r];
                wrow[r] = picked_s[r] * scale;
                if constexpr (CountExperts) {
                    if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
                }
            }
        }
        return;
    }

    (void)bias;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = __int_as_float(0xFF800000u);

    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float sm_cand_v[8 * k_max_generic_topk];
    __shared__ int32_t sm_cand_id[8 * k_max_generic_topk];

    if (experts <= 256) {
        const bool active = tid < experts;
        const float val = active ? lrow[tid] : neg_inf;
        const float wmax = warp_reduce_max(val);
        if (lane == 0) sm_max[warp] = wmax;
        __syncthreads();

        float bmax = (lane < 8) ? sm_max[lane] : neg_inf;
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        const float row_max = __shfl_sync(0xFFFFFFFFu, bmax, 0);

        const float p = active ? expf(val - row_max) : 0.0f;
        const float wsum = warp_reduce_sum(p);
        if (lane == 0) sm_sum[warp] = wsum;
        __syncthreads();

        float bsum = (lane < 8) ? sm_sum[lane] : 0.0f;
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 4);
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 2);
        bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, 1);
        const float total_p = __shfl_sync(0xFFFFFFFFu, bsum, 0);
        const float inv_sum = total_p > 0.0f ? (1.0f / total_p) : 0.0f;

        const float raw_prob = p * inv_sum;
        float my_v = active ? (isfinite(raw_prob) ? raw_prob : 0.0f) : -1.0f;
        const int32_t my_id = active ? tid : 0x7FFFFFFF;
        for (int r = 0; r < top_k; ++r) {
            float bv = my_v;
            int32_t bi = my_id;
            warp_argmax_id(bv, bi);
            if (lane == 0) {
                sm_cand_v[warp * top_k + r] = bv;
                sm_cand_id[warp * top_k + r] = bi;
            }
            if (my_id == bi) my_v = -1.0f;
        }
        __syncthreads();

        if (warp == 0) {
            const int n_cand = ((experts + 31) >> 5) * top_k;
            float out_v = 0.0f;
            int32_t out_i = 0;
            float sum_top = 0.0f;
            if (top_k <= 8) {
                float v0 = (lane < n_cand) ? sm_cand_v[lane] : -1.0f;
                int32_t i0 = (lane < n_cand) ? sm_cand_id[lane] : 0x7FFFFFFF;
                float v1 = (lane + 32 < n_cand) ? sm_cand_v[lane + 32] : -1.0f;
                int32_t i1 = (lane + 32 < n_cand) ? sm_cand_id[lane + 32] : 0x7FFFFFFF;
                for (int r = 0; r < top_k; ++r) {
                    const bool pick1 = topk_better(v1, i1, v0, i0);
                    float bv = pick1 ? v1 : v0;
                    int32_t bi = pick1 ? i1 : i0;
                    warp_argmax_id(bv, bi);
                    if (i0 == bi) v0 = -1.0f;
                    if (i1 == bi) v1 = -1.0f;
                    if (lane == r) {
                        out_v = bv;
                        out_i = bi;
                    }
                    sum_top += bv;
                }
            } else {
                for (int r = 0; r < top_k; ++r) {
                    float bv = -1.0f;
                    int32_t bi = 0x7FFFFFFF;
                    for (int c = lane; c < n_cand; c += 32) {
                        const float cv = sm_cand_v[c];
                        const int32_t ci = sm_cand_id[c];
                        if (topk_better(cv, ci, bv, bi)) {
                            bv = cv;
                            bi = ci;
                        }
                    }
                    warp_argmax_id(bv, bi);
                    for (int c = lane; c < n_cand; c += 32) {
                        if (sm_cand_id[c] == bi) sm_cand_v[c] = -1.0f;
                    }
                    __syncwarp();
                    if (lane == r) {
                        out_v = bv;
                        out_i = bi;
                    }
                    sum_top += bv;
                }
            }
            const float scale = sum_top > 0.0f ? (routed_scaling_factor / sum_top) : 0.0f;
            if (lane < top_k) {
                irow[lane] = out_i;
                wrow[lane] = out_v * scale;
                if constexpr (CountExperts) {
                    if (counts != nullptr) atomicAdd(&counts[out_i], 1);
                }
            }
        }
        return;
    }

    float local_max = neg_inf;
    for (int e = tid; e < experts; e += 256) local_max = fmaxf(local_max, lrow[e]);
    const float row_max = block_reduce_max_256(local_max, sm_max, neg_inf);

    float local_sum = 0.0f;
    for (int e = tid; e < experts; e += 256) local_sum += expf(lrow[e] - row_max);
    const float total_p = block_reduce_sum_256(local_sum, sm_sum);
    const float inv_sum = total_p > 0.0f ? (1.0f / total_p) : 0.0f;

    __shared__ int32_t picked[k_max_generic_topk];
    __shared__ float picked_p[k_max_generic_topk];
    for (int r = 0; r < top_k; ++r) {
        float bv = -1.0f;
        int32_t bi = 0x7FFFFFFF;
        for (int e = tid; e < experts; e += 256) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (picked[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float raw_prob = expf(lrow[e] - row_max) * inv_sum;
            const float prob = isfinite(raw_prob) ? raw_prob : 0.0f;
            if (topk_better(prob, e, bv, bi)) {
                bv = prob;
                bi = e;
            }
        }
        warp_argmax_id(bv, bi);
        if (lane == 0) {
            sm_cand_v[warp] = bv;
            sm_cand_id[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? sm_cand_v[lane] : -1.0f;
            int32_t gi = (lane < 8) ? sm_cand_id[lane] : 0x7FFFFFFF;
            warp_argmax_id(gv, gi);
            if (lane == 0) {
                picked[r] = gi;
                picked_p[r] = gv;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += picked_p[r];
        const float scale = sum > 0.0f ? (routed_scaling_factor / sum) : 0.0f;
        for (int r = 0; r < top_k; ++r) {
            irow[r] = picked[r];
            wrow[r] = picked_p[r] * scale;
            if constexpr (CountExperts) {
                if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
            }
        }
    }
}

}  // namespace seppia::kernels::common
