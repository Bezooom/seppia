#pragma once

#include "kernels/common/convert.cuh"
#include "seppia/model_config.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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

__device__ __forceinline__ void warp_argmax_key_val(uint64_t& key, float& val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, off);
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (ok > key) {
            key = ok;
            val = ov;
        }
    }
}

__device__ __forceinline__ void warp8_argmax_key_val(uint64_t& key, float& val) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, off);
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (ok > key) {
            key = ok;
            val = ov;
        }
    }
}

template <RouterScore Score>
__device__ __forceinline__ void eval_non_softmax_expert(float logit, float b, uint32_t& out_ord,
                                                        float& out_w) {
    const float raw_s =
        (Score == RouterScore::softplus_sqrt) ? softplus_sqrt_f32(logit) : sigmoid_f32(logit);
    const bool valid_s = !isnan(logit) && isfinite(raw_s);
    const float s = valid_s ? raw_s : 0.0f;
    const float sel_base = (Score == RouterScore::normalized_sigmoid_logit_bias) ? logit : s;
    const float score = sel_base + b + 0.0f;
    // 0u is the popped/invalid sentinel; 1u is NaN; all IEEE non-NaNs map to >= 0x007FFFFFu.
    out_ord = (valid_s && !isnan(score)) ? float_order_key(score) : 1u;
    out_w = s;
}

template <RouterScore Score, bool CountExperts, bool UseLdcg = false>
__device__ __forceinline__ void block_topk_256(const float* __restrict__ lrow,
                                               const float* __restrict__ bias, int experts,
                                               int top_k, int32_t* __restrict__ irow,
                                               float* __restrict__ wrow,
                                               int32_t* __restrict__ counts,
                                               float routed_scaling_factor = 1.0f) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto ld_logit = [&](int e) -> float {
        if constexpr (UseLdcg) return __ldcg(lrow + e);
        else return lrow[e];
    };

    __shared__ uint64_t sh_key[8];
    __shared__ float sh_val[8];
    __shared__ int32_t picked[k_max_generic_topk];
    __shared__ float picked_s[k_max_generic_topk];

    if (experts <= 1024) {
        uint32_t ord[4] = {0u, 0u, 0u, 0u};
        float w_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (Score == RouterScore::softmax) {
            (void)bias;
            const float neg_inf = __int_as_float(0xFF800000u);
            float logits[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
            float local_max = neg_inf;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + s * 256;
                if (e < experts) {
                    const float v = ld_logit(e);
                    logits[s] = v;
                    if (isfinite(v)) local_max = fmaxf(local_max, v);
                }
            }
            const float row_max = block_reduce_max_256(local_max, sh_val, neg_inf);

            float local_sum = 0.0f;
            float exps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + s * 256;
                if (e < experts && isfinite(logits[s]) && isfinite(row_max)) {
                    const float p = expf(logits[s] - row_max);
                    exps[s] = isfinite(p) ? p : 0.0f;
                    local_sum += exps[s];
                }
            }
            const float total_p = block_reduce_sum_256(local_sum, sh_val);
            const float inv_sum = (total_p > 0.0f && isfinite(total_p)) ? (1.0f / total_p) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + s * 256;
                if (e < experts) {
                    if (isfinite(logits[s])) {
                        const float raw_p = exps[s] * inv_sum;
                        const float prob = isfinite(raw_p) ? raw_p : 0.0f;
                        w_val[s] = prob;
                        ord[s] = float_order_key(prob + 0.0f);
                    } else {
                        w_val[s] = 0.0f;
                        ord[s] = 1u;
                    }
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + s * 256;
                if (e < experts) {
                    const float b = bias ? bias[e] : 0.0f;
                    eval_non_softmax_expert<Score>(ld_logit(e), b, ord[s], w_val[s]);
                }
            }
        }

        for (int r = 0; r < top_k; ++r) {
            uint64_t best_key = 0ULL;
            float best_val = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (ord[s] != 0u) {
                    const int e = tid + s * 256;
                    const uint64_t key = (static_cast<uint64_t>(ord[s]) << 16) |
                                         static_cast<uint64_t>(experts - 1 - e);
                    if (key > best_key) {
                        best_key = key;
                        best_val = w_val[s];
                    }
                }
            }
            warp_argmax_key_val(best_key, best_val);
            if (lane == 0) {
                sh_key[warp] = best_key;
                sh_val[warp] = best_val;
            }
            __syncthreads();
            if (warp == 0) {
                uint64_t gk = (lane < 8) ? sh_key[lane] : 0ULL;
                float gv = (lane < 8) ? sh_val[lane] : 0.0f;
                warp8_argmax_key_val(gk, gv);
                if (lane == 0) {
                    const int win_e = (experts - 1) - static_cast<int>(gk & 0xFFFFu);
                    picked[r] = win_e;
                    picked_s[r] = gv;
                }
            }
            __syncthreads();
            const int win_e = picked[r];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (tid + s * 256 == win_e) ord[s] = 0u;
            }
        }

        if (tid == 0) {
            float sum = 0.0f;
            for (int r = 0; r < top_k; ++r) sum += picked_s[r];
            float scale = 0.0f;
            if constexpr (Score == RouterScore::softmax) {
                scale = sum > 0.0f ? (routed_scaling_factor / sum) : 0.0f;
            } else if constexpr (Score == RouterScore::sigmoid) {
                scale = (static_cast<float>(top_k) * routed_scaling_factor) / (sum + 1e-20f);
            } else {
                scale = routed_scaling_factor / (sum + 1e-20f);
            }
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

    float row_max = 0.0f;
    float inv_sum = 0.0f;
    if constexpr (Score == RouterScore::softmax) {
        (void)bias;
        const float neg_inf = __int_as_float(0xFF800000u);
        float local_max = neg_inf;
        for (int e = tid; e < experts; e += 256) {
            const float v = ld_logit(e);
            if (isfinite(v)) local_max = fmaxf(local_max, v);
        }
        row_max = block_reduce_max_256(local_max, sh_val, neg_inf);
        float local_sum = 0.0f;
        for (int e = tid; e < experts; e += 256) {
            const float v = ld_logit(e);
            if (isfinite(v) && isfinite(row_max)) {
                const float p = expf(v - row_max);
                if (isfinite(p)) local_sum += p;
            }
        }
        const float total_p = block_reduce_sum_256(local_sum, sh_val);
        inv_sum = (total_p > 0.0f && isfinite(total_p)) ? (1.0f / total_p) : 0.0f;
    }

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
            uint32_t o = 1u;
            float w = 0.0f;
            if constexpr (Score == RouterScore::softmax) {
                const float v = ld_logit(e);
                if (isfinite(v) && isfinite(row_max)) {
                    const float raw_p = expf(v - row_max) * inv_sum;
                    w = isfinite(raw_p) ? raw_p : 0.0f;
                    o = float_order_key(w + 0.0f);
                }
            } else {
                const float b = bias ? bias[e] : 0.0f;
                eval_non_softmax_expert<Score>(ld_logit(e), b, o, w);
            }
            const uint64_t key =
                (static_cast<uint64_t>(o) << 16) | static_cast<uint64_t>(experts - 1 - e);
            if (key > best_key) {
                best_key = key;
                best_val = w;
            }
        }
        warp_argmax_key_val(best_key, best_val);
        if (lane == 0) {
            sh_key[warp] = best_key;
            sh_val[warp] = best_val;
        }
        __syncthreads();
        if (warp == 0) {
            uint64_t gk = (lane < 8) ? sh_key[lane] : 0ULL;
            float gv = (lane < 8) ? sh_val[lane] : 0.0f;
            warp8_argmax_key_val(gk, gv);
            if (lane == 0) {
                picked[r] = (experts - 1) - static_cast<int>(gk & 0xFFFFu);
                picked_s[r] = gv;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) sum += picked_s[r];
        float scale = 0.0f;
        if constexpr (Score == RouterScore::softmax) {
            scale = sum > 0.0f ? (routed_scaling_factor / sum) : 0.0f;
        } else if constexpr (Score == RouterScore::sigmoid) {
            scale = (static_cast<float>(top_k) * routed_scaling_factor) / (sum + 1e-20f);
        } else {
            scale = routed_scaling_factor / (sum + 1e-20f);
        }
        for (int r = 0; r < top_k; ++r) {
            irow[r] = picked[r];
            wrow[r] = picked_s[r] * scale;
            if constexpr (CountExperts) {
                if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
            }
        }
    }
}

template <class Fn>
inline void dispatch_router_score(RouterScore score, Fn&& fn) {
    switch (score) {
        case RouterScore::softmax:
            fn(std::integral_constant<RouterScore, RouterScore::softmax>{});
            break;
        case RouterScore::sigmoid:
            fn(std::integral_constant<RouterScore, RouterScore::sigmoid>{});
            break;
        case RouterScore::softplus_sqrt:
            fn(std::integral_constant<RouterScore, RouterScore::softplus_sqrt>{});
            break;
        case RouterScore::normalized_sigmoid_score_bias:
            fn(std::integral_constant<RouterScore, RouterScore::normalized_sigmoid_score_bias>{});
            break;
        case RouterScore::normalized_sigmoid_logit_bias:
            fn(std::integral_constant<RouterScore, RouterScore::normalized_sigmoid_logit_bias>{});
            break;
    }
}

}  // namespace seppia::kernels::common
