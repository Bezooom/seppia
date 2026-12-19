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

inline constexpr int k_topk_index_bits = 16;
inline constexpr uint32_t k_topk_index_mask = (1u << k_topk_index_bits) - 1u;
inline constexpr uint32_t k_topk_nan_ord = 1u;

__device__ __forceinline__ uint64_t pack_topk_key(uint32_t ord, int expert, int experts) {
    return (static_cast<uint64_t>(ord) << k_topk_index_bits) |
           static_cast<uint64_t>(experts - 1 - expert);
}

__device__ __forceinline__ int unpack_topk_expert(uint64_t key, int experts) {
    return (experts - 1) - static_cast<int>(key & k_topk_index_mask);
}

template <int Width>
__device__ __forceinline__ void warp_bitonic_merge_key(uint64_t& key, int lane, bool desc) {
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, j);
        const bool want_hi = ((lane & j) == 0) == desc;
        if (want_hi ? (ok > key) : (ok < key)) key = ok;
    }
}

template <int Width>
__device__ __forceinline__ void warp_bitonic_merge_pair_key(uint64_t& k_a, uint64_t& k_b, int lane,
                                                            bool desc_a) {
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t oa = __shfl_xor_sync(0xFFFFFFFFu, k_a, j);
        const uint64_t ob = __shfl_xor_sync(0xFFFFFFFFu, k_b, j);
        const bool want_hi = ((lane & j) == 0) == desc_a;
        if (want_hi ? (oa > k_a) : (oa < k_a)) k_a = oa;
        if (want_hi ? (ob < k_b) : (ob > k_b)) k_b = ob;
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_desc_key(uint64_t& key, int lane) {
    warp_bitonic_merge_key<2>(key, lane, (lane & 2) == 0);
    warp_bitonic_merge_key<4>(key, lane, (lane & 4) == 0);
    warp_bitonic_merge_key<8>(key, lane, (lane & 8) == 0);
    warp_bitonic_merge_key<16>(key, lane, (lane & 16) == 0);
    warp_bitonic_merge_key<32>(key, lane, true);
}

__device__ __forceinline__ void warp_bitonic_sort32_pair_key(uint64_t& k_desc, uint64_t& k_asc,
                                                             int lane) {
    warp_bitonic_merge_pair_key<2>(k_desc, k_asc, lane, (lane & 2) == 0);
    warp_bitonic_merge_pair_key<4>(k_desc, k_asc, lane, (lane & 4) == 0);
    warp_bitonic_merge_pair_key<8>(k_desc, k_asc, lane, (lane & 8) == 0);
    warp_bitonic_merge_pair_key<16>(k_desc, k_asc, lane, (lane & 16) == 0);
    warp_bitonic_merge_pair_key<32>(k_desc, k_asc, lane, true);
}

__device__ __forceinline__ uint64_t warp8_argmax_key(uint64_t key) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, off);
        if (ok > key) key = ok;
    }
    return key;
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
    out_ord = (valid_s && !isnan(score)) ? float_order_key(score) : k_topk_nan_ord;
    out_w = s;
}

template <RouterScore Score, bool CountExperts>
__device__ __forceinline__ void store_topk_lane(int lane, int top_k, int32_t expert, float weight,
                                                float weight_sum, float routed_scaling_factor,
                                                int32_t* __restrict__ irow,
                                                float* __restrict__ wrow,
                                                int32_t* __restrict__ counts) {
    if (lane >= top_k) return;
    float scale = 0.0f;
    if constexpr (Score == RouterScore::softmax) {
        scale = weight_sum > 0.0f ? (routed_scaling_factor / weight_sum) : 0.0f;
    } else if constexpr (Score == RouterScore::sigmoid) {
        scale = (static_cast<float>(top_k) * routed_scaling_factor) / (weight_sum + 1e-20f);
    } else {
        scale = routed_scaling_factor / (weight_sum + 1e-20f);
    }
    irow[lane] = expert;
    wrow[lane] = weight * scale;
    if constexpr (CountExperts) {
        if (counts != nullptr) atomicAdd(&counts[expert], 1);
    }
}

template <RouterScore Score, bool CountExperts, bool UseLdcg = false>
__device__ __forceinline__ void block_topk_256(const float* __restrict__ lrow,
                                               const float* __restrict__ bias, int experts,
                                               int top_k, int32_t* __restrict__ irow,
                                               float* __restrict__ wrow,
                                               int32_t* __restrict__ counts,
                                               float routed_scaling_factor = 1.0f) {
    if (top_k <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto ld_logit = [&](int e) -> float {
        if constexpr (UseLdcg) return __ldcg(lrow + e);
        else return lrow[e];
    };

    // Row stride 40 (80 4-byte banks = 16 mod 32) avoids bank conflicts for 8- and 16-wide LDS.64.
    constexpr int k_key_stride = 40;
    constexpr int k_fast_max_experts = 1024;
    __shared__ uint64_t sh_key[8][k_key_stride];
    __shared__ float sh_w[k_fast_max_experts];

    if (experts <= k_fast_max_experts) {
        uint64_t keys[4] = {0ULL, 0ULL, 0ULL, 0ULL};

        if constexpr (Score == RouterScore::softmax) {
            (void)bias;
            const float neg_inf = __uint_as_float(0xFF800000u);
            float logits[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
            float local_max = neg_inf;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + (s << 8);
                if (e < experts) {
                    const float v = ld_logit(e);
                    logits[s] = v;
                    if (isfinite(v)) local_max = fmaxf(local_max, v);
                }
            }
            const float row_max = block_reduce_max_256(local_max, sh_w, neg_inf);

            float local_sum = 0.0f;
            float exps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + (s << 8);
                if (e < experts && isfinite(logits[s]) && isfinite(row_max)) {
                    const float p = expf(logits[s] - row_max);
                    exps[s] = isfinite(p) ? p : 0.0f;
                    local_sum += exps[s];
                }
            }
            const float total_p = block_reduce_sum_256(local_sum, sh_w);
            const float inv_sum = (total_p > 0.0f && isfinite(total_p)) ? (1.0f / total_p) : 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + (s << 8);
                if (e < experts) {
                    if (isfinite(logits[s])) {
                        const float raw_p = exps[s] * inv_sum;
                        const float prob = isfinite(raw_p) ? raw_p : 0.0f;
                        sh_w[e] = prob;
                        keys[s] = pack_topk_key(float_order_key(prob + 0.0f), e, experts);
                    } else {
                        sh_w[e] = 0.0f;
                        keys[s] = pack_topk_key(k_topk_nan_ord, e, experts);
                    }
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + (s << 8);
                if (e < experts) {
                    const float b = bias ? bias[e] : 0.0f;
                    uint32_t ord = k_topk_nan_ord;
                    float w = 0.0f;
                    eval_non_softmax_expert<Score>(ld_logit(e), b, ord, w);
                    sh_w[e] = w;
                    keys[s] = pack_topk_key(ord, e, experts);
                }
            }
        }

        uint64_t k0 = keys[0];
        if (experts <= 256) {
            warp_bitonic_sort32_desc_key(k0, lane);
        } else if (experts <= 512) {
            uint64_t k1 = keys[1];
            warp_bitonic_sort32_pair_key(k0, k1, lane);
            if (k1 > k0) k0 = k1;
            warp_bitonic_merge_key<32>(k0, lane, true);
        } else {
            uint64_t k1 = keys[1];
            uint64_t k2 = keys[2];
            uint64_t k3 = keys[3];
            warp_bitonic_sort32_pair_key(k0, k1, lane);
            if (k1 > k0) k0 = k1;
            warp_bitonic_sort32_pair_key(k2, k3, lane);
            if (k3 > k2) k2 = k3;
            warp_bitonic_merge_pair_key<32>(k0, k2, lane, true);
            if (k2 > k0) k0 = k2;
            warp_bitonic_merge_key<32>(k0, lane, true);
        }

        sh_key[warp][lane] = k0;
        __syncthreads();

        if (warp == 0) {
            uint64_t merged = 0ULL;
            if (top_k <= 8) {
                const int g = lane >> 3;
                const int l = lane & 7;
                uint64_t a = sh_key[g][l];
                uint64_t b = sh_key[g + 4][7 - l];
                if (b > a) a = b;
                warp_bitonic_merge_key<8>(a, lane, (lane & 8) == 0);
                b = __shfl_xor_sync(0xFFFFFFFFu, a, 8);
                if (b > a) a = b;
                warp_bitonic_merge_key<8>(a, lane, (lane & 16) == 0);
                b = __shfl_xor_sync(0xFFFFFFFFu, a, 16);
                if (b > a) a = b;
                warp_bitonic_merge_key<8>(a, lane, true);
                merged = a;
            } else if (top_k <= 16) {
                const int h = lane >> 4;
                const int l = lane & 15;
                uint64_t a0 = sh_key[h * 2][l];
                uint64_t b0 = sh_key[h * 2 + 1][15 - l];
                uint64_t a1 = sh_key[h * 2 + 4][l];
                uint64_t b1 = sh_key[h * 2 + 5][15 - l];
                if (b0 > a0) a0 = b0;
                if (b1 > a1) a1 = b1;
                warp_bitonic_merge_pair_key<16>(a0, a1, lane, (lane & 16) == 0);

                if (a1 > a0) a0 = a1;
                warp_bitonic_merge_key<16>(a0, lane, (lane & 16) == 0);
                const uint64_t hi = __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
                if (hi > a0) a0 = hi;
                warp_bitonic_merge_key<16>(a0, lane, true);
                merged = a0;
            } else {
                uint64_t cur = sh_key[0][lane];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    const uint64_t cand = sh_key[w][31 - lane];
                    if (cand > cur) cur = cand;
                    warp_bitonic_merge_key<32>(cur, lane, true);
                }
                merged = cur;
            }

            const int32_t my_e =
                (lane < top_k) ? static_cast<int32_t>(unpack_topk_expert(merged, experts)) : 0;
            const float my_w = (lane < top_k) ? sh_w[my_e] : 0.0f;
            float sum = 0.0f;
            for (int r = 0; r < top_k; ++r) {
                sum += __shfl_sync(0xFFFFFFFFu, my_w, r);
            }
            store_topk_lane<Score, CountExperts>(lane, top_k, my_e, my_w, sum,
                                                 routed_scaling_factor, irow, wrow, counts);
        }
        return;
    }

    float row_max = 0.0f;
    float inv_sum = 0.0f;
    if constexpr (Score == RouterScore::softmax) {
        (void)bias;
        const float neg_inf = __uint_as_float(0xFF800000u);
        float local_max = neg_inf;
        for (int e = tid; e < experts; e += 256) {
            const float v = ld_logit(e);
            if (isfinite(v)) local_max = fmaxf(local_max, v);
        }
        row_max = block_reduce_max_256(local_max, sh_w, neg_inf);
        float local_sum = 0.0f;
        for (int e = tid; e < experts; e += 256) {
            const float v = ld_logit(e);
            if (isfinite(v) && isfinite(row_max)) {
                const float p = expf(v - row_max);
                if (isfinite(p)) local_sum += p;
            }
        }
        const float total_p = block_reduce_sum_256(local_sum, sh_w);
        inv_sum = (total_p > 0.0f && isfinite(total_p)) ? (1.0f / total_p) : 0.0f;
    }

    for (int r = 0; r < top_k; ++r) {
        uint64_t best_key = 0ULL;
        float best_val = 0.0f;
        for (int e = tid; e < experts; e += 256) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (unpack_topk_expert(sh_key[warp][p], experts) == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            uint32_t o = k_topk_nan_ord;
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
            const uint64_t key = pack_topk_key(o, e, experts);
            if (key > best_key) {
                best_key = key;
                best_val = w;
            }
        }
        warp_argmax_key_val(best_key, best_val);
        if (lane == 0) {
            sh_key[warp][r] = best_key;
            sh_w[warp * k_max_generic_topk + r] = best_val;
        }
        __syncwarp();
    }

    __syncthreads();

    if (warp == 0) {
        int pos = 0;
        uint64_t cur_k = (lane < 8) ? sh_key[lane][0] : 0ULL;
        float cur_v = (lane < 8) ? sh_w[lane * k_max_generic_topk] : 0.0f;
        int32_t my_e = 0;
        float my_w = 0.0f;
        float sum = 0.0f;
        for (int r = 0; r < top_k; ++r) {
            const uint64_t best_k = warp8_argmax_key(cur_k);
            const int win_e0 = unpack_topk_expert(best_k, experts);
            const int win_e = __shfl_sync(0xFFFFFFFFu, win_e0, 0);
            const int win_w = (win_e >> 5) & 7;
            const float win_v = __shfl_sync(0xFFFFFFFFu, cur_v, win_w);
            sum += win_v;
            if (lane == r) {
                my_e = win_e;
                my_w = win_v;
            }
            if (lane == win_w) {
                ++pos;
                cur_k = (pos < top_k) ? sh_key[lane][pos] : 0ULL;
                cur_v = (pos < top_k) ? sh_w[lane * k_max_generic_topk + pos] : 0.0f;
            }
        }
        store_topk_lane<Score, CountExperts>(lane, top_k, my_e, my_w, sum, routed_scaling_factor,
                                             irow, wrow, counts);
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
