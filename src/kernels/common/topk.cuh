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

template <int Width, bool Desc>
__device__ __forceinline__ void warp_bitonic_merge_uniform(uint64_t& key, int lane) {
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, j);
        const bool want_hi = ((lane & j) == 0) == Desc;
        if (want_hi ? (ok > key) : (ok < key)) key = ok;
    }
}

template <int Width>
__device__ __forceinline__ void warp_bitonic_merge_uniform_pair(uint64_t& k_desc, uint64_t& k_asc,
                                                                int lane) {
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t od = __shfl_xor_sync(0xFFFFFFFFu, k_desc, j);
        const uint64_t oa = __shfl_xor_sync(0xFFFFFFFFu, k_asc, j);
        const bool want_hi = (lane & j) == 0;
        if (want_hi ? (od > k_desc) : (od < k_desc)) k_desc = od;
        if (want_hi ? (oa < k_asc) : (oa > k_asc)) k_asc = oa;
    }
}

template <int Width, int GroupMask, bool EvenDesc>
__device__ __forceinline__ void warp_bitonic_merge_grouped(uint64_t& key, int lane) {
    const bool desc = ((lane & GroupMask) == 0) == EvenDesc;
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, j);
        const bool want_hi = ((lane & j) == 0) == desc;
        if (want_hi ? (ok > key) : (ok < key)) key = ok;
    }
}

template <int Width, int GroupMask>
__device__ __forceinline__ void warp_bitonic_merge_grouped_pair(uint64_t& k_even_desc,
                                                                uint64_t& k_even_asc, int lane) {
    const bool desc0 = (lane & GroupMask) == 0;
#pragma unroll
    for (int j = Width >> 1; j > 0; j >>= 1) {
        const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k_even_desc, j);
        const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k_even_asc, j);
        const bool want_hi0 = ((lane & j) == 0) == desc0;
        if (want_hi0 ? (o0 > k_even_desc) : (o0 < k_even_desc)) k_even_desc = o0;
        if (want_hi0 ? (o1 < k_even_asc) : (o1 > k_even_asc)) k_even_asc = o1;
    }
}

template <bool Desc>
__device__ __forceinline__ void warp_bitonic_sort32_key(uint64_t& key, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool up = ((lane & k) == 0) == Desc;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, key, j);
            const bool want_hi = ((lane & j) == 0) == up;
            if (want_hi ? (ok > key) : (ok < key)) key = ok;
        }
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_pair_key(uint64_t& k_desc, uint64_t& k_asc,
                                                             int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool up_d = (lane & k) == 0;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t od = __shfl_xor_sync(0xFFFFFFFFu, k_desc, j);
            const uint64_t oa = __shfl_xor_sync(0xFFFFFFFFu, k_asc, j);
            const bool want_hi_d = ((lane & j) == 0) == up_d;
            if (want_hi_d ? (od > k_desc) : (od < k_desc)) k_desc = od;
            if (want_hi_d ? (oa < k_asc) : (oa > k_asc)) k_asc = oa;
        }
    }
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

    // Row stride 40 (80 4-byte banks = 16 mod 32) avoids bank conflicts for 8- and 16-wide LDS.64.
    constexpr int k_key_stride = 40;
    __shared__ uint64_t sh_key[8][k_key_stride];
    __shared__ float sh_w[1024];

    if (experts <= 1024) {
        auto make_key = [&](uint32_t ord, int e) -> uint64_t {
            return (static_cast<uint64_t>(ord) << 16) | static_cast<uint64_t>(experts - 1 - e);
        };

        uint64_t keys[4] = {0ULL, 0ULL, 0ULL, 0ULL};

        if constexpr (Score == RouterScore::softmax) {
            (void)bias;
            const float neg_inf = __int_as_float(0xFF800000u);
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
                        keys[s] = make_key(float_order_key(prob + 0.0f), e);
                    } else {
                        sh_w[e] = 0.0f;
                        keys[s] = make_key(1u, e);
                    }
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int e = tid + (s << 8);
                if (e < experts) {
                    const float b = bias ? bias[e] : 0.0f;
                    uint32_t ord = 1u;
                    float w = 0.0f;
                    eval_non_softmax_expert<Score>(ld_logit(e), b, ord, w);
                    sh_w[e] = w;
                    keys[s] = make_key(ord, e);
                }
            }
        }

        uint64_t k0 = keys[0];
        if (experts <= 256) {
            warp_bitonic_sort32_key<true>(k0, lane);
        } else if (experts <= 512) {
            uint64_t k1 = keys[1];
            warp_bitonic_sort32_pair_key(k0, k1, lane);
            if (k1 > k0) k0 = k1;
            warp_bitonic_merge_uniform<32, true>(k0, lane);
        } else {
            uint64_t k1 = keys[1];
            uint64_t k2 = keys[2];
            uint64_t k3 = keys[3];
            warp_bitonic_sort32_pair_key(k0, k1, lane);
            if (k1 > k0) k0 = k1;
            warp_bitonic_sort32_pair_key(k2, k3, lane);
            if (k3 > k2) k2 = k3;
            warp_bitonic_merge_uniform_pair<32>(k0, k2, lane);
            if (k2 > k0) k0 = k2;
            warp_bitonic_merge_uniform<32, true>(k0, lane);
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
                warp_bitonic_merge_grouped<8, 8, true>(a, lane);
                b = __shfl_xor_sync(0xFFFFFFFFu, a, 8);
                if (b > a) a = b;
                warp_bitonic_merge_grouped<8, 16, true>(a, lane);
                b = __shfl_xor_sync(0xFFFFFFFFu, a, 16);
                if (b > a) a = b;
                warp_bitonic_merge_uniform<8, true>(a, lane);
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
                warp_bitonic_merge_grouped_pair<16, 16>(a0, a1, lane);

                if (a1 > a0) a0 = a1;
                warp_bitonic_merge_grouped<16, 16, true>(a0, lane);
                const uint64_t hi = __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
                if (hi > a0) a0 = hi;
                warp_bitonic_merge_uniform<16, true>(a0, lane);
                merged = a0;
            } else {
                uint64_t cur = sh_key[0][lane];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    const uint64_t cand = sh_key[w][31 - lane];
                    if (cand > cur) cur = cand;
                    warp_bitonic_merge_uniform<32, true>(cur, lane);
                }
                merged = cur;
            }

            const int32_t my_e =
                (lane < top_k) ? ((experts - 1) - static_cast<int>(merged & 0xFFFFu)) : 0;
            const float my_w = (lane < top_k) ? sh_w[my_e] : 0.0f;
            float sum = 0.0f;
            for (int r = 0; r < top_k; ++r) {
                sum += __shfl_sync(0xFFFFFFFFu, my_w, r);
            }
            if (lane < top_k) {
                float scale = 0.0f;
                if constexpr (Score == RouterScore::softmax) {
                    scale = sum > 0.0f ? (routed_scaling_factor / sum) : 0.0f;
                } else if constexpr (Score == RouterScore::sigmoid) {
                    scale = (static_cast<float>(top_k) * routed_scaling_factor) / (sum + 1e-20f);
                } else {
                    scale = routed_scaling_factor / (sum + 1e-20f);
                }
                irow[lane] = my_e;
                wrow[lane] = my_w * scale;
                if constexpr (CountExperts) {
                    if (counts != nullptr) atomicAdd(&counts[my_e], 1);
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
                const int pe = (experts - 1) - static_cast<int>(sh_key[warp][p] & 0xFFFFu);
                if (pe == e) {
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
            const int win_e0 = (experts - 1) - static_cast<int>(best_k & 0xFFFFu);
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
        if (lane < top_k) {
            float scale = 0.0f;
            if constexpr (Score == RouterScore::softmax) {
                scale = sum > 0.0f ? (routed_scaling_factor / sum) : 0.0f;
            } else if constexpr (Score == RouterScore::sigmoid) {
                scale = (static_cast<float>(top_k) * routed_scaling_factor) / (sum + 1e-20f);
            } else {
                scale = routed_scaling_factor / (sum + 1e-20f);
            }
            irow[lane] = my_e;
            wrow[lane] = my_w * scale;
            if constexpr (CountExperts) {
                if (counts != nullptr) atomicAdd(&counts[my_e], 1);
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
