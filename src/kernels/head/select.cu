#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/head/head_device.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

constexpr int k_res_threads = 256;
constexpr int k_res_per = 4;
constexpr int k_res_span = k_res_threads * k_res_per;
static_assert(k_res_span == k_residual_span);

__host__ __device__ __forceinline__ int residual_blocks(int vocab) {
    return (vocab + k_res_span - 1) / k_res_span;
}

__global__ void __launch_bounds__(k_block)
argmax_single_cta_kernel(const float* __restrict__ logits, int vocab, int64_t stride,
                         int32_t* __restrict__ out) {
    __shared__ Reduce red;
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * stride;
    const auto* row4 = reinterpret_cast<const float4*>(row);
    const int v4 = vocab >> 2;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for (int q = threadIdx.x; q < v4; q += k_block) {
        const float4 f = row4[q];
        const int base = q << 2;
        update_best(f.x, base + 0, bv, bi);
        update_best(f.y, base + 1, bv, bi);
        update_best(f.z, base + 2, bv, bi);
        update_best(f.w, base + 3, bv, bi);
    }
    const int tail_v = (v4 << 2) + threadIdx.x;
    if (tail_v < vocab) update_best(row[tail_v], tail_v, bv, bi);
    const int best = block_argmax(bv, bi, red);
    if (threadIdx.x == 0) out[blockIdx.x] = best == INT_MAX ? 0 : best;
}

__device__ __forceinline__ void finalize_part_argmax(int r, int b, int parts, float bv, int bi,
                                                     FastReduce& red, SelectPartialsView part,
                                                     uint32_t* __restrict__ done,
                                                     int32_t* __restrict__ out) {
    fast_argmax(bv, bi, red);
    float* pv = part.v + static_cast<std::size_t>(r) * k_fast_parts;
    int32_t* pi = part.i + static_cast<std::size_t>(r) * k_fast_parts;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
    }
    if (!finish_nparts(&done[r], parts, red)) return;
    bv = -CUDART_INF_F;
    bi = INT_MAX;
    if (threadIdx.x < parts) {
        bv = const_cast<volatile float&>(pv[threadIdx.x]);
        bi = const_cast<volatile int32_t&>(pi[threadIdx.x]);
    }
    fast_argmax(bv, bi, red);
    if (threadIdx.x == 0) {
        out[r] = bi == INT_MAX ? 0 : bi;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
argmax_fast_kernel(const float* __restrict__ logits, int vocab, int64_t stride, int parts,
                   SelectPartialsView part, uint32_t* __restrict__ done,
                   int32_t* __restrict__ out) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;
    for_each_part(row, vocab, parts, b, [&](float x, int idx) { update_best(x, idx, bv, bi); });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

enum class SelectScore { gumbel_logit, gumbel_prob };

template <SelectScore k_score>
__global__ void __launch_bounds__(k_fast)
select_gumbel_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, unsigned long long seed,
                     unsigned long long counter, SelectPartialsView part,
                     uint32_t* __restrict__ done, int32_t* __restrict__ out,
                     const uint32_t* __restrict__ thr) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const bool has_thr = (thr != nullptr);
    const uint32_t thr_r = has_thr ? thr[r] : 0u;
    float bv = -CUDART_INF_F;
    int bi = INT_MAX;

    for_each_part(row, vocab, parts, b, [&](float x, int v) {
        float s = 0.0f;
        if constexpr (k_score == SelectScore::gumbel_logit) {
            const float z = transform_logit(x, softcap, inv_softcap, inv_t);
            if (z == -CUDART_INF_F) return;
            if (has_thr && float_order_key(z) < thr_r) return;
            s = __fadd_rn(z, gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
        } else {
            if (!(x > 0.0f)) return;
            s = __fadd_rn(logf(x),
                          gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
        }
        update_best(s, v, bv, bi);
    });
    finalize_part_argmax(r, b, parts, bv, bi, red, part, done, out);
}

__global__ void uniform_kernel(int n, unsigned long long seed, unsigned long long counter,
                               float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = static_cast<float>(random_bits(seed, counter, 0xFFFFFFFFu, static_cast<uint32_t>(i))) *
                 (1.0f / 16777216.0f);
    }
}

__global__ void greedy_accept_kernel(const int32_t* __restrict__ target,
                                     const int32_t* __restrict__ drafts,
                                     const int32_t* __restrict__ count_dev, int n_cap,
                                     AcceptResult* __restrict__ out) {
    const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
    int acc = 0;
    while (acc < n && drafts[acc] == target[acc]) ++acc;
    out->accepted = acc;
    out->next = target[acc];
}

__device__ __forceinline__ float res_block_sum(float v, float* smem) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_res_threads / 32; ++w) s += smem[w];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float q_of(const float* draft_logits, int64_t draft_stride, int r, int x,
                                      float temperature, const float* qstats) {
    const float s = __fdiv_rn(draft_logits[static_cast<std::size_t>(r) * draft_stride + x], temperature);
    return __fdiv_rn(expf(__fsub_rn(s, qstats[2 * r])), qstats[2 * r + 1]);
}

template <bool Dist>
__global__ void __launch_bounds__(k_res_threads)
residual_kernel(const float* __restrict__ p, const float* __restrict__ draft_logits, int vocab,
                int64_t draft_stride, const int32_t* __restrict__ drafts,
                const int32_t* __restrict__ count_dev, int n_cap, float temperature,
                const float* __restrict__ qstats, const float* __restrict__ u,
                float* __restrict__ ws_sum, float* __restrict__ resid,
                AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_aux;
    __shared__ float scratch[k_res_threads / 32];
    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int d = drafts[acc];
            if (d < 0 || d >= vocab) break;
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            const float lhs = Dist ? __fmul_rn(u[acc], q_of(draft_logits, draft_stride, acc, d,
                                                            temperature, qstats))
                                   : u[acc];
            if (!(lhs < pd)) break;
        }
        sh_acc = acc;
        sh_aux = Dist ? n : (acc < n ? drafts[acc] : -1);
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    const float* da = (Dist && a < sh_aux)
                          ? (draft_logits + static_cast<std::size_t>(a) * draft_stride)
                          : nullptr;
    const float qm = (Dist && a < sh_aux) ? qstats[2 * a] : 0.0f;
    const float qs = (Dist && a < sh_aux) ? qstats[2 * a + 1] : 1.0f;
    float s = 0.0f;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        const float px = pa[x];
        float w = px;
        if constexpr (Dist) {
            if (a < sh_aux) {
                w = fmaxf(__fsub_rn(px, __fdiv_rn(expf(__fsub_rn(__fdiv_rn(da[x], temperature), qm)), qs)),
                          0.0f);
            }
        } else if (x == sh_aux) {
            w = 0.0f;
        }
        resid[x] = w;
        s += w;
    }
    s = res_block_sum(s, scratch);
    if (threadIdx.x == 0) ws_sum[blockIdx.x] = s;
}

__global__ void __launch_bounds__(32)
sample_sparse_topk_kernel(const int32_t* __restrict__ cand_ids,
                          const float* __restrict__ cand_logits, int k_elems,
                          const float* __restrict__ temp_dev,
                          const int32_t* __restrict__ top_k_dev,
                          const float* __restrict__ top_p_dev,
                          const uint64_t* __restrict__ seed_dev, int step_idx,
                          int32_t* __restrict__ out_token,
                          int32_t* __restrict__ sparse_ids_out,
                          float* __restrict__ sparse_probs_out,
                          float* __restrict__ top_prob_out) {
    const int lane = static_cast<int>(threadIdx.x);
    const float val = (lane < k_elems) ? cand_logits[lane] : -CUDART_INF_F;
    const int32_t cid = (lane < k_elems) ? cand_ids[lane] : INT_MAX;
    float u = 0.0f;
    if (lane == 0) {
        const unsigned long long seed = static_cast<unsigned long long>(*seed_dev);
        u = static_cast<float>(
                random_bits(seed, static_cast<unsigned long long>(step_idx), 0x53504152u, 0u)) *
            (1.0f / 16777216.0f);
    }
    u = __shfl_sync(0xFFFFFFFFu, u, 0);
    float top_p0 = 0.0f;
    const int32_t chosen = warp_sample_sparse_topk(
        val, cid, k_elems, *temp_dev, *top_k_dev, *top_p_dev, u, lane, sparse_ids_out,
        sparse_probs_out, &top_p0);
    if (lane == 0) {
        *out_token = chosen;
        if (top_prob_out != nullptr) *top_prob_out = top_p0;
    }
}

__global__ void __launch_bounds__(k_res_threads)
residual_sparse_kernel(const float* __restrict__ p, int vocab,
                       const int32_t* __restrict__ drafts, const int32_t* __restrict__ count_dev,
                       int n_cap, const int32_t* __restrict__ sparse_ids,
                       const float* __restrict__ sparse_probs, int sparse_stride, int sparse_k,
                       const float* __restrict__ u, float* __restrict__ ws_sum,
                       float* __restrict__ resid, AcceptResult* __restrict__ out) {
    __shared__ int sh_acc;
    __shared__ int sh_n;
    __shared__ int sh_local_n;
    __shared__ int32_t sh_local_id[k_max_sparse_topk];
    __shared__ float sh_local_q[k_max_sparse_topk];
    __shared__ float scratch[k_res_threads / 32];

    if (threadIdx.x == 0) {
        const int n = count_dev != nullptr ? min(max(*count_dev, 0), n_cap) : n_cap;
        int acc = 0;
        for (; acc < n; ++acc) {
            const int32_t d = drafts[acc];
            if (d < 0 || d >= vocab) break;
            const float pd = p[static_cast<std::size_t>(acc) * vocab + d];
            const int32_t* s_ids = sparse_ids + static_cast<std::size_t>(acc) * sparse_stride;
            const float* s_probs = sparse_probs + static_cast<std::size_t>(acc) * sparse_stride;
            float qd = 0.0f;
            for (int k = 0; k < sparse_k; ++k) {
                if (s_ids[k] == d) qd += s_probs[k];
            }
            if (!(qd > 0.0f) || !(__fmul_rn(u[acc], qd) < pd)) break;
        }
        sh_acc = acc;
        sh_n = n;
        sh_local_n = 0;
        if (blockIdx.x == 0) out->accepted = acc;
    }
    __syncthreads();

    const int a = sh_acc;
    const int x0 = blockIdx.x * k_res_span;
    const int x1 = min(vocab, x0 + k_res_span);

    if (a < sh_n && threadIdx.x < 32) {
        const int lane = static_cast<int>(threadIdx.x);
        const int32_t* s_ids = sparse_ids + static_cast<std::size_t>(a) * sparse_stride;
        const float* s_probs = sparse_probs + static_cast<std::size_t>(a) * sparse_stride;
        const int32_t id = (lane < sparse_k) ? s_ids[lane] : -1;
        const float qp = (lane < sparse_k) ? s_probs[lane] : 0.0f;
        const bool hit = (lane < sparse_k) && (id >= x0) && (id < x1) && (qp > 0.0f);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) sh_local_n = __popc(mask);
        if (hit) {
            const int dst = __popc(mask & ((1u << lane) - 1u));
            sh_local_id[dst] = id;
            sh_local_q[dst] = qp;
        }
    }
    __syncthreads();

    const float* pa = p + static_cast<std::size_t>(a) * vocab;
    const int local_n = sh_local_n;
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x >= vocab) break;
        float w = pa[x];
        if (local_n > 0) {
            float qx = 0.0f;
            for (int i = 0; i < local_n; ++i) {
                if (sh_local_id[i] == x) qx += sh_local_q[i];
            }
            if (qx > 0.0f) w = fmaxf(__fsub_rn(w, qx), 0.0f);
        }
        resid[x] = w;
        s += w;
    }
    s = res_block_sum(s, scratch);
    if (threadIdx.x == 0) ws_sum[blockIdx.x] = s;
}

__global__ void __launch_bounds__(k_res_threads)
residual_fallback_kernel(const float* __restrict__ p, int vocab, const float* __restrict__ ws_sum,
                         float* __restrict__ resid, const AcceptResult* __restrict__ out) {
    __shared__ float scratch[k_res_threads / 32];
    float s = 0.0f;
    const int nblocks = residual_blocks(vocab);
    for (int b = threadIdx.x; b < nblocks; b += k_res_threads) s += ws_sum[b];
    if (res_block_sum(s, scratch) > 0.0f) return;
    const float* pa = p + static_cast<std::size_t>(out->accepted) * vocab;
    const int x0 = blockIdx.x * k_res_span;
#pragma unroll
    for (int j = 0; j < k_res_per; ++j) {
        const int x = x0 + j * k_res_threads + threadIdx.x;
        if (x < vocab) resid[x] = pa[x];
    }
}

__device__ __forceinline__ void compute_sorted_topk_probs(const float* vals, int k,
                                                          float temperature, float top_p,
                                                          float min_p, float softcap,
                                                          float* probs) {
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const float zmax = transform_logit(vals[0], softcap, inv_sc, inv_t);
    const float min_z =
        (min_p > 0.0f) ? (min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax)) : -CUDART_INF_F;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        const float z = transform_logit(vals[i], softcap, inv_sc, inv_t);
        const float w = (i == 0 || z >= min_z) ? expf(z - zmax) : 0.0f;
        probs[i] = w;
        sum += w;
    }
    if (sum > 0.0f && sum == sum) {
        const float inv_sum = 1.0f / sum;
        for (int i = 0; i < k; ++i) probs[i] *= inv_sum;
    } else {
        probs[0] = 1.0f;
        for (int i = 1; i < k; ++i) probs[i] = 0.0f;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        float cdf = 0.0f;
        float kept_sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float p = probs[i];
            const bool keep = (i == 0) || (p > 0.0f && cdf < top_p);
            cdf += p;
            if (keep) {
                kept_sum += p;
            } else {
                probs[i] = 0.0f;
            }
        }
        if (kept_sum > 0.0f && kept_sum == kept_sum) {
            const float inv_k = 1.0f / kept_sum;
            for (int i = 0; i < k; ++i) probs[i] *= inv_k;
        } else {
            probs[0] = 1.0f;
            for (int i = 1; i < k; ++i) probs[i] = 0.0f;
        }
    }
}

__device__ __forceinline__ int32_t sample_cdf_topk(const int32_t* ids, const float* probs, int k,
                                                   float u) {
    float cdf = 0.0f;
    int last_nz = 0;
    for (int i = 0; i < k; ++i) {
        const float p = probs[i];
        if (p > 0.0f) {
            last_nz = i;
            cdf += p;
            if (cdf > u) return ids[i];
        }
    }
    return ids[last_nz];
}

__global__ void __launch_bounds__(32)
sample_topk_kernel(const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_vals,
                   int rows, int top_k, float temperature, float top_p, float min_p, float softcap,
                   unsigned long long seed, unsigned long long counter,
                   int32_t* __restrict__ out) {
    __shared__ float probs[k_max_pruned_topk];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || threadIdx.x != 0) return;
    const int32_t* ids = topk_ids + static_cast<std::size_t>(r) * top_k;
    const float* vals = topk_vals + static_cast<std::size_t>(r) * top_k;
    compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
    const float u = static_cast<float>(random_bits(seed, counter + static_cast<unsigned long long>(r),
                                                   0x544F504Bu, 0u)) *
                    (1.0f / 16777216.0f);
    out[r] = sample_cdf_topk(ids, probs, top_k, u);
}

__global__ void __launch_bounds__(32)
verify_accept_topk_kernel(const int32_t* __restrict__ topk_ids,
                          const float* __restrict__ topk_vals, int m, int top_k,
                          const int32_t* __restrict__ drafts, const int32_t* __restrict__ count_dev,
                          int n_cap, const int32_t* __restrict__ sparse_ids,
                          const float* __restrict__ sparse_probs, int sparse_stride, int sparse_k,
                          float temperature, float top_p, float min_p, float softcap,
                          unsigned long long seed, unsigned long long counter,
                          AcceptResult* __restrict__ out) {
    __shared__ float probs[k_max_pruned_topk];
    __shared__ float resid[k_max_pruned_topk];
    if (threadIdx.x != 0) return;
    const int n = min(m - 1, (count_dev != nullptr) ? min(max(*count_dev, 0), n_cap) : n_cap);
    const bool use_sparse = (sparse_ids != nullptr && sparse_probs != nullptr && sparse_k > 0);

    if (!use_sparse) {
        int acc = 0;
        for (; acc < n; ++acc) {
            const int32_t* ids = topk_ids + static_cast<std::size_t>(acc) * top_k;
            const float* vals = topk_vals + static_cast<std::size_t>(acc) * top_k;
            compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
            const float u =
                static_cast<float>(random_bits(seed, counter + static_cast<unsigned long long>(acc),
                                               0x544F504Bu, 0u)) *
                (1.0f / 16777216.0f);
            const int32_t pred = sample_cdf_topk(ids, probs, top_k, u);
            if (pred != drafts[acc]) {
                out->accepted = acc;
                out->next = pred;
                return;
            }
        }
        const int32_t* ids = topk_ids + static_cast<std::size_t>(acc) * top_k;
        const float* vals = topk_vals + static_cast<std::size_t>(acc) * top_k;
        compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
        const float u =
            static_cast<float>(random_bits(seed, counter + static_cast<unsigned long long>(acc),
                                           0x544F504Bu, 0u)) *
            (1.0f / 16777216.0f);
        out->accepted = acc;
        out->next = sample_cdf_topk(ids, probs, top_k, u);
        return;
    }

    int acc = 0;
    for (; acc < n; ++acc) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(acc) * top_k;
        const float* vals = topk_vals + static_cast<std::size_t>(acc) * top_k;
        compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
        const int32_t d = drafts[acc];
        float pd = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            if (ids[k] == d) {
                pd = probs[k];
                break;
            }
        }
        const int32_t* s_ids = sparse_ids + static_cast<std::size_t>(acc) * sparse_stride;
        const float* s_probs = sparse_probs + static_cast<std::size_t>(acc) * sparse_stride;
        float qd = 0.0f;
        for (int k = 0; k < sparse_k; ++k) {
            if (s_ids[k] == d) qd += s_probs[k];
        }
        const float u = static_cast<float>(
                            random_bits(seed, counter, 0xFFFFFFFFu, static_cast<uint32_t>(acc))) *
                        (1.0f / 16777216.0f);
        if (!(qd > 0.0f) || !(__fmul_rn(u, qd) < pd)) break;
    }

    const int32_t* ids = topk_ids + static_cast<std::size_t>(acc) * top_k;
    const float* vals = topk_vals + static_cast<std::size_t>(acc) * top_k;
    if (acc == n) {
        compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
    }
    float rsum = 0.0f;
    if (acc < n) {
        const int32_t* s_ids = sparse_ids + static_cast<std::size_t>(acc) * sparse_stride;
        const float* s_probs = sparse_probs + static_cast<std::size_t>(acc) * sparse_stride;
        for (int k = 0; k < top_k; ++k) {
            const int32_t tok = ids[k];
            float qx = 0.0f;
            for (int j = 0; j < sparse_k; ++j) {
                if (s_ids[j] == tok) qx += s_probs[j];
            }
            const float w = fmaxf(__fsub_rn(probs[k], qx), 0.0f);
            resid[k] = w;
            rsum += w;
        }
    }
    if (rsum > 0.0f && rsum == rsum) {
        const float inv_r = 1.0f / rsum;
        for (int k = 0; k < top_k; ++k) resid[k] *= inv_r;
    } else {
        for (int k = 0; k < top_k; ++k) resid[k] = probs[k];
    }
    const float u_res =
        static_cast<float>(random_bits(seed, counter + 1ULL, 0x544F504Bu, 0u)) *
        (1.0f / 16777216.0f);
    out->accepted = acc;
    out->next = sample_cdf_topk(ids, resid, top_k, u_res);
}

__global__ void __launch_bounds__(32)
verify_accept_tree_greedy_kernel(const int32_t* __restrict__ target_argmax,
                                 const TreeSpec* __restrict__ tree_spec,
                                 AcceptResult* __restrict__ accept_out,
                                 TreeCommit* __restrict__ commit_out,
                                 int32_t* __restrict__ emitted_out) {
    if (threadIdx.x != 0) return;
    const int n_nodes = tree_spec->num_nodes;
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t pred = target_argmax[cur];
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint32_t cm = static_cast<uint32_t>(tree_spec->child_mask[cur]);
        while (cm != 0u) {
            const int c = __ffs(static_cast<int>(cm)) - 1;
            cm &= (cm - 1u);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

__global__ void __launch_bounds__(32)
verify_accept_tree_topk_kernel(const int32_t* __restrict__ topk_ids,
                               const float* __restrict__ topk_vals, int top_k,
                               const TreeSpec* __restrict__ tree_spec, float temperature,
                               float top_p, float min_p, float softcap, unsigned long long seed,
                               unsigned long long counter, AcceptResult* __restrict__ accept_out,
                               TreeCommit* __restrict__ commit_out,
                               int32_t* __restrict__ emitted_out) {
    __shared__ float probs[k_max_pruned_topk];
    if (threadIdx.x != 0) return;
    const int n_nodes = tree_spec->num_nodes;
    int cur = 0;
    int accepted = 0;
    commit_out->path[0] = 0;
    for (;;) {
        const int32_t* ids = topk_ids + static_cast<std::size_t>(cur) * top_k;
        const float* vals = topk_vals + static_cast<std::size_t>(cur) * top_k;
        compute_sorted_topk_probs(vals, top_k, temperature, top_p, min_p, softcap, probs);
        const float u =
            static_cast<float>(
                random_bits(seed, counter + static_cast<unsigned long long>(accepted),
                            0x544F504Bu, 0u)) *
            (1.0f / 16777216.0f);
        const int32_t pred = sample_cdf_topk(ids, probs, top_k, u);
        emitted_out[accepted] = pred;
        int next_c = -1;
        uint32_t cm = static_cast<uint32_t>(tree_spec->child_mask[cur]);
        while (cm != 0u) {
            const int c = __ffs(static_cast<int>(cm)) - 1;
            cm &= (cm - 1u);
            if (c > cur && c < n_nodes && tree_spec->tokens[c] == pred) {
                next_c = c;
                break;
            }
        }
        if (next_c < 0 || accepted + 1 >= n_nodes) {
            accept_out->accepted = accepted;
            accept_out->next = pred;
            commit_out->count = accepted + 1;
            return;
        }
        ++accepted;
        commit_out->path[accepted] = static_cast<int16_t>(next_c);
        cur = next_c;
    }
}

}  // namespace

namespace detail {

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    select_gumbel_kernel<SelectScore::gumbel_logit>
        <<<dim3(static_cast<unsigned>(k_fast_parts), static_cast<unsigned>(rows)), k_fast, 0,
           stream>>>(logits, vocab, stride, k_fast_parts, softcap, inv_softcap, inv_t, seed, counter,
                     ws.select, ws.select_done, out, thr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

void argmax(const float* logits, int rows, int vocab, int64_t logits_stride_elems, int32_t* out,
            const Workspace& ws, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::argmax: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && out != nullptr, "head::argmax: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0,
                 "head::argmax: logits must be 16-byte aligned");
    SEPPIA_CHECK((logits_stride_elems % 4) == 0,
                 "head::argmax: logits_stride_elems must be a multiple of 4");
    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace_view(ws, rows);
        const int parts = fast_parts_for(rows);
        argmax_fast_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)),
                             k_fast, 0, stream>>>(
            logits, vocab, logits_stride_elems, parts, wv.select, wv.select_done, out);
    } else {
        argmax_single_cta_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
            logits, vocab, logits_stride_elems, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void uniform(int n, SamplerRng& rng, float* out, Stream stream) {
    SEPPIA_CHECK(n >= 0 && (n == 0 || out != nullptr), "head::uniform: invalid arguments");
    if (n == 0) return;
    uniform_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
        n, rng.seed, rng.counter++, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_greedy(const int32_t* target_argmax, int m, const draft::Proposal& proposal,
                          AcceptResult* out, Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows,
                 "head::verify_accept_greedy: m must be in 1..8");
    SEPPIA_CHECK(target_argmax != nullptr && out != nullptr,
                 "head::verify_accept_greedy: null pointer");
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_greedy: proposal.tokens_dev required when m > 1");
    }
    greedy_accept_kernel<<<1, 1, 0, stream>>>(target_argmax, proposal.tokens_dev,
                                              proposal.count_dev, n_cap, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept(const float* target_logits, int m, int vocab, int64_t target_stride_elems,
                   const draft::Proposal& proposal, const SamplingParams& params, SamplerRng& rng,
                   const VerifyScratch& scratch, AcceptResult* out, const Workspace& ws,
                   Stream stream) {
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows, "head::verify_accept: m must be in 1..8");
    SEPPIA_CHECK(vocab > 0 && target_stride_elems >= vocab, "head::verify_accept: invalid vocab");
    SEPPIA_CHECK(target_logits != nullptr && out != nullptr, "head::verify_accept: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(target_logits) & 15u) == 0,
                 "head::verify_accept: target_logits must be 16-byte aligned");
    SEPPIA_CHECK((target_stride_elems % 4) == 0,
                 "head::verify_accept: target_stride_elems must be a multiple of 4");

    const WorkspaceView wv = bind_workspace_view(ws, m);
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept: proposal.tokens_dev required when m > 1");
    }

    if (params.temperature <= 0.0f || scratch.forced_target_dev != nullptr) {
        argmax(target_logits, m, vocab, target_stride_elems, wv.verify.target_argmax, ws, stream);
        const int32_t* tgt = scratch.forced_target_dev != nullptr ? scratch.forced_target_dev
                                                                  : wv.verify.target_argmax;
        greedy_accept_kernel<<<1, 1, 0, stream>>>(tgt, proposal.tokens_dev, proposal.count_dev,
                                                  n_cap, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(scratch.probs_f32 != nullptr && scratch.resid_f32 != nullptr,
                 "head::verify_accept: sampled mode requires scratch.probs_f32 and resid_f32");
    SEPPIA_CHECK(residual_blocks(vocab) <= k_max_residual_blocks,
                 "head::verify_accept: vocab exceeds residual workspace capacity");

    sampling_probs(target_logits, m, vocab, target_stride_elems, params, scratch.probs_f32, ws,
                   stream);
    if (n_cap > 0) uniform(n_cap, rng, wv.verify.uniforms, stream);

    const unsigned blocks = static_cast<unsigned>(residual_blocks(vocab));
    const bool use_sparse = (proposal.sparse_ids_dev != nullptr &&
                             proposal.sparse_probs_dev != nullptr &&
                             proposal.sparse_k_elems > 0);
    if (use_sparse) {
        SEPPIA_CHECK(proposal.sparse_k_elems <= k_max_sparse_topk &&
                         proposal.sparse_stride_elems >= proposal.sparse_k_elems,
                     "head::verify_accept: invalid sparse proposal dimensions");
        residual_sparse_kernel<<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, vocab, proposal.tokens_dev, proposal.count_dev, n_cap,
            proposal.sparse_ids_dev, proposal.sparse_probs_dev, proposal.sparse_stride_elems,
            proposal.sparse_k_elems, wv.verify.uniforms, wv.verify.residual_ws,
            scratch.resid_f32, out);
    } else if (proposal.mode == draft::Mode::distribution) {
        if (n_cap > 0) {
            SEPPIA_CHECK(proposal.logits_dev != nullptr,
                         "head::verify_accept: distribution mode requires proposal.logits_dev");
            SEPPIA_CHECK(proposal.logits_stride_elems >= vocab &&
                             (proposal.logits_stride_elems % 4) == 0,
                         "head::verify_accept: invalid proposal.logits_stride_elems");
        }
        const float* qstats = scratch.draft_qstats_f32;
        if (qstats == nullptr && n_cap > 0) {
            launch_qstats(proposal.logits_dev, n_cap, vocab, proposal.logits_stride_elems,
                          params.temperature, wv, wv.verify.qstats, stream);
            qstats = wv.verify.qstats;
        }
        residual_kernel<true><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, proposal.logits_dev, vocab, proposal.logits_stride_elems,
            proposal.tokens_dev, proposal.count_dev, n_cap, params.temperature, qstats,
            wv.verify.uniforms, wv.verify.residual_ws, scratch.resid_f32, out);
    } else {
        residual_kernel<false><<<blocks, k_res_threads, 0, stream>>>(
            scratch.probs_f32, nullptr, vocab, 0, proposal.tokens_dev, proposal.count_dev, n_cap,
            0.0f, nullptr, wv.verify.uniforms, wv.verify.residual_ws, scratch.resid_f32, out);
    }
    CUDA_CHECK(cudaGetLastError());

    residual_fallback_kernel<<<blocks, k_res_threads, 0, stream>>>(
        scratch.probs_f32, vocab, wv.verify.residual_ws, scratch.resid_f32, out);
    CUDA_CHECK(cudaGetLastError());

    select_gumbel_kernel<SelectScore::gumbel_prob>
        <<<dim3(static_cast<unsigned>(k_fast_parts), 1u), k_fast, 0, stream>>>(
            scratch.resid_f32, vocab, vocab, k_fast_parts, 0.0f, 0.0f, 1.0f, rng.seed,
            rng.counter++, wv.select, wv.select_done, &out->next, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void sample_sparse_topk(const int32_t* cand_ids_dev, const float* cand_logits_dev, int k_elems,
                        const float* temp_dev, const int32_t* top_k_dev, const float* top_p_dev,
                        const uint64_t* seed_dev, int step_idx, int32_t* out_token_dev,
                        int32_t* sparse_ids_out_dev, float* sparse_probs_out_dev, Stream stream,
                        float* top_prob_out_dev) {
    SEPPIA_CHECK(cand_ids_dev != nullptr && cand_logits_dev != nullptr && temp_dev != nullptr &&
                     top_k_dev != nullptr && top_p_dev != nullptr && seed_dev != nullptr &&
                     out_token_dev != nullptr && sparse_ids_out_dev != nullptr &&
                     sparse_probs_out_dev != nullptr,
                 "head::sample_sparse_topk: null pointer");
    SEPPIA_CHECK(k_elems >= 1 && k_elems <= k_max_sparse_topk,
                 "head::sample_sparse_topk: k_elems must be in 1..32");
    sample_sparse_topk_kernel<<<1, 32, 0, stream>>>(
        cand_ids_dev, cand_logits_dev, k_elems, temp_dev, top_k_dev, top_p_dev, seed_dev, step_idx,
        out_token_dev, sparse_ids_out_dev, sparse_probs_out_dev, top_prob_out_dev);
    CUDA_CHECK(cudaGetLastError());
}

void sample_topk(const int32_t* topk_ids, const float* topk_vals, int rows, int top_k,
                 const SamplingParams& params, SamplerRng& rng, int32_t* out, Stream stream) {
    SEPPIA_CHECK(topk_ids != nullptr && topk_vals != nullptr && out != nullptr,
                 "head::sample_topk: null pointer");
    SEPPIA_CHECK(rows >= 1 && top_k >= 1 && top_k <= k_max_pruned_topk,
                 "head::sample_topk: invalid rows or top_k");
    const unsigned long long ctr = rng.counter;
    rng.counter += static_cast<uint64_t>(rows);
    sample_topk_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(
        topk_ids, topk_vals, rows, top_k, params.temperature, params.top_p, params.min_p,
        params.softcap, rng.seed, ctr, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_topk(const int32_t* topk_ids, const float* topk_vals, int m, int top_k,
                        const draft::Proposal& proposal, const SamplingParams& params,
                        SamplerRng& rng, AcceptResult* out, Stream stream) {
    SEPPIA_CHECK(topk_ids != nullptr && topk_vals != nullptr && out != nullptr,
                 "head::verify_accept_topk: null pointer");
    SEPPIA_CHECK(m >= 1 && m <= k_fast_max_rows && top_k >= 1 && top_k <= k_max_pruned_topk,
                 "head::verify_accept_topk: invalid m or top_k");
    const int n_cap =
        proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
    if (n_cap > 0) {
        SEPPIA_CHECK(proposal.tokens_dev != nullptr,
                     "head::verify_accept_topk: proposal.tokens_dev required when m > 1");
    }
    const bool use_sparse = (proposal.sparse_ids_dev != nullptr &&
                             proposal.sparse_probs_dev != nullptr &&
                             proposal.sparse_k_elems > 0);
    const unsigned long long ctr = rng.counter;
    rng.counter += use_sparse ? 2ULL : static_cast<uint64_t>(m);
    verify_accept_topk_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_vals, m, top_k, proposal.tokens_dev, proposal.count_dev, n_cap,
        use_sparse ? proposal.sparse_ids_dev : nullptr,
        use_sparse ? proposal.sparse_probs_dev : nullptr, proposal.sparse_stride_elems,
        proposal.sparse_k_elems, params.temperature, params.top_p, params.min_p, params.softcap,
        rng.seed, ctr, out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_tree_greedy(const int32_t* target_argmax, const TreeSpec* tree_spec,
                               AcceptResult* accept_out, TreeCommit* commit_out,
                               int32_t* emitted_out, Stream stream) {
    SEPPIA_CHECK(target_argmax && tree_spec && accept_out && commit_out && emitted_out,
                 "head::verify_accept_tree_greedy: null pointer");
    verify_accept_tree_greedy_kernel<<<1, 32, 0, stream>>>(target_argmax, tree_spec, accept_out,
                                                           commit_out, emitted_out);
    CUDA_CHECK(cudaGetLastError());
}

void verify_accept_tree_topk(const int32_t* topk_ids, const float* topk_vals, int top_k,
                             const TreeSpec* tree_spec, const SamplingParams& params,
                             uint64_t rng_seed, uint64_t rng_counter, AcceptResult* accept_out,
                             TreeCommit* commit_out, int32_t* emitted_out, Stream stream) {
    SEPPIA_CHECK(topk_ids && topk_vals && tree_spec && accept_out && commit_out && emitted_out,
                 "head::verify_accept_tree_topk: null pointer");
    SEPPIA_CHECK(top_k >= 1 && top_k <= k_max_pruned_topk,
                 "head::verify_accept_tree_topk: invalid top_k");
    verify_accept_tree_topk_kernel<<<1, 32, 0, stream>>>(
        topk_ids, topk_vals, top_k, tree_spec, params.temperature, params.top_p, params.min_p,
        params.softcap, rng_seed, rng_counter, accept_out, commit_out, emitted_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
