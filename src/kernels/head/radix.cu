#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/head/head_device.cuh"

#include <cstdint>

namespace seppia::kernels::head {
namespace {

using namespace detail;

struct SingleSelect {
    uint32_t hist[256];
    unsigned long long mass[256];
    uint32_t prefix;
    int nocut;
};

__device__ __forceinline__ unsigned long long fixed_mass(float p) {
    return static_cast<unsigned long long>(static_cast<double>(p) * k_mass_one);
}

__device__ __forceinline__ uint32_t pass_mask(int shift) {
    return shift == 24 ? 0u : ~((1u << (shift + 8)) - 1u);
}

__device__ __forceinline__ uint32_t min_p_order_key(float zmax, float min_p) {
    if (min_p <= 0.0f) return 0u;
    const float min_z = min_p >= 1.0f ? zmax : fminf(zmax + logf(min_p), zmax);
    return float_order_key(min_z);
}

__device__ __forceinline__ void online_merge(float z, float& m, float& s) {
    if (z > m) {
        s = (m > -CUDART_INF_F ? s * expf(m - z) : 0.0f) + 1.0f;
        m = z;
    } else if (m > -CUDART_INF_F) {
        s += expf(z - m);
    }
}

__device__ __forceinline__ void online_reduce_block(float m, float s, float& out_m, float& out_s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, m, o);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, s, o);
        const float nm = fmaxf(m, om);
        if (nm > -CUDART_INF_F) {
            s = (m > -CUDART_INF_F ? s * expf(m - nm) : 0.0f) +
                (om > -CUDART_INF_F ? os * expf(om - nm) : 0.0f);
        }
        m = nm;
    }
    __shared__ float sm_m[k_fast_warps];
    __shared__ float sm_s[k_fast_warps];
    if ((threadIdx.x & 31) == 0) {
        sm_m[threadIdx.x >> 5] = m;
        sm_s[threadIdx.x >> 5] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = sm_m[0];
        for (int w = 1; w < k_fast_warps; ++w) bm = fmaxf(bm, sm_m[w]);
        float bs = 0.0f;
        if (bm > -CUDART_INF_F) {
            for (int w = 0; w < k_fast_warps; ++w) {
                if (sm_m[w] > -CUDART_INF_F) bs += sm_s[w] * expf(sm_m[w] - bm);
            }
        }
        out_m = bm;
        out_s = bs;
    }
}

__device__ __forceinline__ bool finalize_online_stats(int b, int parts, float m, float s,
                                                      float* part_m, float* part_s, uint32_t* done,
                                                      FastReduce& red, float& zmax, float& sum) {
    float bm = -CUDART_INF_F;
    float bs = 0.0f;
    online_reduce_block(m, s, bm, bs);
    if (threadIdx.x == 0) {
        part_m[b] = bm;
        part_s[b] = bs;
    }
    if (!finish_nparts(done, parts, red)) return false;
    const float mk =
        threadIdx.x < parts ? const_cast<volatile float&>(part_m[threadIdx.x]) : -CUDART_INF_F;
    const float sk = threadIdx.x < parts ? const_cast<volatile float&>(part_s[threadIdx.x]) : 0.0f;
    zmax = fast_max(mk, red);
    sum = fast_sum(mk > -CUDART_INF_F ? sk * expf(mk - zmax) : 0.0f, red);
    return true;
}

template <class T>
__device__ __forceinline__ void radix_run_add(uint32_t bin, T delta, T* h, uint32_t& run_bin,
                                              T& run) {
    if (bin != run_bin) {
        if (run != T{0}) atomicAdd(&h[run_bin], run);
        run_bin = bin;
        run = T{0};
    }
    run += delta;
}

__device__ uint32_t kth_key_single(const float* row, int vocab, float softcap, float inv_softcap,
                                   float inv_t, int k, SingleSelect& s) {
    uint32_t prefix = 0;
    uint32_t mask = 0;
    int remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.hist[b] = 0;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const uint32_t key =
                float_order_key(transform_logit(row[v], softcap, inv_softcap, inv_t));
            if ((key & mask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            for (; b > 0; --b) {
                if (static_cast<int>(s.hist[b]) >= remaining) break;
                remaining -= static_cast<int>(s.hist[b]);
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

__device__ uint32_t top_p_key_single(const float* row, int vocab, float softcap, float inv_softcap,
                                     float inv_t, uint32_t kth, float zmax, float inv_sum,
                                     unsigned long long limit, SingleSelect& s) {
    uint32_t prefix = 0;
    uint32_t mask = 0;
    unsigned long long above = 0;
    if (threadIdx.x == 0) s.nocut = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += k_block) s.mass[b] = 0;
        __syncthreads();
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            const uint32_t key = float_order_key(z);
            if (key >= kth && (key & mask) == prefix) {
                const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
                if (q != 0ULL) atomicAdd(&s.mass[(key >> shift) & 255u], q);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            bool hit = false;
            for (; b >= 0; --b) {
                if (above + s.mass[b] > limit) {
                    hit = true;
                    break;
                }
                above += s.mass[b];
            }
            if (!hit) {
                s.nocut = 1;
                b = 0;
            }
            s.prefix = prefix | (static_cast<uint32_t>(b) << shift);
        }
        __syncthreads();
        if (s.nocut != 0) return kth;
        prefix = s.prefix;
        mask |= 0xFFu << shift;
    }
    return prefix;
}

template <int k_mode>
__global__ void __launch_bounds__(k_block)
dist_single_cta_kernel(const float* __restrict__ logits, int vocab, int64_t stride, float softcap,
                       float inv_softcap, float inv_t, int top_k, float top_p, float min_p,
                       unsigned long long seed, unsigned long long counter,
                       int32_t* __restrict__ out, float* __restrict__ probs) {
    __shared__ Reduce red;
    __shared__ SingleSelect sel;
    const int r = blockIdx.x;
    const float* row = logits + static_cast<int64_t>(r) * stride;

    const uint32_t kth =
        (top_k > 0 && top_k < vocab) ? kth_key_single(row, vocab, softcap, inv_softcap, inv_t, top_k, sel) : 0u;

    float mx = -CUDART_INF_F;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        mx = fmaxf(mx, transform_logit(row[v], softcap, inv_softcap, inv_t));
    }
    const float zmax = block_max(mx, red);
    const uint32_t min_thr = min_p_order_key(zmax, min_p);

    float s = 0.0f;
    for (int v = threadIdx.x; v < vocab; v += k_block) {
        const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
        if (float_order_key(z) >= kth) s += expf(z - zmax);
    }
    const float sum = block_sum(s, red);
    const float inv_sum = 1.0f / sum;

    uint32_t thr = max(kth, min_thr);
    if (top_p < 1.0f) {
        const unsigned long long limit =
            static_cast<unsigned long long>(static_cast<double>(top_p) * k_mass_one);
        const uint32_t p_thr =
            top_p_key_single(row, vocab, softcap, inv_softcap, inv_t, kth, zmax, inv_sum, limit, sel);
        if (sel.nocut == 0) thr = max(p_thr, min_thr);
    }

    if constexpr (k_mode == 0) {
        float bv = -CUDART_INF_F;
        int bi = INT_MAX;
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            if (float_order_key(z) >= thr) {
                const float score =
                    __fadd_rn(z, gumbel(seed, counter, static_cast<uint32_t>(r), static_cast<uint32_t>(v)));
                update_best(score, v, bv, bi);
            }
        }
        const int best = block_argmax(bv, bi, red);
        if (threadIdx.x == 0) out[r] = best == INT_MAX ? 0 : best;
    } else {
        float* pr = probs + static_cast<int64_t>(r) * vocab;
        float kept = 1.0f;
        if (thr > kth) {
            float k = 0.0f;
            for (int v = threadIdx.x; v < vocab; v += k_block) {
                const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
                if (float_order_key(z) >= thr) k += expf(z - zmax) / sum;
            }
            kept = block_sum(k, red);
        }
        for (int v = threadIdx.x; v < vocab; v += k_block) {
            const float z = transform_logit(row[v], softcap, inv_softcap, inv_t);
            pr[v] = float_order_key(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.0f;
        }
    }
}

template <class Fn>
__device__ __forceinline__ void for_each_part_write(const float* __restrict__ row,
                                                    float* __restrict__ pr, int vocab, int parts,
                                                    int b, Fn&& fn) {
    if (((reinterpret_cast<std::uintptr_t>(row) | reinterpret_cast<std::uintptr_t>(pr)) & 15u) == 0) {
        const auto* row4 = reinterpret_cast<const float4*>(row);
        auto* pr4 = reinterpret_cast<float4*>(pr);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = b * chunk4;
        const int q1 = min(v4, (b + 1) * chunk4);
        for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
            const float4 f = row4[q];
            pr4[q] = make_float4(fn(f.x), fn(f.y), fn(f.z), fn(f.w));
        }
        if (b == parts - 1) {
            const int tv = (v4 << 2) + threadIdx.x;
            if (tv < vocab) pr[tv] = fn(row[tv]);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v1 = min(vocab, (b + 1) * chunk);
        for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) pr[v] = fn(row[v]);
    }
}

__global__ void __launch_bounds__(k_fast)
softmax_stats_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, bool use_div_temp,
                     float temperature, SoftmaxPartialsView part, uint32_t* __restrict__ done,
                     float* __restrict__ qstats_out) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    float m = -CUDART_INF_F;
    float s = 0.0f;
    for_each_part(row, vocab, parts, b, [&](float x) {
        const float z = use_div_temp ? __fdiv_rn(x, temperature)
                                     : transform_logit(x, softcap, inv_softcap, inv_t);
        online_merge(z, m, s);
    });
    float zmax = 0.0f;
    float sum = 0.0f;
    float* pm = part.m + static_cast<std::size_t>(r) * k_fast_parts;
    float* ps = part.s + static_cast<std::size_t>(r) * k_fast_parts;
    if (!finalize_online_stats(b, parts, m, s, pm, ps, &done[r], red, zmax, sum)) return;
    if (threadIdx.x == 0) {
        part.zmax[r] = zmax;
        part.sum[r] = sum;
        if (qstats_out != nullptr) {
            qstats_out[2 * r] = zmax;
            qstats_out[2 * r + 1] = sum;
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
softmax_write_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                     float softcap, float inv_softcap, float inv_t, SoftmaxPartialsView part,
                     float* __restrict__ probs) {
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    float* pr = probs + static_cast<int64_t>(r) * vocab;
    const float zmax = part.zmax[r];
    const float sum = part.sum[r];
    for_each_part_write(row, pr, vocab, parts, b, [&](float x) {
        return expf(transform_logit(x, softcap, inv_softcap, inv_t) - zmax) / sum;
    });
}

__global__ void __launch_bounds__(256)
trunc_init_kernel(int top_k, TruncStateView st) {
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    st.hist[static_cast<std::size_t>(r) * 256 + i] = 0u;
    st.mass[static_cast<std::size_t>(r) * 256 + i] = 0ULL;
    if (i == 0) {
        st.prefix[r] = 0u;
        st.remaining[r] = top_k;
        st.above[r] = 0ULL;
        st.kth[r] = 0u;
        st.min_thr[r] = 0u;
        st.thr[r] = 0u;
        st.nocut[r] = 0;
        st.kept[r] = 1.0f;
    }
}

__global__ void __launch_bounds__(k_fast)
kth_pass_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts, float softcap,
                float inv_softcap, float inv_t, int shift, TruncStateView st,
                uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    __shared__ uint32_t h[256];
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    h[threadIdx.x] = 0u;
    __syncthreads();

    const uint32_t prefix = st.prefix[r];
    const uint32_t mask = pass_mask(shift);
    uint32_t run_bin = 256u;
    uint32_t run = 0u;
    for_each_part(row, vocab, parts, b, [&](float x) {
        const uint32_t key = float_order_key(transform_logit(x, softcap, inv_softcap, inv_t));
        if ((key & mask) == prefix) radix_run_add((key >> shift) & 255u, 1u, h, run_bin, run);
    });
    if (run != 0u) atomicAdd(&h[run_bin], run);
    __syncthreads();
    uint32_t* hist_r = st.hist + static_cast<std::size_t>(r) * 256;
    if (h[threadIdx.x] != 0u) atomicAdd(&hist_r[threadIdx.x], h[threadIdx.x]);
    if (!finish_nparts(&done[r], parts, red)) return;

    h[threadIdx.x] = const_cast<volatile uint32_t&>(hist_r[threadIdx.x]);
    hist_r[threadIdx.x] = 0u;
    __syncthreads();
    if (threadIdx.x == 0) {
        int rem = st.remaining[r];
        int d = 255;
        for (; d > 0; --d) {
            const int c = static_cast<int>(h[d]);
            if (c >= rem) break;
            rem -= c;
        }
        const uint32_t p = prefix | (static_cast<uint32_t>(d) << shift);
        st.remaining[r] = rem;
        st.prefix[r] = p;
        if (shift == 0) {
            st.kth[r] = p;
            st.thr[r] = p;
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_stats_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                   float softcap, float inv_softcap, float inv_t, float min_p, TruncStateView st,
                   uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const uint32_t kth = st.kth[r];

    float m = -CUDART_INF_F;
    float s = 0.0f;
    for_each_part(row, vocab, parts, b, [&](float x) {
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        if (float_order_key(z) >= kth) {
            online_merge(z, m, s);
        } else if (z > m) {
            if (m > -CUDART_INF_F) s *= expf(m - z);
            m = z;
        }
    });

    float zmax = 0.0f;
    float sum = 0.0f;
    float* stm = st.m + static_cast<std::size_t>(r) * k_fast_parts;
    float* sts = st.s + static_cast<std::size_t>(r) * k_fast_parts;
    if (!finalize_online_stats(b, parts, m, s, stm, sts, &done[r], red, zmax, sum)) return;
    if (threadIdx.x == 0) {
        const uint32_t min_key = min_p_order_key(zmax, min_p);
        st.zmax[r] = zmax;
        st.sum[r] = sum;
        st.min_thr[r] = min_key;
        st.thr[r] = max(st.kth[r], min_key);
        st.prefix[r] = 0u;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
mass_pass_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts, float softcap,
                 float inv_softcap, float inv_t, int shift, unsigned long long limit,
                 TruncStateView st, uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    __shared__ unsigned long long h[256];
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    if (st.nocut[r] != 0) return;
    const float* row = in + static_cast<int64_t>(r) * stride;
    h[threadIdx.x] = 0ULL;
    __syncthreads();

    const uint32_t prefix = st.prefix[r];
    const uint32_t mask = pass_mask(shift);
    const uint32_t kth = st.kth[r];
    const float zmax = st.zmax[r];
    const float inv_sum = 1.0f / st.sum[r];
    uint32_t run_bin = 256u;
    unsigned long long run = 0ULL;

    for_each_part(row, vocab, parts, b, [&](float x) {
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        const uint32_t key = float_order_key(z);
        if (key < kth || (key & mask) != prefix) return;
        const unsigned long long q = fixed_mass(expf(z - zmax) * inv_sum);
        if (q != 0ULL) radix_run_add((key >> shift) & 255u, q, h, run_bin, run);
    });
    if (run != 0ULL) atomicAdd(&h[run_bin], run);
    __syncthreads();
    unsigned long long* mass_r = st.mass + static_cast<std::size_t>(r) * 256;
    if (h[threadIdx.x] != 0ULL) atomicAdd(&mass_r[threadIdx.x], h[threadIdx.x]);
    if (!finish_nparts(&done[r], parts, red)) return;

    h[threadIdx.x] = const_cast<volatile unsigned long long&>(mass_r[threadIdx.x]);
    mass_r[threadIdx.x] = 0ULL;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long above = st.above[r];
        int d = 255;
        bool hit = false;
        for (; d >= 0; --d) {
            if (above + h[d] > limit) {
                hit = true;
                break;
            }
            above += h[d];
        }
        st.above[r] = above;
        const uint32_t min_key = st.min_thr[r];
        if (!hit) {
            st.nocut[r] = 1;
            st.thr[r] = max(kth, min_key);
        } else {
            const uint32_t p = prefix | (static_cast<uint32_t>(d) << shift);
            st.prefix[r] = p;
            if (shift == 0) st.thr[r] = max(p, min_key);
        }
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_kept_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts, float softcap,
                  float inv_softcap, float inv_t, TruncStateView st, uint32_t* __restrict__ done) {
    __shared__ FastReduce red;
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const uint32_t thr = st.thr[r];
    if (thr <= st.kth[r]) return;
    const float* row = in + static_cast<int64_t>(r) * stride;
    const float zmax = st.zmax[r];
    const float sum = st.sum[r];
    float k = 0.0f;
    for_each_part(row, vocab, parts, b, [&](float x) {
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        if (float_order_key(z) >= thr) k += expf(z - zmax) / sum;
    });
    k = warp_reduce_sum(k);
    if ((threadIdx.x & 31) == 0) red.f[threadIdx.x >> 5] = k;
    __syncthreads();
    float* sts = st.s + static_cast<std::size_t>(r) * k_fast_parts;
    if (threadIdx.x == 0) {
        float x = 0.0f;
        for (int w = 0; w < k_fast_warps; ++w) x += red.f[w];
        sts[b] = x;
    }
    if (!finish_nparts(&done[r], parts, red)) return;
    const float sk = threadIdx.x < parts ? const_cast<volatile float&>(sts[threadIdx.x]) : 0.0f;
    const float kept = fast_sum(sk, red);
    if (threadIdx.x == 0) {
        st.kept[r] = kept;
        done[r] = 0u;
    }
}

__global__ void __launch_bounds__(k_fast)
trunc_write_kernel(const float* __restrict__ in, int vocab, int64_t stride, int parts,
                   float softcap, float inv_softcap, float inv_t, TruncStateView st,
                   float* __restrict__ probs) {
    const int r = blockIdx.y;
    const int b = blockIdx.x;
    const float* row = in + static_cast<int64_t>(r) * stride;
    float* pr = probs + static_cast<int64_t>(r) * vocab;
    const uint32_t thr = st.thr[r];
    const float zmax = st.zmax[r];
    const float sum = st.sum[r];
    const float kept = st.kept[r];
    for_each_part_write(row, pr, vocab, parts, b, [&](float x) {
        const float z = transform_logit(x, softcap, inv_softcap, inv_t);
        return float_order_key(z) >= thr ? (expf(z - zmax) / sum) / kept : 0.0f;
    });
}

bool top_k_active(const SamplingParams& p, int vocab) noexcept {
    return p.top_k > 0 && p.top_k < vocab;
}

bool min_p_active(const SamplingParams& p) noexcept {
    return p.min_p > 0.0f;
}

bool plain_sampling(const SamplingParams& p, int vocab) noexcept {
    return !top_k_active(p, vocab) && p.top_p >= 1.0f && !min_p_active(p);
}

void launch_truncation(const float* in, int rows, int vocab, int64_t stride, float softcap,
                       float inv_t, const SamplingParams& p, bool need_stats,
                       const WorkspaceView& wv, Stream stream) {
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;
    const int parts = fast_parts_for(rows);
    const dim3 grid(static_cast<unsigned>(parts), static_cast<unsigned>(rows));
    trunc_init_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        top_k_active(p, vocab) ? p.top_k : 0, wv.trunc);
    CUDA_CHECK(cudaGetLastError());
    if (top_k_active(p, vocab)) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            kth_pass_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, parts, softcap,
                                                         inv_softcap, inv_t, shift, wv.trunc,
                                                         wv.trunc_done);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (need_stats || p.top_p < 1.0f || min_p_active(p)) {
        trunc_stats_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, parts, softcap,
                                                        inv_softcap, inv_t, p.min_p, wv.trunc,
                                                        wv.trunc_done);
        CUDA_CHECK(cudaGetLastError());
    }
    if (p.top_p < 1.0f) {
        const unsigned long long limit =
            static_cast<unsigned long long>(static_cast<double>(p.top_p) * k_mass_one);
        for (int shift = 24; shift >= 0; shift -= 8) {
            mass_pass_kernel<<<grid, k_fast, 0, stream>>>(in, vocab, stride, parts, softcap,
                                                          inv_softcap, inv_t, shift, limit,
                                                          wv.trunc, wv.trunc_done);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

}  // namespace

namespace detail {

void launch_qstats(const float* draft_logits, int rows, int vocab, int64_t stride,
                   float temperature, const WorkspaceView& ws, float* qstats_out, Stream stream) {
    const int parts = fast_parts_for(rows);
    softmax_stats_kernel<<<dim3(static_cast<unsigned>(parts), static_cast<unsigned>(rows)), k_fast,
                           0, stream>>>(draft_logits, vocab, stride, parts, 0.0f, 0.0f,
                                        1.0f / temperature, true, temperature, ws.softmax,
                                        ws.softmax_done, qstats_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

void sampling_probs(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
                    const SamplingParams& params, float* probs, const Workspace& ws,
                    Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::sampling_probs: invalid dimensions");
    SEPPIA_CHECK(params.temperature > 0.0f, "head::sampling_probs: temperature must be > 0");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && probs != nullptr, "head::sampling_probs: null pointer");

    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;

    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace_view(ws, rows);
        const int parts = fast_parts_for(rows);
        const dim3 grid(static_cast<unsigned>(parts), static_cast<unsigned>(rows));
        if (plain_sampling(params, vocab)) {
            softmax_stats_kernel<<<grid, k_fast, 0, stream>>>(
                logits, vocab, logits_stride_elems, parts, softcap, inv_softcap, inv_t, false,
                params.temperature, wv.softmax, wv.softmax_done, nullptr);
            CUDA_CHECK(cudaGetLastError());
            softmax_write_kernel<<<grid, k_fast, 0, stream>>>(
                logits, vocab, logits_stride_elems, parts, softcap, inv_softcap, inv_t, wv.softmax,
                probs);
        } else {
            launch_truncation(logits, rows, vocab, logits_stride_elems, softcap, inv_t, params, true,
                              wv, stream);
            if (params.top_p < 1.0f || min_p_active(params)) {
                trunc_kept_kernel<<<grid, k_fast, 0, stream>>>(
                    logits, vocab, logits_stride_elems, parts, softcap, inv_softcap, inv_t,
                    wv.trunc, wv.trunc_done);
                CUDA_CHECK(cudaGetLastError());
            }
            trunc_write_kernel<<<grid, k_fast, 0, stream>>>(
                logits, vocab, logits_stride_elems, parts, softcap, inv_softcap, inv_t, wv.trunc,
                probs);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    dist_single_cta_kernel<1><<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
        logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, params.top_k, params.top_p,
        params.min_p, 0ULL, 0ULL, nullptr, probs);
    CUDA_CHECK(cudaGetLastError());
}

void sample(const float* logits, int rows, int vocab, int64_t logits_stride_elems,
            const SamplingParams& params, SamplerRng& rng, int32_t* out, const Workspace& ws,
            Stream stream) {
    SEPPIA_CHECK(rows >= 0 && vocab > 0 && logits_stride_elems >= vocab,
                 "head::sample: invalid dimensions");
    if (rows == 0) return;
    SEPPIA_CHECK(logits != nullptr && out != nullptr, "head::sample: null pointer");
    if (params.temperature <= 0.0f || params.top_k == 1) {
        argmax(logits, rows, vocab, logits_stride_elems, out, ws, stream);
        return;
    }

    const float inv_t = 1.0f / params.temperature;
    const float softcap = params.softcap;
    const float inv_softcap = softcap > 0.0f ? (1.0f / softcap) : 0.0f;

    if (rows <= k_fast_max_rows) {
        const WorkspaceView wv = bind_workspace_view(ws, rows);
        const uint32_t* thr = nullptr;
        if (!plain_sampling(params, vocab)) {
            launch_truncation(logits, rows, vocab, logits_stride_elems, softcap, inv_t, params,
                              false, wv, stream);
            thr = wv.trunc.thr;
        }
        launch_select_gumbel_logit(logits, rows, vocab, logits_stride_elems, softcap, inv_t,
                                   rng.seed, rng.counter++, thr, wv, out, stream);
        return;
    }
    dist_single_cta_kernel<0><<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
        logits, vocab, logits_stride_elems, softcap, inv_softcap, inv_t, params.top_k, params.top_p,
        params.min_p, rng.seed, rng.counter++, out, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::head
