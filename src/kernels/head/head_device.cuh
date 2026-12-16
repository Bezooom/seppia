#pragma once

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/head/head.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::detail {

inline constexpr int k_block = 1024;
inline constexpr int k_warps = k_block / 32;
inline constexpr int k_fast = 256;
inline constexpr int k_fast_warps = k_fast / 32;
inline constexpr double k_mass_one = 1099511627776.0;

struct WorkspaceView {
    SelectPartialsView select{};
    SoftmaxPartialsView softmax{};
    TruncStateView trunc{};
    VerifyInternalView verify{};
    uint32_t* select_done = nullptr;
    uint32_t* softmax_done = nullptr;
    uint32_t* trunc_done = nullptr;
};

inline WorkspaceView bind_workspace_view(const Workspace& ws, int rows) {
    const WorkspaceBytes need = workspace_bytes(rows);
    SEPPIA_CHECK(ws.scratch != nullptr && ws.scratch_bytes >= need.scratch_bytes,
                 "head: insufficient workspace scratch");
    SEPPIA_CHECK(ws.counters != nullptr && ws.counter_bytes >= need.counter_bytes,
                 "head: insufficient workspace counters");
    const BoundWorkspace bw = bind_workspace(ws, rows);
    WorkspaceView v{};
    v.select = bw.sel;
    v.softmax = bw.sm;
    v.trunc = bw.tr;
    v.verify = bw.vi;
    v.select_done = ws.counters;
    v.softmax_done = ws.counters + rows;
    v.trunc_done = ws.counters + 2 * rows;
    return v;
}

__host__ __device__ __forceinline__ int fast_parts_for(int rows) {
    return rows <= 1 ? 128 : (rows <= 2 ? 64 : 32);
}

__host__ __device__ __forceinline__ unsigned long long splitmix64_u64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long random64(unsigned long long seed,
                                                       unsigned long long counter, uint32_t row,
                                                       uint32_t index) {
    const unsigned long long k = splitmix64_u64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    return splitmix64_u64(k ^ ((static_cast<unsigned long long>(row) << 32) | index));
}

__device__ __forceinline__ uint32_t random_bits(unsigned long long seed,
                                                unsigned long long counter, uint32_t row,
                                                uint32_t index) {
    return static_cast<uint32_t>(random64(seed, counter, row, index) >> 40);
}

// 64-bit floating-point uniform preserves 24 significant bits down to 2^-64 for exact far-tail Gumbel draws.
__device__ __forceinline__ float gumbel(unsigned long long seed, unsigned long long counter,
                                        uint32_t row, uint32_t index) {
    const unsigned long long k = random64(seed, counter, row, index);
    const int z = min(__clzll(static_cast<long long>(k)), 40);
    const float m = static_cast<float>(static_cast<uint32_t>(k >> (40 - z))) +
                    (z == 40 ? 0.5f : 0.0f);
    const float v = m * __int_as_float((127 - 24 - z) << 23);
    const float e = v < 0.5f ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

__device__ __forceinline__ float transform_logit(float x, float softcap, float inv_softcap,
                                                 float inv_t) {
    if (x == -CUDART_INF_F) return -CUDART_INF_F;
    if (softcap > 0.0f) x = __fmul_rn(tanhf(__fmul_rn(x, inv_softcap)), softcap);
    return __fmul_rn(x, inv_t);
}

__device__ __forceinline__ bool better(float value, int index, float best_value, int best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__device__ __forceinline__ void update_best(float value, int index, float& best_value,
                                            int& best_index) {
    if (better(value, index, best_value, best_index)) {
        best_value = value;
        best_index = index;
    }
}

template <class Fn>
__device__ __forceinline__ void for_each_part(const float* __restrict__ row, int vocab, int parts,
                                              int b, Fn&& fn) {
    auto emit = [&](float x, int idx) {
        if constexpr (std::is_invocable_v<Fn, float, int>) fn(x, idx);
        else fn(x);
    };
    if ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0) {
        const auto* row4 = reinterpret_cast<const float4*>(row);
        const int v4 = vocab >> 2;
        const int chunk4 = (v4 + parts - 1) / parts;
        const int q0 = b * chunk4;
        const int q1 = min(v4, (b + 1) * chunk4);
        for (int q = q0 + threadIdx.x; q < q1; q += k_fast) {
            const float4 f = row4[q];
            const int base = q << 2;
            emit(f.x, base + 0);
            emit(f.y, base + 1);
            emit(f.z, base + 2);
            emit(f.w, base + 3);
        }
        if (b == parts - 1) {
            const int tv = (v4 << 2) + threadIdx.x;
            if (tv < vocab) emit(row[tv], tv);
        }
    } else {
        const int chunk = (vocab + parts - 1) / parts;
        const int v1 = min(vocab, (b + 1) * chunk);
        for (int v = b * chunk + threadIdx.x; v < v1; v += k_fast) emit(row[v], v);
    }
}

struct Reduce {
    float f[k_warps];
    int i[k_warps];
    float bf;
    int bi;
};

struct FastReduce {
    float f[k_fast_warps];
    int i[k_fast_warps];
    bool last;
};

__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, i, o);
        update_best(ov, oi, v, i);
    }
}

__device__ __forceinline__ float block_sum(float v, Reduce& r) {
    v = warp_reduce_sum(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < k_warps; ++w) s += r.f[w];
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ float block_max(float v, Reduce& r) {
    v = warp_reduce_max(v);
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = r.f[0];
        for (int w = 1; w < k_warps; ++w) s = fmaxf(s, r.f[w]);
        r.bf = s;
    }
    __syncthreads();
    return r.bf;
}

__device__ __forceinline__ int block_argmax(float v, int i, Reduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = r.f[0];
        int bi = r.i[0];
        for (int w = 1; w < k_warps; ++w) update_best(r.f[w], r.i[w], bv, bi);
        r.bi = bi;
    }
    __syncthreads();
    return r.bi;
}

__device__ __forceinline__ void fast_argmax(float& v, int& i, FastReduce& r) {
    warp_argmax(v, i);
    if ((threadIdx.x & 31) == 0) {
        r.f[threadIdx.x >> 5] = v;
        r.i[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < k_fast_warps; ++w) update_best(r.f[w], r.i[w], v, i);
    }
}

__device__ __forceinline__ bool finish_nparts(uint32_t* done, int parts, FastReduce& r) {
    if (threadIdx.x == 0) {
        __threadfence();
        r.last = atomicAdd(done, 1u) == static_cast<uint32_t>(parts - 1);
    }
    __syncthreads();
    if (!r.last) return false;
    __threadfence();
    return true;
}

__device__ __forceinline__ float fast_max(float v, FastReduce& r) {
    v = warp_reduce_max(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = r.f[0];
    for (int w = 1; w < k_fast_warps; ++w) v = fmaxf(v, r.f[w]);
    return v;
}

__device__ __forceinline__ float fast_sum(float v, FastReduce& r) {
    v = warp_reduce_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) r.f[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
    for (int w = 0; w < k_fast_warps; ++w) v += r.f[w];
    return v;
}

__device__ __forceinline__ void warp_sort_desc_32(float& val, int32_t& id, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, stride);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
            const bool upper = (lane & stride) != 0;
            const bool o_better = (ov > val) || (ov == val && oid < id);
            const bool want_other = (upper == dir) ? !o_better : o_better;
            if (want_other && (ov != val || oid != id)) {
                val = ov;
                id = oid;
            }
        }
    }
}

__device__ __forceinline__ float warp_inclusive_sum(float v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float other = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += other;
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sample_sparse_topk(
    float val, int32_t cid, int k_elems, float temperature, int top_k_req, float top_p, float u,
    int lane, int32_t* __restrict__ sparse_ids_out, float* __restrict__ sparse_probs_out,
    float* __restrict__ top_prob_out = nullptr) {
    if (!(val == val)) val = -CUDART_INF_F;
    warp_sort_desc_32(val, cid, lane);

    const int k_keep = (top_k_req > 0 && top_k_req < k_elems) ? top_k_req : k_elems;
    const float max_val = __shfl_sync(0xFFFFFFFFu, val, 0);
    const float inv_t = 1.0f / fmaxf(temperature, 1e-6f);
    const float w =
        (lane < k_keep && cid != INT_MAX && max_val > -CUDART_INF_F && val > -CUDART_INF_F)
            ? expf(__fmul_rn(__fsub_rn(val, max_val), inv_t))
            : 0.0f;
    const float z = warp_reduce_sum(w);
    float p = (z > 0.0f && z == z) ? __fdiv_rn(w, z) : (lane == 0 ? 1.0f : 0.0f);

    if (top_p > 0.0f && top_p < 1.0f) {
        const float cdf = warp_inclusive_sum(p, lane);
        const float prev_cdf = cdf - p;
        const bool keep = (lane == 0) || (lane < k_keep && prev_cdf < top_p);
        if (!keep) p = 0.0f;
        const float z2 = warp_reduce_sum(p);
        p = (z2 > 0.0f && z2 == z2) ? __fdiv_rn(p, z2) : (lane == 0 ? 1.0f : 0.0f);
    }

    if (lane < k_elems) {
        sparse_ids_out[lane] = (p > 0.0f && cid != INT_MAX) ? cid : -1;
        sparse_probs_out[lane] = (cid != INT_MAX) ? p : 0.0f;
    }
    if (top_prob_out != nullptr && lane == 0) *top_prob_out = p;

    const float scdf = warp_inclusive_sum(p, lane);
    const uint32_t gt_mask =
        __ballot_sync(0xFFFFFFFFu, (lane < k_keep) && (p > 0.0f) && (scdf > u));
    const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, (lane < k_keep) && (p > 0.0f));
    const int chosen_lane = (gt_mask != 0u) ? (__ffs(gt_mask) - 1)
                                            : ((nz_mask != 0u) ? (31 - __clz(nz_mask)) : 0);
    const int32_t chosen_tok = __shfl_sync(0xFFFFFFFFu, cid, chosen_lane);
    return (chosen_tok != INT_MAX) ? chosen_tok : 0;
}

void launch_select_gumbel_logit(const float* logits, int rows, int vocab, int64_t stride,
                                float softcap, float inv_t, unsigned long long seed,
                                unsigned long long counter, const uint32_t* thr,
                                const WorkspaceView& ws, int32_t* out, Stream stream);

void launch_qstats(const float* draft_logits, int rows, int vocab, int64_t stride,
                   float temperature, const WorkspaceView& ws, float* qstats_out, Stream stream);

}  // namespace seppia::kernels::head::detail
