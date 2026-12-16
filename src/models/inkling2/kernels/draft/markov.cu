#include "models/inkling2/kernels/draft/draft.h"

#include "core/check.h"
#include "models/inkling2/kernels/draft/device.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::draft {
namespace {

constexpr int k_topk_threads = 256;
constexpr int k_gather_threads = k_candidates;
constexpr int k_pre_cols = k_rnn_in - 2 * k_rank;
constexpr int k_pre_chunks = k_pre_cols / 8;
constexpr int k_pre_per_lane = k_pre_chunks / 32;
constexpr int k_pre_threads = 128;

static_assert(k_candidates == 1024 && k_topk_slices == 32);
static_assert(k_pre_chunks % 32 == 0);

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float unpack_argmax_score(uint64_t packed) {
    const uint32_t k = static_cast<uint32_t>(packed >> 32);
    return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

struct TopkItem {
    float val;
    int32_t idx;
};

struct TopkRowWs {
    uint32_t total_hi[256];
    uint32_t total_lo[256];
    int32_t count_gt[k_topk_slices];
    int32_t count_tie[k_topk_slices];
    TopkItem above[k_topk_slices][k_candidates];
    TopkItem ties[k_topk_slices][k_candidates];
};

static_assert(sizeof(TopkRowWs) == k_topk_row_ws_bytes);

__device__ __forceinline__ uint32_t key16(float v) {
    return float_order_key(v) >> 16;
}

__device__ __forceinline__ int resolve_cols(int cols, const int32_t* active_cols_dev) {
    if (active_cols_dev == nullptr) return cols;
    const int n = *active_cols_dev;
    return n >= k_candidates && n < cols ? n : cols;
}

__device__ __forceinline__ void slice_range(int cols, int s, int& begin, int& end) {
    const int per = (cols + k_topk_slices - 1) / k_topk_slices;
    begin = min(cols, s * per);
    end = min(cols, begin + per);
}

__device__ __forceinline__ int count_above(int c, int* warp_tot) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int k_num_warps = k_topk_threads / 32;
    int v = c;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int u = __shfl_down_sync(0xFFFFFFFFu, v, offset);
        if (lane + offset < 32) v += u;
    }
    if (lane == 0) warp_tot[warp] = v;
    __syncthreads();
    int above = v - c;
    for (int w = warp + 1; w < k_num_warps; ++w) above += warp_tot[w];
    __syncthreads();
    return above;
}

__device__ __forceinline__ void select_bin(const uint32_t* hist, int k, int above0, int* sh_bin,
                                           int* sh_above, int* warp_tot) {
    const int c = static_cast<int>(hist[threadIdx.x]);
    const int above = above0 + count_above(c, warp_tot);
    if (above < k && above + c >= k) {
        *sh_bin = threadIdx.x;
        *sh_above = above;
    }
    __syncthreads();
}

__device__ __forceinline__ void select_threshold(const TopkRowWs& w, uint32_t& thresh, int& n_gt,
                                                 int* sh_bin, int* sh_above, int* warp_tot) {
    select_bin(w.total_hi, k_candidates, 0, sh_bin, sh_above, warp_tot);
    const uint32_t b1 = static_cast<uint32_t>(*sh_bin);
    const int above1 = *sh_above;
    __syncthreads();
    select_bin(w.total_lo, k_candidates, above1, sh_bin, sh_above, warp_tot);
    thresh = (b1 << 8) | static_cast<uint32_t>(*sh_bin);
    n_gt = *sh_above;
}

template <class PushFn>
__device__ __forceinline__ void scan_slice_f32(const float* x, int begin, int end, PushFn&& push) {
    const int vec_begin = (begin + 3) & ~3;
    const int vec_end = end & ~3;
    for (int i = begin + threadIdx.x; i < min(vec_begin, end); i += k_topk_threads) push(x[i]);
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i4 = (vec_begin >> 2) + threadIdx.x; i4 < (vec_end >> 2); i4 += k_topk_threads) {
        const float4 v = x4[i4];
        push(v.x);
        push(v.y);
        push(v.z);
        push(v.w);
    }
    for (int i = max(vec_end, begin) + threadIdx.x; i < end; i += k_topk_threads) push(x[i]);
}

__device__ __forceinline__ void add_warp_counts(const uint32_t* warp_cnt, int warp, int& rg,
                                                int& rt, int& n_above, int& n_tie) {
#pragma unroll
    for (int u = 0; u < k_topk_threads / 32; ++u) {
        const uint32_t c = warp_cnt[u];
        const int g = static_cast<int>(c & 0xFFFFu);
        const int t = static_cast<int>(c >> 16);
        if (u < warp) {
            rg += g;
            rt += t;
        }
        n_above += g;
        n_tie += t;
    }
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_hist_hi_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ uint32_t hist[256];
    pdl_trigger();
    hist[threadIdx.x] = 0;
    pdl_wait();
    __syncthreads();
    const int row = blockIdx.y;
    int begin = 0, end = 0;
    slice_range(resolve_cols(cols, active_cols_dev), blockIdx.x, begin, end);
    scan_slice_f32(base + std::size_t(row) * cols, begin, end,
                   [&](float v) { atomicAdd(&hist[key16(v) >> 8], 1u); });
    __syncthreads();
    if (hist[threadIdx.x] != 0) atomicAdd(&ws[row].total_hi[threadIdx.x], hist[threadIdx.x]);
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_hist_lo_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ uint32_t hist[256];
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int warp_tot[k_topk_threads / 32];
    pdl_trigger();
    hist[threadIdx.x] = 0;
    pdl_wait();
    const int row = blockIdx.y;
    TopkRowWs& w = ws[row];
    select_bin(w.total_hi, k_candidates, 0, &sh_bin, &sh_above, warp_tot);
    const uint32_t b1 = static_cast<uint32_t>(sh_bin);
    int begin = 0, end = 0;
    slice_range(resolve_cols(cols, active_cols_dev), blockIdx.x, begin, end);
    scan_slice_f32(base + std::size_t(row) * cols, begin, end, [&](float v) {
        const uint32_t k = key16(v);
        if ((k >> 8) == b1) atomicAdd(&hist[k & 255], 1u);
    });
    __syncthreads();
    if (hist[threadIdx.x] != 0) atomicAdd(&w.total_lo[threadIdx.x], hist[threadIdx.x]);
}

__global__ void __launch_bounds__(k_topk_threads)
    topk_collect_kernel(const float* base, int cols, const int32_t* active_cols_dev,
                        TopkRowWs* ws) {
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int warp_tot[k_topk_threads / 32];
    __shared__ uint32_t warp_cnt[k_topk_threads / 32];
    pdl_trigger();
    pdl_wait();
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    TopkRowWs& w = ws[row];
    uint32_t thresh = 0;
    int n_gt = 0;
    select_threshold(w, thresh, n_gt, &sh_bin, &sh_above, warp_tot);
    const float* x = base + std::size_t(row) * cols;
    const int active = resolve_cols(cols, active_cols_dev);
    int begin = 0;
    int end = 0;
    slice_range(active, s, begin, end);
    int n_above = 0;
    int n_tie = 0;
    const int vec_begin = (begin + 3) & ~3;
    const int vec_end = end & ~3;
    auto push_scalar = [&](int i, bool active_i) {
        float v = 0.0f;
        uint32_t k = 0;
        if (active_i) {
            v = x[i];
            k = key16(v);
        }
        const bool gt = active_i && k > thresh;
        const bool tie = active_i && k == thresh;
        const uint32_t bg = __ballot_sync(0xFFFFFFFFu, gt);
        const uint32_t bt = __ballot_sync(0xFFFFFFFFu, tie);
        if (lane == 0) {
            warp_cnt[warp] = static_cast<uint32_t>(__popc(bg)) |
                             (static_cast<uint32_t>(__popc(bt)) << 16);
        }
        __syncthreads();
        int rg = n_above + __popc(bg & ((1u << lane) - 1u));
        int rt = n_tie + __popc(bt & ((1u << lane) - 1u));
        add_warp_counts(warp_cnt, warp, rg, rt, n_above, n_tie);
        if (gt) w.above[s][rg] = TopkItem{v, i};
        if (tie && rt < k_candidates) w.ties[s][rt] = TopkItem{v, i};
        __syncthreads();
    };
    if (begin < vec_begin) {
        const int i = begin + threadIdx.x;
        push_scalar(i, i < min(vec_begin, end));
    }
    const auto* x4 = reinterpret_cast<const float4*>(x);
    for (int i4_0 = vec_begin >> 2; i4_0 < (vec_end >> 2); i4_0 += k_topk_threads) {
        const int i4 = i4_0 + threadIdx.x;
        const bool live = i4 < (vec_end >> 2);
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t gt_bits = 0;
        uint32_t tie_bits = 0;
        if (live) {
            const float4 v4 = x4[i4];
            vals[0] = v4.x;
            vals[1] = v4.y;
            vals[2] = v4.z;
            vals[3] = v4.w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t k = key16(vals[e]);
                if (k > thresh) gt_bits |= (1u << e);
                else if (k == thresh) tie_bits |= (1u << e);
            }
        }
        int cg = __popc(gt_bits);
        int ct = __popc(tie_bits);
        int rg_w = cg;
        int rt_w = ct;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ug = __shfl_up_sync(0xFFFFFFFFu, rg_w, off);
            const int ut = __shfl_up_sync(0xFFFFFFFFu, rt_w, off);
            if (lane >= off) {
                rg_w += ug;
                rt_w += ut;
            }
        }
        if (lane == 31) {
            warp_cnt[warp] = static_cast<uint32_t>(rg_w) | (static_cast<uint32_t>(rt_w) << 16);
        }
        __syncthreads();
        int rg = n_above + (rg_w - cg);
        int rt = n_tie + (rt_w - ct);
        add_warp_counts(warp_cnt, warp, rg, rt, n_above, n_tie);
        if (gt_bits != 0u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if ((gt_bits >> e) & 1u) w.above[s][rg++] = TopkItem{vals[e], (i4 << 2) + e};
            }
        }
        if (tie_bits != 0u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if (((tie_bits >> e) & 1u) && rt < k_candidates) {
                    w.ties[s][rt++] = TopkItem{vals[e], (i4 << 2) + e};
                }
            }
        }
        __syncthreads();
    }
    if (vec_end < end) {
        const int i = max(vec_end, begin) + threadIdx.x;
        push_scalar(i, i < end);
    }
    if (threadIdx.x == 0) {
        w.count_gt[s] = n_above;
        w.count_tie[s] = min(n_tie, k_candidates);
    }
}

__global__ void __launch_bounds__(k_gather_threads)
    topk_gather_kernel(TopkRowWs* ws, const int32_t* row_to_token, float* cand_val,
                       int32_t* cand_idx, int32_t* cand_row) {
    __shared__ int pre_gt[k_topk_slices + 1];
    __shared__ int pre_tie[k_topk_slices + 1];
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x;
    TopkRowWs& w = ws[blockIdx.x];
    if (tid < k_topk_slices) {
        int cg = w.count_gt[tid];
        int ct = w.count_tie[tid];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int ug = __shfl_up_sync(0xFFFFFFFFu, cg, offset);
            const int ut = __shfl_up_sync(0xFFFFFFFFu, ct, offset);
            if (tid >= offset) {
                cg += ug;
                ct += ut;
            }
        }
        pre_gt[tid + 1] = cg;
        pre_tie[tid + 1] = ct;
        if (tid == 0) {
            pre_gt[0] = 0;
            pre_tie[0] = 0;
        }
    }
    if (tid < 256) {
        w.total_hi[tid] = 0;
        w.total_lo[tid] = 0;
    }
    __syncthreads();
    const int n_gt = pre_gt[k_topk_slices];
    const bool above = tid < n_gt;
    const int* pre = above ? pre_gt : pre_tie;
    const int j = above ? tid : tid - n_gt;
    int s = 0;
#pragma unroll
    for (int step = k_topk_slices / 2; step > 0; step >>= 1) {
        if (pre[s + step] <= j) s += step;
    }
    const TopkItem item = above ? w.above[s][j - pre[s]] : w.ties[s][j - pre[s]];
    const std::size_t at = std::size_t(blockIdx.x) * k_candidates + tid;
    cand_val[at] = item.val;
    cand_idx[at] = row_to_token != nullptr ? row_to_token[item.idx] : item.idx;
    cand_row[at] = item.idx;
}

__global__ void __launch_bounds__(k_pre_threads)
    markov_pre_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* h, const uint16_t* f_rnn,
                      float* part) {
    pdl_trigger();
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in + 2 * k_rank;
    uint4 wv[k_pre_per_lane];
#pragma unroll
    for (int j = 0; j < k_pre_per_lane; ++j) wv[j] = pdl_load_dep_u4<true>(wr + 8 * (lane + 32 * j));
    pdl_wait();
    float acc[k_gamma];
#pragma unroll
    for (int i = 0; i < k_gamma; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < k_pre_per_lane; ++j) {
        const int col = 8 * (lane + 32 * j);
        float w[8];
        unpack_bf16x8(wv[j], w);
        if (col < k_hidden) {
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) {
                float z[8];
                unpack_bf16x8(*reinterpret_cast<const uint4*>(h + std::size_t(i) * k_hidden + col),
                              z);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i] = fmaf(w[e], z[e], acc[i]);
            }
        } else {
            float z[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(f_rnn + (col - k_hidden)), z);
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) s = fmaf(w[e], z[e], s);
#pragma unroll
            for (int i = 0; i < k_gamma; ++i) acc[i] += s;
        }
    }
#pragma unroll
    for (int i = 0; i < k_gamma; ++i) {
        const float t = warp_reduce_sum(acc[i]);
        if (lane == 0) part[i * k_rnn_out + row] = t;
    }
}

__device__ __forceinline__ const uint16_t* anchor_w1_row(const uint16_t* w1_rows,
                                                         const uint16_t* w1_anchor,
                                                         const int32_t* tok_to_row,
                                                         const Params* p) {
    if (tok_to_row != nullptr) {
        const int32_t r = tok_to_row[p->anchor];
        if (r >= 0) return w1_rows + std::size_t(r) * k_rank;
    }
    return w1_anchor + std::size_t(p->anchor) * k_rank;
}

__device__ __forceinline__ const uint16_t* step_prev_row(int step, const uint64_t* picks,
                                                         const int32_t* cand_row,
                                                         const uint16_t* w1_rows,
                                                         const uint16_t* w1_anchor,
                                                         const int32_t* tok_to_row,
                                                         const Params* p) {
    if (step == 0) return anchor_w1_row(w1_rows, w1_anchor, tok_to_row, p);
    const int prev_pick = static_cast<int>(unpack_argmax_index(picks[step - 1]));
    return w1_rows + std::size_t(cand_row[(step - 1) * k_candidates + prev_pick]) * k_rank;
}

__device__ __forceinline__ float compute_cand_logit(float base_val, uint16_t fold_b_bits,
                                                    float acc) {
    const float bias = round_bf16(__fadd_rn(bf16_bits_to_f32(fold_b_bits), round_bf16(acc)));
    const float t = round_bf16(__fadd_rn(base_val, bias));
    const float scaled = __fdiv_rn(t, 30.0f);
    return round_bf16(__fmul_rn(30.0f, tanh_approx(scaled)));
}

__device__ __forceinline__ void online_softmax_update(float logit, float& m_local, float& l_local) {
    if (logit > m_local) {
        l_local = m_local == -INFINITY ? 1.0f : (l_local * __expf(m_local - logit) + 1.0f);
        m_local = logit;
    } else {
        l_local += __expf(logit - m_local);
    }
}

__device__ __forceinline__ float threshold_conf(float prob, float min_confidence) {
    return min_confidence >= 0.0f ? (prob > min_confidence ? 1.0f : 0.0f) : prob;
}

__device__ __forceinline__ bool should_prune_lead(int lead, const float* conf) {
    if (lead == 2) return conf[0] * conf[1] * (1.0f + conf[2]) < 0.84f;
    if (lead == 4) {
        const float tail = 1.0f + conf[4] * (1.0f + conf[5] * (1.0f + conf[6]));
        return conf[0] * conf[1] * conf[2] * conf[3] * tail < 0.62f;
    }
    return false;
}

__device__ __forceinline__ void markov_load_rnn_row(
    const uint16_t* __restrict__ rnn_w, const uint16_t* __restrict__ rnn_b, int rnn_row, int lane,
    uint4 (&wa_reg)[3], uint4 (&wb_reg)[3], float (&rb_reg)[3]) {
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int row = g * k_rank + rnn_row;
        const uint16_t* wr = rnn_w + std::size_t(row) * k_rnn_in;
        wa_reg[g] = pdl_load_dep_u4<true>(wr + 8 * lane);
        wb_reg[g] = pdl_load_dep_u4<true>(wr + k_rank + 8 * lane);
        rb_reg[g] = bf16_bits_to_f32(rnn_b[row]);
    }
}

__device__ __forceinline__ void markov_rnn_step_row(
    int in_state, int out_state, int part_step, int rnn_row, int lane,
    const uint4 (&wa_reg)[3], const uint4 (&wb_reg)[3], const float (&rb_reg)[3],
    const uint16_t* __restrict__ w1, const float* __restrict__ part, uint16_t* state,
    uint16_t* latent) {
    float z0[8], z1[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(state + std::size_t(in_state) * k_rank + 8 * lane),
                  z0);
    unpack_bf16x8(*reinterpret_cast<const uint4*>(w1 + 8 * lane), z1);
    float raw[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int row = g * k_rank + rnn_row;
        float w0[8], wv1[8];
        unpack_bf16x8(wa_reg[g], w0);
        unpack_bf16x8(wb_reg[g], wv1);
        float acc = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = fmaf(w0[e], z0[e], fmaf(wv1[e], z1[e], acc));
        acc = warp_reduce_sum(acc);
        raw[g] = round_bf16(__fadd_rn(round_bf16(acc + part[part_step * k_rnn_out + row]), rb_reg[g]));
    }
    if (lane == 0) {
        const float gate = round_bf16(__fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-raw[0]))));
        const float cell = round_bf16(tanh_approx(raw[1]));
        const float s = bf16_bits_to_f32(state[std::size_t(in_state) * k_rank + rnn_row]);
        const float gs = round_bf16(__fmul_rn(gate, s));
        const float om = round_bf16(__fsub_rn(1.0f, gate));
        const float oc = round_bf16(__fmul_rn(om, cell));
        state[std::size_t(out_state) * k_rank + rnn_row] = f32_to_bf16_bits(__fadd_rn(gs, oc));
        latent[rnn_row] = f32_to_bf16_bits(tanh_approx(raw[2]));
    }
}

// Acquire/release PTX grid barrier publishes state/latent/picks across CTAs without __threadfence().
__device__ __forceinline__ uint32_t atom_acq_rel_add_u32(uint32_t* ptr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void grid_barrier(uint32_t* bar, uint32_t expected, uint32_t& gen) {
    __syncthreads();
    ++gen;
    if (threadIdx.x == 0) {
        if (atom_acq_rel_add_u32(&bar[0], 1u) + 1u == expected) {
            bar[0] = 0u;
            st_release_u32(&bar[1], gen);
        } else {
            while (ld_acquire_u32(&bar[1]) != gen) {
                asm volatile("nanosleep.u32 32;");
            }
        }
    }
    __syncthreads();
}

struct FrontierItem {
    float reach;
    float raw_p;
    int32_t tok;
    int32_t fold_row;
    int8_t parent;
    int8_t depth;
};

struct TreeWs {
    uint64_t cta_top3[128 * 3];
    FrontierItem front[24];
    int32_t front_len;
    int32_t node_tok[k_block_tokens];
    int32_t node_row[k_block_tokens];
    int8_t node_parent[k_block_tokens];
    int8_t node_depth[k_block_tokens];
    uint8_t node_mask[k_block_tokens];
    float node_reach[k_block_tokens];
    float node_raw_p[k_block_tokens];
};

static_assert(sizeof(TreeWs) <= k_tree_ws_bytes);

__device__ __forceinline__ void push_top3(uint64_t pk, uint64_t& b0, uint64_t& b1, uint64_t& b2) {
    if (pk == 0ull || pk == b0 || pk == b1 || pk == b2) return;
    if (pk > b0) {
        b2 = b1;
        b1 = b0;
        b0 = pk;
    } else if (pk > b1) {
        b2 = b1;
        b1 = pk;
    } else if (pk > b2) {
        b2 = pk;
    }
}

__device__ __forceinline__ bool is_linear_prefix(const TreeProposal& tp, int m) {
    for (int i = 1; i < m; ++i) {
        if (tp.parent[i] != i - 1) return false;
    }
    return true;
}

__device__ __forceinline__ void finalize_tree_plan(TreeProposal& tp, const float* lin_conf,
                                                   int pos, float min_confidence) {
    const float th = min_confidence >= 0.0f ? 0.5f : 0.80f;
    int lead = 0;
    if (lin_conf != nullptr) {
        while (lead < k_gamma && lin_conf[lead] > th) ++lead;
        if (min_confidence < 0.0f && should_prune_lead(lead, lin_conf)) --lead;
    }
    int m = lead <= 1 ? 2 : (lead <= 3 ? 4 : 8);
    if (min_confidence < 0.0f && pos >= 16384) {
        const bool lin4 = is_linear_prefix(tp, 4);
        const bool lin8 = is_linear_prefix(tp, 8);
        const float e2 = 1.0f + tp.reach_prob[1];
        const float e4 = e2 + tp.reach_prob[2] + tp.reach_prob[3];
        const float e8 =
            e4 + tp.reach_prob[4] + tp.reach_prob[5] + tp.reach_prob[6] + tp.reach_prob[7];
        const float r2 = e2;
        const float r4 = e4 / (lin4 ? 1.18f : 1.24f);
        const float r8 = e8 / (lin8 ? 1.38f : 1.46f);
        if (m < 4 && r4 > r2) m = 4;
        if (m < 8 && r8 > fmaxf(r2, r4)) m = 8;
    }
    tp.selected_m = m;
    tp.is_tree = is_linear_prefix(tp, m) ? 0 : 1;
}

__device__ __forceinline__ void sync_linear_from_tree(const TreeProposal& tp, const float* raw_p,
                                                      float min_confidence, int32_t* tokens,
                                                      float* confidences) {
    int cur = 0;
    int depth = 0;
    while (depth < k_gamma) {
        int best_c = -1;
        for (int j = cur + 1; j < k_block_tokens; ++j) {
            if (tp.parent[j] == cur) {
                best_c = j;
                break;
            }
        }
        if (best_c < 0) break;
        const float pr = raw_p != nullptr
                             ? raw_p[best_c]
                             : (tp.reach_prob[cur] > 1e-6f ? (tp.reach_prob[best_c] / tp.reach_prob[cur]) : 0.0f);
        tokens[depth] = tp.tokens[best_c];
        confidences[depth] = threshold_conf(pr, min_confidence);
        cur = best_c;
        ++depth;
    }
    for (int i = depth; i < k_gamma; ++i) {
        tokens[i] = tp.tokens[1];
        confidences[i] = 0.0f;
    }
}

template <bool k_is_int8, class OnCand>
__device__ __forceinline__ void markov_eval_candidates(
    int depth, int g_local, int g_lane, int n_ctas, const uint16_t* __restrict__ latent,
    const void* __restrict__ fold_w, const float* __restrict__ fold_scales,
    const int32_t* __restrict__ cand_row, OnCand&& on_cand) {
    constexpr int k_groups = k_is_int8 ? 16 : 8;
    if constexpr (k_is_int8) {
        float l_reg[16];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 16 * g_lane),
                      reinterpret_cast<float (&)[8]>(l_reg[0]));
        unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 16 * g_lane + 8),
                      reinterpret_cast<float (&)[8]>(l_reg[8]));
        for (int k = static_cast<int>(blockIdx.x) + g_local * n_ctas; k < k_candidates;
             k += n_ctas * k_groups) {
            const int at = depth * k_candidates + k;
            const int fold_row = seppia::kernels::pdl_load_gpu_relaxed_i32(cand_row + at);
            const uint4 q = seppia::kernels::ld_ro_weight_u128(
                static_cast<const uint8_t*>(fold_w) + std::size_t(fold_row) * k_rank + 16 * g_lane);
            float w[16];
            unpack_i8_sm_x16(q, w);
            float acc = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) acc = fmaf(w[e], l_reg[e], acc);
            acc = half_warp_reduce_sum(acc) * seppia::kernels::ld_ro_weight_f32(fold_scales + fold_row) *
                  k_int8_sm_unit;
            if (g_lane == 0) on_cand(at, k, fold_row, acc);
        }
    } else {
        float l_reg[8];
        unpack_bf16x8(*reinterpret_cast<const uint4*>(latent + 8 * g_lane), l_reg);
        for (int k = static_cast<int>(blockIdx.x) + g_local * n_ctas; k < k_candidates;
             k += n_ctas * k_groups) {
            const int at = depth * k_candidates + k;
            const int fold_row = seppia::kernels::pdl_load_gpu_relaxed_i32(cand_row + at);
            float w[8];
            unpack_bf16x8(seppia::kernels::ld_ro_weight_u128(
                              static_cast<const uint16_t*>(fold_w) +
                              std::size_t(fold_row) * k_rank + 8 * g_lane),
                          w);
            float acc = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(w[e], l_reg[e], acc);
            acc = warp_reduce_sum(acc);
            if (g_lane == 0) on_cand(at, k, fold_row, acc);
        }
    }
}

template <int k_groups>
__device__ __forceinline__ void markov_accum_softmax_sum(
    int g_local, int g_lane, float m_local, float l_local, float m_all, float* scratch,
    float* sum_slot) {
    if (g_lane == 0) {
        scratch[g_local] = m_local == -INFINITY ? 0.0f : (l_local * __expf(m_local - m_all));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float cta_sum = 0.0f;
#pragma unroll
        for (int u = 0; u < k_groups; ++u) cta_sum += scratch[u];
        if (cta_sum != 0.0f) atomicAdd(sum_slot, cta_sum);
    }
}

template <bool k_is_int8, bool k_tree>
__global__ void __launch_bounds__(256, 2)
    markov_decode_kernel(const uint16_t* __restrict__ rnn_w, const uint16_t* __restrict__ rnn_b,
                         const uint16_t* __restrict__ w1_rows,
                         const uint16_t* __restrict__ w1_anchor,
                         const int32_t* __restrict__ tok_to_row, const float* __restrict__ part,
                         const void* __restrict__ fold_w, const float* __restrict__ fold_scales,
                         const uint16_t* __restrict__ fold_b, const float* __restrict__ cand_val,
                         const int32_t* __restrict__ cand_idx,
                         const int32_t* __restrict__ cand_row, uint16_t* state, uint16_t* latent,
                         float* cand_logits, uint64_t* picks, int32_t* prev_cand,
                         float* draft_logits, int logits_stride_elems, int32_t* tokens,
                         float* confidences, float* qstats, Params* p, uint32_t* bar,
                         float min_confidence, TreeProposal* tree_out, TreeWs* tw) {
    __shared__ uint64_t sh_pick[16];
    __shared__ uint64_t sh_top[k_tree ? 16 : 1][k_tree ? 3 : 1];
    __shared__ float scratch[33];
    __shared__ uint32_t sh_gen;
    __shared__ TreeProposal sh_tp;

    pdl_trigger();
    pdl_wait();

    float* sum_buf = reinterpret_cast<float*>(bar + 4);
    if (threadIdx.x == 0) sh_gen = ld_acquire_u32(&bar[1]);
    if (blockIdx.x == 0 && threadIdx.x < k_gamma) {
        picks[threadIdx.x] = 0ull;
        sum_buf[threadIdx.x] = 0.0f;
    }
    if constexpr (k_tree) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            tw->front_len = 0;
            tw->node_tok[0] = p->anchor;
            tw->node_row[0] = -1;
            tw->node_parent[0] = -1;
            tw->node_depth[0] = 0;
            tw->node_mask[0] = 1u;
            tw->node_reach[0] = 1.0f;
            tw->node_raw_p[0] = 1.0f;
        }
    }
    __syncthreads();
    uint32_t gen = sh_gen;

    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_ctas = static_cast<int>(gridDim.x);
    const int rnn_per_cta = (k_rank + n_ctas - 1) / n_ctas;
    const int rnn_row = static_cast<int>(blockIdx.x) * rnn_per_cta + warp_local;
    const bool do_rnn = warp_local < rnn_per_cta && rnn_row < k_rank;
    const float temp = p->temperature;
    const bool is_greedy = temp <= 0.0f;

    uint4 wa_reg[3], wb_reg[3];
    float rb_reg[3];
    if (do_rnn) markov_load_rnn_row(rnn_w, rnn_b, rnn_row, lane, wa_reg, wb_reg, rb_reg);

    constexpr int k_groups = k_is_int8 ? 16 : 8;
    const int g_local = k_is_int8 ? (threadIdx.x >> 4) : warp_local;
    const int g_lane = k_is_int8 ? (threadIdx.x & 15) : lane;

    for (int step = 0; step < k_gamma; ++step) {
        const int cur_depth = k_tree ? ((step == 0) ? 0 : static_cast<int>(tw->node_depth[step])) : step;
        const int in_state = k_tree ? ((step == 0) ? 0 : (static_cast<int>(tw->node_parent[step]) + 1)) : step;
        if (do_rnn) {
            const uint16_t* w1 =
                k_tree ? ((step == 0) ? anchor_w1_row(w1_rows, w1_anchor, tok_to_row, p)
                                      : (w1_rows + std::size_t(tw->node_row[step]) * k_rank))
                       : step_prev_row(step, picks, cand_row, w1_rows, w1_anchor, tok_to_row, p);
            markov_rnn_step_row(in_state, step + 1, cur_depth, rnn_row, lane, wa_reg, wb_reg,
                                rb_reg, w1, part, state, latent);
        }
        grid_barrier(bar, gridDim.x, gen);

        float m_local = -INFINITY;
        float l_local = 0.0f;
        if constexpr (k_tree) {
            uint64_t best0 = 0ull, best1 = 0ull, best2 = 0ull;
            auto score_cand = [&](int at, int k, int fold_row, float acc) {
                const float logit = compute_cand_logit(
                    seppia::kernels::pdl_load_gpu_relaxed_f32(cand_val + at),
                    seppia::kernels::ld_ro_weight_u16(fold_b + fold_row), acc);
                online_softmax_update(logit, m_local, l_local);
                push_top3(pack_argmax(logit, static_cast<uint32_t>(k)), best0, best1, best2);
            };
            markov_eval_candidates<k_is_int8>(cur_depth, g_local, g_lane, n_ctas, latent, fold_w,
                                              fold_scales, cand_row, score_cand);
            if (g_lane == 0) {
                sh_top[g_local][0] = best0;
                sh_top[g_local][1] = best1;
                sh_top[g_local][2] = best2;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                uint64_t c0 = 0ull, c1 = 0ull, c2 = 0ull;
#pragma unroll
                for (int u = 0; u < k_groups; ++u) {
                    push_top3(sh_top[u][0], c0, c1, c2);
                    push_top3(sh_top[u][1], c0, c1, c2);
                    push_top3(sh_top[u][2], c0, c1, c2);
                }
                tw->cta_top3[blockIdx.x * 3 + 0] = c0;
                tw->cta_top3[blockIdx.x * 3 + 1] = c1;
                tw->cta_top3[blockIdx.x * 3 + 2] = c2;
                if (c0 != 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&picks[step]),
                              static_cast<unsigned long long>(c0));
                }
            }
            grid_barrier(bar, gridDim.x, gen);

            markov_accum_softmax_sum<k_groups>(g_local, g_lane, m_local, l_local,
                                               unpack_argmax_score(picks[step]), scratch,
                                               &sum_buf[step]);
            grid_barrier(bar, gridDim.x, gen);

            if (blockIdx.x == 0 && threadIdx.x == 0) {
                uint64_t g0 = 0ull, g1 = 0ull, g2 = 0ull;
                for (int b = 0; b < n_ctas * 3; ++b) push_top3(tw->cta_top3[b], g0, g1, g2);
                const float m_all = unpack_argmax_score(picks[step]);
                const float inv_sum = 1.0f / fmaxf(sum_buf[step], 1e-12f);
                const float par_reach = tw->node_reach[step];
                const int cdepth = cur_depth + 1;
                const uint64_t g_arr[3] = {g0, g1, g2};
                for (int r = 0; r < 3; ++r) {
                    if (g_arr[r] == 0ull) break;
                    const int k_idx = static_cast<int>(unpack_argmax_index(g_arr[r]));
                    const float prob = __expf(unpack_argmax_score(g_arr[r]) - m_all) * inv_sum;
                    if (r > 0 && prob < 0.15f) continue;
                    const float cal = (r == 0) ? (prob * (0.45f + 0.55f * prob))
                                               : (prob * (0.28f + 0.42f * prob));
                    if (tw->front_len < 24) {
                        const int at = cur_depth * k_candidates + k_idx;
                        tw->front[tw->front_len++] = FrontierItem{
                            par_reach * cal,
                            prob,
                            cand_idx[at],
                            cand_row[at],
                            static_cast<int8_t>(step),
                            static_cast<int8_t>(cdepth),
                        };
                    }
                }
                int best_i = 0;
                for (int i = 1; i < tw->front_len; ++i) {
                    if (tw->front[i].reach > tw->front[best_i].reach) best_i = i;
                }
                const FrontierItem pick = tw->front[best_i];
                tw->front[best_i] = tw->front[--tw->front_len];
                const int nxt = step + 1;
                tw->node_tok[nxt] = pick.tok;
                tw->node_row[nxt] = pick.fold_row;
                tw->node_parent[nxt] = pick.parent;
                tw->node_depth[nxt] = pick.depth;
                tw->node_mask[nxt] = static_cast<uint8_t>(tw->node_mask[pick.parent] | (1u << nxt));
                tw->node_reach[nxt] = pick.reach;
                tw->node_raw_p[nxt] = pick.raw_p;
            }
            if (step < k_gamma - 1) grid_barrier(bar, gridDim.x, gen);
        } else {
            const bool store_logit = !is_greedy || (step == k_gamma - 1);
            uint64_t best = 0ull;
            auto score_candidate = [&](int at, int k, int fold_row, float acc) {
                const float logit = compute_cand_logit(
                    seppia::kernels::pdl_load_gpu_relaxed_f32(cand_val + at),
                    seppia::kernels::ld_ro_weight_u16(fold_b + fold_row), acc);
                if (store_logit) {
                    cand_logits[at] = logit;
                } else {
                    online_softmax_update(logit, m_local, l_local);
                }
                float score = logit;
                if (!is_greedy) {
                    score = __fadd_rn(__fdiv_rn(logit, fmaxf(temp, 1e-6f)),
                                      gumbel(p->seed, p->draws, static_cast<uint32_t>(step),
                                             static_cast<uint32_t>(k)));
                }
                const uint64_t pk = pack_argmax(score, static_cast<uint32_t>(k));
                if (pk > best) best = pk;
            };
            markov_eval_candidates<k_is_int8>(step, g_local, g_lane, n_ctas, latent, fold_w,
                                              fold_scales, cand_row, score_candidate);
            if (g_lane == 0) sh_pick[g_local] = best;
            __syncthreads();
            if (threadIdx.x == 0) {
                uint64_t cta_best = sh_pick[0];
#pragma unroll
                for (int u = 1; u < k_groups; ++u) {
                    if (sh_pick[u] > cta_best) cta_best = sh_pick[u];
                }
                if (cta_best != 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&picks[step]),
                              static_cast<unsigned long long>(cta_best));
                }
            }
            grid_barrier(bar, gridDim.x, gen);

            if (is_greedy && step < k_gamma - 1) {
                markov_accum_softmax_sum<k_groups>(g_local, g_lane, m_local, l_local,
                                                   unpack_argmax_score(picks[step]), scratch,
                                                   &sum_buf[step]);
            }
        }
    }

    if constexpr (k_tree) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            for (int i = 0; i < k_block_tokens; ++i) {
                sh_tp.tokens[i] = tw->node_tok[i];
                sh_tp.mask[i] = tw->node_mask[i];
                sh_tp.pos_delta[i] = tw->node_depth[i];
                sh_tp.parent[i] = tw->node_parent[i];
                sh_tp.reach_prob[i] = tw->node_reach[i];
            }
            sync_linear_from_tree(sh_tp, tw->node_raw_p, min_confidence, tokens, confidences);
            finalize_tree_plan(sh_tp, confidences, p->pos, min_confidence);
            *tree_out = sh_tp;
            for (int i = 0; i < k_gamma; ++i) {
                qstats[2 * i] = 0.0f;
                qstats[2 * i + 1] = 0.0f;
            }
            p->draws += 1;
            p->round_start = p->pos;
        }
    } else if (is_greedy) {
        if (blockIdx.x == 0) {
            const int t = threadIdx.x;
            constexpr int k_per = k_candidates / 256;
            const float m_last = unpack_argmax_score(picks[k_gamma - 1]);
            float sum_e = 0.0f;
#pragma unroll
            for (int m = 0; m < k_per; ++m) {
                const int at = (k_gamma - 1) * k_candidates + m * 256 + t;
                sum_e += __expf(cand_logits[at] - m_last);
            }
            const float s_last = block_reduce_sum_dyn(sum_e, scratch);
            if (t < k_gamma) {
                const float s_all = t < k_gamma - 1 ? sum_buf[t] : s_last;
                confidences[t] = threshold_conf(1.0f / s_all, min_confidence);
                qstats[2 * t] = 0.0f;
                qstats[2 * t + 1] = 0.0f;
                const int best_k = static_cast<int>(unpack_argmax_index(picks[t]));
                tokens[t] = cand_idx[t * k_candidates + best_k];
                if (t == 0) {
                    p->draws += 1;
                    p->round_start = p->pos;
                }
            }
            if (tree_out != nullptr) {
                __syncthreads();
                if (t == 0) {
                    tree_out->tokens[0] = p->anchor;
                    tree_out->mask[0] = 1u;
                    tree_out->pos_delta[0] = 0;
                    tree_out->parent[0] = -1;
                    tree_out->reach_prob[0] = 1.0f;
                    const float th = min_confidence >= 0.0f ? 0.5f : 0.80f;
                    int lead = 0;
                    while (lead < k_gamma && confidences[lead] > th) ++lead;
                    for (int i = 0; i < k_gamma; ++i) {
                        tree_out->tokens[i + 1] = tokens[i];
                        tree_out->mask[i + 1] = static_cast<uint8_t>((1u << (i + 2)) - 1u);
                        tree_out->pos_delta[i + 1] = static_cast<int8_t>(i + 1);
                        tree_out->parent[i + 1] = static_cast<int8_t>(i);
                        tree_out->reach_prob[i + 1] = confidences[i];
                    }
                    tree_out->selected_m = lead <= 1 ? 2 : (lead <= 3 ? 4 : 8);
                    tree_out->is_tree = 0;
                }
            }
        }
    } else if (static_cast<int>(blockIdx.x) < k_gamma) {
        const int i = static_cast<int>(blockIdx.x);
        const int t = threadIdx.x;
        constexpr int k_per = k_candidates / 256;
        float lv[k_per];
        float max_l = -INFINITY;
        float* row = draft_logits + std::size_t(i) * logits_stride_elems;
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            const int at = i * k_candidates + m * 256 + t;
            row[prev_cand[at]] = -INFINITY;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            const int at = i * k_candidates + m * 256 + t;
            const int c = cand_idx[at];
            const float l = cand_logits[at];
            row[c] = l;
            prev_cand[at] = c;
            lv[m] = l;
            max_l = fmaxf(max_l, l);
        }
        const float m_all = block_reduce_max_dyn(max_l, scratch);
        float sum_e = 0.0f;
#pragma unroll
        for (int m = 0; m < k_per; ++m) sum_e += expf(lv[m] - m_all);
        const float s_all = block_reduce_sum_dyn(sum_e, scratch);
        float qmax = -INFINITY;
        float xv[k_per];
#pragma unroll
        for (int m = 0; m < k_per; ++m) {
            xv[m] = __fdiv_rn(lv[m], temp);
            qmax = fmaxf(qmax, xv[m]);
        }
        const float qm = block_reduce_max_dyn(qmax, scratch);
        float qsum = 0.0f;
#pragma unroll
        for (int m = 0; m < k_per; ++m) qsum += expf(__fsub_rn(xv[m], qm));
        const float qs = block_reduce_sum_dyn(qsum, scratch);
        if (t == 0) {
            confidences[i] = threshold_conf(1.0f / s_all, min_confidence);
            qstats[2 * i] = qm;
            qstats[2 * i + 1] = qs;
            const int best_k = static_cast<int>(unpack_argmax_index(picks[i]));
            tokens[i] = cand_idx[i * k_candidates + best_k];
            if (i == 0) {
                p->draws += 1;
                p->round_start = p->pos;
                if (tree_out != nullptr) {
                    tree_out->is_tree = 0;
                    tree_out->selected_m = 2;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32)
    tree_graft_suffix_kernel(TreeProposal* __restrict__ prop, SuffixGraft graft) {
    __shared__ TreeProposal sh_tp;
    __shared__ SuffixGraft sh_sg;
    __shared__ int32_t sh_dchain[k_gamma];

    pdl_trigger();
    pdl_wait();
    if (threadIdx.x != 0) return;
    sh_tp = *prop;
    sh_sg = graft;
    if (graft_suffix_plan(sh_tp, sh_sg, sh_dchain)) {
        *prop = sh_tp;
    }
}

__global__ void __launch_bounds__(32)
    tree_verify_select_kernel(const TreeProposal* __restrict__ prop, int64_t* __restrict__ token,
                              int32_t* __restrict__ m_out, int32_t* __restrict__ branch_out,
                              uint64_t handle) {
    const int i = threadIdx.x;
    if (i < k_gamma) token[1 + i] = static_cast<int64_t>(prop->tokens[1 + i]);
    if (i == 0) {
        const int m = prop->selected_m;
        const int is_tree = prop->is_tree;
        *m_out = m;
        int br = 0;
        if (m == 4) br = is_tree ? 3 : 1;
        else if (m == 8) br = is_tree ? 4 : 2;
        *branch_out = br;
#if CUDART_VERSION >= 12080
        static_assert(sizeof(uint64_t) == sizeof(cudaGraphConditionalHandle));
        if (handle != 0) {
            cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle),
                                    static_cast<unsigned>(br));
        }
#else
        (void)handle;
#endif
    }
}

__global__ void __launch_bounds__(32)
    tree_branch_select_kernel(const int32_t* __restrict__ branch_dev, uint64_t handle) {
#if CUDART_VERSION >= 12080
    if (threadIdx.x == 0 && handle != 0) {
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle),
                                static_cast<unsigned>(*branch_dev));
    }
#else
    (void)branch_dev;
    (void)handle;
#endif
}

__global__ void __launch_bounds__(256)
    tree_greedy_accept_kernel(const TreeProposal* __restrict__ prop, int m,
                              const int32_t* __restrict__ target_argmax,
                              uint16_t* __restrict__ taps_bf16, int32_t* __restrict__ accepted_out,
                              int32_t* __restrict__ next_out, volatile TreeAcceptRecord* rec) {
    __shared__ uint8_t sh_path[k_block_tokens];
    __shared__ int sh_len;
    if (threadIdx.x == 0) {
        sh_path[0] = 0;
        int len = 1;
        int cur = 0;
        while (len < m) {
            const int32_t want = target_argmax[cur];
            int child = -1;
            for (int j = cur + 1; j < m; ++j) {
                if (prop->parent[j] == cur && prop->tokens[j] == want) {
                    child = j;
                    break;
                }
            }
            if (child < 0) break;
            sh_path[len++] = static_cast<uint8_t>(child);
            cur = child;
        }
        const int acc = len - 1;
        const int32_t bonus = target_argmax[cur];
        sh_len = len;
        *accepted_out = acc;
        *next_out = bonus;
        rec->m = m;
        rec->accepted = acc;
        rec->next = bonus;
        rec->is_tree = 1;
        rec->path_len = len;
        for (int k = 0; k < len; ++k) rec->path[k] = sh_path[k];
        for (int k = 0; k < acc; ++k) rec->tokens[k] = prop->tokens[sh_path[k + 1]];
        rec->tokens[acc] = bonus;
    }
    __syncthreads();
    if (taps_bf16 != nullptr) {
        constexpr std::size_t k_row_u4 = (4u * seppia::models::inkling2::k_hidden * sizeof(uint16_t)) / sizeof(uint4);
        auto* rows = reinterpret_cast<uint4*>(taps_bf16);
        const int len = sh_len;
        for (int k = 1; k < len; ++k) {
            const int src = static_cast<int>(sh_path[k]);
            if (src != k) {
                for (std::size_t c = threadIdx.x; c < k_row_u4; c += blockDim.x) {
                    rows[static_cast<std::size_t>(k) * k_row_u4 + c] =
                        rows[static_cast<std::size_t>(src) * k_row_u4 + c];
                }
                __syncthreads();
            }
        }
    }
}

__global__ void __launch_bounds__(32)
    tree_publish_linear_kernel(const int32_t* __restrict__ m_dev,
                               const int32_t* __restrict__ accepted_dev,
                               const int32_t* __restrict__ next_dev,
                               const int64_t* __restrict__ token_dev,
                               volatile TreeAcceptRecord* rec) {
    if (threadIdx.x == 0) {
        const int m = *m_dev;
        const int acc = *accepted_dev;
        const int32_t bonus = *next_dev;
        rec->m = m;
        rec->accepted = acc;
        rec->next = bonus;
        rec->is_tree = 0;
        rec->path_len = acc + 1;
        for (int k = 0; k <= acc; ++k) rec->path[k] = static_cast<uint8_t>(k);
        for (int k = 0; k < acc; ++k) rec->tokens[k] = static_cast<int32_t>(token_dev[1 + k]);
        rec->tokens[acc] = bonus;
    }
}

}  // namespace

void topk_candidates(const float* base_f32, int rows, int cols, const int32_t* row_to_token,
                     float* cand_val, int32_t* cand_idx, int32_t* cand_row, void* topk_state,
                     Stream stream, bool enable_pdl, const int32_t* active_cols_dev) {
    SEPPIA_CHECK(cols >= k_candidates, "draft::topk_candidates: cols must be >= 1024");
    if (rows <= 0) return;
    SEPPIA_CHECK(base_f32 != nullptr && cand_val != nullptr && cand_idx != nullptr &&
                     cand_row != nullptr && topk_state != nullptr,
                 "draft::topk_candidates: null pointer");
    auto* ws = static_cast<TopkRowWs*>(topk_state);
    const dim3 grid(k_topk_slices, rows);
    launch_pdl(topk_hist_hi_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_hist_lo_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_collect_kernel, grid, dim3(k_topk_threads), stream, enable_pdl, base_f32, cols,
               active_cols_dev, ws);
    launch_pdl(topk_gather_kernel, dim3(rows), dim3(k_gather_threads), stream, enable_pdl, ws,
               row_to_token, cand_val, cand_idx, cand_row);
}

void markov_pre(const uint16_t* rnn_w_bf16, const uint16_t* h_bf16, const uint16_t* f_rnn_bf16,
                float* part_f32, Stream stream, bool enable_pdl) {
    require_aligned16(rnn_w_bf16, "draft::markov_pre: rnn_w_bf16 must be 16B-aligned");
    require_aligned16(h_bf16, "draft::markov_pre: h_bf16 must be 16B-aligned");
    require_aligned16(f_rnn_bf16, "draft::markov_pre: f_rnn_bf16 must be 16B-aligned");
    SEPPIA_CHECK(part_f32 != nullptr, "draft::markov_pre: null part_f32");
    launch_pdl(markov_pre_kernel, dim3(k_rnn_out * 32 / k_pre_threads), dim3(k_pre_threads), stream,
               enable_pdl, rnn_w_bf16, h_bf16, f_rnn_bf16, part_f32);
}

void markov_decode(const uint16_t* rnn_w_bf16, const uint16_t* rnn_b_bf16,
                   const uint16_t* w1_rows_bf16, const uint16_t* w1_anchor_bf16,
                   const int32_t* tok_to_row, const float* part_f32, const void* fold_w,
                   const float* fold_scales, const uint16_t* fold_b_bf16, const float* cand_val,
                   const int32_t* cand_idx, const int32_t* cand_row, uint16_t* state_bf16,
                   uint16_t* latent_bf16, float* cand_logits, uint64_t* picks, int32_t* prev_cand,
                   float* draft_logits, int logits_stride_elems, int32_t* tokens,
                   float* confidences, float* qstats, Params* p, uint32_t* barrier_ws,
                   int grid_ctas, Stream stream, bool enable_pdl, float min_confidence,
                   TreeProposal* tree_out, void* tree_ws) {
    SEPPIA_CHECK(grid_ctas >= 32 && grid_ctas <= 128 && (grid_ctas % 32) == 0,
                 "draft::markov_decode: grid_ctas must be a multiple of 32 in [32, 128]");
    SEPPIA_CHECK(logits_stride_elems >= k_candidates && (logits_stride_elems % 4) == 0,
                 "draft::markov_decode: logits_stride_elems must be >= 1024 and 16B-aligned");
    require_aligned16(rnn_w_bf16, "draft::markov_decode: rnn_w_bf16 must be 16B-aligned");
    require_aligned16(w1_rows_bf16, "draft::markov_decode: w1_rows_bf16 must be 16B-aligned");
    require_aligned16(w1_anchor_bf16, "draft::markov_decode: w1_anchor_bf16 must be 16B-aligned");
    require_aligned16(state_bf16, "draft::markov_decode: state_bf16 must be 16B-aligned");
    require_aligned16(fold_w, "draft::markov_decode: fold_w must be 16B-aligned");
    require_aligned16(latent_bf16, "draft::markov_decode: latent_bf16 must be 16B-aligned");
    require_aligned16(draft_logits, "draft::markov_decode: draft_logits must be 16B-aligned");
    SEPPIA_CHECK(rnn_b_bf16 != nullptr && part_f32 != nullptr && fold_b_bf16 != nullptr &&
                     cand_val != nullptr && cand_idx != nullptr && cand_row != nullptr &&
                     cand_logits != nullptr && picks != nullptr && prev_cand != nullptr &&
                     tokens != nullptr && confidences != nullptr && qstats != nullptr &&
                     p != nullptr && barrier_ws != nullptr,
                 "draft::markov_decode: null pointer");
    const dim3 grid(static_cast<unsigned>(grid_ctas));
    const dim3 block(256);
    const bool use_tree = (tree_out != nullptr && tree_ws != nullptr);
    dispatch_bool(fold_scales != nullptr, [&](auto i8_c) {
        dispatch_bool(use_tree, [&](auto tree_c) {
            launch_pdl(markov_decode_kernel<decltype(i8_c)::value, decltype(tree_c)::value>, grid,
                       block, stream, enable_pdl, rnn_w_bf16, rnn_b_bf16, w1_rows_bf16,
                       w1_anchor_bf16, tok_to_row, part_f32, fold_w, fold_scales, fold_b_bf16,
                       cand_val, cand_idx, cand_row, state_bf16, latent_bf16, cand_logits, picks,
                       prev_cand, draft_logits, logits_stride_elems, tokens, confidences, qstats, p,
                       barrier_ws, min_confidence, tree_out, static_cast<TreeWs*>(tree_ws));
        });
    });
}

void tree_graft_suffix(TreeProposal* prop, const SuffixGraft& graft, Stream stream,
                       bool enable_pdl) {
    if (graft.count <= 0 || graft.match_len < 3) return;
    SEPPIA_CHECK(prop != nullptr, "draft::tree_graft_suffix: null proposal");
    launch_pdl(tree_graft_suffix_kernel, dim3(1), dim3(32), stream, enable_pdl, prop, graft);
}

void tree_verify_select(const TreeProposal* prop, int64_t* token_dev, int32_t* selected_width_dev,
                        int32_t* branch_dev, uint64_t cond_handle, Stream stream) {
    SEPPIA_CHECK(prop != nullptr && token_dev != nullptr && selected_width_dev != nullptr &&
                     branch_dev != nullptr,
                 "draft::tree_verify_select: null pointer");
    tree_verify_select_kernel<<<1, 32, 0, stream>>>(prop, token_dev, selected_width_dev, branch_dev,
                                                    cond_handle);
    CUDA_CHECK(cudaGetLastError());
}

void tree_branch_select(const int32_t* branch_dev, uint64_t cond_handle, Stream stream) {
    SEPPIA_CHECK(branch_dev != nullptr, "draft::tree_branch_select: null pointer");
    tree_branch_select_kernel<<<1, 32, 0, stream>>>(branch_dev, cond_handle);
    CUDA_CHECK(cudaGetLastError());
}

void tree_greedy_accept(const TreeProposal* prop, int m, const int32_t* target_argmax,
                        uint16_t* taps_bf16, int32_t* accepted_out, int32_t* next_out,
                        TreeAcceptRecord* rec_mapped, Stream stream) {
    SEPPIA_CHECK(prop != nullptr && target_argmax != nullptr && accepted_out != nullptr &&
                     next_out != nullptr && rec_mapped != nullptr && m >= 2 && m <= k_block_tokens,
                 "draft::tree_greedy_accept: invalid argument");
    tree_greedy_accept_kernel<<<1, 256, 0, stream>>>(prop, m, target_argmax, taps_bf16,
                                                     accepted_out, next_out, rec_mapped);
    CUDA_CHECK(cudaGetLastError());
}

void tree_publish_linear(const int32_t* m_dev, const int32_t* accepted_dev,
                         const int32_t* next_dev, const int64_t* token_dev,
                         TreeAcceptRecord* rec_mapped, Stream stream) {
    SEPPIA_CHECK(m_dev != nullptr && accepted_dev != nullptr && next_dev != nullptr &&
                     token_dev != nullptr && rec_mapped != nullptr,
                 "draft::tree_publish_linear: null pointer");
    tree_publish_linear_kernel<<<1, 32, 0, stream>>>(m_dev, accepted_dev, next_dev, token_dev,
                                                     rec_mapped);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::draft
