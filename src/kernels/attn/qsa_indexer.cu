#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/seal_codec.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_append_nw = 4;
constexpr int k_append_nt = k_append_nw * 32;
constexpr int k_score_nw = 8;
constexpr int k_score_nt = k_score_nw * 32;
constexpr int k_score_blocks_per_warp = 4;
constexpr int k_score_blocks_per_cta = k_score_nw * k_score_blocks_per_warp;
constexpr int k_score_max_x_ctas = 128;
constexpr int k_score_tc_nw = 4;
constexpr int k_score_tc_nt = k_score_tc_nw * 32;
constexpr int k_score_tc_bm = 16;
constexpr int k_score_tc_bn = 64;
constexpr int k_score_tc_min_m = 7;
constexpr int k_score_tc_max_x_decode = 256;
constexpr int k_score_tc_q_slots = 4;
constexpr int k_score_tc_dch = k_qsa_head_dim / 8;
constexpr int k_score_pf_nw = 8;
constexpr int k_score_pf_nt = k_score_pf_nw * 32;
constexpr int k_score_pf_bm = 64;
constexpr int k_score_pf_bn = 64;
constexpr int k_score_pf_min_m = 64;
constexpr int k_max_qsa_heads = 16;

constexpr int k_topk_hist_bins = 2048;
constexpr int k_topk_smem_eq_cap = 2048;
constexpr int k_topk_multi_max_m = 16;
constexpr int k_fused_topk_nt = 512;
constexpr int k_fused_topk_nw = k_fused_topk_nt / 32;
constexpr int k_fused_max_parts = 16;
constexpr int k_fused_part_min_blocks = 16384;
constexpr std::size_t k_fused_done_bytes = 128;
constexpr std::size_t k_fused_aux_bytes_per_row =
    static_cast<std::size_t>(k_fused_max_parts) * k_qsa_max_top_blocks * sizeof(uint64_t);

static_assert(k_qsa_max_top_blocks <= k_fused_topk_nt);
static_assert(k_fused_topk_nw >= 10);
static_assert(k_topk_hist_bins % k_fused_topk_nt == 0);
static_assert(static_cast<std::size_t>(k_topk_multi_max_m) * sizeof(uint32_t) <=
              k_fused_done_bytes);

__device__ __forceinline__ void qsa_append_one_block(
    const uint16_t* __restrict__ k_raw, const float* __restrict__ k_norm_weight, float norm_eps,
    int rotary_dim, float neg_2_log_theta_over_d, int compress_ratio, int64_t p0, int64_t b,
    const float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8, float* s_vec_w,
    int lane) {
    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int slot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            float v[4];
            load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    if (k_norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(mu[0], mu[0], fmaf(mu[1], mu[1], fmaf(mu[2], mu[2], mu[3] * mu[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane);
        mu[0] *= rs * w.x;
        mu[1] *= rs * w.y;
        mu[2] *= rs * w.z;
        mu[3] *= rs * w.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(s_vec_w + 4 * lane) = make_float4(mu[0], mu[1], mu[2], mu[3]);
        __syncwarp();

        const int half_rot = rotary_dim >> 1;
        const float block_pos = static_cast<float>(b * compress_ratio);
        for (int pair = lane; pair < half_rot; pair += 32) {
            const float inv_freq = __expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
            float s = 0.0f;
            float c = 0.0f;
            sincos_cody_waite(block_pos * inv_freq, s, c);
            const float x0 = s_vec_w[pair];
            const float x1 = s_vec_w[pair + half_rot];
            s_vec_w[pair] = fmaf(x0, c, -x1 * s);
            s_vec_w[pair + half_rot] = fmaf(x0, s, x1 * c);
        }
        __syncwarp();

        const float4 r = *reinterpret_cast<const float4*>(s_vec_w + 4 * lane);
        mu[0] = r.x;
        mu[1] = r.y;
        mu[2] = r.z;
        mu[3] = r.w;
    }

    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__device__ __forceinline__ void qsa_save_tail_warp(const uint16_t* __restrict__ k_raw,
                                                   int compress_ratio, int tokens, int64_t p0,
                                                   float* __restrict__ k_raw_tail, int lane) {
    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        float v[4];
        load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <bool SaveTail>
__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_kernel(const uint16_t* __restrict__ k_raw,
                         const float* __restrict__ k_norm_weight, float norm_eps, int rotary_dim,
                         float neg_2_log_theta_over_d, int compress_ratio, int tokens,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b < b_end) {
        qsa_append_one_block(k_raw, k_norm_weight, norm_eps, rotary_dim, neg_2_log_theta_over_d,
                             compress_ratio, p0, b, k_raw_tail, k_pool_fp8, s_vec[warp], lane);
    }
    if constexpr (SaveTail) {
        __syncthreads();
        if (warp == 0) qsa_save_tail_warp(k_raw, compress_ratio, tokens, p0, k_raw_tail, lane);
    }
}

__global__ void __launch_bounds__(32)
qsa_save_tail_kernel(const uint16_t* __restrict__ k_raw, int compress_ratio, int tokens,
                     int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                     float* __restrict__ k_raw_tail) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    qsa_save_tail_warp(k_raw, compress_ratio, tokens, p0, k_raw_tail, lane);
}

template <bool SaveTail>
__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_batch_kernel(QsaIndexAppendBatch args, float neg_2_log_theta_over_d) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int f = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    const auto* k_raw = static_cast<const uint16_t*>(args.k_raw[f]);
    const float* k_norm_weight = args.k_norm_weight[f];
    float* k_raw_tail = args.k_raw_tail[f];
    uint8_t* k_pool_fp8 = args.k_pool_fp8[f];

    const int64_t b_start = p0 / args.compress_ratio;
    const int64_t b_end = (p0 + args.tokens) / args.compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b < b_end) {
        qsa_append_one_block(k_raw, k_norm_weight, args.norm_eps, args.rotary_dim,
                             neg_2_log_theta_over_d, args.compress_ratio, p0, b, k_raw_tail,
                             k_pool_fp8, s_vec[warp], lane);
    }
    if constexpr (SaveTail) {
        __syncthreads();
        if (warp == 0) qsa_save_tail_warp(k_raw, args.compress_ratio, args.tokens, p0, k_raw_tail, lane);
    }
}

__global__ void __launch_bounds__(32)
qsa_save_tail_batch_kernel(QsaIndexAppendBatch args) {
    const int f = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    qsa_save_tail_warp(static_cast<const uint16_t*>(args.k_raw[f]), args.compress_ratio,
                       args.tokens, p0, args.k_raw_tail[f], lane);
}

enum class PackAppendKind : int { bf16 = 0, fp8 = 1, seal = 2 };

template <PackAppendKind Kind>
__global__ void __launch_bounds__(k_append_nt)
gqa_pack_and_index_append_kernel(const uint16_t* __restrict__ k_src,
                                 const uint16_t* __restrict__ v_src, int kv_heads,
                                 void* __restrict__ k_dst_raw, void* __restrict__ v_dst_raw,
                                 uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                                 uint16_t* __restrict__ k_win, uint16_t* __restrict__ v_win,
                                 const uint16_t* __restrict__ k_idx_raw,
                                 const float* __restrict__ k_norm_weight, float norm_eps,
                                 int rotary_dim, float neg_2_log_theta_over_d, int compress_ratio,
                                 int tokens, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                                 float* __restrict__ k_raw_tail,
                                 uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;

    if constexpr (Kind == PackAppendKind::seal) {
        (void)k_dst_raw;
        (void)v_dst_raw;
        const int kv_items = tokens * kv_heads * k_gqa_seal_halves;
        for (int item = warp; item < kv_items; item += k_append_nw) {
            const int h = item % k_gqa_seal_halves;
            const int tmp = item / k_gqa_seal_halves;
            const int g = tmp % kv_heads;
            const int tok = tmp / kv_heads;
            const int64_t t = p0 + tok;
            const std::size_t src_off =
                (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_head_dim + h * 128 +
                4 * lane;
            float xk[4], xv[4];
            load_bf16x4(k_src + src_off, xk);
            load_bf16x4(v_src + src_off, xv);
            rotate_seal(xk, lane);
            rotate_seal(xv, lane);
            if (t < k_seal_sink) {
                const std::size_t dst_off =
                    (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) *
                        k_gqa_head_dim +
                    h * 128 + 4 * lane;
                store_bf16x4(k_sink + dst_off, xk);
                store_bf16x4(v_sink + dst_off, xv);
            } else {
                const std::size_t rslot =
                    static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
                const std::size_t dst_off =
                    (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_head_dim +
                    h * 128 + 4 * lane;
                store_bf16x4(k_win + dst_off, xk);
                store_bf16x4(v_win + dst_off, xv);
            }
        }
    } else {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        const int kv_items = tokens * kv_heads;
        for (int item = warp; item < kv_items; item += k_append_nw) {
            const int tok = item / kv_heads;
            const int g = item % kv_heads;
            const std::size_t src_off =
                (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_head_dim;
            const std::size_t dst_off =
                (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_head_dim;
            if constexpr (Kind == PackAppendKind::fp8) {
                auto* k_dst = static_cast<uint8_t*>(k_dst_raw);
                auto* v_dst = static_cast<uint8_t*>(v_dst_raw);
                float k0[4], k1[4], v0[4], v1[4];
                load_bf16x4(k_src + src_off + 4 * lane, k0);
                load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
                load_bf16x4(v_src + src_off + 4 * lane, v0);
                load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);
                *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
                *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
                *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
                *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
                    fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
            } else {
                auto* k_dst = static_cast<uint16_t*>(k_dst_raw);
                auto* v_dst = static_cast<uint16_t*>(v_dst_raw);
                *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
                    *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
                *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
                    *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
            }
        }
    }

    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + warp;
    if (b < b_end) {
        qsa_append_one_block(k_idx_raw, k_norm_weight, norm_eps, rotary_dim,
                             neg_2_log_theta_over_d, compress_ratio, p0, b, k_raw_tail, k_pool_fp8,
                             s_vec[warp], lane);
    }
    __syncthreads();
    if (warp == 0) qsa_save_tail_warp(k_idx_raw, compress_ratio, tokens, p0, k_raw_tail, lane);
}

__global__ void __launch_bounds__(k_score_nt)
qsa_score_blocks_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                        int q_heads, int compress_ratio, int64_t pos0_val,
                        const int64_t* __restrict__ pos_dev, int max_blocks,
                        float* __restrict__ scores, uint32_t* __restrict__ done_ctas,
                        bool tree_mode) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (done_ctas != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && tid < k_topk_multi_max_m) {
        done_ctas[tid] = 0u;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int b_first = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (b_first >= n_blocks) return;

    const auto* const q_row =
        q_idx + static_cast<std::size_t>(mi) * q_heads * k_qsa_head_dim;
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    const int grid_stride = static_cast<int>(gridDim.x) * k_score_blocks_per_cta;
    if (q_heads == 4) {
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][4 * lane]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][4 * lane]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][4 * lane]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][4 * lane]);
        for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
#pragma unroll
            for (int step = 0; step < k_score_blocks_per_warp; ++step) {
                const int b = b_base + step * k_score_nw + warp;
                if (b >= n_blocks) break;
                const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                    k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane));
                float k4[4];
                fp8x::unpack_e4m3x4(pk, k4);
                const float d0 = warp_reduce_sum(
                    fmaf(q0.x, k4[0], fmaf(q0.y, k4[1], fmaf(q0.z, k4[2], q0.w * k4[3]))));
                const float d1 = warp_reduce_sum(
                    fmaf(q1.x, k4[0], fmaf(q1.y, k4[1], fmaf(q1.z, k4[2], q1.w * k4[3]))));
                const float d2 = warp_reduce_sum(
                    fmaf(q2.x, k4[0], fmaf(q2.y, k4[1], fmaf(q2.z, k4[2], q2.w * k4[3]))));
                const float d3 = warp_reduce_sum(
                    fmaf(q3.x, k4[0], fmaf(q3.y, k4[1], fmaf(q3.z, k4[2], q3.w * k4[3]))));
                const float total =
                    fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
        pdl_trigger();
        return;
    }

    for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
#pragma unroll
        for (int step = 0; step < k_score_blocks_per_warp; ++step) {
            const int b = b_base + step * k_score_nw + warp;
            if (b >= n_blocks) break;
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane));
            float k4[4];
            fp8x::unpack_e4m3x4(pk, k4);
            float total = 0.0f;
            for (int h = 0; h < q_heads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
                const float d = warp_reduce_sum(
                    fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
                total += fmaxf(d, 0.0f);
            }
            if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
        }
    }
    pdl_trigger();
}

__device__ __forceinline__ void stage_qsa_q_head(uint16_t* dst, const uint16_t* __restrict__ q_idx,
                                                 int m_base, int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_tc_bm * k_score_tc_dch) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_tc_nt, 3)
qsa_score_blocks_tc_kernel(const uint16_t* __restrict__ q_idx,
                           const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                           int compress_ratio, int64_t pos0_val,
                           const int64_t* __restrict__ pos_dev, int max_blocks,
                           float* __restrict__ scores, uint32_t* __restrict__ done_ctas,
                           bool tree_mode) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[k_score_tc_q_slots][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    pdl_wait();
    if (done_ctas != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && tid < k_topk_multi_max_m) {
        done_ctas[tid] = 0u;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_first = static_cast<int>(blockIdx.x) * k_score_tc_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (tree_mode ? p0 : (p0 + m_end)) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    if (b_first >= n_blocks_max) return;

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + gid + r * 8;
        if (mi < m) {
            const int64_t nv = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
            n_blocks_r[r] = nv < max_blocks ? static_cast<int>(nv) : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

    const bool q_resident = (q_heads <= k_score_tc_q_slots);
    if (q_resident) {
        for (int h = 0; h < q_heads; ++h) {
            stage_qsa_q_head(s_q[h], q_idx, m_base, m, q_heads, h, tid);
        }
        cp_async_wait<0>();
    }

    const int grid_stride = static_cast<int>(gridDim.x) * k_score_tc_bn;
    for (int b_base = b_first; b_base < n_blocks_max; b_base += grid_stride) {
#pragma unroll
        for (int u = 0; u < (k_score_tc_bn * (k_qsa_head_dim / 16)) / k_score_tc_nt; ++u) {
            const int id = tid + u * k_score_tc_nt;
            const int r = id >> 3;
            const int c = id & 7;
            const int b = b_base + r;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (b < n_blocks_max) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
            }
            *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
                make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                           fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
            *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
                make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                           fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                           fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
        }

        float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (q_resident) {
            __syncthreads();
            for (int h = 0; h < q_heads; ++h) {
                float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
                    uint32_t qa[4];
                    ldmatrix_x4(qa, s_q[h] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                           kk * 2 + (lane >> 4)));
                    uint32_t kb[4];
                    ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                              warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                              kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
                    mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
                }
            }
        } else {
            stage_qsa_q_head(s_q[0], q_idx, m_base, m, q_heads, 0, tid);
            cp_async_wait<0>();
            __syncthreads();
            for (int h = 0; h < q_heads; ++h) {
                const int cur = h & 1;
                if (h + 1 < q_heads) {
                    stage_qsa_q_head(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
                }
                float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
                for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
                    uint32_t qa[4];
                    ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                             kk * 2 + (lane >> 4)));
                    uint32_t kb[4];
                    ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                              warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                              kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
                    mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
                }
                if (h + 1 < q_heads) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const int mi = m_base + gid + r * 8;
                const int b = b_base + warp * 16 + nt * 8 + t4 * 2 + (e & 1);
                if (b < n_blocks_r[r]) {
                    scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                        fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
                }
            }
        }

        if (b_base + grid_stride < n_blocks_max) __syncthreads();
    }
    pdl_trigger();
}

__device__ __forceinline__ void stage_qsa_q_head_64(uint16_t* dst,
                                                    const uint16_t* __restrict__ q_idx, int m_base,
                                                    int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_pf_bm * k_score_tc_dch) / k_score_pf_nt; ++u) {
        const int id = tid + u * k_score_pf_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_pf_nt, 2)
qsa_score_blocks_tc_prefill_kernel(const uint16_t* __restrict__ q_idx,
                                   const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                                   int compress_ratio, int64_t pos0_val,
                                   const int64_t* __restrict__ pos_dev, int max_blocks,
                                   float* __restrict__ scores) {
    __shared__ __align__(128) uint16_t s_k[k_score_pf_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[2][k_score_pf_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_pf_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_pf_bm;
    const int m_end = m_base + k_score_pf_bm < m ? (m_base + k_score_pf_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (p0 + m_end) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    if (b_base >= n_blocks_max) return;

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + wm * 16 + gid + r * 8;
        if (mi < m) {
            const int64_t nv = (p0 + mi + 1) / compress_ratio;
            n_blocks_r[r] = nv < max_blocks ? static_cast<int>(nv) : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

    stage_qsa_q_head_64(s_q[0], q_idx, m_base, m, q_heads, 0, tid);

#pragma unroll
    for (int u = 0; u < (k_score_pf_bn * (k_qsa_head_dim / 16)) / k_score_pf_nt; ++u) {
        const int id = tid + u * k_score_pf_nt;
        const int r = id >> 3;
        const int c = id & 7;
        const int b = b_base + r;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_blocks_max) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
        }
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
    }

    cp_async_wait<0>();
    __syncthreads();

    float total[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) {
            stage_qsa_q_head_64(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
        }
        float dot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(wm * 16 + (lane & 15),
                                                                     kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                uint32_t kb[4];
                ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                          wn * 32 + nt2 * 16 + (lane & 7) + ((lane >> 4) << 3),
                                          kk * 2 + ((lane >> 3) & 1)));
                mma_m16n8k16_bf16(dot[nt2 * 2 + 0], qa, kb[0], kb[1]);
                mma_m16n8k16_bf16(dot[nt2 * 2 + 1], qa, kb[2], kb[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
        }
        if (h + 1 < q_heads) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            const int mi = m_base + wm * 16 + gid + r * 8;
            const int b = b_base + wn * 32 + nt * 8 + t4 * 2 + (e & 1);
            if (b < n_blocks_r[r]) {
                scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                    fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
    }
}

__device__ __forceinline__ uint32_t nonneg_score_key(float val) {
    return (val > 0.0f) ? __float_as_uint(val) : 0u;
}

__device__ __forceinline__ uint64_t pack_score_block(uint32_t key, int b) {
    return (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
}

__device__ __forceinline__ int32_t unpack_block(uint64_t item) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(item));
}

template <bool k_global>
__device__ __forceinline__ uint64_t load_item_u64(const uint64_t* items, uint32_t idx) {
    return k_global ? __ldcg(items + idx) : items[idx];
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint32_t warp_suffix_sum_u32(uint32_t x, int lane) {
    uint32_t s = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane + off < 32) s += hi;
    }
    return s;
}

__device__ __forceinline__ void warp_emit_u64(bool pred, uint64_t item, uint32_t* counter,
                                              uint64_t* dst, uint32_t cap, int lane) {
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pred);
    if (bal == 0u) return;
    const int leader = __ffs(bal) - 1;
    uint32_t pos = 0u;
    if (lane == leader) pos = atomicAdd(counter, static_cast<uint32_t>(__popc(bal)));
    pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
    if (pred) {
        const uint32_t slot = pos + static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
        if (slot < cap) dst[slot] = item;
    }
}

__device__ __forceinline__ void radix_select_bin_256(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int max_bin, uint32_t prefix,
                                                     uint32_t mask, int shift, uint32_t bmask,
                                                     int tid, int warp, int lane) {
    uint32_t c = 0u;
    uint32_t s = 0u;
    if (warp < 8) {
        c = (tid <= max_bin) ? hist[tid] : 0u;
        s = warp_suffix_sum_u32(c, lane);
        if (lane == 0) warp_buf[warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t rem = meta[2];
        uint32_t acc = 0u;
        uint32_t win_w = 8u;
        for (int w = 7; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= rem) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        warp_buf[8] = win_w;
        warp_buf[9] = acc;
        if (win_w == 8u) {
            meta[0] = prefix;
            meta[1] = mask | (bmask << shift);
            meta[2] = (rem > acc) ? (rem - acc) : 0u;
        }
    }
    __syncthreads();
    if (warp == static_cast<int>(warp_buf[8])) {
        const uint32_t rem = meta[2];
        const uint32_t acc_w = warp_buf[9];
        const uint32_t s_above = s - c;
        __syncwarp();
        if (acc_w + s_above < rem && acc_w + s >= rem) {
            meta[0] = prefix | (static_cast<uint32_t>(tid) << shift);
            meta[1] = mask | (bmask << shift);
            meta[2] = rem - (acc_w + s_above);
        }
    }
    __syncthreads();
}

template <class T, bool Asc>
__device__ __forceinline__ void bitonic_sort_512(T* items, int pad_k, int tid) {
    constexpr T k_pad = Asc ? ~T{0} : T{0};
    auto shfl_xor_val = [](T v, int stride) -> T {
        if constexpr (sizeof(T) == 8) {
            return shfl_xor_u64(v, stride);
        } else {
            return __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        }
    };

    if (pad_k < 32) {
        for (int size = 2; size <= pad_k; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                if (tid < pad_k) {
                    const int j = tid ^ stride;
                    if (j > tid) {
                        const T a = items[tid];
                        const T b = items[j];
                        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
                        if ((want_asc && a > b) || (!want_asc && a < b)) {
                            items[tid] = b;
                            items[j] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    T val = (tid < pad_k) ? items[tid] : k_pad;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const T other = shfl_xor_val(val, stride);
            const bool want_min = want_asc ^ ((tid & stride) != 0);
            val = want_min ? (val < other ? val : other) : (val > other ? val : other);
        }
    }
    if (tid < pad_k) items[tid] = val;
    __syncthreads();

    for (int size = 64; size <= pad_k; size <<= 1) {
        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            if (tid < pad_k) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const T a = items[tid];
                    const T b = items[j];
                    if ((want_asc && a > b) || (!want_asc && a < b)) {
                        items[tid] = b;
                        items[j] = a;
                    }
                }
            }
            __syncthreads();
        }
        val = (tid < pad_k) ? items[tid] : k_pad;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            const T other = shfl_xor_val(val, stride);
            const bool want_min = want_asc ^ ((tid & stride) != 0);
            val = want_min ? (val < other ? val : other) : (val > other ? val : other);
        }
        if (tid < pad_k) items[tid] = val;
        __syncthreads();
    }
}

template <int BinsPerThread>
__device__ __forceinline__ void find_hist_thresh_512(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int k, int tid, int warp,
                                                     int lane) {
    static_assert(BinsPerThread == 1 || BinsPerThread == 4);
    const int base = tid * BinsPerThread;
    uint32_t hs[BinsPerThread];
    uint32_t g = 0u;
#pragma unroll
    for (int e = 0; e < BinsPerThread; ++e) {
        hs[e] = hist[base + e];
        g += hs[e];
    }
    const uint32_t wsuf = warp_suffix_sum_u32(g, lane);
    if (lane == 0) warp_buf[warp] = wsuf;
    __syncthreads();

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = 0u;
        meta[3] = 0u;
        meta[4] = 0u;
        uint32_t acc = 0u;
        uint32_t win_w = static_cast<uint32_t>(k_fused_topk_nw);
        for (int w = k_fused_topk_nw - 1; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= static_cast<uint32_t>(k)) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        meta[5] = win_w;
        meta[6] = acc;
    }
    __syncthreads();

    if (warp == static_cast<int>(meta[5])) {
        const uint32_t acc_w = meta[6];
        const uint32_t s_above = wsuf - g;
        if (acc_w + s_above < static_cast<uint32_t>(k) &&
            acc_w + wsuf >= static_cast<uint32_t>(k)) {
            uint32_t acc = acc_w + s_above;
            uint32_t tb = static_cast<uint32_t>(base);
            uint32_t eq_cnt = hs[0];
            if constexpr (BinsPerThread > 1) {
#pragma unroll
                for (int e = BinsPerThread - 1; e >= 0; --e) {
                    if (acc + hs[e] >= static_cast<uint32_t>(k)) {
                        tb = static_cast<uint32_t>(base + e);
                        eq_cnt = hs[e];
                        break;
                    }
                    acc += hs[e];
                }
            }
            meta[0] = tb;
            meta[1] = acc;
            meta[2] = eq_cnt;
            meta[3] = 0u;
            meta[4] = 0u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void radix_select_slice_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k);
        meta[3] = 0u;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (int b = lo + tid; b < hi; b += k_fused_topk_nt) {
            const uint32_t key = nonneg_score_key(__ldg(score_row + b));
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, 255, prefix, mask, shift, 0xFFu, tid, warp,
                             lane);
    }

    const uint32_t thresh = meta[0];
    for (int base = lo; base < hi; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < hi);
        const uint32_t key = valid ? nonneg_score_key(__ldg(score_row + b)) : 0u;
        warp_emit_u64(valid && (key > thresh), pack_score_block(key, b), &meta[3], top_items,
                      static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t need_eq = static_cast<uint32_t>(k) - n_gt;
    uint32_t eq_done = 0u;
    for (int base = lo; base < hi && eq_done < need_eq; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool is_eq = (b < hi && nonneg_score_key(__ldg(score_row + b)) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) warp_buf[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            const uint32_t wc = warp_buf[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        const uint32_t eq_rank = eq_done + w_off + lane_rank;
        if (is_eq && eq_rank < need_eq) top_items[n_gt + eq_rank] = pack_score_block(thresh, b);
        eq_done += chunk_total;
        __syncthreads();
    }
}

template <bool k_global, bool k_narrow_bin>
__device__ __forceinline__ void radix_select_u64_512(
    const uint64_t* items, uint32_t n_items, uint32_t tb, uint32_t n_gt, int k, uint32_t* hist,
    uint64_t* top_items, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if constexpr (k_narrow_bin) {
        if (n_gt >= static_cast<uint32_t>(k)) return;
        const uint32_t need = static_cast<uint32_t>(k) - n_gt;
        if (n_items <= need) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
                top_items[n_gt + i] = load_item_u64<k_global>(items, i);
            }
            __syncthreads();
            return;
        }
        if (tid == 0) {
            meta[0] = tb << 20;
            meta[1] = 0xFFF00000u;
            meta[2] = need;
            meta[3] = n_gt;
        }
    } else {
        if (tid == 0) {
            meta[0] = 0u;
            meta[1] = 0u;
            meta[2] = static_cast<uint32_t>(k) - n_gt;
            meta[3] = n_gt;
        }
    }
    __syncthreads();

    constexpr int k_passes = k_narrow_bin ? 3 : 4;
    constexpr int k_shifts[4] = {k_narrow_bin ? 12 : 24, k_narrow_bin ? 4 : 16,
                                 k_narrow_bin ? 0 : 8, 0};
    constexpr uint32_t k_masks[4] = {0xFFu, 0xFFu, k_narrow_bin ? 0x0Fu : 0xFFu, 0xFFu};
    constexpr int k_max_bins[4] = {255, 255, k_narrow_bin ? 15 : 255, 255};

    for (int pass = 0; pass < k_passes; ++pass) {
        const int shift = k_shifts[pass];
        const uint32_t bmask = k_masks[pass];
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if (!k_global || it != 0ULL) {
                const uint32_t hi = static_cast<uint32_t>(it >> 32);
                if ((hi & mask) == prefix) atomicAdd(&hist[(hi >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, k_max_bins[pass], prefix, mask, shift, bmask,
                             tid, warp, lane);
    }

    const uint32_t thresh_hi = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool is_gt = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) > thresh_hi);
        warp_emit_u64(is_gt, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t filled = meta[3];
    if (filled >= static_cast<uint32_t>(k)) return;

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k) - filled;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if ((!k_global || it != 0ULL) && static_cast<uint32_t>(it >> 32) == thresh_hi) {
                const uint32_t lo = static_cast<uint32_t>(it);
                if ((lo & mask) == prefix) atomicAdd(&hist[(lo >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, 255, prefix, mask, shift, 0xFFu, tid, warp,
                             lane);
    }

    const uint32_t thresh_lo = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool take = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) == thresh_hi) &&
                          (static_cast<uint32_t>(it) >= thresh_lo);
        warp_emit_u64(take, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();
}

__device__ __forceinline__ void finish_cand_eq_512(uint64_t* cand_eq, uint64_t* top_items,
                                                   uint32_t* hist, uint32_t* warp_buf,
                                                   uint32_t* meta, int k, int tid, int warp,
                                                   int lane) {
    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t n_eq = meta[4] < static_cast<uint32_t>(k_topk_smem_eq_cap)
                              ? meta[4]
                              : static_cast<uint32_t>(k_topk_smem_eq_cap);
    const uint32_t need = static_cast<uint32_t>(k) - n_gt;
    if (need == 0u) return;
    if (n_eq <= need) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_fused_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
        return;
    }
    if (n_eq <= static_cast<uint32_t>(k_fused_topk_nt)) {
        int pad_eq = 1;
        while (pad_eq < static_cast<int>(n_eq)) pad_eq <<= 1;
        if (tid >= static_cast<int>(n_eq) && tid < pad_eq) cand_eq[tid] = 0ULL;
        __syncthreads();
        bitonic_sort_512<uint64_t, false>(cand_eq, pad_eq, tid);
        if (static_cast<uint32_t>(tid) < need) {
            top_items[n_gt + static_cast<uint32_t>(tid)] = cand_eq[tid];
        }
        __syncthreads();
        return;
    }
    radix_select_u64_512<false, false>(cand_eq, n_eq, 0u, n_gt, k, hist, top_items, warp_buf, meta,
                                       tid, warp, lane);
}

__device__ __forceinline__ void emit_bin_cand_512(bool valid, uint32_t bin, uint32_t tb,
                                                  uint64_t item, uint32_t* meta,
                                                  uint64_t* top_items, uint64_t* cand_eq, int k,
                                                  int lane) {
    warp_emit_u64(valid && (bin > tb), item, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    warp_emit_u64(valid && (bin == tb), item, &meta[4], cand_eq,
                  static_cast<uint32_t>(k_topk_smem_eq_cap), lane);
}

__device__ __forceinline__ void select_slice_unsorted_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint64_t* cand_eq, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }

    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int lo4 = aligned4 ? ((lo + 3) & ~3) : hi;
    const int hi4 = aligned4 ? (hi & ~3) : hi;
    const int head_end = (lo4 < hi) ? lo4 : hi;

    float lmax = 0.0f;
    for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
        lmax = fmaxf(lmax, __ldg(score_row + b));
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
            const float4 v = __ldg(row4 + i);
            lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
            lmax = fmaxf(lmax, __ldg(score_row + b));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) warp_buf[warp] = __float_as_uint(lmax);
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            gm = fmaxf(gm, __uint_as_float(warp_buf[w]));
        }
        meta[6] = __float_as_uint(gm > 0.0f ? (2046.0f / gm) : 0.0f);
    }
    __syncthreads();

    const float scale = __uint_as_float(meta[6]);
    if (scale <= 0.0f) {
        if (tid < k) {
            const int b = lo + tid;
            top_items[tid] = (b < hi) ? pack_score_block(0u, b) : 0ULL;
        }
        __syncthreads();
        return;
    }

    auto lin_bin = [&](float val) -> uint32_t {
        if (val <= 0.0f) return 0u;
        const int b = __float2int_rz(val * scale);
        return static_cast<uint32_t>(b < 1 ? 1 : (b > 2047 ? 2047 : b));
    };

    uint32_t zero_cnt = 0u;
    auto hist_add = [&](float val) {
        const uint32_t bin = lin_bin(val);
        if (bin != 0u) atomicAdd(&hist[bin], 1u);
        else ++zero_cnt;
    };
    for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
        hist_add(__ldg(score_row + b));
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
            const float4 v = __ldg(row4 + i);
            hist_add(v.x);
            hist_add(v.y);
            hist_add(v.z);
            hist_add(v.w);
        }
        for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
            hist_add(__ldg(score_row + b));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<4>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_slice_512(score_row, lo, hi, k, hist, top_items, warp_buf, meta, tid, warp,
                               lane);
        return;
    }

    auto emit_val = [&](float val, int b, bool valid) {
        const uint32_t key = valid ? nonneg_score_key(val) : 0u;
        const uint32_t bin = valid ? lin_bin(val) : 0u;
        emit_bin_cand_512(valid, bin, tb, pack_score_block(key, b), meta, top_items, cand_eq, k,
                          lane);
    };

    for (int base = lo; base < head_end; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < head_end);
        emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int base = 0; base < vec_iters; base += k_fused_topk_nt) {
            const int i = base + tid;
            const bool valid = (i < vec_iters);
            const float4 v = valid ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int b0 = lo4 + (i << 2);
            emit_val(v.x, b0, valid);
            emit_val(v.y, b0 + 1, valid);
            emit_val(v.z, b0 + 2, valid);
            emit_val(v.w, b0 + 3, valid);
        }
        for (int base = hi4; base < hi; base += k_fused_topk_nt) {
            const int b = base + tid;
            const bool valid = (b < hi);
            emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
        }
    }
    __syncthreads();
    finish_cand_eq_512(cand_eq, top_items, hist, warp_buf, meta, k, tid, warp, lane);
}

__device__ __forceinline__ void finalize_topk_out_512(uint64_t* top_items, uint32_t* blk_scratch,
                                                      int32_t* out_row, int k, int top_blocks,
                                                      bool sort_output, int tid) {
    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;
    if (sort_output) {
        if (tid >= k && tid < pad_k) top_items[tid] = 0ULL;
        __syncthreads();
        bitonic_sort_512<uint64_t, false>(top_items, pad_k, tid);
        if (tid < top_blocks) out_row[tid] = unpack_block(top_items[tid]);
        return;
    }
    if (tid < pad_k) {
        blk_scratch[tid] =
            (tid < k) ? static_cast<uint32_t>(unpack_block(top_items[tid])) : 0xFFFFFFFFu;
    }
    __syncthreads();
    bitonic_sort_512<uint32_t, true>(blk_scratch, pad_k, tid);
    if (tid < top_blocks) out_row[tid] = static_cast<int32_t>(blk_scratch[tid]);
}

__device__ __forceinline__ bool select_small_512(const float* __restrict__ score_row, int n_blocks,
                                                 int k, int top_blocks, bool sort_output,
                                                 int32_t* __restrict__ out_row, uint32_t* hist,
                                                 uint64_t* top_items, uint64_t* cand_eq,
                                                 uint32_t* warp_buf, uint32_t* meta, int tid,
                                                 int warp, int lane) {
    hist[tid] = 0u;

    const int b_base = tid * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float lmax = 0.0f;
    if (b_base + 3 < n_blocks && (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u) {
        const float4 f4 = __ldg(reinterpret_cast<const float4*>(score_row + b_base));
        v[0] = f4.x;
        v[1] = f4.y;
        v[2] = f4.z;
        v[3] = f4.w;
        lmax = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b_base + u;
            if (b < n_blocks) {
                const float val = __ldg(score_row + b);
                v[u] = val;
                lmax = fmaxf(lmax, val);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) warp_buf[warp] = __float_as_uint(lmax);
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            gm = fmaxf(gm, __uint_as_float(warp_buf[w]));
        }
        meta[6] = __float_as_uint(gm > 0.0f ? (510.0f / gm) : 0.0f);
    }
    __syncthreads();

    const float scale = __uint_as_float(meta[6]);
    if (scale <= 0.0f) {
        if (!sort_output) {
            if (tid < top_blocks) out_row[tid] = (tid < k) ? tid : -1;
            return true;
        }
        if (tid < k) top_items[tid] = pack_score_block(0u, tid);
        __syncthreads();
        return false;
    }

    auto lin_bin = [&](float val) -> uint32_t {
        if (val <= 0.0f) return 0u;
        const int b = __float2int_rz(val * scale);
        return static_cast<uint32_t>(b < 1 ? 1 : (b > 511 ? 511 : b));
    };

    uint32_t zero_cnt = 0u;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int b = b_base + u;
        if (b < n_blocks) {
            const uint32_t bin = lin_bin(v[u]);
            if (bin != 0u) atomicAdd(&hist[bin], 1u);
            else ++zero_cnt;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<1>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];

    if (!sort_output && meta[2] <= static_cast<uint32_t>(k_fused_topk_nt)) {
        const uint32_t n_gt = meta[1];
        const uint32_t n_eq_tot = meta[2];
        const uint32_t need = static_cast<uint32_t>(k) - n_gt;
        uint64_t thresh_item = 0ULL;
        if (n_eq_tot > need) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = b_base + u;
                const bool valid = (b < n_blocks);
                const uint32_t bin = valid ? lin_bin(v[u]) : 0u;
                const uint32_t key = valid ? nonneg_score_key(v[u]) : 0u;
                warp_emit_u64(valid && (bin == tb), pack_score_block(key, b), &meta[4], cand_eq,
                              static_cast<uint32_t>(k_fused_topk_nt), lane);
            }
            __syncthreads();
            int pad_eq = 1;
            while (pad_eq < static_cast<int>(n_eq_tot)) pad_eq <<= 1;
            if (tid >= static_cast<int>(n_eq_tot) && tid < pad_eq) cand_eq[tid] = 0ULL;
            __syncthreads();
            bitonic_sort_512<uint64_t, false>(cand_eq, pad_eq, tid);
            thresh_item = cand_eq[need - 1u];
        }

        bool take[4];
        uint32_t cnt = 0u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b_base + u;
            const bool valid = (b < n_blocks);
            bool t = false;
            if (valid) {
                const uint32_t bin = lin_bin(v[u]);
                if (bin > tb) {
                    t = true;
                } else if (bin == tb) {
                    t = (n_eq_tot <= need) ||
                        (pack_score_block(nonneg_score_key(v[u]), b) >= thresh_item);
                }
            }
            take[u] = t;
            cnt += t ? 1u : 0u;
        }

        uint32_t wscan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t lo = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
            if (lane >= off) wscan += lo;
        }
        if (lane == 31) warp_buf[warp] = wscan;
        __syncthreads();

        if (warp == 0) {
            const uint32_t my_wt = (lane < k_fused_topk_nw) ? warp_buf[lane] : 0u;
            uint32_t wt = my_wt;
#pragma unroll
            for (int off = 1; off < k_fused_topk_nw; off <<= 1) {
                const uint32_t lo = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += lo;
            }
            if (lane < k_fused_topk_nw) warp_buf[lane] = wt - my_wt;
        }
        __syncthreads();

        uint32_t dst = warp_buf[warp] + (wscan - cnt);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (take[u] && dst < static_cast<uint32_t>(top_blocks)) {
                out_row[dst++] = b_base + u;
            }
        }
        return true;
    }

#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int b = b_base + u;
        const bool valid = (b < n_blocks);
        const uint32_t key = valid ? nonneg_score_key(v[u]) : 0u;
        const uint32_t bin = valid ? lin_bin(v[u]) : 0u;
        emit_bin_cand_512(valid, bin, tb, pack_score_block(key, b), meta, top_items, cand_eq, k,
                          lane);
    }
    __syncthreads();
    finish_cand_eq_512(cand_eq, top_items, hist, warp_buf, meta, k, tid, warp, lane);
    return false;
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_topk_fused_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                             int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                             char* __restrict__ aux_base, uint32_t* __restrict__ done_ctas,
                             int32_t* __restrict__ selected_blocks,
                             int32_t* __restrict__ selected_counts, bool tree_mode,
                             bool sort_output) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    const int eff_parts =
        (n_blocks <= k_fused_part_min_blocks || parts <= 1 || aux_base == nullptr ||
         done_ctas == nullptr)
            ? 1
            : min(parts,
                  max(2, __float2int_rn(sqrtf(static_cast<float>(n_blocks) * (1.0f / 512.0f)))));
    if (p >= eff_parts) return;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    if (eff_parts == 1) {
        if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
        if (k <= 0) {
            if (tid < top_blocks) out_row[tid] = -1;
            return;
        }
        if (n_blocks <= top_blocks) {
            if (!sort_output) {
                if (tid < top_blocks) out_row[tid] = (tid < k) ? tid : -1;
                return;
            }
            int pad_k = 1;
            while (pad_k < k) pad_k <<= 1;
            if (tid < pad_k) {
                top_items[tid] =
                    (tid < n_blocks)
                        ? pack_score_block(nonneg_score_key(__ldg(score_row + tid)), tid)
                        : 0ULL;
            }
            __syncthreads();
            bitonic_sort_512<uint64_t, false>(top_items, pad_k, tid);
            if (tid < top_blocks) out_row[tid] = (tid < k) ? unpack_block(top_items[tid]) : -1;
            return;
        }
        if (n_blocks <= 4 * k_fused_topk_nt) {
            if (select_small_512(score_row, n_blocks, k, top_blocks, sort_output, out_row, hist,
                                 top_items, cand_eq, warp_buf, meta, tid, warp, lane)) {
                return;
            }
        } else {
            select_slice_unsorted_512(score_row, 0, n_blocks, k, hist, top_items, cand_eq, warp_buf,
                                      meta, tid, warp, lane);
        }
        finalize_topk_out_512(top_items, hist, out_row, k, top_blocks, sort_output, tid);
        __syncthreads();
        pdl_trigger();
        return;
    }

    const int chunk = (n_blocks + eff_parts - 1) / eff_parts;
    const int lo = p * chunk;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;
    const int len = (hi > lo) ? (hi - lo) : 0;

    auto* const row_parts = reinterpret_cast<uint64_t*>(
        aux_base + static_cast<std::size_t>(mi) * k_fused_aux_bytes_per_row);
    uint64_t* const my_part = row_parts + static_cast<std::size_t>(p) * k;

    if (len <= k) {
        if (tid < k) {
            const uint64_t it =
                (tid < len)
                    ? pack_score_block(nonneg_score_key(__ldg(score_row + lo + tid)), lo + tid)
                    : 0ULL;
            __stcg(my_part + tid, it);
        }
    } else {
        select_slice_unsorted_512(score_row, lo, hi, k, hist, top_items, cand_eq, warp_buf, meta,
                                  tid, warp, lane);
        if (tid < k) __stcg(my_part + tid, top_items[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        // GPU-scope acq_rel orders all __stcg writes to row_parts before the final CTA's __ldcg merge.
        const uint32_t done = atomic_add_acq_rel(&done_ctas[mi], 1u);
        meta[7] = (done + 1u == static_cast<uint32_t>(eff_parts)) ? 1u : 0u;
    }
    __syncthreads();
    if (meta[7] == 0u) return;

    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
    const int total_cands = eff_parts * k;

#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < total_cands; i += k_fused_topk_nt) {
        const uint64_t it = __ldcg(row_parts + i);
        if (it != 0ULL) atomicAdd(&hist[(static_cast<uint32_t>(it >> 52)) & 0x7FFu], 1u);
    }
    __syncthreads();

    find_hist_thresh_512<4>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_u64_512<true, false>(row_parts, static_cast<uint32_t>(total_cands), 0u, 0u, k,
                                          hist, top_items, warp_buf, meta, tid, warp, lane);
    } else {
        for (int base = 0; base < total_cands; base += k_fused_topk_nt) {
            const int i = base + tid;
            const uint64_t it = (i < total_cands) ? __ldcg(row_parts + i) : 0ULL;
            emit_bin_cand_512(it != 0ULL, (static_cast<uint32_t>(it >> 52)) & 0x7FFu, tb, it, meta,
                              top_items, cand_eq, k, lane);
        }
        __syncthreads();
        const uint32_t n_eq = meta[4] < static_cast<uint32_t>(k_topk_smem_eq_cap)
                                  ? meta[4]
                                  : static_cast<uint32_t>(k_topk_smem_eq_cap);
        radix_select_u64_512<false, true>(cand_eq, n_eq, tb, meta[3], k, hist, top_items,
                                          warp_buf, meta, tid, warp, lane);
    }

    finalize_topk_out_512(top_items, hist, out_row, k, top_blocks, sort_output, tid);
    __syncthreads();
    pdl_trigger();
}

}  // namespace

void qsa_index_append(const QsaIndexAppend& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_append: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append: invalid rope_theta");
    SEPPIA_CHECK(args.k_raw != nullptr && args.k_raw_tail != nullptr && args.k_pool_fp8 != nullptr,
                 "qsa_index_append: null pointer");

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        args.pos_dev != nullptr
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (max_new_blocks > 0 && max_new_blocks <= k_append_nw) {
        qsa_append_blocks_kernel<true><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.norm_eps,
            args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.tokens, args.pos0,
            args.pos_dev, args.k_raw_tail, args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (max_new_blocks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_kernel<false><<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.norm_eps,
            args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.tokens, args.pos0,
            args.pos_dev, args.k_raw_tail, args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }

    qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                          args.compress_ratio, args.tokens, args.pos0, args.pos_dev,
                                          args.k_raw_tail);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_index_append_batch(const QsaIndexAppendBatch& args, Stream stream) {
    if (args.tokens <= 0 || args.layers <= 0) return;
    SEPPIA_CHECK(args.layers <= kv::k_max_full_visits,
                 "qsa_index_append_batch: layer count exceeds k_max_full_visits");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_append_batch: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append_batch: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append_batch: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append_batch: invalid rope_theta");
    for (int f = 0; f < args.layers; ++f) {
        SEPPIA_CHECK(args.k_raw[f] != nullptr && args.k_raw_tail[f] != nullptr &&
                         args.k_pool_fp8[f] != nullptr,
                     "qsa_index_append_batch: null layer pointer");
    }

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        args.pos_dev != nullptr
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (max_new_blocks > 0 && max_new_blocks <= k_append_nw) {
        const dim3 grid(1u, static_cast<unsigned>(args.layers));
        qsa_append_blocks_batch_kernel<true><<<grid, k_append_nt, 0, s>>>(
            args, neg_2_log_theta_over_d);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (max_new_blocks > 0) {
        const dim3 grid(static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw),
                        static_cast<unsigned>(args.layers));
        qsa_append_blocks_batch_kernel<false><<<grid, k_append_nt, 0, s>>>(
            args, neg_2_log_theta_over_d);
        CUDA_CHECK(cudaGetLastError());
    }
    qsa_save_tail_batch_kernel<<<static_cast<unsigned>(args.layers), 32, 0, s>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void gqa_pack_and_index_append(const GqaPackKv& pack, const QsaIndexAppend& append, Stream stream) {
    const int64_t max_new_blocks =
        append.pos_dev != nullptr
            ? (static_cast<int64_t>(append.tokens + append.compress_ratio - 1) /
                   append.compress_ratio +
               1)
            : ((append.pos0 + append.tokens) / append.compress_ratio -
               append.pos0 / append.compress_ratio);
    const bool is_sealed_pack = kv::is_sealed(pack.format);
    bool seal_no_blocks = false;
    if (is_sealed_pack) {
        if (pack.pos_dev != nullptr) {
            seal_no_blocks = true;
        } else {
            const int64_t n_end = pack.pos0 + pack.tokens;
            const int64_t earliest = std::max<int64_t>(k_seal_sink, pack.pos0 - k_seal_delta);
            const int64_t b_start = earliest / k_seal_blk;
            const int64_t seal_hi =
                std::max<int64_t>(k_seal_sink, n_end - k_seal_delta + k_seal_blk - 1);
            const int64_t b_end = seal_hi / k_seal_blk;
            seal_no_blocks = (b_end <= b_start);
        }
    }
    const bool kv_ptrs_ok =
        is_sealed_pack
            ? (seal_no_blocks && pack.k_sink != nullptr && pack.v_sink != nullptr &&
               pack.k_win != nullptr && pack.v_win != nullptr)
            : ((pack.format == kv::Format::bf16 || pack.format == kv::Format::fp8) &&
               pack.k_cache != nullptr && pack.v_cache != nullptr);
    const bool can_fuse =
        kv_ptrs_ok && pack.tokens > 0 && pack.tokens == append.tokens && pack.pos0 == append.pos0 &&
        pack.pos_dev == append.pos_dev && pack.shape.head_dim == k_gqa_head_dim &&
        append.head_dim == k_qsa_head_dim && append.compress_ratio >= 1 &&
        append.compress_ratio <= 16 && append.rotary_dim >= 0 &&
        append.rotary_dim <= append.head_dim && (append.rotary_dim % 2) == 0 &&
        (append.rotary_dim == 0 || append.rope_theta > 1.0f) && pack.k != nullptr &&
        pack.v != nullptr && append.k_raw != nullptr && append.k_raw_tail != nullptr &&
        append.k_pool_fp8 != nullptr && max_new_blocks <= k_append_nw && pack.tokens <= 16;
    if (!can_fuse) {
        gqa_pack_kv(pack, stream);
        qsa_index_append(append, stream);
        return;
    }
    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        append.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(append.rope_theta)) /
                                 static_cast<double>(append.rotary_dim))
            : 0.0f;
    if (is_sealed_pack) {
        gqa_pack_and_index_append_kernel<PackAppendKind::seal><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, nullptr, nullptr, static_cast<uint16_t*>(pack.k_sink),
            static_cast<uint16_t*>(pack.v_sink), static_cast<uint16_t*>(pack.k_win),
            static_cast<uint16_t*>(pack.v_win), static_cast<const uint16_t*>(append.k_raw),
            append.k_norm_weight, append.norm_eps, append.rotary_dim, neg_2_log_theta_over_d,
            append.compress_ratio, append.tokens, append.pos0, append.pos_dev, append.k_raw_tail,
            append.k_pool_fp8);
    } else if (pack.format == kv::Format::fp8) {
        gqa_pack_and_index_append_kernel<PackAppendKind::fp8><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, pack.k_cache, pack.v_cache, nullptr, nullptr, nullptr, nullptr,
            static_cast<const uint16_t*>(append.k_raw), append.k_norm_weight, append.norm_eps,
            append.rotary_dim, neg_2_log_theta_over_d, append.compress_ratio, append.tokens,
            append.pos0, append.pos_dev, append.k_raw_tail, append.k_pool_fp8);
    } else {
        gqa_pack_and_index_append_kernel<PackAppendKind::bf16><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, pack.k_cache, pack.v_cache, nullptr, nullptr, nullptr, nullptr,
            static_cast<const uint16_t*>(append.k_raw), append.k_norm_weight, append.norm_eps,
            append.rotary_dim, neg_2_log_theta_over_d, append.compress_ratio, append.tokens,
            append.pos0, append.pos_dev, append.k_raw_tail, append.k_pool_fp8);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept {
    if (max_m <= 0 || max_blocks <= 0) return 0;
    const std::size_t score_b =
        static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    if (max_blocks <= k_fused_part_min_blocks) return score_b;
    const std::size_t aligned_score_b = (score_b + 127u) & ~std::size_t{127};
    const int aux_rows = std::min(max_m, k_topk_multi_max_m);
    return aligned_score_b + static_cast<std::size_t>(aux_rows) * k_fused_aux_bytes_per_row +
           k_fused_done_bytes;
}

void qsa_index_select(const QsaIndexSelect& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_index_select: invalid m");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_select: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select: top_blocks exceeds limit");
    SEPPIA_CHECK(args.q_idx != nullptr && args.k_pool_fp8 != nullptr &&
                     args.selected_blocks != nullptr,
                 "qsa_index_select: null pointer");

    const int max_blocks =
        args.max_blocks > 0
            ? args.max_blocks
            : static_cast<int>((args.pos0 + args.m) / args.compress_ratio);
    const std::size_t score_bytes =
        static_cast<std::size_t>(args.m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
    const std::size_t need = qsa_index_select_scratch_bytes(args.m, max_blocks);
    SEPPIA_CHECK(max_blocks == 0 || (args.scratch != nullptr && args.scratch_bytes >= score_bytes),
                 "qsa_index_select: insufficient scratch");

    auto s = static_cast<cudaStream_t>(stream);
    auto* const scores = static_cast<float*>(args.scratch);
    const int grid_blocks =
        args.pos_dev != nullptr
            ? max_blocks
            : std::min<int>(max_blocks,
                            static_cast<int>((args.pos0 + args.m) / args.compress_ratio));

    const bool has_fused_aux =
        (args.m <= k_topk_multi_max_m && grid_blocks > k_fused_part_min_blocks &&
         args.scratch_bytes >= need);
    const std::size_t aux_off = (score_bytes + 127u) & ~std::size_t{127};
    char* const fused_aux_base =
        has_fused_aux ? (static_cast<char*>(args.scratch) + aux_off) : nullptr;
    uint32_t* const fused_done_ctas =
        has_fused_aux
            ? reinterpret_cast<uint32_t*>(
                  fused_aux_base + static_cast<std::size_t>(args.m) * k_fused_aux_bytes_per_row)
            : nullptr;

    if (grid_blocks > 0) {
        if (args.m >= k_score_pf_min_m) {
            const int grid_y = (args.m + k_score_pf_bm - 1) / k_score_pf_bm;
            const int raw_x = (grid_blocks + k_score_pf_bn - 1) / k_score_pf_bn;
            const dim3 grid(static_cast<unsigned>(raw_x), static_cast<unsigned>(grid_y));
            qsa_score_blocks_tc_prefill_kernel<<<grid, k_score_pf_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
            CUDA_CHECK(cudaGetLastError());
        } else if (args.m >= k_score_tc_min_m) {
            const int grid_y = (args.m + k_score_tc_bm - 1) / k_score_tc_bm;
            const int raw_x = (grid_blocks + k_score_tc_bn - 1) / k_score_tc_bn;
            const int x_blocks =
                (grid_y == 1) ? std::min(raw_x, k_score_tc_max_x_decode) : raw_x;
            const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(grid_y));
            CUDA_CHECK(pdl_launch(
                qsa_score_blocks_tc_kernel, grid, dim3(k_score_tc_nt), 0, s, args.use_pdl,
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, fused_done_ctas,
                args.tree_mode));
        } else {
            const int raw_x = (grid_blocks + k_score_blocks_per_cta - 1) / k_score_blocks_per_cta;
            const dim3 grid(static_cast<unsigned>(std::min(raw_x, k_score_max_x_ctas)),
                            static_cast<unsigned>(args.m));
            CUDA_CHECK(pdl_launch(
                qsa_score_blocks_kernel, grid, dim3(k_score_nt), 0, s, args.use_pdl,
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, fused_done_ctas,
                args.tree_mode));
        }
    }

    const int parts =
        has_fused_aux
            ? std::clamp(static_cast<int>(
                             std::lround(std::sqrt(static_cast<double>(grid_blocks) / 512.0))),
                         2, k_fused_max_parts)
            : 1;
    const dim3 fgrid(static_cast<unsigned>(parts), static_cast<unsigned>(args.m));
    CUDA_CHECK(pdl_launch(
        qsa_select_topk_fused_kernel, fgrid, dim3(k_fused_topk_nt), 0, s, args.use_pdl, scores,
        args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, fused_aux_base,
        fused_done_ctas, args.selected_blocks, args.selected_counts, args.tree_mode,
        args.sort_output));
}

}  // namespace seppia::kernels::attn
