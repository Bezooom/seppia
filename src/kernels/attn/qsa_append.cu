#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_append_nw = 4;
constexpr int k_append_nt = k_append_nw * 32;

__device__ __forceinline__ int64_t qsa_map_tok64(const int32_t* __restrict__ bt, int max_pages,
                                                 int64_t tok) {
    if (bt == nullptr) return tok;
    const int lp = static_cast<int>(tok >> 4);
    const int pp = (lp >= 0 && lp < max_pages) ? __ldg(bt + lp) : 0;
    return (static_cast<int64_t>(pp) << 4) | (tok & 15);
}

__device__ __forceinline__ void qsa_apply_k_norm(float (&mu)[4],
                                                 const float* __restrict__ k_norm_weight,
                                                 const float* __restrict__ k_norm_bias,
                                                 float norm_eps, int lane) {
    if (k_norm_bias != nullptr) {
        const float mean = warp_reduce_sum(mu[0] + mu[1] + mu[2] + mu[3]) *
                           (1.0f / static_cast<float>(k_qsa_head_dim));
        const float d0 = mu[0] - mean;
        const float d1 = mu[1] - mean;
        const float d2 = mu[2] - mean;
        const float d3 = mu[3] - mean;
        const float var = warp_reduce_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))));
        const float rs = rsqrtf(fmaf(var, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = (k_norm_weight != nullptr)
                             ? *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane)
                             : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 b = *reinterpret_cast<const float4*>(k_norm_bias + 4 * lane);
        mu[0] = __bfloat162float(__float2bfloat16(fmaf(d0 * rs, w.x, b.x)));
        mu[1] = __bfloat162float(__float2bfloat16(fmaf(d1 * rs, w.y, b.y)));
        mu[2] = __bfloat162float(__float2bfloat16(fmaf(d2 * rs, w.z, b.z)));
        mu[3] = __bfloat162float(__float2bfloat16(fmaf(d3 * rs, w.w, b.w)));
        return;
    }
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
}

__device__ __forceinline__ void qsa_append_one_block(
    const uint16_t* __restrict__ k_raw, const float* __restrict__ k_norm_weight,
    const float* __restrict__ k_norm_bias, float norm_eps, int rotary_dim,
    float neg_2_log_theta_over_d, int compress_ratio, int64_t p0, int64_t b,
    const float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8, float* s_vec_w,
    int lane, const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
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

    qsa_apply_k_norm(mu, k_norm_weight, k_norm_bias, norm_eps, lane);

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

    int64_t phys_b = b;
    if (block_table != nullptr) {
        const int blocks_per_page = k_kv_page_tokens / compress_ratio;
        const int bpp_shift = __ffs(blocks_per_page) - 1;
        const int lp = static_cast<int>(b >> bpp_shift);
        if (lp < 0 || lp >= max_pages) return;
        const int pp = __ldg(block_table + lp);
        if (pp < 0) return;
        phys_b = (static_cast<int64_t>(pp) << bpp_shift) | (b & (blocks_per_page - 1));
    }
    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(phys_b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__device__ __forceinline__ void qsa_save_tail_warp(const uint16_t* __restrict__ k_raw,
                                                   int compress_ratio, int tokens, int64_t p0,
                                                   float* __restrict__ k_raw_tail, int lane,
                                                   const int8_t* __restrict__ path = nullptr) {
    if (compress_ratio <= 1 || k_raw_tail == nullptr) return;
    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        const int dt = static_cast<int>(t - p0);
        const int row_off = path != nullptr ? static_cast<int>(path[dt]) : dt;
        float v[4];
        load_bf16x4(k_raw + static_cast<std::size_t>(row_off) * k_qsa_head_dim + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

template <bool SaveTail>
__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_kernel(const uint16_t* __restrict__ k_raw,
                         const float* __restrict__ k_norm_weight,
                         const float* __restrict__ k_norm_bias, float norm_eps, int rotary_dim,
                         float neg_2_log_theta_over_d, int compress_ratio, int tokens,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         const int32_t* __restrict__ block_table, int max_pages,
                         float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b < b_end) {
        qsa_append_one_block(k_raw, k_norm_weight, k_norm_bias, norm_eps, rotary_dim,
                             neg_2_log_theta_over_d, compress_ratio, p0, b, k_raw_tail, k_pool_fp8,
                             s_vec[warp], lane, block_table, max_pages);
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

    const int tokens = args.tokens_dev != nullptr ? *args.tokens_dev : args.tokens;
    if (tokens <= 0) return;

    const int f = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    const auto* k_raw = static_cast<const uint16_t*>(args.k_raw[f]);
    const float* k_norm_weight = args.k_norm_weight[f];
    const float* k_norm_bias = args.k_norm_bias[f];
    float* k_raw_tail = args.k_raw_tail[f];
    uint8_t* k_pool_fp8 = args.k_pool_fp8[f];

    const int64_t b_start = p0 / args.compress_ratio;
    const int64_t b_end = (p0 + tokens) / args.compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b < b_end) {
        qsa_append_one_block(k_raw, k_norm_weight, k_norm_bias, args.norm_eps, args.rotary_dim,
                             neg_2_log_theta_over_d, args.compress_ratio, p0, b, k_raw_tail,
                             k_pool_fp8, s_vec[warp], lane, args.block_table, args.max_pages);
    }
    if constexpr (SaveTail) {
        __syncthreads();
        if (warp == 0) qsa_save_tail_warp(k_raw, args.compress_ratio, tokens, p0, k_raw_tail, lane);
    }
}

__global__ void __launch_bounds__(32)
qsa_save_tail_batch_kernel(QsaIndexAppendBatch args) {
    const int tokens = args.tokens_dev != nullptr ? *args.tokens_dev : args.tokens;
    if (tokens <= 0) return;
    const int f = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = args.pos_dev != nullptr ? *args.pos_dev : args.pos0;
    qsa_save_tail_warp(static_cast<const uint16_t*>(args.k_raw[f]), args.compress_ratio, tokens, p0,
                       args.k_raw_tail[f], lane);
}

enum class PackAppendKind : int { bf16 = 0, fp8 = 1, int8 = 2, seal = 3 };

template <PackAppendKind Kind>
__global__ void __launch_bounds__(k_append_nt, 2)
gqa_pack_and_index_append_kernel(const uint16_t* __restrict__ k_src,
                                 const uint16_t* __restrict__ v_src, int kv_heads,
                                 void* __restrict__ k_dst_raw, void* __restrict__ v_dst_raw,
                                 void* __restrict__ aux_dst_raw, uint16_t* __restrict__ k_sink,
                                 uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                                 uint16_t* __restrict__ v_win,
                                 const uint16_t* __restrict__ k_idx_raw,
                                 const float* __restrict__ k_norm_weight,
                                 const float* __restrict__ k_norm_bias, float norm_eps,
                                 int rotary_dim, float neg_2_log_theta_over_d, int compress_ratio,
                                 int tokens, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                                 const int32_t* __restrict__ block_table, int max_pages,
                                 float* __restrict__ k_raw_tail,
                                 uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;

    if constexpr (Kind == PackAppendKind::seal) {
        (void)k_dst_raw;
        (void)v_dst_raw;
        (void)aux_dst_raw;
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
            const int64_t ptok = qsa_map_tok64(block_table, max_pages, p0 + tok);
            const std::size_t src_off =
                (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_head_dim;
            const std::size_t dst_tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
            const std::size_t dst_off = dst_tok_h * k_gqa_head_dim;
            if constexpr (Kind == PackAppendKind::fp8) {
                auto* const k_dst = static_cast<uint8_t*>(k_dst_raw) + dst_off;
                auto* const v_dst = static_cast<uint8_t*>(v_dst_raw) + dst_off;
                auto* const aux_dst = static_cast<float2*>(aux_dst_raw) + dst_tok_h;
                gqa_fp8_pack_warp_token(k_src + src_off, v_src + src_off, lane, k_dst, v_dst,
                                        aux_dst);
            } else if constexpr (Kind == PackAppendKind::int8) {
                auto* const k_dst = static_cast<int8_t*>(k_dst_raw) + dst_off;
                auto* const v_dst = static_cast<int8_t*>(v_dst_raw) + dst_off;
                auto* const aux_dst =
                    static_cast<uint16_t*>(aux_dst_raw) + dst_tok_h * (2 * k_gqa_i8_groups);
                gqa_i8_pack_warp_token(k_src + src_off, v_src + src_off, lane, k_dst, v_dst,
                                       aux_dst);
            } else {
                (void)aux_dst_raw;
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
    for (int64_t b = b_start + warp; b < b_end; b += k_append_nw) {
        qsa_append_one_block(k_idx_raw, k_norm_weight, k_norm_bias, norm_eps, rotary_dim,
                             neg_2_log_theta_over_d, compress_ratio, p0, b, k_raw_tail, k_pool_fp8,
                             s_vec[warp], lane, block_table, max_pages);
    }
    if (compress_ratio > 1 && k_raw_tail != nullptr) {
        __syncthreads();
        if (warp == 0) qsa_save_tail_warp(k_idx_raw, compress_ratio, tokens, p0, k_raw_tail, lane);
    }
}

__device__ __forceinline__ void qsa_append_one_block_paged(
    const uint16_t* __restrict__ k_raw, const float* __restrict__ k_norm_weight,
    const float* __restrict__ k_norm_bias, float norm_eps, int rotary_dim,
    float neg_2_log_theta_over_d, int compress_ratio, int64_t p0, int64_t b,
    const int32_t* __restrict__ block_table, int max_pages, const float* __restrict__ k_raw_tail,
    uint8_t* __restrict__ k_pool_fp8, float* s_vec_w, int lane,
    const int8_t* __restrict__ path = nullptr) {
    const int blocks_per_page = k_kv_page_tokens / compress_ratio;
    const int bpp_shift = __ffs(blocks_per_page) - 1;
    const int lp = static_cast<int>(b >> bpp_shift);
    if (lp < 0 || lp >= max_pages) return;
    if (block_table[lp] < 0) return;

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int slot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<int64_t>(slot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            const int dt = static_cast<int>(t - p0);
            const int row_off = path != nullptr ? static_cast<int>(path[dt]) : dt;
            float v[4];
            load_bf16x4(k_raw + static_cast<int64_t>(row_off) * k_qsa_head_dim + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    qsa_apply_k_norm(mu, k_norm_weight, k_norm_bias, norm_eps, lane);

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

    const int phys_page = block_table[lp];
    const int64_t phys_b =
        (static_cast<int64_t>(phys_page) << bpp_shift) + (b & (blocks_per_page - 1));
    *reinterpret_cast<uint32_t*>(k_pool_fp8 + phys_b * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

template <bool SaveTail>
__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_paged_kernel(const uint16_t* __restrict__ k_raw,
                               const float* __restrict__ k_norm_weight,
                               const float* __restrict__ k_norm_bias, float norm_eps,
                               int rotary_dim, float neg_2_log_theta_over_d, int compress_ratio,
                               int tokens, int64_t pos0, const int32_t* __restrict__ block_table,
                               int max_pages, float* __restrict__ k_raw_tail,
                               uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t b_start = pos0 / compress_ratio;
    const int64_t b_end = (pos0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b < b_end) {
        qsa_append_one_block_paged(k_raw, k_norm_weight, k_norm_bias, norm_eps, rotary_dim,
                                   neg_2_log_theta_over_d, compress_ratio, pos0, b, block_table,
                                   max_pages, k_raw_tail, k_pool_fp8, s_vec[warp], lane);
    }
    if constexpr (SaveTail) {
        __syncthreads();
        if (warp == 0) qsa_save_tail_warp(k_raw, compress_ratio, tokens, pos0, k_raw_tail, lane);
    }
}

__global__ void __launch_bounds__(k_append_nt, 4)
qsa_append_slots_kernel(QsaIndexAppendSlots args, float neg_2_log_theta_over_d,
                        uint32_t zero_opaque) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int f = static_cast<int>(blockIdx.x);
    const int b_slot = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    pdl_wait_fenced(zero_opaque);
    const SlotInput s = args.slots_dev[b_slot];
    const int acc =
        (s.slot_id >= 0)
            ? (args.slot_accepted_dev ? args.slot_accepted_dev[b_slot] : (1 + s.draft_tokens))
            : 0;
    if (s.slot_id < 0 || acc <= 0 || acc > 1 + s.draft_tokens) {
        pdl_launch_dependents();
        return;
    }

    const int8_t* const path =
        args.slot_commits_dev != nullptr ? args.slot_commits_dev[b_slot].path : nullptr;
    const int64_t p0 = s.seq_tokens;
    const int64_t b_start = p0 / args.compress_ratio;
    const int64_t b_end = (p0 + acc) / args.compress_ratio;
    const auto* const k_raw = static_cast<const uint16_t*>(args.k_raw[f]) +
                              static_cast<int64_t>(s.offset_rows) * k_qsa_head_dim;
    float* const k_raw_tail =
        (args.k_raw_tail_base[f] != nullptr)
            ? (args.k_raw_tail_base[f] +
               static_cast<int64_t>(s.slot_id) * args.tail_slot_stride_elems)
            : nullptr;
    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(s.slot_id) * args.max_pages_per_slot;
    for (int64_t b = b_start + warp; b < b_end; b += k_append_nw) {
        qsa_append_one_block_paged(k_raw, args.k_norm_weight[f], args.k_norm_bias[f], args.norm_eps,
                                   args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, p0,
                                   b, bt, args.max_pages_per_slot, k_raw_tail, args.k_pool_fp8[f],
                                   s_vec[warp], lane, path);
    }
    if (args.compress_ratio > 1 && k_raw_tail != nullptr) {
        __syncthreads();
        if (warp == 0) {
            qsa_save_tail_warp(k_raw, args.compress_ratio, acc, p0, k_raw_tail, lane, path);
        }
    }
    pdl_launch_dependents();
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
    const bool need_tail = args.compress_ratio > 1;
    SEPPIA_CHECK(args.k_raw != nullptr && args.k_pool_fp8 != nullptr &&
                     (!need_tail || args.k_raw_tail != nullptr),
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
    const bool do_save_tail = args.save_tail && need_tail;
    if (do_save_tail && max_new_blocks > 0 && max_new_blocks <= k_append_nw) {
        qsa_append_blocks_kernel<true><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.k_norm_bias,
            args.norm_eps, args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio,
            args.tokens, args.pos0, args.pos_dev, args.block_table, args.max_pages, args.k_raw_tail,
            args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (max_new_blocks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_kernel<false><<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.k_norm_bias,
            args.norm_eps, args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio,
            args.tokens, args.pos0, args.pos_dev, args.block_table, args.max_pages, args.k_raw_tail,
            args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }

    if (do_save_tail) {
        qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                              args.compress_ratio, args.tokens, args.pos0,
                                              args.pos_dev, args.k_raw_tail);
        CUDA_CHECK(cudaGetLastError());
    }
}

void qsa_index_append_batch(const QsaIndexAppendBatch& args, Stream stream) {
    if (args.layers <= 0) return;
    if (args.tokens_dev == nullptr && args.tokens <= 0) return;
    SEPPIA_CHECK(args.tokens > 0, "qsa_index_append_batch: tokens bound must be > 0");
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
    const bool need_tail = args.compress_ratio > 1;
    for (int f = 0; f < args.layers; ++f) {
        SEPPIA_CHECK(args.k_raw[f] != nullptr && args.k_pool_fp8[f] != nullptr &&
                         (!need_tail || args.k_raw_tail[f] != nullptr),
                     "qsa_index_append_batch: null layer pointer");
    }

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        (args.pos_dev != nullptr || args.tokens_dev != nullptr)
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (need_tail && max_new_blocks > 0 && max_new_blocks <= k_append_nw) {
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
    if (need_tail) {
        qsa_save_tail_batch_kernel<<<static_cast<unsigned>(args.layers), 32, 0, s>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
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
            : ((pack.format == kv::Format::bf16 && pack.k_cache != nullptr &&
                pack.v_cache != nullptr) ||
               ((pack.format == kv::Format::fp8 || pack.format == kv::Format::int8) &&
                pack.k_cache != nullptr && pack.v_cache != nullptr && pack.aux_cache != nullptr));
    const bool tail_ok =
        (append.compress_ratio == 1) ||
        (append.k_raw_tail != nullptr && append.save_tail && max_new_blocks <= k_append_nw);
    const bool can_fuse =
        kv_ptrs_ok && pack.tokens > 0 && pack.tokens == append.tokens && pack.pos0 == append.pos0 &&
        pack.pos_dev == append.pos_dev && pack.block_table == append.block_table &&
        pack.max_pages == append.max_pages && pack.shape.head_dim == k_gqa_head_dim &&
        append.head_dim == k_qsa_head_dim && append.compress_ratio >= 1 &&
        append.compress_ratio <= 16 &&
        (pack.block_table == nullptr || (k_kv_page_tokens % append.compress_ratio) == 0) &&
        append.rotary_dim >= 0 && append.rotary_dim <= append.head_dim &&
        (append.rotary_dim % 2) == 0 && (append.rotary_dim == 0 || append.rope_theta > 1.0f) &&
        pack.k != nullptr && pack.v != nullptr && append.k_raw != nullptr &&
        append.k_pool_fp8 != nullptr && tail_ok && pack.tokens <= 16;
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
            pack.shape.kv_heads, nullptr, nullptr, nullptr, static_cast<uint16_t*>(pack.k_sink),
            static_cast<uint16_t*>(pack.v_sink), static_cast<uint16_t*>(pack.k_win),
            static_cast<uint16_t*>(pack.v_win), static_cast<const uint16_t*>(append.k_raw),
            append.k_norm_weight, append.k_norm_bias, append.norm_eps, append.rotary_dim,
            neg_2_log_theta_over_d, append.compress_ratio, append.tokens, append.pos0,
            append.pos_dev, append.block_table, append.max_pages, append.k_raw_tail,
            append.k_pool_fp8);
    } else if (pack.format == kv::Format::fp8) {
        gqa_pack_and_index_append_kernel<PackAppendKind::fp8><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, pack.k_cache, pack.v_cache, pack.aux_cache, nullptr, nullptr,
            nullptr, nullptr, static_cast<const uint16_t*>(append.k_raw), append.k_norm_weight,
            append.k_norm_bias, append.norm_eps, append.rotary_dim, neg_2_log_theta_over_d,
            append.compress_ratio, append.tokens, append.pos0, append.pos_dev, append.block_table,
            append.max_pages, append.k_raw_tail, append.k_pool_fp8);
    } else if (pack.format == kv::Format::int8) {
        gqa_pack_and_index_append_kernel<PackAppendKind::int8><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, pack.k_cache, pack.v_cache, pack.aux_cache, nullptr, nullptr,
            nullptr, nullptr, static_cast<const uint16_t*>(append.k_raw), append.k_norm_weight,
            append.k_norm_bias, append.norm_eps, append.rotary_dim, neg_2_log_theta_over_d,
            append.compress_ratio, append.tokens, append.pos0, append.pos_dev, append.block_table,
            append.max_pages, append.k_raw_tail, append.k_pool_fp8);
    } else {
        gqa_pack_and_index_append_kernel<PackAppendKind::bf16><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(pack.k), static_cast<const uint16_t*>(pack.v),
            pack.shape.kv_heads, pack.k_cache, pack.v_cache, nullptr, nullptr, nullptr, nullptr,
            nullptr, static_cast<const uint16_t*>(append.k_raw), append.k_norm_weight,
            append.k_norm_bias, append.norm_eps, append.rotary_dim, neg_2_log_theta_over_d,
            append.compress_ratio, append.tokens, append.pos0, append.pos_dev, append.block_table,
            append.max_pages, append.k_raw_tail, append.k_pool_fp8);
    }
    CUDA_CHECK(cudaGetLastError());
}

void qsa_index_append_paged(const QsaIndexAppendPaged& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim && args.compress_ratio >= 1 &&
                     args.compress_ratio <= k_kv_page_tokens &&
                     (k_kv_page_tokens % args.compress_ratio) == 0,
                 "qsa_index_append_paged: invalid head_dim or compress_ratio");
    const bool need_tail = args.compress_ratio > 1;
    SEPPIA_CHECK(args.k_raw && (!need_tail || args.k_raw_tail) && args.k_pool_fp8 &&
                     args.block_table && args.max_pages > 0,
                 "qsa_index_append_paged: null pointer");
    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;
    const int64_t new_blocks =
        (args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio;
    const bool do_save_tail = args.save_tail && need_tail;
    if (do_save_tail && new_blocks > 0 && new_blocks <= k_append_nw) {
        qsa_append_blocks_paged_kernel<true><<<1u, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.k_norm_bias,
            args.norm_eps, args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio,
            args.tokens, args.pos0, args.block_table, args.max_pages, args.k_raw_tail,
            args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (new_blocks > 0) {
        const unsigned grid = static_cast<unsigned>((new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_paged_kernel<false><<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.k_norm_bias,
            args.norm_eps, args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio,
            args.tokens, args.pos0, args.block_table, args.max_pages, args.k_raw_tail,
            args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }
    if (do_save_tail) {
        qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                              args.compress_ratio, args.tokens, args.pos0, nullptr,
                                              args.k_raw_tail);
        CUDA_CHECK(cudaGetLastError());
    }
}

void qsa_index_append_slots(const QsaIndexAppendSlots& args, Stream stream) {
    SEPPIA_CHECK(args.layers >= 0 && args.layers <= kv::k_max_full_visits &&
                     args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots,
                 "qsa_index_append_slots: invalid dimensions");
    if (args.layers == 0 || args.bucket_slots == 0) return;
    SEPPIA_CHECK(args.slots_dev && args.block_tables && args.max_pages_per_slot > 0 &&
                     args.head_dim == k_qsa_head_dim && args.compress_ratio >= 1 &&
                     (k_kv_page_tokens % args.compress_ratio) == 0,
                 "qsa_index_append_slots: invalid arguments");
    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;
    const dim3 grid(static_cast<unsigned>(args.layers), static_cast<unsigned>(args.bucket_slots));
    CUDA_CHECK(pdl_launch(qsa_append_slots_kernel, grid, dim3(k_append_nt), 0, s,
                          pdl_device_enabled(), args, neg_2_log_theta_over_d, 0u));
}

}  // namespace seppia::kernels::attn
