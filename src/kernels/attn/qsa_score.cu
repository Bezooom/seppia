#include "kernels/attn/qsa_radix.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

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

__device__ __forceinline__ float dot_bf16x16_f32x16(const uint4& q0, const uint4& q1,
                                                    const float (&k)[16]) {
    float acc = 0.0f;
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q0.w));
    acc = fmaf(a0.x, k[0], fmaf(a0.y, k[1], fmaf(a1.x, k[2], fmaf(a1.y, k[3], acc))));
    acc = fmaf(a2.x, k[4], fmaf(a2.y, k[5], fmaf(a3.x, k[6], fmaf(a3.y, k[7], acc))));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q1.w));
    acc = fmaf(b0.x, k[8], fmaf(b0.y, k[9], fmaf(b1.x, k[10], fmaf(b1.y, k[11], acc))));
    acc = fmaf(b2.x, k[12], fmaf(b2.y, k[13], fmaf(b3.x, k[14], fmaf(b3.y, k[15], acc))));
    return acc;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int qsa_map_pool_block(const int32_t* __restrict__ block_table,
                                                  int max_pages, int bpp_shift, int bpp_mask,
                                                  int b) {
    if (block_table == nullptr) return b;
    const int lp = b >> bpp_shift;
    const int phys_page = (lp >= 0 && lp < max_pages) ? __ldg(block_table + lp) : 0;
    return (phys_page << bpp_shift) | (b & bpp_mask);
}

__device__ __forceinline__ float load_qsa_weight(const uint16_t* __restrict__ q_weights_bf16,
                                                 int mi, int q_heads, int h) {
    if (q_weights_bf16 == nullptr) return 1.0f;
    return __bfloat162float(
        __ushort_as_bfloat16(__ldg(q_weights_bf16 + static_cast<std::size_t>(mi) * q_heads + h)));
}

__device__ __forceinline__ float finalize_qsa_score(float total, float eff_scale,
                                                    bool has_weights) {
    const float s = total * eff_scale;
    return has_weights ? (s + 0.0f) : (fmaxf(s, 0.0f) + 0.0f);
}

__global__ void __launch_bounds__(k_score_nt, 4)
qsa_score_blocks_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                        const uint16_t* __restrict__ q_weights_bf16, float eff_scale, int q_heads,
                        int compress_ratio, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                        int max_blocks, float* __restrict__ scores, char* __restrict__ aux_base,
                        bool tree_mode, const int32_t* __restrict__ block_table, int max_pages,
                        int bpp_shift, int bpp_mask) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0) zero_par_row_aux(aux_base, mi, tid, k_score_nt);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int b_first = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (b_first >= n_blocks) return;

    const auto* const q_row =
        q_idx + static_cast<std::size_t>(mi) * q_heads * k_qsa_head_dim;
    float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    const int grid_stride = static_cast<int>(gridDim.x) * k_score_blocks_per_cta;
    const bool has_weights = (q_weights_bf16 != nullptr);

    if (q_heads == 4) {
        auto* const s_q_bf16 = reinterpret_cast<uint16_t*>(s_q);
        if (tid < 64) {
            const int h = tid >> 4;
            const int c8 = tid & 15;
            *reinterpret_cast<uint4*>(s_q_bf16 + h * k_qsa_head_dim + c8 * 8) = __ldg(
                reinterpret_cast<const uint4*>(q_row + h * k_qsa_head_dim + c8 * 8));
        }
        float w4[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) w4[h] = load_qsa_weight(q_weights_bf16, mi, 4, h);
        __syncthreads();

        const int sub = lane & 7;
        const int blk_in_w = lane >> 3;
        const int off16 = sub * 16;

        for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
            const int b = b_base + warp * 4 + blk_in_w;
            const bool valid = (b < n_blocks);
            uint4 pk = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const int pb = qsa_map_pool_block(block_table, max_pages, bpp_shift, bpp_mask, b);
                pk = __ldg(reinterpret_cast<const uint4*>(
                    k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + off16));
            }
            float k16[16];
            fp8x::unpack_e4m3x16(pk, k16);
            float total = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint4 qa = *reinterpret_cast<const uint4*>(
                    s_q_bf16 + h * k_qsa_head_dim + off16);
                const uint4 qb = *reinterpret_cast<const uint4*>(
                    s_q_bf16 + h * k_qsa_head_dim + off16 + 8);
                total = fmaf(w4[h], fmaxf(subwarp8_reduce_sum(dot_bf16x16_f32x16(qa, qb, k16)), 0.0f),
                             total);
            }
            if (valid && sub == 0) {
                score_row[b] = finalize_qsa_score(total, eff_scale, has_weights);
            }
        }
        return;
    }

    __shared__ float s_w[k_max_qsa_heads];
    if (tid < q_heads) s_w[tid] = load_qsa_weight(q_weights_bf16, mi, q_heads, tid);
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    for (int b_base = b_first; b_base < n_blocks; b_base += grid_stride) {
#pragma unroll
        for (int step = 0; step < k_score_blocks_per_warp; ++step) {
            const int b = b_base + step * k_score_nw + warp;
            if (b >= n_blocks) break;
            const int pb = qsa_map_pool_block(block_table, max_pages, bpp_shift, bpp_mask, b);
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + 4 * lane));
            float k4[4];
            fp8x::unpack_e4m3x4(pk, k4);
            float total = 0.0f;
            for (int h = 0; h < q_heads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
                const float d = warp_reduce_sum(
                    fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
                total = fmaf(s_w[h], fmaxf(d, 0.0f), total);
            }
            if (lane == 0) score_row[b] = finalize_qsa_score(total, eff_scale, has_weights);
        }
    }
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
                           const uint8_t* __restrict__ k_pool_fp8,
                           const uint16_t* __restrict__ q_weights_bf16, float eff_scale, int m,
                           int q_heads, int compress_ratio, int64_t pos0_val,
                           const int64_t* __restrict__ pos_dev, int max_blocks,
                           float* __restrict__ scores, char* __restrict__ aux_base,
                           bool tree_mode, const int32_t* __restrict__ block_table, int max_pages,
                           int bpp_shift, int bpp_mask) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[k_score_tc_q_slots][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;
    if (blockIdx.x == 0 && aux_base != nullptr) {
        for (int mi = m_base; mi < m_end; ++mi) {
            zero_par_row_aux(aux_base, mi, tid, k_score_tc_nt);
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_first = static_cast<int>(blockIdx.x) * k_score_tc_bn;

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
                const int pb = qsa_map_pool_block(block_table, max_pages, bpp_shift, bpp_mask, b);
                raw = __ldg(reinterpret_cast<const uint4*>(
                    k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + c * 16));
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

        const bool has_weights = (q_weights_bf16 != nullptr);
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
                const int mi0 = m_base + gid;
                const int mi1 = mi0 + 8;
                const float wh[2] = {
                    (mi0 < m) ? load_qsa_weight(q_weights_bf16, mi0, q_heads, h) : 0.0f,
                    (mi1 < m) ? load_qsa_weight(q_weights_bf16, mi1, q_heads, h) : 0.0f};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        total[nt][e] = fmaf(wh[e >> 1], fmaxf(dot[nt][e], 0.0f), total[nt][e]);
                    }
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
                const int mi0 = m_base + gid;
                const int mi1 = mi0 + 8;
                const float wh[2] = {
                    (mi0 < m) ? load_qsa_weight(q_weights_bf16, mi0, q_heads, h) : 0.0f,
                    (mi1 < m) ? load_qsa_weight(q_weights_bf16, mi1, q_heads, h) : 0.0f};
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        total[nt][e] = fmaf(wh[e >> 1], fmaxf(dot[nt][e], 0.0f), total[nt][e]);
                    }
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
                        finalize_qsa_score(total[nt][e], eff_scale, has_weights);
                }
            }
        }

        if (b_base + grid_stride < n_blocks_max) __syncthreads();
    }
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
                                   const uint8_t* __restrict__ k_pool_fp8,
                                   const uint16_t* __restrict__ q_weights_bf16, float eff_scale,
                                   int m, int q_heads, int compress_ratio, int64_t pos0_val,
                                   const int64_t* __restrict__ pos_dev, int max_blocks,
                                   float* __restrict__ scores,
                                   const int32_t* __restrict__ block_table, int max_pages,
                                   int bpp_shift, int bpp_mask) {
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
            const int pb = qsa_map_pool_block(block_table, max_pages, bpp_shift, bpp_mask, b);
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + c * 16));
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

    const bool has_weights = (q_weights_bf16 != nullptr);
    const int mi0 = m_base + wm * 16 + gid;
    const int mi1 = mi0 + 8;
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
        const float wh[2] = {
            (mi0 < m) ? load_qsa_weight(q_weights_bf16, mi0, q_heads, h) : 0.0f,
            (mi1 < m) ? load_qsa_weight(q_weights_bf16, mi1, q_heads, h) : 0.0f};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                total[nt][e] = fmaf(wh[e >> 1], fmaxf(dot[nt][e], 0.0f), total[nt][e]);
            }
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
                    finalize_qsa_score(total[nt][e], eff_scale, has_weights);
            }
        }
    }
}

}  // namespace

void launch_qsa_score_blocks(const QsaIndexSelect& args, int max_blocks, int grid_blocks, int sms,
                             float* scores, char* fused_aux_base, cudaStream_t stream) {
    int bpp_shift = 0;
    int bpp_mask = 0;
    if (args.block_table != nullptr) {
        const int bpp = k_kv_page_tokens / args.compress_ratio;
        SEPPIA_CHECK(args.max_pages > 0 && (k_kv_page_tokens % args.compress_ratio) == 0 &&
                         bpp > 0 && (bpp & (bpp - 1)) == 0,
                     "qsa_index_select: invalid paged block_table config");
        while ((1 << bpp_shift) < bpp) ++bpp_shift;
        bpp_mask = bpp - 1;
    }
    const float eff_scale = (args.score_scale > 0.0f) ? args.score_scale : k_rsqrt_d;
    if (args.m >= k_score_pf_min_m) {
        const int grid_y = (args.m + k_score_pf_bm - 1) / k_score_pf_bm;
        const int raw_x = (grid_blocks + k_score_pf_bn - 1) / k_score_pf_bn;
        const dim3 grid(static_cast<unsigned>(raw_x), static_cast<unsigned>(grid_y));
        qsa_score_blocks_tc_prefill_kernel<<<grid, k_score_pf_nt, 0, stream>>>(
            static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_weights_bf16,
            eff_scale, args.m, args.q_heads, args.compress_ratio, args.pos0, args.pos_dev,
            max_blocks, scores, args.block_table, args.max_pages, bpp_shift, bpp_mask);
        CUDA_CHECK(cudaGetLastError());
    } else if (args.m >= k_score_tc_min_m) {
        const int grid_y = (args.m + k_score_tc_bm - 1) / k_score_tc_bm;
        const int raw_x = (grid_blocks + k_score_tc_bn - 1) / k_score_tc_bn;
        const int max_x = std::max(k_score_tc_max_x_decode, sms * 2);
        const int x_blocks = (grid_y == 1) ? std::min(raw_x, max_x) : raw_x;
        const dim3 grid(static_cast<unsigned>(x_blocks), static_cast<unsigned>(grid_y));
        qsa_score_blocks_tc_kernel<<<grid, k_score_tc_nt, 0, stream>>>(
            static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_weights_bf16,
            eff_scale, args.m, args.q_heads, args.compress_ratio, args.pos0, args.pos_dev,
            max_blocks, scores, fused_aux_base, args.tree_mode, args.block_table, args.max_pages,
            bpp_shift, bpp_mask);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const int raw_x = (grid_blocks + k_score_blocks_per_cta - 1) / k_score_blocks_per_cta;
        const int max_x = std::max(k_score_max_x_ctas, sms * 4);
        const dim3 grid(static_cast<unsigned>(std::min(raw_x, max_x)),
                        static_cast<unsigned>(args.m));
        qsa_score_blocks_kernel<<<grid, k_score_nt, 0, stream>>>(
            static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_weights_bf16,
            eff_scale, args.q_heads, args.compress_ratio, args.pos0, args.pos_dev, max_blocks,
            scores, fused_aux_base, args.tree_mode, args.block_table, args.max_pages, bpp_shift,
            bpp_mask);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace seppia::kernels::attn::detail
