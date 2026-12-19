#pragma once

#include "kernels/attn/qsa_radix.cuh"
#include "kernels/common/mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifndef SEPPIA_QSA_U16_NS
#define SEPPIA_QSA_U16_NS qsa_u16
#endif

namespace seppia::kernels::attn::detail::SEPPIA_QSA_U16_NS {

inline constexpr int k_u16_bm = 64;
inline constexpr int k_u16_bn = 64;
inline constexpr int k_u16_nt = 256;
inline constexpr int k_u16_min_m = k_qsa_u16_min_m;
inline constexpr int k_u16_max_q_heads = k_qsa_u16_max_q_heads;
inline constexpr int k_u16_max_top_blocks = k_qsa_u16_max_top_blocks;
inline constexpr int k_u16_hist_bins = 2048;
inline constexpr int k_u16_eq_cap = 2048;
static_assert(k_u16_max_top_blocks == k_fused_topk_nt);
static_assert(k_u16_hist_bins == 4 * k_fused_topk_nt);

__device__ __forceinline__ int swz_u8_128(int row, int chunk) {
    return row * k_qsa_head_dim + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ int map_pool_blk(const int32_t* __restrict__ block_table, int max_pages,
                                            int bpp_shift, int bpp_mask, int b) {
    if (block_table == nullptr) return b;
    const int lp = b >> bpp_shift;
    const int phys_page = (lp >= 0 && lp < max_pages) ? __ldg(block_table + lp) : 0;
    return (phys_page << bpp_shift) | (b & bpp_mask);
}

__device__ __forceinline__ uint32_t pack_f32x4_i8(float a, float b, float c, float d, float inv_s) {
    const int q0 = min(127, max(-127, __float2int_rn(a * inv_s)));
    const int q1 = min(127, max(-127, __float2int_rn(b * inv_s)));
    const int q2 = min(127, max(-127, __float2int_rn(c * inv_s)));
    const int q3 = min(127, max(-127, __float2int_rn(d * inv_s)));
    return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint16_t f32_to_u16_key(float val) {
    return (val > 0.0f && isfinite(val)) ? static_cast<uint16_t>(__float_as_uint(val) >> 16) : 0u;
}

__device__ __forceinline__ void stage_q_u8_64(uint8_t* dst, float* dst_sc,
                                              const uint16_t* __restrict__ q_idx, int m_base, int m,
                                              int q_heads, int h, int warp, int lane) {
#pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        const int r = warp * 8 + rr;
        const int mi = m_base + r;
        uint32_t pk4 = 0u;
        float sc_out = 0.0f;
        if (mi < m) {
            float qf[4];
            load_bf16x4(
                q_idx + (static_cast<std::size_t>(mi) * q_heads + h) * k_qsa_head_dim + 4 * lane,
                qf);
            float amax =
                fmaxf(fmaxf(fabsf(qf[0]), fabsf(qf[1])), fmaxf(fabsf(qf[2]), fabsf(qf[3])));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            const float qsc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float iq = (qsc > 0.0f) ? __fdividef(1.0f, qsc) : 0.0f;
            pk4 = fp8x::f32x4_to_e4m3x4(qf[0] * iq, qf[1] * iq, qf[2] * iq, qf[3] * iq);
#else
            const float qsc = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float iq = (amax >= 1e-30f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
            pk4 = pack_f32x4_i8(qf[0], qf[1], qf[2], qf[3], iq);
#endif
            sc_out = qsc * k_rsqrt_d;
        }
        *reinterpret_cast<uint32_t*>(dst + swz_u8_128(r, lane >> 2) + (lane & 3) * 4) = pk4;
        if (lane == 0) dst_sc[r] = sc_out;
    }
}

__global__ void __launch_bounds__(k_u16_nt, 2)
qsa_score_prefill_u16_kernel(const uint16_t* __restrict__ q_idx,
                             const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                             int compress_ratio, int64_t pos0_val,
                             const int64_t* __restrict__ pos_dev, int max_blocks, int key_stride,
                             uint16_t* __restrict__ keys_out,
                             const int32_t* __restrict__ block_table, int max_pages, int bpp_shift,
                             int bpp_mask) {
    // 48 KiB SMEM on sm_89+ (40.25 KiB on sm_86) -> 2 CTAs/SM; Q resident across K-tile loop.
    __shared__ __align__(128) uint8_t s_q[k_u16_max_q_heads][k_u16_bm * k_qsa_head_dim];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    __shared__ __align__(128) uint8_t s_k[2][k_u16_bn * k_qsa_head_dim];
#else
    __shared__ __align__(128) uint8_t s_k[1][k_u16_bn * k_qsa_head_dim];
    __shared__ __align__(16) float s_ksc[k_u16_bn];
#endif

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int m_base = static_cast<int>(blockIdx.y) * k_u16_bm;
    const int m_end = m_base + k_u16_bm < m ? (m_base + k_u16_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (p0 + m_end) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    const int n_tiles = (n_blocks_max + k_u16_bn - 1) / k_u16_bn;
    const int tiles_per_cta = (n_tiles + static_cast<int>(gridDim.x) - 1) /
                              static_cast<int>(gridDim.x);
    const int t_start = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int t_end = min(t_start + tiles_per_cta, n_tiles);
    if (t_start >= t_end) return;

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

    auto* const s_qsc_tmp = reinterpret_cast<float*>(s_k[0]);
    for (int h = 0; h < q_heads; ++h) {
        stage_q_u8_64(s_q[h], s_qsc_tmp + h * k_u16_bm, q_idx, m_base, m, q_heads, h, warp, lane);
    }
    __syncthreads();

    float qsc0[k_u16_max_q_heads];
    float qsc1[k_u16_max_q_heads];
#pragma unroll
    for (int h = 0; h < k_u16_max_q_heads; ++h) {
        qsc0[h] = (h < q_heads) ? s_qsc_tmp[h * k_u16_bm + wm * 16 + gid] : 0.0f;
        qsc1[h] = (h < q_heads) ? s_qsc_tmp[h * k_u16_bm + wm * 16 + gid + 8] : 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    auto stage_k_fp8 = [&](uint8_t* dst_k, int b_base) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int id = tid + u * k_u16_nt;
            const int r = id >> 3;
            const int c = id & 7;
            const int b = b_base + r;
            const int bytes = (b < n_blocks_max) ? 16 : 0;
            const int pb = (b < n_blocks_max)
                               ? map_pool_blk(block_table, max_pages, bpp_shift, bpp_mask, b)
                               : 0;
            cp_async16(dst_k + swz_u8_128(r, c),
                       k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + c * 16, bytes);
        }
        cp_async_commit();
    };

    stage_k_fp8(s_k[0], t_start * k_u16_bn);

    for (int t = t_start; t < t_end; ++t) {
        const int cur = (t - t_start) & 1;
        const int b_base = t * k_u16_bn;
        cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < t_end) stage_k_fp8(s_k[cur ^ 1], (t + 1) * k_u16_bn);

        float total[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f}};
        const uint8_t* const sk_cur = s_k[cur];
#pragma unroll
        for (int h = 0; h < k_u16_max_q_heads; ++h) {
            if (h >= q_heads) break;
            float dot[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f}};
            const uint8_t* const sq_h = s_q[h];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t qa[4];
                ldmatrix_x4(qa, sq_h + swz_u8_128(wm * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    uint32_t kb[4];
                    ldmatrix_x4(kb, sk_cur + swz_u8_128(wn * 32 + nt2 * 16 + (lane & 7) +
                                                            ((lane >> 4) << 3),
                                                        kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k32_e4m3(dot[nt2 * 2 + 0], qa, kb[0], kb[1]);
                    mma_m16n8k32_e4m3(dot[nt2 * 2 + 1], qa, kb[2], kb[3]);
                }
            }
            const float qs0 = qsc0[h];
            const float qs1 = qsc1[h];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                total[nt][0] = fmaf(fmaxf(dot[nt][0], 0.0f), qs0, total[nt][0]);
                total[nt][1] = fmaf(fmaxf(dot[nt][1], 0.0f), qs0, total[nt][1]);
                total[nt][2] = fmaf(fmaxf(dot[nt][2], 0.0f), qs1, total[nt][2]);
                total[nt][3] = fmaf(fmaxf(dot[nt][3], 0.0f), qs1, total[nt][3]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int b0 = b_base + wn * 32 + nt * 8 + t4 * 2;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int mi = m_base + wm * 16 + gid + r * 8;
                const int lim = n_blocks_r[r];
                if (b0 + 1 < lim) {
                    const uint16_t k0 = f32_to_u16_key(total[nt][r * 2 + 0]);
                    const uint16_t k1 = f32_to_u16_key(total[nt][r * 2 + 1]);
                    *reinterpret_cast<uint32_t*>(
                        keys_out +
                        static_cast<std::size_t>(mi) * static_cast<std::size_t>(key_stride) +
                        b0) = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
                } else if (b0 < lim) {
                    keys_out[static_cast<std::size_t>(mi) * static_cast<std::size_t>(key_stride) +
                             b0] = f32_to_u16_key(total[nt][r * 2 + 0]);
                }
            }
        }
    }
#else
    for (int t = t_start; t < t_end; ++t) {
        const int b_base = t * k_u16_bn;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int id = tid + u * k_u16_nt;
            const int r = id >> 3;
            const int c = id & 7;
            const int b = b_base + r;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (b < n_blocks_max) {
                const int pb = map_pool_blk(block_table, max_pages, bpp_shift, bpp_mask, b);
                raw = __ldg(reinterpret_cast<const uint4*>(
                    k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + c * 16));
            }
            float kf[16];
            fp8x::unpack_e4m3x16(raw, kf);
            float km = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) km = fmaxf(km, fabsf(kf[e]));
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, 4));
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, 2));
            km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, 1));
            const float ksc = (km > 0.0f && isfinite(km)) ? (km * (1.0f / 127.0f)) : 0.0f;
            const float ik = (km >= 1e-30f && isfinite(km)) ? (127.0f / km) : 0.0f;
            *reinterpret_cast<uint4*>(s_k[0] + swz_u8_128(r, c)) = make_uint4(
                pack_f32x4_i8(kf[0], kf[1], kf[2], kf[3], ik),
                pack_f32x4_i8(kf[4], kf[5], kf[6], kf[7], ik),
                pack_f32x4_i8(kf[8], kf[9], kf[10], kf[11], ik),
                pack_f32x4_i8(kf[12], kf[13], kf[14], kf[15], ik));
            if (c == 0) s_ksc[r] = ksc;
        }
        __syncthreads();

        float total[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f},
                             {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int h = 0; h < k_u16_max_q_heads; ++h) {
            if (h >= q_heads) break;
            int32_t dot[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
            const uint8_t* const sq_h = s_q[h];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t qa[4];
                ldmatrix_x4(qa, sq_h + swz_u8_128(wm * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    uint32_t kb[4];
                    ldmatrix_x4(kb, s_k[0] + swz_u8_128(wn * 32 + nt2 * 16 + (lane & 7) +
                                                            ((lane >> 4) << 3),
                                                        kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k32_s8(dot[nt2 * 2 + 0], qa, kb[0], kb[1]);
                    mma_m16n8k32_s8(dot[nt2 * 2 + 1], qa, kb[2], kb[3]);
                }
            }
            const float qs0 = qsc0[h];
            const float qs1 = qsc1[h];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                total[nt][0] =
                    fmaf(fmaxf(static_cast<float>(dot[nt][0]), 0.0f), qs0, total[nt][0]);
                total[nt][1] =
                    fmaf(fmaxf(static_cast<float>(dot[nt][1]), 0.0f), qs0, total[nt][1]);
                total[nt][2] =
                    fmaf(fmaxf(static_cast<float>(dot[nt][2]), 0.0f), qs1, total[nt][2]);
                total[nt][3] =
                    fmaf(fmaxf(static_cast<float>(dot[nt][3]), 0.0f), qs1, total[nt][3]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int b0 = b_base + wn * 32 + nt * 8 + t4 * 2;
            const float ks0 = s_ksc[wn * 32 + nt * 8 + t4 * 2];
            const float ks1 = s_ksc[wn * 32 + nt * 8 + t4 * 2 + 1];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int mi = m_base + wm * 16 + gid + r * 8;
                const int lim = n_blocks_r[r];
                if (b0 + 1 < lim) {
                    const uint16_t k0 = f32_to_u16_key(total[nt][r * 2 + 0] * ks0);
                    const uint16_t k1 = f32_to_u16_key(total[nt][r * 2 + 1] * ks1);
                    *reinterpret_cast<uint32_t*>(
                        keys_out +
                        static_cast<std::size_t>(mi) * static_cast<std::size_t>(key_stride) +
                        b0) = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
                } else if (b0 < lim) {
                    keys_out[static_cast<std::size_t>(mi) * static_cast<std::size_t>(key_stride) +
                             b0] = f32_to_u16_key(total[nt][r * 2 + 0] * ks0);
                }
            }
        }
        if (t + 1 < t_end) __syncthreads();
    }
#endif
}

__device__ __forceinline__ void emit_u32_warp(bool pred, uint32_t val, uint32_t* counter,
                                              uint32_t* dst, uint32_t cap, int lane) {
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pred);
    if (bal == 0u) return;
    const int leader = __ffs(bal) - 1;
    uint32_t pos = 0u;
    if (lane == leader) pos = atomicAdd(counter, static_cast<uint32_t>(__popc(bal)));
    pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
    if (pred) {
        const uint32_t slot = pos + static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
        if (slot < cap) dst[slot] = val;
    }
}

// Single-CTA 2-pass direct IEEE-radix selector over u16 BF16-top16 scores (0 lmax pass, asc IDs).
__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_single_u16_kernel(const uint16_t* __restrict__ keys_base, int compress_ratio,
                             int top_blocks, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                             int max_blocks, int key_stride, int32_t* __restrict__ selected_blocks,
                             int32_t* __restrict__ selected_counts, bool tree_mode) {
    __shared__ uint32_t hist[k_u16_hist_bins];
    __shared__ uint32_t top_blks[k_u16_max_top_blocks];
    __shared__ uint32_t cand_eq[k_u16_eq_cap];
    __shared__ uint32_t sub_hist[16];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;

    if (k <= 0) {
        if (tid < top_blocks) out_row[tid] = -1;
        return;
    }
    if (n_blocks <= top_blocks) {
        if (tid < top_blocks) out_row[tid] = (tid < k) ? tid : -1;
        return;
    }

    const uint16_t* const row =
        keys_base + static_cast<std::size_t>(mi) * static_cast<std::size_t>(key_stride);

    // 1-pass register-resident path for n_blocks <= 2048 (0 DRAM re-reads, 0 bitonic sort).
    if (n_blocks <= 4 * k_fused_topk_nt) {
        hist[tid] = 0u;
        const int b_base = tid * 4;
        uint16_t kv[4] = {0u, 0u, 0u, 0u};
        if (b_base + 3 < n_blocks) {
            const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(row + b_base));
            kv[0] = static_cast<uint16_t>(u2.x & 0xFFFFu);
            kv[1] = static_cast<uint16_t>(u2.x >> 16);
            kv[2] = static_cast<uint16_t>(u2.y & 0xFFFFu);
            kv[3] = static_cast<uint16_t>(u2.y >> 16);
        } else {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (b_base + u < n_blocks) kv[u] = __ldg(row + b_base + u);
            }
        }
        __syncthreads();

        uint32_t zero_cnt = 0u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (b_base + u < n_blocks) {
                const uint32_t bin = (static_cast<uint32_t>(kv[u]) >> 6) & 0x1FFu;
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
        const uint32_t n_gt_hi = meta[1];
        const uint32_t need_hi = static_cast<uint32_t>(k) - n_gt_hi;

        if (tid < 64) hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (b_base + u < n_blocks && (((static_cast<uint32_t>(kv[u]) >> 6) & 0x1FFu) == tb)) {
                atomicAdd(&hist[kv[u] & 63u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t sub = 63u;
            for (; sub > 0u; --sub) {
                if (acc + hist[sub] >= need_hi) break;
                acc += hist[sub];
            }
            meta[2] = (tb << 6) | sub;
            meta[3] = need_hi - acc;
            meta[4] = hist[sub];
        }
        __syncthreads();

        const uint32_t thresh_k = meta[2];
        const uint32_t rem_eq = meta[3];
        const bool take_all_eq = (meta[4] <= rem_eq);

        uint32_t eq_cnt_l = 0u;
        if (!take_all_eq) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (b_base + u < n_blocks && static_cast<uint32_t>(kv[u]) == thresh_k) ++eq_cnt_l;
            }
        }
        uint32_t eq_scan = eq_cnt_l;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t lo = __shfl_up_sync(0xFFFFFFFFu, eq_scan, off);
            if (lane >= off) eq_scan += lo;
        }
        if (lane == 31) warp_buf[warp] = eq_scan;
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

        uint32_t eq_pos = warp_buf[warp] + (eq_scan - eq_cnt_l);
        bool take[4];
        uint32_t cnt = 0u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            bool t = false;
            if (b_base + u < n_blocks) {
                const uint32_t kv_u = static_cast<uint32_t>(kv[u]);
                if (kv_u > thresh_k) {
                    t = true;
                } else if (kv_u == thresh_k) {
                    t = take_all_eq || (eq_pos < rem_eq);
                    ++eq_pos;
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
            if (take[u] && dst < static_cast<uint32_t>(top_blocks)) out_row[dst++] = b_base + u;
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < k_u16_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }
    if (tid < 16) sub_hist[tid] = 0u;
    __syncthreads();

    const int vec_nb = n_blocks >> 3;
    const auto* const row_v4 = reinterpret_cast<const uint4*>(row);
    uint32_t zero_cnt = 0u;
    auto add_key_bin = [&](uint32_t k16) {
        const uint32_t bin = (k16 >> 4) & 0x7FFu;
        if (bin != 0u) atomicAdd(&hist[bin], 1u);
        else ++zero_cnt;
    };
#pragma unroll 1
    for (int v = tid; v < vec_nb; v += k_fused_topk_nt) {
        const uint4 w = __ldg(row_v4 + v);
        if ((w.x | w.y | w.z | w.w) == 0u) {
            zero_cnt += 8u;
            continue;
        }
        add_key_bin(w.x & 0xFFFFu);
        add_key_bin(w.x >> 16);
        add_key_bin(w.y & 0xFFFFu);
        add_key_bin(w.y >> 16);
        add_key_bin(w.z & 0xFFFFu);
        add_key_bin(w.z >> 16);
        add_key_bin(w.w & 0xFFFFu);
        add_key_bin(w.w >> 16);
    }
    const int tail_b = (vec_nb << 3) + tid;
    if (tail_b < n_blocks) add_key_bin(static_cast<uint32_t>(__ldg(row + tail_b)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<4>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    const uint32_t need_hi = static_cast<uint32_t>(k) - meta[1];

    auto emit_pass2 = [&](bool valid, uint32_t k16, int b) {
        const uint32_t bin = valid ? ((k16 >> 4) & 0x7FFu) : 0u;
        emit_u32_warp(valid && (bin > tb), static_cast<uint32_t>(b), &meta[3], top_blks,
                      static_cast<uint32_t>(k), lane);
        const bool is_eq = valid && (bin == tb);
        if (is_eq) atomicAdd(&sub_hist[k16 & 15u], 1u);
        emit_u32_warp(is_eq, (static_cast<uint32_t>(b) << 4) | (k16 & 15u), &meta[4], cand_eq,
                      static_cast<uint32_t>(k_u16_eq_cap), lane);
    };

#pragma unroll 1
    for (int base = 0; base < vec_nb; base += k_fused_topk_nt) {
        const int v = base + tid;
        const bool valid = (v < vec_nb);
        const uint4 w = valid ? __ldg(row_v4 + v) : make_uint4(0u, 0u, 0u, 0u);
        const int b0 = v << 3;
        emit_pass2(valid, w.x & 0xFFFFu, b0 + 0);
        emit_pass2(valid, w.x >> 16, b0 + 1);
        emit_pass2(valid, w.y & 0xFFFFu, b0 + 2);
        emit_pass2(valid, w.y >> 16, b0 + 3);
        emit_pass2(valid, w.z & 0xFFFFu, b0 + 4);
        emit_pass2(valid, w.z >> 16, b0 + 5);
        emit_pass2(valid, w.w & 0xFFFFu, b0 + 6);
        emit_pass2(valid, w.w >> 16, b0 + 7);
    }
    {
        const bool valid = (tail_b < n_blocks);
        const uint32_t k16 = valid ? static_cast<uint32_t>(__ldg(row + tail_b)) : 0u;
        emit_pass2(valid, k16, tail_b);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t sub = 15u;
        for (; sub > 0u; --sub) {
            if (acc + sub_hist[sub] >= need_hi) break;
            acc += sub_hist[sub];
        }
        meta[5] = sub;
        meta[6] = need_hi - acc;
        meta[7] = sub_hist[sub];
    }
    __syncthreads();

    const uint32_t sub_thresh = meta[5];
    const uint32_t rem_eq = meta[6];
    const bool take_all_eq = (meta[7] <= rem_eq);
    const uint32_t n_eq_tot = meta[4];
    const uint32_t thresh_k = (tb << 4) | sub_thresh;

    if (n_eq_tot <= static_cast<uint32_t>(k_u16_eq_cap)) {
        for (uint32_t base = 0u; base < n_eq_tot; base += k_fused_topk_nt) {
            const uint32_t i = base + static_cast<uint32_t>(tid);
            const bool valid = (i < n_eq_tot);
            const uint32_t packed = valid ? cand_eq[i] : 0u;
            const uint32_t sub = packed & 15u;
            const bool keep = valid && (sub > sub_thresh || (take_all_eq && sub == sub_thresh));
            emit_u32_warp(keep, packed >> 4, &meta[3], top_blks, static_cast<uint32_t>(k), lane);
        }
    } else {
        auto emit_sub_gt = [&](bool valid, uint32_t k16, int b) {
            const bool keep = valid && (((k16 >> 4) & 0x7FFu) == tb) &&
                              ((k16 & 15u) > sub_thresh || (take_all_eq && (k16 & 15u) == sub_thresh));
            emit_u32_warp(keep, static_cast<uint32_t>(b), &meta[3], top_blks,
                          static_cast<uint32_t>(k), lane);
        };
#pragma unroll 1
        for (int base = 0; base < vec_nb; base += k_fused_topk_nt) {
            const int v = base + tid;
            const bool valid = (v < vec_nb);
            const uint4 w = valid ? __ldg(row_v4 + v) : make_uint4(0u, 0u, 0u, 0u);
            const int b0 = v << 3;
            emit_sub_gt(valid, w.x & 0xFFFFu, b0 + 0);
            emit_sub_gt(valid, w.x >> 16, b0 + 1);
            emit_sub_gt(valid, w.y & 0xFFFFu, b0 + 2);
            emit_sub_gt(valid, w.y >> 16, b0 + 3);
            emit_sub_gt(valid, w.z & 0xFFFFu, b0 + 4);
            emit_sub_gt(valid, w.z >> 16, b0 + 5);
            emit_sub_gt(valid, w.w & 0xFFFFu, b0 + 6);
            emit_sub_gt(valid, w.w >> 16, b0 + 7);
        }
        const bool valid = (tail_b < n_blocks);
        const uint32_t k16 = valid ? static_cast<uint32_t>(__ldg(row + tail_b)) : 0u;
        emit_sub_gt(valid, k16, tail_b);
    }
    __syncthreads();

    if (!take_all_eq && rem_eq > 0u) {
        const uint32_t gt_base = meta[3];
        uint32_t eq_done = 0u;
        for (int base = 0; base < n_blocks && eq_done < rem_eq; base += k_fused_topk_nt) {
            const int b = base + tid;
            const bool is_eq = (b < n_blocks) && (static_cast<uint32_t>(__ldg(row + b)) == thresh_k);
            const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
            const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
            if (lane == 0) warp_buf[warp] = static_cast<uint32_t>(__popc(ballot));
            __syncthreads();
            uint32_t w_off = 0u;
            uint32_t chunk_tot = 0u;
#pragma unroll
            for (int w = 0; w < k_fused_topk_nw; ++w) {
                const uint32_t wc = warp_buf[w];
                if (w < warp) w_off += wc;
                chunk_tot += wc;
            }
            const uint32_t rank = eq_done + w_off + lane_rank;
            if (is_eq && rank < rem_eq && gt_base + rank < static_cast<uint32_t>(k)) {
                top_blks[gt_base + rank] = static_cast<uint32_t>(b);
            }
            eq_done += chunk_tot;
            __syncthreads();
        }
    }

    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;
    if (tid >= k && tid < pad_k) top_blks[tid] = 0xFFFFFFFFu;
    __syncthreads();
    bitonic_sort_2048<uint32_t, true>(top_blks, pad_k, tid);
    if (tid < top_blocks) out_row[tid] = (tid < k) ? static_cast<int32_t>(top_blks[tid]) : -1;
}

inline void launch_qsa_prefill_u16_impl(const QsaIndexSelect& args, int max_blocks, int grid_blocks,
                                        int top_blocks, int bpp_shift, int bpp_mask,
                                        cudaStream_t stream) {
    const int key_stride = (max_blocks + 7) & ~7;
    auto* const keys = static_cast<uint16_t*>(args.scratch);
    if (grid_blocks > 0) {
        const int grid_y = (args.m + k_u16_bm - 1) / k_u16_bm;
        const int nb_tiles = (grid_blocks + k_u16_bn - 1) / k_u16_bn;
        const int desired_bx = std::max(1, (512 + grid_y - 1) / grid_y);
        const int grid_x = std::min(nb_tiles, std::max(desired_bx, (nb_tiles + 15) / 16));
        const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
        qsa_score_prefill_u16_kernel<<<grid, k_u16_nt, 0, stream>>>(
            static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
            args.compress_ratio, args.pos0, args.pos_dev, max_blocks, key_stride, keys,
            args.block_table, args.max_pages, bpp_shift, bpp_mask);
        CUDA_CHECK(cudaGetLastError());
    }
    const dim3 fgrid(1u, static_cast<unsigned>(args.m));
    qsa_select_single_u16_kernel<<<fgrid, k_fused_topk_nt, 0, stream>>>(
        keys, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks, key_stride,
        args.selected_blocks, args.selected_counts, args.tree_mode);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail::SEPPIA_QSA_U16_NS
