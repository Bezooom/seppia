#include "kernels/attn/mla.h"
#include "kernels/attn/mla_common.cuh"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace seppia::kernels::attn::mla {
namespace {

using namespace detail;

constexpr int k_tc_ld = 520;
constexpr int k_tile_kv = 16;
constexpr int k_head_grp = 16;

constexpr std::size_t dual_branch_smem_bytes(bool split_prec) noexcept {
    const std::size_t q_bytes = k_head_grp * k_tc_ld * sizeof(__half);
    const std::size_t kv_bytes = k_tile_kv * k_tc_ld * sizeof(__half);
    const std::size_t s_bytes = 8u * k_head_grp * k_tile_kv * sizeof(float);
    const std::size_t p_bytes = k_head_grp * k_tile_kv * sizeof(__half);
    const std::size_t row_bytes = 4u * k_head_grp * sizeof(float);
    return (split_prec ? 2u : 1u) * (q_bytes + kv_bytes) + s_bytes + p_bytes + row_bytes + 256u;
}

template <bool Split, LatentKvFormat KvFmt>
__device__ __forceinline__ void load_kv_tile_256(const uint8_t* __restrict__ cache_base,
                                                 const int32_t* __restrict__ row_ids, int n_valid,
                                                 bool is_window,
                                                 const int32_t* __restrict__ block_table,
                                                 int page_tokens, __half* __restrict__ kv_hi,
                                                 __half* __restrict__ kv_lo) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr std::size_t k_win_rb = (KvFmt == LatentKvFormat::fp16)
                                         ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                         : static_cast<std::size_t>(k_window_row_fp8_bytes);
    constexpr std::size_t k_comp_rb = (KvFmt == LatentKvFormat::fp16)
                                          ? static_cast<std::size_t>(k_latent_row_fp16_bytes)
                                          : static_cast<std::size_t>(k_compressed_row_fp4_bytes);
    const std::size_t rbytes = is_window ? k_win_rb : k_comp_rb;

#pragma unroll 1
    for (int r = warp; r < k_tile_kv; r += 8) {
        __half* dst_hi = kv_hi + r * k_tc_ld;
        __half* dst_lo = Split ? (kv_lo + r * k_tc_ld) : nullptr;
        if (r >= n_valid) {
            for (int d2 = lane; d2 < k_latent_dim / 2; d2 += 32) {
                reinterpret_cast<__half2*>(dst_hi)[d2] = __halves2half2(__float2half(0.0f),
                                                                        __float2half(0.0f));
                if constexpr (Split) {
                    reinterpret_cast<__half2*>(dst_lo)[d2] = __halves2half2(__float2half(0.0f),
                                                                            __float2half(0.0f));
                }
            }
            continue;
        }
        const int row = row_ids[r];
        const std::size_t off =
            is_window ? (static_cast<std::size_t>(row) * rbytes)
                      : paged_row_offset(row, rbytes, block_table, page_tokens);
        const uint8_t* src = cache_base + off;
        for (int d2 = lane; d2 < k_latent_dim / 2; d2 += 32) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            if constexpr (KvFmt == LatentKvFormat::fp16) {
                dequant_latent_fp16_elem2(src, d2, v0, v1);
            } else {
                if (is_window) {
                    dequant_window_fp8_elem2(src, d2, v0, v1);
                } else {
                    dequant_compressed_fp4_elem2(src, d2, v0, v1);
                }
            }
            const __half h0 = __float2half_rn(v0);
            const __half h1 = __float2half_rn(v1);
            reinterpret_cast<__half2*>(dst_hi)[d2] = __halves2half2(h0, h1);
            if constexpr (Split) {
                const __half l0 = __float2half_rn((v0 - __half2float(h0)) * 2048.0f);
                const __half l1 = __float2half_rn((v1 - __half2float(h1)) * 2048.0f);
                reinterpret_cast<__half2*>(dst_lo)[d2] = __halves2half2(l0, l1);
            }
        }
    }
}

template <bool Split>
__device__ __forceinline__ void run_tile_mma(int n_valid, float softmax_scale,
                                             const __half* __restrict__ q_hi,
                                             const __half* __restrict__ q_lo,
                                             const __half* __restrict__ kv_hi,
                                             const __half* __restrict__ kv_lo,
                                             float* __restrict__ s_part,
                                             __half* __restrict__ p_tile,
                                             float* __restrict__ m_row,
                                             float* __restrict__ l_row,
                                             float* __restrict__ alpha_row,
                                             float (&o_acc)[8][4]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_base = warp * 64;
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_base + ks * 16;
            const auto* qa0 = reinterpret_cast<const uint32_t*>(q_hi + g * k_tc_ld + k0);
            const auto* qa1 = reinterpret_cast<const uint32_t*>(q_hi + (g + 8) * k_tc_ld + k0);
            const uint32_t a[4] = {qa0[t], qa1[t], qa0[t + 4], qa1[t + 4]};
            const auto* kb =
                reinterpret_cast<const uint32_t*>(kv_hi + (nh * 8 + g) * k_tc_ld + k0);
            const uint32_t b0 = kb[t];
            const uint32_t b1 = kb[t + 4];
            mma_m16n8k16_f16_f32(acc, a, b0, b1);
            if constexpr (Split) {
                const auto* qla0 = reinterpret_cast<const uint32_t*>(q_lo + g * k_tc_ld + k0);
                const auto* qla1 =
                    reinterpret_cast<const uint32_t*>(q_lo + (g + 8) * k_tc_ld + k0);
                const uint32_t al[4] = {qla0[t], qla1[t], qla0[t + 4], qla1[t + 4]};
                mma_m16n8k16_f16_f32(acc_lo, al, b0, b1);
                const auto* kbl =
                    reinterpret_cast<const uint32_t*>(kv_lo + (nh * 8 + g) * k_tc_ld + k0);
                mma_m16n8k16_f16_f32(acc_lo, a, kbl[t], kbl[t + 4]);
            }
        }
        if constexpr (Split) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] += acc_lo[i] * (1.0f / 2048.0f);
        }
        float* sw = s_part + warp * (k_head_grp * k_tile_kv);
        sw[g * k_tile_kv + nh * 8 + 2 * t] = acc[0];
        sw[g * k_tile_kv + nh * 8 + 2 * t + 1] = acc[1];
        sw[(g + 8) * k_tile_kv + nh * 8 + 2 * t] = acc[2];
        sw[(g + 8) * k_tile_kv + nh * 8 + 2 * t + 1] = acc[3];
    }
    __syncthreads();

    {
        const int h = tid >> 4;
        const int j = tid & 15;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s += s_part[(w * k_head_grp + h) * k_tile_kv + j];
        }
        s = (j < n_valid) ? (s * softmax_scale) : -CUDART_INF_F;
        float tile_m = s;
        const uint32_t hmask = 0xFFFFu << ((tid & 31) & ~15);
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 8));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 4));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 2));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 1));

        float m_old = (j == 0) ? m_row[h] : 0.0f;
        m_old = __shfl_sync(hmask, m_old, (tid & 31) & ~15);
        const float m_new = fmaxf(m_old, tile_m);
        const float alpha = expf(m_old - m_new);
        const float p = (j < n_valid) ? expf(s - m_new) : 0.0f;
        float tile_l = p;
        tile_l += __shfl_xor_sync(hmask, tile_l, 8);
        tile_l += __shfl_xor_sync(hmask, tile_l, 4);
        tile_l += __shfl_xor_sync(hmask, tile_l, 2);
        tile_l += __shfl_xor_sync(hmask, tile_l, 1);

        p_tile[h * k_tile_kv + j] = __float2half_rn(p);
        if (j == 0) {
            m_row[h] = m_new;
            l_row[h] = l_row[h] * alpha + tile_l;
            alpha_row[h] = alpha;
        }
    }
    __syncthreads();

    const float alpha_g = alpha_row[g];
    const float alpha_g8 = alpha_row[g + 8];
    const auto* pa0 = reinterpret_cast<const uint32_t*>(p_tile + g * k_tile_kv);
    const auto* pa1 = reinterpret_cast<const uint32_t*>(p_tile + (g + 8) * k_tile_kv);
    const uint32_t ap[4] = {pa0[t], pa1[t], pa0[t + 4], pa1[t + 4]};
    const int d_base = warp * 64;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] *= alpha_g;
        o_acc[nt][1] *= alpha_g;
        o_acc[nt][2] *= alpha_g8;
        o_acc[nt][3] *= alpha_g8;

        const int d_col = d_base + nt * 8 + g;
        const uint32_t b0 =
            static_cast<uint32_t>(__half_as_ushort(kv_hi[(2 * t) * k_tc_ld + d_col])) |
            (static_cast<uint32_t>(__half_as_ushort(kv_hi[(2 * t + 1) * k_tc_ld + d_col])) << 16);
        const uint32_t b1 =
            static_cast<uint32_t>(__half_as_ushort(kv_hi[(2 * t + 8) * k_tc_ld + d_col])) |
            (static_cast<uint32_t>(__half_as_ushort(kv_hi[(2 * t + 9) * k_tc_ld + d_col])) << 16);
        mma_m16n8k16_f16_f32(o_acc[nt], ap, b0, b1);

        if constexpr (Split) {
            float o_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t bl0 =
                static_cast<uint32_t>(__half_as_ushort(kv_lo[(2 * t) * k_tc_ld + d_col])) |
                (static_cast<uint32_t>(__half_as_ushort(kv_lo[(2 * t + 1) * k_tc_ld + d_col]))
                 << 16);
            const uint32_t bl1 =
                static_cast<uint32_t>(__half_as_ushort(kv_lo[(2 * t + 8) * k_tc_ld + d_col])) |
                (static_cast<uint32_t>(__half_as_ushort(kv_lo[(2 * t + 9) * k_tc_ld + d_col]))
                 << 16);
            mma_m16n8k16_f16_f32(o_lo, ap, bl0, bl1);
#pragma unroll
            for (int i = 0; i < 4; ++i) o_acc[nt][i] += o_lo[i] * (1.0f / 2048.0f);
        }
    }
    __syncthreads();
}

template <bool Split, LatentKvFormat KvFmt>
__global__ void __launch_bounds__(256, 2)
dual_branch_decode_kernel(DualBranchArgs args, YarnCoeff yc, float sm_scale) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint8_t* ptr = dyn_smem;
    auto* q_hi = reinterpret_cast<__half*>(ptr);
    ptr += k_head_grp * k_tc_ld * sizeof(__half);
    auto* kv_hi = reinterpret_cast<__half*>(ptr);
    ptr += k_tile_kv * k_tc_ld * sizeof(__half);
    __half* q_lo = nullptr;
    __half* kv_lo = nullptr;
    if constexpr (Split) {
        q_lo = reinterpret_cast<__half*>(ptr);
        ptr += k_head_grp * k_tc_ld * sizeof(__half);
        kv_lo = reinterpret_cast<__half*>(ptr);
        ptr += k_tile_kv * k_tc_ld * sizeof(__half);
    }
    auto* s_part = reinterpret_cast<float*>(ptr);
    ptr += 8u * k_head_grp * k_tile_kv * sizeof(float);
    auto* p_tile = reinterpret_cast<__half*>(ptr);
    ptr += k_head_grp * k_tile_kv * sizeof(__half);
    auto* m_row = reinterpret_cast<float*>(ptr);
    ptr += k_head_grp * sizeof(float);
    auto* l_row = reinterpret_cast<float*>(ptr);
    ptr += k_head_grp * sizeof(float);
    auto* alpha_row = reinterpret_cast<float*>(ptr);
    ptr += k_head_grp * sizeof(float);
    auto* sink_row = reinterpret_cast<float*>(ptr);

    __shared__ int32_t s_row_ids[k_tile_kv];

    const int tok = static_cast<int>(blockIdx.x);
    const int h_grp = static_cast<int>(blockIdx.y);
    const int h0 = h_grp * k_head_grp;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (tid < k_head_grp) {
        m_row[tid] = -1e30f;
        l_row[tid] = 0.0f;
        alpha_row[tid] = 1.0f;
        const int hg = h0 + tid;
        sink_row[tid] = (args.attn_sink != nullptr && hg < args.q_heads)
                            ? __ldg(args.attn_sink + hg)
                            : -CUDART_INF_F;
    }

    const auto* q_base = static_cast<const __nv_bfloat16*>(args.q_bf16) +
                         static_cast<std::size_t>(tok) * args.q_heads * k_latent_dim;
    for (int lh = warp; lh < k_head_grp; lh += 8) {
        const int hg = h0 + lh;
        __half* qh_dst = q_hi + lh * k_tc_ld;
        __half* ql_dst = Split ? (q_lo + lh * k_tc_ld) : nullptr;
        if (hg < args.q_heads) {
            const __nv_bfloat16* qr = q_base + static_cast<std::size_t>(hg) * k_latent_dim;
            for (int d2 = lane; d2 < k_latent_dim / 2; d2 += 32) {
                const float v0 = __bfloat162float(qr[d2 * 2]);
                const float v1 = __bfloat162float(qr[d2 * 2 + 1]);
                const __half h0v = __float2half_rn(v0);
                const __half h1v = __float2half_rn(v1);
                reinterpret_cast<__half2*>(qh_dst)[d2] = __halves2half2(h0v, h1v);
                if constexpr (Split) {
                    const __half l0v = __float2half_rn((v0 - __half2float(h0v)) * 2048.0f);
                    const __half l1v = __float2half_rn((v1 - __half2float(h1v)) * 2048.0f);
                    reinterpret_cast<__half2*>(ql_dst)[d2] = __halves2half2(l0v, l1v);
                }
            }
        } else {
            for (int d2 = lane; d2 < k_latent_dim / 2; d2 += 32) {
                reinterpret_cast<__half2*>(qh_dst)[d2] = __halves2half2(__float2half(0.0f),
                                                                        __float2half(0.0f));
                if constexpr (Split) {
                    reinterpret_cast<__half2*>(ql_dst)[d2] = __halves2half2(__float2half(0.0f),
                                                                            __float2half(0.0f));
                }
            }
        }
    }
    __syncthreads();

    const int slot_id = (args.batch_slot_ids != nullptr) ? __ldg(args.batch_slot_ids + tok) : 0;
    const uint8_t* win_cache =
        args.window_cache
            ? (static_cast<const uint8_t*>(args.window_cache) +
               static_cast<std::size_t>(slot_id) * args.window_slot_stride_bytes)
            : nullptr;
    const uint8_t* comp_cache =
        args.compressed_cache
            ? (static_cast<const uint8_t*>(args.compressed_cache) +
               static_cast<std::size_t>(slot_id) * args.compressed_slot_stride_bytes)
            : nullptr;
    const int32_t* bt =
        (args.block_table != nullptr)
            ? (args.block_table + static_cast<std::size_t>(slot_id) * args.block_table_stride)
            : nullptr;

    const int pos = (args.pos_dev != nullptr) ? __ldg(args.pos_dev + tok) : (args.pos_base + tok);
    const int clen =
        (args.compress_len_dev != nullptr) ? __ldg(args.compress_len_dev) : args.compress_len;

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    if (win_cache != nullptr && args.window_size > 0 && args.ring_slots > 0) {
        int win_start = 0;
        int win_end = 0;
        if (args.is_bidirectional_block) {
            const int base_p = (args.pos_dev != nullptr) ? __ldg(args.pos_dev) : args.pos_base;
            win_start = max(0, base_p - args.window_size);
            win_end = base_p + args.batch;
        } else {
            win_start = max(0, pos - args.window_size + 1);
            win_end = pos + 1;
        }
        const int win_len = max(0, win_end - win_start);
        for (int t0 = 0; t0 < win_len; t0 += k_tile_kv) {
            const int n_valid = min(k_tile_kv, win_len - t0);
            if (tid < n_valid) {
                const int p = win_start + t0 + tid;
                s_row_ids[tid] = p % args.ring_slots;
            }
            __syncthreads();
            load_kv_tile_256<Split, KvFmt>(win_cache, s_row_ids, n_valid, true, nullptr,
                                           args.page_tokens, kv_hi, kv_lo);
            __syncthreads();
            run_tile_mma<Split>(n_valid, sm_scale, q_hi, q_lo, kv_hi, kv_lo, s_part, p_tile, m_row,
                                l_row, alpha_row, o_acc);
        }
    }

    __shared__ int s_nv;
    __shared__ int s_idx_pos;
    if (comp_cache != nullptr && clen > 0) {
        const int valid_comp = min(clen, (pos + 1) / args.compress_ratio);
        if (args.selected_indices != nullptr) {
            const int32_t* sel_row =
                args.selected_indices + static_cast<std::size_t>(tok) * args.max_selected;
            int cur_pos = 0;
            while (cur_pos < args.max_selected) {
                if (tid == 0) {
                    int cnt = 0;
                    int cur = cur_pos;
                    while (cnt < k_tile_kv && cur < args.max_selected) {
                        const int32_t r = __ldg(sel_row + cur);
                        ++cur;
                        if (r < 0) {
                            cur = args.max_selected;
                            break;
                        }
                        if (r < valid_comp) {
                            s_row_ids[cnt++] = r;
                        }
                    }
                    s_idx_pos = cur;
                    s_nv = cnt;
                }
                __syncthreads();
                cur_pos = s_idx_pos;
                const int n_valid = s_nv;
                if (n_valid == 0) break;
                load_kv_tile_256<Split, KvFmt>(comp_cache, s_row_ids, n_valid, false, bt,
                                               args.page_tokens, kv_hi, kv_lo);
                __syncthreads();
                run_tile_mma<Split>(n_valid, sm_scale, q_hi, q_lo, kv_hi, kv_lo, s_part, p_tile,
                                    m_row, l_row, alpha_row, o_acc);
            }
        } else {
            for (int r0 = 0; r0 < valid_comp; r0 += k_tile_kv) {
                const int n_valid = min(k_tile_kv, valid_comp - r0);
                if (tid < n_valid) s_row_ids[tid] = r0 + tid;
                __syncthreads();
                load_kv_tile_256<Split, KvFmt>(comp_cache, s_row_ids, n_valid, false, bt,
                                               args.page_tokens, kv_hi, kv_lo);
                __syncthreads();
                run_tile_mma<Split>(n_valid, sm_scale, q_hi, q_lo, kv_hi, kv_lo, s_part, p_tile,
                                    m_row, l_row, alpha_row, o_acc);
            }
        }
    }

    auto calc_norm_scale = [&](int lh) -> float {
        const float m = m_row[lh];
        const float l = l_row[lh];
        if (args.attn_sink != nullptr) {
            const float sk = sink_row[lh];
            const float mf = fmaxf(m, sk);
            const float lf = l * expf(m - mf) + expf(sk - mf);
            return (lf > 0.0f) ? (expf(m - mf) / lf) : 0.0f;
        }
        return (l > 0.0f) ? (1.0f / l) : 0.0f;
    };

    const float sc_a = calc_norm_scale(g);
    const float sc_b = calc_norm_scale(g + 8);
    const int rope_start = k_latent_dim - args.rope_dim;
    auto* out_base = static_cast<__nv_bfloat16*>(args.out_bf16) +
                     static_cast<std::size_t>(tok) * args.q_heads * k_latent_dim;
    const int d_base = warp * 64;

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = d_base + nt * 8 + 2 * t;
        float a0 = o_acc[nt][0] * sc_a;
        float a1 = o_acc[nt][1] * sc_a;
        float b0 = o_acc[nt][2] * sc_b;
        float b1 = o_acc[nt][3] * sc_b;
        if (args.apply_inverse_rope && d >= rope_start) {
            const int pair = (d - rope_start) >> 1;
            const float inv_freq = pair_inv_freq(pair, yc);
            float s = 0.0f;
            float c = 0.0f;
            sincos_cody_waite(static_cast<float>(pos) * inv_freq, s, c);
            const float ce = c * yc.attn_scale;
            const float se = s * yc.attn_scale;
            const float ra0 = fmaf(a0, ce, a1 * se);
            const float ra1 = fmaf(-a0, se, a1 * ce);
            const float rb0 = fmaf(b0, ce, b1 * se);
            const float rb1 = fmaf(-b0, se, b1 * ce);
            a0 = ra0;
            a1 = ra1;
            b0 = rb0;
            b1 = rb1;
        }
        if (h0 + g < args.q_heads) {
            __nv_bfloat16* dst = out_base + static_cast<std::size_t>(h0 + g) * k_latent_dim;
            dst[d] = __float2bfloat16_rn(a0);
            dst[d + 1] = __float2bfloat16_rn(a1);
        }
        if (h0 + g + 8 < args.q_heads) {
            __nv_bfloat16* dst = out_base + static_cast<std::size_t>(h0 + g + 8) * k_latent_dim;
            dst[d] = __float2bfloat16_rn(b0);
            dst[d + 1] = __float2bfloat16_rn(b1);
        }
    }
}

template <bool Split, LatentKvFormat KvFmt>
void launch_dual_branch(const DualBranchArgs& args, const YarnCoeff& yc, float sm_scale,
                        Stream stream) {
    const std::size_t smem = dual_branch_smem_bytes(Split);
    if constexpr (Split) {
        static bool configured = false;
        if (!configured) {
            CUDA_CHECK(cudaFuncSetAttribute(dual_branch_decode_kernel<Split, KvFmt>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
            configured = true;
        }
    }
    const dim3 grid(static_cast<unsigned>(args.batch),
                    static_cast<unsigned>((args.q_heads + k_head_grp - 1) / k_head_grp));
    dual_branch_decode_kernel<Split, KvFmt><<<grid, 256, smem, stream>>>(args, yc, sm_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void dual_branch_decode(const DualBranchArgs& args, Stream stream) {
    SEPPIA_CHECK(args.batch >= 0, "mla::dual_branch_decode: negative batch");
    if (args.batch == 0) return;
    SEPPIA_CHECK(args.q_bf16 != nullptr && args.out_bf16 != nullptr,
                 "mla::dual_branch_decode: null q or out");
    SEPPIA_CHECK(args.head_dim == k_latent_dim && args.q_heads > 0 && args.compress_ratio >= 1,
                 "mla::dual_branch_decode: invalid shape");
    SEPPIA_CHECK(args.block_table == nullptr || args.page_tokens > 0,
                 "mla::dual_branch_decode: invalid page_tokens");
    const float sm_scale =
        args.softmax_scale > 0.0f ? args.softmax_scale : (1.0f / std::sqrt(static_cast<float>(args.head_dim)));
    const YarnCoeff yc = make_yarn_coeff(args.rope);
    const bool split = (args.precision == PrecisionMode::fp16_split);
    if (split) {
        if (args.kv_format == LatentKvFormat::fp16) {
            launch_dual_branch<true, LatentKvFormat::fp16>(args, yc, sm_scale, stream);
        } else {
            launch_dual_branch<true, LatentKvFormat::fp8_fp4>(args, yc, sm_scale, stream);
        }
    } else {
        if (args.kv_format == LatentKvFormat::fp16) {
            launch_dual_branch<false, LatentKvFormat::fp16>(args, yc, sm_scale, stream);
        } else {
            launch_dual_branch<false, LatentKvFormat::fp8_fp4>(args, yc, sm_scale, stream);
        }
    }
}

}  // namespace seppia::kernels::attn::mla
