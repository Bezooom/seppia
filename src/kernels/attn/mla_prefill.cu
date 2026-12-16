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

namespace seppia::kernels::attn::mla {
namespace {

using namespace detail;

constexpr int k_tc_ld = 520;
constexpr int k_tile_q = 16;
constexpr int k_tile_kv = 16;
constexpr int k_invalid_row = 0x7FFFFFFF;

constexpr std::size_t dual_branch_prefill_smem_bytes(bool split_prec) noexcept {
    const std::size_t q_bytes = k_tile_q * k_tc_ld * sizeof(__half);
    const std::size_t kv_bytes = k_tile_kv * k_tc_ld * sizeof(__half);
    const std::size_t s_bytes = 8u * k_tile_q * k_tile_kv * sizeof(float);
    const std::size_t p_bytes = k_tile_q * k_tile_kv * sizeof(__half);
    const std::size_t row_bytes = 3u * k_tile_q * sizeof(float);
    return (split_prec ? 2u : 1u) * (q_bytes + kv_bytes) + s_bytes + p_bytes + row_bytes + 256u;
}

template <bool Split, LatentKvFormat KvFmt>
__device__ __forceinline__ void load_kv_tile_prefill_256(const uint8_t* __restrict__ cache_base,
                                                         const int32_t* __restrict__ row_ids,
                                                         int n_valid, bool is_window,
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
                reinterpret_cast<__half2*>(dst_hi)[d2] =
                    __halves2half2(__float2half(0.0f), __float2half(0.0f));
                if constexpr (Split) {
                    reinterpret_cast<__half2*>(dst_lo)[d2] =
                        __halves2half2(__float2half(0.0f), __float2half(0.0f));
                }
            }
            continue;
        }
        const int row = row_ids[r];
        const std::size_t off = is_window ? (static_cast<std::size_t>(row) * rbytes)
                                          : paged_row_offset(row, rbytes, block_table, page_tokens);
        const uint8_t* src = cache_base + off;
        for (int d2 = lane; d2 < k_latent_dim / 2; d2 += 32) {
            float v0 = 0.0f;
            float v1 = 0.0f;
            if constexpr (KvFmt == LatentKvFormat::fp16) {
                dequant_latent_fp16_elem2(src, d2, v0, v1);
            } else if (is_window) {
                dequant_window_fp8_elem2(src, d2, v0, v1);
            } else {
                dequant_compressed_fp4_elem2(src, d2, v0, v1);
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
__device__ __forceinline__ void run_prefill_tile_mma(int n_valid, float softmax_scale,
                                                     const uint16_t* __restrict__ qmask,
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
        float* sw = s_part + warp * (k_tile_q * k_tile_kv);
        sw[g * k_tile_kv + nh * 8 + 2 * t] = acc[0];
        sw[g * k_tile_kv + nh * 8 + 2 * t + 1] = acc[1];
        sw[(g + 8) * k_tile_kv + nh * 8 + 2 * t] = acc[2];
        sw[(g + 8) * k_tile_kv + nh * 8 + 2 * t + 1] = acc[3];
    }
    __syncthreads();

    {
        const int q = tid >> 4;
        const int j = tid & 15;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            s += s_part[(w * k_tile_q + q) * k_tile_kv + j];
        }
        const bool valid_qj = (j < n_valid) && ((qmask[j] & static_cast<uint16_t>(1u << q)) != 0u);
        s = valid_qj ? (s * softmax_scale) : -CUDART_INF_F;

        float tile_m = s;
        const uint32_t hmask = 0xFFFFu << ((tid & 31) & ~15);
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 8));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 4));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 2));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(hmask, tile_m, 1));

        float m_old = (j == 0) ? m_row[q] : 0.0f;
        m_old = __shfl_sync(hmask, m_old, (tid & 31) & ~15);
        const bool any_valid = (tile_m > -1e29f);
        const float m_new = any_valid ? fmaxf(m_old, tile_m) : m_old;
        const float alpha = any_valid ? expf(m_old - m_new) : 1.0f;
        const float p = valid_qj ? expf(s - m_new) : 0.0f;
        float tile_l = p;
        tile_l += __shfl_xor_sync(hmask, tile_l, 8);
        tile_l += __shfl_xor_sync(hmask, tile_l, 4);
        tile_l += __shfl_xor_sync(hmask, tile_l, 2);
        tile_l += __shfl_xor_sync(hmask, tile_l, 1);

        p_tile[q * k_tile_kv + j] = __float2half_rn(p);
        if (j == 0) {
            m_row[q] = m_new;
            l_row[q] = l_row[q] * alpha + tile_l;
            alpha_row[q] = alpha;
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
dual_branch_prefill_kernel(DualBranchArgs args, YarnCoeff yc, float sm_scale) {
    extern __shared__ __align__(16) uint8_t dyn_smem[];
    uint8_t* ptr = dyn_smem;
    auto* q_hi = reinterpret_cast<__half*>(ptr);
    ptr += k_tile_q * k_tc_ld * sizeof(__half);
    auto* kv_hi = reinterpret_cast<__half*>(ptr);
    ptr += k_tile_kv * k_tc_ld * sizeof(__half);
    __half* q_lo = nullptr;
    __half* kv_lo = nullptr;
    if constexpr (Split) {
        q_lo = reinterpret_cast<__half*>(ptr);
        ptr += k_tile_q * k_tc_ld * sizeof(__half);
        kv_lo = reinterpret_cast<__half*>(ptr);
        ptr += k_tile_kv * k_tc_ld * sizeof(__half);
    }
    auto* s_part = reinterpret_cast<float*>(ptr);
    ptr += 8u * k_tile_q * k_tile_kv * sizeof(float);
    auto* p_tile = reinterpret_cast<__half*>(ptr);
    ptr += k_tile_q * k_tile_kv * sizeof(__half);
    auto* m_row = reinterpret_cast<float*>(ptr);
    ptr += k_tile_q * sizeof(float);
    auto* l_row = reinterpret_cast<float*>(ptr);
    ptr += k_tile_q * sizeof(float);
    auto* alpha_row = reinterpret_cast<float*>(ptr);

    __shared__ int32_t s_row_ids[k_tile_kv];
    __shared__ uint16_t s_qmask[k_tile_kv];
    __shared__ int32_t s_qpos[k_tile_q];
    __shared__ int32_t s_qcomp[k_tile_q];
    __shared__ int s_nv;

    const int t0 = static_cast<int>(blockIdx.x) * k_tile_q;
    const int n_q = min(k_tile_q, args.batch - t0);
    const int h = static_cast<int>(blockIdx.y);
    if (n_q <= 0 || h >= args.q_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int clen =
        (args.compress_len_dev != nullptr) ? __ldg(args.compress_len_dev) : args.compress_len;

    if (tid < k_tile_q) {
        m_row[tid] = -1e30f;
        l_row[tid] = 0.0f;
        alpha_row[tid] = 1.0f;
        if (tid < n_q) {
            const int tok = t0 + tid;
            const int p =
                (args.pos_dev != nullptr) ? __ldg(args.pos_dev + tok) : (args.pos_base + tok);
            s_qpos[tid] = p;
            s_qcomp[tid] = (clen > 0) ? min(clen, (p + 1) / args.compress_ratio) : 0;
        } else {
            s_qpos[tid] = 0;
            s_qcomp[tid] = 0;
        }
    }

    const auto* q_all = static_cast<const __nv_bfloat16*>(args.q_bf16);
    for (int lq = warp; lq < k_tile_q; lq += 8) {
        __half* qh_dst = q_hi + lq * k_tc_ld;
        __half* ql_dst = Split ? (q_lo + lq * k_tc_ld) : nullptr;
        if (lq < n_q) {
            const __nv_bfloat16* qr =
                q_all + (static_cast<std::size_t>(t0 + lq) * args.q_heads + h) * k_latent_dim;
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
                reinterpret_cast<__half2*>(qh_dst)[d2] =
                    __halves2half2(__float2half(0.0f), __float2half(0.0f));
                if constexpr (Split) {
                    reinterpret_cast<__half2*>(ql_dst)[d2] =
                        __halves2half2(__float2half(0.0f), __float2half(0.0f));
                }
            }
        }
    }
    __syncthreads();

    const uint8_t* win_cache = static_cast<const uint8_t*>(args.window_cache);
    const uint8_t* comp_cache = static_cast<const uint8_t*>(args.compressed_cache);
    const int32_t* bt = args.block_table;

    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    if (win_cache != nullptr && args.window_size > 0 && args.ring_slots > 0) {
        int win_min = s_qpos[0];
        int win_max = s_qpos[0];
        for (int q = 1; q < n_q; ++q) {
            win_min = min(win_min, s_qpos[q]);
            win_max = max(win_max, s_qpos[q]);
        }
        int win_start = 0;
        int win_end = 0;
        if (args.is_bidirectional_block) {
            const int base_p = (args.pos_dev != nullptr) ? __ldg(args.pos_dev) : args.pos_base;
            win_start = max(0, base_p - args.window_size);
            win_end = base_p + args.batch;
        } else {
            win_start = max(0, win_min - args.window_size + 1);
            win_end = win_max + 1;
        }
        const int win_len = max(0, win_end - win_start);
        const uint16_t all_q_mask = static_cast<uint16_t>((1u << n_q) - 1u);
        for (int kv0 = 0; kv0 < win_len; kv0 += k_tile_kv) {
            const int n_valid = min(k_tile_kv, win_len - kv0);
            if (tid < k_tile_kv) {
                if (tid < n_valid) {
                    const int p = win_start + kv0 + tid;
                    s_row_ids[tid] = p % args.ring_slots;
                    if (args.is_bidirectional_block) {
                        s_qmask[tid] = all_q_mask;
                    } else {
                        uint16_t m = 0u;
                        for (int q = 0; q < n_q; ++q) {
                            const int qp = s_qpos[q];
                            if (p <= qp && p >= qp - args.window_size + 1) {
                                m |= static_cast<uint16_t>(1u << q);
                            }
                        }
                        s_qmask[tid] = m;
                    }
                } else {
                    s_row_ids[tid] = 0;
                    s_qmask[tid] = 0u;
                }
            }
            __syncthreads();
            load_kv_tile_prefill_256<Split, KvFmt>(win_cache, s_row_ids, n_valid, true, nullptr,
                                                   args.page_tokens, kv_hi, kv_lo);
            __syncthreads();
            run_prefill_tile_mma<Split>(n_valid, sm_scale, s_qmask, q_hi, q_lo, kv_hi, kv_lo,
                                        s_part, p_tile, m_row, l_row, alpha_row, o_acc);
        }
    }

    if (comp_cache != nullptr && clen > 0) {
        if (args.selected_indices == nullptr) {
            int max_comp = 0;
            for (int q = 0; q < n_q; ++q) max_comp = max(max_comp, s_qcomp[q]);
            for (int r0 = 0; r0 < max_comp; r0 += k_tile_kv) {
                const int n_valid = min(k_tile_kv, max_comp - r0);
                if (tid < k_tile_kv) {
                    if (tid < n_valid) {
                        const int r = r0 + tid;
                        s_row_ids[tid] = r;
                        uint16_t m = 0u;
                        for (int q = 0; q < n_q; ++q) {
                            if (r < s_qcomp[q]) m |= static_cast<uint16_t>(1u << q);
                        }
                        s_qmask[tid] = m;
                    } else {
                        s_row_ids[tid] = 0;
                        s_qmask[tid] = 0u;
                    }
                }
                __syncthreads();
                load_kv_tile_prefill_256<Split, KvFmt>(comp_cache, s_row_ids, n_valid, false, bt,
                                                       args.page_tokens, kv_hi, kv_lo);
                __syncthreads();
                run_prefill_tile_mma<Split>(n_valid, sm_scale, s_qmask, q_hi, q_lo, kv_hi, kv_lo,
                                            s_part, p_tile, m_row, l_row, alpha_row, o_acc);
            }
        } else {
            int q_cur = 0;
            int q_next = k_invalid_row;
            const int32_t* my_sel =
                (tid < n_q)
                    ? (args.selected_indices + static_cast<std::size_t>(t0 + tid) * args.max_selected)
                    : nullptr;
            const int my_vcomp = (tid < n_q) ? s_qcomp[tid] : 0;

            auto advance_q = [&]() {
                q_next = k_invalid_row;
                if (my_sel == nullptr) return;
                while (q_cur < args.max_selected) {
                    const int32_t r = __ldg(my_sel + q_cur);
                    ++q_cur;
                    if (r < 0) {
                        q_cur = args.max_selected;
                        return;
                    }
                    if (r < my_vcomp) {
                        q_next = r;
                        return;
                    }
                }
            };

            if (tid < 16) advance_q();

            for (;;) {
                if (tid < 16) {
                    int cnt = 0;
                    for (int j = 0; j < k_tile_kv; ++j) {
                        int mn = q_next;
                        mn = min(mn, __shfl_xor_sync(0x0000FFFFu, mn, 8));
                        mn = min(mn, __shfl_xor_sync(0x0000FFFFu, mn, 4));
                        mn = min(mn, __shfl_xor_sync(0x0000FFFFu, mn, 2));
                        mn = min(mn, __shfl_xor_sync(0x0000FFFFu, mn, 1));
                        if (mn == k_invalid_row) break;
                        const uint32_t match = __ballot_sync(0x0000FFFFu, q_next == mn);
                        if (tid == 0) {
                            s_row_ids[j] = mn;
                            s_qmask[j] = static_cast<uint16_t>(match & 0xFFFFu);
                        }
                        if (q_next == mn) advance_q();
                        ++cnt;
                    }
                    if (tid == 0) s_nv = cnt;
                }
                __syncthreads();
                const int n_valid = s_nv;
                if (n_valid == 0) break;
                load_kv_tile_prefill_256<Split, KvFmt>(comp_cache, s_row_ids, n_valid, false, bt,
                                                       args.page_tokens, kv_hi, kv_lo);
                __syncthreads();
                run_prefill_tile_mma<Split>(n_valid, sm_scale, s_qmask, q_hi, q_lo, kv_hi, kv_lo,
                                            s_part, p_tile, m_row, l_row, alpha_row, o_acc);
            }
        }
    }

    const float sink_val = (args.attn_sink != nullptr) ? __ldg(args.attn_sink + h) : -CUDART_INF_F;
    auto calc_norm_scale = [&](int lq) -> float {
        const float m = m_row[lq];
        const float l = l_row[lq];
        if (args.attn_sink != nullptr) {
            const float mf = fmaxf(m, sink_val);
            const float lf = l * expf(m - mf) + expf(sink_val - mf);
            return (lf > 0.0f) ? (expf(m - mf) / lf) : 0.0f;
        }
        return (l > 0.0f) ? (1.0f / l) : 0.0f;
    };

    const float sc_a = calc_norm_scale(g);
    const float sc_b = calc_norm_scale(g + 8);
    const int pos_a = s_qpos[g];
    const int pos_b = s_qpos[g + 8];
    const int rope_start = k_latent_dim - args.rope_dim;
    auto* out_all = static_cast<__nv_bfloat16*>(args.out_bf16);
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
            if (g < n_q) {
                float s = 0.0f;
                float c = 0.0f;
                sincos_cody_waite(static_cast<float>(pos_a) * inv_freq, s, c);
                const float ce = c * yc.attn_scale;
                const float se = s * yc.attn_scale;
                const float ra0 = fmaf(a0, ce, a1 * se);
                const float ra1 = fmaf(-a0, se, a1 * ce);
                a0 = ra0;
                a1 = ra1;
            }
            if (g + 8 < n_q) {
                float s = 0.0f;
                float c = 0.0f;
                sincos_cody_waite(static_cast<float>(pos_b) * inv_freq, s, c);
                const float ce = c * yc.attn_scale;
                const float se = s * yc.attn_scale;
                const float rb0 = fmaf(b0, ce, b1 * se);
                const float rb1 = fmaf(-b0, se, b1 * ce);
                b0 = rb0;
                b1 = rb1;
            }
        }
        if (g < n_q) {
            __nv_bfloat16* dst =
                out_all + (static_cast<std::size_t>(t0 + g) * args.q_heads + h) * k_latent_dim;
            dst[d] = __float2bfloat16_rn(a0);
            dst[d + 1] = __float2bfloat16_rn(a1);
        }
        if (g + 8 < n_q) {
            __nv_bfloat16* dst =
                out_all + (static_cast<std::size_t>(t0 + g + 8) * args.q_heads + h) * k_latent_dim;
            dst[d] = __float2bfloat16_rn(b0);
            dst[d + 1] = __float2bfloat16_rn(b1);
        }
    }
}

template <bool Split, LatentKvFormat KvFmt>
void launch_dual_branch_prefill(const DualBranchArgs& args, const YarnCoeff& yc, float sm_scale,
                                Stream stream) {
    const std::size_t smem = dual_branch_prefill_smem_bytes(Split);
    if constexpr (Split) {
        static bool configured = false;
        if (!configured) {
            CUDA_CHECK(cudaFuncSetAttribute(dual_branch_prefill_kernel<Split, KvFmt>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
            configured = true;
        }
    }
    const dim3 grid(static_cast<unsigned>((args.batch + k_tile_q - 1) / k_tile_q),
                    static_cast<unsigned>(args.q_heads));
    dual_branch_prefill_kernel<Split, KvFmt><<<grid, 256, smem, stream>>>(args, yc, sm_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void dual_branch_prefill(const DualBranchArgs& args, Stream stream) {
    SEPPIA_CHECK(args.batch >= 0, "mla::dual_branch_prefill: negative batch");
    if (args.batch == 0) return;
    if (args.batch < 4 || args.batch_slot_ids != nullptr) {
        dual_branch_decode(args, stream);
        return;
    }
    SEPPIA_CHECK(args.q_bf16 != nullptr && args.out_bf16 != nullptr,
                 "mla::dual_branch_prefill: null q or out");
    SEPPIA_CHECK(args.head_dim == k_latent_dim && args.q_heads > 0 && args.compress_ratio >= 1,
                 "mla::dual_branch_prefill: invalid shape");
    SEPPIA_CHECK(args.block_table == nullptr || args.page_tokens > 0,
                 "mla::dual_branch_prefill: invalid page_tokens");
    const float sm_scale =
        args.softmax_scale > 0.0f ? args.softmax_scale
                                  : (1.0f / std::sqrt(static_cast<float>(args.head_dim)));
    const YarnCoeff yc = make_yarn_coeff(args.rope);
    const bool split = (args.precision == PrecisionMode::fp16_split);
    if (split) {
        if (args.kv_format == LatentKvFormat::fp16) {
            launch_dual_branch_prefill<true, LatentKvFormat::fp16>(args, yc, sm_scale, stream);
        } else {
            launch_dual_branch_prefill<true, LatentKvFormat::fp8_fp4>(args, yc, sm_scale, stream);
        }
    } else {
        if (args.kv_format == LatentKvFormat::fp16) {
            launch_dual_branch_prefill<false, LatentKvFormat::fp16>(args, yc, sm_scale, stream);
        } else {
            launch_dual_branch_prefill<false, LatentKvFormat::fp8_fp4>(args, yc, sm_scale, stream);
        }
    }
}

}  // namespace seppia::kernels::attn::mla
