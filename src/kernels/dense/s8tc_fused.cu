#include "kernels/dense/s8tc_device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

__device__ __forceinline__ void emit_swiglu_bf16_q8(float g_sum, float u_sum, uint16_t* out_bf16,
                                                    std::size_t out_off, int32_t* q8_qs_out,
                                                    float2* q8_ds_out, std::size_t out_blk,
                                                    int lane) {
    const float gf = round_bf16(g_sum);
    const float uf = round_bf16(u_sum);
    const uint16_t bf_bits = f32_to_bf16_bits((gf / (1.0f + expf(-gf))) * uf);
    if (out_bf16 != nullptr) out_bf16[out_off] = bf_bits;
    if (q8_qs_out != nullptr) emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
}

template <weights::DenseFormat Fmt, int BT, l2::Evict Evict, int MTile = BT * 8>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(256, 2)
#else
__global__ void __launch_bounds__(256)
#endif
s8tc_gated_mix_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                      uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                      std::size_t tap_row_elems, std::size_t tap_col_offset,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                      int group_dim, int cols, int active_m) {
    static_assert(MTile >= 1 && MTile <= BT * 8);
    const int m_off = static_cast<int>(blockIdx.y) * MTile;
    if (m_off >= active_m) return;
    const int loc_m = min(MTile, active_m - m_off);
    const int qblk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_dt = wid & 1;
    const int wid_s = wid >> 1;
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx = wid_s * tiles_per_group + qblk * 2 + wid_dt;

    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const int32_t* q8_qs_sub =
        q8_qs + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks) * 8u;
    const float2* q8_ds_sub =
        q8_ds + static_cast<std::size_t>(m_off) * static_cast<std::size_t>(n_blks);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }

    accumulate_s8tc_k_loop<Fmt, BT, Evict>(tp, n_blks, lane, gid, gth, wpol, q8_qs_sub, q8_ds_sub,
                                           loc_m, acc);

    constexpr int k_sm_m = (MTile < 8) ? MTile : 8;
    __shared__ float s_acc[4][k_sm_m][32];
    const int lr0 = wid_dt * 16 + gid;
    const int lr1 = lr0 + 8;
    const int d0 = qblk * 32 + lr0;
    const int d1 = qblk * 32 + lr1;
    const std::size_t hc_dim = static_cast<std::size_t>(group_dim) * 4u;
    const std::size_t grp_off = static_cast<std::size_t>(wid_s) * static_cast<std::size_t>(group_dim);

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        const int lt0 = m_base + 2 * gth;
        const int lt1 = lt0 + 1;
        if (lt0 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt0) * hc_dim + grp_off;
            const float sig0 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][0])));
            const float sig2 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][2])));
            s_acc[wid_s][2 * gth][lr0] = sig0 * __bfloat162float(pdl_ldg_dep_bf16(nr + d0));
            s_acc[wid_s][2 * gth][lr1] = sig2 * __bfloat162float(pdl_ldg_dep_bf16(nr + d1));
        }
        if (lt1 < loc_m) {
            const __nv_bfloat16* nr = xn + static_cast<std::size_t>(m_off + lt1) * hc_dim + grp_off;
            const float sig1 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][1])));
            const float sig3 = 1.0f / (1.0f + expf(-round_bf16(acc[bt][3])));
            s_acc[wid_s][2 * gth + 1][lr0] = sig1 * __bfloat162float(pdl_ldg_dep_bf16(nr + d0));
            s_acc[wid_s][2 * gth + 1][lr1] = sig3 * __bfloat162float(pdl_ldg_dep_bf16(nr + d1));
        }
        __syncthreads();

        const int lt = m_base + wid;
        if (lt < loc_m) {
            const float mix = (s_acc[0][wid][lane] + s_acc[1][wid][lane]) +
                              (s_acc[2][wid][lane] + s_acc[3][wid][lane]);
            const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
            const int gm = m_off + lt;
            const int d = qblk * 32 + lane;
            out_bf16[static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim) + d] =
                bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
            if (q8_qs_out != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(gm) * static_cast<std::size_t>(group_dim >> 5) +
                    static_cast<std::size_t>(qblk);
                emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int SplitS, int BT, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(512, (BT >= 3) ? 1 : 2)
s8tc_gated_mix_split_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                            float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                            uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                            std::size_t tap_row_elems, std::size_t tap_col_offset,
                            int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                            int group_dim, int active_m) {
    static_assert(SplitS == 1 || SplitS == 4);
    static_assert(!IsM1 || BT == 1);
    constexpr int k_groups_per_cta = 4 / SplitS;
    constexpr int k_k_warps = (SplitS == 1) ? 2 : 8;
    constexpr int k_m_slots = IsM1 ? 1 : 8;
    const int qblk = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int wid_k = wid & (k_k_warps - 1);
    const int wid_dt = (SplitS == 4) ? (wid >> 3) : ((wid >> 1) & 1);
    const int local_s = (SplitS == 4) ? 0 : (wid >> 2);
    const int grp_s = sp * k_groups_per_cta + local_s;
    const int tiles_per_group = group_dim >> 4;
    const int tile_idx = grp_s * tiles_per_group + qblk * 2 + wid_dt;
    const int m_eff = IsM1 ? 1 : active_m;

    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const int blk0 = wid_k * (8 / k_k_warps);
    const uint8_t* tp =
        w_tiles + (static_cast<std::size_t>(tile_idx) * 8u + static_cast<std::size_t>(blk0)) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }
    if constexpr (SplitS == 4) {
        const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
        pdl_wait();
        mma_raw_tile_step<Fmt, BT, IsM1>(r0, q8_qs, q8_ds, 8, blk0, m_eff, gid, gth, acc);
    } else if constexpr (BT >= 2 || Fmt == weights::DenseFormat::iq3_xxs ||
                         Fmt == weights::DenseFormat::iq3_s) {
        pdl_wait();
#pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            const RawTile<Fmt> r =
                fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(i) * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT, IsM1>(r, q8_qs, q8_ds, 8, blk0 + i, m_eff, gid, gth, acc);
        }
    } else {
        const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
        const RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
        const RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
        const RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
        pdl_wait();
        mma_raw_tile_step<Fmt, 1, IsM1>(r0, q8_qs, q8_ds, 8, blk0 + 0, m_eff, gid, gth, acc);
        mma_raw_tile_step<Fmt, 1, IsM1>(r1, q8_qs, q8_ds, 8, blk0 + 1, m_eff, gid, gth, acc);
        mma_raw_tile_step<Fmt, 1, IsM1>(r2, q8_qs, q8_ds, 8, blk0 + 2, m_eff, gid, gth, acc);
        mma_raw_tile_step<Fmt, 1, IsM1>(r3, q8_qs, q8_ds, 8, blk0 + 3, m_eff, gid, gth, acc);
    }

    __shared__ float s_k[k_groups_per_cta][k_k_warps][k_m_slots][32];
    const int lr0 = wid_dt * 16 + gid;
    const int d = qblk * 32 + lane;
    const std::size_t gd = static_cast<std::size_t>(group_dim);

    if constexpr (IsM1) {
        (void)tap_row_elems;
        if (gth == 0) {
            s_k[local_s][wid_k][0][lr0] = acc[0][0];
            s_k[local_s][wid_k][0][lr0 + 8] = acc[0][2];
        }
        __syncthreads();
        float mix = 0.0f;
        if constexpr (SplitS == 4) {
            if (wid != 0) {
                pdl_trigger();
                return;
            }
            const float raw =
                ((s_k[0][0][0][lane] + s_k[0][1][0][lane]) +
                 (s_k[0][2][0][lane] + s_k[0][3][0][lane])) +
                ((s_k[0][4][0][lane] + s_k[0][5][0][lane]) +
                 (s_k[0][6][0][lane] + s_k[0][7][0][lane]));
            const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
            mix = sig *
                  __bfloat162float(pdl_ldg_dep_bf16(xn + static_cast<std::size_t>(sp) * gd + d));
            const std::size_t dst_idx = static_cast<std::size_t>(qblk * 4 + sp) * 32u +
                                        static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, mix);
            __syncwarp();
            uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, qblk, 4) : 0u;
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
            if (is_last == 0u) {
                pdl_trigger();
                return;
            }
            const float* pbase = split_partial + static_cast<std::size_t>(qblk * 4) * 32u +
                                 static_cast<std::size_t>(lane);
            mix = (__ldcg(pbase) + __ldcg(pbase + 32u)) +
                  (__ldcg(pbase + 64u) + __ldcg(pbase + 96u));
        } else {
            (void)split_partial;
            (void)split_done;
            if (wid < k_groups_per_cta) {
                const int gs = sp * k_groups_per_cta + wid;
                const float raw = s_k[wid][0][0][lane] + s_k[wid][1][0][lane];
                const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
                s_k[wid][0][0][lane] = sig * __bfloat162float(pdl_ldg_dep_bf16(
                                                 xn + static_cast<std::size_t>(gs) * gd + d));
            }
            __syncthreads();
            if (wid != 0) {
                pdl_trigger();
                return;
            }
            mix = (s_k[0][0][0][lane] + s_k[1][0][0][lane]) +
                  (s_k[2][0][0][lane] + s_k[3][0][0][lane]);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[d] = bf_bits;
        if (tap_out != nullptr) tap_out[tap_col_offset + d] = bf_bits;
        if (q8_qs_out != nullptr) {
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(qblk), lane);
        }
        pdl_trigger();
        return;
    }

    const std::size_t hc_dim = gd * 4u;
    if constexpr (SplitS == 1) {
        (void)split_partial;
        (void)split_done;
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt > 0) __syncthreads();
            const int m_base = bt * 8;
            const int lt0 = 2 * gth;
            const int lt1 = lt0 + 1;
            if (m_base + lt0 < m_eff) {
                s_k[local_s][wid_k][lt0][lr0] = acc[bt][0];
                s_k[local_s][wid_k][lt0][lr0 + 8] = acc[bt][2];
            }
            if (m_base + lt1 < m_eff) {
                s_k[local_s][wid_k][lt1][lr0] = acc[bt][1];
                s_k[local_s][wid_k][lt1][lr0 + 8] = acc[bt][3];
            }
            __syncthreads();
            const int gm = m_base + wid;
            if (wid < 8 && gm < m_eff) {
                const __nv_bfloat16* x_row = xn + static_cast<std::size_t>(gm) * hc_dim;
                float mix = 0.0f;
#pragma unroll
                for (int ls = 0; ls < 4; ++ls) {
                    const float raw = s_k[ls][0][wid][lane] + s_k[ls][1][wid][lane];
                    const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
                    mix += sig * __bfloat162float(
                                     pdl_ldg_dep_bf16(x_row + static_cast<std::size_t>(ls) * gd + d));
                }
                const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
                out_bf16[static_cast<std::size_t>(gm) * gd + d] = bf_bits;
                if (tap_out != nullptr) {
                    tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] =
                        bf_bits;
                }
                if (q8_qs_out != nullptr) {
                    const std::size_t blk =
                        static_cast<std::size_t>(gm) * static_cast<std::size_t>(gd >> 5) +
                        static_cast<std::size_t>(qblk);
                    emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
                }
            }
        }
        pdl_trigger();
        return;
    }

    __shared__ uint32_t s_last;
    const std::size_t step_stride = static_cast<std::size_t>(m_eff) * 32u;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        if (bt > 0) __syncthreads();
        const int m_base = bt * 8;
        const int lt0 = 2 * gth;
        const int lt1 = lt0 + 1;
        if (m_base + lt0 < m_eff) {
            s_k[0][wid_k][lt0][lr0] = acc[bt][0];
            s_k[0][wid_k][lt0][lr0 + 8] = acc[bt][2];
        }
        if (m_base + lt1 < m_eff) {
            s_k[0][wid_k][lt1][lr0] = acc[bt][1];
            s_k[0][wid_k][lt1][lr0 + 8] = acc[bt][3];
        }
        __syncthreads();
        const int gm = m_base + wid;
        if (wid < 8 && gm < m_eff) {
            const __nv_bfloat16* x_row = xn + static_cast<std::size_t>(gm) * hc_dim;
            const float raw =
                ((s_k[0][0][wid][lane] + s_k[0][1][wid][lane]) +
                 (s_k[0][2][wid][lane] + s_k[0][3][wid][lane])) +
                ((s_k[0][4][wid][lane] + s_k[0][5][wid][lane]) +
                 (s_k[0][6][wid][lane] + s_k[0][7][wid][lane]));
            const float sig = 1.0f / (1.0f + expf(-round_bf16(raw)));
            const float mix =
                sig * __bfloat162float(
                          pdl_ldg_dep_bf16(x_row + static_cast<std::size_t>(sp) * gd + d));
            const std::size_t dst_idx = static_cast<std::size_t>(qblk * 4 + sp) * step_stride +
                                        static_cast<std::size_t>(gm) * 32u +
                                        static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, mix);
        }
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, qblk, 4);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    for (int gm = wid; gm < m_eff; gm += 16) {
        const std::size_t p_base = static_cast<std::size_t>(qblk * 4) * step_stride +
                                   static_cast<std::size_t>(gm) * 32u +
                                   static_cast<std::size_t>(lane);
        const float total = sum_splitk_partials_cg(split_partial + p_base, 4, step_stride);
        const uint16_t bf_bits = f32_to_bf16_bits(total * 0.25f);
        out_bf16[static_cast<std::size_t>(gm) * gd + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
        if (q8_qs_out != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(gm) * static_cast<std::size_t>(gd >> 5) +
                static_cast<std::size_t>(qblk);
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, l2::Evict Evict, int Warps = 8>
__global__ void __launch_bounds__(Warps * 32, (Warps == 16) ? ((BT >= 3) ? 1 : 2) : 3)
s8tc_silu_q8_fused_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                          uint32_t* __restrict__ split_done, uint16_t* __restrict__ silu_bf16_out,
                          float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
                          float2* __restrict__ q8_ds_out, int rows, int cols, int active_m,
                          int silu_rows, int tail_rows, float pre_scale, float tail_scale) {
    static_assert(!IsM1 || BT == 1);
    static_assert(Warps == 8 || Warps == 16);
    constexpr int k_warps = Warps;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int bx = tile_idx >> 1;
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const bool single_tile = ((bx * 2 + 1) * 16 >= rows);
    const int row0 = tile_idx * 16;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + wid;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }
    if (row0 < rows && blk_start < blk1) {
        const uint8_t* tp =
            w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
        constexpr bool k_iq3 =
            (Fmt == weights::DenseFormat::iq3_xxs || Fmt == weights::DenseFormat::iq3_s);
        if constexpr (BT >= 2 && (k_iq3 || (BT == 4 && (Fmt == weights::DenseFormat::q3_k ||
                                                        Fmt == weights::DenseFormat::q4_k ||
                                                        Fmt == weights::DenseFormat::q5_k ||
                                                        Fmt == weights::DenseFormat::q6_k ||
                                                        Fmt == weights::DenseFormat::iq4_xs ||
                                                        Fmt == weights::DenseFormat::iq4_nl)))) {
            pdl_wait();
#pragma unroll 1
            for (int blk = blk_start; blk < blk1; blk += k_warps) {
                const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m,
                                                       gid, gth, acc);
            }
        } else if constexpr (BT == 1 && !k_iq3) {
            if (blk1 - blk0 == 4 * k_warps) {
                const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start + 0 * k_warps) * k_tb, lane, gid, wpol);
                const RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start + 1 * k_warps) * k_tb, lane, gid, wpol);
                const RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start + 2 * k_warps) * k_tb, lane, gid, wpol);
                const RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start + 3 * k_warps) * k_tb, lane, gid, wpol);
                pdl_wait();
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r0, q8_qs, q8_ds, n_blks,
                                                      blk_start + 0 * k_warps, active_m, gid, gth,
                                                      acc);
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r1, q8_qs, q8_ds, n_blks,
                                                      blk_start + 1 * k_warps, active_m, gid, gth,
                                                      acc);
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r2, q8_qs, q8_ds, n_blks,
                                                      blk_start + 2 * k_warps, active_m, gid, gth,
                                                      acc);
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r3, q8_qs, q8_ds, n_blks,
                                                      blk_start + 3 * k_warps, active_m, gid, gth,
                                                      acc);
            } else if (blk1 - blk0 == 2 * k_warps) {
                const RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
                const RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start + k_warps) * k_tb, lane, gid, wpol);
                pdl_wait();
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r0, q8_qs, q8_ds, n_blks, blk_start, active_m,
                                                      gid, gth, acc);
                mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(r1, q8_qs, q8_ds, n_blks, blk_start + k_warps,
                                                      active_m, gid, gth, acc);
            } else {
                RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
                pdl_wait();
#pragma unroll 1
                for (int blk = blk_start; blk < blk1; blk += k_warps) {
                    RawTile<Fmt> nxt{};
                    if (blk + k_warps < blk1) {
                        nxt = fetch_raw_tile<Fmt, Evict>(
                            tp + static_cast<std::size_t>(blk + k_warps) * k_tb, lane, gid, wpol);
                    }
                    mma_raw_tile_step<Fmt, 1, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m,
                                                          gid, gth, acc);
                    cur = nxt;
                }
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
            pdl_wait();
#pragma unroll 1
            for (int blk = blk_start; blk < blk1; blk += k_warps) {
                RawTile<Fmt> nxt{};
                if (blk + k_warps < blk1) {
                    nxt = fetch_raw_tile<Fmt, Evict>(
                        tp + static_cast<std::size_t>(blk + k_warps) * k_tb, lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m,
                                                       gid, gth, acc);
                cur = nxt;
            }
        }
    } else {
        pdl_wait();
    }

    const int arrivals = single_tile ? split_k : (2 * split_k);
    if constexpr (IsM1) {
        if constexpr (m1_use_dp4a(Fmt)) {
            acc[0][0] = gth_reduce_sum(acc[0][0]);
            acc[0][2] = gth_reduce_sum(acc[0][2]);
        }
        __shared__ float sm1[k_warps][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (wid != 0) {
            pdl_trigger();
            return;
        }

        if (lane < 16) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < k_warps; ++w) s += sm1[w][lane];
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * 16u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, s);
        }
        __syncwarp();

        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, arrivals) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u) {
            pdl_trigger();
            return;
        }

        const int r_base = bx * 32;
        const int row = r_base + lane;
        const int ht = lane >> 4;
        const int r16 = lane & 15;
        const int rd_tile = bx * 2 + ht;
        const std::size_t p_base =
            static_cast<std::size_t>(rd_tile * split_k) * 16u + static_cast<std::size_t>(r16);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 16u);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) silu_bf16_out[row] = bf_bits;
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 16u);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[lane] = tail_scale / (1.0f + expf(-scaled));
        }
        pdl_trigger();
        return;
    }

    __shared__ float sm[k_warps][16][8];
    __shared__ uint32_t s_last;
    const std::size_t step_stride = static_cast<std::size_t>(active_m) * 16u;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        if (bt > 0) __syncthreads();
        sm[wid][gid][2 * gth] = acc[bt][0];
        sm[wid][gid][2 * gth + 1] = acc[bt][1];
        sm[wid][gid + 8][2 * gth] = acc[bt][2];
        sm[wid][gid + 8][2 * gth + 1] = acc[bt][3];
        __syncthreads();

        const int m_base = bt * 8;
        const int loc_m = min(8, active_m - m_base);
        if (tid < loc_m * 16) {
            const int mi = tid >> 4;
            const int r16 = tid & 15;
            const int gm = m_base + mi;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < k_warps; ++w) s += sm[w][r16][mi];
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * step_stride +
                static_cast<std::size_t>(gm) * 16u + static_cast<std::size_t>(r16);
            __stcg(split_partial + dst_idx, s);
        }
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, arrivals);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    const int r_base = bx * 32;
    const int row = r_base + lane;
    const int ht = lane >> 4;
    const int r16 = lane & 15;
    const int rd_tile = bx * 2 + ht;
    for (int gm = wid; gm < active_m; gm += k_warps) {
        const std::size_t p_base = static_cast<std::size_t>(rd_tile * split_k) * step_stride +
                                   static_cast<std::size_t>(gm) * 16u +
                                   static_cast<std::size_t>(r16);
        if (r_base < silu_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) {
                silu_bf16_out[static_cast<std::size_t>(gm) * static_cast<std::size_t>(silu_rows) +
                              static_cast<std::size_t>(row)] = bf_bits;
            }
            const std::size_t out_blk =
                static_cast<std::size_t>(gm) * static_cast<std::size_t>(silu_rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_q8_warp32(bf_bits, q8_qs_out, q8_ds_out, out_blk, lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, step_stride);
            const float scaled = round_bf16(total) * pre_scale;
            tail_out[static_cast<std::size_t>(gm) * static_cast<std::size_t>(tail_rows) +
                     static_cast<std::size_t>(lane)] = tail_scale / (1.0f + expf(-scaled));
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, l2::Evict Evict>
__device__ __forceinline__ void swiglu_k_pass(const uint8_t* __restrict__ tp,
                                              const int32_t* __restrict__ q8_qs,
                                              const float2* __restrict__ q8_ds, int n_blks,
                                              int blk_start, int blk1, int active_m, int lane,
                                              int gid, int gth, float (&acc)[BT][4]) {
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint64_t wpol = l2::policy<Evict>();
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }
    if (blk_start >= blk1) return;
    if constexpr (BT >= 2) {
#pragma unroll 1
        for (int blk = blk_start; blk < blk1; blk += 4) {
            const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                             acc);
        }
    } else {
        RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
            tp + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
        int blk = blk_start;
#pragma unroll 1
        for (; blk + 4 < blk1; blk += 4) {
            const RawTile<Fmt> nxt = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(blk + 4) * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                             acc);
            cur = nxt;
        }
        mma_raw_tile_step<Fmt, BT, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth, acc);
    }
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(256)
s8tc_swiglu_q8_kernel(const uint8_t* __restrict__ w_gate_tiles,
                      const uint8_t* __restrict__ w_up_tiles, const int32_t* __restrict__ q8_qs,
                      const float2* __restrict__ q8_ds, float* __restrict__ split_partial,
                      uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                      int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, int rows,
                      int cols, int active_m) {
    static_assert(!IsM1 || BT == 1);
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int half_tile = wid >> 2;
    const int sub_w = wid & 3;
    const int tile_idx = bx * 2 + half_tile;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int blk_start = blk0 + sub_w;
    const uint64_t wpol = l2::policy<Evict>();
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();

    const std::size_t tile_off =
        static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;

    if constexpr (BT == 1) {
        const uint8_t* tp_g = w_gate_tiles + tile_off;
        const uint8_t* tp_u = w_up_tiles + tile_off;
        float acc_g[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float acc_u[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (blk_start < blk1) {
            RawTile<Fmt> cg = fetch_raw_tile<Fmt, Evict>(
                tp_g + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
            RawTile<Fmt> cu = fetch_raw_tile<Fmt, Evict>(
                tp_u + static_cast<std::size_t>(blk_start) * k_tb, lane, gid, wpol);
            pdl_wait();
            int blk = blk_start;
#pragma unroll 1
            for (; blk + 4 < blk1; blk += 4) {
                const RawTile<Fmt> ng = fetch_raw_tile<Fmt, Evict>(
                    tp_g + static_cast<std::size_t>(blk + 4) * k_tb, lane, gid, wpol);
                const RawTile<Fmt> nu = fetch_raw_tile<Fmt, Evict>(
                    tp_u + static_cast<std::size_t>(blk + 4) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, 1, IsM1>(cg, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                                acc_g);
                mma_raw_tile_step<Fmt, 1, IsM1>(cu, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                                acc_u);
                cg = ng;
                cu = nu;
            }
            mma_raw_tile_step<Fmt, 1, IsM1>(cg, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_g);
            mma_raw_tile_step<Fmt, 1, IsM1>(cu, q8_qs, q8_ds, n_blks, blk, active_m, gid, gth,
                                            acc_u);
        } else {
            pdl_wait();
        }

        if constexpr (IsM1) {
            (void)rows;
            __shared__ float sm_g1[2][4][16];
            __shared__ float sm_u1[2][4][16];
            if (gth == 0) {
                sm_g1[half_tile][sub_w][gid] = acc_g[0][0];
                sm_g1[half_tile][sub_w][gid + 8] = acc_g[0][2];
                sm_u1[half_tile][sub_w][gid] = acc_u[0][0];
                sm_u1[half_tile][sub_w][gid + 8] = acc_u[0][2];
            }
            __syncthreads();
            if (wid != 0) {
                pdl_trigger();
                return;
            }

            const int ht = lane >> 4;
            const int r16 = lane & 15;
            float g_sum = (sm_g1[ht][0][r16] + sm_g1[ht][1][r16]) +
                          (sm_g1[ht][2][r16] + sm_g1[ht][3][r16]);
            float u_sum = (sm_u1[ht][0][r16] + sm_u1[ht][1][r16]) +
                          (sm_u1[ht][2][r16] + sm_u1[ht][3][r16]);
            if (split_k > 1) {
                const std::size_t base =
                    static_cast<std::size_t>(bx * (2 * split_k) + sk) * 32u +
                    static_cast<std::size_t>(lane);
                __stcg(split_partial + base, g_sum);
                __stcg(split_partial + base + static_cast<std::size_t>(split_k) * 32u, u_sum);
                __syncwarp();

                uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, bx, split_k) : 0u;
                is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
                if (is_last == 0u) {
                    pdl_trigger();
                    return;
                }

                g_sum = 0.0f;
                u_sum = 0.0f;
                const std::size_t g_base = static_cast<std::size_t>(bx * (2 * split_k)) * 32u +
                                           static_cast<std::size_t>(lane);
                const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * 32u;
                for (int k = 0; k < split_k; ++k) {
                    g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * 32u);
                    u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * 32u);
                }
            }
            emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, static_cast<std::size_t>(bx * 32 + lane),
                                q8_qs_out, q8_ds_out, static_cast<std::size_t>(bx), lane);
            pdl_trigger();
            return;
        }

        __shared__ float sm_g[2][4][16][8];
        __shared__ float sm_u[2][4][16][8];
        __shared__ uint32_t s_last;
        sm_g[half_tile][sub_w][gid][2 * gth] = acc_g[0][0];
        sm_g[half_tile][sub_w][gid][2 * gth + 1] = acc_g[0][1];
        sm_g[half_tile][sub_w][gid + 8][2 * gth] = acc_g[0][2];
        sm_g[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_g[0][3];
        sm_u[half_tile][sub_w][gid][2 * gth] = acc_u[0][0];
        sm_u[half_tile][sub_w][gid][2 * gth + 1] = acc_u[0][1];
        sm_u[half_tile][sub_w][gid + 8][2 * gth] = acc_u[0][2];
        sm_u[half_tile][sub_w][gid + 8][2 * gth + 1] = acc_u[0][3];
        __syncthreads();

        if (split_k == 1) {
            if (wid < active_m) {
                const int ht = lane >> 4;
                const int r16 = lane & 15;
                const float g_sum = (sm_g[ht][0][r16][wid] + sm_g[ht][1][r16][wid]) +
                                    (sm_g[ht][2][r16][wid] + sm_g[ht][3][r16][wid]);
                const float u_sum = (sm_u[ht][0][r16][wid] + sm_u[ht][1][r16][wid]) +
                                    (sm_u[ht][2][r16][wid] + sm_u[ht][3][r16][wid]);
                const std::size_t out_off =
                    static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(bx * 32 + lane);
                const std::size_t out_blk =
                    static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
                    static_cast<std::size_t>(bx);
                emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk,
                                    lane);
            }
            pdl_trigger();
            return;
        }

        const std::size_t slice_stride = static_cast<std::size_t>(active_m) * 32u;
        if (tid < active_m * 32) {
            const int mi = tid >> 5;
            const int lr = tid & 31;
            const int ht = lr >> 4;
            const int r16 = lr & 15;
            const float gs = (sm_g[ht][0][r16][mi] + sm_g[ht][1][r16][mi]) +
                             (sm_g[ht][2][r16][mi] + sm_g[ht][3][r16][mi]);
            const float us = (sm_u[ht][0][r16][mi] + sm_u[ht][1][r16][mi]) +
                             (sm_u[ht][2][r16][mi] + sm_u[ht][3][r16][mi]);
            const std::size_t base =
                static_cast<std::size_t>(bx * (2 * split_k) + sk) * slice_stride +
                static_cast<std::size_t>(mi) * 32u + static_cast<std::size_t>(lr);
            __stcg(split_partial + base, gs);
            __stcg(split_partial + base + static_cast<std::size_t>(split_k) * slice_stride, us);
        }
        __syncthreads();
        if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
        __syncthreads();
        if (s_last == 0u) {
            pdl_trigger();
            return;
        }
        if (wid < active_m) {
            float g_sum = 0.0f;
            float u_sum = 0.0f;
            const std::size_t g_base = static_cast<std::size_t>(bx * (2 * split_k)) * slice_stride +
                                       static_cast<std::size_t>(wid) * 32u +
                                       static_cast<std::size_t>(lane);
            const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * slice_stride;
            for (int k = 0; k < split_k; ++k) {
                g_sum +=
                    __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * slice_stride);
                u_sum +=
                    __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * slice_stride);
            }
            const std::size_t out_off =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(bx * 32 + lane);
            const std::size_t out_blk =
                static_cast<std::size_t>(wid) * static_cast<std::size_t>(rows >> 5) +
                static_cast<std::size_t>(bx);
            emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk,
                                lane);
        }
        pdl_trigger();
        return;
    }

    pdl_wait();
    __shared__ float sm[2][4][16][8];
    __shared__ float sm_g_out[BT * 8][32];
    __shared__ uint32_t s_last;
    const std::size_t slice_stride = static_cast<std::size_t>(active_m) * 32u;

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass > 0) __syncthreads();
        const uint8_t* tp = ((pass == 0) ? w_gate_tiles : w_up_tiles) + tile_off;
        float acc[BT][4];
        swiglu_k_pass<Fmt, BT, false, Evict>(tp, q8_qs, q8_ds, n_blks, blk_start, blk1, active_m,
                                             lane, gid, gth, acc);
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt > 0) __syncthreads();
            sm[half_tile][sub_w][gid][2 * gth] = acc[bt][0];
            sm[half_tile][sub_w][gid][2 * gth + 1] = acc[bt][1];
            sm[half_tile][sub_w][gid + 8][2 * gth] = acc[bt][2];
            sm[half_tile][sub_w][gid + 8][2 * gth + 1] = acc[bt][3];
            __syncthreads();
            const int m_base = bt * 8;
            const int loc_m = min(8, active_m - m_base);
            if (pass == 1 && split_k == 1) {
                if (wid < loc_m) {
                    const int gm = m_base + wid;
                    const int ht = lane >> 4;
                    const int r16 = lane & 15;
                    const float g_sum = sm_g_out[gm][lane];
                    const float u_sum = (sm[ht][0][r16][wid] + sm[ht][1][r16][wid]) +
                                        (sm[ht][2][r16][wid] + sm[ht][3][r16][wid]);
                    const std::size_t out_off =
                        static_cast<std::size_t>(gm) * static_cast<std::size_t>(rows) +
                        static_cast<std::size_t>(bx * 32 + lane);
                    const std::size_t out_blk =
                        static_cast<std::size_t>(gm) * static_cast<std::size_t>(rows >> 5) +
                        static_cast<std::size_t>(bx);
                    emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out,
                                        out_blk, lane);
                }
            } else if (tid < loc_m * 32) {
                const int mi = tid >> 5;
                const int lr = tid & 31;
                const int gm = m_base + mi;
                const int ht = lr >> 4;
                const int r16 = lr & 15;
                const float val = (sm[ht][0][r16][mi] + sm[ht][1][r16][mi]) +
                                  (sm[ht][2][r16][mi] + sm[ht][3][r16][mi]);
                if (split_k == 1) {
                    sm_g_out[gm][lr] = val;
                } else {
                    const std::size_t base =
                        static_cast<std::size_t>(bx * (2 * split_k) + sk + pass * split_k) *
                            slice_stride +
                        static_cast<std::size_t>(gm) * 32u + static_cast<std::size_t>(lr);
                    __stcg(split_partial + base, val);
                }
            }
        }
    }
    if (split_k == 1) {
        pdl_trigger();
        return;
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, bx, split_k);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    for (int gm = wid; gm < active_m; gm += 8) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx * (2 * split_k)) * slice_stride +
                                   static_cast<std::size_t>(gm) * 32u +
                                   static_cast<std::size_t>(lane);
        const std::size_t u_base = g_base + static_cast<std::size_t>(split_k) * slice_stride;
        for (int k = 0; k < split_k; ++k) {
            g_sum += __ldcg(split_partial + g_base + static_cast<std::size_t>(k) * slice_stride);
            u_sum += __ldcg(split_partial + u_base + static_cast<std::size_t>(k) * slice_stride);
        }
        const std::size_t out_off =
            static_cast<std::size_t>(gm) * static_cast<std::size_t>(rows) +
            static_cast<std::size_t>(bx * 32 + lane);
        const std::size_t out_blk =
            static_cast<std::size_t>(gm) * static_cast<std::size_t>(rows >> 5) +
            static_cast<std::size_t>(bx);
        emit_swiglu_bf16_q8(g_sum, u_sum, out_bf16, out_off, q8_qs_out, q8_ds_out, out_blk, lane);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int SplitS, int BT, bool IsM1, l2::Evict Evict>
void launch_gated_mix_split_one(const uint8_t* w_bytes, const int32_t* q8_qs, const float2* q8_ds,
                                const __nv_bfloat16* xn, float* split_partial, uint32_t* split_done,
                                uint16_t* out_bf16, uint16_t* tap, const GatedMixSpec& spec,
                                int32_t* qs_o, float2* ds_o, int m, dim3 grid, bool pdl,
                                cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(s8tc_gated_mix_split_kernel<Fmt, SplitS, BT, IsM1, Evict>, grid,
                          dim3(512u), 0, stream, pdl, w_bytes, q8_qs, q8_ds, xn,
                          SplitS == 4 ? split_partial : nullptr,
                          SplitS == 4 ? split_done : nullptr, out_bf16, tap, spec.tap_row_elems,
                          spec.tap_col_offset, qs_o, ds_o, spec.group_dim, IsM1 ? 1 : m));
}

template <weights::DenseFormat Fmt, int SplitS, l2::Evict Evict>
void launch_gated_mix_split_bt(const uint8_t* w_bytes, const int32_t* q8_qs, const float2* q8_ds,
                               const __nv_bfloat16* xn, float* split_partial, uint32_t* split_done,
                               uint16_t* out_bf16, uint16_t* tap, const GatedMixSpec& spec,
                               int32_t* qs_o, float2* ds_o, int m, dim3 grid, bool pdl,
                               cudaStream_t stream) {
    if (m == 1) {
        launch_gated_mix_split_one<Fmt, SplitS, 1, true, Evict>(
            w_bytes, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, tap, spec, qs_o, ds_o,
            m, grid, pdl, stream);
    } else if (m <= 8) {
        launch_gated_mix_split_one<Fmt, SplitS, 1, false, Evict>(
            w_bytes, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, tap, spec, qs_o, ds_o,
            m, grid, pdl, stream);
    } else if (m <= 16) {
        launch_gated_mix_split_one<Fmt, SplitS, 2, false, Evict>(
            w_bytes, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, tap, spec, qs_o, ds_o,
            m, grid, pdl, stream);
    } else if (m <= 24) {
        launch_gated_mix_split_one<Fmt, SplitS, 3, false, Evict>(
            w_bytes, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, tap, spec, qs_o, ds_o,
            m, grid, pdl, stream);
    } else {
        launch_gated_mix_split_one<Fmt, SplitS, 4, false, Evict>(
            w_bytes, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, tap, spec, qs_o, ds_o,
            m, grid, pdl, stream);
    }
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gated_mix_fmt(const weights::Dense& w, int m, const int32_t* q8_qs,
                               const float2* q8_ds, const __nv_bfloat16* xn, float* split_partial,
                               uint32_t* split_done, uint16_t* out_bf16, int32_t* qs_o,
                               float2* ds_o, const GatedMixSpec& spec, int sms, bool use_pdl,
                               bool use_l2, cudaStream_t stream) {
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    auto* tap = static_cast<uint16_t*>(spec.tap_out);
    const int n_blks = w.cols >> 5;
    const int n_qblk = spec.group_dim >> 5;
    const bool pdl = (m <= k_max_batch_decode_m) && use_pdl;
    const int eff_sms = std::max(1, sms);
    int split_s = 1;
    if (m <= k_max_batch_decode_m && split_partial != nullptr && split_done != nullptr &&
        n_qblk <= k_q8_done_max_tiles && n_blks == 8 && eff_sms > n_qblk) {
        const std::size_t need = static_cast<std::size_t>(n_qblk) * 4u *
                                 static_cast<std::size_t>(k_max_batch_decode_m) * 32u;
        if (need <= k_q8_partial_floats) split_s = 4;
    }
    const unsigned mtile_gy = static_cast<unsigned>((m + 3) / 4);
    const bool use_mtile4 = (split_s == 1) && (m >= 4 && m <= k_max_batch_decode_m && n_blks == 8);
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (use_mtile4) {
            constexpr int k_mtile = 4;
            const dim3 grid(static_cast<unsigned>(n_qblk), mtile_gy);
            if (mtile_gy > 1u) {
                CUDA_CHECK(pdl_launch(
                    s8tc_gated_mix_kernel<Fmt, 1, l2::Evict::none, k_mtile>, grid, dim3(256), 0,
                    stream, pdl, w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems,
                    spec.tap_col_offset, qs_o, ds_o, spec.group_dim, w.cols, m));
            } else {
                CUDA_CHECK(pdl_launch(
                    s8tc_gated_mix_kernel<Fmt, 1, k_ev, k_mtile>, grid, dim3(256), 0, stream, pdl,
                    w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems,
                    spec.tap_col_offset, qs_o, ds_o, spec.group_dim, w.cols, m));
            }
        } else if (m <= k_max_batch_decode_m && n_blks == 8) {
            const dim3 grid(static_cast<unsigned>(n_qblk), static_cast<unsigned>(split_s));
            if (split_s == 4) {
                launch_gated_mix_split_bt<Fmt, 4, k_ev>(w_bytes, q8_qs, q8_ds, xn, split_partial,
                                                        split_done, out_bf16, tap, spec, qs_o, ds_o,
                                                        m, grid, pdl, stream);
            } else {
                launch_gated_mix_split_bt<Fmt, 1, k_ev>(w_bytes, q8_qs, q8_ds, xn, split_partial,
                                                        split_done, out_bf16, tap, spec, qs_o, ds_o,
                                                        m, grid, pdl, stream);
            }
        } else if (m <= 8) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            CUDA_CHECK(pdl_launch(s8tc_gated_mix_kernel<Fmt, 1, k_ev>, grid, dim3(256), 0, stream,
                                  pdl, w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems,
                                  spec.tap_col_offset, qs_o, ds_o, spec.group_dim, w.cols, m));
        } else if (m <= 16) {
            const dim3 grid(static_cast<unsigned>(n_qblk), 1u);
            CUDA_CHECK(pdl_launch(s8tc_gated_mix_kernel<Fmt, 2, k_ev>, grid, dim3(256), 0, stream,
                                  pdl, w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems,
                                  spec.tap_col_offset, qs_o, ds_o, spec.group_dim, w.cols, m));
        } else {
            const dim3 grid(static_cast<unsigned>(n_qblk),
                            static_cast<unsigned>((m + 15) / 16));
            s8tc_gated_mix_kernel<Fmt, 2, k_ev><<<grid, 256, 0, stream>>>(
                w_bytes, q8_qs, q8_ds, xn, out_bf16, tap, spec.tap_row_elems, spec.tap_col_offset,
                qs_o, ds_o, spec.group_dim, w.cols, m);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, l2::Evict Evict, int Warps = 8>
void launch_s8tc_silu_q8_one(const uint8_t* w_bytes, int rows, int cols, int m, dim3 grid,
                             const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                             uint32_t* split_done, uint16_t* silu_bf16_out, float* tail_out,
                             int32_t* q8_qs_out, float2* q8_ds_out, const SiluQ8Spec& spec,
                             bool use_pdl, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(s8tc_silu_q8_fused_kernel<Fmt, BT, IsM1, Evict, Warps>, grid,
                          dim3(static_cast<unsigned>(Warps * 32)), 0, stream, use_pdl, w_bytes,
                          q8_qs, q8_ds, split_partial, split_done, silu_bf16_out, tail_out,
                          q8_qs_out, q8_ds_out, rows, cols, m, spec.silu_rows, spec.tail_rows,
                          spec.pre_scale, spec.tail_scale));
}

template <weights::DenseFormat Fmt, int BT, l2::Evict Evict>
void launch_s8tc_silu_q8_bt(const uint8_t* w_bytes, int rows, int cols, int m, dim3 grid,
                            bool use_16w, const int32_t* q8_qs, const float2* q8_ds,
                            float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                            float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                            const SiluQ8Spec& spec, bool use_pdl, cudaStream_t stream) {
    if (use_16w) {
        launch_s8tc_silu_q8_one<Fmt, BT, false, Evict, 16>(
            w_bytes, rows, cols, m, grid, q8_qs, q8_ds, split_partial, split_done, silu_bf16_out,
            tail_out, q8_qs_out, q8_ds_out, spec, use_pdl, stream);
    } else {
        launch_s8tc_silu_q8_one<Fmt, BT, false, Evict, 8>(
            w_bytes, rows, cols, m, grid, q8_qs, q8_ds, split_partial, split_done, silu_bf16_out,
            tail_out, q8_qs_out, q8_ds_out, spec, use_pdl, stream);
    }
}

template <weights::DenseFormat Fmt>
void launch_s8tc_silu_q8_fmt(const uint8_t* w_bytes, int rows, int cols, int m, dim3 grid,
                             bool use_16w, const int32_t* q8_qs, const float2* q8_ds,
                             float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                             float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                             const SiluQ8Spec& spec, bool use_pdl, bool use_l2,
                             cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1) {
            launch_s8tc_silu_q8_one<Fmt, 1, true, k_ev, 8>(
                w_bytes, rows, cols, m, grid, q8_qs, q8_ds, split_partial, split_done,
                silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, spec, use_pdl, stream);
        } else if (m <= 8) {
            launch_s8tc_silu_q8_bt<Fmt, 1, k_ev>(w_bytes, rows, cols, m, grid, use_16w, q8_qs,
                                                 q8_ds, split_partial, split_done, silu_bf16_out,
                                                 tail_out, q8_qs_out, q8_ds_out, spec, use_pdl,
                                                 stream);
        } else if (m <= 16) {
            launch_s8tc_silu_q8_bt<Fmt, 2, k_ev>(w_bytes, rows, cols, m, grid, use_16w, q8_qs,
                                                 q8_ds, split_partial, split_done, silu_bf16_out,
                                                 tail_out, q8_qs_out, q8_ds_out, spec, use_pdl,
                                                 stream);
        } else if (m <= 24) {
            launch_s8tc_silu_q8_bt<Fmt, 3, k_ev>(w_bytes, rows, cols, m, grid, use_16w, q8_qs,
                                                 q8_ds, split_partial, split_done, silu_bf16_out,
                                                 tail_out, q8_qs_out, q8_ds_out, spec, use_pdl,
                                                 stream);
        } else {
            launch_s8tc_silu_q8_bt<Fmt, 4, k_ev>(w_bytes, rows, cols, m, grid, use_16w, q8_qs,
                                                 q8_ds, split_partial, split_done, silu_bf16_out,
                                                 tail_out, q8_qs_out, q8_ds_out, spec, use_pdl,
                                                 stream);
        }
    });
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, l2::Evict Evict>
void launch_s8tc_swiglu_q8_one(const uint8_t* wg, const uint8_t* wu, int rows, int cols, int m,
                               dim3 grid, const int32_t* q8_qs, const float2* q8_ds,
                               float* split_partial, uint32_t* split_done, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, bool use_pdl, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(s8tc_swiglu_q8_kernel<Fmt, BT, IsM1, Evict>, grid, dim3(256), 0, stream,
                          use_pdl, wg, wu, q8_qs, q8_ds, split_partial, split_done, out_bf16, qs_o,
                          ds_o, rows, cols, m));
}

template <weights::DenseFormat Fmt>
void launch_s8tc_swiglu_q8_fmt(const uint8_t* wg, const uint8_t* wu, int rows, int cols, int m,
                               dim3 grid, const int32_t* q8_qs, const float2* q8_ds,
                               float* split_partial, uint32_t* split_done, uint16_t* out_bf16,
                               int32_t* qs_o, float2* ds_o, bool use_pdl, bool use_l2,
                               cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (m == 1) {
            launch_s8tc_swiglu_q8_one<Fmt, 1, true, k_ev>(wg, wu, rows, cols, m, grid, q8_qs, q8_ds,
                                                          split_partial, split_done, out_bf16, qs_o,
                                                          ds_o, use_pdl, stream);
        } else if (m <= 8) {
            launch_s8tc_swiglu_q8_one<Fmt, 1, false, k_ev>(wg, wu, rows, cols, m, grid, q8_qs,
                                                           q8_ds, split_partial, split_done,
                                                           out_bf16, qs_o, ds_o, use_pdl, stream);
        } else if (m <= 16) {
            launch_s8tc_swiglu_q8_one<Fmt, 2, false, k_ev>(wg, wu, rows, cols, m, grid, q8_qs,
                                                           q8_ds, split_partial, split_done,
                                                           out_bf16, qs_o, ds_o, use_pdl, stream);
        } else if (m <= 24) {
            launch_s8tc_swiglu_q8_one<Fmt, 3, false, k_ev>(wg, wu, rows, cols, m, grid, q8_qs,
                                                           q8_ds, split_partial, split_done,
                                                           out_bf16, qs_o, ds_o, use_pdl, stream);
        } else {
            launch_s8tc_swiglu_q8_one<Fmt, 4, false, k_ev>(wg, wu, rows, cols, m, grid, q8_qs,
                                                           q8_ds, split_partial, split_done,
                                                           out_bf16, qs_o, ds_o, use_pdl, stream);
        }
    });
}

}  // namespace

namespace detail {

void s8tc_gated_mix_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                       const __nv_bfloat16* xn, float* split_partial, uint32_t* split_done,
                       uint16_t* out_bf16, int32_t* q8_qs_out, float2* q8_ds_out,
                       const GatedMixSpec& spec, int sms, bool use_pdl, bool use_l2,
                       Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && spec.groups == 4 &&
                     (spec.group_dim % 32) == 0 && w.rows == spec.groups * spec.group_dim &&
                     s8tc_supports_format(w.format),
                 "dense::s8tc_gated_mix_q8: invalid descriptor");
    int32_t* qs_o = spec.emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = spec.emit_q8 ? q8_ds_out : nullptr;
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gated_mix_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gated_mix_fmt<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, xn, split_partial, split_done, out_bf16, qs_o, ds_o, spec, sms,
            use_pdl, use_l2, stream);
    });
}

void s8tc_silu_q8_fused(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                        float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                        const SiluQ8Spec& spec, int sms, bool use_pdl, bool use_l2, Stream stream) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format) &&
                     w.rows > 0 && w.cols > 0 && m >= 1 && m <= k_max_batch_decode_m &&
                     (spec.silu_rows % 32) == 0 && spec.tail_rows >= 0 && spec.tail_rows <= 32 &&
                     (spec.silu_rows + spec.tail_rows) == w.rows,
                 "dense::s8tc_silu_q8_fused: invalid descriptor");
    const int n_tiles = (w.rows + 15) >> 4;
    const int row_pairs = (w.rows + 31) >> 5;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    SEPPIA_CHECK(split_partial != nullptr && split_done != nullptr &&
                     row_pairs <= k_q8_done_max_tiles,
                 "dense::s8tc_silu_q8_fused: invalid split scratch or row_pairs");
    const int max_partial_tiles = static_cast<int>(
        k_q8_partial_floats / (static_cast<std::size_t>(k_max_batch_decode_m) * 16u));
    const int max_sk =
        std::min({16, std::max(1, n_blks / 16), std::max(1, max_partial_tiles / n_tiles)});
    const int target_ctas = (m == 1) ? (eff_sms * 2) : (eff_sms * 3);
    int split_k = pick_s8tc_split_k(n_tiles, n_blks, max_sk, target_ctas);
    if (split_k == 1 && max_sk >= 2) split_k = 2;
    const bool use_16w = (m > 1 && m <= k_max_batch_decode_m) && ((n_blks / split_k) >= 16) &&
                         (n_tiles * split_k <= eff_sms * 3);
    SEPPIA_CHECK(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(split_k) *
                         static_cast<std::size_t>(m) * 16u <=
                     k_q8_partial_floats,
                 "dense::s8tc_silu_q8_fused: split_partial overflow");
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    dispatch_s8tc_fmt(w.format, "dense::s8tc_silu_q8_fused: unsupported format", [&](auto fmt_c) {
        launch_s8tc_silu_q8_fmt<std::decay_t<decltype(fmt_c)>::value>(
            w_bytes, w.rows, w.cols, m, grid, use_16w, q8_qs, q8_ds, split_partial, split_done,
            silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, spec, use_pdl, use_l2, stream);
    });
}

void s8tc_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                    const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                    float2* q8_ds_out, bool emit_q8, int sms, bool use_pdl, bool use_l2,
                    Stream stream) {
    SEPPIA_CHECK(w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_up.layout == weights::DenseLayout::s8tc_16x32 &&
                     w_gate.format == w_up.format && s8tc_supports_format(w_gate.format) &&
                     w_gate.rows > 0 && w_gate.cols > 0 && m >= 1 && m <= k_max_batch_decode_m &&
                     (w_gate.rows % 32) == 0,
                 "dense::s8tc_swiglu_q8: invalid descriptor");
    const int row_pairs = w_gate.rows >> 5;
    const auto* wg = static_cast<const uint8_t*>(w_gate.data);
    const auto* wu = static_cast<const uint8_t*>(w_up.data);
    int32_t* qs_o = emit_q8 ? q8_qs_out : nullptr;
    float2* ds_o = emit_q8 ? q8_ds_out : nullptr;
    const int n_blks = w_gate.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const int max_partial_tiles =
        static_cast<int>(k_q8_partial_floats / (static_cast<std::size_t>(m) * 32u));
    int split_k = 1;
    static_assert(64 <= k_q8_done_max_tiles);
    if (row_pairs <= 64 && split_partial != nullptr && split_done != nullptr) {
        if (m == 1) {
            const int max_sk = std::min({32, std::max(1, n_blks / 4),
                                         std::max(1, max_partial_tiles / (2 * row_pairs))});
            split_k = pick_s8tc_split_k(row_pairs, n_blks, max_sk, eff_sms);
            if (split_k == 1 && max_sk >= 2) {
                split_k = std::clamp((eff_sms + row_pairs - 1) / row_pairs, 2, max_sk);
            }
        } else {
            const int max_sk = std::min({16, std::max(1, n_blks / 4),
                                         std::max(1, max_partial_tiles / (2 * row_pairs))});
            split_k = pick_s8tc_split_k(row_pairs, n_blks, max_sk, eff_sms);
            if (split_k == 1 && max_sk >= 2) {
                split_k = pick_wave_split_k(row_pairs, n_blks, max_sk, eff_sms);
            }
        }
    }
    if (split_k > 1) {
        SEPPIA_CHECK(static_cast<std::size_t>(row_pairs) * 2u * static_cast<std::size_t>(split_k) *
                             static_cast<std::size_t>(m) * 32u <=
                         k_q8_partial_floats,
                     "dense::s8tc_swiglu_q8: split_partial overflow");
    }
    const dim3 grid(static_cast<unsigned>(row_pairs), static_cast<unsigned>(split_k));
    dispatch_s8tc_fmt(w_gate.format, "dense::s8tc_swiglu_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_swiglu_q8_fmt<std::decay_t<decltype(fmt_c)>::value>(
            wg, wu, w_gate.rows, w_gate.cols, m, grid, q8_qs, q8_ds, split_partial, split_done,
            out_bf16, qs_o, ds_o, use_pdl, use_l2, stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::dense
