#include "kernels/dense/s8tc_device.cuh"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/pdl.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

int pick_wave_balanced_split_k(int n_tiles, int n_blks, int max_sk, int eff_sms) noexcept {
    if (max_sk < 2 || n_tiles <= 0 || n_blks < 64) return 1;
    if (n_tiles == eff_sms && n_blks >= 128) return 1;
    if ((n_tiles % eff_sms) == 0) return 1;
    const int waves1 = (n_tiles + eff_sms - 1) / eff_sms;
    if (n_tiles * 100 >= waves1 * eff_sms * 88) return 1;
    int best_sk = 1;
    int best_score = (n_tiles * 1000) / (waves1 * eff_sms);
    for (int cand : {2, 4}) {
        if (cand > max_sk || n_blks < cand * 16) continue;
        const int ctas = n_tiles * cand;
        if (ctas > eff_sms * 8) continue;
        const int waves = (ctas + eff_sms - 1) / eff_sms;
        int score = (ctas * 1000) / (waves * eff_sms);
        if (ctas >= eff_sms * 3 && n_blks >= cand * 24) score += 60;
        if ((n_blks % cand) == 0) score += 20;
        if (score > best_score) {
            best_score = score;
            best_sk = cand;
        }
    }
    return best_sk;
}

template <weights::DenseFormat Fmt, int BT, bool IsM1, int Step, l2::Evict Evict,
          bool FullK = false>
__device__ __forceinline__ void s8tc_accumulate_strided_k(
    const uint8_t* __restrict__ tp, const int32_t* __restrict__ q8_qs,
    const float2* __restrict__ q8_ds, int n_blks, int first_blk, int blk_end_arg, int loc_m,
    int lane, int gid, int gth, uint64_t wpol, float (&acc)[BT][4]) {
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    constexpr bool k_iq3 =
        (Fmt == weights::DenseFormat::iq3_xxs || Fmt == weights::DenseFormat::iq3_s);
    constexpr bool k_no_prefetch =
        (BT >= 2 && k_iq3) || (BT > 4) || (BT == 4 && Fmt == weights::DenseFormat::q3_k);
    constexpr bool k_two_stage =
        !k_no_prefetch && !k_iq3 &&
        (((Step == 4) && (BT == 3) &&
          (Fmt == weights::DenseFormat::q8_0 || Fmt == weights::DenseFormat::q4_0 ||
           Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::iq4_nl ||
           Fmt == weights::DenseFormat::iq4_xs)) ||
         ((Step == 4) && (BT == 1) && (Fmt == weights::DenseFormat::q5_k)) ||
         ((Step == 16) && (BT == 1) && (Fmt == weights::DenseFormat::q8_0)));
    const int blk_end = FullK ? n_blks : blk_end_arg;
    if (first_blk < blk_end) {
        if constexpr (k_no_prefetch) {
            pdl_wait();
#pragma unroll 1
            for (int blk = first_blk; blk < blk_end; blk += Step) {
                const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, loc_m, gid,
                                                       gth, acc);
            }
        } else if constexpr (k_two_stage) {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(first_blk) * k_tb, lane, gid, wpol);
            if (first_blk + Step >= blk_end) {
                pdl_wait();
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(r0, q8_qs, q8_ds, n_blks, first_blk, loc_m,
                                                       gid, gth, acc);
            } else {
                RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(first_blk + Step) * k_tb, lane, gid, wpol);
                pdl_wait();
                int blk = first_blk;
#pragma unroll 1
                for (; blk + 2 * Step < blk_end; blk += Step) {
                    const RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(
                        tp + static_cast<std::size_t>(blk + 2 * Step) * k_tb, lane, gid, wpol);
                    mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(r0, q8_qs, q8_ds, n_blks, blk, loc_m,
                                                           gid, gth, acc);
                    r0 = r1;
                    r1 = r2;
                }
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(r0, q8_qs, q8_ds, n_blks, blk, loc_m, gid,
                                                       gth, acc);
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(r1, q8_qs, q8_ds, n_blks, blk + Step, loc_m,
                                                       gid, gth, acc);
            }
        } else if constexpr (BT == 1 || BT == 3) {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(first_blk) * k_tb, lane, gid, wpol);
            pdl_wait();
#pragma unroll 1
            for (int blk = first_blk; blk < blk_end; blk += Step) {
                RawTile<Fmt> nxt{};
                if (blk + Step < blk_end) {
                    nxt = fetch_raw_tile<Fmt, Evict>(
                        tp + static_cast<std::size_t>(blk + Step) * k_tb, lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, loc_m, gid,
                                                       gth, acc);
                cur = nxt;
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(first_blk) * k_tb, lane, gid, wpol);
            pdl_wait();
            int blk = first_blk;
#pragma unroll 1
            for (; blk + Step < blk_end; blk += Step) {
                const RawTile<Fmt> nxt = fetch_raw_tile<Fmt, Evict>(
                    tp + static_cast<std::size_t>(blk + Step) * k_tb, lane, gid, wpol);
                mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, loc_m, gid,
                                                       gth, acc);
                cur = nxt;
            }
            mma_raw_tile_step<Fmt, BT, IsM1, IsM1>(cur, q8_qs, q8_ds, n_blks, blk, loc_m, gid, gth,
                                                   acc);
        }
    } else {
        pdl_wait();
    }
}

template <weights::DenseFormat Fmt, int BT, int Warps, bool OutF32, l2::Evict Evict,
          bool IsM1 = false>
__global__ void __launch_bounds__(Warps * 32)
s8tc_gemv_16r_sk_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                        const float2* __restrict__ q8_ds, void* __restrict__ out, int rows,
                        int cols, int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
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

    s8tc_accumulate_strided_k<Fmt, BT, IsM1, Warps, Evict, true>(
        tp, q8_qs_sub, q8_ds_sub, n_blks, wid, n_blks, loc_m, lane, gid, gth, wpol, acc);

    if constexpr (IsM1) {
        if constexpr (m1_use_dp4a(Fmt)) {
            acc[0][0] = gth_reduce_sum(acc[0][0]);
            acc[0][2] = gth_reduce_sum(acc[0][2]);
        }
        __shared__ float sm1[Warps][16];
        if (gth == 0) {
            sm1[wid][gid] = acc[0][0];
            sm1[wid][gid + 8] = acc[0][2];
        }
        __syncthreads();
        if (tid < 16) {
            const int gr = row0 + tid;
            if (gr < rows) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) s += sm1[w][tid];
                if constexpr (OutF32) {
                    static_cast<float*>(out)[gr] = round_bf16(s);
                } else {
                    static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(s);
                }
            }
        }
        pdl_trigger();
    } else {
        __shared__ float sm[Warps][16][8];
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int m_base = bt * 8;
            const int t0 = 2 * gth;
            const int t1 = t0 + 1;
            sm[wid][gid][t0] = acc[bt][0];
            sm[wid][gid][t1] = acc[bt][1];
            sm[wid][gid + 8][t0] = acc[bt][2];
            sm[wid][gid + 8][t1] = acc[bt][3];
            __syncthreads();
            if (tid < 128) {
                const int lr = tid >> 3;
                const int tm = tid & 7;
                const int gr = row0 + lr;
                const int lm = m_base + tm;
                if (gr < rows && lm < loc_m) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < Warps; ++w) s += sm[w][lr][tm];
                    const std::size_t idx =
                        static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                        static_cast<std::size_t>(gr);
                    if constexpr (OutF32) {
                        static_cast<float*>(out)[idx] = round_bf16(s);
                    } else {
                        static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(s);
                    }
                }
            }
            if (bt + 1 < BT) __syncthreads();
        }
        pdl_trigger();
    }
}

template <bool OutF32, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_q8_m1_4r_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                          const float2* __restrict__ q8_ds, void* __restrict__ out, int rows,
                          int cols) {
    const int cta = static_cast<int>(blockIdx.x);
    const int tile_idx = cta >> 2;
    const int pair_in_tile = cta & 3;
    const int row0 = tile_idx * 16 + pair_in_tile * 2;
    if (row0 >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int sub_b = lane >> 3;
    const int sub_lane = lane & 7;
    const int local_gid = sub_lane >> 2;
    const int gth = sub_lane & 3;
    const int gid = pair_in_tile * 2 + local_gid;
    const int tile_lane = gid * 4 + gth;
    const int n_blks = cols >> 5;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<weights::DenseFormat::q8_0>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int blk_start = wid * 4 + sub_b;
    if (blk_start < n_blks) {
        RawTile<weights::DenseFormat::q8_0> cur =
            fetch_raw_tile<weights::DenseFormat::q8_0, Evict>(
                tp + static_cast<std::size_t>(blk_start) * k_tb, tile_lane, gid, wpol);
        pdl_wait();
        for (int blk = blk_start; blk < n_blks; blk += 16) {
            RawTile<weights::DenseFormat::q8_0> nxt{};
            const int nblk = blk + 16;
            if (nblk < n_blks) {
                nxt = fetch_raw_tile<weights::DenseFormat::q8_0, Evict>(
                    tp + static_cast<std::size_t>(nblk) * k_tb, tile_lane, gid, wpol);
            }
            dp4a_q8_tile_step_m1(cur, q8_qs, q8_ds, blk, gth, acc0, acc1);
            cur = nxt;
        }
    } else {
        pdl_wait();
    }

    acc0 = gth_reduce_sum(acc0);
    acc1 = gth_reduce_sum(acc1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 8);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 8);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 16);

    __shared__ float sm[4][4];
    if (sub_b == 0 && gth == 0) {
        sm[wid][local_gid] = acc0;
        sm[wid][local_gid + 2] = acc1;
    }
    __syncthreads();
    if (tid < 4) {
        const int r_in_16 = pair_in_tile * 2 + (tid & 1) + ((tid >> 1) * 8);
        const int gr = tile_idx * 16 + r_in_16;
        if (gr < rows) {
            const float s = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
            if constexpr (OutF32) {
                static_cast<float*>(out)[gr] = round_bf16(s);
            } else {
                static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(s);
            }
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, bool IsM1, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_16r_splitk_fused_kernel(const uint8_t* __restrict__ w_tiles,
                                  const int32_t* __restrict__ q8_qs,
                                  const float2* __restrict__ q8_ds,
                                  float* __restrict__ split_partial,
                                  uint32_t* __restrict__ split_done, void* __restrict__ out,
                                  int rows, int cols, int active_m) {
    static_assert(!IsM1 || BT == 1);
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int n_blks = cols >> 5;
    const int blk0 = (sk * n_blks) / split_k;
    const int blk1 = ((sk + 1) * n_blks) / split_k;
    const int loc_m = IsM1 ? 1 : active_m;
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    const uint8_t* tp =
        w_tiles + static_cast<std::size_t>(tile_idx) * static_cast<std::size_t>(n_blks) * k_tb;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[BT][4];
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = 0.0f;
        acc[bt][1] = 0.0f;
        acc[bt][2] = 0.0f;
        acc[bt][3] = 0.0f;
    }
    const int first_blk = blk0 + wid;
    s8tc_accumulate_strided_k<Fmt, BT, IsM1, 4, Evict>(tp, q8_qs, q8_ds, n_blks, first_blk, blk1,
                                                       loc_m, lane, gid, gth, wpol, acc);

    if constexpr (IsM1) {
        if constexpr (m1_use_dp4a(Fmt)) {
            acc[0][0] = gth_reduce_sum(acc[0][0]);
            acc[0][2] = gth_reduce_sum(acc[0][2]);
        }
        __shared__ float sm1[4][16];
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
            const float s = (sm1[0][lane] + sm1[1][lane]) + (sm1[2][lane] + sm1[3][lane]);
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * 16u +
                static_cast<std::size_t>(lane);
            __stcg(split_partial + dst_idx, s);
        }
        __syncwarp();
        uint32_t is_last = (lane == 0) ? splitk_arrive_last(split_done, tile_idx, split_k) : 0u;
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
        if (is_last == 0u || lane >= 16) {
            pdl_trigger();
            return;
        }

        const int gr = row0 + lane;
        if (gr < rows) {
            const std::size_t p_base =
                static_cast<std::size_t>(tile_idx * split_k) * 16u +
                static_cast<std::size_t>(lane);
            const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, 16u);
            if constexpr (OutF32) {
                static_cast<float*>(out)[gr] = round_bf16(total);
            } else {
                static_cast<uint16_t*>(out)[gr] = f32_to_bf16_bits(total);
            }
        }
        pdl_trigger();
        return;
    }

    __shared__ float sm[4][16][8];
    __shared__ uint32_t s_last;
    const int lr = tid >> 3;
    const int tm = tid & 7;
    const std::size_t m_stride = static_cast<std::size_t>(active_m) * 16u;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        if (bt > 0) __syncthreads();
        sm[wid][gid][2 * gth] = acc[bt][0];
        sm[wid][gid][2 * gth + 1] = acc[bt][1];
        sm[wid][gid + 8][2 * gth] = acc[bt][2];
        sm[wid][gid + 8][2 * gth + 1] = acc[bt][3];
        __syncthreads();
        const int gm = bt * 8 + tm;
        if (gm < active_m) {
            const float s = (sm[0][lr][tm] + sm[1][lr][tm]) + (sm[2][lr][tm] + sm[3][lr][tm]);
            const std::size_t dst_idx =
                static_cast<std::size_t>(tile_idx * split_k + sk) * m_stride +
                static_cast<std::size_t>(gm) * 16u + static_cast<std::size_t>(lr);
            __stcg(split_partial + dst_idx, s);
        }
    }
    __syncthreads();

    if (tid == 0) s_last = splitk_arrive_last(split_done, tile_idx, split_k);
    __syncthreads();
    if (s_last == 0u) {
        pdl_trigger();
        return;
    }

    const int gr = row0 + lr;
    if (gr < rows) {
#pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            const int gm = bt * 8 + tm;
            if (gm < active_m) {
                const std::size_t p_base =
                    static_cast<std::size_t>(tile_idx * split_k) * m_stride +
                    static_cast<std::size_t>(gm) * 16u + static_cast<std::size_t>(lr);
                const float total = sum_splitk_partials_cg(split_partial + p_base, split_k, m_stride);
                const std::size_t idx =
                    static_cast<std::size_t>(gm) * static_cast<std::size_t>(rows) +
                    static_cast<std::size_t>(gr);
                if constexpr (OutF32) {
                    static_cast<float*>(out)[idx] = round_bf16(total);
                } else {
                    static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(total);
                }
            }
        }
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
__global__ void __launch_bounds__(128)
s8tc_gemv_64r_kernel(const uint8_t* __restrict__ w_tiles, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, void* __restrict__ out, int rows, int cols,
                     int active_m) {
    const int m_off = static_cast<int>(blockIdx.x) * (BT * 8);
    if (m_off >= active_m) return;
    const int loc_m = min(BT * 8, active_m - m_off);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_idx = static_cast<int>(blockIdx.y) * 4 + wid;
    const int row0 = tile_idx * 16;
    if (row0 >= rows) return;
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

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int lm0 = bt * 8 + 2 * gth;
        const int lm1 = lm0 + 1;
        auto store1 = [&](int r, int lm, float v) {
            if (r >= rows || lm >= loc_m) return;
            const std::size_t idx =
                static_cast<std::size_t>(m_off + lm) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(r);
            if constexpr (OutF32) static_cast<float*>(out)[idx] = round_bf16(v);
            else static_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(v);
        };
        store1(r0, lm0, acc[bt][0]);
        store1(r0, lm1, acc[bt][1]);
        store1(r1, lm0, acc[bt][2]);
        store1(r1, lm1, acc[bt][3]);
    }
    pdl_trigger();
}

template <weights::DenseFormat Fmt, int BT, bool OutF32, l2::Evict Evict>
void launch_s8tc_gemv_bt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                         void* out, int sms, bool use_pdl, cudaStream_t stream) {
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    const unsigned gm = static_cast<unsigned>((m + BT * 8 - 1) / (BT * 8));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    const bool pdl = (m <= 32) && use_pdl;
    auto dispatch_tile = [&](auto ev_tag) {
        constexpr l2::Evict k_ev = decltype(ev_tag)::value;
        if (n_blks <= 8 && ((n_tiles + 3) / 4) * static_cast<int>(gm) >= eff_sms) {
            const dim3 grid(gm, static_cast<unsigned>((n_tiles + 3) / 4));
            CUDA_CHECK(pdl_launch(s8tc_gemv_64r_kernel<Fmt, BT, OutF32, k_ev>, grid, dim3(128), 0,
                                  stream, pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m));
        } else {
            const dim3 grid(gm, static_cast<unsigned>(n_tiles));
            if constexpr (BT == 1) {
                if (m == 1) {
                    const bool wide = (n_tiles <= 2 * eff_sms) ||
                                      (n_tiles <= 3 * eff_sms && (n_tiles % eff_sms) != 0);
                    if (wide && n_blks >= 32) {
                        CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, 1, 8, OutF32, k_ev, true>,
                                              grid, dim3(256), 0, stream, pdl, w_bytes, q8_qs,
                                              q8_ds, out, w.rows, w.cols, m));
                    } else {
                        CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, 1, 4, OutF32, k_ev, true>,
                                              grid, dim3(128), 0, stream, pdl, w_bytes, q8_qs,
                                              q8_ds, out, w.rows, w.cols, m));
                    }
                    return;
                }
            }
            if constexpr (BT <= 4) {
                if (n_tiles * static_cast<int>(gm) <= eff_sms && n_blks >= 16) {
                    CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, BT, 16, OutF32, k_ev>, grid,
                                          dim3(512), 0, stream, pdl, w_bytes, q8_qs, q8_ds, out,
                                          w.rows, w.cols, m));
                    return;
                }
            }
            CUDA_CHECK(pdl_launch(s8tc_gemv_16r_sk_kernel<Fmt, BT, 4, OutF32, k_ev>, grid, dim3(128),
                                  0, stream, pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols, m));
        }
    };
    if (gm > 1u) {
        dispatch_tile(std::integral_constant<l2::Evict, l2::Evict::none>{});
    } else {
        dispatch_tile(std::integral_constant<l2::Evict, Evict>{});
    }
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
void launch_s8tc_gemv_fmt(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                          void* out_bf16, float* out_f32, int sms, bool use_pdl,
                          float* split_partial, uint32_t* split_done, cudaStream_t stream) {
    void* out = (out_f32 != nullptr) ? static_cast<void*>(out_f32) : out_bf16;
    const int n_tiles = (w.rows + 15) >> 4;
    const int n_blks = w.cols >> 5;
    const int eff_sms = std::max(1, sms);
    if constexpr (Fmt == weights::DenseFormat::q8_0) {
        if (m == 1 && n_tiles * 5 <= eff_sms * 8 && n_tiles * 2 >= (eff_sms * 3) / 4 &&
            n_blks >= 16) {
            const dim3 grid(static_cast<unsigned>(n_tiles * 4));
            const auto* w_bytes = static_cast<const uint8_t*>(w.data);
            if (out_f32 != nullptr) {
                CUDA_CHECK(pdl_launch(s8tc_gemv_q8_m1_4r_kernel<true, Evict>, grid, dim3(128), 0,
                                      stream, use_pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols));
            } else {
                CUDA_CHECK(pdl_launch(s8tc_gemv_q8_m1_4r_kernel<false, Evict>, grid, dim3(128), 0,
                                      stream, use_pdl, w_bytes, q8_qs, q8_ds, out, w.rows, w.cols));
            }
            return;
        }
    }
    const bool partial_wave = (n_tiles < eff_sms) && (n_tiles * 2 > eff_sms);
    const int min_blks = (n_tiles >= eff_sms) ? 64 : ((m == 1 && partial_wave) ? 16 : 32);
    if (m <= 32 && n_tiles < 3 * eff_sms && split_partial != nullptr && split_done != nullptr &&
        n_tiles <= k_q8_done_max_tiles && n_blks >= min_blks) {
        const std::size_t elem_stride = static_cast<std::size_t>(m) * 16u;
        const int max_sk_mem = static_cast<int>(
            k_q8_partial_floats / (static_cast<std::size_t>(n_tiles) * elem_stride));
        const int max_sk = std::min({16, n_blks / 4, max_sk_mem});
        int split_k = 1;
        if (n_tiles < eff_sms) {
            const int target_ctas =
                partial_wave
                    ? (eff_sms * 4)
                    : ((m == 1) ? (eff_sms * 2)
                                : ((n_tiles * 8 < eff_sms) ? ((eff_sms * 5) / 2)
                                                           : (eff_sms * 2)));
            split_k = pick_s8tc_split_k(n_tiles, n_blks, max_sk, target_ctas);
            if (split_k == 1 && max_sk >= 2) split_k = 2;
        } else if (m > 1) {
            split_k = pick_wave_balanced_split_k(n_tiles, n_blks, max_sk, eff_sms);
        }
        if (split_k > 1) {
            SEPPIA_CHECK(static_cast<std::size_t>(n_tiles) * static_cast<std::size_t>(split_k) *
                                 elem_stride <=
                             k_q8_partial_floats,
                         "dense::s8tc_gemv_q8: split_partial overflow");
            const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k));
            const auto* w_bytes = static_cast<const uint8_t*>(w.data);
            auto launch_sk = [&](auto bt_c, auto out_c, auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    s8tc_gemv_16r_splitk_fused_kernel<Fmt, decltype(bt_c)::value,
                                                      decltype(out_c)::value,
                                                      decltype(m1_c)::value, Evict>,
                    grid, dim3(128), 0, stream, use_pdl, w_bytes, q8_qs, q8_ds, split_partial,
                    split_done, out, w.rows, w.cols, m));
            };
            if (m == 1) {
                for_bools(
                    [&](auto out_c) {
                        launch_sk(std::integral_constant<int, 1>{}, out_c, std::true_type{});
                    },
                    out_f32 != nullptr);
            } else if (m <= 8) {
                for_bools(
                    [&](auto out_c) {
                        launch_sk(std::integral_constant<int, 1>{}, out_c, std::false_type{});
                    },
                    out_f32 != nullptr);
            } else if (m <= 16) {
                for_bools(
                    [&](auto out_c) {
                        launch_sk(std::integral_constant<int, 2>{}, out_c, std::false_type{});
                    },
                    out_f32 != nullptr);
            } else if (m <= 24) {
                for_bools(
                    [&](auto out_c) {
                        launch_sk(std::integral_constant<int, 3>{}, out_c, std::false_type{});
                    },
                    out_f32 != nullptr);
            } else {
                for_bools(
                    [&](auto out_c) {
                        launch_sk(std::integral_constant<int, 4>{}, out_c, std::false_type{});
                    },
                    out_f32 != nullptr);
            }
            return;
        }
    }
    if (out_f32 != nullptr) {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, true, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, true, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else if (m <= 24) {
            launch_s8tc_gemv_bt<Fmt, 3, true, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, true, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        }
    } else {
        if (m <= 8) {
            launch_s8tc_gemv_bt<Fmt, 1, false, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else if (m <= 16) {
            launch_s8tc_gemv_bt<Fmt, 2, false, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else if (m <= 24) {
            launch_s8tc_gemv_bt<Fmt, 3, false, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else if (m > 64 && n_tiles >= sms && n_tiles <= 256) {
            launch_s8tc_gemv_bt<Fmt, 8, false, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        } else {
            launch_s8tc_gemv_bt<Fmt, 4, false, Evict>(w, m, q8_qs, q8_ds, out, sms, use_pdl, stream);
        }
    }
}

template <weights::DenseFormat Fmt>
void launch_s8tc_gemv_evict(const weights::Dense& w, int m, const int32_t* q8_qs,
                            const float2* q8_ds, void* out_bf16, float* out_f32, int sms,
                            bool use_pdl, bool use_l2, float* split_partial, uint32_t* split_done,
                            cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_s8tc_gemv_fmt<Fmt, std::decay_t<decltype(ev_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, use_pdl, split_partial, split_done, stream);
    });
}

}  // namespace

namespace detail {

void s8tc_gemv_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                  void* out_bf16, float* out_f32, int sms, bool use_pdl, bool use_l2, Stream stream,
                  float* split_partial, uint32_t* split_done) {
    SEPPIA_CHECK(w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr &&
                     s8tc_matrix_bytes(w.format, w.rows, w.cols) > 0,
                 "dense::s8tc_gemv_q8: invalid descriptor");
    dispatch_s8tc_fmt(w.format, "dense::s8tc_gemv_q8: unsupported format", [&](auto fmt_c) {
        launch_s8tc_gemv_evict<std::decay_t<decltype(fmt_c)>::value>(
            w, m, q8_qs, q8_ds, out_bf16, out_f32, sms, use_pdl, use_l2, split_partial, split_done,
            stream);
    });
}

}  // namespace detail
}  // namespace seppia::kernels::dense
