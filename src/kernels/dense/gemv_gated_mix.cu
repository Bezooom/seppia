#include "kernels/dense/gemv_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <int M>
__device__ __forceinline__ void gated_mix_tile_epilogue(
    int bx, int g, int groups, int group_dim, int tid, float gate_dot,
    const __nv_bfloat16* __restrict__ xn, float* __restrict__ split_partial,
    uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ tap_out, std::size_t tap_row_elems, std::size_t tap_col_offset,
    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, bool& sm_is_last) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int d = bx * 32 + pr;
    auto* __restrict__ xs_partial = reinterpret_cast<float2*>(split_partial);
    if (pm < M) {
        const float g_bf = round_bf16(gate_dot);
        const float sig = 1.0f / (1.0f + expf(-g_bf));
        const std::size_t xn_off =
            (static_cast<std::size_t>(pm) * groups + g) * group_dim + d;
        const float x_val = __bfloat162float(xn[xn_off]);
        xs_partial[((static_cast<std::size_t>(bx) * groups + g) * M + pm) * 32 + pr] =
            make_float2(x_val, sig);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(groups - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (pm < M) {
        float acc = 0.0f;
        const std::size_t base = (static_cast<std::size_t>(bx) * groups * M + pm) * 32 + pr;
        for (int k = 0; k < groups; ++k) {
            const float2 xs = xs_partial[base + static_cast<std::size_t>(k) * M * 32];
            acc = fmaf(xs.x, xs.y, acc);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(acc / static_cast<float>(groups));
        out_bf16[static_cast<std::size_t>(pm) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(pm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
        if (q8_qs_out != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(pm) * static_cast<std::size_t>(group_dim >> 5) + bx;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
        }
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

template <int M, int Parts, int Warps>
__device__ __forceinline__ void gated_mix_pair_emit_q8(
    int bx, int tid, int warp, int lane, int group_dim, const uint16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ split_done, int32_t* __restrict__ q8_qs_out,
    float2* __restrict__ q8_ds_out, bool& sm_is_last) {
    __syncthreads();
    constexpr int k_shift = (Parts == 2) ? 1 : 2;
    const int tile32 = bx >> k_shift;
    if (tid == 0) {
        sm_is_last =
            (atom_add_acq_rel_gpu(split_done + tile32, 1u) == static_cast<uint32_t>(Parts - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;
    const int r32 = tile32 * 32;
#pragma unroll
    for (int m = warp; m < M; m += Warps) {
        const uint16_t bf_bits =
            ld_cg_u16(out_bf16 + static_cast<std::size_t>(m) * group_dim + r32 + lane);
        const std::size_t blk =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(group_dim >> 5) + tile32;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }
    __syncthreads();
    if (tid == 0) split_done[tile32] = 0u;
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_gated_mix_mma_q6k_32col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    constexpr int k_groups = 4;
    constexpr int k_grp32_bytes = 32 * static_cast<int>(sizeof(BlockQ6_K));
    constexpr int k_u4_grp32 = (k_grp32_bytes + 14 + 15) / 16;
    union Smem {
        struct {
            uint4 raw[k_groups][k_u4_grp32];
            uint8_t off[k_groups];
        } q;
        float acc[k_groups][M][33];
    };
    __shared__ Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wid_g = warp >> 1;
    const int wid_h = warp & 1;
    const int gtid = tid & 63;
    const int tile32 = static_cast<int>(blockIdx.x);
    const int d0 = tile32 * 32;
    const uint64_t wpol = l2::policy<Evict>();

    const std::size_t byte_off =
        (static_cast<std::size_t>(wid_g) * group_dim + d0) * sizeof(BlockQ6_K);
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w.data) + byte_off;
#pragma unroll
    for (int o = gtid; o < k_u4_grp32; o += 64) {
        l2::cp_async16_slice<Evict>(&sm.q.raw[wid_g][o], (o == 0) ? &sm.q.off[wid_g] : nullptr,
                                        addr, k_grp32_bytes, o, wpol);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int rg = lane >> 2;
    const int t = lane & 3;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(sm.q.raw[wid_g]) + sm.q.off[wid_g] +
                          static_cast<std::size_t>(wid_h) * 16u * sizeof(BlockQ6_K);
    const uint8_t* pa = base + rg * sizeof(BlockQ6_K);
    const uint8_t* pb = base + (rg + 8) * sizeof(BlockQ6_K);
    const float d_a = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pa + 208));
    const float d_b = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(pb + 208));

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto run_sub = [&](int sb, uint32_t wa0, uint32_t wb0, uint32_t wa1, uint32_t wb1,
                       uint32_t bx0, uint32_t bx1, float xd0, float xd1) {
        const float dsa0 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb]);
        const float dsb0 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb]);
        const float dsa1 =
            d_a * static_cast<float>(reinterpret_cast<const int8_t*>(pa + 192)[2 * sb + 1]);
        const float dsb1 =
            d_b * static_cast<float>(reinterpret_cast<const int8_t*>(pb + 192)[2 * sb + 1]);
        {
            const uint32_t a_op[4] = {wa0, wb0, 0u, 0u};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx0, 0u);
            acc[0] = fmaf(dsa0 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa0 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb0 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb0 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        {
            const uint32_t a_op[4] = {wa1, wb1, 0u, 0u};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, bx1, 0u);
            acc[0] = fmaf(dsa1 * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(dsa1 * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(dsb1 * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(dsb1 * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
    };

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t qha0 = detail::lds_u32_u16(pa + 128 + half * 32 + t * 4);
        const uint32_t qha1 = detail::lds_u32_u16(pa + 128 + half * 32 + 16 + t * 4);
        const uint32_t qhb0 = detail::lds_u32_u16(pb + 128 + half * 32 + t * 4);
        const uint32_t qhb1 = detail::lds_u32_u16(pb + 128 + half * 32 + 16 + t * 4);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int sb0 = half * 4 + q;
            const int sb1 = sb0 + 2;
            const float xd0_0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb0).x : 0.0f;
            const float xd1_0 = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb0).x : 0.0f;
            const float xd0_1 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb1).x : 0.0f;
            const float xd1_1 = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb1).x : 0.0f;
            const uint32_t xb0_0 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb0) * 8 + t)) : 0u;
            const uint32_t xb0_1 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb0) * 8 + 4 + t)) : 0u;
            const uint32_t xb1_0 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb1) * 8 + t)) : 0u;
            const uint32_t xb1_1 =
                (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb1) * 8 + 4 + t)) : 0u;
            const uint32_t qla0 = detail::lds_u32_u16(pa + half * 64 + q * 32 + t * 4);
            const uint32_t qla1 = detail::lds_u32_u16(pa + half * 64 + q * 32 + 16 + t * 4);
            const uint32_t qlb0 = detail::lds_u32_u16(pb + half * 64 + q * 32 + t * 4);
            const uint32_t qlb1 = detail::lds_u32_u16(pb + half * 64 + q * 32 + 16 + t * 4);
            const int sh_lo = (q == 0) ? 4 : 2;
            run_sub(sb0,
                    q6_sub32_u32((qla0 & 0x0F0F0F0Fu) | ((qha0 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qlb0 & 0x0F0F0F0Fu) | ((qhb0 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qla1 & 0x0F0F0F0Fu) | ((qha1 << sh_lo) & 0x30303030u)),
                    q6_sub32_u32((qlb1 & 0x0F0F0F0Fu) | ((qhb1 << sh_lo) & 0x30303030u)),
                    xb0_0, xb0_1, xd0_0, xd1_0);
            const uint32_t ha_hi0 = ((q == 0) ? qha0 : (qha0 >> 2)) & 0x30303030u;
            const uint32_t hb_hi0 = ((q == 0) ? qhb0 : (qhb0 >> 2)) & 0x30303030u;
            const uint32_t ha_hi1 = ((q == 0) ? qha1 : (qha1 >> 2)) & 0x30303030u;
            const uint32_t hb_hi1 = ((q == 0) ? qhb1 : (qhb1 >> 2)) & 0x30303030u;
            run_sub(sb1,
                    q6_sub32_u32(((qla0 >> 4) & 0x0F0F0F0Fu) | ha_hi0),
                    q6_sub32_u32(((qlb0 >> 4) & 0x0F0F0F0Fu) | hb_hi0),
                    q6_sub32_u32(((qla1 >> 4) & 0x0F0F0F0Fu) | ha_hi1),
                    q6_sub32_u32(((qlb1 >> 4) & 0x0F0F0F0Fu) | hb_hi1),
                    xb1_0, xb1_1, xd0_1, xd1_1);
        }
    }

    __syncthreads();
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    const int lr0 = wid_h * 16 + rg;
    const int lr1 = lr0 + 8;
    const std::size_t g_off = static_cast<std::size_t>(wid_g) * group_dim + d0;
    if (m0 < M) {
        const std::size_t row0 = static_cast<std::size_t>(m0) * k_groups * group_dim + g_off;
        const float sig0 = 1.0f / (1.0f + expf(-round_bf16(acc[0])));
        const float sig2 = 1.0f / (1.0f + expf(-round_bf16(acc[2])));
        sm.acc[wid_g][m0][lr0] = __bfloat162float(__ldg(xn + row0 + lr0)) * sig0;
        sm.acc[wid_g][m0][lr1] = __bfloat162float(__ldg(xn + row0 + lr1)) * sig2;
    }
    if (m1 < M) {
        const std::size_t row1 = static_cast<std::size_t>(m1) * k_groups * group_dim + g_off;
        const float sig1 = 1.0f / (1.0f + expf(-round_bf16(acc[1])));
        const float sig3 = 1.0f / (1.0f + expf(-round_bf16(acc[3])));
        sm.acc[wid_g][m1][lr0] = __bfloat162float(__ldg(xn + row1 + lr0)) * sig1;
        sm.acc[wid_g][m1][lr1] = __bfloat162float(__ldg(xn + row1 + lr1)) * sig3;
    }
    __syncthreads();

    if (warp < M) {
        const float mix =
            ((sm.acc[0][warp][lane] + sm.acc[1][warp][lane]) + sm.acc[2][warp][lane]) +
            sm.acc[3][warp][lane];
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        const int d = d0 + lane;
        out_bf16[static_cast<std::size_t>(warp) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(warp) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
        if (q8_qs_out != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(warp) * static_cast<std::size_t>(group_dim >> 5) + tile32;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
        }
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_gated_mix_mma_q8_16col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                   const float2* __restrict__ q8_ds,
                                   const __nv_bfloat16* __restrict__ xn,
                                   uint32_t* __restrict__ split_done,
                                   uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                   std::size_t tap_row_elems, std::size_t tap_col_offset,
                                   int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                   int group_dim) {
    constexpr int k_groups = 4;
    // Stride 68 (4 mod 32, 16B aligned) enables cp.async.16 writes and conflict-free MMA reads.
    __shared__ alignas(16) uint32_t sm_w[2][16][68];
    __shared__ alignas(16) uint16_t sm_d[2][16][8];
    __shared__ float sm_red[2][4][M][17];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int d0 = bx * 16;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u4 = reinterpret_cast<const uint4*>(w.scales);

    uint32_t xb0[2], xb1[2];
    float xd0[2], xd1[2];
#pragma unroll
    for (int ws = 0; ws < 2; ++ws) {
        const int sb = warp * 2 + ws;
        xb0[ws] = (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb) * 8 + t)) : 0u;
        xb1[ws] = (rg < M) ? static_cast<uint32_t>(__ldg(q8_qs + (rg * 8 + sb) * 8 + 4 + t)) : 0u;
        xd0[ws] = (2 * t < M) ? __ldg(q8_ds + (2 * t) * 8 + sb).x : 0.0f;
        xd1[ws] = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * 8 + sb).x : 0.0f;
    }

    const int r_lo = tid >> 4;
    const int c16 = tid & 15;
    auto issue_stage = [&](int st, int g) {
        const std::size_t r0_g = static_cast<std::size_t>(g) * group_dim + d0;
        l2::cp_async16<Evict>(&sm_w[st][r_lo][c16 * 4], qs_u4 + (r0_g + r_lo) * 16u + c16, wpol);
        l2::cp_async16<Evict>(&sm_w[st][r_lo + 8][c16 * 4], qs_u4 + (r0_g + r_lo + 8) * 16u + c16,
                              wpol);
        if (tid < 16) {
            l2::cp_async16<Evict>(&sm_d[st][tid][0], ds_u4 + r0_g + tid, wpol);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    issue_stage(1, 1);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int d = d0 + pr;
    float mix = 0.0f;

#pragma unroll
    for (int g = 0; g < k_groups; ++g) {
        const int st = g & 1;
        if (g < k_groups - 1) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ws = 0; ws < 2; ++ws) {
            const int sb = warp * 2 + ws;
            const uint32_t a_op[4] = {sm_w[st][rg][sb * 8 + t], sm_w[st][rg + 8][sb * 8 + t],
                                      sm_w[st][rg][sb * 8 + 4 + t],
                                      sm_w[st][rg + 8][sb * 8 + 4 + t]};
            int32_t d_int[4] = {0, 0, 0, 0};
            mma_m16n8k32_s8(d_int, a_op, xb0[ws], xb1[ws]);
            const float d_a = quant_f16_to_f32(sm_d[st][rg][sb]);
            const float d_b = quant_f16_to_f32(sm_d[st][rg + 8][sb]);
            acc[0] = fmaf(d_a * xd0[ws], static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(d_a * xd1[ws], static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(d_b * xd0[ws], static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(d_b * xd1[ws], static_cast<float>(d_int[3]), acc[3]);
        }
        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm_red[st][warp][m0][rg] = acc[0];
            sm_red[st][warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm_red[st][warp][m1][rg] = acc[1];
            sm_red[st][warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();
        if (g + 2 < k_groups) issue_stage(st, g + 2);
        if (pm < M) {
            const float gd = sm_red[st][0][pm][pr] + sm_red[st][1][pm][pr] + sm_red[st][2][pm][pr] +
                             sm_red[st][3][pm][pr];
            const float sig = 1.0f / (1.0f + expf(-round_bf16(gd)));
            const std::size_t xn_off =
                (static_cast<std::size_t>(pm) * k_groups + g) * group_dim + d;
            mix = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix);
        }
    }

    if (pm < M) {
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[static_cast<std::size_t>(pm) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(pm) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 2, 4>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_gated_mix_q8_dp4a_16col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint32_t* __restrict__ split_done,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = lane >> 4;
    const int sub = lane & 15;
    const int sb = sub >> 1;
    const int half = sub & 1;
    const int bx = static_cast<int>(blockIdx.x);
    const int d = bx * 16 + warp * 2 + hw;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);

    uint4 xq[M];
    float xd[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b = static_cast<std::size_t>(m) * 8u + static_cast<std::size_t>(sb);
        xq[m] = __ldg(reinterpret_cast<const uint4*>(q8_qs + b * 8u) + half);
        xd[m] = __ldg(q8_ds + b).x;
    }

    uint4 qw[4];
    uint32_t dp_raw[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::size_t row = static_cast<std::size_t>(g) * group_dim + d;
        qw[g] = l2::ld_stream<Evict>(qs_u4 + row * 16u + sub, wpol);
        dp_raw[g] = (sub < 4) ? detail::ld_u32_stream<Evict>(ds_u32 + row * 4u + sub, wpol) : 0u;
    }
    float mix[M];
#pragma unroll
    for (int m = 0; m < M; ++m) mix[m] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t d_w = __shfl_sync(0xFFFFFFFFu, dp_raw[g], (hw << 4) | (sb >> 1));
        const float dw =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (d_w >> 16) : (d_w & 0xFFFFu)));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t dp = __dp4a(static_cast<int32_t>(qw[g].x), static_cast<int32_t>(xq[m].x), 0);
            dp = __dp4a(static_cast<int32_t>(qw[g].y), static_cast<int32_t>(xq[m].y), dp);
            dp = __dp4a(static_cast<int32_t>(qw[g].z), static_cast<int32_t>(xq[m].z), dp);
            dp = __dp4a(static_cast<int32_t>(qw[g].w), static_cast<int32_t>(xq[m].w), dp);
            float v = (dw * xd[m]) * static_cast<float>(dp);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (sub == 0) {
                const float sig = 1.0f / (1.0f + expf(-round_bf16(v)));
                const std::size_t xn_off = (static_cast<std::size_t>(m) * 4u + g) * group_dim + d;
                mix[m] = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix[m]);
            }
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint16_t bf_bits = f32_to_bf16_bits(mix[m] * 0.25f);
            out_bf16[static_cast<std::size_t>(m) * group_dim + d] = bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(m) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 2, 8>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_gated_mix_q6k_dp4a_8col_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                    const float2* __restrict__ q8_ds,
                                    const __nv_bfloat16* __restrict__ xn,
                                    uint32_t* __restrict__ split_done,
                                    uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                    std::size_t tap_row_elems, std::size_t tap_col_offset,
                                    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                    int group_dim) {
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int d = bx * 8 + warp;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);

    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g_idx = lane & 7;
    const int is = g_idx >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;

    int32_t xq_lo[M], xq_hi[M];
    float xd_lo[M], xd_hi[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const std::size_t b_lo = static_cast<std::size_t>(m) * 8u + sb_lo;
        const std::size_t b_hi = static_cast<std::size_t>(m) * 8u + sb_hi;
        xq_lo[m] = __ldg(q8_qs + b_lo * 8u + g_idx);
        xq_hi[m] = __ldg(q8_qs + b_hi * 8u + g_idx);
        xd_lo[m] = __ldg(q8_ds + b_lo).x;
        xd_hi[m] = __ldg(q8_ds + b_hi).x;
    }

    uint32_t u0[4], u1[4];
    bool odd[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::size_t row = static_cast<std::size_t>(g) * group_dim + d;
        load_q6k_raw_warp<Evict>(w_bytes, row, wpol, lane, u0[g], u1[g], odd[g]);
    }
    float mix[M];
#pragma unroll
    for (int m = 0; m < M; ++m) mix[m] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0[g], 1);
        const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1[g], 0);
        const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1[g], 1);
        const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1[g], 20);
        const uint32_t vl =
            odd[g] ? __byte_perm(u0[g], (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0[g];
        const uint32_t u1a = odd[g] ? __byte_perm(u1[g], u1_next, 0x5432u) : u1[g];
        const float dw = quant_f16_to_f32(
            static_cast<uint16_t>(odd[g] ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
        const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g_idx);
        const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
        const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
        const int32_t q_lo = static_cast<int32_t>(q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
        const int32_t q_hi =
            static_cast<int32_t>(q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
        const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
        const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
        const float ds_lo =
            dw * static_cast<float>(static_cast<int8_t>((sc_lo_w >> shift) & 0xFFu));
        const float ds_hi =
            dw * static_cast<float>(static_cast<int8_t>((sc_hi_w >> shift) & 0xFFu));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int32_t dp_lo = __dp4a(q_lo, xq_lo[m], 0);
            const int32_t dp_hi = __dp4a(q_hi, xq_hi[m], 0);
            float v = fmaf(ds_hi * xd_hi[m], static_cast<float>(dp_hi),
                           (ds_lo * xd_lo[m]) * static_cast<float>(dp_lo));
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + expf(-round_bf16(v)));
                const std::size_t xn_off = (static_cast<std::size_t>(m) * 4u + g) * group_dim + d;
                mix[m] = fmaf(__bfloat162float(__ldg(xn + xn_off)), sig, mix[m]);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint16_t bf_bits = f32_to_bf16_bits(mix[m] * 0.25f);
            out_bf16[static_cast<std::size_t>(m) * group_dim + d] = bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(m) * tap_row_elems + tap_col_offset + d] = bf_bits;
            }
        }
    }
    if (q8_qs_out != nullptr) {
        gated_mix_pair_emit_q8<M, 4, 8>(bx, tid, warp, lane, group_dim, out_bf16, split_done,
                                        q8_qs_out, q8_ds_out, sm_is_last);
    }
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_gated_mix_dp4a_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                           const float2* __restrict__ q8_ds, const __nv_bfloat16* __restrict__ xn,
                           float* __restrict__ split_partial, uint32_t* __restrict__ split_done,
                           uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                           std::size_t tap_row_elems, std::size_t tap_col_offset,
                           int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                           int groups, int group_dim) {
    __shared__ float sm_red[32][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int r0 = g * group_dim + bx * 32;
    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        dp4a_row_accum<Fmt, M, 1, Evict>(w, r0 + rl, 0, nchunks, q8_qs, q8_ds, nblocks, wpol, lane,
                                         acc);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[rl][m] = part;
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float gate_dot = (pm < M) ? sm_red[pr][pm] : 0.0f;
    gated_mix_tile_epilogue<M>(bx, g, groups, group_dim, tid, gate_dot, xn, split_partial,
                               split_done, out_bf16, tap_out, tap_row_elems, tap_col_offset,
                               q8_qs_out, q8_ds_out, sm_is_last);
}

template <int M, l2::Evict Evict>
void launch_gated_mix_evict(const weights::Dense& w, const Q8ScratchDev& q8_in,
                            const Q8ScratchDev& q8_out, const __nv_bfloat16* xn,
                            uint16_t* out_bf16, const GatedMixSpec& spec, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(spec.group_dim >> 5), static_cast<unsigned>(spec.groups));
    const dim3 grid16(static_cast<unsigned>(spec.group_dim >> 4));
    const dim3 grid8(static_cast<unsigned>(spec.group_dim >> 3));
    auto* tap_u16 = static_cast<uint16_t*>(spec.tap_out);
    int32_t* q8_qs_out = spec.emit_q8 ? q8_out.qs : nullptr;
    float2* q8_ds_out = spec.emit_q8 ? q8_out.ds : nullptr;
    const bool q8_split_aligned =
        (w.format == weights::DenseFormat::q8_0) && (w.scales != nullptr) &&
        ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u);
    if (spec.groups == 4 && w.cols == 256) {
        if constexpr (M >= 2) {
            if (w.format == weights::DenseFormat::q6_k &&
                (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u) {
                const dim3 grid32(static_cast<unsigned>(spec.group_dim >> 5));
                constexpr auto k_fn = gemv_gated_mix_mma_q6k_32col_kernel<M, Evict>;
                set_smem_carveout_once(k_fn, 100);
                launch_dense(k_fn, grid32, 256, 0, 1, false, false, stream, w, q8_in.qs, q8_in.ds,
                             xn, out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset,
                             q8_qs_out, q8_ds_out, spec.group_dim);
                return;
            }
            if (q8_split_aligned) {
                launch_dense(gemv_gated_mix_mma_q8_16col_kernel<M, Evict>, grid16, 128, 0, 1,
                             false, false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done,
                             out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                             q8_ds_out, spec.group_dim);
                return;
            }
        } else {
            if (w.format == weights::DenseFormat::q6_k) {
                launch_dense(gemv_gated_mix_q6k_dp4a_8col_kernel<M, Evict>, grid8, 256, 0, 1, false,
                             false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done, out_bf16,
                             tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out, q8_ds_out,
                             spec.group_dim);
                return;
            }
            if (q8_split_aligned) {
                launch_dense(gemv_gated_mix_q8_dp4a_16col_kernel<M, Evict>, grid16, 256, 0, 1,
                             false, false, stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_done,
                             out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                             q8_ds_out, spec.group_dim);
                return;
            }
        }
    }
    auto launch_dp4a = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_gated_mix_dp4a_kernel<k_fmt, M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w, q8_in.qs, q8_in.ds, xn, q8_in.split_partial, q8_in.split_done,
                     out_bf16, tap_u16, spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                     q8_ds_out, spec.groups, spec.group_dim);
    };
    if (w.format == weights::DenseFormat::q6_k) {
        launch_dp4a(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q6_k>{});
    } else {
        launch_dp4a(std::integral_constant<weights::DenseFormat, weights::DenseFormat::q8_0>{});
    }
}

template <int M>
void launch_gated_mix(const weights::Dense& w, const Q8ScratchDev& q8_in,
                      const Q8ScratchDev& q8_out, const __nv_bfloat16* xn, uint16_t* out_bf16,
                      const GatedMixSpec& spec, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_gated_mix_evict<M, decltype(ev_c)::value>(w, q8_in, q8_out, xn, out_bf16, spec, stream);
    });
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
gemv_gated_mix_native_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                             const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ xn, uint16_t* __restrict__ out_bf16,
                             uint16_t* __restrict__ tap_out, std::size_t tap_row_elems,
                             std::size_t tap_col_offset, int group_dim, uint32_t zero_opaque) {
    constexpr int k_groups = 4;
    constexpr int k_cols = 256;
    constexpr std::size_t k_row_bytes =
        static_cast<std::size_t>(k_cols) * ((Fmt != weights::DenseFormat::bf16) ? 1 : 2);
    __shared__ float sm_gate[k_groups][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x);
    const uint64_t wpol = l2::policy<Evict>();
    const std::size_t wrow = static_cast<std::size_t>(c) * group_dim + d;
    const uint8_t* wr = w + wrow * k_row_bytes;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if constexpr (Fmt == weights::DenseFormat::bf16) {
        const uint4 wv = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(lane) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(wv, x, k_cols, lane * 8, acc);
    } else {
        const uint2 wv = l2::ld_stream_u2_256b<Evict>(wr + static_cast<std::size_t>(lane) * 8, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u2_m<Fmt, M>(wv, x, k_cols, lane * 8, acc);
    }

    const float sc = native_row_scale<Fmt>(scales, wrow);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) sm_gate[c][m] = sigmoid_f32(round_bf16(v));
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float mix = 0.0f;
#pragma unroll
        for (int g = 0; g < k_groups; ++g) {
            const std::size_t xn_off =
                (static_cast<std::size_t>(tid) * k_groups + g) * group_dim + d;
            mix = fmaf(__bfloat162float(pdl_ldg_dep_bf16(xn + xn_off)), sm_gate[g][tid], mix);
        }
        const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
        out_bf16[static_cast<std::size_t>(tid) * group_dim + d] = bf_bits;
        if (tap_out != nullptr) {
            tap_out[static_cast<std::size_t>(tid) * tap_row_elems + tap_col_offset + d] = bf_bits;
        }
    }
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
__global__ void __launch_bounds__(64, 8)
gemv_gated_mix_native_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                                 const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ xn,
                                 uint16_t* __restrict__ out_bf16, uint16_t* __restrict__ tap_out,
                                 std::size_t tap_row_elems, std::size_t tap_col_offset,
                                 int group_dim, int active_m, uint32_t zero_opaque) {
    constexpr int k_groups = 4;
    constexpr int k_warps = 2;
    constexpr int k_cols = 256;
    constexpr int k_ks = k_cols / k_warps;
    constexpr int k_cpl = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr int k_span = 4 * k_cpl;
    constexpr int k_nj = k_ks / k_span;
    constexpr int k_u = 2;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    constexpr std::size_t k_row_bytes = static_cast<std::size_t>(k_cols) * k_elem_bytes;
    // Stride 17 avoids 2-way SMEM bank conflicts between MMA store and epilogue read.
    __shared__ float sm[k_warps][8][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * 4;
    const int m_off = static_cast<int>(blockIdx.y) * 8;
    const int loc_m = min(8, active_m - m_off);
    const int d_off = g & 3;
    const int d_cur = d0 + d_off;
    const bool valid_d = (d_cur < group_dim);
    const int grp_a = g >> 2;
    const int grp_b = grp_a + 2;
    const std::size_t wra = static_cast<std::size_t>(grp_a) * group_dim + (valid_d ? d_cur : 0);
    const std::size_t wrb = static_cast<std::size_t>(grp_b) * group_dim + (valid_d ? d_cur : 0);
    const std::size_t c0 = static_cast<std::size_t>(warp * k_ks + t * k_cpl);
    const std::size_t c0_bytes = c0 * k_elem_bytes;
    const uint8_t* wa = w + wra * k_row_bytes + c0_bytes;
    const uint8_t* wb = w + wrb * k_row_bytes + c0_bytes;
    const bool lx = (g < loc_m);
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? (m_off + g) : 0) * k_cols + c0;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool waited = false;
    if (d0 + 4 <= group_dim) {
        mma_k_loop<Fmt, k_nj, k_u, Evict, false, true>(acc, wa, wb, xp, true, true, lx, wpol,
                                                       zero_opaque, waited);
    } else {
        mma_k_loop<Fmt, k_nj, k_u, Evict, true, true>(acc, wa, wb, xp, valid_d, valid_d, lx, wpol,
                                                      zero_opaque, waited);
    }

    mma_store_tile_smem(sm[warp], acc, g, t);
    __syncthreads();

    if (tid < 32) {
        const int pm = tid >> 2;
        const int pd = tid & 3;
        const int d = d0 + pd;
        if (pm < loc_m && d < group_dim) {
            const int gm = m_off + pm;
            float mix = 0.0f;
#pragma unroll
            for (int grp = 0; grp < k_groups; ++grp) {
                const int srow = grp * 4 + pd;
                const float dot = sm[0][pm][srow] + sm[1][pm][srow];
                const float sc =
                    native_row_scale<Fmt>(scales, static_cast<std::size_t>(grp) * group_dim + d);
                const float gate = sigmoid_f32(round_bf16(dot * sc));
                const std::size_t xn_off =
                    (static_cast<std::size_t>(gm) * k_groups + grp) * group_dim + d;
                mix = fmaf(__bfloat162float(pdl_ldg_dep_bf16(xn + xn_off)), gate, mix);
            }
            const uint16_t bf_bits = f32_to_bf16_bits(mix * 0.25f);
            out_bf16[static_cast<std::size_t>(gm) * group_dim + d] = bf_bits;
            if (tap_out != nullptr) {
                tap_out[static_cast<std::size_t>(gm) * tap_row_elems + tap_col_offset + d] =
                    bf_bits;
            }
        }
    }
    pdl_trigger();
}

}  // namespace

bool can_gemv_gated_mix(const weights::Dense& w, int m, int groups, int group_dim) noexcept {
    if (is_native_format(w.format)) {
        return m >= 1 && m <= k_max_batch_decode_m && native_fused_weight_ok(w, false) &&
               w.cols == 256 && groups == 4 && group_dim > 0 && groups * group_dim == w.rows;
    }
    if (!can_prepare_q8_1(w, m) || w.row_map != nullptr) return false;
    const bool s8tc_ok = w.layout == weights::DenseLayout::s8tc_16x32 && groups == 4 &&
                         s8tc_supports_format(w.format);
    if (!s8tc_ok && w.format != weights::DenseFormat::q6_k &&
        w.format != weights::DenseFormat::q8_0) {
        return false;
    }
    if (groups <= 0 || group_dim <= 0 || (group_dim & 31) != 0) return false;
    if (groups * group_dim != w.rows) return false;
    if ((group_dim >> 5) > k_q8_max_blocks || (group_dim >> 5) > k_q8_done_max_tiles) {
        return false;
    }
    return static_cast<std::size_t>(w.rows) * k_max_decode_m * sizeof(float2) <=
           k_q8_partial_floats * sizeof(float);
}

void gemv_gated_mix(const void* x_bf16, const void* xn_bf16, int m, int cols,
                    const weights::Dense& w, const GatedMixSpec& spec, bool x_q8_ready,
                    void* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream) {
    SEPPIA_CHECK(xn_bf16 != nullptr && out_bf16 != nullptr, "dense::gemv_gated_mix: null pointer");
    SEPPIA_CHECK(w.cols == cols && can_gemv_gated_mix(w, m, spec.groups, spec.group_dim),
                 "dense::gemv_gated_mix: invalid weight or spec");
    validate_weight(w, cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(out_bf16);
    const auto* xn = static_cast<const __nv_bfloat16*>(xn_bf16);
    if (is_native_format(w.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && !spec.emit_q8,
                     "dense::gemv_gated_mix: native format requires x_bf16 and emit_q8=false");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                launch_dense(gemv_gated_mix_native_kernel<decltype(fc)::value, decltype(mc)::value,
                                                          decltype(ec)::value>,
                             dim3(static_cast<unsigned>(spec.group_dim)), 128, 0, 1, false, use_pdl,
                             stream, static_cast<const uint8_t*>(w.data),
                             static_cast<const float*>(w.scales), xp, xn, out_u16,
                             static_cast<uint16_t*>(spec.tap_out), spec.tap_row_elems,
                             spec.tap_col_offset, spec.group_dim, 0u);
            });
            return;
        }
        const dim3 grid(static_cast<unsigned>((spec.group_dim + 3) / 4),
                        static_cast<unsigned>((m + 7) / 8));
        dispatch_native_mma(w.format, use_l2, [&](auto fc, auto ec) {
            launch_dense(
                gemv_gated_mix_native_mma_kernel<decltype(fc)::value, decltype(ec)::value>, grid,
                64, 0, 1, false, use_pdl, stream, static_cast<const uint8_t*>(w.data),
                static_cast<const float*>(w.scales), xp, xn, out_u16,
                static_cast<uint16_t*>(spec.tap_out), spec.tap_row_elems, spec.tap_col_offset,
                spec.group_dim, m, 0u);
        });
        return;
    }
    SEPPIA_CHECK(!spec.emit_q8 || spec.q8_in_slot != spec.q8_out_slot,
                 "dense::gemv_gated_mix: aliasing q8 slots");
    if (!x_q8_ready) {
        prepare_q8_1(x_bf16, m, cols, q8_1_needs_sum(w.format), stream, spec.q8_in_slot);
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, spec.q8_in_slot);
    const Q8ScratchDev q8_out = slot_of(base_q8, spec.q8_out_slot);
    if (w.layout == weights::DenseLayout::s8tc_16x32 && spec.groups == 4) {
        detail::s8tc_gated_mix_q8(w, m, q8_in.qs, q8_in.ds, xn, q8_in.split_partial,
                                  q8_in.split_done, out_u16, q8_out.qs, q8_out.ds, spec, facts.sms,
                                  use_pdl, use_l2, stream);
        return;
    }
    dispatch_m(m, "dense::gemv_gated_mix: m must be in 1..8", [&](auto mc) {
        launch_gated_mix<std::decay_t<decltype(mc)>::value>(w, q8_in, q8_out, xn, out_u16, spec,
                                                            use_l2, stream);
    });
}

}  // namespace seppia::kernels::dense
