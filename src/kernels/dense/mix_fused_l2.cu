#include "kernels/dense/mix_device.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using namespace detail;

template <int M>
__device__ __forceinline__ float reduce_scatter_8(const float (&in)[M]) {
    constexpr int k_pow2 = pow2_ceil(M);
    static_assert(k_pow2 <= 8);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    float t[k_pow2];
#pragma unroll
    for (int i = 0; i < k_pow2; ++i) t[i] = i < M ? in[i] : 0.0f;
#pragma unroll
    for (int o = 4; o >= k_pow2; o >>= 1) {
#pragma unroll
        for (int i = 0; i < k_pow2; ++i) t[i] += __shfl_xor_sync(0xFFFFFFFFu, t[i], o);
    }
    transpose_stage<k_pow2 / 2>(t, 0xFFFFFFFFu, sub);
    return t[0];
}

template <int M>
__device__ __forceinline__ float dot_gall_f32_reduce8(const float (&w)[8],
                                                      const float (*gall)[k_gate_rank], int sub) {
    float d[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&gall[m][sub * 8]);
        const float4 g1 = *reinterpret_cast<const float4*>(&gall[m][sub * 8 + 4]);
        d[m] = fmaf(w[0], g0.x,
                    fmaf(w[1], g0.y,
                         fmaf(w[2], g0.z,
                              fmaf(w[3], g0.w,
                                   fmaf(w[4], g1.x,
                                        fmaf(w[5], g1.y, fmaf(w[6], g1.z, w[7] * g1.w)))))));
    }
    return reduce_scatter_8<M>(d);
}

template <weights::DenseFormat Fmt, int M>
__device__ __forceinline__ float dot_gall_reduce8(const typename gate::FmtTraits<Fmt>::Vec8& u,
                                                  const float (*gall)[k_gate_rank], int sub) {
    float w[8];
    gate::FmtTraits<Fmt>::unpack8(u, w);
    return dot_gall_f32_reduce8<M>(w, gall, sub);
}

template <int B>
__host__ __device__ constexpr int gate_counter_base() noexcept {
    if constexpr (B == 32) return 16;
    return 24;
}

template <int B>
__host__ __device__ constexpr int mix_pair_gates_counter_base() noexcept {
    if constexpr (B == 32) return 36;
    return 49;
}

template <int B, int M>
__device__ __forceinline__ void gates_l2_ss_arrive(float my_sq, float* red, float* ws_ss_g,
                                                   int rank, int t, int warp, int lane,
                                                   uint32_t* cnt_ss, uint32_t& target) {
    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 8);
    my_sq += __shfl_xor_sync(0xFFFFFFFFu, my_sq, 16);
    if (lane < M) red[warp * 8 + lane] = my_sq;
    __syncthreads();
    if (t < M) __stcg(ws_ss_g + t * B + rank, sum_l2_warps(red, t, 8));
    (void)barrier_arrive_mono<B>(cnt_ss, target);
}

template <int B, int M, bool LaunchDep>
__device__ __forceinline__ float gates_l2_ss_rinv(const float* ws_ss_g, float (&s_rinv)[M],
                                                  int warp, int lane, int sub, uint32_t* cnt_ss,
                                                  uint32_t target) {
    barrier_wait(cnt_ss, target);
    if (warp < M) {
        float s = 0.0f;
#pragma unroll
        for (int d = lane; d < B; d += 32) s += __ldcg(ws_ss_g + warp * B + d);
        s = warp_reduce_sum(s);
        if (lane == 0) s_rinv[warp] = rsqrtf(s / k_h + k_eps);
    }
    __syncthreads();
    if constexpr (LaunchDep) pdl_launch_dependents();
    return (sub < M) ? s_rinv[sub] : 0.0f;
}

template <int B, int M, bool PreNormBf16, bool FuseRouter, l2::Evict Evict,
          weights::DenseFormat Fmt>
__device__ __forceinline__ void gates_l2_body(const gate::Args& a, int g, int rank,
                                              const __nv_bfloat16* xh_bf16_g,
                                              const __nv_bfloat16* xm_bf16_g, float* ws_ss_g,
                                              uint32_t* cnt_down, uint32_t* cnt_ss,
                                              uint32_t* cnt_prod, uint32_t expected_prod,
                                              uint32_t* cnt_gate_done, const RouterL2Args* rt,
                                              uint32_t* cnt_xm, uint32_t* cnt_rt,
                                              float (*gall)[k_gate_rank], float* red,
                                              float (&s_rinv)[M], uint32_t& s_last) {
    using Traits = gate::FmtTraits<Fmt>;
    using Vec8 = typename Traits::Vec8;
    constexpr int k_rpc = k_gate_rank / B;
    constexpr int k_cpc = k_h / B;
    constexpr int k_c_iters = k_cpc / k_l2_grps;
    constexpr int k_n = k_rpc * M;
    static_assert(k_rpc * B == k_gate_rank && k_c_iters * k_l2_grps == k_cpc &&
                  (k_rpc == 2 || k_rpc == 4));

    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int sub = t & 7;
    const int grp = t >> 3;
    const int col = t * 8;
    const int c_base = rank * k_cpc;
    const uint64_t wpol = l2::policy<Evict>();

    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

    constexpr int k_r_rpc = FuseRouter ? (k_experts / B) : 1;
    uint4 wrv[k_r_rpc];
    uint32_t target = 0u;

    Vec8 wdh[k_rpc], wdm[k_rpc];
    constexpr int k_pf = k_c_iters <= 2 ? k_c_iters : 1;
    Vec8 uf_pf[k_pf], ug_pf[k_pf];
#pragma unroll
    for (int r = 0; r < k_rpc; ++r) {
        const std::size_t row_off =
            (static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + r) * 2 * k_h;
        wdh[r] = Traits::template load8<Evict>(a.w_down, row_off + col, wpol);
        wdm[r] = Traits::template load8<Evict>(a.w_down, row_off + k_h + col, wpol);
    }
    if constexpr (PreNormBf16) {
#pragma unroll
        for (int it = 0; it < k_pf; ++it) {
            const int c = c_base + it * k_l2_grps + grp;
            const std::size_t woff =
                (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
            uf_pf[it] = Traits::template load8<Evict>(a.w_forget, woff, wpol);
            ug_pf[it] = Traits::template load8<Evict>(a.w_gain, woff, wpol);
        }
        if constexpr (FuseRouter) {
            prefetch_router_weights<k_r_rpc, Evict>(rt->w, rank * k_r_rpc, col, wpol, wrv);
        }
    }

    float sd_pf = 1.0f;
    if constexpr (!Traits::k_is_bf16 && PreNormBf16) {
        if (t < k_n) {
            const int r = t / M;
            const std::size_t wrow = static_cast<std::size_t>(g) * k_gate_rank + rank * k_rpc + r;
            sd_pf = Traits::load_scale(a.w_down_scales, wrow);
        }
    }

    constexpr bool k_pre_unpack =
        (k_rpc <= 2) &&
        ((M > 1 && (PreNormBf16 || M <= 4)) || (!Traits::k_is_bf16 && PreNormBf16));
    float wfh[k_pre_unpack ? k_rpc : 1][8];
    float wfm[k_pre_unpack ? k_rpc : 1][8];
    if constexpr (k_pre_unpack) {
#pragma unroll
        for (int r = 0; r < k_rpc; ++r) {
            Traits::unpack8(wdh[r], wfh[r]);
            Traits::unpack8(wdm[r], wfm[r]);
        }
    }

    auto dot_wd = [&](int r, const float (&xh)[8], const float (&xm)[8]) {
        float a_val = 0.0f;
        if constexpr (k_pre_unpack) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                a_val = fmaf(wfh[r][e], xh[e], fmaf(wfm[r][e], xm[e], a_val));
            }
        } else {
            float th[8], tm[8];
            Traits::unpack8(wdh[r], th);
            Traits::unpack8(wdm[r], tm);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                a_val = fmaf(th[e], xh[e], fmaf(tm[e], xm[e], a_val));
            }
        }
        return a_val;
    };

    if constexpr (PreNormBf16) {
        wait_producers(cnt_prod, expected_prod);
        float acc[k_n];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
            float xh[8], xm[8];
            const uint4 vh = __ldcg(reinterpret_cast<const uint4*>(xh_bf16_g + off));
            const uint4 vm = __ldcg(reinterpret_cast<const uint4*>(xm_bf16_g + off));
            unpack_bf16x8(vh, xh);
            unpack_bf16x8(vm, xm);
#pragma unroll
            for (int r = 0; r < k_rpc; ++r) acc[r * M + m] = dot_wd(r, xh, xm);
        }
        reduce_to_smem<k_n>(acc, red, warp, lane);
        if (t < k_n) {
            const int r = t / M;
            const int m = t % M;
            const float sum = sum_l2_warps(red, t);
            __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank +
                       rank * k_rpc + r,
                   round_bf16(Traits::k_is_bf16 ? sum : sum * sd_pf));
        }
    } else {
        pdl_wait_fenced(a.zero_opaque);
        pdl_launch_dependents();
#pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m > 0) __syncthreads();
            const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
            const float4 h0 = *reinterpret_cast<const float4*>(hg + off);
            const float4 h1 = *reinterpret_cast<const float4*>(hg + off + 4);
            const float4 m0 = *reinterpret_cast<const float4*>(mg + off);
            const float4 m1 = *reinterpret_cast<const float4*>(mg + off + 4);
            const float ss[2] = {sumsq4_fma(h0) + sumsq4_fma(h1),
                                 sumsq4_fma(m0) + sumsq4_fma(m1)};
            reduce_to_smem<2>(ss, red, warp, lane);
            const float rh = rsqrtf(sum_l2_warps(red, 0) / k_h + k_eps);
            const float rm = rsqrtf(sum_l2_warps(red, 1) / k_h + k_eps);
            float xh[8], xm[8];
            round_bf16x8(h0, h1, rh, xh);
            round_bf16x8(m0, m1, rm, xm);
            float acc[k_rpc];
#pragma unroll
            for (int r = 0; r < k_rpc; ++r) acc[r] = dot_wd(r, xh, xm);
            __syncthreads();
            reduce_to_smem<k_rpc>(acc, red, warp, lane);
            if (t < k_rpc) {
                const float sum = sum_l2_warps(red, t);
                const float val = Traits::k_is_bf16
                                      ? sum
                                      : sum * Traits::load_scale(
                                                  a.w_down_scales,
                                                  static_cast<std::size_t>(g) * k_gate_rank +
                                                      rank * k_rpc + t);
                __stcg(a.ws_down + (static_cast<std::size_t>(g) * M + m) * k_gate_rank +
                           rank * k_rpc + t,
                       round_bf16(val));
            }
        }
    }

    const bool last_down = barrier_arrive_mono<B>(cnt_down, target);
    if constexpr (PreNormBf16) {
        if (last_down) {
            if (cnt_gate_done) {
                uint32_t gt;
                // Acq-rel ensures all 3 gates completed cnt_down before resetting shared producer counter.
                asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                             : "=r"(gt)
                             : "l"(cnt_gate_done)
                             : "memory");
                if (gt == 2u) {
                    *cnt_prod = 0u;
                    *cnt_gate_done = 0u;
                }
            } else {
                *cnt_prod = 0u;
            }
        }
    } else {
#pragma unroll
        for (int it = 0; it < k_pf; ++it) {
            const int c = c_base + it * k_l2_grps + grp;
            const std::size_t woff =
                (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
            uf_pf[it] = Traits::template load8<Evict>(a.w_forget, woff, wpol);
            ug_pf[it] = Traits::template load8<Evict>(a.w_gain, woff, wpol);
        }
    }

    float h_reg[k_c_iters], m_reg[k_c_iters];
    float sf_reg[Traits::k_is_bf16 ? 1 : k_c_iters];
    float sg_reg[Traits::k_is_bf16 ? 1 : k_c_iters];
    if (sub < M) {
        const float* hm = hg + static_cast<std::size_t>(sub) * k_h + c_base;
        const float* mm = mg + static_cast<std::size_t>(sub) * k_h + c_base;
        const std::size_t sbase = static_cast<std::size_t>(g) * k_h + c_base;
#pragma unroll
        for (int it = 0; it < k_c_iters; ++it) {
            const int dc = it * k_l2_grps + grp;
            h_reg[it] = PreNormBf16 ? __ldcg(hm + dc) : hm[dc];
            m_reg[it] = PreNormBf16 ? __ldcg(mm + dc) : mm[dc];
            if constexpr (!Traits::k_is_bf16) {
                sf_reg[it] = Traits::load_scale(a.w_forget_scales, sbase + dc);
                sg_reg[it] = Traits::load_scale(a.w_gain_scales, sbase + dc);
            }
        }
    }

    constexpr bool k_pre_unpack_fg = (!Traits::k_is_bf16) && (k_c_iters <= 2) && (M <= 2);
    float wff[k_pre_unpack_fg ? k_pf : 1][8];
    float wfg[k_pre_unpack_fg ? k_pf : 1][8];
    if constexpr (k_pre_unpack_fg) {
#pragma unroll
        for (int it = 0; it < k_pf; ++it) {
            Traits::unpack8(uf_pf[it], wff[it]);
            Traits::unpack8(ug_pf[it], wfg[it]);
        }
    }

    barrier_wait(cnt_down, target);

    const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
    constexpr int k_g4 = M * (k_gate_rank / 4);
    if (t < k_g4) {
        const int m = t / (k_gate_rank / 4);
        const int q4 = t % (k_gate_rank / 4);
        *reinterpret_cast<float4*>(&gall[m][q4 * 4]) =
            __ldcg(reinterpret_cast<const float4*>(down_src) + t);
    }
    __syncthreads();

    float my_sq = 0.0f;
#pragma unroll
    for (int it = 0; it < k_c_iters; ++it) {
        float my_df, my_dg;
        if constexpr (k_pre_unpack_fg) {
            my_df = dot_gall_f32_reduce8<M>(wff[it], gall, sub);
            my_dg = dot_gall_f32_reduce8<M>(wfg[it], gall, sub);
        } else {
            const int dc = it * k_l2_grps + grp;
            const int c = c_base + dc;
            const std::size_t woff =
                (static_cast<std::size_t>(g) * k_h + c) * k_gate_rank + sub * 8;
            const Vec8 uf =
                it < k_pf ? uf_pf[it] : Traits::template load8<Evict>(a.w_forget, woff, wpol);
            const Vec8 ug =
                it < k_pf ? ug_pf[it] : Traits::template load8<Evict>(a.w_gain, woff, wpol);
            my_df = dot_gall_reduce8<Fmt, M>(uf, gall, sub);
            my_dg = dot_gall_reduce8<Fmt, M>(ug, gall, sub);
        }

        if (sub < M) {
            float gv;
            if constexpr (Traits::k_is_bf16) {
                gv = (1.0f - tanhf(my_df)) * h_reg[it] + tanhf(my_dg) * m_reg[it];
            } else {
                gv = (1.0f - tanhf(my_df * sf_reg[it])) * h_reg[it] +
                     tanhf(my_dg * sg_reg[it]) * m_reg[it];
            }
            h_reg[it] = gv;
            my_sq = fmaf(gv, gv, my_sq);
        }
    }

    gates_l2_ss_arrive<B, M>(my_sq, red, ws_ss_g, rank, t, warp, lane, cnt_ss, target);

    float nw_reg[k_c_iters];
    if (sub < M) {
        const float* nw_base = a.norm_w + static_cast<std::size_t>(g) * k_h + c_base;
#pragma unroll
        for (int it = 0; it < k_c_iters; ++it) {
            nw_reg[it] = __ldg(nw_base + it * k_l2_grps + grp);
        }
    }

    const float rinv =
        gates_l2_ss_rinv<B, M, !FuseRouter && PreNormBf16>(ws_ss_g, s_rinv, warp, lane, sub,
                                                           cnt_ss, target);

#pragma unroll
    for (int it = 0; it < k_c_iters; ++it) {
        const float hv = (sub < M) ? h_reg[it] : 0.0f;
        const float ov = (sub < M) ? (hv * rinv * nw_reg[it]) : 0.0f;
        const float o1 = __shfl_down_sync(0xFFFFFFFFu, ov, 8);
        const float o2 = __shfl_down_sync(0xFFFFFFFFu, ov, 16);
        const float o3 = __shfl_down_sync(0xFFFFFFFFu, ov, 24);
        if (a.out_f32) {
            const float h1 = __shfl_down_sync(0xFFFFFFFFu, hv, 8);
            const float h2 = __shfl_down_sync(0xFFFFFFFFu, hv, 16);
            const float h3 = __shfl_down_sync(0xFFFFFFFFu, hv, 24);
            if (lane < M) {
                const std::size_t out_idx = (static_cast<std::size_t>(g) * M + lane) * k_h +
                                            c_base + it * k_l2_grps + warp * 4;
                *reinterpret_cast<float4*>(a.out_f32 + out_idx) = make_float4(hv, h1, h2, h3);
            }
        }
        if (lane < M) {
            const std::size_t out_idx = (static_cast<std::size_t>(g) * M + lane) * k_h + c_base +
                                        it * k_l2_grps + warp * 4;
            store_bf16x4(a.out_bf16 + out_idx, make_float4(ov, o1, o2, o3));
        }
    }

    if constexpr (FuseRouter) {
        (void)barrier_arrive_mono<B>(cnt_xm, target);
        barrier_wait(cnt_xm, target);
        router_dot_finish<B, M, true>(*rt, rank, rt->x, wrv, red, cnt_rt, s_last, nullptr);
    }
}

template <int B, int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt, (B >= 32 || M <= 1) ? 2 : 1)
gates_l2_fused_kernel(gate::Args a, uint32_t* __restrict__ counters) {
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ float red[k_l2_nw * 32];
    __shared__ float s_rinv[M];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x) % B;
    const int g = static_cast<int>(blockIdx.x) / B;
    uint32_t* cnt_down = counters + gate_counter_base<B>() + 2 * g;
    float* ws_ss_g = a.ws_ss + static_cast<std::size_t>(g) * B * M;

    gates_l2_body<B, M, false, false, Evict, Fmt>(a, g, rank, nullptr, nullptr, ws_ss_g, cnt_down,
                                                  cnt_down + 1, nullptr, 0u, nullptr, nullptr,
                                                  nullptr, nullptr, gall, red, s_rinv, s_last);
}

template <int Ns, int Q, int B, int M, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt, ((B == 32 && M <= 4) || M <= 1) ? 2 : 1)
mix_pair_gates_kernel(MixKernelArgs ma, MixKernelArgs mb, gate::Args ga,
                      __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    __shared__ union {
        MixSmem<32, k_max_mix_queries> mix;
        GateSmem<M> gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 34;
    uint32_t* cnt_gate_done = counters + 35;

    if (bid < 2 * M) {
        if (bid < M) {
            const std::size_t h_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<k_l2_nt, Ns, Q, false, false, false, true, false>(
                ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3, ws_norm, h_stride, Q);
        } else {
            __nv_bfloat16* m_dst = ws_norm + slab;
            const std::size_t m_stride = (Q == 1) ? slab : 2 * slab;
            mix_token<k_l2_nt, 2, 4, false, false, false, true, false>(
                mb, bid - M, smem.mix.red1, smem.mix.red2, smem.mix.red3, m_dst, m_stride, 3);
        }
        release_prod_counter(cnt_prod);
        return;
    }

    const int cid = bid - 2 * M;
    const int rank = cid % B;
    const int g = cid / B;
    uint32_t* cnt_down = counters + mix_pair_gates_counter_base<B>() + 2 * g;

    const __nv_bfloat16* xh_g =
        (Q == 1) ? ws_norm : (ws_norm + static_cast<std::size_t>(2 * g) * slab);
    const __nv_bfloat16* xm_g =
        (Q == 1) ? (ws_norm + static_cast<std::size_t>(1 + g) * slab)
                 : (ws_norm + static_cast<std::size_t>(2 * g + 1) * slab);
    float* ws_ss_g = (Q == 1)
                         ? (reinterpret_cast<float*>(ws_norm + 4 * slab) + static_cast<std::size_t>(g) * B * M)
                         : reinterpret_cast<float*>(ws_norm + static_cast<std::size_t>(2 * g) * slab);

    gates_l2_body<B, M, true, false, Evict, Fmt>(ga, g, rank, xh_g, xm_g, ws_ss_g, cnt_down,
                                                 cnt_down + 1, cnt_prod,
                                                 static_cast<uint32_t>(2 * M), cnt_gate_done,
                                                 nullptr, nullptr, nullptr, smem.gate.gall,
                                                 smem.gate.red, smem.gate.s_rinv, smem.gate.s_last);
}

template <int Ns, int M, bool HasCopies, l2::Evict Evict, weights::DenseFormat Fmt>
__global__ void __launch_bounds__(k_l2_nt, (M <= 2 && !HasCopies) ? 2 : 1)
mix_gate_router_kernel(MixKernelArgs ma, gate::Args ga, RouterL2Args rt,
                       __nv_bfloat16* __restrict__ ws_norm, uint32_t* __restrict__ counters) {
    __shared__ union {
        MixSmem<block_sum_slots<Ns + Ns>(), block_sum_slots<1>()> mix;
        GateSmem<M> gate;
    } smem;

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t slab = static_cast<std::size_t>(M) * k_h;
    uint32_t* cnt_prod = counters + 42;

    if (bid < M) {
        mix_token<k_l2_nt, Ns, 1, HasCopies, false, false, true, false>(
            ma, bid, smem.mix.red1, smem.mix.red2, smem.mix.red3, ws_norm, slab, 1);
        release_prod_counter(cnt_prod);
        return;
    }

    if (bid < 2 * M) {
        const int m = bid - M;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int col = t * 8;
        pdl_wait_fenced(ga.zero_opaque);
        const std::size_t off = static_cast<std::size_t>(m) * k_h + col;
        const float4 m0 = *reinterpret_cast<const float4*>(ga.msg + off);
        const float4 m1 = *reinterpret_cast<const float4*>(ga.msg + off + 4);
        const float ss[1] = {sumsq4_fma(m0) + sumsq4_fma(m1)};
        reduce_to_smem<1>(ss, smem.gate.red, warp, lane);
        const float rm = rsqrtf(sum_l2_warps(smem.gate.red, 0) / k_h + k_eps);
        __nv_bfloat16* dst = ws_norm + slab + off;
        store_bf16x4(dst, scale4(m0, rm));
        store_bf16x4(dst + 4, scale4(m1, rm));
        release_prod_counter(cnt_prod);
        return;
    }

    const int rank = bid - 2 * M;
    float* ws_ss_g = reinterpret_cast<float*>(ws_norm + 2 * slab);
    gates_l2_body<32, M, true, true, Evict, Fmt>(ga, 0, rank, ws_norm, ws_norm + slab, ws_ss_g,
                                                 counters + 43, counters + 44, cnt_prod,
                                                 static_cast<uint32_t>(2 * M), nullptr, &rt,
                                                 counters + 45, counters + 46, smem.gate.gall,
                                                 smem.gate.red, smem.gate.s_rinv, smem.gate.s_last);
}

template <class Kernel>
int max_active_blocks_for(Kernel kernel) {
    static std::array<std::atomic<int>, 16> cache{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= static_cast<int>(cache.size())) {
        (void)cudaGetLastError();
        return 1;
    }
    const auto idx = static_cast<std::size_t>(dev);
    int cached = cache[idx].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    int active = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, k_l2_nt, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        active = 1;
    }
    if (active <= 0) active = 1;
    cache[idx].store(active, std::memory_order_release);
    return active;
}

template <int Ns, int Q, int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_pair_gates_impl(int sms, const MixKernelArgs& ma, const MixKernelArgs& mb,
                                const gate::Args& ga, __nv_bfloat16* ws_norm,
                                uint32_t* counters, bool use_pdl, Stream stream) {
    auto try_b = [&](auto b_c, int min_sms) {
        constexpr int k_b = decltype(b_c)::value;
        const int need = 2 * M + 3 * k_b;
        auto k = mix_pair_gates_kernel<Ns, Q, k_b, M, Evict, Fmt>;
        if (min_sms > 0 && (sms < min_sms || (sms < need && sms * max_active_blocks_for(k) < need))) {
            return false;
        }
        launch_dense(k, dim3(static_cast<unsigned>(need)), k_l2_nt, 0, 1, false, use_pdl, stream,
                     ma, mb, ga, ws_norm, counters);
        return true;
    };
    if (try_b(std::integral_constant<int, 32>{}, 1)) return;
    (void)try_b(std::integral_constant<int, 16>{}, 0);
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_pair_gates_m(int ns, int q, int sms, const MixKernelArgs& ma,
                             const MixKernelArgs& mb, const gate::Args& ga,
                             __nv_bfloat16* ws_norm, uint32_t* counters, bool use_pdl,
                             Stream stream) {
    if (q == 1) {
        if (ns == 2) {
            launch_mix_pair_gates_impl<2, 1, M, Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters,
                                                            use_pdl, stream);
        } else if (ns == 3) {
            launch_mix_pair_gates_impl<3, 1, M, Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters,
                                                            use_pdl, stream);
        } else {
            SEPPIA_CHECK(ns == 4, "dense::mix_pair_gates: invalid nblocks");
            launch_mix_pair_gates_impl<4, 1, M, Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters,
                                                            use_pdl, stream);
        }
    } else if (ns == 3) {
        launch_mix_pair_gates_impl<3, 3, M, Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters,
                                                        use_pdl, stream);
    } else {
        SEPPIA_CHECK(ns == 4, "dense::mix_pair_gates: invalid nblocks");
        launch_mix_pair_gates_impl<4, 3, M, Evict, Fmt>(sms, ma, mb, ga, ws_norm, counters,
                                                        use_pdl, stream);
    }
}

template <int Ns, int M, bool HasCopies, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_gate_router_impl(const MixKernelArgs& ma, const gate::Args& ga,
                                 const RouterL2Args& rt, __nv_bfloat16* ws_norm, uint32_t* counters,
                                 bool use_pdl, Stream stream) {
    if constexpr (!(M == 1 && HasCopies)) {
        launch_dense(mix_gate_router_kernel<Ns, M, HasCopies, Evict, Fmt>,
                     dim3(static_cast<unsigned>(2 * M + 32)), k_l2_nt, 0, 1, false, use_pdl, stream,
                     ma, ga, rt, ws_norm, counters);
    } else {
        SEPPIA_CHECK(false, "dense::mix_gate_router: unsupported M=1 with copies");
    }
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_mix_gate_router_m(int ns, const MixKernelArgs& ma, const gate::Args& ga,
                              const RouterL2Args& rt, __nv_bfloat16* ws_norm, uint32_t* counters,
                              bool use_pdl, Stream stream) {
    const bool has_copies = ma.copies[0].dst != nullptr || ma.copies[1].dst != nullptr;
    dispatch_bool(has_copies, [&](auto hc_c) {
        constexpr bool k_hc = decltype(hc_c)::value;
        if (ns == 3) {
            launch_mix_gate_router_impl<3, M, k_hc, Evict, Fmt>(ma, ga, rt, ws_norm, counters,
                                                                use_pdl, stream);
        } else {
            SEPPIA_CHECK(ns == 4, "dense::mix_gate_router: invalid nblocks");
            launch_mix_gate_router_impl<4, M, k_hc, Evict, Fmt>(ma, ga, rt, ws_norm, counters,
                                                                use_pdl, stream);
        }
    });
}

template <int M, l2::Evict Evict, weights::DenseFormat Fmt>
void launch_gates_l2_fused_impl(const gate::Args& a, int num_gates, int l2_b,
                                uint32_t* counters, bool use_pdl, Stream stream) {
    auto go = [&](auto b_c) {
        constexpr int k_b = decltype(b_c)::value;
        launch_dense(gates_l2_fused_kernel<k_b, M, Evict, Fmt>,
                     dim3(static_cast<unsigned>(num_gates * k_b)), k_l2_nt, 0, 1, false, use_pdl,
                     stream, a, counters);
    };
    if (l2_b == 32) go(std::integral_constant<int, 32>{});
    else go(std::integral_constant<int, 16>{});
}

}  // namespace

namespace detail {

void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, bool use_l2, Stream stream) {
    const gate::Args a = gate::make_args(args);
    uint32_t* counters = args.workspace.counters;
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(args.weight_format, [&](auto fmt_c) {
                launch_gates_l2_fused_impl<decltype(mc)::value, decltype(ev_c)::value,
                                           decltype(fmt_c)::value>(a, args.num_gates, l2_b,
                                                                   counters, use_pdl, stream);
            });
        });
    });
}

}  // namespace detail

void mix_pair_gates(const Mix& primary, const Mix& msg, const Gates& gate_args,
                    const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = primary.visit.has_ablation() || primary.visit.has_steer() ||
                          msg.visit.has_ablation() || msg.visit.has_steer();
    const int m = primary.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool valid_ns_q =
        (primary.queries_count == 1 && primary.nblocks >= 1 && primary.nblocks <= 3) ||
        (primary.queries_count == 3 && (primary.nblocks == 2 || primary.nblocks == 3));
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        msg.m == m && gate_args.m == m && gate_args.num_gates == 3 && valid_ns_q &&
        gate_args.h_shared == (primary.queries_count == 1) &&
        msg.nblocks == 1 && msg.queries_count == 4 &&
        primary.out_bf16 == nullptr && msg.out_bf16 == nullptr &&
        primary.out_f32 == gate_args.h && msg.out_f32 == gate_args.msg &&
        facts.sms >= 2 * m + 48 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix_pair(primary, msg, paths, stream);
        gates(gate_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(primary);
    const MixKernelArgs mb = validate_mix_args(msg);
    const gate::Args ga = gate::make_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = primary.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_pair_gates_m<decltype(mc)::value, decltype(ev_c)::value,
                                        decltype(fmt_c)::value>(
                    ns, primary.queries_count, facts.sms, ma, mb, ga, ws_norm, counters, use_pdl,
                    stream);
            });
        });
    });
}

void mix_gate_router(const Mix& mix_args, const Gates& gate_args, const Router& router_args,
                     const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);
    const bool has_edit = mix_args.visit.has_ablation() || mix_args.visit.has_steer();
    const int m = mix_args.m;
    const std::size_t need_scratch = gates_down_bytes(m) + gates_gated_bytes(m);
    const bool has_copies =
        mix_args.copies[0].dst != nullptr || mix_args.copies[1].dst != nullptr;
    const bool can_fuse =
        mode == gpu::GatesRouterPath::non_coop && is_fast_m(m) && !has_edit &&
        !(m == 1 && has_copies) &&
        gate_args.m == m && router_args.m == m && gate_args.num_gates == 1 &&
        mix_args.queries_count == 1 && (mix_args.nblocks == 2 || mix_args.nblocks == 3) &&
        mix_args.out_bf16 == nullptr && mix_args.out_f32 == gate_args.h &&
        gate_args.out_bf16 != nullptr && gate_args.out_bf16 == router_args.x_bf16 &&
        facts.sms >= 2 * m + 32 &&
        gate_args.workspace.scratch != nullptr &&
        gate_args.workspace.scratch_bytes >= need_scratch &&
        gate_args.workspace.counters != nullptr &&
        gate_args.workspace.counter_bytes >= dense_counter_bytes();

    if (!can_fuse) {
        mix(mix_args, paths, stream);
        gates(gate_args, facts, paths, stream);
        router(router_args, facts, paths, stream);
        return;
    }

    const MixKernelArgs ma = validate_mix_args(mix_args);
    const gate::Args ga = gate::make_args(gate_args);
    auto* ws_norm = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(gate_args.workspace.scratch) + gates_down_bytes(m));
    RouterL2Args rt = make_router_l2_args(router_args);
    rt.ws_logits = ga.ws_down;
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int ns = mix_args.nblocks + 1;
    uint32_t* counters = gate_args.workspace.counters;
    dispatch_fast_m(m, [&](auto mc) {
        l2::dispatch_evict(use_l2, [&](auto ev_c) {
            gate::dispatch_fmt(gate_args.weight_format, [&](auto fmt_c) {
                launch_mix_gate_router_m<decltype(mc)::value, decltype(ev_c)::value,
                                         decltype(fmt_c)::value>(ns, ma, ga, rt, ws_norm, counters,
                                                                 use_pdl, stream);
            });
        });
    });
}

}  // namespace seppia::kernels::dense
