#include "kernels/common/mma.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/reduce.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {

namespace detail {
void launch_router_fast_l2(const Router& args, int sms, bool use_pdl, bool use_l2, Stream stream);
}

namespace {

using namespace detail;

constexpr int k_experts = 128;

enum class RouterSync : uint8_t {
    coop_grid,
    cluster_reduce,
};

template <int Cl, int M, RouterSync Mode, l2::Evict Evict>
__global__ void __launch_bounds__(32 * k_experts / Cl, (Cl == 16) ? 2 : 1)
router_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
              const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
              float* __restrict__ ws_logits, uint32_t zero_opaque) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_nt = 32 * k_rpc;
    constexpr int k_epc = 8;
    constexpr int k_ch = k_h / (k_epc * 32);

    __shared__ __align__(16) __nv_bfloat16 xs[M][k_h];
    __shared__ __align__(16) float logits[k_experts];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar;
#endif
    __shared__ __align__(16) float part[M][k_rpc];

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = rank * k_rpc + warp;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t logits_u = smem_addr(logits);
    const uint32_t mb = smem_addr(&mbar);
    if constexpr (Mode == RouterSync::cluster_reduce) {
        if (t == 0) {
            dsmem_mb_init(mb);
            dsmem_fence_mb_init();
            if (rank < M) dsmem_mb_expect(mb, 4u * k_experts);
        }
        cluster_arrive_relaxed();
    }
#endif

    const uint64_t wpol = l2::policy<Evict>();
    const auto* wr = reinterpret_cast<const uint8_t*>(w + static_cast<std::size_t>(row) * k_h);
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream_256b<Evict>(wr + (static_cast<std::size_t>(i) * 32 + lane) * 16, wpol);
    }

    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    for (int k = t; k < M * k_h / 8; k += k_nt) {
        cp_async16(&xs[0][0] + k * 8, x + static_cast<std::size_t>(k) * 8);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        const int col = (i * 32 + lane) * k_epc;
        float wf[k_epc], xf[k_epc];
        unpack_bf16x8(wv[i], wf);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
            float a = acc[m];
#pragma unroll
            for (int j = 0; j < k_epc; ++j) a = fmaf(wf[j], xf[j], a);
            acc[m] = a;
        }
    }
    const float logit = reduce_scatter<32, M>(acc);
    if (lane < M) part[lane][warp] = logit;
    __syncthreads();

    if constexpr (Mode == RouterSync::cluster_reduce) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * (k_rpc / 4)) {
            const int tok = t % M;
            const int grp = t / M;
            dsmem_st_async4(dsmem_remote(logits_u + 4u * (rank * k_rpc + grp * 4), tok),
                            *reinterpret_cast<const float4*>(&part[tok][grp * 4]),
                            dsmem_remote(mb, tok));
        }
        if (rank >= M) return;
        dsmem_mb_wait(mb);
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
#endif
    } else {
        if (t < M * k_rpc) {
            const int tok = t % M;
            const int r = t / M;
            ws_logits[tok * k_experts + rank * k_rpc + r] = part[tok][r];
        }
        cg::this_grid().sync();
        if (rank >= M) return;
        for (int e = t; e < k_experts; e += k_nt) logits[e] = __ldcg(ws_logits + rank * k_experts + e);
        __syncthreads();
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
    }
}

template <int Cl, int M, RouterSync Mode>
void launch_router_sync_m(const Router& args, bool use_pdl, bool use_l2, Stream stream) {
    auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    auto* ws_logits = static_cast<float*>(args.workspace.scratch);
    const int cluster_dim = (Mode == RouterSync::cluster_reduce) ? Cl : 1;
    const bool coop = (Mode == RouterSync::coop_grid);

    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_dense(router_kernel<Cl, M, Mode, decltype(ev_c)::value>,
                     dim3(static_cast<unsigned>(Cl)), 32 * k_experts / Cl, 0, cluster_dim, coop,
                     use_pdl, stream, x, w, args.bias, args.idx, args.wts, ws_logits, 0u);
    });
}

template <int Cl, RouterSync Mode>
void launch_router_sync(const Router& args, bool use_pdl, bool use_l2, Stream stream) {
    dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
        launch_router_sync_m<Cl, decltype(mc)::value, Mode>(args, use_pdl, use_l2, stream);
    });
}

int pick_cluster_size_16_or_8() {
    static const int cl = [] {
        auto k = router_kernel<16, 8, RouterSync::cluster_reduce, l2::Evict::none>;
        if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
            (void)cudaGetLastError();
            return 8;
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(16);
        cfg.blockDim = dim3(32 * k_experts / 16);
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 16;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            n = 0;
        }
        return n > 0 ? 16 : 8;
    }();
    return cl;
}

}  // namespace

__device__ __forceinline__ float f32_from_order_key(uint32_t ord) {
    if (ord <= 1u) return __uint_as_float(0x7FC00000u);
    const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __uint_as_float(u);
}

__device__ __forceinline__ void warp_softmax_top8_256_cg(const float* __restrict__ lrow,
                                                         int32_t* __restrict__ irow,
                                                         float* __restrict__ wrow) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const auto* v4 = reinterpret_cast<const float4*>(lrow + lane * 8);
    const float4 a = __ldcg(v4);
    const float4 b = __ldcg(v4 + 1);
    const float vals[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t ord[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ord[i] = isnan(vals[i]) ? 1u : float_order_key(vals[i]);
    }

    auto find_local_max = [&]() -> uint32_t {
        uint32_t mx = ord[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (ord[i] > mx) mx = ord[i];
        }
        return mx;
    };

    uint32_t my_ord = find_local_max();
    float sel_v = 0.0f;
    int32_t sel_i = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t best_ord = warp_reduce_max_u32(my_ord);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, my_ord == best_ord);
        const int win_lane = __ffs(mask) - 1;
        int win_slot = 0;
        if (lane == win_lane) {
            if (ord[0] == best_ord) { win_slot = 0; ord[0] = 0u; }
            else if (ord[1] == best_ord) { win_slot = 1; ord[1] = 0u; }
            else if (ord[2] == best_ord) { win_slot = 2; ord[2] = 0u; }
            else if (ord[3] == best_ord) { win_slot = 3; ord[3] = 0u; }
            else if (ord[4] == best_ord) { win_slot = 4; ord[4] = 0u; }
            else if (ord[5] == best_ord) { win_slot = 5; ord[5] = 0u; }
            else if (ord[6] == best_ord) { win_slot = 6; ord[6] = 0u; }
            else { win_slot = 7; ord[7] = 0u; }
            my_ord = find_local_max();
        }
        win_slot = __shfl_sync(0xFFFFFFFFu, win_slot, win_lane);
        if (lane == r) {
            sel_v = f32_from_order_key(best_ord);
            sel_i = win_lane * 8 + win_slot;
        }
    }

    const float max_v = __shfl_sync(0xFFFFFFFFu, sel_v, 0);
    if (lane < 8) {
        const float raw_p = isfinite(max_v) ? expf(sel_v - max_v) : 0.0f;
        const float p = isfinite(raw_p) ? raw_p : 0.0f;
        float sum = p;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFu, sum, off);
        const float inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        irow[lane] = sel_i;
        wrow[lane] = p * inv;
    }
}

__global__ void __launch_bounds__(32, 8)
router_softmax_top8_256_kernel(const float* __restrict__ ws_logits, int32_t* __restrict__ idx,
                               float* __restrict__ wts, uint32_t zero_opaque) {
    const int tok = static_cast<int>(blockIdx.x);
    pdl_wait_fenced(zero_opaque);
    warp_softmax_top8_256_cg(ws_logits + static_cast<std::size_t>(tok) * 256,
                             idx + static_cast<std::size_t>(tok) * 8,
                             wts + static_cast<std::size_t>(tok) * 8);
    pdl_launch_dependents();
}

template <int MBlocks, int RowsPerCta, bool FusedTopk, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
router_softmax_256_mma_fused_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ w,
                                    const __nv_bfloat16* __restrict__ extra_w,
                                    __nv_bfloat16* __restrict__ extra_out,
                                    float* __restrict__ ws_logits, uint32_t* __restrict__ cnt_rt,
                                    int32_t* __restrict__ idx, float* __restrict__ wts,
                                    int active_m, uint32_t zero_opaque) {
    static_assert(MBlocks == 1 || MBlocks == 2);
    static_assert(RowsPerCta == 2 || RowsPerCta == 4);
    static_assert(!FusedTopk || MBlocks == 1);
    constexpr int k_hidden_u4 = 256;
    constexpr int k_grid = 256 / RowsPerCta;
    constexpr int k_warps = 8;
    constexpr int k_steps = k_hidden_u4 / (k_warps * 4);
    constexpr int k_sm_stride = FusedTopk ? 9 : 33;
    // Odd stride eliminates SMEM bank conflicts across warp reduction reads.
    __shared__ float sm[k_warps][RowsPerCta + 1][k_sm_stride];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 = reinterpret_cast<const uint4*>(x);
    const auto* wu4 = reinterpret_cast<const uint4*>(w);
    const int e0 = rank * RowsPerCta;
    const bool has_extra = (rank == 0) && (extra_w != nullptr);
    const bool is_extra_lane = has_extra && (g == RowsPerCta);
    const bool load_w_lane = (g < RowsPerCta) || is_extra_lane;
    const uint4* w_base =
        (is_extra_lane ? reinterpret_cast<const uint4*>(extra_w)
                       : (wu4 + static_cast<std::size_t>(e0 + (g < RowsPerCta ? g : 0)) *
                                    k_hidden_u4)) +
        warp * 4 + t;

    float acc[MBlocks][4];
#pragma unroll
    for (int mb = 0; mb < MBlocks; ++mb) {
        acc[mb][0] = 0.0f;
        acc[mb][1] = 0.0f;
        acc[mb][2] = 0.0f;
        acc[mb][3] = 0.0f;
    }

    uint4 wv = load_w_lane ? l2::ld_stream_256b<Evict>(w_base, wpol) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait_fenced(zero_opaque);

#pragma unroll
    for (int s = 0; s < k_steps; ++s) {
        const std::size_t col_u4 = static_cast<std::size_t>(s * 32 + warp * 4 + t);
        uint4 wv_next = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1 < k_steps && load_w_lane) {
            wv_next = l2::ld_stream_256b<Evict>(w_base + static_cast<std::size_t>(s + 1) * 32u,
                                                wpol);
        }
#pragma unroll
        for (int mb = 0; mb < MBlocks; ++mb) {
            const int ma = mb * 16 + g;
            const uint4 xa = (ma < active_m)
                                 ? pdl_ldg_dep_u4(xu4 + static_cast<std::size_t>(ma) * k_hidden_u4 +
                                                  col_u4)
                                 : make_uint4(0u, 0u, 0u, 0u);
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (!FusedTopk) {
                const int mb_row = ma + 8;
                if (mb_row < active_m) {
                    xb = pdl_ldg_dep_u4(xu4 + static_cast<std::size_t>(mb_row) * k_hidden_u4 +
                                        col_u4);
                }
            }
            const uint32_t af0[4] = {xa.x, xb.x, xa.y, xb.y};
            const uint32_t af1[4] = {xa.z, xb.z, xa.w, xb.w};
            mma_m16n8k16_bf16(acc[mb], af0, wv.x, wv.y);
            mma_m16n8k16_bf16(acc[mb], af1, wv.z, wv.w);
        }
        wv = wv_next;
    }

    constexpr int k_valid_t = RowsPerCta / 2;
    if (t < k_valid_t) {
#pragma unroll
        for (int mb = 0; mb < MBlocks; ++mb) {
            sm[warp][2 * t][mb * 16 + g] = acc[mb][0];
            sm[warp][2 * t + 1][mb * 16 + g] = acc[mb][1];
            if constexpr (!FusedTopk) {
                sm[warp][2 * t][mb * 16 + g + 8] = acc[mb][2];
                sm[warp][2 * t + 1][mb * 16 + g + 8] = acc[mb][3];
            }
        }
    } else if (has_extra && t == k_valid_t) {
#pragma unroll
        for (int mb = 0; mb < MBlocks; ++mb) {
            sm[warp][RowsPerCta][mb * 16 + g] = acc[mb][0];
            if constexpr (!FusedTopk) {
                sm[warp][RowsPerCta][mb * 16 + g + 8] = acc[mb][2];
            }
        }
    }
    __syncthreads();

    if (tid < active_m * RowsPerCta) {
        const int tok = tid / RowsPerCta;
        const int r = tid - tok * RowsPerCta;
        float sum = 0.0f;
#pragma unroll
        for (int widx = 0; widx < k_warps; ++widx) sum += sm[widx][r][tok];
        if constexpr (FusedTopk) {
            __stcg(ws_logits + static_cast<std::size_t>(tok) * 256 + e0 + r, sum);
        } else {
            ws_logits[static_cast<std::size_t>(tok) * 256 + e0 + r] = sum;
        }
    }
    if (has_extra && tid < active_m) {
        float ex_sum = 0.0f;
#pragma unroll
        for (int widx = 0; widx < k_warps; ++widx) ex_sum += sm[widx][RowsPerCta][tid];
        extra_out[tid] = __float2bfloat16_rn(ex_sum);
    }
    if constexpr (!FusedTopk) {
        (void)cnt_rt;
        (void)idx;
        (void)wts;
        (void)s_last;
        pdl_launch_dependents();
        return;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders prior ws_logits stores before last-CTA reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt_rt)
                     : "memory");
        s_last = ((ticket & (k_grid - 1u)) == (k_grid - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        pdl_launch_dependents();
        return;
    }

    pdl_launch_dependents();
    if (warp < active_m) {
        warp_softmax_top8_256_cg(ws_logits + static_cast<std::size_t>(warp) * 256,
                                 idx + static_cast<std::size_t>(warp) * 8,
                                 wts + static_cast<std::size_t>(warp) * 8);
    }
}

template <l2::Evict Evict>
__global__ void __launch_bounds__(128)
router_generic_logits_vec_wide_kernel(const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ w, int hidden_u4,
                                      int experts, int active_m, float* __restrict__ logits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x);
    const int m_off = static_cast<int>(blockIdx.y) * 8;
    if (m_off >= active_m) return;
    const int loc_m = min(8, active_m - m_off);
    const uint64_t wpol = l2::policy<Evict>();

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    if (e < experts) {
        const auto* xu4 = reinterpret_cast<const uint4*>(x);
        const auto* wu4 =
            reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(e) * hidden_u4;
        for (int idx = tid; idx < hidden_u4; idx += 128) {
            const uint4 wv = l2::ld_stream_256b<Evict>(wu4 + idx, wpol);
            float wf[8];
            unpack_bf16x8(wv, wf);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < loc_m) {
                    const uint4 xv =
                        __ldg(xu4 + static_cast<std::size_t>(m_off + i) * hidden_u4 + idx);
                    float xf[8];
                    unpack_bf16x8(xv, xf);
                    float a = acc[i];
#pragma unroll
                    for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                    acc[i] = a;
                }
            }
        }
    }

    __shared__ float sm[4][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float part = warp_reduce_sum(acc[i]);
        if (lane == 0) sm[warp][i] = part;
    }
    __syncthreads();

    if (tid < loc_m && e < experts) {
        logits[static_cast<std::size_t>(m_off + tid) * experts + e] =
            (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
    }
}

__global__ void __launch_bounds__(256)
router_extra_row_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w, int hidden,
                             __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(tok) * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(w[i]), acc);
    }
    const float wsum = warp_reduce_sum(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sm[i];
        out[tok] = __float2bfloat16_rn(tot);
    }
}

template <int MBlocks, l2::Evict Evict>
void launch_router_softmax_256_mma(const __nv_bfloat16* xp, const __nv_bfloat16* wp,
                                   const __nv_bfloat16* ex_w, __nv_bfloat16* ex_o, float* ws_logits,
                                   uint32_t* cnt_rt, std::size_t cnt_bytes, int32_t* idx,
                                   float* wts, int active_m, int sms, bool use_pdl, Stream stream) {
    if constexpr (MBlocks == 1) {
        if (active_m <= k_max_decode_m) {
            if (sms > 128 && cnt_bytes >= 2u * sizeof(uint32_t)) {
                launch_dense(router_softmax_256_mma_fused_kernel<1, 2, true, Evict>, dim3(128u),
                             256, 0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o, ws_logits,
                             cnt_rt + 1, idx, wts, active_m, 0u);
            } else {
                launch_dense(router_softmax_256_mma_fused_kernel<1, 4, true, Evict>, dim3(64u), 256,
                             0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o, ws_logits, cnt_rt,
                             idx, wts, active_m, 0u);
            }
            return;
        }
    }
    if (sms > 128) {
        launch_dense(router_softmax_256_mma_fused_kernel<MBlocks, 2, false, Evict>, dim3(128u), 256,
                     0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o, ws_logits, nullptr, nullptr,
                     nullptr, active_m, 0u);
    } else {
        launch_dense(router_softmax_256_mma_fused_kernel<MBlocks, 4, false, Evict>, dim3(64u), 256,
                     0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o, ws_logits, nullptr, nullptr,
                     nullptr, active_m, 0u);
    }
    launch_dense(router_softmax_top8_256_kernel, dim3(static_cast<unsigned>(active_m)), 32, 0, 1,
                 false, use_pdl, stream, ws_logits, idx, wts, 0u);
}

template <bool k_m1, RouterScore Score, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
router_fused_atomic_topk_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                const float* __restrict__ bias,
                                const float* __restrict__ bias_alt,
                                const uint8_t* __restrict__ alt_bias_mask, int hidden_u4,
                                int experts, int top_k, int active_m, float routed_scaling_factor,
                                float* __restrict__ ws_logits, uint32_t* __restrict__ cnt_rt,
                                int32_t* __restrict__ idx, float* __restrict__ wts,
                                bool cache_x, uint32_t zero_opaque) {
    extern __shared__ __align__(16) uint4 xs[];
    __shared__ uint32_t s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e = static_cast<int>(blockIdx.x) * 8 + warp;
    const int grid_x = static_cast<int>(gridDim.x);
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 = reinterpret_cast<const uint4*>(x);

    pdl_wait_fenced(zero_opaque);

    if (cache_x) {
        const int total_u4 = (k_m1 ? 1 : active_m) * hidden_u4;
        for (int i = tid; i < total_u4; i += 256) {
            xs[i] = pdl_load_gpu_relaxed_u4(xu4 + i);
        }
        __syncthreads();
    }

    if (e < experts) {
        const auto* wu4 =
            reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(e) * hidden_u4;
        if constexpr (k_m1) {
            float acc = 0.0f;
            for (int c = lane; c < hidden_u4; c += 32) {
                const uint4 wv = l2::ld_stream_256b<Evict>(wu4 + c, wpol);
                const uint4 xv = cache_x ? xs[c] : pdl_load_gpu_relaxed_u4(xu4 + c);
                float wf[8], xf[8];
                unpack_bf16x8(wv, wf);
                unpack_bf16x8(xv, xf);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(wf[j], xf[j], acc);
            }
            const float sum = warp_reduce_sum(acc);
            if (lane == 0) __stcg(ws_logits + e, sum);
        } else {
            float acc[8];
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) acc[mi] = 0.0f;
            for (int c = lane; c < hidden_u4; c += 32) {
                const uint4 wv = l2::ld_stream_256b<Evict>(wu4 + c, wpol);
                float wf[8];
                unpack_bf16x8(wv, wf);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < active_m) {
                        const std::size_t xoff = static_cast<std::size_t>(mi) * hidden_u4 + c;
                        const uint4 xv = cache_x ? xs[xoff] : pdl_load_gpu_relaxed_u4(xu4 + xoff);
                        float xf[8];
                        unpack_bf16x8(xv, xf);
                        float a = acc[mi];
#pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                        acc[mi] = a;
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi < active_m) {
                    const float sum = warp_reduce_sum(acc[mi]);
                    if (lane == 0) {
                        __stcg(ws_logits + static_cast<std::size_t>(mi) * experts + e, sum);
                    }
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders prior ws_logits stores before last-CTA top-K reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt_rt)
                     : "memory");
        s_last = (ticket == static_cast<uint32_t>(grid_x - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) {
        pdl_launch_dependents();
        return;
    }

    const int n_tok = k_m1 ? 1 : active_m;
    for (int mi = 0; mi < n_tok; ++mi) {
        const float* active_bias =
            (alt_bias_mask != nullptr && alt_bias_mask[mi] != 0u) ? bias_alt : bias;
        common::block_topk_256<Score, false, true>(
            ws_logits + static_cast<std::size_t>(mi) * experts,
            Score == RouterScore::softmax ? nullptr : active_bias, experts, top_k,
            idx + static_cast<std::size_t>(mi) * top_k, wts + static_cast<std::size_t>(mi) * top_k,
            nullptr, routed_scaling_factor);
        __syncthreads();
    }
    if (tid == 0) {
        __stcg(cnt_rt, 0u);
        __threadfence();
    }
    __syncthreads();
    pdl_launch_dependents();
}

template <class Fn>
void dispatch_router_score(RouterScore score, Fn&& fn) {
    switch (score) {
        case RouterScore::softmax:
            fn(std::integral_constant<RouterScore, RouterScore::softmax>{});
            break;
        case RouterScore::sigmoid:
            fn(std::integral_constant<RouterScore, RouterScore::sigmoid>{});
            break;
        case RouterScore::softplus_sqrt:
            fn(std::integral_constant<RouterScore, RouterScore::softplus_sqrt>{});
            break;
        case RouterScore::normalized_sigmoid_score_bias:
            fn(std::integral_constant<RouterScore, RouterScore::normalized_sigmoid_score_bias>{});
            break;
        case RouterScore::normalized_sigmoid_logit_bias:
            fn(std::integral_constant<RouterScore, RouterScore::normalized_sigmoid_logit_bias>{});
            break;
    }
}

template <RouterScore Score>
void launch_router_fused_atomic_score(const Router& args, float* ws_logits, bool use_pdl,
                                      bool use_l2, Stream stream) {
    const int hidden_u4 = args.hidden >> 3;
    const std::size_t x_bytes =
        static_cast<std::size_t>(args.m) * static_cast<std::size_t>(args.hidden) * sizeof(uint16_t);
    const bool cache_x = (x_bytes <= std::size_t{32768});
    const std::size_t smem = cache_x ? x_bytes : 0;
    const dim3 grid(static_cast<unsigned>((args.experts + 7) / 8));
    auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
    const float* b0 = (Score == RouterScore::softmax) ? nullptr : args.bias;
    const float* b1 = (Score == RouterScore::softmax) ? nullptr : args.bias_alt;
    const uint8_t* bm = (Score == RouterScore::softmax) ? nullptr : args.alt_bias_mask;

    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
        if (args.m == 1) {
            launch_dense(router_fused_atomic_topk_kernel<true, Score, k_ev>, grid, 256, smem, 1,
                         false, use_pdl, stream, xp, wp, b0, b1, bm, hidden_u4, args.experts,
                         args.top_k, 1, args.routed_scaling_factor, ws_logits,
                         args.workspace.counters, args.idx, args.wts, cache_x, 0u);
        } else {
            launch_dense(router_fused_atomic_topk_kernel<false, Score, k_ev>, grid, 256, smem, 1,
                         false, use_pdl, stream, xp, wp, b0, b1, bm, hidden_u4, args.experts,
                         args.top_k, args.m, args.routed_scaling_factor, ws_logits,
                         args.workspace.counters, args.idx, args.wts, cache_x, 0u);
        }
    });
}

__global__ void __launch_bounds__(256)
router_generic_logits_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w, int hidden, int experts,
                             float* __restrict__ logits) {
    const int tok = static_cast<int>(blockIdx.y);
    const int e = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (e >= experts) return;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(tok) * hidden;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(e) * hidden;
    float acc = 0.0f;
    for (int i = lane; i < hidden; i += 32) {
        acc += __bfloat162float(xr[i]) * __bfloat162float(wr[i]);
    }
    acc = group_reduce_sum<32>(acc);
    if (lane == 0) logits[static_cast<std::size_t>(tok) * experts + e] = acc;
}

template <RouterScore Score>
__global__ void __launch_bounds__(256)
router_generic_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                           const float* __restrict__ bias_alt,
                           const uint8_t* __restrict__ alt_bias_mask, int experts, int top_k,
                           float routed_scaling_factor, int32_t* __restrict__ idx,
                           float* __restrict__ wts) {
    const int tok = static_cast<int>(blockIdx.x);
    const float* active_bias =
        (alt_bias_mask != nullptr && alt_bias_mask[tok] != 0u) ? bias_alt : bias;
    common::block_topk_256<Score, false>(
        logits + static_cast<std::size_t>(tok) * experts, active_bias, experts, top_k,
        idx + static_cast<std::size_t>(tok) * top_k, wts + static_cast<std::size_t>(tok) * top_k,
        nullptr, routed_scaling_factor);
}

void router_strip_8(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths,
                    Stream stream) {
    for (int off = 0; off < args.m; off += k_max_decode_m) {
        Router sub = args;
        sub.m = std::min(k_max_decode_m, args.m - off);
        sub.x_bf16 = static_cast<const uint16_t*>(args.x_bf16) +
                     static_cast<std::size_t>(off) * static_cast<std::size_t>(args.hidden);
        sub.idx = args.idx + static_cast<std::size_t>(off) * static_cast<std::size_t>(args.top_k);
        sub.wts = args.wts + static_cast<std::size_t>(off) * static_cast<std::size_t>(args.top_k);
        if (args.alt_bias_mask != nullptr) sub.alt_bias_mask = args.alt_bias_mask + off;
        if (args.extra_row_out_bf16 != nullptr) {
            sub.extra_row_out_bf16 = static_cast<uint16_t*>(args.extra_row_out_bf16) + off;
        }
        router(sub, facts, paths, stream);
    }
}

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_batch_decode_m,
                 "dense::router: m must be in 1..32");
    SEPPIA_CHECK(args.hidden > 0 && args.experts > 0 &&
                     args.experts <= common::k_max_generic_topk_experts && args.top_k > 0 &&
                     args.top_k <= common::k_max_generic_topk && args.top_k <= args.experts,
                 "dense::router: invalid shape");
    SEPPIA_CHECK(args.x_bf16 && args.w_bf16 && args.idx && args.wts,
                 "dense::router: null argument");
    SEPPIA_CHECK(args.score != RouterScore::softmax ||
                     (args.bias == nullptr && args.bias_alt == nullptr),
                 "dense::router: softmax routing does not support bias");

    SEPPIA_CHECK((args.extra_row_w_bf16 == nullptr) == (args.extra_row_out_bf16 == nullptr),
                 "dense::router: extra_row_w_bf16 and extra_row_out_bf16 must match");

    if (args.score != RouterScore::sigmoid || args.routed_scaling_factor != 1.0f ||
        args.hidden != k_h || args.experts != k_experts || args.top_k != 8 ||
        args.bias == nullptr || args.alt_bias_mask != nullptr) {
        if (args.m > k_max_decode_m &&
            (args.workspace.scratch == nullptr ||
             args.workspace.scratch_bytes < router_logits_bytes(args.m, args.experts))) {
            router_strip_8(args, facts, paths, stream);
            return;
        }
        SEPPIA_CHECK(args.workspace.scratch != nullptr &&
                         args.workspace.scratch_bytes >= router_logits_bytes(args.m, args.experts),
                     "dense::router: workspace.scratch too small");
        auto* ws_logits = static_cast<float*>(args.workspace.scratch);
        const bool vec_ok =
            ((args.hidden & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(args.x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(args.w_bf16) & 15u) == 0u);
        const bool extra_aligned =
            (args.extra_row_w_bf16 == nullptr) ||
            ((reinterpret_cast<std::uintptr_t>(args.extra_row_w_bf16) & 15u) == 0u);
        const bool fused_256_ok =
            args.score == RouterScore::softmax && args.routed_scaling_factor == 1.0f &&
            args.experts == 256 && args.top_k == 8 && args.hidden == 2048 && vec_ok &&
            extra_aligned && ((reinterpret_cast<std::uintptr_t>(ws_logits) & 15u) == 0u) &&
            args.workspace.counters != nullptr &&
            args.workspace.counter_bytes >= sizeof(uint32_t);
        if (fused_256_ok) {
            const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            auto* ex_w = static_cast<const __nv_bfloat16*>(args.extra_row_w_bf16);
            auto* ex_o = static_cast<__nv_bfloat16*>(args.extra_row_out_bf16);
            l2::dispatch_evict(use_l2, [&](auto ev_c) {
                constexpr l2::Evict k_ev = std::decay_t<decltype(ev_c)>::value;
                if (args.m <= 16) {
                    launch_router_softmax_256_mma<1, k_ev>(
                        xp, wp, ex_w, ex_o, ws_logits, args.workspace.counters,
                        args.workspace.counter_bytes, args.idx, args.wts, args.m, facts.sms,
                        use_pdl, stream);
                } else {
                    launch_router_softmax_256_mma<2, k_ev>(
                        xp, wp, ex_w, ex_o, ws_logits, args.workspace.counters,
                        args.workspace.counter_bytes, args.idx, args.wts, args.m, facts.sms,
                        use_pdl, stream);
                }
            });
            return;
        }
        const bool fused_atomic_ok =
            args.m >= 1 && args.m <= 2 && vec_ok && args.experts <= 1024 &&
            args.top_k <= common::k_max_generic_topk && args.extra_row_w_bf16 == nullptr &&
            args.workspace.counters != nullptr && args.workspace.counter_bytes >= sizeof(uint32_t);
        if (fused_atomic_ok) {
            const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            dispatch_router_score(args.score, [&](auto sc_c) {
                launch_router_fused_atomic_score<std::decay_t<decltype(sc_c)>::value>(
                    args, ws_logits, use_pdl, use_l2, stream);
            });
            return;
        }
        if (vec_ok) {
            const int hidden_u4 = args.hidden >> 3;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            const dim3 grid(static_cast<unsigned>(args.experts),
                            static_cast<unsigned>((args.m + 7) / 8));
            l2::dispatch_evict(use_l2, [&](auto ev_c) {
                router_generic_logits_vec_wide_kernel<decltype(ev_c)::value>
                    <<<grid, 128, 0, stream>>>(xp, wp, hidden_u4, args.experts, args.m, ws_logits);
            });
        } else {
            const dim3 grid(static_cast<unsigned>((args.experts + 7) / 8),
                            static_cast<unsigned>(args.m));
            router_generic_logits_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(args.x_bf16),
                static_cast<const __nv_bfloat16*>(args.w_bf16), args.hidden, args.experts,
                ws_logits);
        }
        CUDA_CHECK(cudaGetLastError());
        dispatch_router_score(args.score, [&](auto sc_c) {
            constexpr RouterScore k_sc = std::decay_t<decltype(sc_c)>::value;
            router_generic_topk_kernel<k_sc><<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                ws_logits, k_sc == RouterScore::softmax ? nullptr : args.bias,
                k_sc == RouterScore::softmax ? nullptr : args.bias_alt,
                k_sc == RouterScore::softmax ? nullptr : args.alt_bias_mask, args.experts,
                args.top_k, args.routed_scaling_factor, args.idx, args.wts);
        });
        CUDA_CHECK(cudaGetLastError());
        if (args.extra_row_w_bf16 != nullptr) {
            if (args.m > k_max_decode_m) {
                router_extra_row_bf16_kernel<<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(args.x_bf16),
                    static_cast<const __nv_bfloat16*>(args.extra_row_w_bf16), args.hidden,
                    static_cast<__nv_bfloat16*>(args.extra_row_out_bf16));
                CUDA_CHECK(cudaGetLastError());
            } else {
                weights::Dense ex{args.extra_row_w_bf16, nullptr, nullptr, nullptr, 1, args.hidden,
                                  0, weights::DenseFormat::bf16};
                gemv_bf16(args.x_bf16, args.m, args.hidden, ex, args.extra_row_out_bf16, facts,
                          paths, stream);
            }
        }
        return;
    }

    if (args.m > k_max_decode_m) {
        router_strip_8(args, facts, paths, stream);
        return;
    }

    SEPPIA_CHECK(args.extra_row_w_bf16 == nullptr,
                 "dense::router: extra_row_w_bf16 is unsupported on specialized non-softmax path");

    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);

    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr &&
                         args.workspace.scratch_bytes >= router_logits_bytes(args.m),
                     "dense::router: workspace.scratch too small");
    }
    if (mode == gpu::GatesRouterPath::non_coop) {
        SEPPIA_CHECK(args.workspace.counters != nullptr &&
                         args.workspace.counter_bytes >= dense_counter_bytes(),
                     "dense::router: workspace.counters too small");
    }

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    if (mode == gpu::GatesRouterPath::cluster_reduce) {
        if (pick_cluster_size_16_or_8() == 16) {
            launch_router_sync<16, RouterSync::cluster_reduce>(args, use_pdl, use_l2, stream);
        } else {
            launch_router_sync<8, RouterSync::cluster_reduce>(args, use_pdl, use_l2, stream);
        }
    } else if (mode == gpu::GatesRouterPath::coop_grid) {
        launch_router_sync<16, RouterSync::coop_grid>(args, use_pdl, use_l2, stream);
    } else {
        detail::launch_router_fast_l2(args, facts.sms, use_pdl, use_l2, stream);
    }
}

}  // namespace seppia::kernels::dense
