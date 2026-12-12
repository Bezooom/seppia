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
#if __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar;
#endif
    __shared__ __align__(16) float part[M][k_rpc];

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = rank * k_rpc + warp;

#if __CUDA_ARCH__ >= 900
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
#if __CUDA_ARCH__ >= 900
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

__device__ __forceinline__ uint32_t f32_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void warp_softmax_top8_256_cg(const float* __restrict__ lrow,
                                                         int32_t* __restrict__ irow,
                                                         float* __restrict__ wrow) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float v[8];
    uint64_t key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        const float val = __ldcg(lrow + e);
        v[i] = val;
        const uint32_t ord = isnan(val) ? 0u : f32_order_key(val);
        key[i] = (static_cast<uint64_t>(ord) << 8) | static_cast<uint64_t>(255 - e);
    }

    float sel_v = 0.0f;
    int32_t sel_i = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint64_t b0 = key[0] > key[1] ? key[0] : key[1];
        const uint64_t b1 = key[2] > key[3] ? key[2] : key[3];
        const uint64_t b2 = key[4] > key[5] ? key[4] : key[5];
        const uint64_t b3 = key[6] > key[7] ? key[6] : key[7];
        const uint64_t b01 = b0 > b1 ? b0 : b1;
        const uint64_t b23 = b2 > b3 ? b2 : b3;
        uint64_t best = b01 > b23 ? b01 : b23;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (other > best) best = other;
        }
        const int win_e = 255 - static_cast<int>(best & 255u);
        const int win_lane = win_e & 31;
        const int win_slot = win_e >> 5;
        float my_v = v[0];
        if (win_slot == 1) my_v = v[1];
        else if (win_slot == 2) my_v = v[2];
        else if (win_slot == 3) my_v = v[3];
        else if (win_slot == 4) my_v = v[4];
        else if (win_slot == 5) my_v = v[5];
        else if (win_slot == 6) my_v = v[6];
        else if (win_slot == 7) my_v = v[7];
        if (lane == win_lane) {
            if (win_slot == 0) key[0] = 0ULL;
            else if (win_slot == 1) key[1] = 0ULL;
            else if (win_slot == 2) key[2] = 0ULL;
            else if (win_slot == 3) key[3] = 0ULL;
            else if (win_slot == 4) key[4] = 0ULL;
            else if (win_slot == 5) key[5] = 0ULL;
            else if (win_slot == 6) key[6] = 0ULL;
            else key[7] = 0ULL;
        }
        const float win_v = __shfl_sync(0xFFFFFFFFu, my_v, win_lane);
        if (lane == r) {
            sel_v = win_v;
            sel_i = win_e;
        }
    }

    const float max_v = __shfl_sync(0xFFFFFFFFu, sel_v, 0);
    if (lane < 8) {
        const float p = expf(sel_v - max_v);
        float sum = p;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFu, sum, off);
        const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
        irow[lane] = sel_i;
        wrow[lane] = p * inv;
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
router_softmax_256_fused_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                const __nv_bfloat16* __restrict__ extra_w,
                                __nv_bfloat16* __restrict__ extra_out,
                                float* __restrict__ ws_logits, uint32_t* __restrict__ cnt_rt,
                                int32_t* __restrict__ idx, float* __restrict__ wts,
                                uint32_t zero_opaque) {
    constexpr int k_hidden_u4 = 256;
    constexpr int k_rows_per_cta = 4;
    constexpr int k_grid = 256 / k_rows_per_cta;
    constexpr int k_total_acc = k_rows_per_cta * M;
    static_assert(k_total_acc <= 32);
    __shared__ float red[8 * 32];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 = reinterpret_cast<const uint4*>(x);
    const auto* wu4 = reinterpret_cast<const uint4*>(w);

    if (rank == k_grid) {
        const uint4 wve =
            l2::ld_stream_256b<Evict>(reinterpret_cast<const uint4*>(extra_w) + tid, wpol);
        pdl_wait_fenced(zero_opaque);
        float wf[8];
        unpack_bf16x8(wve, wf);
        float acc_e[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float xf[8];
            unpack_bf16x8(pdl_ldg_dep_u4(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid), xf);
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
            acc_e[m] = a;
        }
        reduce_to_smem<M>(acc_e, red, warp, lane);
        if (warp == 0 && lane < M) {
            float s = 0.0f;
#pragma unroll
            for (int widx = 0; widx < 8; ++widx) s += red[widx * 32 + lane];
            extra_out[lane] = __float2bfloat16_rn(s);
        }
        return;
    }

    const int e0 = rank * k_rows_per_cta;
    uint4 wv[k_rows_per_cta];
#pragma unroll
    for (int r = 0; r < k_rows_per_cta; ++r) {
        wv[r] = l2::ld_stream_256b<Evict>(wu4 + static_cast<std::size_t>(e0 + r) * k_hidden_u4 + tid,
                                          wpol);
    }
    pdl_wait_fenced(zero_opaque);

    float acc[k_total_acc];
    if constexpr (M == 1) {
        float xf[8];
        unpack_bf16x8(pdl_ldg_dep_u4(xu4 + tid), xf);
#pragma unroll
        for (int r = 0; r < k_rows_per_cta; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
            acc[r] = a;
        }
    } else {
#pragma unroll
        for (int r = 0; r < k_rows_per_cta; ++r) {
            float wf[8];
            unpack_bf16x8(wv[r], wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[8];
                unpack_bf16x8(pdl_ldg_dep_u4(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid), xf);
                float a = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[r * M + m] = a;
            }
        }
    }

    reduce_to_smem<k_total_acc>(acc, red, warp, lane);
    if (warp == 0 && lane < k_total_acc) {
        float s = 0.0f;
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) s += red[widx * 32 + lane];
        const int r = lane / M;
        const int m = lane - r * M;
        __stcg(ws_logits + static_cast<std::size_t>(m) * 256 + e0 + r, s);
    }

    if constexpr (M == 1) {
        if (warp != 0) return;
    }
    uint32_t is_last = 0u;
    if (warp == 0) {
        __syncwarp();
        if (lane == 0) {
            uint32_t ticket;
            // Acquire-release atomic orders prior ws_logits stores before last-CTA reads.
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(ticket)
                         : "l"(cnt_rt)
                         : "memory");
            is_last = ((ticket & (k_grid - 1u)) == (k_grid - 1u)) ? 1u : 0u;
            if constexpr (M > 1) s_last = is_last;
        }
        if constexpr (M == 1) is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    }
    if constexpr (M > 1) {
        __syncthreads();
        is_last = s_last;
    }
    if (is_last == 0u) return;

    pdl_launch_dependents();
    if (warp < M) {
        warp_softmax_top8_256_cg(ws_logits + static_cast<std::size_t>(warp) * 256,
                                 idx + static_cast<std::size_t>(warp) * 8,
                                 wts + static_cast<std::size_t>(warp) * 8);
    }
}

template <int M, l2::Evict Evict>
void launch_router_softmax_256(const __nv_bfloat16* xp, const __nv_bfloat16* wp,
                               const __nv_bfloat16* ex_w, __nv_bfloat16* ex_o, float* ws_logits,
                               uint32_t* cnt_rt, int32_t* idx, float* wts, bool use_pdl,
                               Stream stream) {
    const unsigned grid = static_cast<unsigned>(64 + (ex_w != nullptr ? 1 : 0));
    launch_dense(router_softmax_256_fused_kernel<M, Evict>, dim3(grid), 256, 0, 1, false, use_pdl,
                 stream, xp, wp, ex_w, ex_o, ws_logits, cnt_rt, idx, wts, 0u);
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128)
router_generic_logits_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w, int hidden_u4, int experts,
                                 float* __restrict__ logits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lr = warp >> 1;
    const int sk = warp & 1;
    const int e = static_cast<int>(blockIdx.x) * 2 + lr;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (e < experts) {
        const auto* xu4 = reinterpret_cast<const uint4*>(x);
        const auto* wu4 = reinterpret_cast<const uint4*>(w) +
                          static_cast<std::size_t>(e) * hidden_u4;
        for (int idx = sk * 32 + lane; idx < hidden_u4; idx += 64) {
            const uint4 wv = l2::ld_stream_256b<Evict>(wu4 + idx, wpol);
            float wf[8];
            unpack_bf16x8(wv, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(xu4 + static_cast<std::size_t>(m) * hidden_u4 + idx);
                float xf[8];
                unpack_bf16x8(xv, xf);
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[m] = a;
            }
        }
    }

    __shared__ float sm[2][2][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm[lr][sk][m] = part;
    }
    __syncthreads();

    if (tid < 2) {
        const int out_e = static_cast<int>(blockIdx.x) * 2 + tid;
        if (out_e < experts) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                logits[static_cast<std::size_t>(m) * experts + out_e] =
                    sm[tid][0][m] + sm[tid][1][m];
            }
        }
    }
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

template <bool UseSoftmax>
__global__ void __launch_bounds__(256)
router_generic_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                           int experts, int top_k, int32_t* __restrict__ idx,
                           float* __restrict__ wts) {
    const int tok = static_cast<int>(blockIdx.x);
    if constexpr (UseSoftmax) {
        (void)bias;
        common::block_softmax_topk_256<false>(
            logits + static_cast<std::size_t>(tok) * experts, experts, top_k,
            idx + static_cast<std::size_t>(tok) * top_k,
            wts + static_cast<std::size_t>(tok) * top_k, nullptr);
    } else {
        common::block_sigmoid_topk_256<false>(
            logits + static_cast<std::size_t>(tok) * experts, bias, experts, top_k,
            idx + static_cast<std::size_t>(tok) * top_k,
            wts + static_cast<std::size_t>(tok) * top_k, nullptr);
    }
}

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "dense::router: m must be in 1..8");
    SEPPIA_CHECK(args.hidden > 0 && args.experts > 0 &&
                     args.experts <= common::k_max_generic_topk_experts && args.top_k > 0 &&
                     args.top_k <= common::k_max_generic_topk && args.top_k <= args.experts,
                 "dense::router: invalid shape");
    SEPPIA_CHECK(args.x_bf16 && args.w_bf16 && args.idx && args.wts,
                 "dense::router: null argument");
    SEPPIA_CHECK(!args.use_softmax || args.bias == nullptr,
                 "dense::router: softmax routing does not support bias");

    SEPPIA_CHECK((args.extra_row_w_bf16 == nullptr) == (args.extra_row_out_bf16 == nullptr),
                 "dense::router: extra_row_w_bf16 and extra_row_out_bf16 must match");

    if (args.use_softmax || args.hidden != k_h || args.experts != k_experts || args.top_k != 8 ||
        args.bias == nullptr) {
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
            args.use_softmax && args.experts == 256 && args.top_k == 8 && args.hidden == 2048 &&
            vec_ok && extra_aligned && args.workspace.counters != nullptr &&
            args.workspace.counter_bytes >= sizeof(uint32_t);
        if (fused_256_ok) {
            const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            auto* ex_w = static_cast<const __nv_bfloat16*>(args.extra_row_w_bf16);
            auto* ex_o = static_cast<__nv_bfloat16*>(args.extra_row_out_bf16);
            dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
                l2::dispatch_evict(use_l2, [&](auto ev_c) {
                    constexpr int k_m = decltype(mc)::value;
                    constexpr l2::Evict k_ev = decltype(ev_c)::value;
                    launch_router_softmax_256<k_m, k_ev>(xp, wp, ex_w, ex_o, ws_logits,
                                                         args.workspace.counters, args.idx,
                                                         args.wts, use_pdl, stream);
                });
            });
            return;
        }
        if (vec_ok) {
            const dim3 grid(static_cast<unsigned>((args.experts + 1) / 2));
            const int hidden_u4 = args.hidden >> 3;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
                l2::dispatch_evict(use_l2, [&](auto ev_c) {
                    constexpr int k_m = std::decay_t<decltype(mc)>::value;
                    router_generic_logits_vec_kernel<k_m, decltype(ev_c)::value>
                        <<<grid, 128, 0, stream>>>(xp, wp, hidden_u4, args.experts, ws_logits);
                });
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
        if (args.use_softmax) {
            router_generic_topk_kernel<true><<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                ws_logits, args.bias, args.experts, args.top_k, args.idx, args.wts);
        } else {
            router_generic_topk_kernel<false><<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                ws_logits, args.bias, args.experts, args.top_k, args.idx, args.wts);
        }
        CUDA_CHECK(cudaGetLastError());
        if (args.extra_row_w_bf16 != nullptr) {
            weights::Dense ex{args.extra_row_w_bf16, nullptr, nullptr, nullptr, 1, args.hidden, 0,
                              weights::DenseFormat::bf16};
            gemv_bf16(args.x_bf16, args.m, args.hidden, ex, args.extra_row_out_bf16, facts, paths,
                      stream);
        }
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
