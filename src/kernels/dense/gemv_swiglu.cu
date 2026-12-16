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

template <weights::DenseFormat Fmt, int M, int WarpsPerRow, l2::Evict Evict>
__global__ void __launch_bounds__(256, ((M <= 2 || (M == 3 && Fmt != weights::DenseFormat::q8_0)) ? 4 : (M <= 5 ? 3 : 2)))
gemv_swiglu_dp4a_kernel(weights::Dense w_gate, weights::Dense w_up,
                        const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                        uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
    constexpr int k_rows_per_cta = 4 / WarpsPerRow;
    constexpr int k_wpr2 = 2 * WarpsPerRow;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lr = warp / k_wpr2;
    const int sub = warp - lr * k_wpr2;
    const int is_up = (sub >= WarpsPerRow) ? 1 : 0;
    const int sk = is_up ? (sub - WarpsPerRow) : sub;
    const int row = static_cast<int>(blockIdx.x) * k_rows_per_cta + lr;
    const bool valid = row < w_gate.rows;
    const int cols = w_gate.cols;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

    pdl_fence_and_launch(zero_opaque);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (valid) {
        weights::Dense w = w_gate;
        if (is_up) {
            w.data = w_up.data;
            w.scales = w_up.scales;
        }
        dp4a_row_accum<Fmt, M, WarpsPerRow, Evict>(w, row, sk, nchunks, q8_qs, q8_ds, nblocks,
                                                   wpol, lane, acc);
    }

    __shared__ float sm_red[k_rows_per_cta][2][WarpsPerRow][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[lr][is_up][sk][m] = part;
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < k_rows_per_cta) {
        const int r = static_cast<int>(threadIdx.x);
        const int out_row = static_cast<int>(blockIdx.x) * k_rows_per_cta + r;
        if (out_row < w_gate.rows) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float g = 0.0f;
                float u = 0.0f;
#pragma unroll
                for (int k = 0; k < WarpsPerRow; ++k) {
                    g += sm_red[r][0][k][m];
                    u += sm_red[r][1][k][m];
                }
                const float y = (g / (1.0f + expf(-g))) * u;
                out_bf16[static_cast<std::size_t>(m) * w_gate.rows + out_row] =
                    f32_to_bf16_bits(y);
            }
        }
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, (M <= 4 ? 6 : 4))
gemv_swiglu_mma_q8_split_kernel(weights::Dense w_gate, weights::Dense w_up,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds,
                                float* __restrict__ split_partial,
                                uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                uint32_t zero_opaque) {
    constexpr int k_tile_rows = 16;
    constexpr int k_sk = 4;

    __shared__ MmaQ8TileSmem<M> sm;
    __shared__ bool sm_is_last;

    pdl_wait_fenced(zero_opaque);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int r0 = bx * k_tile_rows;
    if (r0 >= w_gate.rows) return;

    const int nblocks = w_gate.cols >> 5;
    const int nchunks512 = w_gate.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] = (row < w_gate.rows) ? row : 0;
    }

    auto run_half = [&](const weights::Dense& w, int slot) {
        mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, k_sk, nblocks, nchunks512, q8_qs, q8_ds,
                                      wpol, warp, lane, sm, true);

        const int pm = tid >> 4;
        const int pr = tid & 15;
        if (pm < M) {
            const float sum =
                sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
            split_partial[(static_cast<std::size_t>(bx) * (2 * k_sk) +
                           static_cast<std::size_t>(slot * k_sk + sk)) *
                              16 * M +
                          pm * 16 + pr] = sum;
        }
        __syncthreads();
    };

    run_half(w_gate, 0);
    run_half(w_up, 1);

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(k_sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w_gate.rows) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = static_cast<std::size_t>(bx) * (2 * k_sk) * 16 * M +
                                   static_cast<std::size_t>(pm) * 16 + pr;
        const std::size_t u_base = g_base + static_cast<std::size_t>(k_sk) * 16 * M;
#pragma unroll
        for (int k = 0; k < k_sk; ++k) {
            g_sum += split_partial[g_base + static_cast<std::size_t>(k) * 16 * M];
            u_sum += split_partial[u_base + static_cast<std::size_t>(k) * 16 * M];
        }
        const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
        out_bf16[static_cast<std::size_t>(pm) * w_gate.rows + (r0 + pr)] = f32_to_bf16_bits(y);
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

template <int M, int Sk>
__device__ __forceinline__ void swiglu_q8_tile_epilogue(
    int bx, int by, int tid, float local_sum, float* __restrict__ split_partial,
    uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
    int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out, int rows, bool& sm_is_last) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int r0 = bx * 32;
    if (pm < M) {
        split_partial[((static_cast<std::size_t>(bx) * (2 * Sk) + by) * M + pm) * 32 + pr] =
            local_sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atomicAdd(split_done + bx, 1u) == static_cast<uint32_t>(2 * Sk - 1));
    }
    __syncthreads();
    if (!sm_is_last) return;

    if (pm < M) {
        float g_sum = 0.0f;
        float u_sum = 0.0f;
        const std::size_t g_base = (static_cast<std::size_t>(bx) * (2 * Sk) * M + pm) * 32 + pr;
        const std::size_t u_base = g_base + static_cast<std::size_t>(Sk) * M * 32;
#pragma unroll
        for (int k = 0; k < Sk; ++k) {
            g_sum += split_partial[g_base + static_cast<std::size_t>(k) * M * 32];
            u_sum += split_partial[u_base + static_cast<std::size_t>(k) * M * 32];
        }
        const float y = (g_sum / (1.0f + expf(-g_sum))) * u_sum;
        const uint16_t bf_bits = f32_to_bf16_bits(y);
        if (out_bf16 != nullptr) {
            out_bf16[static_cast<std::size_t>(pm) * rows + (r0 + pr)] = bf_bits;
        }
        const std::size_t blk = static_cast<std::size_t>(pm) * static_cast<std::size_t>(rows >> 5) + bx;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
    }
    __syncthreads();
    if (tid == 0) split_done[bx] = 0u;
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_swiglu_q8_mma_split_kernel(const void* g_data, const void* g_scales, const void* u_data,
                                const void* u_scales, int rows, int cols,
                                const int32_t* __restrict__ q8_qs,
                                const float2* __restrict__ q8_ds,
                                float* __restrict__ split_partial,
                                uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out) {
    constexpr int k_sk = 4;
    __shared__ MmaQ8TileSmem<M> sm[2];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int lw = warp & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int is_up = by >> 2;
    const int sk = by & 3;
    const int r0 = bx * 32;
    weights::Dense w{};
    w.data = is_up ? u_data : g_data;
    w.scales = is_up ? u_scales : g_scales;
    w.rows = rows;
    w.cols = cols;
    w.format = weights::DenseFormat::q8_0;
    const int nblocks = cols >> 5;
    const int nchunks512 = cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) phys_rows[k] = r0 + wg * 16 + lw * 4 + k;

    mma_q8_split_reduce<M, Evict>(w, phys_rows, sk, k_sk, nblocks, nchunks512, q8_qs, q8_ds,
                                  wpol, lw, lane, sm[wg], false);

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int hwg = pr >> 4;
    const int hpr = pr & 15;
    const float local_sum = (pm < M)
                                ? (sm[hwg].red[0][pm][hpr] + sm[hwg].red[1][pm][hpr] +
                                   sm[hwg].red[2][pm][hpr] + sm[hwg].red[3][pm][hpr])
                                : 0.0f;
    swiglu_q8_tile_epilogue<M, k_sk>(bx, by, tid, local_sum, split_partial, split_done, out_bf16,
                                     q8_qs_out, q8_ds_out, rows, sm_is_last);
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 3)
gemv_swiglu_q8_dp4a_split_kernel(const void* g_data, const void* g_scales, const void* u_data,
                                 const void* u_scales, int rows, int cols,
                                 const int32_t* __restrict__ q8_qs,
                                 const float2* __restrict__ q8_ds,
                                 float* __restrict__ split_partial,
                                 uint32_t* __restrict__ split_done, uint16_t* __restrict__ out_bf16,
                                 int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out) {
    constexpr int k_sk = 4;
    __shared__ float sm_red[32][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int is_up = by >> 2;
    const int sk = by & 3;
    const int r0 = bx * 32;
    weights::Dense w{};
    w.data = is_up ? u_data : g_data;
    w.scales = is_up ? u_scales : g_scales;
    w.rows = rows;
    w.cols = cols;
    w.format = weights::DenseFormat::q8_0;
    const int nblocks = cols >> 5;
    const int nchunks512 = cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int cb = sk; cb < nchunks512; cb += k_sk) {
            dot512_q8_0_split<M, Evict>(w, r0 + rl, cb, nchunks512, q8_qs, q8_ds, nblocks, wpol,
                                        lane, acc);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float part = warp_reduce_sum(acc[m]);
            if (lane == 0) sm_red[rl][m] = part;
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float local_sum = (pm < M) ? sm_red[pr][pm] : 0.0f;
    swiglu_q8_tile_epilogue<M, k_sk>(bx, by, tid, local_sum, split_partial, split_done, out_bf16,
                                     q8_qs_out, q8_ds_out, rows, sm_is_last);
}

template <int M, l2::Evict Evict>
void launch_swiglu_q8_evict(const weights::Dense& w_gate, const weights::Dense& w_up,
                            const Q8ScratchDev& q8_in, const Q8ScratchDev& q8_out, uint16_t* out_u16,
                            cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(w_gate.rows >> 5), 8u);
    if constexpr (M >= 2) {
        launch_dense(gemv_swiglu_q8_mma_split_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w_gate.data, w_gate.scales, w_up.data, w_up.scales, w_gate.rows,
                     w_gate.cols, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                     out_u16, q8_out.qs, q8_out.ds);
    } else {
        launch_dense(gemv_swiglu_q8_dp4a_split_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w_gate.data, w_gate.scales, w_up.data, w_up.scales, w_gate.rows,
                     w_gate.cols, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                     out_u16, q8_out.qs, q8_out.ds);
    }
}

template <int M>
void launch_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up,
                      const Q8ScratchDev& q8_in, const Q8ScratchDev& q8_out, uint16_t* out_u16,
                      bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_swiglu_q8_evict<M, decltype(ev_c)::value>(w_gate, w_up, q8_in, q8_out, out_u16,
                                                         stream);
    });
}

template <int M, int WarpsPerRow, l2::Evict Evict>
void launch_swiglu_dp4a_wpr(const weights::Dense& w_gate, const weights::Dense& w_up,
                            const Q8ScratchDev& q8, uint16_t* out_u16, bool use_pdl,
                            cudaStream_t stream) {
    constexpr int k_rpc = 4 / WarpsPerRow;
    const dim3 grid(static_cast<unsigned>((w_gate.rows + k_rpc - 1) / k_rpc));
    dispatch_dp4a_format(w_gate.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_swiglu_dp4a_kernel<k_fmt, M, WarpsPerRow, Evict>, grid, 256, 0, 1, false,
                     use_pdl, stream, w_gate, w_up, q8.qs, q8.ds, out_u16, 0u);
    });
}

template <int M, l2::Evict Evict>
void launch_swiglu_dp4a_evict(const weights::Dense& w_gate, const weights::Dense& w_up,
                              const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                              bool use_pdl, cudaStream_t stream) {
    if constexpr (M >= 2) {
        const int n_tiles = (w_gate.rows + 15) / 16;
        if (w_gate.format == weights::DenseFormat::q8_0 && w_gate.scales != nullptr &&
            w_up.scales != nullptr && (nchunks & 1) == 0 && (nchunks >> 1) >= 4 &&
            n_tiles <= k_q8_splitk_max_tiles &&
            (reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) == 0u) {
            const dim3 grid(static_cast<unsigned>(n_tiles), 4u);
            launch_dense(gemv_swiglu_mma_q8_split_kernel<M, Evict>, grid, 128, 0, 1, false, false,
                         stream, w_gate, w_up, q8.qs, q8.ds, q8.split_partial, q8.split_done,
                         out_u16, 0u);
            return;
        }
    }
    if (w_gate.rows <= target && nchunks >= 4) {
        launch_swiglu_dp4a_wpr<M, 4, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else if (w_gate.rows <= 2 * target && nchunks >= 2) {
        launch_swiglu_dp4a_wpr<M, 2, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    } else {
        launch_swiglu_dp4a_wpr<M, 1, Evict>(w_gate, w_up, q8, out_u16, use_pdl, stream);
    }
}

template <int M>
void launch_swiglu_dp4a(const weights::Dense& w_gate, const weights::Dense& w_up,
                        const Q8ScratchDev& q8, uint16_t* out_u16, int target, int nchunks,
                        bool use_pdl, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_swiglu_dp4a_evict<M, decltype(ev_c)::value>(w_gate, w_up, q8, out_u16, target,
                                                           nchunks, use_pdl, stream);
    });
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_swiglu_native_kernel(const uint8_t* __restrict__ wg, const float* __restrict__ sg,
                          const uint8_t* __restrict__ wu, const float* __restrict__ su, int rows,
                          int cols, const __nv_bfloat16* __restrict__ x,
                          uint16_t* __restrict__ out_bf16, uint32_t zero_opaque) {
    constexpr int k_block = 256;
    constexpr int k_warps = k_block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float sm_red[k_warps][2][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const uint8_t* wgr = wg + static_cast<std::size_t>(row) * row_bytes;
    const uint8_t* wur = wu + static_cast<std::size_t>(row) * row_bytes;
    const uint64_t wpol = l2::policy<Evict>();

    float ag[M];
    float au[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        ag[m] = 0.0f;
        au[m] = 0.0f;
    }

    auto accum_u4_pair = [&]() {
        const int total_u4 = cols / k_epc;
        if (total_u4 == k_block) {
            const uint4 wgv =
                l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 16, wpol);
            const uint4 wuv =
                l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(tid) * 16, wpol);
            pdl_wait_fenced(zero_opaque);
            accum_native_u4_m<Fmt, M>(wgv, x, cols, tid * k_epc, ag);
            accum_native_u4_m<Fmt, M>(wuv, x, cols, tid * k_epc, au);
            return;
        }
        uint4 cg = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        uint4 cu = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);
#pragma unroll 1
        for (int off = tid; off < total_u4; off += k_block) {
            const uint4 wgv = cg;
            const uint4 wuv = cu;
            if (off + k_block < total_u4) {
                cg = l2::ld_stream_256b<Evict>(wgr + static_cast<std::size_t>(off + k_block) * 16,
                                               wpol);
                cu = l2::ld_stream_256b<Evict>(wur + static_cast<std::size_t>(off + k_block) * 16,
                                               wpol);
            }
            accum_native_u4_m<Fmt, M>(wgv, x, cols, off * k_epc, ag);
            accum_native_u4_m<Fmt, M>(wuv, x, cols, off * k_epc, au);
        }
    };

    if constexpr (Fmt != weights::DenseFormat::bf16) {
        if (cols == 2048) {
            const uint2 wgv =
                l2::ld_stream_u2_256b<Evict>(wgr + static_cast<std::size_t>(tid) * 8, wpol);
            const uint2 wuv =
                l2::ld_stream_u2_256b<Evict>(wur + static_cast<std::size_t>(tid) * 8, wpol);
            pdl_wait_fenced(zero_opaque);
            accum_native_u2_m<Fmt, M>(wgv, x, cols, tid * 8, ag);
            accum_native_u2_m<Fmt, M>(wuv, x, cols, tid * 8, au);
        } else {
            accum_u4_pair();
        }
    } else {
        accum_u4_pair();
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float pg = warp_reduce_sum(ag[m]);
        const float pu = warp_reduce_sum(au[m]);
        if (lane == 0) {
            sm_red[warp][0][m] = pg;
            sm_red[warp][1][m] = pu;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float sg_tot = 0.0f;
        float su_tot = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < k_warps; ++w_i) {
            sg_tot += sm_red[w_i][0][tid];
            su_tot += sm_red[w_i][1][tid];
        }
        const float sc_g = native_row_scale<Fmt>(sg, static_cast<std::size_t>(row));
        const float sc_u = native_row_scale<Fmt>(su, static_cast<std::size_t>(row));
        const float gv = round_bf16(sg_tot * sc_g);
        const float uv = round_bf16(su_tot * sc_u);
        out_bf16[static_cast<std::size_t>(tid) * rows + row] = f32_to_bf16_bits(silu_f32(gv) * uv);
    }
}

}  // namespace

bool supports_gemv_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up,
                          int m) noexcept {
    if (is_native_format(w_gate.format)) {
        if (!(m >= 1 && m <= k_max_decode_m && native_fused_weight_ok(w_gate, false) &&
              native_fused_weight_ok(w_up, false) && w_gate.format == w_up.format &&
              w_gate.rows == w_up.rows && w_gate.cols == w_up.cols)) {
            return false;
        }
        const int row_tiles = (w_gate.rows + 15) / 16;
        return m <= 2 ||
               (row_tiles <= k_q8_done_max_tiles &&
                static_cast<std::size_t>(row_tiles) * 256u <= k_q8_partial_floats);
    }
    return m >= 1 && m <= k_q8_max_m && dp4a_eligible(w_gate) && dp4a_eligible(w_up) &&
           w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           w_gate.row_map == nullptr && w_up.row_map == nullptr;
}

bool can_gemv_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up,
                        int m) noexcept {
    if (!supports_gemv_swiglu(w_gate, w_up, m)) return false;
    if (w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
        w_up.layout == weights::DenseLayout::s8tc_16x32 &&
        s8tc_supports_format(w_gate.format)) {
        return (w_gate.rows & 31) == 0 && (w_gate.rows >> 5) <= k_q8_max_blocks &&
               (w_gate.rows >> 5) <= k_q8_done_max_tiles && (w_gate.cols & 255) == 0;
    }
    if (w_gate.format != weights::DenseFormat::q8_0) return false;
    if (w_gate.layout != weights::DenseLayout::row_major ||
        w_up.layout != weights::DenseLayout::row_major || w_gate.scales == nullptr ||
        w_up.scales == nullptr) {
        return false;
    }
    if ((w_gate.rows & 31) != 0 || (w_gate.rows >> 5) > k_q8_max_blocks ||
        (w_gate.rows >> 5) > k_q8_done_max_tiles) {
        return false;
    }
    if ((w_gate.cols & 511) != 0 || (w_gate.cols >> 9) < 4) return false;
    if ((reinterpret_cast<std::uintptr_t>(w_gate.data) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(w_up.data) & 15u) != 0u) {
        return false;
    }
    return static_cast<std::size_t>(w_gate.rows >> 5) * 8 * k_q8_max_m * 32 * sizeof(float) <=
           k_q8_partial_floats * sizeof(float);
}

bool gemv_swiglu_bf16_prepared(const void* x_bf16, int m, int cols, const weights::Dense& w_gate,
                               const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                               const gpu::Paths& paths, Stream stream, int q8_in_slot,
                               int q8_out_slot) {
    SEPPIA_CHECK(supports_gemv_swiglu(w_gate, w_up, m) && w_gate.cols == cols,
                 "dense::gemv_swiglu_bf16_prepared: unsupported weights");
    validate_weight(w_gate, cols, false);
    validate_weight(w_up, cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(out_bf16);
    if (is_native_format(w_gate.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && out_u16 != nullptr && q8_out_slot < 0,
                     "dense::gemv_swiglu_bf16_prepared: native format requires x_bf16 and out_bf16");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w_gate.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                launch_dense(gemv_swiglu_native_kernel<decltype(fc)::value, decltype(mc)::value,
                                                       decltype(ec)::value>,
                             dim3(static_cast<unsigned>(w_gate.rows)), 256, 0, 1, false, use_pdl,
                             stream, static_cast<const uint8_t*>(w_gate.data),
                             static_cast<const float*>(w_gate.scales),
                             static_cast<const uint8_t*>(w_up.data),
                             static_cast<const float*>(w_up.scales), w_gate.rows, w_gate.cols, xp,
                             out_u16, 0u);
            });
            return false;
        }
        detail::launch_native_mma_swiglu(w_gate, w_up, x_bf16, m, out_u16, facts.sms, use_pdl,
                                         use_l2, stream);
        return false;
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, q8_in_slot);
    if (w_gate.layout == weights::DenseLayout::s8tc_16x32 &&
        w_up.layout == weights::DenseLayout::s8tc_16x32 &&
        s8tc_supports_format(w_gate.format) && (w_gate.rows & 31) == 0) {
        const bool emit = (q8_out_slot >= 0);
        SEPPIA_CHECK(!emit || q8_out_slot != q8_in_slot,
                     "dense::gemv_swiglu_bf16_prepared: aliasing q8 slots");
        const Q8ScratchDev q8_out = emit ? slot_of(base_q8, q8_out_slot) : Q8ScratchDev{};
        detail::s8tc_swiglu_q8(w_gate, w_up, m, q8_in.qs, q8_in.ds, q8_in.split_partial,
                               q8_in.split_done, out_u16, q8_out.qs, q8_out.ds, emit, facts.sms,
                               use_pdl, use_l2, stream);
        return emit;
    }
    if (q8_out_slot >= 0 && can_gemv_swiglu_q8(w_gate, w_up, m)) {
        SEPPIA_CHECK(q8_out_slot != q8_in_slot, "dense::gemv_swiglu_bf16_prepared: aliasing q8 slots");
        const Q8ScratchDev q8_out = slot_of(base_q8, q8_out_slot);
        dispatch_m(m, "dense::gemv_swiglu_bf16_prepared: m must be in 1..8", [&](auto mc) {
            launch_swiglu_q8<std::decay_t<decltype(mc)>::value>(w_gate, w_up, q8_in, q8_out,
                                                              out_u16, use_l2, stream);
        });
        return true;
    }
    SEPPIA_CHECK(out_bf16 != nullptr, "dense::gemv_swiglu_bf16_prepared: null output");
    const int nchunks = cols >> 8;
    const int target = (facts.sms > 0 ? facts.sms : 82) * 4;
    dispatch_m(m, "dense::gemv_swiglu_bf16_prepared: m must be in 1..8", [&](auto mc) {
        launch_swiglu_dp4a<std::decay_t<decltype(mc)>::value>(w_gate, w_up, q8_in, out_u16, target,
                                                              nchunks, use_pdl, use_l2, stream);
    });
    return false;
}

}  // namespace seppia::kernels::dense
