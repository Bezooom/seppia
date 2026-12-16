#include "kernels/dense/gemv_common.cuh"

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

template <int M>
__device__ __forceinline__ void silu_q8_tile_epilogue(
    int bx, int tid, float total, uint16_t* __restrict__ silu_bf16_out,
    float* __restrict__ tail_out, int32_t* __restrict__ q8_qs_out,
    float2* __restrict__ q8_ds_out, int silu_rows, int tail_rows, int silu_nblocks,
    float pre_scale, float tail_scale) {
    const int pm = tid >> 5;
    const int pr = tid & 31;
    const int r0 = bx * 32;
    if (pm < M) {
        const float scaled = round_bf16(total) * pre_scale;
        if (r0 < silu_rows) {
            const float sv = scaled / (1.0f + expf(-scaled));
            const uint16_t bf_bits = f32_to_bf16_bits(sv);
            if (silu_bf16_out != nullptr) {
                silu_bf16_out[static_cast<std::size_t>(pm) * silu_rows + (r0 + pr)] = bf_bits;
            }
            const std::size_t blk = static_cast<std::size_t>(pm) * silu_nblocks + bx;
            emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, pr);
        } else if (tail_out != nullptr && pr < tail_rows) {
            tail_out[static_cast<std::size_t>(pm) * tail_rows + pr] =
                tail_scale / (1.0f + expf(-scaled));
        }
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128, 6)
gemv_silu_q8_mma_part_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                             const float2* __restrict__ q8_ds, float* __restrict__ split_partial) {
    __shared__ MmaQ8TileSmem<M> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int r0 = bx * 16;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();

    int phys_rows[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = r0 + warp * 4 + k;
        phys_rows[k] =
            (row < w.rows) ? ((w.row_map != nullptr) ? __ldg(w.row_map + row) : row) : -1;
    }

    mma_q8_split_reduce<M, Evict, true>(w, phys_rows, sk, split_k, nblocks, nchunks512, q8_qs,
                                        q8_ds, wpol, warp, lane, sm, false);

    const int pm = tid >> 4;
    const int pr = tid & 15;
    if (pm < M && (r0 + pr) < w.rows) {
        const float local_sum =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        split_partial[(static_cast<std::size_t>(sk) * M + pm) * w.rows + (r0 + pr)] = local_sum;
    }
}

template <int M>
__global__ void __launch_bounds__(256)
silu_q8_reduce_emit_kernel(const float* __restrict__ split_partial, int split_k, int w_rows,
                           uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                           int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                           int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                           float tail_scale) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 256 + tid;
    const std::size_t stride = static_cast<std::size_t>(M) * static_cast<std::size_t>(w_rows);

    if (row < silu_rows) {
        const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(w_rows) +
                                 static_cast<std::size_t>(row);
        float total = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            total += split_partial[static_cast<std::size_t>(sk) * stride + base];
        }
        const float scaled = round_bf16(total) * pre_scale;
        const float sv = scaled / (1.0f + expf(-scaled));
        const uint16_t bf_bits = f32_to_bf16_bits(sv);
        if (silu_bf16_out != nullptr) {
            silu_bf16_out[static_cast<std::size_t>(m) * silu_rows + row] = bf_bits;
        }
        const int lane = tid & 31;
        const std::size_t blk =
            static_cast<std::size_t>(m) * static_cast<std::size_t>(silu_nblocks) + (row >> 5);
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }

    if (blockIdx.y == 0 && tail_out != nullptr && tid < tail_rows) {
        const std::size_t base = static_cast<std::size_t>(m) * static_cast<std::size_t>(w_rows) +
                                 static_cast<std::size_t>(silu_rows + tid);
        float total = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            total += split_partial[static_cast<std::size_t>(sk) * stride + base];
        }
        const float scaled = round_bf16(total) * pre_scale;
        tail_out[static_cast<std::size_t>(m) * tail_rows + tid] =
            tail_scale / (1.0f + expf(-scaled));
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
gemv_silu_q8_dp4a_1row_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                              const float2* __restrict__ q8_ds, uint16_t* __restrict__ stage_bf,
                              uint32_t* __restrict__ split_done,
                              uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                              int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                              int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                              float tail_scale) {
    __shared__ float sm_red[8][M];
    __shared__ bool sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= w.rows) return;

    const int phys_row = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
    const int nblocks = w.cols >> 5;
    const int nchunks512 = w.cols >> 9;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);
    const int sb = lane >> 1;
    const int half = lane & 1;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (nchunks512 == 16) {
        const std::size_t gb0 = static_cast<std::size_t>(phys_row) * 16u + warp;
        const std::size_t gb1 = gb0 + 8u;
        const uint4 qw0 = l2::ld_stream<Evict>(qs_u4 + gb0 * 32u + lane, wpol);
        const uint4 qw1 = l2::ld_stream<Evict>(qs_u4 + gb1 * 32u + lane, wpol);
        const uint32_t dp0 =
            (lane < 8) ? detail::ld_u32_stream<Evict>(ds_u32 + gb0 * 8u + lane, wpol) : 0u;
        const uint32_t dp1 =
            (lane < 8) ? detail::ld_u32_stream<Evict>(ds_u32 + gb1 * 8u + lane, wpol) : 0u;
        const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, dp0, sb >> 1);
        const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, dp1, sb >> 1);
        const float d0 =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
        const float d1 =
            quant_f16_to_f32(static_cast<uint16_t>((sb & 1) ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const std::size_t b0 =
                static_cast<std::size_t>(m) * nblocks + static_cast<std::size_t>(warp << 4) + sb;
            const std::size_t b1 = b0 + 128u;
            const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(q8_qs + b0 * 8u) + half);
            const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(q8_qs + b1 * 8u) + half);
            int32_t p0 = __dp4a(static_cast<int32_t>(qw0.x), static_cast<int32_t>(x0.x), 0);
            p0 = __dp4a(static_cast<int32_t>(qw0.y), static_cast<int32_t>(x0.y), p0);
            p0 = __dp4a(static_cast<int32_t>(qw0.z), static_cast<int32_t>(x0.z), p0);
            p0 = __dp4a(static_cast<int32_t>(qw0.w), static_cast<int32_t>(x0.w), p0);
            int32_t p1 = __dp4a(static_cast<int32_t>(qw1.x), static_cast<int32_t>(x1.x), 0);
            p1 = __dp4a(static_cast<int32_t>(qw1.y), static_cast<int32_t>(x1.y), p1);
            p1 = __dp4a(static_cast<int32_t>(qw1.z), static_cast<int32_t>(x1.z), p1);
            p1 = __dp4a(static_cast<int32_t>(qw1.w), static_cast<int32_t>(x1.w), p1);
            acc[m] = fmaf(d1 * __ldg(q8_ds + b1).x, static_cast<float>(p1),
                          (d0 * __ldg(q8_ds + b0).x) * static_cast<float>(p0));
        }
    } else {
        for (int cb = warp; cb < nchunks512; cb += 8) {
            dot512_q8_0_split<M, Evict>(w, phys_row, cb, nchunks512, q8_qs, q8_ds, nblocks, wpol,
                                        lane, acc);
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[warp][m] = part;
    }
    __syncthreads();

    if (row >= silu_rows) {
        if (tail_out != nullptr && tid < M && (row - silu_rows) < tail_rows) {
            const float tot = (sm_red[0][tid] + sm_red[1][tid]) +
                              (sm_red[2][tid] + sm_red[3][tid]) +
                              (sm_red[4][tid] + sm_red[5][tid]) +
                              (sm_red[6][tid] + sm_red[7][tid]);
            const float scaled = round_bf16(tot) * pre_scale;
            tail_out[static_cast<std::size_t>(tid) * tail_rows + (row - silu_rows)] =
                tail_scale / (1.0f + expf(-scaled));
        }
        return;
    }

    uint16_t* dst_bf = (silu_bf16_out != nullptr) ? silu_bf16_out : stage_bf;
    const int tile32 = row >> 5;
    if (tid < M) {
        const float tot = (sm_red[0][tid] + sm_red[1][tid]) + (sm_red[2][tid] + sm_red[3][tid]) +
                          (sm_red[4][tid] + sm_red[5][tid]) + (sm_red[6][tid] + sm_red[7][tid]);
        const float scaled = round_bf16(tot) * pre_scale;
        const float sv = scaled / (1.0f + expf(-scaled));
        dst_bf[static_cast<std::size_t>(tid) * silu_rows + row] = f32_to_bf16_bits(sv);
    }
    __syncthreads();
    if (tid == 0) {
        sm_is_last = (atom_add_acq_rel_gpu(split_done + tile32, 1u) == 31u);
    }
    __syncthreads();
    if (!sm_is_last) return;

    const int r32 = tile32 * 32;
    if (warp < M) {
        const uint16_t bf_bits =
            ld_cg_u16(dst_bf + static_cast<std::size_t>(warp) * silu_rows + r32 + lane);
        const std::size_t blk = static_cast<std::size_t>(warp) * silu_nblocks + tile32;
        emit_q8_blk_warp32(bf_bits, q8_qs_out, q8_ds_out, blk, lane);
    }
    __syncthreads();
    if (tid == 0) split_done[tile32] = 0u;
}

template <weights::DenseFormat Fmt, int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
gemv_silu_q8_dp4a_nosplit_kernel(weights::Dense w, const int32_t* __restrict__ q8_qs,
                                 const float2* __restrict__ q8_ds,
                                 uint16_t* __restrict__ silu_bf16_out, float* __restrict__ tail_out,
                                 int32_t* __restrict__ q8_qs_out, float2* __restrict__ q8_ds_out,
                                 int silu_rows, int tail_rows, int silu_nblocks, float pre_scale,
                                 float tail_scale) {
    __shared__ float sm_red[32][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = bx * 32;
    if (r0 >= w.rows) return;

    const int nblocks = w.cols >> 5;
    const int nchunks = w.cols >> 8;
    const uint64_t wpol = l2::policy<Evict>();

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rl = warp + i * 8;
        const int row = r0 + rl;
        if (row < w.rows) {
            const int phys_row = (w.row_map != nullptr) ? __ldg(w.row_map + row) : row;
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            dp4a_row_accum<Fmt, M, 1, Evict>(w, phys_row, 0, nchunks, q8_qs, q8_ds, nblocks, wpol,
                                             lane, acc);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float part = warp_reduce_sum(acc[m]);
                if (lane == 0) sm_red[rl][m] = part;
            }
        }
    }
    __syncthreads();

    const int pm = tid >> 5;
    const int pr = tid & 31;
    const float local_sum = (pm < M && (r0 + pr) < w.rows) ? sm_red[pr][pm] : 0.0f;
    silu_q8_tile_epilogue<M>(bx, tid, local_sum, silu_bf16_out, tail_out, q8_qs_out, q8_ds_out,
                             silu_rows, tail_rows, silu_nblocks, pre_scale, tail_scale);
}

template <int M, l2::Evict Evict>
void launch_silu_q8_evict(const weights::Dense& w, const Q8ScratchDev& q8_in,
                          const Q8ScratchDev& q8_out, uint16_t* silu_bf16_out, float* tail_out,
                          const SiluQ8Spec& spec, cudaStream_t stream) {
    const int nchunks = w.cols >> 8;
    const bool use_q8_512 = (w.format == weights::DenseFormat::q8_0) && (w.scales != nullptr) &&
                            ((nchunks & 1) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u);
    const int nchunks512 = nchunks >> 1;
    if constexpr (M >= 2) {
        if (use_q8_512 && nchunks512 > 0) {
            const int row_tiles = (w.rows + 15) / 16;
            const int split_k = std::min(nchunks512, 8);
            const dim3 grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(split_k));
            launch_dense(gemv_silu_q8_mma_part_kernel<M, Evict>, grid, 128, 0, 1, false, false,
                         stream, w, q8_in.qs, q8_in.ds, q8_in.split_partial);
            const dim3 rgrid(static_cast<unsigned>(M),
                             static_cast<unsigned>((spec.silu_rows + 255) / 256));
            silu_q8_reduce_emit_kernel<M><<<rgrid, 256, 0, stream>>>(
                q8_in.split_partial, split_k, w.rows, silu_bf16_out, tail_out, q8_out.qs, q8_out.ds,
                spec.silu_rows, spec.tail_rows, spec.silu_rows >> 5, spec.pre_scale,
                spec.tail_scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    } else if (use_q8_512 && nchunks512 >= 8) {
        const dim3 grid(static_cast<unsigned>(w.rows));
        auto* stage_bf = reinterpret_cast<uint16_t*>(q8_in.split_partial);
        launch_dense(gemv_silu_q8_dp4a_1row_kernel<M, Evict>, grid, 256, 0, 1, false, false,
                     stream, w, q8_in.qs, q8_in.ds, stage_bf, q8_in.split_done, silu_bf16_out,
                     tail_out, q8_out.qs, q8_out.ds, spec.silu_rows, spec.tail_rows,
                     spec.silu_rows >> 5, spec.pre_scale, spec.tail_scale);
        return;
    }
    const dim3 grid(static_cast<unsigned>((w.rows + 31) / 32));
    dispatch_dp4a_format(w.format, "dense: unsupported dp4a format", [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        launch_dense(gemv_silu_q8_dp4a_nosplit_kernel<k_fmt, M, Evict>, grid, 256, 0, 1, false,
                     false, stream, w, q8_in.qs, q8_in.ds, silu_bf16_out, tail_out, q8_out.qs,
                     q8_out.ds, spec.silu_rows, spec.tail_rows, spec.silu_rows >> 5, spec.pre_scale,
                     spec.tail_scale);
    });
}

template <int M>
void launch_silu_q8(const weights::Dense& w, const Q8ScratchDev& q8_in,
                    const Q8ScratchDev& q8_out, uint16_t* silu_bf16_out, float* tail_out,
                    const SiluQ8Spec& spec, bool use_l2, cudaStream_t stream) {
    l2::dispatch_evict(use_l2, [&](auto ev_c) {
        launch_silu_q8_evict<M, decltype(ev_c)::value>(w, q8_in, q8_out, silu_bf16_out, tail_out,
                                                       spec, stream);
    });
}

template <weights::DenseFormat Fmt, int M, int Block, l2::Evict Evict>
__global__ void __launch_bounds__(Block, (Block <= 256 && M <= 2) ? 4 : 2)
gemv_silu_native_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                        const int32_t* __restrict__ row_map, int cols,
                        const __nv_bfloat16* __restrict__ x, uint16_t* __restrict__ silu_bf16_out,
                        float* __restrict__ tail_out, int silu_rows, int tail_rows, float pre_scale,
                        float tail_scale, uint32_t zero_opaque) {
    constexpr int k_warps = Block >> 5;
    constexpr int k_epc = (Fmt != weights::DenseFormat::bf16) ? 16 : 8;
    constexpr std::size_t k_elem_bytes = (Fmt != weights::DenseFormat::bf16) ? 1 : 2;
    __shared__ float sm_red[k_warps][M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int phys_row = (row_map != nullptr) ? ld_ro_weight_i32(row_map + row) : row;
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * k_elem_bytes;
    const uint8_t* wr = w + static_cast<std::size_t>(phys_row) * row_bytes;
    const int total_u4 = cols / k_epc;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (total_u4 == Block) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(w0, x, cols, tid * k_epc, acc);
    } else if (total_u4 == 2 * Block) {
        const uint4 w0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        const uint4 w1 =
            l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        accum_native_u4_m<Fmt, M>(w0, x, cols, tid * k_epc, acc);
        accum_native_u4_m<Fmt, M>(w1, x, cols, (tid + Block) * k_epc, acc);
    } else if (total_u4 == 4 * Block) {
        uint4 r0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol);
        uint4 r1 =
            l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16, wpol);
        pdl_wait_fenced(zero_opaque);
        const uint4 w0 = r0;
        r0 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + 2 * Block) * 16, wpol);
        accum_native_u4_m<Fmt, M>(w0, x, cols, tid * k_epc, acc);
        const uint4 w1 = r1;
        r1 = l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + 3 * Block) * 16, wpol);
        accum_native_u4_m<Fmt, M>(w1, x, cols, (tid + Block) * k_epc, acc);
        accum_native_u4_m<Fmt, M>(r0, x, cols, (tid + 2 * Block) * k_epc, acc);
        accum_native_u4_m<Fmt, M>(r1, x, cols, (tid + 3 * Block) * k_epc, acc);
    } else {
        uint4 r0 = (tid < total_u4)
                       ? l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid) * 16, wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (tid + Block < total_u4)
                       ? l2::ld_stream_256b<Evict>(wr + static_cast<std::size_t>(tid + Block) * 16,
                                                   wpol)
                       : make_uint4(0u, 0u, 0u, 0u);
        pdl_wait_fenced(zero_opaque);
#pragma unroll 1
        for (int off = tid; off < total_u4; off += 2 * Block) {
            const uint4 w0 = r0;
            if (off + 2 * Block < total_u4) {
                r0 = l2::ld_stream_256b<Evict>(
                    wr + static_cast<std::size_t>(off + 2 * Block) * 16, wpol);
            }
            accum_native_u4_m<Fmt, M>(w0, x, cols, off * k_epc, acc);
            if (off + Block < total_u4) {
                const uint4 w1 = r1;
                if (off + 3 * Block < total_u4) {
                    r1 = l2::ld_stream_256b<Evict>(
                        wr + static_cast<std::size_t>(off + 3 * Block) * 16, wpol);
                }
                accum_native_u4_m<Fmt, M>(w1, x, cols, (off + Block) * k_epc, acc);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm_red[warp][m] = part;
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < k_warps; ++w_i) sum += sm_red[w_i][tid];
        const float scale = native_row_scale<Fmt>(scales, static_cast<std::size_t>(phys_row));
        const float scaled = round_bf16(sum * scale) * pre_scale;
        if (row < silu_rows) {
            silu_bf16_out[static_cast<std::size_t>(tid) * silu_rows + row] =
                f32_to_bf16_bits(silu_f32(scaled));
        } else if (tail_out != nullptr && (row - silu_rows) < tail_rows) {
            tail_out[static_cast<std::size_t>(tid) * tail_rows + (row - silu_rows)] =
                tail_scale / (1.0f + expf(-scaled));
        }
    }
}

template <weights::DenseFormat Fmt, int M, int Block, l2::Evict Evict>
void launch_silu_native_block(const weights::Dense& w, const __nv_bfloat16* x,
                              uint16_t* silu_bf16_out, float* tail_out, const SiluQ8Spec& spec,
                              bool use_pdl, Stream stream) {
    launch_dense(gemv_silu_native_kernel<Fmt, M, Block, Evict>,
                 dim3(static_cast<unsigned>(w.rows)), Block, 0, 1, false, use_pdl, stream,
                 static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales),
                 w.row_map, w.cols, x, silu_bf16_out, tail_out, spec.silu_rows, spec.tail_rows,
                 spec.pre_scale, spec.tail_scale, 0u);
}

}  // namespace

bool can_gemv_silu_q8(const weights::Dense& w, int m, int silu_rows, int tail_rows) noexcept {
    if (w.format == weights::DenseFormat::fp8) {
        return supports_fp8_a16(w, m) && silu_rows > 0 && tail_rows >= 0 &&
               (silu_rows + tail_rows) == w.rows;
    }
    if (is_native_format(w.format)) {
        return m >= 1 && m <= k_max_batch_decode_m && native_fused_weight_ok(w, true) &&
               silu_rows > 0 && tail_rows >= 0 && (silu_rows + tail_rows) == w.rows;
    }
    if (m > k_max_decode_m || !can_prepare_q8_1(w, m)) return false;
    if (silu_rows <= 0 || (silu_rows & 31) != 0 || (silu_rows >> 5) > k_q8_max_blocks) {
        return false;
    }
    if (tail_rows < 0 || tail_rows > 32 || (silu_rows + tail_rows) != w.rows) return false;
    return ((w.rows + 31) >> 5) <= k_q8_splitk_max_tiles;
}

void gemv_silu_q8(const void* x_bf16, int m, int cols, const weights::Dense& w,
                  const SiluQ8Spec& spec, bool x_q8_ready, void* silu_bf16_out, float* tail_out,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(w.cols == cols && can_gemv_silu_q8(w, m, spec.silu_rows, spec.tail_rows),
                 "dense::gemv_silu_q8: invalid spec or weight");
    validate_weight(w, cols, true);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    auto* out_u16 = static_cast<uint16_t*>(silu_bf16_out);
    if (w.format == weights::DenseFormat::fp8 && w.layout == weights::DenseLayout::row_major) {
        fp8_a16_silu_tail(x_bf16, m, w, spec, silu_bf16_out, tail_out, Fp8A16Workspace{}, facts,
                          paths, stream);
        return;
    }
    if (is_native_format(w.format)) {
        SEPPIA_CHECK(x_bf16 != nullptr && out_u16 != nullptr,
                     "dense::gemv_silu_q8: native format requires x_bf16 and silu_bf16_out");
        const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
        if (m <= 2) {
            dispatch_native_m12(w.format, m, use_l2, [&](auto fc, auto mc, auto ec) {
                constexpr weights::DenseFormat k_f = decltype(fc)::value;
                constexpr int k_m = decltype(mc)::value;
                constexpr l2::Evict k_ev = decltype(ec)::value;
                if (w.cols >= 8192) {
                    launch_silu_native_block<k_f, k_m, 512, k_ev>(w, xp, out_u16, tail_out, spec,
                                                                  use_pdl, stream);
                } else {
                    launch_silu_native_block<k_f, k_m, 256, k_ev>(w, xp, out_u16, tail_out, spec,
                                                                  use_pdl, stream);
                }
            });
            return;
        }
        if (w.format == weights::DenseFormat::bf16 && m <= 4 && w.rows >= 32 && w.rows <= 512) {
            l2::dispatch_evict(use_l2, [&](auto ec) {
                constexpr l2::Evict k_ev = std::decay_t<decltype(ec)>::value;
                if (m == 3) {
                    launch_silu_native_block<weights::DenseFormat::bf16, 3, 256, k_ev>(
                        w, xp, out_u16, tail_out, spec, use_pdl, stream);
                } else {
                    launch_silu_native_block<weights::DenseFormat::bf16, 4, 256, k_ev>(
                        w, xp, out_u16, tail_out, spec, use_pdl, stream);
                }
            });
            return;
        }
        detail::launch_native_mma_silu(w, x_bf16, m, out_u16, tail_out, spec, facts.sms, use_pdl,
                                       use_l2, stream);
        return;
    }
    SEPPIA_CHECK(spec.q8_in_slot != spec.q8_out_slot, "dense::gemv_silu_q8: aliasing q8 slots");
    if (!x_q8_ready) {
        prepare_q8_1(x_bf16, m, cols, q8_1_needs_sum(w.format), stream, spec.q8_in_slot);
    }
    const Q8ScratchDev base_q8 = q8_scratch_for_current_device();
    const Q8ScratchDev q8_in = slot_of(base_q8, spec.q8_in_slot);
    const Q8ScratchDev q8_out = slot_of(base_q8, spec.q8_out_slot);
    if (w.layout == weights::DenseLayout::s8tc_16x32 && s8tc_supports_format(w.format) &&
        w.row_map == nullptr) {
        detail::s8tc_silu_q8_fused(w, m, q8_in.qs, q8_in.ds, q8_in.split_partial, q8_in.split_done,
                                   out_u16, tail_out, q8_out.qs, q8_out.ds, spec, facts.sms,
                                   use_pdl, use_l2, stream);
        return;
    }
    dispatch_m(m, "dense::gemv_silu_q8: m must be in 1..8", [&](auto mc) {
        launch_silu_q8<std::decay_t<decltype(mc)>::value>(w, q8_in, q8_out, out_u16, tail_out,
                                                         spec, use_l2, stream);
    });
}

}  // namespace seppia::kernels::dense
