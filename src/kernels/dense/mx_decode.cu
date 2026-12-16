#include "core/check.h"
#include "core/convert.h"
#include "core/cuda_check.h"
#include "kernels/common/arch.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense {
namespace {

using weights::DenseFormat;
using weights::DenseLayout;

constexpr bool is_mx_decode_format(DenseFormat fmt) noexcept {
    return fmt == DenseFormat::mxfp8 || fmt == DenseFormat::mxfp8_block32 ||
           fmt == DenseFormat::fp8_block || fmt == DenseFormat::bf16;
}

__device__ __forceinline__ uint16_t select_u16_from_u2(uint32_t lo, uint32_t hi, int gth) {
    const uint32_t word = (gth & 2) ? hi : lo;
    return static_cast<uint16_t>((gth & 1) ? (word >> 16) : (word & 0xFFFFu));
}

template <DenseFormat k_fmt, l2::Evict E>
__device__ __forceinline__ float load_block_scale(const void* scales, int row, int rows, int n_blks,
                                                  int n_k128, int blk) {
    if (row >= rows) return 0.0f;
    if constexpr (k_fmt == DenseFormat::mxfp8) {
        const auto* sc = static_cast<const uint8_t*>(scales);
        return seppia::ue8m0_to_f32(ld_ro_weight_u8(
            sc + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blks) + blk));
    } else if constexpr (k_fmt == DenseFormat::mxfp8_block32) {
        const auto* sc = static_cast<const uint8_t*>(scales);
        return seppia::ue8m0_to_f32(ld_ro_weight_u8(
            sc + static_cast<std::size_t>(row >> 5) * static_cast<std::size_t>(n_blks) + blk));
    } else if constexpr (k_fmt == DenseFormat::fp8_block) {
        const auto* sc = static_cast<const float*>(scales);
        return ld_ro_weight_f32(
            sc + static_cast<std::size_t>(row >> 7) * static_cast<std::size_t>(n_k128) + (blk >> 2));
    } else {
        (void)scales;
        (void)n_blks;
        (void)n_k128;
        (void)blk;
        return 1.0f;
    }
}

__device__ __forceinline__ uint32_t shfl_e4m3_bf16x2(uint2 u, int src_lane, int gth) {
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, u.x, src_lane);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, u.y, src_lane);
    return fp8x::e4m3x2_to_bf16x2(select_u16_from_u2(lo, hi, gth));
}

template <DenseFormat k_fmt, l2::Evict E>
__device__ __forceinline__ void mma_mx_block32(const void* w_data, const void* w_scales, int rows,
                                               int cols, int n_blks, int r0, int r1, int blk,
                                               int gid, int gth, bool has_hi, uint32_t b_lo0,
                                               uint32_t b_lo1, uint32_t b_hi0, uint32_t b_hi1,
                                               float (&acc)[4]) {
    const uint64_t pol = l2::policy<E>();
    const std::size_t k_base = static_cast<std::size_t>(blk) * 32u;
    if constexpr (k_fmt == DenseFormat::bf16) {
        const auto* w_u32 = static_cast<const uint32_t*>(w_data);
        const std::size_t stride_u32 = static_cast<std::size_t>(cols) >> 1;
        uint32_t a_lo[4] = {0u, 0u, 0u, 0u};
        uint32_t a_hi[4] = {0u, 0u, 0u, 0u};
        if (r0 < rows) {
            const uint32_t* p0 = w_u32 + static_cast<std::size_t>(r0) * stride_u32 + (k_base >> 1);
            a_lo[0] = l2::ld_stream_u32<E>(p0 + gth, pol);
            a_lo[2] = l2::ld_stream_u32<E>(p0 + 4 + gth, pol);
            if (has_hi) {
                a_hi[0] = l2::ld_stream_u32<E>(p0 + 8 + gth, pol);
                a_hi[2] = l2::ld_stream_u32<E>(p0 + 12 + gth, pol);
            }
        }
        if (r1 < rows) {
            const uint32_t* p1 = w_u32 + static_cast<std::size_t>(r1) * stride_u32 + (k_base >> 1);
            a_lo[1] = l2::ld_stream_u32<E>(p1 + gth, pol);
            a_lo[3] = l2::ld_stream_u32<E>(p1 + 4 + gth, pol);
            if (has_hi) {
                a_hi[1] = l2::ld_stream_u32<E>(p1 + 8 + gth, pol);
                a_hi[3] = l2::ld_stream_u32<E>(p1 + 12 + gth, pol);
            }
        }
        mma_m16n8k16_bf16(acc, a_lo, b_lo0, b_lo1);
        if (has_hi) mma_m16n8k16_bf16(acc, a_hi, b_hi0, b_hi1);
    } else {
        const auto* w_u8 = static_cast<const uint8_t*>(w_data);
        const bool load_lane = has_hi || (gth < 2);
        uint2 u0 = make_uint2(0u, 0u);
        uint2 u1 = make_uint2(0u, 0u);
        if (load_lane) {
            const std::size_t col_off = k_base + static_cast<std::size_t>(gth) * 8u;
            if (r0 < rows) {
                const auto* p0 = reinterpret_cast<const uint2*>(
                    w_u8 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols) + col_off);
                u0 = l2::ld_stream_u2<E>(p0, pol);
            }
            if (r1 < rows) {
                const auto* p1 = reinterpret_cast<const uint2*>(
                    w_u8 + static_cast<std::size_t>(r1) * static_cast<std::size_t>(cols) + col_off);
                u1 = l2::ld_stream_u2<E>(p1, pol);
            }
        }
        const int base_lane = gid << 2;
        uint32_t a_lo[4] = {
            shfl_e4m3_bf16x2(u0, base_lane + 0, gth),
            shfl_e4m3_bf16x2(u1, base_lane + 0, gth),
            shfl_e4m3_bf16x2(u0, base_lane + 1, gth),
            shfl_e4m3_bf16x2(u1, base_lane + 1, gth),
        };
        float t_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_bf16(t_acc, a_lo, b_lo0, b_lo1);
        if (has_hi) {
            uint32_t a_hi[4] = {
                shfl_e4m3_bf16x2(u0, base_lane + 2, gth),
                shfl_e4m3_bf16x2(u1, base_lane + 2, gth),
                shfl_e4m3_bf16x2(u0, base_lane + 3, gth),
                shfl_e4m3_bf16x2(u1, base_lane + 3, gth),
            };
            mma_m16n8k16_bf16(t_acc, a_hi, b_hi0, b_hi1);
        }
        const int n_k128 = (cols + 127) >> 7;
        const float s0 = load_block_scale<k_fmt, E>(w_scales, r0, rows, n_blks, n_k128, blk);
        const float s1 = load_block_scale<k_fmt, E>(w_scales, r1, rows, n_blks, n_k128, blk);
        acc[0] = fmaf(t_acc[0], s0, acc[0]);
        acc[1] = fmaf(t_acc[1], s0, acc[1]);
        acc[2] = fmaf(t_acc[2], s1, acc[2]);
        acc[3] = fmaf(t_acc[3], s1, acc[3]);
    }
}

__device__ __forceinline__ void load_x_block32(const uint32_t* x_u32, int m, int cols, int blk,
                                               int gid, int gth, bool has_hi, uint32_t (&b_lo)[2],
                                               uint32_t (&b_hi)[2]) {
    if (gid < m) {
        const std::size_t stride_u32 = static_cast<std::size_t>(cols) >> 1;
        const uint32_t* xr = x_u32 + static_cast<std::size_t>(gid) * stride_u32 +
                             static_cast<std::size_t>(blk) * 16u;
        b_lo[0] = pdl_load_gpu_relaxed_u32(xr + gth);
        b_lo[1] = pdl_load_gpu_relaxed_u32(xr + 4 + gth);
        b_hi[0] = has_hi ? pdl_load_gpu_relaxed_u32(xr + 8 + gth) : 0u;
        b_hi[1] = has_hi ? pdl_load_gpu_relaxed_u32(xr + 12 + gth) : 0u;
    } else {
        b_lo[0] = b_lo[1] = b_hi[0] = b_hi[1] = 0u;
    }
}

__device__ __forceinline__ float reduce_4chain(const float (&s_red)[4][16][8], int r_loc,
                                               int col_m) {
    const float v0 = s_red[0][r_loc][col_m];
    const float v1 = s_red[1][r_loc][col_m];
    const float v2 = s_red[2][r_loc][col_m];
    const float v3 = s_red[3][r_loc][col_m];
    return __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
}

template <DenseFormat k_fmt, int k_wpb, l2::Evict E>
__global__ void __launch_bounds__(k_wpb * 32)
mx_decode_bf16_kernel(const uint32_t* __restrict__ x_u32, int m, const void* __restrict__ w_data,
                      const void* __restrict__ w_scales, int rows, int cols,
                      __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_tiles = k_wpb / 4;
    __shared__ float s_red[k_tiles][4][16][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_in_cta = warp >> 2;
    const int kw = warp & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * k_tiles + tile_in_cta) * 16;

    pdl_wait();

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
    const int n_blks = (cols + 31) >> 5;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row0 < rows) {
#pragma unroll 1
        for (int blk = kw; blk < n_blks; blk += 4) {
            const bool has_hi = (blk * 32 + 16) < cols;
            uint32_t b_lo[2];
            uint32_t b_hi[2];
            load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
            mma_mx_block32<k_fmt, E>(w_data, w_scales, rows, cols, n_blks, r0, r1, blk, gid, gth,
                                     has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc);
        }
    }

    const int c0 = 2 * gth;
    const int c1 = c0 + 1;
    s_red[tile_in_cta][kw][gid][c0] = acc[0];
    s_red[tile_in_cta][kw][gid][c1] = acc[1];
    s_red[tile_in_cta][kw][gid + 8][c0] = acc[2];
    s_red[tile_in_cta][kw][gid + 8][c1] = acc[3];
    __syncthreads();

    if (kw == 0 && row0 < rows) {
        if (r0 < rows) {
            if (c0 < m) {
                out_bf16[static_cast<std::size_t>(c0) * static_cast<std::size_t>(rows) + r0] =
                    __float2bfloat16_rn(reduce_4chain(s_red[tile_in_cta], gid, c0));
            }
            if (c1 < m) {
                out_bf16[static_cast<std::size_t>(c1) * static_cast<std::size_t>(rows) + r0] =
                    __float2bfloat16_rn(reduce_4chain(s_red[tile_in_cta], gid, c1));
            }
        }
        if (r1 < rows) {
            if (c0 < m) {
                out_bf16[static_cast<std::size_t>(c0) * static_cast<std::size_t>(rows) + r1] =
                    __float2bfloat16_rn(reduce_4chain(s_red[tile_in_cta], gid + 8, c0));
            }
            if (c1 < m) {
                out_bf16[static_cast<std::size_t>(c1) * static_cast<std::size_t>(rows) + r1] =
                    __float2bfloat16_rn(reduce_4chain(s_red[tile_in_cta], gid + 8, c1));
            }
        }
    }
    pdl_trigger();
}

template <DenseFormat k_fmt, int k_wpb, l2::Evict E>
__global__ void __launch_bounds__(k_wpb * 32)
mx_decode_gate_up_bf16_kernel(const uint32_t* __restrict__ x_u32, int m,
                              const void* __restrict__ wg_data, const void* __restrict__ wg_scales,
                              const void* __restrict__ wu_data, const void* __restrict__ wu_scales,
                              int rows, int cols, __nv_bfloat16* __restrict__ out_bf16) {
    constexpr int k_tiles = k_wpb / 4;
    __shared__ float s_gate[k_tiles][4][16][8];
    __shared__ float s_up[k_tiles][4][16][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const int tile_in_cta = warp >> 2;
    const int kw = warp & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * k_tiles + tile_in_cta) * 16;

    pdl_wait();

    const int r0 = row0 + gid;
    const int r1 = r0 + 8;
    const int n_blks = (cols + 31) >> 5;

    const int c0 = 2 * gth;
    const int c1 = c0 + 1;
    {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row0 < rows) {
#pragma unroll 1
            for (int blk = kw; blk < n_blks; blk += 4) {
                const bool has_hi = (blk * 32 + 16) < cols;
                uint32_t b_lo[2];
                uint32_t b_hi[2];
                load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
                mma_mx_block32<k_fmt, E>(wg_data, wg_scales, rows, cols, n_blks, r0, r1, blk, gid,
                                         gth, has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc_g);
            }
        }
        s_gate[tile_in_cta][kw][gid][c0] = acc_g[0];
        s_gate[tile_in_cta][kw][gid][c1] = acc_g[1];
        s_gate[tile_in_cta][kw][gid + 8][c0] = acc_g[2];
        s_gate[tile_in_cta][kw][gid + 8][c1] = acc_g[3];
    }
    {
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row0 < rows) {
#pragma unroll 1
            for (int blk = kw; blk < n_blks; blk += 4) {
                const bool has_hi = (blk * 32 + 16) < cols;
                uint32_t b_lo[2];
                uint32_t b_hi[2];
                load_x_block32(x_u32, m, cols, blk, gid, gth, has_hi, b_lo, b_hi);
                mma_mx_block32<k_fmt, E>(wu_data, wu_scales, rows, cols, n_blks, r0, r1, blk, gid,
                                         gth, has_hi, b_lo[0], b_lo[1], b_hi[0], b_hi[1], acc_u);
            }
        }
        s_up[tile_in_cta][kw][gid][c0] = acc_u[0];
        s_up[tile_in_cta][kw][gid][c1] = acc_u[1];
        s_up[tile_in_cta][kw][gid + 8][c0] = acc_u[2];
        s_up[tile_in_cta][kw][gid + 8][c1] = acc_u[3];
    }
    __syncthreads();

    if (kw == 0 && row0 < rows) {
        auto emit = [&](int r_loc, int row_idx, int col_m) {
            const float g_bf =
                __bfloat162float(__float2bfloat16_rn(reduce_4chain(s_gate[tile_in_cta], r_loc, col_m)));
            const float u_bf =
                __bfloat162float(__float2bfloat16_rn(reduce_4chain(s_up[tile_in_cta], r_loc, col_m)));
            out_bf16[static_cast<std::size_t>(col_m) * static_cast<std::size_t>(rows) + row_idx] =
                __float2bfloat16_rn(silu_f32(g_bf) * u_bf);
        };
        if (r0 < rows) {
            if (c0 < m) emit(gid, r0, c0);
            if (c1 < m) emit(gid, r0, c1);
        }
        if (r1 < rows) {
            if (c0 < m) emit(gid + 8, r1, c0);
            if (c1 < m) emit(gid + 8, r1, c1);
        }
    }
    pdl_trigger();
}

int pick_mx_wpb(int rows, int sms) noexcept {
    const int n_tiles16 = (rows + 15) >> 4;
    const int sm_count = sms > 0 ? sms : 1;
    return (n_tiles16 >= sm_count * 8) ? 32 : 8;
}

template <DenseFormat k_fmt, l2::Evict E>
void launch_mx_single(const uint32_t* x_u32, int m, const weights::Dense& w,
                      __nv_bfloat16* out_bf16, int wpb, bool use_pdl, cudaStream_t stream) {
    const int n_tiles16 = (w.rows + 15) >> 4;
    if (wpb == 32) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 7) >> 3);
        CUDA_CHECK(pdl_launch(mx_decode_bf16_kernel<k_fmt, 32, E>, dim3(grid), dim3(1024), 0,
                              stream, use_pdl, x_u32, m, w.data, w.scales, w.rows, w.cols,
                              out_bf16));
    } else {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 1) >> 1);
        CUDA_CHECK(pdl_launch(mx_decode_bf16_kernel<k_fmt, 8, E>, dim3(grid), dim3(256), 0, stream,
                              use_pdl, x_u32, m, w.data, w.scales, w.rows, w.cols, out_bf16));
    }
}

template <DenseFormat k_fmt, l2::Evict E>
void launch_mx_pair(const uint32_t* x_u32, int m, const weights::Dense& w_gate,
                    const weights::Dense& w_up, __nv_bfloat16* out_bf16, int wpb, bool use_pdl,
                    cudaStream_t stream) {
    const int n_tiles16 = (w_gate.rows + 15) >> 4;
    if (wpb == 32) {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 7) >> 3);
        CUDA_CHECK(pdl_launch(mx_decode_gate_up_bf16_kernel<k_fmt, 32, E>, dim3(grid), dim3(1024),
                              0, stream, use_pdl, x_u32, m, w_gate.data, w_gate.scales, w_up.data,
                              w_up.scales, w_gate.rows, w_gate.cols, out_bf16));
    } else {
        const unsigned grid = static_cast<unsigned>((n_tiles16 + 1) >> 1);
        CUDA_CHECK(pdl_launch(mx_decode_gate_up_bf16_kernel<k_fmt, 8, E>, dim3(grid), dim3(256), 0,
                              stream, use_pdl, x_u32, m, w_gate.data, w_gate.scales, w_up.data,
                              w_up.scales, w_gate.rows, w_gate.cols, out_bf16));
    }
}

template <class Fn>
void dispatch_mx_fmt(DenseFormat fmt, Fn&& fn) {
    switch (fmt) {
        case DenseFormat::mxfp8:
            fn(std::integral_constant<DenseFormat, DenseFormat::mxfp8>{});
            break;
        case DenseFormat::mxfp8_block32:
            fn(std::integral_constant<DenseFormat, DenseFormat::mxfp8_block32>{});
            break;
        case DenseFormat::fp8_block:
            fn(std::integral_constant<DenseFormat, DenseFormat::fp8_block>{});
            break;
        case DenseFormat::bf16:
            fn(std::integral_constant<DenseFormat, DenseFormat::bf16>{});
            break;
        default:
            SEPPIA_CHECK(false, "dense::mx_mma: unsupported format");
    }
}

}  // namespace

bool supports_mx_mma(const weights::Dense& w, int m, const gpu::Facts& facts,
                     const gpu::Paths& paths) noexcept {
    if (facts.cc() < 80 || m <= 0 || m > k_max_decode_m) return false;
    if (!is_mx_decode_format(w.format)) return false;
    if (w.layout != DenseLayout::row_major || w.row_map != nullptr || w.data == nullptr) {
        return false;
    }
    if (w.rows <= 0 || w.cols <= 0 || (w.cols & 15) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(w.data) & 7u) != 0u) return false;
    if (w.format == DenseFormat::bf16) {
        return paths.dense_m1 == gpu::DenseM1Path::tensor_core;
    }
    if (paths.dense_m1 == gpu::DenseM1Path::cuda_core) return false;
    if (w.scales == nullptr) return false;
    if (w.format == DenseFormat::mxfp8 && (w.cols & 31) != 0) return false;
    return true;
}

bool supports_mx_mma_pair(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                          const gpu::Facts& facts, const gpu::Paths& paths) noexcept {
    return w_gate.format == w_up.format && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols &&
           supports_mx_mma(w_gate, m, facts, paths) && supports_mx_mma(w_up, m, facts, paths);
}

void mx_mma_bf16(const void* x_bf16, int m, const weights::Dense& w, void* out_bf16,
                 const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr, "dense::mx_mma_bf16: null pointer");
    SEPPIA_CHECK(supports_mx_mma(w, m, facts, paths), "dense::mx_mma_bf16: unsupported arguments");
    weights::validate_dense(w, w.cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int wpb = pick_mx_wpb(w.rows, facts.sms);
    const auto* x_u32 = static_cast<const uint32_t*>(x_bf16);
    auto* out = static_cast<__nv_bfloat16*>(out_bf16);
    dispatch_mx_fmt(w.format, [&](auto fmt_c) {
        constexpr DenseFormat k_f = std::decay_t<decltype(fmt_c)>::value;
        if (use_l2) {
            launch_mx_single<k_f, l2::Evict::first>(x_u32, m, w, out, wpb, use_pdl, stream);
        } else {
            launch_mx_single<k_f, l2::Evict::none>(x_u32, m, w, out, wpb, use_pdl, stream);
        }
    });
}

void mx_mma_gate_up_bf16(const void* x_bf16, int m, const weights::Dense& w_gate,
                         const weights::Dense& w_up, void* out_bf16, const gpu::Facts& facts,
                         const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(x_bf16 != nullptr && out_bf16 != nullptr,
                 "dense::mx_mma_gate_up_bf16: null pointer");
    SEPPIA_CHECK(supports_mx_mma_pair(w_gate, w_up, m, facts, paths),
                 "dense::mx_mma_gate_up_bf16: unsupported arguments");
    weights::validate_dense(w_gate, w_gate.cols, false);
    weights::validate_dense(w_up, w_up.cols, false);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
    const int wpb = pick_mx_wpb(w_gate.rows, facts.sms);
    const auto* x_u32 = static_cast<const uint32_t*>(x_bf16);
    auto* out = static_cast<__nv_bfloat16*>(out_bf16);
    dispatch_mx_fmt(w_gate.format, [&](auto fmt_c) {
        constexpr DenseFormat k_f = std::decay_t<decltype(fmt_c)>::value;
        if (use_l2) {
            launch_mx_pair<k_f, l2::Evict::first>(x_u32, m, w_gate, w_up, out, wpb, use_pdl,
                                                  stream);
        } else {
            launch_mx_pair<k_f, l2::Evict::none>(x_u32, m, w_gate, w_up, out, wpb, use_pdl, stream);
        }
    });
}

}  // namespace seppia::kernels::dense
