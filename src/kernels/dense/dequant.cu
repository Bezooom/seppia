#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels::dense {
namespace {

__device__ __forceinline__ float warp_bf16_row_amax(const __nv_bfloat16* wr, int cols, int lane) {
    float amax = 0.0f;
    for (int k = lane; k < cols; k += 32) amax = fmaxf(amax, fabsf(__bfloat162float(wr[k])));
    return warp_reduce_max(amax);
}

__global__ void __launch_bounds__(256) fp8_rows_kernel(const __nv_bfloat16* __restrict__ w,
                                                       int rows, int cols,
                                                       __nv_fp8_storage_t* __restrict__ q,
                                                       float* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int row = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x)) >>
                    5;
    if (row >= rows) return;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(row) * cols;
    const float s = warp_bf16_row_amax(wr, cols, lane) / 448.0f;
    if (lane == 0) scales[row] = s;
    for (int k = lane; k < cols; k += 32) {
        q[static_cast<std::size_t>(row) * cols + k] =
            s > 0.0f ? __nv_cvt_float_to_fp8(__bfloat162float(wr[k]) / s, __NV_SATFINITE, __NV_E4M3)
                     : 0;
    }
}

// Sign-magnitude word layout [m0|s2, m3|s0, m1|s3, m2|s1] pairs with i8_sm_{lo,hi}_to_bf16x2.
__global__ void __launch_bounds__(256) int8_rows_kernel(const __nv_bfloat16* __restrict__ w,
                                                        int rows, int cols,
                                                        uint32_t* __restrict__ q,
                                                        float* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int row = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x)) >>
                    5;
    if (row >= rows) return;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(row) * cols;
    const float s = warp_bf16_row_amax(wr, cols, lane) / 127.0f;
    if (lane == 0) scales[row] = s;
    for (int k4 = lane; k4 < cols / 4; k4 += 32) {
        uint32_t m[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = s > 0.0f ? rintf(__bfloat162float(wr[4 * k4 + j]) / s) : 0.0f;
            m[j] = static_cast<uint32_t>(fminf(fabsf(v), 127.0f));
            g[j] = v < 0.0f ? 0x80u : 0u;
        }
        q[static_cast<std::size_t>(row) * (cols / 4) + k4] =
            (m[0] | g[2]) | ((m[3] | g[0]) << 8) | ((m[1] | g[3]) << 16) | ((m[2] | g[1]) << 24);
    }
}


// 32 Q8_0 blocks = 1088 B = 272 u32 words (64 B aligned); SMEM unpack avoids unaligned global u32 loads.
__global__ void __launch_bounds__(256) split_q8_0_kernel(const uint8_t* __restrict__ src_raw,
                                                         int64_t num_blocks,
                                                         uint8_t* __restrict__ dst_qs,
                                                         uint16_t* __restrict__ dst_ds) {
    __shared__ uint32_t smem[8][272];
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t base_blk = (static_cast<int64_t>(blockIdx.x) * 8 + warp_id) * 32;
    if (base_blk >= num_blocks) return;

    if (base_blk + 32 <= num_blocks) {
        uint32_t* s = smem[warp_id];
        const auto* src_u32 = reinterpret_cast<const uint32_t*>(src_raw + base_blk * 34);
#pragma unroll
        for (int i = lane; i < 272; i += 32) {
            s[i] = src_u32[i];
        }
        __syncwarp();
        const auto* s16 = reinterpret_cast<const uint16_t*>(s);
        dst_ds[base_blk + lane] = s16[lane * 17];
        auto* qs_u32 = reinterpret_cast<uint32_t*>(dst_qs) + base_blk * 8;
#pragma unroll
        for (int w = lane; w < 256; w += 32) {
            const int blk = w >> 3;
            const int word = w & 7;
            const int off16 = blk * 17 + 1 + word * 2;
            const uint32_t lo = s16[off16];
            const uint32_t hi = s16[off16 + 1];
            qs_u32[w] = lo | (hi << 16);
        }
        return;
    }

    const int rem = static_cast<int>(num_blocks - base_blk);
    if (lane < rem) {
        const auto* blk16 = reinterpret_cast<const uint16_t*>(src_raw + (base_blk + lane) * 34);
        dst_ds[base_blk + lane] = blk16[0];
        auto* q16 = reinterpret_cast<uint16_t*>(dst_qs + (base_blk + lane) * 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q16[j] = blk16[1 + j];
        }
    }
}

__global__ void __launch_bounds__(256) pack_bf16_to_q8_0_kernel(const __nv_bfloat16* __restrict__ src,
                                                                int64_t num_blocks,
                                                                uint8_t* __restrict__ dst_raw) {
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 5);
    const int lane = tid & 31;
    if (blk >= num_blocks) return;

    const float raw = __bfloat162float(src[blk * 32 + lane]);
    const float x = isfinite(raw) ? raw : 0.0f;
    const float amax = warp_reduce_max(fabsf(x));
    const __half dh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
    const float d = __half2float(dh);
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

    uint8_t* blk_dst = dst_raw + blk * 34;
    if (lane == 0) {
        const uint16_t d_bits = __half_as_ushort(dh);
        blk_dst[0] = static_cast<uint8_t>(d_bits & 0xFFu);
        blk_dst[1] = static_cast<uint8_t>(d_bits >> 8);
    }
    blk_dst[2 + lane] = static_cast<uint8_t>(f32_to_i8_byte(x, inv_d));
}

template <bool IsFp8>
__global__ void __launch_bounds__(256) dequant_8bit_rows_kernel(const uint4* __restrict__ q,
                                                                const float* __restrict__ scales,
                                                                const int32_t* __restrict__ row_map,
                                                                int cols, int64_t total16,
                                                                int max_source_rows,
                                                                __nv_bfloat16* __restrict__ out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total16) return;
    const int64_t row = (i * 16) / cols;
    const int64_t col16 = (i * 16) % cols;
    const int64_t phys_row = row_map ? static_cast<int64_t>(__ldg(row_map + row)) : row;
    uint4* dst = reinterpret_cast<uint4*>(out + i * 16);
    if (phys_row < 0 || (max_source_rows > 0 && phys_row >= max_source_rows)) {
        const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
        dst[0] = zero;
        dst[1] = zero;
        return;
    }
    const float s = __ldg(scales + phys_row) * (IsFp8 ? 1.0f : k_int8_sm_unit);
    const uint4 u = __ldg(q + phys_row * (cols / 16) + col16 / 16);
    float f[16];
    if constexpr (IsFp8) fp8x::unpack_e4m3x16(u, f);
    else unpack_i8_sm_x16(u, f);
    dst[0] = make_uint4(pack_bf16x2(f[0] * s, f[1] * s), pack_bf16x2(f[2] * s, f[3] * s),
                        pack_bf16x2(f[4] * s, f[5] * s), pack_bf16x2(f[6] * s, f[7] * s));
    dst[1] = make_uint4(pack_bf16x2(f[8] * s, f[9] * s), pack_bf16x2(f[10] * s, f[11] * s),
                        pack_bf16x2(f[12] * s, f[13] * s), pack_bf16x2(f[14] * s, f[15] * s));
}

template <weights::DenseFormat Fmt>
__global__ void __launch_bounds__(256) dequant_tile_rows_kernel(weights::Dense w, int64_t total8,
                                                                int max_source_rows,
                                                                uint4* __restrict__ out_u4) {
    using Tile = WeightTile<Fmt>;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total8) return;
    const int cols8 = w.cols / 8;
    const int row = static_cast<int>(i / cols8);
    const int col = static_cast<int>((i % cols8) * 8);
    const int phys_row = w.row_map ? __ldg(w.row_map + row) : row;
    if (phys_row < 0 || (max_source_rows > 0 && phys_row >= max_source_rows)) {
        out_u4[i] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
    uint32_t bf[4];
    Tile::decode8(st, col % Tile::k_block_k, bf);
    out_u4[i] = make_uint4(bf[0], bf[1], bf[2], bf[3]);
}

__device__ __forceinline__ uint32_t i8_sm_word_to_e4m3x4(uint32_t word) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    // fma by 64.0 (+ +0.0) rescales i8_sm q*2^-6 to exact BF16 integers and canonicalizes -0 to +0.
    uint32_t lo = i8_sm_lo_to_bf16x2(word);
    uint32_t hi = i8_sm_hi_to_bf16x2(word);
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(lo) : "r"(lo), "r"(0x42804280u), "r"(0u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(hi) : "r"(hi), "r"(0x42804280u), "r"(0u));
    return fp8x::f32x4_to_e4m3x4(bf16_lo_to_f32(lo), bf16_hi_to_f32(lo),
                                 bf16_lo_to_f32(hi), bf16_hi_to_f32(hi));
#else
    const uint32_t packed = i8_sm_word_to_i8x4(word);
    const float a = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
    const float b = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
    const float c = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
    const float d = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
    return fp8x::f32x4_to_e4m3x4(a, b, c, d);
#endif
}

template <bool ToFp8>
__device__ __forceinline__ uint4 unpack_int8_u4(uint4 u) {
    if constexpr (ToFp8) {
        return make_uint4(i8_sm_word_to_e4m3x4(u.x), i8_sm_word_to_e4m3x4(u.y),
                          i8_sm_word_to_e4m3x4(u.z), i8_sm_word_to_e4m3x4(u.w));
    }
    return make_uint4(i8_sm_word_to_i8x4(u.x), i8_sm_word_to_i8x4(u.y),
                      i8_sm_word_to_i8x4(u.z), i8_sm_word_to_i8x4(u.w));
}

template <bool ToFp8>
__global__ void __launch_bounds__(256)
unpack_int8_linear_kernel(const uint4* __restrict__ q, int64_t valid16, int64_t total16,
                          uint4* __restrict__ out) {
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int64_t base = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    if (base + 768 < valid16) {
        const uint4 u0 = l2::ld_stream<l2::Evict::first>(q + base, pol);
        const uint4 u1 = l2::ld_stream<l2::Evict::first>(q + base + 256, pol);
        const uint4 u2 = l2::ld_stream<l2::Evict::first>(q + base + 512, pol);
        const uint4 u3 = l2::ld_stream<l2::Evict::first>(q + base + 768, pol);
        out[base] = unpack_int8_u4<ToFp8>(u0);
        out[base + 256] = unpack_int8_u4<ToFp8>(u1);
        out[base + 512] = unpack_int8_u4<ToFp8>(u2);
        out[base + 768] = unpack_int8_u4<ToFp8>(u3);
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int64_t i = base + k * 256;
        if (i < total16) {
            out[i] = i < valid16 ? unpack_int8_u4<ToFp8>(l2::ld_stream<l2::Evict::first>(q + i, pol))
                                 : make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool ToFp8>
__global__ void __launch_bounds__(256)
unpack_int8_mapped_kernel(const uint4* __restrict__ q, const int32_t* __restrict__ row_map,
                          int valid_rows, int cols16, uint4* __restrict__ out) {
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int row = static_cast<int>(blockIdx.y);
    uint4* dst = out + static_cast<int64_t>(row) * cols16;
    if (row >= valid_rows) {
        for (int c = static_cast<int>(threadIdx.x); c < cols16; c += 256) {
            dst[c] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const int64_t phys_row = static_cast<int64_t>(__ldg(row_map + row));
    if (phys_row < 0) {
        for (int c = static_cast<int>(threadIdx.x); c < cols16; c += 256) {
            dst[c] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint4* src = q + phys_row * cols16;
    for (int c = static_cast<int>(threadIdx.x); c < cols16; c += 256) {
        dst[c] = unpack_int8_u4<ToFp8>(l2::ld_stream<l2::Evict::first>(src + c, pol));
    }
}

template <weights::DenseFormat Fmt, bool k_to_int8>
__global__ void __launch_bounds__(256)
dequant_tile_8bit_rows_kernel(weights::Dense w, uint8_t* __restrict__ out,
                              float* __restrict__ out_scales) {
    using Tile = WeightTile<Fmt>;
    constexpr float k_qmax = k_to_int8 ? 127.0f : 448.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= w.rows) return;

    const int cols8 = w.cols >> 3;
    const int phys_row = w.row_map ? __ldg(w.row_map + row) : row;
    if (phys_row < 0) {
        if (lane == 0) out_scales[row] = 0.0f;
        auto* dst = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * w.cols);
        for (int i8 = lane; i8 < cols8; i8 += 32) dst[i8] = make_uint2(0u, 0u);
        return;
    }
    float amax = 0.0f;
    for (int i8 = lane; i8 < cols8; i8 += 32) {
        const int col = i8 * 8;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
        float f[8];
        Tile::decode8_f32(st, col % Tile::k_block_k, f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) out_scales[row] = scale;

    auto* dst = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * w.cols);
    for (int i8 = lane; i8 < cols8; i8 += 32) {
        const int col = i8 * 8;
        const typename Tile::BlockState st = Tile::load_block(w, phys_row, col / Tile::k_block_k);
        float f[8];
        Tile::decode8_f32(st, col % Tile::k_block_k, f);
        if constexpr (k_to_int8) {
            dst[i8] = make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                                 f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
        } else {
            dst[i8] = make_uint2(
                fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
        }
    }
}

}  // namespace

void dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream, int max_source_rows) {
    SEPPIA_CHECK(w.rows >= 0 && w.cols > 0 && (w.cols % 8 == 0), "dense::dequant_rows: bad shape");
    if (w.rows == 0) return;
    SEPPIA_CHECK(w.data != nullptr && out_bf16 != nullptr, "dense::dequant_rows: null pointer");

    if (w.format == weights::DenseFormat::exl3) {
        exl3_dequant_rows_bf16(w, out_bf16, stream);
        return;
    }

    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        detail::s8tc_dequant_rows(w, out_bf16, stream);
        return;
    }

    if (w.format == weights::DenseFormat::fp8 || w.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(w.scales != nullptr && (w.cols % 16 == 0), "dense::dequant_rows 8bit: bad layout");
        const int64_t total16 = static_cast<int64_t>(w.rows) * (w.cols / 16);
        auto fn = w.format == weights::DenseFormat::fp8 ? dequant_8bit_rows_kernel<true>
                                                        : dequant_8bit_rows_kernel<false>;
        fn<<<static_cast<unsigned>((total16 + 255) / 256), 256, 0, stream>>>(
            static_cast<const uint4*>(w.data), static_cast<const float*>(w.scales), w.row_map,
            w.cols, total16, max_source_rows, static_cast<__nv_bfloat16*>(out_bf16));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int64_t total8 = static_cast<int64_t>(w.rows) * (w.cols / 8);
    const unsigned grid = static_cast<unsigned>((total8 + 255) / 256);
    auto* dst = static_cast<uint4*>(out_bf16);
    auto launch = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        using Tile = WeightTile<k_fmt>;
        if constexpr (k_fmt == weights::DenseFormat::int4) {
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0),
                         "dense::dequant_rows int4: requires group_elems == 128 and cols % 128 == 0");
        } else if constexpr (k_fmt == weights::DenseFormat::mxfp8 ||
                             k_fmt == weights::DenseFormat::mxfp8_block32 ||
                             k_fmt == weights::DenseFormat::fp8_block ||
                             k_fmt == weights::DenseFormat::nvfp4) {
            weights::validate_dense(w);
        } else if constexpr (Tile::k_block_k > 8) {
            SEPPIA_CHECK((w.cols % Tile::k_block_k) == 0, "dense::dequant_rows: bad cols alignment");
        }
        dequant_tile_rows_kernel<k_fmt><<<grid, 256, 0, stream>>>(w, total8, max_source_rows, dst);
    };

    if (w.format == weights::DenseFormat::bf16) {
        launch(std::integral_constant<weights::DenseFormat, weights::DenseFormat::bf16>{});
    } else if (w.format == weights::DenseFormat::mxfp8) {
        launch(std::integral_constant<weights::DenseFormat, weights::DenseFormat::mxfp8>{});
    } else if (w.format == weights::DenseFormat::mxfp8_block32) {
        launch(std::integral_constant<weights::DenseFormat, weights::DenseFormat::mxfp8_block32>{});
    } else if (w.format == weights::DenseFormat::fp8_block) {
        launch(std::integral_constant<weights::DenseFormat, weights::DenseFormat::fp8_block>{});
    } else if (w.format == weights::DenseFormat::nvfp4) {
        launch(std::integral_constant<weights::DenseFormat, weights::DenseFormat::nvfp4>{});
    } else {
        dispatch_quant_format(w.format, "dense::dequant_rows: unsupported format", launch);
    }
    CUDA_CHECK(cudaGetLastError());
}

void quantize_fp8_rows(const void* w_bf16, int rows, int cols, void* out_fp8, float* out_scales,
                       Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0, "dense::quantize_fp8_rows: bad shape");
    if (rows == 0) return;
    SEPPIA_CHECK(w_bf16 && out_fp8 && out_scales, "dense::quantize_fp8_rows: null pointer");
    fp8_rows_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16), rows, cols,
        static_cast<__nv_fp8_storage_t*>(out_fp8), out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_int8_rows(const void* w_bf16, int rows, int cols, void* out_int8, float* out_scales,
                        Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0),
                 "dense::quantize_int8_rows: cols must be a multiple of 16");
    if (rows == 0) return;
    SEPPIA_CHECK(w_bf16 && out_int8 && out_scales, "dense::quantize_int8_rows: null pointer");
    int8_rows_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(w_bf16), rows, cols, static_cast<uint32_t*>(out_int8),
        out_scales);
    CUDA_CHECK(cudaGetLastError());
}

void split_q8_0(const void* src_raw, std::size_t num_blocks, void* dst_qs, void* dst_ds,
                Stream stream) {
    if (num_blocks == 0) return;
    SEPPIA_CHECK(src_raw && dst_qs && dst_ds, "dense::split_q8_0: null pointer");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(src_raw) & 3u) == 0 &&
                     (reinterpret_cast<std::uintptr_t>(dst_qs) & 3u) == 0 &&
                     (reinterpret_cast<std::uintptr_t>(dst_ds) & 1u) == 0,
                 "dense::split_q8_0: misaligned buffer");
    const int64_t n = static_cast<int64_t>(num_blocks);
    const int64_t warps = (n + 31) / 32;
    const unsigned grid = static_cast<unsigned>((warps + 7) / 8);
    split_q8_0_kernel<<<grid, 256, 0, stream>>>(static_cast<const uint8_t*>(src_raw), n,
                                                static_cast<uint8_t*>(dst_qs),
                                                static_cast<uint16_t*>(dst_ds));
    CUDA_CHECK(cudaGetLastError());
}

void pack_bf16_to_q8_0(const void* src_bf16, int rows, int cols, void* dst_raw, Stream stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32) == 0,
                 "dense::pack_bf16_to_q8_0: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(src_bf16 != nullptr && dst_raw != nullptr,
                 "dense::pack_bf16_to_q8_0: null pointer");
    const int64_t num_blocks = static_cast<int64_t>(rows) * (cols / 32);
    pack_bf16_to_q8_0_kernel<<<static_cast<unsigned>((num_blocks + 7) / 8), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), num_blocks, static_cast<uint8_t*>(dst_raw));
    CUDA_CHECK(cudaGetLastError());
}

template <bool ToFp8>
void launch_unpack_int8(const weights::Dense& w, void* out, int pad_rows, const char* layout_err,
                        const char* ptr_err, Stream stream) {
    SEPPIA_CHECK(w.format == weights::DenseFormat::int8 && w.rows >= 0 && pad_rows >= w.rows &&
                     w.cols > 0 && (w.cols % 16 == 0),
                 layout_err);
    if (pad_rows == 0) return;
    SEPPIA_CHECK(w.data != nullptr && out != nullptr, ptr_err);
    const int cols16 = w.cols >> 4;
    if (w.row_map == nullptr) {
        const int64_t valid16 = static_cast<int64_t>(w.rows) * cols16;
        const int64_t total16 = static_cast<int64_t>(pad_rows) * cols16;
        unpack_int8_linear_kernel<ToFp8><<<static_cast<unsigned>((total16 + 1023) / 1024), 256, 0,
                                           stream>>>(static_cast<const uint4*>(w.data), valid16,
                                                     total16, static_cast<uint4*>(out));
    } else {
        const dim3 grid(1u, static_cast<unsigned>(pad_rows));
        unpack_int8_mapped_kernel<ToFp8><<<grid, 256, 0, stream>>>(
            static_cast<const uint4*>(w.data), w.row_map, w.rows, cols16, static_cast<uint4*>(out));
    }
    CUDA_CHECK(cudaGetLastError());
}

void unpack_int8_rows(const weights::Dense& w, int8_t* out_i8, int pad_rows, Stream stream) {
    launch_unpack_int8<false>(w, out_i8, pad_rows, "dense::unpack_int8_rows: invalid layout",
                              "dense::unpack_int8_rows: null pointer", stream);
}

void unpack_int8_to_fp8(const weights::Dense& w, void* out_fp8, Stream stream) {
    launch_unpack_int8<true>(w, out_fp8, w.rows, "dense::unpack_int8_to_fp8: invalid layout",
                             "dense::unpack_int8_to_fp8: null pointer", stream);
}

template <bool k_to_int8>
void launch_dequant_8bit_rows(const weights::Dense& w, void* out_q, float* out_scales,
                              const char* err, const char* exl3_err, Stream stream) {
    SEPPIA_CHECK(w.rows >= 0 && w.cols > 0 && (w.cols % 16 == 0), err);
    if (w.rows == 0) return;
    SEPPIA_CHECK(w.data != nullptr && out_q != nullptr && out_scales != nullptr, err);
    SEPPIA_CHECK(w.format != weights::DenseFormat::exl3, exl3_err);
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        if constexpr (k_to_int8) {
            detail::s8tc_dequant_int8_rows(w, static_cast<int8_t*>(out_q), out_scales, stream);
        } else {
            detail::s8tc_dequant_fp8_rows(w, out_q, out_scales, stream);
        }
        return;
    }
    if constexpr (k_to_int8) {
        if (w.format == weights::DenseFormat::int8) {
            SEPPIA_CHECK(w.scales != nullptr && w.row_map == nullptr, err);
            unpack_int8_rows(w, static_cast<int8_t*>(out_q), w.rows, stream);
            CUDA_CHECK(cudaMemcpyAsync(out_scales, w.scales,
                                       static_cast<std::size_t>(w.rows) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            return;
        }
    }
    const unsigned grid = static_cast<unsigned>((w.rows + 7) / 8);
    auto* dst = static_cast<uint8_t*>(out_q);
    auto launch_8bit = [&](auto fmt_tag) {
        constexpr weights::DenseFormat k_fmt = std::decay_t<decltype(fmt_tag)>::value;
        using Tile = WeightTile<k_fmt>;
        if constexpr (k_fmt == weights::DenseFormat::int4) {
            SEPPIA_CHECK(w.group_elems == 128 && w.scales != nullptr && (w.cols % 128 == 0), err);
        } else if constexpr (k_fmt == weights::DenseFormat::mxfp8 ||
                             k_fmt == weights::DenseFormat::mxfp8_block32 ||
                             k_fmt == weights::DenseFormat::fp8_block ||
                             k_fmt == weights::DenseFormat::nvfp4) {
            weights::validate_dense(w);
        } else if constexpr (Tile::k_block_k > 8) {
            SEPPIA_CHECK((w.cols % Tile::k_block_k) == 0, err);
        }
        dequant_tile_8bit_rows_kernel<k_fmt, k_to_int8><<<grid, 256, 0, stream>>>(w, dst,
                                                                                  out_scales);
    };
    if (w.format == weights::DenseFormat::mxfp8) {
        launch_8bit(std::integral_constant<weights::DenseFormat, weights::DenseFormat::mxfp8>{});
    } else if (w.format == weights::DenseFormat::mxfp8_block32) {
        launch_8bit(
            std::integral_constant<weights::DenseFormat, weights::DenseFormat::mxfp8_block32>{});
    } else if (w.format == weights::DenseFormat::fp8_block) {
        launch_8bit(
            std::integral_constant<weights::DenseFormat, weights::DenseFormat::fp8_block>{});
    } else if (w.format == weights::DenseFormat::nvfp4) {
        launch_8bit(std::integral_constant<weights::DenseFormat, weights::DenseFormat::nvfp4>{});
    } else {
        dispatch_quant_format(w.format, err, launch_8bit);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales, Stream stream) {
    launch_dequant_8bit_rows<false>(
        w, out_fp8, out_scales, "dense::dequant_fp8_rows: invalid arguments",
        "dense::dequant_fp8_rows: call exl3_dequant_fp8_rows with caller-owned stage", stream);
}

void dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales, Stream stream) {
    launch_dequant_8bit_rows<true>(
        w, out_i8, out_scales, "dense::dequant_int8_rows: invalid arguments",
        "dense::dequant_int8_rows: call exl3_dequant_int8_rows with caller-owned stage", stream);
}

namespace {

template <weights::DenseFormat k_fmt, bool k_q8_split>
__global__ void __launch_bounds__(256)
pack_dense_to_q4_0_kernel(const void* __restrict__ data, const void* __restrict__ scales, int rows,
                          int cols, BlockQ4_0* __restrict__ out) {
    const int n_blks_row = cols >> 5;
    const std::size_t total_blks =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(n_blks_row);
    const std::size_t bi =
        static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
    if (bi >= total_blks) return;

    float vals[32];
    float amax = 0.0f;
    if constexpr (k_fmt == weights::DenseFormat::bf16) {
        const auto* src = static_cast<const __nv_bfloat16*>(data) + bi * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = __bfloat162float(__ldg(src + i));
            vals[i] = isfinite(v) ? v : 0.0f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    } else if constexpr (k_fmt == weights::DenseFormat::mxfp8) {
        const auto* src = static_cast<const uint8_t*>(data) + bi * 32u;
        const float sc = seppia::ue8m0_to_f32(__ldg(static_cast<const uint8_t*>(scales) + bi));
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(__ldg(src + i))).x * sc;
            vals[i] = isfinite(v) ? v : 0.0f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    } else if constexpr (k_fmt == weights::DenseFormat::fp8) {
        const std::size_t row = bi / static_cast<std::size_t>(n_blks_row);
        const auto* src = static_cast<const uint8_t*>(data) + bi * 32u;
        const float sc = __ldg(static_cast<const float*>(scales) + row);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = fp8x::e4m3x2_to_f32x2(static_cast<uint16_t>(__ldg(src + i))).x * sc;
            vals[i] = isfinite(v) ? v : 0.0f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    } else if constexpr (k_fmt == weights::DenseFormat::q8_0 && k_q8_split) {
        const auto* src = static_cast<const int8_t*>(data) + bi * 32u;
        const float sc = __half2float(__ushort_as_half(__ldg(static_cast<const uint16_t*>(scales) + bi)));
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = static_cast<float>(__ldg(src + i)) * sc;
            vals[i] = isfinite(v) ? v : 0.0f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    } else {
        const auto* blk = static_cast<const BlockQ8_0*>(data) + bi;
        const float sc = __half2float(__ushort_as_half(blk->d));
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = static_cast<float>(blk->qs[i]) * sc;
            vals[i] = isfinite(v) ? v : 0.0f;
            amax = fmaxf(amax, fabsf(vals[i]));
        }
    }

    const float d = (amax >= 1e-30f) ? __fdividef(amax, 7.0f) : 0.0f;
    const float inv = (d > 0.0f) ? __fdividef(1.0f, d) : 0.0f;
    BlockQ4_0 dst{};
    dst.d = __half_as_ushort(__float2half_rn(d));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q0 = min(15, max(0, __float2int_rn(vals[i] * inv) + 8));
        const int q1 = min(15, max(0, __float2int_rn(vals[i + 16] * inv) + 8));
        dst.qs[i] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    }
    out[bi] = dst;
}

}  // namespace

void pack_dense_to_q4_0(const weights::Dense& src, void* out_q4_0, Stream stream) {
    SEPPIA_CHECK(src.layout == weights::DenseLayout::row_major && src.row_map == nullptr &&
                     src.data != nullptr && out_q4_0 != nullptr && src.rows > 0 &&
                     src.cols > 0 && (src.cols % 32) == 0,
                 "dense::pack_dense_to_q4_0: invalid arguments");
    const std::size_t total_blks =
        static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols >> 5);
    const unsigned grid = static_cast<unsigned>((total_blks + 255u) / 256u);
    auto* dst = static_cast<BlockQ4_0*>(out_q4_0);
    auto s = static_cast<cudaStream_t>(stream);
    switch (src.format) {
        case weights::DenseFormat::bf16:
            pack_dense_to_q4_0_kernel<weights::DenseFormat::bf16, false>
                <<<grid, 256, 0, s>>>(src.data, nullptr, src.rows, src.cols, dst);
            break;
        case weights::DenseFormat::mxfp8:
            SEPPIA_CHECK(src.scales != nullptr, "dense::pack_dense_to_q4_0: mxfp8 missing scales");
            pack_dense_to_q4_0_kernel<weights::DenseFormat::mxfp8, false>
                <<<grid, 256, 0, s>>>(src.data, src.scales, src.rows, src.cols, dst);
            break;
        case weights::DenseFormat::fp8:
            SEPPIA_CHECK(src.scales != nullptr, "dense::pack_dense_to_q4_0: fp8 missing scales");
            pack_dense_to_q4_0_kernel<weights::DenseFormat::fp8, false>
                <<<grid, 256, 0, s>>>(src.data, src.scales, src.rows, src.cols, dst);
            break;
        case weights::DenseFormat::q8_0:
            if (src.scales != nullptr) {
                pack_dense_to_q4_0_kernel<weights::DenseFormat::q8_0, true>
                    <<<grid, 256, 0, s>>>(src.data, src.scales, src.rows, src.cols, dst);
            } else {
                pack_dense_to_q4_0_kernel<weights::DenseFormat::q8_0, false>
                    <<<grid, 256, 0, s>>>(src.data, nullptr, src.rows, src.cols, dst);
            }
            break;
        default:
            SEPPIA_CHECK(false, "dense::pack_dense_to_q4_0: unsupported source format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::dense
