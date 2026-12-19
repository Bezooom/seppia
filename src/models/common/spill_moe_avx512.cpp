#include "models/common/spill_moe_host.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace seppia::models::detail {
namespace {

alignas(64) constexpr uint16_t k_e2m1_bf16_lut[32] = {
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
};

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

inline __m256i decode_mxfp4_u8_block(const uint8_t* qs, __m256i lut, __m128i mask_lo) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_and_si128(raw, mask_lo);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
    const __m256i idx = _mm256_set_m128i(hi, lo);
    return _mm256_shuffle_epi8(lut, idx);
}

#if !defined(_MSC_VER) || defined(__clang__)
[[gnu::target("avx512bf16,avx512vbmi")]]
#endif
void mxfp4_matvec_avx512_bf16_impl(const uint8_t* w_base, int row_begin, int row_end, int cols,
                                   const uint16_t* x_bf16, int nt, float* y_out,
                                   int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    const __m512i bf16_lut = _mm512_load_si512(reinterpret_cast<const void*>(k_e2m1_bf16_lut));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        int r = row_begin;
        for (; r + 1 < row_end; r += 2) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            __m512 acc0[k_spill_tile_nt];
            __m512 acc1[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) {
                acc0[dt] = _mm512_setzero_ps();
                acc1[dt] = _mm512_setzero_ps();
            }
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const uint8_t* blk1 = w1 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_lut[blk0[0]]);
                const __m512 sc1 = _mm512_set1_ps(k_e8m0_lut[blk1[0]]);

                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m256i nib0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), _mm_and_si128(raw0, mask_lo));
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib0), bf16_lut));

                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
                const __m256i nib1 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_lo), _mm_and_si128(raw1, mask_lo));
                const __m512bh wb1 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib1), bf16_lut));

                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off));
                    const __m512bh xb = std::bit_cast<__m512bh>(xv);
                    const __m512 d0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wb0, xb);
                    const __m512 d1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), wb1, xb);
                    acc0[dt] = _mm512_fmadd_ps(d0, sc0, acc0[dt]);
                    acc1[dt] = _mm512_fmadd_ps(d1, sc1, acc1[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr + 1] =
                    _mm512_reduce_add_ps(acc1[dt]);
            }
        }

        for (; r < row_end; ++r) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            __m512 acc0[k_spill_tile_nt];
            for (int dt = 0; dt < sub_nt; ++dt) acc0[dt] = _mm512_setzero_ps();
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_lut[blk0[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m256i nib0 = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_lo), _mm_and_si128(raw0, mask_lo));
                const __m512bh wb0 = std::bit_cast<__m512bh>(
                    _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(nib0), bf16_lut));
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off));
                    const __m512 d0 =
                        _mm512_dpbf16_ps(_mm512_setzero_ps(), wb0, std::bit_cast<__m512bh>(xv));
                    acc0[dt] = _mm512_fmadd_ps(d0, sc0, acc0[dt]);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] =
                    _mm512_reduce_add_ps(acc0[dt]);
            }
        }
    }
}

}  // namespace

void mxfp4_matvec_avx512_vnni(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const Q8Block* x_q8, int x_blk_stride, int nt, float* y_out,
                              int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(k_mxfp4_u8_lut));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();

    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        int r = row_begin;
        for (; r + 1 < row_end; r += 2) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            float acc0[k_spill_tile_nt]{};
            float acc1[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const uint8_t* blk1 = w1 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc0 = k_e8m0_half_lut[blk0[0]];
                const float sc1 = k_e8m0_half_lut[blk1[0]];
                const __m256i wu0 = decode_mxfp4_u8_block(blk0 + 1, lut, mask_lo);
                const __m256i wu1 = decode_mxfp4_u8_block(blk1 + 1, lut, mask_lo);
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const Q8Block& xb =
                        x_q8[static_cast<std::size_t>(t0 + dt) * x_blk_stride + b];
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t bias = 12 * xb.sum_q;
                    const int32_t d0 = hsum_epi32_avx2(_mm256_dpbusd_epi32(zero, wu0, xv)) - bias;
                    const int32_t d1 = hsum_epi32_avx2(_mm256_dpbusd_epi32(zero, wu1, xv)) - bias;
                    acc0[dt] += static_cast<float>(d0) * (sc0 * xb.scale);
                    acc1[dt] += static_cast<float>(d1) * (sc1 * xb.scale);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] = acc0[dt];
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr + 1] = acc1[dt];
            }
        }

        for (; r < row_end; ++r) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc0[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc0 = k_e8m0_half_lut[blk0[0]];
                const __m256i wu0 = decode_mxfp4_u8_block(blk0 + 1, lut, mask_lo);
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const Q8Block& xb =
                        x_q8[static_cast<std::size_t>(t0 + dt) * x_blk_stride + b];
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t d0 =
                        hsum_epi32_avx2(_mm256_dpbusd_epi32(zero, wu0, xv)) - 12 * xb.sum_q;
                    acc0[dt] += static_cast<float>(d0) * (sc0 * xb.scale);
                }
            }
            const int lr = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + lr] = acc0[dt];
            }
        }
    }
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_avx512_bf16_impl(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

}  // namespace seppia::models::detail

#endif
