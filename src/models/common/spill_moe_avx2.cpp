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

inline int32_t dot_u8_i8_avx2(__m256i wu, __m256i xi, __m256i ones16) noexcept {
    const __m256i p16 = _mm256_maddubs_epi16(wu, xi);
    const __m256i p32 = _mm256_madd_epi16(p16, ones16);
    const __m128i lo = _mm256_castsi256_si128(p32);
    const __m128i hi = _mm256_extracti128_si256(p32, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

inline __m256i decode_mxfp4_u8_avx2(const uint8_t* qs, __m256i lut, __m128i mask_lo) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_and_si128(raw, mask_lo);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
    const __m256i idx = _mm256_set_m128i(hi, lo);
    return _mm256_shuffle_epi8(lut, idx);
}

}  // namespace

void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const Q8Block* x_q8, int x_blk_stride, int nt, float* y_out,
                       int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(k_mxfp4_u8_lut));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int sub_nt = std::min(4, nt - t0);
        int r = row_begin;
        for (; r + 1 < row_end; r += 2) {
            const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
            const uint8_t* w1 = w0 + row_bytes;
            float acc0[4]{};
            float acc1[4]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const uint8_t* blk1 = w1 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc0 = k_e8m0_half_lut[blk0[0]];
                const float sc1 = k_e8m0_half_lut[blk1[0]];
                const __m256i wu0 = decode_mxfp4_u8_avx2(blk0 + 1, lut, mask_lo);
                const __m256i wu1 = decode_mxfp4_u8_avx2(blk1 + 1, lut, mask_lo);
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const Q8Block& xb =
                        x_q8[static_cast<std::size_t>(t0 + dt) * x_blk_stride + b];
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t bias = 12 * xb.sum_q;
                    const int32_t d0 = dot_u8_i8_avx2(wu0, xv, ones16) - bias;
                    const int32_t d1 = dot_u8_i8_avx2(wu1, xv, ones16) - bias;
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
            float acc0[4]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk0 = w0 + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc0 = k_e8m0_half_lut[blk0[0]];
                const __m256i wu0 = decode_mxfp4_u8_avx2(blk0 + 1, lut, mask_lo);
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const Q8Block& xb =
                        x_q8[static_cast<std::size_t>(t0 + dt) * x_blk_stride + b];
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    const int32_t d0 = dot_u8_i8_avx2(wu0, xv, ones16) - 12 * xb.sum_q;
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

}  // namespace seppia::models::detail

#endif
