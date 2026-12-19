#include "models/common/spill_moe_host.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace seppia::models::detail {
namespace {

constexpr std::size_t k_prefetch_ahead_bytes = 272;

alignas(64) constexpr uint16_t k_e2m1_bf16_lut[32] = {
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u,
};

inline __m512 dot_mxfp4_block_avx512_nt1(const uint8_t* blk, __m128i lut, __m128i mask, __m512 x_lo,
                                         __m512 x_hi, __m512 acc) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
    const __m128i hi_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_s8));
    const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_s8));
    const __m512 sc = _mm512_set1_ps(k_e8m0_half_lut[blk[0]]);
    const __m512 prod = _mm512_fmadd_ps(w_hi, x_hi, _mm512_mul_ps(w_lo, x_lo));
    return _mm512_fmadd_ps(prod, sc, acc);
}

void matvec_avx512_f32_nt1(const uint8_t* w_base, int row_begin, int row_end, int nblocks,
                           std::size_t row_bytes, const float* x_f32, float* y_out) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const uint8_t* w2 = w1 + row_bytes;
        const uint8_t* w3 = w2 + row_bytes;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m512 x_lo = _mm512_loadu_ps(xp);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            acc0 = dot_mxfp4_block_avx512_nt1(w0 + boff, lut, mask, x_lo, x_hi, acc0);
            acc1 = dot_mxfp4_block_avx512_nt1(w1 + boff, lut, mask, x_lo, x_hi, acc1);
            acc2 = dot_mxfp4_block_avx512_nt1(w2 + boff, lut, mask, x_lo, x_hi, acc2);
            acc3 = dot_mxfp4_block_avx512_nt1(w3 + boff, lut, mask, x_lo, x_hi, acc3);
        }
        const int lr = r - row_begin;
        y_out[lr] = _mm512_reduce_add_ps(acc0);
        y_out[lr + 1] = _mm512_reduce_add_ps(acc1);
        y_out[lr + 2] = _mm512_reduce_add_ps(acc2);
        y_out[lr + 3] = _mm512_reduce_add_ps(acc3);
    }
    for (; r < row_end; ++r) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        __m512 acc0 = _mm512_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m512 x_lo = _mm512_loadu_ps(xp);
            const __m512 x_hi = _mm512_loadu_ps(xp + 16);
            acc0 = dot_mxfp4_block_avx512_nt1(w0 + boff, lut, mask, x_lo, x_hi, acc0);
        }
        y_out[r - row_begin] = _mm512_reduce_add_ps(acc0);
    }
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
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const uint8_t* blk1 = w1 + boff;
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
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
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

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    if (nt == 1) {
        matvec_avx512_f32_nt1(w_base, row_begin, row_end, nblocks, row_bytes, x_f32, y_out);
        return;
    }
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);

    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        if (sub_nt == 1) {
            matvec_avx512_f32_nt1(w_base, row_begin, row_end, nblocks, row_bytes,
                                  x_f32 + static_cast<std::size_t>(t0) * cols,
                                  y_out + static_cast<std::size_t>(t0) * y_stride);
            continue;
        }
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
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const uint8_t* blk1 = w1 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_half_lut[blk0[0]]);
                const __m512 sc1 = _mm512_set1_ps(k_e8m0_half_lut[blk1[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
                const __m512 w0_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask)))),
                    sc0);
                const __m512 w0_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask)))),
                    sc0);
                const __m512 w1_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask)))),
                    sc1);
                const __m512 w1_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask)))),
                    sc1);
                const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xp = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    const __m512 x_lo = _mm512_loadu_ps(xp);
                    const __m512 x_hi = _mm512_loadu_ps(xp + 16);
                    acc0[dt] = _mm512_fmadd_ps(w0_lo, x_lo, acc0[dt]);
                    acc0[dt] = _mm512_fmadd_ps(w0_hi, x_hi, acc0[dt]);
                    acc1[dt] = _mm512_fmadd_ps(w1_lo, x_lo, acc1[dt]);
                    acc1[dt] = _mm512_fmadd_ps(w1_hi, x_hi, acc1[dt]);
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
                const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                             _MM_HINT_T0);
                const uint8_t* blk0 = w0 + boff;
                const __m512 sc0 = _mm512_set1_ps(k_e8m0_half_lut[blk0[0]]);
                const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
                const __m512 w0_lo = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask)))),
                    sc0);
                const __m512 w0_hi = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask)))),
                    sc0);
                const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xp = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    acc0[dt] = _mm512_fmadd_ps(w0_lo, _mm512_loadu_ps(xp), acc0[dt]);
                    acc0[dt] = _mm512_fmadd_ps(w0_hi, _mm512_loadu_ps(xp + 16), acc0[dt]);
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

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_avx512_bf16_impl(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

}  // namespace seppia::models::detail

#endif
