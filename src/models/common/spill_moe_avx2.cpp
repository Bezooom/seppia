#include "models/common/spill_moe_host.h"

#include "core/convert.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace seppia::models::detail {
namespace {

constexpr std::size_t k_prefetch_ahead_bytes = 272;

inline float hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

inline void hsum4_ps(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float* dst) noexcept {
    const __m256 s01 = _mm256_hadd_ps(a0, a1);
    const __m256 s23 = _mm256_hadd_ps(a2, a3);
    const __m256 s0123 = _mm256_hadd_ps(s01, s23);
    const __m128 lo = _mm256_castps256_ps128(s0123);
    const __m128 hi = _mm256_extractf128_ps(s0123, 1);
    _mm_storeu_ps(dst, _mm_add_ps(lo, hi));
}

inline __m256 dot_mxfp4_block_nt1(const uint8_t* blk, __m128i lut, __m128i mask, __m256 x0,
                                  __m256 x1, __m256 x2, __m256 x3, __m256 acc) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
    const __m128i lo_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
    const __m128i hi_s8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
    const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_s8));
    const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_s8, 8)));
    const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_s8));
    const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_s8, 8)));
    const __m256 sc = _mm256_set1_ps(k_e8m0_half_lut[blk[0]]);
    __m256 b0 = _mm256_mul_ps(w0, x0);
    b0 = _mm256_fmadd_ps(w1, x1, b0);
    __m256 b1 = _mm256_mul_ps(w2, x2);
    b1 = _mm256_fmadd_ps(w3, x3, b1);
    return _mm256_fmadd_ps(_mm256_add_ps(b0, b1), sc, acc);
}

void matvec_avx2_nt1(const uint8_t* w_base, int row_begin, int row_end, int nblocks,
                     std::size_t row_bytes, const float* x_f32, float* y_out) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);

    int r = row_begin;
    for (; r + 3 < row_end; r += 4) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const uint8_t* w2 = w1 + row_bytes;
        const uint8_t* w3 = w2 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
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
            const __m256 x0 = _mm256_loadu_ps(xp);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            acc0 = dot_mxfp4_block_nt1(w0 + boff, lut, mask, x0, x1, x2, x3, acc0);
            acc1 = dot_mxfp4_block_nt1(w1 + boff, lut, mask, x0, x1, x2, x3, acc1);
            acc2 = dot_mxfp4_block_nt1(w2 + boff, lut, mask, x0, x1, x2, x3, acc2);
            acc3 = dot_mxfp4_block_nt1(w3 + boff, lut, mask, x0, x1, x2, x3, acc3);
        }
        hsum4_ps(acc0, acc1, acc2, acc3, y_out + (r - row_begin));
    }
    for (; r + 1 < row_end; r += 2) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m256 x0 = _mm256_loadu_ps(xp);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            acc0 = dot_mxfp4_block_nt1(w0 + boff, lut, mask, x0, x1, x2, x3, acc0);
            acc1 = dot_mxfp4_block_nt1(w1 + boff, lut, mask, x0, x1, x2, x3, acc1);
        }
        y_out[r - row_begin] = hsum_ps(acc0);
        y_out[r - row_begin + 1] = hsum_ps(acc1);
    }
    for (; r < row_end; ++r) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        __m256 acc0 = _mm256_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const float* xp = x_f32 + static_cast<std::size_t>(b) * k_mxfp4_qk;
            const __m256 x0 = _mm256_loadu_ps(xp);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            acc0 = dot_mxfp4_block_nt1(w0 + boff, lut, mask, x0, x1, x2, x3, acc0);
        }
        y_out[r - row_begin] = hsum_ps(acc0);
    }
}

template <int kSubNt>
void matvec_avx2_multi(const uint8_t* w_base, int row_begin, int row_end, int cols, int nblocks,
                       std::size_t row_bytes, const float* x_tile, float* y_tile,
                       int y_stride) noexcept {
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut));
    const __m128i mask = _mm_set1_epi8(0x0F);

    int r = row_begin;
    for (; r + 1 < row_end; r += 2) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        __m256 acc0[kSubNt];
        __m256 acc1[kSubNt];
        for (int dt = 0; dt < kSubNt; ++dt) {
            acc0[dt] = _mm256_setzero_ps();
            acc1[dt] = _mm256_setzero_ps();
        }
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const uint8_t* blk0 = w0 + boff;
            const uint8_t* blk1 = w1 + boff;
            const __m256 sc0 = _mm256_set1_ps(k_e8m0_half_lut[blk0[0]]);
            const __m256 sc1 = _mm256_set1_ps(k_e8m0_half_lut[blk1[0]]);
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
            const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 1));
            const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask));
            const __m128i hi0 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask));
            const __m128i lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask));
            const __m128i hi1 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask));
            const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;

            auto fma_quarter = [&](__m128i q0, __m128i q1, std::size_t q_off) noexcept {
                const __m256 wv0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), sc0);
                const __m256 wv1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), sc1);
                for (int dt = 0; dt < kSubNt; ++dt) {
                    const __m256 xv = _mm256_loadu_ps(
                        x_tile + static_cast<std::size_t>(dt) * cols + x_off + q_off);
                    acc0[dt] = _mm256_fmadd_ps(wv0, xv, acc0[dt]);
                    acc1[dt] = _mm256_fmadd_ps(wv1, xv, acc1[dt]);
                }
            };
            fma_quarter(lo0, lo1, 0);
            fma_quarter(_mm_srli_si128(lo0, 8), _mm_srli_si128(lo1, 8), 8);
            fma_quarter(hi0, hi1, 16);
            fma_quarter(_mm_srli_si128(hi0, 8), _mm_srli_si128(hi1, 8), 24);
        }
        const int lr = r - row_begin;
        for (int dt = 0; dt < kSubNt; ++dt) {
            y_tile[static_cast<std::size_t>(dt) * y_stride + lr] = hsum_ps(acc0[dt]);
            y_tile[static_cast<std::size_t>(dt) * y_stride + lr + 1] = hsum_ps(acc1[dt]);
        }
    }
    for (; r < row_end; ++r) {
        const uint8_t* w0 = w_base + static_cast<std::size_t>(r) * row_bytes;
        __m256 acc0[kSubNt];
        for (int dt = 0; dt < kSubNt; ++dt) acc0[dt] = _mm256_setzero_ps();
        for (int b = 0; b < nblocks; ++b) {
            const std::size_t boff = static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            _mm_prefetch(reinterpret_cast<const char*>(w0 + boff + k_prefetch_ahead_bytes),
                         _MM_HINT_T0);
            const uint8_t* blk0 = w0 + boff;
            const __m256 sc0 = _mm256_set1_ps(k_e8m0_half_lut[blk0[0]]);
            const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 1));
            const __m128i lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask));
            const __m128i hi0 =
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask));
            const std::size_t x_off = static_cast<std::size_t>(b) * k_mxfp4_qk;

            auto fma_quarter = [&](__m128i q0, std::size_t q_off) noexcept {
                const __m256 wv0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), sc0);
                for (int dt = 0; dt < kSubNt; ++dt) {
                    const __m256 xv = _mm256_loadu_ps(
                        x_tile + static_cast<std::size_t>(dt) * cols + x_off + q_off);
                    acc0[dt] = _mm256_fmadd_ps(wv0, xv, acc0[dt]);
                }
            };
            fma_quarter(lo0, 0);
            fma_quarter(_mm_srli_si128(lo0, 8), 8);
            fma_quarter(hi0, 16);
            fma_quarter(_mm_srli_si128(hi0, 8), 24);
        }
        const int lr = r - row_begin;
        for (int dt = 0; dt < kSubNt; ++dt) {
            y_tile[static_cast<std::size_t>(dt) * y_stride + lr] = hsum_ps(acc0[dt]);
        }
    }
}

inline __m256 round_bf16_avx2(__m256 x) noexcept {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i hi_mask = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m256i rounded = _mm256_and_si256(_mm256_add_epi32(u, bias), hi_mask);
    const __m256i qnan =
        _mm256_or_si256(_mm256_and_si256(u, hi_mask), _mm256_set1_epi32(0x00400000));
    return _mm256_castsi256_ps(_mm256_blendv_epi8(rounded, qnan, is_nan));
}

inline __m256 exp_avx2(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-87.3365f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    const __m256 xc = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), xc);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i exp_bits =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits));
    const __m256 ovf = _mm256_set1_ps(88.722839f);
    const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    res = _mm256_blendv_ps(res, inf, _mm256_cmp_ps(x, ovf, _CMP_GT_OQ));
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

inline __m256 tanh_avx2(__m256 x) noexcept {
    const __m256 hi = _mm256_set1_ps(7.90531110763549805f);
    const __m256 lo = _mm256_set1_ps(-7.90531110763549805f);
    const __m256 xc = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 x2 = _mm256_mul_ps(xc, xc);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(-2.76076847742355e-16f),
                               _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(x2, p, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(x2, p, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(x2, p, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(x2, p, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(x2, p, _mm256_set1_ps(4.89352455891786e-03f));
    p = _mm256_mul_ps(xc, p);

    __m256 q = _mm256_fmadd_ps(x2, _mm256_set1_ps(1.19825839466702e-06f),
                               _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(x2, q, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(x2, q, _mm256_set1_ps(4.89352518554385e-03f));
    const __m256 res = _mm256_div_ps(p, q);
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

inline __m256 eval_gated_vec(__m256 g_raw, __m256 u_raw, bool is_softcap, float swiglu_limit) noexcept {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 g_bf = round_bf16_avx2(g_raw);
    const __m256 u_bf = round_bf16_avx2(u_raw);
    if (is_softcap) {
        const __m256 sig =
            _mm256_div_ps(one, _mm256_add_ps(one, exp_avx2(_mm256_xor_ps(g_bf, sign_bit))));
        const __m256 tg =
            _mm256_mul_ps(tanh_avx2(_mm256_mul_ps(g_bf, _mm256_set1_ps(0.25f))), _mm256_set1_ps(4.0f));
        const __m256 tu =
            _mm256_mul_ps(tanh_avx2(_mm256_mul_ps(u_bf, _mm256_set1_ps(0.04f))), _mm256_set1_ps(25.0f));
        return round_bf16_avx2(_mm256_mul_ps(_mm256_mul_ps(tg, sig), tu));
    }
    __m256 g = g_bf;
    __m256 u = u_bf;
    if (swiglu_limit > 0.0f) {
        const __m256 vlim = _mm256_set1_ps(swiglu_limit);
        const __m256 vneg_lim = _mm256_set1_ps(-swiglu_limit);
        g = _mm256_min_ps(vlim, g_bf);
        u = _mm256_max_ps(vneg_lim, _mm256_min_ps(vlim, u_bf));
    }
    const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_avx2(_mm256_xor_ps(g, sign_bit))));
    return round_bf16_avx2(_mm256_mul_ps(_mm256_mul_ps(g, sig), u));
}

inline float round_bf16_scalar(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }

}  // namespace

void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    if (nt == 1) {
        matvec_avx2_nt1(w_base, row_begin, row_end, nblocks, row_bytes, x_f32, y_out);
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int sub_nt = std::min(4, nt - t0);
        const float* x_tile = x_f32 + static_cast<std::size_t>(t0) * cols;
        float* y_tile = y_out + static_cast<std::size_t>(t0) * y_stride;
        if (sub_nt == 1) {
            matvec_avx2_nt1(w_base, row_begin, row_end, nblocks, row_bytes, x_tile, y_tile);
        } else if (sub_nt == 2) {
            matvec_avx2_multi<2>(w_base, row_begin, row_end, cols, nblocks, row_bytes, x_tile,
                                 y_tile, y_stride);
        } else if (sub_nt == 3) {
            matvec_avx2_multi<3>(w_base, row_begin, row_end, cols, nblocks, row_bytes, x_tile,
                                 y_tile, y_stride);
        } else {
            matvec_avx2_multi<4>(w_base, row_begin, row_end, cols, nblocks, row_bytes, x_tile,
                                 y_tile, y_stride);
        }
    }
}

void eval_up_act_row_avx2(kernels::UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept {
    int c = 0;
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        const __m256 zero = _mm256_setzero_ps();
        const bool has_clamp = act_clamp > 0.0f;
        const __m256 vclamp = _mm256_set1_ps(act_clamp);
        const __m256 vinv_clamp = _mm256_set1_ps(has_clamp ? (1.0f / act_clamp) : 1.0f);
        for (; c + 8 <= count; c += 8) {
            const __m256 g = _mm256_loadu_ps(gate + c);
            const __m256 x = round_bf16_avx2(g);
            if (_mm256_movemask_ps(_mm256_cmp_ps(x, zero, _CMP_NLE_UQ)) == 0) {
                _mm256_storeu_ps(dst + c, zero);
                continue;
            }
            const __m256 t =
                has_clamp ? _mm256_mul_ps(vclamp, tanh_avx2(_mm256_mul_ps(x, vinv_clamp))) : x;
            const __m256 r = _mm256_max_ps(zero, t);
            const __m256 sq = _mm256_mul_ps(r, r);
            __m256 res = _mm256_and_ps(sq, _mm256_cmp_ps(x, zero, _CMP_GT_OQ));
            res = _mm256_blendv_ps(res, g, _mm256_cmp_ps(g, g, _CMP_UNORD_Q));
            _mm256_storeu_ps(dst + c, round_bf16_avx2(res));
        }
        for (; c < count; ++c) {
            dst[c] = round_bf16_scalar(
                eval_up_act_host(mode, gate[c], 0.0f, swiglu_limit, act_clamp));
        }
        return;
    }

    const bool is_softcap = (mode == kernels::UpActMode::gated_interleaved_softcap ||
                             mode == kernels::UpActMode::gated_split_softcap);
    const bool is_interleaved = (mode == kernels::UpActMode::gated_interleaved ||
                                 mode == kernels::UpActMode::gated_interleaved_softcap);
    if (is_interleaved) {
        for (; c + 8 <= count; c += 8) {
            const __m256 a = _mm256_loadu_ps(gate + static_cast<std::size_t>(2 * c));
            const __m256 b = _mm256_loadu_ps(gate + static_cast<std::size_t>(2 * c + 8));
            const __m256 g_shuf = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
            const __m256 u_shuf = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
            const __m256 g = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(g_shuf), _MM_SHUFFLE(3, 1, 2, 0)));
            const __m256 u = _mm256_castpd_ps(
                _mm256_permute4x64_pd(_mm256_castps_pd(u_shuf), _MM_SHUFFLE(3, 1, 2, 0)));
            _mm256_storeu_ps(dst + c, eval_gated_vec(g, u, is_softcap, swiglu_limit));
        }
        for (; c < count; ++c) {
            dst[c] = round_bf16_scalar(eval_up_act_host(
                mode, gate[2 * c], gate[2 * c + 1], swiglu_limit, act_clamp));
        }
        return;
    }

    for (; c + 8 <= count; c += 8) {
        const __m256 g = _mm256_loadu_ps(gate + c);
        const __m256 u = _mm256_loadu_ps(up + c);
        _mm256_storeu_ps(dst + c, eval_gated_vec(g, u, is_softcap, swiglu_limit));
    }
    for (; c < count; ++c) {
        dst[c] = round_bf16_scalar(eval_up_act_host(mode, gate[c], up[c], swiglu_limit, act_clamp));
    }
}

}  // namespace seppia::models::detail

#endif
