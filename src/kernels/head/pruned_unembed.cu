#include "kernels/head/pruned_unembed.h"

#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/common/atomic.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/s8tc_tiles.cuh"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::head::pruned {
namespace {

constexpr int k_seed_top = 16;
constexpr int k_seed_topk_pool = 128;
constexpr float k_step_opt3 = 0.586f;
constexpr float k_bound_eps = 2e-3f;
constexpr float k_rad_pad = 1.0002f;
constexpr float k_err_rel_pad = 2e-4f;
constexpr float k_softcap_safe_ratio = 8.3f;
constexpr int32_t k_b16_max = 65535;
constexpr int32_t k_s8_qmax = 16319;

struct alignas(256) ScratchHeader {
    uint4 b_planes[k_max_batch_rows * k_max_k_tiles * 32];
    float h_norm[k_max_batch_rows];
    float h_hat_norm[k_max_batch_rows];
    float h_err_eps[k_max_batch_rows];
    float h_delta[k_max_batch_rows];
    float mu_dot_h[k_max_batch_rows];
    float thresh_raw[k_max_batch_rows];
    int32_t h_sum_q[k_max_batch_rows];
    unsigned long long best_packed[k_max_batch_rows];
    float cta_cand_est[k_max_batch_rows][k_max_ctas];
    int32_t cta_cand_row[k_max_batch_rows][k_max_ctas];
    float seed_topk_vals[k_max_batch_rows][k_max_top_k];
    int32_t seed_topk_ids[k_max_batch_rows][k_max_top_k];
    uint32_t surv2_count;
    uint32_t surv3_count;
    uint32_t surv4_count;
    uint32_t done_ctas;
};
static_assert(sizeof(ScratchHeader) <= k_header_bytes);
static_assert(sizeof(ScratchHeader::b_planes) ==
              static_cast<std::size_t>(k_max_batch_rows / 4) * k_max_k_tiles * 8 * 32 *
                  sizeof(uint2));

struct ScratchView {
    ScratchHeader* hdr;
    float* est;
    int32_t* surv2_rows;
    int32_t* surv3_rows;
    int32_t* surv4_rows;
    uint32_t* surv2_masks;
    uint32_t* surv3_masks;
    uint32_t* surv4_masks;
    float* topk_vals_stage;
    int32_t* topk_ids_stage;
};

ScratchView bind_view(const Workspace& ws, int max_m, int rows) {
    auto* p = static_cast<uint8_t*>(ws.scratch);
    const std::size_t v = static_cast<std::size_t>(rows);
    ScratchView sv{};
    sv.hdr = reinterpret_cast<ScratchHeader*>(p);
    p += k_header_bytes;
    sv.est = reinterpret_cast<float*>(p);
    p += math::align_up(static_cast<std::size_t>(max_m) * v * sizeof(float), k_align_bytes);
    sv.surv2_rows = reinterpret_cast<int32_t*>(p);
    sv.surv3_rows = sv.surv2_rows + v;
    sv.surv4_rows = sv.surv3_rows + v;
    p += math::align_up(3 * v * sizeof(int32_t), k_align_bytes);
    sv.surv2_masks = reinterpret_cast<uint32_t*>(p);
    sv.surv3_masks = sv.surv2_masks + v;
    sv.surv4_masks = sv.surv3_masks + v;
    p += math::align_up(3 * v * sizeof(uint32_t), k_align_bytes);
    const std::size_t topk_elems = static_cast<std::size_t>(max_m) * k_max_ctas * k_max_top_k;
    sv.topk_vals_stage = reinterpret_cast<float*>(p);
    p += math::align_up(topk_elems * sizeof(float), k_align_bytes);
    sv.topk_ids_stage = reinterpret_cast<int32_t*>(p);
    return sv;
}

// d[0..3] = 2x2 s32 popc(a^b) per lane (rows g, g+8; cols 2*t, 2*t+1); a=4x32b, b=2x32b.
__device__ __forceinline__ void mma_m16n8k256_b1_xor(int32_t (&d)[4], const uint32_t (&a)[4],
                                                     uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// mma.m16n8k32 lane map: d[0..3] = (g, g+8) x (2*t, 2*t+1); a=4x(4xs8), b=2x(4xs8).
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t unpack_4bits_to_s8x4(uint32_t word, int shift) {
    return (((word >> shift) & 0xFu) * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ uint32_t pack_s8x4(int q0, int q1, int q2, int q3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ float finish_s8_dot(int32_t acc_hi, int32_t acc_lo, int32_t sum_q,
                                               float delta) {
    return delta * static_cast<float>(2 * (128 * acc_hi + acc_lo) - sum_q);
}

template <int k_b_lanes>
__device__ __forceinline__ void mma_s8_plane_accum(int32_t (&acc)[4], const uint32_t (&w)[4],
                                                   const uint2 (&b_tile)[8][k_b_lanes], int lane) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int sh = s * 4;
        const uint32_t a[4] = {
            unpack_4bits_to_s8x4(w[0], sh),
            unpack_4bits_to_s8x4(w[1], sh),
            unpack_4bits_to_s8x4(w[2], sh),
            unpack_4bits_to_s8x4(w[3], sh),
        };
        const uint2 bp = (lane < k_b_lanes) ? b_tile[s][lane] : make_uint2(0u, 0u);
        mma_m16n8k32_s8(acc, a, bp.x, bp.y);
    }
}

template <int k_b_lanes>
__device__ __forceinline__ void mma_s8_plane_accum_gmem(int32_t (&acc)[4], const uint32_t (&w)[4],
                                                        const uint2* __restrict__ b_tile,
                                                        int lane) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int sh = s * 4;
        const uint32_t a[4] = {
            unpack_4bits_to_s8x4(w[0], sh),
            unpack_4bits_to_s8x4(w[1], sh),
            unpack_4bits_to_s8x4(w[2], sh),
            unpack_4bits_to_s8x4(w[3], sh),
        };
        const uint2 bp = (lane < k_b_lanes) ? b_tile[s * 32 + lane] : make_uint2(0u, 0u);
        mma_m16n8k32_s8(acc, a, bp.x, bp.y);
    }
}

template <int k_b_lanes>
__device__ __forceinline__ void mma_s8_plane_accum_3planes_gmem(
    int32_t (&c0)[4], int32_t (&c1)[4], int32_t (&c2)[4], const uint32_t (&w0)[4],
    const uint32_t (&w1)[4], const uint32_t (&w2)[4], const uint2* __restrict__ b_tile, int lane) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int sh = s * 4;
        const uint2 bp = (lane < k_b_lanes) ? b_tile[s * 32 + lane] : make_uint2(0u, 0u);
        const uint32_t a0[4] = {
            unpack_4bits_to_s8x4(w0[0], sh),
            unpack_4bits_to_s8x4(w0[1], sh),
            unpack_4bits_to_s8x4(w0[2], sh),
            unpack_4bits_to_s8x4(w0[3], sh),
        };
        mma_m16n8k32_s8(c0, a0, bp.x, bp.y);
        const uint32_t a1[4] = {
            unpack_4bits_to_s8x4(w1[0], sh),
            unpack_4bits_to_s8x4(w1[1], sh),
            unpack_4bits_to_s8x4(w1[2], sh),
            unpack_4bits_to_s8x4(w1[3], sh),
        };
        mma_m16n8k32_s8(c1, a1, bp.x, bp.y);
        const uint32_t a2[4] = {
            unpack_4bits_to_s8x4(w2[0], sh),
            unpack_4bits_to_s8x4(w2[1], sh),
            unpack_4bits_to_s8x4(w2[2], sh),
            unpack_4bits_to_s8x4(w2[3], sh),
        };
        mma_m16n8k32_s8(c2, a2, bp.x, bp.y);
    }
}

__device__ __forceinline__ uint2 ld_u2_stream(const uint2* ptr, uint64_t pol) {
    return l2::ld_stream_u2<l2::Evict::first>(ptr, pol);
}

__device__ __forceinline__ uint32_t pack_f16x2_ru(float a, float b) {
    const uint16_t ha = (a > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(a));
    const uint16_t hb = (b > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

__device__ __forceinline__ float normalize_zero(float v) { return (v == 0.0f) ? 0.0f : v; }

__device__ __forceinline__ float apply_softcap(float v, float softcap) {
    if (softcap > 0.0f) {
        const float r = tanhf(round_bf16(v) / softcap) * softcap;
        return (r == 0.0f) ? 0.0f : r;
    }
    return normalize_zero(v);
}

__device__ __forceinline__ float bf16_prev(float x) {
    const uint16_t b = f32_to_bf16_bits(x);
    if ((b & 0x7FFFu) == 0u) return -__uint_as_float(0x00800000u);
    const uint16_t prev =
        (b & 0x8000u) ? static_cast<uint16_t>(b + 1u) : static_cast<uint16_t>(b - 1u);
    return bf16_bits_to_f32(prev);
}

__device__ __forceinline__ int32_t fold_b16_lane(const int32_t (&lo)[4], const int32_t (&hi)[4],
                                                 int base, int t) {
    return (lo[base] << (2 * t)) + (lo[base + 1] << (2 * t + 1)) +
           (hi[base] << (2 * t + 8)) + (hi[base + 1] << (2 * t + 9));
}

template <int H>
__device__ __forceinline__ float finish_b16_dot(int32_t v, float delta, int h_rt = H) {
    const int32_t bias = ((H > 0) ? H : h_rt) * k_b16_max;
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return delta * static_cast<float>(bias - 2 * v);
}

__device__ __forceinline__ void mma_b16_accum(const uint32_t (&a)[4], uint4 bp, int t,
                                              int32_t& acc_a, int32_t& acc_b) {
    int32_t dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
    mma_m16n8k256_b1_xor(dlo, a, bp.x, bp.y);
    mma_m16n8k256_b1_xor(dhi, a, bp.z, bp.w);
    acc_a += fold_b16_lane(dlo, dhi, 0, t);
    acc_b += fold_b16_lane(dlo, dhi, 2, t);
}

template <weights::DenseFormat Fmt>
__device__ __forceinline__ void decode_s8tc_4(const void* __restrict__ tile_ptr, int r_in_tile,
                                              int gth, int hi16, float (&out)[4]) {
    const int gid = r_in_tile & 7;
    const int is_hi_row = r_in_tile >> 3;
    const int lane = gid * 4 + gth;

    uint32_t word = 0u;
    float dw = 0.0f;
    float dm = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ4_0*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        word = static_cast<uint32_t>(
            __vsub4(static_cast<int>((hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu), 0x08080808));
        dw = __half2float(__ldg(&t->d[r_in_tile]));
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ5_0*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        const int sh = 4 - (is_hi_row * 2 + hi16);
        word = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu) |
                             ((q32 << sh) & 0x10101010u)),
            0x10101010));
        dw = __half2float(__ldg(&t->d[r_in_tile]));
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ8_0*>(tile_ptr);
        const auto* q_words = reinterpret_cast<const uint32_t*>(&t->q[lane]);
        word = __ldg(q_words + hi16 * 2 + is_hi_row);
        dw = __half2float(__ldg(&t->d[r_in_tile]));
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ3_K*>(tile_ptr);
        const uint32_t ql = __ldg(&t->ql[lane]);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        const int idx = (is_hi_row ? 2 : 0) + (hi16 ? 1 : 0);
        const uint32_t lo2 = (ql >> (idx * 2)) & 0x03030303u;
        const uint32_t hi1 =
            ((idx <= 2) ? (q32 << (2 - idx)) : (q32 >> 1)) & 0x04040404u;
        word = ((lo2 | hi1) + 0x7C7C7C7Cu) ^ 0x80808080u;
        const float2 f = __half22float2(__ldg(&t->sc[r_in_tile]));
        dw = hi16 ? f.y : f.x;
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ4_K*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        word = (hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu;
        const float2 f = __half22float2(__ldg(&t->dm[r_in_tile]));
        dw = f.x;
        dm = f.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ5_K*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        const int sh = 4 - (is_hi_row * 2 + hi16);
        word = ((hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu) | ((q32 << sh) & 0x10101010u);
        const float2 f = __half22float2(__ldg(&t->dm[r_in_tile]));
        dw = f.x;
        dm = f.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const dense::detail::S8tcTileQ6_K*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        const uint32_t qh = __ldg(&t->qh[lane]) >> (is_hi_row ? 4 : 0);
        const uint32_t w6 = hi16 ? (((ql >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u))
                                 : ((ql & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
        word = static_cast<uint32_t>(__vsub4(static_cast<int>(w6), 0x20202020));
        const float2 f = __half22float2(__ldg(&t->sc[r_in_tile]));
        dw = hi16 ? f.y : f.x;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const dense::detail::S8tcTileIQ4_NL*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        word = static_cast<uint32_t>(
            iq4nl_decode4_nibbles((hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu));
        dw = __half2float(__ldg(&t->d[r_in_tile]));
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const dense::detail::S8tcTileIQ4_XS*>(tile_ptr);
        const uint32_t ql = is_hi_row ? __ldg(&t->ql[lane].y) : __ldg(&t->ql[lane].x);
        word = static_cast<uint32_t>(
            iq4nl_decode4_nibbles((hi16 ? (ql >> 4) : ql) & 0x0F0F0F0Fu));
        dw = __ldg(&t->d[r_in_tile]);
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::q5_k) {
            const int b = static_cast<int>((word >> (j * 8)) & 0xFFu);
            out[j] = fmaf(dw, static_cast<float>(b), -dm);
        } else {
            const int8_t b = static_cast<int8_t>((word >> (j * 8)) & 0xFFu);
            out[j] = dw * static_cast<float>(b);
        }
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
struct RowDecoder;

template <weights::DenseFormat Fmt>
struct RowDecoder<Fmt, weights::DenseLayout::row_major> {
    using Tile = dense::WeightTile<Fmt>;

    __device__ __forceinline__ static float row_scale(const weights::Dense& w, int row) {
        return Tile::load_row_scale(w, row);
    }

    __device__ __forceinline__ static void decode8(const weights::Dense& w, int row, int q8,
                                                   float (&out)[8]) {
        const int col = q8 << 3;
        const typename Tile::BlockState st = Tile::load_block(w, row, col / Tile::k_block_k);
        Tile::decode8_f32(st, col % Tile::k_block_k, out);
    }
};

template <weights::DenseFormat Fmt>
struct RowDecoder<Fmt, weights::DenseLayout::s8tc_16x32> {
    __device__ __forceinline__ static float row_scale(const weights::Dense&, int) { return 1.0f; }

    __device__ __forceinline__ static void decode8(const weights::Dense& w, int row, int q8,
                                                   float (&out)[8]) {
        constexpr std::size_t k_tb = dense::detail::s8tc_tile_bytes_ct<Fmt>();
        const int nblks = w.cols >> 5;
        const int r_in_tile = row & 15;
        const int blk = q8 >> 2;
        const int sub = q8 & 3;
        const int hi16 = sub >> 1;
        const int gth0 = (sub & 1) << 1;
        const uint8_t* tile = static_cast<const uint8_t*>(w.data) +
                              (static_cast<std::size_t>(row >> 4) * nblks + blk) * k_tb;
        float lo[4], hi[4];
        decode_s8tc_4<Fmt>(tile, r_in_tile, gth0, hi16, lo);
        decode_s8tc_4<Fmt>(tile, r_in_tile, gth0 + 1, hi16, hi);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = lo[i];
            out[i + 4] = hi[i];
        }
    }
};

__device__ __forceinline__ float dot_wf8_bf16x8(const float (&wf)[8], uint4 xv, float acc) {
    acc = fmaf(wf[0], bf16_lo_to_f32(xv.x), acc);
    acc = fmaf(wf[1], bf16_hi_to_f32(xv.x), acc);
    acc = fmaf(wf[2], bf16_lo_to_f32(xv.y), acc);
    acc = fmaf(wf[3], bf16_hi_to_f32(xv.y), acc);
    acc = fmaf(wf[4], bf16_lo_to_f32(xv.z), acc);
    acc = fmaf(wf[5], bf16_hi_to_f32(xv.z), acc);
    acc = fmaf(wf[6], bf16_lo_to_f32(xv.w), acc);
    acc = fmaf(wf[7], bf16_hi_to_f32(xv.w), acc);
    return acc;
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout, int k_stride>
__device__ __forceinline__ void exact_dot_partial_multi(const weights::Dense& w, int row,
                                                        const __nv_bfloat16* __restrict__ x_bf16,
                                                        uint32_t mask, int gl,
                                                        float (&acc)[k_max_rows]) {
#pragma unroll
    for (int m = 0; m < k_max_rows; ++m) acc[m] = 0.0f;
    const auto* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    const int h_u4 = w.cols >> 3;
    if constexpr (Layout == weights::DenseLayout::row_major &&
                  (Fmt == weights::DenseFormat::int8 || Fmt == weights::DenseFormat::fp8)) {
        const int h_u16 = w.cols >> 4;
        const auto* w_row =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.data) +
                                           static_cast<std::size_t>(row) * w.cols);
#pragma unroll 1
        for (int q16 = gl; q16 < h_u16; q16 += k_stride) {
            const typename dense::WeightTile<Fmt>::BlockState st{__ldg(w_row + q16)};
            float wf[8];
            dense::WeightTile<Fmt>::decode8_f32(st, 0, wf);
#pragma unroll
            for (int m = 0; m < k_max_rows; ++m) {
                if ((mask & (1u << m)) != 0u) {
                    acc[m] = dot_wf8_bf16x8(
                        wf, x4_base[static_cast<std::size_t>(m) * h_u4 + 2 * q16], acc[m]);
                }
            }
            dense::WeightTile<Fmt>::decode8_f32(st, 8, wf);
#pragma unroll
            for (int m = 0; m < k_max_rows; ++m) {
                if ((mask & (1u << m)) != 0u) {
                    acc[m] = dot_wf8_bf16x8(
                        wf, x4_base[static_cast<std::size_t>(m) * h_u4 + 2 * q16 + 1], acc[m]);
                }
            }
        }
    } else {
#pragma unroll 1
        for (int q = gl; q < h_u4; q += k_stride) {
            float wf[8];
            RowDecoder<Fmt, Layout>::decode8(w, row, q, wf);
#pragma unroll
            for (int m = 0; m < k_max_rows; ++m) {
                if ((mask & (1u << m)) != 0u) {
                    acc[m] = dot_wf8_bf16x8(wf, x4_base[static_cast<std::size_t>(m) * h_u4 + q],
                                            acc[m]);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__device__ __forceinline__ void exact_dot_warp_compact8(
    const weights::Dense& w, int row, const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ am, int nm, int lane, float (&acc)[k_max_rows]) {
#pragma unroll
    for (int j = 0; j < k_max_rows; ++j) acc[j] = 0.0f;
    const auto* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    const int h_u4 = w.cols >> 3;
    if constexpr (Layout == weights::DenseLayout::row_major &&
                  (Fmt == weights::DenseFormat::int8 || Fmt == weights::DenseFormat::fp8)) {
        const int h_u16 = w.cols >> 4;
        const auto* w_row =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.data) +
                                           static_cast<std::size_t>(row) * w.cols);
#pragma unroll 1
        for (int q16 = lane; q16 < h_u16; q16 += 32) {
            const typename dense::WeightTile<Fmt>::BlockState st{__ldg(w_row + q16)};
            float wf[8];
            dense::WeightTile<Fmt>::decode8_f32(st, 0, wf);
#pragma unroll
            for (int j = 0; j < k_max_rows; ++j) {
                if (j < nm) {
                    acc[j] = dot_wf8_bf16x8(
                        wf, x4_base[static_cast<std::size_t>(am[j]) * h_u4 + 2 * q16], acc[j]);
                }
            }
            dense::WeightTile<Fmt>::decode8_f32(st, 8, wf);
#pragma unroll
            for (int j = 0; j < k_max_rows; ++j) {
                if (j < nm) {
                    acc[j] = dot_wf8_bf16x8(
                        wf, x4_base[static_cast<std::size_t>(am[j]) * h_u4 + 2 * q16 + 1], acc[j]);
                }
            }
        }
    } else {
#pragma unroll 1
        for (int q = lane; q < h_u4; q += 32) {
            float wf[8];
            RowDecoder<Fmt, Layout>::decode8(w, row, q, wf);
#pragma unroll
            for (int j = 0; j < k_max_rows; ++j) {
                if (j < nm) {
                    acc[j] = dot_wf8_bf16x8(
                        wf, x4_base[static_cast<std::size_t>(am[j]) * h_u4 + q], acc[j]);
                }
            }
        }
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__device__ __forceinline__ void exact_dot_warp_wide(
    const weights::Dense& w, int row, const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ am, int nm, int lane, float* __restrict__ s_acc_w) {
    if (lane < nm) s_acc_w[lane] = 0.0f;
    __syncwarp();
    const auto* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    const int h_u4 = w.cols >> 3;
    if constexpr (Layout == weights::DenseLayout::row_major &&
                  (Fmt == weights::DenseFormat::int8 || Fmt == weights::DenseFormat::fp8)) {
        const int h_u16 = w.cols >> 4;
        const auto* w_row =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.data) +
                                           static_cast<std::size_t>(row) * w.cols);
#pragma unroll 1
        for (int q16_base = 0; q16_base < h_u16; q16_base += 32) {
            const int q16 = q16_base + lane;
            const bool valid = (q16 < h_u16);
            float wf0[8], wf1[8];
            if (valid) {
                const typename dense::WeightTile<Fmt>::BlockState st{__ldg(w_row + q16)};
                dense::WeightTile<Fmt>::decode8_f32(st, 0, wf0);
                dense::WeightTile<Fmt>::decode8_f32(st, 8, wf1);
            }
            for (int j = 0; j < nm; ++j) {
                float d = 0.0f;
                if (valid) {
                    const std::size_t row_off = static_cast<std::size_t>(am[j]) * h_u4 + 2 * q16;
                    d = dot_wf8_bf16x8(wf0, x4_base[row_off], 0.0f);
                    d = dot_wf8_bf16x8(wf1, x4_base[row_off + 1], d);
                }
                const float sum = group_reduce_sum<32>(d);
                if (lane == 0) s_acc_w[j] += sum;
            }
        }
    } else {
#pragma unroll 1
        for (int q_base = 0; q_base < h_u4; q_base += 32) {
            const int q = q_base + lane;
            const bool valid = (q < h_u4);
            float wf[8];
            if (valid) RowDecoder<Fmt, Layout>::decode8(w, row, q, wf);
            for (int j = 0; j < nm; ++j) {
                const float d =
                    valid ? dot_wf8_bf16x8(wf, x4_base[static_cast<std::size_t>(am[j]) * h_u4 + q],
                                           0.0f)
                          : 0.0f;
                const float sum = group_reduce_sum<32>(d);
                if (lane == 0) s_acc_w[j] += sum;
            }
        }
    }
    __syncwarp();
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout, int k_stride>
__device__ __forceinline__ float exact_dot_partial(const weights::Dense& w, int row,
                                                   const __nv_bfloat16* __restrict__ x_m, int gl) {
    const auto* x4 = reinterpret_cast<const uint4*>(x_m);
    const int total_q = w.cols >> 3;
    float acc = 0.0f;
    if constexpr (Layout == weights::DenseLayout::row_major &&
                  (Fmt == weights::DenseFormat::int8 || Fmt == weights::DenseFormat::fp8)) {
        const int total_q16 = w.cols >> 4;
        const auto* w_row =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(w.data) +
                                           static_cast<std::size_t>(row) * w.cols);
#pragma unroll 2
        for (int q16 = gl; q16 < total_q16; q16 += k_stride) {
            const typename dense::WeightTile<Fmt>::BlockState st{__ldg(w_row + q16)};
            const uint4 xv0 = x4[2 * q16];
            const uint4 xv1 = x4[2 * q16 + 1];
            float wf[8];
            dense::WeightTile<Fmt>::decode8_f32(st, 0, wf);
            acc = dot_wf8_bf16x8(wf, xv0, acc);
            dense::WeightTile<Fmt>::decode8_f32(st, 8, wf);
            acc = dot_wf8_bf16x8(wf, xv1, acc);
        }
    } else {
#pragma unroll 1
        for (int q = gl; q < total_q; q += k_stride) {
            float wf[8];
            RowDecoder<Fmt, Layout>::decode8(w, row, q, wf);
            acc = dot_wf8_bf16x8(wf, x4[q], acc);
        }
    }
    return acc;
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(256)
accum_mean_kernel(weights::Dense w, double* __restrict__ mu_acc) {
    __shared__ float blk_sum[k_max_hidden];
    const int cols = w.cols;
    const int cols8 = cols >> 3;
    for (int j = threadIdx.x; j < cols; j += 256) blk_sum[j] = 0.0f;
    __syncthreads();

    const int r_start = (w.rows * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
    const int r_end = (w.rows * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);

    for (int r = r_start; r < r_end; ++r) {
        const float sc = RowDecoder<Fmt, Layout>::row_scale(w, r);
        for (int q = threadIdx.x; q < cols8; q += 256) {
            float wf[8];
            RowDecoder<Fmt, Layout>::decode8(w, r, q, wf);
#pragma unroll
            for (int j = 0; j < 8; ++j) blk_sum[q * 8 + j] += wf[j] * sc;
        }
    }
    __syncthreads();

    for (int j = threadIdx.x; j < cols; j += 256) {
        atomicAdd(&mu_acc[j], static_cast<double>(blk_sum[j]));
    }
}

__global__ void __launch_bounds__(256)
finalize_mean_kernel(const double* __restrict__ mu_acc, int rows, int cols,
                     float* __restrict__ mu) {
    const double inv = 1.0 / static_cast<double>(rows);
    for (int j = threadIdx.x; j < cols; j += 256) {
        mu[j] = static_cast<float>(mu_acc[j] * inv);
    }
}

__device__ __forceinline__ void solve_ols2(int cols, double g01, double rhs0, double rhs1,
                                           float& a0, float& a1) {
    const double nd = static_cast<double>(cols);
    const double det = nd * nd - g01 * g01;
    if (det > 1e-3 * nd * nd) {
        const double inv = 1.0 / det;
        a0 = static_cast<float>((nd * rhs0 - g01 * rhs1) * inv);
        a1 = static_cast<float>((nd * rhs1 - g01 * rhs0) * inv);
    } else {
        a0 = static_cast<float>(rhs0 / nd);
        a1 = 0.0f;
    }
}

__device__ __forceinline__ void solve_ols3(int cols, double g01, double g02, double g12,
                                           double rhs0, double rhs1, double rhs2, float& a0,
                                           float& a1, float& a2) {
    const double nd = static_cast<double>(cols);
    const double c00 = nd * nd - g12 * g12;
    const double c01 = g02 * g12 - g01 * nd;
    const double c02 = g01 * g12 - g02 * nd;
    const double det = nd * c00 + g01 * c01 + g02 * c02;
    if (fabs(det) > 1e-3 * nd * nd * nd) {
        const double inv = 1.0 / det;
        const double c11 = nd * nd - g02 * g02;
        const double c12 = g01 * g02 - g12 * nd;
        const double c22 = nd * nd - g01 * g01;
        a0 = static_cast<float>((c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv);
        a1 = static_cast<float>((c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv);
        a2 = static_cast<float>((c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv);
    } else {
        solve_ols2(cols, g01, rhs0, rhs1, a0, a1);
        a2 = 0.0f;
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(128, 2)
build_index_kernel(weights::Dense w, const float* __restrict__ mu, uint32_t* __restrict__ plane01,
                   uint2* __restrict__ plane2, uint2* __restrict__ plane3,
                   float2* __restrict__ meta01, float* __restrict__ meta2,
                   uint32_t* __restrict__ r2_w, uint32_t* __restrict__ r3_w,
                   float4* __restrict__ meta3) {
    const int cols = w.cols;
    const int cols8 = cols >> 3;
    const int htiles = cols >> 8;
    const int hwords = cols >> 5;
    __shared__ float tile_v[4][256];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int r_base = tile_idx * 16;
    float* tv = tile_v[warp];

    for (int sub = 0; sub < 4; ++sub) {
        const int local_r = sub * 4 + warp;
        const int r = r_base + local_r;
        const int g = local_r & 7;
        const int is_rb = local_r >> 3;
        uint32_t* tile_p01 = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 256);

        if (r >= w.rows) {
            if (lane == 0) {
                for (int k = 0; k < hwords; ++k) {
                    const int kt = k >> 3;
                    const int w_in = k & 7;
                    const int t = w_in & 3;
                    const int is_hi = w_in >> 2;
                    const int comp = is_hi * 2 + is_rb;
                    const int m_lane = g * 4 + t;
                    tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + comp] = 0u;
                    tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + comp] = 0u;
                }
            }
        } else {
            const float scale = RowDecoder<Fmt, Layout>::row_scale(w, r);
            float sum_sq = 0.0f;
            for (int q = lane; q < cols8; q += 32) {
                float wf[8];
                RowDecoder<Fmt, Layout>::decode8(w, r, q, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = wf[j] * scale - __ldg(mu + q * 8 + j);
                    sum_sq = fmaf(v, v, sum_sq);
                }
            }

            const float w_sq = warp_reduce_sum(sum_sq);
            const float w_norm = sqrtf(w_sq);
            const float rms = w_norm * (1.0f / sqrtf(static_cast<float>(cols)));
            const float step = k_step_opt3 * rms;
            const float inv_step = (step > 1e-12f) ? (1.0f / step) : 0.0f;

            float g01_f = 0.0f, g02_f = 0.0f, g12_f = 0.0f;
            float rhs0_f = 0.0f, rhs1_f = 0.0f, rhs2_f = 0.0f;
            uint2* p2_row = plane2 + static_cast<std::size_t>(r) * (htiles * 4);

            auto quant_u = [&](float v) {
                int q = static_cast<int>(fabsf(v) * inv_step);
                if (q > 3) q = 3;
                return (v < 0.0f) ? (3 - q) : (4 + q);
            };
            auto decode_tile = [&](int kt) {
                const int q = kt * 32 + lane;
                float wf[8];
                RowDecoder<Fmt, Layout>::decode8(w, r, q, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tv[lane * 8 + j] = wf[j] * scale - __ldg(mu + q * 8 + j);
                }
                __syncwarp();
            };
            auto emit_p012 = [&](int local_w, uint32_t& m0, uint32_t& m1, uint32_t& m2) {
                const float v = tv[local_w * 32 + lane];
                const int u = quant_u(v);
                const bool b0 = (u & 4) != 0, b1 = (u & 2) != 0, b2 = (u & 1) != 0;
                const float s0 = b0 ? 1.0f : -1.0f, s1 = b1 ? 1.0f : -1.0f, s2 = b2 ? 1.0f : -1.0f;
                g01_f = fmaf(s0, s1, g01_f);
                g02_f = fmaf(s0, s2, g02_f);
                g12_f = fmaf(s1, s2, g12_f);
                rhs0_f = fmaf(v, s0, rhs0_f);
                rhs1_f = fmaf(v, s1, rhs1_f);
                rhs2_f = fmaf(v, s2, rhs2_f);
                m0 = __ballot_sync(0xFFFFFFFFu, b0);
                m1 = __ballot_sync(0xFFFFFFFFu, b1);
                m2 = __ballot_sync(0xFFFFFFFFu, b2);
            };
            for (int kt = 0; kt < htiles; ++kt) {
                decode_tile(kt);
                for (int t = 0; t < 4; ++t) {
                    uint32_t m0_lo, m1_lo, m2_lo, m0_hi, m1_hi, m2_hi;
                    emit_p012(t, m0_lo, m1_lo, m2_lo);
                    emit_p012(4 + t, m0_hi, m1_hi, m2_hi);
                    if (lane == 0) {
                        const int m_lane = g * 4 + t;
                        tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + is_rb] = m0_lo;
                        tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + 2 + is_rb] = m0_hi;
                        tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + is_rb] = m1_lo;
                        tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + 2 + is_rb] = m1_hi;
                        p2_row[kt * 4 + t] = make_uint2(m2_lo, m2_hi);
                    }
                }
                __syncwarp();
            }

            const double g01 = static_cast<double>(warp_reduce_sum(g01_f));
            const double g02 = static_cast<double>(warp_reduce_sum(g02_f));
            const double g12 = static_cast<double>(warp_reduce_sum(g12_f));
            const double rhs0 = static_cast<double>(warp_reduce_sum(rhs0_f));
            const double rhs1 = static_cast<double>(warp_reduce_sum(rhs1_f));
            const double rhs2 = static_cast<double>(warp_reduce_sum(rhs2_f));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if (step > 1e-12f) {
                solve_ols3(cols, g01, g02, g12, rhs0, rhs1, rhs2, a0, a1, a2);
            }

            float r2_sq = 0.0f;
            float r3_sq = 0.0f;
            float abs_r3 = 0.0f;
            uint2* p3_row = plane3 + static_cast<std::size_t>(r) * (htiles * 4);
            auto emit_p3 = [&](int local_w) {
                const float v = tv[local_w * 32 + lane];
                const int u = quant_u(v);
                const float res2 = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1));
                r2_sq = fmaf(res2, res2, r2_sq);
                const float res = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1) +
                                       ((u & 1) ? a2 : -a2));
                r3_sq = fmaf(res, res, r3_sq);
                abs_r3 += fabsf(res);
                return __ballot_sync(0xFFFFFFFFu, res >= 0.0f);
            };
            for (int kt = 0; kt < htiles; ++kt) {
                decode_tile(kt);
                for (int t = 0; t < 4; ++t) {
                    const uint32_t m3_lo = emit_p3(t);
                    const uint32_t m3_hi = emit_p3(4 + t);
                    if (lane == 0) p3_row[kt * 4 + t] = make_uint2(m3_lo, m3_hi);
                }
                __syncwarp();
            }

            const float r2 = sqrtf(warp_reduce_sum(r2_sq)) * k_rad_pad;
            const float r3 = sqrtf(warp_reduce_sum(r3_sq)) * k_rad_pad;
            const float a3 = warp_reduce_sum(abs_r3) * (1.0f / static_cast<float>(cols));

            float r4_sq = 0.0f;
            for (int q = lane; q < cols8; q += 32) {
                float wf[8];
                RowDecoder<Fmt, Layout>::decode8(w, r, q, wf);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = wf[j] * scale - __ldg(mu + q * 8 + j);
                    const int u = quant_u(v);
                    const float res3 = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1) +
                                            ((u & 1) ? a2 : -a2));
                    const float res4 = res3 - (res3 >= 0.0f ? a3 : -a3);
                    r4_sq = fmaf(res4, res4, r4_sq);
                }
            }
            const float r4 = sqrtf(warp_reduce_sum(r4_sq)) * k_rad_pad;

            if (lane == 0) {
                meta01[r] = make_float2(a0, a1);
                meta2[r] = a2;
                r2_w[r] = pack_f16x2_ru(r2, w_norm);
                r3_w[r] = pack_f16x2_ru(r3, w_norm);
                meta3[r] = make_float4(a3, r4, w_norm, 0.0f);
            }
        }
        __syncthreads();
    }
}

template <int H, bool k_use_s8>
__global__ void __launch_bounds__((H > 0 ? (H / 256) : k_max_k_tiles) * 32)
prep_query_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count, int cols,
                  const float* __restrict__ mu, ScratchHeader* __restrict__ hdr) {
    constexpr int k_htiles_max = (H > 0) ? (H / 256) : k_max_k_tiles;
    const int h_eff = (H > 0) ? H : cols;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ float x_w[k_htiles_max][256];
    __shared__ float w_hsq[k_htiles_max];
    __shared__ float w_mx[k_htiles_max];
    __shared__ double w_mu[k_htiles_max];
    __shared__ int32_t w_sumq[k_htiles_max];
    __shared__ float scalar_out[2];

    const int m = static_cast<int>(blockIdx.x);
    const int kt = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const auto* xm4 = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<std::size_t>(m) * h_eff + kt * 256);
    float xf[8];
    unpack_bf16x8(xm4[lane], xf);

    float s_sq = 0.0f;
    float s_max = 0.0f;
    double s_mu = 0.0;
    const int base_idx = kt * 256 + lane * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = xf[j];
        x_w[kt][lane * 8 + j] = v;
        s_sq = fmaf(v, v, s_sq);
        s_max = fmaxf(s_max, fabsf(v));
        s_mu += static_cast<double>(v) * static_cast<double>(__ldg(mu + base_idx + j));
    }

    s_sq = warp_reduce_sum(s_sq);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, off));
        s_mu += __shfl_xor_sync(0xFFFFFFFFu, s_mu, off);
    }
    if (lane == 0) {
        w_hsq[kt] = s_sq;
        w_mx[kt] = s_max;
        w_mu[kt] = s_mu;
    }
    __syncthreads();

    if (kt == 0) {
        float tot_sq = (lane < htiles) ? w_hsq[lane] : 0.0f;
        float tot_mx = (lane < htiles) ? w_mx[lane] : 0.0f;
        double tot_mu = (lane < htiles) ? w_mu[lane] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot_sq += __shfl_xor_sync(0xFFFFFFFFu, tot_sq, off);
            tot_mx = fmaxf(tot_mx, __shfl_xor_sync(0xFFFFFFFFu, tot_mx, off));
            tot_mu += __shfl_xor_sync(0xFFFFFFFFu, tot_mu, off);
        }
        if (lane == 0) {
            scalar_out[0] = sqrtf(tot_sq);
            scalar_out[1] = tot_mx;
            hdr->mu_dot_h[m] = static_cast<float>(tot_mu);
        }
    }
    __syncthreads();

    const float h_norm = scalar_out[0];
    const float h_max = scalar_out[1];
    constexpr int32_t k_qmax = k_use_s8 ? k_s8_qmax : k_b16_max;
    const float delta = (h_max > 0.0f) ? (h_max * (1.0f / static_cast<float>(k_qmax))) : 0.0f;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;

    float hat_sq = 0.0f;
    float err_sq = 0.0f;
    int32_t sum_q = 0;

    if constexpr (k_use_s8) {
        const int t = lane & 3;
        const int s = lane >> 2;
        auto quant4 = [&](int base, uint32_t& out_hi, uint32_t& out_lo) {
            int qh[4], ql[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = x_w[kt][base + i];
                const int q =
                    max(-k_s8_qmax, min(k_s8_qmax, static_cast<int>(rintf(v * inv_delta))));
                const float h_hat = delta * static_cast<float>(q);
                const float diff = v - h_hat;
                hat_sq = fmaf(h_hat, h_hat, hat_sq);
                err_sq = fmaf(diff, diff, err_sq);
                sum_q += q;
                const int hi = ((q + 16448) >> 7) - 128;
                qh[i] = hi;
                ql[i] = q - 128 * hi;
            }
            out_hi = pack_s8x4(qh[0], qh[1], qh[2], qh[3]);
            out_lo = pack_s8x4(ql[0], ql[1], ql[2], ql[3]);
        };

        uint32_t hi0 = 0u, lo0 = 0u, hi1 = 0u, lo1 = 0u;
        quant4(t * 32 + s * 4, hi0, lo0);
        quant4((t + 4) * 32 + s * 4, hi1, lo1);

        const int grp = m >> 2;
        const int col_hi = 2 * (m & 3);
        const int col_lo = col_hi + 1;
        auto* b_s8 = reinterpret_cast<uint2*>(&hdr->b_planes[0]);
        const int step_base = ((grp * htiles + kt) * 8 + s) * 32;
        b_s8[step_base + col_hi * 4 + t] = make_uint2(hi0, hi1);
        b_s8[step_base + col_lo * 4 + t] = make_uint2(lo0, lo1);
        if (m == m_count - 1) {
            for (int c = col_lo + 1; c < 8; ++c) {
                b_s8[step_base + c * 4 + t] = make_uint2(0u, 0u);
            }
        }
    } else {
        (void)m_count;
#pragma unroll
        for (int w_in = 0; w_in < 8; ++w_in) {
            const float v = x_w[kt][w_in * 32 + lane];
            int u =
                static_cast<int>(rintf((v * inv_delta + static_cast<float>(k_b16_max)) * 0.5f));
            u = max(0, min(k_b16_max, u));
            const float h_hat = delta * static_cast<float>(2 * u - k_b16_max);
            const float diff = v - h_hat;
            hat_sq = fmaf(h_hat, h_hat, hat_sq);
            err_sq = fmaf(diff, diff, err_sq);

            const int t = w_in & 3;
            const int is_hi = w_in >> 2;
            const uint32_t uval = static_cast<uint32_t>(u);
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, (uval >> p) & 1u);
                if (lane == 0) {
                    const int half = p >> 3;
                    const int g = p & 7;
                    uint32_t* dst = &hdr->b_planes[(m * htiles + kt) * 32 + g * 4 + t].x;
                    dst[half * 2 + is_hi] = mask;
                }
            }
        }
    }

    hat_sq = warp_reduce_sum(hat_sq);
    err_sq = warp_reduce_sum(err_sq);
    if constexpr (k_use_s8) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        }
    }
    if (lane == 0) {
        w_hsq[kt] = hat_sq;
        w_mx[kt] = err_sq;
        if constexpr (k_use_s8) w_sumq[kt] = sum_q;
    }
    __syncthreads();

    if (kt == 0) {
        float tot_hat = (lane < htiles) ? w_hsq[lane] : 0.0f;
        float tot_err = (lane < htiles) ? w_mx[lane] : 0.0f;
        int32_t tot_sq_i = (k_use_s8 && lane < htiles) ? w_sumq[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot_hat += __shfl_xor_sync(0xFFFFFFFFu, tot_hat, off);
            tot_err += __shfl_xor_sync(0xFFFFFFFFu, tot_err, off);
            if constexpr (k_use_s8) tot_sq_i += __shfl_xor_sync(0xFFFFFFFFu, tot_sq_i, off);
        }
        if (lane == 0) {
            hdr->h_norm[m] = h_norm;
            hdr->h_hat_norm[m] = sqrtf(tot_hat) * k_rad_pad;
            hdr->h_err_eps[m] = sqrtf(tot_err) * k_rad_pad + k_err_rel_pad * h_norm;
            hdr->h_delta[m] = delta;
            if constexpr (k_use_s8) hdr->h_sum_q[m] = tot_sq_i;
            hdr->best_packed[m] = 0ull;
            if (m == 0) {
                hdr->surv2_count = 0u;
                hdr->surv3_count = 0u;
                hdr->surv4_count = 0u;
                hdr->done_ctas = 0u;
            }
        }
    }
}

__device__ __forceinline__ void load_b_smem(const ScratchHeader* hdr, int m_count, int htiles,
                                            uint4* dst) {
    const auto* src = &hdr->b_planes[0];
    const int n = m_count * htiles * 32;
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = src[i];
    __syncthreads();
}

template <int k_htiles_cap, int k_mg, int k_b_lanes>
__device__ __forceinline__ void load_b_s8_smem(const ScratchHeader* hdr, int htiles,
                                               uint2 (&dst)[k_mg][k_htiles_cap][8][k_b_lanes]) {
    const auto* src = reinterpret_cast<const uint2*>(&hdr->b_planes[0]);
    if constexpr (k_b_lanes == 32) {
        const int n = k_mg * htiles * 8 * 32;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) {
            const int l = i & 31;
            const int ks = i >> 5;
            const int s = ks & 7;
            const int kt = (ks >> 3) % htiles;
            const int grp = (ks >> 3) / htiles;
            dst[grp][kt][s][l] = src[i];
        }
    } else {
        const int n = k_mg * htiles * 8 * k_b_lanes;
        for (int i = static_cast<int>(threadIdx.x); i < n; i += 256) {
            const int l = i & (k_b_lanes - 1);
            const int ks = i / k_b_lanes;
            const int s = ks & 7;
            const int kt = (ks >> 3) % htiles;
            const int grp = (ks >> 3) / htiles;
            dst[grp][kt][s][l] = src[((grp * htiles + kt) * 8 + s) * 32 + l];
        }
    }
    __syncthreads();
}

template <int k_min_off = 1>
__device__ __forceinline__ void warp_reduce_best(float& be, int32_t& br) {
#pragma unroll
    for (int off = 16; off >= k_min_off; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, be, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, br, off);
        if (ov > be || (ov == be && oi >= 0 && (br < 0 || oi < br))) {
            be = ov;
            br = oi;
        }
    }
}

__device__ __forceinline__ uint32_t warp_reduce_or(uint32_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ void warp_sort32_desc(float& val, int32_t& id, int lane) {
    common::warp_bitonic_sort32_asc(val, id, lane);
    val = __shfl_xor_sync(0xFFFFFFFFu, val, 31);
    id = __shfl_xor_sync(0xFFFFFFFFu, id, 31);
}

__device__ __forceinline__ void store_cta_best(const float* we, const int32_t* wr,
                                               ScratchHeader* hdr, int m) {
    const int n_ctas = static_cast<int>(gridDim.x);
    const int slots = min(8, k_max_ctas / max(1, n_ctas));
    uint32_t used = 0u;
    const int base = static_cast<int>(blockIdx.x) * slots;
    for (int s = 0; s < slots; ++s) {
        float be = -CUDART_INF_F;
        int32_t br = -1;
        int best_w = -1;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if ((used & (1u << w)) != 0u) continue;
            const float v = we[w];
            const int32_t r = wr[w];
            if (v > be || (v == be && r >= 0 && (br < 0 || r < br))) {
                be = v;
                br = r;
                best_w = w;
            }
        }
        if (best_w >= 0) used |= (1u << best_w);
        hdr->cta_cand_est[m][base + s] = be;
        hdr->cta_cand_row[m][base + s] = br;
    }
}

__device__ __forceinline__ void emit_warp_survivors(bool keep, int32_t row, uint32_t mask, int lane,
                                                    uint32_t* cnt_ptr, int32_t* out_rows,
                                                    uint32_t* out_masks) {
    const uint32_t active = __ballot_sync(0xFFFFFFFFu, keep);
    if (active == 0u) return;
    uint32_t warp_off = 0u;
    if (lane == 0) warp_off = atomicAdd(cnt_ptr, static_cast<uint32_t>(__popc(active)));
    warp_off = __shfl_sync(0xFFFFFFFFu, warp_off, 0);
    if (keep) {
        const uint32_t pos = warp_off + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
        out_rows[pos] = row;
        out_masks[pos] = mask;
    }
}

__device__ __forceinline__ void finish_pass1_m1_row(
    int t, int ra, int rb, int rows, float d0a, float d1a, float d0b, float d1b,
    const float2* __restrict__ meta01, float* __restrict__ est_buf, float& best_e,
    int32_t& best_r) {
    if (!((t == 0 && ra < rows) || (t == 1 && rb < rows))) return;
    const int r = (t == 0) ? ra : rb;
    const float d0 = (t == 0) ? d0a : d0b;
    const float d1 = (t == 0) ? d1a : d1b;
    const float2 m01 = __ldg(meta01 + r);
    const float e2 = fmaf(m01.x, d0, m01.y * d1);
    est_buf[r] = e2;
    if (e2 > best_e) {
        best_e = e2;
        best_r = r;
    }
}

__device__ __forceinline__ void finalize_cta_best_m1(float best_e, int32_t best_r, int warp,
                                                     int lane, float (&warp_e)[8],
                                                     int32_t (&warp_r)[8], ScratchHeader* hdr) {
    warp_reduce_best(best_e, best_r);
    if (lane == 0) {
        warp_e[warp] = best_e;
        warp_r[warp] = best_r;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) store_cta_best(warp_e, warp_r, hdr, 0);
}

__device__ __forceinline__ void finish_pass1_m_row_s8(
    int r, int m, int rows, const float2& m01, float a2, int32_t c0_hi, int32_t c0_lo,
    int32_t c1_hi, int32_t c1_lo, int32_t c2_hi, int32_t c2_lo, int32_t sq, float dlt,
    float* __restrict__ est_buf, float& best_e, int32_t& best_r) {
    const float d0 = finish_s8_dot(c0_hi, c0_lo, sq, dlt);
    const float d1 = finish_s8_dot(c1_hi, c1_lo, sq, dlt);
    const float d2 = finish_s8_dot(c2_hi, c2_lo, sq, dlt);
    const float e = fmaf(m01.x, d0, fmaf(m01.y, d1, a2 * d2));
    est_buf[static_cast<std::size_t>(m) * rows + r] = e;
    if (e > best_e) {
        best_e = e;
        best_r = r;
    }
}

template <int k_sb>
__device__ __forceinline__ void load_plane_subblock(const uint2* __restrict__ pa,
                                                    const uint2* __restrict__ pb, bool la, bool lb,
                                                    int sb, int t, uint64_t pol,
                                                    uint2 (&wa_v)[k_sb], uint2 (&wb_v)[k_sb]) {
#pragma unroll
    for (int u = 0; u < k_sb; ++u) {
        wa_v[u] = la ? ld_u2_stream(pa + (sb + u) * 4 + t, pol) : make_uint2(0u, 0u);
        wb_v[u] = lb ? ld_u2_stream(pb + (sb + u) * 4 + t, pol) : make_uint2(0u, 0u);
    }
}

__device__ __forceinline__ void finish_refine2_m1(
    int t, int lane, bool la, bool lb, int ra, int rb, float d2a, float d2b,
    const float* __restrict__ meta2, const uint32_t* __restrict__ r3_w, float hhn, float heps,
    float thr, ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf,
    int32_t* __restrict__ out_rows, uint32_t* __restrict__ out_masks) {
    const bool my_valid = (t == 0 && la) || (t == 1 && lb);
    const int my_r = (t == 0) ? ra : rb;
    bool keep = false;
    if (my_valid) {
        const float a2 = __ldg(meta2 + my_r);
        const float d2 = (t == 0) ? d2a : d2b;
        const float e3 = fmaf(a2, d2, est_buf[my_r]);
        est_buf[my_r] = e3;
        const float2 rw = unpack_f16x2(__ldg(r3_w + my_r));
        if (e3 + fmaf(rw.x, hhn, rw.y * heps) >= thr) keep = true;
    }
    emit_warp_survivors(keep, my_r, 1u, lane, &hdr->surv3_count, out_rows, out_masks);
}

__device__ __forceinline__ bool eval_refine3_row(const float4& m3, float d3, float est, float hhn,
                                                 float heps, float thr) {
    return fmaf(m3.x, d3, est) + fmaf(m3.y, hhn, m3.z * heps) >= thr;
}

template <int H>
__global__ void __launch_bounds__(256, 4)
pass1_plane01_b1_m1_kernel(const uint4* __restrict__ plane01, const float2* __restrict__ meta01,
                           int rows, int cols, ScratchHeader* __restrict__ hdr,
                           float* __restrict__ est_buf) {
    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 b_smem[k_htiles_cap][32];
    __shared__ float warp_e[8];
    __shared__ int32_t warp_r[8];

    load_b_smem(hdr, 1, htiles, &b_smem[0][0]);

    const float dlt = hdr->h_delta[0];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e = -CUDART_INF_F;
    int32_t best_r = -1;

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x) * 8;

    for (int tile_idx = static_cast<int>(blockIdx.x) * 8 + warp; tile_idx < n_tiles;
         tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;

        int32_t c0_lo[4] = {0, 0, 0, 0}, c0_hi[4] = {0, 0, 0, 0};
        int32_t c1_lo[4] = {0, 0, 0, 0}, c1_hi[4] = {0, 0, 0, 0};

        uint4 w0 = l2::ld_stream_256b<l2::Evict::first>(tile + lane, pol);
        uint4 w1 = l2::ld_stream_256b<l2::Evict::first>(tile + 32 + lane, pol);

#pragma unroll 1
        for (int kt = 0; kt < htiles; ++kt) {
            uint4 nw0, nw1;
            if (kt + 1 < htiles) {
                const uint4* nt = tile + (kt + 1) * 64;
                nw0 = l2::ld_stream_256b<l2::Evict::first>(nt + lane, pol);
                nw1 = l2::ld_stream_256b<l2::Evict::first>(nt + 32 + lane, pol);
            }
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
            const uint4 bp = b_smem[kt][lane];
            mma_m16n8k256_b1_xor(c0_lo, a0, bp.x, bp.y);
            mma_m16n8k256_b1_xor(c0_hi, a0, bp.z, bp.w);
            mma_m16n8k256_b1_xor(c1_lo, a1, bp.x, bp.y);
            mma_m16n8k256_b1_xor(c1_hi, a1, bp.z, bp.w);
            if (kt + 1 < htiles) {
                w0 = nw0;
                w1 = nw1;
            }
        }

        const float d0a = finish_b16_dot<H>(fold_b16_lane(c0_lo, c0_hi, 0, t), dlt, cols);
        const float d1a = finish_b16_dot<H>(fold_b16_lane(c1_lo, c1_hi, 0, t), dlt, cols);
        const float d0b = finish_b16_dot<H>(fold_b16_lane(c0_lo, c0_hi, 2, t), dlt, cols);
        const float d1b = finish_b16_dot<H>(fold_b16_lane(c1_lo, c1_hi, 2, t), dlt, cols);

        finish_pass1_m1_row(t, ra, rb, rows, d0a, d1a, d0b, d1b, meta01, est_buf, best_e, best_r);
    }

    finalize_cta_best_m1(best_e, best_r, warp, lane, warp_e, warp_r, hdr);
}

template <int H, int k_m_cap>
__global__ void __launch_bounds__(256)
pass1_plane012_b1_kernel(int m_count, const uint4* __restrict__ plane01,
                         const uint2* __restrict__ plane2, const float2* __restrict__ meta01,
                         const float* __restrict__ meta2, int rows, int cols,
                         ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf) {
    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    constexpr bool k_use_bsmem =
        (static_cast<std::size_t>(k_m_cap) * static_cast<std::size_t>(k_htiles_cap) * 512u <=
         32768u);
    constexpr int k_sm_m = k_use_bsmem ? k_m_cap : 1;
    constexpr int k_sm_t = k_use_bsmem ? k_htiles_cap : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 b_smem[k_sm_m][k_sm_t][32];
    __shared__ float delta_s[k_m_cap];
    __shared__ float warp_e[k_m_cap][8];
    __shared__ int32_t warp_r[k_m_cap][8];

    if (static_cast<int>(threadIdx.x) < m_count) delta_s[threadIdx.x] = hdr->h_delta[threadIdx.x];
    if constexpr (k_use_bsmem) {
        load_b_smem(hdr, m_count, htiles, &b_smem[0][0][0]);
    } else {
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e[k_m_cap];
    int32_t best_r[k_m_cap];
#pragma unroll
    for (int m = 0; m < k_m_cap; ++m) {
        best_e[m] = -CUDART_INF_F;
        best_r[m] = -1;
    }

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x) * 8;

    for (int tile_idx = static_cast<int>(blockIdx.x) * 8 + warp; tile_idx < n_tiles;
         tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool la = (ra < rows);
        const bool lb = (rb < rows);
        const uint2* p2a = plane2 + static_cast<std::size_t>(la ? ra : 0) * (htiles * 4);
        const uint2* p2b = plane2 + static_cast<std::size_t>(lb ? rb : 0) * (htiles * 4);

        int32_t acc0a[k_m_cap], acc0b[k_m_cap];
        int32_t acc1a[k_m_cap], acc1b[k_m_cap];
        int32_t acc2a[k_m_cap], acc2b[k_m_cap];
#pragma unroll
        for (int m = 0; m < k_m_cap; ++m) {
            acc0a[m] = 0;
            acc0b[m] = 0;
            acc1a[m] = 0;
            acc1b[m] = 0;
            acc2a[m] = 0;
            acc2b[m] = 0;
        }

#pragma unroll 1
        for (int kt = 0; kt < htiles; ++kt) {
            const uint4* pt = tile + kt * 64;
            const uint4 w0 = l2::ld_stream_256b<l2::Evict::first>(pt + lane, pol);
            const uint4 w1 = l2::ld_stream_256b<l2::Evict::first>(pt + 32 + lane, pol);
            const uint2 w2a = la ? ld_u2_stream(p2a + kt * 4 + t, pol) : make_uint2(0u, 0u);
            const uint2 w2b = lb ? ld_u2_stream(p2b + kt * 4 + t, pol) : make_uint2(0u, 0u);
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
            const uint32_t a2[4] = {w2a.x, w2b.x, w2a.y, w2b.y};

#pragma unroll
            for (int m = 0; m < k_m_cap; ++m) {
                if (m < m_count) {
                    uint4 bp;
                    if constexpr (k_use_bsmem) {
                        bp = b_smem[m][kt][lane];
                    } else {
                        bp = hdr->b_planes[(m * htiles + kt) * 32 + lane];
                    }
                    mma_b16_accum(a0, bp, t, acc0a[m], acc0b[m]);
                    mma_b16_accum(a1, bp, t, acc1a[m], acc1b[m]);
                    mma_b16_accum(a2, bp, t, acc2a[m], acc2b[m]);
                }
            }
        }

        const float2 m01a = (t == 0 && la) ? __ldg(meta01 + ra) : make_float2(0.0f, 0.0f);
        const float2 m01b = (t == 1 && lb) ? __ldg(meta01 + rb) : make_float2(0.0f, 0.0f);
        const float a2a = (t == 0 && la) ? __ldg(meta2 + ra) : 0.0f;
        const float a2b = (t == 1 && lb) ? __ldg(meta2 + rb) : 0.0f;

#pragma unroll
        for (int m = 0; m < k_m_cap; ++m) {
            if (m < m_count) {
                const float dlt = delta_s[m];
                const float d0a = finish_b16_dot<H>(acc0a[m], dlt, cols);
                const float d1a = finish_b16_dot<H>(acc1a[m], dlt, cols);
                const float d2a = finish_b16_dot<H>(acc2a[m], dlt, cols);
                const float d0b = finish_b16_dot<H>(acc0b[m], dlt, cols);
                const float d1b = finish_b16_dot<H>(acc1b[m], dlt, cols);
                const float d2b = finish_b16_dot<H>(acc2b[m], dlt, cols);

                if ((t == 0 && la) || (t == 1 && lb)) {
                    const int r = (t == 0) ? ra : rb;
                    const float2 m01 = (t == 0) ? m01a : m01b;
                    const float a2 = (t == 0) ? a2a : a2b;
                    const float d0 = (t == 0) ? d0a : d0b;
                    const float d1 = (t == 0) ? d1a : d1b;
                    const float d2 = (t == 0) ? d2a : d2b;
                    const float e = fmaf(m01.x, d0, fmaf(m01.y, d1, a2 * d2));
                    est_buf[static_cast<std::size_t>(m) * rows + r] = e;
                    if (e > best_e[m]) {
                        best_e[m] = e;
                        best_r[m] = r;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < k_m_cap; ++m) {
        if (m < m_count) {
            float be = best_e[m];
            int32_t br = best_r[m];
            warp_reduce_best(be, br);
            if (lane == 0) {
                warp_e[m][warp] = be;
                warp_r[m][warp] = br;
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < m_count) store_cta_best(warp_e[lane], warp_r[lane], hdr, lane);
}

template <int H>
__global__ void __launch_bounds__(256)
pass1_plane01_s8_m1_kernel(const uint4* __restrict__ plane01, const float2* __restrict__ meta01,
                           int rows, int cols, ScratchHeader* __restrict__ hdr,
                           float* __restrict__ est_buf) {
    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 b_smem[1][k_htiles_cap][8][8];
    __shared__ float warp_e[8];
    __shared__ int32_t warp_r[8];

    load_b_s8_smem<k_htiles_cap, 1, 8>(hdr, htiles, b_smem);

    const float dlt = hdr->h_delta[0];
    const int32_t sum_q = hdr->h_sum_q[0];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e = -CUDART_INF_F;
    int32_t best_r = -1;

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x) * 8;

    for (int tile_idx = static_cast<int>(blockIdx.x) * 8 + warp; tile_idx < n_tiles;
         tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;

        int32_t c0[4] = {0, 0, 0, 0};
        int32_t c1[4] = {0, 0, 0, 0};

        uint4 w0 = l2::ld_stream_256b<l2::Evict::first>(tile + lane, pol);
        uint4 w1 = l2::ld_stream_256b<l2::Evict::first>(tile + 32 + lane, pol);

#pragma unroll 1
        for (int kt = 0; kt < htiles; ++kt) {
            uint4 nw0, nw1;
            if (kt + 1 < htiles) {
                const uint4* nt = tile + (kt + 1) * 64;
                nw0 = l2::ld_stream_256b<l2::Evict::first>(nt + lane, pol);
                nw1 = l2::ld_stream_256b<l2::Evict::first>(nt + 32 + lane, pol);
            }
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
            mma_s8_plane_accum<8>(c0, a0, b_smem[0][kt], lane);
            mma_s8_plane_accum<8>(c1, a1, b_smem[0][kt], lane);
            if (kt + 1 < htiles) {
                w0 = nw0;
                w1 = nw1;
            }
        }

        const float d0a = finish_s8_dot(c0[0], c0[1], sum_q, dlt);
        const float d1a = finish_s8_dot(c1[0], c1[1], sum_q, dlt);
        const float d0b = __shfl_sync(0xFFFFFFFFu, finish_s8_dot(c0[2], c0[3], sum_q, dlt), g * 4);
        const float d1b = __shfl_sync(0xFFFFFFFFu, finish_s8_dot(c1[2], c1[3], sum_q, dlt), g * 4);

        finish_pass1_m1_row(t, ra, rb, rows, d0a, d1a, d0b, d1b, meta01, est_buf, best_e, best_r);
    }

    finalize_cta_best_m1(best_e, best_r, warp, lane, warp_e, warp_r, hdr);
}

template <int H, int k_m_cap>
__global__ void __launch_bounds__(256)
pass1_plane012_s8_kernel(int m_count, const uint4* __restrict__ plane01,
                         const uint2* __restrict__ plane2, const float2* __restrict__ meta01,
                         const float* __restrict__ meta2, int rows, int cols,
                         ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf) {
    constexpr bool k_use_bsmem = (H > 0 && H <= 2304);
    constexpr int k_mg = (k_m_cap + 3) / 4;
    constexpr int k_sm_mg = k_use_bsmem ? k_mg : 1;
    constexpr int k_sm_t = k_use_bsmem ? (H / 256) : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 b_smem[k_sm_mg][k_sm_t][8][32];
    __shared__ float delta_s[k_m_cap];
    __shared__ int32_t sum_q_s[k_m_cap];
    __shared__ float warp_e[k_m_cap][8];
    __shared__ int32_t warp_r[k_m_cap][8];

    if (static_cast<int>(threadIdx.x) < m_count) {
        delta_s[threadIdx.x] = hdr->h_delta[threadIdx.x];
        sum_q_s[threadIdx.x] = hdr->h_sum_q[threadIdx.x];
    }
    if constexpr (k_use_bsmem) {
        load_b_s8_smem<k_sm_t, k_sm_mg, 32>(hdr, htiles, b_smem);
    } else {
        __syncthreads();
    }
    const auto* b_s8 = reinterpret_cast<const uint2*>(&hdr->b_planes[0]);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e[k_mg];
    int32_t best_r[k_mg];
#pragma unroll
    for (int grp = 0; grp < k_mg; ++grp) {
        best_e[grp] = -CUDART_INF_F;
        best_r[grp] = -1;
    }

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x) * 8;

    for (int tile_idx = static_cast<int>(blockIdx.x) * 8 + warp; tile_idx < n_tiles;
         tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool la = (ra < rows);
        const bool lb = (rb < rows);
        const uint2* p2a = plane2 + static_cast<std::size_t>(la ? ra : 0) * (htiles * 4);
        const uint2* p2b = plane2 + static_cast<std::size_t>(lb ? rb : 0) * (htiles * 4);

        int32_t c0[k_mg][4], c1[k_mg][4], c2[k_mg][4];
#pragma unroll
        for (int grp = 0; grp < k_mg; ++grp) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                c0[grp][i] = 0;
                c1[grp][i] = 0;
                c2[grp][i] = 0;
            }
        }

#pragma unroll 1
        for (int kt = 0; kt < htiles; ++kt) {
            const uint4* pt = tile + kt * 64;
            const uint4 w0 = l2::ld_stream_256b<l2::Evict::first>(pt + lane, pol);
            const uint4 w1 = l2::ld_stream_256b<l2::Evict::first>(pt + 32 + lane, pol);
            const uint2 w2a = la ? ld_u2_stream(p2a + kt * 4 + t, pol) : make_uint2(0u, 0u);
            const uint2 w2b = lb ? ld_u2_stream(p2b + kt * 4 + t, pol) : make_uint2(0u, 0u);
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
            const uint32_t a2[4] = {w2a.x, w2b.x, w2a.y, w2b.y};

#pragma unroll
            for (int grp = 0; grp < k_mg; ++grp) {
                if (grp * 4 < m_count) {
                    if constexpr (k_use_bsmem) {
                        mma_s8_plane_accum<32>(c0[grp], a0, b_smem[grp][kt], lane);
                        mma_s8_plane_accum<32>(c1[grp], a1, b_smem[grp][kt], lane);
                        mma_s8_plane_accum<32>(c2[grp], a2, b_smem[grp][kt], lane);
                    } else {
                        const uint2* bt = b_s8 + static_cast<std::size_t>(grp * htiles + kt) * 256;
                        mma_s8_plane_accum_gmem<32>(c0[grp], a0, bt, lane);
                        mma_s8_plane_accum_gmem<32>(c1[grp], a1, bt, lane);
                        mma_s8_plane_accum_gmem<32>(c2[grp], a2, bt, lane);
                    }
                }
            }
        }

        const float2 m01a = la ? __ldg(meta01 + ra) : make_float2(0.0f, 0.0f);
        const float2 m01b = lb ? __ldg(meta01 + rb) : make_float2(0.0f, 0.0f);
        const float a2a = la ? __ldg(meta2 + ra) : 0.0f;
        const float a2b = lb ? __ldg(meta2 + rb) : 0.0f;

#pragma unroll
        for (int grp = 0; grp < k_mg; ++grp) {
            const int m = grp * 4 + t;
            if (m < m_count) {
                const float dlt = delta_s[m];
                const int32_t sq = sum_q_s[m];
                if (la) {
                    finish_pass1_m_row_s8(ra, m, rows, m01a, a2a, c0[grp][0], c0[grp][1],
                                          c1[grp][0], c1[grp][1], c2[grp][0], c2[grp][1], sq, dlt,
                                          est_buf, best_e[grp], best_r[grp]);
                }
                if (lb) {
                    finish_pass1_m_row_s8(rb, m, rows, m01b, a2b, c0[grp][2], c0[grp][3],
                                          c1[grp][2], c1[grp][3], c2[grp][2], c2[grp][3], sq, dlt,
                                          est_buf, best_e[grp], best_r[grp]);
                }
            }
        }
    }

#pragma unroll
    for (int grp = 0; grp < k_mg; ++grp) {
        float be = best_e[grp];
        int32_t br = best_r[grp];
        warp_reduce_best<4>(be, br);
        const int m = grp * 4 + t;
        if (g == 0 && m < m_count) {
            warp_e[m][warp] = be;
            warp_r[m][warp] = br;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < m_count) store_cta_best(warp_e[lane], warp_r[lane], hdr, lane);
}

template <int H, int k_m_per_warp>
__global__ void __launch_bounds__(256, 2)
pass1_plane012_b1_wide_kernel(int m_count, const uint4* __restrict__ plane01,
                              const uint2* __restrict__ plane2, const float2* __restrict__ meta01,
                              const float* __restrict__ meta2, int rows, int cols,
                              ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf) {
    constexpr int k_kt_blk = (H == 2048) ? 8 : ((H == 2304) ? 9 : 4);
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 s_w0[k_kt_blk][32];
    __shared__ uint4 s_w1[k_kt_blk][32];
    __shared__ uint2 s_w2a[k_kt_blk][32];
    __shared__ uint2 s_w2b[k_kt_blk][32];
    __shared__ float delta_s[k_max_batch_rows];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_count) delta_s[tid] = hdr->h_delta[tid];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_base = warp * k_m_per_warp;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e[k_m_per_warp];
    int32_t best_r[k_m_per_warp];
#pragma unroll
    for (int lm = 0; lm < k_m_per_warp; ++lm) {
        best_e[lm] = -CUDART_INF_F;
        best_r[lm] = -1;
    }

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x);

    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool la = (ra < rows);
        const bool lb = (rb < rows);
        const uint2* p2a = plane2 + static_cast<std::size_t>(la ? ra : 0) * (htiles * 4);
        const uint2* p2b = plane2 + static_cast<std::size_t>(lb ? rb : 0) * (htiles * 4);

        int32_t acc0a[k_m_per_warp], acc0b[k_m_per_warp];
        int32_t acc1a[k_m_per_warp], acc1b[k_m_per_warp];
        int32_t acc2a[k_m_per_warp], acc2b[k_m_per_warp];
#pragma unroll
        for (int lm = 0; lm < k_m_per_warp; ++lm) {
            acc0a[lm] = 0;
            acc0b[lm] = 0;
            acc1a[lm] = 0;
            acc1b[lm] = 0;
            acc2a[lm] = 0;
            acc2b[lm] = 0;
        }

#pragma unroll 1
        for (int kt0 = 0; kt0 < htiles; kt0 += k_kt_blk) {
            const int cur_kt = min(k_kt_blk, htiles - kt0);
            for (int k = warp; k < cur_kt; k += 8) {
                const int kt = kt0 + k;
                const uint4* pt = tile + kt * 64;
                s_w0[k][lane] = l2::ld_stream_256b<l2::Evict::first>(pt + lane, pol);
                s_w1[k][lane] = l2::ld_stream_256b<l2::Evict::first>(pt + 32 + lane, pol);
                s_w2a[k][lane] = la ? ld_u2_stream(p2a + kt * 4 + t, pol) : make_uint2(0u, 0u);
                s_w2b[k][lane] = lb ? ld_u2_stream(p2b + kt * 4 + t, pol) : make_uint2(0u, 0u);
            }
            __syncthreads();

            if (m_base < m_count) {
#pragma unroll 1
                for (int k = 0; k < cur_kt; ++k) {
                    const int kt = kt0 + k;
                    const uint4 w0 = s_w0[k][lane];
                    const uint4 w1 = s_w1[k][lane];
                    const uint2 w2a = s_w2a[k][lane];
                    const uint2 w2b = s_w2b[k][lane];
                    const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
                    const uint32_t a2[4] = {w2a.x, w2b.x, w2a.y, w2b.y};
#pragma unroll
                    for (int lm = 0; lm < k_m_per_warp; ++lm) {
                        const int m = m_base + lm;
                        if (m < m_count) {
                            const uint4 bp = __ldg(
                                &hdr->b_planes[(static_cast<std::size_t>(m) * htiles + kt) * 32 +
                                               lane]);
                            mma_b16_accum(a0, bp, t, acc0a[lm], acc0b[lm]);
                            mma_b16_accum(a1, bp, t, acc1a[lm], acc1b[lm]);
                            mma_b16_accum(a2, bp, t, acc2a[lm], acc2b[lm]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (m_base < m_count) {
            const float2 m01a = (t == 0 && la) ? __ldg(meta01 + ra) : make_float2(0.0f, 0.0f);
            const float2 m01b = (t == 1 && lb) ? __ldg(meta01 + rb) : make_float2(0.0f, 0.0f);
            const float a2a = (t == 0 && la) ? __ldg(meta2 + ra) : 0.0f;
            const float a2b = (t == 1 && lb) ? __ldg(meta2 + rb) : 0.0f;
#pragma unroll
            for (int lm = 0; lm < k_m_per_warp; ++lm) {
                const int m = m_base + lm;
                if (m < m_count) {
                    const float dlt = delta_s[m];
                    const float d0a = finish_b16_dot<H>(acc0a[lm], dlt, cols);
                    const float d1a = finish_b16_dot<H>(acc1a[lm], dlt, cols);
                    const float d2a = finish_b16_dot<H>(acc2a[lm], dlt, cols);
                    const float d0b = finish_b16_dot<H>(acc0b[lm], dlt, cols);
                    const float d1b = finish_b16_dot<H>(acc1b[lm], dlt, cols);
                    const float d2b = finish_b16_dot<H>(acc2b[lm], dlt, cols);
                    if ((t == 0 && la) || (t == 1 && lb)) {
                        const int r = (t == 0) ? ra : rb;
                        const float2 m01 = (t == 0) ? m01a : m01b;
                        const float a2 = (t == 0) ? a2a : a2b;
                        const float d0 = (t == 0) ? d0a : d0b;
                        const float d1 = (t == 0) ? d1a : d1b;
                        const float d2 = (t == 0) ? d2a : d2b;
                        const float e = fmaf(m01.x, d0, fmaf(m01.y, d1, a2 * d2));
                        est_buf[static_cast<std::size_t>(m) * rows + r] = e;
                        if (e > best_e[lm]) {
                            best_e[lm] = e;
                            best_r[lm] = r;
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int lm = 0; lm < k_m_per_warp; ++lm) {
        const int m = m_base + lm;
        if (m < m_count) {
            float be = best_e[lm];
            int32_t br = best_r[lm];
            warp_reduce_best(be, br);
            if (lane == 0) {
                hdr->cta_cand_est[m][blockIdx.x] = be;
                hdr->cta_cand_row[m][blockIdx.x] = br;
            }
        }
    }
}

template <int H, int k_warps>
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ < 13
__global__ void __launch_bounds__(k_warps * 32, (k_warps == 4) ? 6 : (H == 0 ? 3 : 4))
#else
__global__ void __launch_bounds__(k_warps * 32, (k_warps == 4) ? 6 : 4)
#endif
pass1_plane012_s8_wide_kernel(int m_count, const uint4* __restrict__ plane01,
                              const uint2* __restrict__ plane2, const float2* __restrict__ meta01,
                              const float* __restrict__ meta2, int rows, int cols,
                              ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf) {
    constexpr int k_kt_blk = (H == 2048) ? 8 : ((H == 2304) ? 9 : 4);
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 s_w0[k_kt_blk][32];
    __shared__ uint4 s_w1[k_kt_blk][32];
    __shared__ uint2 s_w2a[k_kt_blk][32];
    __shared__ uint2 s_w2b[k_kt_blk][32];
    __shared__ float delta_s[k_max_batch_rows];
    __shared__ int32_t sum_q_s[k_max_batch_rows];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_count) {
        delta_s[tid] = hdr->h_delta[tid];
        sum_q_s[tid] = hdr->h_sum_q[tid];
    }
    __syncthreads();

    const auto* b_s8 = reinterpret_cast<const uint2*>(&hdr->b_planes[0]);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = warp;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    float best_e = -CUDART_INF_F;
    int32_t best_r = -1;

    const int n_tiles = (rows + 15) >> 4;
    const int step_tiles = static_cast<int>(gridDim.x);

    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += step_tiles) {
        const uint4* tile = plane01 + static_cast<std::size_t>(tile_idx) * (htiles * 64);
        const int r0 = tile_idx * 16;
        const int ra = r0 + g;
        const int rb = r0 + g + 8;
        const bool la = (ra < rows);
        const bool lb = (rb < rows);
        const uint2* p2a = plane2 + static_cast<std::size_t>(la ? ra : 0) * (htiles * 4);
        const uint2* p2b = plane2 + static_cast<std::size_t>(lb ? rb : 0) * (htiles * 4);

        int32_t c0[4] = {0, 0, 0, 0};
        int32_t c1[4] = {0, 0, 0, 0};
        int32_t c2[4] = {0, 0, 0, 0};

#pragma unroll 1
        for (int kt0 = 0; kt0 < htiles; kt0 += k_kt_blk) {
            const int cur_kt = min(k_kt_blk, htiles - kt0);
            for (int k = warp; k < cur_kt; k += k_warps) {
                const int kt = kt0 + k;
                const uint4* pt = tile + kt * 64;
                s_w0[k][lane] = l2::ld_stream_256b<l2::Evict::first>(pt + lane, pol);
                s_w1[k][lane] = l2::ld_stream_256b<l2::Evict::first>(pt + 32 + lane, pol);
                s_w2a[k][lane] = la ? ld_u2_stream(p2a + kt * 4 + t, pol) : make_uint2(0u, 0u);
                s_w2b[k][lane] = lb ? ld_u2_stream(p2b + kt * 4 + t, pol) : make_uint2(0u, 0u);
            }
            __syncthreads();

            if (grp * 4 < m_count) {
#pragma unroll 1
                for (int k = 0; k < cur_kt; ++k) {
                    const int kt = kt0 + k;
                    const uint4 w0 = s_w0[k][lane];
                    const uint4 w1 = s_w1[k][lane];
                    const uint2 w2a = s_w2a[k][lane];
                    const uint2 w2b = s_w2b[k][lane];
                    const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
                    const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
                    const uint32_t a2[4] = {w2a.x, w2b.x, w2a.y, w2b.y};
                    const uint2* bt = b_s8 + static_cast<std::size_t>(grp * htiles + kt) * 256;
                    mma_s8_plane_accum_3planes_gmem<32>(c0, c1, c2, a0, a1, a2, bt, lane);
                }
            }
            __syncthreads();
        }

        const int m = grp * 4 + t;
        if (m < m_count) {
            const float2 m01a = la ? __ldg(meta01 + ra) : make_float2(0.0f, 0.0f);
            const float2 m01b = lb ? __ldg(meta01 + rb) : make_float2(0.0f, 0.0f);
            const float a2a = la ? __ldg(meta2 + ra) : 0.0f;
            const float a2b = lb ? __ldg(meta2 + rb) : 0.0f;
            const float dlt = delta_s[m];
            const int32_t sq = sum_q_s[m];
            if (la) {
                finish_pass1_m_row_s8(ra, m, rows, m01a, a2a, c0[0], c0[1], c1[0], c1[1], c2[0],
                                      c2[1], sq, dlt, est_buf, best_e, best_r);
            }
            if (lb) {
                finish_pass1_m_row_s8(rb, m, rows, m01b, a2b, c0[2], c0[3], c1[2], c1[3], c2[2],
                                      c2[3], sq, dlt, est_buf, best_e, best_r);
            }
        }
    }

    warp_reduce_best<4>(best_e, best_r);
    const int m = grp * 4 + t;
    if (g == 0 && m < m_count) {
        hdr->cta_cand_est[m][blockIdx.x] = best_e;
        hdr->cta_cand_row[m][blockIdx.x] = best_r;
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(512, 1)
seed_exact_kernel(const __nv_bfloat16* __restrict__ x_bf16, weights::Dense w, int pass1_ctas,
                  float softcap, ScratchHeader* __restrict__ hdr) {
    __shared__ float top32_est[32];
    __shared__ int32_t top32_row[32];
    __shared__ int32_t sel_rows[k_seed_top];
    __shared__ float seed_raw[k_seed_top];

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx = lane * 16 + warp;

    float est = (idx < pass1_ctas) ? hdr->cta_cand_est[m][idx] : -CUDART_INF_F;
    int32_t row = (idx < pass1_ctas) ? hdr->cta_cand_row[m][idx] : -1;
    if (row <= 0) {
        est = -CUDART_INF_F;
        row = -1;
    }

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        float be = est;
        int32_t br = row;
        warp_reduce_best(be, br);
        if (lane == 0) {
            top32_est[warp * 2 + k] = be;
            top32_row[warp * 2 + k] = br;
        }
        if (row == br) {
            est = -CUDART_INF_F;
            row = -1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        const int32_t tr = top32_row[lane];
        float v = (tr > 0) ? top32_est[lane] : -CUDART_INF_F;
        int32_t id = (tr > 0) ? tr : 0x7FFFFFFF;
        warp_sort32_desc(v, id, lane);
        if (lane == 0) sel_rows[0] = 0;
        if (lane < k_seed_top - 1) sel_rows[lane + 1] = (id == 0x7FFFFFFF) ? -1 : id;
    }
    __syncthreads();

    const int g16 = tid >> 4;
    const int gl = tid & 15;
    if (g16 < k_seed_top) {
        const int r = sel_rows[g16];
        const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * w.cols;
        if (r >= 0 && r < w.rows) {
            const float part = exact_dot_partial<Fmt, Layout, 16>(w, r, x_m, gl);
            const float raw_v = group_reduce_sum<16>(part) * RowDecoder<Fmt, Layout>::row_scale(w, r);
            if (gl == 0) seed_raw[g16] = raw_v;
        } else if (gl == 0) {
            seed_raw[g16] = -CUDART_INF_F;
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned long long bp = 0ull;
        float br = -CUDART_INF_F;
        for (int s = 0; s < k_seed_top; ++s) {
            const int sr = sel_rows[s];
            if (sr >= 0 && sr < w.rows) {
                const float raw_v = seed_raw[s];
                if (!isfinite(raw_v)) continue;
                const unsigned long long pk =
                    pack_argmax(apply_softcap(raw_v, softcap), static_cast<uint32_t>(sr));
                if (pk > bp) {
                    bp = pk;
                    br = raw_v;
                }
            }
        }
        hdr->best_packed[m] = bp;
        const float hn = hdr->h_norm[m];
        if (hn == 0.0f) {
            hdr->thresh_raw[m] = 1e30f;
        } else {
            const float mu_h = hdr->mu_dot_h[m];
            const float v_floor =
                (softcap > 0.0f) ? fminf(bf16_prev(round_bf16(br)), softcap * k_softcap_safe_ratio)
                                 : br;
            hdr->thresh_raw[m] = v_floor - k_bound_eps * hn - 1e-4f * fabsf(mu_h) - mu_h;
        }
    }
}

template <int k_stage>
__global__ void __launch_bounds__(256)
filter_kernel(const uint32_t* __restrict__ rad_w, const float* __restrict__ est_buf, int m_count,
              int rows, ScratchHeader* __restrict__ hdr, int32_t* __restrict__ out_rows,
              uint32_t* __restrict__ out_masks) {
    __shared__ float thr[k_max_batch_rows];
    __shared__ float hhn[k_max_batch_rows];
    __shared__ float heps[k_max_batch_rows];
    if (static_cast<int>(threadIdx.x) < m_count) {
        thr[threadIdx.x] = hdr->thresh_raw[threadIdx.x];
        hhn[threadIdx.x] = hdr->h_hat_norm[threadIdx.x];
        heps[threadIdx.x] = hdr->h_err_eps[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int stride = static_cast<int>(gridDim.x) * 256;
    const int base0 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    uint32_t* cnt_ptr = (k_stage == 2) ? &hdr->surv2_count : &hdr->surv3_count;

    for (int r = base0; r < rows; r += stride) {
        const float2 rw = unpack_f16x2(__ldg(rad_w + r));
        uint32_t mask = 0u;
        if constexpr (k_stage == 2) {
            const float e = est_buf[r];
            if (e + fmaf(rw.x, hhn[0], rw.y * heps[0]) >= thr[0]) mask = 1u;
        } else {
            for (int m = 0; m < m_count; ++m) {
                const float e = est_buf[static_cast<std::size_t>(m) * rows + r];
                if (e + fmaf(rw.x, hhn[m], rw.y * heps[m]) >= thr[m]) mask |= (1u << m);
            }
        }
        emit_warp_survivors(mask != 0u, r, mask, lane, cnt_ptr, out_rows, out_masks);
    }
}

template <int H>
__global__ void __launch_bounds__(256)
refine_plane2_b1_m1_kernel(const uint2* __restrict__ plane2, const float* __restrict__ meta2,
                           const uint32_t* __restrict__ r3_w, int cols,
                           ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf,
                           const int32_t* __restrict__ in_rows, int32_t* __restrict__ out_rows,
                           uint32_t* __restrict__ out_masks) {
    const uint32_t n_in =
        hdr->surv2_count;
    if (n_in == 0u) {
        return;
    }

    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    constexpr int k_sb =
        (H > 0) ? (((H / 256) % 3 == 0) ? 3 : (((H / 256) % 2 == 0) ? 2 : 1)) : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 b_smem[k_htiles_cap][32];
    load_b_smem(hdr, 1, htiles, &b_smem[0][0]);

    const float dlt = hdr->h_delta[0];
    const float hhn = hdr->h_hat_norm[0];
    const float heps = hdr->h_err_eps[0];
    const float thr = hdr->thresh_raw[0];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;

        const uint2* pa = plane2 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane2 + static_cast<std::size_t>(rb) * (htiles * 4);

        int32_t c_lo[4] = {0, 0, 0, 0}, c_hi[4] = {0, 0, 0, 0};

#pragma unroll 1
        for (int sb = 0; sb < htiles; sb += k_sb) {
            uint2 wa_v[k_sb], wb_v[k_sb];
            load_plane_subblock<k_sb>(pa, pb, la, lb, sb, t, pol, wa_v, wb_v);
#pragma unroll
            for (int u = 0; u < k_sb; ++u) {
                const uint32_t a2[4] = {wa_v[u].x, wb_v[u].x, wa_v[u].y, wb_v[u].y};
                const uint4 bp = b_smem[sb + u][lane];
                mma_m16n8k256_b1_xor(c_lo, a2, bp.x, bp.y);
                mma_m16n8k256_b1_xor(c_hi, a2, bp.z, bp.w);
            }
        }

        const float d2a = finish_b16_dot<H>(fold_b16_lane(c_lo, c_hi, 0, t), dlt, cols);
        const float d2b = finish_b16_dot<H>(fold_b16_lane(c_lo, c_hi, 2, t), dlt, cols);
        finish_refine2_m1(t, lane, la, lb, ra, rb, d2a, d2b, meta2, r3_w, hhn, heps, thr, hdr,
                          est_buf, out_rows, out_masks);
    }
}

template <int H, int k_m_cap>
__global__ void __launch_bounds__(256)
refine_plane3_b1_kernel(int m_count, const uint2* __restrict__ plane3,
                        const float4* __restrict__ meta3, int rows, int cols,
                        ScratchHeader* __restrict__ hdr, const float* __restrict__ est_buf,
                        const int32_t* __restrict__ in_rows, const uint32_t* __restrict__ in_masks,
                        int32_t* __restrict__ out_rows, uint32_t* __restrict__ out_masks) {
    const uint32_t n_in =
        hdr->surv3_count;
    if (n_in == 0u) {
        return;
    }

    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    constexpr bool k_use_bsmem =
        (static_cast<std::size_t>(k_m_cap) * static_cast<std::size_t>(k_htiles_cap) * 512u <=
         32768u);
    constexpr int k_sm_m = k_use_bsmem ? k_m_cap : 1;
    constexpr int k_sm_t = k_use_bsmem ? k_htiles_cap : 1;
    constexpr int k_sb =
        (H > 0) ? (((H / 256) % 3 == 0) ? 3 : (((H / 256) % 2 == 0) ? 2 : 1)) : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint4 b_smem[k_sm_m][k_sm_t][32];
    __shared__ float delta_s[k_m_cap];
    __shared__ float hhn_s[k_m_cap];
    __shared__ float heps_s[k_m_cap];
    __shared__ float thr_s[k_m_cap];

    if (static_cast<int>(threadIdx.x) < m_count) {
        const int m = threadIdx.x;
        delta_s[m] = hdr->h_delta[m];
        hhn_s[m] = hdr->h_hat_norm[m];
        heps_s[m] = hdr->h_err_eps[m];
        thr_s[m] = hdr->thresh_raw[m];
    }
    if constexpr (k_use_bsmem) {
        load_b_smem(hdr, m_count, htiles, &b_smem[0][0][0]);
    } else {
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;
        const uint32_t ima = la ? static_cast<uint32_t>(in_masks[ia]) : 0u;
        const uint32_t imb = lb ? static_cast<uint32_t>(in_masks[ib]) : 0u;

        const uint32_t tile_mask = warp_reduce_or(ima | imb);

        const uint2* pa = plane3 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane3 + static_cast<std::size_t>(rb) * (htiles * 4);

        int32_t acc_a[k_m_cap], acc_b[k_m_cap];
#pragma unroll
        for (int m = 0; m < k_m_cap; ++m) {
            acc_a[m] = 0;
            acc_b[m] = 0;
        }

#pragma unroll 1
        for (int sb = 0; sb < htiles; sb += k_sb) {
            uint2 wa_v[k_sb], wb_v[k_sb];
            load_plane_subblock<k_sb>(pa, pb, la, lb, sb, t, pol, wa_v, wb_v);
#pragma unroll
            for (int u = 0; u < k_sb; ++u) {
                const uint32_t a3[4] = {wa_v[u].x, wb_v[u].x, wa_v[u].y, wb_v[u].y};
                const int kt = sb + u;
#pragma unroll
                for (int m = 0; m < k_m_cap; ++m) {
                    if ((tile_mask & (1u << m)) != 0u) {
                        uint4 bp;
                        if constexpr (k_use_bsmem) {
                            bp = b_smem[m][kt][lane];
                        } else {
                            bp = hdr->b_planes[(m * htiles + kt) * 32 + lane];
                        }
                        mma_b16_accum(a3, bp, t, acc_a[m], acc_b[m]);
                    }
                }
            }
        }

        const bool my_valid = (t == 0 && la) || (t == 1 && lb);
        const int my_r = (t == 0) ? ra : rb;
        const uint32_t my_im = (t == 0) ? ima : imb;
        const float4 m3 = my_valid ? __ldg(meta3 + my_r) : make_float4(0, 0, 0, 0);
        uint32_t out_mask = 0u;

#pragma unroll
        for (int m = 0; m < k_m_cap; ++m) {
            if ((tile_mask & (1u << m)) != 0u) {
                const float d3a = finish_b16_dot<H>(acc_a[m], delta_s[m], cols);
                const float d3b = finish_b16_dot<H>(acc_b[m], delta_s[m], cols);
                if (my_valid && (my_im & (1u << m)) &&
                    eval_refine3_row(m3, (t == 0) ? d3a : d3b,
                                     est_buf[static_cast<std::size_t>(m) * rows + my_r], hhn_s[m],
                                     heps_s[m], thr_s[m])) {
                    out_mask |= (1u << m);
                }
            }
        }

        emit_warp_survivors(out_mask != 0u, my_r, out_mask, lane, &hdr->surv4_count, out_rows,
                            out_masks);
    }
}

template <int H>
__global__ void __launch_bounds__(256)
refine_plane2_s8_m1_kernel(const uint2* __restrict__ plane2, const float* __restrict__ meta2,
                           const uint32_t* __restrict__ r3_w, int cols,
                           ScratchHeader* __restrict__ hdr, float* __restrict__ est_buf,
                           const int32_t* __restrict__ in_rows, int32_t* __restrict__ out_rows,
                           uint32_t* __restrict__ out_masks) {
    const uint32_t n_in =
        hdr->surv2_count;
    if (n_in == 0u) {
        return;
    }

    constexpr int k_htiles_cap = (H > 0) ? (H / 256) : k_max_k_tiles;
    constexpr int k_sb =
        (H > 0) ? (((H / 256) % 3 == 0) ? 3 : (((H / 256) % 2 == 0) ? 2 : 1)) : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 b_smem[1][k_htiles_cap][8][8];
    load_b_s8_smem<k_htiles_cap, 1, 8>(hdr, htiles, b_smem);

    const float dlt = hdr->h_delta[0];
    const int32_t sum_q = hdr->h_sum_q[0];
    const float hhn = hdr->h_hat_norm[0];
    const float heps = hdr->h_err_eps[0];
    const float thr = hdr->thresh_raw[0];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;

        const uint2* pa = plane2 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane2 + static_cast<std::size_t>(rb) * (htiles * 4);

        int32_t c[4] = {0, 0, 0, 0};

#pragma unroll 1
        for (int sb = 0; sb < htiles; sb += k_sb) {
            uint2 wa_v[k_sb], wb_v[k_sb];
            load_plane_subblock<k_sb>(pa, pb, la, lb, sb, t, pol, wa_v, wb_v);
#pragma unroll
            for (int u = 0; u < k_sb; ++u) {
                const uint32_t a2[4] = {wa_v[u].x, wb_v[u].x, wa_v[u].y, wb_v[u].y};
                mma_s8_plane_accum<8>(c, a2, b_smem[0][sb + u], lane);
            }
        }

        const float d2a = finish_s8_dot(c[0], c[1], sum_q, dlt);
        const float d2b = __shfl_sync(0xFFFFFFFFu, finish_s8_dot(c[2], c[3], sum_q, dlt), g * 4);
        finish_refine2_m1(t, lane, la, lb, ra, rb, d2a, d2b, meta2, r3_w, hhn, heps, thr, hdr,
                          est_buf, out_rows, out_masks);
    }
}

template <int H, int k_m_cap>
__global__ void __launch_bounds__(256)
refine_plane3_s8_kernel(int m_count, const uint2* __restrict__ plane3,
                        const float4* __restrict__ meta3, int rows, int cols,
                        ScratchHeader* __restrict__ hdr, const float* __restrict__ est_buf,
                        const int32_t* __restrict__ in_rows, const uint32_t* __restrict__ in_masks,
                        int32_t* __restrict__ out_rows, uint32_t* __restrict__ out_masks) {
    const uint32_t n_in =
        hdr->surv3_count;
    if (n_in == 0u) {
        return;
    }

    constexpr bool k_use_bsmem = (H > 0 && H <= 2304);
    constexpr int k_sb =
        (H > 0) ? (((H / 256) % 3 == 0) ? 3 : (((H / 256) % 2 == 0) ? 2 : 1)) : 1;
    constexpr int k_mg = (k_m_cap + 3) / 4;
    constexpr int k_b_lanes = (k_m_cap == 1) ? 8 : 32;
    constexpr int k_sm_mg = k_use_bsmem ? k_mg : 1;
    constexpr int k_sm_t = k_use_bsmem ? (H / 256) : 1;
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 b_smem[k_sm_mg][k_sm_t][8][k_b_lanes];
    __shared__ float delta_s[k_m_cap];
    __shared__ int32_t sum_q_s[k_m_cap];
    __shared__ float hhn_s[k_m_cap];
    __shared__ float heps_s[k_m_cap];
    __shared__ float thr_s[k_m_cap];

    if (static_cast<int>(threadIdx.x) < m_count) {
        const int m = static_cast<int>(threadIdx.x);
        delta_s[m] = hdr->h_delta[m];
        sum_q_s[m] = hdr->h_sum_q[m];
        hhn_s[m] = hdr->h_hat_norm[m];
        heps_s[m] = hdr->h_err_eps[m];
        thr_s[m] = hdr->thresh_raw[m];
    }
    if constexpr (k_use_bsmem) {
        load_b_s8_smem<k_sm_t, k_sm_mg, k_b_lanes>(hdr, htiles, b_smem);
    } else {
        __syncthreads();
    }
    const auto* b_s8 = reinterpret_cast<const uint2*>(&hdr->b_planes[0]);

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;
        const uint32_t ima = la ? static_cast<uint32_t>(in_masks[ia]) : 0u;
        const uint32_t imb = lb ? static_cast<uint32_t>(in_masks[ib]) : 0u;

        const uint32_t tile_mask = warp_reduce_or(ima | imb);

        const uint2* pa = plane3 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane3 + static_cast<std::size_t>(rb) * (htiles * 4);

        int32_t c[k_mg][4];
#pragma unroll
        for (int grp = 0; grp < k_mg; ++grp) {
#pragma unroll
            for (int i = 0; i < 4; ++i) c[grp][i] = 0;
        }

#pragma unroll 1
        for (int sb = 0; sb < htiles; sb += k_sb) {
            uint2 wa_v[k_sb], wb_v[k_sb];
            load_plane_subblock<k_sb>(pa, pb, la, lb, sb, t, pol, wa_v, wb_v);
#pragma unroll
            for (int u = 0; u < k_sb; ++u) {
                const uint32_t a3[4] = {wa_v[u].x, wb_v[u].x, wa_v[u].y, wb_v[u].y};
                const int kt = sb + u;
#pragma unroll
                for (int grp = 0; grp < k_mg; ++grp) {
                    if (((tile_mask >> (grp * 4)) & 0xFu) != 0u) {
                        if constexpr (k_use_bsmem) {
                            mma_s8_plane_accum<k_b_lanes>(c[grp], a3, b_smem[grp][kt], lane);
                        } else {
                            const uint2* bt =
                                b_s8 + static_cast<std::size_t>(grp * htiles + kt) * 256;
                            mma_s8_plane_accum_gmem<k_b_lanes>(c[grp], a3, bt, lane);
                        }
                    }
                }
            }
        }

        const float4 m3a = la ? __ldg(meta3 + ra) : make_float4(0, 0, 0, 0);
        const float4 m3b = lb ? __ldg(meta3 + rb) : make_float4(0, 0, 0, 0);
        uint32_t mask_a = 0u;
        uint32_t mask_b = 0u;

#pragma unroll
        for (int grp = 0; grp < k_mg; ++grp) {
            const int m = grp * 4 + t;
            if (m < m_count && ((tile_mask >> (grp * 4)) & 0xFu) != 0u) {
                const float dlt = delta_s[m];
                const int32_t sq = sum_q_s[m];
                const float* est_m = est_buf + static_cast<std::size_t>(m) * rows;
                if (la && (ima & (1u << m)) &&
                    eval_refine3_row(m3a, finish_s8_dot(c[grp][0], c[grp][1], sq, dlt), est_m[ra],
                                     hhn_s[m], heps_s[m], thr_s[m])) {
                    mask_a |= (1u << m);
                }
                if (lb && (imb & (1u << m)) &&
                    eval_refine3_row(m3b, finish_s8_dot(c[grp][2], c[grp][3], sq, dlt), est_m[rb],
                                     hhn_s[m], heps_s[m], thr_s[m])) {
                    mask_b |= (1u << m);
                }
            }
        }

        mask_a |= __shfl_xor_sync(0xFFFFFFFFu, mask_a, 1);
        mask_a |= __shfl_xor_sync(0xFFFFFFFFu, mask_a, 2);
        mask_b |= __shfl_xor_sync(0xFFFFFFFFu, mask_b, 1);
        mask_b |= __shfl_xor_sync(0xFFFFFFFFu, mask_b, 2);

        const int my_r = (t == 0) ? ra : rb;
        const uint32_t my_mask = (t == 0 && la) ? mask_a : ((t == 1 && lb) ? mask_b : 0u);
        emit_warp_survivors(my_mask != 0u, my_r, my_mask, lane, &hdr->surv4_count, out_rows,
                            out_masks);
    }
}

template <int H>
__global__ void __launch_bounds__(256, 2)
refine_plane3_b1_wide_kernel(int m_count, const uint2* __restrict__ plane3,
                             const float4* __restrict__ meta3, int rows, int cols,
                             ScratchHeader* __restrict__ hdr, const float* __restrict__ est_buf,
                             const int32_t* __restrict__ in_rows,
                             const uint32_t* __restrict__ in_masks,
                             int32_t* __restrict__ out_rows, uint32_t* __restrict__ out_masks) {
    const uint32_t n_in = hdr->surv3_count;
    if (n_in == 0u) return;

    constexpr int k_kt_blk = (H == 2048) ? 8 : ((H == 2304) ? 9 : 4);
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 s_w3a[8][k_kt_blk][32];
    __shared__ uint2 s_w3b[8][k_kt_blk][32];
    __shared__ float delta_s[k_max_batch_rows];
    __shared__ float hhn_s[k_max_batch_rows];
    __shared__ float heps_s[k_max_batch_rows];
    __shared__ float thr_s[k_max_batch_rows];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_count) {
        delta_s[tid] = hdr->h_delta[tid];
        hhn_s[tid] = hdr->h_hat_norm[tid];
        heps_s[tid] = hdr->h_err_eps[tid];
        thr_s[tid] = hdr->thresh_raw[tid];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;
        const uint32_t ima = la ? in_masks[ia] : 0u;
        const uint32_t imb = lb ? in_masks[ib] : 0u;
        const uint32_t tile_mask = warp_reduce_or(ima | imb);
        if (tile_mask == 0u) continue;

        const uint2* pa = plane3 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane3 + static_cast<std::size_t>(rb) * (htiles * 4);
        const bool my_valid = (t == 0 && la) || (t == 1 && lb);
        const int my_r = (t == 0) ? ra : rb;
        const uint32_t my_im = (t == 0) ? ima : imb;
        const float4 m3 = my_valid ? __ldg(meta3 + my_r) : make_float4(0, 0, 0, 0);
        uint32_t out_mask = 0u;

        if (htiles <= k_kt_blk) {
#pragma unroll 1
            for (int kt = 0; kt < htiles; ++kt) {
                s_w3a[warp][kt][lane] = la ? ld_u2_stream(pa + kt * 4 + t, pol) : make_uint2(0u, 0u);
                s_w3b[warp][kt][lane] = lb ? ld_u2_stream(pb + kt * 4 + t, pol) : make_uint2(0u, 0u);
            }
            uint32_t rem = tile_mask;
            while (rem != 0u) {
                const int m = __ffs(static_cast<int>(rem)) - 1;
                rem &= (rem - 1u);
                int32_t acc_a = 0;
                int32_t acc_b = 0;
#pragma unroll 1
                for (int kt = 0; kt < htiles; ++kt) {
                    const uint2 w3a = s_w3a[warp][kt][lane];
                    const uint2 w3b = s_w3b[warp][kt][lane];
                    const uint32_t a3[4] = {w3a.x, w3b.x, w3a.y, w3b.y};
                    const uint4 bp =
                        hdr->b_planes[(static_cast<std::size_t>(m) * htiles + kt) * 32 + lane];
                    mma_b16_accum(a3, bp, t, acc_a, acc_b);
                }
                const float d3a = finish_b16_dot<H>(acc_a, delta_s[m], cols);
                const float d3b = finish_b16_dot<H>(acc_b, delta_s[m], cols);
                if (my_valid && (my_im & (1u << m)) != 0u &&
                    eval_refine3_row(m3, (t == 0) ? d3a : d3b,
                                     est_buf[static_cast<std::size_t>(m) * rows + my_r], hhn_s[m],
                                     heps_s[m], thr_s[m])) {
                    out_mask |= (1u << m);
                }
            }
        } else {
            uint32_t rem = tile_mask;
            while (rem != 0u) {
                const int m = __ffs(static_cast<int>(rem)) - 1;
                rem &= (rem - 1u);
                int32_t acc_a = 0;
                int32_t acc_b = 0;
#pragma unroll 1
                for (int kt = 0; kt < htiles; ++kt) {
                    const uint2 w3a = la ? ld_u2_stream(pa + kt * 4 + t, pol) : make_uint2(0u, 0u);
                    const uint2 w3b = lb ? ld_u2_stream(pb + kt * 4 + t, pol) : make_uint2(0u, 0u);
                    const uint32_t a3[4] = {w3a.x, w3b.x, w3a.y, w3b.y};
                    const uint4 bp =
                        hdr->b_planes[(static_cast<std::size_t>(m) * htiles + kt) * 32 + lane];
                    mma_b16_accum(a3, bp, t, acc_a, acc_b);
                }
                const float d3a = finish_b16_dot<H>(acc_a, delta_s[m], cols);
                const float d3b = finish_b16_dot<H>(acc_b, delta_s[m], cols);
                if (my_valid && (my_im & (1u << m)) != 0u &&
                    eval_refine3_row(m3, (t == 0) ? d3a : d3b,
                                     est_buf[static_cast<std::size_t>(m) * rows + my_r], hhn_s[m],
                                     heps_s[m], thr_s[m])) {
                    out_mask |= (1u << m);
                }
            }
        }
        emit_warp_survivors(out_mask != 0u, my_r, out_mask, lane, &hdr->surv4_count, out_rows,
                            out_masks);
    }
}

template <int H>
__global__ void __launch_bounds__(256, 2)
refine_plane3_s8_wide_kernel(int m_count, const uint2* __restrict__ plane3,
                             const float4* __restrict__ meta3, int rows, int cols,
                             ScratchHeader* __restrict__ hdr, const float* __restrict__ est_buf,
                             const int32_t* __restrict__ in_rows,
                             const uint32_t* __restrict__ in_masks,
                             int32_t* __restrict__ out_rows, uint32_t* __restrict__ out_masks) {
    const uint32_t n_in = hdr->surv3_count;
    if (n_in == 0u) return;

    constexpr int k_kt_blk = (H == 2048) ? 8 : ((H == 2304) ? 9 : 4);
    const int htiles = (H > 0) ? (H / 256) : (cols >> 8);
    __shared__ uint2 s_w3a[8][k_kt_blk][32];
    __shared__ uint2 s_w3b[8][k_kt_blk][32];
    __shared__ float delta_s[k_max_batch_rows];
    __shared__ int32_t sum_q_s[k_max_batch_rows];
    __shared__ float hhn_s[k_max_batch_rows];
    __shared__ float heps_s[k_max_batch_rows];
    __shared__ float thr_s[k_max_batch_rows];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < m_count) {
        delta_s[tid] = hdr->h_delta[tid];
        sum_q_s[tid] = hdr->h_sum_q[tid];
        hhn_s[tid] = hdr->h_hat_norm[tid];
        heps_s[tid] = hdr->h_err_eps[tid];
        thr_s[tid] = hdr->thresh_raw[tid];
    }
    __syncthreads();

    const auto* b_s8 = reinterpret_cast<const uint2*>(&hdr->b_planes[0]);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const int n_grps = (m_count + 3) >> 2;

    const uint32_t step_rows = static_cast<uint32_t>(gridDim.x) * 128u;
    for (uint32_t idx0 = (static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(warp)) * 16u;
         idx0 < n_in; idx0 += step_rows) {
        const uint32_t ia = idx0 + static_cast<uint32_t>(g);
        const uint32_t ib = idx0 + static_cast<uint32_t>(g + 8);
        const bool la = (ia < n_in);
        const bool lb = (ib < n_in);
        const int ra = la ? in_rows[ia] : 0;
        const int rb = lb ? in_rows[ib] : 0;
        const uint32_t ima = la ? in_masks[ia] : 0u;
        const uint32_t imb = lb ? in_masks[ib] : 0u;
        const uint32_t tile_mask = warp_reduce_or(ima | imb);
        if (tile_mask == 0u) continue;

        const uint2* pa = plane3 + static_cast<std::size_t>(ra) * (htiles * 4);
        const uint2* pb = plane3 + static_cast<std::size_t>(rb) * (htiles * 4);
        const float4 m3a = la ? __ldg(meta3 + ra) : make_float4(0, 0, 0, 0);
        const float4 m3b = lb ? __ldg(meta3 + rb) : make_float4(0, 0, 0, 0);
        uint32_t mask_a = 0u;
        uint32_t mask_b = 0u;

        if (htiles <= k_kt_blk) {
#pragma unroll 1
            for (int kt = 0; kt < htiles; ++kt) {
                s_w3a[warp][kt][lane] = la ? ld_u2_stream(pa + kt * 4 + t, pol) : make_uint2(0u, 0u);
                s_w3b[warp][kt][lane] = lb ? ld_u2_stream(pb + kt * 4 + t, pol) : make_uint2(0u, 0u);
            }
            for (int grp = 0; grp < n_grps; ++grp) {
                if (((tile_mask >> (grp * 4)) & 0xFu) == 0u) continue;
                int32_t c[4] = {0, 0, 0, 0};
#pragma unroll 1
                for (int kt = 0; kt < htiles; ++kt) {
                    const uint2 w3a = s_w3a[warp][kt][lane];
                    const uint2 w3b = s_w3b[warp][kt][lane];
                    const uint32_t a3[4] = {w3a.x, w3b.x, w3a.y, w3b.y};
                    const uint2* bt = b_s8 + static_cast<std::size_t>(grp * htiles + kt) * 256;
                    mma_s8_plane_accum_gmem<32>(c, a3, bt, lane);
                }
                const int m = grp * 4 + t;
                if (m < m_count) {
                    const float dlt = delta_s[m];
                    const int32_t sq = sum_q_s[m];
                    const float* est_m = est_buf + static_cast<std::size_t>(m) * rows;
                    if (la && (ima & (1u << m)) != 0u &&
                        eval_refine3_row(m3a, finish_s8_dot(c[0], c[1], sq, dlt), est_m[ra],
                                         hhn_s[m], heps_s[m], thr_s[m])) {
                        mask_a |= (1u << m);
                    }
                    if (lb && (imb & (1u << m)) != 0u &&
                        eval_refine3_row(m3b, finish_s8_dot(c[2], c[3], sq, dlt), est_m[rb],
                                         hhn_s[m], heps_s[m], thr_s[m])) {
                        mask_b |= (1u << m);
                    }
                }
            }
        } else {
            for (int grp = 0; grp < n_grps; ++grp) {
                if (((tile_mask >> (grp * 4)) & 0xFu) == 0u) continue;
                int32_t c[4] = {0, 0, 0, 0};
#pragma unroll 1
                for (int kt = 0; kt < htiles; ++kt) {
                    const uint2 w3a = la ? ld_u2_stream(pa + kt * 4 + t, pol) : make_uint2(0u, 0u);
                    const uint2 w3b = lb ? ld_u2_stream(pb + kt * 4 + t, pol) : make_uint2(0u, 0u);
                    const uint32_t a3[4] = {w3a.x, w3b.x, w3a.y, w3b.y};
                    const uint2* bt = b_s8 + static_cast<std::size_t>(grp * htiles + kt) * 256;
                    mma_s8_plane_accum_gmem<32>(c, a3, bt, lane);
                }
                const int m = grp * 4 + t;
                if (m < m_count) {
                    const float dlt = delta_s[m];
                    const int32_t sq = sum_q_s[m];
                    const float* est_m = est_buf + static_cast<std::size_t>(m) * rows;
                    if (la && (ima & (1u << m)) != 0u &&
                        eval_refine3_row(m3a, finish_s8_dot(c[0], c[1], sq, dlt), est_m[ra],
                                         hhn_s[m], heps_s[m], thr_s[m])) {
                        mask_a |= (1u << m);
                    }
                    if (lb && (imb & (1u << m)) != 0u &&
                        eval_refine3_row(m3b, finish_s8_dot(c[2], c[3], sq, dlt), est_m[rb],
                                         hhn_s[m], heps_s[m], thr_s[m])) {
                        mask_b |= (1u << m);
                    }
                }
            }
        }
        mask_a |= __shfl_xor_sync(0xFFFFFFFFu, mask_a, 1);
        mask_a |= __shfl_xor_sync(0xFFFFFFFFu, mask_a, 2);
        mask_b |= __shfl_xor_sync(0xFFFFFFFFu, mask_b, 1);
        mask_b |= __shfl_xor_sync(0xFFFFFFFFu, mask_b, 2);

        const int my_r = (t == 0) ? ra : rb;
        const uint32_t my_mask = (t == 0 && la) ? mask_a : ((t == 1 && lb) ? mask_b : 0u);
        emit_warp_survivors(my_mask != 0u, my_r, my_mask, lane, &hdr->surv4_count, out_rows,
                            out_masks);
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(256, 2)
verify_finalize_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count, weights::Dense w,
                       float softcap, ScratchHeader* __restrict__ hdr,
                       const int32_t* __restrict__ surv4_rows,
                       const uint32_t* __restrict__ surv4_masks, int32_t* __restrict__ out,
                       Stats* __restrict__ stats_dev) {
    __shared__ unsigned long long cta_best[k_max_batch_rows];
    __shared__ uint8_t s_am[8][k_max_batch_rows];
    __shared__ float s_acc[8][k_max_batch_rows];
    __shared__ bool is_last;

    if (static_cast<int>(threadIdx.x) < m_count) cta_best[threadIdx.x] = 0ull;
    __syncthreads();

    const uint32_t n4 = hdr->surv4_count;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t total_warps = static_cast<uint32_t>(gridDim.x) * 8u;

    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x) * 8u + static_cast<uint32_t>(wid);
         idx < n4; idx += total_warps) {
        const int r = surv4_rows[idx];
        const uint32_t mask = surv4_masks[idx];
        if (mask == 0u) continue;
        const float sc = RowDecoder<Fmt, Layout>::row_scale(w, r);
        if ((mask & (mask - 1u)) != 0u) {
            const int nm = __popc(mask);
            if (lane == 0) {
                uint32_t rem = mask;
                int j = 0;
                while (rem != 0u) {
                    s_am[wid][j++] = static_cast<uint8_t>(__ffs(static_cast<int>(rem)) - 1);
                    rem &= rem - 1u;
                }
            }
            __syncwarp();
            if (nm <= k_max_rows) {
                float parts[k_max_rows];
                exact_dot_warp_compact8<Fmt, Layout>(w, r, x_bf16, s_am[wid], nm, lane, parts);
#pragma unroll
                for (int j = 0; j < k_max_rows; ++j) {
                    if (j < nm) {
                        const float raw_v = group_reduce_sum<32>(parts[j]) * sc;
                        if (lane == 0 && isfinite(raw_v)) {
                            atomicMax(&cta_best[s_am[wid][j]],
                                      pack_argmax(apply_softcap(raw_v, softcap),
                                                  static_cast<uint32_t>(r)));
                        }
                    }
                }
            } else {
                exact_dot_warp_wide<Fmt, Layout>(w, r, x_bf16, s_am[wid], nm, lane, s_acc[wid]);
                if (lane < nm) {
                    const float raw_v = s_acc[wid][lane] * sc;
                    if (isfinite(raw_v)) {
                        atomicMax(&cta_best[s_am[wid][lane]],
                                  pack_argmax(apply_softcap(raw_v, softcap),
                                              static_cast<uint32_t>(r)));
                    }
                }
            }
            continue;
        }
        const int m = __ffs(static_cast<int>(mask)) - 1;
        const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * w.cols;
        const float part = exact_dot_partial<Fmt, Layout, 32>(w, r, x_m, lane);
        const float raw_v = group_reduce_sum<32>(part) * sc;
        if (lane == 0 && isfinite(raw_v)) {
            atomicMax(&cta_best[m],
                      pack_argmax(apply_softcap(raw_v, softcap), static_cast<uint32_t>(r)));
        }
    }

    __syncthreads();
    if (static_cast<int>(threadIdx.x) < m_count && cta_best[threadIdx.x] != 0ull) {
        atomicMax(&hdr->best_packed[threadIdx.x], cta_best[threadIdx.x]);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t done = atom_add_acq_rel_gpu(&hdr->done_ctas, 1u);
        is_last = (done + 1u == gridDim.x);
    }
    __syncthreads();
    if (!is_last) return;

    if (static_cast<int>(threadIdx.x) < m_count) {
        const int m = static_cast<int>(threadIdx.x);
        const unsigned long long bp = __ldcg(&hdr->best_packed[m]);
        out[m] = (bp == 0ull || !isfinite(hdr->h_norm[m]))
                     ? -1
                     : static_cast<int32_t>(unpack_argmax_index(bp));
    }
    if (threadIdx.x == 0 && stats_dev != nullptr) {
        stats_dev->surv2_rows = (m_count == 1) ? hdr->surv2_count : static_cast<uint32_t>(w.rows);
        stats_dev->surv3_rows = hdr->surv3_count;
        stats_dev->surv4_rows = hdr->surv4_count;
        stats_dev->total_rows = static_cast<uint32_t>(w.rows);
    }
}

__device__ __forceinline__ void insert_topk_unique_smem(float* sm_vals, int32_t* sm_ids, int top_k,
                                                        float v, int32_t id) {
    if (!common::topk_better(v, id, sm_vals[top_k - 1], sm_ids[top_k - 1])) return;
    for (int i = 0; i < top_k; ++i) {
        if (sm_ids[i] == id) return;
    }
    common::insert_topk_smem(sm_vals, sm_ids, top_k, v, id);
}

__device__ __forceinline__ void bitonic_merge64_load(const float* sv, const int32_t* si, int w_loc,
                                                     int lane, bool mirror_b, float& v,
                                                     int32_t& id) {
    const int idx_b = mirror_b ? (63 - lane) : (lane + 32);
    const float va = sv[lane];
    const int32_t ida = si[lane];
    const float vb = sv[idx_b];
    const int32_t idb = si[idx_b];
    const bool a_better = common::topk_better(va, ida, vb, idb);
    v = (w_loc == 0) ? (a_better ? va : vb) : (a_better ? vb : va);
    id = (w_loc == 0) ? (a_better ? ida : idb) : (a_better ? idb : ida);
    common::warp_bitonic_merge32_desc(v, id, lane);
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(512, 1)
seed_topk_exact_kernel(const __nv_bfloat16* __restrict__ x_bf16, weights::Dense w, int n_cands,
                       int top_k, bool round_bf16_out, ScratchHeader* __restrict__ hdr) {
    __shared__ int32_t sel_rows[k_seed_topk_pool];
    __shared__ float seed_vals[k_seed_topk_pool];
    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_vals2[k_max_top_k];
    __shared__ int32_t sm_ids2[k_max_top_k];
    __shared__ int n_sel_s;

    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float h_norm_m = hdr->h_norm[m];
    if (!isfinite(h_norm_m)) {
        if (tid < top_k) {
            hdr->seed_topk_vals[m][tid] = -CUDART_INF_F;
            hdr->seed_topk_ids[m][tid] = 0x7FFFFFFF;
        }
        if (tid == 0) hdr->thresh_raw[m] = CUDART_INF_F;
        return;
    }
    if (h_norm_m == 0.0f) {
        if (tid < top_k) {
            hdr->seed_topk_vals[m][tid] = 0.0f;
            hdr->seed_topk_ids[m][tid] = tid;
        }
        if (tid == 0) hdr->thresh_raw[m] = 1e30f;
        return;
    }

    const int per_warp = (top_k > 8) ? 8 : 4;
    const int pool_n = per_warp * 16;
    const int idx = lane * 16 + warp;
    float est = (idx < n_cands) ? hdr->cta_cand_est[m][idx] : -CUDART_INF_F;
    int32_t row = (idx < n_cands) ? hdr->cta_cand_row[m][idx] : -1;
    if (row < 0) {
        est = -CUDART_INF_F;
        row = -1;
    }

    for (int k = 0; k < per_warp; ++k) {
        float be = est;
        int32_t br = row;
        warp_reduce_best(be, br);
        if (lane == 0) sel_rows[warp * per_warp + k] = br;
        if (row == br) {
            est = -CUDART_INF_F;
            row = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n_sel = 0;
        for (int i = 0; i < pool_n; ++i) {
            const int32_t r = sel_rows[i];
            if (r >= 0) sel_rows[n_sel++] = r;
        }
        int r_fill = 0;
        while (n_sel < top_k && r_fill < w.rows) {
            bool dup = false;
            for (int prev = 0; prev < n_sel; ++prev) {
                if (sel_rows[prev] == r_fill) {
                    dup = true;
                    break;
                }
            }
            if (!dup) sel_rows[n_sel++] = r_fill;
            ++r_fill;
        }
        for (int i = n_sel; i < pool_n; ++i) sel_rows[i] = -1;
        n_sel_s = n_sel;
    }
    __syncthreads();

    const int n_sel = n_sel_s;
    const int g16 = tid >> 4;
    const int gl = tid & 15;
    const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * w.cols;
    for (int s = g16; s < n_sel; s += 32) {
        const int r = sel_rows[s];
        const float part = exact_dot_partial<Fmt, Layout, 16>(w, r, x_m, gl);
        const float raw_v = group_reduce_sum<16>(part) * RowDecoder<Fmt, Layout>::row_scale(w, r);
        if (gl == 0) {
            if (isfinite(raw_v)) {
                seed_vals[s] = normalize_zero(round_bf16_out ? round_bf16(raw_v) : raw_v);
            } else {
                seed_vals[s] = -CUDART_INF_F;
                sel_rows[s] = -1;
            }
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int i = warp * 32 + lane;
        const bool valid = (i < n_sel && sel_rows[i] >= 0);
        float v = valid ? seed_vals[i] : -CUDART_INF_F;
        int32_t id = valid ? sel_rows[i] : 0x7FFFFFFF;
        warp_sort32_desc(v, id, lane);
        if (warp < 2) {
            sm_vals[i] = v;
            sm_ids[i] = id;
        } else {
            sm_vals2[i - 64] = v;
            sm_ids2[i - 64] = id;
        }
    }
    __syncthreads();

    float mv = 0.0f;
    int32_t mid = 0;
    if (warp < 4) {
        const bool hi_half = (warp >= 2);
        bitonic_merge64_load(hi_half ? sm_vals2 : sm_vals, hi_half ? sm_ids2 : sm_ids, warp & 1,
                             lane, true, mv, mid);
    }
    __syncthreads();
    if (warp < 4) {
        const bool hi_half = (warp >= 2);
        (hi_half ? sm_vals2 : sm_vals)[(warp & 1) * 32 + lane] = mv;
        (hi_half ? sm_ids2 : sm_ids)[(warp & 1) * 32 + lane] = mid;
    }
    __syncthreads();

    if (n_sel > 64) {
        if (warp < 2) {
            const int i = warp * 32 + lane;
            const float va = sm_vals[i];
            const int32_t ida = sm_ids[i];
            const float vb = sm_vals2[63 - i];
            const int32_t idb = sm_ids2[63 - i];
            const bool a_better = common::topk_better(va, ida, vb, idb);
            sm_vals[i] = a_better ? va : vb;
            sm_ids[i] = a_better ? ida : idb;
        }
        __syncthreads();
        if (warp < 2) bitonic_merge64_load(sm_vals, sm_ids, warp, lane, false, mv, mid);
        __syncthreads();
        if (warp < 2) {
            sm_vals[warp * 32 + lane] = mv;
            sm_ids[warp * 32 + lane] = mid;
        }
        __syncthreads();
    }

    if (tid < top_k) {
        hdr->seed_topk_vals[m][tid] = sm_vals[tid];
        hdr->seed_topk_ids[m][tid] = sm_ids[tid];
    }
    if (tid == top_k - 1) {
        const float v = sm_vals[tid];
        const float hn = hdr->h_norm[m];
        const float mu_h = hdr->mu_dot_h[m];
        const float v_floor = round_bf16_out ? bf16_prev(v) : v;
        hdr->thresh_raw[m] = v_floor - k_bound_eps * hn - 1e-4f * fabsf(mu_h) - mu_h;
    }
}

template <weights::DenseFormat Fmt, weights::DenseLayout Layout>
__global__ void __launch_bounds__(256, 2)
verify_finalize_topk_kernel(const __nv_bfloat16* __restrict__ x_bf16, int m_count, int top_k,
                            bool round_bf16_out, weights::Dense w,
                            ScratchHeader* __restrict__ hdr,
                            const int32_t* __restrict__ surv4_rows,
                            const uint32_t* __restrict__ surv4_masks,
                            float* __restrict__ topk_vals_stage,
                            int32_t* __restrict__ topk_ids_stage, int32_t* __restrict__ ids_out,
                            float* __restrict__ vals_out, Stats* __restrict__ stats_dev) {
    __shared__ float cta_vals[k_max_batch_rows][k_max_top_k];
    __shared__ int32_t cta_ids[k_max_batch_rows][k_max_top_k];
    __shared__ float floor_v[k_max_batch_rows];
    __shared__ int32_t floor_id[k_max_batch_rows];
    __shared__ float wave_vals[k_max_batch_rows][16];
    __shared__ int32_t wave_rows[16];
    __shared__ uint32_t wave_masks[16];
    __shared__ bool is_last;

    static_assert(k_max_top_k <= 64);
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 63) < top_k) {
        const int pk = tid & 63;
        for (int pm = tid >> 6; pm < m_count; pm += 4) {
            cta_vals[pm][pk] = -CUDART_INF_F;
            cta_ids[pm][pk] = 0x7FFFFFFF;
        }
    }
    if (tid < m_count) {
        floor_v[tid] = hdr->seed_topk_vals[tid][top_k - 1];
        floor_id[tid] = hdr->seed_topk_ids[tid][top_k - 1];
    }
    __syncthreads();

    const uint32_t n4 = hdr->surv4_count;
    const int g16 = tid >> 4;
    const int gl = tid & 15;

    for (uint32_t base = static_cast<uint32_t>(blockIdx.x) * 16u; base < n4;
         base += static_cast<uint32_t>(gridDim.x) * 16u) {
        const uint32_t idx = base + static_cast<uint32_t>(g16);
        const bool has_row = (idx < n4);
        const int r = has_row ? surv4_rows[idx] : 0;
        const uint32_t rmask = has_row ? surv4_masks[idx] : 0u;
        const float sc = has_row ? RowDecoder<Fmt, Layout>::row_scale(w, r) : 0.0f;

        uint32_t beat_mask = 0u;
        if (has_row && (rmask & (rmask - 1u)) != 0u) {
            for (int m0 = 0; m0 < m_count; m0 += k_max_rows) {
                const uint32_t sub_mask = (rmask >> m0) & 0xFFu;
                if (sub_mask == 0u) continue;
                const __nv_bfloat16* x_sub = x_bf16 + static_cast<std::size_t>(m0) * w.cols;
                float parts[k_max_rows];
                exact_dot_partial_multi<Fmt, Layout, 16>(w, r, x_sub, sub_mask, gl, parts);
#pragma unroll
                for (int lm = 0; lm < k_max_rows; ++lm) {
                    if ((sub_mask & (1u << lm)) != 0u) {
                        const int m = m0 + lm;
                        const float raw_v = group_reduce_sum<16>(parts[lm]) * sc;
                        if (gl == 0 && isfinite(raw_v)) {
                            const float val =
                                normalize_zero(round_bf16_out ? round_bf16(raw_v) : raw_v);
                            if (common::topk_better(val, r, floor_v[m], floor_id[m])) {
                                wave_vals[m][g16] = val;
                                beat_mask |= (1u << m);
                            }
                        }
                    }
                }
            }
        } else if (has_row && rmask != 0u) {
            const int m = __ffs(static_cast<int>(rmask)) - 1;
            const __nv_bfloat16* x_m = x_bf16 + static_cast<std::size_t>(m) * w.cols;
            const float part = exact_dot_partial<Fmt, Layout, 16>(w, r, x_m, gl);
            const float raw_v = group_reduce_sum<16>(part) * sc;
            if (gl == 0 && isfinite(raw_v)) {
                const float val = normalize_zero(round_bf16_out ? round_bf16(raw_v) : raw_v);
                if (common::topk_better(val, r, floor_v[m], floor_id[m])) {
                    wave_vals[m][g16] = val;
                    beat_mask |= (1u << m);
                }
            }
        }
        if (gl == 0) {
            wave_rows[g16] = has_row ? r : 0x7FFFFFFF;
            wave_masks[g16] = beat_mask;
        }
        if (__syncthreads_or(beat_mask != 0u)) {
            if (tid < m_count) {
                const int m = tid;
                const uint32_t bit = 1u << m;
                for (int i = 0; i < 16; ++i) {
                    if ((wave_masks[i] & bit) != 0u && wave_rows[i] != 0x7FFFFFFF) {
                        insert_topk_unique_smem(cta_vals[m], cta_ids[m], top_k, wave_vals[m][i],
                                                wave_rows[i]);
                    }
                }
                if (common::topk_better(cta_vals[m][top_k - 1], cta_ids[m][top_k - 1], floor_v[m],
                                        floor_id[m])) {
                    floor_v[m] = cta_vals[m][top_k - 1];
                    floor_id[m] = cta_ids[m][top_k - 1];
                }
            }
            __syncthreads();
        }
    }

    const int n_ctas = static_cast<int>(gridDim.x);
    if ((tid & 63) < top_k) {
        const int pk = tid & 63;
        for (int pm = tid >> 6; pm < m_count; pm += 4) {
            const std::size_t out_off =
                (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_ctas) +
                 static_cast<std::size_t>(blockIdx.x)) *
                    static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(pk);
            __stcg(&topk_vals_stage[out_off], cta_vals[pm][pk]);
            __stcg(&topk_ids_stage[out_off], cta_ids[pm][pk]);
        }
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t done = atom_add_acq_rel_gpu(&hdr->done_ctas, 1u);
        is_last = (done + 1u == gridDim.x);
    }
    __syncthreads();
    if (!is_last) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = warp; m < m_count; m += 8) {
        for (int k = lane; k < top_k; k += 32) {
            cta_vals[m][k] = hdr->seed_topk_vals[m][k];
            cta_ids[m][k] = hdr->seed_topk_ids[m][k];
        }
        __syncwarp();

        const int total = n_ctas * top_k;
        const std::size_t row_base = static_cast<std::size_t>(m) * static_cast<std::size_t>(total);
        for (int base = 0; base < total; base += 32) {
            const int idx = base + lane;
            const bool in_bounds = (idx < total);
            const float v =
                in_bounds ? __ldcg(&topk_vals_stage[row_base + static_cast<std::size_t>(idx)])
                          : -CUDART_INF_F;
            const int32_t id =
                in_bounds ? __ldcg(&topk_ids_stage[row_base + static_cast<std::size_t>(idx)])
                          : 0x7FFFFFFF;
            const float kth_v = cta_vals[m][top_k - 1];
            const int32_t kth_id = cta_ids[m][top_k - 1];
            const bool pass =
                in_bounds && (id != 0x7FFFFFFF) && common::topk_better(v, id, kth_v, kth_id);
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, pass);
            while (mask != 0u) {
                const int src = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                const float sv = __shfl_sync(0xFFFFFFFFu, v, src);
                const int32_t si = __shfl_sync(0xFFFFFFFFu, id, src);
                if (lane == 0) insert_topk_unique_smem(cta_vals[m], cta_ids[m], top_k, sv, si);
            }
            __syncwarp();
        }

        for (int k = lane; k < top_k; k += 32) {
            const std::size_t dst =
                static_cast<std::size_t>(m) * static_cast<std::size_t>(top_k) +
                static_cast<std::size_t>(k);
            const int32_t out_id = cta_ids[m][k];
            ids_out[dst] = (out_id == 0x7FFFFFFF) ? -1 : out_id;
            vals_out[dst] = cta_vals[m][k];
        }
    }

    if (tid == 0 && stats_dev != nullptr) {
        stats_dev->surv2_rows = (m_count == 1) ? hdr->surv2_count : static_cast<uint32_t>(w.rows);
        stats_dev->surv3_rows = hdr->surv3_count;
        stats_dev->surv4_rows = hdr->surv4_count;
        stats_dev->total_rows = static_cast<uint32_t>(w.rows);
    }
}

struct DeviceCaps {
    int sms = 0;
    int cc_major = 0;
};

DeviceCaps current_device_caps() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    constexpr int k_max_devs = 32;
    static std::atomic<int> cached_sms[k_max_devs]{};
    static std::atomic<int> cached_cc[k_max_devs]{};
    if (dev >= 0 && dev < k_max_devs) {
        int s = cached_sms[dev].load(std::memory_order_relaxed);
        int c = cached_cc[dev].load(std::memory_order_relaxed);
        if (s > 0 && c > 0) return DeviceCaps{s, c};
        CUDA_CHECK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrComputeCapabilityMajor, dev));
        cached_sms[dev].store(s, std::memory_order_relaxed);
        cached_cc[dev].store(c, std::memory_order_relaxed);
        return DeviceCaps{s, c};
    }
    DeviceCaps caps{};
    CUDA_CHECK(cudaDeviceGetAttribute(&caps.sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&caps.cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    return caps;
}

int resolve_pass1_ctas(const Index& idx, bool use_s8) {
    if (idx.pass1_ctas > 0) return std::min(idx.pass1_ctas, k_max_ctas);
    return default_pass1_ctas(current_device_caps().sms, use_s8 ? MmaMode::s8 : MmaMode::b1_xor);
}

bool resolve_use_s8(const Index& idx) {
    if (idx.mma_mode == MmaMode::s8) return true;
    if (idx.mma_mode == MmaMode::b1_xor) return false;
    return default_mma_mode(current_device_caps().cc_major) == MmaMode::s8;
}

template <typename Fn>
void dispatch_fmt_layout(const weights::Dense& w, Fn&& fn) {
    using F = weights::DenseFormat;
    using L = weights::DenseLayout;
    if (w.layout == L::s8tc_16x32) {
        using LTag = std::integral_constant<L, L::s8tc_16x32>;
        switch (w.format) {
            case F::q4_0: fn(std::integral_constant<F, F::q4_0>{}, LTag{}); return;
            case F::q5_0: fn(std::integral_constant<F, F::q5_0>{}, LTag{}); return;
            case F::q8_0: fn(std::integral_constant<F, F::q8_0>{}, LTag{}); return;
            case F::q3_k: fn(std::integral_constant<F, F::q3_k>{}, LTag{}); return;
            case F::q4_k: fn(std::integral_constant<F, F::q4_k>{}, LTag{}); return;
            case F::q5_k: fn(std::integral_constant<F, F::q5_k>{}, LTag{}); return;
            case F::q6_k: fn(std::integral_constant<F, F::q6_k>{}, LTag{}); return;
            case F::iq4_nl: fn(std::integral_constant<F, F::iq4_nl>{}, LTag{}); return;
            case F::iq4_xs: fn(std::integral_constant<F, F::iq4_xs>{}, LTag{}); return;
            default: SEPPIA_CHECK(false, "head::pruned: unsupported s8tc format");
        }
    }
    using LTag = std::integral_constant<L, L::row_major>;
    switch (w.format) {
        case F::bf16: fn(std::integral_constant<F, F::bf16>{}, LTag{}); return;
        case F::fp8: fn(std::integral_constant<F, F::fp8>{}, LTag{}); return;
        case F::int8: fn(std::integral_constant<F, F::int8>{}, LTag{}); return;
        case F::int4: fn(std::integral_constant<F, F::int4>{}, LTag{}); return;
        case F::q4_0: fn(std::integral_constant<F, F::q4_0>{}, LTag{}); return;
        case F::q5_0: fn(std::integral_constant<F, F::q5_0>{}, LTag{}); return;
        case F::q8_0: fn(std::integral_constant<F, F::q8_0>{}, LTag{}); return;
        case F::q2_k: fn(std::integral_constant<F, F::q2_k>{}, LTag{}); return;
        case F::q3_k: fn(std::integral_constant<F, F::q3_k>{}, LTag{}); return;
        case F::q4_k: fn(std::integral_constant<F, F::q4_k>{}, LTag{}); return;
        case F::q5_k: fn(std::integral_constant<F, F::q5_k>{}, LTag{}); return;
        case F::q6_k: fn(std::integral_constant<F, F::q6_k>{}, LTag{}); return;
        case F::iq4_nl: fn(std::integral_constant<F, F::iq4_nl>{}, LTag{}); return;
        case F::iq4_xs: fn(std::integral_constant<F, F::iq4_xs>{}, LTag{}); return;
        case F::mxfp4: fn(std::integral_constant<F, F::mxfp4>{}, LTag{}); return;
        case F::nvfp4: fn(std::integral_constant<F, F::nvfp4>{}, LTag{}); return;
        default: SEPPIA_CHECK(false, "head::pruned: unsupported format");
    }
}

template <typename Fn>
void dispatch_h(int cols, Fn&& fn) {
    if (cols == 2048) {
        fn(std::integral_constant<int, 2048>{});
    } else if (cols == 2304) {
        fn(std::integral_constant<int, 2304>{});
    } else if (cols == 5120) {
        fn(std::integral_constant<int, 5120>{});
    } else {
        fn(std::integral_constant<int, 0>{});
    }
}

template <int H, int k_m_cap>
void launch_pass1_m(int m, int pass1_ctas, bool use_s8, const Index& idx,
                    const ScratchView& sv, Stream stream) {
    const auto* p01 = reinterpret_cast<const uint4*>(idx.plane01);
    const auto* p2 = reinterpret_cast<const uint2*>(idx.plane2);
    const auto* m01 = reinterpret_cast<const float2*>(idx.meta01);
    const dim3 grid(static_cast<unsigned>(pass1_ctas));
    if (use_s8) {
        pass1_plane012_s8_kernel<H, k_m_cap><<<grid, 256, 0, stream>>>(
            m, p01, p2, m01, idx.meta2, idx.rows, idx.cols, sv.hdr, sv.est);
    } else {
        pass1_plane012_b1_kernel<H, k_m_cap><<<grid, 256, 0, stream>>>(
            m, p01, p2, m01, idx.meta2, idx.rows, idx.cols, sv.hdr, sv.est);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int H, int k_m_cap>
void launch_refine3(int m, int pass1_ctas, bool use_s8, const Index& idx,
                    const ScratchView& sv, Stream stream) {
    const auto* p3 = reinterpret_cast<const uint2*>(idx.plane3);
    const auto* m3 = reinterpret_cast<const float4*>(idx.meta3);
    const dim3 grid(static_cast<unsigned>(pass1_ctas));
    if (use_s8) {
        refine_plane3_s8_kernel<H, k_m_cap><<<grid, 256, 0, stream>>>(
            m, p3, m3, idx.rows, idx.cols, sv.hdr, sv.est, sv.surv3_rows, sv.surv3_masks,
            sv.surv4_rows, sv.surv4_masks);
    } else {
        refine_plane3_b1_kernel<H, k_m_cap><<<grid, 256, 0, stream>>>(
            m, p3, m3, idx.rows, idx.cols, sv.hdr, sv.est, sv.surv3_rows, sv.surv3_masks,
            sv.surv4_rows, sv.surv4_masks);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool IsTopK>
void launch_seed_step(unsigned blocks, const __nv_bfloat16* x_bf16, const weights::Dense& w,
                      int n_cands, int top_k, float softcap, bool round_bf16_out,
                      const ScratchView& sv, Stream stream) {
    dispatch_fmt_layout(w, [&](auto fmt_tag, auto layout_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        constexpr weights::DenseLayout k_layout = decltype(layout_tag)::value;
        if constexpr (IsTopK) {
            (void)softcap;
            seed_topk_exact_kernel<k_fmt, k_layout><<<blocks, 512, 0, stream>>>(
                x_bf16, w, n_cands, top_k, round_bf16_out, sv.hdr);
        } else {
            (void)top_k;
            (void)round_bf16_out;
            seed_exact_kernel<k_fmt, k_layout><<<blocks, 512, 0, stream>>>(
                x_bf16, w, n_cands, softcap, sv.hdr);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

template <int H, bool IsTopK, int k_m_cap>
void launch_multi_stages(const __nv_bfloat16* x_bf16, int m, int pass1_ctas, int n_cands,
                         bool use_s8, int top_k, float softcap, bool round_bf16_out,
                         const weights::Dense& w, const Index& idx, unsigned filter_grid,
                         const ScratchView& sv, Stream stream) {
    launch_pass1_m<H, k_m_cap>(m, pass1_ctas, use_s8, idx, sv, stream);
    launch_seed_step<IsTopK>(static_cast<unsigned>(m), x_bf16, w, n_cands, top_k, softcap,
                             round_bf16_out, sv, stream);
    filter_kernel<3><<<filter_grid, 256, 0, stream>>>(
        idx.r3_w, sv.est, m, idx.rows, sv.hdr, sv.surv3_rows, sv.surv3_masks);
    CUDA_CHECK(cudaGetLastError());
    launch_refine3<H, k_m_cap>(m, pass1_ctas, use_s8, idx, sv, stream);
}

template <int H, bool IsTopK>
void launch_pipeline_h(const __nv_bfloat16* x_bf16, int m, int top_k, float softcap,
                       bool round_bf16_out, const weights::Dense& w, const Index& idx,
                       int32_t* ids_out, float* vals_out, const ScratchView& sv, Stream stream,
                       Stats* stats_dev) {
    const int rows = idx.rows;
    const bool use_s8 = resolve_use_s8(idx);
    const int pass1_ctas = resolve_pass1_ctas(idx, use_s8);
    const int n_cands = pass1_ctas * std::min(8, k_max_ctas / std::max(1, pass1_ctas));
    const unsigned filter_grid =
        static_cast<unsigned>(std::min(pass1_ctas, (rows + 255) / 256));
    const unsigned prep_threads = static_cast<unsigned>((idx.cols / 256) * 32);

    if (use_s8) {
        prep_query_kernel<H, true><<<static_cast<unsigned>(m), prep_threads, 0, stream>>>(
            x_bf16, m, idx.cols, idx.mu, sv.hdr);
    } else {
        prep_query_kernel<H, false><<<static_cast<unsigned>(m), prep_threads, 0, stream>>>(
            x_bf16, m, idx.cols, idx.mu, sv.hdr);
    }
    CUDA_CHECK(cudaGetLastError());

    if (m == 1) {
        const auto* p01 = reinterpret_cast<const uint4*>(idx.plane01);
        const auto* p2 = reinterpret_cast<const uint2*>(idx.plane2);
        const auto* m01 = reinterpret_cast<const float2*>(idx.meta01);
        const dim3 grid(static_cast<unsigned>(pass1_ctas));

        if (use_s8) {
            pass1_plane01_s8_m1_kernel<H><<<grid, 256, 0, stream>>>(
                p01, m01, rows, idx.cols, sv.hdr, sv.est);
        } else {
            pass1_plane01_b1_m1_kernel<H><<<grid, 256, 0, stream>>>(
                p01, m01, rows, idx.cols, sv.hdr, sv.est);
        }
        CUDA_CHECK(cudaGetLastError());

        launch_seed_step<IsTopK>(1u, x_bf16, w, n_cands, top_k, softcap, round_bf16_out, sv,
                                 stream);

        filter_kernel<2><<<filter_grid, 256, 0, stream>>>(
            idx.r2_w, sv.est, 1, rows, sv.hdr, sv.surv2_rows, sv.surv2_masks);
        CUDA_CHECK(cudaGetLastError());

        if (use_s8) {
            refine_plane2_s8_m1_kernel<H><<<grid, 256, 0, stream>>>(
                p2, idx.meta2, idx.r3_w, idx.cols, sv.hdr, sv.est, sv.surv2_rows, sv.surv3_rows,
                sv.surv3_masks);
        } else {
            refine_plane2_b1_m1_kernel<H><<<grid, 256, 0, stream>>>(
                p2, idx.meta2, idx.r3_w, idx.cols, sv.hdr, sv.est, sv.surv2_rows, sv.surv3_rows,
                sv.surv3_masks);
        }
        CUDA_CHECK(cudaGetLastError());

        launch_refine3<H, 1>(1, pass1_ctas, use_s8, idx, sv, stream);
    } else if (m == 2) {
        launch_multi_stages<H, IsTopK, 2>(x_bf16, m, pass1_ctas, n_cands, use_s8, top_k, softcap,
                                          round_bf16_out, w, idx, filter_grid, sv, stream);
    } else if (m <= 4) {
        launch_multi_stages<H, IsTopK, 4>(x_bf16, m, pass1_ctas, n_cands, use_s8, top_k, softcap,
                                          round_bf16_out, w, idx, filter_grid, sv, stream);
    } else if (m <= k_max_rows) {
        launch_multi_stages<H, IsTopK, 8>(x_bf16, m, pass1_ctas, n_cands, use_s8, top_k, softcap,
                                          round_bf16_out, w, idx, filter_grid, sv, stream);
    } else {
        const auto* p01 = reinterpret_cast<const uint4*>(idx.plane01);
        const auto* p2 = reinterpret_cast<const uint2*>(idx.plane2);
        const auto* p3 = reinterpret_cast<const uint2*>(idx.plane3);
        const auto* m01 = reinterpret_cast<const float2*>(idx.meta01);
        const auto* m3 = reinterpret_cast<const float4*>(idx.meta3);
        const int n_tiles = (rows + 15) >> 4;
        const int target_ctas = std::max(pass1_ctas, current_device_caps().sms * 4);
        const int wide_ctas = std::min(k_max_ctas, std::min(n_tiles, target_ctas));
        const dim3 wide_grid(static_cast<unsigned>(std::max(1, wide_ctas)));
        if (use_s8) {
            if (m <= 16) {
                pass1_plane012_s8_wide_kernel<H, 4><<<wide_grid, 128, 0, stream>>>(
                    m, p01, p2, m01, idx.meta2, rows, idx.cols, sv.hdr, sv.est);
            } else {
                pass1_plane012_s8_wide_kernel<H, 8><<<wide_grid, 256, 0, stream>>>(
                    m, p01, p2, m01, idx.meta2, rows, idx.cols, sv.hdr, sv.est);
            }
        } else {
            if (m <= 16) {
                pass1_plane012_b1_wide_kernel<H, 2><<<wide_grid, 256, 0, stream>>>(
                    m, p01, p2, m01, idx.meta2, rows, idx.cols, sv.hdr, sv.est);
            } else if (m <= 24) {
                pass1_plane012_b1_wide_kernel<H, 3><<<wide_grid, 256, 0, stream>>>(
                    m, p01, p2, m01, idx.meta2, rows, idx.cols, sv.hdr, sv.est);
            } else {
                pass1_plane012_b1_wide_kernel<H, 4><<<wide_grid, 256, 0, stream>>>(
                    m, p01, p2, m01, idx.meta2, rows, idx.cols, sv.hdr, sv.est);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        launch_seed_step<IsTopK>(static_cast<unsigned>(m), x_bf16, w, std::max(1, wide_ctas),
                                 top_k, softcap, round_bf16_out, sv, stream);
        filter_kernel<3><<<filter_grid, 256, 0, stream>>>(
            idx.r3_w, sv.est, m, rows, sv.hdr, sv.surv3_rows, sv.surv3_masks);
        CUDA_CHECK(cudaGetLastError());
        const dim3 ref_grid(static_cast<unsigned>(std::max(1, wide_ctas)));
        if (use_s8) {
            refine_plane3_s8_wide_kernel<H><<<ref_grid, 256, 0, stream>>>(
                m, p3, m3, rows, idx.cols, sv.hdr, sv.est, sv.surv3_rows, sv.surv3_masks,
                sv.surv4_rows, sv.surv4_masks);
        } else {
            refine_plane3_b1_wide_kernel<H><<<ref_grid, 256, 0, stream>>>(
                m, p3, m3, rows, idx.cols, sv.hdr, sv.est, sv.surv3_rows, sv.surv3_masks,
                sv.surv4_rows, sv.surv4_masks);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    const int fin_ctas =
        (!IsTopK && m > 1)
            ? std::min(std::max(pass1_ctas, current_device_caps().sms * 4),
                       std::max(1, (rows + 7) / 8))
            : pass1_ctas;
    const dim3 fin_grid(static_cast<unsigned>(fin_ctas));
    dispatch_fmt_layout(w, [&](auto fmt_tag, auto layout_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        constexpr weights::DenseLayout k_layout = decltype(layout_tag)::value;
        if constexpr (IsTopK) {
            (void)softcap;
            verify_finalize_topk_kernel<k_fmt, k_layout><<<fin_grid, 256, 0, stream>>>(
                x_bf16, m, top_k, round_bf16_out, w, sv.hdr, sv.surv4_rows, sv.surv4_masks,
                sv.topk_vals_stage, sv.topk_ids_stage, ids_out, vals_out, stats_dev);
        } else {
            (void)top_k;
            (void)round_bf16_out;
            (void)vals_out;
            verify_finalize_kernel<k_fmt, k_layout><<<fin_grid, 256, 0, stream>>>(
                x_bf16, m, w, softcap, sv.hdr, sv.surv4_rows, sv.surv4_masks, ids_out, stats_dev);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

template <int H>
void set_pass_carveout() {
    if constexpr (H > 0 && H <= 2304) {
        CUDA_CHECK(cudaFuncSetAttribute(pass1_plane012_b1_kernel<H, 8>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(refine_plane3_b1_kernel<H, 8>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(pass1_plane012_s8_kernel<H, 8>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(refine_plane3_s8_kernel<H, 8>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(refine_plane3_b1_wide_kernel<H>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        CUDA_CHECK(cudaFuncSetAttribute(refine_plane3_s8_wide_kernel<H>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
}

void validate_weights(const weights::Dense& w) {
    SEPPIA_CHECK(supports_weights(w), "head::pruned: unsupported weight descriptor");
}

void validate_index(const Index& idx, int rows, int cols) {
    SEPPIA_CHECK(idx.plane01 && idx.plane2 && idx.plane3 && idx.meta01 && idx.meta2 &&
                     idx.r2_w && idx.r3_w && idx.meta3 && idx.mu && idx.mu_acc,
                 "head::pruned: null index pointer");
    SEPPIA_CHECK(idx.rows == rows && idx.cols == cols, "head::pruned: index shape mismatch");
}

}  // namespace

void build(const weights::Dense& w, const Index& idx, Stream stream) {
    validate_weights(w);
    validate_index(idx, w.rows, w.cols);
    (void)current_device_caps();
    dispatch_h(w.cols, [&](auto h_tag) { set_pass_carveout<decltype(h_tag)::value>(); });

    auto* p2 = reinterpret_cast<uint2*>(idx.plane2);
    auto* p3 = reinterpret_cast<uint2*>(idx.plane3);
    auto* m01 = reinterpret_cast<float2*>(idx.meta01);
    auto* m3 = reinterpret_cast<float4*>(idx.meta3);

    CUDA_CHECK(cudaMemsetAsync(idx.mu_acc, 0, static_cast<std::size_t>(w.cols) * sizeof(double),
                               stream));
    const unsigned mean_grid = static_cast<unsigned>(std::min(256, std::max(1, w.rows / 64)));
    const unsigned build_grid = static_cast<unsigned>((w.rows + 15) / 16);

    dispatch_fmt_layout(w, [&](auto fmt_tag, auto layout_tag) {
        constexpr weights::DenseFormat k_fmt = decltype(fmt_tag)::value;
        constexpr weights::DenseLayout k_layout = decltype(layout_tag)::value;
        accum_mean_kernel<k_fmt, k_layout><<<mean_grid, 256, 0, stream>>>(w, idx.mu_acc);
        CUDA_CHECK(cudaGetLastError());
        finalize_mean_kernel<<<1, 256, 0, stream>>>(idx.mu_acc, w.rows, w.cols, idx.mu);
        CUDA_CHECK(cudaGetLastError());
        build_index_kernel<k_fmt, k_layout><<<build_grid, 128, 0, stream>>>(
            w, idx.mu, idx.plane01, p2, p3, m01, idx.meta2, idx.r2_w, idx.r3_w, m3);
        CUDA_CHECK(cudaGetLastError());
    });
}

void argmax(const void* x_bf16, int m, const weights::Dense& w, const Index& idx, int32_t* out,
            const Workspace& ws, Stream stream, Stats* stats_dev, float softcap) {
    SEPPIA_CHECK(x_bf16 && out && ws.scratch, "head::pruned::argmax: null argument");
    SEPPIA_CHECK(m >= 1 && m <= k_max_batch_rows, "head::pruned::argmax: m must be in 1..32");
    validate_weights(w);
    validate_index(idx, w.rows, w.cols);
    SEPPIA_CHECK(ws.scratch_bytes >= workspace_bytes(m, w.rows),
                 "head::pruned::argmax: workspace too small");

    const ScratchView sv = bind_view(ws, m, w.rows);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_h(w.cols, [&](auto h_tag) {
        launch_pipeline_h<decltype(h_tag)::value, false>(
            x, m, 1, softcap, false, w, idx, out, nullptr, sv, stream, stats_dev);
    });
}

void topk(const void* x_bf16, int m, int top_k, const weights::Dense& w, const Index& idx,
          int32_t* ids_out, float* vals_out, const Workspace& ws, Stream stream, Stats* stats_dev,
          bool round_bf16_out) {
    SEPPIA_CHECK(x_bf16 && ids_out && vals_out && ws.scratch, "head::pruned::topk: null argument");
    SEPPIA_CHECK(m >= 1 && m <= k_max_batch_rows, "head::pruned::topk: m must be in 1..32");
    SEPPIA_CHECK(top_k >= 1 && top_k <= k_max_top_k && top_k <= w.rows,
                 "head::pruned::topk: invalid top_k");
    validate_weights(w);
    validate_index(idx, w.rows, w.cols);
    SEPPIA_CHECK(ws.scratch_bytes >= workspace_bytes(m, w.rows),
                 "head::pruned::topk: workspace too small");

    const ScratchView sv = bind_view(ws, m, w.rows);
    const auto* x = static_cast<const __nv_bfloat16*>(x_bf16);
    dispatch_h(w.cols, [&](auto h_tag) {
        launch_pipeline_h<decltype(h_tag)::value, true>(
            x, m, top_k, 0.0f, round_bf16_out, w, idx, ids_out, vals_out, sv, stream, stats_dev);
    });
}

}  // namespace seppia::kernels::head::pruned
