#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

struct WgemmQ8Args {
    const uint8_t* codes = nullptr;
    const int8_t* a = nullptr;
    const float2* a_ds = nullptr;
    RouteWork w{};
    uint16_t* out = nullptr;
    int hidden = 0;
    int inter = 0;
    int k = 0;
};

template <int k_tm, ExpertFormat k_fmt>
struct WgemmQ8Cfg {
    static constexpr int k_bk = 128;
    static constexpr int k_kch = k_bk / 16;
    static constexpr bool k_compact =
        (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    static constexpr int k_as = 2;
    static constexpr int k_ws = 2;
    static constexpr int k_wstride_bytes = k_compact ? 80 : 112;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_ads_bytes = k_tm * 4 * static_cast<int>(sizeof(float2));
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_off_ads = k_as * k_a_bytes;
    static constexpr int k_off_w = k_off_ads + k_as * k_ads_bytes;
    static constexpr int k_smem_bytes = k_off_w + k_ws * k_w_bytes;
    static_assert(k_tm == 32 || k_tm == 64);
    static_assert(k_smem_bytes <= 49152);
};

template <ExpertFormat k_fmt>
constexpr int smem_for_tile(int tile_m) noexcept {
    return tile_m == 32 ? WgemmQ8Cfg<32, k_fmt>::k_smem_bytes
                        : WgemmQ8Cfg<64, k_fmt>::k_smem_bytes;
}

constexpr int q8_smem_bytes(int tile_m, ExpertFormat fmt) noexcept {
    if (fmt == ExpertFormat::q5_k) return smem_for_tile<ExpertFormat::q5_k>(tile_m);
    return smem_for_tile<ExpertFormat::q4_k>(tile_m);
}

__global__ void __launch_bounds__(256)
quantize_q8_kernel(const uint16_t* __restrict__ x, int64_t total_blocks, int8_t* __restrict__ out_i8,
                   float2* __restrict__ out_ds) {
    const int tid = static_cast<int>(threadIdx.x);
    const int gl = tid & 3;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * 64 + (tid >> 2);
    const bool active = blk < total_blocks;

    float f[8] = {};
    float amax = 0.0f;
    if (active) {
        const auto* src = reinterpret_cast<const uint4*>(x + blk * 32 + gl * 8);
        unpack_bf16x8(__ldg(src), f);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;

    int q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = min(127, max(-127, __float2int_rn(f[i] * inv_d)));
    }
    int sum_q = q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7];
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);

    if (active) {
        const uint32_t w0 = (static_cast<uint32_t>(q[0]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
        const uint32_t w1 = (static_cast<uint32_t>(q[4]) & 0xFFu) |
                            ((static_cast<uint32_t>(q[5]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[6]) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q[7]) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(out_i8 + blk * 32 + gl * 8) = make_uint2(w0, w1);
        if (gl == 0) out_ds[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

template <ExpertFormat k_fmt, bool k_s8tc = false>
__device__ __forceinline__ void load_w_half_q8(unsigned char* w_smem, uint32_t slot, int tid,
                                               const uint8_t* wbase0, int w_half_bytes,
                                               int row_bytes, int ks) {
    constexpr int k_wstride = WgemmQ8Cfg<32, k_fmt>::k_wstride_bytes;
    unsigned char* ws = w_smem + slot;
    const uint8_t* wbase1 = wbase0 + w_half_bytes;
    const int sb = ks >> 1;
    const int half = ks & 1;
    if constexpr (k_s8tc) {
        static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
        constexpr int k_tile_bytes = static_cast<int>(moe_s8tc_tile_bytes(k_fmt));
        const int strip_bytes = 16 * row_bytes;
        const int st = tid >> 6;
        const int off16 = (tid & 63) * 16;
        const int ql_src_off = st * strip_bytes + sb * k_tile_bytes + half * 1024 + off16;
        cp_async16_256b(smem_addr(ws + st * 1024 + off16), wbase0 + ql_src_off);
        cp_async16_256b(smem_addr(ws + (4 + st) * 1024 + off16), wbase1 + ql_src_off);
        constexpr int k_hdr_threads = (k_fmt == ExpertFormat::iq4_xs) ? 32 : 64;
        constexpr int k_hdr_shift = (k_fmt == ExpertFormat::iq4_xs) ? 3 : 4;
        constexpr int k_hdr_mask = (k_fmt == ExpertFormat::iq4_xs) ? 7 : 15;
        constexpr int k_hdr_strip_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 128 : 256;
        if (tid < k_hdr_threads) {
            const int hst = tid >> k_hdr_shift;
            const int hoff = (tid & k_hdr_mask) * 16;
            const int src_off = hst * strip_bytes + sb * k_tile_bytes + 2048 + hoff;
            cp_async16(ws + 8192 + hst * k_hdr_strip_bytes + hoff, wbase0 + src_off);
            cp_async16(ws + 8192 + (4 + hst) * k_hdr_strip_bytes + hoff, wbase1 + src_off);
        }
        return;
    }
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const int sb_off = sb * 136;
        const int qs_off = sb_off + 8 + half * 64;
        const int r0 = tid >> 3;
        const int c8 = (tid & 7) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + i * 32;
            cp_async8(ws + r * k_wstride + 16 + c8, wbase0 + r * row_bytes + qs_off + c8);
            cp_async8(ws + (64 + r) * k_wstride + 16 + c8, wbase1 + r * row_bytes + qs_off + c8);
        }
        if (tid < 64) {
            cp_async8(ws + tid * k_wstride, wbase0 + tid * row_bytes + sb_off);
        } else if (tid < 128) {
            cp_async8(ws + tid * k_wstride, wbase1 + (tid - 64) * row_bytes + sb_off);
        }
    } else if constexpr (k_fmt == ExpertFormat::q4_k) {
        const int sb_off = sb * 144;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 16 + c16), p0 + 16 + half * 64 + c16);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 16 + c16), p1 + 16 + half * 64 + c16);
        if (c16 == 0) {
            cp_async16(ws + r * k_wstride, p0);
            cp_async16(ws + (64 + r) * k_wstride, p1);
        }
    } else {
        const int sb_off = sb * 176;
        const int r = tid >> 2;
        const int c16 = (tid & 3) * 16;
        const uint8_t* p0 = wbase0 + r * row_bytes + sb_off + c16;
        const uint8_t* p1 = wbase1 + r * row_bytes + sb_off + c16;
        cp_async16_256b(smem_addr(ws + r * k_wstride + 48 + c16), p0 + 48 + half * 64);
        cp_async16_256b(smem_addr(ws + (64 + r) * k_wstride + 48 + c16), p1 + 48 + half * 64);
        if (c16 < 48) {
            cp_async16(ws + r * k_wstride + c16, p0);
            cp_async16(ws + (64 + r) * k_wstride + c16, p1);
        }
    }
}

template <int k_tm, ExpertFormat k_fmt>
__device__ __forceinline__ void load_a_half_q8(uint32_t a_smem_addr, int slot, uint32_t adst0,
                                               int tid, const int8_t* (&asrc)[k_tm / 32],
                                               uint32_t asz_mask, const float2*& dssrc, int dssz) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const uint32_t a_base = a_smem_addr + static_cast<uint32_t>(slot * C::k_a_bytes);
#pragma unroll
    for (int i = 0; i < k_tm / 32; ++i) {
        cp_async16(a_base + adst0 + static_cast<uint32_t>(i * 32 * C::k_bk), asrc[i],
                   (asz_mask & (1u << i)) ? 16 : 0);
        asrc[i] += C::k_bk;
    }
    if (tid < k_tm * 2) {
        const int dsr = tid >> 1;
        const int sw_h = (tid & 1) ^ ((dsr >> 2) & 1);
        const uint32_t ds_dst =
            a_smem_addr +
            static_cast<uint32_t>(C::k_off_ads + slot * C::k_ads_bytes + (dsr * 2 + sw_h) * 16);
        cp_async16(ds_dst, dssrc, dssz);
        dssrc += 4;
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void decode_q8_scale(const unsigned char* row_blk, int ib,
                                                float& d_sub, float& m_sub) {
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const uint2 hdr = *reinterpret_cast<const uint2*>(row_blk);
        const int ls = static_cast<int>(((hdr.y >> (4 * ib)) & 0x0Fu) |
                                        (((hdr.x >> (16 + 2 * ib)) & 3u) << 4));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(ls - 32);
        m_sub = 0.0f;
    } else {
        const uint4 hdr = *reinterpret_cast<const uint4*>(row_blk);
        const int kk = ib & 3;
        const uint32_t sc =
            ib < 4 ? ((hdr.y >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk)) & 0x0Fu) | ((hdr.y >> (8 * kk + 2)) & 0x30u));
        const uint32_t mv =
            ib < 4 ? ((hdr.z >> (8 * kk)) & 0x3Fu)
                   : (((hdr.w >> (8 * kk + 4)) & 0x0Fu) | ((hdr.z >> (8 * kk + 2)) & 0x30u));
        d_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x))) *
                static_cast<float>(sc);
        m_sub = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16))) *
                static_cast<float>(mv);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void run_q8_stage(const unsigned char* ws, uint32_t a_stage,
                                             const float2* ads_stage, uint32_t a_off0, int warp,
                                             int lane, int c, int ks,
                                             float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const int g = lane >> 2;
    const int half = ks & 1;

    const int nt_g = g >> 2;
    const int ib_g = half * 4 + (g & 3);
    const int base_n_g = (k_mode == WgemmMode::up && k_split) ? (nt_g * 64 + warp * 8)
                                                              : (warp * 16 + nt_g * 8);
    const int col0_g = base_n_g + c * 2;
    float dw_g0, mw_g0, dw_g1, mw_g1;
    if constexpr (k_s8tc) {
        constexpr int k_hdr_row_bytes = (k_fmt == ExpertFormat::iq4_xs) ? 8 : 16;
        decode_q8_scale<k_fmt>(ws + 8192 + col0_g * k_hdr_row_bytes, ib_g, dw_g0, mw_g0);
        decode_q8_scale<k_fmt>(ws + 8192 + (col0_g + 1) * k_hdr_row_bytes, ib_g, dw_g1, mw_g1);
    } else {
        decode_q8_scale<k_fmt>(ws + col0_g * C::k_wstride_bytes, ib_g, dw_g0, mw_g0);
        decode_q8_scale<k_fmt>(ws + (col0_g + 1) * C::k_wstride_bytes, ib_g, dw_g1, mw_g1);
    }

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        const int ib = half * 4 + kk;
        uint32_t b0[2];
        uint32_t b1[2];
        float dw[2][2];
        float mw[2][2];
        if constexpr (k_s8tc) {
            const auto* ql_base = reinterpret_cast<const uint4*>(ws);
            const int qg = kk >> 1;
            const bool q_odd = (kk & 1) != 0;
            uint32_t w0 = 0u;
            uint32_t w1 = 0u;
            if constexpr (k_mode == WgemmMode::up && k_split) {
                const int strip0 = warp >> 1;
                const bool hi_half = (warp & 1) != 0;
                const uint4 p0 = ql_base[(strip0 * 2 + qg) * 32 + lane];
                const uint4 p1 = ql_base[((4 + strip0) * 2 + qg) * 32 + lane];
                w0 = q_odd ? (hi_half ? p0.w : p0.z) : (hi_half ? p0.y : p0.x);
                w1 = q_odd ? (hi_half ? p1.w : p1.z) : (hi_half ? p1.y : p1.x);
            } else {
                const uint4 p = ql_base[(warp * 2 + qg) * 32 + lane];
                w0 = q_odd ? p.z : p.x;
                w1 = q_odd ? p.w : p.y;
            }
            if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                b0[0] = iq4_lo_to_s8x4(w0);
                b1[0] = iq4_hi_to_s8x4(w0);
                b0[1] = iq4_lo_to_s8x4(w1);
                b1[1] = iq4_hi_to_s8x4(w1);
            } else {
                b0[0] = w0 & 0x0F0F0F0Fu;
                b1[0] = (w0 >> 4) & 0x0F0F0F0Fu;
                b0[1] = w1 & 0x0F0F0F0Fu;
                b1[1] = (w1 >> 4) & 0x0F0F0F0Fu;
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int base_n = (k_mode == WgemmMode::up && k_split) ? (nt * 64 + warp * 8)
                                                                        : (warp * 16 + nt * 8);
                const unsigned char* rb = ws + (base_n + g) * C::k_wstride_bytes;
                if constexpr (k_fmt == ExpertFormat::iq4_xs) {
                    const uint32_t q32 =
                        *reinterpret_cast<const uint32_t*>(rb + 16 + kk * 16 + c * 4);
                    b0[nt] = iq4_lo_to_s8x4(q32);
                    b1[nt] = iq4_hi_to_s8x4(q32);
                } else if constexpr (k_fmt == ExpertFormat::q4_k) {
                    const unsigned char* ql = rb + 16 + (kk >> 1) * 32;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                    if (kk & 1) {
                        b0[nt] = (u0 >> 4) & 0x0F0F0F0Fu;
                        b1[nt] = (u1 >> 4) & 0x0F0F0F0Fu;
                    } else {
                        b0[nt] = u0 & 0x0F0F0F0Fu;
                        b1[nt] = u1 & 0x0F0F0F0Fu;
                    }
                } else {
                    const unsigned char* ql = rb + 48 + (kk >> 1) * 32;
                    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(ql + c * 4);
                    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(ql + 16 + c * 4);
                    const uint32_t h0 = *reinterpret_cast<const uint32_t*>(rb + 16 + c * 4);
                    const uint32_t h1 = *reinterpret_cast<const uint32_t*>(rb + 32 + c * 4);
                    const uint32_t lo0 = (kk & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (kk & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu);
                    b0[nt] = lo0 | q5k_hi_bit(h0, ib);
                    b1[nt] = lo1 | q5k_hi_bit(h1, ib);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int src_lane = (nt * 4 + kk) * 4 + c;
            dw[nt][0] = __shfl_sync(0xFFFFFFFFu, dw_g0, src_lane);
            dw[nt][1] = __shfl_sync(0xFFFFFFFFu, dw_g1, src_lane);
            if constexpr (k_fmt != ExpertFormat::iq4_xs) {
                mw[nt][0] = __shfl_sync(0xFFFFFFFFu, mw_g0, src_lane);
                mw[nt][1] = __shfl_sync(0xFFFFFFFFu, mw_g1, src_lane);
            }
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        const int kk_sw = kk ^ (((g >> 2) & 1) << 1);
        constexpr bool k_single_a = (k_tm == 64);
        uint32_t a0[4];
        uint32_t a1[4];
        if constexpr (!k_single_a) ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
            uint32_t (&ac)[4] = (!k_single_a && (mt & 1)) ? a1 : a0;
            uint32_t (&an)[4] = (!k_single_a && (mt & 1)) ? a0 : a1;
            if constexpr (k_single_a) {
                ldmatrix_x4(a0, a_kk + static_cast<uint32_t>(mt * 16 * C::k_bk));
            } else if (mt + 1 < k_mt) {
                ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
            }
            const float2 ar0 = ads_stage[(mt * 16 + g) * 4 + kk_sw];
            const float2 ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw];
            int32_t t0[4];
            int32_t t1[4];
            mma_m16n8k32_s8_bias(t0, ac, b0[0], b1[0]);
            mma_m16n8k32_s8_bias(t1, ac, b0[1], b1[1]);
            if constexpr (k_fmt != ExpertFormat::iq4_xs) {
                acc[mt][0][0] = fmaf(-ar0.y, mw[0][0], acc[mt][0][0]);
                acc[mt][0][1] = fmaf(-ar0.y, mw[0][1], acc[mt][0][1]);
                acc[mt][0][2] = fmaf(-ar8.y, mw[0][0], acc[mt][0][2]);
                acc[mt][0][3] = fmaf(-ar8.y, mw[0][1], acc[mt][0][3]);
                acc[mt][1][0] = fmaf(-ar0.y, mw[1][0], acc[mt][1][0]);
                acc[mt][1][1] = fmaf(-ar0.y, mw[1][1], acc[mt][1][1]);
                acc[mt][1][2] = fmaf(-ar8.y, mw[1][0], acc[mt][1][2]);
                acc[mt][1][3] = fmaf(-ar8.y, mw[1][1], acc[mt][1][3]);
            }
            acc[mt][0][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[0])) - 12582912.0f,
                                 dw[0][0] * ar0.x, acc[mt][0][0]);
            acc[mt][0][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[1])) - 12582912.0f,
                                 dw[0][1] * ar0.x, acc[mt][0][1]);
            acc[mt][0][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[2])) - 12582912.0f,
                                 dw[0][0] * ar8.x, acc[mt][0][2]);
            acc[mt][0][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t0[3])) - 12582912.0f,
                                 dw[0][1] * ar8.x, acc[mt][0][3]);
            acc[mt][1][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[0])) - 12582912.0f,
                                 dw[1][0] * ar0.x, acc[mt][1][0]);
            acc[mt][1][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[1])) - 12582912.0f,
                                 dw[1][1] * ar0.x, acc[mt][1][1]);
            acc[mt][1][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[2])) - 12582912.0f,
                                 dw[1][0] * ar8.x, acc[mt][1][2]);
            acc[mt][1][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t1[3])) - 12582912.0f,
                                 dw[1][1] * ar8.x, acc[mt][1][3]);
            // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
            asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
        }
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void wgemm_q8_kloop(unsigned char* smem, uint32_t a_smem_addr,
                                               uint32_t adst0, uint32_t a_off0, int tid, int warp,
                                               int lane, int c, int n_ks, const uint8_t* wbase0,
                                               int w_half_bytes, int row_bytes,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2* dssrc, int dssz,
                                               float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    unsigned char* w_smem = smem + C::k_off_w;
    const auto* ads_smem = reinterpret_cast<const float2*>(smem + C::k_off_ads);
    load_w_half_q8<k_fmt, k_s8tc>(w_smem, 0u, tid, wbase0, w_half_bytes, row_bytes, 0);
    load_a_half_q8<k_tm, k_fmt>(a_smem_addr, 0, adst0, tid, asrc, asz_mask, dssrc, dssz);
    cp_async_commit();

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < n_ks) {
            load_w_half_q8<k_fmt, k_s8tc>(w_smem, static_cast<uint32_t>(nxt * C::k_w_bytes), tid,
                                          wbase0, w_half_bytes, row_bytes, ks + 1);
            load_a_half_q8<k_tm, k_fmt>(a_smem_addr, nxt, adst0, tid, asrc, asz_mask, dssrc, dssz);
            cp_async_commit();
        }
        run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt, k_s8tc>(
            w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
            a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
            a_off0, warp, lane, c, ks, acc);
        cur = nxt;
    }
    cp_async_wait<0>();
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap,
          bool k_s8tc = false>
__global__ void __launch_bounds__(k_nt, 2)
wgemm_q8_kernel(const WgemmQ8Args g) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;

    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int tile_hdr[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (2 * g.inter) : g.hidden;
    const int ntiles_n = ne / k_tn;
    const int init_tile_idx = static_cast<int>(blockIdx.x) / ntiles_n;
    if (init_tile_idx >= *g.w.tiles_n) return;
    if (tid == 0) {
        const TileDesc td = g.w.tiles[init_tile_idx];
        tile_hdr[0] = td.expert;
        tile_hdr[1] = td.pair_begin;
        tile_hdr[2] = td.pairs;
        tile_hdr[3] = static_cast<int>(blockIdx.x) % ntiles_n;
    }
    __syncthreads();
    const int e = tile_hdr[0];

    const int init_n_tile = tile_hdr[3];
    const int n_ks = g.k / C::k_bk;
    const int row_bytes = static_cast<int>(expert_row_bytes(k_fmt, g.k));
    const uint8_t* wbase0 = nullptr;
    int w_half_bytes = 0;
    if constexpr (k_mode == WgemmMode::up && k_split) {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + init_n_tile * 64) * row_bytes;
        w_half_bytes = g.inter * row_bytes;
    } else {
        wbase0 = g.codes + (static_cast<int64_t>(e) * ne + init_n_tile * k_tn) * row_bytes;
        w_half_bytes = 64 * row_bytes;
    }

    const uint32_t a_smem_addr = smem_addr(smem);
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int ds_cols = g.k / 32;

#pragma unroll 1
    for (int sub = 0; sub < tile_hdr[2]; sub += k_tm) {
            if (sub > 0) __syncthreads();
            const int pb = tile_hdr[1] + sub;
            const int n = min(k_tm, tile_hdr[2] - sub);
            const int mact = (n + 15) / 16;

            const int8_t* asrc[k_tm / 32];
            uint32_t asz_mask = 0u;
#pragma unroll
            for (int i = 0; i < k_tm / 32; ++i) {
                const int r = (tid >> 3) + 32 * i;
                const int rr = r < n ? r : 0;
                const int8_t* arow =
                    k_mode == WgemmMode::up
                        ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * g.k)
                        : (g.a + static_cast<std::size_t>(pb + rr) * g.k);
                asrc[i] = arow + (tid & 7) * 16;
                if (r < n) asz_mask |= (1u << i);
            }
            const int dsr = tid >> 1;
            const int dsrr = dsr < n ? dsr : 0;
            const float2* dssrc = nullptr;
            int dssz = 0;
            if (dsr < k_tm) {
                const float2* dsrow =
                    k_mode == WgemmMode::up
                        ? (g.a_ds + static_cast<std::size_t>(g.w.pair_token[pb + dsrr]) * ds_cols)
                        : (g.a_ds + static_cast<std::size_t>(pb + dsrr) * ds_cols);
                dssrc = dsrow + (tid & 1) * 2;
                dssz = dsr < n ? 16 : 0;
            }

            float acc[k_tm / 16][2][4];
            zero_acc(acc);

            switch (mact) {
                case 1:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 1, k_s8tc>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
                case 2:
                    if constexpr (2 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 2, k_s8tc>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                case 3:
                    if constexpr (3 <= k_tm / 16) {
                        wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 3, k_s8tc>(
                            smem, a_smem_addr, adst0, a_off0, tid, warp,
                            lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    }
                    break;
                default:
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_tm / 16, k_s8tc>(
                        smem, a_smem_addr, adst0, a_off0, tid, warp,
                        lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask, dssrc, dssz, acc);
                    break;
            }

            __syncthreads();
            const int epi_n0 = tile_hdr[3] * k_tn;
            store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false>(
                smem, acc, mact, n, pb, epi_n0, tid, warp, lane, c, g.hidden, g.inter, nullptr,
                g.w, g.out);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_softcap, bool k_s8tc>
void launch_wgemm_q8_tile(int tile_m, int grid, cudaStream_t stream, const WgemmQ8Args& g) {
    if (tile_m == 32) {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 32, k_softcap, k_s8tc>,
                        grid, WgemmQ8Cfg<32, k_fmt>::k_smem_bytes, stream, g);
    } else {
        launch_dyn_smem(wgemm_q8_kernel<k_fmt, k_mode, k_split, 64, k_softcap, k_s8tc>,
                        grid, WgemmQ8Cfg<64, k_fmt>::k_smem_bytes, stream, g);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_s8tc>
void launch_wgemm_q8_fmt(bool split, bool softcap, int tile_m, int grid, cudaStream_t stream,
                         const WgemmQ8Args& g) {
    if constexpr (k_mode == WgemmMode::up) {
        for_bools(
            [&](auto split_c, auto soft_c) {
                launch_wgemm_q8_tile<k_fmt, WgemmMode::up, std::decay_t<decltype(split_c)>::value,
                                     std::decay_t<decltype(soft_c)>::value, k_s8tc>(
                    tile_m, grid, stream, g);
            },
            split, softcap);
    } else {
        (void)split;
        (void)softcap;
        launch_wgemm_q8_tile<k_fmt, WgemmMode::down, false, false, k_s8tc>(tile_m, grid, stream, g);
    }
}

template <WgemmMode k_mode>
void run_wgemm_q8(const void* codes, ExpertFormat fmt, GateUpLayout layout,
                  ExpertLayout exp_layout, const int8_t* a_i8, const float* a_ds, int tokens,
                  const RouteWork& work, uint16_t* out_bf16, const LaunchPolicy& policy,
                  cudaStream_t stream, const char* tag) {
    constexpr bool k_is_up = k_mode == WgemmMode::up;
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_q8_supported(fmt, layout, k_is_up, policy, work.shape), tag);
    if (exp_layout == ExpertLayout::s8tc_16x256) {
        SEPPIA_CHECK(k_is_up ? supports_moe_s8tc_gate_up(fmt, layout, work.shape.inter,
                                                         work.shape.hidden)
                             : supports_moe_s8tc(fmt, work.shape.hidden, work.shape.inter),
                     tag);
    }
    SEPPIA_CHECK(codes != nullptr && a_i8 != nullptr && a_ds != nullptr && out_bf16 != nullptr &&
                     work.tiles_n != nullptr && work.tiles != nullptr &&
                     (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    const Shape& s = work.shape;
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int k = k_is_up ? s.hidden : s.inter;
    const int ne = k_is_up ? (2 * s.inter) : s.hidden;
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int grid = (ne / k_tn) * row_tiles;
    const bool split = k_is_up && layout == GateUpLayout::split;
    const bool softcap = k_is_up && s.softcap_act;

    const int tile_m = (tr == 32) ? 32 : 64;
    const WgemmQ8Args g{static_cast<const uint8_t*>(codes), a_i8,
                        reinterpret_cast<const float2*>(a_ds), work, out_bf16, s.hidden, s.inter, k};
    const bool is_s8tc = exp_layout == ExpertLayout::s8tc_16x256;

    switch (fmt) {
        case ExpertFormat::iq4_xs:
            dispatch_bool(is_s8tc, [&](auto s8_c) {
                launch_wgemm_q8_fmt<ExpertFormat::iq4_xs, k_mode,
                                    std::decay_t<decltype(s8_c)>::value>(split, softcap, tile_m,
                                                                         grid, stream, g);
            });
            break;
        case ExpertFormat::q4_k:
            dispatch_bool(is_s8tc, [&](auto s8_c) {
                launch_wgemm_q8_fmt<ExpertFormat::q4_k, k_mode,
                                    std::decay_t<decltype(s8_c)>::value>(split, softcap, tile_m,
                                                                         grid, stream, g);
            });
            break;
        case ExpertFormat::q5_k:
            launch_wgemm_q8_fmt<ExpertFormat::q5_k, k_mode, false>(split, softcap, tile_m, grid,
                                                                   stream, g);
            break;
        default:
            SEPPIA_UNREACHABLE();
    }
}

}  // namespace

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                        const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (is_up && (layout == GateUpLayout::nongated || shape.act != MoeAct::swiglu)) return false;
    if (format != ExpertFormat::iq4_xs && format != ExpertFormat::q4_k &&
        format != ExpertFormat::q5_k) {
        return false;
    }
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 256) != 0 || (n % k_tn) != 0) return false;
    return fast_smem_fits(policy, q8_smem_bytes(64, format));
}

void quantize_q8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8, float* out_ds,
                 cudaStream_t stream) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 32 == 0), "moe::quantize_q8: invalid shape");
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_ds != nullptr,
                 "moe::quantize_q8: null pointer");
    const int64_t total_blocks = static_cast<int64_t>(rows) * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_blocks + 63) / 64);
    quantize_q8_kernel<<<grid, 256, 0, stream>>>(
        x_bf16, total_blocks, out_i8, reinterpret_cast<float2*>(out_ds));
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds,
                      int tokens, const RouteWork& work, uint16_t* act_bf16,
                      const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, expert.w13_layout,
                                x_i8, x_ds, tokens, work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds,
                   int tokens, const RouteWork& work, uint16_t* down_bf16,
                   const LaunchPolicy& policy, cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  expert.w2_layout, act_i8, act_ds, tokens, work, down_bf16,
                                  policy, stream, "moe::wgemm_down_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
