#include "core/cuda_check.h"
#include "core/check.h"
#include "kernels/moe/wgemm_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

constexpr float k_e2m1_int_scale = 20.0f;

template <bool k_is_fp8>
__device__ __forceinline__ uint2 pack_8bit_x8(const float (&f)[8], float inv_s) {
    if constexpr (k_is_fp8) {
        return make_uint2(
            fp8x::f32x4_to_e4m3x4(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
            fp8x::f32x4_to_e4m3x4(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    } else {
        return make_uint2(f32x4_to_i8x4(f[0], f[1], f[2], f[3], inv_s),
                          f32x4_to_i8x4(f[4], f[5], f[6], f[7], inv_s));
    }
}

template <bool k_is_fp8, int k_cols, int k_lanes>
__global__ void __launch_bounds__(256)
quantize_8bit_row_kernel(const uint16_t* __restrict__ x, int rows, uint8_t* __restrict__ out,
                         float* __restrict__ scales) {
    static_assert(k_cols % (8 * k_lanes) == 0);
    constexpr int k_u4 = k_cols / (8 * k_lanes);
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (k_lanes - 1);
    const int row = static_cast<int>(blockIdx.x) * (256 / k_lanes) + (tid / k_lanes);
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * k_cols);
    uint4 buf[k_u4];
    __nv_bfloat162 vmax = __float2bfloat162_rn(0.0f);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        const uint4 v = __ldg(xr + i * k_lanes + lane);
        buf[i] = v;
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.x)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.y)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.z)));
        vmax = __hmax2(vmax, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&v.w)));
    }
    const float2 fm = __bfloat1622float2(vmax);
    float amax = fmaxf(fm.x, fm.y);
    const uint32_t mask = lane_group_mask<k_lanes>();
#pragma unroll
    for (int off = k_lanes / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
    }
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * k_cols);
#pragma unroll
    for (int i = 0; i < k_u4; ++i) {
        float f[8];
        unpack_bf16x8(buf[i], f);
        qr[i * k_lanes + lane] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

template <bool k_is_fp8>
__global__ void __launch_bounds__(256)
quantize_8bit_generic_kernel(const uint16_t* __restrict__ x, int rows, int cols,
                             uint8_t* __restrict__ out, float* __restrict__ scales) {
    constexpr float k_qmax = k_is_fp8 ? 448.0f : 127.0f;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) >> 5;
    if (row >= rows) return;

    const auto* xr = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(row) * cols);
    const int cols8 = cols >> 3;
    float amax = 0.0f;
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j]));
    }
    amax = warp_reduce_max(amax);
    const float scale = amax * (1.0f / k_qmax);
    const float inv_s = amax > 0.0f ? (k_qmax / amax) : 0.0f;
    if (lane == 0) scales[row] = scale;

    auto* qr = reinterpret_cast<uint2*>(out + static_cast<std::size_t>(row) * cols);
    for (int i = lane; i < cols8; i += 32) {
        float f[8];
        unpack_bf16x8(__ldg(xr + i), f);
        qr[i] = pack_8bit_x8<k_is_fp8>(f, inv_s);
    }
}

__device__ const uint8_t k_e4m3_to_s8_q4[256] = {
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x02u, 0x02u, 0x02u, 0x02u,
    0x02u, 0x02u, 0x03u, 0x03u, 0x03u, 0x03u, 0x04u, 0x04u, 0x04u, 0x05u, 0x05u, 0x06u, 0x06u, 0x07u, 0x07u, 0x08u,
    0x08u, 0x09u, 0x0Au, 0x0Bu, 0x0Cu, 0x0Du, 0x0Eu, 0x0Fu, 0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1Au, 0x1Cu, 0x1Eu,
    0x20u, 0x24u, 0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu, 0x40u, 0x48u, 0x50u, 0x58u, 0x60u, 0x68u, 0x70u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFEu, 0xFEu, 0xFEu, 0xFEu,
    0xFEu, 0xFEu, 0xFDu, 0xFDu, 0xFDu, 0xFDu, 0xFCu, 0xFCu, 0xFCu, 0xFBu, 0xFBu, 0xFAu, 0xFAu, 0xF9u, 0xF9u, 0xF8u,
    0xF8u, 0xF7u, 0xF6u, 0xF5u, 0xF4u, 0xF3u, 0xF2u, 0xF1u, 0xF0u, 0xEEu, 0xECu, 0xEAu, 0xE8u, 0xE6u, 0xE4u, 0xE2u,
    0xE0u, 0xDCu, 0xD8u, 0xD4u, 0xD0u, 0xCCu, 0xC8u, 0xC4u, 0xC0u, 0xB8u, 0xB0u, 0xA8u, 0xA0u, 0x98u, 0x90u, 0x00u,
};

__device__ __forceinline__ uint32_t e4m3x4_to_s8x4_lut(uint32_t u) {
    const uint32_t b0 = __ldg(&k_e4m3_to_s8_q4[u & 0xFFu]);
    const uint32_t b1 = __ldg(&k_e4m3_to_s8_q4[(u >> 8) & 0xFFu]);
    const uint32_t b2 = __ldg(&k_e4m3_to_s8_q4[(u >> 16) & 0xFFu]);
    const uint32_t b3 = __ldg(&k_e4m3_to_s8_q4[u >> 24]);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

constexpr int int8_smem_bytes(int fmt, int k, int tm) noexcept {
    if (tm <= 32) {
        const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
        const int w_stages = 3;
        const int sc_bytes = fmt == k_fmt_nvfp4 ? 0 : k_tn * (k / 32);
        return a_stages * tm * 128 + w_stages * k_tn * 80 + sc_bytes;
    }
    const int a_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stages = fmt == k_fmt_nvfp4 ? 3 : 2;
    const int w_stride = fmt == k_fmt_nvfp4 ? 48 : 80;
    return a_stages * tm * 64 + w_stages * k_tn * w_stride;
}

template <int k_fmt, int k_k, int k_tm>
struct WgemmInt8Cfg {
    static constexpr int k_bk = k_tm <= 32 ? 128 : 64;
    static constexpr int k_kch = k_bk / 16;
    static constexpr int k_mt_max = k_tm / 16;
    static constexpr int k_as = k_fmt == k_fmt_nvfp4 ? 3 : 2;
    static constexpr int k_ws = (k_fmt == k_fmt_nvfp4 || k_tm <= 32) ? 3 : 2;
    static constexpr int k_code_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 2 : k_k;
    static constexpr int k_scale_row_bytes = k_fmt == k_fmt_nvfp4 ? k_k / 16 : k_k / 32;
    static constexpr int k_wcode_bytes = (k_tm <= 32 || k_fmt == k_fmt_mxfp8) ? 64 : 32;
    static constexpr int k_wstride_bytes = (k_tm > 32 && k_fmt == k_fmt_nvfp4) ? 48 : 80;
    static constexpr int k_a_bytes = k_tm * k_bk;
    static constexpr int k_w_bytes = k_tn * k_wstride_bytes;
    static constexpr int k_sc_bytes =
        (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * k_scale_row_bytes) : 0;
    static constexpr int k_off_w = k_as * k_a_bytes;
    static constexpr int k_off_sc = k_off_w + k_ws * k_w_bytes;
    static constexpr int k_smem_bytes = k_off_sc + k_sc_bytes;
    static constexpr int k_min_blocks = 2;
    static_assert((k_k == 0 || (k_k % 128 == 0 && k_scale_row_bytes % 4 == 0)) &&
                  k_smem_bytes <= 49152);
};

template <int kH, int kI, int k_fmt, WgemmMode k_mode, int k_k, int k_tm, bool k_softcap>
__global__ void __launch_bounds__(k_nt, WgemmInt8Cfg<k_fmt, k_k, k_tm>::k_min_blocks)
wgemm_int8_kernel(const Wgemm8BitArgs<int8_t> g) {
    using C = WgemmInt8Cfg<k_fmt, k_k, k_tm>;
    const int hidden = kH > 0 ? kH : g.hidden;
    const int inter = kI > 0 ? kI : g.inter;
    const int k_cols = k_k > 0 ? k_k : g.k;
    const int n_ks = k_cols / C::k_bk;
    const int ne = k_mode == WgemmMode::up ? 2 * inter : hidden;
    const int ntiles_n = ne / k_tn;
    const int code_row_bytes =
        k_k > 0 ? C::k_code_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 2 : k_cols);
    const int scale_row_bytes =
        k_k > 0 ? C::k_scale_row_bytes : (k_fmt == k_fmt_nvfp4 ? k_cols / 16 : k_cols / 32);
    const int sc_bytes = (k_tm <= 32 && k_fmt == k_fmt_mxfp8) ? (k_tn * scale_row_bytes) : 0;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::k_off_w;
    uint8_t* sc_smem = smem + C::k_off_sc;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int blk = static_cast<int>(blockIdx.x);
    const int tile_idx = blk / ntiles_n;
    if (tile_idx >= *g.w.tiles_n) return;
    const TileDesc tile = g.w.tiles[tile_idx];
    const int e = tile.expert;
    const int pb = tile.pair_begin;
    const int n = tile.pairs;
    const int n0 = (blk % ntiles_n) * k_tn;
    const uint8_t* code_tile = g.codes + (static_cast<int64_t>(e) * ne + n0) * code_row_bytes;
    const uint8_t* scale_tile = static_cast<const uint8_t*>(g.scales) +
                                (static_cast<int64_t>(e) * ne + n0) * scale_row_bytes;

    if constexpr (k_tm <= 32 && k_fmt == k_fmt_mxfp8) {
        for (int id = tid; id < sc_bytes / 4; id += k_nt) {
            const int row = (id * 4) / scale_row_bytes;
            const int col = (id * 4) % scale_row_bytes;
            cp_async4(sc_smem + id * 4,
                      scale_tile + static_cast<int64_t>(row) * scale_row_bytes + col);
        }
    }

    const uint32_t a_smem_addr = smem_addr(a_smem);
    const uint32_t adst0 =
        C::k_bk == 64 ? swizzle_a64(tid >> 2, tid & 3)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
    const uint32_t a_off0 =
        C::k_bk == 64 ? swizzle_a64(lane & 15, lane >> 4)
                      : static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    constexpr int k_cpr = C::k_wcode_bytes / 16;
    const uint8_t* wsrc =
        code_tile + static_cast<int64_t>(tid / k_cpr) * code_row_bytes + (tid % k_cpr) * 16;
    const uint32_t wdst0 =
        static_cast<uint32_t>((tid / k_cpr) * C::k_wstride_bytes + (tid % k_cpr) * 16);
    const uint8_t* ssrc =
        (k_fmt == k_fmt_nvfp4) ? (scale_tile + static_cast<int64_t>(tid) * scale_row_bytes)
                               : nullptr;

    constexpr int k_a_iters = C::k_bk == 64 ? (k_tm / 64) : (k_tm / 32);
    constexpr int k_a_rstep = C::k_bk == 64 ? 64 : 32;
    const int8_t* asrc[k_a_iters];
    uint32_t asz_mask = 0u;
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
        const int r = (C::k_bk == 64 ? (tid >> 2) : (tid >> 3)) + k_a_rstep * i;
        const int rr = r < n ? r : 0;
        const int8_t* arow = k_mode == WgemmMode::up
                                 ? (g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * k_cols)
                                 : (g.a + static_cast<std::size_t>(pb + rr) * k_cols);
        asrc[i] = arow + (C::k_bk == 64 ? (tid & 3) : (tid & 7)) * 16;
        if (r < n) asz_mask |= (1u << i);
    }
    auto load_a = [&](uint32_t stage) SEPPIA_INLINE_LAMBDA {
#pragma unroll
        for (int i = 0; i < k_a_iters; ++i) {
            cp_async16(a_smem_addr + stage + adst0 + static_cast<uint32_t>(i * k_a_rstep * C::k_bk),
                       asrc[i], (asz_mask & (1u << i)) ? 16 : 0);
            asrc[i] += C::k_bk;
        }
    };
    auto load_w = [&](uint32_t w_slot) SEPPIA_INLINE_LAMBDA {
        unsigned char* ws = w_smem + w_slot;
        cp_async16(ws + wdst0, wsrc);
        if constexpr (k_cpr == 4) {
            cp_async16(ws + wdst0 + static_cast<uint32_t>(64 * C::k_wstride_bytes),
                       wsrc + static_cast<int64_t>(64) * code_row_bytes);
        }
        wsrc += C::k_wcode_bytes;
        if constexpr (k_fmt == k_fmt_nvfp4) {
            if (tid < k_tn) {
                if constexpr (k_tm <= 32) {
                    cp_async8(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 8;
                } else {
                    cp_async4(ws + tid * C::k_wstride_bytes + C::k_wcode_bytes, ssrc);
                    ssrc += 4;
                }
            }
        }
    };

    load_w(0u);
    load_a(0u);
    cp_async_commit();
    if constexpr (k_fmt == k_fmt_nvfp4) {
        if (n_ks > 1) {
            load_w(static_cast<uint32_t>(C::k_w_bytes));
            load_a(static_cast<uint32_t>(C::k_a_bytes));
        }
        cp_async_commit();
    } else if constexpr (k_tm <= 32) {
        load_w(static_cast<uint32_t>(C::k_w_bytes));
        cp_async_commit();
    }

    const int mact = min((n + 15) / 16, C::k_mt_max);
    float acc[C::k_mt_max][2][4];
    zero_acc(acc);

    const float lut_m0 = (c & 1) ? 2.0f : 0.0f;
    const float lut_m1 = (c & 1) ? 3.0f : 0.5f;
    const float lut_m2 = (c & 1) ? 4.0f : 1.0f;
    const float lut_m3 = (c & 1) ? 6.0f : 1.5f;
    const int base_lane = lane & ~3;

    uint32_t a_rd = 0u;
    uint32_t w_rd = 0u;
    uint32_t a_wr = static_cast<uint32_t>((C::k_as - 1) * C::k_a_bytes);
    uint32_t w_wr = static_cast<uint32_t>((C::k_ws - 1) * C::k_w_bytes);

    auto run_nvfp4_64 = [&](uint32_t a_stage, const unsigned char* ws, int half) SEPPIA_INLINE_LAMBDA {
        const int my_nt = c >> 1;
        const int my_row = warp * 16 + my_nt * 8 + (lane >> 2);
        const uint32_t my_sc = *reinterpret_cast<const uint32_t*>(
            ws + my_row * C::k_wstride_bytes + C::k_wcode_bytes + half * 4);
        const uint32_t smax_b = max_u8x4(my_sc);
        const float smax_f = e4m3_pos_to_f32(smax_b);
        const float my_inv = smax_f > 0.0f ? (k_e2m1_int_scale * __frcp_rn(smax_f)) : 0.0f;
        const float row_inv[2] = {
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_inv, base_lane | 2),
        };
        const uint32_t sc_w[2] = {
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 0),
            __shfl_sync(0xFFFFFFFFu, my_sc, base_lane | 2),
        };
        const float2 sm[2] = {
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 0),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 0)),
            make_float2(__shfl_sync(0xFFFFFFFFu, smax_f, (2 * c) * 4 + 2),
                        __shfl_sync(0xFFFFFFFFu, smax_f, (2 * c + 1) * 4 + 2)),
        };

        uint32_t b0[2][2], b1[2][2];
#pragma unroll
        for (int lkk = 0; lkk < 2; ++lkk) {
            const int kk = half * 2 + lkk;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t shift = (lkk * 16) + ((c & 2) ? 8 : 0);
                const uint32_t sb_cur = (sc_w[nt] >> shift) & 0xFFu;
                const float r = e4m3_pos_to_f32(sb_cur) * row_inv[nt];
                const uint32_t lut = e2m1_lut_u8x4(lut_m0, lut_m1, lut_m2, lut_m3, r);
                const uint32_t l0_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 0);
                const uint32_t l0_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 1);
                const uint32_t l1_lo = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 2);
                const uint32_t l1_hi = __shfl_sync(0xFFFFFFFFu, lut, base_lane | 3);
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint32_t u0 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + c * 2);
                const uint32_t u1 = *reinterpret_cast<const uint16_t*>(
                    ws + row * C::k_wstride_bytes + kk * 16 + 8 + c * 2);
                b0[lkk][nt] = e2m1x4_lut_s8x4(u0, l0_lo, l0_hi);
                b1[lkk][nt] = e2m1x4_lut_s8x4(u1, l1_lo, l1_hi);
            }
        }

        const uint32_t a_kk0 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2) << 5));
        const uint32_t a_kk1 = a_stage + (a_off0 ^ static_cast<uint32_t>((half * 2 + 1) << 5));
        uint32_t af0[4];
        ldmatrix_x4(af0, a_kk0);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t af1[4];
                ldmatrix_x4(af1, a_kk1 + static_cast<uint32_t>(mt * 16 * C::k_bk));
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, af0, b0[0][0], b1[0][0]);
                mma_m16n8k32_s8_bias(t1, af0, b0[0][1], b1[0][1]);
                if (mt + 1 < mact) {
                    ldmatrix_x4(af0, a_kk0 + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                mma_m16n8k32_s8(t0, af1, b0[1][0], b1[1][0]);
                mma_m16n8k32_s8(t1, af1, b0[1][1], b1[1][1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_kk = [&](uint32_t a_kk, const uint32_t (&b0)[2], const uint32_t (&b1)[2],
                            const float2 (&sm)[2]) SEPPIA_INLINE_LAMBDA {
        uint32_t a0[4], a1[4];
        ldmatrix_x4(a0, a_kk);
#pragma unroll
        for (int mt = 0; mt < C::k_mt_max; ++mt) {
            if (mt < mact) {
                uint32_t (&ac)[4] = (mt & 1) ? a1 : a0;
                uint32_t (&an)[4] = (mt & 1) ? a0 : a1;
                if (mt + 1 < mact) {
                    ldmatrix_x4(an, a_kk + static_cast<uint32_t>((mt + 1) * 16 * C::k_bk));
                }
                int32_t t0[4], t1[4];
                mma_m16n8k32_s8_bias(t0, ac, b0[0], b1[0]);
                mma_m16n8k32_s8_bias(t1, ac, b0[1], b1[1]);
                float f0[4], f1[4];
                unbias_s32x4(t0, f0);
                unbias_s32x4(t1, f1);
                accum_scaled_mma(acc[mt], f0, f1, sm[0].x, sm[0].y, sm[1].x, sm[1].y);
                // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
                asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
            }
        }
    };

    auto run_mxfp8_64 = [&](uint32_t a_stage, const unsigned char* ws, int kk_base,
                            int sc_base) SEPPIA_INLINE_LAMBDA {
#pragma unroll 1
        for (int lkk = 0; lkk < 2; ++lkk) {
            uint32_t b0[2], b1[2];
            float2 sm[2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = warp * 16 + nt * 8 + (lane >> 2);
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + c * 4);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(
                    ws + row * C::k_wstride_bytes + lkk * 32 + 16 + c * 4);
                b0[nt] = e4m3x4_to_s8x4_lut(r0);
                b1[nt] = e4m3x4_to_s8x4_lut(r1);
                const int col0 = warp * 16 + nt * 8 + c * 2;
                const int sc_col = sc_base + lkk;
                if constexpr (k_tm <= 32) {
                    sm[nt] = make_float2(
                        e8m0_to_f32(sc_smem[col0 * scale_row_bytes + sc_col]),
                        e8m0_to_f32(sc_smem[(col0 + 1) * scale_row_bytes + sc_col]));
                } else {
                    sm[nt] = make_float2(
                        e8m0_to_f32(__ldg(scale_tile + static_cast<int64_t>(col0) * scale_row_bytes +
                                          sc_col)),
                        e8m0_to_f32(__ldg(scale_tile +
                                          static_cast<int64_t>(col0 + 1) * scale_row_bytes +
                                          sc_col)));
                }
            }
            const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>((kk_base + lkk) << 5));
            run_mxfp8_kk(a_kk, b0, b1, sm);
        }
    };

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        if constexpr (k_fmt == k_fmt_nvfp4) {
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 2 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr = ring_step(a_wr, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();

            const uint32_t a_stage = a_smem_addr + a_rd;
            const unsigned char* ws = w_smem + w_rd;
            run_nvfp4_64(a_stage, ws, 0);
            if constexpr (C::k_bk == 128) run_nvfp4_64(a_stage, ws, 1);

            a_rd = ring_step(a_rd, static_cast<uint32_t>(C::k_a_bytes), C::k_as);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
        } else if constexpr (k_tm <= 32) {
            const uint32_t a_stage = a_smem_addr + a_rd;
            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 0, ks * 4);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);

            cp_async_wait<1>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_w(w_wr);
                w_wr = ring_step(w_wr, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            }
            cp_async_commit();
            run_mxfp8_64(a_stage, w_smem + w_rd, 2, ks * 4 + 2);
            w_rd = ring_step(w_rd, static_cast<uint32_t>(C::k_w_bytes), C::k_ws);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (ks + 1 < n_ks) {
                load_a(a_wr);
                load_w(w_wr);
                a_wr ^= static_cast<uint32_t>(C::k_a_bytes);
                w_wr ^= static_cast<uint32_t>(C::k_w_bytes);
            }
            cp_async_commit();

            run_mxfp8_64(a_smem_addr + a_rd, w_smem + w_rd, 0, ks * 2);
            a_rd ^= static_cast<uint32_t>(C::k_a_bytes);
            w_rd ^= static_cast<uint32_t>(C::k_w_bytes);
        }
    }
    cp_async_wait<0>();

    const float factor =
        k_fmt == k_fmt_nvfp4 ? (__ldg(g.factors + e) * (1.0f / k_e2m1_int_scale)) : 4.0f;
    store_wgemm_8bit_epilogue<kH, kI, k_mode, k_tm, k_softcap>(
        acc, mact, n, pb, n0, warp, lane, c, factor, g.a_scales, g.w, g.out, hidden, inter);
}

template <int kH, int kI, WgemmMode k_mode, bool k_softcap>
void run_wgemm_int8(const void* codes, const void* scales, const float* factors,
                    ExpertFormat fmt, GateUpLayout layout, const int8_t* a_i8,
                    const float* a_scales, int tokens, const RouteWork& work, uint16_t* out_bf16,
                    const LaunchPolicy& policy, cudaStream_t stream, const char* tag) {
    constexpr int k_k = k_mode == WgemmMode::up ? kH : kI;
    const int k_val = k_k > 0 ? k_k : (k_mode == WgemmMode::up ? work.shape.hidden : work.shape.inter);
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_int8_supported(fmt, layout, k_mode == WgemmMode::up, policy, work.shape),
                 tag);
    if (fmt == ExpertFormat::nvfp4) SEPPIA_CHECK(factors != nullptr, tag);
    int tr = 0;
    const int grid = validate_wgemm_8bit_grid<k_mode>(codes, scales, a_i8, a_scales, out_bf16,
                                                      tokens, work, tr, tag);
    const Wgemm8BitArgs<int8_t> g{static_cast<const uint8_t*>(codes),
                                  scales,
                                  factors,
                                  a_i8,
                                  a_scales,
                                  work,
                                  out_bf16,
                                  work.shape.hidden,
                                  work.shape.inter,
                                  k_val};
    dispatch_bool(fmt == ExpertFormat::nvfp4, [&](auto nvfp4_c) {
        dispatch_bool(tr == 32, [&](auto tr32_c) {
            constexpr int k_f = std::decay_t<decltype(nvfp4_c)>::value ? k_fmt_nvfp4 : k_fmt_mxfp8;
            constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 128;
            const int smem =
                k_k > 0 ? WgemmInt8Cfg<k_f, k_k, k_tm>::k_smem_bytes
                        : int8_smem_bytes(k_f, k_val, k_tm);
            launch_dyn_smem(wgemm_int8_kernel<kH, kI, k_f, k_mode, k_k, k_tm, k_softcap>,
                            grid, smem, stream, g);
        });
    });
}

template <bool k_is_fp8>
void launch_quantize_8bit(const uint16_t* x_bf16, int rows, int cols, uint8_t* out_8bit,
                          float* out_scales, cudaStream_t stream, const char* shape_tag,
                          const char* null_tag) {
    SEPPIA_CHECK(rows >= 0 && cols > 0 && (cols % 16 == 0), shape_tag);
    if (rows == 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_8bit != nullptr && out_scales != nullptr, null_tag);
    if (cols == 2304) {
        quantize_8bit_row_kernel<k_is_fp8, 2304, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 2048) {
        quantize_8bit_row_kernel<k_is_fp8, 2048, 32>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                        out_scales);
    } else if (cols == 1152) {
        quantize_8bit_row_kernel<k_is_fp8, 1152, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else if (cols == 512) {
        quantize_8bit_row_kernel<k_is_fp8, 512, 16>
            <<<static_cast<unsigned>((rows + 15) / 16), 256, 0, stream>>>(x_bf16, rows, out_8bit,
                                                                          out_scales);
    } else {
        quantize_8bit_generic_kernel<k_is_fp8>
            <<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(x_bf16, rows, cols,
                                                                        out_8bit, out_scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

namespace detail {

void launch_quantize_8bit(bool is_fp8, const uint16_t* x_bf16, int rows, int cols,
                          uint8_t* out_8bit, float* out_scales, cudaStream_t stream,
                          const char* shape_tag, const char* null_tag) {
    if (is_fp8) {
        ::seppia::kernels::moe::launch_quantize_8bit<true>(x_bf16, rows, cols, out_8bit,
                                                           out_scales, stream, shape_tag, null_tag);
    } else {
        ::seppia::kernels::moe::launch_quantize_8bit<false>(x_bf16, rows, cols, out_8bit,
                                                            out_scales, stream, shape_tag,
                                                            null_tag);
    }
}

}  // namespace detail

bool wgemm_int8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                          const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (is_up && (layout != GateUpLayout::interleaved || shape.act != MoeAct::swiglu)) return false;
    if (format != ExpertFormat::nvfp4 && format != ExpertFormat::mxfp8) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? (2 * shape.inter) : shape.hidden;
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % k_tn) != 0) return false;
    const int fmt = format == ExpertFormat::nvfp4 ? k_fmt_nvfp4 : k_fmt_mxfp8;
    const int need_smem = std::max(int8_smem_bytes(fmt, k, 32), int8_smem_bytes(fmt, k, 128));
    return need_smem <= 49152 && fast_smem_fits(policy, need_smem);
}


void quantize_int8(const uint16_t* x_bf16, int rows, int cols, int8_t* out_i8,
                   float* out_scales, cudaStream_t stream) {
    detail::launch_quantize_8bit(false, x_bf16, rows, cols, reinterpret_cast<uint8_t*>(out_i8),
                                 out_scales, stream, "moe::quantize_int8: invalid shape",
                                 "moe::quantize_int8: null pointer");
}

void wgemm_gate_up_int8(const Expert& expert, const int8_t* x_i8, const float* x_scales,
                        int tokens, const RouteWork& work, uint16_t* act_bf16,
                        const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w13_layout == ExpertLayout::row_major,
                 "moe::wgemm_gate_up_int8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::up>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::up, std::decay_t<decltype(soft_c)>::value>(
            expert.w13, expert.w13_scale, expert.w13_factor, expert.w13_format, expert.gate_up,
            x_i8, x_scales, tokens, work, act_bf16, policy, stream,
            "moe::wgemm_gate_up_int8: invalid arguments");
    });
}

void wgemm_down_int8(const Expert& expert, const int8_t* act_i8, const float* act_scales,
                     int tokens, const RouteWork& work, uint16_t* down_bf16,
                     const LaunchPolicy& policy, cudaStream_t stream) {
    SEPPIA_CHECK(expert.w2_layout == ExpertLayout::row_major,
                 "moe::wgemm_down_int8: unsupported expert layout");
    dispatch_wgemm_shape<WgemmMode::down>(work.shape, [&](auto h_c, auto i_c, auto soft_c) {
        run_wgemm_int8<std::decay_t<decltype(h_c)>::value, std::decay_t<decltype(i_c)>::value,
                       WgemmMode::down, std::decay_t<decltype(soft_c)>::value>(
            expert.w2, expert.w2_scale, expert.w2_factor, expert.w2_format,
            GateUpLayout::interleaved, act_i8, act_scales, tokens, work, down_bf16, policy,
            stream, "moe::wgemm_down_int8: invalid arguments");
    });
}

}  // namespace seppia::kernels::moe
