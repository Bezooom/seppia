#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/format_predicates.h"
#include "kernels/moe/wgemm_q8_formats.cuh"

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

template <ExpertFormat k_fmt>
constexpr int smem_for_tile(int tile_m) noexcept {
    if constexpr (k_fmt == ExpertFormat::q8_0) {
        (void)tile_m;
        return WgemmQ8Cfg<32, ExpertFormat::q8_0>::k_smem_bytes;
    } else {
        return tile_m == 32 ? WgemmQ8Cfg<32, k_fmt>::k_smem_bytes
                            : WgemmQ8Cfg<64, k_fmt>::k_smem_bytes;
    }
}

constexpr int q8_smem_bytes(int tile_m, ExpertFormat fmt) noexcept {
    static_assert(WgemmQ8Cfg<32, ExpertFormat::mxfp4>::k_smem_bytes ==
                  WgemmQ8Cfg<32, ExpertFormat::q4_k>::k_smem_bytes);
    static_assert(WgemmQ8Cfg<64, ExpertFormat::mxfp4>::k_smem_bytes ==
                  WgemmQ8Cfg<64, ExpertFormat::q4_k>::k_smem_bytes);
    if (fmt == ExpertFormat::q8_0) return smem_for_tile<ExpertFormat::q8_0>(32);
    if (fmt == ExpertFormat::q5_k || fmt == ExpertFormat::q6_k) {
        return smem_for_tile<ExpertFormat::q5_k>(tile_m);
    }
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
    const float inv_d = (amax >= 1e-30f) ? (127.0f / amax) : 0.0f;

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

template <int k_tm, ExpertFormat k_fmt>
__device__ __forceinline__ void load_a_half_q8(uint32_t a_smem_addr, int slot, int tid,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2*& dssrc, int dssz) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const uint32_t adst0 = static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(tid >> 3, tid & 7));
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

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void run_q8_stage(const unsigned char* ws, uint32_t a_stage,
                                             const float2* ads_stage, int warp, int lane, int c,
                                             int ks, float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const uint32_t a_off0 =
        static_cast<uint32_t>(2 * swizzle_chunk<C::k_kch>(lane & 15, lane >> 4));
    const int g = lane >> 2;
    const int half = ks & 1;

    const int nt_g = g >> 2;
    const int kk_g = g & 3;
    const int ib_g = C::k_blk32 ? kk_g : (half * 4 + kk_g);
    const int base_n_g = (k_mode == WgemmMode::up && k_split) ? (nt_g * 64 + warp * 8)
                                                              : (warp * 16 + nt_g * 8);
    const int col0_g = base_n_g + c * 2;
    float s0_a, s0_b, s1_a, s1_b;
    decode_q8_scale<k_fmt, k_s8tc>(ws, col0_g, ib_g, kk_g, s0_a, s0_b);
    decode_q8_scale<k_fmt, k_s8tc>(ws, col0_g + 1, ib_g, kk_g, s1_a, s1_b);

#pragma unroll 1
    for (int kk = 0; kk < 4; ++kk) {
        const int ib = C::k_blk32 ? kk : (half * 4 + kk);
        uint32_t b0[2];
        uint32_t b1[2];
        decode_w_half_q8<k_fmt, k_mode, k_split, k_s8tc>(ws, warp, lane, g, c, kk, ib, b0, b1);

        float sa[2][2];
        if constexpr (!C::k_sub16 && !C::k_has_min) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int src_lane = (nt * 4 + kk) * 4 + c;
                sa[nt][0] = __shfl_sync(0xFFFFFFFFu, s0_a, src_lane);
                sa[nt][1] = __shfl_sync(0xFFFFFFFFu, s1_a, src_lane);
            }
        }

        const uint32_t a_kk = a_stage + (a_off0 ^ static_cast<uint32_t>(kk << 5));
        const int kk_sw = kk ^ (((g >> 2) & 1) << 1);
        constexpr bool k_single_a = (k_tm == 64) || C::k_sub16 || C::k_has_min;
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
            if constexpr (C::k_sub16) {
                const float ar0x = ads_stage[(mt * 16 + g) * 4 + kk_sw].x;
                const float ar8x = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw].x;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int src_lane = (nt * 4 + kk) * 4 + c;
                    const float sa0 = __shfl_sync(0xFFFFFFFFu, s0_a, src_lane);
                    const float sa1 = __shfl_sync(0xFFFFFFFFu, s1_a, src_lane);
                    int32_t t[4];
                    mma_m16n8k32_s8_bias(t, ac, b0[nt], 0u);
                    acc[mt][nt][0] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                             sa0 * ar0x, acc[mt][nt][0]);
                    acc[mt][nt][1] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                             sa1 * ar0x, acc[mt][nt][1]);
                    acc[mt][nt][2] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                             sa0 * ar8x, acc[mt][nt][2]);
                    acc[mt][nt][3] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                             sa1 * ar8x, acc[mt][nt][3]);
                    const float sb0 = __shfl_sync(0xFFFFFFFFu, s0_b, src_lane);
                    const float sb1 = __shfl_sync(0xFFFFFFFFu, s1_b, src_lane);
                    mma_m16n8k32_s8_bias(t, ac, 0u, b1[nt]);
                    acc[mt][nt][0] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                             sb0 * ar0x, acc[mt][nt][0]);
                    acc[mt][nt][1] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                             sb1 * ar0x, acc[mt][nt][1]);
                    acc[mt][nt][2] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                             sb0 * ar8x, acc[mt][nt][2]);
                    acc[mt][nt][3] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                             sb1 * ar8x, acc[mt][nt][3]);
                    asm volatile("" : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][3]));
                }
            } else if constexpr (C::k_has_min) {
                const float2 ar0 = ads_stage[(mt * 16 + g) * 4 + kk_sw];
                const float2 ar8 = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int src_lane = (nt * 4 + kk) * 4 + c;
                    const float sa0 = __shfl_sync(0xFFFFFFFFu, s0_a, src_lane);
                    const float sa1 = __shfl_sync(0xFFFFFFFFu, s1_a, src_lane);
                    const float sb0 = __shfl_sync(0xFFFFFFFFu, s0_b, src_lane);
                    const float sb1 = __shfl_sync(0xFFFFFFFFu, s1_b, src_lane);
                    int32_t t[4];
                    mma_m16n8k32_s8_bias(t, ac, b0[nt], b1[nt]);
                    acc[mt][nt][0] = fmaf(-ar0.y, sb0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(-ar0.y, sb1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(-ar8.y, sb0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(-ar8.y, sb1, acc[mt][nt][3]);
                    acc[mt][nt][0] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                             sa0 * ar0.x, acc[mt][nt][0]);
                    acc[mt][nt][1] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                             sa1 * ar0.x, acc[mt][nt][1]);
                    acc[mt][nt][2] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                             sa0 * ar8.x, acc[mt][nt][2]);
                    acc[mt][nt][3] =
                        fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                             sa1 * ar8.x, acc[mt][nt][3]);
                }
            } else if constexpr (k_fmt == ExpertFormat::mxfp4) {
                const float ar0x = ads_stage[(mt * 16 + g) * 4 + kk_sw].x;
                const float ar8x = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw].x;
                int32_t t[4];
                mma_m16n8k32_s8_z(t, ac, b0[0], b1[0]);
                acc[mt][0][0] = fmaf(__int2float_rn(t[0]), sa[0][0] * ar0x, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(__int2float_rn(t[1]), sa[0][1] * ar0x, acc[mt][0][1]);
                acc[mt][0][2] = fmaf(__int2float_rn(t[2]), sa[0][0] * ar8x, acc[mt][0][2]);
                acc[mt][0][3] = fmaf(__int2float_rn(t[3]), sa[0][1] * ar8x, acc[mt][0][3]);
                mma_m16n8k32_s8_z(t, ac, b0[1], b1[1]);
                acc[mt][1][0] = fmaf(__int2float_rn(t[0]), sa[1][0] * ar0x, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(__int2float_rn(t[1]), sa[1][1] * ar0x, acc[mt][1][1]);
                acc[mt][1][2] = fmaf(__int2float_rn(t[2]), sa[1][0] * ar8x, acc[mt][1][2]);
                acc[mt][1][3] = fmaf(__int2float_rn(t[3]), sa[1][1] * ar8x, acc[mt][1][3]);
            } else {
                const float ar0x = ads_stage[(mt * 16 + g) * 4 + kk_sw].x;
                const float ar8x = ads_stage[(mt * 16 + g + 8) * 4 + kk_sw].x;
                int32_t t[4];
                mma_m16n8k32_s8_bias(t, ac, b0[0], b1[0]);
                acc[mt][0][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                     sa[0][0] * ar0x, acc[mt][0][0]);
                acc[mt][0][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                     sa[0][1] * ar0x, acc[mt][0][1]);
                acc[mt][0][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                     sa[0][0] * ar8x, acc[mt][0][2]);
                acc[mt][0][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                     sa[0][1] * ar8x, acc[mt][0][3]);
                mma_m16n8k32_s8_bias(t, ac, b0[1], b1[1]);
                acc[mt][1][0] = fmaf(__uint_as_float(static_cast<uint32_t>(t[0])) - 12582912.0f,
                                     sa[1][0] * ar0x, acc[mt][1][0]);
                acc[mt][1][1] = fmaf(__uint_as_float(static_cast<uint32_t>(t[1])) - 12582912.0f,
                                     sa[1][1] * ar0x, acc[mt][1][1]);
                acc[mt][1][2] = fmaf(__uint_as_float(static_cast<uint32_t>(t[2])) - 12582912.0f,
                                     sa[1][0] * ar8x, acc[mt][1][2]);
                acc[mt][1][3] = fmaf(__uint_as_float(static_cast<uint32_t>(t[3])) - 12582912.0f,
                                     sa[1][1] * ar8x, acc[mt][1][3]);
            }
            // Scheduling barrier prevents ptxas from overlapping mt tiles and spilling acc.
            asm volatile("" : "+f"(acc[mt][0][0]), "+f"(acc[mt][1][0]));
        }
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, int k_mt,
          bool k_s8tc = false>
__device__ __forceinline__ void wgemm_q8_kloop(unsigned char* smem, int tid, int warp, int lane,
                                               int c, int n_ks, const uint8_t* wbase0,
                                               int w_half_bytes, int row_bytes,
                                               const int8_t* (&asrc)[k_tm / 32], uint32_t asz_mask,
                                               const float2* dssrc, int dssz,
                                               float (&acc)[k_tm / 16][2][4]) {
    using C = WgemmQ8Cfg<k_tm, k_fmt>;
    const int eff_half = (k_mode == WgemmMode::up && k_split) ? w_half_bytes : (64 * row_bytes);
    const uint32_t a_smem_addr = smem_addr(smem);
    unsigned char* w_smem = smem + C::k_off_w;
    const auto* ads_smem = reinterpret_cast<const float2*>(smem + C::k_off_ads);
    load_w_half_q8<k_fmt, k_s8tc>(w_smem, 0u, tid, wbase0, eff_half, row_bytes, 0);
    load_a_half_q8<k_tm, k_fmt>(a_smem_addr, 0, tid, asrc, asz_mask, dssrc, dssz);
    cp_async_commit();
    zero_acc(acc);

    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
        const int nxt = cur ^ 1;
        cp_async_wait<0>();
        __syncthreads();
        if (ks + 1 < n_ks) {
            load_w_half_q8<k_fmt, k_s8tc>(w_smem, static_cast<uint32_t>(nxt * C::k_w_bytes), tid,
                                          wbase0, eff_half, row_bytes, ks + 1);
            load_a_half_q8<k_tm, k_fmt>(a_smem_addr, nxt, tid, asrc, asz_mask, dssrc, dssz);
            cp_async_commit();
        }
        run_q8_stage<k_fmt, k_mode, k_split, k_tm, k_mt, k_s8tc>(
            w_smem + static_cast<uint32_t>(cur * C::k_w_bytes),
            a_smem_addr + static_cast<uint32_t>(cur * C::k_a_bytes), ads_smem + cur * k_tm * 4,
            warp, lane, c, ks, acc);
        cur = nxt;
    }
    cp_async_wait<0>();
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, int k_tm, bool k_softcap,
          bool k_s8tc = false, bool k_nongated = false>
__global__ void __launch_bounds__(k_nt, 2)
wgemm_q8_kernel(const WgemmQ8Args g) {
    static_assert(!(k_split && k_nongated));
    static_assert(!k_nongated || k_mode == WgemmMode::up);
    using C = WgemmQ8Cfg<k_tm, k_fmt>;

    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int tile_hdr[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c = lane & 3;

    const int ne = k_mode == WgemmMode::up ? (k_nongated ? g.inter : (2 * g.inter)) : g.hidden;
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

        switch (mact) {
            case 1:
                wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 1, k_s8tc>(
                    smem, tid, warp, lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask,
                    dssrc, dssz, acc);
                break;
            case 2:
                if constexpr (2 <= k_tm / 16) {
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 2, k_s8tc>(
                        smem, tid, warp, lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc,
                        asz_mask, dssrc, dssz, acc);
                }
                break;
            case 3:
                if constexpr (3 <= k_tm / 16) {
                    wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, 3, k_s8tc>(
                        smem, tid, warp, lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc,
                        asz_mask, dssrc, dssz, acc);
                }
                break;
            default:
                wgemm_q8_kloop<k_fmt, k_mode, k_split, k_tm, k_tm / 16, k_s8tc>(
                    smem, tid, warp, lane, c, n_ks, wbase0, w_half_bytes, row_bytes, asrc, asz_mask,
                    dssrc, dssz, acc);
                break;
        }

        __syncthreads();
        const int epi_n0 = tile_hdr[3] * k_tn;
        store_wgemm_smem_epilogue<k_mode, k_split, k_tm, k_softcap, false, k_nongated>(
            smem, acc, mact, n, pb, epi_n0, tid, warp, lane, c, g.hidden, g.inter, nullptr, g.w,
            g.out);
    }
}

template <ExpertFormat k_fmt, WgemmMode k_mode, bool k_split, bool k_softcap, bool k_s8tc,
          bool k_nongated = false>
void launch_wgemm_q8_tile(int tile_m, int grid, cudaStream_t stream, const WgemmQ8Args& g) {
    if constexpr (k_fmt == ExpertFormat::q8_0 || (k_fmt == ExpertFormat::q3_k && k_s8tc) ||
                  (k_softcap && !k_s8tc)) {
        (void)tile_m;
        launch_dyn_smem(
            wgemm_q8_kernel<k_fmt, k_mode, k_split, 32, k_softcap, k_s8tc, k_nongated>, grid,
            WgemmQ8Cfg<32, k_fmt>::k_smem_bytes, stream, g);
    } else if (tile_m == 32) {
        launch_dyn_smem(
            wgemm_q8_kernel<k_fmt, k_mode, k_split, 32, k_softcap, k_s8tc, k_nongated>, grid,
            WgemmQ8Cfg<32, k_fmt>::k_smem_bytes, stream, g);
    } else {
        launch_dyn_smem(
            wgemm_q8_kernel<k_fmt, k_mode, k_split, 64, k_softcap, k_s8tc, k_nongated>, grid,
            WgemmQ8Cfg<64, k_fmt>::k_smem_bytes, stream, g);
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
    if (fmt == ExpertFormat::mxfp4) {
        SEPPIA_CHECK(exp_layout == ExpertLayout::row_major &&
                         (reinterpret_cast<std::uintptr_t>(codes) & 3u) == 0u,
                     tag);
    }
    const Shape& s = work.shape;
    const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
    SEPPIA_CHECK(tr == 32 || tr == 128, tag);
    const int k = k_is_up ? s.hidden : s.inter;
    const int ne = k_is_up ? w13_rows(layout, s.inter) : s.hidden;
    const int row_tiles = (tokens * s.top_k + tr - 1) / tr + s.experts;
    const int grid = (ne / k_tn) * row_tiles;
    const bool split = k_is_up && layout == GateUpLayout::split;
    const bool nongated = k_is_up && layout == GateUpLayout::nongated;
    const bool softcap = k_is_up && !nongated && s.softcap_act;

    const int tile_m = (tr == 32 || fmt == ExpertFormat::q8_0) ? 32 : 64;
    const WgemmQ8Args g{static_cast<const uint8_t*>(codes), a_i8,
                        reinterpret_cast<const float2*>(a_ds), work, out_bf16, s.hidden, s.inter,
                        k};
    const bool is_s8tc = exp_layout == ExpertLayout::s8tc_16x256;

    switch (fmt) {
        case ExpertFormat::mxfp4:
            if constexpr (k_mode == WgemmMode::up) {
                if (nongated) {
                    launch_wgemm_q8_tile<ExpertFormat::mxfp4, WgemmMode::up, false, false, false,
                                         true>(tile_m, grid, stream, g);
                    break;
                }
            }
            launch_wgemm_q8_fmt<ExpertFormat::mxfp4, k_mode, false>(split, softcap, tile_m, grid,
                                                                    stream, g);
            break;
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
        case ExpertFormat::q3_k:
            dispatch_bool(is_s8tc, [&](auto s8_c) {
                launch_wgemm_q8_fmt<ExpertFormat::q3_k, k_mode,
                                    std::decay_t<decltype(s8_c)>::value>(split, softcap, tile_m,
                                                                         grid, stream, g);
            });
            break;
        case ExpertFormat::q5_k:
            launch_wgemm_q8_fmt<ExpertFormat::q5_k, k_mode, false>(split, softcap, tile_m, grid,
                                                                   stream, g);
            break;
        case ExpertFormat::q6_k:
            launch_wgemm_q8_fmt<ExpertFormat::q6_k, k_mode, false>(split, softcap, tile_m, grid,
                                                                   stream, g);
            break;
        case ExpertFormat::iq4_nl:
            launch_wgemm_q8_fmt<ExpertFormat::iq4_nl, k_mode, false>(split, softcap, tile_m, grid,
                                                                     stream, g);
            break;
        case ExpertFormat::q8_0:
            launch_wgemm_q8_fmt<ExpertFormat::q8_0, k_mode, false>(split, softcap, 32, grid, stream,
                                                                   g);
            break;
        default:
            SEPPIA_UNREACHABLE();
    }
}

}  // namespace

bool wgemm_q8_supported(ExpertFormat format, GateUpLayout layout, bool is_up,
                        const LaunchPolicy& policy, const Shape& shape) noexcept {
    if (policy.cc < 80) return false;
    if (is_up && !is_supported_moe_act_layout(layout, shape.act)) return false;
    const int k = is_up ? shape.hidden : shape.inter;
    const int n = is_up ? w13_rows(layout, shape.inter) : shape.hidden;
    if (!wgemm_q8_supported_shape(format, layout, is_up, 1, n, k, shape.act == MoeAct::swiglu)) {
        return false;
    }
    const int max_tile_m = (format == ExpertFormat::q8_0) ? 32 : 64;
    return fast_smem_fits(policy, q8_smem_bytes(max_tile_m, format));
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

void wgemm_gate_up_q8(const Expert& expert, const int8_t* x_i8, const float* x_ds, int tokens,
                      const RouteWork& work, uint16_t* act_bf16, const LaunchPolicy& policy,
                      cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::up>(expert.w13, expert.w13_format, expert.gate_up, expert.w13_layout,
                                x_i8, x_ds, tokens, work, act_bf16, policy, stream,
                                "moe::wgemm_gate_up_q8: invalid arguments");
}

void wgemm_down_q8(const Expert& expert, const int8_t* act_i8, const float* act_ds, int tokens,
                   const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy& policy,
                   cudaStream_t stream) {
    run_wgemm_q8<WgemmMode::down>(expert.w2, expert.w2_format, GateUpLayout::interleaved,
                                  expert.w2_layout, act_i8, act_ds, tokens, work, down_bf16, policy,
                                  stream, "moe::wgemm_down_q8: invalid arguments");
}

}  // namespace seppia::kernels::moe
