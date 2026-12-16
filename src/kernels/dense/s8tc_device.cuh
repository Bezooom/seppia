#pragma once

#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/s8tc_tiles.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::dense::detail {

inline int pick_s8tc_split_k(int row_tiles, int n_blks, int max_sk, int target_ctas) noexcept {
    if (max_sk < 2 || row_tiles <= 0) return 1;
    constexpr int k_cands[] = {32, 16, 8, 4, 2};
    for (int cand : k_cands) {
        if (cand <= max_sk && (n_blks % cand) == 0 && row_tiles * cand <= target_ctas) {
            return cand;
        }
    }
    for (int cand : k_cands) {
        if (cand <= max_sk && row_tiles * cand <= target_ctas) return cand;
    }
    return 1;
}

inline int pick_wave_split_k(int row_tiles, int n_blks, int max_sk, int eff_sms) noexcept {
    const int cap = std::min(max_sk, eff_sms / std::max(1, row_tiles));
    if (cap < 2) return 1;
    const int min_div_ctas = (eff_sms * 3) / 4;
    for (int cand = cap; cand >= 2; --cand) {
        if ((n_blks % cand) == 0 && row_tiles * cand >= min_div_ctas) return cand;
    }
    return cap;
}

__host__ __device__ constexpr bool m1_use_dp4a(weights::DenseFormat fmt) noexcept {
    return fmt == weights::DenseFormat::q8_0;
}

template <l2::Evict E>
__device__ __forceinline__ uint4 ld_s8tc_u4(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint4*>(ptr));
    else return __ldcs(static_cast<const uint4*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint2 ld_s8tc_u2(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u2<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint2*>(ptr));
    else return __ldcs(static_cast<const uint2*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint32_t ld_s8tc_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u32<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint32_t*>(ptr));
    else return __ldcs(static_cast<const uint32_t*>(ptr));
#endif
}

template <l2::Evict E>
__device__ __forceinline__ uint16_t ld_s8tc_u16(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return l2::ld_stream_u16<E>(ptr, pol);
#else
    (void)pol;
    if constexpr (E == l2::Evict::none) return __ldg(static_cast<const uint16_t*>(ptr));
    else return __ldcs(static_cast<const uint16_t*>(ptr));
#endif
}

template <weights::DenseFormat Fmt>
struct RawTile;

template <>
struct RawTile<weights::DenseFormat::q4_0> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q5_0> {
    uint2 ql;
    uint16_t qh;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q8_0> {
    uint4 q;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::q3_k> {
    uint32_t ql;
    uint16_t qh;
    __half2 sc0;
    __half2 sc1;
};

template <>
struct RawTile<weights::DenseFormat::q4_k> {
    uint2 ql;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q5_k> {
    uint2 ql;
    uint16_t qh;
    __half2 dm0;
    __half2 dm1;
};

template <>
struct RawTile<weights::DenseFormat::q6_k> {
    uint2 ql;
    uint32_t qh;
    __half2 sc0;
    __half2 sc1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_nl> {
    uint2 ql;
    __half d0;
    __half d1;
};

template <>
struct RawTile<weights::DenseFormat::iq4_xs> {
    uint2 ql;
    float d0;
    float d1;
};

template <>
struct RawTile<weights::DenseFormat::iq3_xxs> {
    uint32_t ql;
    uint16_t signs;
    float d0;
    float d1;
};

template <>
struct RawTile<weights::DenseFormat::iq3_s> {
    uint32_t ql;
    uint32_t signs_qh;
    float d0;
    float d1;
};

template <weights::DenseFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ RawTile<Fmt> fetch_raw_tile(const void* __restrict__ tile_ptr, int lane,
                                                       int gid, uint64_t wpol) {
    RawTile<Fmt> rt{};
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const S8tcTileQ4_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const S8tcTileQ5_0*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const S8tcTileQ8_0*>(tile_ptr);
        rt.q = ld_s8tc_u4<Evict>(&t->q[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const auto* t = static_cast<const S8tcTileQ3_K*>(tile_ptr);
        rt.ql = ld_s8tc_u32<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane], wpol);
        rt.sc0 = __ldg(&t->sc[gid]);
        rt.sc1 = __ldg(&t->sc[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const S8tcTileQ4_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const S8tcTileQ5_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u16<Evict>(&t->qh[lane], wpol);
        rt.dm0 = __ldg(&t->dm[gid]);
        rt.dm1 = __ldg(&t->dm[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const S8tcTileQ6_K*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.qh = ld_s8tc_u32<Evict>(&t->qh[lane], wpol);
        rt.sc0 = __ldg(&t->sc[gid]);
        rt.sc1 = __ldg(&t->sc[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const S8tcTileIQ4_NL*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const S8tcTileIQ4_XS*>(tile_ptr);
        rt.ql = ld_s8tc_u2<Evict>(&t->ql[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        const auto* t = static_cast<const S8tcTileIQ3_XXS*>(tile_ptr);
        rt.ql = ld_s8tc_u32<Evict>(&t->ql[lane], wpol);
        rt.signs = ld_s8tc_u16<Evict>(&t->signs[lane], wpol);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        const auto* t = static_cast<const S8tcTileIQ3_S*>(tile_ptr);
        rt.ql = ld_s8tc_u32<Evict>(&t->ql[lane], wpol);
        rt.signs_qh = static_cast<uint32_t>(ld_s8tc_u16<Evict>(&t->signs[lane], wpol)) |
                      (static_cast<uint32_t>(__ldg(&t->qh[lane])) << 16);
        rt.d0 = __ldg(&t->d[gid]);
        rt.d1 = __ldg(&t->d[gid + 8]);
    }
    return rt;
}

template <l2::Evict Evict>
__device__ __forceinline__ RawTile<weights::DenseFormat::q6_k>
fetch_q6k_stream_tile(const void* __restrict__ tile_ptr, int lane, int gid, uint64_t wpol) {
    const auto* t = static_cast<const S8tcTileQ6_K*>(tile_ptr);
    RawTile<weights::DenseFormat::q6_k> rt{};
    rt.ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
    rt.qh = l2::ld_stream_u32<Evict>(&t->qh[lane], wpol);
    rt.sc0 = __ldg(&t->sc[gid]);
    rt.sc1 = __ldg(&t->sc[gid + 8]);
    return rt;
}

__device__ __forceinline__ float gth_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ void dp4a_q8_tile_step_m1(const RawTile<weights::DenseFormat::q8_0>& rt,
                                                     const int32_t* __restrict__ q8_qs,
                                                     const float2* __restrict__ q8_ds, int blk,
                                                     int gth, float& acc0, float& acc1) {
    const std::size_t qoff = static_cast<std::size_t>(blk) * 8u;
    const int32_t b0 = pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth));
    const int32_t b1 = pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth + 4));
    const float dsx = pdl_ldg_dep_f32x2(q8_ds + static_cast<std::size_t>(blk)).x;
    const int32_t s0 =
        __dp4a(static_cast<int32_t>(rt.q.z), b1, __dp4a(static_cast<int32_t>(rt.q.x), b0, 0));
    const int32_t s1 =
        __dp4a(static_cast<int32_t>(rt.q.w), b1, __dp4a(static_cast<int32_t>(rt.q.y), b0, 0));
    acc0 = fmaf(__half2float(rt.d0) * dsx, static_cast<float>(s0), acc0);
    acc1 = fmaf(__half2float(rt.d1) * dsx, static_cast<float>(s1), acc1);
}

template <weights::DenseFormat Fmt, int BT, bool IsM1 = false, bool UseDp4aM1 = false>
__device__ __forceinline__ void mma_raw_tile_step(const RawTile<Fmt>& rt,
                                                  const int32_t* __restrict__ q8_qs,
                                                  const float2* __restrict__ q8_ds, int nblocks,
                                                  int blk, int loc_m, int gid, int gth,
                                                  float (&acc)[BT][4]) {
    if constexpr (IsM1 && BT == 1 && UseDp4aM1 && m1_use_dp4a(Fmt)) {
        (void)nblocks;
        (void)loc_m;
        (void)gid;
        dp4a_q8_tile_step_m1(rt, q8_qs, q8_ds, blk, gth, acc[0][0], acc[0][2]);
        return;
    }
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        a0 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a2 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.x >> 4) & 0x0F0F0F0Fu), 0x08080808));
        a1 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a3 = static_cast<uint32_t>(__vsub4(static_cast<int>((rt.ql.y >> 4) & 0x0F0F0F0Fu), 0x08080808));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u)),
            0x10101010));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u)),
            0x10101010));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u)),
            0x10101010));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u)),
            0x10101010));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        a0 = rt.q.x;
        a1 = rt.q.y;
        a2 = rt.q.z;
        a3 = rt.q.w;
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((((rt.ql >> 0) & 0x03030303u) | ((q32 << 2) & 0x04040404u)) + 0x7C7C7C7Cu) ^
             0x80808080u;
        a2 = ((((rt.ql >> 2) & 0x03030303u) | ((q32 << 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^
             0x80808080u;
        a1 = ((((rt.ql >> 4) & 0x03030303u) | ((q32 >> 0) & 0x04040404u)) + 0x7C7C7C7Cu) ^
             0x80808080u;
        a3 = ((((rt.ql >> 6) & 0x03030303u) | ((q32 >> 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^
             0x80808080u;
        const float2 f0 = __half22float2(rt.sc0);
        const float2 f1 = __half22float2(rt.sc1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        a0 = (rt.ql.x >> 0) & 0x0F0F0F0Fu;
        a2 = (rt.ql.x >> 4) & 0x0F0F0F0Fu;
        a1 = (rt.ql.y >> 0) & 0x0F0F0F0Fu;
        a3 = (rt.ql.y >> 4) & 0x0F0F0F0Fu;
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const uint32_t qh16 = static_cast<uint32_t>(rt.qh);
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        const float2 f0 = __half22float2(rt.dm0);
        const float2 f1 = __half22float2(rt.dm1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 0) & 0x0F0F0F0Fu) | ((rt.qh << 4) & 0x30303030u)),
            0x20202020));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.x >> 4) & 0x0F0F0F0Fu) | ((rt.qh << 2) & 0x30303030u)),
            0x20202020));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 0) & 0x0F0F0F0Fu) | ((rt.qh >> 0) & 0x30303030u)),
            0x20202020));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((rt.ql.y >> 4) & 0x0F0F0F0Fu) | ((rt.qh >> 2) & 0x30303030u)),
            0x20202020));
        const float2 f0 = __half22float2(rt.sc0);
        const float2 f1 = __half22float2(rt.sc1);
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __half2float(rt.d0);
        dw1 = __half2float(rt.d1);
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((rt.ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = rt.d0;
        dw1 = rt.d1;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        unpack_iq3_xxs_4(rt.ql, rt.signs, a0, a1, a2, a3);
        dw0 = rt.d0;
        dw1 = rt.d1;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        unpack_iq3_s_4(rt.ql, static_cast<uint16_t>(rt.signs_qh),
                       static_cast<uint8_t>(rt.signs_qh >> 16), a0, a1, a2, a3);
        dw0 = rt.d0;
        dw1 = rt.d1;
    }

#pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int m_base = bt * 8;
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        float2 ds0 = make_float2(0.0f, 0.0f);
        float2 ds1 = make_float2(0.0f, 0.0f);
        if constexpr (IsM1) {
            (void)nblocks;
            (void)loc_m;
            (void)m_base;
            (void)ds1;
            if (gid == 0) {
                const std::size_t qoff = static_cast<std::size_t>(blk) * 8u;
                b0 = static_cast<uint32_t>(
                    pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(
                    pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            if (gth == 0) ds0 = pdl_ldg_dep_f32x2(q8_ds + static_cast<std::size_t>(blk));
        } else {
            const int mg = m_base + gid;
            if (mg < loc_m) {
                const std::size_t qoff =
                    (static_cast<std::size_t>(mg) * static_cast<std::size_t>(nblocks) +
                     static_cast<std::size_t>(blk)) *
                    8u;
                b0 = static_cast<uint32_t>(
                    pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth)));
                b1 = static_cast<uint32_t>(
                    pdl_ldg_dep_i32(q8_qs + qoff + static_cast<std::size_t>(gth + 4)));
            }
            const int m0 = m_base + 2 * gth;
            const int m1 = m0 + 1;
            if (m0 < loc_m) {
                ds0 = pdl_ldg_dep_f32x2(q8_ds +
                                        static_cast<std::size_t>(m0) *
                                            static_cast<std::size_t>(nblocks) +
                                        static_cast<std::size_t>(blk));
            }
            if (m1 < loc_m) {
                ds1 = pdl_ldg_dep_f32x2(q8_ds +
                                        static_cast<std::size_t>(m1) *
                                            static_cast<std::size_t>(nblocks) +
                                        static_cast<std::size_t>(blk));
            }
        }

        if constexpr (Fmt == weights::DenseFormat::q6_k || Fmt == weights::DenseFormat::q3_k) {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t a_lo[4] = {a0, a1, 0u, 0u};
            mma_m16n8k32_s8(s, a_lo, b0, 0u);
            int32_t h[4] = {0, 0, 0, 0};
            const uint32_t a_hi[4] = {0u, 0u, a2, a3};
            mma_m16n8k32_s8(h, a_hi, 0u, b1);
            acc[bt][0] = fmaf(ds0.x, fmaf(dw0, static_cast<float>(s[0]), dm0 * static_cast<float>(h[0])), acc[bt][0]);
            acc[bt][2] = fmaf(ds0.x, fmaf(dw1, static_cast<float>(s[2]), dm1 * static_cast<float>(h[2])), acc[bt][2]);
            if constexpr (!IsM1) {
                acc[bt][1] = fmaf(ds1.x, fmaf(dw0, static_cast<float>(s[1]), dm0 * static_cast<float>(h[1])), acc[bt][1]);
                acc[bt][3] = fmaf(ds1.x, fmaf(dw1, static_cast<float>(s[3]), dm1 * static_cast<float>(h[3])), acc[bt][3]);
            }
        } else {
            int32_t s[4] = {0, 0, 0, 0};
            const uint32_t af[4] = {a0, a1, a2, a3};
            mma_m16n8k32_s8(s, af, b0, b1);
            if constexpr (Fmt == weights::DenseFormat::q4_k || Fmt == weights::DenseFormat::q5_k) {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), fmaf(-dm0, ds0.y, acc[bt][0]));
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), fmaf(-dm1, ds0.y, acc[bt][2]));
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), fmaf(-dm0, ds1.y, acc[bt][1]));
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), fmaf(-dm1, ds1.y, acc[bt][3]));
                }
            } else {
                acc[bt][0] = fmaf(dw0 * ds0.x, static_cast<float>(s[0]), acc[bt][0]);
                acc[bt][2] = fmaf(dw1 * ds0.x, static_cast<float>(s[2]), acc[bt][2]);
                if constexpr (!IsM1) {
                    acc[bt][1] = fmaf(dw0 * ds1.x, static_cast<float>(s[1]), acc[bt][1]);
                    acc[bt][3] = fmaf(dw1 * ds1.x, static_cast<float>(s[3]), acc[bt][3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void emit_q8_warp32(uint16_t bf_bits, int32_t* q8_qs_out,
                                               float2* q8_ds_out, std::size_t blk, int lane) {
    const float v = bf16_bits_to_f32(bf_bits);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv_d)));
    int32_t sum_q = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    }
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        q8_qs_out[blk * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        q8_ds_out[blk] = make_float2(d, d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ uint32_t splitk_arrive_last(uint32_t* split_done, int tile_idx,
                                                       int split_k) {
    uint32_t ticket = 0u;
    // Acquire-release atomic orders prior split_partial stores before last-CTA reduction.
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                 : "=r"(ticket)
                 : "l"(split_done + tile_idx)
                 : "memory");
    const uint32_t is_last = (ticket == static_cast<uint32_t>(split_k - 1)) ? 1u : 0u;
    if (is_last != 0u) split_done[tile_idx] = 0u;
    return is_last;
}

__device__ __forceinline__ float sum_splitk_partials_cg(const float* base, int split_k,
                                                        std::size_t stride) {
    if (split_k == 2) {
        return __ldcg(base) + __ldcg(base + stride);
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int k = 0;
    for (; k + 3 < split_k; k += 4) {
        s0 += __ldcg(base + static_cast<std::size_t>(k) * stride);
        s1 += __ldcg(base + static_cast<std::size_t>(k + 1) * stride);
        s2 += __ldcg(base + static_cast<std::size_t>(k + 2) * stride);
        s3 += __ldcg(base + static_cast<std::size_t>(k + 3) * stride);
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; k < split_k; ++k) {
        total += __ldcg(base + static_cast<std::size_t>(k) * stride);
    }
    return total;
}

template <weights::DenseFormat Fmt, int BT, l2::Evict Evict>
__device__ __forceinline__ void accumulate_s8tc_k_loop(
    const uint8_t* __restrict__ tp, int n_blks, int lane, int gid, int gth, uint64_t wpol,
    const int32_t* __restrict__ q8_qs_sub, const float2* __restrict__ q8_ds_sub, int loc_m,
    float (&acc)[BT][4]) {
    constexpr std::size_t k_tb = s8tc_tile_bytes_ct<Fmt>();
    constexpr bool k_iq3 =
        (Fmt == weights::DenseFormat::iq3_xxs || Fmt == weights::DenseFormat::iq3_s);
    if constexpr (k_iq3) {
        pdl_wait();
#pragma unroll 1
        for (int blk = 0; blk < n_blks; ++blk) {
            const RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(
                tp + static_cast<std::size_t>(blk) * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth, acc);
        }
        return;
    }
    if (n_blks == 8) {
        if constexpr (BT == 1) {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r1 = fetch_raw_tile<Fmt, Evict>(tp + 1u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r2 = fetch_raw_tile<Fmt, Evict>(tp + 2u * k_tb, lane, gid, wpol);
            RawTile<Fmt> r3 = fetch_raw_tile<Fmt, Evict>(tp + 3u * k_tb, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
            r0 = fetch_raw_tile<Fmt, Evict>(tp + 4u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 1, loc_m, gid, gth, acc);
            r1 = fetch_raw_tile<Fmt, Evict>(tp + 5u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 2, loc_m, gid, gth, acc);
            r2 = fetch_raw_tile<Fmt, Evict>(tp + 6u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 3, loc_m, gid, gth, acc);
            r3 = fetch_raw_tile<Fmt, Evict>(tp + 7u * k_tb, lane, gid, wpol);
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 4, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r1, q8_qs_sub, q8_ds_sub, 8, 5, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r2, q8_qs_sub, q8_ds_sub, 8, 6, loc_m, gid, gth, acc);
            mma_raw_tile_step<Fmt, BT>(r3, q8_qs_sub, q8_ds_sub, 8, 7, loc_m, gid, gth, acc);
        } else {
            RawTile<Fmt> r0 = fetch_raw_tile<Fmt, Evict>(tp + 0u * k_tb, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, 0, loc_m, gid, gth, acc);
#pragma unroll
            for (int blk = 1; blk < 8; ++blk) {
                r0 = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                                gid, wpol);
                mma_raw_tile_step<Fmt, BT>(r0, q8_qs_sub, q8_ds_sub, 8, blk, loc_m, gid, gth, acc);
            }
        }
    } else if (n_blks > 0) {
        if constexpr (BT >= 2) {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, 0, loc_m, gid, gth, acc);
            for (int blk = 1; blk < n_blks; ++blk) {
                cur = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk) * k_tb, lane,
                                                 gid, wpol);
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
            }
        } else {
            RawTile<Fmt> cur = fetch_raw_tile<Fmt, Evict>(tp, lane, gid, wpol);
            pdl_wait();
            for (int blk = 0; blk < n_blks; ++blk) {
                RawTile<Fmt> nxt{};
                if (blk + 1 < n_blks) {
                    nxt = fetch_raw_tile<Fmt, Evict>(tp + static_cast<std::size_t>(blk + 1) * k_tb,
                                                     lane, gid, wpol);
                }
                mma_raw_tile_step<Fmt, BT>(cur, q8_qs_sub, q8_ds_sub, n_blks, blk, loc_m, gid, gth,
                                           acc);
                cur = nxt;
            }
        }
    } else {
        pdl_wait();
    }
}

template <class Fn>
inline void dispatch_s8tc_fmt(weights::DenseFormat fmt, const char* msg, Fn&& fn) {
    using F = weights::DenseFormat;
    switch (fmt) {
        case F::q4_0: fn(std::integral_constant<F, F::q4_0>{}); break;
        case F::q5_0: fn(std::integral_constant<F, F::q5_0>{}); break;
        case F::q8_0: fn(std::integral_constant<F, F::q8_0>{}); break;
        case F::q3_k: fn(std::integral_constant<F, F::q3_k>{}); break;
        case F::q4_k: fn(std::integral_constant<F, F::q4_k>{}); break;
        case F::q5_k: fn(std::integral_constant<F, F::q5_k>{}); break;
        case F::q6_k: fn(std::integral_constant<F, F::q6_k>{}); break;
        case F::iq4_nl:  fn(std::integral_constant<F, F::iq4_nl>{}); break;
        case F::iq4_xs:  fn(std::integral_constant<F, F::iq4_xs>{}); break;
        case F::iq3_xxs: fn(std::integral_constant<F, F::iq3_xxs>{}); break;
        case F::iq3_s:   fn(std::integral_constant<F, F::iq3_s>{}); break;
        default: SEPPIA_CHECK(false, msg);
    }
}

void launch_s8tc_q6k_topk_stage1(const uint8_t* w_tiles, int cols, int valid_vocab, int m,
                                 int top_k, int n_blocks, const int32_t* q8_qs,
                                 const float2* q8_ds, float* stage_vals, int32_t* stage_ids,
                                 bool use_l2, Stream stream);

}  // namespace seppia::kernels::dense::detail
