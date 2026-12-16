#pragma once

#include "kernels/common/iq_grids.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense::detail {

inline constexpr int k_q8_done_max_tiles = 512;
inline constexpr std::size_t k_q8_partial_floats = std::size_t{262144};

struct alignas(16) S8tcTileQ4_0 {
    uint2 ql[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ4_0) == 288);

struct alignas(16) S8tcTileQ5_0 {
    uint2 ql[32];
    uint16_t qh[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ5_0) == 352);

struct alignas(16) S8tcTileQ8_0 {
    uint4 q[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileQ8_0) == 544);

struct alignas(16) S8tcTileQ3_K {
    uint32_t ql[32];
    uint16_t qh[32];
    __half2 sc[16];
};
static_assert(sizeof(S8tcTileQ3_K) == 256);
static_assert(s8tc_tile_bytes(weights::DenseFormat::q3_k) == sizeof(S8tcTileQ3_K));

struct alignas(16) S8tcTileQ4_K {
    uint2 ql[32];
    __half2 dm[16];
};
static_assert(sizeof(S8tcTileQ4_K) == 320);

struct alignas(16) S8tcTileQ5_K {
    uint2 ql[32];
    uint16_t qh[32];
    __half2 dm[16];
};
static_assert(sizeof(S8tcTileQ5_K) == 384);

struct alignas(16) S8tcTileQ6_K {
    uint2 ql[32];
    uint32_t qh[32];
    __half2 sc[16];
};
static_assert(sizeof(S8tcTileQ6_K) == 448);

struct alignas(16) S8tcTileIQ4_NL {
    uint2 ql[32];
    __half d[16];
};
static_assert(sizeof(S8tcTileIQ4_NL) == 288);

struct alignas(16) S8tcTileIQ4_XS {
    uint2 ql[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ4_XS) == 320);

struct alignas(16) S8tcTileIQ3_XXS {
    uint32_t ql[32];
    uint16_t signs[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ3_XXS) == 256);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq3_xxs) == sizeof(S8tcTileIQ3_XXS));

struct alignas(16) S8tcTileIQ3_S {
    uint32_t ql[32];
    uint16_t signs[32];
    uint8_t qh[32];
    float d[16];
};
static_assert(sizeof(S8tcTileIQ3_S) == 288);
static_assert(s8tc_tile_bytes(weights::DenseFormat::iq3_s) == sizeof(S8tcTileIQ3_S));

template <weights::DenseFormat Fmt>
__host__ __device__ constexpr std::size_t s8tc_tile_bytes_ct() noexcept {
    if constexpr (Fmt == weights::DenseFormat::q4_0) return sizeof(S8tcTileQ4_0);
    else if constexpr (Fmt == weights::DenseFormat::q5_0) return sizeof(S8tcTileQ5_0);
    else if constexpr (Fmt == weights::DenseFormat::q8_0) return sizeof(S8tcTileQ8_0);
    else if constexpr (Fmt == weights::DenseFormat::q3_k) return sizeof(S8tcTileQ3_K);
    else if constexpr (Fmt == weights::DenseFormat::q4_k) return sizeof(S8tcTileQ4_K);
    else if constexpr (Fmt == weights::DenseFormat::q5_k) return sizeof(S8tcTileQ5_K);
    else if constexpr (Fmt == weights::DenseFormat::q6_k) return sizeof(S8tcTileQ6_K);
    else if constexpr (Fmt == weights::DenseFormat::iq4_nl) return sizeof(S8tcTileIQ4_NL);
    else if constexpr (Fmt == weights::DenseFormat::iq4_xs) return sizeof(S8tcTileIQ4_XS);
    else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) return sizeof(S8tcTileIQ3_XXS);
    else if constexpr (Fmt == weights::DenseFormat::iq3_s) return sizeof(S8tcTileIQ3_S);
    else return 0;
}

__device__ __forceinline__ void unpack_iq3_xxs_4(uint32_t ql, uint16_t sg, uint32_t& a0,
                                                 uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    a0 = apply_sign_nib4(__ldg(iq_dev::k_iq3xxs_grid + (ql & 0xFFu)), sg & 0x0Fu);
    a2 = apply_sign_nib4(__ldg(iq_dev::k_iq3xxs_grid + ((ql >> 8) & 0xFFu)), (sg >> 4) & 0x0Fu);
    a1 = apply_sign_nib4(__ldg(iq_dev::k_iq3xxs_grid + ((ql >> 16) & 0xFFu)), (sg >> 8) & 0x0Fu);
    a3 = apply_sign_nib4(__ldg(iq_dev::k_iq3xxs_grid + (ql >> 24)), (sg >> 12) & 0x0Fu);
}

__device__ __forceinline__ void unpack_iq3_s_4(uint32_t ql, uint16_t sg, uint8_t qh, uint32_t& a0,
                                               uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t h = static_cast<uint32_t>(qh);
    a0 = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + ((ql & 0xFFu) | ((h & 1u) << 8))), sg & 0x0Fu);
    a2 = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + (((ql >> 8) & 0xFFu) | (((h >> 1) & 1u) << 8))),
                         (sg >> 4) & 0x0Fu);
    a1 = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + (((ql >> 16) & 0xFFu) | (((h >> 2) & 1u) << 8))),
                         (sg >> 8) & 0x0Fu);
    a3 = apply_sign_nib4(__ldg(iq_dev::k_iq3s_grid + ((ql >> 24) | (((h >> 3) & 1u) << 8))),
                         (sg >> 12) & 0x0Fu);
}

template <weights::DenseFormat Fmt, l2::Evict Evict>
__device__ __forceinline__ void unpack_s8tc_tile(const void* __restrict__ tile_ptr, int lane,
                                                 int gid, uint64_t wpol, uint32_t& a0, uint32_t& a1,
                                                 uint32_t& a2, uint32_t& a3, float& dw0, float& dm0,
                                                 float& dw1, float& dm1) {
    if constexpr (Fmt == weights::DenseFormat::q4_0) {
        const auto* t = static_cast<const S8tcTileQ4_0*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.x >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a2 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.x >> 4) & 0x0F0F0F0Fu), 0x08080808));
        a1 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.y >> 0) & 0x0F0F0F0Fu), 0x08080808));
        a3 = static_cast<uint32_t>(__vsub4(static_cast<int>((ql.y >> 4) & 0x0F0F0F0Fu), 0x08080808));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q5_0) {
        const auto* t = static_cast<const S8tcTileQ5_0*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u)), 0x10101010));
        a2 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u)), 0x10101010));
        a1 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u)), 0x10101010));
        a3 = static_cast<uint32_t>(__vsub4(
            static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u)), 0x10101010));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q8_0) {
        const auto* t = static_cast<const S8tcTileQ8_0*>(tile_ptr);
        const uint4 q = l2::ld_stream<Evict>(&t->q[lane], wpol);
        a0 = q.x;
        a1 = q.y;
        a2 = q.z;
        a3 = q.w;
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::q3_k) {
        const auto* t = static_cast<const S8tcTileQ3_K*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((((ql >> 0) & 0x03030303u) | ((q32 << 2) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a2 = ((((ql >> 2) & 0x03030303u) | ((q32 << 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a1 = ((((ql >> 4) & 0x03030303u) | ((q32 >> 0) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        a3 = ((((ql >> 6) & 0x03030303u) | ((q32 >> 1) & 0x04040404u)) + 0x7C7C7C7Cu) ^ 0x80808080u;
        const float2 f0 = __half22float2(__ldg(&t->sc[gid]));
        const float2 f1 = __half22float2(__ldg(&t->sc[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q4_k) {
        const auto* t = static_cast<const S8tcTileQ4_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = (ql.x >> 0) & 0x0F0F0F0Fu;
        a2 = (ql.x >> 4) & 0x0F0F0F0Fu;
        a1 = (ql.y >> 0) & 0x0F0F0F0Fu;
        a3 = (ql.y >> 4) & 0x0F0F0F0Fu;
        const float2 f0 = __half22float2(__ldg(&t->dm[gid]));
        const float2 f1 = __half22float2(__ldg(&t->dm[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q5_k) {
        const auto* t = static_cast<const S8tcTileQ5_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh16 = static_cast<uint32_t>(__ldg(&t->qh[lane]));
        const uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        const float2 f0 = __half22float2(__ldg(&t->dm[gid]));
        const float2 f1 = __half22float2(__ldg(&t->dm[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::q6_k) {
        const auto* t = static_cast<const S8tcTileQ6_K*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        const uint32_t qh = __ldg(&t->qh[lane]);
        a0 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)),
                    0x20202020));
        a2 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)),
                    0x20202020));
        a1 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)),
                    0x20202020));
        a3 = static_cast<uint32_t>(
            __vsub4(static_cast<int>(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)),
                    0x20202020));
        const float2 f0 = __half22float2(__ldg(&t->sc[gid]));
        const float2 f1 = __half22float2(__ldg(&t->sc[gid + 8]));
        dw0 = f0.x;
        dm0 = f0.y;
        dw1 = f1.x;
        dm1 = f1.y;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_nl) {
        const auto* t = static_cast<const S8tcTileIQ4_NL*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __half2float(__ldg(&t->d[gid]));
        dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq4_xs) {
        const auto* t = static_cast<const S8tcTileIQ4_XS*>(tile_ptr);
        const uint2 ql = l2::ld_stream_u2<Evict>(&t->ql[lane], wpol);
        a0 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 0) & 0x0F0F0F0Fu));
        a2 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.x >> 4) & 0x0F0F0F0Fu));
        a1 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 0) & 0x0F0F0F0Fu));
        a3 = static_cast<uint32_t>(iq4nl_decode4_nibbles((ql.y >> 4) & 0x0F0F0F0Fu));
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_xxs) {
        const auto* t = static_cast<const S8tcTileIQ3_XXS*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint16_t sg = __ldg(&t->signs[lane]);
        unpack_iq3_xxs_4(ql, sg, a0, a1, a2, a3);
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    } else if constexpr (Fmt == weights::DenseFormat::iq3_s) {
        const auto* t = static_cast<const S8tcTileIQ3_S*>(tile_ptr);
        const uint32_t ql = l2::ld_stream_u32<Evict>(&t->ql[lane], wpol);
        const uint16_t sg = __ldg(&t->signs[lane]);
        const uint8_t qh = __ldg(&t->qh[lane]);
        unpack_iq3_s_4(ql, sg, qh, a0, a1, a2, a3);
        dw0 = __ldg(&t->d[gid]);
        dw1 = __ldg(&t->d[gid + 8]);
        dm0 = 0.0f;
        dm1 = 0.0f;
    }
}

void s8tc_dequant_rows(const weights::Dense& w, void* out_bf16, Stream stream);

void s8tc_dequant_fp8_rows(const weights::Dense& w, void* out_fp8, float* out_scales,
                           Stream stream);

void s8tc_dequant_int8_rows(const weights::Dense& w, int8_t* out_i8, float* out_scales,
                            Stream stream);

void s8tc_gemv_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                  void* out_bf16, float* out_f32, int sms, bool use_pdl, bool use_l2, Stream stream,
                  float* split_partial = nullptr, uint32_t* split_done = nullptr);

void s8tc_gated_mix_q8(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                       const __nv_bfloat16* xn, float* split_partial, uint32_t* split_done,
                       uint16_t* out_bf16, int32_t* q8_qs_out, float2* q8_ds_out,
                       const GatedMixSpec& spec, int sms, bool use_pdl, bool use_l2, Stream stream);

void s8tc_silu_q8_fused(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds,
                        float* split_partial, uint32_t* split_done, uint16_t* silu_bf16_out,
                        float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                        const SiluQ8Spec& spec, int sms, bool use_pdl, bool use_l2, Stream stream);

void s8tc_swiglu_q8(const weights::Dense& w_gate, const weights::Dense& w_up, int m,
                    const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                    float2* q8_ds_out, bool emit_q8, int sms, bool use_pdl, bool use_l2,
                    Stream stream);

}  // namespace seppia::kernels::dense::detail
