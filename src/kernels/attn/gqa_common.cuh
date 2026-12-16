#pragma once

#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_gqa_nw = 8;
inline constexpr int k_gqa_nt = k_gqa_nw * 32;
inline constexpr int k_gqa_tile = 8;
inline constexpr int k_gqa_d = k_gqa_head_dim;
inline constexpr int k_gqa_tc_dch = k_gqa_d / 8;
inline constexpr int k_gqa_halves = k_gqa_seal_halves;

__device__ __forceinline__ int gqa_map_tok(const int32_t* __restrict__ bt, int max_pages,
                                           int tok) {
    if (bt == nullptr) return tok;
    const int lp = tok >> 4;
    const int pp = (lp >= 0 && lp < max_pages) ? __ldg(bt + lp) : 0;
    return (pp << 4) | (tok & 15);
}

__device__ __forceinline__ int64_t gqa_map_tok64(const int32_t* __restrict__ bt, int max_pages,
                                                 int64_t tok) {
    if (bt == nullptr) return tok;
    const int lp = static_cast<int>(tok >> 4);
    const int pp = (lp >= 0 && lp < max_pages) ? __ldg(bt + lp) : 0;
    return (static_cast<int64_t>(pp) << 4) | (tok & 15);
}

__device__ __forceinline__ int gqa_map_block(const int32_t* __restrict__ bt, int max_pages,
                                             int bi) {
    if (bt == nullptr) return bi;
    return (bi >= 0 && bi < max_pages) ? __ldg(bt + bi) : 0;
}

enum class GqaKvKind : int { bf16 = 0, fp8 = 1, seal = 2 };

template <GqaKvKind Kind, int BK = 0, int BV = 0>
struct GqaFmtTag {
    static constexpr GqaKvKind k_kind = Kind;
    static constexpr int k_bk = BK;
    static constexpr int k_bv = BV;
    static constexpr bool k_is_seal = (Kind == GqaKvKind::seal);
};

template <bool IsSeal>
struct GqaSmem {
    static constexpr int k_k_off = 0;
    static constexpr int k_v_off = k_k_off + k_gqa_tile * k_gqa_d * 4;
    static constexpr int k_scores_off = k_v_off + k_gqa_tile * k_gqa_d * 4;
    static constexpr int k_toks_off = k_scores_off + k_gqa_nw * k_gqa_tile * 4;
    static constexpr int k_lut_off = k_toks_off + k_gqa_tile * 4;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};
static_assert(GqaSmem<true>::k_bytes <= 49152);

template <int B>
__device__ __forceinline__ void decode_seal_half_lut(const char* __restrict__ blk_half, int slot,
                                                     const uint16_t* s_lut, int lane,
                                                     const float (&mu)[4], float (&out)[4]) {
    constexpr int k_nw_tok = 4 * B;
    const auto* const words = reinterpret_cast<const uint32_t*>(blk_half + slot * B * 16);
    // Warp-shuffle circular word broadcast avoids local-memory array indexing spills.
    const uint32_t w_lane = (lane < k_nw_tok) ? __ldg(words + lane) : 0u;
    const int bit0 = B * 4 * lane;
    const int wi0 = bit0 >> 5;
    const int rel0 = bit0 & 31;
    const int wi1 = (wi0 + 1 < k_nw_tok) ? (wi0 + 1) : 0;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_lane, wi0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_lane, wi1);
    uint32_t s2 = 0u;
    if constexpr (B == 3) {
        const int wi2 = (wi1 + 1 < k_nw_tok) ? (wi1 + 1) : 0;
        s2 = __shfl_sync(0xFFFFFFFFu, w_lane, wi2);
    }

    const float a_sc =
        bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(blk_half + B * 256) + slot));
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t w10 = extract_w10<B>(s0, s1, s2, rel0 + B * e);
        const uint16_t h16 = read_seal_lut(s_lut, w10);
        out[e] = fmaf(a_sc, __half2float(__ushort_as_half(h16)), mu[e]);
    }
}

template <int B>
__device__ __forceinline__ void decode_seal_half_token(const char* __restrict__ blk_half,
                                                       const char* __restrict__ aux_half, int kv,
                                                       int slot, const uint16_t* s_lut, int lane,
                                                       float (&out)[4]) {
    float mu[4];
    decode_seal_half_aux(aux_half, kv, lane, mu);
    decode_seal_half_lut<B>(blk_half, slot, s_lut, lane, mu, out);
}

__device__ __forceinline__ void gqa_tc_store_f32x8_f16(uint16_t* dst, int row,
                                                       const float (&v0)[4],
                                                       const float (&v1)[4], int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, c0) + h0) =
        make_uint2(clamped_f16x2(v0[0], v0[1]), clamped_f16x2(v0[2], v0[3]));
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, 16 + c0) + h0) =
        make_uint2(clamped_f16x2(v1[0], v1[1]), clamped_f16x2(v1[2], v1[3]));
}

__device__ __forceinline__ void gqa_tc_store_bf16x8_as_f16(uint16_t* dst, int row, int c,
                                                           const uint4& raw) {
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, c)) =
        make_uint4(bf16x2_to_f16x2_clamped(raw.x), bf16x2_to_f16x2_clamped(raw.y),
                   bf16x2_to_f16x2_clamped(raw.z), bf16x2_to_f16x2_clamped(raw.w));
}

__device__ __forceinline__ void gqa_tc_store_zero_row(uint16_t* dst, int row, int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, c0) + h0) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, 16 + c0) + h0) =
        make_uint2(0u, 0u);
}

__device__ __forceinline__ void gqa_tc_stage_seal_q_row(uint16_t* dst, int row,
                                                        const uint16_t* __restrict__ src,
                                                        int lane) {
    float q0[4];
    float q1[4];
    load_bf16x4(src + 4 * lane, q0);
    load_bf16x4(src + 128 + 4 * lane, q1);
    rotate_seal(q0, lane);
    rotate_seal(q1, lane);
    gqa_tc_store_f32x8_f16(dst, row, q0, q1, lane);
}

__device__ __forceinline__ void gqa_tc_stage_bf16_q_row_as_f16(uint16_t* dst, int row,
                                                               const uint16_t* __restrict__ src,
                                                               int lane) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + 8 * lane));
    gqa_tc_store_bf16x8_as_f16(dst, row, lane, raw);
}

__device__ __forceinline__ void gqa_tc_store_fp8x16_f16(uint16_t* dst, int row, int c,
                                                        const uint4& raw) {
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, 2 * c)) =
        make_uint4(fp8x::e4m3x2_to_f16x2(raw.x & 0xFFFFu),
                   fp8x::e4m3x2_to_f16x2(raw.x >> 16),
                   fp8x::e4m3x2_to_f16x2(raw.y & 0xFFFFu),
                   fp8x::e4m3x2_to_f16x2(raw.y >> 16));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, 2 * c + 1)) =
        make_uint4(fp8x::e4m3x2_to_f16x2(raw.z & 0xFFFFu),
                   fp8x::e4m3x2_to_f16x2(raw.z >> 16),
                   fp8x::e4m3x2_to_f16x2(raw.w & 0xFFFFu),
                   fp8x::e4m3x2_to_f16x2(raw.w >> 16));
}

template <class Tag, bool IsV>
__device__ __forceinline__ void gqa_tc_load_seal_row(
    uint16_t* dst, int row, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tok,
    int boundary, const uint16_t* s_lut, int lane, int& cached_bi, float (&mu0)[4],
    float (&mu1)[4], const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    if (tok < 0) {
        gqa_tc_store_zero_row(dst, row, lane);
        return;
    }
    if (tok < k_seal_sink || tok >= boundary) {
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        const bool is_sink = tok < k_seal_sink;
        const std::size_t base =
            is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d
                    : (static_cast<std::size_t>(g) * k_seal_ring +
                       ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                          k_gqa_d;
        const auto* const src = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
        const uint2 r0 = __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        const uint2 r1 = __ldg(reinterpret_cast<const uint2*>(src + 128 + 4 * lane));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, c0) + h0) =
            make_uint2(bf16x2_to_f16x2_clamped(r0.x), bf16x2_to_f16x2_clamped(r0.y));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, 16 + c0) + h0) =
            make_uint2(bf16x2_to_f16x2_clamped(r1.x), bf16x2_to_f16x2_clamped(r1.y));
        return;
    }
    constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
    constexpr int k_kv_slot = IsV ? 1 : 0;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
    const int bi = tok >> 4;
    const int phys_bi = gqa_map_block(block_table, max_pages, bi);
    const int slot = tok & 15;
    const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves;
    const std::size_t hb1 = hb0 + 1;
    const auto* const cptr = static_cast<const char*>(cache);
    const auto* const aptr = static_cast<const char*>(aux_cache);
    if (bi != cached_bi) {
        decode_seal_half_aux(aptr + hb0 * k_seal_aux_bytes, k_kv_slot, lane, mu0);
        decode_seal_half_aux(aptr + hb1 * k_seal_aux_bytes, k_kv_slot, lane, mu1);
        cached_bi = bi;
    }
    float x0[4];
    float x1[4];
    decode_seal_half_lut<k_bits>(cptr + hb0 * k_blk_bytes, slot, s_lut, lane, mu0, x0);
    decode_seal_half_lut<k_bits>(cptr + hb1 * k_blk_bytes, slot, s_lut, lane, mu1, x1);
    gqa_tc_store_f32x8_f16(dst, row, x0, x1, lane);
}

template <class Tag>
__device__ __forceinline__ void load_gqa_kv_token(const void* __restrict__ k_cache,
                                                  const void* __restrict__ v_cache,
                                                  const void* __restrict__ aux_cache,
                                                  const void* __restrict__ k_sink,
                                                  const void* __restrict__ v_sink,
                                                  const void* __restrict__ k_win,
                                                  const void* __restrict__ v_win, int kv_heads,
                                                  int g, int tok, int boundary,
                                                  const uint16_t* s_lut, int lane,
                                                  float* __restrict__ dst_k,
                                                  float* __restrict__ dst_v,
                                                  const int32_t* __restrict__ block_table = nullptr,
                                                  int max_pages = 0) {
    float k0[4], k1[4], v0[4], v1[4];
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const int ptok = gqa_map_tok(block_table, max_pages, tok);
        const std::size_t base =
            (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint16_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint16_t*>(v_cache) + base;
        load_bf16x4(kc + 4 * lane, k0);
        load_bf16x4(kc + 128 + 4 * lane, k1);
        load_bf16x4(vc + 4 * lane, v0);
        load_bf16x4(vc + 128 + 4 * lane, v1);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const int ptok = gqa_map_tok(block_table, max_pages, tok);
        const std::size_t base =
            (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else if (tok >= boundary) {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(kw + 128 + 4 * lane, k1);
            load_bf16x4(vw + 4 * lane, v0);
            load_bf16x4(vw + 128 + 4 * lane, v1);
        } else {
            constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
            constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
            const int phys_bi = gqa_map_block(block_table, max_pages, tok >> 4);
            const int slot = tok & 15;
            const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves;
            const std::size_t hb1 = hb0 + 1;
            const auto* const kc = static_cast<const char*>(k_cache);
            const auto* const vc = static_cast<const char*>(v_cache);
            const auto* const ac = static_cast<const char*>(aux_cache);
            decode_seal_half_token<Tag::k_bk>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0, slot,
                                              s_lut, lane, k0);
            decode_seal_half_token<Tag::k_bk>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0, slot,
                                              s_lut, lane, k1);
            decode_seal_half_token<Tag::k_bv>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1, slot,
                                              s_lut, lane, v0);
            decode_seal_half_token<Tag::k_bv>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1, slot,
                                              s_lut, lane, v1);
        }
    }

    *reinterpret_cast<float4*>(dst_k + 4 * lane) = make_float4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<float4*>(dst_k + 128 + 4 * lane) = make_float4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<float4*>(dst_v + 4 * lane) = make_float4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<float4*>(dst_v + 128 + 4 * lane) = make_float4(v1[0], v1[1], v1[2], v1[3]);
}

__device__ __forceinline__ void gqa_attend_tile(const float (&q0)[4], const float (&q1)[4],
                                                const float* __restrict__ s_k,
                                                const float* __restrict__ s_v,
                                                float* __restrict__ s_row_scores, int n_tile,
                                                float scale_log2e, int lane, float& m, float& l,
                                                float (&acc0)[4], float (&acc1)[4]) {
    float tile_max = m;
    for (int j = 0; j < n_tile; ++j) {
        const float4 k0 = *reinterpret_cast<const float4*>(s_k + j * k_gqa_d + 4 * lane);
        const float4 k1 = *reinterpret_cast<const float4*>(s_k + j * k_gqa_d + 128 + 4 * lane);
        float d = fmaf(q0[0], k0.x, fmaf(q0[1], k0.y, fmaf(q0[2], k0.z, q0[3] * k0.w)));
        d = fmaf(q1[0], k1.x, fmaf(q1[1], k1.y, fmaf(q1[2], k1.z, fmaf(q1[3], k1.w, d))));
        const float s = warp_reduce_sum(d) * scale_log2e;
        if (lane == 0) s_row_scores[j] = s;
        tile_max = fmaxf(tile_max, s);
    }
    __syncwarp();

    if (tile_max > m) {
        const float alpha = ex2_approx_ftz(m - tile_max);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] *= alpha;
            acc1[e] *= alpha;
        }
        l *= alpha;
        m = tile_max;
    }

    for (int j = 0; j < n_tile; ++j) {
        const float p = ex2_approx_ftz(s_row_scores[j] - m);
        l += p;
        const float4 v0 = *reinterpret_cast<const float4*>(s_v + j * k_gqa_d + 4 * lane);
        const float4 v1 = *reinterpret_cast<const float4*>(s_v + j * k_gqa_d + 128 + 4 * lane);
        acc0[0] = fmaf(p, v0.x, acc0[0]);
        acc0[1] = fmaf(p, v0.y, acc0[1]);
        acc0[2] = fmaf(p, v0.z, acc0[2]);
        acc0[3] = fmaf(p, v0.w, acc0[3]);
        acc1[0] = fmaf(p, v1.x, acc1[0]);
        acc1[1] = fmaf(p, v1.y, acc1[1]);
        acc1[2] = fmaf(p, v1.z, acc1[2]);
        acc1[3] = fmaf(p, v1.w, acc1[3]);
    }
}

template <bool IsSeal>
__device__ __forceinline__ void gqa_store_out(float (&o0)[4], float (&o1)[4], float inv_l,
                                              const uint16_t* __restrict__ gate_ptr,
                                              uint16_t* __restrict__ out_ptr, int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        o0[e] *= inv_l;
        o1[e] *= inv_l;
    }
    if constexpr (IsSeal) {
        unrotate_seal(o0, lane);
        unrotate_seal(o1, lane);
    }
    if (gate_ptr != nullptr) {
        float g0[4], g1[4];
        load_bf16x4(gate_ptr + 4 * lane, g0);
        load_bf16x4(gate_ptr + 128 + 4 * lane, g1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o0[e] *= sigmoid_fast(g0[e]);
            o1[e] *= sigmoid_fast(g1[e]);
        }
    }
    store_bf16x4(out_ptr + 4 * lane, o0);
    store_bf16x4(out_ptr + 128 + 4 * lane, o1);
}

template <class Fn>
inline void dispatch_gqa_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::bf16:   fn(GqaFmtTag<GqaKvKind::bf16>{}); return;
        case kv::Format::fp8:    fn(GqaFmtTag<GqaKvKind::fp8>{}); return;
        case kv::Format::seal4:  fn(GqaFmtTag<GqaKvKind::seal, 4, 4>{}); return;
        case kv::Format::seal42: fn(GqaFmtTag<GqaKvKind::seal, 4, 2>{}); return;
        case kv::Format::seal3:  fn(GqaFmtTag<GqaKvKind::seal, 3, 3>{}); return;
        case kv::Format::seal2:  fn(GqaFmtTag<GqaKvKind::seal, 2, 2>{}); return;
        default: SEPPIA_CHECK(false, "gqa: unsupported KV format");
    }
}

inline void validate_gqa_shape(const GqaShape& shape, const char* tag) {
    SEPPIA_CHECK(shape.head_dim == k_gqa_head_dim, tag);
    SEPPIA_CHECK(shape.kv_heads > 0 && shape.q_heads > 0 && (shape.q_heads % shape.kv_heads) == 0,
                 tag);
}

}  // namespace seppia::kernels::attn::detail
