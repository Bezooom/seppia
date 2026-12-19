#pragma once

#include "kernels/attn/gqa_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_pf_nw = 4;
inline constexpr int k_pf_nt = k_pf_nw * 32;
inline constexpr int k_pf_br = k_pf_nw * 16;
inline constexpr int k_pf_bc = 32;
inline constexpr int k_pf_dch = k_gqa_d / 8;

template <bool IsSeal>
struct GqaDenseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_pf_br * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_bc * k_gqa_d * 2;
    static constexpr int k_lut_off = k_kv_off + k_kv_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

static_assert(GqaDenseSmem<false>::k_bytes == 49152);
static_assert(GqaDenseSmem<false>::k_q_bytes == k_pf_nw * 8 * k_gqa_d * 4);

template <bool IsSeal>
struct GqaSparseGroupedSmem {
    static constexpr int k_tile_bytes = 16 * k_gqa_d * 2;
    static constexpr int k_buf_count = IsSeal ? 2 : 3;
    static constexpr int k_buf_off = 0;
    static constexpr int k_buf_bytes = k_buf_count * k_tile_bytes;
    static constexpr int k_ulist_off = k_buf_off + k_buf_bytes;
    static constexpr int k_ulist_bytes = 2048 * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 16 * 4;
    static constexpr int k_lut_off = k_bkt_off + k_bkt_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

// Keeps 3 CTAs/SM resident within the 100 KB SMEM budget on sm_86/sm_89/sm_120.
static_assert(GqaSparseGroupedSmem<false>::k_bytes <= 33792);
static_assert(GqaSparseGroupedSmem<true>::k_bytes <= 28672);
static_assert(GqaSparseGroupedSmem<true>::k_buf_bytes == 4096 * sizeof(uint32_t));
static_assert(GqaSparseGroupedSmem<false>::k_tile_bytes == k_pf_nw * 2 * k_gqa_d * sizeof(float));

inline constexpr int k_pf_u8_nw = 8;
inline constexpr int k_pf_u8_nt = k_pf_u8_nw * 32;
inline constexpr int k_pf_u8_kv_tile = 64;
inline constexpr int k_pf_u8_max_bm_blocks = 65536;
inline constexpr int k_pf_u8_max_unique = 4096;

template <bool IsSeal>
struct GqaSparseGroupedU8Smem {
    static constexpr int k_tile_bytes = k_pf_u8_kv_tile * k_gqa_d * 2;
    static constexpr int k_buf_off = 0;
    static constexpr int k_buf_bytes = 2 * k_tile_bytes;
    static constexpr int k_ulist_off = k_buf_off + k_buf_bytes;
    static constexpr int k_ulist_bytes = k_pf_u8_max_unique * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_lut_off = k_bkt_off + k_bkt_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

static_assert(GqaSparseGroupedU8Smem<false>::k_bytes <= 86016);
static_assert(GqaSparseGroupedU8Smem<true>::k_bytes <= 90112);
static_assert(GqaSparseGroupedU8Smem<false>::k_buf_bytes >= k_pf_u8_max_bm_blocks);
static_assert(GqaSparseGroupedU8Smem<false>::k_tile_bytes >= k_pf_u8_nw * 8 * k_gqa_d * 2);
static_assert(GqaSparseGroupedU8Smem<false>::k_tile_bytes >= k_pf_u8_nw * 2 * k_gqa_d * sizeof(float));

template <bool IsSeal>
struct GqaSparseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = 8 * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_nw * 16 * k_gqa_d * 2;
    static constexpr int k_tok_off = k_kv_off + k_kv_bytes;
    static constexpr int k_tok_bytes = k_pf_nw * 16 * 4;
    static constexpr int k_lut_off = k_tok_off + k_tok_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

static_assert(GqaSparseSmem<true>::k_bytes <= 49152);
static_assert(GqaSparseSmem<false>::k_kv_bytes == k_pf_nw * 8 * k_gqa_d * 4);

__device__ __forceinline__ void store_swizzled_f32x8_as_bf16(uint16_t* dst, int row,
                                                             const float (&v0)[4],
                                                             const float (&v1)[4], int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
        make_uint2(pack_bf16x2(v0[0], v0[1]), pack_bf16x2(v0[2], v0[3]));
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
        make_uint2(pack_bf16x2(v1[0], v1[1]), pack_bf16x2(v1[2], v1[3]));
}

__device__ __forceinline__ void stage_seal_q_row(uint16_t* dst, int row,
                                                 const uint16_t* __restrict__ src, int lane) {
    float q0[4];
    float q1[4];
    load_bf16x4(src + 4 * lane, q0);
    load_bf16x4(src + 128 + 4 * lane, q1);
    rotate_seal(q0, lane);
    rotate_seal(q1, lane);
    store_swizzled_f32x8_as_bf16(dst, row, q0, q1, lane);
}

__device__ __forceinline__ uint32_t gqa_i8_lo_bf16x2_scaled(uint32_t w, float scale_f) {
    const float a = static_cast<float>(static_cast<int8_t>(w & 0xFFu)) * scale_f;
    const float b = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)) * scale_f;
    return pack_bf16x2(a, b);
}

__device__ __forceinline__ uint32_t gqa_i8_hi_bf16x2_scaled(uint32_t w, float scale_f) {
    const float a = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)) * scale_f;
    const float b = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)) * scale_f;
    return pack_bf16x2(a, b);
}

__device__ __forceinline__ void store_swizzled_i8x16_as_bf16(uint16_t* dst, int row, int c,
                                                             const uint4& raw,
                                                             uint16_t scale_bits) {
    const float sc = __half2float(__ushort_as_half(scale_bits));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c)) =
        make_uint4(gqa_i8_lo_bf16x2_scaled(raw.x, sc), gqa_i8_hi_bf16x2_scaled(raw.x, sc),
                   gqa_i8_lo_bf16x2_scaled(raw.y, sc), gqa_i8_hi_bf16x2_scaled(raw.y, sc));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c + 1)) =
        make_uint4(gqa_i8_lo_bf16x2_scaled(raw.z, sc), gqa_i8_hi_bf16x2_scaled(raw.z, sc),
                   gqa_i8_lo_bf16x2_scaled(raw.w, sc), gqa_i8_hi_bf16x2_scaled(raw.w, sc));
}

__device__ __forceinline__ uint32_t gqa_fp8x2_to_bf16x2_scaled(uint32_t pair,
                                                               uint32_t sc_bf16x2) {
    const uint32_t b = fp8x::e4m3x2_to_bf16x2(pair);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(b), "r"(sc_bf16x2), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ void store_swizzled_fp8x16_as_bf16(uint16_t* dst, int row, int c,
                                                              const uint4& raw, float scale_f) {
    const uint32_t sc_bf = pack_bf16x2(scale_f, scale_f);
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c)) =
        make_uint4(gqa_fp8x2_to_bf16x2_scaled(raw.x & 0xFFFFu, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.x >> 16, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.y & 0xFFFFu, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.y >> 16, sc_bf));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c + 1)) =
        make_uint4(gqa_fp8x2_to_bf16x2_scaled(raw.z & 0xFFFFu, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.z >> 16, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.w & 0xFFFFu, sc_bf),
                   gqa_fp8x2_to_bf16x2_scaled(raw.w >> 16, sc_bf));
}

template <class Tag, bool IsV>
__device__ __forceinline__ void load_seal_single_to_smem(
    uint16_t* dst, int row, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tok,
    int boundary, const uint16_t* s_lut, int lane, int& cached_bi, float (&mu0)[4],
    float (&mu1)[4], const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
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
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 128 + 4 * lane));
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
    store_swizzled_f32x8_as_bf16(dst, row, x0, x1, lane);
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_dense_kv_tile(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int j0,
    int kv_end, int boundary, const uint16_t* s_lut, int tid, int warp, int lane,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * k_pf_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 5;
            const int c = id & 31;
            const int j = j0 + row;
            const int bytes = (j < kv_end) ? 16 : 0;
            const int j_clamped =
                gqa_map_tok(block_table, max_pages, j < kv_end ? j : (kv_end - 1));
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(j_clamped) * kv_heads + g) * k_gqa_d + c * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, c), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const auto* const a_ptr = static_cast<const float2*>(aux_cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * (k_gqa_d / 16)) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 4;
            const int c = id & 15;
            const int j = j0 + row;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            float sc = 0.0f;
            if (j < kv_end) {
                const int pj = gqa_map_tok(block_table, max_pages, j);
                const std::size_t tok_h = static_cast<std::size_t>(pj) * kv_heads + g;
                raw = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                const float2 s2 = __ldg(a_ptr + tok_h);
                sc = IsV ? s2.y : s2.x;
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw, sc);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * (k_gqa_d / 16)) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 4;
            const int c = id & 15;
            const int j = j0 + row;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc = 0u;
            if (j < kv_end) {
                const int pj = gqa_map_tok(block_table, max_pages, j);
                const std::size_t tok_h = static_cast<std::size_t>(pj) * kv_heads + g;
                raw = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                sc = __ldg(a_ptr + tok_h * (2 * k_gqa_i8_groups) + (IsV ? k_gqa_i8_groups : 0) +
                           (c >> 1));
            }
            store_swizzled_i8x16_as_bf16(dst, row, c, raw, sc);
        }
    } else {
        (void)tid;
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int step = 0; step < k_pf_bc / k_pf_nw; ++step) {
            const int row = step * k_pf_nw + warp;
            const int tok = j0 + row;
            if (tok < kv_end) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, s_lut, lane, cached_bi, mu0,
                                                   mu1, block_table, max_pages);
            } else {
                gqa_tc_store_zero_row(dst, row, lane);
            }
        }
    }
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_sparse_kv_warp(
    uint16_t* dst, const int* __restrict__ s_tok_w, const void* __restrict__ cache,
    const void* __restrict__ aux_cache, const void* __restrict__ sink,
    const void* __restrict__ win, int kv_heads, int g, int boundary, const uint16_t* s_lut,
    int lane, const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = gqa_map_tok(block_table, max_pages, tok >= 0 ? tok : 0);
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const auto* const a_ptr = static_cast<const float2*>(aux_cache);
        const int c = lane & 15;
        const int r_half = lane >> 4;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int row = step * 2 + r_half;
            const int tok = s_tok_w[row];
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            float sc = 0.0f;
            if (tok >= 0) {
                const int ptok = gqa_map_tok(block_table, max_pages, tok);
                const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                raw = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                const float2 s2 = __ldg(a_ptr + tok_h);
                sc = IsV ? s2.y : s2.x;
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw, sc);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const auto* const a_ptr = static_cast<const uint16_t*>(aux_cache);
        const int c = lane & 15;
        const int r_half = lane >> 4;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int row = step * 2 + r_half;
            const int tok = s_tok_w[row];
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc = 0u;
            if (tok >= 0) {
                const int ptok = gqa_map_tok(block_table, max_pages, tok);
                const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                raw = __ldg(reinterpret_cast<const uint4*>(ptr + tok_h * k_gqa_d + c * 16));
                sc = __ldg(a_ptr + tok_h * (2 * k_gqa_i8_groups) + (IsV ? k_gqa_i8_groups : 0) +
                           (c >> 1));
            }
            store_swizzled_i8x16_as_bf16(dst, row, c, raw, sc);
        }
    } else {
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            if (tok >= 0) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, s_lut, lane, cached_bi, mu0,
                                                   mu1, block_table, max_pages);
            } else {
                gqa_tc_store_zero_row(dst, row, lane);
            }
        }
    }
}

template <class Tag, bool IsV, bool Wait>
__device__ __forceinline__ bool stage_sparse_kv_warp_cached(
    uint16_t* dst, const int* __restrict__ s_tok_w, const uint16_t* __restrict__ unpacked,
    const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int boundary,
    const uint16_t* s_lut, int lane, const int32_t* __restrict__ block_table = nullptr,
    int max_pages = 0) {
    const int tok_lane = lane < 16 ? s_tok_w[lane] : -1;
    if (__all_sync(0xFFFFFFFFu, tok_lane >= -1)) {
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = tok >= 0 ? tok : 0;
            const uint16_t* const src = unpacked + static_cast<std::size_t>(t_safe) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
        if constexpr (Wait) cp_async_wait<0>();
        return true;
    }
    int cached_bi = -1;
    float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int row = 0; row < 16; ++row) {
        const int tok = s_tok_w[row];
        if (tok >= 0) {
            const uint16_t* const src = unpacked + static_cast<std::size_t>(tok) * k_gqa_d + lane * 8;
            *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, lane)) =
                __ldg(reinterpret_cast<const uint4*>(src));
        } else if (tok <= -2) {
            load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads, g,
                                               -(tok + 2), boundary, s_lut, lane, cached_bi, mu0,
                                               mu1, block_table, max_pages);
        } else {
            gqa_tc_store_zero_row(dst, row, lane);
        }
    }
    return false;
}

__device__ __forceinline__ void gqa_sparse_softmax_tile(
    float (&s)[4], bool v0, bool v1, float scale_log2e, float& m0, float& m1, float& l0, float& l1,
    float (&o)[k_gqa_d / 16][4], uint32_t& pb0, uint32_t& pb1) {
    s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
    s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
    s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
    s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

    float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
    float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 4));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 8));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 16));

    const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
    const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
    const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
    const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
    m0 = rm0;
    m1 = rm1;
    l0 *= a0;
    l1 *= a1;
    if (__any_sync(0xFFFFFFFFu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            o[dt][0] *= a0;
            o[dt][2] *= a0;
            o[dt][1] *= a1;
            o[dt][3] *= a1;
        }
    }

    const float p0_v = ex2_approx_ftz(s[0] - mref0);
    const float p1_v = ex2_approx_ftz(s[1] - mref1);
    const float p2_v = ex2_approx_ftz(s[2] - mref0);
    const float p3_v = ex2_approx_ftz(s[3] - mref1);
    l0 += p0_v + p2_v;
    l1 += p1_v + p3_v;
    pb0 = movmatrix_x1(pack_bf16x2(p0_v, p1_v));
    pb1 = movmatrix_x1(pack_bf16x2(p2_v, p3_v));
}

__device__ __forceinline__ int resolve_grouped_tok(
    int tile, int row, int n_u_tiles, int n_unique, int blocks_per_tile, int cr_shift, int cr_mask,
    int min_tail, int max_kv_end, int p0, int qi_base, int n_q, int kvl,
    const uint32_t* __restrict__ u_list, const int32_t* __restrict__ blk_to_slot,
    uint32_t& qmask_out) {
    if (tile < n_u_tiles) {
        const int u_idx = tile * blocks_per_tile + (row >> cr_shift);
        if (u_idx < n_unique) {
            const uint32_t entry = u_list[u_idx];
            qmask_out = entry & 0xFu;
            return (static_cast<int>(entry >> 4) << cr_shift) | (row & cr_mask);
        }
        qmask_out = 0u;
        return -1;
    }
    const int tok = min_tail + (tile - n_u_tiles) * 16 + row;
    uint32_t qm = 0u;
    if (tok < max_kv_end) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < n_q) {
                const int kv_w = min(p0 + qi_base + w + 1, kvl);
                const int ts_w = kv_w & ~cr_mask;
                if (tok >= ts_w && tok < kv_w) qm |= (1u << w);
            }
        }
    }
    qmask_out = qm;
    if (qm == 0u) return -1;
    if (blk_to_slot != nullptr) {
        const int b = tok >> cr_shift;
        const int slot = blk_to_slot[b];
        return slot >= 0 ? ((slot << cr_shift) | (tok & cr_mask)) : -1;
    }
    return tok;
}

// 16B-chunk XOR swizzle spreads 8 consecutive 256B rows across all 32 banks for ldmatrix_x4.
__device__ __forceinline__ int swz_u8_256(int row, int chunk) {
    return row * 256 + ((chunk ^ (row & 7)) << 4);
}

// 4-row-group XOR swizzle reduces bank conflicts when reading 4x4 byte tiles from s_v_raw.
__device__ __forceinline__ int swz_u8_vraw(int row, int chunk) {
    return row * 256 + ((chunk ^ ((row >> 2) & 15)) << 4);
}

// 4-chunk XOR swizzle on (row >> 1) & 3 spreads 8 consecutive 64B rows across all 32 banks.
__device__ __forceinline__ int swz_u8_64(int row, int chunk) {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

template <int MaxBmBlocks, int MaxUnique>
__device__ __forceinline__ int build_sparse_u8_union_list(
    uint32_t* bitmap, uint32_t* u_list, uint32_t* s_bkt,
    const int32_t* __restrict__ selected_blocks, const int32_t* __restrict__ remapped_blocks,
    int qi_offset, int qi_base, int n_q, int kv_len, int top_blocks, int cr_shift, int cr_mask,
    int tid, int warp, int lane) {
    const int max_bm_blks = min(MaxBmBlocks, ((kv_len + cr_mask) >> cr_shift) + 1);
    const int n_words = (max_bm_blks + 3) >> 2;
    for (int i = tid; i < n_words; i += k_pf_u8_nt) bitmap[i] = 0u;
    if (tid == 0) s_bkt[16] = 0u;
    __syncthreads();

    if (warp < n_q) {
        const int qi = qi_base + warp;
        const int32_t* const row =
            (remapped_blocks != nullptr)
                ? (remapped_blocks + static_cast<std::size_t>(qi - qi_offset) * top_blocks)
                : (selected_blocks + static_cast<std::size_t>(qi) * top_blocks);
        const uint32_t bit = 1u << warp;
        for (int b_ord = lane; b_ord < top_blocks; b_ord += 32) {
            const int blk = row[b_ord];
            if (blk >= 0 && blk < max_bm_blks) {
                atomicOr(&bitmap[blk >> 2], bit << ((blk & 3) << 3));
            }
        }
    }
    __syncthreads();

    for (int base = 0; base < n_words; base += k_pf_u8_nt) {
        const int wi = base + tid;
        const uint32_t w = (wi < n_words) ? bitmap[wi] : 0u;
        if (!__syncthreads_or(w != 0u)) continue;
        const uint32_t m0 = w & 0xFFu;
        const uint32_t m1 = (w >> 8) & 0xFFu;
        const uint32_t m2 = (w >> 16) & 0xFFu;
        const uint32_t m3 = (w >> 24) & 0xFFu;
        const uint32_t cnt = (m0 != 0u) + (m1 != 0u) + (m2 != 0u) + (m3 != 0u);
        uint32_t scan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += prev;
        }
        if (lane == 31) s_bkt[warp] = scan;
        __syncthreads();
        if (warp == 0) {
            const uint32_t wc = (lane < k_pf_u8_nw) ? s_bkt[lane] : 0u;
            uint32_t wscan = wc;
#pragma unroll
            for (int off = 1; off < k_pf_u8_nw; off <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
                if (lane >= off && lane < k_pf_u8_nw) wscan += prev;
            }
            if (lane < k_pf_u8_nw) s_bkt[8 + lane] = wscan - wc;
            if (lane == k_pf_u8_nw - 1) {
                s_bkt[17] = s_bkt[16];
                s_bkt[16] += wscan;
            }
        }
        __syncthreads();
        if (w != 0u) {
            uint32_t pos = s_bkt[17] + s_bkt[8 + warp] + (scan - cnt);
            const uint32_t blk0 = static_cast<uint32_t>(wi) << 2;
            if (m0 != 0u && pos < MaxUnique) u_list[pos++] = (blk0 << 8) | m0;
            if (m1 != 0u && pos < MaxUnique) u_list[pos++] = ((blk0 + 1u) << 8) | m1;
            if (m2 != 0u && pos < MaxUnique) u_list[pos++] = ((blk0 + 2u) << 8) | m2;
            if (m3 != 0u && pos < MaxUnique) u_list[pos++] = ((blk0 + 3u) << 8) | m3;
        }
        __syncthreads();
    }
    const int n_unique = static_cast<int>(min(s_bkt[16], static_cast<uint32_t>(MaxUnique)));
    const int b_per_sub = 16 >> cr_shift;
    if (n_unique < 2 * b_per_sub) return n_unique;

    // Group by half-CTA mask (both first -> locks softmax max early; lo4/hi4 interleaved by sub).
    if (tid < 3) s_bkt[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n_unique; i += k_pf_u8_nt) {
        const uint32_t m = u_list[i] & 0xFFu;
        const int cls = ((m & 0xF0u) == 0u) ? 1 : (((m & 0x0Fu) == 0u) ? 2 : 0);
        atomicAdd(&s_bkt[cls], 1u);
    }
    __syncthreads();
    const int n_both = static_cast<int>(s_bkt[0]);
    const int n_lo = static_cast<int>(s_bkt[1]);
    const int n_hi = static_cast<int>(s_bkt[2]);
    if (n_lo + n_hi < 2 * b_per_sub) return n_unique;

    if (tid == 0) {
        s_bkt[3] = 0u;
        s_bkt[4] = static_cast<uint32_t>(n_both);
        s_bkt[5] = static_cast<uint32_t>(n_both + n_lo);
    }
    __syncthreads();
    uint32_t* const tmp = bitmap;
    for (int i = tid; i < n_unique; i += k_pf_u8_nt) {
        const uint32_t e = u_list[i];
        const uint32_t m = e & 0xFFu;
        const int cls = ((m & 0xF0u) == 0u) ? 1 : (((m & 0x0Fu) == 0u) ? 2 : 0);
        const uint32_t dst = atomicAdd(&s_bkt[3 + cls], 1u);
        tmp[dst] = e;
    }
    __syncthreads();

    const int sub_mask = b_per_sub - 1;
    const int pad = (b_per_sub - (n_both & sub_mask)) & sub_mask;
    const int pad_lo = (n_lo >= n_hi) ? min(pad, n_lo) : 0;
    const int pad_hi = (n_lo >= n_hi) ? min(pad - pad_lo, n_hi) : min(pad, n_hi);
    const int rem_lo = n_lo - pad_lo;
    const int rem_hi = n_hi - pad_hi;
    const int pairs = min(rem_lo / b_per_sub, rem_hi / b_per_sub);
    const int pair_blks = pairs * b_per_sub;
    const int base_both = 0;
    const int base_pad_lo = n_both;
    const int base_pad_hi = base_pad_lo + pad_lo;
    const int base_inter = base_pad_hi + pad_hi;
    const int base_tail_lo = base_inter + 2 * pair_blks;
    const int base_tail_hi = base_tail_lo + (rem_lo - pair_blks);
    for (int i = tid; i < n_unique; i += k_pf_u8_nt) {
        uint32_t e;
        if (i < n_both) {
            e = tmp[base_both + i];
        } else if (i < base_pad_hi) {
            e = tmp[n_both + (i - base_pad_lo)];
        } else if (i < base_inter) {
            e = tmp[n_both + n_lo + (i - base_pad_hi)];
        } else if (i < base_tail_lo) {
            const int d = i - base_inter;
            const int sub_i = d >> (4 - cr_shift);
            const int in_sub = d & sub_mask;
            const int k = sub_i >> 1;
            if ((sub_i & 1) == 0) {
                e = tmp[n_both + pad_lo + k * b_per_sub + in_sub];
            } else {
                e = tmp[n_both + n_lo + pad_hi + k * b_per_sub + in_sub];
            }
        } else if (i < base_tail_hi) {
            e = tmp[n_both + pad_lo + pair_blks + (i - base_tail_lo)];
        } else {
            e = tmp[n_both + n_lo + pad_hi + pair_blks + (i - base_tail_hi)];
        }
        u_list[i] = e;
    }
    __syncthreads();
    return n_unique;
}

template <int KvTile = k_pf_u8_kv_tile>
__device__ __forceinline__ int resolve_grouped_tok_u8(
    int tile, int row, int n_u_tiles, int n_unique, int blocks_per_tile, int cr_shift, int cr_mask,
    int min_tail, int max_kv_end, int p0, int qi_base, int n_q, int kvl,
    const uint32_t* __restrict__ u_list, const int32_t* __restrict__ blk_to_slot,
    uint32_t& qmask_out) {
    if (tile < n_u_tiles) {
        const int u_idx = tile * blocks_per_tile + (row >> cr_shift);
        if (u_idx < n_unique) {
            const uint32_t entry = u_list[u_idx];
            qmask_out = entry & 0xFFu;
            return (static_cast<int>(entry >> 8) << cr_shift) | (row & cr_mask);
        }
        qmask_out = 0u;
        return -1;
    }
    const int tok = min_tail + (tile - n_u_tiles) * KvTile + row;
    uint32_t qm = 0u;
    if (tok < max_kv_end) {
#pragma unroll
        for (int w = 0; w < k_pf_u8_nw; ++w) {
            if (w < n_q) {
                const int kv_w = min(p0 + qi_base + w + 1, kvl);
                const int ts_w = kv_w & ~cr_mask;
                if (tok >= ts_w && tok < kv_w) qm |= (1u << w);
            }
        }
    }
    qmask_out = qm;
    if (qm == 0u) return -1;
    if (blk_to_slot != nullptr) {
        const int b = tok >> cr_shift;
        const int slot = blk_to_slot[b];
        return slot >= 0 ? ((slot << cr_shift) | (tok & cr_mask)) : -1;
    }
    return tok;
}

template <class Tag, bool IsV, class ResolveFn>
__device__ __forceinline__ void stage_grouped_seal_tile(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tile,
    int boundary, const uint16_t* s_lut, int warp, int lane, ResolveFn&& resolve_row,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    int cached_bi = -1;
    float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int row_base = warp * 4;
    for (int r = 0; r < 4; ++r) {
        uint32_t qm_dummy = 0u;
        const int tok = resolve_row(tile, row_base + r, qm_dummy);
        if (tok >= 0) {
            load_seal_single_to_smem<Tag, IsV>(dst, row_base + r, cache, aux_cache, sink, win,
                                               kv_heads, g, tok, boundary, s_lut, lane, cached_bi,
                                               mu0, mu1, block_table, max_pages);
        } else {
            gqa_tc_store_zero_row(dst, row_base + r, lane);
        }
    }
}

inline constexpr bool can_group_sparse(const GqaPrefill& args) noexcept {
    return args.compress_ratio >= 1 && args.compress_ratio <= 16 &&
           (16 % args.compress_ratio) == 0 && args.top_blocks <= k_qsa_grouped_max_top_blocks;
}

inline constexpr bool can_group_sparse_u8(const GqaPrefill& args, int kv_len) noexcept {
    return can_group_sparse(args) && args.pos_dev == nullptr &&
           (kv_len / args.compress_ratio) < k_pf_u8_max_bm_blocks;
}

void launch_gqa_prefill_sparse(const GqaPrefill& args, bool rotate_q_out, int dense_tokens,
                               int sparse_tokens, int kv_len, int gate_hs, int gate_rs,
                               float scale_log2e, cudaStream_t stream);
#ifdef SEPPIA_HAS_SM120A
void launch_gqa_prefill_sparse_grouped_u8_fp8tc_120a(const GqaPrefill& args, int dense_tokens,
                                                     int sparse_tokens, int kv_len, int gate_hs,
                                                     int gate_rs, float scale_log2e,
                                                     cudaStream_t stream);
#endif
void launch_gqa_prefill_sparse_grouped_bf16_rot(const GqaPrefill& args, const uint16_t* k_bf16,
                                                const uint16_t* v_bf16, int out_kv_heads,
                                                int kv_len, int gate_hs, int gate_rs,
                                                float scale_log2e, const int32_t* d_remap,
                                                const int32_t* d_b2s, int g_offset,
                                                cudaStream_t stream);
void launch_gqa_prefill_sparse_seal_cached(const GqaPrefill& args, int qi_offset, int qb_n,
                                           int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                           const uint16_t* d_k_bf16, const uint16_t* d_v_bf16,
                                           const int32_t* d_remap, int g_offset,
                                           cudaStream_t stream);
void launch_gqa_prefill_bf16_rot(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream);
bool try_gqa_prefill_seal_unpack(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream);

}  // namespace seppia::kernels::attn::detail
