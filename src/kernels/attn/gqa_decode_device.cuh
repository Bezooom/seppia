#pragma once

#include "kernels/attn/gqa_common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_part_stride = k_gqa_d + 4;
static_assert(k_part_stride >= k_gqa_d + 2 && (k_gqa_d % 4) == 0);

inline constexpr int k_tc_nw = 4;
inline constexpr int k_tc_nt = k_tc_nw * 32;
inline constexpr int k_tc_tile = 16;

inline constexpr int k_dm_nw = 8;
inline constexpr int k_dm_nt = k_dm_nw * 32;
inline constexpr int k_dm_tile = 16;
inline constexpr int k_direct_short_cutoff = 256;

__device__ __forceinline__ float2* gqa_partial_ml_ptr(float* partials, int m, int q_heads,
                                                      int splits) {
    return reinterpret_cast<float2*>(partials +
                                     static_cast<std::size_t>(m) * q_heads * splits * k_gqa_d);
}

__device__ __forceinline__ const float2* gqa_partial_ml_ptr(const float* partials, int m,
                                                            int q_heads, int splits) {
    return reinterpret_cast<const float2*>(
        partials + static_cast<std::size_t>(m) * q_heads * splits * k_gqa_d);
}

__device__ __forceinline__ bool tree_tok_visible(int tok, int64_t p0, int mi,
                                                 const uint8_t* __restrict__ tree_attn_mask) {
    if (tok < static_cast<int>(p0)) return true;
    const int j = tok - static_cast<int>(p0);
    if (tree_attn_mask == nullptr) return j <= mi;
    return (j >= 0 && j < k_max_tree_nodes) && (((tree_attn_mask[mi] >> j) & 1u) != 0u);
}

template <class Tag>
__device__ __forceinline__ void load_gqa_kv_reg_short(const void* __restrict__ k_cache,
                                                      const void* __restrict__ v_cache,
                                                      const void* __restrict__ k_sink,
                                                      const void* __restrict__ v_sink,
                                                      const void* __restrict__ k_win,
                                                      const void* __restrict__ v_win, int kv_heads,
                                                      int g, int tok, int lane, float (&k0)[4],
                                                      float (&k1)[4], float (&v0)[4],
                                                      float (&v1)[4],
                                                      const int32_t* __restrict__ block_table = nullptr,
                                                      int max_pages = 0) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const int ptok = gqa_map_tok(block_table, max_pages, tok);
        const std::size_t base = (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint16_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint16_t*>(v_cache) + base;
        load_bf16x4(kc + 4 * lane, k0);
        load_bf16x4(kc + 128 + 4 * lane, k1);
        load_bf16x4(vc + 4 * lane, v0);
        load_bf16x4(vc + 128 + 4 * lane, v1);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const int ptok = gqa_map_tok(block_table, max_pages, tok);
        const std::size_t base = (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base = (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base = (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(kw + 128 + 4 * lane, k1);
            load_bf16x4(vw + 4 * lane, v0);
            load_bf16x4(vw + 128 + 4 * lane, v1);
        }
    }
}

__device__ __forceinline__ void online_softmax_step(const float (&q0)[4], const float (&q1)[4],
                                                    const float (&k0)[4], const float (&k1)[4],
                                                    const float (&v0)[4], const float (&v1)[4],
                                                    float scale_log2e, float& m, float& l,
                                                    float (&a0)[4], float (&a1)[4]) {
    float d = fmaf(q0[0], k0[0], fmaf(q0[1], k0[1], fmaf(q0[2], k0[2], q0[3] * k0[3])));
    d = fmaf(q1[0], k1[0], fmaf(q1[1], k1[1], fmaf(q1[2], k1[2], fmaf(q1[3], k1[3], d))));
    const float s = warp_reduce_sum(d) * scale_log2e;
    const float m_new = fmaxf(m, s);
    const float alpha = (m == k_neg_init) ? 0.0f : ex2_approx_ftz(m - m_new);
    const float p = ex2_approx_ftz(s - m_new);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        a0[e] = fmaf(alpha, a0[e], p * v0[e]);
        a1[e] = fmaf(alpha, a1[e], p * v1[e]);
    }
    l = fmaf(alpha, l, p);
    m = m_new;
}

template <int Nw, bool IsSeal>
__device__ __forceinline__ void merge_warps_and_store(const float* __restrict__ s_o,
                                                      const float* __restrict__ s_m,
                                                      const float* __restrict__ s_l,
                                                      const uint16_t* __restrict__ gate,
                                                      int gate_head_stride, int gate_row_stride,
                                                      int mi, int hq, int q_heads,
                                                      uint16_t* __restrict__ out, int lane) {
    float m_all = k_neg_init;
#pragma unroll
    for (int w = 0; w < Nw; ++w) {
        if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    }
    float l_all = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < Nw; ++w) {
        const float lw = s_l[w];
        if (lw <= 0.0f) continue;
        const float aw = ex2_approx_ftz(s_m[w] - m_all);
        l_all += lw * aw;
        const float* const pw = s_o + w * k_gqa_d;
        const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
        const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
        o0[0] = fmaf(aw, f0.x, o0[0]);
        o0[1] = fmaf(aw, f0.y, o0[1]);
        o0[2] = fmaf(aw, f0.z, o0[2]);
        o0[3] = fmaf(aw, f0.w, o0[3]);
        o1[0] = fmaf(aw, f1.x, o1[0]);
        o1[1] = fmaf(aw, f1.y, o1[1]);
        o1[2] = fmaf(aw, f1.z, o1[2]);
        o1[3] = fmaf(aw, f1.w, o1[3]);
    }
    const float inv_l = l_all > 0.0f ? __fdividef(1.0f, l_all) : 0.0f;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr = out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
    gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
}

template <bool IsSeal>
struct GqaTcCoopSmem {
    uint16_t s_q[8 * k_gqa_d];
    uint16_t s_k[k_tc_tile * k_gqa_d];
    uint16_t s_v[k_tc_tile * k_gqa_d];
    float s_s_part[k_tc_nw][k_tc_tile][9];
    uint16_t s_p[IsSeal ? 2 : 1][8][k_tc_tile];
    float s_alpha[8];
    float s_m[8];
    float s_l[8];
    float s_l_tile[IsSeal ? 8 : 1];
    float s_dot_k[IsSeal ? 2 : 1][8];
    int s_tok[k_tc_tile];
    uint16_t s_lut[IsSeal ? k_seal_lut_entries : 1];
};

static_assert(sizeof(GqaTcCoopSmem<false>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<true>) <= 32768);
static_assert(sizeof(GqaTcCoopSmem<false>::s_k) == k_tc_nw * 8 * 64 * sizeof(float));

template <bool IsSeal>
struct GqaTcDenseMSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_gqa_max_m * 8 * k_gqa_d * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = k_dm_tile * k_gqa_d * 2;
    static constexpr int k_v_off = IsSeal ? k_k_off : (k_k_off + k_k_bytes);
    static constexpr int k_v_bytes = IsSeal ? 0 : (k_dm_tile * k_gqa_d * 2);
    static constexpr int k_lut_off = k_k_off + k_k_bytes + k_v_bytes;
    static constexpr int k_bytes = k_lut_off + (IsSeal ? k_seal_lut_bytes : 0);
};

static_assert(GqaTcDenseMSmem<false>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<true>::k_bytes <= 49152);
static_assert(GqaTcDenseMSmem<false>::k_q_bytes >= k_dm_nw * 2 * k_gqa_d * 4);

template <bool IsSeal>
__device__ __forceinline__ void gqa_emit_out_or_partial(
    int splits, int sp, int mi, int hq, int q_heads, int m, const uint16_t* __restrict__ gate,
    int gate_head_stride, int gate_row_stride, float* __restrict__ partials,
    uint16_t* __restrict__ out, float (&o0)[4], float (&o1)[4], float m_val, float l_val,
    int lane) {
    if (splits == 1) {
        const float inv_l = l_val > 0.0f ? __fdividef(1.0f, l_val) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                               static_cast<std::size_t>(hq) * gate_head_stride)
                            : nullptr;
        uint16_t* const out_ptr = out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    } else {
        const std::size_t slot = static_cast<std::size_t>(mi * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * k_gqa_d;
        *reinterpret_cast<float4*>(p_row + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(o1[0], o1[1], o1[2], o1[3]);
        if (lane == 0) {
            gqa_partial_ml_ptr(partials, m, q_heads, splits)[slot] =
                make_float2((l_val > 0.0f) ? m_val : k_neg_init, l_val);
        }
    }
}

template <class Tag>
__device__ __forceinline__ void gqa_tc_stage_q_row(uint16_t* s_q, int r, int q_local, int gqa,
                                                   int g, int mi, int q_heads,
                                                   const uint16_t* __restrict__ q, int lane) {
    if (q_local < gqa) {
        const int hq = g * gqa + q_local;
        const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        if constexpr (Tag::k_is_seal) {
            gqa_tc_stage_seal_q_row(s_q, r, q + q_off, lane);
        } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
            gqa_tc_stage_bf16_q_row_as_f16(s_q, r, q + q_off, lane);
        } else {
            cp_async16(s_q + swizzle_chunk<k_gqa_tc_dch>(r, lane), q + q_off + lane * 8);
        }
    } else {
        gqa_tc_store_zero_row(s_q, r, lane);
    }
}

template <class Tag>
__device__ __forceinline__ void gqa_tc_qk_score(const uint16_t* s_k, const uint16_t* s_q,
                                                int lane, float (&s)[4]) {
    s[0] = s[1] = s[2] = s[3] = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < k_gqa_tc_dch / 2; ++kk) {
        uint32_t ka[4];
        ldmatrix_x4(ka, s_k + swizzle_chunk<k_gqa_tc_dch>(lane & 15, kk * 2 + (lane >> 4)));
        uint32_t qb[2];
        ldmatrix_x2(qb, s_q + swizzle_chunk<k_gqa_tc_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
        } else {
            mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
        }
    }
}

__device__ __forceinline__ void gqa_tc_softmax_step(float (&s)[4], bool v0, bool v1,
                                                    float scale_log2e, float& m0, float& m1,
                                                    float& l0, float& l1,
                                                    float (&o)[k_gqa_d / 16][4], uint32_t& pb0,
                                                    uint32_t& pb1) {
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
    pb0 = movmatrix_x1(pack_f16x2(p0_v, p1_v));
    pb1 = movmatrix_x1(pack_f16x2(p2_v, p3_v));
}

template <bool ConvertBf16>
__device__ __forceinline__ void gqa_tc_accum_v(const uint16_t* s_v, uint32_t pb0, uint32_t pb1,
                                               int lane, float (&o)[k_gqa_d / 16][4]) {
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        uint32_t va[4];
        ldmatrix_x4_trans(
            va, s_v + swizzle_chunk<k_gqa_tc_dch>((lane & 7) + ((lane >> 4) << 3),
                                                  dt * 2 + ((lane >> 3) & 1)));
        if constexpr (ConvertBf16) {
            va[0] = bf16x2_to_f16x2_clamped(va[0]);
            va[1] = bf16x2_to_f16x2_clamped(va[1]);
            va[2] = bf16x2_to_f16x2_clamped(va[2]);
            va[3] = bf16x2_to_f16x2_clamped(va[3]);
        }
        mma_m16n8k16_f16(o[dt], va, pb0, pb1);
    }
}

__device__ __forceinline__ void stage_tc_coop_seal2_quad_kv(
    uint16_t* s_dst, const char* __restrict__ blk0, const char* __restrict__ blk1,
    const char* __restrict__ aux0, const char* __restrict__ aux1, int kv_slot, int slot0,
    int row_base, uint32_t w0, uint32_t w1, const uint16_t* s_lut, int lane) {
    float mu0[4], mu1[4];
    decode_seal_half_aux(aux0, kv_slot, lane, mu0);
    decode_seal_half_aux(aux1, kv_slot, lane, mu1);
    const int wi0 = lane >> 2;
    const int wi1 = (wi0 + 1) & 7;
    const int rel0 = (lane & 3) * 8;
    const auto* const sc0_ptr = reinterpret_cast<const uint16_t*>(blk0 + 512) + slot0;
    const auto* const sc1_ptr = reinterpret_cast<const uint16_t*>(blk1 + 512) + slot0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int base_lane = r * 8;
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + wi0);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w0, base_lane + wi1);
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + wi0);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w1, base_lane + wi1);
        const float sc0 = bf16_bits_to_f32(__ldg(sc0_ptr + r));
        const float sc1 = bf16_bits_to_f32(__ldg(sc1_ptr + r));
        float x0[4], x1[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t w10_0 = extract_w10<2>(a0, a1, 0u, rel0 + 2 * e);
            const uint32_t w10_1 = extract_w10<2>(b0, b1, 0u, rel0 + 2 * e);
            x0[e] = fmaf(sc0, __half2float(__ushort_as_half(read_seal_lut(s_lut, w10_0))), mu0[e]);
            x1[e] = fmaf(sc1, __half2float(__ushort_as_half(read_seal_lut(s_lut, w10_1))), mu1[e]);
        }
        gqa_tc_store_f32x8_f16(s_dst, row_base + r, x0, x1, lane);
    }
}

template <class Tag>
__device__ __forceinline__ void stage_tc_coop_kv_cta(
    uint16_t* s_k, uint16_t* s_v, const int* __restrict__ s_tok, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
    const void* __restrict__ k_sink, const void* __restrict__ v_sink,
    const void* __restrict__ k_win, const void* __restrict__ v_win, int kv_heads, int g,
    int boundary, const uint16_t* s_lut, int tid, int warp, int lane,
    const int32_t* __restrict__ block_table = nullptr, int max_pages = 0) {
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const k_ptr = static_cast<const uint8_t*>(k_cache);
        const auto* const v_ptr = static_cast<const uint8_t*>(v_cache);
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * 16; idx += k_tc_nt) {
            const int row = idx >> 4;
            const int c = idx & 15;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                const int ptok = gqa_map_tok(block_table, max_pages, tok);
                const std::size_t off =
                    (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d + c * 16;
                rk = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                rv = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
            }
            gqa_tc_store_fp8x16_f16(s_k, row, c, rk);
            gqa_tc_store_fp8x16_f16(s_v, row, c, rv);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)boundary;
        (void)s_lut;
        (void)tid;
        const auto* const k_ptr = static_cast<const uint16_t*>(k_cache);
        const auto* const v_ptr = static_cast<const uint16_t*>(v_cache);
        const int row_base = warp * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                const int ptok = gqa_map_tok(block_table, max_pages, tok);
                const std::size_t off =
                    (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d + lane * 8;
                rk = __ldg(reinterpret_cast<const uint4*>(k_ptr + off));
                rv = __ldg(reinterpret_cast<const uint4*>(v_ptr + off));
            }
            *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_gqa_tc_dch>(row, lane)) = rk;
            gqa_tc_store_bf16x8_as_f16(s_v, row, lane, rv);
        }
    } else {
        (void)tid;
        const int row_base = warp * 4;
        if constexpr (Tag::k_bk == 2 && Tag::k_bv == 2) {
            const int t0 = s_tok[row_base + 0];
            const int t1 = s_tok[row_base + 1];
            const int t2 = s_tok[row_base + 2];
            const int t3 = s_tok[row_base + 3];
            if (t0 >= k_seal_sink && t0 < boundary && t1 == t0 + 1 && t2 == t0 + 2 &&
                t3 == t0 + 3 && (t0 & 15) <= 12) {
                constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(2 * 256 + 32);
                const int phys_bi = gqa_map_block(block_table, max_pages, t0 >> 4);
                const int slot0 = t0 & 15;
                const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves;
                const std::size_t hb1 = hb0 + 1;
                const char* const k0 = static_cast<const char*>(k_cache) + hb0 * k_blk_bytes;
                const char* const k1 = static_cast<const char*>(k_cache) + hb1 * k_blk_bytes;
                const char* const v0 = static_cast<const char*>(v_cache) + hb0 * k_blk_bytes;
                const char* const v1 = static_cast<const char*>(v_cache) + hb1 * k_blk_bytes;
                const char* const a0 = static_cast<const char*>(aux_cache) + hb0 * k_seal_aux_bytes;
                const char* const a1 = static_cast<const char*>(aux_cache) + hb1 * k_seal_aux_bytes;
                const uint32_t wk0 =
                    __ldg(reinterpret_cast<const uint32_t*>(k0 + slot0 * 32) + lane);
                const uint32_t wk1 =
                    __ldg(reinterpret_cast<const uint32_t*>(k1 + slot0 * 32) + lane);
                stage_tc_coop_seal2_quad_kv(s_k, k0, k1, a0, a1, 0, slot0, row_base, wk0, wk1,
                                            s_lut, lane);
                const uint32_t wv0 =
                    __ldg(reinterpret_cast<const uint32_t*>(v0 + slot0 * 32) + lane);
                const uint32_t wv1 =
                    __ldg(reinterpret_cast<const uint32_t*>(v1 + slot0 * 32) + lane);
                stage_tc_coop_seal2_quad_kv(s_v, v0, v1, a0, a1, 1, slot0, row_base, wv0, wv1,
                                            s_lut, lane);
                return;
            }
        }
        constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
        constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
        const auto* const kc = static_cast<const char*>(k_cache);
        const auto* const vc = static_cast<const char*>(v_cache);
        const auto* const ac = static_cast<const char*>(aux_cache);
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if (tok < 0) {
                gqa_tc_store_zero_row(s_k, row, lane);
                gqa_tc_store_zero_row(s_v, row, lane);
            } else if (tok < k_seal_sink || tok >= boundary) {
                const bool is_sink = tok < k_seal_sink;
                const std::size_t base =
                    is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d
                            : (static_cast<std::size_t>(g) * k_seal_ring +
                               ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                                  k_gqa_d;
                const auto* const ks = static_cast<const uint16_t*>(is_sink ? k_sink : k_win) + base;
                const auto* const vs = static_cast<const uint16_t*>(is_sink ? v_sink : v_win) + base;
                const uint4 rk = __ldg(reinterpret_cast<const uint4*>(ks + 8 * lane));
                const uint4 rv = __ldg(reinterpret_cast<const uint4*>(vs + 8 * lane));
                gqa_tc_store_bf16x8_as_f16(s_k, row, lane, rk);
                gqa_tc_store_bf16x8_as_f16(s_v, row, lane, rv);
            } else {
                const int phys_bi = gqa_map_block(block_table, max_pages, tok >> 4);
                const int slot = tok & 15;
                const std::size_t hb0 = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves;
                const std::size_t hb1 = hb0 + 1;
                float x0[4], x1[4];
                decode_seal_half_token<Tag::k_bk>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0,
                                                  slot, s_lut, lane, x0);
                decode_seal_half_token<Tag::k_bk>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0,
                                                  slot, s_lut, lane, x1);
                gqa_tc_store_f32x8_f16(s_k, row, x0, x1, lane);
                decode_seal_half_token<Tag::k_bv>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1,
                                                  slot, s_lut, lane, x0);
                decode_seal_half_token<Tag::k_bv>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1,
                                                  slot, s_lut, lane, x1);
                gqa_tc_store_f32x8_f16(s_v, row, x0, x1, lane);
            }
        }
    }
}

__device__ __forceinline__ int gqa_coop_eff_splits(int splits, int ctx_len, int64_t p0,
                                                   int top_blocks, int compress_ratio,
                                                   bool has_sparse, bool is_tree) {
    const int n_pool_blocks = (is_tree ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const bool is_sparse = (has_sparse && top_blocks > 0 && n_pool_blocks > top_blocks);
    const int tail_len = ctx_len - n_pool_blocks * compress_ratio;
    const int total_slots = is_sparse ? (top_blocks * compress_ratio + tail_len) : ctx_len;
    const int n_tiles = (total_slots + k_tc_tile - 1) / k_tc_tile;
    return (splits <= 1 || n_tiles <= 1) ? 1 : min(splits, n_tiles);
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_tc_dense_kv_cta(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int t0,
    int s_hi, int boundary, const uint16_t* s_lut, int tid, int warp, int lane,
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
        if constexpr (IsV) {
#pragma unroll
            for (int u = 0; u < (k_dm_tile * k_gqa_tc_dch) / k_dm_nt; ++u) {
                const int id = tid + u * k_dm_nt;
                const int row = id >> 5;
                const int c = id & 31;
                const int tok = t0 + row;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (tok < s_hi) {
                    const int ptok = gqa_map_tok(block_table, max_pages, tok);
                    raw = __ldg(reinterpret_cast<const uint4*>(
                        ptr + (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d + c * 8));
                }
                gqa_tc_store_bf16x8_as_f16(dst, row, c, raw);
            }
        } else {
#pragma unroll
            for (int u = 0; u < (k_dm_tile * k_gqa_tc_dch) / k_dm_nt; ++u) {
                const int id = tid + u * k_dm_nt;
                const int row = id >> 5;
                const int c = id & 31;
                const int tok = t0 + row;
                const int bytes = tok < s_hi ? 16 : 0;
                const int t_safe = gqa_map_tok(block_table, max_pages, tok < s_hi ? tok : (s_hi - 1));
                const uint16_t* const src =
                    ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + c * 8;
                cp_async16(dst + swizzle_chunk<k_gqa_tc_dch>(row, c), src, bytes);
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const int row = tid >> 4;
        const int c = tid & 15;
        const int tok = t0 + row;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (tok < s_hi) {
            const int ptok = gqa_map_tok(block_table, max_pages, tok);
            raw = __ldg(reinterpret_cast<const uint4*>(
                ptr + (static_cast<std::size_t>(ptok) * kv_heads + g) * k_gqa_d + c * 16));
        }
        gqa_tc_store_fp8x16_f16(dst, row, c, raw);
    } else {
        (void)tid;
        int cached_bi = -1;
        float mu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int step = 0; step < k_dm_tile / k_dm_nw; ++step) {
            const int row = step * k_dm_nw + warp;
            const int tok = (t0 + row < s_hi) ? (t0 + row) : -1;
            gqa_tc_load_seal_row<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads, g, tok,
                                           boundary, s_lut, lane, cached_bi, mu0, mu1, block_table,
                                           max_pages);
        }
    }
}

void launch_gqa_decode_tc_dense_m(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                                  float scale_log2e, cudaStream_t stream);
void launch_gqa_decode_tc_coop(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                               float scale_log2e, cudaStream_t stream);

}  // namespace seppia::kernels::attn::detail
