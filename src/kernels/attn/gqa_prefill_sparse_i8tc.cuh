#pragma once

#include "kernels/attn/gqa_prefill_device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail::i8tc {

inline constexpr int k_i8_nw = k_pf_u8_nw;
inline constexpr int k_i8_nt = k_pf_u8_nt;
inline constexpr int k_i8_kv_tile = 32;
inline constexpr int k_i8_subs = k_i8_kv_tile / 16;
inline constexpr int k_i8_max_bm_blocks = k_gqa_i8tc_max_bm_blocks;
inline constexpr int k_i8_max_unique = k_pf_u8_max_unique;
inline constexpr float k_i8_skip_log2_thresh = -24.0f;

struct GqaSparseU8I8Smem {
    static constexpr int k_k_bytes = k_i8_kv_tile * k_gqa_d;
    static constexpr int k_v_bytes = k_i8_kv_tile * k_gqa_d * 2;
    static constexpr int k_k_off = 0;
    static constexpr int k_v_off = k_k_off + k_k_bytes;
    static constexpr int k_ksc_off = k_v_off + k_v_bytes;
    static constexpr int k_ksc_bytes = k_i8_kv_tile * k_gqa_i8_groups * 2;
    static constexpr int k_vsc_off = k_ksc_off + k_ksc_bytes;
    static constexpr int k_vsc_bytes = k_i8_kv_tile * k_gqa_i8_groups * 2;
    static constexpr int k_qsc_off = k_vsc_off + k_vsc_bytes;
    static constexpr int k_qsc_bytes = k_i8_nw * 8 * k_gqa_i8_groups * 2;
    static constexpr int k_ptok_off = k_qsc_off + k_qsc_bytes;
    static constexpr int k_qmask_off = k_ptok_off + k_i8_kv_tile * 4;
    static constexpr int k_meta_off = k_qmask_off + k_i8_kv_tile;
    static constexpr int k_meta_bytes = 32;
    static constexpr int k_sc_off = k_meta_off + k_meta_bytes;
    static constexpr int k_sc_bytes = k_i8_nt * 4 * 4;
    static constexpr int k_qb_tail_off = k_sc_off + k_sc_bytes;
    static constexpr int k_qb_tail_bytes = k_i8_nt * 8;
    static constexpr int k_active_bytes = k_qb_tail_off + k_qb_tail_bytes;
    static constexpr int k_bkt_off = k_i8_max_bm_blocks;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_init_bytes = k_bkt_off + k_bkt_bytes;
    static constexpr int k_buf_bytes =
        (k_active_bytes > k_init_bytes) ? k_active_bytes : k_init_bytes;
    static constexpr int k_ulist_off = k_buf_bytes;
    static constexpr int k_ulist_bytes = k_i8_max_unique * 4;
    static constexpr int k_bytes = k_ulist_off + k_ulist_bytes;
};

// Keeps 2 CTAs/SM resident within the 100 KB SMEM carveout on sm_86/sm_89/sm_120 (+1 KB sm_120).
static_assert(k_i8_max_bm_blocks <= GqaSparseU8I8Smem::k_buf_bytes);
static_assert(GqaSparseU8I8Smem::k_bytes <= 50176);
static_assert(GqaSparseU8I8Smem::k_k_bytes + GqaSparseU8I8Smem::k_v_bytes >=
              k_i8_nw * 8 * k_gqa_d);
static_assert(GqaSparseU8I8Smem::k_k_bytes + GqaSparseU8I8Smem::k_v_bytes >=
              k_i8_nw * 2 * k_gqa_d * sizeof(float));

__device__ __forceinline__ void mma_m16n8k32_s8_zero_i8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                        uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f32x4_to_i8x4(float a, float b, float c, float d,
                                                       float inv_s) {
    const int q0 = min(127, max(-127, __float2int_rn(a * inv_s)));
    const int q1 = min(127, max(-127, __float2int_rn(b * inv_s)));
    const int q2 = min(127, max(-127, __float2int_rn(c * inv_s)));
    const int q3 = min(127, max(-127, __float2int_rn(d * inv_s)));
    return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t pack_f16x2_bits(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Zero-I2F signed int8x2 -> scaled f16x2 via IEEE f16 1024.0f (0x6400) bias trick (0 XU pipe).
__device__ __forceinline__ uint32_t i8x2_to_f16x2_scaled(uint32_t wu, uint32_t sel,
                                                         uint32_t sc_h2_bits) {
    const uint32_t biased = __byte_perm(wu, 0x0064u, sel);
    uint32_t x_bits;
    uint32_t r_bits;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(x_bits) : "r"(biased), "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r_bits) : "r"(x_bits), "r"(sc_h2_bits));
    return r_bits;
}

__device__ __forceinline__ void store_swizzled_i8x16_as_f16(uint16_t* dst, int row, int c,
                                                            const uint4& raw, uint16_t scale_bits) {
    const uint32_t sc_h2 =
        static_cast<uint32_t>(scale_bits) | (static_cast<uint32_t>(scale_bits) << 16);
    {
        const uint32_t wx = raw.x ^ 0x80808080u;
        const uint32_t wy = raw.y ^ 0x80808080u;
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c)) =
            make_uint4(i8x2_to_f16x2_scaled(wx, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wx, 0x4342u, sc_h2),
                       i8x2_to_f16x2_scaled(wy, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wy, 0x4342u, sc_h2));
    }
    {
        const uint32_t wz = raw.z ^ 0x80808080u;
        const uint32_t ww = raw.w ^ 0x80808080u;
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c + 1)) =
            make_uint4(i8x2_to_f16x2_scaled(wz, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(wz, 0x4342u, sc_h2),
                       i8x2_to_f16x2_scaled(ww, 0x4140u, sc_h2),
                       i8x2_to_f16x2_scaled(ww, 0x4342u, sc_h2));
    }
}

__global__ void __launch_bounds__(k_i8_nt, 2)
gqa_prefill_sparse_grouped_u8_i8tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ aux_cache, int q_heads, int kv_heads, int qi_offset, int pos0,
    int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
    const int32_t* __restrict__ block_table, int max_pages) {
    using S = GqaSparseU8I8Smem;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_i8_nw;
    const int n_q = min(k_i8_nw, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y);

    auto* const s_k = reinterpret_cast<uint8_t*>(smc + S::k_k_off);
    auto* const s_v_f16 = reinterpret_cast<uint16_t*>(smc + S::k_v_off);
    auto* const s_v_raw = reinterpret_cast<uint8_t*>(smc + S::k_v_off + k_i8_kv_tile * k_gqa_d);
    auto* const s_ksc = reinterpret_cast<uint16_t*>(smc + S::k_ksc_off);
    auto* const s_vsc = reinterpret_cast<uint16_t*>(smc + S::k_vsc_off);
    auto* const s_qsc = reinterpret_cast<__nv_bfloat16*>(smc + S::k_qsc_off);
    auto* const s_ptok = reinterpret_cast<int32_t*>(smc + S::k_ptok_off);
    auto* const s_qmask = reinterpret_cast<uint8_t*>(smc + S::k_qmask_off);
    auto* const s_meta = reinterpret_cast<int32_t*>(smc + S::k_meta_off);
    auto* const s_sc = reinterpret_cast<float4*>(smc + S::k_sc_off);
    auto* const s_qb_tail = reinterpret_cast<uint2*>(smc + S::k_qb_tail_off);
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int n_unique = build_sparse_u8_union_list<k_i8_max_bm_blocks, k_i8_max_unique>(
        reinterpret_cast<uint32_t*>(smc), u_list, s_bkt, selected_blocks, nullptr, qi_offset,
        qi_base, n_q, kv_len, top_blocks, cr_shift, cr_mask, tid, warp, lane);
    __syncthreads();

    {
        const int qg = static_cast<int>(blockIdx.z);
        const int gqa = q_heads / kv_heads;
        const int grp = lane >> 2;
        const int sub4 = lane & 3;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa) {
                const int qi = qi_base + warp;
                const int hq = g * gqa + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                float q0[4], q1[4];
                load_bf16x4(q + q_off + grp * 32 + sub4 * 4, q0);
                load_bf16x4(q + q_off + grp * 32 + 16 + sub4 * 4, q1);
                float amax = fmaxf(
                    fmaxf(fmaxf(fabsf(q0[0]), fabsf(q0[1])), fmaxf(fabsf(q0[2]), fabsf(q0[3]))),
                    fmaxf(fmaxf(fabsf(q1[0]), fabsf(q1[1])), fmaxf(fabsf(q1[2]), fabsf(q1[3]))));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                const float qsc = (amax > 1e-30f && isfinite(amax)) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_q = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2) + sub4 * 4) =
                    pack_f32x4_to_i8x4(q0[0], q0[1], q0[2], q0[3], inv_q);
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2 + 1) + sub4 * 4) =
                    pack_f32x4_to_i8x4(q1[0], q1[1], q1[2], q1[3], inv_q);
                if (sub4 == 0) s_qsc[row * k_gqa_i8_groups + grp] = __float2bfloat16_rn(qsc * scale_log2e);
            } else {
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2) + sub4 * 4) = 0u;
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, grp * 2 + 1) + sub4 * 4) = 0u;
                if (sub4 == 0) s_qsc[row * k_gqa_i8_groups + grp] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncwarp();
    }

    uint32_t qb[7][2];
    {
        const uint8_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < 7; ++kk) {
            const uint8_t* const q_ptr =
                s_q_w + swz_u8_256(lane & 7, kk * 2 + ((lane >> 3) & 1));
            ldmatrix_x2(qb[kk], q_ptr);
        }
        uint32_t qb7[2];
        ldmatrix_x2(qb7, s_q_w + swz_u8_256(lane & 7, 14 + ((lane >> 3) & 1)));
        s_qb_tail[tid] = make_uint2(qb7[0], qb7[1]);
    }
    __syncthreads();

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_i8_kv_tile >> cr_shift;
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int n_tail_tiles =
        (max_kv_end > min_tail) ? ((max_kv_end - min_tail + k_i8_kv_tile - 1) / k_i8_kv_tile) : 0;
    const int total_tiles = n_u_tiles + n_tail_tiles;
    if (tid == 0) {
        s_meta[0] = n_u_tiles;
        s_meta[1] = n_unique;
        s_meta[2] = blocks_per_tile;
        s_meta[3] = min_tail;
        s_meta[4] = max_kv_end;
    }
    __syncthreads();

    auto stage_k_tile = [&](int tile) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
        const int leader = lane & 16;
        const int nu_tiles_s = s_meta[0];
        const int n_uniq_s = s_meta[1];
        const int bpt_s = s_meta[2];
        const int mt_s = s_meta[3];
        const int mke_s = s_meta[4];
#pragma unroll
        for (int p = 0; p < k_i8_subs; ++p) {
            const int row = r0 + p * 16;
            int ptok = -1;
            if (c == 0) {
                uint32_t qm_row = 0u;
                const int tok = resolve_grouped_tok_u8<k_i8_kv_tile>(
                    tile, row, nu_tiles_s, n_uniq_s, bpt_s, cr_shift, cr_mask, mt_s, mke_s, pos0,
                    qi_base, n_q, kv_len, u_list, nullptr, qm_row);
                ptok = (tok >= 0) ? gqa_map_tok(block_table, max_pages, tok) : -1;
                s_ptok[row] = ptok;
                s_qmask[row] = static_cast<uint8_t>(qm_row);
            }
            ptok = __shfl_sync(0xFFFFFFFFu, ptok, leader);
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_k + swz_u8_256(row, c), k_cache + tok_h * k_gqa_d + c * 16, bytes);
            if (c == 0) {
                cp_async16(s_ksc + row * k_gqa_i8_groups,
                           aux_cache + tok_h * (2 * k_gqa_i8_groups), bytes);
            }
        }
        cp_async_commit();
    };

    auto stage_v_raw = [&]() {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < k_i8_subs; ++p) {
            const int row = r0 + p * 16;
            const int ptok = s_ptok[row];
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_v_raw + (2 * r0 + p) * k_gqa_d + c * 16, v_cache + tok_h * k_gqa_d + c * 16,
                       bytes);
            if (c == 0) {
                cp_async16(s_vsc + row * k_gqa_i8_groups,
                           aux_cache + tok_h * (2 * k_gqa_i8_groups) + k_gqa_i8_groups, bytes);
            }
        }
        cp_async_commit();
    };

    auto unpack_v_to_f16 = [&]() {
        const int r0 = tid >> 4;
        const int c = tid & 15;
        {
            const uint4 raw0 =
                *reinterpret_cast<const uint4*>(s_v_raw + (2 * r0) * k_gqa_d + c * 16);
            const uint16_t sc0 = s_vsc[r0 * k_gqa_i8_groups + (c >> 1)];
            store_swizzled_i8x16_as_f16(s_v_f16, r0, c, raw0, sc0);
        }
        const uint4 raw1 =
            *reinterpret_cast<const uint4*>(s_v_raw + (2 * r0 + 1) * k_gqa_d + c * 16);
        const uint16_t sc1 = s_vsc[(r0 + 16) * k_gqa_i8_groups + (c >> 1)];
        // Half-warp r0 exclusively owns s_v_raw slots {2*r0, 2*r0+1} == s_v_f16 row (r0+16).
        __syncwarp();
        store_swizzled_i8x16_as_f16(s_v_f16, r0 + 16, c, raw1, sc1);
    };

    auto compute_pv_sub = [&](const uint16_t* v_sub, uint32_t pb0, uint32_t pb1) {
        const int va_row = ((lane & 7) | ((lane & 16) >> 1));
        const int va_c_lo = (lane >> 3) & 1;
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va[4];
            ldmatrix_x4_trans(va, v_sub + swizzle_chunk<k_pf_dch>(va_row, dt * 2 + va_c_lo));
            mma_m16n8k16_f16(o[dt], va, pb0, pb1);
        }
    };

    if (total_tiles > 0) stage_k_tile(0);

#pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
        const bool has_next = (tile + 1 < total_tiles);
        cp_async_wait<0>();
        __syncthreads();
        stage_v_raw();

        const uint32_t qm0 = (lane < 16) ? s_qmask[lane] : 0u;
        const uint32_t qm1 = (lane < 16) ? s_qmask[16 + lane] : 0u;
        const uint32_t rmask_packed =
            __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm0 >> warp) & 1u) != 0u)) |
            (__ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm1 >> warp) & 1u) != 0u)) << 16);
        const bool active = (warp < n_q) && (rmask_packed != 0u);

        bool warp_skip_pv = !active;
        if (active) {
            float trm0 = -INFINITY;
            float trm1 = -INFINITY;
            const int qsc_off0 = (warp * 8 + 2 * t4) * k_gqa_i8_groups;
            const __nv_bfloat16* const qsc_p0 = s_qsc + qsc_off0;
            const __nv_bfloat16* const qsc_p1 = qsc_p0 + k_gqa_i8_groups;
            auto compute_qk_sub = [&](int sub) -> float4 {
                const uint32_t rm = (rmask_packed >> (sub * 16)) & 0xFFFFu;
                if (rm == 0u) return make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                float s0 = 0.0f;
                float s1 = 0.0f;
                float s2 = 0.0f;
                float s3 = 0.0f;
                const int ka_row = lane & 15;
                const int ka_c_lo = lane >> 4;
                const uint8_t* const k_sub = s_k + sub * 16 * k_gqa_d;
                const uint16_t* const ksc_lo_p = s_ksc + (sub * 16 + gid) * k_gqa_i8_groups;
                const uint16_t* const ksc_hi_p = s_ksc + (sub * 16 + gid + 8) * k_gqa_i8_groups;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    uint32_t ka[4];
                    ldmatrix_x4(ka, k_sub + swz_u8_256(ka_row, kk * 2 + ka_c_lo));
                    int32_t ti[4];
                    if (kk < 7) {
                        mma_m16n8k32_s8_zero_i8(ti, ka, qb[kk][0], qb[kk][1]);
                    } else {
                        const uint2 qb7 = s_qb_tail[tid];
                        mma_m16n8k32_s8_zero_i8(ti, ka, qb7.x, qb7.y);
                    }
                    const float sq0 = __bfloat162float(qsc_p0[kk]);
                    const float sq1 = __bfloat162float(qsc_p1[kk]);
                    const float sk0 = __half2float(*reinterpret_cast<const __half*>(ksc_lo_p + kk));
                    const float sk1 = __half2float(*reinterpret_cast<const __half*>(ksc_hi_p + kk));
                    s0 = fmaf(static_cast<float>(ti[0]), sq0 * sk0, s0);
                    s1 = fmaf(static_cast<float>(ti[1]), sq1 * sk0, s1);
                    s2 = fmaf(static_cast<float>(ti[2]), sq0 * sk1, s2);
                    s3 = fmaf(static_cast<float>(ti[3]), sq1 * sk1, s3);
                }
                const bool v0 = ((rm >> gid) & 1u) != 0u;
                const bool v1 = ((rm >> (gid + 8)) & 1u) != 0u;
                s0 = v0 ? s0 : -INFINITY;
                s1 = v0 ? s1 : -INFINITY;
                s2 = v1 ? s2 : -INFINITY;
                s3 = v1 ? s3 : -INFINITY;
                trm0 = fmaxf(trm0, fmaxf(s0, s2));
                trm1 = fmaxf(trm1, fmaxf(s1, s3));
                return make_float4(s0, s1, s2, s3);
            };
            s_sc[tid] = compute_qk_sub(0);
            const float4 sc1_v = compute_qk_sub(1);
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 4));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 8));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 16));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 4));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 8));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 16));

            // Lossless softmax tile-skip: 2^-24 = 5.96e-8 (1 FP32 ULP << BF16 eps).
            const bool lane_dead = (tile > 0) && (m0 > -1e29f) && (m1 > -1e29f) &&
                                   ((trm0 - m0) < k_i8_skip_log2_thresh) &&
                                   ((trm1 - m1) < k_i8_skip_log2_thresh);
            warp_skip_pv = (__all_sync(0xFFFFFFFFu, lane_dead) != 0);
            if (!warp_skip_pv) {
                const float rm0 = fmaxf(m0, trm0);
                const float rm1 = fmaxf(m1, trm1);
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

                auto* const s_pb = reinterpret_cast<uint2*>(s_sc) + tid * 2;
                if ((rmask_packed & 0xFFFFu) != 0u) {
                    const float4 sv = s_sc[tid];
                    const float p0 = ex2_approx_ftz(sv.x - mref0);
                    const float p1 = ex2_approx_ftz(sv.y - mref1);
                    const float p2 = ex2_approx_ftz(sv.z - mref0);
                    const float p3 = ex2_approx_ftz(sv.w - mref1);
                    l0 += p0 + p2;
                    l1 += p1 + p3;
                    s_pb[0] = make_uint2(movmatrix_x1(pack_f16x2_bits(p0, p1)),
                                         movmatrix_x1(pack_f16x2_bits(p2, p3)));
                }
                if ((rmask_packed >> 16) != 0u) {
                    const float p0 = ex2_approx_ftz(sc1_v.x - mref0);
                    const float p1 = ex2_approx_ftz(sc1_v.y - mref1);
                    const float p2 = ex2_approx_ftz(sc1_v.z - mref0);
                    const float p3 = ex2_approx_ftz(sc1_v.w - mref1);
                    l0 += p0 + p2;
                    l1 += p1 + p3;
                    s_pb[1] = make_uint2(movmatrix_x1(pack_f16x2_bits(p0, p1)),
                                         movmatrix_x1(pack_f16x2_bits(p2, p3)));
                }
            }
        }

        const bool all_skip_pv = (__syncthreads_and(warp_skip_pv) != 0);
        cp_async_wait<0>();
        if (has_next) stage_k_tile(tile + 1);
        if (!all_skip_pv) {
            __syncwarp();
            unpack_v_to_f16();
            __syncthreads();
            if (!warp_skip_pv) {
                const auto* const s_pb = reinterpret_cast<const uint2*>(s_sc) + tid * 2;
                if ((rmask_packed & 0xFFFFu) != 0u) {
                    const uint2 pb = s_pb[0];
                    compute_pv_sub(s_v_f16, pb.x, pb.y);
                }
                if ((rmask_packed >> 16) != 0u) {
                    const uint2 pb = s_pb[1];
                    compute_pv_sub(s_v_f16 + 16 * k_gqa_d, pb.x, pb.y);
                }
            }
        }
    }

    __syncthreads();
    if (warp >= n_q) return;

    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);

    const int qi = qi_base + warp;
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;
    float* const s_out_w = reinterpret_cast<float*>(s_k) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                s_out_w[dt * 16 + gid] = o[dt][0];
                s_out_w[dt * 16 + gid + 8] = o[dt][2];
                s_out_w[k_gqa_d + dt * 16 + gid] = o[dt][1];
                s_out_w[k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
            }
        }
        __syncwarp();
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = qg * 8 + r;
            if (q_local >= gqa) continue;
            const float inv_l = l_pair[sub] > 0.0f ? __fdividef(1.0f, l_pair[sub]) : 0.0f;
            const float* const pw = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int hq = g * gqa + q_local;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            gqa_store_out<false>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

inline void launch_i8tc_impl(const GqaPrefill& args, int dense_tokens, int sparse_tokens,
                             int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                             cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseU8I8Smem::k_bytes);
    set_dynamic_smem_once(gqa_prefill_sparse_grouped_u8_i8tc_kernel, k_smem, true);
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_i8_nw - 1) / k_i8_nw),
                    static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_u8_i8tc_kernel<<<grid, k_i8_nt, k_smem, stream>>>(
        static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, static_cast<const uint8_t*>(args.k_cache),
        static_cast<const uint8_t*>(args.v_cache), static_cast<const uint16_t*>(args.aux_cache),
        args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0, args.tokens, kv_len,
        args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
        static_cast<uint16_t*>(args.out), args.block_table, args.max_pages);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail::i8tc
