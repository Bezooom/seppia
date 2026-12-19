#pragma once

#include "kernels/attn/gqa_prefill_device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail::i8tc {

inline constexpr int k_i8_nw = k_pf_u8_nw;
inline constexpr int k_i8_nt = k_pf_u8_nt;
inline constexpr int k_i8_kv_tile = 64;
inline constexpr int k_i8_max_bm_blocks = k_gqa_i8tc_max_bm_blocks;
inline constexpr int k_i8_max_unique = k_pf_u8_max_unique;

struct GqaSparseU8I8Smem {
    static constexpr int k_k_off = 0;
    static constexpr int k_k_bytes = k_i8_kv_tile * k_gqa_d;
    static constexpr int k_vbf_off = k_k_off + k_k_bytes;
    static constexpr int k_vbf_bytes = k_i8_kv_tile * k_gqa_d * 2;
    static constexpr int k_ksc_off = k_vbf_off + k_vbf_bytes;
    static constexpr int k_ksc_bytes = k_i8_kv_tile * k_gqa_i8_groups * 2;
    static constexpr int k_qsc_off = k_ksc_off + k_ksc_bytes;
    static constexpr int k_qsc_bytes = k_i8_nw * 8 * k_gqa_i8_groups * 4;
    static constexpr int k_qsc_end = k_qsc_off + k_qsc_bytes;
    static constexpr int k_buf_bytes = k_qsc_end;
    static constexpr int k_ulist_off = k_buf_bytes;
    static constexpr int k_ulist_bytes = k_i8_max_unique * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_bytes = k_bkt_off + k_bkt_bytes;
};

static_assert(k_i8_max_bm_blocks <= GqaSparseU8I8Smem::k_buf_bytes);
static_assert(GqaSparseU8I8Smem::k_bytes <= 98304);

__device__ __forceinline__ void mma_m16n8k32_s8_bias_i8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                        uint32_t b0, uint32_t b1) {
    constexpr int32_t k_bias = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(k_bias));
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

__global__ void __launch_bounds__(k_i8_nt, 1)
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
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_k = reinterpret_cast<uint8_t*>(smc + S::k_k_off);
    auto* const s_v_bf = reinterpret_cast<uint16_t*>(smc + S::k_vbf_off);
    auto* const s_ksc = reinterpret_cast<uint16_t*>(smc + S::k_ksc_off);
    auto* const s_qsc = reinterpret_cast<float*>(smc + S::k_qsc_off);
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int n_unique = build_sparse_u8_union_list<k_i8_max_bm_blocks, k_i8_max_unique>(
        reinterpret_cast<uint32_t*>(s_k), u_list, s_bkt, selected_blocks, nullptr, qi_offset,
        qi_base, n_q, kv_len, top_blocks, cr_shift, cr_mask, tid, warp, lane);

    {
        const int grp = lane >> 2;
        const int gl = lane & 3;
        const int chunk = grp * 2 + (gl >> 1);
        const int off8 = (gl & 1) * 8;
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa) {
                const int qi = qi_base + warp;
                const int hq = g * gqa + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                float q0[4];
                float q1[4];
                load_bf16x4(q + q_off + grp * 32 + gl * 8, q0);
                load_bf16x4(q + q_off + grp * 32 + gl * 8 + 4, q1);
                float qm = fmaxf(
                    fmaxf(fmaxf(fabsf(q0[0]), fabsf(q0[1])), fmaxf(fabsf(q0[2]), fabsf(q0[3]))),
                    fmaxf(fmaxf(fabsf(q1[0]), fabsf(q1[1])), fmaxf(fabsf(q1[2]), fabsf(q1[3]))));
                qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 2));
                qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 1));
                const float qsc = qm * (1.0f / 127.0f);
                const float iq = (qm >= 1e-30f) ? (127.0f / qm) : 0.0f;
                const uint32_t w0 = pack_f32x4_to_i8x4(q0[0], q0[1], q0[2], q0[3], iq);
                const uint32_t w1 = pack_f32x4_to_i8x4(q1[0], q1[1], q1[2], q1[3], iq);
                *reinterpret_cast<uint2*>(s_k + swz_u8_256(row, chunk) + off8) = make_uint2(w0, w1);
                if (gl == 0) s_qsc[row * k_gqa_i8_groups + grp] = qsc * scale_log2e;
            } else {
                *reinterpret_cast<uint2*>(s_k + swz_u8_256(row, chunk) + off8) = make_uint2(0u, 0u);
                if (gl == 0) s_qsc[row * k_gqa_i8_groups + grp] = 0.0f;
            }
        }
        __syncwarp();
    }

    uint32_t qb[8][2];
    {
        const uint8_t* const s_q_w = s_k + warp * 8 * k_gqa_d;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            ldmatrix_x2(qb[kk], s_q_w + swz_u8_256(lane & 7, kk * 2 + ((lane >> 3) & 1)));
        }
    }
    __syncthreads();

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_i8_kv_tile >> cr_shift;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int total_tiles = n_u_tiles + ((max_kv_end - min_tail + k_i8_kv_tile - 1) >> 6);

    auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
        return resolve_grouped_tok_u8<k_i8_kv_tile>(tile, row, n_u_tiles, n_unique, blocks_per_tile,
                                                    cr_shift, cr_mask, min_tail, max_kv_end, pos0,
                                                    qi_base, n_q, kv_len, u_list, nullptr, qm);
    };

    const int va_row = (lane & 7) + ((lane >> 4) << 3);
    const int va_c_lo = (lane >> 3) & 1;

    auto stage_k_tile64 = [&](int tile) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = r0 + p * 16;
            uint32_t qm_dummy = 0u;
            const int tok = resolve_row(tile, row, qm_dummy);
            const int bytes = (tok >= 0) ? 16 : 0;
            const int ptok = gqa_map_tok(block_table, max_pages, tok >= 0 ? tok : 0);
            const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
            cp_async16(s_k + swz_u8_256(row, c), k_cache + tok_h * k_gqa_d + c * 16, bytes);
            if (c == 0) {
                cp_async16(s_ksc + row * k_gqa_i8_groups,
                           aux_cache + tok_h * (2 * k_gqa_i8_groups), bytes);
            }
        }
        cp_async_commit();
    };

    auto fetch_v_tile64 = [&](int tile, uint4 (&raw)[4], uint16_t (&sc)[4]) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t qm_dummy = 0u;
            const int tok = resolve_row(tile, r0 + p * 16, qm_dummy);
            if (tok >= 0) {
                const int ptok = gqa_map_tok(block_table, max_pages, tok);
                const std::size_t tok_h = static_cast<std::size_t>(ptok) * kv_heads + g;
                raw[p] = __ldg(reinterpret_cast<const uint4*>(v_cache + tok_h * k_gqa_d + c * 16));
                sc[p] = __ldg(aux_cache + tok_h * (2 * k_gqa_i8_groups) + k_gqa_i8_groups + (c >> 1));
            } else {
                raw[p] = make_uint4(0u, 0u, 0u, 0u);
                sc[p] = 0u;
            }
        }
    };

    auto store_v_tile64 = [&](const uint4 (&raw)[4], const uint16_t (&sc)[4]) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            store_swizzled_i8x16_as_bf16(s_v_bf, r0 + p * 16, c, raw[p], sc[p]);
        }
    };

    auto compute_pv_sub = [&](const uint16_t* v_sub, uint32_t pb0, uint32_t pb1) {
        uint32_t va[4];
        ldmatrix_x4_trans(va, v_sub + swizzle_chunk<k_pf_dch>(va_row, va_c_lo));
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va_nxt[4];
            if (dt + 1 < k_gqa_d / 16) {
                ldmatrix_x4_trans(va_nxt,
                                  v_sub + swizzle_chunk<k_pf_dch>(va_row, (dt + 1) * 2 + va_c_lo));
            }
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
            if (dt + 1 < k_gqa_d / 16) {
                va[0] = va_nxt[0];
                va[1] = va_nxt[1];
                va[2] = va_nxt[2];
                va[3] = va_nxt[3];
            }
        }
    };

    if (total_tiles > 0) stage_k_tile64(0);

#pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
        const bool has_next = (tile + 1 < total_tiles);
        cp_async_wait<0>();
        __syncthreads();

        uint4 rv[4];
        uint16_t sv[4];
        fetch_v_tile64(tile, rv, sv);

        uint32_t rmask[4];
        uint32_t any_mask = 0u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t qm_lane = 0u;
            if (lane < 16) (void)resolve_row(tile, sub * 16 + lane, qm_lane);
            rmask[sub] = __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
            any_mask |= rmask[sub];
        }
        const bool active = (warp < n_q) && (any_mask != 0u);

        uint32_t pb0[4] = {0u, 0u, 0u, 0u};
        uint32_t pb1[4] = {0u, 0u, 0u, 0u};
        if (active) {
            float sc[4][4];
            float rm0 = m0;
            float rm1 = m1;
            const int qsc_off0 = (warp * 8 + 2 * t4) * k_gqa_i8_groups;
            const float* const qsc_p0 = s_qsc + qsc_off0;
            const float* const qsc_p1 = qsc_p0 + k_gqa_i8_groups;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = 0.0f;
                    const uint8_t* const k_sub = s_k + sub * 16 * k_gqa_d;
                    const uint4 ksc_lo4 = *reinterpret_cast<const uint4*>(
                        s_ksc + (sub * 16 + gid) * k_gqa_i8_groups);
                    const uint4 ksc_hi4 = *reinterpret_cast<const uint4*>(
                        s_ksc + (sub * 16 + gid + 8) * k_gqa_i8_groups);
                    const uint32_t ksc_lo_w[4] = {ksc_lo4.x, ksc_lo4.y, ksc_lo4.z, ksc_lo4.w};
                    const uint32_t ksc_hi_w[4] = {ksc_hi4.x, ksc_hi4.y, ksc_hi4.z, ksc_hi4.w};
#pragma unroll
                    for (int kp = 0; kp < 4; ++kp) {
                        const float2 sk0_2 = __half22float2(*reinterpret_cast<const __half2*>(&ksc_lo_w[kp]));
                        const float2 sk1_2 = __half22float2(*reinterpret_cast<const __half2*>(&ksc_hi_w[kp]));
                        const float sk0_arr[2] = {sk0_2.x, sk0_2.y};
                        const float sk1_arr[2] = {sk1_2.x, sk1_2.y};
#pragma unroll
                        for (int ki = 0; ki < 2; ++ki) {
                            const int kk = kp * 2 + ki;
                            uint32_t ka[4];
                            ldmatrix_x4(ka, k_sub + swz_u8_256(lane & 15, kk * 2 + (lane >> 4)));
                            int32_t ti[4];
                            mma_m16n8k32_s8_bias_i8(ti, ka, qb[kk][0], qb[kk][1]);
                            const float sq0 = qsc_p0[kk];
                            const float sq1 = qsc_p1[kk];
                            const float sk0 = sk0_arr[ki];
                            const float sk1 = sk1_arr[ki];
                            sc[sub][0] =
                                fmaf(__uint_as_float(static_cast<uint32_t>(ti[0])) - 12582912.0f,
                                     sq0 * sk0, sc[sub][0]);
                            sc[sub][1] =
                                fmaf(__uint_as_float(static_cast<uint32_t>(ti[1])) - 12582912.0f,
                                     sq1 * sk0, sc[sub][1]);
                            sc[sub][2] =
                                fmaf(__uint_as_float(static_cast<uint32_t>(ti[2])) - 12582912.0f,
                                     sq0 * sk1, sc[sub][2]);
                            sc[sub][3] =
                                fmaf(__uint_as_float(static_cast<uint32_t>(ti[3])) - 12582912.0f,
                                     sq1 * sk1, sc[sub][3]);
                        }
                    }
                    const bool v0 = ((rmask[sub] >> gid) & 1u) != 0u;
                    const bool v1 = ((rmask[sub] >> (gid + 8)) & 1u) != 0u;
                    sc[sub][0] = v0 ? sc[sub][0] : -INFINITY;
                    sc[sub][1] = v0 ? sc[sub][1] : -INFINITY;
                    sc[sub][2] = v1 ? sc[sub][2] : -INFINITY;
                    sc[sub][3] = v1 ? sc[sub][3] : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(sc[sub][0], sc[sub][2]));
                    rm1 = fmaxf(rm1, fmaxf(sc[sub][1], sc[sub][3]));
                } else {
                    sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = -INFINITY;
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 4));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 8));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 16));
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

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    const float p0 = ex2_approx_ftz(sc[sub][0] - mref0);
                    const float p1 = ex2_approx_ftz(sc[sub][1] - mref1);
                    const float p2 = ex2_approx_ftz(sc[sub][2] - mref0);
                    const float p3 = ex2_approx_ftz(sc[sub][3] - mref1);
                    l0 += p0 + p2;
                    l1 += p1 + p3;
                    pb0[sub] = movmatrix_x1(pack_bf16x2(p0, p1));
                    pb1[sub] = movmatrix_x1(pack_bf16x2(p2, p3));
                }
            }
        }

        store_v_tile64(rv, sv);
        __syncthreads();

        if (has_next) stage_k_tile64(tile + 1);
        if (active) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    compute_pv_sub(s_v_bf + sub * 16 * k_gqa_d, pb0[sub], pb1[sub]);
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
