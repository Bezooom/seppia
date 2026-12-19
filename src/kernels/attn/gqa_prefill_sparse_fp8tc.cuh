#pragma once

#include "kernels/attn/gqa_prefill_device.cuh"

#include <cstddef>
#include <cstdint>

#ifndef SEPPIA_GQA_FP8TC_NS
#define SEPPIA_GQA_FP8TC_NS fp8tc
#endif

namespace seppia::kernels::attn::detail::SEPPIA_GQA_FP8TC_NS {

inline constexpr float k_fp8_skip_log2_thresh = -24.0f;

struct GqaSparseU8Fp8Smem {
    static constexpr int k_tile_bytes = k_pf_u8_kv_tile * k_gqa_d;
    static constexpr int k_k_off = 0;
    static constexpr int k_vraw_off = k_k_off + k_tile_bytes;
    static constexpr int k_vt_off = k_vraw_off + k_tile_bytes;
    static constexpr int k_ksc_off = k_vt_off + k_tile_bytes;
    static constexpr int k_vsc_off = k_ksc_off + k_pf_u8_kv_tile * 4;
    static constexpr int k_ptok_off = k_vsc_off + k_pf_u8_kv_tile * 4;
    static constexpr int k_qmask_off = k_ptok_off + k_pf_u8_kv_tile * 4;
    static constexpr int k_buf_end = k_qmask_off + k_pf_u8_kv_tile * 4;
    static constexpr int k_buf_bytes =
        k_buf_end > k_pf_u8_max_bm_blocks ? k_buf_end : k_pf_u8_max_bm_blocks;
    static constexpr int k_ulist_off = k_buf_bytes;
    static constexpr int k_ulist_bytes = k_pf_u8_max_unique * 4;
    static constexpr int k_bkt_off = k_ulist_off + k_ulist_bytes;
    static constexpr int k_bkt_bytes = 32 * 4;
    static constexpr int k_bytes = k_bkt_off + k_bkt_bytes;
};

static_assert(GqaSparseU8Fp8Smem::k_bytes <= 86016);
static_assert(GqaSparseU8Fp8Smem::k_buf_bytes >= k_pf_u8_max_bm_blocks);
static_assert(GqaSparseU8Fp8Smem::k_tile_bytes >= k_pf_u8_nw * 8 * k_gqa_d);
static_assert(GqaSparseU8Fp8Smem::k_tile_bytes >= k_pf_u8_nw * 2 * k_gqa_d * sizeof(float));

__global__ void __launch_bounds__(k_pf_u8_nt, 1)
gqa_prefill_sparse_grouped_u8_fp8tc_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride,
    int gate_row_stride, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const float2* __restrict__ aux_cache, int q_heads, int kv_heads, int qi_offset, int pos0,
    int total_tokens, int kv_len, const int32_t* __restrict__ selected_blocks, int top_blocks,
    int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
    const int32_t* __restrict__ block_table, int max_pages) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using S = GqaSparseU8Fp8Smem;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_pf_u8_nw;
    const int n_q = min(k_pf_u8_nw, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_k = reinterpret_cast<uint8_t*>(smc + S::k_k_off);
    auto* const s_v_raw = reinterpret_cast<uint8_t*>(smc + S::k_vraw_off);
    auto* const s_vt = reinterpret_cast<uint8_t*>(smc + S::k_vt_off);
    auto* const s_ksc = reinterpret_cast<float*>(smc + S::k_ksc_off);
    auto* const s_vsc = reinterpret_cast<float*>(smc + S::k_vsc_off);
    auto* const s_ptok = reinterpret_cast<int32_t*>(smc + S::k_ptok_off);
    auto* const s_qmask = reinterpret_cast<uint32_t*>(smc + S::k_qmask_off);
    auto* const u_list = reinterpret_cast<uint32_t*>(smc + S::k_ulist_off);
    auto* const s_bkt = reinterpret_cast<uint32_t*>(smc + S::k_bkt_off);

    const int cr_shift = __ffs(compress_ratio) - 1;
    const int cr_mask = compress_ratio - 1;
    const int n_unique = build_sparse_u8_union_list<k_pf_u8_max_bm_blocks, k_pf_u8_max_unique>(
        reinterpret_cast<uint32_t*>(s_k), u_list, s_bkt, selected_blocks, nullptr, qi_offset,
        qi_base, n_q, kv_len, top_blocks, cr_shift, cr_mask, tid, warp, lane);

    // Quantize each warp's 8 Q heads to E4M3 inside aliased s_k (16 KiB), then hoist into qb[8][2].
    {
        for (int r = 0; r < 8; ++r) {
            const int q_local = qg * 8 + r;
            const int row = warp * 8 + r;
            if (warp < n_q && q_local < gqa) {
                const int qi = qi_base + warp;
                const int hq = g * gqa + q_local;
                const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
                float q0[4], q1[4];
                load_bf16x4(q + q_off + 4 * lane, q0);
                load_bf16x4(q + q_off + 128 + 4 * lane, q1);
                float qm = fmaxf(
                    fmaxf(fmaxf(fabsf(q0[0]), fabsf(q0[1])), fmaxf(fabsf(q0[2]), fabsf(q0[3]))),
                    fmaxf(fmaxf(fabsf(q1[0]), fabsf(q1[1])), fmaxf(fabsf(q1[2]), fabsf(q1[3]))));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
                }
                const float qsc = gqa_fp8_scale_f32(qm);
                const float iq = gqa_fp8_inv_scale(qsc);
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, lane >> 2) + (lane & 3) * 4) =
                    fp8x::f32x4_to_e4m3x4(q0[0] * iq, q0[1] * iq, q0[2] * iq, q0[3] * iq);
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, 8 + (lane >> 2)) +
                                             (lane & 3) * 4) =
                    fp8x::f32x4_to_e4m3x4(q1[0] * iq, q1[1] * iq, q1[2] * iq, q1[3] * iq);
                if (lane == 0) s_ksc[row] = qsc * scale_log2e;
            } else {
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, lane >> 2) + (lane & 3) * 4) =
                    0u;
                *reinterpret_cast<uint32_t*>(s_k + swz_u8_256(row, 8 + (lane >> 2)) +
                                             (lane & 3) * 4) = 0u;
                if (lane == 0) s_ksc[row] = 0.0f;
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
    const float sq0 = s_ksc[warp * 8 + 2 * t4 + 0];
    const float sq1 = s_ksc[warp * 8 + 2 * t4 + 1];
    __syncthreads();

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int blocks_per_tile = k_pf_u8_kv_tile >> cr_shift;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int total_tiles = n_u_tiles + ((max_kv_end - min_tail + k_pf_u8_kv_tile - 1) >> 6);

    auto resolve_row = [&](int tile, int row, uint32_t& qm) -> int {
        return resolve_grouped_tok_u8(tile, row, n_u_tiles, n_unique, blocks_per_tile, cr_shift,
                                      cr_mask, min_tail, max_kv_end, pos0, qi_base, n_q, kv_len,
                                      u_list, nullptr, qm);
    };

    // Resolve each row once per half-warp (16x fewer block_table loads) and cache ptok for V.
    auto stage_k_tile64 = [&](int tile) {
        const int r0 = tid >> 4;
        const int c = tid & 15;
        const int leader = lane & 16;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = r0 + p * 16;
            int ptok = -1;
            if (c == 0) {
                uint32_t qm_row = 0u;
                const int tok = resolve_row(tile, row, qm_row);
                ptok = (tok >= 0) ? gqa_map_tok(block_table, max_pages, tok) : -1;
                s_ptok[row] = ptok;
                s_qmask[row] = qm_row;
            }
            ptok = __shfl_sync(0xFFFFFFFFu, ptok, leader);
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_k + swz_u8_256(row, c), k_cache + tok_h * k_gqa_d + c * 16, bytes);
            if (c == 0) cp_async4_z(s_ksc + row, &(aux_cache[tok_h].x), ptok >= 0);
        }
        cp_async_commit();
    };

    auto stage_v_tile64 = [&]() {
        const int r0 = tid >> 4;
        const int c = tid & 15;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = r0 + p * 16;
            const int ptok = s_ptok[row];
            const int bytes = (ptok >= 0) ? 16 : 0;
            const std::size_t tok_h =
                static_cast<std::size_t>(ptok >= 0 ? ptok : 0) * kv_heads + g;
            cp_async16(s_v_raw + swz_u8_vraw(row, c), v_cache + tok_h * k_gqa_d + c * 16, bytes);
            if (c == 0) cp_async4_z(s_vsc + row, &(aux_cache[tok_h].y), ptok >= 0);
        }
        cp_async_commit();
    };

    auto transpose_v_to_vt = [&]() {
        const int mt = lane & 15;
        const int half_w = lane >> 4;
        const int t0 = mt * 4;
        const int vt_chunk = mt >> 2;
        const int vt_word = (mt & 3) * 4;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int md = step * 16 + warp * 2 + half_w;
            const int d0 = md * 4;
            const int v_chunk = md >> 2;
            const int v_word = (md & 3) * 4;
            const uint32_t r0 =
                *reinterpret_cast<const uint32_t*>(s_v_raw + swz_u8_vraw(t0 + 0, v_chunk) + v_word);
            const uint32_t r1 =
                *reinterpret_cast<const uint32_t*>(s_v_raw + swz_u8_vraw(t0 + 1, v_chunk) + v_word);
            const uint32_t r2 =
                *reinterpret_cast<const uint32_t*>(s_v_raw + swz_u8_vraw(t0 + 2, v_chunk) + v_word);
            const uint32_t r3 =
                *reinterpret_cast<const uint32_t*>(s_v_raw + swz_u8_vraw(t0 + 3, v_chunk) + v_word);
            const uint32_t p0 = __byte_perm(r0, r1, 0x5140u);
            const uint32_t p1 = __byte_perm(r2, r3, 0x5140u);
            const uint32_t p2 = __byte_perm(r0, r1, 0x7362u);
            const uint32_t p3 = __byte_perm(r2, r3, 0x7362u);
            const uint32_t c0 = __byte_perm(p0, p1, 0x5410u);
            const uint32_t c1 = __byte_perm(p0, p1, 0x7632u);
            const uint32_t c2 = __byte_perm(p2, p3, 0x5410u);
            const uint32_t c3 = __byte_perm(p2, p3, 0x7632u);
            if (half_w == 0) {
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 0, vt_chunk) + vt_word) = c0;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 1, vt_chunk) + vt_word) = c1;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 2, vt_chunk) + vt_word) = c2;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 3, vt_chunk) + vt_word) = c3;
            } else {
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 1, vt_chunk) + vt_word) = c1;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 0, vt_chunk) + vt_word) = c0;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 3, vt_chunk) + vt_word) = c3;
                *reinterpret_cast<uint32_t*>(s_vt + swz_u8_64(d0 + 2, vt_chunk) + vt_word) = c2;
            }
        }
    };

    const int ka_row = lane & 15;
    const int ka_c_lo = lane >> 4;
    const int src_t4 = gid >> 1;
    const int g0_shfl = (t4 & 1) * 4;
    const uint32_t byte_sh = static_cast<uint32_t>(((t4 & 2) | (gid & 1)) << 3);

    if (total_tiles > 0) stage_k_tile64(0);

#pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
        const bool has_next = (tile + 1 < total_tiles);
        cp_async_wait<0>();
        __syncthreads();

        stage_v_tile64();

        uint32_t rmask[4];
        uint32_t any_mask = 0u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t qm_lane = (lane < 16) ? s_qmask[sub * 16 + lane] : 0u;
            rmask[sub] = __ballot_sync(0xFFFFFFFFu, lane < 16 && (((qm_lane >> warp) & 1u) != 0u));
            any_mask |= rmask[sub];
        }
        const bool active = (warp < n_q) && (any_mask != 0u);

        float p[4][4];
        float a0 = 1.0f;
        float a1 = 1.0f;
        bool warp_skip_pv = !active;
        if (active) {
            float sc[4][4];
            float trm0 = -INFINITY;
            float trm1 = -INFINITY;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = 0.0f;
                    const uint8_t* const k_sub = s_k + sub * 16 * k_gqa_d;
                    uint32_t ka[4];
                    ldmatrix_x4(ka, k_sub + swz_u8_256(ka_row, ka_c_lo));
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        uint32_t ka_nxt[4];
                        if (kk + 1 < 8) {
                            ldmatrix_x4(ka_nxt,
                                        k_sub + swz_u8_256(ka_row, (kk + 1) * 2 + ka_c_lo));
                        }
                        mma_m16n8k32_e4m3(sc[sub], ka, qb[kk][0], qb[kk][1]);
                        if (kk + 1 < 8) {
                            ka[0] = ka_nxt[0];
                            ka[1] = ka_nxt[1];
                            ka[2] = ka_nxt[2];
                            ka[3] = ka_nxt[3];
                        }
                    }
                    const float sk_lo = s_ksc[sub * 16 + gid];
                    const float sk_hi = s_ksc[sub * 16 + gid + 8];
                    const bool v0 = ((rmask[sub] >> gid) & 1u) != 0u;
                    const bool v1 = ((rmask[sub] >> (gid + 8)) & 1u) != 0u;
                    sc[sub][0] = v0 ? (sc[sub][0] * (sq0 * sk_lo)) : -INFINITY;
                    sc[sub][1] = v0 ? (sc[sub][1] * (sq1 * sk_lo)) : -INFINITY;
                    sc[sub][2] = v1 ? (sc[sub][2] * (sq0 * sk_hi)) : -INFINITY;
                    sc[sub][3] = v1 ? (sc[sub][3] * (sq1 * sk_hi)) : -INFINITY;
                    trm0 = fmaxf(trm0, fmaxf(sc[sub][0], sc[sub][2]));
                    trm1 = fmaxf(trm1, fmaxf(sc[sub][1], sc[sub][3]));
                } else {
                    sc[sub][0] = sc[sub][1] = sc[sub][2] = sc[sub][3] = -INFINITY;
                }
            }
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 4));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 8));
            trm0 = fmaxf(trm0, __shfl_xor_sync(0xFFFFFFFFu, trm0, 16));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 4));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 8));
            trm1 = fmaxf(trm1, __shfl_xor_sync(0xFFFFFFFFu, trm1, 16));

            // Lossless softmax tile-skip: 2^-24 = 5.96e-8 (1 FP32 ULP << BF16 eps).
            const bool lane_dead = (tile > 0) && (m0 > -1e29f) && (m1 > -1e29f) &&
                                   ((trm0 - m0) < k_fp8_skip_log2_thresh) &&
                                   ((trm1 - m1) < k_fp8_skip_log2_thresh);
            warp_skip_pv = (__all_sync(0xFFFFFFFFu, lane_dead) != 0);
            if (!warp_skip_pv) {
                const float rm0 = fmaxf(m0, trm0);
                const float rm1 = fmaxf(m1, trm1);
                const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
                const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
                a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
                a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
                m0 = rm0;
                m1 = rm1;
                l0 *= a0;
                l1 *= a1;

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    if (rmask[sub] != 0u) {
                        p[sub][0] = ex2_approx_ftz(sc[sub][0] - mref0);
                        p[sub][1] = ex2_approx_ftz(sc[sub][1] - mref1);
                        p[sub][2] = ex2_approx_ftz(sc[sub][2] - mref0);
                        p[sub][3] = ex2_approx_ftz(sc[sub][3] - mref1);
                        l0 += p[sub][0] + p[sub][2];
                        l1 += p[sub][1] + p[sub][3];
                    } else {
                        p[sub][0] = p[sub][1] = p[sub][2] = p[sub][3] = 0.0f;
                    }
                }
            }
        }

        cp_async_wait<0>();
        const bool all_skip_pv = (__syncthreads_and(warp_skip_pv) != 0);

        if (has_next) stage_k_tile64(tile + 1);
        if (all_skip_pv) continue;

        transpose_v_to_vt();
        __syncthreads();

        if (!warp_skip_pv) {
            float pmax0 = 0.0f;
            float pmax1 = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                if (rmask[sub] != 0u) {
                    const float sv_lo = s_vsc[sub * 16 + gid];
                    const float sv_hi = s_vsc[sub * 16 + gid + 8];
                    p[sub][0] *= sv_lo;
                    p[sub][1] *= sv_lo;
                    p[sub][2] *= sv_hi;
                    p[sub][3] *= sv_hi;
                    pmax0 = fmaxf(pmax0, fmaxf(p[sub][0], p[sub][2]));
                    pmax1 = fmaxf(pmax1, fmaxf(p[sub][1], p[sub][3]));
                }
            }
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 4));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 8));
            pmax0 = fmaxf(pmax0, __shfl_xor_sync(0xFFFFFFFFu, pmax0, 16));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 4));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 8));
            pmax1 = fmaxf(pmax1, __shfl_xor_sync(0xFFFFFFFFu, pmax1, 16));

            const float psc0 = gqa_fp8_scale_f32(pmax0);
            const float psc1 = gqa_fp8_scale_f32(pmax1);
            const float ip0 = gqa_fp8_inv_scale(psc0);
            const float ip1 = gqa_fp8_inv_scale(psc1);

            uint32_t pb[2][2];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t u_sub =
                    (rmask[sub] != 0u)
                        ? fp8x::f32x4_to_e4m3x4(p[sub][0] * ip0, p[sub][1] * ip1, p[sub][2] * ip0,
                                                p[sub][3] * ip1)
                        : 0u;
                const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, u_sub, (g0_shfl + 0) * 4 + src_t4);
                const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, u_sub, (g0_shfl + 1) * 4 + src_t4);
                const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, u_sub, (g0_shfl + 2) * 4 + src_t4);
                const uint32_t w3 = __shfl_sync(0xFFFFFFFFu, u_sub, (g0_shfl + 3) * 4 + src_t4);
                pb[sub >> 1][sub & 1] = ((w0 >> byte_sh) & 0xFFu) |
                                        (((w1 >> byte_sh) & 0xFFu) << 8) |
                                        (((w2 >> byte_sh) & 0xFFu) << 16) |
                                        (((w3 >> byte_sh) & 0xFFu) << 24);
            }

            // 2x dt unroll overlaps ldmatrix_x4 SMEM latency across independent MMA accumulators.
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; dt += 2) {
                float to0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float to1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t va0[4], va1[4];
                ldmatrix_x4(va0, s_vt + swz_u8_64(dt * 16 + ka_row, ka_c_lo));
                ldmatrix_x4(va1, s_vt + swz_u8_64((dt + 1) * 16 + ka_row, ka_c_lo));
                mma_m16n8k32_e4m3(to0, va0, pb[0][0], pb[0][1]);
                mma_m16n8k32_e4m3(to1, va1, pb[0][0], pb[0][1]);
                ldmatrix_x4(va0, s_vt + swz_u8_64(dt * 16 + ka_row, 2 + ka_c_lo));
                ldmatrix_x4(va1, s_vt + swz_u8_64((dt + 1) * 16 + ka_row, 2 + ka_c_lo));
                mma_m16n8k32_e4m3(to0, va0, pb[1][0], pb[1][1]);
                mma_m16n8k32_e4m3(to1, va1, pb[1][0], pb[1][1]);
                o[dt][0] = fmaf(to0[0], psc0, o[dt][0] * a0);
                o[dt][1] = fmaf(to0[1], psc1, o[dt][1] * a1);
                o[dt][2] = fmaf(to0[2], psc0, o[dt][2] * a0);
                o[dt][3] = fmaf(to0[3], psc1, o[dt][3] * a1);
                o[dt + 1][0] = fmaf(to1[0], psc0, o[dt + 1][0] * a0);
                o[dt + 1][1] = fmaf(to1[1], psc1, o[dt + 1][1] * a1);
                o[dt + 1][2] = fmaf(to1[2], psc0, o[dt + 1][2] * a0);
                o[dt + 1][3] = fmaf(to1[3], psc1, o[dt + 1][3] * a1);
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
#else
    (void)q;
    (void)gate;
    (void)gate_head_stride;
    (void)gate_row_stride;
    (void)k_cache;
    (void)v_cache;
    (void)aux_cache;
    (void)q_heads;
    (void)kv_heads;
    (void)qi_offset;
    (void)pos0;
    (void)total_tokens;
    (void)kv_len;
    (void)selected_blocks;
    (void)top_blocks;
    (void)compress_ratio;
    (void)scale_log2e;
    (void)out;
    (void)block_table;
    (void)max_pages;
#endif
}

inline void launch_fp8tc_impl(const GqaPrefill& args, int dense_tokens, int sparse_tokens,
                              int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                              cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseU8Fp8Smem::k_bytes);
    set_dynamic_smem_once(gqa_prefill_sparse_grouped_u8_fp8tc_kernel, k_smem, true);
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_pf_u8_nw - 1) / k_pf_u8_nw),
                    static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(q_groups));
    gqa_prefill_sparse_grouped_u8_fp8tc_kernel<<<grid, k_pf_u8_nt, k_smem, stream>>>(
        static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
        gate_rs, static_cast<const uint8_t*>(args.k_cache),
        static_cast<const uint8_t*>(args.v_cache), static_cast<const float2*>(args.aux_cache),
        args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0, args.tokens, kv_len,
        args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
        static_cast<uint16_t*>(args.out), args.block_table, args.max_pages);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail::SEPPIA_GQA_FP8TC_NS
