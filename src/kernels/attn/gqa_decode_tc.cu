#include "kernels/attn/gqa_decode_device.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

template <class Tag>
__global__ void __launch_bounds__(k_tc_nt, Tag::k_is_seal ? 3 : 4)
gqa_decode_tc_coop_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                          int gate_head_stride, int gate_row_stride,
                          const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                          const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                          const void* __restrict__ v_sink, const void* __restrict__ k_win,
                          const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                          int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                          const int32_t* __restrict__ selected_blocks, int top_blocks,
                          int compress_ratio, float scale_log2e,
                          const uint8_t* __restrict__ tree_attn_mask,
                          const int32_t* __restrict__ block_table, int max_pages,
                          float* __restrict__ partials, uint16_t* __restrict__ out) {
    __shared__ __align__(128) GqaTcCoopSmem<Tag::k_is_seal> sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    if constexpr (Tag::k_is_seal) fill_seal_lut(sm.s_lut, tid, k_tc_nt);

    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int item = static_cast<int>(blockIdx.x);
    const int mi = item / q_groups;
    const int q_group = item % q_groups;
    const int g = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int cache_len = static_cast<int>(p0 + m);
    const int n_pool_blocks =
        (tree_attn_mask != nullptr ? static_cast<int>(p0) : ctx_len) / compress_ratio;
    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && n_pool_blocks > top_blocks);
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int n_tiles = (total_slots + k_tc_tile - 1) / k_tc_tile;
    const int eff_splits = (splits <= 1 || n_tiles <= 1) ? 1 : min(splits, n_tiles);
    if (sp >= eff_splits) return;

    const int boundary = Tag::k_is_seal ? kv::seal_boundary(cache_len) : 0;

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_tc_nw + warp;
        gqa_tc_stage_q_row<Tag>(sm.s_q, r, q_group * 8 + r, gqa, g, mi, q_heads, q, lane);
    }
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int tile_lo = (sp * n_tiles) / eff_splits;
    const int tile_hi = ((sp + 1) * n_tiles) / eff_splits;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    const int qh = tid >> 4;
    const int k_sm = tid & 15;
    float my_m = -INFINITY;
    float my_l = 0.0f;
    float o[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f}};

#pragma unroll 1
    for (int tile_idx = tile_lo; tile_idx < tile_hi; ++tile_idx) {
        const int slot_base = tile_idx * k_tc_tile;
        if (tid < k_tc_tile) {
            const int u = slot_base + tid;
            int tok = -1;
            if (u < total_slots) {
                if (is_sparse) {
                    if (u < sel_tokens) {
                        const int b_ord = u / compress_ratio;
                        const int b_rem = u - b_ord * compress_ratio;
                        const int blk = sel_row[b_ord];
                        if (blk >= 0 && blk < n_pool_blocks) {
                            tok = blk * compress_ratio + b_rem;
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= ctx_len) tok = -1;
                } else {
                    tok = u;
                }
                if (tok >= 0 && !tree_tok_visible(tok, p0, mi, tree_attn_mask)) tok = -1;
            }
            sm.s_tok[tid] = tok;
        }
        __syncthreads();

        if constexpr (Tag::k_is_seal) {
            const int tok0 = sm.s_tok[0];
            const bool is_full_seal_blk =
                (tok0 >= k_seal_sink && tok0 < boundary && (tok0 & 15) == 0) &&
                (__ballot_sync(0xFFFFFFFFu, lane >= k_tc_tile || sm.s_tok[lane] == tok0 + lane) ==
                 0xFFFFFFFFu);
            if (is_full_seal_blk) {
                constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
                constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
                const int phys_bi = gqa_map_block(block_table, max_pages, tok0 >> 4);
                const int half = warp >> 1;
                const int sub_w = warp & 1;
                const std::size_t hb0_b = (static_cast<std::size_t>(phys_bi) * kv_heads + g) * k_gqa_halves;
                const std::size_t hb = hb0_b + half;
                const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kb;
                const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vb;
                const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

                if (sub_w == 0) {
                    float muk[4];
                    decode_seal_half_aux(a_blk, 0, lane, muk);
                    const int c0 = half * 16 + (lane >> 1);
                    const int h0 = (lane & 1) << 2;
#pragma unroll 1
                    for (int r = 0; r < 8; ++r) {
                        const uint2 qv = *reinterpret_cast<const uint2*>(
                            sm.s_q + swizzle_chunk<k_gqa_tc_dch>(r, c0) + h0);
                        const float2 q01 = unpack_f16x2(qv.x);
                        const float2 q23 = unpack_f16x2(qv.y);
                        float d = fmaf(q01.x, muk[0],
                                       fmaf(q01.y, muk[1], fmaf(q23.x, muk[2], q23.y * muk[3])));
                        d = warp_reduce_sum(d);
                        if (lane == 0) sm.s_dot_k[half][r] = d;
                    }
                }
                uint32_t k0[Tag::k_bk], k1[Tag::k_bk];
                load_cptc_words<Tag::k_bk, l2::Evict::none>(k_blk, k0, k1, lane, 0ULL);
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k_sub = 0; k_sub < 4; ++k_sub) {
                    const int ks_local = sub_w * 4 + k_sub;
                    const int kk = warp * 4 + k_sub;
                    uint32_t ka[4];
                    decode_cptc_slice<Tag::k_bk>(k0, k1, ks_local, sm.s_lut, lane, ka);
                    uint32_t qb[2];
                    ldmatrix_x2(
                        qb, sm.s_q + swizzle_chunk<k_gqa_tc_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
                    mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
                }
                const uint32_t ks_pair = load_cptc_scales<Tag::k_bk>(k_blk, lane);
                const float ak0 = bf16_bits_to_f32(static_cast<uint16_t>(ks_pair & 0xFFFFu));
                const float ak1 = bf16_bits_to_f32(static_cast<uint16_t>(ks_pair >> 16));
                sm.s_s_part[warp][gid][2 * t4 + 0] = s[0] * ak0;
                sm.s_s_part[warp][gid][2 * t4 + 1] = s[1] * ak0;
                sm.s_s_part[warp][gid + 8][2 * t4 + 0] = s[2] * ak1;
                sm.s_s_part[warp][gid + 8][2 * t4 + 1] = s[3] * ak1;
                __syncthreads();

                {
                    const float dot_k = sm.s_dot_k[0][qh] + sm.s_dot_k[1][qh];
                    const float sc = (((sm.s_s_part[0][k_sm][qh] + sm.s_s_part[1][k_sm][qh]) +
                                       (sm.s_s_part[2][k_sm][qh] + sm.s_s_part[3][k_sm][qh])) +
                                      dot_k) *
                                     scale_log2e;
                    float mx = sc;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                    }
                    const float m_old = my_m;
                    const float m_new = fmaxf(m_old, mx);
                    const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
                    const float alpha = (m_old == -INFINITY) ? 0.0f : ex2_approx_ftz(m_old - m_ref);
                    const float p = ex2_approx_ftz(sc - m_ref);
                    float l_add = p;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
                    }
                    my_m = m_new;
                    my_l = fmaf(my_l, alpha, l_add);
                    const auto* const vc_base = static_cast<const char*>(v_cache);
                    const float av0 = bf16_bits_to_f32(__ldg(
                        reinterpret_cast<const uint16_t*>(vc_base + hb0_b * k_vb + Tag::k_bv * 256) +
                        k_sm));
                    const float av1 = bf16_bits_to_f32(__ldg(
                        reinterpret_cast<const uint16_t*>(
                            vc_base + (hb0_b + 1) * k_vb + Tag::k_bv * 256) +
                        k_sm));
                    sm.s_p[0][qh][k_sm] = __half_as_ushort(__float2half_rn(p * av0));
                    sm.s_p[1][qh][k_sm] = __half_as_ushort(__float2half_rn(p * av1));
                    if (k_sm == 0) {
                        sm.s_alpha[qh] = alpha;
                        sm.s_l_tile[qh] = l_add;
                    }
                }
                __syncthreads();

                {
                    const float a0 = sm.s_alpha[2 * t4 + 0];
                    const float a1 = sm.s_alpha[2 * t4 + 1];
#pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        o[im][0] *= a0;
                        o[im][2] *= a0;
                        o[im][1] *= a1;
                        o[im][3] *= a1;
                    }
                }
                uint32_t v0[Tag::k_bv], v1[Tag::k_bv];
                load_cptc_words<Tag::k_bv, l2::Evict::none>(v_blk, v0, v1, lane, 0ULL);
                const uint32_t uv_lane =
                    __ldg(reinterpret_cast<const uint16_t*>(a_blk + 64 + 2 * lane));
                const float mv =
                    bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(a_blk + 130)));
                const int uv_nib_sh = 4 * (gid & 3);
                const float pj0 = sm.s_l_tile[2 * t4 + 0];
                const float pj1 = sm.s_l_tile[2 * t4 + 1];
                const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2]);
                const uint32_t pb1 =
                    *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2 + 8]);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const int dt = sub_w * 4 + im;
                    uint32_t raw[4];
                    decode_cptc_slice<Tag::k_bv>(v0, v1, dt, sm.s_lut, lane, raw);
                    uint32_t av[4];
                    av[0] = movmatrix_x1(raw[0]);
                    av[1] = movmatrix_x1(raw[2]);
                    av[2] = movmatrix_x1(raw[1]);
                    av[3] = movmatrix_x1(raw[3]);
                    mma_m16n8k16_f16(o[im], av, pb0, pb1);
                    const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + (gid >> 2));
                    const uint32_t uv1_w =
                        __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * dt + 2 + (gid >> 2));
                    const float muv0 =
                        mv * static_cast<float>(static_cast<int>((uv0_w >> uv_nib_sh) & 0xFu) - 8);
                    const float muv1 =
                        mv * static_cast<float>(static_cast<int>((uv1_w >> uv_nib_sh) & 0xFu) - 8);
                    o[im][0] = fmaf(pj0, muv0, o[im][0]);
                    o[im][1] = fmaf(pj1, muv0, o[im][1]);
                    o[im][2] = fmaf(pj0, muv1, o[im][2]);
                    o[im][3] = fmaf(pj1, muv1, o[im][3]);
                }
                if (tile_idx + 1 < tile_hi) __syncthreads();
                continue;
            }
        }

        stage_tc_coop_kv_cta<Tag>(sm.s_k, sm.s_v, sm.s_tok, k_cache, v_cache, aux_cache, k_sink,
                                  v_sink, k_win, v_win, kv_heads, g, boundary, sm.s_lut, tid, warp,
                                  lane, block_table, max_pages);
        __syncthreads();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int kk = warp * 4 + k_sub;
            uint32_t ka[4];
            ldmatrix_x4(ka, sm.s_k + swizzle_chunk<k_gqa_tc_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, sm.s_q + swizzle_chunk<k_gqa_tc_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
            } else {
                mma_m16n8k16_f16(s, ka, qb[0], qb[1]);
            }
        }
        sm.s_s_part[warp][gid][2 * t4 + 0] = s[0];
        sm.s_s_part[warp][gid][2 * t4 + 1] = s[1];
        sm.s_s_part[warp][gid + 8][2 * t4 + 0] = s[2];
        sm.s_s_part[warp][gid + 8][2 * t4 + 1] = s[3];
        __syncthreads();

        {
            const bool valid = (sm.s_tok[k_sm] >= 0);
            const float sc = valid ? (((sm.s_s_part[0][k_sm][qh] + sm.s_s_part[1][k_sm][qh]) +
                                       (sm.s_s_part[2][k_sm][qh] + sm.s_s_part[3][k_sm][qh])) *
                                      scale_log2e)
                                   : -INFINITY;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            const float m_old = my_m;
            const float m_new = fmaxf(m_old, mx);
            const float m_ref = (m_new == -INFINITY) ? 0.0f : m_new;
            const float alpha = (m_old == -INFINITY) ? 0.0f : ex2_approx_ftz(m_old - m_ref);
            const float p = valid ? ex2_approx_ftz(sc - m_ref) : 0.0f;
            float l_add = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, off);
            }
            my_m = m_new;
            my_l = fmaf(my_l, alpha, l_add);
            sm.s_p[0][qh][k_sm] = __half_as_ushort(__float2half_rn(p));
            if (k_sm == 0) sm.s_alpha[qh] = alpha;
        }
        __syncthreads();

        const float a0 = sm.s_alpha[2 * t4 + 0];
        const float a1 = sm.s_alpha[2 * t4 + 1];
        const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[0][gid][t4 * 2]);
        const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm.s_p[0][gid][t4 * 2 + 8]);
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            o[im][0] *= a0;
            o[im][2] *= a0;
            o[im][1] *= a1;
            o[im][3] *= a1;
            const int dt = warp * 4 + im;
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, sm.s_v + swizzle_chunk<k_gqa_tc_dch>((lane & 7) + ((lane >> 4) << 3),
                                                         dt * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_f16(o[im], va, pb0, pb1);
        }
        if (tile_idx + 1 < tile_hi) __syncthreads();
    }

    if (k_sm == 0) {
        sm.s_m[qh] = my_m;
        sm.s_l[qh] = my_l;
    }
    __syncthreads();
    auto* const s_out = reinterpret_cast<float*>(sm.s_k);
    float* const s_out_w = s_out + warp * 8 * 64;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        s_out_w[(2 * t4 + 0) * 64 + im * 16 + gid] = o[im][0];
        s_out_w[(2 * t4 + 1) * 64 + im * 16 + gid] = o[im][1];
        s_out_w[(2 * t4 + 0) * 64 + im * 16 + gid + 8] = o[im][2];
        s_out_w[(2 * t4 + 1) * 64 + im * 16 + gid + 8] = o[im][3];
    }

    if (splits == 1) {
        __syncthreads();
        const int w0 = lane >> 4;
        const int off0 = (lane & 15) * 4;
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp * 2 + sub;
            const int q_local = q_group * 8 + r;
            if (q_local >= gqa) continue;
            const int hq = g * gqa + q_local;
            const float4 f0 = *reinterpret_cast<const float4*>(s_out + (w0 * 8 + r) * 64 + off0);
            const float4 f1 =
                *reinterpret_cast<const float4*>(s_out + ((w0 + 2) * 8 + r) * 64 + off0);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const float lv = sm.s_l[r];
            const float inv_l = lv > 0.0f ? __fdividef(1.0f, lv) : 0.0f;
            const uint16_t* const gate_ptr =
                gate != nullptr ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                                   static_cast<std::size_t>(hq) * gate_head_stride)
                                : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
            gqa_store_out<Tag::k_is_seal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        return;
    }

    __syncwarp();
    for (int r = 0; r < 8; ++r) {
        const int q_local = q_group * 8 + r;
        if (q_local >= gqa) continue;
        const int hq = g * gqa + q_local;
        const std::size_t slot = static_cast<std::size_t>(mi * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * k_gqa_d;
        if (lane < 16) {
            *reinterpret_cast<float4*>(p_row + warp * 64 + lane * 4) =
                *reinterpret_cast<const float4*>(s_out_w + r * 64 + lane * 4);
        }
        if (warp == 0 && lane == 0) {
            const float lv = sm.s_l[r];
            gqa_partial_ml_ptr(partials, m, q_heads, splits)[slot] =
                make_float2((lv > 0.0f) ? sm.s_m[r] : k_neg_init, lv);
        }
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_dm_nt, 2)
gqa_decode_tc_dense_m_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                             int gate_head_stride, int gate_row_stride,
                             const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                             const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                             const void* __restrict__ v_sink, const void* __restrict__ k_win,
                             const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                             int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                             float scale_log2e, const uint8_t* __restrict__ tree_attn_mask,
                             const int32_t* __restrict__ block_table, int max_pages,
                             float* __restrict__ partials, uint16_t* __restrict__ out) {
    using S = GqaTcDenseMSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_dm_nt);

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q_group = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int max_ctx = static_cast<int>(p0 + m);
    if constexpr (!Tag::k_is_seal) {
        if (splits >= 4 * m && max_ctx <= k_direct_short_cutoff) {
            const int mi = sp >> 2;
            const int q_pair = sp & 3;
            if (mi >= m) return;
            const int ql0 = q_group * 8 + q_pair * 2;
            const int ql1 = ql0 + 1;
            const bool act0 = (ql0 < gqa);
            const bool act1 = (ql1 < gqa);
            if (!act0 && !act1) return;
            const int hq0 = g * gqa + ql0;
            const int hq1 = g * gqa + ql1;
            float q00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float q11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (act0) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq0) * k_gqa_d;
                load_bf16x4(q + q_off + 4 * lane, q00);
                load_bf16x4(q + q_off + 128 + 4 * lane, q01);
            }
            if (act1) {
                const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + hq1) * k_gqa_d;
                load_bf16x4(q + q_off + 4 * lane, q10);
                load_bf16x4(q + q_off + 128 + 4 * lane, q11);
            }
            float a00[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a01[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a10[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a11[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mw0 = k_neg_init, lw0 = 0.0f;
            float mw1 = k_neg_init, lw1 = 0.0f;
            const int my_ctx = static_cast<int>(p0 + mi + 1);
            for (int tok = warp; tok < my_ctx; tok += k_dm_nw) {
                if (!tree_tok_visible(tok, p0, mi, tree_attn_mask)) continue;
                float k0[4], k1[4], v0[4], v1[4];
                load_gqa_kv_reg_short<Tag>(k_cache, v_cache, k_sink, v_sink, k_win, v_win, kv_heads,
                                           g, tok, lane, k0, k1, v0, v1, block_table, max_pages);
                if (act0) online_softmax_step(q00, q01, k0, k1, v0, v1, scale_log2e, mw0, lw0, a00, a01);
                if (act1) online_softmax_step(q10, q11, k0, k1, v0, v1, scale_log2e, mw1, lw1, a10, a11);
            }
            auto* const s_o0 = reinterpret_cast<float*>(smc);
            auto* const s_o1 = s_o0 + k_dm_nw * k_gqa_d;
            auto* const s_m0 = s_o1 + k_dm_nw * k_gqa_d;
            auto* const s_l0 = s_m0 + k_dm_nw;
            auto* const s_m1 = s_l0 + k_dm_nw;
            auto* const s_l1 = s_m1 + k_dm_nw;
            if (act0) {
                *reinterpret_cast<float4*>(s_o0 + warp * k_gqa_d + 4 * lane) =
                    make_float4(a00[0], a00[1], a00[2], a00[3]);
                *reinterpret_cast<float4*>(s_o0 + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(a01[0], a01[1], a01[2], a01[3]);
                if (lane == 0) {
                    s_m0[warp] = mw0;
                    s_l0[warp] = lw0;
                }
            }
            if (act1) {
                *reinterpret_cast<float4*>(s_o1 + warp * k_gqa_d + 4 * lane) =
                    make_float4(a10[0], a10[1], a10[2], a10[3]);
                *reinterpret_cast<float4*>(s_o1 + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(a11[0], a11[1], a11[2], a11[3]);
                if (lane == 0) {
                    s_m1[warp] = mw1;
                    s_l1[warp] = lw1;
                }
            }
            __syncthreads();
            if (warp == 0 && act0) {
                merge_warps_and_store<k_dm_nw, false>(s_o0, s_m0, s_l0, gate, gate_head_stride,
                                                      gate_row_stride, mi, hq0, q_heads, out, lane);
            } else if (warp == 1 && act1) {
                merge_warps_and_store<k_dm_nw, false>(s_o1, s_m1, s_l1, gate, gate_head_stride,
                                                      gate_row_stride, mi, hq1, q_heads, out, lane);
            }
            return;
        }
    }

    const int boundary = Tag::k_is_seal ? kv::seal_boundary(max_ctx) : 0;

    const int eff_splits =
        (splits == 1 || max_ctx <= 16) ? 1 : min(splits, (max_ctx + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (warp < m && lane < 8) {
            const int q_local = q_group * 8 + lane;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                const std::size_t slot =
                    static_cast<std::size_t>(warp * q_heads + hq) * splits + sp;
                gqa_partial_ml_ptr(partials, m, q_heads, splits)[slot] =
                    make_float2(k_neg_init, 0.0f);
            }
        }
        return;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);

    if (warp < m) {
        uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;
        for (int r = 0; r < 8; ++r) {
            gqa_tc_stage_q_row<Tag>(s_q_w, r, q_group * 8 + r, gqa, g, warp, q_heads, q, lane);
        }
    }
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int chunk = (((max_ctx + eff_splits - 1) / eff_splits) + 15) & ~15;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < max_ctx) ? (s_lo + chunk) : max_ctx;
    const int my_ctx = static_cast<int>(p0 + warp + 1);
    const int my_lim = s_hi < my_ctx ? s_hi : my_ctx;
    const uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int t0 = s_lo; t0 < s_hi; t0 += k_dm_tile) {
        stage_tc_dense_kv_cta<Tag, false>(s_k, k_cache, aux_cache, k_sink, k_win, kv_heads, g, t0,
                                          s_hi, boundary, s_lut, tid, warp, lane, block_table,
                                          max_pages);
        if constexpr (!Tag::k_is_seal) {
            stage_tc_dense_kv_cta<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                             t0, s_hi, boundary, s_lut, tid, warp, lane,
                                             block_table, max_pages);
            if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                cp_async_commit();
                cp_async_wait<0>();
            }
        }
        __syncthreads();

        const bool active_tile = (warp < m && t0 < my_lim);
        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        if (active_tile) {
            float s[4];
            gqa_tc_qk_score<Tag>(s_k, s_q_w, lane, s);
            const bool v0 =
                (t0 + gid) < my_lim && tree_tok_visible(t0 + gid, p0, warp, tree_attn_mask);
            const bool v1 =
                (t0 + gid + 8) < my_lim && tree_tok_visible(t0 + gid + 8, p0, warp, tree_attn_mask);
            gqa_tc_softmax_step(s, v0, v1, scale_log2e, m0, m1, l0, l1, o, pb0, pb1);
        }

        if constexpr (Tag::k_is_seal) {
            __syncthreads();
            stage_tc_dense_kv_cta<Tag, true>(s_v, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                             t0, s_hi, boundary, s_lut, tid, warp, lane,
                                             block_table, max_pages);
            __syncthreads();
        }

        if (active_tile) gqa_tc_accum_v<false>(s_v, pb0, pb1, lane, o);
        if (t0 + k_dm_tile < s_hi) __syncthreads();
    }

    if (warp < m) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);
    }
    __syncthreads();
    if (warp >= m) return;

    float* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 2 * k_gqa_d;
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

        const float m_pair[2] = {__shfl_sync(0xFFFFFFFFu, m0, pair),
                                 __shfl_sync(0xFFFFFFFFu, m1, pair)};
        const float l_pair[2] = {__shfl_sync(0xFFFFFFFFu, l0, pair),
                                 __shfl_sync(0xFFFFFFFFu, l1, pair)};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = pair * 2 + sub;
            const int q_local = q_group * 8 + r;
            if (q_local >= gqa) continue;
            const float* const row_o = s_out_w + sub * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(row_o + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(row_o + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            gqa_emit_out_or_partial<Tag::k_is_seal>(splits, sp, warp, g * gqa + q_local, q_heads,
                                                    m, gate, gate_head_stride, gate_row_stride,
                                                    partials, out, o0, o1, m_pair[sub],
                                                    l_pair[sub], lane);
        }
        __syncwarp();
    }
}

}  // namespace

void launch_gqa_decode_tc_dense_m(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                                  float scale_log2e, cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(q_groups));
    dispatch_gqa_format(args.format, [&](auto tag) {
        using Tag = decltype(tag);
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaTcDenseMSmem<Tag::k_is_seal>::k_bytes);
        gqa_decode_tc_dense_m_kernel<Tag><<<grid, k_dm_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, scale_log2e, args.tree_attn_mask, args.block_table,
            args.max_pages, static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    });
}

void launch_gqa_decode_tc_coop(const GqaDecode& args, int splits, int gate_hs, int gate_rs,
                               float scale_log2e, cudaStream_t stream) {
    const int q_groups = (args.shape.gqa() + 7) / 8;
    const dim3 grid(static_cast<unsigned>(args.m * q_groups),
                    static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>(splits));
    dispatch_gqa_format(args.format, [&](auto tag) {
        using Tag = decltype(tag);
        set_smem_carveout_once(gqa_decode_tc_coop_kernel<Tag>);
        gqa_decode_tc_coop_kernel<Tag><<<grid, k_tc_nt, 0, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio,
            scale_log2e, args.tree_attn_mask, args.block_table, args.max_pages,
            static_cast<float*>(args.scratch), static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::attn::detail
