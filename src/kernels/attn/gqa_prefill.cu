#include "kernels/attn/gqa_prefill_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, Tag::k_is_seal ? 1 : 2)
gqa_prefill_dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                            int gate_head_stride, int gate_row_stride,
                            const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                            const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                            const void* __restrict__ v_sink, const void* __restrict__ k_win,
                            const void* __restrict__ v_win, int q_heads, int kv_heads,
                            int dense_tokens, int pos0, const int64_t* pos_dev, int kv_len,
                            float scale_log2e, uint16_t* __restrict__ out) {
    using S = GqaDenseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_pf_nt);

    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int rows = dense_tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_pf_br;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);

    if constexpr (RotateQOut) {
        for (int rr = 0; rr < 16; ++rr) {
            const int r = warp * 16 + rr;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const std::size_t q_off = (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
            stage_seal_q_row(s_q, r, q + q_off, lane);
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int u = 0; u < (k_pf_br * k_pf_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int r = id >> 5;
            const int c = id & 31;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, c),
                       q + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d + c * 8);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int p0 = (pos_dev != nullptr) ? static_cast<int>(*pos_dev) : pos0;
    const int kvl = (pos_dev != nullptr) ? (p0 + dense_tokens) : kv_len;
    const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
    const int kv_cta_end = min(p0 + row_hi / gqa + 1, kvl);
    const int qpos_cta_min = p0 + r0 / gqa;
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(kvl) : 0;

    int qpos[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
        qpos[r] = p0 + row_idx / gqa;
    }

    // Keep Q in SMEM so O[32][4] (128 regs) fits within 255 regs/thread with 0 spills at D=256.
    float o[k_gqa_d / 8][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

#pragma unroll 1
    for (int j0 = 0; j0 < kv_cta_end; j0 += k_pf_bc) {
        stage_dense_kv_tile<Tag, false>(s_kv, k_cache, aux_cache, k_sink, k_win, kv_heads, g, j0,
                                        kv_cta_end, boundary, s_lut, tid, warp, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncthreads();

        float sc[k_pf_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q + swizzle_chunk<k_pf_dch>(warp * 16 + (lane & 15),
                                                          kk * 2 + (lane >> 4)));
            uint32_t kb[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_pf_dch>(
                                               np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
            }
        }
        __syncthreads();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }

        float rmax[2] = {m[0], m[1]};
        const bool need_mask = (j0 + k_pf_bc - 1 > qpos_cta_min) || (j0 + k_pf_bc > kvl);
        if (!need_mask) {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sc[nt][e] * scale_log2e;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e >> 1;
                    const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
                    const bool ok = (k_tok <= qpos[r]) && (k_tok < kvl);
                    const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[r] = fmaxf(rmax[r], x);
                }
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[k_pf_bc / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
            const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
            const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
            const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
            const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
            const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
            const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
            const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
            const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_gqa_d / 16; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, s_kv + swizzle_chunk<k_pf_dch>(
                                   kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   dp * 2 + (lane >> 4)));
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    float inv_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        inv_l[r] = l[r] > 0.0f ? __fdividef(1.0f, l[r]) : 0.0f;
    }

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
        }
        __syncwarp();
        for (int rr = 0; rr < 8; ++rr) {
            const int row_idx = r0 + warp * 16 + r * 8 + rr;
            if (row_idx >= rows) break;
            const float inv_l_row = __shfl_sync(0xFFFFFFFFu, inv_l[r], rr * 4);
            const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 4 * lane);
            const float4 f1 =
                *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                       static_cast<std::size_t>(h) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal>
void run_gqa_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                     float scale_log2e, cudaStream_t stream) {
    const int gqa = args.shape.gqa();
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const int dense_tokens =
        args.pos_dev != nullptr
            ? (has_sparse ? 0 : args.tokens)
            : (has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens);
    const int sparse_tokens = args.tokens - dense_tokens;

    if (dense_tokens > 0) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaDenseSmem<Tag::k_is_seal>::k_bytes);
        set_dynamic_smem_once(gqa_prefill_dense_tc_kernel<Tag, RotateQOut>, k_smem, true);
        const int rows = dense_tokens * gqa;
        const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                        static_cast<unsigned>(args.shape.kv_heads));
        gqa_prefill_dense_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, args.pos_dev, kv_len, scale_log2e, static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    }

    if (sparse_tokens > 0) {
        launch_gqa_prefill_sparse(args, RotateQOut, dense_tokens, sparse_tokens, kv_len, gate_hs,
                                  gate_rs, scale_log2e, stream);
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_prefill_paged_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                         int gate_head_stride, int gate_row_stride,
                         const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                         const void* __restrict__ aux_cache, int64_t k_page_stride,
                         int64_t v_page_stride, int64_t aux_page_stride,
                         const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                         const void* __restrict__ k_win, const void* __restrict__ v_win,
                         const int32_t* __restrict__ block_table, int max_pages, int q_heads,
                         int kv_heads, int tokens, int pos0, int kv_len,
                         const int32_t* __restrict__ selected_blocks, int top_blocks,
                         int compress_ratio, float scale_log2e, uint16_t* __restrict__ out) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* const s_lut =
        Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_gqa_nt);

    const int t = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q_group = static_cast<int>(blockIdx.z);
    if (t >= tokens || g >= kv_heads) return;

    const int gqa = q_heads / kv_heads;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const int ctx_len = min(pos0 + t + 1, kv_len);
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(kv_len) : 0;
    const int n_pool_blocks = ctx_len / compress_ratio;
    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && n_pool_blocks > top_blocks);
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const int64_t q_off = (static_cast<int64_t>(t) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<int64_t>(t) * top_blocks) : nullptr;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = 0; base < total_slots; base += k_gqa_tile) {
        const int n_raw = (total_slots - base < k_gqa_tile) ? (total_slots - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (u < sel_tokens) {
                        const int blk_id = sel_row[u / compress_ratio];
                        if (blk_id >= 0 && blk_id < n_pool_blocks) {
                            tok = blk_id * compress_ratio + (u % compress_ratio);
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= 0 && tok < ctx_len) s_toks[cnt++] = tok;
                }
                while (cnt < k_gqa_tile) s_toks[cnt++] = -1;
            }
            __syncthreads();
            n_tile = 0;
            while (n_tile < n_raw && s_toks[n_tile] >= 0) ++n_tile;
        } else {
            if (tid < n_raw) s_toks[tid] = base + tid;
            __syncthreads();
        }

        if (n_tile > 0) {
            if (warp < n_tile) {
                const int tok = s_toks[warp];
                float k0[4], k1[4], v0[4], v1[4];
                if constexpr (Tag::k_kind == GqaKvKind::bf16) {
                    const int lp = tok >> 4;
                    const int phys = (lp >= 0 && lp < max_pages) ? block_table[lp] : 0;
                    const int64_t sub_off =
                        (static_cast<int64_t>(tok & 15) * kv_heads + g) * k_gqa_d;
                    const auto* const kc = reinterpret_cast<const uint16_t*>(
                        static_cast<const char*>(k_cache) + static_cast<int64_t>(phys) * k_page_stride) + sub_off;
                    const auto* const vc = reinterpret_cast<const uint16_t*>(
                        static_cast<const char*>(v_cache) + static_cast<int64_t>(phys) * v_page_stride) + sub_off;
                    load_bf16x4(kc + 4 * lane, k0);
                    load_bf16x4(kc + 128 + 4 * lane, k1);
                    load_bf16x4(vc + 4 * lane, v0);
                    load_bf16x4(vc + 128 + 4 * lane, v1);
                } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
                    const int lp = tok >> 4;
                    const int phys = (lp >= 0 && lp < max_pages) ? block_table[lp] : 0;
                    const int64_t sub_off =
                        (static_cast<int64_t>(tok & 15) * kv_heads + g) * k_gqa_d;
                    const auto* const kc = reinterpret_cast<const uint8_t*>(
                        static_cast<const char*>(k_cache) + static_cast<int64_t>(phys) * k_page_stride) + sub_off;
                    const auto* const vc = reinterpret_cast<const uint8_t*>(
                        static_cast<const char*>(v_cache) + static_cast<int64_t>(phys) * v_page_stride) + sub_off;
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
                    fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
                } else {
                    if (tok < k_seal_sink) {
                        const int64_t off = (static_cast<int64_t>(g) * k_seal_sink + tok) * k_gqa_d;
                        const auto* const ks = static_cast<const uint16_t*>(k_sink) + off;
                        const auto* const vs = static_cast<const uint16_t*>(v_sink) + off;
                        load_bf16x4(ks + 4 * lane, k0);
                        load_bf16x4(ks + 128 + 4 * lane, k1);
                        load_bf16x4(vs + 4 * lane, v0);
                        load_bf16x4(vs + 128 + 4 * lane, v1);
                    } else if (tok >= boundary) {
                        const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
                        const int64_t off = (static_cast<int64_t>(g) * k_seal_ring + rslot) * k_gqa_d;
                        const auto* const kw = static_cast<const uint16_t*>(k_win) + off;
                        const auto* const vw = static_cast<const uint16_t*>(v_win) + off;
                        load_bf16x4(kw + 4 * lane, k0);
                        load_bf16x4(kw + 128 + 4 * lane, k1);
                        load_bf16x4(vw + 4 * lane, v0);
                        load_bf16x4(vw + 128 + 4 * lane, v1);
                    } else {
                        constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
                        constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
                        const int lp = tok >> 4;
                        const int phys = (lp >= 0 && lp < max_pages) ? block_table[lp] : 0;
                        const int slot = tok & 15;
                        const int64_t hb0 = static_cast<int64_t>(g) * k_gqa_halves;
                        const int64_t hb1 = hb0 + 1;
                        const auto* const kc = static_cast<const char*>(k_cache) +
                                               static_cast<int64_t>(phys) * k_page_stride;
                        const auto* const vc = static_cast<const char*>(v_cache) +
                                               static_cast<int64_t>(phys) * v_page_stride;
                        const auto* const ac = static_cast<const char*>(aux_cache) +
                                               static_cast<int64_t>(phys) * aux_page_stride;
                        decode_seal_half_token<Tag::k_bk>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes,
                                                          0, slot, s_lut, lane, k0);
                        decode_seal_half_token<Tag::k_bk>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes,
                                                          0, slot, s_lut, lane, k1);
                        decode_seal_half_token<Tag::k_bv>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes,
                                                          1, slot, s_lut, lane, v0);
                        decode_seal_half_token<Tag::k_bv>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes,
                                                          1, slot, s_lut, lane, v1);
                    }
                }
                *reinterpret_cast<float4*>(s_k + warp * k_gqa_d + 4 * lane) =
                    make_float4(k0[0], k0[1], k0[2], k0[3]);
                *reinterpret_cast<float4*>(s_k + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(k1[0], k1[1], k1[2], k1[3]);
                *reinterpret_cast<float4*>(s_v + warp * k_gqa_d + 4 * lane) =
                    make_float4(v0[0], v0[1], v0[2], v0[3]);
                *reinterpret_cast<float4*>(s_v + warp * k_gqa_d + 128 + 4 * lane) =
                    make_float4(v1[0], v1[1], v1[2], v1[3]);
            }
            __syncthreads();
            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<int64_t>(t) * gate_row_stride +
                   static_cast<int64_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr = out + (static_cast<int64_t>(t) * q_heads + hq) * k_gqa_d;
        gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane);
    }
}

void run_gqa_prefill_paged(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                           float scale_log2e, cudaStream_t stream) {
    SEPPIA_CHECK(args.max_pages > 0, "gqa_prefill: max_pages must be > 0 when block_table is set");
    const int64_t ks =
        args.k_page_stride_bytes > 0
            ? args.k_page_stride_bytes
            : (args.format == kv::Format::bf16
                   ? static_cast<int64_t>(k_kv_page_tokens) * args.shape.kv_heads * args.shape.head_dim * 2
                   : (args.format == kv::Format::fp8
                          ? static_cast<int64_t>(k_kv_page_tokens) * args.shape.kv_heads * args.shape.head_dim
                          : static_cast<int64_t>(args.shape.kv_heads) *
                                static_cast<int64_t>(gqa_seal_k_block_bytes(args.format, args.shape.head_dim))));
    const int64_t vs =
        args.v_page_stride_bytes > 0
            ? args.v_page_stride_bytes
            : (args.format == kv::Format::bf16
                   ? static_cast<int64_t>(k_kv_page_tokens) * args.shape.kv_heads * args.shape.head_dim * 2
                   : (args.format == kv::Format::fp8
                          ? static_cast<int64_t>(k_kv_page_tokens) * args.shape.kv_heads * args.shape.head_dim
                          : static_cast<int64_t>(args.shape.kv_heads) *
                                static_cast<int64_t>(gqa_seal_v_block_bytes(args.format, args.shape.head_dim))));
    const int64_t as =
        args.aux_page_stride_bytes > 0
            ? args.aux_page_stride_bytes
            : static_cast<int64_t>(args.shape.kv_heads) *
                  static_cast<int64_t>(gqa_seal_aux_block_bytes(args.shape.head_dim));
    const int q_groups = math::ceil_div(args.shape.gqa(), k_gqa_nw);
    const dim3 grid(static_cast<unsigned>(args.tokens),
                    static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>(q_groups));
    dispatch_gqa_format(args.format, [&](auto tag) {
        using Tag = decltype(tag);
        constexpr std::size_t smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        auto fn = gqa_prefill_paged_kernel<Tag>;
        set_dynamic_smem_once(fn, smem);
        fn<<<grid, k_gqa_nt, smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, ks, vs, as, args.k_sink,
            args.v_sink, args.k_win, args.v_win, args.block_table, args.max_pages,
            args.shape.q_heads, args.shape.kv_heads, args.tokens, args.pos0, kv_len,
            args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
            static_cast<uint16_t*>(args.out));
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace

namespace detail {

void launch_gqa_prefill_bf16_rot(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                 float scale_log2e, cudaStream_t stream) {
    run_gqa_prefill<GqaFmtTag<GqaKvKind::bf16>, true>(args, kv_len, gate_hs, gate_rs, scale_log2e,
                                                      stream);
}

}  // namespace detail

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape) noexcept {
    if (!kv::is_sealed(format) || kv_len <= 0 || kv_len > k_gqa_prefill_unpack_max_kv ||
        shape.kv_heads <= 0 || shape.head_dim != k_gqa_head_dim) {
        return 0;
    }
    return std::size_t{2} * static_cast<std::size_t>(kv_len) *
           static_cast<std::size_t>(shape.kv_heads) * k_gqa_head_dim * sizeof(uint16_t);
}

void gqa_prefill(const GqaPrefill& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_prefill: invalid shape");
    SEPPIA_CHECK(args.pos0 >= 0, "gqa_prefill: negative pos0");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_prefill: null q/out");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_prefill: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_prefill: null kv cache");
    }

    if (args.selected_blocks != nullptr && args.top_blocks > 0) {
        SEPPIA_CHECK(args.compress_ratio > 0 &&
                         args.budget_tokens >= args.top_blocks * args.compress_ratio,
                     "gqa_prefill: invalid sparse QSA parameters");
    }
    const int kv_len = args.kv_len > 0 ? args.kv_len : (args.pos0 + args.tokens);
    SEPPIA_CHECK(kv_len >= args.pos0 + args.tokens, "gqa_prefill: kv_len < pos0 + tokens");
    if (kv::is_sealed(args.format) && kv_len > k_seal_sink + k_seal_ring) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                         args.aux_cache != nullptr,
                     "gqa_prefill: null seal cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    auto s = static_cast<cudaStream_t>(stream);
    if (args.block_table != nullptr) {
        run_gqa_prefill_paged(args, kv_len, gate_hs, gate_rs, scale_log2e, s);
        return;
    }
    if (kv::is_sealed(args.format) && args.pos_dev == nullptr &&
        try_gqa_prefill_seal_unpack(args, kv_len, gate_hs, gate_rs, scale_log2e, s)) {
        return;
    }
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs, scale_log2e, s);
    });
}

}  // namespace seppia::kernels::attn
