#include "kernels/attn/gqa_common.cuh"
#include "kernels/attn/gqa_decode_device.cuh"
#include "kernels/common/q8_emit.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

template <class Tag>
__device__ __forceinline__ void stage_paged_q_row(uint16_t* s_q, int r, int q_local, int gqa, int g,
                                                  int row_idx, int q_heads,
                                                  const uint16_t* __restrict__ q, int lane) {
    if (q_local >= gqa) {
        gqa_tc_store_zero_row(s_q, r, lane);
        return;
    }
    const int hq = g * gqa + q_local;
    const int64_t q_off = (static_cast<int64_t>(row_idx) * q_heads + hq) * k_gqa_d;
    if constexpr (Tag::k_is_seal) {
        float q0[4], q1[4];
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        rotate_seal(q0, lane);
        rotate_seal(q1, lane);
        gqa_tc_store_f32x8_f16(s_q, r, q0, q1, lane);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8 || Tag::k_kind == GqaKvKind::int8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(q + q_off + 8 * lane);
        gqa_tc_store_bf16x8_as_f16(s_q, r, lane, raw);
    } else {
        *reinterpret_cast<uint4*>(s_q + swizzle_chunk<k_gqa_tc_dch>(r, lane)) =
            *reinterpret_cast<const uint4*>(q + q_off + 8 * lane);
    }
}

template <class Tag>
__device__ __forceinline__ void stage_tc_coop_kv_paged_cta(
    uint16_t* s_k, uint16_t* s_v, const int* __restrict__ s_tok, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const void* __restrict__ aux_cache, int64_t k_page_stride,
    int64_t v_page_stride, int64_t aux_page_stride, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win, const void* __restrict__ v_win,
    const uint16_t* __restrict__ seal_stash, const int32_t* __restrict__ bt, int max_pages,
    int kv_heads, int g, int pos0, int row0, int boundary, const uint16_t* s_lut, int tid, int warp,
    int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)aux_page_stride;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * 16; idx += k_tc_nt) {
            const int row = idx >> 4;
            const int c = idx & 15;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                const int lp = tok >> 4;
                const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int sub = tok & 15;
                const int64_t sub_off = (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d + c * 16;
                const auto* const kc =
                    reinterpret_cast<const uint8_t*>(static_cast<const char*>(k_cache) +
                                                     static_cast<int64_t>(phys_page) * k_page_stride) +
                    sub_off;
                const auto* const vc =
                    reinterpret_cast<const uint8_t*>(static_cast<const char*>(v_cache) +
                                                     static_cast<int64_t>(phys_page) * v_page_stride) +
                    sub_off;
                rk = *reinterpret_cast<const uint4*>(kc);
                rv = *reinterpret_cast<const uint4*>(vc);
            }
            gqa_tc_store_fp8x16_f16(s_k, row, c, rk);
            gqa_tc_store_fp8x16_f16(s_v, row, c, rv);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
#pragma unroll
        for (int idx = tid; idx < k_tc_tile * 16; idx += k_tc_nt) {
            const int row = idx >> 4;
            const int c = idx & 15;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sk = 0u;
            uint16_t sv = 0u;
            if (tok >= 0) {
                const int lp = tok >> 4;
                const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int sub = tok & 15;
                const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
                const int64_t sub_off = sub_tok_h * k_gqa_d + c * 16;
                const auto* const kc =
                    reinterpret_cast<const uint8_t*>(static_cast<const char*>(k_cache) +
                                                     static_cast<int64_t>(phys_page) * k_page_stride) +
                    sub_off;
                const auto* const vc =
                    reinterpret_cast<const uint8_t*>(static_cast<const char*>(v_cache) +
                                                     static_cast<int64_t>(phys_page) * v_page_stride) +
                    sub_off;
                const auto* const ac =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(aux_cache) +
                                                      static_cast<int64_t>(phys_page) * aux_page_stride) +
                    sub_tok_h * (2 * k_gqa_i8_groups) + (c >> 1);
                rk = *reinterpret_cast<const uint4*>(kc);
                rv = *reinterpret_cast<const uint4*>(vc);
                sk = *ac;
                sv = *(ac + k_gqa_i8_groups);
            }
            gqa_tc_store_i8x16_f16(s_k, row, c, rk, sk);
            gqa_tc_store_i8x16_f16(s_v, row, c, rv, sv);
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)aux_page_stride;
        (void)k_sink;
        (void)v_sink;
        (void)k_win;
        (void)v_win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)tid;
        const int row_base = warp * 4;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            uint4 rk = make_uint4(0u, 0u, 0u, 0u);
            uint4 rv = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                const int lp = tok >> 4;
                const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int sub = tok & 15;
                const int64_t sub_off =
                    (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d + lane * 8;
                const auto* const kc =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(k_cache) +
                                                      static_cast<int64_t>(phys_page) * k_page_stride) +
                    sub_off;
                const auto* const vc =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(v_cache) +
                                                      static_cast<int64_t>(phys_page) * v_page_stride) +
                    sub_off;
                rk = *reinterpret_cast<const uint4*>(kc);
                rv = *reinterpret_cast<const uint4*>(vc);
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
                const int lp = t0 >> 4;
                const int phys_bi = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int slot0 = t0 & 15;
                const int64_t hb0 = static_cast<int64_t>(g) * k_gqa_halves;
                const int64_t hb1 = hb0 + 1;
                const char* const k_page =
                    static_cast<const char*>(k_cache) + static_cast<int64_t>(phys_bi) * k_page_stride;
                const char* const v_page =
                    static_cast<const char*>(v_cache) + static_cast<int64_t>(phys_bi) * v_page_stride;
                const char* const a_page = static_cast<const char*>(aux_cache) +
                                           static_cast<int64_t>(phys_bi) * aux_page_stride;
                const char* const k0 = k_page + hb0 * k_blk_bytes;
                const char* const k1 = k_page + hb1 * k_blk_bytes;
                const char* const v0 = v_page + hb0 * k_blk_bytes;
                const char* const v1 = v_page + hb1 * k_blk_bytes;
                const char* const a0 = a_page + hb0 * k_seal_aux_bytes;
                const char* const a1 = a_page + hb1 * k_seal_aux_bytes;
                const uint32_t wk0 = *(reinterpret_cast<const uint32_t*>(k0 + slot0 * 32) + lane);
                const uint32_t wk1 = *(reinterpret_cast<const uint32_t*>(k1 + slot0 * 32) + lane);
                stage_tc_coop_seal2_quad_kv(s_k, k0, k1, a0, a1, 0, slot0, row_base, wk0, wk1,
                                            s_lut, lane);
                const uint32_t wv0 = *(reinterpret_cast<const uint32_t*>(v0 + slot0 * 32) + lane);
                const uint32_t wv1 = *(reinterpret_cast<const uint32_t*>(v1 + slot0 * 32) + lane);
                stage_tc_coop_seal2_quad_kv(s_v, v0, v1, a0, a1, 1, slot0, row_base, wv0, wv1,
                                            s_lut, lane);
                return;
            }
        }
        constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
        constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            const int tok = s_tok[row];
            if (tok < 0) {
                gqa_tc_store_zero_row(s_k, row, lane);
                gqa_tc_store_zero_row(s_v, row, lane);
            } else if (seal_stash != nullptr && tok >= pos0) {
                const int64_t srow = static_cast<int64_t>(row0 + (tok - pos0));
                const auto* const ks = seal_stash + ((srow * 2 + 0) * kv_heads + g) * k_gqa_d;
                const auto* const vs = seal_stash + ((srow * 2 + 1) * kv_heads + g) * k_gqa_d;
                const uint4 rk = *reinterpret_cast<const uint4*>(ks + 8 * lane);
                const uint4 rv = *reinterpret_cast<const uint4*>(vs + 8 * lane);
                gqa_tc_store_bf16x8_as_f16(s_k, row, lane, rk);
                gqa_tc_store_bf16x8_as_f16(s_v, row, lane, rv);
            } else if (tok < k_seal_sink || tok >= boundary) {
                const bool is_sink = tok < k_seal_sink;
                const int64_t base =
                    is_sink ? (static_cast<int64_t>(g) * k_seal_sink + tok) * k_gqa_d
                            : (static_cast<int64_t>(g) * k_seal_ring +
                               ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                                  k_gqa_d;
                const auto* const ks = static_cast<const uint16_t*>(is_sink ? k_sink : k_win) + base;
                const auto* const vs = static_cast<const uint16_t*>(is_sink ? v_sink : v_win) + base;
                const uint4 rk = *reinterpret_cast<const uint4*>(ks + 8 * lane);
                const uint4 rv = *reinterpret_cast<const uint4*>(vs + 8 * lane);
                gqa_tc_store_bf16x8_as_f16(s_k, row, lane, rk);
                gqa_tc_store_bf16x8_as_f16(s_v, row, lane, rv);
            } else {
                const int lp = tok >> 4;
                const int phys_bi = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int slot = tok & 15;
                const int64_t hb0 = static_cast<int64_t>(g) * k_gqa_halves;
                const int64_t hb1 = hb0 + 1;
                const char* const k_page =
                    static_cast<const char*>(k_cache) + static_cast<int64_t>(phys_bi) * k_page_stride;
                const char* const v_page =
                    static_cast<const char*>(v_cache) + static_cast<int64_t>(phys_bi) * v_page_stride;
                const char* const a_page = static_cast<const char*>(aux_cache) +
                                           static_cast<int64_t>(phys_bi) * aux_page_stride;
                float x0[4], x1[4];
                decode_seal_half_token<Tag::k_bk>(k_page + hb0 * k_kb, a_page + hb0 * k_seal_aux_bytes,
                                                  0, slot, s_lut, lane, x0);
                decode_seal_half_token<Tag::k_bk>(k_page + hb1 * k_kb, a_page + hb1 * k_seal_aux_bytes,
                                                  0, slot, s_lut, lane, x1);
                gqa_tc_store_f32x8_f16(s_k, row, x0, x1, lane);
                decode_seal_half_token<Tag::k_bv>(v_page + hb0 * k_vb, a_page + hb0 * k_seal_aux_bytes,
                                                  1, slot, s_lut, lane, x0);
                decode_seal_half_token<Tag::k_bv>(v_page + hb1 * k_vb, a_page + hb1 * k_seal_aux_bytes,
                                                  1, slot, s_lut, lane, x1);
                gqa_tc_store_f32x8_f16(s_v, row, x0, x1, lane);
            }
        }
    }
}

__device__ __forceinline__ int find_slot_for_row(const SlotInput* __restrict__ slots,
                                                 int bucket_slots, int row_idx) {
    for (int b = 0; b < bucket_slots; ++b) {
        const SlotInput s = slots[b];
        if (s.slot_id >= 0 && row_idx >= s.offset_rows &&
            row_idx <= s.offset_rows + s.draft_tokens) {
            return b;
        }
    }
    return -1;
}

template <class Tag>
__global__ void __launch_bounds__(k_tc_nt, Tag::k_is_seal ? 3 : 4)
gqa_decode_paged_tc_kernel(GqaDecodePaged args, int splits, float scale_log2e, float* partials,
                           uint32_t zero_opaque) {
    __shared__ __align__(128) GqaTcCoopSmem<Tag::k_is_seal> sm;
    __shared__ int s_meta[6];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    if constexpr (Tag::k_is_seal) fill_seal_lut(sm.s_lut, tid, k_tc_nt);

    pdl_wait_fenced(zero_opaque);

    const int q_heads = args.shape.q_heads;
    const int kv_heads = args.shape.kv_heads;
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int item = static_cast<int>(blockIdx.x);
    const int row_idx = item / q_groups;
    const int q_group = item % q_groups;
    const int g = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);

    if (tid == 0) {
        int b = -1;
        if (!args.read_only_verify && args.max_rows == args.bucket_slots &&
            row_idx < args.bucket_slots) {
            b = row_idx;
        } else {
            b = find_slot_for_row(args.slots_dev, args.bucket_slots, row_idx);
        }
        if (b >= 0) {
            const SlotInput s = args.slots_dev[b];
            const int dt_i = row_idx - s.offset_rows;
            s_meta[0] = s.slot_id;
            s_meta[1] = s.seq_tokens;
            s_meta[2] = s.offset_rows;
            s_meta[3] = dt_i;
            s_meta[4] = 1 + s.draft_tokens;
            s_meta[5] = (args.slot_trees != nullptr && dt_i >= 0 && dt_i < k_max_tree_nodes)
                            ? static_cast<int>(args.slot_trees[b].attn_mask[dt_i])
                            : -1;
        } else {
            s_meta[0] = -1;
            s_meta[1] = 0;
            s_meta[2] = 0;
            s_meta[3] = 0;
            s_meta[4] = 0;
            s_meta[5] = -1;
        }
    }
    __syncthreads();

    auto emit_empty_split = [&]() {
        if (splits > 1 && tid < 8) {
            const int q_local = q_group * 8 + tid;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                const std::size_t slot =
                    static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
                gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                    make_float2(k_neg_init, 0.0f);
            }
        }
        pdl_launch_dependents();
    };

    const int slot_id = s_meta[0];
    if (slot_id < 0) {
        emit_empty_split();
        return;
    }

    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int dt = s_meta[3];
    const int slot_m = s_meta[4];
    const int tree_mask = s_meta[5];
    const int ctx_len = (tree_mask >= 0) ? (pos0 + slot_m) : (pos0 + dt + 1);
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(pos0) : 0;

    const int n_pool_blocks = (args.read_only_verify ? pos0 : ctx_len) / args.compress_ratio;
    const bool is_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0 &&
                            n_pool_blocks > args.top_blocks);
    const int tail_start = n_pool_blocks * args.compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = args.top_blocks * args.compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int n_tiles = (total_slots + k_tc_tile - 1) / k_tc_tile;
    const int eff_splits = (splits <= 1 || n_tiles <= 1) ? 1 : min(splits, n_tiles);
    if (splits > 1 && sp >= eff_splits) {
        emit_empty_split();
        return;
    }

    const auto* const q_ptr = static_cast<const uint16_t*>(args.q);
    for (int step = 0; step < 2; ++step) {
        const int r = step * k_tc_nw + warp;
        stage_paged_q_row<Tag>(sm.s_q, r, q_group * 8 + r, gqa, g, row_idx, q_heads, q_ptr, lane);
    }
    __syncthreads();

    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(slot_id) * args.max_pages_per_slot;
    const void* const k_sink =
        args.k_sink_base
            ? (static_cast<const char*>(args.k_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const v_sink =
        args.v_sink_base
            ? (static_cast<const char*>(args.v_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const k_win =
        args.k_win_base
            ? (static_cast<const char*>(args.k_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const void* const v_win =
        args.v_win_base
            ? (static_cast<const char*>(args.v_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const auto* const seal_stash = static_cast<const uint16_t*>(args.seal_kv_stash);

    const int tile_lo = (sp * n_tiles) / eff_splits;
    const int tile_hi = ((sp + 1) * n_tiles) / eff_splits;
    const int32_t* const sel_row =
        is_sparse ? (args.selected_blocks + static_cast<int64_t>(row_idx) * args.top_blocks)
                  : nullptr;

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
                        const int b_ord = u / args.compress_ratio;
                        const int b_rem = u - b_ord * args.compress_ratio;
                        const int blk = sel_row[b_ord];
                        if (blk >= 0 && blk < n_pool_blocks) {
                            tok = blk * args.compress_ratio + b_rem;
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= ctx_len) tok = -1;
                } else {
                    tok = u;
                }
            }
            if (tree_mask >= 0 && tok >= pos0) {
                const int j = tok - pos0;
                if (j >= slot_m || ((tree_mask >> j) & 1) == 0) tok = -1;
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
                const int lp = tok0 >> 4;
                const int phys_bi = (lp >= 0 && lp < args.max_pages_per_slot) ? bt[lp] : 0;
                const int half = warp >> 1;
                const int sub_w = warp & 1;
                const char* const k_page = static_cast<const char*>(args.k_cache) +
                                           static_cast<int64_t>(phys_bi) * args.k_page_stride_bytes;
                const char* const v_page = static_cast<const char*>(args.v_cache) +
                                           static_cast<int64_t>(phys_bi) * args.v_page_stride_bytes;
                const char* const a_page = static_cast<const char*>(args.aux_cache) +
                                           static_cast<int64_t>(phys_bi) *
                                               args.aux_page_stride_bytes;
                const std::size_t hb0_g = static_cast<std::size_t>(g) * k_gqa_halves;
                const std::size_t hb = hb0_g + half;
                const char* const k_blk = k_page + hb * k_kb;
                const char* const v_blk = v_page + hb * k_vb;
                const char* const a_blk = a_page + hb * k_seal_aux_bytes;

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
                    const float av0 = bf16_bits_to_f32(
                        *(reinterpret_cast<const uint16_t*>(v_page + hb0_g * k_vb + Tag::k_bv * 256) +
                          k_sm));
                    const float av1 = bf16_bits_to_f32(
                        *(reinterpret_cast<const uint16_t*>(
                              v_page + (hb0_g + 1) * k_vb + Tag::k_bv * 256) +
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
                const uint32_t uv_lane = *reinterpret_cast<const uint16_t*>(a_blk + 64 + 2 * lane);
                const float mv =
                    bf16_bits_to_f32(*reinterpret_cast<const uint16_t*>(a_blk + 130));
                const int uv_nib_sh = 4 * (gid & 3);
                const float pj0 = sm.s_l_tile[2 * t4 + 0];
                const float pj1 = sm.s_l_tile[2 * t4 + 1];
                const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2]);
                const uint32_t pb1 =
                    *reinterpret_cast<const uint32_t*>(&sm.s_p[half][gid][t4 * 2 + 8]);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const int d_t = sub_w * 4 + im;
                    uint32_t raw[4];
                    decode_cptc_slice<Tag::k_bv>(v0, v1, d_t, sm.s_lut, lane, raw);
                    uint32_t av[4];
                    av[0] = movmatrix_x1(raw[0]);
                    av[1] = movmatrix_x1(raw[2]);
                    av[2] = movmatrix_x1(raw[1]);
                    av[3] = movmatrix_x1(raw[3]);
                    mma_m16n8k16_f16(o[im], av, pb0, pb1);
                    const uint32_t uv0_w = __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * d_t + (gid >> 2));
                    const uint32_t uv1_w =
                        __shfl_sync(0xFFFFFFFFu, uv_lane, 4 * d_t + 2 + (gid >> 2));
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

        stage_tc_coop_kv_paged_cta<Tag>(
            sm.s_k, sm.s_v, sm.s_tok, args.k_cache, args.v_cache, args.aux_cache,
            args.k_page_stride_bytes, args.v_page_stride_bytes, args.aux_page_stride_bytes, k_sink,
            v_sink, k_win, v_win, seal_stash, bt, args.max_pages_per_slot, kv_heads, g, pos0, row0,
            boundary, sm.s_lut, tid, warp, lane);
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
            const int d_t = warp * 4 + im;
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, sm.s_v + swizzle_chunk<k_gqa_tc_dch>((lane & 7) + ((lane >> 4) << 3),
                                                         d_t * 2 + ((lane >> 3) & 1)));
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
        const auto* const gate = static_cast<const uint16_t*>(args.gate);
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
                gate != nullptr ? (gate + static_cast<int64_t>(row_idx) * args.gate_row_stride +
                                   static_cast<int64_t>(hq) * args.gate_head_stride)
                                : nullptr;
            auto* const out_ptr =
                static_cast<uint16_t*>(args.out) +
                (static_cast<int64_t>(row_idx) * q_heads + hq) * k_gqa_d;
            gqa_store_out<Tag::k_is_seal>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
        }
        pdl_launch_dependents();
        return;
    }

    __syncwarp();
    for (int r = 0; r < 8; ++r) {
        const int q_local = q_group * 8 + r;
        if (q_local >= gqa) continue;
        const int hq = g * gqa + q_local;
        const std::size_t slot = static_cast<std::size_t>(row_idx * q_heads + hq) * splits + sp;
        float* const p_row = partials + slot * k_gqa_d;
        if (lane < 16) {
            *reinterpret_cast<float4*>(p_row + warp * 64 + lane * 4) =
                *reinterpret_cast<const float4*>(s_out_w + r * 64 + lane * 4);
        }
        if (warp == 0 && lane == 0) {
            const float lv = sm.s_l[r];
            gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                make_float2((lv > 0.0f) ? sm.s_m[r] : k_neg_init, lv);
        }
    }
    pdl_launch_dependents();
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_tc_dense_kv_paged_cta(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    int64_t page_stride, int64_t aux_page_stride, const void* __restrict__ sink,
    const void* __restrict__ win, const uint16_t* __restrict__ seal_stash,
    const int32_t* __restrict__ bt, int max_pages, int kv_heads, int g, int t0, int s_hi, int pos0,
    int row0, int boundary, const uint16_t* s_lut, int tid, int warp, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)aux_page_stride;
        (void)sink;
        (void)win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
#pragma unroll
        for (int u = 0; u < (k_dm_tile * k_gqa_tc_dch) / k_dm_nt; ++u) {
            const int id = tid + u * k_dm_nt;
            const int row = id >> 5;
            const int c = id & 31;
            const int tok = t0 + row;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tok < s_hi) {
                const int lp = tok >> 4;
                const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int sub = tok & 15;
                const int64_t sub_off =
                    (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d + c * 8;
                const auto* const src =
                    reinterpret_cast<const uint16_t*>(static_cast<const char*>(cache) +
                                                      static_cast<int64_t>(phys_page) * page_stride) +
                    sub_off;
                raw = *reinterpret_cast<const uint4*>(src);
            }
            if constexpr (IsV) {
                gqa_tc_store_bf16x8_as_f16(dst, row, c, raw);
            } else {
                *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_gqa_tc_dch>(row, c)) = raw;
            }
        }
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)aux_page_stride;
        (void)sink;
        (void)win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const int row = tid >> 4;
        const int c = tid & 15;
        const int tok = t0 + row;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (tok < s_hi) {
            const int lp = tok >> 4;
            const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
            const int sub = tok & 15;
            const int64_t sub_off = (static_cast<int64_t>(sub) * kv_heads + g) * k_gqa_d + c * 16;
            const auto* const src =
                reinterpret_cast<const uint8_t*>(static_cast<const char*>(cache) +
                                                 static_cast<int64_t>(phys_page) * page_stride) +
                sub_off;
            raw = *reinterpret_cast<const uint4*>(src);
        }
        gqa_tc_store_fp8x16_f16(dst, row, c, raw);
    } else if constexpr (Tag::k_kind == GqaKvKind::int8) {
        (void)sink;
        (void)win;
        (void)seal_stash;
        (void)pos0;
        (void)row0;
        (void)boundary;
        (void)s_lut;
        (void)warp;
        (void)lane;
        const int row = tid >> 4;
        const int c = tid & 15;
        const int tok = t0 + row;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sc = 0u;
        if (tok < s_hi) {
            const int lp = tok >> 4;
            const int phys_page = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
            const int sub = tok & 15;
            const int64_t sub_tok_h = static_cast<int64_t>(sub) * kv_heads + g;
            const auto* const src =
                reinterpret_cast<const uint8_t*>(static_cast<const char*>(cache) +
                                                 static_cast<int64_t>(phys_page) * page_stride) +
                sub_tok_h * k_gqa_d + c * 16;
            const auto* const ac =
                reinterpret_cast<const uint16_t*>(static_cast<const char*>(aux_cache) +
                                                  static_cast<int64_t>(phys_page) * aux_page_stride) +
                sub_tok_h * (2 * k_gqa_i8_groups) + (IsV ? k_gqa_i8_groups : 0) + (c >> 1);
            raw = *reinterpret_cast<const uint4*>(src);
            sc = *ac;
        }
        gqa_tc_store_i8x16_f16(dst, row, c, raw, sc);
    } else {
        (void)tid;
        constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
        constexpr int k_kv_slot = IsV ? 1 : 0;
        constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
#pragma unroll
        for (int step = 0; step < k_dm_tile / k_dm_nw; ++step) {
            const int row = step * k_dm_nw + warp;
            const int tok = (t0 + row < s_hi) ? (t0 + row) : -1;
            if (tok < 0) {
                gqa_tc_store_zero_row(dst, row, lane);
            } else if (seal_stash != nullptr && tok >= pos0) {
                const int64_t srow = static_cast<int64_t>(row0 + (tok - pos0));
                const auto* const ptr =
                    seal_stash + ((srow * 2 + k_kv_slot) * kv_heads + g) * k_gqa_d;
                gqa_tc_store_bf16x8_as_f16(dst, row, lane,
                                           *reinterpret_cast<const uint4*>(ptr + 8 * lane));
            } else if (tok < k_seal_sink || tok >= boundary) {
                const bool is_sink = tok < k_seal_sink;
                const int64_t base =
                    is_sink ? (static_cast<int64_t>(g) * k_seal_sink + tok) * k_gqa_d
                            : (static_cast<int64_t>(g) * k_seal_ring +
                               ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                                  k_gqa_d;
                const auto* const ptr = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
                gqa_tc_store_bf16x8_as_f16(dst, row, lane,
                                           *reinterpret_cast<const uint4*>(ptr + 8 * lane));
            } else {
                const int lp = tok >> 4;
                const int phys_bi = (lp >= 0 && lp < max_pages) ? bt[lp] : 0;
                const int slot = tok & 15;
                const int64_t hb0 = static_cast<int64_t>(g) * k_gqa_halves;
                const int64_t hb1 = hb0 + 1;
                const char* const c_page =
                    static_cast<const char*>(cache) + static_cast<int64_t>(phys_bi) * page_stride;
                const char* const a_page = static_cast<const char*>(aux_cache) +
                                           static_cast<int64_t>(phys_bi) * aux_page_stride;
                float x0[4], x1[4];
                decode_seal_half_token<k_bits>(c_page + hb0 * k_blk_bytes,
                                               a_page + hb0 * k_seal_aux_bytes, k_kv_slot, slot,
                                               s_lut, lane, x0);
                decode_seal_half_token<k_bits>(c_page + hb1 * k_blk_bytes,
                                               a_page + hb1 * k_seal_aux_bytes, k_kv_slot, slot,
                                               s_lut, lane, x1);
                gqa_tc_store_f32x8_f16(dst, row, x0, x1, lane);
            }
        }
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_dm_nt, 2)
gqa_decode_paged_dense_m_kernel(GqaDecodePaged args, int splits, float scale_log2e, float* partials,
                                uint32_t zero_opaque) {
    using S = GqaTcDenseMSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];
    __shared__ int s_meta[4];
    __shared__ uint8_t s_attn_mask[k_max_tree_nodes];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    auto* const s_lut = Tag::k_is_seal ? reinterpret_cast<uint16_t*>(smc + S::k_lut_off) : nullptr;
    if constexpr (Tag::k_is_seal) fill_seal_lut(s_lut, tid, k_dm_nt);

    pdl_wait_fenced(zero_opaque);

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int q_heads = args.shape.q_heads;
    const int kv_heads = args.shape.kv_heads;
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + 7) / 8;
    const int slot_b = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;

    if (tid == 0) {
        const SlotInput s = args.slots_dev[slot_b];
        s_meta[0] = s.slot_id;
        s_meta[1] = s.seq_tokens;
        s_meta[2] = s.offset_rows;
        s_meta[3] = 1 + s.draft_tokens;
        if (args.slot_trees != nullptr) {
            const TreeSpec& ts = args.slot_trees[slot_b];
            for (int i = 0; i < k_max_tree_nodes; ++i) s_attn_mask[i] = ts.attn_mask[i];
        }
    }
    __syncthreads();

    const int slot_id = s_meta[0];
    const int pos0 = s_meta[1];
    const int row0 = s_meta[2];
    const int slot_m = s_meta[3];
    if (slot_id < 0 || slot_m <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int max_ctx = pos0 + slot_m;
    const int boundary = Tag::k_is_seal ? kv::seal_boundary(pos0) : 0;
    const int eff_splits = (splits == 1 || max_ctx <= 16) ? 1 : min(splits, (max_ctx + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (warp < slot_m && lane < 8) {
            const int q_local = q_group * 8 + lane;
            if (q_local < gqa) {
                const int hq = g * gqa + q_local;
                const std::size_t slot =
                    static_cast<std::size_t>((row0 + warp) * q_heads + hq) * splits + sp;
                gqa_partial_ml_ptr(partials, args.max_rows, q_heads, splits)[slot] =
                    make_float2(k_neg_init, 0.0f);
            }
        }
        pdl_launch_dependents();
        return;
    }

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);
    const auto* const q_ptr = static_cast<const uint16_t*>(args.q);

    if (warp < slot_m) {
        uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;
        for (int r = 0; r < 8; ++r) {
            stage_paged_q_row<Tag>(s_q_w, r, q_group * 8 + r, gqa, g, row0 + warp, q_heads, q_ptr,
                                   lane);
        }
    }
    __syncthreads();

    const int32_t* const bt =
        args.block_tables + static_cast<int64_t>(slot_id) * args.max_pages_per_slot;
    const void* const k_sink =
        args.k_sink_base
            ? (static_cast<const char*>(args.k_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const v_sink =
        args.v_sink_base
            ? (static_cast<const char*>(args.v_sink_base) +
               static_cast<int64_t>(slot_id) * args.sink_slot_stride_bytes)
            : nullptr;
    const void* const k_win =
        args.k_win_base
            ? (static_cast<const char*>(args.k_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const void* const v_win =
        args.v_win_base
            ? (static_cast<const char*>(args.v_win_base) +
               static_cast<int64_t>(slot_id) * args.win_slot_stride_bytes)
            : nullptr;
    const auto* const seal_stash = static_cast<const uint16_t*>(args.seal_kv_stash);

    const int chunk = (((max_ctx + eff_splits - 1) / eff_splits) + 15) & ~15;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < max_ctx) ? (s_lo + chunk) : max_ctx;
    const int my_ctx = (args.slot_trees != nullptr) ? (pos0 + slot_m) : (pos0 + warp + 1);
    const int my_lim = s_hi < my_ctx ? s_hi : my_ctx;
    const uint16_t* const s_q_w = s_q + warp * 8 * k_gqa_d;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int d_t = 0; d_t < k_gqa_d / 16; ++d_t) {
        o[d_t][0] = o[d_t][1] = o[d_t][2] = o[d_t][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int t0 = s_lo; t0 < s_hi; t0 += k_dm_tile) {
        stage_tc_dense_kv_paged_cta<Tag, false>(
            s_k, args.k_cache, args.aux_cache, args.k_page_stride_bytes, args.aux_page_stride_bytes,
            k_sink, k_win, seal_stash, bt, args.max_pages_per_slot, kv_heads, g, t0, s_hi, pos0,
            row0, boundary, s_lut, tid, warp, lane);
        if constexpr (!Tag::k_is_seal) {
            stage_tc_dense_kv_paged_cta<Tag, true>(
                s_v, args.v_cache, args.aux_cache, args.v_page_stride_bytes,
                args.aux_page_stride_bytes, v_sink, v_win, seal_stash, bt, args.max_pages_per_slot,
                kv_heads, g, t0, s_hi, pos0, row0, boundary, s_lut, tid, warp, lane);
        }
        __syncthreads();

        const bool active_tile = (warp < slot_m && t0 < my_lim);
        uint32_t pb0 = 0u;
        uint32_t pb1 = 0u;
        if (active_tile) {
            float s[4];
            gqa_tc_qk_score<Tag>(s_k, s_q_w, lane, s);
            const int k0 = t0 + gid;
            const int k1 = t0 + gid + 8;
            bool v0 = k0 < my_lim;
            bool v1 = k1 < my_lim;
            if (args.slot_trees != nullptr) {
                const uint8_t mask = (warp < k_max_tree_nodes) ? s_attn_mask[warp] : uint8_t{0};
                if (v0 && k0 >= pos0) v0 = (((mask >> (k0 - pos0)) & 1u) != 0u);
                if (v1 && k1 >= pos0) v1 = (((mask >> (k1 - pos0)) & 1u) != 0u);
            }
            gqa_tc_softmax_step(s, v0, v1, scale_log2e, m0, m1, l0, l1, o, pb0, pb1);
        }

        if constexpr (Tag::k_is_seal) {
            __syncthreads();
            stage_tc_dense_kv_paged_cta<Tag, true>(
                s_v, args.v_cache, args.aux_cache, args.v_page_stride_bytes,
                args.aux_page_stride_bytes, v_sink, v_win, seal_stash, bt, args.max_pages_per_slot,
                kv_heads, g, t0, s_hi, pos0, row0, boundary, s_lut, tid, warp, lane);
            __syncthreads();
        }

        if (active_tile) gqa_tc_accum_v<false>(s_v, pb0, pb1, lane, o);
        if (t0 + k_dm_tile < s_hi) __syncthreads();
    }

    if (warp < slot_m) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 4);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 8);
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 16);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 4);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 8);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 16);
    }
    __syncthreads();
    if (warp >= slot_m) {
        pdl_launch_dependents();
        return;
    }

    const int my_row = row0 + warp;
    float* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 2 * k_gqa_d;
#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        if (t4 == pair) {
#pragma unroll
            for (int d_t = 0; d_t < k_gqa_d / 16; ++d_t) {
                s_out_w[d_t * 16 + gid] = o[d_t][0];
                s_out_w[d_t * 16 + gid + 8] = o[d_t][2];
                s_out_w[k_gqa_d + d_t * 16 + gid] = o[d_t][1];
                s_out_w[k_gqa_d + d_t * 16 + gid + 8] = o[d_t][3];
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
            gqa_emit_out_or_partial<Tag::k_is_seal>(
                splits, sp, my_row, g * gqa + q_local, q_heads, args.max_rows,
                static_cast<const uint16_t*>(args.gate), args.gate_head_stride,
                args.gate_row_stride, partials, static_cast<uint16_t*>(args.out), o0, o1,
                m_pair[sub], l_pair[sub], lane);
        }
        __syncwarp();
    }
    pdl_launch_dependents();
}

template <bool IsSeal>
__global__ void __launch_bounds__(256, 4)
gqa_reduce_paged_splits_kernel(const float* __restrict__ partials,
                               const SlotInput* __restrict__ slots_dev, int bucket_slots,
                               const uint16_t* __restrict__ gate, int gate_head_stride,
                               int gate_row_stride, int q_heads, int splits, int max_rows,
                               uint16_t* __restrict__ out, int32_t* __restrict__ q8_qs,
                               float2* __restrict__ q8_ds, uint32_t zero_opaque) {
    pdl_wait_fenced(zero_opaque);
    const int item = static_cast<int>(blockIdx.x);
    const int row_idx = item / q_heads;
    const int hq = item % q_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* const base = partials + static_cast<std::size_t>(item) * splits * k_gqa_d;
    const float2* const ml_row =
        gqa_partial_ml_ptr(partials, max_rows, q_heads, splits) +
        static_cast<std::size_t>(item) * splits;

    __shared__ int s_eff_splits;
    __shared__ float s_inv_l;
    __shared__ float s_m[k_gqa_max_splits];
    __shared__ float s_l[k_gqa_max_splits];
    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];

    int eff_splits = 0;
    float inv_l = 0.0f;
    if (splits <= 32) {
        if (warp == 0) {
            int es = splits;
            if (lane == 0 && slots_dev != nullptr) {
                const int b = find_slot_for_row(slots_dev, bucket_slots, row_idx);
                if (b >= 0) {
                    const SlotInput s = slots_dev[b];
                    const int max_ctx = s.seq_tokens + 1 + s.draft_tokens;
                    es = (splits == 1 || max_ctx <= 16) ? 1 : min(splits, (max_ctx + 15) / 16);
                } else {
                    es = 0;
                }
            }
            es = __shfl_sync(0xFFFFFFFFu, es, 0);
            float my_m = k_neg_init;
            float ls = 0.0f;
            if (lane < es) {
                const float2 ml = pdl_load_gpu_relaxed_f32x2(ml_row + lane);
                ls = ml.y;
                my_m = (ls > 0.0f) ? ml.x : k_neg_init;
            }
            float m_max = my_m;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, off));
            }
            const float w = (lane < es && ls > 0.0f) ? ex2_approx_ftz(my_m - m_max) : 0.0f;
            if (lane < es) s_w[lane] = w;
            float l_tot = ls * w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                l_tot += __shfl_xor_sync(0xFFFFFFFFu, l_tot, off);
            }
            if (lane == 0) {
                s_eff_splits = es;
                s_inv_l = (l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
            }
        }
        __syncthreads();
        eff_splits = s_eff_splits;
        inv_l = s_inv_l;
        if (eff_splits <= 0 || inv_l <= 0.0f) {
            pdl_launch_dependents();
            return;
        }
    } else {
        if (tid == 0) {
            if (slots_dev == nullptr) {
                s_eff_splits = splits;
            } else {
                const int b = find_slot_for_row(slots_dev, bucket_slots, row_idx);
                if (b >= 0) {
                    const SlotInput s = slots_dev[b];
                    const int max_ctx = s.seq_tokens + 1 + s.draft_tokens;
                    s_eff_splits =
                        (splits == 1 || max_ctx <= 16) ? 1 : min(splits, (max_ctx + 15) / 16);
                } else {
                    s_eff_splits = 0;
                }
            }
        }
        __syncthreads();
        eff_splits = s_eff_splits;
        if (eff_splits <= 0) {
            pdl_launch_dependents();
            return;
        }

        float my_m = k_neg_init;
        if (tid < eff_splits) {
            const float2 ml = pdl_load_gpu_relaxed_f32x2(ml_row + tid);
            const float ms = (ml.y > 0.0f) ? ml.x : k_neg_init;
            s_m[tid] = ms;
            s_l[tid] = ml.y;
            my_m = ms;
        }
        if (warp < 4) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_m = fmaxf(my_m, __shfl_xor_sync(0xFFFFFFFFu, my_m, off));
            }
            if (lane == 0) s_wm[warp] = my_m;
        }
        __syncthreads();

        const float m_max = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));

        float my_l = 0.0f;
        if (tid < eff_splits) {
            const float ls = s_l[tid];
            const float w = (ls > 0.0f) ? ex2_approx_ftz(s_m[tid] - m_max) : 0.0f;
            s_w[tid] = w;
            my_l = ls * w;
        }
        if (warp < 4) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                my_l += __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
            }
            if (lane == 0) s_wl[warp] = my_l;
        }
        __syncthreads();

        const float l_tot = (s_wl[0] + s_wl[1]) + (s_wl[2] + s_wl[3]);
        if (l_tot <= 0.0f) {
            pdl_launch_dependents();
            return;
        }
        inv_l = __fdividef(1.0f, l_tot);
    }

    if constexpr (!IsSeal) {
        float acc = 0.0f;
        for (int sp = 0; sp < eff_splits; ++sp) {
            const float w = s_w[sp];
            if (w > 0.0f) {
                acc = fmaf(w,
                           pdl_load_gpu_relaxed_f32(
                               base + static_cast<std::size_t>(sp) * k_gqa_d + tid),
                           acc);
            }
        }
        float o = acc * inv_l;
        if (gate != nullptr) {
            const uint16_t* const gate_ptr =
                gate + static_cast<int64_t>(row_idx) * gate_row_stride +
                static_cast<int64_t>(hq) * gate_head_stride;
            o *= sigmoid_fast(bf16_bits_to_f32(gate_ptr[tid]));
        }
        const uint16_t bf_bits = f32_to_bf16_bits(o);
        out[static_cast<int64_t>(item) * k_gqa_d + tid] = bf_bits;
        if (q8_qs != nullptr) {
            const std::size_t blk =
                static_cast<std::size_t>(item) * static_cast<std::size_t>(k_gqa_d >> 5) +
                static_cast<std::size_t>(warp);
            emit_q8_warp32(bf_bits, q8_qs, q8_ds, blk, lane);
        }
    } else {
        __shared__ __align__(16) float s_o[8 * k_gqa_d];
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sp = warp; sp < eff_splits; sp += 8) {
            const float w = s_w[sp];
            if (w <= 0.0f) continue;
            const float4 a0 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
                base + static_cast<std::size_t>(sp) * k_gqa_d + 4 * lane));
            const float4 a1 = pdl_load_gpu_relaxed_f32x4(reinterpret_cast<const float4*>(
                base + static_cast<std::size_t>(sp) * k_gqa_d + 128 + 4 * lane));
            o0[0] = fmaf(w, a0.x, o0[0]);
            o0[1] = fmaf(w, a0.y, o0[1]);
            o0[2] = fmaf(w, a0.z, o0[2]);
            o0[3] = fmaf(w, a0.w, o0[3]);
            o1[0] = fmaf(w, a1.x, o1[0]);
            o1[1] = fmaf(w, a1.y, o1[1]);
            o1[2] = fmaf(w, a1.z, o1[2]);
            o1[3] = fmaf(w, a1.w, o1[3]);
        }
        *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 4 * lane) =
            make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(s_o + warp * k_gqa_d + 128 + 4 * lane) =
            make_float4(o1[0], o1[1], o1[2], o1[3]);
        __syncthreads();

        if (warp == 0) {
            float f0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float f1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float4 v0 = *reinterpret_cast<const float4*>(s_o + w * k_gqa_d + 4 * lane);
                const float4 v1 = *reinterpret_cast<const float4*>(s_o + w * k_gqa_d + 128 + 4 * lane);
                f0[0] += v0.x; f0[1] += v0.y; f0[2] += v0.z; f0[3] += v0.w;
                f1[0] += v1.x; f1[1] += v1.y; f1[2] += v1.z; f1[3] += v1.w;
            }
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<int64_t>(row_idx) * gate_row_stride +
                       static_cast<int64_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + static_cast<int64_t>(item) * k_gqa_d;
            gqa_store_out<true>(f0, f1, inv_l, gate_ptr, out_ptr, lane);
        }
    }
    pdl_launch_dependents();
}

constexpr int gqa_paged_max_splits(int max_rows) noexcept {
    if (max_rows <= 0) return 1;
    const int s = (k_gqa_max_splits * 4) / max_rows;
    return s >= 1 ? (s > k_gqa_max_splits ? k_gqa_max_splits : s) : 1;
}

int pick_paged_splits(int max_rows, int base_ctas, int sms) noexcept {
    const int cap = gqa_paged_max_splits(max_rows);
    if (cap <= 1) return 1;
    const int target = (sms > 0 ? sms : 128) * 2;
    const int base = std::max(1, base_ctas);
    const int want = std::max(1, target / base);
    return std::min(cap, want);
}

}  // namespace


std::size_t gqa_decode_paged_scratch_bytes(int max_rows, const GqaShape& shape) noexcept {
    if (max_rows <= 0 || shape.q_heads <= 0) return 0;
    const int splits = gqa_paged_max_splits(max_rows);
    if (splits <= 1) return 256;
    const std::size_t items =
        static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(shape.q_heads) *
        static_cast<std::size_t>(splits);
    const std::size_t acc_bytes = items * k_gqa_d * sizeof(float);
    const std::size_t ml_bytes = items * sizeof(float2);
    return math::align_up(acc_bytes + ml_bytes, std::size_t{256});
}

bool gqa_decode_paged(const GqaDecodePaged& args, Stream stream) {
    SEPPIA_CHECK(args.bucket_slots >= 0 && args.bucket_slots <= k_max_active_slots &&
                     args.max_rows >= 0 && args.max_rows <= k_max_spec_verify_rows,
                 "attn::gqa_decode_paged: invalid dimensions");
    if (args.bucket_slots == 0 || args.max_rows == 0) return false;
    SEPPIA_CHECK(args.q && args.out && args.slots_dev && args.block_tables &&
                     args.max_pages_per_slot > 0 && args.k_cache && args.v_cache,
                 "attn::gqa_decode_paged: null pointer");
    SEPPIA_CHECK(args.shape.head_dim == k_gqa_d && args.shape.q_heads > 0 &&
                     args.shape.kv_heads > 0 && (args.shape.q_heads % args.shape.kv_heads) == 0,
                 "attn::gqa_decode_paged: invalid shape");
    if (args.format == kv::Format::int8) {
        SEPPIA_CHECK(args.aux_cache != nullptr, "attn::gqa_decode_paged: null int8 aux cache");
    }

    GqaDecodePaged a = args;
    a.k_page_stride_bytes =
        resolve_k_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.k_page_stride_bytes);
    a.v_page_stride_bytes =
        resolve_v_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.v_page_stride_bytes);
    a.aux_page_stride_bytes =
        resolve_aux_stride(a.format, a.shape.kv_heads, a.shape.head_dim, a.aux_page_stride_bytes);

    const float scale =
        a.scale > 0.0f ? a.scale : (1.0f / std::sqrt(static_cast<float>(a.shape.head_dim)));
    const float scale_log2e = scale * k_log2e;
    const int gqa = a.shape.gqa();
    const int q_groups = math::ceil_div(gqa, 8);
    const bool use_dense_slot = (a.selected_blocks == nullptr || a.top_blocks <= 0) &&
                                a.bucket_slots > 0 && a.max_rows > a.bucket_slots &&
                                a.max_rows <= a.bucket_slots * k_dm_nw;
    const int base_ctas = (use_dense_slot ? a.bucket_slots : a.max_rows) * a.shape.kv_heads * q_groups;
    const int splits = (a.scratch != nullptr &&
                        a.scratch_bytes >= gqa_decode_paged_scratch_bytes(a.max_rows, a.shape))
                           ? pick_paged_splits(a.max_rows, base_ctas, a.sms)
                           : 1;
    auto cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_pdl = pdl_device_enabled();
    auto* const partials = splits > 1 ? static_cast<float*>(a.scratch) : nullptr;

    dispatch_gqa_format(a.format, [&](auto tag) {
        using Tag = decltype(tag);
        if (use_dense_slot) {
            constexpr std::size_t k_smem =
                static_cast<std::size_t>(GqaTcDenseMSmem<Tag::k_is_seal>::k_bytes);
            auto fn = gqa_decode_paged_dense_m_kernel<Tag>;
            set_dynamic_smem_once(fn, k_smem);
            const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(a.shape.kv_heads),
                            static_cast<unsigned>(a.bucket_slots * q_groups));
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_dm_nt), k_smem, cu_stream, use_pdl, a, splits,
                                  scale_log2e, partials, 0u));
        } else {
            auto fn = gqa_decode_paged_tc_kernel<Tag>;
            set_smem_carveout_once(fn);
            const dim3 grid(static_cast<unsigned>(a.max_rows * q_groups),
                            static_cast<unsigned>(a.shape.kv_heads),
                            static_cast<unsigned>(splits));
            CUDA_CHECK(pdl_launch(fn, grid, dim3(k_tc_nt), 0, cu_stream, use_pdl, a, splits,
                                  scale_log2e, partials, 0u));
        }
        if (splits > 1) {
            const bool emit_q8 = !Tag::k_is_seal && a.q8_qs != nullptr && a.q8_ds != nullptr;
            const dim3 rgrid(static_cast<unsigned>(a.max_rows * a.shape.q_heads));
            CUDA_CHECK(pdl_launch(
                gqa_reduce_paged_splits_kernel<Tag::k_is_seal>, rgrid, dim3(256), 0, cu_stream,
                use_pdl, partials, use_dense_slot ? a.slots_dev : nullptr, a.bucket_slots,
                static_cast<const uint16_t*>(a.gate), a.gate_head_stride, a.gate_row_stride,
                a.shape.q_heads, splits, a.max_rows, static_cast<uint16_t*>(a.out),
                emit_q8 ? a.q8_qs : nullptr,
                emit_q8 ? reinterpret_cast<float2*>(a.q8_ds) : nullptr, 0u));
        }
    });
    return splits > 1 && !kv::is_sealed(a.format) && a.q8_qs != nullptr && a.q8_ds != nullptr;
}

}  // namespace seppia::kernels::attn
